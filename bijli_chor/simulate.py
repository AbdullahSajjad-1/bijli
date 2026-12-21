"""Build a test street from real PRECON homes, add theft, line loss and meter noise.

Real: every home's usage and AC usage (PRECON). Simulated: who steals and how, the transformer
reading, line loss, noise and segment meters, so we always know the truth and can score accuracy.

The random draws follow verification/bijli_chor/common.py exactly, so with the same seed this code
reproduces the plan's numbers (for example 592/600 thieves caught, 0.92% wrongly flagged).
"""
import numpy as np

from data import load_homes, SLOTS_PER_DAY

THEFTS = ('none', 'scaled', 'ac_bypass', 'constant', 'mimic', 'shift')
DESCRIPTIONS = {
    'none': 'nobody steals (measures false alarms)',
    'scaled': 'meter slowed to show 40-80% of true use',
    'ac_bypass': 'AC wired around the meter',
    'constant': 'steady load on a kunda hook that never passes the meter',
    'mimic': "hidden load shaped like a neighbour's metered usage",
    'shift': "usage shifted onto a neighbour's meter, so the readings still add up (perfect crime)",
}


class Street:
    """One simulated street on one transformer.
    usage, ac      (T x H) real usage of the chosen homes, kW
    true           (T x H) what each home really draws, hidden loads included
    meters         (T x H) what each meter reports (after tampering and 1% noise)
    transformer    (T,)    the transformer reading: true total + line loss (+ fixed loss) + 1% noise
    thieves        indices of the thieves (columns)
    framed         for 'mimic': the neighbour whose usage each thief copied
    victims        for 'shift': the neighbour whose meter carries each thief's usage
    homes, slots   which PRECON homes and half-hours were used
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def T(self):
        return self.usage.shape[0]

    @property
    def H(self):
        return self.usage.shape[1]


def pick_street(rng, days=30, thieves=3, need_ac=False, homes=None):
    """A random window of `days` days. Keep homes that are lived in (mean > 0.05 kW) and recorded
    at least 95% of the time; keep only half-hours where every kept home has a reading.
    Returns usage, ac, the pool of homes that may steal, and the half-hour indices used."""
    data = homes or load_homes()
    U, A = data.usage, data.ac
    while True:
        w = SLOTS_PER_DAY * days
        s = rng.integers(0, len(U) - w)
        u, a = U[s:s + w], A[s:s + w]
        good = np.where((np.isfinite(u).mean(0) > .95) & (np.nan_to_num(u).mean(0) > .05))[0]
        if len(good) < 15:
            continue
        u, a = u[:, good], a[:, good]
        rows = np.isfinite(u).all(1)
        u, a = u[rows], np.minimum(a[rows], u[rows])
        pool = np.where(a.mean(0) > .1 * u.mean(0))[0] if need_ac else np.arange(len(good))
        if rows.sum() > 5 * len(good) and len(pool) >= thieves:
            street_homes = good
            return u, a, pool, s + np.where(rows)[0], street_homes


def steal(rng, u, a, pool, mode, thieves=3):
    """Choose thieves at random and apply one kind of theft.
    Returns thieves, true draw, meter readings before noise, framed neighbours, victims."""
    if mode not in THEFTS and mode != 'nobody':
        raise ValueError(f'unknown theft {mode!r}; choose from {THEFTS}')
    T, H = u.shape
    th = rng.choice(pool, thieves, replace=False) if mode not in ('none', 'nobody') else np.array([], int)
    true, m = u.copy(), u.copy()
    framed, victims = [], []
    others = np.setdiff1d(np.arange(H), th)
    for i in th:
        if mode == 'scaled':
            m[:, i] = u[:, i] * rng.uniform(.4, .8)
        elif mode == 'ac_bypass':
            m[:, i] = u[:, i] - a[:, i]
        elif mode == 'constant':
            true[:, i] = u[:, i] + rng.uniform(.25, 1.5) * u[:, i].mean() * rng.uniform(.4, .8)
        elif mode == 'mimic':
            j = rng.choice(others); framed.append(j)
            true[:, i] = u[:, i] + rng.uniform(.3, .6) * u[:, j]
        elif mode == 'shift':
            j = rng.choice(others); victims.append(j)
            moved = rng.uniform(.2, .5) * u[:, i]
            m[:, i] -= moved
            m[:, j] += moved
    return th, true, m, framed, victims


def plant(u, a, mode, thief, neighbour=None, strength=0.5):
    """Apply one theft to a chosen house, with no randomness (for the demo and the tests).
    strength: share of use hidden ('scaled', 'shift'), size of the steady load as a multiple of
    the thief's mean use ('constant'), or the multiple of the neighbour's profile ('mimic')."""
    true, m = u.copy(), u.copy()
    if mode == 'scaled':
        m[:, thief] = u[:, thief] * (1 - strength)
    elif mode == 'ac_bypass':
        m[:, thief] = u[:, thief] - a[:, thief]
    elif mode == 'constant':
        true[:, thief] = u[:, thief] + strength * u[:, thief].mean()
    elif mode == 'mimic':
        true[:, thief] = u[:, thief] + strength * u[:, neighbour]
    elif mode == 'shift':
        moved = strength * u[:, thief]
        m[:, thief] -= moved
        m[:, neighbour] += moved
    elif mode != 'none':
        raise ValueError(f'unknown theft {mode!r}')
    return true, m


def line_loss(total, loss=.04):
    """Technical loss grows with the square of the current: 4% at average load, more at peak."""
    return total * loss * total / total.mean()


def measure(rng, true, m, loss=.04, fixed_loss=0.0):
    """Transformer reading and meter readings, each with 1% noise.
    fixed_loss: no-load loss as a share of average load (the transformer's own core loss)."""
    total = true.sum(1)
    tot = total * (1 + loss * total / total.mean()) * (1 + rng.normal(0, .01, len(total)))  # = total + line_loss
    meters = m * (1 + rng.normal(0, .01, m.shape))
    if fixed_loss:
        tot = tot + fixed_loss * total.mean()
    return tot, meters


def make_street(rng, theft='scaled', days=30, thieves=3, loss=.04, fixed_loss=0.0, need_ac=None):
    """Pick a street, apply a theft, take the readings. Same draw order as the verification runs."""
    need_ac = (theft == 'ac_bypass') if need_ac is None else need_ac
    u, a, pool, slots, homes = pick_street(rng, days, thieves=thieves, need_ac=need_ac)
    th, true, m, framed, victims = steal(rng, u, a, pool, theft, thieves)
    tot, meters = measure(rng, true, m, loss, fixed_loss)
    return Street(usage=u, ac=a, true=true, meters=meters, transformer=tot, thieves=np.asarray(th),
                  framed=framed, victims=victims, homes=homes, slots=slots, theft=theft)
