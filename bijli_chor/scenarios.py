"""The demo's scenarios on one real street: used by demo.py (terminal) and app.py (browser).

A DemoStreet is one 30-day window of real PRECON homes, split into protected segments.
Each function plants one theft on chosen houses, takes noisy readings and runs the detector.
"""
import numpy as np

from data import load_homes
from simulate import pick_street, plant, measure
from diagnostics import fit_street, design_matrix
from blindspots import unexplained_parts, predicted_rise, hidden_energy
from defences import (split_segments, segment_readings, solve_segments, recover_supply,
                      unexplained_share, SteadyTheftAlarm)
from linalg_core import lstsq

LOSS = .04          # technical loss at average load in the simulation


class DemoStreet:
    """One street of real homes. Same seed, same street, same segments."""

    def __init__(self, seed=2026, G=8):
        rng = np.random.default_rng(seed)
        self.u, self.a, pool, self.slots, self.homes = pick_street(rng, 30)
        self.seed, self.G = seed, G
        data = load_homes()
        self.names = [data.names[h] for h in self.homes]
        self.start, self.end = data.time_of(self.slots[0]), data.time_of(self.slots[-1])
        self.groups = split_segments(rng, self.H, G)
        self.seg_of = {int(i): s for s, g in enumerate(self.groups) for i in g}
        use = self.u.mean(0)
        self.default_thief = int(np.argsort(-use)[len(use) // 4])     # a busy, but not the busiest, home

    @property
    def T(self):
        return self.u.shape[0]

    @property
    def H(self):
        return self.u.shape[1]

    def mean_use(self, i):
        return float(self.u[:, i].mean())

    def neighbour_elsewhere(self, thief):
        """The busiest home on a different segment from the thief."""
        cand = [i for i in range(self.H) if self.seg_of[i] != self.seg_of[thief]]
        return int(max(cand, key=self.mean_use))

    def neighbour_same_segment(self, thief):
        """The busiest other home on the thief's own segment."""
        cand = [int(i) for i in self.groups[self.seg_of[thief]] if i != thief]
        return int(max(cand, key=self.mean_use))


class Outcome:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def detect(street, theft, thief, neighbour=None, strength=0.5, twin=None, check_twins=True):
    """Plant a theft, read the transformer and the meters (loss and 1% noise), solve M k = t with
    our QR, and compute each house's predicted rise from the Frisch-Waugh-Lovell formula.
    twin=(i, j) makes house j's usage a 99.9% copy of house i's, to show the SVD warning."""
    u = street.u
    if twin is not None:
        i, j = twin
        u = u.copy()
        u[:, j] = 0.999 * u[:, i] + 0.001 * u[:, j]
    true, clean = plant(u, street.a, theft, thief, neighbour, strength)
    t, m = measure(np.random.default_rng(street.seed + 1), true, clean, LOSS)
    fit = fit_street(m, t, check_twins=check_twins)
    q = unexplained_parts(design_matrix(m), fit.R)
    h = hidden_energy(true, clean, LOSS)
    rho = predicted_rise(q, h)[:street.H] / np.median(fit.scores)
    return Outcome(fit=fit, rho=rho, transformer=t, meters=m, true=true, clean=clean, hidden=h)


def calibrate_alarm(seed, G, loss_err, streets=60):
    """Steady-theft alarm: 99.5th percentile of honest segments' unexplained share, measured on
    separate honest streets (never on the street being tested)."""
    rng = np.random.default_rng(seed + 1000)
    shares = []
    for _ in range(streets):
        u, a, pool, slots, homes = pick_street(rng, 30)
        _, m = measure(rng, u, u, LOSS)
        groups = split_segments(rng, u.shape[1], G)
        for g, z in zip(groups, segment_readings(rng, u, groups, LOSS)):
            coef = LOSS * (1 + rng.uniform(-loss_err, loss_err))
            shares.append(unexplained_share(m[:, g], recover_supply(z, coef)))
    return SteadyTheftAlarm(shares)


def protect(street, theft, thief, neighbour=None, strength=0.5, loss_err=0.10, alarm=None):
    """The same theft, now with a protected meter on every segment and technical loss computed
    from line data (the utility's loss law is 70% of loss_err off). Each segment is solved on its
    own (block least squares). Returns per-house scores, per-segment unexplained shares, lit segments."""
    true, clean = plant(street.u, street.a, theft, thief, neighbour, strength)
    _, m = measure(np.random.default_rng(street.seed + 1), true, clean, LOSS)
    readings = segment_readings(np.random.default_rng(street.seed + 2), true, street.groups, LOSS)
    res = solve_segments(m, readings, street.groups, loss_coef=LOSS * (1 + 0.7 * loss_err))
    res.lit = alarm(res.shares) if alarm is not None else np.array([], int)
    res.alarm_threshold = alarm.threshold if alarm is not None else None
    return res


def perfect_crime(street, thief, neighbour, share=0.4):
    """The thief moves `share` of its usage onto the neighbour's meter, so the readings still add up.
    Returns the exact-data fit (every score 1), the realistic fit, and the kWh moved in 30 days."""
    true, clean = plant(street.u, street.a, 'shift', thief, neighbour, share)
    exact = lstsq(design_matrix(clean), true.sum(1))
    t, m = measure(np.random.default_rng(street.seed + 1), true, clean, LOSS)
    fit = fit_street(m, t)
    kwh = float(share * street.u[:, thief].sum() * 0.5)                # kW over half-hours -> kWh
    return Outcome(exact=exact, fit=fit, kwh=kwh)
