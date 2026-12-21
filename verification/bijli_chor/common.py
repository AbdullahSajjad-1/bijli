"""Shared pieces for the Bijli Chor verification runs.

Street selection, theft shapes, line loss and noise are identical to the earlier
prototype (verification/earlier_scripts/blind.py), so the baseline numbers reproduce.
Real usage: 41 PRECON homes (LUMS), half-hourly. Theft, losses and the transformer are simulated.
"""
import glob, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', '..', 'data', 'precon_half')
_files = sorted(glob.glob(DATA + '/*.f64'))
_D = np.array([np.fromfile(f).reshape(2, -1) for f in _files])
U, A = _D[:, 0].T, _D[:, 1].T          # (half-hours, homes): total use and AC use, kW


def pick_street(rng, days, thieves=3, need_ac=False):
    """A random window of `days` days: lived-in, well-recorded homes, rows where every home has a reading."""
    while True:
        w = 48 * days; s = rng.integers(0, len(U) - w); u, a = U[s:s + w], A[s:s + w]
        good = np.where((np.isfinite(u).mean(0) > .95) & (np.nan_to_num(u).mean(0) > .05))[0]
        if len(good) < 15:
            continue
        u, a = u[:, good], a[:, good]; r = np.isfinite(u).all(1); u, a = u[r], np.minimum(a[r], u[r])
        pool = np.where(a.mean(0) > .1 * u.mean(0))[0] if need_ac else np.arange(len(good))
        if r.sum() > 5 * len(good) and len(pool) >= thieves:
            return u, a, pool, s + np.where(r)[0]


def steal(rng, u, a, pool, mode, thieves=3):
    """Returns thieves, true use, meter readings, framed neighbours. Same draws as blind.py."""
    T, H = u.shape
    th = rng.choice(pool, thieves, replace=False) if mode != 'nobody' else np.array([], int)
    true = u.copy(); m = u.copy(); framed = []
    others = np.setdiff1d(np.arange(H), th)
    for i in th:
        if mode == 'scaled':        # meter slowed to 40-80% of true use
            m[:, i] = u[:, i] * rng.uniform(.4, .8)
        elif mode == 'ac_bypass':   # AC wired around the meter
            m[:, i] = u[:, i] - a[:, i]
        elif mode == 'constant':    # steady load on a kunda hook: never passes the meter
            true[:, i] = u[:, i] + rng.uniform(.25, 1.5) * u[:, i].mean() * rng.uniform(.4, .8)
        elif mode == 'mimic':       # hidden load shaped like neighbour j's metered profile
            j = rng.choice(others); framed.append(j)
            true[:, i] = u[:, i] + rng.uniform(.3, .6) * u[:, j]
    return th, true, m, framed


def lossy(rng, total, loss=.04):
    """Load-dependent line loss (4% at average load, more at peak) and 1% meter noise."""
    return total * (1 + loss * total / total.mean()) * (1 + rng.normal(0, .01, len(total)))


def measure(rng, true, m, loss=.04):
    tot = lossy(rng, true.sum(1), loss)
    m = m * (1 + rng.normal(0, .01, m.shape))
    return tot, m


def fit(M, z):
    """Least squares with standard errors: k, residual, se (sigma^2 (R^T R)^-1 diagonal)."""
    Q, R = np.linalg.qr(M)
    k = np.linalg.solve(R, Q.T @ z)
    r = z - M @ k
    s2 = r @ r / (len(z) - M.shape[1])
    Rinv = np.linalg.solve(R, np.eye(R.shape[0]))
    se = np.sqrt(s2 * (Rinv ** 2).sum(1))
    return k, r, se


def q_columns(M):
    """q_i = part of column i that the other columns cannot explain (Frisch-Waugh-Lovell).
    Computed for every column at once: q_i = M G_i / G_ii with G = (M^T M)^-1."""
    G = np.linalg.inv(M.T @ M)
    return M @ G / np.diag(G)
