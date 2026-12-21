"""Closing act: the same blind spot in a national grid's state estimator (concept 17).

A grid operator estimates the state theta (voltage angle at each bus) from meter readings
z = H theta + e by weighted least squares, and raises an alarm when the weighted residual
J = r^T W r exceeds a chi-squared threshold. With the hat matrix K = H (H^T W H)^{-1} H^T W,

    (I - K) H = 0   so   r(z + H c) = r(z)

An attacker who adds a = H c (a vector in the column space of H) moves the estimate by c and
leaves the residual, and the alarm, exactly unchanged (Liu, Ning and Reiter, ACM CCS 2009).
Data: the IEEE 14-bus test case from MATPOWER (data/grid/case14.m). DC power-flow model.
"""
import math
import os
import re

import numpy as np

from linalg_core import lstsq, thin_q, householder_qr

HERE = os.path.dirname(os.path.abspath(__file__))
CASE14 = os.path.join(HERE, '..', 'data', 'grid', 'case14.m')


def load_case(path=CASE14):
    """Read the bus and branch tables from a MATPOWER .m case file."""
    with open(path) as f:
        txt = f.read()

    def block(name):
        m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\];" % name, txt, re.S)
        rows = []
        for line in m.group(1).splitlines():
            line = line.split('%')[0].strip().rstrip(';').strip()
            if line:
                rows.append([float(v) for v in line.split()])
        return np.array(rows)

    return block('bus'), block('branch')


def dc_model(bus, branch, slack=0):
    """Measurement matrix for the DC model: every line flow (from end) and every bus injection.
    Line flow = b_l (theta_from - theta_to), with b_l = 1 / reactance; injections = B theta,
    where B = A^T diag(b) A is the weighted graph Laplacian. The slack bus angle is fixed at 0,
    so its column is dropped. Returns H (states without slack), the full matrix, and kept columns."""
    ids = bus[:, 0].astype(int)
    idx = {b: i for i, b in enumerate(ids)}
    n = len(ids)
    live = branch[branch[:, 10] > 0]
    f = np.array([idx[int(b)] for b in live[:, 0]])
    t = np.array([idx[int(b)] for b in live[:, 1]])
    b = 1.0 / live[:, 3]
    A = np.zeros((len(live), n))
    A[np.arange(len(live)), f] = 1
    A[np.arange(len(live)), t] = -1
    full = np.vstack([b[:, None] * A, A.T @ (b[:, None] * A)])
    keep = [i for i in range(n) if i != slack]
    return full[:, keep], full, keep


def meter_labels(bus, branch):
    """A name for every row of the measurement matrix, in the same order as dc_model."""
    live = branch[branch[:, 10] > 0]
    flows = [f'line flow {int(f)}-{int(t)}' for f, t in live[:, :2]]
    return flows + [f'injection at bus {int(b)}' for b in bus[:, 0]]


def estimate(H, z, sigma):
    """Weighted least squares with W = I / sigma^2: the same as plain least squares on H / sigma,
    z / sigma, solved with our QR. Returns the state estimate, the residual and J = r^T W r."""
    fit = lstsq(H / sigma, z / sigma)
    r = z - H @ fit.k
    return fit.k, r, float(r @ r) / sigma ** 2


# ---------------------------------------------------------------------------------------------
# Chi-squared threshold without SciPy: regularised incomplete gamma function and bisection
# ---------------------------------------------------------------------------------------------

def _gamma_p(a, x):
    """Regularised lower incomplete gamma P(a, x) (series for small x, continued fraction else)."""
    if x <= 0:
        return 0.0
    log_front = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(1000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(log_front)
    tiny = 1e-300                         # Lentz's method for Q(a, x)
    b = x + 1 - a; c = 1 / tiny; d = 1 / b; h = d
    for i in range(1, 1000):
        an = -i * (i - a); b += 2
        d = an * d + b; d = tiny if abs(d) < tiny else d
        c = b + an / c; c = tiny if abs(c) < tiny else c
        d = 1 / d; delta = d * c; h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return 1.0 - math.exp(log_front) * h


def chi2_cdf(x, dof):
    return _gamma_p(dof / 2.0, x / 2.0)


def chi2_quantile(p, dof):
    """x with chi2_cdf(x, dof) = p, by bisection."""
    lo, hi = 0.0, max(10.0, 10.0 * dof)
    while chi2_cdf(hi, dof) < p:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        if chi2_cdf(mid, dof) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------------------------------------
# The act
# ---------------------------------------------------------------------------------------------

def run(seed=0, sigma=0.01, naive_meter=3, naive_size=0.5, attack_bus=5, attack_shift=0.2, path=CASE14):
    """Clean estimate, a naive single-meter attack, and a stealthy attack a = H c.
    Same draws as verification/earlier_scripts/proto.py, so the numbers match the plan."""
    bus, branch = load_case(path)
    H, full, keep = dc_model(bus, branch)
    rng = np.random.default_rng(seed)
    n = full.shape[1]
    theta = np.zeros(n)
    theta[keep] = rng.normal(0, 0.1, n - 1)
    z = full @ theta + rng.normal(0, sigma, H.shape[0])
    dof = H.shape[0] - H.shape[1]
    threshold = chi2_quantile(0.99, dof)

    th0, r0, J0 = estimate(H, z, sigma)
    naive = np.zeros_like(z); naive[naive_meter] = naive_size
    _, _, J_naive = estimate(H, z + naive, sigma)
    c = np.zeros(H.shape[1]); c[keep.index(attack_bus)] = attack_shift
    a = H @ c
    th_s, r_s, J_stealth = estimate(H, z + a, sigma)

    V, _ = householder_qr(H / sigma)
    Q = thin_q(V, H.shape[0])
    I_minus_K_H = H / sigma - Q @ (Q.T @ (H / sigma))          # (I - K) H, in the weighted space
    return {
        'measurements': H.shape[0], 'states': H.shape[1], 'dof': dof, 'threshold': threshold,
        'J_clean': J0, 'J_naive': J_naive, 'J_stealth': J_stealth,
        'meters_changed': int(np.sum(np.abs(a) > 1e-9)),
        'state_shift': float(np.max(np.abs(th_s - th0))),
        'residual_change': float(np.max(np.abs(r_s - r0))),
        'hat_check': float(np.sqrt((I_minus_K_H ** 2).sum()) * sigma),
        'attack': a, 'labels': meter_labels(bus, branch), 'naive_label': meter_labels(bus, branch)[naive_meter],
        'attack_bus_number': int(bus[attack_bus, 0]), 'n_buses': len(bus),
    }


if __name__ == '__main__':
    out = run()
    print(f"IEEE 14-bus: {out['measurements']} meters, {out['states']} unknown angles, "
          f"alarm threshold {out['threshold']:.1f} (chi-squared, 99%, {out['dof']} dof)")
    print(f"  clean               J = {out['J_clean']:8.2f}")
    print(f"  one meter tampered  J = {out['J_naive']:8.1f}   alarm: {out['J_naive'] > out['threshold']}")
    print(f"  stealthy a = Hc     J = {out['J_stealth']:8.2f}   alarm: {out['J_stealth'] > out['threshold']}"
          f"   ({out['meters_changed']} meters changed, estimate moved {out['state_shift']:.2f} rad)")
    print(f"  |(I - K) H| = {out['hat_check']:.1e}")
