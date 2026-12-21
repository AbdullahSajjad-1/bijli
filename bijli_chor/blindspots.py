"""What the scores can and cannot see (concepts 10, 11 and 12).

Frisch-Waugh-Lovell: in the full fit, house i's score equals the score from fitting t on q_i
alone, where q_i is the part of house i's column that the other columns cannot explain. So hidden
energy h (energy the transformer sees but no meter records) moves the scores and the residual by

    dk_i = q_i^T h / |q_i|^2          dr = (I - P) h

A theft can only ever be seen through the part of h along q_i. Two shapes have none:
  steady load h = c * 1 :  1 is a column of M, so every q_i is orthogonal to it: dk_i = 0.
  copied load h = a * m_j:  lies in house j's column, so it raises k_j by a and nobody else's.

These formulas need h, which only a simulation knows. They are a what-if tool: for any theft
you can imagine, they say before any data exist whether this detector could catch it.
"""
import numpy as np

from linalg_core import upper_inverse, lstsq


def unexplained_parts(M, R):
    """q_i for every column at once. With G = (M^T M)^{-1} = R^{-1} R^{-T}:
        q_i = M G e_i / G_ii
    (M G e_i is orthogonal to every other column because M^T M G = I; dividing by G_ii makes its
    component along m_i equal to 1.) Returns an array with the same shape as M."""
    Rinv = upper_inverse(R)
    G = Rinv @ Rinv.T
    return (M @ G) / np.diag(G)


def predicted_rise(q, h):
    """dk_i = q_i^T h / |q_i|^2 for every column."""
    return (q * h[:, None]).sum(0) / (q ** 2).sum(0)


def predicted_rise_by_refit(M, h):
    """The same numbers a second way: least squares is linear, so fitting h alone gives dk."""
    return lstsq(M, h).k


def alignment(q, h):
    """cos(theta_i) = q_i^T h / (|q_i| |h|): how much of the theft points where house i is visible."""
    return (q * h[:, None]).sum(0) / (np.sqrt((q ** 2).sum(0)) * np.sqrt(h @ h) + 1e-300)


def residual_change(M, R, h):
    """dr = (I - P) h, the part of the theft that lands in the residual (concept 8).
    Uses P h = M (R^{-1} R^{-T} M^T h)."""
    Rinv = upper_inverse(R)
    return h - M @ (Rinv @ (Rinv.T @ (M.T @ h)))


def detectability(scores, dk, n_houses):
    """rho_i = dk_i / median(score): the predicted rise on the scale the flag rule uses.
    Theory: a house is flagged when rho_i is above about 0.15."""
    return dk[:n_houses] / np.median(scores)


def hidden_energy(true, meter_readings_clean, loss=.04):
    """h for a simulated street: transformer total with the theft minus the same total if every
    home used exactly what its meter shows (same loss law, no noise)."""
    def supply(x):
        total = x.sum(1)
        return total * (1 + loss * total / total.mean())
    return supply(true) - supply(meter_readings_clean)
