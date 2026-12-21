"""Defences against the blind spots (concepts 13, 14 and 15).

1. Computed loss. The regression cannot tell fixed loss from a steady theft (both are the 1s
   column), and its intercept is a poor extrapolation to zero load. Instead, remove technical loss
   using the loss law a utility computes from cable data, then check what is left over.
2. Segment meters. A protected meter on each segment of the street adds new, independent rows.
   M becomes block diagonal, so each segment is solved on its own with the same QR, fewer houses
   compete for each theft, and a theft can be placed on a segment (rank of the meter matrix = G).

What stays impossible: a thief who copies the usage of a neighbour on the SAME segment.
"""
import numpy as np

from linalg_core import lstsq
from diagnostics import design_matrix, flag_houses


def recover_supply(z, c):
    """Undo the loss law z = S (1 + c S / mean S): solve (c / s0) S^2 + S - z = 0 for S, with s0,
    the mean supply, estimated as mean(z) / (1 + c). c may be off by the utility's modelling error."""
    s0 = z.mean() / (1 + c)
    return (-1 + np.sqrt(1 + 4 * (c / s0) * z)) / (2 * c / s0)


def split_segments(rng, n_houses, G):
    """Random segments of the street, about n_houses / G houses each (the homes are not real neighbours)."""
    return np.array_split(rng.permutation(n_houses), G)


def segment_readings(rng, true, groups, loss=.04):
    """What a protected meter at the head of each segment reads: the segment's true draw plus its
    own load-dependent loss, with 1% noise."""
    out = []
    for g in groups:
        S = true[:, g].sum(1)
        out.append(S * (1 + loss * S / S.mean()) * (1 + rng.normal(0, .01, len(S))))
    return out


def unexplained_share(meters, supply):
    """Fit supply on [meters | 1] by our QR and return the intercept as a share of mean supply.
    After computed loss is removed, an honest segment's intercept is near 0; a steady theft
    of c kW raises it by c (the one-line proof in section 2 of the plan)."""
    fit = lstsq(design_matrix(meters), supply)
    return fit.k[meters.shape[1]] / supply.mean()


class SegmentResult:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def solve_segments(meters, readings, groups, loss_coef=None, loss_column=False, use_confidence=False):
    """Block least squares: one small system per segment, each solved with our QR.
    If loss_coef is given, technical loss is removed first (computed loss), and each segment's
    unexplained share is returned for the steady-theft alarm.
    Returns per-house scores (each relative to its own segment) and per-segment shares."""
    H = meters.shape[1]
    scores = np.zeros(H)
    shares = []
    for g, z in zip(groups, readings):
        supply = recover_supply(z, loss_coef) if loss_coef is not None else z
        M = design_matrix(meters[:, g], loss_column)
        fit = lstsq(M, supply)
        scores[g] = fit.k[:len(g)]
        shares.append(fit.k[len(g)] / supply.mean())
    return SegmentResult(scores=scores, shares=np.array(shares), groups=groups,
                         flagged=flag_houses(scores))


class SteadyTheftAlarm:
    """Alarm when a segment's unexplained share is above what honest segments show.
    The threshold is the 99.5th percentile of honest segments on separate calibration streets, so
    it is never tuned on the streets it is scored on."""

    def __init__(self, honest_shares, quantile=.995):
        self.threshold = float(np.quantile(np.asarray(honest_shares), quantile))

    def __call__(self, shares):
        """Indices of segments whose share is above the threshold."""
        return np.where(np.asarray(shares) > self.threshold)[0]
