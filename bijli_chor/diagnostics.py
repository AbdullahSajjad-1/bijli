"""Fit a street and check the answer: scores, standard errors, the flag rule, the residual,
rank, and the SVD warning for houses that cannot be told apart (concepts 2, 6, 7 and 8).

Uses only our own QR from linalg_core. The smallest singular value is found by inverse iteration
on R^T R, reusing the R that the solve already produced, so no library SVD is needed.
"""
import numpy as np

from linalg_core import lstsq, upper_inverse, back_substitute, forward_substitute

FLAG_RATIO = 1.15      # score must exceed 1.15 x the street median ...
FLAG_Z = 3.0           # ... and sit 3 standard errors above it


def design_matrix(meters, loss_column=False):
    """M = [meter readings | 1 | s^2 / mean(s)], where s is the sum of the meters each half-hour.
    The 1s column absorbs fixed loss; the optional loss column absorbs loss that grows with load."""
    T = meters.shape[0]
    cols = [meters, np.ones((T, 1))]
    if loss_column:
        s = meters.sum(1)
        cols.append((s ** 2 / s.mean())[:, None])
    return np.hstack(cols)


def standard_errors(R, rss, n_rows):
    """Scores have covariance sigma^2 (M^T M)^{-1} = sigma^2 R^{-1} R^{-T}, so the standard error
    of score i is sigma times the length of row i of R^{-1}; sigma^2 is estimated as rss/(T - p)."""
    p = R.shape[0]
    sigma2 = rss / (n_rows - p)
    Rinv = upper_inverse(R)
    return np.sqrt(sigma2 * (Rinv ** 2).sum(1))


def flag_houses(k, se=None, ratio=FLAG_RATIO, z=FLAG_Z):
    """The flag rule, fixed before testing: k_i > ratio x median(k), and (if se is given)
    (k_i - median) / se_i > z. Returns the indices of flagged houses."""
    med = np.median(k)
    hit = k / med > ratio
    if se is not None:
        hit &= (k - med) / se > z
    return np.where(hit)[0]


def column_norms(M):
    return np.sqrt((M ** 2).sum(0))


def numerical_rank(R, n_rows):
    """Columns whose |R_jj| is above rounding level. A drop below p means some house's column is
    a combination of earlier ones, so its score is undefined (concept 2)."""
    d = np.abs(np.diag(R))
    return int((d > n_rows * np.finfo(float).eps * d.max()).sum())


def extreme_singular_values(R, norms, iters=200, seed=0):
    """Largest and smallest singular values of M with unit-length columns, and the right singular
    vector of the smallest, without a library SVD.

    If M = QR, then the scaled matrix M D^{-1} = Q (R D^{-1}), so its singular values are those of
    Rs = R D^{-1}, and they are the square roots of the eigenvalues of Rs^T Rs.
      largest:  power iteration, x <- Rs^T Rs x
      smallest: inverse iteration, solve Rs^T Rs x_new = x by one forward and one back substitution
    """
    Rs = R / norms
    rng = np.random.default_rng(seed)
    x = rng.normal(size=R.shape[0]); x /= np.sqrt(x @ x)
    for _ in range(iters):
        y = Rs.T @ (Rs @ x)
        y /= np.sqrt(y @ y)
        done = np.abs(np.abs(y @ x) - 1) < 1e-12        # direction stopped changing
        x = y
        if done:
            break
    y = Rs @ x
    s_max = np.sqrt(y @ y)
    v = rng.normal(size=R.shape[0]); v /= np.sqrt(v @ v)
    for _ in range(iters):
        w = back_substitute(Rs, forward_substitute(Rs.T, v))
        w /= np.sqrt(w @ w)
        done = np.abs(np.abs(w @ v) - 1) < 1e-12
        v = w
        if done:
            break
    y = Rs @ v
    s_min = np.sqrt(y @ y)
    return s_max, s_min, v


def find_twins(R, norms, n_houses, threshold=0.05, share=0.3):
    """SVD warning (concept 6). If the smallest singular value of the column-scaled M is below
    `threshold`, some combination of houses almost cancels: M v ~ 0. The houses with large entries
    in v cannot be told apart; only their combined score is reliable.
    Returns (houses, s_min, condition number)."""
    s_max, s_min, v = extreme_singular_values(R, norms)
    houses = []
    if s_min < threshold:
        weights = np.abs(v[:n_houses])
        houses = [int(i) for i in np.where(weights > share * weights.max())[0]]
    return houses, s_min, s_max / s_min


class StreetFit:
    """Everything the detector says about one street."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


def fit_street(meters, transformer, loss_column=False, use_confidence=True, check_twins=False):
    """Solve M k = t by our QR, then apply the flag rule and the checks.
    Returns a StreetFit with: k (all coefficients), scores (one per house), se, flagged, residual,
    misfit (std(r)/mean(t)), orthogonality (max |M^T r| relative), fixed_loss, and optional twins."""
    meters = np.asarray(meters, dtype=float)
    T, H = meters.shape
    M = design_matrix(meters, loss_column)
    fit = lstsq(M, transformer)
    se = standard_errors(fit.R, fit.rss, T)
    scores = fit.k[:H]
    flagged = flag_houses(scores, se[:H] if use_confidence else None)
    r = fit.residual
    norms = column_norms(M)
    ortho = np.max(np.abs(M.T @ r) / (norms * np.sqrt(r @ r)))
    out = StreetFit(k=fit.k, scores=scores, se=se[:H], flagged=flagged, residual=r,
                    misfit=float(np.std(r) / np.mean(transformer)), orthogonality=float(ortho),
                    fixed_loss=float(fit.k[H]), M=M, R=fit.R, rank=numerical_rank(fit.R, T), n_cols=M.shape[1])
    if check_twins:
        out.twins, out.s_min, out.cond = find_twins(fit.R, norms, H)
    return out
