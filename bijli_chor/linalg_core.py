"""Our own linear algebra: Householder QR, triangular solves, least squares (concepts 3, 4 and 5).

Nothing in this file calls np.linalg. NumPy is used only for arrays, dot products and outer
products, so every factorisation and solve below can be explained line by line.

Main entry point:
    fit = lstsq(M, t)      # fit.k solves min ||M k - t||, fit.R is the triangular factor
"""
import numpy as np

EPS = np.finfo(float).eps


class RankDeficientError(ValueError):
    """Raised when a column of M is (numerically) a combination of the columns before it."""


# ---------------------------------------------------------------------------------------------
# Householder QR
# ---------------------------------------------------------------------------------------------

def householder_qr(M):
    """Factor M (m x n, m >= n) as M = Q R without ever forming Q.

    For each column j, a reflection H_j = I - 2 v v^T (with |v| = 1) maps the part of column j
    on and below the diagonal onto a multiple of e_1, which zeroes every entry below the diagonal.
    H_j is symmetric and orthogonal (H_j^T H_j = I), so lengths and angles are preserved.

    Returns (V, R):
        V: list of the n unit vectors v_j; v_j acts on rows j..m-1. Q^T = H_{n-1} ... H_1 H_0.
        R: n x n upper triangular.
    """
    A = np.array(M, dtype=float)              # work on a copy; it becomes R
    m, n = A.shape
    if m < n:
        raise ValueError(f'need at least as many rows as columns, got {m} x {n}')
    V = []
    for j in range(n):
        x = A[j:, j]
        norm_x = np.sqrt(x @ x)
        if norm_x == 0.0:                     # column already zero below the diagonal: no reflection
            V.append(np.zeros(m - j))
            continue
        v = x.copy()
        v[0] += norm_x if x[0] >= 0 else -norm_x   # add with the same sign: avoids cancellation
        v /= np.sqrt(v @ v)
        A[j:, j:] -= 2.0 * np.outer(v, v @ A[j:, j:])
        V.append(v)
    return V, np.triu(A[:n, :n])


def apply_qt(V, b):
    """Compute Q^T b by applying the stored reflections in order. b may be a vector or a matrix."""
    c = np.array(b, dtype=float)
    for j, v in enumerate(V):
        if c.ndim == 1:
            c[j:] -= 2.0 * v * (v @ c[j:])
        else:
            c[j:] -= 2.0 * np.outer(v, v @ c[j:])
    return c


def apply_q(V, y):
    """Compute Q y by applying the reflections in reverse order (each H_j is its own inverse)."""
    c = np.array(y, dtype=float)
    for j in range(len(V) - 1, -1, -1):
        v = V[j]
        if c.ndim == 1:
            c[j:] -= 2.0 * v * (v @ c[j:])
        else:
            c[j:] -= 2.0 * np.outer(v, v @ c[j:])
    return c


def thin_q(V, m):
    """The m x n matrix Q with orthonormal columns. Only needed for tests and small examples."""
    n = len(V)
    E = np.zeros((m, n))
    E[np.arange(n), np.arange(n)] = 1.0
    return apply_q(V, E)


# ---------------------------------------------------------------------------------------------
# Triangular solves
# ---------------------------------------------------------------------------------------------

def back_substitute(R, c):
    """Solve R x = c for upper triangular R, from the last row up. c may be a vector or a matrix."""
    n = R.shape[0]
    c = np.asarray(c, dtype=float)
    x = np.zeros_like(c)
    for i in range(n - 1, -1, -1):
        if R[i, i] == 0.0:
            raise RankDeficientError(f'zero on the diagonal of R at column {i}')
        x[i] = (c[i] - R[i, i + 1:] @ x[i + 1:]) / R[i, i]
    return x


def forward_substitute(L, c):
    """Solve L x = c for lower triangular L, from the first row down."""
    n = L.shape[0]
    c = np.asarray(c, dtype=float)
    x = np.zeros_like(c)
    for i in range(n):
        if L[i, i] == 0.0:
            raise RankDeficientError(f'zero on the diagonal at row {i}')
        x[i] = (c[i] - L[i, :i] @ x[:i]) / L[i, i]
    return x


def upper_inverse(R):
    """R^{-1} for upper triangular R: back substitution on each column of the identity."""
    return back_substitute(R, np.eye(R.shape[0]))


# ---------------------------------------------------------------------------------------------
# Least squares
# ---------------------------------------------------------------------------------------------

class Fit:
    """Result of a least squares solve. Attributes:
    k         the solution (one entry per column of M)
    R, V      the QR factorisation of M (R upper triangular, V the Householder vectors)
    residual  r = t - M k, which is perpendicular to every column of M
    rss       |r|^2, also equal to the sum of squares of the last m - n entries of Q^T t
    """

    def __init__(self, k, R, V, residual, rss):
        self.k, self.R, self.V, self.residual, self.rss = k, R, V, residual, rss


def lstsq(M, t, rank_tol=None):
    """Least squares by Householder QR: min ||M k - t||.

    M = QR and Q is orthogonal, so ||M k - t|| = ||R k - (Q^T t)[:n]|| combined with the last
    m - n entries of Q^T t, which k cannot change. Solve R k = (Q^T t)[:n] by back substitution.
    """
    M = np.asarray(M, dtype=float)
    m, n = M.shape
    V, R = householder_qr(M)
    d = np.abs(np.diag(R))
    tol = rank_tol if rank_tol is not None else max(m, n) * EPS * d.max()
    weak = np.where(d <= tol)[0]
    if len(weak):
        raise RankDeficientError(f'column {weak[0]} is a combination of earlier columns (|R_jj| = {d[weak[0]]:.1e})')
    c = apply_qt(V, t)
    k = back_substitute(R, c[:n])
    residual = np.asarray(t, dtype=float) - M @ k
    return Fit(k, R, V, residual, float(c[n:] @ c[n:]))


# ---------------------------------------------------------------------------------------------
# The normal equations, kept only to compare against (concept 5)
# ---------------------------------------------------------------------------------------------

def cholesky(A):
    """A = L L^T for symmetric positive definite A. Fails if rounding has made A indefinite."""
    n = A.shape[0]
    L = np.zeros_like(A, dtype=float)
    for j in range(n):
        d = A[j, j] - L[j, :j] @ L[j, :j]
        if d <= 0.0:
            raise RankDeficientError(f'M^T M is not positive definite in floating point (pivot {j})')
        L[j, j] = np.sqrt(d)
        L[j + 1:, j] = (A[j + 1:, j] - L[j + 1:, :j] @ L[j, :j]) / L[j, j]
    return L


def normal_equations(M, t):
    """Solve M^T M k = M^T t with our own Cholesky. Squares the condition number, so it loses
    about twice as many digits as QR. Raises RankDeficientError when M^T M breaks down."""
    M = np.asarray(M, dtype=float)
    L = cholesky(M.T @ M)
    return back_substitute(L.T, forward_substitute(L, M.T @ np.asarray(t, dtype=float)))
