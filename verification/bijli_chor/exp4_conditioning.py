"""Experiment 4 (the plan's concept 5): QR against the normal equations as two homes become alike.
Own Householder QR (no np.linalg inside). Exact data z = M k_true, so all error is rounding error."""
import numpy as np
from common import pick_street


def householder_lstsq(M, z):
    R = np.array(M, float); c = np.array(z, float); m, n = R.shape
    for j in range(n):
        x = R[j:, j]; nx = np.sqrt(x @ x)
        if nx == 0:
            continue
        v = x.copy(); v[0] += nx if x[0] >= 0 else -nx
        v /= np.sqrt(v @ v)
        R[j:, j:] -= 2 * np.outer(v, v @ R[j:, j:])
        c[j:] -= 2 * v * (v @ c[j:])
    k = np.zeros(n)
    for i in range(n - 1, -1, -1):
        k[i] = (c[i] - R[i, i + 1:n] @ k[i + 1:]) / R[i, i]
    return k, R[:n, :n]


rng = np.random.default_rng(7)
u, a, pool, _ = pick_street(rng, 30)
T, H = u.shape
k_true = 1 + 0.04 + rng.uniform(0, .5, H + 1) * (rng.random(H + 1) < .1)
i, j = 0, 1
print(f'Experiment 4: one real 30-day street ({H} homes, {T} half-hours). Home 0 is blended towards home 1:')
print('  column_0 = (1 - e) * home_1 + e * home_0. Relative error in k, exact data.')
print(f'  {"e":>8s} {"cond(M)":>10s} {"cond(MtM)":>10s} {"own QR":>10s} {"normal eq":>10s} {"numpy lstsq":>11s}')
for e in (1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    m = u.copy(); m[:, i] = (1 - e) * u[:, j] + e * u[:, i]
    M = np.c_[m, np.ones(T)]; z = M @ k_true
    kq, R = householder_lstsq(M, z)
    kn = np.linalg.solve(M.T @ M, M.T @ z)
    kl = np.linalg.lstsq(M, z, rcond=None)[0]
    err = lambda k: np.linalg.norm(k - k_true) / np.linalg.norm(k_true)
    s = np.linalg.svd(M, compute_uv=False)
    print(f'  {e:8.0e} {s[0]/s[-1]:10.1e} {(s[0]/s[-1])**2:10.1e} {err(kq):10.1e} {err(kn):10.1e} {err(kl):11.1e}')
M = np.c_[u, np.ones(T)]
kq, R = householder_lstsq(M, M @ k_true)
print(f'  check on the unblended street: own QR vs numpy lstsq max difference {np.max(np.abs(kq - np.linalg.lstsq(M, M @ k_true, rcond=None)[0])):.1e};'
      f' |R^T R - M^T M| / |M^T M| = {np.linalg.norm(R.T @ R - M.T @ M) / np.linalg.norm(M.T @ M):.1e}')
