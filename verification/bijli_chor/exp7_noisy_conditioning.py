"""Experiment 7: does QR's advantage over the normal equations survive real noise?
Same blend as experiment 4 (house 0 slowly becomes a copy of house 1), but now the transformer
reading has the simulation's 1% noise, with 20 noise draws per step. Reported, as medians:
  - relative error in house 0's own score k0, for our QR and for the normal equations;
  - the standard error of k0, sigma * |row 0 of R^-1|: the error that the noise itself causes, whatever
    the method (it measures how ill-posed the problem is, not how good the algorithm is);
  - relative error in the pair's combined score k0 + k1, which stays well determined."""
import numpy as np
from common import pick_street


def householder_lstsq(M, z):          # same 20-line QR as experiment 4
    R = np.array(M, float); c = np.array(z, float); m, n = R.shape
    for j in range(n):
        x = R[j:, j]; nx = np.sqrt(x @ x)
        v = x.copy(); v[0] += nx if x[0] >= 0 else -nx; v /= np.sqrt(v @ v)
        R[j:, j:] -= 2 * np.outer(v, v @ R[j:, j:]); c[j:] -= 2 * v * (v @ c[j:])
    k = np.zeros(n)
    for i in range(n - 1, -1, -1):
        k[i] = (c[i] - R[i, i + 1:n] @ k[i + 1:]) / R[i, i]
    return k, np.triu(R[:n, :n])


rng = np.random.default_rng(7)
u, a, pool, _ = pick_street(rng, 30)                      # the same street as experiment 4
T, H = u.shape
k_true = 1 + 0.04 + rng.uniform(0, .5, H + 1) * (rng.random(H + 1) < .1)
print(f'Experiment 7: one real 30-day street ({H} homes), 1% noise on the transformer reading, 20 draws per row (medians)')
print(f'  {"e":>7s} {"cond(M)":>9s} | {"k0: own QR":>11s} {"normal eq":>10s} {"std error":>10s} | {"k0+k1: own QR":>13s} {"normal eq":>10s}')
for e in (1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
    m = u.copy(); m[:, 0] = (1 - e) * u[:, 1] + e * u[:, 0]
    M = np.c_[m, np.ones(T)]; z0 = M @ k_true
    s = np.linalg.svd(M, compute_uv=False)
    _, R = householder_lstsq(M, z0)
    Rinv = np.linalg.solve(R, np.eye(H + 1))
    sigma = .01 * np.sqrt(np.mean(z0 ** 2))
    best = sigma * np.linalg.norm(Rinv[0]) / k_true[0]
    rows = []
    for d in range(20):
        z = z0 * (1 + np.random.default_rng([7, d]).normal(0, .01, T))
        kq, _ = householder_lstsq(M, z); kn = np.linalg.solve(M.T @ M, M.T @ z)
        pair = k_true[0] + k_true[1]
        rows.append([abs(kq[0] - k_true[0]) / k_true[0], abs(kn[0] - k_true[0]) / k_true[0],
                     abs(kq[0] + kq[1] - pair) / pair, abs(kn[0] + kn[1] - pair) / pair])
    q = np.median(rows, 0)
    print(f'  {e:7.0e} {s[0]/s[-1]:9.1e} | {q[0]:11.1e} {q[1]:10.1e} {best:10.1e} | {q[2]:13.1e} {q[3]:10.1e}')
print('  Read: with noise, k0 is lost by ANY method once the twins are ~99% alike: both errors are the size of the standard error.')
print('  The pair k0 + k1 stays as accurate as for distinct homes. The normal equations add rounding error on top only at the extreme.')
