"""Experiment 5: why the regression cannot estimate fixed loss and a steady theft well.
The intercept is the predicted transformer reading at zero metered load, an extrapolation far from
the data. Its variance factor [(M^T M)^-1]_cc grows when a load-squared column is added, because
that column is nearly a combination of the constant and the meter columns (collinearity)."""
import numpy as np
from common import pick_street

rng = np.random.default_rng(3); rows = []
for _ in range(100):
    u, a, pool, _t = pick_street(rng, 30); T, H = u.shape; S = u.sum(1)
    out = []
    for M in (np.c_[u, np.ones(T)], np.c_[u, np.ones(T), S ** 2 / S.mean()]):
        Mn = M / np.linalg.norm(M, axis=0)                       # unit columns, so numbers compare
        G = np.linalg.inv(Mn.T @ Mn); sv = np.linalg.svd(Mn, compute_uv=False)
        out += [G[H, H], sv[0] / sv[-1]]
    # how much of the constant column the other columns explain (R^2 of 1 on the rest)
    others = np.c_[u, S ** 2 / S.mean()]; fitc = others @ np.linalg.lstsq(others, np.ones(T), rcond=None)[0]
    out.append(1 - np.sum((1 - fitc) ** 2) / T)
    rows.append(out)
R = np.median(np.array(rows), 0)
print('Experiment 5: 100 real 30-day streets, unit-length columns, medians')
print(f'  [m, 1]      : intercept variance factor {R[0]:8.1f}   cond {R[1]:7.1f}')
print(f'  [m, 1, S^2] : intercept variance factor {R[2]:8.1f}   cond {R[3]:7.1f}')
print(f'  the meter and S^2 columns together reproduce the constant column with R^2 = {R[4]:.3f}')
