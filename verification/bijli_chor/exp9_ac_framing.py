"""Experiment 9: under AC bypass, 8.95% of honest homes are wrongly flagged (1.02% with no theft).
Are they noise, or are they framed by the stolen AC load, as the Frisch-Waugh-Lovell formula predicts?
For every honest home j: its predicted score rise dk_j = q_j^T h / |q_j|^2 from the thieves' hidden load h."""
import numpy as np
from common import pick_street, steal, measure, fit, q_columns

rng = np.random.default_rng(1); rows = []
for _ in range(200):                      # the same 200 streets as experiment 1 (ac_bypass)
    u, a, pool, _t = pick_street(rng, 30, need_ac=True)
    th, true, mc, _ = steal(rng, u, a, pool, 'ac_bypass')
    T, H = u.shape
    st = rng.bit_generator.state; tot, m = measure(rng, true, mc); rng.bit_generator.state = st
    tot0, _ = measure(rng, mc, mc)
    M = np.c_[m, np.ones(T)]; k = fit(M, tot)[0][:H]; med = np.median(k)
    h = tot - tot0; q = q_columns(M); dk = (q * h[:, None]).sum(0) / (q ** 2).sum(0)
    acs = a.mean(0) / u.mean(0)
    for j in np.setdiff1d(np.arange(H), th):
        rows.append((acs[j], dk[j] / med, k[j] / med > 1.15))
R = np.array(rows); fl = R[:, 2] == 1
print(f'Experiment 9: AC bypass, 30 days, 200 streets. Honest homes {len(R)}, wrongly flagged {100*fl.mean():.2f}%')
print(f'  wrongly flagged honest homes whose score the stolen AC pushed up by more than 5% of the median: {100*np.mean(R[fl,1] > .05):.0f}%')
print(f'  same share among honest homes that were NOT flagged: {100*np.mean(R[~fl,1] > .05):.0f}%')
print(f'  median push: flagged {100*np.median(R[fl,1]):+.1f}%, not flagged {100*np.median(R[~fl,1]):+.1f}%')
for lo, hi in ((0, .05), (.05, .15), (.15, .3), (.3, .5), (.5, 1.01)):
    s = (R[:, 0] >= lo) & (R[:, 0] < hi)
    print(f'  homes whose own AC share is {lo:.2f}-{hi:.2f}: n={int(s.sum()):5d}, wrongly flagged {100*R[s,2].mean():5.1f}%')
