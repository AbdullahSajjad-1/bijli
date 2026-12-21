"""Experiment 8: experiment 2d reports false alarms per SEGMENT. A utility cares about streets:
how many theft-free streets raise at least one alarm? Same draws and thresholds as experiment 2d."""
import numpy as np
from common import pick_street, steal, fit


def recover(z, c):                       # copied from exp2d_known_loss.py
    s0 = z.mean() / (1 + c)
    return (-1 + np.sqrt(1 + 4 * (c / s0) * z)) / (2 * c / s0)


def runs(seed, size, err, G, n=200):     # copied from exp2d_known_loss.py, identical random draws
    rng = np.random.default_rng(seed); out = []
    for s in range(n):
        u, a, pool, _ = pick_street(rng, 30, thieves=1)
        th, true, mc, _ = steal(rng, u, a, pool, 'nobody')
        i = rng.choice(pool); true[:, i] += size * u.sum(1).mean()
        aux = np.random.default_rng([seed, s, int(1e4 * size), int(100 * err), G])
        m = mc * (1 + aux.normal(0, .01, mc.shape)); groups = np.array_split(aux.permutation(u.shape[1]), G)
        ex = []
        for g in groups:
            S = true[:, g].sum(1); z = S * (1 + .04 * S / S.mean()) * (1 + aux.normal(0, .01, len(S)))
            Sh = recover(z, .04 * (1 + aux.uniform(-err, err)))
            k = fit(np.c_[m[:, g], np.ones(len(S))], Sh)[0]
            ex.append((k[len(g)] / Sh.mean(), i in g))
        out.append(ex)
    return out


print('Experiment 8: theft-free streets (size 0), loss law known to within +-err, thresholds from seed-2 honest streets')
for err in (.10, .25):
    for G in (1, 8):
        cal = [e for ex in runs(2, 0.0, err, G) for e, _ in ex]; hi = np.quantile(cal, .995)
        honest = runs(1, 0.0, err, G)
        seg = np.mean([e > hi for ex in honest for e, _ in ex])
        street = np.mean([any(e > hi for e, _ in ex) for ex in honest])
        print(f'  err +-{int(100*err)}% G={G}: segments alarmed {100*seg:4.1f}%   streets with at least one alarm {100*street:4.1f}%')
