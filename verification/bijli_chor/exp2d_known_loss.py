"""Experiment 2d: the steady-theft alarm when technical loss is computed from line data instead of
estimated by the regression. The meter reading z = S (1 + c S / mean S) is inverted with a loss
coefficient that is off by up to +-e, then [m, 1] is fitted to the recovered S. One steady thief."""
import numpy as np
from common import pick_street, steal, fit

def recover(z, c):
    # solve c/zbar * S^2 + S - z = 0 for S, with zbar approximated by the mean reading
    s0 = z.mean() / (1 + c)
    return (-1 + np.sqrt(1 + 4 * (c / s0) * z)) / (2 * c / s0)

def runs(seed, size, err, G, n=200):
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

print('Experiment 2d: one steady thief; loss law known to within +-err; threshold = 99.5th percentile of honest segments (seed 2)')
for err in (.10, .25):
    for G in (1, 8):
        cal = [e for ex in runs(2, 0.0, err, G) for e, _ in ex]; hi = np.quantile(cal, .995); lo = np.quantile(cal, .005)
        cells = []
        for size in (.005, .01, .02, .03):
            rr = runs(1, size, err, G)
            det = np.mean([any(e > hi and has for e, has in ex) for ex in rr])
            fa = np.mean([e > hi for ex in rr for e, has in ex if not has]) if G > 1 else float('nan')
            cells.append(f'{100*size:.1f}%: found {100*det:5.1f}%' + (f' (clean segs lit {100*fa:.1f}%)' if G > 1 else ''))
        print(f'  err +-{100*err:.0f}% G={G}: honest range {100*lo:+.2f}% to {100*hi:+.2f}% | ' + ' | '.join(cells))
