"""Experiment 3: why did 90 days give more wrongful flags than 30 days in the prototype?
Hypothesis: line loss grows with load, and load swings between seasons, so an honest home's
score is not one constant over 90 days. Tested by changing one thing at a time."""
import numpy as np
from common import pick_street, steal, fit


def run(seed, days, mode, loss_kind, model):
    rng = np.random.default_rng(seed); ch = ct = hf = nh = 0; spread = []
    for _ in range(200):
        u, a, pool, rows = pick_street(rng, days)
        th, true, mc, _ = steal(rng, u, a, pool, mode)
        T, H = u.shape; tot = true.sum(1)
        tot = tot * ((1 + .04 * tot / tot.mean()) if loss_kind == 'grows with load' else 1.04) * (1 + rng.normal(0, .01, T))
        m = mc * (1 + rng.normal(0, .01, mc.shape))
        if model == 'one score':
            k = fit(np.c_[m, np.ones(T)], tot)[0][:H]; ratio = k / np.median(k)
        elif model == 'one score + S^2':
            S = m.sum(1); k = fit(np.c_[m, np.ones(T), S ** 2 / S.mean()], tot)[0][:H]; ratio = k / np.median(k)
        else:   # a score per 30-day block, averaged
            blocks = np.array_split(np.arange(T), max(1, days // 30)); rs = []
            for b in blocks:
                k = np.linalg.lstsq(np.c_[m[b], np.ones(len(b))], tot[b], rcond=None)[0][:H]   # a home can be idle for a month
                rs.append(k / np.median(k))
            ratio = np.mean(rs, 0)
        flag = set(np.where(ratio > 1.15)[0]); t = set(th)
        ch += len(flag & t); ct += len(t); hf += len(flag - t); nh += H - len(t)
        spread.append(np.std(np.delete(ratio, list(t))))
    return ch, ct, hf, nh, np.median(spread)


print('Experiment 3: 200 streets per row; "spread" = median std of honest homes\' score/median')
for mode in ('nobody', 'scaled'):
    for loss_kind, model in (('grows with load', 'one score'), ('flat 4%', 'one score'),
                             ('grows with load', 'one score + S^2'), ('grows with load', 'score per month')):
        cells = []
        for days in (30, 90):
            ch, ct, hf, nh, sp = run(1, days, mode, loss_kind, model)
            cells.append(f'{days}d: caught {ch}/{ct}, honest flagged {100*hf/nh:.2f}%, spread {sp:.3f}')
        print(f'  {mode:7s} loss {loss_kind:15s} model {model:16s} | ' + ' | '.join(cells))
