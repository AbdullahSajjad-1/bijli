"""Experiment 6: the plan's main results table. Transformer only, 200 streets per row, 3 thieves.
Both models: [m, 1] (version 1) and [m, 1, S^2] (version 2, with the loss column).
Score rule: k_i > 1.15 x median(k). Full rule adds (k_i - median) / se_i > 3 (confidence)."""
import sys
import numpy as np
from multiprocessing import Pool
from common import pick_street, steal, measure, fit


def job(args):
    mode, days = args; rng = np.random.default_rng(1); agg = np.zeros((2, 2, 4)); frm = np.zeros((2, 2))
    for _ in range(200):
        u, a, pool, _t = pick_street(rng, days, need_ac=(mode == 'ac_bypass'))
        th, true, mc, framed = steal(rng, u, a, pool, mode)
        tot, m = measure(rng, true, mc); T, H = u.shape; S = m.sum(1); t = set(th); fr = set(framed)
        for mi, M in enumerate((np.c_[m, np.ones(T)], np.c_[m, np.ones(T), S ** 2 / S.mean()])):
            k, r, se = fit(M, tot); kk = k[:H]; med = np.median(kk)
            for ri, flag in enumerate((set(np.where(kk / med > 1.15)[0]),
                                       set(np.where((kk / med > 1.15) & ((kk - med) / se[:H] > 3))[0]))):
                agg[mi, ri] += [len(flag & t), len(t), len(flag - t - fr), H - len(t | fr)]
                frm[mi, ri] += len(flag & fr)
    return mode, days, agg, frm, len(fr) if mode == 'mimic' else 0


if __name__ == '__main__':
    jobs = [(md, 30) for md in ('nobody', 'scaled', 'ac_bypass', 'constant', 'mimic')] + \
           [(md, d) for md in ('nobody', 'scaled') for d in (7, 90)]
    with Pool(2) as p:
        for mode, days, agg, frm, _ in p.imap(job, jobs):
            cells = []
            for mi, name in enumerate(('[m,1]', '[m,1,S^2]')):
                for ri, rule in enumerate(('score', 'score+conf')):
                    c, n, hf, nh = agg[mi, ri]
                    s = f'{name} {rule}: caught {c:.0f}/{n:.0f} honest {100*hf/nh:.2f}%'
                    if mode == 'mimic': s += f' framed {frm[mi, ri]:.0f}'
                    cells.append(s)
            print(f'{mode:9s} {days:2d}d | ' + ' | '.join(cells), flush=True)
