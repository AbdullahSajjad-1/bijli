"""Experiment 2: can a steady (kunda) theft or a neighbour-shaped theft be caught once the model knows
more? Two additions are tested:
  (a) an alarm on the intercept: an intercept well above its honest range means energy is leaving the
      line without passing any meter (the transformer's no-load loss L0 is known from its nameplate);
  (b) protected segment meters: the street is split into G segments, each with its own meter, so every
      segment gets its own equation set (G = 1 is the transformer alone).
Scores k are reported for the plan's model [m, 1] and for [m, 1, S^2], where S^2 absorbs the
load-squared part of line loss. Alarm thresholds are calibrated on different streets (seed 2) from
the ones scored (seed 1): 99th percentile of honest segments."""
import numpy as np
from common import pick_street, steal, measure, lossy, fit

MODES = ('nobody', 'scaled', 'ac_bypass', 'constant', 'mimic')
GS = (1, 2, 4, 8)


def design(m, quad):
    S = m.sum(1); cols = [m, np.ones(len(m))]
    if quad:
        cols.append(S ** 2 / S.mean())
    return np.column_stack(cols)


def segments(aux, true, m, tot, L0nom, groups):
    """Per segment: intercept excess (share of segment load) from [m,1]; scores from both models."""
    H = m.shape[1]; k_lin = np.zeros(H); k_quad = np.zeros(H); seg = []
    for g in groups:
        z = tot if len(groups) == 1 else lossy(aux, true[:, g].sum(1))
        base = L0nom if len(groups) == 1 else 0.0
        kl, _, _ = fit(design(m[:, g], False), z); kq, _, _ = fit(design(m[:, g], True), z)
        k_lin[g] = kl[:len(g)]; k_quad[g] = kq[:len(g)]
        seg.append(((kl[len(g)] - base) / z.mean(), set(g)))
    return k_lin, k_quad, seg


def street_runs(seed, mode, n=200, size=None):
    rng = np.random.default_rng(seed); out = []
    for s in range(n):
        u, a, pool, _ = pick_street(rng, 30, need_ac=(mode == 'ac_bypass'), thieves=1 if size else 3)
        if size:                                    # one steady thief of a fixed share of street load
            th, true, mc, framed = steal(rng, u, a, pool, 'nobody')
            i = rng.choice(pool); th = np.array([i]); true[:, i] += size * u.sum(1).mean()
        else:
            th, true, mc, framed = steal(rng, u, a, pool, mode)
        tot, m = measure(rng, true, mc)
        aux = np.random.default_rng([seed, s, MODES.index(mode), int(1000 * (size or 0))])
        L0 = .01 * true.sum(1).mean(); tot = tot + L0
        L0nom = L0 * (1 + aux.uniform(-.2, .2))
        perm = aux.permutation(u.shape[1])
        rec = {'H': u.shape[1], 'th': set(th), 'framed': framed, 'thief_of': dict(zip(framed, th)), 'G': {}}
        for G in GS:
            groups = np.array_split(perm, G)
            rec['G'][G] = segments(aux, true, m, tot, L0nom, groups) + (groups,)
        out.append(rec)
    return out


runs = {(sd, md): street_runs(sd, md) for sd in (1, 2) for md in MODES}
thr = {}
for G in GS:
    cal = np.array([e for md in MODES if md != 'constant' for r in runs[(2, md)] for e, _ in r['G'][G][2]])
    thr[G] = (np.quantile(cal, .005), np.quantile(cal, .995))

print('Experiment 2a: steady (kunda) theft, 3 thieves, alarm when a segment intercept leaves its honest range')
for G in GS:
    lo, hi = thr[G]; hit = n_th = fa = n_cl = cand = allin = 0
    for r in runs[(1, 'constant')]:
        lit = set()
        for e, g in r['G'][G][2]:
            has = bool(g & r['th']); on = e > hi
            if on: lit |= g
            hit += has and on; n_th += has; fa += (not has) and on; n_cl += not has
        cand += len(lit); allin += r['th'] <= lit
    other = {md: np.mean([any(e > hi for e, _ in r['G'][G][2]) for r in runs[(1, md)]]) for md in MODES if md != 'constant'}
    homes = np.mean([r['H'] for r in runs[(1, 'constant')]])
    print(f'  G={G}: honest intercept range {100*lo:+.1f}% to {100*hi:+.1f}% of segment load; thief segments lit {hit}/{n_th} ({100*hit/n_th:.0f}%),'
          f' clean segments lit {fa}/{n_cl}; all thieves inside lit segments on {allin}/200 streets; suspects {cand/200:.1f} of {homes:.1f} homes')
    print('        false alarm on streets with no steady theft: ' + ', '.join(f'{md} {100*v:.1f}%' for md, v in other.items()))

print('Experiment 2b: one steady thief of a fixed size; share of streets where its segment lights up (thresholds from 2a)')
for size in (.005, .01, .02, .03, .05):
    rr = street_runs(1, 'constant', size=size)
    cells = []
    for G in GS:
        lo, hi = thr[G]
        cells.append(f'G={G} {100*np.mean([any(e > hi and (g & r["th"]) for e, g in r["G"][G][2]) for r in rr]):5.1f}%')
    print(f'  theft = {100*size:3.1f}% of street load: ' + '  '.join(cells))

print('Experiment 2c: the score test (k_i > 1.15 x median) with segment meters, for both models')
for md in ('nobody', 'scaled', 'ac_bypass', 'mimic'):
    for G in GS:
        cells = []
        for which, name in ((0, '[m,1]'), (1, '[m,1,S^2]')):
            c = n_t = hf = n_h = fo = n_o = fs = n_s = 0
            for r in runs[(1, md)]:
                kk = r['G'][G][which]; flag = set(np.where(kk / np.median(kk) > 1.15)[0]); fr = set(r['framed'])
                c += len(flag & r['th']); n_t += len(r['th']); hf += len(flag - r['th'] - fr); n_h += r['H'] - len(r['th'] | fr)
                grp = {i: gi for gi, g in enumerate(r['G'][G][3]) for i in g}
                for j in fr:
                    if grp[j] == grp[r['thief_of'][j]]: fs += j in flag; n_s += 1
                    else: fo += j in flag; n_o += 1
            cell = f'{name} caught {c}/{n_t}, honest {100*hf/n_h:.2f}%'
            if md == 'mimic':
                cell += f', framed: other seg {fo}/{n_o} same seg {fs}/{n_s}'
            cells.append(cell)
        print(f'  {md:9s} G={G}: ' + ' | '.join(cells))
