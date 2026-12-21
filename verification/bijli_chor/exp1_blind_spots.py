"""Experiment 1: reproduce the blind-spot table, check the Frisch-Waugh-Lovell identity exactly,
and test whether one number (the predicted score rise) explains who gets caught across all theft shapes."""
import numpy as np
from common import pick_street, steal, measure, fit, q_columns

MODES = ('scaled', 'ac_bypass', 'constant', 'mimic')
rows, curve, ident = [], [], []
for mode in MODES:
    rng = np.random.default_rng(1)
    agg = np.zeros(8)
    for _ in range(200):
        u, a, pool, _t = pick_street(rng, 30, need_ac=(mode == 'ac_bypass'))
        th, true, m_clean, framed = steal(rng, u, a, pool, mode)
        T, H = u.shape
        # The counterfactual transformer reading without any theft uses the SAME noise draws
        state = rng.bit_generator.state
        tot, m = measure(rng, true, m_clean)
        rng.bit_generator.state = state
        # Reference street: every home uses exactly what its meter shows (same noise draws).
        # Then h = tot - tot0 is the energy the transformer sees but no meter records.
        tot0, m0 = measure(rng, m_clean, m_clean)
        assert np.allclose(m, m0)
        M = np.c_[m, np.ones(T)]
        k, r, se = fit(M, tot)
        k0, r0, _ = fit(M, tot0)
        h = tot - tot0                                     # hidden energy as the transformer sees it
        q = q_columns(M)
        dk_pred = (q * h[:, None]).sum(0) / (q ** 2).sum(0)
        ident.append(np.max(np.abs((k - k0) - dk_pred)))
        P_h = M @ np.linalg.lstsq(M, h, rcond=None)[0]
        ident.append(np.max(np.abs((r - r0) - (h - P_h))))
        kk = k[:H]; med = np.median(kk)
        flag = set(np.where(kk / med > 1.15)[0]); t = set(th)
        agg += [len(flag & t), len(t), len(flag - t), H - len(t), len(flag & set(framed)), len(set(framed)),
                np.std(r) / tot.mean(), 1]
        for i in th:                                        # per thief: predicted rise and alignment
            hi = h                                          # total hidden energy, other thieves included
            cos = q[:, i] @ hi / (np.linalg.norm(q[:, i]) * np.linalg.norm(hi) + 1e-300)
            curve.append((MODES.index(mode), dk_pred[i] / med, cos, int(i in flag)))
    rows.append((mode, agg))

print('Experiment 1a: blind spots, 30 days, 200 streets, 3 thieves each')
for mode, q in rows:
    print(f'  {mode:10s} caught {q[0]:.0f}/{q[1]:.0f}  honest flagged {q[2]:.0f}/{q[3]:.0f} ({100*q[2]/q[3]:.2f}%)'
          f'  framed neighbour flagged {q[4]:.0f}/{q[5]:.0f}  mean misfit {100*q[6]/q[7]:.2f}%')
print(f'Experiment 1b: largest error in dk = q_i^T h / ||q_i||^2 and dr = (I-P)h over {len(ident)//2} streets: {max(ident):.1e}')

C = np.array(curve)
np.save('results/curve.npy', C)
print('Experiment 1c: catch rate against the predicted score rise rho = dk_i / median(k), all four theft shapes pooled')
edges = [-np.inf, 0, .05, .10, .13, .16, .20, .30, np.inf]
for lo, hi in zip(edges[:-1], edges[1:]):
    s = (C[:, 1] >= lo) & (C[:, 1] < hi)
    if s.sum():
        by = ' '.join(f'{m[:5]}={int(((C[:,0]==j)&s).sum())}' for j, m in enumerate(MODES))
        print(f'  rho in [{lo:6.2f}, {hi:5.2f}): caught {int(C[s,3].sum()):4d}/{int(s.sum()):4d} = {100*C[s,3].mean():5.1f}%   ({by})')
print('Experiment 1d: catch rate against cos(angle between hidden energy h and q_i)')
for lo, hi in zip([-1, 0, .2, .4, .6, .8], [0, .2, .4, .6, .8, 1.01]):
    s = (C[:, 2] >= lo) & (C[:, 2] < hi)
    if s.sum():
        print(f'  cos in [{lo:4.1f}, {hi:4.1f}): caught {int(C[s,3].sum()):4d}/{int(s.sum()):4d} = {100*C[s,3].mean():5.1f}%')
pred = C[:, 1] > .15
print(f'  rule "caught if rho > 0.15" agrees with the real flag rule for {100*np.mean(pred == C[:,3]):.1f}% of {len(C)} thieves')
