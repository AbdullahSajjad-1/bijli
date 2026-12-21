"""Rerun the plan's experiments with our own code (own QR everywhere, no np.linalg).

    python3 experiments.py table          main results table (plan section 6), about 30 s
    python3 experiments.py blindspots     four theft shapes, the FWL identity, detectability
    python3 experiments.py conditioning   QR against the normal equations, exact and noisy data
    python3 experiments.py steady         steady-theft alarm with computed loss and segment meters
    python3 experiments.py framing        why AC theft flags honest homes
    python3 experiments.py grid           IEEE 14-bus stealthy attack
    python3 experiments.py segments       the score test with protected segment meters (block least squares)
    python3 experiments.py limits         SVD twin warning and the perfect crime on 200 streets
    python3 experiments.py all

Each run prints its table and saves it to results/<name>.txt. The random draws match
verification/bijli_chor, so 'table' and 'blindspots' print the same numbers as exp6 and exp1.
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

from linalg_core import lstsq, normal_equations, RankDeficientError
from simulate import make_street, pick_street, steal, measure
from diagnostics import design_matrix, standard_errors, flag_houses, extreme_singular_values, fit_street
from simulate import plant
from blindspots import unexplained_parts, predicted_rise, residual_change
from defences import recover_supply, split_segments, unexplained_share
import grid_act

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
STREETS = 200


class Report:
    """Print and keep every line, then save them to results/<name>.txt."""

    def __init__(self, name):
        self.name, self.lines = name, []

    def __call__(self, line=''):
        print(line, flush=True)
        self.lines.append(line)

    def save(self):
        os.makedirs(RESULTS, exist_ok=True)
        with open(os.path.join(RESULTS, self.name + '.txt'), 'w') as f:
            f.write('\n'.join(self.lines) + '\n')


# ---------------------------------------------------------------------------------------------
# Main results table (verification exp6)
# ---------------------------------------------------------------------------------------------

def _table_job(args):
    theft, days = args
    rng = np.random.default_rng(1)
    agg = np.zeros((2, 2, 4)); framed_hits = np.zeros((2, 2))
    for _ in range(STREETS):
        st = make_street(rng, theft, days)
        H = st.H; thieves = set(st.thieves.tolist()); fr = set(int(j) for j in st.framed)
        for mi, loss_column in enumerate((False, True)):
            M = design_matrix(st.meters, loss_column)
            fit = lstsq(M, st.transformer)
            se = standard_errors(fit.R, fit.rss, st.T)
            k = fit.k[:H]
            for ri, conf in enumerate((None, se[:H])):
                flag = set(flag_houses(k, conf).tolist())
                agg[mi, ri] += [len(flag & thieves), len(thieves), len(flag - thieves - fr), H - len(thieves | fr)]
                framed_hits[mi, ri] += len(flag & fr)
    return theft, days, agg, framed_hits


def table():
    out = Report('table')
    out('Main results table: transformer only, 200 streets per row, 3 thieves, own QR')
    out('[m,1] = version 1 model; [m,1,S^2] = with the loss column. score = 1.15 x median rule; '
        'score+conf adds (k - median)/se > 3')
    jobs = [(t, 30) for t in ('none', 'scaled', 'ac_bypass', 'constant', 'mimic')] + \
           [(t, d) for t in ('none', 'scaled') for d in (7, 90)]
    with Pool(2) as pool:
        for theft, days, agg, fh in pool.imap(_table_job, jobs):
            cells = []
            for mi, name in enumerate(('[m,1]', '[m,1,S^2]')):
                for ri, rule in enumerate(('score', 'score+conf')):
                    c, n, hf, nh = agg[mi, ri]
                    cell = f'{name} {rule}: caught {c:.0f}/{n:.0f} honest {100*hf/nh:.2f}%'
                    if theft == 'mimic':
                        cell += f' framed {fh[mi, ri]:.0f}'
                    cells.append(cell)
            out(f"{'nobody' if theft == 'none' else theft:9s} {days:2d}d | " + ' | '.join(cells))
    out.save()


# ---------------------------------------------------------------------------------------------
# Blind spots and the Frisch-Waugh-Lovell identity (verification exp1)
# ---------------------------------------------------------------------------------------------

def _blind_job(theft):
    rng = np.random.default_rng(1)
    agg = np.zeros(8); worst = 0.0; curve = []
    for _ in range(STREETS):
        u, a, pool, slots, homes = pick_street(rng, 30, need_ac=(theft == 'ac_bypass'))
        th, true, m_clean, framed, victims = steal(rng, u, a, pool, theft)
        T, H = u.shape
        state = rng.bit_generator.state
        tot, m = measure(rng, true, m_clean)
        rng.bit_generator.state = state                  # same noise, but nobody hides anything
        tot0, _ = measure(rng, m_clean, m_clean)
        M = design_matrix(m)
        f, f0 = lstsq(M, tot), lstsq(M, tot0)
        h = tot - tot0                                   # energy the transformer sees but no meter records
        q = unexplained_parts(M, f.R)
        dk = predicted_rise(q, h)
        worst = max(worst, np.abs((f.k - f0.k) - dk).max(), np.abs((f.residual - f0.residual) - residual_change(M, f.R, h)).max())
        k = f.k[:H]; med = np.median(k)
        flag = set(flag_houses(k).tolist()); t = set(th.tolist())
        agg += [len(flag & t), len(t), len(flag - t), H - len(t), len(flag & set(framed)), len(set(framed)),
                np.std(f.residual) / tot.mean(), 1]
        for i in th:
            curve.append((THEFT_SHAPES.index(theft), dk[i] / med, int(i in flag)))
    return theft, agg, worst, curve


THEFT_SHAPES = ('scaled', 'ac_bypass', 'constant', 'mimic')


def blindspots():
    out = Report('blindspots')
    out('Blind spots: 30 days, 200 streets, 3 thieves each, score rule, own QR')
    curve = []; worst = 0.0
    with Pool(2) as pool:
        for theft, q, w, c in pool.imap(_blind_job, THEFT_SHAPES):
            out(f'  {theft:10s} caught {q[0]:.0f}/{q[1]:.0f}  honest flagged {q[2]:.0f}/{q[3]:.0f} ({100*q[2]/q[3]:.2f}%)'
                f'  framed neighbour flagged {q[4]:.0f}/{q[5]:.0f}  mean misfit {100*q[6]/q[7]:.2f}%')
            worst = max(worst, w); curve += c
    C = np.array(curve)[:, 1:]
    np.save(os.path.join(RESULTS, 'curve.npy'), np.array(curve))     # shape, predicted rise rho, caught: for Figure 2
    out(f'Largest error in dk = q_i^T h / |q_i|^2 and dr = (I - P) h over {4 * STREETS} streets: {worst:.1e}')
    out(f'Rule "caught if rho > 0.15" agrees with the real flag rule for {100*np.mean((C[:, 0] > .15) == C[:, 1]):.1f}% '
        f'of {len(C)} thieves')
    out.save()


# ---------------------------------------------------------------------------------------------
# Conditioning (verification exp4 and exp7)
# ---------------------------------------------------------------------------------------------

def conditioning():
    out = Report('conditioning')
    rng = np.random.default_rng(7)
    u, a, pool, slots, homes = pick_street(rng, 30)
    T, H = u.shape
    k_true = 1 + 0.04 + rng.uniform(0, .5, H + 1) * (rng.random(H + 1) < .1)
    out(f'Conditioning: one real 30-day street ({H} homes). House 0 is blended into a copy of house 1:')
    out('  column_0 = (1 - e) home_1 + e home_0. Normal equations solved with our own Cholesky.')
    out('  exact data (rounding error only)          | 1% noise, median of 20 draws')
    out(f'  {"e":>7s} {"cond(M)":>8s} {"own QR":>9s} {"normal eq":>12s} | {"k0: QR":>8s} {"k0: NE":>8s} {"k0+k1: QR":>10s}')
    rel = lambda k: np.sqrt(((k - k_true) ** 2).sum() / (k_true ** 2).sum())
    pair = k_true[0] + k_true[1]
    table_rows = []
    for e in (1, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7):
        m = u.copy(); m[:, 0] = (1 - e) * u[:, 1] + e * u[:, 0]
        M = design_matrix(m); z0 = M @ k_true
        fit0 = lstsq(M, z0); e_qr = rel(fit0.k)
        s_max, s_min, _ = extreme_singular_values(fit0.R, np.ones(M.shape[1]), iters=2000)   # own SVD, unscaled M
        cond = s_max / s_min
        try:
            ne = rel(normal_equations(M, z0)); e_ne = f'{ne:12.1e}'
        except RankDeficientError:
            ne = np.inf; e_ne = '  breaks down'
        rows = []
        for d in range(20):
            z = z0 * (1 + np.random.default_rng([7, d]).normal(0, .01, T))
            kq = lstsq(M, z).k
            try:
                kn = normal_equations(M, z); ne0 = abs(kn[0] - k_true[0]) / k_true[0]
            except RankDeficientError:
                ne0 = np.inf
            rows.append([abs(kq[0] - k_true[0]) / k_true[0], ne0, abs(kq[0] + kq[1] - pair) / pair])
        q = np.median(rows, 0)
        table_rows.append([e, cond, e_qr, ne, *q])
        out(f'  {e:7.0e} {cond:8.1e} {e_qr:9.1e} {e_ne} | {q[0]:8.1e} {q[1]:8.1e} {q[2]:10.1e}')
    out('Read: on exact data QR keeps ~8 more digits. With noise, house 0 alone is lost by any method once the')
    out('two homes are ~99% alike; the pair\'s combined score stays accurate. Twins need the SVD warning.')
    np.save(os.path.join(RESULTS, 'conditioning.npy'), np.array(table_rows))   # for Figure 3
    out.save()


# ---------------------------------------------------------------------------------------------
# Steady-theft alarm with computed loss and segment meters (verification exp2d and exp8)
# ---------------------------------------------------------------------------------------------

def _segment_shares(seed, size, err, G):
    """One steady thief per street; for each segment, (unexplained share, thief inside?)."""
    rng = np.random.default_rng(seed); out = []
    for s in range(STREETS):
        u, a, pool, slots, homes = pick_street(rng, 30, thieves=1)
        th, true, mc, _, _ = steal(rng, u, a, pool, 'none')
        i = rng.choice(pool); true[:, i] += size * u.sum(1).mean()
        aux = np.random.default_rng([seed, s, int(1e4 * size), int(100 * err), G])
        m = mc * (1 + aux.normal(0, .01, mc.shape))
        groups = split_segments(aux, u.shape[1], G)
        ex = []
        for g in groups:
            S = true[:, g].sum(1)
            z = S * (1 + .04 * S / S.mean()) * (1 + aux.normal(0, .01, len(S)))   # protected segment meter
            supply = recover_supply(z, .04 * (1 + aux.uniform(-err, err)))       # loss law known to +-err
            ex.append((unexplained_share(m[:, g], supply), i in g))
        out.append(ex)
    return out


def _steady_job(args):
    err, G = args
    cal = [e for ex in _segment_shares(2, 0.0, err, G) for e, _ in ex]
    hi = float(np.quantile(cal, .995))
    honest = _segment_shares(1, 0.0, err, G)
    fa_seg = np.mean([e > hi for ex in honest for e, _ in ex])
    fa_street = np.mean([any(e > hi for e, _ in ex) for ex in honest])
    found = []
    for size in (.005, .01, .02, .03):
        rr = _segment_shares(1, size, err, G)
        found.append(np.mean([any(e > hi and has for e, has in ex) for ex in rr]))
    return err, G, hi, found, fa_seg, fa_street


def steady():
    out = Report('steady')
    out('Steady-theft alarm: one steady thief per street, loss law known to within +-err, own QR per segment')
    out('Threshold: 99.5th percentile of honest segments on separate calibration streets')
    with Pool(2) as pool:
        for err, G, hi, found, fa_seg, fa_street in pool.imap(_steady_job, [(e, g) for e in (.10, .25) for g in (1, 8)]):
            cells = ' | '.join(f'{100*s:.1f}%: found {100*f:5.1f}%' for s, f in zip((.005, .01, .02, .03), found))
            out(f'  err +-{100*err:.0f}% G={G}: {cells} | false alarms: {100*fa_seg:.1f}% of segments, '
                f'{100*fa_street:.1f}% of streets')
    out.save()


# ---------------------------------------------------------------------------------------------
# Why AC theft flags honest homes (verification exp9)
# ---------------------------------------------------------------------------------------------

def framing():
    out = Report('framing')
    rng = np.random.default_rng(1); rows = []
    for _ in range(STREETS):
        u, a, pool, slots, homes = pick_street(rng, 30, need_ac=True)
        th, true, mc, _, _ = steal(rng, u, a, pool, 'ac_bypass')
        T, H = u.shape
        state = rng.bit_generator.state; tot, m = measure(rng, true, mc); rng.bit_generator.state = state
        tot0, _ = measure(rng, mc, mc)
        M = design_matrix(m); f = lstsq(M, tot); k = f.k[:H]; med = np.median(k)
        dk = predicted_rise(unexplained_parts(M, f.R), tot - tot0)
        flag = set(flag_houses(k).tolist())
        for j in np.setdiff1d(np.arange(H), th):
            rows.append((dk[j] / med, j in flag))
    R = np.array(rows); fl = R[:, 1] == 1
    out(f'AC bypass, 30 days, 200 streets: {len(R)} honest homes, {100*fl.mean():.2f}% wrongly flagged')
    out(f'  pushed up by more than 5% by the stolen AC load: {100*np.mean(R[fl, 0] > .05):.0f}% of the wrongly flagged, '
        f'{100*np.mean(R[~fl, 0] > .05):.0f}% of the rest')
    out(f'  median push: flagged {100*np.median(R[fl, 0]):+.1f}%, not flagged {100*np.median(R[~fl, 0]):+.1f}%')
    out.save()


def grid():
    out = Report('grid')
    o = grid_act.run()
    out(f"IEEE 14-bus: {o['measurements']} meters, {o['states']} angles, threshold {o['threshold']:.1f} (chi-squared 99%, {o['dof']} dof)")
    out(f"  clean J = {o['J_clean']:.2f} | one meter tampered J = {o['J_naive']:.1f} | stealthy a = Hc J = {o['J_stealth']:.2f} "
        f"({o['meters_changed']} meters changed) | |(I - K)H| = {o['hat_check']:.1e}")
    out.save()


# ---------------------------------------------------------------------------------------------
# The score test with protected segment meters (verification exp2c)
# ---------------------------------------------------------------------------------------------

SEG_MODES = ('nobody', 'scaled', 'ac_bypass', 'constant', 'mimic')     # the order fixes each street's extra draws
GS = (1, 2, 4, 8)


def _segments_job(mode):
    """Per G and per model ([m,1], [m,1,S^2]): caught, thieves, honest flagged, honest, and for a copied
    neighbour on another / the same segment: flagged, count."""
    seed = 1
    rng = np.random.default_rng(seed)
    acc = {G: np.zeros((2, 8)) for G in GS}
    for s in range(STREETS):
        u, a, pool, slots, homes = pick_street(rng, 30, need_ac=(mode == 'ac_bypass'))
        th, true, mc, framed, _ = steal(rng, u, a, pool, mode)
        tot, m = measure(rng, true, mc)
        H = u.shape[1]
        aux = np.random.default_rng([seed, s, SEG_MODES.index(mode), 0])
        tot = tot + .01 * true.sum(1).mean()          # fixed no-load loss on the transformer
        aux.uniform(-.2, .2)                          # its nameplate error: unused here, drawn to keep the stream aligned
        perm = aux.permutation(H)
        thieves, fr = set(th.tolist()), set(int(j) for j in framed)
        thief_of = dict(zip((int(j) for j in framed), th.tolist()))
        for G in GS:
            groups = np.array_split(perm, G)
            seg = {int(i): gi for gi, g in enumerate(groups) for i in g}
            k = np.zeros((2, H))
            for g in groups:
                S = true[:, g].sum(1)
                z = tot if G == 1 else S * (1 + .04 * S / S.mean()) * (1 + aux.normal(0, .01, len(S)))
                for which in (0, 1):                  # block least squares: each segment solved on its own
                    k[which, g] = lstsq(design_matrix(m[:, g], bool(which)), z).k[:len(g)]
            for which in (0, 1):
                flag = set(np.where(k[which] / np.median(k[which]) > 1.15)[0].tolist())
                row = [len(flag & thieves), len(thieves), len(flag - thieves - fr), H - len(thieves | fr), 0, 0, 0, 0]
                for j in fr:
                    same = seg[j] == seg[thief_of[j]]
                    row[6 if same else 4] += j in flag
                    row[7 if same else 5] += 1
                acc[G][which] += row
    return mode, acc


def segments():
    out = Report('segments')
    out('The score test (k_i > 1.15 x median) with G protected segment meters, block least squares, own QR')
    out('200 streets, 3 thieves each, 30 days. G = 1 is the transformer alone.')
    with Pool(2) as pool:
        for mode, acc in pool.imap(_segments_job, ('nobody', 'scaled', 'ac_bypass', 'mimic')):
            for G in GS:
                cells = []
                for which, name in ((0, '[m,1]'), (1, '[m,1,S^2]')):
                    c, n_t, hf, n_h, fo, n_o, fs, n_s = acc[G][which]
                    cell = f'{name} caught {c:.0f}/{n_t:.0f}, honest {100*hf/n_h:.2f}%'
                    if mode == 'mimic':
                        cell += f', framed: other seg {fo:.0f}/{n_o:.0f} same seg {fs:.0f}/{n_s:.0f}'
                    cells.append(cell)
                out(f'  {mode:9s} G={G}: ' + ' | '.join(cells))
    out.save()


# ---------------------------------------------------------------------------------------------
# Limits: the SVD twin warning and the perfect crime
# ---------------------------------------------------------------------------------------------

def limits():
    out = Report('limits')
    rng = np.random.default_rng(3)
    exact = included = false_warn = 0; worst_k = worst_c = 0.0; s_twin, s_plain = [], []
    for _ in range(STREETS):
        u, a, pool, slots, homes = pick_street(rng, 30)
        H = u.shape[1]
        t0, m0 = measure(rng, u, u)                                   # an ordinary honest street
        f0 = fit_street(m0, t0, check_twins=True)
        false_warn += bool(f0.twins); s_plain.append(f0.s_min)
        i, j = (int(v) for v in rng.choice(H, 2, replace=False))      # house j becomes a 99.9% copy of house i
        u2 = u.copy(); u2[:, j] = .999 * u[:, i] + .001 * u[:, j]
        t2, m2 = measure(rng, u2, u2)
        f2 = fit_street(m2, t2, check_twins=True)
        exact += set(f2.twins) == {i, j}; included += {i, j} <= set(f2.twins); s_twin.append(f2.s_min)
        thief, nb = (int(v) for v in rng.choice(H, 2, replace=False))  # perfect crime: 40% of use moved
        true, clean = plant(u, a, 'shift', thief, nb, .4)
        ex = lstsq(design_matrix(clean), true.sum(1))
        worst_k = max(worst_k, np.abs(ex.k[:H] - 1).max()); worst_c = max(worst_c, abs(ex.k[H]))
    out(f'Limits: {STREETS} real 30-day streets, own QR, own SVD (inverse iteration on R), 1% meter noise')
    out(f'  SVD twin warning (smallest singular value of the column-scaled M below 0.05):')
    out(f'    planted pair (one house a 99.9% copy of another): named exactly {exact}/{STREETS}, '
        f'pair inside the warning {included}/{STREETS}; median s_min {np.median(s_twin):.4f}')
    out(f'    ordinary streets: warning raised on {false_warn}/{STREETS}; median s_min {np.median(s_plain):.3f}, '
        f'smallest {min(s_plain):.3f}')
    out(f'  Perfect crime (40% of one house\'s use moved onto a neighbour\'s meter, exact data):')
    out(f'    largest |k_i - 1| = {worst_k:.1e}, largest |fixed-loss term| = {worst_c:.1e}: nobody can be flagged')
    out.save()


EXPERIMENTS = {'table': table, 'blindspots': blindspots, 'conditioning': conditioning, 'steady': steady,
               'framing': framing, 'grid': grid, 'segments': segments, 'limits': limits}

if __name__ == '__main__':
    names = sys.argv[1:] or ['all']
    if names == ['all']:
        names = list(EXPERIMENTS)
    for name in names:
        if name not in EXPERIMENTS:
            sys.exit(f'unknown experiment {name!r}; choose from {", ".join(EXPERIMENTS)} or all')
        EXPERIMENTS[name]()
