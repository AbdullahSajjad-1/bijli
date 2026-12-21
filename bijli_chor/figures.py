"""The report's figures, drawn from this code and its saved results. Needs matplotlib.

    python3 experiments.py blindspots conditioning steady     # writes the results the figures read (about 1 min)
    python3 figures.py                                         # writes figures/fig1 ... fig4

Figure 1 is computed here, on the demo street (seed 2026), with the same calls as app.py.
Figures 2 to 4 read results/curve.npy, results/conditioning.npy and results/steady.txt.
"""
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scenarios import DemoStreet, detect

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, OUT = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')
BLUE, ORANGE, AQUA, CRITICAL = '#257de0', '#f47230', '#00b894', '#dc3c3d'
INK, MUTED, GRID, SHADE = '#191919', '#666666', '#e3e3e3', '#f3f4f6'
FLAG_PCT = 15
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 200})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)
    print('wrote figures/' + name)


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n."""
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def house_number(name):
    digits = re.sub(r'\D', '', name)
    return int(digits) if digits else 0


# ---------------------------------------------------------------------------------------------
# Figure 1: three thieves on one real street
# ---------------------------------------------------------------------------------------------

def three_thieves():
    S = DemoStreet(2026, 8)
    thief = S.default_thief
    nb = S.neighbour_elsewhere(thief)
    cases = [('scaled', None, 0.4, 'Slowed meter (shows 60% of real use)'),
             ('constant', None, 1.0, f'Steady kunda load ({S.mean_use(thief):.2f} kW, day and night)'),
             ('mimic', nb, 0.5, f'Hidden load shaped like {S.names[nb]}\'s usage')]
    order = np.argsort([house_number(n) for n in S.names], kind='stable')
    x = np.arange(S.H)
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 7.6), sharex=True)
    for ax, (theft, neighbour, strength, title), letter in zip(axes, cases, 'abc'):
        o = detect(S, theft, thief, neighbour, strength, check_twins=False)
        med = np.median(o.fit.scores)
        val = (100 * (o.fit.scores / med - 1))[order]
        se = (100 * o.fit.se[:S.H] / med)[order]
        flagged = set(o.fit.flagged.tolist())
        role = {thief: 'thief'} | ({neighbour: 'neighbour'} if neighbour is not None else {})
        colours = [ORANGE if role.get(i) == 'thief' else AQUA if role.get(i) == 'neighbour' else BLUE for i in order]
        ax.bar(x, val, width=.72, color=colours, zorder=2)
        ax.vlines(x, val - 2 * se, val + 2 * se, color=MUTED, lw=.7, zorder=3)
        ax.axhline(FLAG_PCT, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.axhline(0, color=MUTED, lw=.8, zorder=1)
        span = max(np.abs(val).max(), FLAG_PCT)
        for xi, i in enumerate(order):
            top = max(val[xi], 0) + 2 * se[xi]
            if i in flagged:
                ax.plot(xi, top + .07 * span, marker='v', ms=6, color=CRITICAL, zorder=4)
            if i in role:
                ax.text(xi, top + .17 * span, role[i], ha='center', va='bottom', fontsize=8.5, color=INK, fontweight='bold')
        ax.set_ylim(min(val.min() - 2 * se.max(), -10) - 3, max(val.max() + 2 * se.max(), FLAG_PCT) + .32 * span)
        ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
        caught = thief in flagged
        framed = neighbour is not None and neighbour in flagged
        verdict = ('thief caught' if caught else 'thief not caught') + ('; neighbour wrongly flagged' if framed else '')
        ax.set_title(f'({letter}) {title}: {verdict}', loc='left', fontsize=9.5, color=INK)
    axes[1].set_ylabel('Score above the street median (%)')
    axes[-1].set_xticks(x); axes[-1].set_xticklabels([S.names[i].replace('House', 'H') for i in order], rotation=90, fontsize=6.5)
    axes[-1].set_xlim(-.8, S.H - .2)
    handles = [Patch(color=BLUE, label='Honest house'), Patch(color=ORANGE, label='Thief'),
               Patch(color=AQUA, label='Copied neighbour'),
               Line2D([], [], color=CRITICAL, marker='v', ls='', ms=6, label='Flagged by the rule'),
               Line2D([], [], color=MUTED, lw=.7, label='\u00b12 standard errors'),
               Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 3)), label='Flag line: 15% above the median')]
    fig.legend(handles=handles, loc='upper left', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.01, .962),
               handlelength=1.6, columnspacing=1.4)
    fig.suptitle('One street, three thieves: what the scores can and cannot see', x=.01, ha='left',
                 fontsize=11, color=INK, fontweight='bold')
    fig.text(.01, .008, f'{S.H} real PRECON homes, {S.start:%d %b} to {S.end:%d %b %Y}, {S.T:,} half-hours; thief '
             f'{S.names[thief]}. Same street and calls as the app (street 2026).', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, .02, 1, .945))
    fig.subplots_adjust(top=.865)
    save(fig, 'fig1_three_thieves.png')


# ---------------------------------------------------------------------------------------------
# Figure 2: who gets caught is decided by one projection
# ---------------------------------------------------------------------------------------------

def detectability():
    C = np.load(os.path.join(RESULTS, 'curve.npy'))        # theft shape, predicted rise rho, caught
    rho, caught = C[:, 1], C[:, 2]
    edges = np.array([-.10, 0, .05, .10, .15, .20, .25, .30, .40, .60, 2.5])
    x, y, lo, hi = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        s = (rho >= a) & (rho < b)
        if s.sum() < 10:
            continue
        k = caught[s].sum(); l, h = wilson(k, s.sum())
        x.append(np.median(rho[s])); y.append(k / s.sum()); lo.append(l); hi.append(h)
    x, y, lo, hi = map(np.array, (x, y, lo, hi))
    agree = 100 * np.mean((rho > .15) == (caught == 1))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axvspan(-.1, .05, color=SHADE, lw=0)
    ax.axvline(.15, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.errorbar(x, 100 * y, yerr=[100 * (y - lo), 100 * (hi - y)], color=BLUE, lw=2, marker='o', ms=6, capsize=0, elinewidth=1)
    ax.set_xlim(-.1, 1.0); ax.set_ylim(-3, 103); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel(r'Predicted score rise  $\rho_i = (q_i^{\mathsf{T}} h \,/\, \Vert q_i \Vert^2)\,/\,\mathrm{median}(k)$')
    ax.set_ylabel('Thieves caught (%)')
    ax.text(-.085, 60, 'Every steady and\nneighbour-shaped\ntheft lands here', fontsize=8.5, color=MUTED, va='center')
    ax.text(.165, 8, 'flag threshold 0.15', fontsize=8.5, color=MUTED)
    ax.set_title('One projection decides who is caught, for every kind of theft', loc='left', fontsize=11,
                 color=INK, fontweight='bold')
    fig.text(.01, .01, f'{len(C):,} simulated thieves on real PRECON homes (4 theft shapes x 600). Bars: 95% interval.\n'
             f'"Caught if \u03c1 > 0.15" gives the same answer as the real flag rule for {agree:.1f}% of them.',
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, 'fig2_detectability.png')


# ---------------------------------------------------------------------------------------------
# Figure 3: QR against the normal equations
# ---------------------------------------------------------------------------------------------

def conditioning():
    D = np.load(os.path.join(RESULTS, 'conditioning.npy'))  # e, cond, QR, NE | k0 QR, k0 NE, pair QR
    cond = D[:, 1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 3.4), sharey=True)
    ax.loglog(cond, D[:, 3], color=ORANGE, lw=2, marker='o', ms=4)
    ax.loglog(cond, D[:, 2], color=BLUE, lw=2, marker='o', ms=4)
    ax.text(3e3, 3e-5, 'normal\nequations', color=INK, fontsize=8.5, ha='right', va='center')
    ax.text(1e5, 1e-14, 'own QR', color=INK, fontsize=8.5, ha='center', va='top')
    ax.set_title('(a) Exact data: rounding error only', loc='left', fontsize=9, color=INK)
    bx.loglog(cond, D[:, 5], color=ORANGE, lw=3.5, marker='o', ms=5)
    bx.loglog(cond, D[:, 4], color=BLUE, lw=1.6, marker='o', ms=3.5)
    bx.loglog(cond, D[:, 6], color=AQUA, lw=2, marker='o', ms=4)
    bx.text(2e3, 2e1, 'house 0 alone:\nQR and normal eq.\nboth wrong', color=INK, fontsize=8.5, ha='center', va='bottom')
    bx.text(3e4, 3e-3, 'the pair, $k_0 + k_1$:\nstill accurate', color=INK, fontsize=8.5, ha='center', va='top')
    bx.set_title('(b) With 1% meter noise', loc='left', fontsize=9, color=INK)
    for z in (ax, bx):
        z.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
        z.grid(color=GRID, lw=.8, which='major'); z.set_axisbelow(True); z.set_ylim(1e-16, 1e7)
        z.set_xticks([1e2, 1e4, 1e6, 1e8])
    ax.text(1.1e2, 2.5, '100% error', fontsize=8, color=MUTED)
    ax.set_ylabel('Relative error')
    handles = [Line2D([], [], color=BLUE, lw=2, marker='o', ms=4, label='own QR'),
               Line2D([], [], color=ORANGE, lw=2, marker='o', ms=4, label='normal equations (own Cholesky)'),
               Line2D([], [], color=AQUA, lw=2, marker='o', ms=4, label='pair score, QR')]
    fig.legend(handles=handles, loc='upper left', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.01, .925))
    fig.supxlabel('Condition number \u03ba(M) as house 0 becomes a copy of house 1 (own SVD)', fontsize=9.5, color=INK, y=.075)
    fig.suptitle('QR wins on rounding error; noise sets the real limit', x=.01, ha='left', fontsize=11, color=INK,
                 fontweight='bold')
    fig.text(.01, .01, 'One real 30-day street. (b) medians of 20 noise draws; the two lines for house 0 overlap until '
             'the last point.', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, .06, 1, .9))
    fig.subplots_adjust(top=.76)
    save(fig, 'fig3_conditioning.png')


# ---------------------------------------------------------------------------------------------
# Figure 4: steady theft becomes visible with computed loss and segment meters
# ---------------------------------------------------------------------------------------------

def steady():
    text = open(os.path.join(RESULTS, 'steady.txt')).read()
    sizes = np.array([.5, 1, 2, 3])

    def found(err, G):
        line = re.search(rf'err \+-{err}% G={G}:.*', text).group(0)
        return [float(v) for v in re.findall(r'found\s+([\d.]+)%', line)]

    def false_alarm(err, G):
        line = re.search(rf'err \+-{err}% G={G}:.*', text).group(0)
        return re.search(r'([\d.]+)% of streets', line).group(1)

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(sizes, found(25, 1), color=BLUE, lw=2, ls=(0, (4, 2)), marker='o', ms=5, mfc='white')
    ax.plot(sizes, found(10, 1), color=BLUE, lw=2, marker='o', ms=5)
    ax.plot(sizes, found(10, 8), color=AQUA, lw=2, marker='o', ms=5)
    ax.text(1.06, found(10, 1)[1] - 4, 'transformer only,\nloss known to 10%', color=INK, fontsize=8.5, va='top')
    ax.text(1.55, found(25, 1)[1] + 6, 'transformer only,\nloss known to 25%', color=INK, fontsize=8.5, va='top')
    ax.text(.5, 104, '8 segment meters, loss known to 10% or 25% (lines overlap)', color=INK, fontsize=8.5, va='bottom')
    ax.set_xlabel('Size of one steady (kunda) theft, % of street load'); ax.set_ylabel('Streets where it is found (%)')
    ax.set_ylim(-3, 113); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xticks(sizes)
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_title('Steady theft is found once loss is computed and segments are metered', loc='left', fontsize=11,
                 color=INK, fontweight='bold')
    fig.text(.01, .01, f'200 streets per point; alarm thresholds set on separate honest streets. Honest streets with any '
             f'false alarm (loss known to 10%):\n{false_alarm(10, 1)}% with 1 meter, {false_alarm(10, 8)}% with 8. '
             f'For comparison, the score test alone catches 8 of 600 steady thieves.', fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, .07, 1, 1))
    save(fig, 'fig4_steady_theft.png')


if __name__ == '__main__':
    three_thieves()
    detectability()
    conditioning()
    steady()
