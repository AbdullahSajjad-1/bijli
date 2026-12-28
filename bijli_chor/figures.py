"""The report's figures, drawn from this code and its saved results. Needs matplotlib.

    python3 experiments.py blindspots conditioning steady     # writes the results the figures read (about 1 min)
    python3 figures.py                                         # writes figures/fig2 ... fig5 (PNG and SVG)

Figure 1 of the report is a screenshot of the app (figures/fig1_app.png). Figure 2 is computed here, on the demo
street (seed 2026), with the same calls as app.py. Figures 3 to 5 read results/curve.npy, results/steady.txt and
results/conditioning.npy. Titles and sources are in the report's captions.
"""
import glob
import logging
import os
import re

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scenarios import DemoStreet, detect

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS, OUT = os.path.join(HERE, 'results'), os.path.join(HERE, 'figures')
# Report colours, checked for colour-blind readers; labels on the marks repeat what the colours say.
BLUE, ORANGE, TEAL = '#4673b8', '#c2410c', '#0d9488'
INK, MUTED, GRID, SHADE = '#141b26', '#5f6877', '#e2e5ea', '#f3f4f6'
FLAG_PCT = 15
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)          # two weights are enough
for font in glob.glob(os.path.join(HERE, 'fonts', '*.ttf')):
    font_manager.fontManager.addfont(font)
plt.rcParams.update({'font.family': ['IBM Plex Sans Condensed', 'Arial', 'DejaVu Sans'], 'font.weight': 500, 'font.size': 9,
                     'axes.labelsize': 9, 'axes.labelweight': 500, 'axes.titlesize': 9, 'axes.titleweight': 600,
                     'axes.edgecolor': '#a3abb7', 'axes.labelcolor': INK, 'axes.linewidth': .8, 'text.color': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'mathtext.fontset': 'dejavusans',
                     'savefig.dpi': 300, 'svg.hashsalt': 'bijli-chor'})
DASH = (0, (6, 4))
RING = dict(markeredgecolor='white', markeredgewidth=1)          # keeps a dot readable where it crosses a line


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.png'))
    fig.savefig(os.path.join(OUT, name + '.svg'), metadata={'Date': None})
    plt.close(fig)
    print(f'wrote figures/{name}.png and .svg')


def wilson(k, n, z=1.96):
    """95% interval for a proportion k/n."""
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def house_number(name):
    digits = re.sub(r'\D', '', name)
    return int(digits) if digits else 0


# ---------------------------------------------------------------------------------------------
# Figure 2: three thieves on one real street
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
    fig, axes = plt.subplots(3, 1, figsize=(7.1, 4.05), sharex=True)
    for ax, (theft, neighbour, strength, title), letter in zip(axes, cases, 'abc'):
        o = detect(S, theft, thief, neighbour, strength, check_twins=False)
        med = np.median(o.fit.scores)
        val = (100 * (o.fit.scores / med - 1))[order]
        se = (100 * o.fit.se[:S.H] / med)[order]
        flagged = set(o.fit.flagged.tolist())
        role = {thief: 'thief'} | ({neighbour: 'neighbour'} if neighbour is not None else {})
        colours = [ORANGE if role.get(i) == 'thief' else TEAL if role.get(i) == 'neighbour' else BLUE for i in order]
        ax.bar(x, val, width=.72, color=colours, zorder=2)
        ax.vlines(x, val - 2 * se, val + 2 * se, color=MUTED, lw=.7, zorder=3)
        ax.axhline(FLAG_PCT, color=MUTED, lw=1.2, ls=DASH, zorder=2.5)
        ax.axhline(0, color=MUTED, lw=.8, zorder=1)
        span = max(np.abs(val).max(), FLAG_PCT)
        for xi, i in enumerate(order):
            top = max(val[xi], 0) + 2 * se[xi]
            if i in flagged:
                ax.plot(xi, top + .07 * span, marker='v', ms=6, color=INK, zorder=4)
            if i in role:
                ax.text(xi, top + .17 * span, role[i], ha='center', va='bottom', fontsize=8.5, color=INK, fontweight=600,
                        zorder=5, bbox=dict(facecolor='white', edgecolor='none', pad=.8))
        ax.set_ylim(min(val.min() - 2 * se.max(), -10) - 3, max(val.max() + 2 * se.max(), FLAG_PCT) + .32 * span)
        ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
        caught = thief in flagged
        framed = neighbour is not None and neighbour in flagged
        verdict = ('thief caught' if caught else 'thief not caught') + ('; neighbour wrongly flagged' if framed else '')
        ax.set_title(f'({letter}) {title}: {verdict}', loc='left', color=INK, pad=5)
    axes[1].set_ylabel('Score above the street median (%)')
    axes[-1].set_xticks(x); axes[-1].set_xticklabels([house_number(S.names[i]) for i in order], fontsize=7)
    for ax in axes:
        ax.tick_params(axis='x', length=0)
    axes[-1].set_xlabel('House number')
    axes[-1].set_xlim(-.8, S.H - .2)
    handles = [Patch(color=BLUE, label='Honest house'), Patch(color=ORANGE, label='Thief'),
               Patch(color=TEAL, label='Copied neighbour'),
               Line2D([], [], color=INK, marker='v', ls='', ms=6, label='Flagged by the rule'),
               Line2D([], [], color=MUTED, lw=.7, label='\u00b12 standard errors'),
               Line2D([], [], color=MUTED, lw=1.2, ls=DASH, label='Flag line, 15% above the median')]
    fig.legend(handles=handles, loc='upper left', ncol=6, frameon=False, fontsize=8, bbox_to_anchor=(.005, 1.0),
               handlelength=1.5, columnspacing=1.2, handletextpad=.5)
    fig.tight_layout(rect=(0, 0, 1, .945), h_pad=.6)
    save(fig, 'fig2_three_thieves')


# ---------------------------------------------------------------------------------------------
# Figure 3: who gets caught is decided by one projection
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
    fig, ax = plt.subplots(figsize=(7.1, 2.3))
    ax.axvspan(-.1, .05, color=SHADE, lw=0)
    ax.axvline(.15, color=MUTED, lw=1.2, ls=DASH)
    ax.errorbar(x, 100 * y, yerr=[100 * (y - lo), 100 * (hi - y)], color=BLUE, lw=2, marker='o', ms=7, capsize=0,
                elinewidth=1, **RING)
    ax.set_xlim(-.1, 1.0); ax.set_ylim(-3, 103); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    ax.set_xlabel('Predicted score rise \u03c1, as a multiple of the median score')
    ax.set_ylabel('Thieves caught (%)')
    ax.text(-.088, 55, 'every steady\nand neighbour-\nshaped theft\nlands here', fontsize=8, color=MUTED, va='center')
    ax.text(.162, 6, 'flag line, \u03c1 = 0.15', fontsize=8.5, color=MUTED)
    fig.tight_layout()
    print(f'  {len(C):,} thieves; "caught if rho > 0.15" agrees with the flag rule for {agree:.1f}%')
    save(fig, 'fig3_detectability')


# ---------------------------------------------------------------------------------------------
# Figure 5: QR against the normal equations
# ---------------------------------------------------------------------------------------------

def conditioning():
    D = np.load(os.path.join(RESULTS, 'conditioning.npy'))  # e, cond, QR, NE | k0 QR, k0 NE, pair QR
    cond = D[:, 1]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True)
    dot = dict(marker='o', ms=6, **RING)
    ax.loglog(cond, D[:, 3], color=ORANGE, lw=2, **dot)
    ax.loglog(cond, D[:, 2], color=BLUE, lw=2, **dot)
    ax.text(2.2e4, 3e-4, 'normal equations', fontsize=8.5, ha='right', va='center')
    ax.text(3e6, 1e-13, 'own QR', fontsize=8.5, ha='center', va='top')
    ax.set_title('(a) Exact data: rounding error only', loc='left')
    bx.loglog(cond, D[:, 5], color=ORANGE, lw=4.5, marker='o', ms=8, **RING)
    bx.loglog(cond, D[:, 4], color=BLUE, lw=1.6, marker='o', ms=4)
    bx.loglog(cond, D[:, 6], color=TEAL, lw=2, **dot)
    bx.text(7e1, 1e4, 'house 0 alone:\nboth methods wrong', fontsize=8.5, ha='left', va='center')
    bx.text(3e4, 1.5e-3, 'the pair, k0 + k1: still accurate', fontsize=8.5, ha='center', va='top')
    bx.set_title('(b) With 1% meter noise', loc='left')
    for z in (ax, bx):
        z.axhline(1, color=MUTED, lw=1.2, ls=DASH, zorder=1)
        z.grid(color=GRID, lw=.8, which='major'); z.set_axisbelow(True); z.set_ylim(1e-16, 1e7)
        z.set_xticks([1e2, 1e4, 1e6, 1e8]); z.tick_params(which='minor', length=0)
    ax.text(8e1, 3, '100% error', fontsize=8.5, color=MUTED)
    ax.set_ylabel('Relative error')
    handles = [Line2D([], [], color=BLUE, lw=2, marker='o', ms=5, label='Own QR'),
               Line2D([], [], color=ORANGE, lw=2, marker='o', ms=5, label='Normal equations (own Cholesky)'),
               Line2D([], [], color=TEAL, lw=2, marker='o', ms=5, label='Combined score of the pair, QR')]
    fig.legend(handles=handles, loc='upper left', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(.005, 1.0),
               handlelength=1.8, columnspacing=1.6)
    fig.supxlabel('Condition number \u03ba(M) as house 0 becomes a copy of house 1', fontsize=9, color=INK, y=.02)
    fig.tight_layout(rect=(0, -.04, 1, .93))
    save(fig, 'fig5_conditioning')


# ---------------------------------------------------------------------------------------------
# Figure 4: steady theft becomes visible with computed loss and segment meters
# ---------------------------------------------------------------------------------------------

def steady():
    text = open(os.path.join(RESULTS, 'steady.txt')).read()
    sizes = np.array([.5, 1, 2, 3])

    def found(err, G):
        line = re.search(rf'err \+-{err}% G={G}:.*', text).group(0)
        return [float(v) for v in re.findall(r'found\s+([\d.]+)%', line)]

    fig, ax = plt.subplots(figsize=(7.1, 2.3))
    ax.plot(sizes, found(25, 1), color=BLUE, lw=2, ls=(0, (3, 1.5)), marker='o', ms=7, **RING)
    ax.plot(sizes, found(10, 1), color=BLUE, lw=2, marker='o', ms=7, **RING)
    ax.plot(sizes, found(10, 8), color=TEAL, lw=2, marker='o', ms=7, **RING)
    ax.text(1.05, found(10, 1)[1] - 2, 'transformer only,\nloss known to 10%', fontsize=8.5, va='top')
    ax.text(1.52, found(25, 1)[1] + 8, 'transformer only,\nloss known to 25%', fontsize=8.5, va='top')
    ax.text(.5, 104, '8 segment meters, loss known to 10% or 25% (the lines overlap)', fontsize=8.5, va='bottom')
    ax.set_xlabel('Size of one steady theft (% of street load)'); ax.set_ylabel('Streets where it is found (%)')
    ax.set_ylim(-3, 116); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xticks(sizes); ax.set_xticklabels(['0.5', '1', '2', '3'])
    ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, 'fig4_steady_theft')


if __name__ == '__main__':
    three_thieves()
    detectability()
    steady()
    conditioning()
