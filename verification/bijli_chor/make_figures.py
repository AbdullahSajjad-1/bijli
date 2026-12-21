"""Three figures for the plan, drawn from the saved results. Run with a Python that has matplotlib."""
import re, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, INK, MUTED, GRID = '#257de0', '#f47230', '#00b894', '#191919', '#666666', '#e3e3e3'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.spines.top': False, 'axes.spines.right': False})

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h

# Figure 1: who gets caught is decided by one number
C = np.load('results/curve.npy')          # columns: theft shape, rho, cos, caught
edges = np.array([-.10, 0, .05, .10, .15, .20, .25, .30, .40, .60, 2.5])
x, y, lo, hi, n = [], [], [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    s = (C[:, 1] >= a) & (C[:, 1] < b)
    if s.sum() < 10: continue
    k = C[s, 3].sum(); x.append(np.median(C[s, 1])); y.append(k / s.sum()); l, h = wilson(k, s.sum()); lo.append(l); hi.append(h); n.append(int(s.sum()))
x, y, lo, hi = map(np.array, (x, y, lo, hi))
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
ax.axvspan(-.1, .05, color='#f3f4f6', lw=0)
ax.axvline(.15, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.errorbar(x, 100 * y, yerr=[100 * (y - lo), 100 * (hi - y)], color=BLUE, lw=2, marker='o', ms=6, capsize=0, elinewidth=1)
ax.set_xlim(-.1, 1.0); ax.set_ylim(-3, 103); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
ax.set_xlabel('Predicted score rise  \u03c1 = (q\u1d62\u1d40h / \u2016q\u1d62\u2016\u00b2) / median(k)')
ax.set_ylabel('Thieves caught (%)')
ax.text(-.085, 60, 'Every steady and\nneighbour-shaped\ntheft lands here', fontsize=8.5, color=MUTED, va='center')
ax.text(.165, 8, 'flag threshold 0.15', fontsize=8.5, color=MUTED)
ax.set_title('One projection decides who is caught, for every kind of theft', loc='left', fontsize=11, color=INK, fontweight='bold')
fig.text(.01, .01, '2,400 simulated thieves on real PRECON homes (4 theft shapes x 600). Bars: 95% interval.', fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig('results/figures/fig1_detectability.png'); plt.close(fig)

# Figure 2: QR against the normal equations, (a) exact data, (b) with the simulation's 1% noise
rows = [l.split() for l in open('results/exp4_conditioning.txt') if re.match(r'\s+\d\.?\d*e[+-]\d+\s', l)]
k_ = np.array([[float(v) for v in r] for r in rows])
rows7 = [[v for v in l.split() if v != '|'] for l in open('results/exp7_noisy_conditioning.txt') if re.match(r'\s+\d\.?\d*e[+-]\d+\s', l)]
n_ = np.array([[float(v) for v in r] for r in rows7])        # e, cond, k0 QR, k0 NE, std error, pair QR, pair NE
fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.4, 3.4), dpi=200, sharey=True)
ax.loglog(k_[:, 1], k_[:, 4], color=ORANGE, lw=2, marker='o', ms=4)
ax.loglog(k_[:, 1], k_[:, 3], color=BLUE, lw=2, marker='o', ms=4)
ax.text(3e3, 3e-5, 'normal\nequations', color=ORANGE, fontsize=8.5, ha='right', va='center')
ax.text(1e5, 1e-14, 'own QR', color=BLUE, fontsize=8.5, ha='center', va='top')
ax.set_title('(a) Exact data: rounding error only', loc='left', fontsize=9, color=INK)
bx.loglog(n_[:, 1], n_[:, 3], color=ORANGE, lw=3.5, marker='o', ms=5)
bx.loglog(n_[:, 1], n_[:, 2], color=BLUE, lw=1.6, marker='o', ms=3.5)
bx.loglog(n_[:, 1], n_[:, 5], color=AQUA, lw=2, marker='o', ms=4)
bx.text(2e3, 2e1, 'house 0 alone:\nQR and normal eq.\nboth wrong', color=INK, fontsize=8.5, ha='center', va='bottom')
bx.text(3e4, 3e-3, 'the pair, $k_0 + k_1$:\nstill accurate', color=AQUA, fontsize=8.5, ha='center', va='top')
bx.set_title('(b) With 1% meter noise', loc='left', fontsize=9, color=INK)
for z in (ax, bx):
    z.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
    z.grid(color=GRID, lw=.8, which='major'); z.set_axisbelow(True); z.set_ylim(1e-16, 1e7)
    z.set_xticks([1e2, 1e4, 1e6, 1e8])
ax.text(1.1e2, 2.5, '100% error', fontsize=8, color=MUTED)
ax.set_ylabel('Relative error')
fig.supxlabel('Condition number \u03ba(M) as house 0 becomes a copy of house 1', fontsize=9.5, color=INK, y=.075)
fig.suptitle('QR wins on rounding error; noise sets the real limit', x=.01, ha='left', fontsize=11, color=INK, fontweight='bold')
fig.text(.01, .01, 'One real 30-day street. (b) medians of 20 noise draws; lines for house 0 overlap until the last point.', fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, .06, 1, 1)); fig.savefig('results/figures/fig2_conditioning.png'); plt.close(fig)

# Figure 3: a steady theft becomes visible once loss is computed and segments are metered
sizes = np.array([.5, 1, 2, 3, 5])
t2b = open('results/exp2_defences.txt').read()
reg = [float(re.search(rf'theft = {s:.1f}% of street load: G=1\s+([\d.]+)%', t2b).group(1)) for s in sizes]
t2d = open('results/exp2d_known_loss.txt').read()
def known(G):
    line = re.search(rf'err \+-10% G={G}:.*', t2d).group(0)
    return [float(v) for v in re.findall(r'found\s+([\d.]+)%', line)]
fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=200)
ax.plot(sizes, reg, color=MUTED, lw=2, marker='o', ms=5)
ax.plot(sizes[:4], known(1), color=BLUE, lw=2, marker='o', ms=5)
ax.plot(sizes[:4], known(8), color=AQUA, lw=2, marker='o', ms=5)
ax.text(3.15, reg[3] - 9, 'loss estimated by the\nregression, transformer only', color=MUTED, fontsize=8.5, va='top')
ax.text(1.3, 78, 'loss known to 10%,\ntransformer only', color=BLUE, fontsize=8.5, va='top')
ax.text(.5, 104, 'loss known to 10%, 8 segment meters', color=AQUA, fontsize=8.5, va='bottom')
ax.set_xlabel('Size of one steady (kunda) theft, % of street load'); ax.set_ylabel('Streets where it is found (%)')
ax.set_ylim(-3, 113); ax.set_yticks([0, 20, 40, 60, 80, 100]); ax.set_xticks(sizes); ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
ax.set_title('Steady theft is found once loss is known and segments are metered', loc='left', fontsize=11, color=INK, fontweight='bold')
fig.text(.01, .01, '200 streets per point; thresholds set on separate honest streets (about 1% of clean segments lit).', fontsize=7.5, color=MUTED)
fig.tight_layout(rect=(0, .03, 1, 1)); fig.savefig('results/figures/fig3_steady_theft.png'); plt.close(fig)
print('figures written')
