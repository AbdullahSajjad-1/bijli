"""The three-act demo on one real street, in the terminal (plan section 7). The browser version is app.py.

    python3 demo.py                 # default street
    python3 demo.py --seed 7        # another random 30-day street

Act 1  a naive thief (slowed meter) is caught.
Act 2  a smart thief: a steady kunda load is invisible; a load copied from a neighbour frames the neighbour.
Act 3  protected meters: computed loss and segment meters find the steady thief and clear a neighbour on
       another segment, but a neighbour on the thief's own segment is still blamed (the honest limit).
Then the perfect crime, and the grid closing slide.
Household usage is real (PRECON); the theft, losses, noise and segment meters are simulated.
"""
import argparse

import numpy as np

from scenarios import DemoStreet, detect, calibrate_alarm, protect, perfect_crime
import grid_act

BAR = 28


def title(text):
    print('\n' + text)
    print('-' * len(text))


def bar(x, lo=0.8, hi=1.8):
    n = int(round(BAR * (min(max(x, lo), hi) - lo) / (hi - lo)))
    return '#' * n + '.' * (BAR - n)


def show_scores(fit, names, roles, extra=None, top=5):
    """The highest scores, relative to the street median, plus every house with a role."""
    ratio = fit.scores / np.median(fit.scores)
    order = list(np.argsort(-ratio)[:top])
    order += [i for i in roles if i not in order]
    for i in order:
        flag = 'FLAGGED' if i in fit.flagged else ''
        se = fit.se[i] / np.median(fit.scores)
        more = f'  {extra[i]}' if extra is not None and i in extra else ''
        print(f'  {names[i]:>8s}  {ratio[i]:5.2f} +-{se:4.2f}  {bar(ratio[i])}  {flag:8s}{roles.get(i, "")}{more}')


def verdict(flagged, thief, neighbour=None):
    flagged = set(int(i) for i in flagged)
    words = ['thief CAUGHT' if thief in flagged else 'thief NOT caught']
    if neighbour is not None:
        words.append('neighbour WRONGLY FLAGGED' if neighbour in flagged else 'neighbour cleared')
    others = flagged - {thief, neighbour}
    if others:
        words.append(f'{len(others)} other house(s) flagged')
    return ', '.join(words)


def main(seed=2026, G=8, loss_err=0.10):
    st = DemoStreet(seed, G)
    names, thief = st.names, st.default_thief
    far, near = st.neighbour_elsewhere(thief), st.neighbour_same_segment(thief)
    T_, F_ = names[thief], names[far]
    print(f'BIJLI CHOR: one street of {st.H} real PRECON homes, 30 days from {st.start:%d %b %Y}, {st.T} half-hours.')
    print('Every half-hour is one equation: transformer reading = sum of k_i x meter_i + fixed loss.')
    print('A score k_i of 1 means honest; it is shown relative to the street median, with its standard error.')
    base = detect(st, 'none', thief, check_twins=False)

    title(f'ACT 1  A naive thief: {T_} slows its meter to show 60% of its use')
    o = detect(st, 'scaled', thief, strength=0.4)
    show_scores(o.fit, names, {thief: '<- the thief'}, {thief: f'(theory predicted a rise of {o.rho[thief]:.2f})'})
    print(f'  Verdict: {verdict(o.fit.flagged, thief)}. Misfit {100*o.fit.misfit:.1f}%.'
          f' SVD check: {"no twins" if not o.fit.twins else "twins " + str(o.fit.twins)}, condition number {o.fit.cond:.0f}.')

    title(f'ACT 2  A smart thief. First: {T_} hangs a steady kunda load ({st.mean_use(thief):.2f} kW) on the line')
    o = detect(st, 'constant', thief, strength=1.0, check_twins=False)
    show_scores(o.fit, names, {thief: '<- the thief'}, {thief: f'(theory: rise {o.rho[thief]:+.3f}, the 1s column absorbs it)'})
    print(f'  Verdict: {verdict(o.fit.flagged, thief)}. The fixed-loss term rose by {o.fit.fixed_loss - base.fit.fixed_loss:.2f} kW, '
          f'almost exactly the stolen {st.mean_use(thief):.2f} kW: it was booked as line loss. Misfit {100*o.fit.misfit:.1f}%.')

    print(f'\n  Then: {T_} hides a load shaped like {F_}\'s usage (half of it)')
    o = detect(st, 'mimic', thief, neighbour=far, strength=0.5, check_twins=False)
    show_scores(o.fit, names, {thief: '<- the thief', far: '<- copied neighbour'},
                {thief: f'(theory: rise {o.rho[thief]:+.2f})', far: f'(theory: rise {o.rho[far]:+.2f})'})
    print(f'  Verdict: {verdict(o.fit.flagged, thief, far)}. Least squares cannot tell the two causes apart.')

    title(f'ACT 3  Protected meters: loss computed from line data (to within {100*loss_err:.0f}%) and {G} segment meters')
    alarm = calibrate_alarm(seed, G, loss_err)
    print(f'  Alarm threshold from 60 separate honest streets: unexplained share above {100*alarm.threshold:.2f}% of segment load')
    res = protect(st, 'constant', thief, strength=1.0, loss_err=loss_err, alarm=alarm)
    for s, g in enumerate(st.groups):
        mark = '  ALARM' if s in res.lit else ''
        who = ' (thief here)' if thief in g else ''
        print(f'    segment {s + 1}: {len(g)} homes, unexplained {100*res.shares[s]:+5.2f}%{mark}{who}')
    seg = st.seg_of[thief]
    print(f'  Steady thief: {"FOUND on segment " + str(seg + 1) if seg in res.lit else "not found"}'
          f'; suspects narrowed to {len(st.groups[seg])} homes. Other segments lit: {len([s for s in res.lit if s != seg])}.')
    for neighbour, where in ((far, 'another segment'), (near, "the thief's own segment")):
        res = protect(st, 'mimic', thief, neighbour, strength=0.5, loss_err=loss_err, alarm=alarm)
        state = 'WRONGLY FLAGGED' if neighbour in res.flagged else 'cleared'
        caught = 'caught' if thief in res.flagged else 'not caught'
        rang = 'rang' if seg in res.lit else 'stayed silent'
        print(f'  Copied neighbour {names[neighbour]} on {where}: neighbour {state}, thief {caught}, '
              f'alarm on the thief\'s segment {rang}.')
    print('  Same segment is the honest limit: the copied load lies in a column of the same block, so no test can see it.')

    title(f'PERFECT CRIME  {T_} moves 40% of its usage onto {F_}\'s meter, so the readings still add up')
    o = perfect_crime(st, thief, far, 0.4)
    print(f'  Exact data: every score is 1 to within {np.abs(o.exact.k[:st.H] - 1).max():.0e}. Nobody can be flagged;'
          f' {F_} pays for {o.kwh:.0f} kWh of {T_}\'s electricity in 30 days.')

    title('CLOSING SLIDE  The same theorem in a national grid (IEEE 14-bus state estimator)')
    g = grid_act.run()
    print(f"  Alarm threshold {g['threshold']:.1f}. Clean: J = {g['J_clean']:.2f}. One tampered meter: J = {g['J_naive']:.1f}, ALARM.")
    print(f"  Attack a = Hc on {g['meters_changed']} meters: estimate moved {g['state_shift']:.2f} rad, J = {g['J_stealth']:.2f}, silent.")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--segments', type=int, default=8)
    ap.add_argument('--loss-error', type=float, default=0.10)
    args = ap.parse_args()
    main(args.seed, args.segments, args.loss_error)
