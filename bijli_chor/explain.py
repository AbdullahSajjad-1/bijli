"""What the demo says after Solve: who was caught, and when nobody was, why not and what would work.

Shared by app.py and the website, so both give the same answer. Every number is worked out from the
street and the theft on screen. Each function returns a dict: kind (good, bad or unseen), title, text,
and, when the thief got away, why and fix.
"""
import math

import numpy as np

from diagnostics import FLAG_RATIO, FLAG_Z
from scenarios import detect

LINE = 100 * (FLAG_RATIO - 1)          # the flag line, in % above the street median


def pct_above_median(scores):
    return 100 * (scores / np.median(scores) - 1)


def pct(x):
    """+76%, or one decimal next to the flag line, so that 14.8 is never shown as 15."""
    if 0 < abs(x - LINE) < 1:
        x = (math.floor if x < LINE else math.ceil)(10 * x) / 10
        return f'{x:+.1f}%'
    return f'{round(x):+d}%'.replace('-', '−') if round(x) else '0%'


def listed(names):
    return ' and '.join([', '.join(names[:-1])] * (len(names) > 1) + names[-1:])


def moved(a, b):
    return f'stayed at {pct(b)}' if pct(a) == pct(b) else f'went from {pct(a)} to {pct(b)}'


def verdict(S, flagged, thief, neighbour=None, extra=''):
    flagged = {int(i) for i in flagged}
    caught, framed = thief in flagged, neighbour is not None and neighbour in flagged
    others = flagged - {thief, neighbour}
    parts = []
    if neighbour is not None:
        parts.append(f'Neighbour {S.names[neighbour]} **{"wrongly flagged" if framed else "cleared"}**.')
    if others:
        parts.append(f'Also wrongly flagged: {", ".join(S.names[i] for i in sorted(others))}.')
    if extra:
        parts.append(extra)
    return {'kind': 'good' if caught and not framed else 'bad' if framed else 'unseen',
            'title': f'Thief {S.names[thief]} {"caught" if caught else "not caught"}', 'text': ' '.join(parts)}


def naive(S, o, thief, shown, twin=None):
    """Act 1: the meter shows `shown` % of real use."""
    v, name, fit = verdict(S, o.fit.flagged, thief), S.names[thief], o.fit
    if thief in fit.flagged:
        return v
    now, med = pct_above_median(fit.scores)[thief], np.median(fit.scores)
    before = pct_above_median(detect(S, 'none', thief, twin=twin, check_twins=False).fit.scores)[thief]
    if now <= LINE:
        v['why'] = (f'The meter hides {100 - shown}% of real use. With that theft {name}\'s score {moved(before, now)} against the '
                    f'street median, still under the +{LINE:.0f}% line. The line cannot sit much lower, because honest scores '
                    'wander a little too.')
    else:
        z = math.floor(10 * (fit.scores[thief] - med) / fit.se[thief]) / 10
        v['why'] = (f'{name}\'s score is {pct(now)}, over the +{LINE:.0f}% line, but it is too uncertain to accuse anyone. It is '
                    f'only {z:.1f} standard errors above the median and the rule needs {FLAG_Z:.0f}. Too little of '
                    f'{name}\'s usage is clearly its own to pin the score down.')
    for lower in range(shown - 5, 25, -5):
        if thief in detect(S, 'scaled', thief, strength=1 - lower / 100, twin=twin, check_twins=False).fit.flagged:
            v['fix'] = f'A bigger theft: with the meter at {lower}% of real use, {name} is caught.'
            return v
    v['fix'] = 'More days of readings, which make every score more certain.'
    return v


def smart(S, o, thief, neighbour, strength):
    """Act 2: a steady hook (no neighbour), or a hidden load shaped like the neighbour's usage."""
    v, name = verdict(S, o.fit.flagged, thief, neighbour), S.names[thief]
    base = detect(S, 'none', thief, check_twins=False).fit
    before, now = pct_above_median(base.scores), pct_above_median(o.fit.scores)
    if thief in o.fit.flagged:
        v['text'] = (v['text'] + f' This is luck, not detection: {name} already scores {pct(before[thief])} with no theft at all, '
                     f'and {pct(now[thief])} with it.').strip()
        return v
    if neighbour is None:
        v['why'] = (f'The hook takes the same {strength * S.mean_use(thief):.2f} kW in every half-hour, and that is exactly what '
                    f'fixed line loss looks like. So the solver booked it as line loss: that term rose by '
                    f'{o.fit.fixed_loss - base.fixed_loss:.2f} kW, while {name}\'s own score '
                    f'{moved(before[thief], now[thief])}. A bigger or smaller hook is missed the same way.')
        v['fix'] = 'A protected meter on each segment, with line loss worked out from the cables. That is Act 3.'
        return v
    other = S.names[neighbour]
    v['why'] = (f'The hidden load rises and falls exactly like {other}\'s usage, so the solver pins it on {other}, whose score '
                f'{moved(before[neighbour], now[neighbour])}{"" if neighbour in o.fit.flagged else ", still under the line"}. '
                f'{name}\'s own score {moved(before[thief], now[thief])}. "{name} steals this way" and "{other} hides part of its use" give the same transformer '
                f'readings, so least squares cannot tell them apart.')
    if S.seg_of[thief] == S.seg_of[neighbour]:
        v['fix'] = (f'Not even Act 3\'s protected meters: {name} and {other} are on the same segment, so one meter sees both. '
                    'It takes a check of the wires.')
    else:
        v['fix'] = (f'A protected meter on each segment. {other} is on another segment, so it is cleared, and the alarm shows '
                    'which segment loses the power. That is Act 3.')
    return v


def protected(S, res, thief, neighbour, strength, threshold, loss_err):
    """Act 3: a protected meter on every segment."""
    seg, name = S.seg_of[thief], S.names[thief]
    lit = {int(s) for s in res.lit}
    found, others, homes = seg in lit, lit - {seg}, len(S.groups[seg])
    left = f'{100 * res.shares[seg]:.1f}%'.replace('-', '−')
    line = f'{100 * threshold:.1f}%'
    if neighbour is None:
        v = {'kind': 'good' if found and not others else 'unseen',
             'title': f'Thief found on segment {seg + 1}' if found else f'Thief {name} not caught',
             'text': (f'Suspects narrowed to {homes} homes. ' if found else '')
                     + (f'Other segments lit: {len(others)}.' if others else 'No other segment lit.')}
        if not found:
            v['why'] = (f'The alarm on segment {seg + 1} stayed silent. After line loss, {left} of its power was unexplained, and '
                        f'the alarm needs more than {line}. The {strength * S.mean_use(thief):.2f} kW hook is small beside a '
                        f'segment that draws {S.u[:, S.groups[seg]].sum(1).mean():.1f} kW.')
            v['fix'] = ('More segment meters: on a smaller segment the same hook stands out more.' if S.G < 8 else
                        'A closer line-loss figure, so that the alarm line can be lower.' if loss_err > .1 else
                        'A meter on fewer homes, so that the same hook stands out more.')
        return v
    v = verdict(S, res.flagged, thief, neighbour, f'Alarm on the thief\'s segment {"rang" if found else "stayed silent"}.')
    if thief in res.flagged:
        return v
    now, other = pct_above_median(res.scores), S.names[neighbour]
    if S.seg_of[neighbour] == seg:
        v['why'] = (f'{name} and {other} share segment {seg + 1}, so one protected meter sees both. The stolen load follows '
                    f'{other}\'s usage, so the solver pins it on {other} (score {pct(now[neighbour])}), and only {left} is left '
                    f'over for the alarm, which needs more than {line}.')
        v['fix'] = (f'Nothing in these readings: this is the honest limit of the method. It takes a new measurement between the '
                    f'two homes, or a check of the wires.')
        return v
    blamed = [S.names[i] for i in sorted(map(int, res.flagged)) if S.seg_of[i] == seg]
    v['why'] = (f'The stolen load follows {other}\'s usage, and {other} is not on segment {seg + 1}. '
                + (f'The solver has to share the load among the homes that are, and {listed(blamed)} took enough of it to be '
                   'flagged by mistake. ' if blamed else 'No home there matches the load well enough to be accused. ')
                + f'{name}\'s own score is {pct(now[thief])}, under the +{LINE:.0f}% line.')
    v['fix'] = (f'The alarm already did half of it: {left} of segment {seg + 1}\'s power is unexplained, so the thief is one of its '
                f'{homes} homes. Inspect those.' if found else
                'More segment meters: on a smaller segment the same theft stands out more.')
    return v


def perfect(S, o, thief, neighbour):
    """The perfect crime: the thief's usage runs through the neighbour's meter."""
    name, other = S.names[thief], S.names[neighbour]
    dev, now = np.abs(o.exact.k[:S.H] - 1).max(), pct_above_median(o.fit.scores)
    v = {'kind': 'bad', 'title': f'Thief {name} not caught',
         'text': f'With exact data every score is 1 to within {dev:.0e}: nobody can be flagged. {other} pays for '
                 f'**{o.kwh:,.0f} kWh** of {name}\'s electricity in 30 days.',
         'why': f'The detector looks for power that no meter recorded, and here none is missing: {name}\'s power is recorded, but '
                f'on {other}\'s meter. The meters still add up to what the transformer sent out.',
         'fix': f'Evidence from outside these readings: {other}\'s bill rising by {o.kwh:,.0f} kWh a month, or a check of the wires.'}
    if thief in o.fit.flagged:
        v['why'] += (f' In the chart below {name} happens to be over the line, at {pct(now[thief])}. That comes from noise and line '
                     'loss, not from the theft: with exact data its score is 1.')
    return v


def stealth(g, bus):
    """Grid finale: the attack a = Hc, from the result of grid_act.run."""
    return {'why': f'The attacker changed {g["meters_changed"]} meters together, so they still agree with one another. They describe '
                   f'a possible state of the grid, only one where bus {bus} sits at a different angle. The alarm measures '
                   f'disagreement between meters, so J stays at {g["J_stealth"]:.2f}.',
            'fix': 'Protecting enough meters that the attacker cannot change all the ones that must move together.'}
