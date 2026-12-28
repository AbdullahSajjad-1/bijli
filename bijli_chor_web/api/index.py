"""The website's one server function. The page asks for a section, this runs our own solver and answers in JSON.

    python3 api/index.py            the whole website on http://localhost:8000 (needs only NumPy)

The maths is not here: it is in lib/bijli_chor, an exact copy of the submitted code made by build.py.
This file only checks the request and calls scenarios.py and explain.py the same way app.py does.
"""
import json
import os
import sys
from functools import lru_cache
from urllib.parse import parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'lib', 'bijli_chor'))

import numpy as np                                                                              # noqa: E402

import explain                                                                                  # noqa: E402
import grid_act                                                                                 # noqa: E402
from explain import pct_above_median                                                            # noqa: E402
from linalg_core import apply_qt, lstsq                                                         # noqa: E402
from scenarios import DemoStreet, calibrate_alarm, detect, perfect_crime, protect               # noqa: E402

SEGMENTS, LOSS_ERRORS = (2, 4, 8), (0.10, 0.25)
get_street = lru_cache(maxsize=64)(DemoStreet)
get_alarm = lru_cache(maxsize=64)(calibrate_alarm)


class BadRequest(ValueError):
    """The request asks for something the page cannot ask for."""


# ---------------------------------------------------------------------------------------------
# Reading the request
# ---------------------------------------------------------------------------------------------

class Query:
    def __init__(self, text):
        self.q = {k: v[-1] for k, v in parse_qs(text).items()}

    def number(self, name, default, lo, hi, kind=int):
        try:
            x = kind(self.q.get(name, default))
        except ValueError:
            raise BadRequest(f'{name} must be a number')
        if not lo <= x <= hi:                                     # also refuses nan
            raise BadRequest(f'{name} must be from {lo} to {hi}')
        return x

    def choice(self, name, options, default):
        """One of the options; the text is matched exactly, so 0.10 is asked for as 0.1."""
        for x in options:
            if self.q.get(name, str(default)) == str(x):
                return x
        raise BadRequest(f'{name} must be one of {", ".join(map(str, options))}')

    def street(self):
        return get_street(self.number('seed', 2026, 0, 99999), self.choice('G', SEGMENTS, 8))

    def house(self, name, S, default):
        return self.number(name, default, 0, S.H - 1)

    def pair(self, S, default):
        thief = self.house('thief', S, S.default_thief)
        neighbour = self.house('neighbour', S, default(thief))
        if neighbour == thief:
            raise BadRequest('the neighbour must be another house')
        return thief, neighbour


# ---------------------------------------------------------------------------------------------
# Charts (the wording of every answer is in explain.py, shared with app.py)
# ---------------------------------------------------------------------------------------------

def bars(values, flagged=(), se=None):
    """What one house chart needs: value (% above the median), flags, and +-2 standard errors."""
    out = {'value': np.round(values, 2), 'flagged': sorted(int(i) for i in flagged)}
    if se is not None:
        out['lo'], out['hi'] = np.round(values - 2 * se, 2), np.round(values + 2 * se, 2)
    return out


def score_bars(fit):
    return bars(pct_above_median(fit.scores), fit.flagged, 100 * fit.se / np.median(fit.scores))


# ---------------------------------------------------------------------------------------------
# The sections
# ---------------------------------------------------------------------------------------------

def street(q):
    """Who lives on the street, and the default choices in every section."""
    seed = q.number('seed', 2026, 0, 99999)
    S = get_street(seed, 8)
    segments = {}
    for G in SEGMENTS:
        Z = get_street(seed, G)
        segments[G] = {'of': [Z.seg_of[i] for i in range(Z.H)],
                       'elsewhere': [Z.neighbour_elsewhere(i) for i in range(Z.H)],
                       'same': [Z.neighbour_same_segment(i) if len(Z.groups[Z.seg_of[i]]) > 1 else None for i in range(Z.H)]}
    return {'seed': seed, 'homes': S.H, 'equations': S.T, 'names': S.names, 'thief': S.default_thief,
            'use': [S.mean_use(i) for i in range(S.H)], 'dates': f'{S.start:%d %b} to {S.end:%d %b %Y}', 'segments': segments}


def idea(q):
    S = q.street()
    thief, n = S.default_thief, min(336, S.T)
    o = detect(S, 'scaled', thief, strength=0.4, check_twins=False)
    t, m = o.transformer[:n], o.meters[:n].sum(1)
    gap = t - m
    stolen = float((o.true[:n, thief] - o.clean[:n, thief]).mean())
    M, b = np.array([[2., 1, 1], [1, 3, 2], [1, 1, 3]]), np.array([5., 8, 8])
    fit = lstsq(M, b)
    sign = np.sign(np.diag(fit.R))
    return {
        'thief': S.names[thief], 'start': f'{S.start:%Y-%m-%dT%H:%M}Z', 'halfhours': S.slots[:n] - S.slots[0],
        'transformer': np.round(t, 3), 'meters': np.round(m, 3), 'gap': np.round(gap, 3),
        'text': f'**The missing energy** (transformer minus meters): {gap.mean():.2f} kW on average this week, '
                f'{100 * gap.sum() / t.sum():.1f}% of what the transformer delivered. The simulation knows the split: about '
                f'{gap.mean() - stolen:.2f} kW of line loss and {stolen:.2f} kW stolen. The detector has to work it out.',
        'example': {'R': np.round(sign[:, None] * fit.R, 6), 'c': np.round(sign * apply_qt(fit.V, b)[:3], 6),
                    'k': np.round(fit.k, 6)}}


def act1(q):
    S = q.street()
    thief, shown = q.house('thief', S, S.default_thief), q.number('shown', 60, 30, 95)
    twin = None
    if q.choice('twins', (0, 1), 0):
        twin = tuple(sorted((i for i in range(S.H) if i != thief), key=S.mean_use, reverse=True)[:2])
    o = detect(S, 'scaled', thief, strength=1 - shown / 100, twin=twin)
    f, med = o.fit, np.median(o.fit.scores)
    out = {'verdict': explain.naive(S, o, thief, shown, twin), 'chart': score_bars(f),
           'facts': [['Thief\'s score above the median', f'{pct_above_median(f.scores)[thief]:+.0f}%',
                      f'Theory predicted {100 * o.rho[thief]:+.0f}%'],
                     ['Misfit', f'{100 * f.misfit:.1f}%', 'Size of the residual'],
                     ['Condition number', f'{f.cond:,.0f}', 'From our own SVD']]}
    if f.twins:
        a, b = f.twins[:2]
        out['twins'] = (f'SVD warning: {S.names[a]} and {S.names[b]} use electricity almost identically (smallest singular '
                        f'value {f.s_min:.4f}). Their own scores are unreliable (± {100 * f.se[a] / med:.0f}% and '
                        f'± {100 * f.se[b] / med:.0f}%); only their combined score means anything.')
    return out


def act2(q):
    """solved=0 gives only what theory predicts; solved=1 fits the data."""
    S = q.street()
    if q.choice('kind', ('steady', 'copy'), 'steady') == 'steady':
        theft, neighbour, thief = 'constant', None, q.house('thief', S, S.default_thief)
        strength = q.number('strength', 1.0, 0.25, 2.0, float)
    else:
        theft, (thief, neighbour) = 'mimic', q.pair(S, S.neighbour_elsewhere)
        strength = q.number('strength', 0.5, 0.2, 1.0, float)
    o = detect(S, theft, thief, neighbour, strength, check_twins=False)
    if not q.choice('solved', (0, 1), 0):
        return {'chart': bars(100 * o.rho)}
    return {'verdict': explain.smart(S, o, thief, neighbour, strength), 'chart': score_bars(o.fit)}


def act3(q):
    S = q.street()
    loss_err, kind = q.choice('loss', LOSS_ERRORS, 0.10), q.choice('kind', ('steady', 'elsewhere', 'same'), 'steady')
    thief = q.house('thief', S, S.default_thief)
    seg = S.seg_of[thief]
    if kind == 'same' and len(S.groups[seg]) < 2:
        raise BadRequest('this house is alone on its segment, so it has no neighbour to copy there')
    theft, neighbour, strength = {'steady': lambda: ('constant', None, 1.0),
                                  'elsewhere': lambda: ('mimic', S.neighbour_elsewhere(thief), 0.5),
                                  'same': lambda: ('mimic', S.neighbour_same_segment(thief), 0.5)}[kind]()
    alarm = get_alarm(S.seed, S.G, loss_err)
    res = protect(S, theft, thief, neighbour, strength, loss_err, alarm)
    v = explain.protected(S, res, thief, neighbour, strength, alarm.threshold, loss_err)
    return {'verdict': v, 'neighbour': neighbour, 'chart': bars(pct_above_median(res.scores), res.flagged),
            'segments': {'share': np.round(100 * res.shares, 2), 'homes': [[S.names[i] for i in g] for g in S.groups],
                         'thief': seg, 'lit': res.lit, 'threshold': 100 * alarm.threshold}}


def crime(q):
    S = q.street()
    thief, neighbour = q.pair(S, S.neighbour_elsewhere)
    o = perfect_crime(S, thief, neighbour, q.number('share', 0.4, 0.1, 0.6, float))
    return {'verdict': explain.perfect(S, o, thief, neighbour), 'chart': score_bars(o.fit)}


def grid(q):
    labels = grid_act.meter_labels(*grid_act.load_case())
    meter = q.number('meter', 3, 0, len(labels) - 1)
    bus, shift = q.number('bus', 6, 2, 14), q.number('shift', 0.2, 0.05, 0.5, float)
    g = grid_act.run(attack_bus=bus - 1, attack_shift=shift, naive_meter=meter, naive_size=0.5)
    limit = g['threshold']
    changed = [[labels[i], round(float(g['attack'][i]), 3)] for i in range(len(labels)) if abs(g['attack'][i]) > 1e-9]
    return {'meters': labels, 'threshold': limit, 'changed': changed, 'stealth': explain.stealth(g, bus),
            'cases': [['Clean readings', g['J_clean'], f"J = {g['J_clean']:.2f}", g['J_clean'] > limit, 'Below the threshold'],
                      ['One meter tampered', g['J_naive'], f"J = {g['J_naive']:,.1f}", g['J_naive'] > limit, 'Below the threshold'],
                      [f"Stealthy attack on {g['meters_changed']} meters", g['J_stealth'], f"J = {g['J_stealth']:.2f}",
                       g['J_stealth'] > limit, 'Silent: estimate moved, alarm unchanged']],
            'text': f"Alarm threshold {limit:.1f} (χ², 99%, {g['dof']} degrees of freedom). The stealthy attack moved the "
                    f"estimate by {g['state_shift']:.2f} rad and changed the residual by {g['residual_change']:.0e}. "
                    f"‖(I − K)H‖ = {g['hat_check']:.0e}."}


def warm(q):
    """Asked for when the page opens, so that the server is awake before anyone presses Solve."""
    get_street(2026, 8)
    return {'ready': True}


SECTIONS = {f.__name__: f for f in (street, idea, act1, act2, act3, crime, grid, warm)}


# ---------------------------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------------------------

def plain(x):
    """NumPy numbers and arrays as JSON."""
    if isinstance(x, (np.ndarray, np.generic)):
        return x.tolist()
    raise TypeError(f'cannot send {type(x).__name__}')


def app(environ, start_response):
    q = Query(environ.get('QUERY_STRING', ''))
    name = q.q.get('get', '')
    try:
        if name not in SECTIONS:
            raise BadRequest(f'get must be one of {", ".join(SECTIONS)}')
        status, answer = '200 OK', SECTIONS[name](q)
    except BadRequest as e:
        status, answer = '400 Bad Request', {'error': str(e)}
    body = json.dumps(answer, default=plain, allow_nan=False, ensure_ascii=False).encode()
    # The same question always has the same answer, so Vercel may keep it until the next deployment.
    keep = status.startswith('200') and name != 'warm'
    start_response(status, [('Content-Type', 'application/json; charset=utf-8'), ('Content-Length', str(len(body))),
                            ('Cache-Control', 'public, max-age=0, s-maxage=2592000' if keep else 'no-store')])
    return [body]


if __name__ == '__main__':
    import mimetypes
    from wsgiref.simple_server import make_server
    PUBLIC = os.path.realpath(os.path.join(HERE, '..', 'public'))
    mimetypes.add_type('font/woff2', '.woff2')

    def site(environ, start_response):
        path = environ.get('PATH_INFO', '/')
        if path == '/api':
            return app(environ, start_response)
        file = os.path.realpath(os.path.join(PUBLIC, path.lstrip('/') or 'index.html'))
        if not file.startswith(PUBLIC + os.sep) or not os.path.isfile(file):
            start_response('404 Not Found', [('Content-Type', 'text/plain')])
            return [b'not found']
        start_response('200 OK', [('Content-Type', mimetypes.guess_type(file)[0] or 'application/octet-stream')])
        with open(file, 'rb') as f:
            return [f.read()]

    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f'http://localhost:{port}')
    make_server('127.0.0.1', port, site).serve_forever()
