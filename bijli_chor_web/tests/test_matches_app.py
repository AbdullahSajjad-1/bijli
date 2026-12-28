"""Every answer on the website against the submitted Streamlit app, run side by side.

    ../bijli_chor/.venv/bin/python tests/test_matches_app.py        (needs Streamlit; takes about a minute)

Sentences, headline numbers and every bar must be the same. Only rounding-level figures such as 1e-14 may differ.
"""
import json
import os
import re
import sys
import unittest
from urllib.parse import urlencode

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
APP = os.path.join(ROOT, 'bijli_chor', 'app.py')
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(HERE, '..', 'api'))
import index                                                                                    # noqa: E402
import pyarrow as pa                                                                            # noqa: E402
from streamlit.testing.v1 import AppTest                                                        # noqa: E402

SEEDS = (2026, 7, 31337)
SCORE = 'Score above the street median (%)'


def site(get, **q):
    got = {}
    body = b''.join(index.app({'QUERY_STRING': urlencode({'get': get, **q})}, lambda s, h: got.update(status=s)))
    assert got['status'] == '200 OK', (get, q, body)
    return json.loads(body)


def box(v):
    """A verdict as the app shows it in one box."""
    parts = [f'{v["title"]}. {v["text"]}'] + ([f'Why: {v["why"]}', f'What would catch it: {v["fix"]}'] if 'why' in v else [])
    return words(' '.join(parts))


def words(text):
    """Same wording, ignoring markdown, spacing and the size of rounding errors."""
    text = re.sub(r'\d(?:\.\d+)?e-1\d', 'TINY', text.replace('*', ''))
    return re.sub(r'\s+', ' ', text).strip()


class App:
    """The original app, opened on one section with the answer showing."""

    def __init__(self, act, seed, G=8, loss=0.10, **widgets):
        at = AppTest.from_file(APP, default_timeout=120)
        at.query_params.update(act=str(act), seed=str(seed), solve='1')
        at.run()
        if (G, loss) != (8, 0.10):
            at.sidebar.select_slider[0].set_value(G)
            at.sidebar.select_slider[1].set_value(loss)
            at.run()
        for key, value in widgets.items():
            for kind in ('radio', 'selectbox', 'slider', 'checkbox'):
                try:
                    getattr(at, kind)(key=key).set_value(value)
                    break
                except KeyError:
                    continue
            else:
                raise KeyError(key)
            at.run()
        assert not at.exception, at.exception
        self.at = at
        self.boxes = [words(e.value) for kind in ('success', 'error', 'warning', 'info') for e in at.main.get(kind)]
        self.text = [words(e.value) for kind in ('markdown', 'caption') for e in at.main.get(kind)]
        self.metrics = {e.label: e.value for e in at.main.metric}

    def table(self, column, last=False):
        """The rows under 'Show the numbers' for the chart with this title."""
        frames = [d.value for d in self.at.main.dataframe if column in d.value.columns]
        return frames[-1 if last else 0]

    def chart_data(self, column):
        """The rows inside the first chart that uses this column (for charts with no table under them)."""
        for chart in self.at.main.get('vega_lite_chart'):
            for d in chart.proto.datasets:
                f = pa.ipc.open_stream(d.data.data).read_pandas()
                if column in f.columns:
                    return f
        raise AssertionError(f'no chart with {column}')


class Matches(unittest.TestCase):
    maxDiff = None

    def same_bars(self, chart, frame, column, names):
        rows = {r['house']: r for _, r in frame.iterrows()}
        self.assertEqual(set(rows), set(names))
        for i, name in enumerate(names):
            r = rows[name]
            self.assertAlmostEqual(chart['value'][i], r[column], delta=1e-9, msg=name)
            self.assertEqual(i in chart['flagged'], bool(r['flagged']), name)
            self.assertEqual('lo' in chart, 'lo' in frame.columns)
            if 'lo' in chart:
                self.assertAlmostEqual(chart['lo'][i], r['lo'], delta=1e-9, msg=name)
                self.assertAlmostEqual(chart['hi'][i], r['hi'], delta=1e-9, msg=name)

    def test_idea(self):
        for seed in SEEDS:
            app, S, a = App(0, seed), site('street', seed=seed), site('idea', seed=seed)
            self.assertIn(words(a['text']), app.text)
            self.assertEqual(app.metrics['Homes on the street'], str(S['homes']))
            self.assertEqual(app.metrics['Equations (one per half-hour)'], f"{S['equations']:,}")
            self.assertTrue(any(S['dates'] in e.value for e in app.at.sidebar.caption))
            self.assertTrue(any(f"with {a['thief']}'s meter" in t for t in app.text))
            week = app.chart_data('series')
            for name, key in (('Transformer reading', 'transformer'), ('Sum of the house meters', 'meters')):
                kw = week[week['series'] == name]['kW'].tolist()
                self.assertEqual(len(kw), len(a[key]))
                self.assertLess(max(abs(x - y) for x, y in zip(kw, a[key])), 6e-4)              # the site sends 3 decimals
            R, c = a['example']['R'], a['example']['c']
            shown = ' '.join(e.value for e in app.at.main.latex)
            for x in (R[0][0], R[0][1], R[0][2], c[0], R[1][1], R[1][2], c[1], R[2][2], c[2]):
                self.assertIn(f'{x:.2f}', shown)

    def test_act1(self):
        for seed in SEEDS:
            S = site('street', seed=seed)
            for thief, shown, twins in ((S['thief'], 60, 0), (3, 90, 0), (11, 35, 1), (S['thief'], 60, 1)):
                with self.subTest(seed=seed, thief=thief, shown=shown, twins=twins):
                    app = App(1, seed, a1_thief=thief, a1_shown=shown, a1_twins=bool(twins))
                    a = site('act1', seed=seed, thief=thief, shown=shown, twins=twins)
                    self.assertEqual(sorted(app.boxes), sorted([box(a['verdict'])] + ([words(a['twins'])] if 'twins' in a else [])))
                    self.assertEqual([app.metrics[k] for k in ('Thief\'s score above the median', 'Misfit (residual size)',
                                                               'Condition number')], [f[1] for f in a['facts']])
                    self.same_bars(a['chart'], app.table(SCORE), SCORE, S['names'])

    def test_act2(self):
        steady, copy = 'Hangs a steady kunda load', 'Hides a load shaped like a neighbour\'s'
        for seed in SEEDS:
            S = site('street', seed=seed)
            near = S['segments']['8']['elsewhere'][S['thief']]
            for thief, neighbour, strength in ((S['thief'], None, 1.0), (5, None, 2.0), (S['thief'], near, 0.5), (S['thief'], 9, 1.0)):
                with self.subTest(seed=seed, thief=thief, neighbour=neighbour):
                    if neighbour is None:
                        app = App(2, seed, a2_kind=steady, a2_thief=thief, a2_size=strength)
                        q = dict(seed=seed, kind='steady', thief=thief, strength=strength)
                    else:
                        app = App(2, seed, a2_kind=copy, a2_thief=thief, a2_nb=neighbour, a2_share=strength)
                        q = dict(seed=seed, kind='copy', thief=thief, neighbour=neighbour, strength=strength)
                    a = site('act2', solved=1, **q)
                    self.assertEqual(app.boxes, [box(a['verdict'])])
                    self.same_bars(a['chart'], app.table(SCORE), SCORE, S['names'])
                    self.same_bars(site('act2', solved=0, **q)['chart'], app.table('Predicted rise (%)'), 'Predicted rise (%)', S['names'])

    def test_act3(self):
        kinds = {'steady': 'Steady kunda load', 'elsewhere': 'Copied neighbour on another segment',
                 'same': 'Copied neighbour on the same segment'}
        for seed, G, loss in ((2026, 8, 0.10), (7, 4, 0.25), (31337, 2, 0.10)):
            S = site('street', seed=seed)
            for kind, label in kinds.items():
                with self.subTest(seed=seed, G=G, loss=loss, kind=kind):
                    app = App(3, seed, G, loss, a3_kind=label)
                    a = site('act3', seed=seed, G=G, loss=loss, kind=kind, thief=S['thief'])
                    self.assertEqual(app.boxes, [box(a['verdict'])])
                    column = 'Score above the median (%)'
                    self.same_bars(a['chart'], app.table(column), column, S['names'])
                    chosen = None if kind == 'steady' else S['segments'][str(G)][kind][S['thief']]
                    self.assertEqual(a['neighbour'], chosen)
                    self.same_segments(app, a['segments'])

    def same_segments(self, app, seg):
        f = app.chart_data('share')
        self.assertEqual([round(x, 9) for x in f['share']], [round(x, 9) for x in seg['share']])
        self.assertEqual([i for i, on in enumerate(f['alarm']) if on], seg['lit'])
        self.assertEqual(list(f['homes']), [', '.join(h) for h in seg['homes']])

    def test_perfect_crime(self):
        for seed in SEEDS:
            S = site('street', seed=seed)
            for thief, neighbour, share in ((S['thief'], S['segments']['8']['elsewhere'][S['thief']], 0.4), (2, 14, 0.6)):
                with self.subTest(seed=seed, thief=thief):
                    app = App(4, seed, pc_thief=thief, pc_nb=neighbour, pc_share=share)
                    a = site('crime', seed=seed, thief=thief, neighbour=neighbour, share=share)
                    self.assertEqual(app.boxes, [box(a['verdict'])])
                    self.same_bars(a['chart'], app.table(SCORE), SCORE, S['names'])

    def test_grid(self):
        for meter, bus, shift in ((3, 6, 0.2), (20, 2, 0.05), (0, 14, 0.5), (33, 9, 0.35)):
            with self.subTest(meter=meter, bus=bus, shift=shift):
                app = App(5, 2026, g_meter=meter, g_bus=bus, g_shift=shift)
                a = site('grid', meter=meter, bus=bus, shift=shift)
                self.assertEqual([app.metrics[name] for name, *_ in a['cases']], [J for _, _, J, *_ in a['cases']])
                self.assertEqual(sorted(app.boxes), sorted('ALARM' if alarm else quiet for *_, alarm, quiet in a['cases']))
                self.assertIn(words(a['text']), app.text)
                why = f'Why the stealthy attack is not caught: {a["stealth"]["why"]} What would catch it: {a["stealth"]["fix"]}'
                self.assertIn(words(why), app.text)
                rows = [list(r) for r in app.at.main.dataframe[0].value.itertuples(index=False)]
                self.assertEqual(rows, a['changed'])

    def test_bad_requests_are_refused(self):
        for q in ('', 'get=nothing', 'get=act1&thief=99', 'get=act1&shown=nan', 'get=act3&loss=0.2', 'get=act3&G=3',
                  'get=act2&kind=copy&thief=3&neighbour=3', 'get=act2&strength=inf', 'get=street&seed=-1', 'get=grid&bus=1'):
            got = {}
            body = b''.join(index.app({'QUERY_STRING': q}, lambda s, h: got.update(status=s, **dict(h))))
            self.assertEqual((got['status'], got['Cache-Control']), ('400 Bad Request', 'no-store'), q)
            self.assertIn('error', json.loads(body))


if __name__ == '__main__':
    unittest.main()
