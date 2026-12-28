"""Runs the browser app headlessly: every section, with its Solve button pressed. Skipped when
Streamlit is not installed (run with .venv/bin/python -m unittest to include it)."""
import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAS_STREAMLIT = importlib.util.find_spec('streamlit') is not None


@unittest.skipUnless(HAS_STREAMLIT, 'streamlit not installed')
class App(unittest.TestCase):
    def run_section(self, act, button=None):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.join(HERE, 'app.py'), default_timeout=60)
        at.query_params['act'] = str(act)
        at.run()
        self.assertFalse(at.exception, [e.value for e in at.exception])
        if button:
            at.button(key=button).click().run()
            self.assertFalse(at.exception, [e.value for e in at.exception])
        return at

    def test_the_idea(self):
        at = self.run_section(0)
        self.assertTrue(any('c = 2, b = 1, a = 1' in m.value for m in at.markdown))

    def test_act1_catches_the_naive_thief(self):
        at = self.run_section(1, 'a1_button')
        self.assertTrue(any('caught**' in s.value and 'not caught' not in s.value for s in at.success))

    def test_act1_svd_warning(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(os.path.join(HERE, 'app.py'), default_timeout=60)
        at.query_params['act'] = '1'; at.query_params['solve'] = '1'
        at.run()
        at.checkbox(key='a1_twins').check().run()
        at.button(key='a1_button').click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any('SVD warning' in w.value for w in at.warning))

    def test_act2_both_smart_thefts(self):
        at = self.run_section(2, 'a2_button')
        self.assertTrue(any('not caught' in w.value and '**Why:**' in w.value for w in at.warning))      # steady load: hidden, and why
        at.radio(key='a2_kind').set_value("Hides a load shaped like a neighbour's").run()
        at.button(key='a2_button').click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any('wrongly flagged' in e.value for e in at.error))         # neighbour framed

    def test_act3_protected_meters(self):
        at = self.run_section(3, 'a3_button')
        self.assertTrue(any('Thief found on segment' in s.value for s in at.success))
        for kind in ('Copied neighbour on another segment', 'Copied neighbour on the same segment'):
            at.radio(key='a3_kind').set_value(kind).run()
            at.button(key='a3_button').click().run()
            self.assertFalse(at.exception)

    def test_perfect_crime(self):
        at = self.run_section(4, 'pc_button')
        self.assertTrue(any('nobody can be flagged' in e.value and '**Why:**' in e.value for e in at.error))

    def test_grid_finale(self):
        at = self.run_section(5)
        self.assertIn('J = 15.72', [m.value for m in at.metric])


if __name__ == '__main__':
    unittest.main()
