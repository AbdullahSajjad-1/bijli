"""Concept 17 (grid act) and the data loader."""
import unittest

import numpy as np

import grid_act
from data import load_homes
from defences import recover_supply


class GridAct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = grid_act.run()

    def test_chi_squared_quantiles(self):
        self.assertAlmostEqual(grid_act.chi2_quantile(0.95, 1), 3.841459, places=5)
        self.assertAlmostEqual(grid_act.chi2_quantile(0.99, 21), 38.932173, places=5)
        self.assertAlmostEqual(grid_act.chi2_quantile(0.5, 10), 9.341818, places=5)

    def test_hat_matrix_annihilates_the_column_space(self):
        self.assertLess(self.out['hat_check'], 1e-10)

    def test_numbers_in_the_plan(self):
        o = self.out
        self.assertAlmostEqual(o['J_clean'], 15.72, places=2)
        self.assertAlmostEqual(o['J_naive'], 2258.6, places=1)
        self.assertAlmostEqual(o['J_stealth'], o['J_clean'], places=8)
        self.assertLess(o['residual_change'], 1e-10)
        self.assertEqual(o['meters_changed'], 9)
        self.assertAlmostEqual(o['threshold'], 38.9, places=1)
        self.assertGreater(o['J_naive'], o['threshold'])
        self.assertLess(o['J_stealth'], o['threshold'])


class Data(unittest.TestCase):
    def test_precon_homes(self):
        homes = load_homes()
        self.assertEqual(homes.n_homes, 41)
        self.assertEqual(homes.n_slots, 366 * 48)
        self.assertTrue(all(n.startswith('House') for n in homes.names))
        both = np.isfinite(homes.usage) & np.isfinite(homes.ac)
        self.assertGreater(both.mean(), 0.5)


class ComputedLoss(unittest.TestCase):
    def test_recovering_supply_from_the_loss_law(self):
        S = 20 + 10 * np.sin(np.linspace(0, 20, 1440)) ** 2
        z = S * (1 + .04 * S / S.mean())
        rel = np.abs(recover_supply(z, .04) - S) / S
        self.assertLess(rel.max(), 0.01)     # s0 is estimated from z, so recovery is close, not exact


if __name__ == '__main__':
    unittest.main()
