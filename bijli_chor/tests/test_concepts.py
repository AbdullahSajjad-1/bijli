"""Concept checks on a real street: projection, perfect crime, blind spots, FWL, standard errors,
SVD twins, block least squares (concepts 1-3, 6-10, 12, 13, 15)."""
import unittest

import numpy as np

from linalg_core import lstsq, thin_q
from simulate import pick_street, plant, make_street
from diagnostics import design_matrix, fit_street, standard_errors, find_twins, column_norms
from blindspots import unexplained_parts, predicted_rise, predicted_rise_by_refit, residual_change, alignment
from defences import solve_segments, split_segments


def real_street(seed=11, days=30):
    u, a, pool, slots, homes = pick_street(np.random.default_rng(seed), days)
    return u, a


class Projection(unittest.TestCase):
    def setUp(self):
        u, a = real_street()
        self.M = design_matrix(u)
        self.t = self.M @ (1.04 + 0.1 * np.random.default_rng(0).random(self.M.shape[1]))
        self.t *= 1 + np.random.default_rng(1).normal(0, .01, len(self.t))

    def test_residual_is_perpendicular_to_every_column(self):
        r = lstsq(self.M, self.t).residual
        rel = np.abs(self.M.T @ r) / (column_norms(self.M) * np.linalg.norm(r))
        self.assertLess(rel.max(), 1e-12)

    def test_projection_matrix(self):
        Mi = self.M[:400]                                # keep P small: 400 x 400
        V, R = __import__('linalg_core').householder_qr(Mi)
        Q = thin_q(V, Mi.shape[0])
        P = Q @ Q.T
        np.testing.assert_allclose(P @ P, P, atol=1e-12)
        np.testing.assert_allclose(P, P.T, atol=1e-14)
        np.testing.assert_allclose(P @ Mi, Mi, atol=1e-10)


class Limits(unittest.TestCase):
    """Exact data (no loss, no noise) so each identity can be checked to rounding error."""

    def setUp(self):
        self.u, self.a = real_street()
        self.H = self.u.shape[1]

    def test_perfect_crime_every_score_is_one(self):
        true, m = plant(self.u, self.a, 'shift', thief=3, neighbour=8, strength=0.4)
        fit = lstsq(design_matrix(m), true.sum(1))
        np.testing.assert_allclose(fit.k[:self.H], 1, atol=1e-10)
        self.assertAlmostEqual(fit.k[self.H], 0, places=8)

    def test_steady_theft_leaves_every_score_unchanged(self):
        M = design_matrix(self.u)
        t = self.u.sum(1) * 1.04
        c = 0.7                                          # a steady 0.7 kW hook
        f0, f1 = lstsq(M, t), lstsq(M, t + c)
        np.testing.assert_allclose(f1.k[:self.H], f0.k[:self.H], atol=1e-10)
        self.assertAlmostEqual(f1.k[self.H] - f0.k[self.H], c, places=8)
        np.testing.assert_allclose(f1.residual, f0.residual, atol=1e-9)

    def test_copied_load_moves_only_the_neighbours_score(self):
        M = design_matrix(self.u)
        q = unexplained_parts(M, lstsq(M, self.u.sum(1)).R)
        dk = predicted_rise(q, 0.5 * self.u[:, 6])
        expect = np.zeros(M.shape[1]); expect[6] = 0.5
        np.testing.assert_allclose(dk, expect, atol=1e-10)

    def test_frisch_waugh_lovell_equals_refit(self):
        M = design_matrix(self.u)
        t = self.u.sum(1) * 1.05
        h = 0.3 * self.a[:, 2] + np.random.default_rng(5).random(len(t))   # any hidden energy
        f0, f1 = lstsq(M, t), lstsq(M, t + h)
        q = unexplained_parts(M, f0.R)
        np.testing.assert_allclose(predicted_rise(q, h), f1.k - f0.k, atol=1e-10)
        np.testing.assert_allclose(predicted_rise_by_refit(M, h), f1.k - f0.k, atol=1e-10)
        np.testing.assert_allclose(residual_change(M, f0.R, h), f1.residual - f0.residual, atol=1e-9)
        # q_i is orthogonal to every other column and to the 1s column
        others = np.delete(M, 4, axis=1)
        self.assertLess(np.abs(others.T @ q[:, 4]).max() / np.linalg.norm(q[:, 4]), 1e-8)
        self.assertLess(abs(alignment(q, np.ones(len(t)))[:self.H]).max(), 1e-10)


class Confidence(unittest.TestCase):
    def test_standard_errors_match_the_covariance_formula(self):
        st = make_street(np.random.default_rng(1), 'scaled')
        M = design_matrix(st.meters)
        fit = lstsq(M, st.transformer)
        se = standard_errors(fit.R, fit.rss, len(st.transformer))
        sigma2 = fit.rss / (M.shape[0] - M.shape[1])
        ref = np.sqrt(sigma2 * np.diag(np.linalg.inv(M.T @ M)))
        np.testing.assert_allclose(se, ref, rtol=1e-9)

    def test_flag_rule_finds_slowed_meters(self):
        st = make_street(np.random.default_rng(1), 'scaled')
        f = fit_street(st.meters, st.transformer)
        self.assertEqual(sorted(f.flagged), sorted(st.thieves))


class Twins(unittest.TestCase):
    def test_svd_names_two_houses_that_cannot_be_told_apart(self):
        u, a = real_street()
        m = u.copy(); m[:, 0] = 0.999 * u[:, 9] + 0.001 * u[:, 0]
        M = design_matrix(m)
        fit = lstsq(M, M @ np.ones(M.shape[1]))
        houses, s_min, cond = find_twins(fit.R, column_norms(M), u.shape[1])
        self.assertEqual(sorted(houses), [0, 9])
        s = np.linalg.svd(M / column_norms(M), compute_uv=False)
        self.assertAlmostEqual(s_min / s[-1], 1, places=6)
        self.assertAlmostEqual(cond / (s[0] / s[-1]), 1, places=6)

    def test_no_twins_on_an_ordinary_street(self):
        u, a = real_street()
        M = design_matrix(u)
        fit = lstsq(M, M @ np.ones(M.shape[1]))
        houses, s_min, cond = find_twins(fit.R, column_norms(M), u.shape[1])
        self.assertEqual(houses, [])


class Segments(unittest.TestCase):
    def test_block_least_squares_equals_the_full_block_diagonal_system(self):
        u, a = real_street()
        rng = np.random.default_rng(2)
        groups = split_segments(rng, u.shape[1], 3)
        readings = [u[:, g].sum(1) * (1.03 + rng.normal(0, .01, len(u))) for g in groups]
        res = solve_segments(u, readings, groups)
        T = len(u)
        blocks = np.zeros((3 * T, u.shape[1] + 3))      # stack the 3 segment systems in one matrix
        for s, g in enumerate(groups):
            blocks[s * T:(s + 1) * T, g] = u[:, g]
            blocks[s * T:(s + 1) * T, u.shape[1] + s] = 1
        full = lstsq(blocks, np.concatenate(readings)).k
        np.testing.assert_allclose(res.scores, full[:u.shape[1]], atol=1e-10)

    def test_meter_matrix_rank_equals_number_of_segments(self):
        groups = split_segments(np.random.default_rng(0), 40, 8)
        A = np.zeros((8, 40))
        for s, g in enumerate(groups):
            A[s, g] = 1
        self.assertEqual(np.linalg.matrix_rank(A), 8)


if __name__ == '__main__':
    unittest.main()
