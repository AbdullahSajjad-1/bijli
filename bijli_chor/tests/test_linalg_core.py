"""Concept checks for our own QR (concepts 3, 4, 5). NumPy's solvers appear only here, as a reference."""
import unittest

import numpy as np

from linalg_core import (householder_qr, apply_qt, thin_q, back_substitute, forward_substitute,
                         upper_inverse, lstsq, normal_equations, RankDeficientError)
from simulate import pick_street


class ThreeHouseExample(unittest.TestCase):
    """The worked example in section 2 of the plan."""

    def test_solution_and_triangular_form(self):
        M = np.array([[2., 1, 1], [1, 3, 2], [1, 1, 3]])
        t = np.array([5., 8, 8])
        fit = lstsq(M, t)
        np.testing.assert_allclose(fit.k, [1, 1, 2], atol=1e-12)
        sign = np.sign(np.diag(fit.R))                      # Householder may flip a row's sign
        np.testing.assert_allclose(np.round(sign[:, None] * fit.R, 2),
                                   [[2.45, 2.45, 2.86], [0, 2.24, 1.34], [0, 0, 2.01]], atol=0.006)
        c = apply_qt(fit.V, t)[:3]
        np.testing.assert_allclose(np.round(sign * c, 2), [10.61, 4.92, 4.02], atol=0.006)


class Householder(unittest.TestCase):
    def setUp(self):
        self.M = np.random.default_rng(0).normal(size=(60, 7))

    def test_reflection_is_symmetric_and_orthogonal(self):
        v = np.random.default_rng(1).normal(size=9); v /= np.linalg.norm(v)
        Hm = np.eye(9) - 2 * np.outer(v, v)
        np.testing.assert_allclose(Hm, Hm.T)
        np.testing.assert_allclose(Hm.T @ Hm, np.eye(9), atol=1e-14)

    def test_q_has_orthonormal_columns_and_qr_equals_m(self):
        V, R = householder_qr(self.M)
        Q = thin_q(V, self.M.shape[0])
        np.testing.assert_allclose(Q.T @ Q, np.eye(7), atol=1e-14)
        np.testing.assert_allclose(Q @ R, self.M, atol=1e-13)
        self.assertTrue(np.allclose(np.tril(R, -1), 0))

    def test_matches_numpy_lstsq(self):
        t = np.random.default_rng(2).normal(size=60)
        fit = lstsq(self.M, t)
        ref, rss, *_ = np.linalg.lstsq(self.M, t, rcond=None)
        np.testing.assert_allclose(fit.k, ref, atol=1e-13)
        self.assertAlmostEqual(fit.rss, rss[0], places=10)
        self.assertAlmostEqual(fit.rss, fit.residual @ fit.residual, places=10)

    def test_matches_numpy_on_a_real_street(self):
        u, a, pool, slots, homes = pick_street(np.random.default_rng(7), 30)
        M = np.c_[u, np.ones(len(u))]
        t = M @ np.linspace(1, 1.5, M.shape[1])
        fit = lstsq(M, t)
        ref = np.linalg.lstsq(M, t, rcond=None)[0]
        self.assertLess(np.abs(fit.k - ref).max(), 1e-12)
        V, R = householder_qr(M)
        self.assertLess(np.linalg.norm(R.T @ R - M.T @ M) / np.linalg.norm(M.T @ M), 1e-14)

    def test_duplicate_house_is_rank_deficient(self):
        M = np.c_[self.M, self.M[:, 2]]
        with self.assertRaises(RankDeficientError):
            lstsq(M, np.ones(60))


class TriangularSolves(unittest.TestCase):
    def test_back_forward_and_inverse(self):
        rng = np.random.default_rng(3)
        R = np.triu(rng.normal(size=(6, 6))) + 4 * np.eye(6)
        b = rng.normal(size=6)
        np.testing.assert_allclose(R @ back_substitute(R, b), b, atol=1e-13)
        np.testing.assert_allclose(R.T @ forward_substitute(R.T, b), b, atol=1e-13)
        np.testing.assert_allclose(upper_inverse(R) @ R, np.eye(6), atol=1e-13)


class Conditioning(unittest.TestCase):
    """Concept 5: the normal equations lose about twice as many digits as QR."""

    def test_normal_equations_lose_digits_on_near_twins(self):
        rng = np.random.default_rng(7)
        u, a, pool, slots, homes = pick_street(rng, 30)
        T, H = u.shape
        k_true = 1 + 0.04 + rng.uniform(0, .5, H + 1) * (rng.random(H + 1) < .1)
        m = u.copy(); m[:, 0] = (1 - 1e-5) * u[:, 1] + 1e-5 * u[:, 0]      # house 0 ~ copy of house 1
        M = np.c_[m, np.ones(T)]; t = M @ k_true                           # exact data: rounding only
        err = lambda k: np.linalg.norm(k - k_true) / np.linalg.norm(k_true)
        e_qr = err(lstsq(M, t).k)
        e_ne = err(normal_equations(M, t))
        self.assertLess(e_qr, 1e-8)
        self.assertGreater(e_ne, 1000 * e_qr)

    def test_normal_equations_fine_when_well_conditioned(self):
        M = np.random.default_rng(4).normal(size=(80, 5)); t = M @ np.arange(1., 6)
        np.testing.assert_allclose(normal_equations(M, t), np.arange(1., 6), atol=1e-10)


if __name__ == '__main__':
    unittest.main()
