import unittest
from dataclasses import replace
import numpy as np
from _shared.config import Budget
from .core import GROWING, METHODS, growing_strength, simulate_logistic
from .model import fit, sigmoid
from .method2 import fit_regularized, objective_gradient_hessian

class FixedBudgetTests(unittest.TestCase):

    def config(self, **kw):
        return replace(Budget(batch=30, fresh=6, d=2, rounds=3, test_size=64, reference_size=32), **kw)

    def test_logistic_exact_budget_and_all_real_reduction(self):
        a = simulate_logistic(self.config(fresh=30), 0.0, 0.1, 3, 0, 2)
        for m in a:
            np.testing.assert_allclose(a[m]['parameters'], a['fresh_only']['parameters'], atol=5e-07)
            np.testing.assert_array_equal(a[m]['selected_count'], 30)

    def test_logistic_prefixes_and_evaluation_do_not_change_training(self):
        c = self.config()
        a = simulate_logistic(c, 10.0, 0.5, 4, 0, 2)
        b = simulate_logistic(replace(c, rounds=4, test_size=91), 10.0, 0.5, 4, 1, 1)
        for m in a:
            np.testing.assert_array_equal(a[m]['parameters'][1:, :4], b[m]['parameters'][:, :4])

    def test_growing_anchor_follows_its_schedule_and_leaves_the_other_learners_unchanged(self):
        c = self.config()
        a = simulate_logistic(c, 10.0, 0.5, 4, 0, 2)
        b = simulate_logistic(c, 10.0, 0.5, 4, 0, 2, methods=METHODS + (GROWING,))
        for m in METHODS:
            np.testing.assert_array_equal(a[m]['parameters'], b[m]['parameters'])
        for n in range(1, c.rounds + 1):
            f = c.fresh / c.batch
            self.assertAlmostEqual(growing_strength(c, n), (1 + n * f * f) / f - 1)
            np.testing.assert_array_equal(b[GROWING]['update_value'][:, n], growing_strength(c, n))
        self.assertFalse(np.array_equal(b[GROWING]['parameters'], b['method2']['parameters']))


class Method2SolverTests(unittest.TestCase):

    def test_derivatives_and_exact_objective(self):
        rng = np.random.default_rng(2)
        Z = np.c_[rng.normal(size=(45, 3)), np.ones(45)]
        R = np.c_[rng.normal(size=(30, 3)), np.ones(30)]
        counts = rng.integers(1, 4, 45).astype(float)
        successes = rng.binomial(counts.astype(int), 0.4).astype(float)
        reference = rng.normal(size=4)
        q = sigmoid(R @ reference)
        theta = rng.normal(size=4)
        strength = 2.3
        ridge = 0.003
        value, g, H = objective_gradient_hessian(theta, Z, counts, successes, R, q, strength, ridge)
        eps = 1e-05
        numerical_g = []
        numerical_H = []
        for j in range(4):
            step = np.eye(4)[j] * eps
            plus = objective_gradient_hessian(theta + step, Z, counts, successes, R, q, strength, ridge)
            minus = objective_gradient_hessian(theta - step, Z, counts, successes, R, q, strength, ridge)
            numerical_g.append((plus[0] - minus[0]) / (2 * eps))
            numerical_H.append((plus[1] - minus[1]) / (2 * eps))
        np.testing.assert_allclose(g, numerical_g, atol=1e-09)
        np.testing.assert_allclose(H, np.array(numerical_H).T, atol=1e-09)
        self.assertGreater(np.linalg.eigvalsh(H).min(), 0.0)
        fitted = fit_regularized(Z, counts, successes, R, q, strength, ridge)
        after, grad, hess = objective_gradient_hessian(fitted.theta, Z, counts, successes, R, q, strength, ridge)
        self.assertLess(after, value)
        self.assertLess(np.max(np.abs(grad)), 1.01e-08)
        np.testing.assert_allclose(hess, fitted.hessian, atol=1e-12)

    def test_zero_lambda_normalization_strong_anchor_and_extremes(self):
        rng = np.random.default_rng(4)
        Z = np.c_[rng.normal(size=(60, 3)), np.ones(60)]
        y = rng.binomial(1, 0.6, 60).astype(float)
        counts = np.ones(60)
        base = fit(Z, counts, y)
        zero = fit_regularized(Z, counts, y, strength=0.0)
        np.testing.assert_array_equal(zero.theta, base.theta)
        R = Z[:40]
        anchor = np.array([0.3, -0.2, 0.1, -0.4])
        q = sigmoid(R @ anchor)
        weak = fit_regularized(Z, counts, y, R, q, 0.1)
        strong = fit_regularized(Z, counts, y, R, q, 100.0)
        self.assertLess(np.linalg.norm(strong.theta - anchor), np.linalg.norm(weak.theta - anchor))
        duplicated = fit_regularized(Z, counts * 5, y * 5, R, q, 2.0)
        original = fit_regularized(Z, counts, y, R, q, 2.0)
        np.testing.assert_allclose(original.theta, duplicated.theta, atol=1e-10)
        for target in (np.zeros(len(R)), np.ones(len(R))):
            f = fit_regularized(Z, counts, y, R, target, 10.0)
            self.assertTrue(np.isfinite(f.theta).all())

if __name__=='__main__': unittest.main()
