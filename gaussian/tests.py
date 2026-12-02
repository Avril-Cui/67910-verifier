import unittest
from dataclasses import replace
import numpy as np
from _shared.config import Budget
from .core import gaussian_fit, gaussian_kl, gaussian_truth, gaussian_metrics, simulate_gaussian

class FixedBudgetTests(unittest.TestCase):

    def config(self, **kw):
        return replace(Budget(batch=30, fresh=6, d=2, rounds=3, test_size=64, reference_size=32), **kw)

    def test_gaussian_solution_matches_independent_raw_moment_equations(self):
        rng = np.random.default_rng(3)
        X = rng.normal(size=(60, 3)) + [1, 2, -1]
        previous = (np.array([-1.0, 1.0, 3.0]), np.diag([2.0, 0.5, 1.0]))
        lam = 10.0
        mu, cov = gaussian_fit(X, previous, lam)
        expected_mean = (X.mean(axis=0) + lam * previous[0]) / (1 + lam)
        expected_raw = (X.T @ X / len(X) + lam * (previous[1] + np.outer(previous[0], previous[0]))) / (1 + lam)
        np.testing.assert_allclose(mu, expected_mean, atol=1e-14)
        np.testing.assert_allclose(cov + np.outer(mu, mu), expected_raw, atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(cov).min(), 0)

    def test_gaussian_limits_and_distribution_metric_identities(self):
        X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 2.0]])
        mu, cov = gaussian_fit(X)
        np.testing.assert_allclose(cov, np.cov(X, rowvar=False, bias=True))
        zero = gaussian_fit(X, (np.ones(2), np.eye(2)), 0.0)
        np.testing.assert_array_equal(mu, zero[0])
        np.testing.assert_array_equal(cov, zero[1])
        r = gaussian_metrics(mu, cov, mu, cov, X)
        for key in ('excess_nll', 'reverse_kl', 'mean_squared_error', 'wasserstein_squared', 'covariance_relative_mse'):
            self.assertAlmostEqual(r[key], 0.0, places=12)
        self.assertAlmostEqual(r['variance_ratio'], 1.0)
        r = gaussian_metrics(mu + 1, cov, mu, cov, X)
        self.assertAlmostEqual(r['wasserstein_squared'], 2.0, places=12)
        self.assertAlmostEqual(r['wasserstein_squared'], r['mean_squared_error'] + r['covariance_w2_squared'])

    def test_gaussian_shards_evaluation_and_horizon_invariance(self):
        c = self.config()
        a = simulate_gaussian(c, 10.0, 11, 0, 2)
        b = simulate_gaussian(replace(c, rounds=4, test_size=99), 10.0, 11, 1, 1)
        for m in a:
            np.testing.assert_array_equal(a[m]['mean'][1:, :4], b[m]['mean'][:, :4])
            np.testing.assert_array_equal(a[m]['covariance'][1:, :4], b[m]['covariance'][:, :4])
            np.testing.assert_array_equal(a[m]['selected_count'], c.batch)
            np.testing.assert_array_equal(a[m]['mean'][:, 0], a['fresh_only']['mean'][:, 0])

    def test_all_real_gaussian_reduces_to_fresh_only(self):
        a = simulate_gaussian(self.config(fresh=30), 0.0, 3, 0, 2)
        for m in (k for k in a if k != 'method2_growing'):  # the growing anchor never has lambda=0
            np.testing.assert_allclose(a[m]['mean'], a['fresh_only']['mean'], atol=1e-14)
            np.testing.assert_allclose(a[m]['covariance'], a['fresh_only']['covariance'], atol=1e-14)



class DoseResponseTests(unittest.TestCase):

    def test_raw_moment_fit_equals_gaussian_fit_and_closed_forms_agree(self):
        from .dose_response import anchored
        from _shared.multiplicity import aware_strength, efficiency_limit, plateau, recursion
        rng = np.random.default_rng(4)
        X = rng.normal(size=(50, 3)) + [1., 0., -2.]
        previous = (np.array([.5, 1., 0.]), np.diag([1.5, .7, 1.]))
        for lam in (0., 3.):
            mu, cov = anchored(X.mean(0), X.T @ X / len(X), previous, lam)
            ref = gaussian_fit(X, previous, lam)
            np.testing.assert_allclose(mu, ref[0], atol=1e-12)
            np.testing.assert_allclose(cov, ref[1], atol=1e-12)
        f = .2
        for M in (1, 4, float('inf')):
            self.assertAlmostEqual(recursion(f, M, [0.] * 400)[-1], plateau(f, M), places=6)
            grow = recursion(f, M, [aware_strength(f, M, n) for n in range(1, 301)])
            s = f + (1 - f) / M if M != float('inf') else f
            np.testing.assert_allclose(grow, 1 + np.arange(301) * f * f / s, rtol=1e-10)
            self.assertAlmostEqual(efficiency_limit(f, M), f / s)
        self.assertAlmostEqual(aware_strength(f, 1, 7), (1 + 7 * f * f) / f - 1)


class CopyLossTests(unittest.TestCase):

    def test_recursion_schedules_and_ceiling(self):
        from _shared.multiplicity import aware_strength, recursion as exact_copy
        from .copy_loss import F, KAPPA, ceiling, copy_loss, recursion, schedule
        rounds = 400
        growing = [aware_strength(F, 1, n) for n in range(1, rounds + 1)]
        self.assertEqual(schedule('exact', rounds), growing)
        np.testing.assert_allclose(recursion('exact', growing), exact_copy(F, 1, growing), rtol=1e-12)
        np.testing.assert_allclose(recursion('exact', growing), 1 + np.arange(rounds + 1) * F * F, rtol=1e-12)
        # a constant copy loss: the best schedule climbs to the ceiling, and no other schedule passes it
        best = recursion('best', schedule('best', rounds))
        self.assertTrue(np.all(np.diff(best) > 0))
        self.assertAlmostEqual(best[-1] / ceiling(KAPPA), 1, delta=1e-3)
        self.assertLess(recursion('growing', growing).max(), ceiling(KAPPA))
        for strength in (0, 1, 5, 20, 100):
            self.assertLess(recursion('growing', [strength] * rounds).max(), ceiling(KAPPA) + 1e-9)
        # the growing anchor piles up a constant copy loss and ends below generation 0
        self.assertLess(recursion('growing', growing)[-1], 1)
        # a copy loss that fades as 1/n^2 leaves linear growth
        fading = recursion('fading', growing)
        self.assertGreater(fading[-1] / fading[rounds // 2], 1.8)
        self.assertEqual(copy_loss('fading', 2), copy_loss('fading', 1) / 4)

    def test_displacement_has_the_stated_size_and_streams_are_distinct(self):
        from .copy_loss import D, SEED, displacement
        truth_mean, truth_cov = gaussian_truth(D)
        L = np.linalg.cholesky(truth_cov)
        rng = np.random.default_rng(5)
        tau2 = 0.003
        sizes = [.5 * z @ np.linalg.solve(truth_cov, z) for z in (displacement(rng, L, tau2) for _ in range(20000))]
        self.assertAlmostEqual(np.mean(sizes) / tau2, 1, delta=.03)
        first = [np.random.default_rng([SEED, 3, k]).normal() for k in range(5)]
        self.assertEqual(len(set(first)), 5)
        self.assertEqual(np.random.default_rng([SEED, 3]).normal(), first[0])      # why arm streams start at 1


if __name__=='__main__': unittest.main()
