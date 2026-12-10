import unittest
from dataclasses import replace
import numpy as np
from .core import (Config, GROWING, METHODS, gaussian_kde, growing_strength, regularize, simulate, truth, sample, grid,
                   metrics)


class KDETests(unittest.TestCase):
    def test_kde_matches_direct_kernels_on_binned_observations(self):
        c = Config(cells=512, bandwidth=.4)
        x, _, dx = grid(c)
        data = np.array([[-1.98, .1, 2.13]])
        actual = gaussian_kde(data, c)[0]
        indices = np.floor((data[0] + c.half_width) / dx).astype(int)
        direct = np.exp(-.5 * ((x[:, None] - x[indices]) / c.bandwidth) ** 2).sum(axis=1)
        direct /= direct.sum()
        np.testing.assert_allclose(actual, direct, atol=2e-16)

    def test_kl_solution_and_objective_gap_identity(self):
        rng = np.random.default_rng(7)
        q, previous, candidate = rng.dirichlet(np.ones(30), size=3)
        lam = 10.
        optimum = regularize(q, previous, lam)
        combined = q + lam * previous
        self.assertAlmostEqual(float(optimum.sum()), 1.)
        np.testing.assert_allclose(combined / optimum, 1 + lam)
        gap = combined @ np.log(optimum / candidate)
        self.assertAlmostEqual(float(gap), (1 + lam) * float(optimum @ np.log(optimum / candidate)))
        self.assertGreater(gap, 0.)
        np.testing.assert_array_equal(regularize(q, previous, 0), q)

    def test_sampling_and_metrics_match_represented_density(self):
        c = Config()
        p = truth(c)
        u = np.random.default_rng(5).random(200000)
        data = sample(p, u, c)
        x, _, dx = grid(c)
        mean = p @ x
        variance = p @ (x*x + dx*dx/12) - mean*mean
        self.assertAlmostEqual(float(data.mean()), float(mean), delta=.02)
        self.assertAlmostEqual(float(data.var()), float(variance), delta=.04)
        ids = np.floor((data[:100] + c.half_width) / dx).astype(int)[None, :]
        r = metrics(p[None, :], p, ids, c)
        for k in ('grid_kl', 'reverse_kl', 'tv', 'js', 'hellinger_squared', 'wasserstein_1'):
            self.assertAlmostEqual(float(r[k][0]), 0., places=12)
        self.assertAlmostEqual(float(r['variance_ratio'][0]), 1.)

    def test_budget_shared_initialization_and_all_real_zero_lambda(self):
        c = Config(batch=30, fresh=30, rounds=3, cells=128, test_size=32)
        a = simulate(c, 0, 6, 0, 2)
        for m in METHODS:
            np.testing.assert_array_equal(a[m]['density_mass'], a['fresh_only']['density_mass'])
            np.testing.assert_array_equal(a[m]['training_count'], c.batch)

    def test_shards_horizon_and_test_draws_do_not_change_training(self):
        c = Config(batch=30, fresh=6, rounds=3, cells=128, test_size=32)
        a = simulate(c, 10, 6, 0, 2)
        b = simulate(replace(c, rounds=4, test_size=79), 10, 6, 1, 1)
        for m in METHODS:
            np.testing.assert_array_equal(a[m]['density_mass'][1:, :4], b[m]['density_mass'][:, :4])
            np.testing.assert_array_equal(a[m]['density_mass'][:, 0], a['fresh_only']['density_mass'][:, 0])

    def test_growing_anchor_follows_its_schedule_and_leaves_the_other_learners_unchanged(self):
        c = Config(batch=30, fresh=6, rounds=3, cells=128, test_size=32)
        a = simulate(c, 10, 6, 0, 2)
        b = simulate(c, 10, 6, 0, 2, methods=METHODS + (GROWING,))
        for m in METHODS:
            np.testing.assert_array_equal(a[m]['density_mass'], b[m]['density_mass'])
        f = c.fresh / c.batch
        self.assertAlmostEqual(growing_strength(c, 3), (1 + 3 * f * f) / f - 1)
        np.testing.assert_array_equal(b[GROWING]['density_mass'][:, 0], b['fresh_only']['density_mass'][:, 0])
        self.assertFalse(np.array_equal(b[GROWING]['density_mass'], b['method2']['density_mass']))


if __name__ == '__main__': unittest.main()
