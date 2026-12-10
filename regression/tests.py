"""python3 -m unittest regression.tests -v"""
import unittest

import numpy as np

from . import simulate as s


class Tests(unittest.TestCase):
    def test_learning_curve_inverts(self):
        for m in (500, 3_000, 10_000, 170_000, 2_000_000):
            self.assertAlmostEqual(float(s.effective_size(s.learning_curve(m))) / m, 1, places=9)

    def test_best_capacity_grows_as_the_square_root(self):
        self.assertAlmostEqual(s.best_capacity(16 * s.N) / s.best_capacity(s.N), 4, delta=.25)
        self.assertAlmostEqual(np.log(s.learning_curve(s.N) / s.learning_curve(16 * s.N)) / np.log(16), .5, delta=.02)

    def test_gram_matrices_match_sampled_rows(self):
        """A fit from sampled Gram matrices has the same risk as a fit to sampled rows of all D features."""
        rng, k, rows, runs = np.random.default_rng(0), 6, 60, 4000
        previous = rng.standard_normal((runs, k)) * .1
        fast = s.risk(s.fit(rng, previous, k, rows // 2, rows // 2, s.RESIDUAL[k - 1]))
        slow = []
        for run in range(runs):
            x = rng.standard_normal((rows, s.D))
            y = np.empty(rows)
            y[:rows // 2] = x[:rows // 2] @ s.THETA + rng.standard_normal(rows // 2)
            y[rows // 2:] = x[rows // 2:, :k] @ previous[run] + np.sqrt(s.RESIDUAL[k - 1]) * rng.standard_normal(rows // 2)
            slow.append(s.risk(np.linalg.lstsq(x[:, :k], y, rcond=None)[0]))
        error = np.hypot(fast.std() / np.sqrt(runs), np.std(slow) / np.sqrt(runs))
        self.assertLess(abs(fast.mean() - np.mean(slow)), 4 * error)

    def test_generation_zero_is_the_closed_form(self):
        rng, runs = np.random.default_rng(1), 4000
        for k in (5, 20, 80):
            risks = s.risk(s.fit(rng, np.zeros((runs, k)), k, s.N, 0, 0.))
            self.assertLess(abs(risks.mean() - s.BIAS[k - 1] - s.noise(k, s.N)), 4 * risks.std() / np.sqrt(runs))

    def test_fixed_capacity_prediction_is_the_papers_formula(self):
        for f in (.2, .5, .8):
            n = np.arange(31)
            formula = s.BIAS[39] + s.noise(40, s.N) / (1 + n * f * f)
            np.testing.assert_allclose(s.predict(lambda g: 40, f, 30), formula, rtol=1e-12)

    def test_lineage_follows_the_prediction(self):
        for arm in ('20', 'grow'):
            capacity = s.schedule(arm, .5)
            risks = s.lineage(capacity, .5, 12, 2000, np.random.default_rng(2))
            gap = np.abs(risks.mean(1) - s.predict(capacity, .5, 12))
            self.assertTrue(np.all(gap < 4 * risks.std(1) / np.sqrt(risks.shape[1])), gap)


if __name__ == '__main__':
    unittest.main()
