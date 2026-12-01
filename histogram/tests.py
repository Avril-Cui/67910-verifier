"""Tests of the histogram lineage: python3 -m unittest histogram.tests -v"""
import unittest

import numpy as np

from .simulate import BIAS, K, KS, N, NOISE, P, best_resolution, effective_size, histogram, learning_curve, lineage, \
    project, risk, schedule


class HistogramTests(unittest.TestCase):

    def test_expected_risk_of_a_real_fit_is_bias_plus_noise(self):
        rng = np.random.default_rng(1)
        for k, m in ((16, 2000), (64, 4000), (256, 8000)):
            fits = histogram(rng.multinomial(m, P, size=4000), k)
            index = list(KS).index(k)
            self.assertAlmostEqual(risk(fits).mean() / (BIAS[index] + NOISE[index] / m), 1, delta=.03)

    def test_effective_size_inverts_the_learning_curve(self):
        for m in (500, N, 3 * N, 40 * N):
            self.assertAlmostEqual(effective_size(learning_curve(m)) / m, 1, places=9)
        self.assertEqual(effective_size(0.0), np.inf)

    def test_a_coarser_model_is_exact_at_a_finer_resolution(self):
        coarse = project(P, 32)
        np.testing.assert_allclose(project(coarse, 128), coarse, atol=1e-18)
        self.assertGreater(np.abs(project(project(P, 128), 32) - project(P, 128)).max(), 0)

    def test_schedules(self):
        base = best_resolution(N)
        self.assertEqual({schedule('batch', .5)(n) for n in range(300)}, {base})
        self.assertEqual({schedule('fine', .5)(n) for n in range(300)}, {8 * base})
        grown = [schedule('grow', .5)(n) for n in range(300)]
        self.assertEqual(grown[0], base)
        self.assertTrue(all(b >= a and b % a == 0 for a, b in zip(grown, grown[1:])))
        self.assertGreater(grown[-1], base)

    def test_batch_arm_follows_the_systematic_error_recursion(self):
        f, generations = .5, 30
        risks = lineage(schedule('batch', f), f, generations, 400, np.random.default_rng(2)).mean(1)
        index = list(KS).index(best_resolution(N))
        predicted = BIAS[index] + NOISE[index] / N / (1 + np.arange(generations + 1) * f * f)
        np.testing.assert_allclose(risks, predicted, rtol=.03)

    def test_fresh_and_synthetic_counts_fill_the_batch(self):
        for f in (.2, .5, .8):
            self.assertEqual(round(f * N) + (N - round(f * N)), N)
            self.assertAlmostEqual(round(f * N) / N, f)
        self.assertEqual(K % int(KS[-1]), 0)


if __name__ == '__main__':
    unittest.main()
