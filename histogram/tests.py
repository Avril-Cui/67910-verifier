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


class RateTests(unittest.TestCase):
    """histogram/rates.py: lineages whose resolution grows at a chosen rate."""

    def test_the_recursions_predict_a_lineage_at_any_rate(self):
        from . import levels, rates
        levels.tables()
        f, generations = .5, 40
        for rate in (0, .5, 1):
            ks = levels.schedule(rate, f, generations)
            risks = levels.lineage(ks, f, 300, np.random.default_rng(3)).mean(1)
            systematic, noise = rates.predicted_risk(ks, f)
            np.testing.assert_allclose(systematic + noise, risks, rtol=.04)
            self.assertAlmostEqual(noise[0] / (levels.NOISE[ks[0] - 1] / levels.N), 1)
        # with a fixed resolution the two recursions are the paper's B + V_0 / (1 + n f^2)
        ks = levels.schedule(0, f, generations)
        systematic, noise = rates.predicted_risk(ks, f)
        np.testing.assert_allclose(systematic, levels.BIAS[ks[0] - 1], rtol=1e-9)
        np.testing.assert_allclose(noise, noise[0] / (1 + np.arange(generations + 1) * f * f), rtol=1e-9)

    def test_rates_and_exponent(self):
        from . import levels, rates
        levels.tables()
        self.assertEqual((rates.RATES[0], rates.RATES[-1], len(rates.RATES)), (0, 1, 9))
        fast, slow = levels.schedule(1, .8, 3000), levels.schedule(.5, .8, 3000)
        self.assertAlmostEqual(fast[-1] / fast[0], (1 + 3000 * .64) ** (1 / 3), delta=.2)
        self.assertAlmostEqual(slow[-1] / slow[0], (1 + 3000 * .64) ** (1 / 6), delta=.1)
        evidence = np.geomspace(1, 1000, 50)
        self.assertAlmostEqual(rates.exponent(evidence, 3 * evidence ** .5), .5)


if __name__ == '__main__':
    unittest.main()
