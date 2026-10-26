"""Bernoulli divergences, normalization, endpoints, and original test reconstruction."""
import unittest
from dataclasses import asdict
import numpy as np
from classification.method2.growing.distribution import pointwise_metrics, test_design as reconstruct_test_design
from classification.method2.growing.core import Config
from classification.method2.annealing.core import environment


class DistributionTests(unittest.TestCase):
    def test_identical_and_extreme_logits(self):
        a = np.array([-1000., -2., 0., 3., 1000.])
        for metric in pointwise_metrics(a, a).values():
            np.testing.assert_allclose(metric, 0., atol=1e-14)
        m = pointwise_metrics(-1000., 1000.)
        for value in m.values():
            self.assertTrue(np.isfinite(value))
        self.assertAlmostEqual(m['model_to_truth_kl'], 1000.)
        self.assertAlmostEqual(m['truth_to_model_kl'], 1000.)
        self.assertAlmostEqual(m['jensen_shannon'], np.log(2.))
        self.assertEqual(m['hellinger_squared'], 1.)
        self.assertEqual(m['total_variation'], 1.)

    def test_matches_discrete_probability_definitions(self):
        q, p = np.array([.2, .8]), np.array([.7, .3])
        m = pointwise_metrics(np.log(q[0]/q[1]), np.log(p[0]/p[1]))
        midpoint = (p+q)/2
        self.assertAlmostEqual(m['model_to_truth_kl'], np.sum(p*np.log(p/q)))
        self.assertAlmostEqual(m['truth_to_model_kl'], np.sum(q*np.log(q/p)))
        self.assertAlmostEqual(m['total_variation'], .5*np.abs(p-q).sum())
        self.assertAlmostEqual(m['hellinger_squared'], .5*((np.sqrt(p)-np.sqrt(q))**2).sum())
        self.assertAlmostEqual(m['jensen_shannon'], .5*np.sum(p*np.log(p/midpoint)+q*np.log(q/midpoint)))

    def test_symmetry_bounds_and_marginal_counterexample(self):
        rng = np.random.default_rng(0)
        a, b = rng.normal(size=(3, 40))*4, rng.normal(size=(3, 40))*4
        first, second = pointwise_metrics(a, b), pointwise_metrics(b, a)
        for metric in ('total_variation', 'hellinger_squared', 'jensen_shannon', 'probability_mse'):
            np.testing.assert_allclose(first[metric], second[metric], atol=1e-14)
        np.testing.assert_allclose(first['model_to_truth_kl'], second['truth_to_model_kl'], atol=1e-14)
        self.assertTrue(np.all(first['total_variation']**2 <= first['truth_to_model_kl']/2+1e-14))
        self.assertTrue(np.all(first['hellinger_squared'] <= first['total_variation']+1e-14))
        q = np.array([.1, .9]); p = q[::-1]
        self.assertAlmostEqual(q.mean(), p.mean())
        m = pointwise_metrics(np.log(q/(1-q)), np.log(p/(1-p)))
        self.assertAlmostEqual(m['total_variation'].mean(), .8)

    def test_reconstructs_exact_original_test_design(self):
        c = Config(d=2, initial_size=20, trajectories=3, test_size=48)
        for s in range(3):
            Z, a = reconstruct_test_design(asdict(c), 7, s)
            original = environment(c, 7, s)
            np.testing.assert_array_equal(Z, original[3])
            np.testing.assert_array_equal(a, original[4])


if __name__ == '__main__':
    unittest.main()
