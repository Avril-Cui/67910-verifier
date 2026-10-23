"""Schedules, original-study equivalence, no evaluation feedback, saved audits."""
import unittest
from dataclasses import replace
import numpy as np
from classification.method2.simulation import Config, simulate as original
from classification.method2.annealing.core import Update, simulate, audit, update


class AnnealingTests(unittest.TestCase):
    def setUp(self):
        self.c = Config(d=2, batch_size=20, generations=8, trajectories=3,
                        reference_size=30, test_size=48)
        self.rules = {'kl_constant': Update('kl', 10.),
                      'kl_scheduled': Update('kl', 10., .8),
                      'gradient_constant': Update('gradient', .3),
                      'gradient_scheduled': Update('gradient', .3, .6)}

    def test_schedule(self):
        kl, gradient = Update('kl', 10., .8), Update('gradient', 1/11, .8)
        for n in (2, 20, 200, 1000):
            self.assertAlmostEqual(1/(1+kl.value(n)), gradient.value(n))
        self.assertEqual(kl.value(2), 10.)
        self.assertGreater(kl.value(200), kl.value(20))
        with self.assertRaises(ValueError):
            kl.value(1)

    def test_matches_existing_constant_kl_and_audits_all_updates(self):
        for inputs in ('fixed', 'fresh'):
            c = replace(self.c, input_mode=inputs)
            r = simulate(c, self.rules, seed=12, burnin=3)
            old = original(c, 'replenish', {'arrivals_previous': 10.}, seed=12, controls=False)
            np.testing.assert_allclose(r['kl_constant']['parameters'], old['arrivals_previous']['parameters'], atol=0, rtol=0)
            self.assertEqual(audit(r, c, self.rules, seed=12, burnin=3), 3*7*4)

    def test_no_test_or_average_feedback_and_horizon_prefix(self):
        r = simulate(self.c, self.rules, seed=8, burnin=3)
        other = simulate(replace(self.c, test_size=103), self.rules, seed=8,
                         burnin=6, final_only=True, averaging=False)
        extended = simulate(replace(self.c, generations=10), self.rules, seed=8, burnin=3)
        for name in self.rules:
            np.testing.assert_array_equal(r[name]['parameters'], other[name]['parameters'])
            np.testing.assert_array_equal(r[name]['parameters'], extended[name]['parameters'][:8])
        for name in self.rules:
            np.testing.assert_array_equal(r[name+'_average']['parameters'], extended[name+'_average']['parameters'][:8])

    def test_plain_gradient_is_observed_batch_gradient(self):
        rng = np.random.default_rng(0)
        Z = np.c_[rng.normal(size=(11, 2)), np.ones(11)]
        y = rng.integers(0, 2, 11).astype(float)
        theta = rng.normal(size=3)
        rule = Update('gradient', .1, .8)
        new, eta, _ = update(theta, Z, y, Z, rule, 9, .001)
        from classification.model import sigmoid
        expected = theta-eta*(Z.T@(sigmoid(Z@theta)-y)/len(y)+.001*theta)
        np.testing.assert_array_equal(new, expected)


if __name__ == '__main__':
    unittest.main()
