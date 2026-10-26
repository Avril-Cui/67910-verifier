"""Growing counts, exact fixed-size reduction, fitted audits, and no test feedback."""
import unittest
from dataclasses import replace
import numpy as np
from classification.method2.growing.core import Config, Supply, arrivals, simulate, audit
from classification.method2.annealing.core import Update, simulate as prior_simulate, environment
from classification.method2.simulation import Config as PriorConfig


class GrowingTests(unittest.TestCase):
    def setUp(self):
        self.c = Config(d=2, initial_size=20, rounds=6, trajectories=3,
                        test_size=48, reference_size=30)
        self.supply = Supply(real=4, synthetic_first=16, synthetic_increment=4)
        self.rules = {'scheduled_kl': Update('kl', 10., .6), 'constant_kl': Update('kl', 30.)}

    def test_counts_and_hidden_origins(self):
        supply = Supply()
        self.assertEqual(supply.counts(1), (40, 160))
        self.assertEqual(supply.counts(200), (40, 8120))
        self.assertAlmostEqual(40/sum(supply.counts(200)), 1/204)
        Z0, _, _, _, _, _, truth, rx, ry, ro = environment(self.c, 0, 0)
        for n in range(1, 7):
            Z, real, y, uniform = arrivals(self.c, self.supply, n, truth, rx, ry, ro)
            self.assertEqual(real.sum(), 4)
            self.assertEqual(len(Z), 20+4*(n-1))
            self.assertEqual(uniform.shape, y.shape)

    def test_saved_update_audit_and_horizon_prefix(self):
        r = simulate(self.c, self.supply, self.rules, seed=7)
        self.assertEqual(audit(r, self.c, self.supply, self.rules, seed=7), 3*6*4)
        extended = simulate(replace(self.c, rounds=8, test_size=103), self.supply, self.rules, seed=7)
        for name in r:
            np.testing.assert_array_equal(r[name]['parameters'], extended[name]['parameters'][:7])

    def test_fixed_supply_reproduces_old_scheduled_kl(self):
        old_c = PriorConfig(d=2, batch_size=20, generations=7, trajectories=3,
                            input_mode='fresh', prevalence=.5, real_fraction=.2,
                            reference_size=30, test_size=48)
        r = simulate(self.c, replace(self.supply, synthetic_increment=0), self.rules, seed=9)
        old = prior_simulate(old_c, self.rules, seed=9, averaging=False)
        for name in self.rules:
            np.testing.assert_array_equal(r[name]['parameters'], old[name]['parameters'])
            np.testing.assert_array_equal(r[name]['excess_ce'], old[name]['excess_ce'])

    def test_shards_are_exact_and_baseline_fits_ignore_evaluation(self):
        whole = simulate(self.c, self.supply, self.rules, seed=4)
        c = replace(self.c, trajectories=1, test_size=71)
        part = simulate(c, self.supply, self.rules, seed=4, final_only=True, trajectory_start=2)
        for name in whole:
            np.testing.assert_array_equal(whole[name]['parameters'][:, 2:3], part[name]['parameters'])
        self.assertEqual(audit(part, c, self.supply, self.rules, seed=4, trajectory_start=2), 6*4)


if __name__ == '__main__':
    unittest.main()
