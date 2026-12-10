"""The tests of histogram/rates.py, moved here with it. They ran as part of histogram/tests.py:
put rates.py back in histogram/ and this class back in histogram/tests.py to run them."""
import unittest

import numpy as np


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
