"""Numerical, information-boundary and protected-history checks."""
import unittest
import tempfile
from pathlib import Path
from dataclasses import replace
import numpy as np
from classification.model import fit, sigmoid, predictive_kl
from classification.dynamic.core import (select_arrivals, update_reference,
                                         logits_from_prob)
from classification.dynamic.simulation import Config, POLICIES, simulate


def audit(result, deltas, config):
    checked = 0
    data = result['_audit']
    for p in POLICIES:
        r = result['filter_'+p]
        assert np.isfinite(r['parameters']).all()
        history = r['history_size']
        np.testing.assert_allclose(np.diff(history, axis=0), r['admitted'][1:])
        np.testing.assert_allclose(history[0], config.batch_size-config.holdout)
        assert (np.diff(history, axis=0) >= 0).all()
        np.testing.assert_allclose(r['reference_before'][1:], r['reference_prob'][:-1])
        if 'random_'+p in result:
            np.testing.assert_array_equal(r['admitted'][1:], result['random_'+p]['admitted'][1:])
        for g in range(1, config.generations):
            for s in range(config.trajectories):
                before = r['reference_before'][g, s]
                theta = r['parameters'][g, s]
                candidate = sigmoid(data['reference_Z'][s]@theta)
                actual_kl = predictive_kl(logits_from_prob(before), logits_from_prob(candidate))
                if r['feasible'][g, s]:
                    assert actual_kl <= deltas[p]*(1+1e-7)+1e-12
                    np.testing.assert_allclose(actual_kl, r['selected_kl'][g, s], atol=1e-10)
                    checked += 1
                if r['admitted'][g, s] == 0:
                    np.testing.assert_allclose(theta, r['parameters'][g-1, s], atol=1e-6)
                expected = ((1-config.eta)*before+config.eta*candidate
                            if r['promoted'][g, s] else before)
                np.testing.assert_allclose(r['reference_prob'][g, s], expected, atol=1e-12)
                if p == 'gated' and r['promoted'][g, s]:
                    assert r['validation_improvement'][g, s] > r['promotion_threshold'][g, s]
        if p == 'frozen':
            np.testing.assert_allclose(r['reference_prob'], np.broadcast_to(r['reference_prob'][0], r['reference_prob'].shape))
    return checked


class DynamicTests(unittest.TestCase):
    def test_probability_reference_and_gate(self):
        ref = np.full(40, .5)
        better = np.full(40, .7)
        y = np.ones(40)
        moved, _, promoted, _, _ = update_reference(ref, better, ref, better, y, 'gated')
        self.assertTrue(promoted)
        np.testing.assert_allclose(moved, .54)
        _, _, promoted, _, _ = update_reference(ref, 1-better, ref, 1-better, y, 'gated')
        self.assertFalse(promoted)
        a = update_reference(ref, better, ref, better, y, 'ema')[0]
        b = update_reference(ref, better, ref, better, 1-y, 'ema')[0]
        np.testing.assert_array_equal(a, b)

    def test_selector_refits_actual_history_and_only_deletes_arrivals(self):
        rng = np.random.default_rng(8)
        Z = np.c_[rng.normal(size=(60, 2)), np.ones(60)]
        y = rng.binomial(1, .5, 60).astype(float)
        h = np.r_[np.ones(40), np.zeros(20)]
        hs = h*y
        theta = fit(Z, h, hs).theta
        ref = Z[:24]
        result = select_arrivals(Z, np.arange(40, 60), 1-y[40:], h, hs,
                                 ref, sigmoid(ref@theta), .0001, theta)
        selected_ids = np.arange(40, 60)[result.mask]
        actual = fit(Z, h+np.bincount(selected_ids, minlength=60),
                     hs+np.bincount(selected_ids, weights=(1-y[40:])[result.mask], minlength=60)).theta
        np.testing.assert_allclose(actual, result.theta, atol=1e-6)
        self.assertTrue(result.feasible)
        self.assertLessEqual(result.kl, .0001*(1+1e-9))

    def test_protocol_and_no_test_feedback(self):
        c = Config(d=2, batch_size=40, holdout=10, generations=6, trajectories=3,
                   reference_size=32, test_size=64, search_budget=8)
        ds = {p:.002 for p in POLICIES}
        for mode in ('fixed', 'fresh'):
            cc = replace(c, input_mode=mode)
            a = simulate(cc, ds, seed=33)
            self.assertGreater(audit(a, ds, cc), 0)
            b = simulate(replace(cc, test_size=127), ds, seed=33)
            for name in a:
                if name == '_audit':
                    continue
                np.testing.assert_array_equal(a[name]['parameters'], b[name]['parameters'])
            for p in POLICIES:
                np.testing.assert_array_equal(a['filter_'+p]['promoted'], b['filter_'+p]['promoted'])

    def test_disabled_selection_and_all_real_oracle(self):
        c = Config(d=2, batch_size=40, holdout=10, generations=5, trajectories=2,
                   reference_size=24, test_size=64, real_fraction=1.)
        a = simulate(c, {p:100. for p in POLICIES}, seed=4)
        for p in POLICIES:
            np.testing.assert_allclose(a['filter_'+p]['parameters'], a['unfiltered_split']['parameters'], atol=1e-6)
        np.testing.assert_allclose(a['unfiltered_full']['parameters'], a['oracle_real']['parameters'], atol=1e-6)

    def test_lossless_reference_event_storage(self):
        from classification.dynamic.storage import save, load
        c = Config(d=2, batch_size=40, holdout=10, generations=5, trajectories=2,
                   reference_size=24, test_size=64)
        a = simulate(c, {p:.005 for p in POLICIES}, seed=44)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'result.npz'
            save(path, a)
            b = load(path)
            for name in a:
                self.assertEqual(set(a[name]), set(b[name]))
                for key in a[name]:
                    np.testing.assert_array_equal(a[name][key], b[name][key])


if __name__ == '__main__':
    unittest.main()
