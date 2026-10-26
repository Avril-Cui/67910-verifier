"""Protocol invariants and independently checked selection mathematics."""
import unittest
from dataclasses import replace
import numpy as np
from classification.model import fit, sigmoid, predictive_kl
from classification.simulation import augment
from week2.core import Config, budget_select, confidence_indices, simulate, metric_values

SETTINGS = dict(constant_kl=dict(initial=10.,exponent=0.),
                scheduled_kl=dict(initial=10.,exponent=.6),
                scheduled_gradient=dict(initial=.5,exponent=.6))


class ProtocolTests(unittest.TestCase):
    def config(self, **kw):
        return replace(Config(d=2,initial_size=30,arrivals=30,fresh_count=6,
                              budget=15,rounds=3,reference_size=40,test_size=64,
                              search_steps=3),**kw)

    def test_exact_budget_kl_and_uniform_candidate(self):
        rng = np.random.default_rng(1)
        Z, R = augment(rng.normal(size=(40,2))), augment(rng.normal(size=(50,2)))
        y = rng.integers(0,2,40).astype(float)
        anchor = np.array([.5,-.7,.2])
        choice = budget_select(Z,y,R,anchor,20,rng.random(40),steps=4)
        self.assertEqual(len(np.unique(choice.indices)),20)
        exact = fit(Z[choice.indices],np.ones(20),y[choice.indices])
        np.testing.assert_allclose(choice.theta,exact.theta,atol=2e-7)
        self.assertAlmostEqual(choice.kl,predictive_kl(R@anchor,R@exact.theta),places=9)
        self.assertLessEqual(choice.kl,choice.random_kl+1e-14)

    def test_no_discard_equals_unfiltered(self):
        r = simulate(self.config(budget=30),SETTINGS,5,0,1)
        for m in ('kl_frozen','kl_previous','confidence','constant_kl'):
            if m == 'constant_kl':
                continue
            np.testing.assert_allclose(r[m]['parameters'],r['all_arrivals']['parameters'],atol=2e-7)
        np.testing.assert_allclose(r['random_budget']['parameters'],r['all_arrivals']['parameters'],atol=2e-7)

    def test_evaluation_and_horizon_do_not_change_training(self):
        c = self.config()
        a = simulate(c,SETTINGS,9,0,1)
        b = simulate(replace(c,test_size=99,rounds=5),SETTINGS,9,0,1)
        for m in a:
            np.testing.assert_array_equal(a[m]['parameters'],b[m]['parameters'][:,:4])
            np.testing.assert_array_equal(a[m]['indices'],b[m]['indices'][:,:4])

    def test_shards_and_method_order_are_identical(self):
        c = self.config(rounds=2)
        a = simulate(c,SETTINGS,8,0,2)
        b = simulate(c,SETTINGS,8,1,1,methods=tuple(reversed(tuple(a))))
        for m in a:
            for k in a[m]:
                np.testing.assert_array_equal(a[m][k][1:],b[m][k])

    def test_oracle_uses_all_fresh_rows_and_shared_initialization(self):
        c = self.config()
        r = simulate(c,SETTINGS,2,0,1)
        for m in r:
            np.testing.assert_array_equal(r[m]['parameters'][:,0],r['random_budget']['parameters'][:,0])
        np.testing.assert_array_equal(r['oracle_real']['selected_count'][0],
                                     c.initial_size+c.fresh_count*np.arange(c.rounds+1))
        for m in ('kl_frozen','kl_previous','confidence','random_budget','constant_kl',
                  'scheduled_kl','scheduled_gradient'):
            np.testing.assert_array_equal(r[m]['selected_count'][0,1:],c.budget)
            self.assertTrue(np.all(r[m]['selected_real_share'][0,1:]>=0))

    def test_metrics_identities_and_minority_missing_predictions(self):
        rng = np.random.default_rng(2)
        Z = augment(rng.normal(size=(100,2)))
        truth, theta = np.array([1.,0.,-.2]),np.array([-.2,.3,-.8])
        r = metric_values(theta,Z,truth,np.zeros(100))
        q = sigmoid(Z@truth)
        np.testing.assert_allclose(r['brier']-np.mean(q*(1-q)),r['excess_brier'],atol=1e-15)
        self.assertLessEqual(r['tv']**2,r['excess_ce']/2+1e-14)
        for k in ('excess_ce','reverse_kl','excess_brier','tv','hellinger_squared','js'):
            self.assertAlmostEqual(metric_values(truth,Z,truth,np.zeros(100))[k],0.,places=14)
        r = metric_values(np.array([0.,0.,-1000.]),Z,truth,np.zeros(100))
        self.assertTrue(np.isnan(r['positive_precision']))
        self.assertEqual(r['minority_recall'],0.)
        self.assertTrue(np.isfinite(r['reverse_kl']))

    def test_confidence_uses_observed_label(self):
        Z = np.array([[2.,1.],[-2.,1.],[1.,1.],[-1.,1.]])
        y = np.array([1.,1.,0.,0.])
        ids = confidence_indices(Z,y,np.array([1.,0.]),2,np.arange(4))
        np.testing.assert_array_equal(ids,[0,3])

    def test_constant_lambda_sweep_preserves_exogenous_draws(self):
        c=self.config()
        a=simulate(c,SETTINGS,11,0,2,methods=('constant_kl',))['constant_kl']
        settings={'constant_kl':dict(initial=1.,exponent=0.)}
        b=simulate(c,settings,11,0,2,methods=('constant_kl',))['constant_kl']
        np.testing.assert_array_equal(a['parameters'][:,0],b['parameters'][:,0])
        np.testing.assert_array_equal(a['indices'],b['indices'])
        self.assertFalse(np.allclose(a['parameters'][:,1:],b['parameters'][:,1:]))
        from week2.kl_sweep import audit_saved
        from dataclasses import asdict
        check=audit_saved(asdict(c),11,b,1.)
        self.assertEqual(check['saved_updates_checked'],2*c.rounds)
        bad={k:v.copy() for k,v in b.items()}
        bad['parameters'][0,1,0]+=.1
        with self.assertRaises(AssertionError):
            audit_saved(asdict(c),11,bad,1.)

    def test_clean_presentation_does_not_plot_removed_methods(self):
        from week2.plotting import MAIN,STYLES
        self.assertTrue({'kl_1','kl_10','kl_30'}.issubset(MAIN))
        for method in ('scheduled_kl','kl_frozen','kl_previous','confidence'):
            self.assertNotIn(method,STYLES)


if __name__ == '__main__':
    unittest.main()
