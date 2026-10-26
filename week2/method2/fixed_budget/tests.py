import unittest
from dataclasses import replace
import numpy as np
from week2.method2.fixed_budget.core import (Budget,gaussian_fit,gaussian_kl,
    gaussian_truth,gaussian_metrics,simulate_gaussian,simulate_logistic)


class FixedBudgetTests(unittest.TestCase):
    def config(self,**kw):
        return replace(Budget(batch=30,fresh=6,d=2,rounds=3,test_size=64,reference_size=32),**kw)

    def test_gaussian_solution_matches_independent_raw_moment_equations(self):
        rng=np.random.default_rng(3); X=rng.normal(size=(60,3))+[1,2,-1]
        previous=(np.array([-1.,1.,3.]),np.diag([2.,.5,1.]))
        lam=10.; mu,cov=gaussian_fit(X,previous,lam)
        expected_mean=(X.mean(axis=0)+lam*previous[0])/(1+lam)
        expected_raw=(X.T@X/len(X)+lam*(previous[1]+np.outer(previous[0],previous[0])))/(1+lam)
        np.testing.assert_allclose(mu,expected_mean,atol=1e-14)
        np.testing.assert_allclose(cov+np.outer(mu,mu),expected_raw,atol=1e-14)
        self.assertGreater(np.linalg.eigvalsh(cov).min(),0)

    def test_gaussian_limits_and_distribution_metric_identities(self):
        X=np.array([[0.,0.],[1.,0.],[0.,2.],[2.,2.]])
        mu,cov=gaussian_fit(X)
        np.testing.assert_allclose(cov,np.cov(X,rowvar=False,bias=True))
        zero=gaussian_fit(X,(np.ones(2),np.eye(2)),0.)
        np.testing.assert_array_equal(mu,zero[0]); np.testing.assert_array_equal(cov,zero[1])
        r=gaussian_metrics(mu,cov,mu,cov,X)
        for key in ('excess_nll','reverse_kl','mean_squared_error','wasserstein_squared','covariance_relative_mse'):
            self.assertAlmostEqual(r[key],0.,places=12)
        self.assertAlmostEqual(r['variance_ratio'],1.)
        r=gaussian_metrics(mu+1,cov,mu,cov,X)
        self.assertAlmostEqual(r['wasserstein_squared'],2.,places=12)
        self.assertAlmostEqual(r['wasserstein_squared'],r['mean_squared_error']+r['covariance_w2_squared'])

    def test_gaussian_shards_evaluation_and_horizon_invariance(self):
        c=self.config(); a=simulate_gaussian(c,10.,11,0,2)
        b=simulate_gaussian(replace(c,rounds=4,test_size=99),10.,11,1,1)
        for m in a:
            np.testing.assert_array_equal(a[m]['mean'][1:,:4],b[m]['mean'][:,:4])
            np.testing.assert_array_equal(a[m]['covariance'][1:,:4],b[m]['covariance'][:,:4])
            np.testing.assert_array_equal(a[m]['selected_count'],c.batch)
            np.testing.assert_array_equal(a[m]['mean'][:,0],a['fresh_only']['mean'][:,0])

    def test_all_real_gaussian_reduces_to_fresh_only(self):
        a=simulate_gaussian(self.config(fresh=30),0.,3,0,2)
        for m in a:
            np.testing.assert_allclose(a[m]['mean'],a['fresh_only']['mean'],atol=1e-14)
            np.testing.assert_allclose(a[m]['covariance'],a['fresh_only']['covariance'],atol=1e-14)

    def test_logistic_exact_budget_and_all_real_reduction(self):
        a=simulate_logistic(self.config(fresh=30),0.,.1,3,0,2)
        for m in a:
            np.testing.assert_allclose(a[m]['parameters'],a['fresh_only']['parameters'],atol=5e-7)
            np.testing.assert_array_equal(a[m]['selected_count'],30)

    def test_logistic_prefixes_and_evaluation_do_not_change_training(self):
        c=self.config(); a=simulate_logistic(c,10.,.5,4,0,2)
        b=simulate_logistic(replace(c,rounds=4,test_size=91),10.,.5,4,1,1)
        for m in a:
            np.testing.assert_array_equal(a[m]['parameters'][1:,:4],b[m]['parameters'][:,:4])


if __name__=='__main__': unittest.main()
