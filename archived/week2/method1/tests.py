import unittest
from dataclasses import replace
import numpy as np
from classification.model import sigmoid,fit,predictive_kl
from classification.simulation import augment
from week2.core import Config
from week2.method1.core import select,simulate


class SelectionTests(unittest.TestCase):
    def config(self,**kw):
        return replace(Config(d=2,initial_size=30,arrivals=40,fresh_count=8,budget=20,
                              rounds=3,reference_size=32,test_size=64),**kw)

    def test_budget_and_cap_are_hard_constraints(self):
        rng=np.random.default_rng(1)
        Z=augment(rng.normal(size=(50,2))); R=augment(rng.normal(size=(60,2)))
        previous=np.array([1.,-.5,-.2]); y=(rng.random(50)<sigmoid(Z@previous)).astype(float)
        for delta in (.0001,.01,10.):
            for cap in (1.,2.):
                r=select(Z,y,R,previous,delta,cap,20,rng.random(50))
                self.assertLessEqual(r.used,delta*cap)
                if r.ids is None:
                    np.testing.assert_array_equal(r.theta,previous)
                else:
                    self.assertLessEqual(len(r.ids),20)
                    self.assertGreaterEqual(len(r.ids),6)
                    exact=fit(Z[r.ids],np.ones(len(r.ids)),y[r.ids])
                    np.testing.assert_allclose(r.theta,exact.theta,atol=2e-7)
                    D=predictive_kl(R@previous,R@r.theta)
                    self.assertLessEqual(D,r.used*(1+1e-10))
                    self.assertAlmostEqual(D,r.divergence,places=12)

    def test_matched_counts_skips_and_stream_invariance(self):
        c=self.config()
        a=simulate(c,.001,2.,7,0,2)
        b=simulate(replace(c,test_size=99,rounds=4),.001,2.,7,1,1)
        for m in a:
            np.testing.assert_array_equal(a[m]['parameters'][1:,:4],b[m]['parameters'][:,:4])
        for key in ('selected_count','skipped'):
            np.testing.assert_array_equal(a['filter'][key],a['matched_random'][key])
        for s,n in zip(*np.where(a['filter']['skipped']>0)):
            np.testing.assert_array_equal(a['filter']['parameters'][s,n],a['filter']['parameters'][s,n-1])

    def test_failed_search_freezes(self):
        r=simulate(self.config(),1e-30,1.,19,0,1)
        self.assertTrue(np.all(r['filter']['skipped'][:,1:]))
        for m in r:
            np.testing.assert_allclose(r[m]['parameters'],np.repeat(r[m]['parameters'][:,:1],4,axis=1))


if __name__=='__main__': unittest.main()
