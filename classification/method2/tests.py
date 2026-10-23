"""Convex-objective derivatives, recursion, normalization, and information checks."""
import unittest
from dataclasses import replace,asdict
import numpy as np
from classification.model import fit,sigmoid,predictive_kl
from classification.method2.model import fit_regularized,objective_gradient_hessian
from classification.method2.simulation import Config,MODES,POLICIES,simulate


def audit(result,c,mode,strengths):
    R=result['_audit']['reference_Z']
    checks=0
    for name,strength in strengths.items():
        r=result[name]
        assert np.isfinite(r['parameters']).all()
        assert np.isfinite(r['excess_ce']).all()
        assert np.nanmax(r['stationarity']) <= 1.05e-8
        for s in range(c.trajectories):
            a=r['parameters'][:,s]@R[s].T
            for g in range(1,c.generations):
                ref=a[0] if name.endswith('_frozen') else a[g-1]
                D=predictive_kl(ref,a[g])
                np.testing.assert_allclose(D,r['penalty_kl'][g,s],atol=1e-10)
                np.testing.assert_allclose(strength*D,r['penalty_value'][g,s],atol=1e-9)
                checks+=1
        expected=(c.batch_size*np.arange(1,c.generations+1)
                  if name.startswith('history_') and mode!='replace'
                  else np.full(c.generations,c.batch_size))
        np.testing.assert_allclose(r['supervised_rows'],np.broadcast_to(expected[:,None],r['supervised_rows'].shape))
        if strength==0 and 'unfiltered_history' in result:
            baseline='unfiltered_history' if name.startswith('history_') else 'unfiltered_arrivals'
            np.testing.assert_allclose(r['parameters'],result[baseline]['parameters'],atol=1e-7)
    if mode!='replenish' and 'oracle_real' in result:
        np.testing.assert_allclose(result['oracle_real']['parameters'],result['frozen_initial']['parameters'],atol=1e-12)
    return checks


class Method2Tests(unittest.TestCase):
    def test_derivatives_and_exact_objective(self):
        rng=np.random.default_rng(2)
        Z=np.c_[rng.normal(size=(45,3)),np.ones(45)]
        R=np.c_[rng.normal(size=(30,3)),np.ones(30)]
        counts=rng.integers(1,4,45).astype(float)
        successes=rng.binomial(counts.astype(int),.4).astype(float)
        reference=rng.normal(size=4); q=sigmoid(R@reference)
        theta=rng.normal(size=4); strength=2.3; ridge=.003
        value,g,H=objective_gradient_hessian(theta,Z,counts,successes,R,q,strength,ridge)
        eps=1e-5
        numerical_g=[]; numerical_H=[]
        for j in range(4):
            step=np.eye(4)[j]*eps
            plus=objective_gradient_hessian(theta+step,Z,counts,successes,R,q,strength,ridge)
            minus=objective_gradient_hessian(theta-step,Z,counts,successes,R,q,strength,ridge)
            numerical_g.append((plus[0]-minus[0])/(2*eps))
            numerical_H.append((plus[1]-minus[1])/(2*eps))
        np.testing.assert_allclose(g,numerical_g,atol=1e-9)
        np.testing.assert_allclose(H,np.array(numerical_H).T,atol=1e-9)
        self.assertGreater(np.linalg.eigvalsh(H).min(),0.)
        fitted=fit_regularized(Z,counts,successes,R,q,strength,ridge)
        after,grad,hess=objective_gradient_hessian(fitted.theta,Z,counts,successes,R,q,strength,ridge)
        self.assertLess(after,value)
        self.assertLess(np.max(np.abs(grad)),1.01e-8)
        np.testing.assert_allclose(hess,fitted.hessian,atol=1e-12)

    def test_zero_lambda_normalization_strong_anchor_and_extremes(self):
        rng=np.random.default_rng(4)
        Z=np.c_[rng.normal(size=(60,3)),np.ones(60)]
        y=rng.binomial(1,.6,60).astype(float); counts=np.ones(60)
        base=fit(Z,counts,y)
        zero=fit_regularized(Z,counts,y,strength=0.)
        np.testing.assert_array_equal(zero.theta,base.theta)
        R=Z[:40]; anchor=np.array([.3,-.2,.1,-.4]); q=sigmoid(R@anchor)
        weak=fit_regularized(Z,counts,y,R,q,.1)
        strong=fit_regularized(Z,counts,y,R,q,100.)
        self.assertLess(np.linalg.norm(strong.theta-anchor),np.linalg.norm(weak.theta-anchor))
        duplicated=fit_regularized(Z,counts*5,y*5,R,q,2.)
        original=fit_regularized(Z,counts,y,R,q,2.)
        np.testing.assert_allclose(original.theta,duplicated.theta,atol=1e-10)
        for target in (np.zeros(len(R)),np.ones(len(R))):
            f=fit_regularized(Z,counts,y,R,target,10.)
            self.assertTrue(np.isfinite(f.theta).all())

    def test_recursion_actual_stationarity_and_no_test_feedback(self):
        c=Config(d=2,batch_size=40,generations=5,trajectories=2,reference_size=24,test_size=64)
        strengths={p:(.5 if 'frozen' in p else 3.) for p in POLICIES}
        for mode in MODES:
            for inputs in ('fixed','fresh'):
                cc=replace(c,input_mode=inputs)
                a=simulate(cc,mode,strengths,seed=8,trace=True)
                self.assertGreater(audit(a,cc,mode,strengths),0)
                b=simulate(replace(cc,test_size=127),mode,strengths,seed=8)
                for name in strengths:
                    np.testing.assert_array_equal(a[name]['parameters'],b[name]['parameters'])
                    for e in a['_trace'][name]:
                        theta=a[name]['parameters'][e['g'],e['s']]
                        value,g,_=objective_gradient_hessian(theta,e['Z'],e['counts'],e['successes'],
                            e['reference_Z'],sigmoid(e['reference_Z']@e['reference']),e['strength'],c.ridge)
                        self.assertLess(np.max(np.abs(g)),1.05e-8)
                        self.assertAlmostEqual(value,a[name]['objective'][e['g'],e['s']],places=9)

    def test_lambda_zero_controls_and_replacement_scope_equivalence(self):
        c=Config(d=2,batch_size=40,generations=5,trajectories=2,reference_size=24,test_size=64)
        for mode in MODES:
            a=simulate(c,mode,{p:0. for p in POLICIES},seed=3)
            audit(a,c,mode,{p:0. for p in POLICIES})
        b=simulate(c,'replace',{p:2. for p in POLICIES},seed=3)
        for ref in ('frozen','previous'):
            np.testing.assert_array_equal(b['history_'+ref]['parameters'],b['arrivals_'+ref]['parameters'])

    def test_same_replenishment_baseline_as_gradient_study_and_all_real(self):
        from classification.gradient.simulation import Config as GC,simulate as previous_simulate
        c=Config(d=2,batch_size=40,generations=5,trajectories=2,reference_size=24,test_size=64)
        a=simulate(c,'replenish',{p:0. for p in POLICIES},seed=7)
        b=previous_simulate(GC(**asdict(c)),seed=7)
        np.testing.assert_allclose(a['unfiltered_history']['parameters'],b['unfiltered']['parameters'],atol=1e-10)
        np.testing.assert_allclose(a['online_gradient']['parameters'],b['arrival_gradient']['parameters'],atol=1e-10)
        all_real=simulate(replace(c,real_fraction=1.),'replenish',{p:0. for p in POLICIES},seed=7)
        np.testing.assert_allclose(all_real['unfiltered_history']['parameters'],all_real['oracle_real']['parameters'],atol=1e-8)

    def test_extending_horizon_preserves_prefix(self):
        c=Config(d=2,batch_size=40,generations=5,trajectories=2,reference_size=24,test_size=64,input_mode='fresh')
        strengths={'arrivals_previous':10.}
        a=simulate(c,'replenish',strengths,seed=9)
        b=simulate(replace(c,generations=9),'replenish',strengths,seed=9)
        for name in a:
            if name.startswith('_'):
                continue
            for key in ('parameters','excess_ce'):
                np.testing.assert_allclose(a[name][key],b[name][key][:c.generations],atol=1e-12)


if __name__=='__main__':
    unittest.main()
