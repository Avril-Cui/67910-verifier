"""Gradient identity, cross-fitting, actual fits, exact KL, and no test feedback."""
import unittest
from dataclasses import replace
import numpy as np
from classification.model import fit, sigmoid, predictive_kl
from classification.gradient.core import gradients, propose_half, select_gradient, arrival_gradient_step
from classification.gradient.simulation import Config, simulate


def audit(result, c, delta, kl_delta, step_delta):
    reference = result['_audit']['reference_Z']
    checked = 0
    for name in ('gradient_select', 'kl_only', 'arrival_gradient'):
        r = result[name]
        cap = dict(gradient_select=delta, kl_only=kl_delta, arrival_gradient=step_delta)[name]
        assert np.isfinite(r['parameters']).all()
        assert np.isfinite(r['excess_ce']).all()
        np.testing.assert_array_equal(r['admitted'][1:], r['mask'][1:].sum(axis=-1))
        np.testing.assert_allclose(np.diff(r['history_size'], axis=0), r['admitted'][1:])
        for s in range(c.trajectories):
            logits = r['parameters'][:, s]@reference[s].T
            actual = np.array([predictive_kl(logits[g-1], logits[g]) for g in range(1, c.generations)])
            np.testing.assert_allclose(actual, r['step_kl'][1:, s], atol=1e-10)
            assert (actual <= cap*(1+1e-7)+1e-12).all()
            checked += len(actual)
        if name != 'arrival_gradient':
            assert np.nanmax(r['stationarity']) <= 1.01e-8
            empty = r['admitted'][1:] == 0
            np.testing.assert_allclose(r['parameters'][1:][empty], r['parameters'][:-1][empty], atol=1e-7)
    for selector, random in [('gradient_select', 'random_select'), ('kl_only', 'random_kl')]:
        if random in result:
            np.testing.assert_array_equal(result[selector]['admitted'][1:], result[random]['admitted'][1:])
    return checked


class GradientTests(unittest.TestCase):
    def test_population_gradient_identity(self):
        rng = np.random.default_rng(7)
        Z = np.c_[rng.normal(size=(120, 3)), np.ones(120)]
        current, truth = rng.normal(size=4), rng.normal(size=4)
        p, pstar = sigmoid(Z@current), sigmoid(Z@truth)
        synthetic = p[:,None]*gradients(current,Z,np.ones(120))+(1-p)[:,None]*gradients(current,Z,np.zeros(120))
        np.testing.assert_allclose(synthetic, 0., atol=1e-16)
        real = (p-pstar)[:,None]*Z
        for alpha in (.05, .2, .8):
            observed = alpha*pstar+(1-alpha)*p
            mixed = (p-observed)[:,None]*Z
            np.testing.assert_allclose(mixed.mean(axis=0), alpha*real.mean(axis=0), atol=1e-16)

    def test_opposite_fold_gradient_and_exact_refit(self):
        rng = np.random.default_rng(8)
        Z = np.c_[rng.normal(size=(80, 2)), np.ones(80)]
        y = rng.binomial(1, .5, 80).astype(float)
        hc = np.r_[np.ones(40), np.zeros(40)]
        hs = hc*y
        previous = fit(Z,hc,hs)
        ids = np.arange(40,80)
        folds = np.arange(40)%2
        chosen = select_gradient(Z, ids, y[40:], hc, hs, previous, Z[:30], .01, folds)
        mask = chosen.mask
        cc = hc+np.bincount(ids[mask], minlength=80)
        ss = hs+np.bincount(ids[mask], weights=y[40:][mask], minlength=80)
        exact = fit(Z,cc,ss)
        np.testing.assert_allclose(exact.theta,chosen.fitted.theta,atol=1e-6)
        self.assertLessEqual(predictive_kl(Z[:30]@previous.theta,Z[:30]@chosen.fitted.theta),.01*(1+1e-9))
        # Verify each returned nonempty half improves its opposite-half surrogate.
        from classification.gradient.core import directional_score
        for j in (0,1):
            m = chosen.fold_masks[j]
            self.assertTrue(np.all(folds[m] == j))
            if m.any():
                f=fit(Z,hc+np.bincount(ids[m],minlength=80),
                      hs+np.bincount(ids[m],weights=y[40:][m],minlength=80))
                guide=gradients(previous.theta,Z[ids[folds!=j]],y[40:][folds!=j])
                score=directional_score(guide,f.theta-previous.theta,previous.hessian)
                self.assertLess(score,0.)
                self.assertAlmostEqual(score,chosen.fold_scores[j],places=8)

    def test_full_arrival_gradient_step_backtracking(self):
        rng=np.random.default_rng(9)
        Z=np.c_[rng.normal(size=(60,2)),np.ones(60)]
        theta=np.array([.2,-.3,.1]); y=rng.binomial(1,.6,60)
        candidate,D,used=arrival_gradient_step(theta,Z,y,Z,step=1.,delta=1e-5)
        self.assertLessEqual(D,1e-5*(1+1e-9))
        self.assertLess(used,1.)
        self.assertLess(gradients(theta,Z,y).mean(axis=0)@(candidate-theta),0.)

    def test_literal_recursive_fit_and_no_test_feedback(self):
        c=Config(d=2,batch_size=40,generations=6,trajectories=2,reference_size=32,test_size=64)
        for mode in ('fixed','fresh'):
            cc=replace(c,input_mode=mode)
            a=simulate(cc,trace=True,seed=13)
            self.assertGreater(audit(a,cc,.005,.005,.02),0)
            b=simulate(replace(cc,test_size=127),seed=13)
            for name in a:
                if name.startswith('_'):
                    continue
                np.testing.assert_array_equal(a[name]['parameters'],b[name]['parameters'])
            for name in ('gradient_select','kl_only','unfiltered','random_select','random_kl'):
                for s in range(c.trajectories):
                    all_Z,all_y=[],[]
                    for entry in (e for e in a['_trace'][name] if e['s']==s):
                        m=entry['mask']; all_Z.extend(entry['Z'][entry['ids'][m]]); all_y.extend(entry['y'][m])
                        literal=fit(np.asarray(all_Z),np.ones(len(all_y)),np.asarray(all_y))
                        np.testing.assert_allclose(literal.theta,a[name]['parameters'][entry['g'],s],atol=1e-6)

    def test_all_real_and_no_real_endpoints(self):
        c=Config(d=2,batch_size=40,generations=4,trajectories=2,reference_size=24,test_size=64)
        a=simulate(replace(c,real_fraction=1.),seed=2)
        np.testing.assert_allclose(a['unfiltered']['parameters'],a['oracle_real']['parameters'],atol=1e-7)
        b=simulate(replace(c,real_fraction=0.),seed=2)
        np.testing.assert_allclose(b['oracle_real']['parameters'],b['frozen_initial']['parameters'],atol=1e-7)


if __name__ == '__main__':
    unittest.main()
