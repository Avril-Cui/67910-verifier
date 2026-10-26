"""Independently reconstruct saved arrivals; audit every saved trained update.

Does not call simulate(), subset search, or the logistic fitting solver. Uses
stored parameters and row indices to reconstruct gradients and observed data.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
from pathlib import Path
import platform
import numpy as np
from classification.model import sigmoid, prevalence_intercept, predictive_kl
from classification.simulation import augment
from classification.method2.model import objective_gradient_hessian
from classification.method2.annealing.core import Update
from week2.core import unpack, metric_values


def audit(root):
    report = dict(python=platform.python_version(),numpy=np.__version__,cases={},
                  scope='Reconstruct every saved trajectory, own-generator label, selected row and update; no refitting.')
    for case in ('balanced','minority'):
        folder=Path(root)/case
        meta=json.loads((folder/'run.json').read_text()); c=meta['config']
        with np.load(folder/'trajectories.npz') as z:
            data=unpack(z)
        truth=np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(c['prevalence'],1.5)]
        maximum_gradient=0.; maximum_metric_error=0.; count=0
        for s in range(meta['trajectories']):
            r0,ra,rr,rt,rp=[np.random.default_rng([meta['test_seed'],s,j]) for j in range(5)]
            Z0=augment(r0.normal(size=(c['initial_size'],c['d'])))
            y0=(r0.random(c['initial_size'])<sigmoid(Z0@truth)).astype(float)
            R=augment(rr.normal(size=(c['reference_size'],c['d'])))
            test=augment(rt.normal(size=(c['test_size'],c['d'])))
            test_y=(rt.random(c['test_size'])<sigmoid(test@truth)).astype(float)
            O=[Z0]; v=[y0]
            initial=data['frozen_initial']['parameters'][s,0]
            initial_grad=Z0.T@(sigmoid(Z0@initial)-y0)/len(y0)+c['ridge']*initial
            assert np.max(np.abs(initial_grad))<1.1e-8
            for n in range(1,c['rounds']+1):
                Z=augment(ra.normal(size=(c['arrivals'],c['d'])))
                origin=np.zeros(c['arrivals'],dtype=bool)
                origin[ra.permutation(c['arrivals'])[:c['fresh_count']]]=True
                fresh_y=(ra.random(c['arrivals'])<sigmoid(Z@truth)).astype(float)
                uniform=ra.random(c['arrivals']); priority=rp.random(c['arrivals'])
                O.append(Z[origin]); v.append(fresh_y[origin])
                expected_random=np.argsort(priority,kind='stable')[:c['budget']]
                for method,r in data.items():
                    prev=r['parameters'][s,n-1]; theta=r['parameters'][s,n]
                    if method=='frozen_initial':
                        np.testing.assert_array_equal(theta,initial)
                        continue
                    if method=='oracle_real':
                        A,y=np.vstack(O),np.concatenate(v)
                        grad=A.T@(sigmoid(A@theta)-y)/len(y)+c['ridge']*theta
                        assert r['selected_count'][s,n]==len(y)
                    else:
                        y=(uniform<sigmoid(Z@prev)).astype(float)
                        y[origin]=fresh_y[origin]
                        ids=np.arange(c['arrivals']) if method=='all_arrivals' else r['indices'][s,n]
                        assert len(np.unique(ids))==len(ids) and ids.min()>=0 and ids.max()<len(y)
                        assert r['selected_count'][s,n]==len(ids)
                        np.testing.assert_allclose(r['selected_real_share'][s,n],origin[ids].mean(),atol=0)
                        if c['fresh_count']:
                            np.testing.assert_allclose(r['retained_real_fraction'][s,n],origin[ids].sum()/c['fresh_count'],atol=0)
                        A,vv=Z[ids],y[ids]
                        if method in ('constant_kl','scheduled_kl','scheduled_gradient','random_budget'):
                            np.testing.assert_array_equal(ids,expected_random)
                        if method=='confidence':
                            confidence=np.where(y>.5,sigmoid(Z@initial),1-sigmoid(Z@initial))
                            assert confidence[ids].min()>=np.partition(confidence,-c['budget'])[-c['budget']]-1e-15
                        if method in ('kl_frozen','kl_previous'):
                            anchor=initial if method=='kl_frozen' else prev
                            D=predictive_kl(R@anchor,R@theta)
                            np.testing.assert_allclose(D,r['selection_kl'][s,n],atol=1e-13)
                            assert D<=r['random_candidate_kl'][s,n]+1e-12
                        if method in ('constant_kl','scheduled_kl'):
                            strength=Update('kl',**meta['settings'][method]).value(n+1)
                            _,grad,_=objective_gradient_hessian(theta,A,np.ones(len(vv)),vv,
                                R,sigmoid(R@prev),strength,c['ridge'])
                            assert strength==r['update_value'][s,n]
                        elif method=='scheduled_gradient':
                            step=Update('gradient',**meta['settings'][method]).value(n+1)
                            g=A.T@(sigmoid(A@prev)-vv)/len(vv)+c['ridge']*prev
                            np.testing.assert_allclose(theta,prev-step*g,atol=1e-14)
                            grad=np.zeros_like(theta)
                        else:
                            grad=A.T@(sigmoid(A@theta)-vv)/len(vv)+c['ridge']*theta
                    norm=float(np.max(np.abs(grad)))
                    maximum_gradient=max(maximum_gradient,norm)
                    assert norm<1.1e-8,(case,s,n,method,norm)
                    np.testing.assert_allclose(r['step_kl'][s,n],predictive_kl(R@prev,R@theta),atol=1e-13)
                    count+=1
            # Audit risk metrics at all rounds in a deterministic trajectory subset;
            # final metrics are audited for every trajectory.
            rounds=range(c['rounds']+1) if s%25==0 else (0,c['rounds'])
            for method,r in data.items():
                for n in rounds:
                    for key,value in metric_values(r['parameters'][s,n],test,truth,test_y).items():
                        np.testing.assert_allclose(value,r[key][s,n],atol=1e-13,equal_nan=True)
                        if np.isfinite(value):
                            maximum_metric_error=max(maximum_metric_error,abs(value-r[key][s,n]))
        report['cases'][case]=dict(saved_updates_checked=count,
            maximum_original_objective_gradient=maximum_gradient,
            maximum_reconstructed_metric_error=maximum_metric_error,
            source_hash=meta['code_hash'])
        print(f'{case}: audited {count} updates; max gradient {maximum_gradient:.3g}',flush=True)
    (Path(root)/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'archive/original_runs')
    audit(p.parse_args().root)
