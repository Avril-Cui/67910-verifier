"""Independent audit of saved Method 1 updates and matched controls."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
import numpy as np
from classification.model import sigmoid,prevalence_intercept,predictive_kl
from classification.simulation import augment
from classification.method2.model import objective_gradient_hessian
from week2.core import unpack,metric_values


def audit(root):
    result={}
    for case in ('balanced','minority'):
        folder=Path(root)/case; meta=json.loads((folder/'run.json').read_text())
        sig=meta['signature']; c=sig['config']
        with np.load(folder/'trajectories.npz') as z: data=unpack(z)
        truth=np.r_[1.5,np.zeros(c['d']-1),prevalence_intercept(c['prevalence'],1.5)]
        checked=0; maximum=0.; max_violation=0.
        for s in range(sig['trajectories']):
            r0,ra,rr,rt,rp=[np.random.default_rng([sig['test_seed'],s,j]) for j in range(5)]
            Z0=augment(r0.normal(size=(c['initial_size'],c['d'])))
            y0=(r0.random(c['initial_size'])<sigmoid(Z0@truth)).astype(float)
            R=augment(rr.normal(size=(c['reference_size'],c['d'])))
            test=augment(rt.normal(size=(c['test_size'],c['d'])))
            test_y=(rt.random(c['test_size'])<sigmoid(test@truth)).astype(float)
            O=[Z0]; v=[y0]
            for m in data:
                np.testing.assert_array_equal(data[m]['parameters'][s,0],data['frozen_initial']['parameters'][s,0])
            for n in range(1,c['rounds']+1):
                Z=augment(ra.normal(size=(c['arrivals'],c['d'])))
                origin=np.zeros(c['arrivals'],dtype=bool)
                origin[ra.permutation(c['arrivals'])[:c['fresh_count']]]=True
                fresh=(ra.random(c['arrivals'])<sigmoid(Z@truth)).astype(float)
                uniform=ra.random(c['arrivals']); priority=rp.random(c['arrivals'])
                O.append(Z[origin]); v.append(fresh[origin])
                for m,r in data.items():
                    theta=r['parameters'][s,n]; prev=r['parameters'][s,n-1]
                    if m=='frozen_initial':
                        np.testing.assert_array_equal(theta,prev); continue
                    if m=='oracle_real':
                        A=np.vstack(O); y=np.concatenate(v)
                        grad=A.T@(sigmoid(A@theta)-y)/len(y)+c['ridge']*theta
                    else:
                        ids=r['indices'][s,n]; ids=ids[ids>=0]
                        assert len(ids)==r['selected_count'][s,n]
                        if m.startswith(('strict_','capped_')):
                            kind=m.split('_')[0]; f=data[kind+'_filter']
                            assert r['selected_count'][s,n]==f['selected_count'][s,n]
                            assert r['skipped'][s,n]==f['skipped'][s,n]
                            if r['skipped'][s,n]:
                                assert len(ids)==0
                                np.testing.assert_array_equal(theta,prev); checked+=1; continue
                            if m.endswith('filter'):
                                D=predictive_kl(R@prev,R@theta)
                                used=r['delta_used'][s,n]
                                max_violation=max(max_violation,D-used)
                                assert D<=used*(1+1e-10)+1e-13
                                setting=meta['settings'][kind]
                                assert used<=setting['cap']*setting['delta']*(1+1e-10)
                            else:
                                np.testing.assert_array_equal(ids,np.argsort(priority,kind='stable')[:len(ids)])
                        else:
                            np.testing.assert_array_equal(ids,np.argsort(priority,kind='stable')[:c['budget']])
                        assert len(np.unique(ids))==len(ids) and len(ids)<=c['budget']
                        y=(uniform<sigmoid(Z@prev)).astype(float); y[origin]=fresh[origin]
                        A=Z[ids]; y=y[ids]
                        if m=='constant_kl':
                            _,grad,_=objective_gradient_hessian(theta,A,np.ones(len(y)),y,R,sigmoid(R@prev),10.,c['ridge'])
                        else: grad=A.T@(sigmoid(A@theta)-y)/len(y)+c['ridge']*theta
                        np.testing.assert_allclose(r['selected_real_share'][s,n],origin[ids].mean(),atol=0)
                    maximum=max(maximum,float(np.max(np.abs(grad))))
                    assert np.max(np.abs(grad))<=1.1e-8
                    np.testing.assert_allclose(r['step_kl'][s,n],predictive_kl(R@prev,R@theta),atol=1e-13)
                    checked+=1
            for m,r in data.items():
                for k,value in metric_values(r['parameters'][s,-1],test,truth,test_y).items():
                    np.testing.assert_allclose(value,r[k][s,-1],atol=1e-13,equal_nan=True)
        result[case]=dict(saved_updates_checked=checked,maximum_gradient=maximum,
                          maximum_positive_KL_violation=max_violation,source_hash=sig['code_hash'])
        print(f'{case}: {result[case]}',flush=True)
    (Path(root)/'audit.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results')
    audit(p.parse_args().root)
