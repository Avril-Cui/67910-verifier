"""Fixed, predeclared lambda sensitivity on the original test trajectories.

Keeps the original study unchanged; each lambda runs its own recursive process.
Lambda 10 is reused only after equality checks against its saved trajectory.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.simulation import augment
from classification.method2.model import objective_gradient_hessian
from week2.core import Config, simulate, flatten, unpack

LAMBDAS=(1.,10.,30.)


def fingerprint():
    root=Path(__file__).resolve().parent
    paths=(root/'kl_sweep.py',root/'core.py',root.parent/'classification/model.py',
           root.parent/'classification/method2/model.py',
           root.parent/'classification/method2/annealing/core.py')
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def task(payload):
    config,seed,start,count,strength=payload
    result=simulate(Config(**config),{'constant_kl':dict(initial=strength,exponent=0.)},
                    seed,start,count,methods=('constant_kl',))
    return start,result['constant_kl']


def audit_saved(config,seed,r,strength):
    """Independent saved-data reconstruction without simulation or refitting."""
    c=Config(**config)
    truth=np.r_[1.5,np.zeros(c.d-1),prevalence_intercept(c.prevalence,1.5)]
    maximum=0.; checked=0
    for s in range(len(r['parameters'])):
        ra=np.random.default_rng([seed,s,1]); rr=np.random.default_rng([seed,s,2])
        rp=np.random.default_rng([seed,s,4])
        R=augment(rr.normal(size=(c.reference_size,c.d)))
        for n in range(1,c.rounds+1):
            Z=augment(ra.normal(size=(c.arrivals,c.d)))
            origin=np.zeros(c.arrivals,dtype=bool)
            origin[ra.permutation(c.arrivals)[:c.fresh_count]]=True
            fresh=(ra.random(c.arrivals)<sigmoid(Z@truth)).astype(float)
            uniform=ra.random(c.arrivals)
            ids=np.argsort(rp.random(c.arrivals),kind='stable')[:c.budget]
            np.testing.assert_array_equal(ids,r['indices'][s,n])
            prev=r['parameters'][s,n-1]; theta=r['parameters'][s,n]
            y=(uniform<sigmoid(Z@prev)).astype(float); y[origin]=fresh[origin]
            _,grad,_=objective_gradient_hessian(theta,Z[ids],np.ones(len(ids)),y[ids],
                                R,sigmoid(R@prev),strength,c.ridge)
            norm=float(np.max(np.abs(grad))); maximum=max(maximum,norm)
            assert norm<1.1e-8
            assert r['selected_count'][s,n]==c.budget
            checked+=1
    return dict(saved_updates_checked=checked,maximum_objective_gradient=maximum)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if args.workers<1:
        p.error('positive worker count required')
    for case in ('balanced','minority'):
        folder=args.root/case
        meta=json.loads((folder/'run.json').read_text())
        config=meta['config']; reps=meta['trajectories']; seed=meta['test_seed']
        with np.load(folder/'trajectories.npz') as z:
            old={k.split('__')[1]:z[k] for k in z.files if k.startswith('constant_kl__')}
        out=folder/'constant_kl_sweep'; out.mkdir(exist_ok=True)
        signature=dict(config=config,trajectories=reps,seed=seed,lambdas=LAMBDAS,
                       source_hash=meta['code_hash'],sweep_hash=fingerprint())
        # JSON roundtrip normalizes tuple fields before signature comparison.
        signature=json.loads(json.dumps(signature))
        if args.resume and (out/'run.json').exists():
            if json.loads((out/'run.json').read_text())['signature']!=signature:
                raise ValueError('sweep configuration changed; use a new results root')
            print(f'{case}: reusing completed constant-KL sweep',flush=True)
            continue
        if (out/'run.json').exists():
            raise ValueError('sweep exists; use --resume')
        results={}
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs={}
            for strength in LAMBDAS:
                if strength==meta['settings']['constant_kl']['initial']:
                    results[f'kl_{strength:g}']=old
                    # Re-run a complete trajectory to verify reuse under identical
                    # initialization, selection, reference, and own-generator rules.
                    _,check=task((config,seed,0,1,strength))
                    for key in check:
                        np.testing.assert_array_equal(check[key],old[key][:1])
                    continue
                for start in range(0,reps,25):
                    future=pool.submit(task,(config,seed,start,min(25,reps-start),strength))
                    jobs[future]=strength
            shards={x:[] for x in LAMBDAS}
            for future in as_completed(jobs):
                strength=jobs[future]; start,r=future.result()
                shards[strength].append((start,r))
                print(f'{case}: lambda={strength:g}, trajectories {start}:{start+len(r["parameters"])}',flush=True)
            for strength,parts in shards.items():
                if parts:
                    ordered=[r for _,r in sorted(parts,key=lambda t:t[0])]
                    results[f'kl_{strength:g}']={k:np.concatenate([r[k] for r in ordered]) for k in ordered[0]}
        audits={}
        for strength in LAMBDAS:
            r=results[f'kl_{strength:g}']
            np.testing.assert_array_equal(r['parameters'][:,0],old['parameters'][:,0])
            np.testing.assert_array_equal(r['indices'],old['indices'])
            audits[f'kl_{strength:g}']=audit_saved(config,seed,r,strength)
        np.savez_compressed(out/'trajectories.npz',**flatten(results))
        (out/'run.json').write_text(json.dumps(dict(signature=signature,audits=audits,
            interpretation='All three predeclared lambdas shown; no test-based selection. '
            'Original validation-selected lambda remains 10. Each lambda uses its own generator.'),indent=2)+'\n')
    from week2.plotting import plot_and_report
    plot_and_report(args.root)


if __name__=='__main__':
    main()
