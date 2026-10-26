"""New exact-N protocol, independent validation and three-curve comparisons."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse,json,hashlib
from pathlib import Path
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from week2.core import flatten,unpack
from week2.method2.fixed_budget.core import Budget,simulate_gaussian,simulate_logistic

ROOT=Path(__file__).resolve().parent
CASES={'gaussian':None,'logistic_balanced':.5,'logistic_minority':.1}
VALIDATION=102025
TEST=112025
LAMBDAS=(1.,10.,30.)


def fingerprint():
    repo=ROOT.parents[2]
    paths=(ROOT/'core.py',ROOT/'run.py',repo/'week2/core.py',repo/'classification/model.py',
           repo/'classification/method2/model.py')
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def simulate(case,c,lam,seed,start,count,final_only=False):
    if case=='gaussian': return simulate_gaussian(c,lam,seed,start,count,final_only)
    return simulate_logistic(c,lam,CASES[case],seed,start,count,final_only)


def validate_task(payload):
    case,c,lam,count=payload
    r=simulate(case,c,lam,VALIDATION,0,count,True)['method2']
    key='sampled_nll' if case=='gaussian' else 'sampled_ce'
    a=r[key][:,-1]
    return dict(strength=lam,validation_loss=float(a.mean()),se=float(a.std(ddof=1)/np.sqrt(count)))


def test_task(payload):
    case,c,lam,start,count=payload
    return start,simulate(case,c,lam,TEST,start,count)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--rounds',type=int,default=100)
    p.add_argument('--trajectories',type=int,default=200)
    p.add_argument('--validation-trajectories',type=int,default=30)
    p.add_argument('--batch',type=int,default=200)
    p.add_argument('--fresh',type=int,default=40)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        from week2.method2.fixed_budget.plotting import plot_and_report
        plot_and_report(args.out); return
    c=Budget(batch=args.batch,fresh=args.fresh,rounds=args.rounds); c.validate()
    if min(args.trajectories,args.validation_trajectories,args.workers)<1: p.error('positive counts required')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        valjobs={}; validations={}; settings={}
        signature=dict(config=asdict(c),trajectories=args.trajectories,
            validation_trajectories=args.validation_trajectories,validation_seed=VALIDATION,
            test_seed=TEST,code_hash=fingerprint(),lambdas=list(LAMBDAS))
        for case in CASES:
            folder=args.out/case; folder.mkdir(exist_ok=True)
            valpath=folder/'validation.json'
            if args.resume and valpath.exists():
                saved=json.loads(valpath.read_text())
                if saved['signature']!=signature: raise ValueError('changed settings: use new --out')
                settings[case]=saved['selected_strength']; continue
            if valpath.exists(): raise ValueError('results exist: use --resume')
            validations[case]=[]
            for lam in LAMBDAS:
                f=pool.submit(validate_task,(case,c,lam,args.validation_trajectories)); valjobs[f]=case
        for f in as_completed(valjobs):
            case=valjobs[f]; r=f.result(); validations[case].append(r)
            print(f'{case} validation: {r}',flush=True)
        for case,rows in validations.items():
            best=min(rows,key=lambda r:(r['validation_loss'],r['strength']))
            settings[case]=best['strength']
            (args.out/case/'validation.json').write_text(json.dumps(dict(signature=signature,
                selected_strength=settings[case],candidates=sorted(rows,key=lambda r:r['strength']),
                criterion='Minimum final sampled loss on independent clean validation data; no test tuning.'),indent=2)+'\n')
        jobs={}
        for case in CASES:
            print(f'{case}: selected constant lambda {settings[case]:g}',flush=True)
            for start in range(0,args.trajectories,25):
                count=min(25,args.trajectories-start)
                shard=args.out/case/'shards'/f'{start:04d}_{start+count:04d}'
                if args.resume and (shard/'run.json').exists():
                    saved=json.loads((shard/'run.json').read_text())
                    if saved['signature']!=signature or saved['strength']!=settings[case]:
                        raise ValueError('changed shard settings')
                    continue
                f=pool.submit(test_task,(case,c,settings[case],start,count)); jobs[f]=(case,shard,count)
        for f in as_completed(jobs):
            case,shard,count=jobs[f]; start,r=f.result(); shard.mkdir(parents=True,exist_ok=True)
            np.savez_compressed(shard/'trajectories.npz',**flatten(r))
            (shard/'run.json').write_text(json.dumps(dict(signature=signature,strength=settings[case],
                start=start,count=count),indent=2)+'\n')
            print(f'{case}: saved trajectories {start}:{start+count}',flush=True)
    for case in CASES:
        parts=[]
        for start in range(0,args.trajectories,25):
            count=min(25,args.trajectories-start)
            with np.load(args.out/case/'shards'/f'{start:04d}_{start+count:04d}'/'trajectories.npz') as z:
                parts.append({k:z[k] for k in z.files})
        combined={k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        np.savez_compressed(args.out/case/'trajectories.npz',**combined)
        (args.out/case/'run.json').write_text(json.dumps(dict(signature=signature,
            strength=settings[case],case=case),indent=2)+'\n')
    from week2.method2.fixed_budget.plotting import plot_and_report
    plot_and_report(args.out)


if __name__=='__main__': main()
