"""Validate moving-reference thresholds; run paired autonomous recursive tests."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse,json,hashlib,time
from pathlib import Path
from dataclasses import asdict,replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from week2.core import Config,simulate as baselines,flatten,unpack
from week2.method1.core import simulate

ROOT=Path(__file__).resolve().parent
VALIDATION=82025
TEST=92025
DELTAS=(.0001,.001,.01)


def fingerprint():
    paths=(ROOT/'run.py',ROOT/'core.py',ROOT.parent/'core.py',
           ROOT.parent.parent/'classification/model.py',ROOT.parent.parent/'classification/method2/model.py')
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def validation_task(payload):
    c,delta,cap,count=payload
    r=simulate(c,delta,cap,VALIDATION,0,count,True)['filter']
    return dict(delta=delta,cap=cap,validation_ce=float(r['sampled_ce'][:,-1].mean()),
        skipped_fraction=float(r['skipped'][:,1:].mean()),
        mean_training_count=float(r['selected_count'][:,1:].mean()))


def test_task(payload):
    c,settings,start,count=payload; result={}
    for name in ('strict','capped'):
        r=simulate(c,settings[name]['delta'],settings[name]['cap'],TEST,start,count)
        for m,values in r.items(): result[name+'_'+m]=values
    old=baselines(c,{'constant_kl':dict(initial=10.,exponent=0.)},TEST,start,count,
                  methods=('constant_kl','random_budget','frozen_initial','oracle_real'))
    result.update(old)
    return start,result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--rounds',type=int,default=100)
    p.add_argument('--trajectories',type=int,default=200)
    p.add_argument('--validation-trajectories',type=int,default=30)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--plot-only',action='store_true')
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        from week2.method1.plotting import plot_and_report
        plot_and_report(args.out); return
    for case,prevalence in (('balanced',.5),('minority',.1)):
        c=replace(Config(),prevalence=prevalence,rounds=args.rounds)
        folder=args.out/case; folder.mkdir(exist_ok=True)
        signature=dict(config=asdict(c),test_seed=TEST,validation_seed=VALIDATION,
            trajectories=args.trajectories,validation_trajectories=args.validation_trajectories,
            deltas=DELTAS,code_hash=fingerprint())
        signature=json.loads(json.dumps(signature))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            valpath=folder/'validation.json'
            if valpath.exists() and args.resume:
                saved=json.loads(valpath.read_text())
                if saved['signature']!=signature: raise ValueError('changed configuration: use a new --out')
                settings=saved['selected']
            else:
                if valpath.exists(): raise ValueError('results exist; use --resume or a new --out')
                futures=[pool.submit(validation_task,(c,d,cap,args.validation_trajectories))
                         for cap in (1.,2.) for d in DELTAS]
                validation=[]
                for f in as_completed(futures):
                    r=f.result(); validation.append(r)
                    print(f'{case} validation: {r}',flush=True)
                settings={}
                for name,cap in (('strict',1.),('capped',2.)):
                    r=min((v for v in validation if v['cap']==cap),key=lambda x:x['validation_ce'])
                    settings[name]=dict(delta=r['delta'],cap=cap)
                valpath.write_text(json.dumps(dict(signature=signature,selected=settings,candidates=validation,
                    criterion='Minimum final sampled clean CE on independent validation; no test selection.'),indent=2)+'\n')
            print(f'{case} selected: {settings}',flush=True)
            futures={}
            for start in range(0,args.trajectories,25):
                count=min(25,args.trajectories-start)
                shard=folder/'shards'/f'{start:04d}_{start+count:04d}'
                if args.resume and (shard/'run.json').exists():
                    if json.loads((shard/'run.json').read_text())['signature']!=signature:
                        raise ValueError('changed shard configuration')
                    continue
                f=pool.submit(test_task,(c,settings,start,count)); futures[f]=(shard,count)
            for f in as_completed(futures):
                shard,count=futures[f]; start,r=f.result(); shard.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(shard/'trajectories.npz',**flatten(r))
                (shard/'run.json').write_text(json.dumps(dict(signature=signature,start=start,count=count),indent=2)+'\n')
                print(f'{case}: saved trajectories {start}:{start+count}',flush=True)
        parts=[]
        for start in range(0,args.trajectories,25):
            count=min(25,args.trajectories-start)
            with np.load(folder/'shards'/f'{start:04d}_{start+count:04d}'/'trajectories.npz') as z:
                parts.append({k:z[k] for k in z.files})
        combined={k:np.concatenate([r[k] for r in parts]) for k in parts[0]}
        np.savez_compressed(folder/'trajectories.npz',**combined)
        (folder/'run.json').write_text(json.dumps(dict(signature=signature,settings=settings),indent=2)+'\n')
    from week2.method1.plotting import plot_and_report
    plot_and_report(args.out)


if __name__=='__main__': main()
