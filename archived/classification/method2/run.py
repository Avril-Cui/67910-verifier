"""Run independent lambda selection and autonomous held-out logistic recursions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse
import csv
import hashlib
import json
import time
from dataclasses import asdict,replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from classification.method2.simulation import Config,MODES,POLICIES,simulate
from classification.method2.tests import audit

ROOT=Path(__file__).resolve().parent


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n'); w.writeheader(); w.writerows(rows)


def mean_se(values):
    v=np.asarray(values); v=v[np.isfinite(v)]
    return float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else 0.


def code_hash():
    files=[ROOT/'model.py',ROOT/'simulation.py',ROOT/'run.py',ROOT.parent/'model.py',ROOT.parent/'gradient/core.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()


def run_task(payload):
    c,mode,options=payload
    case=c.input_mode+('_balanced' if c.prevalence==.5 else '_minority_0.1')
    out=Path(options['out'])/case/mode
    out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    signature=dict(config=asdict(c),mode=mode,lambdas=options['lambdas'],
        tuning_trajectories=options['validation_trajectories'],tuning_seed=20000,test_seed=0,code_hash=code_hash())
    manifest=out/'run.json'
    if options['resume'] and manifest.exists():
        old=json.loads(manifest.read_text())
        if old['signature']!=signature:
            raise ValueError(f'{case}/{mode}: saved code or settings differ; use another output directory')
        print(f'{case}/{mode}: loaded completed run',flush=True)
        return case,mode
    tuning=replace(c,trajectories=options['validation_trajectories'],test_size=1024)
    sweep=[]
    for strength in options['lambdas']:
        r=simulate(tuning,mode,{p:strength for p in POLICIES},seed=20000,controls=False,final_only=True)
        for p in POLICIES:
            metrics=r[p]
            ce,se=mean_se(metrics['sampled_cross_entropy'][-1])
            excess,excess_se=mean_se(metrics['excess_ce'][-1])
            sweep.append(dict(case=case,regime=mode,policy=p,strength=strength,
                tuning_sampled_ce=ce,tuning_sampled_se=se,
                tuning_population_excess_ce=excess,tuning_population_excess_se=excess_se))
        print(f'{case}/{mode}: tuned lambda={strength:g} ({time.monotonic()-start:.0f}s)',flush=True)
    strengths={p:min((r for r in sweep if r['policy']==p),key=lambda row:row['tuning_sampled_ce'])['strength']
               for p in POLICIES}
    r=simulate(c,mode,strengths,seed=0)
    checked=audit(r,c,mode,strengths)
    np.savez_compressed(out/'trajectories.npz',**{f'{n}__{k}':a for n,m in r.items() for k,a in m.items()})
    summary,pairs,curves=[],[],[]
    for name,metrics in r.items():
        if name.startswith('_'):
            continue
        m,se=mean_se(metrics['excess_ce'][-1])
        row=dict(case=case,regime=mode,method=name,strength=strengths.get(name,''),excess_ce=m,se=se)
        for metric in ('penalty_kl','step_kl','initial_kl','predictive_entropy','minority_recall','brier'):
            values=metrics[metric][-1]
            row[metric]=float(np.nanmean(values)) if np.isfinite(values).any() else ''
        summary.append(row)
        for metric in ('excess_ce','cross_entropy','penalty_kl','penalty_value','step_kl','initial_kl',
                       'predictive_entropy','brier','minority_recall','prevalence','stationarity'):
            for g,values in enumerate(metrics[metric]):
                if np.isfinite(values).any():
                    avg,err=mean_se(values)
                    curves.append(dict(case=case,regime=mode,method=name,metric=metric,generation=g+1,mean=avg,se=err))
    for name in POLICIES:
        scope_baseline='unfiltered_history' if name.startswith('history_') else 'unfiltered_arrivals'
        baselines=list(dict.fromkeys([scope_baseline,'unfiltered_history','online_gradient','frozen_initial']))
        for baseline in baselines:
            m,se=mean_se(r[name]['excess_ce'][-1]-r[baseline]['excess_ce'][-1])
            pairs.append(dict(case=case,regime=mode,method=name,baseline=baseline,difference=m,paired_se=se))
    for filename,rows in [('sweep.csv',sweep),('summary.csv',summary),('paired.csv',pairs),('curves.csv',curves)]:
        write_csv(out/filename,rows)
    manifest.write_text(json.dumps(dict(signature=signature,chosen=strengths,accepted_stationarity_and_KL_checks=checked,
        elapsed_seconds=time.monotonic()-start,
        tuning_metric='final sampled cross-entropy on 1024 independent labeled examples; not simulator truth',
        KL='mean KL(Bernoulli(reference) || Bernoulli(current)) on 256 fixed unlabeled contexts',
        objective='mean supervised CE + lambda mean predictive KL + ridge ||theta||^2/2',
        no_information='no origins, mixture fraction, test labels or test risks enter the optimizer',
        controls='unfiltered full history, unfiltered arrivals, predefined online gradient step=.1, frozen initial, pooled-real oracle'),indent=2)+'\n')
    print(f'{case}/{mode}: saved test; chosen={strengths}; audited={checked} ({time.monotonic()-start:.0f}s)',flush=True)
    return case,mode


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--trajectories',type=int,default=200)
    parser.add_argument('--validation-trajectories',type=int,default=30)
    parser.add_argument('--generations',type=int,default=50)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--lambdas',nargs='+',type=float,default=[0.,.01,.1,1.,10.,100.])
    parser.add_argument('--modes',nargs='+',choices=MODES,default=['replenish','replace','accumulate'])
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if not args.plot_only:
        configs=[Config(input_mode=inputs,prevalence=p,trajectories=args.trajectories,generations=args.generations)
                 for inputs in ('fixed','fresh') for p in (.5,.1)]
        options=dict(out=str(args.out),lambdas=args.lambdas,validation_trajectories=args.validation_trajectories,
                     resume=args.resume)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(run_task,(c,mode,options)) for mode in args.modes for c in configs]
            for future in as_completed(futures):
                future.result()
    from classification.method2.plotting import plot_results
    plot_results(args.out)


if __name__=='__main__':
    main()
