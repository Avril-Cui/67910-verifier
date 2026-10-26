"""Independent tuning/test study for gradient-directed replenishment selection."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from classification.gradient.simulation import Config, simulate
from classification.gradient.tests import audit

ROOT=Path(__file__).resolve().parent


def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def mean_se(values):
    values=np.asarray(values); v=values[np.isfinite(values)]
    return float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else 0.


def run_case(payload):
    c,options=payload
    case=c.input_mode+('_balanced' if c.prevalence==.5 else '_minority_0.1')
    out=Path(options['out'])/case; out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    tuning=replace(c,trajectories=options['validation_trajectories'],test_size=1024)
    sweep=[]
    def assess(method,delta,z,step):
        r=simulate(tuning,delta=delta,z=z,step=step,seed=20000,
                   controls=False,final_only=True,active=(method,))[method]
        m,se=mean_se(r['sampled_cross_entropy'][-1])
        row=dict(method=method,delta=delta,z=z,step=step,tuning_ce=m,tuning_se=se,
                 admission_rate=float(r['admission_rate'][1:].mean()))
        sweep.append(row)
        print(f'{case}: tuned {method} delta={delta:g}, z={z:g}, step={step:g} ({time.monotonic()-start:.0f}s)',flush=True)
    for delta in options['deltas']:
        for z in options['z_grid']:
            assess('gradient_select',delta,z,.1)
        assess('kl_only',delta,0.,.1)
    for step in options['steps']:
        assess('arrival_gradient',.02,0.,step)
    chosen={name:min((r for r in sweep if r['method']==name),key=lambda r:r['tuning_ce'])
            for name in ('gradient_select','kl_only','arrival_gradient')}
    selected=chosen['gradient_select']; kl_delta=chosen['kl_only']['delta']; step=chosen['arrival_gradient']['step']
    r=simulate(c,delta=selected['delta'],z=selected['z'],kl_delta=kl_delta,step=step)
    checked=audit(r,c,selected['delta'],kl_delta,.02)
    np.savez_compressed(out/'trajectories.npz',**{f'{n}__{k}':a for n,m in r.items() for k,a in m.items()})
    summary,pairs,curves=[],[],[]
    for name,metrics in r.items():
        if name.startswith('_'):
            continue
        mean,se=mean_se(metrics['excess_ce'][-1])
        row=dict(case=case,method=name,excess_ce=mean,se=se)
        for metric in ('admission_rate','real_admission','synthetic_admission','empty'):
            values=metrics[metric][1:]
            row[metric]=float(np.nanmean(values)) if np.isfinite(values).any() else ''
        summary.append(row)
        for metric in ('excess_ce','cross_entropy','admission_rate','step_kl','initial_kl',
                       'predictive_entropy','brier','minority_recall','empty'):
            for g,values in enumerate(metrics[metric]):
                if np.isfinite(values).any():
                    m,e=mean_se(values)
                    curves.append(dict(case=case,method=name,metric=metric,generation=g+1,mean=m,se=e))
    for name in ('gradient_select','kl_only','arrival_gradient'):
        for baseline in ('unfiltered','kl_only','arrival_gradient','random_select','frozen_initial'):
            if name==baseline:
                continue
            m,e=mean_se(r[name]['excess_ce'][-1]-r[baseline]['excess_ce'][-1])
            pairs.append(dict(case=case,method=name,baseline=baseline,difference=m,paired_se=e))
    for filename,rows in [('sweep.csv',sweep),('summary.csv',summary),('paired.csv',pairs),('curves.csv',curves)]:
        write_csv(out/filename,rows)
    codehash=hashlib.sha256(b''.join((ROOT/f).read_bytes() for f in ('core.py','simulation.py','run.py'))).hexdigest()
    (out/'run.json').write_text(json.dumps(dict(config=asdict(c),chosen=chosen,
        tuning_trajectories=options['validation_trajectories'],tuning_seed=20000,test_seed=0,
        grid={k:options[k] for k in ('deltas','z_grid','steps')},code_hash=codehash,
        accepted_KL_checks=checked,elapsed_seconds=time.monotonic()-start,
        information='all 200 initial labels fitted; mixed arrival labels only; no source or mixture ratio',
        selection='cross-fitted gradient ranking, local quadratic proposal score, exact half checks and union KL',
        uncertainty='SE penalty is heuristic, not an adaptive confidence guarantee'),indent=2)+'\n')
    print(f'{case}: saved test; delta={selected["delta"]:g}, z={selected["z"]:g}, step={step:g}; audited={checked} ({time.monotonic()-start:.0f}s)',flush=True)
    return case


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--trajectories',type=int,default=200)
    parser.add_argument('--validation-trajectories',type=int,default=30)
    parser.add_argument('--generations',type=int,default=50)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--deltas',nargs='+',type=float,default=[.001,.005,.02])
    parser.add_argument('--z-grid',nargs='+',type=float,default=[0.,.5,1.])
    parser.add_argument('--steps',nargs='+',type=float,default=[.025,.05,.1,.25])
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if not args.plot_only:
        cases=[Config(input_mode=mode,prevalence=p,trajectories=args.trajectories,generations=args.generations)
               for mode in ('fixed','fresh') for p in (.5,.1)]
        options=dict(out=str(args.out),validation_trajectories=args.validation_trajectories,
                     deltas=args.deltas,z_grid=args.z_grid,steps=args.steps)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(run_case,(c,options)) for c in cases]
            for job in as_completed(jobs):
                job.result()
    from classification.gradient.plotting import plot_results
    plot_results(args.out)


if __name__=='__main__':
    main()
