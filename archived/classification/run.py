"""Reproduce the logistic Method 1 experiments and genuinely matched controls.

python3 -m classification.run --workers 4
python3 -m classification.run --plot-only
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
from classification.simulation import Config, MODES, POLICIES, simulate

ROOT=Path(__file__).resolve().parent


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def summaries(mode,result):
    rows=[]
    for method,metrics in result.items():
        for metric,values in metrics.items():
            if metric=='parameters':
                continue
            for g,values_g in enumerate(values):
                finite=values_g[np.isfinite(values_g)]
                if not len(finite):
                    continue
                rows.append(dict(regime=mode,method=method,metric=metric,n=g+1,
                    mean=float(finite.mean()),se=float(finite.std(ddof=1)/np.sqrt(len(finite))) if len(finite)>1 else 0.,
                    median=float(np.median(finite)),q25=float(np.quantile(finite,.25)),
                    q75=float(np.quantile(finite,.75)),n_valid=len(finite)))
    return rows


def save_arrays(path,result):
    np.savez_compressed(path,**{f'{name}__{metric}':a for name,metrics in result.items() for metric,a in metrics.items()})


def assess(result,policy):
    r=result[f'method1_{policy}']
    final=r['sampled_cross_entropy'][-1]
    skip=float(r['skipped'][1:].mean())
    valid=(r['selected_count'][1:]>0)&np.isfinite(r['selected_kl'][1:])
    violation=valid & (r['selected_kl'][1:]>r['delta_used'][1:]*(1+1e-8))
    return dict(validation_ce=float(final.mean()),
                validation_se=float(final.std(ddof=1)/np.sqrt(len(final))),
                skipped=skip,relaxed=float(np.nanmean(r['relaxed'][1:])),
                accepted_violation_rate=float(violation.sum()/max(valid.sum(),1)),
                eligible=bool(skip<=.05 and not violation.any()))


def code_hash():
    return hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ('model.py','selection.py','simulation.py'))).hexdigest()


def run_case(payload):
    c,options=payload
    label=('balanced' if c.prevalence==.5 else f'minority_{c.prevalence:g}')
    case=f'{c.input_mode}_{label}'
    out=Path(options['out'])/case
    out.mkdir(parents=True,exist_ok=True)
    signature=dict(config=asdict(c),validation_trajectories=options['validation_trajectories'],
        validation_size=options['validation_size'],deltas=options['deltas'],seed=options['seed'],
        code_hash=code_hash(),skip_gate=.05)
    manifest_path=out/'run.json'
    if options['resume'] and manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['signature']!=signature:
            raise ValueError(f'{case}: resume settings/code differ; choose a new output directory')
    else:
        manifest=dict(case=case,signature=signature,chosen={},completed=[],
            validation_metric='sampled held-out cross-entropy on independent clean validation trajectories',
            seeds=dict(validation=options['seed']+20000,test=options['seed']),
            protocols=dict(selection='whole raw pool, source-blind, forward predictive Bernoulli KL',
                           failures='freeze learner; matching random control skips',
                           matching='per-trajectory and generation selected counts, separately for each policy'))
    sweep=[]
    if options['resume'] and (out/'sweep.csv').exists():
        with (out/'sweep.csv').open() as f:
            sweep=list(csv.DictReader(f))
    for mode in MODES:
        if mode in manifest['completed']:
            print(f'{case} {mode}: loaded completed checkpoint',flush=True)
            continue
        candidates={policy:[] for policy in POLICIES}
        validation=replace(c,trajectories=options['validation_trajectories'],test_size=options['validation_size'])
        # Common validation trajectories across every candidate, never test trajectories.
        for delta in options['deltas']:
            result=simulate(validation,mode,{p:delta for p in POLICIES},seed=options['seed']+20000,
                            controls=False,evaluate_each_generation=False)
            for policy in POLICIES:
                row=dict(regime=mode,policy=policy,delta=delta,**assess(result,policy))
                candidates[policy].append(row)
            print(f'{case} {mode}: validation delta={delta:g}; '
                  +'; '.join(f"{p} CE={candidates[p][-1]['validation_ce']:.4f}, skip={candidates[p][-1]['skipped']:.1%}" for p in POLICIES),flush=True)
        choice={}
        for policy in POLICIES:
            eligible=[r for r in candidates[policy] if r['eligible']]
            if eligible:
                picked=min(eligible,key=lambda r:(r['validation_ce'],-r['delta']))
            else:
                picked=min(candidates[policy],key=lambda r:(r['skipped'],r['validation_ce']))
            choice[policy]={**picked,'exploratory':not bool(eligible)}
        result=simulate(c,mode,{p:choice[p]['delta'] for p in POLICIES},seed=options['seed'])
        save_arrays(out/f'trajectories_{mode}.npz',result)
        write_csv(out/f'curves_{mode}.csv',summaries(mode,result))
        # Checkpoint each completed regime; never leave completed results only in memory.
        manifest['chosen'][mode]=choice
        manifest['completed'].append(mode)
        manifest_path.write_text(json.dumps(manifest,indent=2)+'\n')
        sweep=[r for r in sweep if r['regime']!=mode]
        sweep.extend(r for p in POLICIES for r in candidates[p])
        write_csv(out/'sweep.csv',sweep)
        print(f'{case} {mode}: TEST COMPLETE '+', '.join(
              f'{name}={result[name]["excess_ce"][-1].mean():.4f}' for name in
              ('unfiltered','method1_fixed','method1_adaptive','random_fixed','random_adaptive')),flush=True)
    return case


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--input-modes',nargs='+',choices=('fixed','fresh'),default=['fixed','fresh'])
    parser.add_argument('--prevalences',type=float,nargs='+',default=[.5,.1])
    parser.add_argument('--generations',type=int,default=50)
    parser.add_argument('--trajectories',type=int,default=200)
    parser.add_argument('--validation-trajectories',type=int,default=50)
    parser.add_argument('--validation-size',type=int,default=1024)
    parser.add_argument('--test-size',type=int,default=4096)
    parser.add_argument('--batch-size',type=int,default=200)
    parser.add_argument('--d',type=int,default=5)
    parser.add_argument('--deltas',type=float,nargs='+',default=[.001,.005,.02,.08])
    parser.add_argument('--search-budget',type=int,default=24)
    parser.add_argument('--ridge',type=float,default=1e-4)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--plot-only',action='store_true')
    args=parser.parse_args()
    if min(args.trajectories,args.validation_trajectories)<3 or args.workers<1:
        parser.error('need >=3 test/validation trajectories and >=1 worker')
    if any(not np.isfinite(d) or d<=0 for d in args.deltas):
        parser.error('deltas must be finite and positive')
    args.out.mkdir(parents=True,exist_ok=True)
    if not args.plot_only:
        tasks=[]
        for input_mode in dict.fromkeys(args.input_modes):
            for prevalence in dict.fromkeys(args.prevalences):
                c=Config(d=args.d,batch_size=args.batch_size,generations=args.generations,
                    trajectories=args.trajectories,input_mode=input_mode,prevalence=prevalence,
                    ridge=args.ridge,test_size=args.test_size,search_budget=args.search_budget)
                c.validate()
                tasks.append((c,dict(out=str(args.out),validation_trajectories=args.validation_trajectories,
                    validation_size=args.validation_size,deltas=sorted(set(args.deltas)),seed=args.seed,resume=args.resume)))
        if args.workers==1:
            for task in tasks:
                run_case(task)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures=[executor.submit(run_case,task) for task in tasks]
                for f in as_completed(futures):
                    print(f'Finished case {f.result()}',flush=True)
    from classification.plotting import plot_all
    plot_all(args.out)


if __name__=='__main__':
    main()
