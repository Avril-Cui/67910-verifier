"""Method 1 versus unfiltered recursion, with selection diagnostics and CSVs.

The reference is the initial real sample by default. Set one delta for every
generation, or per-generation thresholds delta_n calibrated separately for each
regime as a quantile of its real-data noise floor (calibrate_deltas):
    python3 run_method1.py --delta-quantile 0.9 --on-infeasible keep_min

Earlier runs used a separate labeled reference set:
    python3 run_method1.py --reference independent --delta 0.5 --on-infeasible keep_min

The default failure policy raises when the greedy path cannot meet the bound.
"""
import argparse
import json
from pathlib import Path

from linear.linreg_recursion import MODES, DEFAULT_REPLENISH_WEIGHTS
from linear.method1 import simulate_method1, calibrate_deltas, REFERENCES
from util.csv_io import summary_rows, write_long_csv
import numpy as np
from util.method1_plotting import plot_method1


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--d',type=int,default=10)
    p.add_argument('--T',type=int,help='default: 50 for A, 20 for B')
    p.add_argument('--N0',type=int)
    p.add_argument('--M',type=int)
    p.add_argument('--sigma',type=float,default=1.)
    p.add_argument('--gens',type=int,help='default: 10 for A, 300 for B')
    p.add_argument('--seeds',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--delta',type=float,default=.5)
    p.add_argument('--delta-quantile',type=float,
                   help='per-regime, per-generation thresholds: this quantile of the regime\'s '
                        'real-data noise floor (initial reference only); overrides --delta')
    p.add_argument('--null-seeds',type=int,default=1000,help='null runs per regime for calibration')
    p.add_argument('--reference',choices=REFERENCES,default='initial')
    p.add_argument('--n-min',type=int)
    p.add_argument('--reference-size',type=int,default=100)
    p.add_argument('--ridge',type=float,default=1e-6)
    p.add_argument('--weights',type=float,nargs=3,default=DEFAULT_REPLENISH_WEIGHTS)
    p.add_argument('--on-infeasible',choices=['raise','keep_min'],default='raise')
    p.add_argument('--variant',choices=['A','B','both'],default='both')
    p.add_argument('--out',type=Path,default=Path('results/method1'))
    args=p.parse_args()
    if args.seeds<3 or (args.gens is not None and args.gens<2):
        p.error('need at least 3 trajectories and 2 generations')
    if args.delta_quantile is not None:
        if args.reference!='initial':
            p.error('--delta-quantile calibrates the initial-sample reference only')
        if not 0<args.delta_quantile<1:
            p.error('--delta-quantile must be in (0, 1)')
    args.out.mkdir(parents=True,exist_ok=True)
    requested=args
    for variant in ('A','B') if requested.variant=='both' else (requested.variant,):
        args=argparse.Namespace(**vars(requested))
        if args.T is None: args.T=50 if variant=='A' else 20
        if args.gens is None: args.gens=10 if variant=='A' else 300
        # deltas[mode][g] is the threshold for generation g+1 (entry 0, the real fit, is unused).
        deltas={}
        for mode in MODES:
            if args.delta_quantile is None:
                deltas[mode]=np.full(args.gens,float(args.delta))
            else:
                # Independent stream (seed + 10000) so calibration never reuses evaluation draws.
                deltas[mode]=calibrate_deltas(args.delta_quantile,args.d,args.T,args.gens,args.null_seeds,mode,
                                              seed=args.seed+10000,ridge=args.ridge,initial_size=args.N0,
                                              candidate_size=args.M,weights=args.weights)
                print(f'{variant} {mode}: delta_n from {deltas[mode][1]:.3g} (n=2) to {deltas[mode][-1]:.3g} '
                      f'(n={args.gens}); {args.delta_quantile:g} quantile of the real-data noise floor',flush=True)
        common=dict(d=args.d,T=args.T,sigma=args.sigma,n_gens=args.gens,n_seeds=args.seeds,
                    seed=args.seed,initial_size=args.N0,candidate_size=args.M,n_min=args.n_min,
                    reference_size=args.reference_size,ridge=args.ridge,weights=args.weights,
                    reference=args.reference)
        reference_desc=('initial real sample (X_real, Y_1)' if args.reference=='initial' else
                        f'independent labeled real set, size {args.reference_size}, stream [seed, 5]')
        metadata={**vars(args),'variant':variant,'out':str(args.out),'reference_description':reference_desc,
                  'delta_rule':('fixed --delta for every generation' if args.delta_quantile is None else
                                f'per-regime, per-generation {args.delta_quantile:g} quantile of the null mixture KL '
                                f'(synthetic batches replaced by fresh real labels), {args.null_seeds} runs, seed {args.seed+10000}'),
                  'deltas':{m:[None if not np.isfinite(v) else float(v) for v in deltas[m]] for m in MODES},
                  'distribution':'joint (x, y), weighted Gaussian MLE with ridge',
                  'constraint':'KL(reference || next training mixture)',
                  'N0':args.N0 or args.T,'M':args.M or args.T,'n_min':args.n_min or args.d+2,
                  'failures':{},'bound_violations':{}}
        rows=[]
        for j,mode in enumerate(MODES):
            threshold=deltas[mode]
            for name,delta in [('unfiltered',np.inf),('KL selection',threshold)]:
                r=simulate_method1(**common,mode=mode,reestimate_sigma=variant=='B',
                                   delta=delta,on_infeasible=args.on_infeasible)
                above=(r.mixture_kl>threshold[:,None]).astype(float)
                metrics=(('error',r.err),('sigma2',r.sigma2),('accepted_count',r.accepted_counts),
                         ('mixture_kl',r.mixture_kl),('bound_violation',above))
                for col,(metric,values) in enumerate(metrics):
                    # Generation 1 is an unfiltered real fit; selection starts at 2.
                    start=0 if metric in ('error','sigma2') else 1
                    n=np.arange(start+1,args.gens+1)
                    for row in summary_rows(variant,mode,name,n,values[start:],metric):
                        # delta: this method's own threshold; delta_n: the shared bound the plots compare against.
                        delta_n=threshold[row['n']-1]
                        row.update(delta='inf' if name=='unfiltered' else delta_n,
                                   delta_n='inf' if np.isinf(delta_n) else delta_n,d=args.d,
                                   N0=args.N0 or args.T,M=args.M or args.T,n_min=args.n_min or args.d+2,
                                   reference=args.reference,
                                   reference_size=args.reference_size if args.reference=='independent' else '',
                                   ridge=args.ridge,sigma=args.sigma,
                                   seeds=args.seeds,seed=args.seed,on_infeasible=args.on_infeasible,
                                   alpha=args.weights[0],beta=args.weights[1],gamma=args.weights[2])
                        rows.append(row)
                for row in summary_rows(variant,mode,name,range(2,args.gens+1),r.full_pool_kl[1:],'full_pool_kl'):
                    # Full-pool KL is before removal, under this method's own history.
                    row.update({key: rows[-1][key] for key in ('d','N0','M','n_min','reference','reference_size',
                               'ridge','sigma','seeds','seed','on_infeasible','alpha','beta','gamma')})
                    delta_n=threshold[row['n']-1]
                    row.update(delta='inf' if name=='unfiltered' else delta_n,delta_n=delta_n)
                    rows.append(row)
                failures=int((~r.feasible[1:]).sum())
                metadata['failures'][f'{variant}_{mode}_{name}']=failures
                metadata['bound_violations'][f'{variant}_{mode}_{name}']=int(above[1:].sum())
                print(f'{variant} {mode} {name}: final error={r.err[-1].mean():.6g}; '
                      f'failed constraints={failures}/{(args.gens-1)*args.seeds}',flush=True)
        args.delta=deltas  # per-regime threshold arrays for plotting
        plot_method1(args.out/f'method1_{variant}.png',rows,variant,args)
        write_long_csv(args.out/f'method1_{variant}.csv',rows)
        # Each variant records its resolved settings independently.
        fixed=metadata['delta']
        metadata['delta']=None if args.delta_quantile is not None else ('inf' if np.isinf(fixed) else fixed)
        (args.out/f'run_{variant}.json').write_text(json.dumps(metadata,indent=2)+'\n')


if __name__=='__main__':
    main()
