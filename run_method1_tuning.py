"""Select Method 1 thresholds on validation data, with strict KL enforcement.

No keep_min fallback is used. Validation and evaluation use disjoint streams.
This script reproduces the original design with an independent labeled
reference set (reference="independent"), whose results are in results/method1/tuned.
"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

from linear.method1 import simulate_method1
from linear.linreg_recursion import MODES
from util.csv_io import summary_rows, write_long_csv
from util.method1_plotting import plot_method1
import numpy as np

GRIDS = {
    'A': [.5, 1., 2., 3., 4., 6., 8., 12., 16., 32., 64.],
    'B': [.5, 2., 4., 8., 16., 24., 32., 48., 64., 128., 256., 1024., 1e4, 1e6],
}


def label(delta):
    return 'inf' if np.isinf(delta) else delta


def plot_search(out):
    """Show successful validation scores and failed searches without inventing scores."""
    import matplotlib.pyplot as plt
    records=list(csv.DictReader((out/'validation_search.csv').open()))
    metadata=json.loads((out/'run.json').read_text())
    fig,axes=plt.subplots(2,3,figsize=(16,8))
    for i,variant in enumerate(('A','B')):
        for j,mode in enumerate(MODES):
            ax=axes[i,j]
            subset=[r for r in records if r['variant']==variant and r['regime']==mode]
            finite=sorted([r for r in subset if r['delta']!='inf'],key=lambda r:float(r['delta']))
            good=[r for r in finite if r['status']=='feasible']
            bad=[r for r in finite if r['status']!='feasible']
            baseline=next(float(r['mean']) for r in subset if r['delta']=='inf')
            ax.axhline(baseline,color='#777',ls=':',label='unfiltered validation error')
            ax.errorbar([float(r['delta']) for r in good],[float(r['mean']) for r in good],
                        yerr=[float(r['se']) for r in good],fmt='o',ms=4,capsize=2,label='feasible: mean ± SE')
            ax.plot([float(r['delta']) for r in bad],[.04]*len(bad),'rx',
                    transform=ax.get_xaxis_transform(),label='infeasible (no error score)')
            chosen=metadata['selected'][f'{variant}_{mode}']
            if chosen!='inf': ax.axvline(float(chosen),color='#d65c28',ls='--')
            ax.set_xscale('log')
            ax.set(title=f'{variant}: {mode}; selected δ={chosen}',xlabel='δ',ylabel='final validation mean error')
            ax.grid(alpha=.2)
            if j==0: ax.legend(fontsize=7)
    fig.suptitle('Method 1 threshold search: strict feasibility on every validation round\n'
                 'Selections use 100 validation trajectories; held-out failures are reported separately')
    fig.tight_layout()
    fig.savefig(out/'threshold_search.png',dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validation-seeds',type=int,default=100)
    p.add_argument('--evaluation-seeds',type=int,default=200)
    p.add_argument('--evaluation-seed',type=int,default=30000)
    p.add_argument('--refinement-rounds',type=int,default=6)
    p.add_argument('--out',type=Path,default=Path('results/method1/tuned'))
    args=p.parse_args()
    if args.evaluation_seed==10000 or args.refinement_rounds<0:
        p.error('evaluation seed must differ from validation; refinement rounds must be nonnegative')
    if min(args.validation_seeds,args.evaluation_seeds)<3:
        p.error('need at least three trajectories per split')
    args.out.mkdir(parents=True,exist_ok=True)
    search, comparisons, metadata=[],[],dict(validation_seed=10000,evaluation_seed=args.evaluation_seed,
        validation_seeds=args.validation_seeds,evaluation_seeds=args.evaluation_seeds,
        objective='lowest final mean excess MSE among thresholds with zero validation constraint failures',
        failure_policy='raise; never train through an infeasible round',
        reference='independent',reference_size=100,n_min=12,ridge=1e-6,refinement_rounds=args.refinement_rounds,grids=GRIDS,selected={},calibration={},evaluation_failures={})
    for variant in ('A','B'):
        T,gens=(50,10) if variant=='A' else (20,300)
        common=dict(d=10,T=T,sigma=1.,n_gens=gens,reestimate_sigma=variant=='B',
                    reference_size=100,reference='independent',n_min=12,on_infeasible='raise')
        selected={}
        for mode in MODES:
            base=simulate_method1(**common,mode=mode,delta=np.inf,n_seeds=args.validation_seeds,seed=10000)
            if mode=='replace':
                metadata['calibration'][variant]={str(q):float(np.quantile(base.mixture_kl[0],q))
                                                   for q in (.5,.9,.95,.99,1.)}
            cache={}
            def evaluate(delta):
                if delta in cache: return
                record=dict(variant=variant,regime=mode,delta=label(delta),status='',
                            mean='',se='',median='',accepted_mean='',changed_round_fraction='',reason='')
                try:
                    # Any threshold above the maximum baseline KL follows exactly
                    # the same unfiltered trajectory; reuse it without resimulation.
                    r=(base if delta>=base.mixture_kl[1:].max() else
                       simulate_method1(**common,mode=mode,delta=delta,n_seeds=args.validation_seeds,seed=10000))
                    values=r.err[-1]
                    if not np.isfinite(values).all(): raise ValueError('nonfinite final errors')
                    record.update(status='feasible',mean=float(values.mean()),
                                  se=float(values.std(ddof=1)/np.sqrt(len(values))),median=float(np.median(values)),
                                  accepted_mean=float(r.accepted_counts[1:].mean()),
                                  changed_round_fraction=float((r.accepted_counts[1:]<T).mean()))
                except ValueError as exc:
                    record.update(status='infeasible' if 'greedy KL constraint infeasible' in str(exc) else 'error',reason=str(exc))
                cache[delta]=record
                search.append(record)
                write_long_csv(args.out/'validation_search.csv',search)
                print(variant,mode,'δ=',label(delta),record['status'],record['mean'] or record['reason'],flush=True)
            for delta in [np.inf,*GRIDS[variant]]: evaluate(delta)
            # Refine around the best finite result and the first observed feasible
            # boundary. These are local grid refinements, not a monotonicity claim.
            for _ in range(args.refinement_rounds):
                ordered=sorted(d for d in cache if np.isfinite(d))
                feasible=[d for d in ordered if cache[d]['status']=='feasible']
                if not feasible: break
                best=min(feasible,key=lambda d:cache[d]['mean'])
                targets=set()
                for center in (best,min(feasible)):
                    idx=ordered.index(center)
                    for j in (idx-1,idx+1):
                        if 0<=j<len(ordered):
                            targets.add(float(f'{np.sqrt(center*ordered[j]):.8g}'))
                for delta in sorted(targets): evaluate(delta)
            winner=min((d for d in cache if cache[d]['status']=='feasible'),
                       key=lambda d:(cache[d]['mean'],0 if np.isinf(d) else 1,-d))
            selected[mode]=winner
            metadata['selected'][f'{variant}_{mode}']=label(winner)
        rows=[]
        for mode in MODES:
            delta=selected[mode]
            baseline=simulate_method1(**common,mode=mode,delta=np.inf,n_seeds=args.evaluation_seeds,seed=args.evaluation_seed)
            try:
                r=(baseline if np.isinf(delta) else simulate_method1(**common,mode=mode,delta=delta,
                                               n_seeds=args.evaluation_seeds,seed=args.evaluation_seed))
            except ValueError as exc:
                # Never retune on held-out outcomes or silently substitute fallback.
                metadata['evaluation_failures'][f'{variant}_{mode}']=str(exc)
                comparisons.append(dict(variant=variant,regime=mode,delta=label(delta),status='failed held-out constraint',
                                        baseline_mean=float(baseline.err[-1].mean()),selected_mean='',paired_difference='',
                                        paired_se='',median='',sigma2_mean='',accepted_mean='',reason=str(exc)))
                print('EVALUATION FAILED',variant,mode,str(exc),flush=True)
                r=None
            if r is not None:
                diff=r.err[-1]-baseline.err[-1]
                comparisons.append(dict(variant=variant,regime=mode,delta=label(delta),status='feasible',
                                        baseline_mean=float(baseline.err[-1].mean()),selected_mean=float(r.err[-1].mean()),
                                        paired_difference=float(diff.mean()),paired_se=float(diff.std(ddof=1)/np.sqrt(len(diff))),
                                        median=float(np.median(r.err[-1])),sigma2_mean=float(r.sigma2[-1].mean()),
                                        accepted_mean=float(r.accepted_counts[1:].mean()),reason=''))
                print('EVALUATION',variant,mode,'δ=',label(delta),'error',r.err[-1].mean(),'vs',baseline.err[-1].mean(),flush=True)
            for name,result in [('unfiltered',baseline),('KL selection',r)]:
                if result is None: continue
                for metric,values in [('error',result.err),('sigma2',result.sigma2),
                                      ('accepted_count',result.accepted_counts),('mixture_kl',result.mixture_kl),
                                      ('bound_violation',(result.mixture_kl>delta).astype(float))]:
                    start=0 if metric in ('error','sigma2') else 1
                    for row in summary_rows(variant,mode,name,range(start+1,gens+1),values[start:],metric):
                        row.update(delta=label(delta),d=10,T=T,seeds=args.evaluation_seeds,seed=args.evaluation_seed)
                        rows.append(row)
        write_long_csv(args.out/f'method1_{variant}_tuned.csv',rows)
        plot_args=SimpleNamespace(delta=selected,on_infeasible='strict; validation-selected',T=T,d=10,seeds=args.evaluation_seeds)
        plot_method1(args.out/f'method1_{variant}_tuned.png',rows,variant,plot_args)
        write_long_csv(args.out/'comparison.csv',comparisons)
        (args.out/'run.json').write_text(json.dumps(metadata,indent=2)+'\n')
    plot_search(args.out)


if __name__=='__main__':
    main()
