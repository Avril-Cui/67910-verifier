"""Run the separate hidden-provenance Method 1 experiment.

    python3 -m method1_new.run
    python3 -m method1_new.run --plot-only
"""
import argparse
import csv
import json
import os
from dataclasses import asdict
from pathlib import Path
# Small dense fits and rank-one updates are slower with many BLAS threads.
# Respect an explicitly configured thread count; otherwise use one worker.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import numpy as np
from linear.method1 import delta_for_quantile
from linear.linreg_recursion import error_scale
from util.stats import summarize
from method1_new.core import Config, MODES, METHODS, simulate

ROOT = Path(__file__).resolve().parent


def assess(out, config):
    r = out['method1_new']
    failure = float(1-r['feasible'][1:].mean())
    medians = np.median(r['rho_ref'][1:], axis=1)
    lo, hi = np.exp(-config.variance_tolerance), np.exp(config.variance_tolerance)
    fidelity = bool(failure <= .05 and np.all((medians >= lo) & (medians <= hi)))
    return dict(error=float(r['error'][-1].mean()),
                error_se=float(r['error'][-1].std(ddof=1)/np.sqrt(config.trajectories)),
                failed_rounds=failure, relaxed_rounds=float(r['relaxed'][1:].mean()),
                min_generation_median_rho=float(medians.min()),
                max_generation_median_rho=float(medians.max()), fidelity_eligible=fidelity)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_curves(out, v, selected, results, c):
    rows, arrays = [], {}
    for mode in MODES:
        result = results[mode]
        arrays[f'{mode}__reference_sigma2'] = result['reference_sigma2']
        for method in (*METHODS, 'oracle_real', 'frozen_initial'):
            metrics = dict(result[method])
            if method in METHODS:
                metrics['kept_fraction'] = metrics['kept'] / metrics['pool_size']
                metrics['failed'] = 1 - metrics['feasible']
                metrics['base_failed'] = 1 - metrics['base_feasible']
                for origin in ('real', 'synthetic', 'fresh_real'):
                    denom = metrics[f'{origin}_available']
                    metrics[f'{origin}_retention'] = np.divide(metrics[f'{origin}_kept'], denom,
                        out=np.full_like(denom, np.nan), where=denom > 0)
            for metric, values in metrics.items():
                arrays[f'{mode}__{method}__{metric}'] = values
                # Unavailable source-retention rates (e.g. no fresh real rows)
                # are excluded, rather than displayed as zero retention.
                valid = np.isfinite(values).all(axis=1)
                if not valid.any():
                    continue
                stats = summarize(values[valid])
                generations = np.flatnonzero(valid)+1
                for i, n in enumerate(generations):
                    rows.append(dict(variant=v, regime=mode, method=method, metric=metric,
                        n=int(n), **{k:float(a[i]) for k,a in stats.items()},
                        plot_scale=error_scale(c.d,c.T,1.) if metric == 'error' else 1.,
                        chosen_q=selected[mode]['q'], delta=selected[mode]['delta'],
                        T=c.T, d=c.d, trajectories=c.trajectories))
    write_csv(out/f'curves_{v}.csv', rows)
    np.savez_compressed(out/f'trajectories_{v}.npz', **arrays)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT/'results')
    p.add_argument('--variant', choices=('A','B','both'), default='both')
    p.add_argument('--generations', type=int, default=50)
    p.add_argument('--trajectories', type=int, default=200)
    p.add_argument('--validation-trajectories', type=int, default=100)
    p.add_argument('--quantiles', type=float, nargs='+', default=[.02,.2,.5,.9])
    p.add_argument('--real-fraction', type=float, default=.2)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--plot-only', action='store_true')
    args = p.parse_args()
    if args.generations < 2 or min(args.trajectories,args.validation_trajectories) < 3:
        p.error('need >=2 generations and >=3 test/validation trajectories')
    if not 0 <= args.real_fraction <= 1 or any(not 0 < q < 1 for q in args.quantiles):
        p.error('invalid real fraction or quantiles')
    args.out.mkdir(parents=True, exist_ok=True)
    variants = ('A','B') if args.variant == 'both' else (args.variant,)
    if not args.plot_only:
        for v in variants:
            c = Config(T=50 if v=='A' else 20, generations=args.generations,
                       trajectories=args.trajectories, real_fraction=args.real_fraction)
            validation = Config(**{**asdict(c), 'trajectories':args.validation_trajectories})
            deltas = {q:delta_for_quantile(q,c.d,c.T,seed=args.seed+10000) for q in sorted(set(args.quantiles))}
            sweep, chosen, results = [], {}, {}
            for mode in MODES:
                candidates = []
                for q, delta in deltas.items():
                    result = simulate(validation,v,mode,delta,seed=args.seed+20000,controls=False)
                    stats = assess(result,validation)
                    row = dict(variant=v,regime=mode,q=q,delta=delta,**stats)
                    sweep.append(row)
                    candidates.append(row)
                    print(f'{v} {mode}: validation q={q:g}, error/c={stats["error"]/error_scale(c.d,c.T,1.):.3f}, '
                          f'failed={stats["failed_rounds"]:.1%}',flush=True)
                eligible = candidates if v=='A' else [r for r in candidates if r['fidelity_eligible']]
                exploratory = v=='B' and not eligible
                if eligible:
                    choice = min(eligible,key=lambda r:(r['error'],-r['q']))
                else:
                    choice = min(candidates,key=lambda r:(r['failed_rounds'],r['error']))
                chosen[mode] = {**choice,'exploratory':exploratory}
                results[mode] = simulate(c,v,mode,choice['delta'],seed=args.seed)
                print(f'{v} {mode}: test complete, chosen q={choice["q"]:g}'
                      + ('; exploratory: validation fidelity failed' if exploratory else ''),flush=True)
            write_csv(args.out/f'sweep_{v}.csv',sweep)
            write_curves(args.out,v,chosen,results,c)
            manifest = dict(variant=v, config=asdict(c),chosen=chosen,
                validation_trajectories=args.validation_trajectories,
                seeds=dict(test=args.seed,validation=args.seed+20000,calibration=args.seed+10000),
                protocol='trusted initial reference; hidden origins; full raw archive re-filtered; unit row weights',
                failure_policy='best visited subset; failed constraints reported explicitly')
            (args.out/f'run_{v}.json').write_text(json.dumps(manifest,indent=2)+'\n')
    from method1_new.plotting import plot_all
    plot_all(args.out,variants)


if __name__=='__main__':
    main()
