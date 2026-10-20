"""Method 2 results in the Method 1 plotting layout, retaining the original A/B setups.

    python3 run_method2.py --plot-only  # redraw saved CSVs without simulation
    python3 run_method2.py              # reproduce simulations, then redraw

Writes overview.png and one figure per regime. Source CSVs preserve the original
A: 10-generation and B: 300-generation experiments and both saved B lambda values.
"""
import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

from linear.linreg_recursion import (
    MODES, DEFAULT_REPLENISH_WEIGHTS, simulate, error_scale,
    theory_err_mixture, theory_err_real_only, theory_sigma2_typical_replace,
)
from util.stats import summarize
from util.method2_plotting import plot_all
import numpy as np

ROOT = Path(__file__).resolve().parent


def run_modes(args, strength):
    return {mode: simulate(d=args.d, T=args.T, sigma=args.sigma, n_gens=args.gens,
                           n_seeds=args.seeds, seed=0, mode=mode,
                           reestimate_sigma=args.variant == 'B', kl_lambda=strength,
                           reference_size=args.reference_size, kl_variance=1.)
            for mode in MODES}


def check_baseline(results, variant):
    """Check simulation summaries against the original six-digit saved CSVs."""
    path = ROOT / 'results' / f'variant_{variant}_summary.csv'
    with path.open() as source:
        saved = list(csv.DictReader(source))
    for mode, result in results.items():
        metrics = ('err',) if variant == 'A' else ('err', 'sigma2')
        for metric in metrics:
            for stat, values in summarize(getattr(result, metric)).items():
                if variant == 'A' and stat not in ('mean', 'se', 'median'):
                    continue
                key = f'{mode}_{stat}' if variant == 'A' else f'{mode}_{metric}_{stat}'
                np.testing.assert_allclose(values, [float(row[key]) for row in saved],
                                           rtol=6e-6, atol=1e-18, err_msg=key)
    print(f'Variant {variant}: original baseline verified.', flush=True)


def write_figure_csv(path, baseline, regularized, strength, args):
    """Save full-precision plotted summaries and reference curves, in raw units.

    Dividing each statistic/reference by plot_scale gives the plotted y value.
    Each row identifies one generation, regime, method, and metric.
    """
    n = np.arange(1, args.gens + 1)
    c = error_scale(args.d, args.T, args.sigma)
    rows = []
    for mode in MODES:
        error_theory = theory_err_mixture(n, args.d, args.T, args.sigma, mode)
        real_pool = theory_err_real_only(n, args.d, args.T, args.sigma)
        typical = theory_sigma2_typical_replace(n, args.d, args.T, args.sigma)
        for method, results, lam in (('unregularized', baseline, 0.),
                                     ('regularized', regularized, strength)):
            for metric in (('err',) if args.variant == 'A' else ('err', 'sigma2')):
                stats = summarize(getattr(results[mode], metric))
                for i, generation in enumerate(n):
                    rows.append(dict(
                        variant=args.variant, regime=mode, method=method, kl_lambda=lam,
                        metric=metric, n=int(generation),
                        **{key: float(value[i]) for key, value in stats.items()},
                        plot_scale=c if metric == 'err' else args.sigma**2,
                        fixed_sigma_error_theory=float(error_theory[i]) if metric == 'err' else '',
                        real_pool_error_theory=float(real_pool[i]) if metric == 'err' else '',
                        initial_expected_error=c if metric == 'err' else '',
                        typical_replacement_sigma2=(float(typical[i])
                                                    if metric == 'sigma2' and mode == 'replace' else ''),
                        true_sigma2=args.sigma**2 if metric == 'sigma2' else '',
                        d=args.d, N0=args.T, M=args.T, sigma=args.sigma,
                        seeds=args.seeds, seed=0, reference_size=args.reference_size,
                        kl_variance=1., alpha=DEFAULT_REPLENISH_WEIGHTS[0],
                        beta=DEFAULT_REPLENISH_WEIGHTS[1], gamma=DEFAULT_REPLENISH_WEIGHTS[2],
                    ))
    with path.open('w', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('A', 'B', 'both'), default='both')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/method2')
    parser.add_argument('--plot-only', action='store_true', help='redraw the saved CSVs without simulation')
    parser.add_argument('--max-generation', type=int, help='optionally truncate displayed generations; never extrapolate')
    options = parser.parse_args()
    if options.max_generation is not None and options.max_generation < 1:
        parser.error('max generation must be positive')
    options.out.mkdir(parents=True, exist_ok=True)
    variants = ('A', 'B') if options.variant == 'both' else (options.variant,)
    for variant in (() if options.plot_only else variants):
        args = SimpleNamespace(variant=variant, d=10, T=50 if variant == 'A' else 20,
                               sigma=1., gens=10 if variant == 'A' else 300,
                               seeds=5000 if variant == 'A' else 2000, reference_size=100)
        baseline = run_modes(args, 0.)
        check_baseline(baseline, variant)
        for strength in ((.01,) if variant == 'A' else (.01, .03)):
            regularized = run_modes(args, strength)
            if variant == 'A':
                path = options.out / 'method2_A.csv'
            else:
                path = options.out / f'variant_B_kl_lambda_{strength:g}.csv'
            write_figure_csv(path, baseline, regularized, strength, args)
            print(f'Saved {path}', flush=True)
    plot_all(options.out, variants, options.max_generation)
    print(f'Saved Method 2 overview and regime figures in {options.out}', flush=True)


if __name__ == '__main__':
    main()
