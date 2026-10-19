"""Method 1 experiments (docs/method_1.md, Sections 4 and 6).

For each variant and regime: choose q on validation seeds (lowest final error, ties to
the looser q), and report every q on test seeds against the unfiltered control and a
matched random discard. Writes, per variant, sweep_<v>.csv (one row per q),
curves_<v>.csv (per-generation summaries at the chosen q), run_<v>.json and
sweep_<v>.png, then the per-regime figures method1_<regime>.png. With --compare DIR
(a Variant B run with the other --variance-check), also variance_check_B.png.

    python3 run_method1.py
    python3 run_method1.py --variant B --variance-check mixture --out results/method1/mixture_check
    python3 run_method1.py --plot-only --compare results/method1/mixture_check
"""
import argparse
import csv
import json
from pathlib import Path

from linear.linreg_recursion import MODES, DEFAULT_REPLENISH_WEIGHTS, error_scale
from linear.method1 import (REFERENCES, STATISTICS, ON_INFEASIBLE, VARIANCE_CHECKS, simulate_method1,
                            delta_for_quantile, default_n_min)
import numpy as np
from util.csv_io import summary_rows, write_long_csv
from util.method1_plotting import plot_regime, plot_sweep, plot_variance_check

T_BY_VARIANT = {'A': 50, 'B': 20}


def paired(a, b):
    diff = a - b
    return float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff)))


def gap_closed(unfiltered, selected, real):
    """(E_unf - E_sel) / (E_unf - E_real) of the means, with a delta-method paired SE."""
    gain, room = unfiltered - selected, unfiltered - real
    G = gain.mean() / room.mean()
    return float(G), float((gain - G * room).std(ddof=1) / np.sqrt(len(gain)) / abs(room.mean()))


def predictive_kl(r, sigma):
    """KL(N(x^T w*, sigma^2) || N(x^T w_hat, sigma_hat^2)) at the final generation, per trajectory."""
    s2 = r.sigma2[-1]
    return .5 * (sigma**2 / s2 - 1 + np.log(s2 / sigma**2) + r.err[-1] / s2)


def sweep_row(variant, mode, q, delta, val, test, rand, unf, c, sigma):
    final = test.err[-1]
    G, G_se = gap_closed(unf.err[-1], final, test.real_err[-1])
    vs_unf, vs_unf_se = paired(final, unf.err[-1])
    vs_rand, vs_rand_se = paired(final, rand.err[-1])
    return dict(variant=variant, regime=mode, q=q, delta=delta,
                validation_error=float(val.err[-1].mean() / c),
                error=float(final.mean() / c), error_se=float(final.std(ddof=1) / np.sqrt(len(final)) / c),
                random_error=float(rand.err[-1].mean() / c),
                unfiltered_error=float(unf.err[-1].mean() / c), real_error=float(test.real_err[-1].mean() / c),
                gap_closed=G, gap_closed_se=G_se,
                vs_unfiltered=vs_unf / c, vs_unfiltered_se=vs_unf_se / c,
                vs_random=vs_rand / c, vs_random_se=vs_rand_se / c,
                infeasible=float((~test.feasible[1:]).mean()), kept=float(np.nanmean(test.kept[1:])),
                sigma2_median=float(np.median(test.sigma2[-1]) / sigma**2),
                sigma2_s0_median=float(np.median(test.sigma2[-1] / test.s0_sq[-1])),
                unfiltered_sigma2_median=float(np.median(unf.sigma2[-1]) / sigma**2),
                predictive_kl_median=float(np.median(predictive_kl(test, sigma))),
                unfiltered_predictive_kl_median=float(np.median(predictive_kl(unf, sigma))))


def curve_rows(variant, mode, method, r, c, sigma):
    n = np.arange(1, r.err.shape[0] + 1)
    metrics = [('error', r.err / c, 0), ('real_error', r.real_err / c, 0), ('sigma2', r.sigma2 / sigma**2, 0),
               ('kept', r.kept, 1), ('infeasible', (~r.feasible).astype(float), 1),
               ('D_full', r.D_full, 1), ('D_selected', r.D_selected, 1),
               ('r_full', r.full_var_ratio, 1), ('r_selected', r.var_ratio, 1), ('rho', r.sigma2 / r.s0_sq, 0)]
    return [row for metric, x, start in metrics
            for row in summary_rows(variant, mode, method, n[start:], x[start:], metric)]


def run_variant(args, variant):
    T = T_BY_VARIANT[variant]
    c = error_scale(args.d, T, args.sigma)
    common = dict(d=args.d, T=T, sigma=args.sigma, n_gens=args.gens, reestimate_sigma=variant == 'B',
                  weights=args.weights, n_min=args.n_min, reference=args.reference,
                  statistic=args.statistic, on_infeasible=args.on_infeasible,
                  variance_check=args.variance_check)
    test = dict(seed=args.seed, n_seeds=args.seeds)
    validation = dict(seed=args.seed + 20000, n_seeds=args.validation_seeds)
    deltas = {q: delta_for_quantile(q, args.d, T, args.statistic, seed=args.seed + 10000)
              for q in args.quantiles}
    sweep, curves, chosen = [], [], {}
    for mode in MODES:
        unf = simulate_method1(**common, **test, mode=mode)
        runs = {}
        for q, delta in deltas.items():
            val = simulate_method1(**common, **validation, mode=mode, delta=delta)
            sel = simulate_method1(**common, **test, mode=mode, delta=delta)
            rand = simulate_method1(**common, **test, mode=mode, matched_counts=sel.kept)
            runs[q] = sel, rand
            row = sweep_row(variant, mode, q, delta, val, sel, rand, unf, c, args.sigma)
            sweep.append(row)
            print(f"{variant} {mode:10s} q={q:<5g} error {row['error']:.3f}c (unfiltered {row['unfiltered_error']:.3f}c, "
                  f"random {row['random_error']:.3f}c, real {row['real_error']:.3f}c)  "
                  f"G={row['gap_closed']:+.2f}±{row['gap_closed_se']:.2f}  kept {row['kept']:.1f}/{T}  "
                  f"infeasible {row['infeasible']:.0%}"
                  + (f"  median sigma2/sigma^2 {row['sigma2_median']:.2f} (unfiltered "
                     f"{row['unfiltered_sigma2_median']:.2f})" if variant == 'B' else ''), flush=True)
        rows = [r for r in sweep if r['regime'] == mode]
        q = min(rows, key=lambda r: (r['validation_error'], -r['q']))['q']
        chosen[mode] = dict(q=q, delta=deltas[q], at_grid_edge=q == min(args.quantiles))
        sel, rand = runs[q]
        for method, r in (('unfiltered', unf), ('method1', sel), ('random', rand)):
            curves += curve_rows(variant, mode, method, r, c, args.sigma)
        print(f'{variant} {mode}: chosen q={q:g} (delta={deltas[q]:.4f})', flush=True)

    out = args.out
    write_long_csv(out / f'sweep_{variant}.csv', sweep)
    write_long_csv(out / f'curves_{variant}.csv', curves)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    info = dict(settings, variant=variant, T=T, c=c, n_min=args.n_min or default_n_min(args.d, T),
                deltas=deltas, chosen=chosen,
                streams=dict(calibration=args.seed + 10000, validation=args.seed + 20000, test=args.seed))
    (out / f'run_{variant}.json').write_text(json.dumps(info, indent=2) + '\n')


def read_rows(path):
    with open(path) as f:
        return [{k: (v if k in ('variant', 'regime', 'method', 'metric') else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def plot_all(out, variants, compare=None):
    info = {v: json.loads((out / f'run_{v}.json').read_text()) for v in variants}
    curves = {v: read_rows(out / f'curves_{v}.csv') for v in variants}
    for v in variants:
        plot_sweep(out / f'sweep_{v}.png', read_rows(out / f'sweep_{v}.csv'), info[v])
    for mode in MODES:
        plot_regime(out / f'method1_{mode}.png', mode, curves, info)
    if compare is not None and 'B' in variants:
        runs = {}
        for d in (out, compare):
            run = json.loads((d / 'run_B.json').read_text())
            runs[run['variance_check']] = (read_rows(d / 'curves_B.csv'), run)
        plot_variance_check(out / 'variance_check_B.png', runs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--variant', choices=['A', 'B', 'both'], default='both')
    p.add_argument('--d', type=int, default=10)
    p.add_argument('--sigma', type=float, default=1.)
    p.add_argument('--gens', type=int, default=50)
    p.add_argument('--seeds', type=int, default=200, help='test trajectories')
    p.add_argument('--validation-seeds', type=int, default=200)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--quantiles', type=float, nargs='+', default=[.9, .7, .5, .3, .2, .1, .05, .02])
    p.add_argument('--reference', choices=REFERENCES, default='real_pool')
    p.add_argument('--statistic', choices=STATISTICS, default='decoupled')
    p.add_argument('--n-min', type=int)
    p.add_argument('--weights', type=float, nargs=3, default=DEFAULT_REPLENISH_WEIGHTS)
    p.add_argument('--on-infeasible', choices=ON_INFEASIBLE[:2], default='best')
    p.add_argument('--variance-check', choices=VARIANCE_CHECKS, default='batch',
                   help="variance term on the kept batch (D) or on the next training mixture (D')")
    p.add_argument('--out', type=Path, default=Path('results/method1'))
    p.add_argument('--plot-only', action='store_true', help='redraw figures from saved CSVs')
    p.add_argument('--compare', type=Path, help='Variant B run with the other --variance-check')
    args = p.parse_args()
    if any(not 0 < q < 1 for q in args.quantiles) or min(args.seeds, args.validation_seeds) < 3:
        p.error('need quantiles in (0, 1) and at least 3 trajectories')
    args.quantiles = sorted(set(args.quantiles), reverse=True)
    variants = ['A', 'B'] if args.variant == 'both' else [args.variant]
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for variant in variants:
            run_variant(args, variant)
    plot_all(args.out, variants, args.compare)
    print(f'Saved results to {args.out}/')


if __name__ == '__main__':
    main()
