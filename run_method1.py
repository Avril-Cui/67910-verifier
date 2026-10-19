"""Current Method 1: mean-only Variant A and capped mean/variance Variant B.

Choose mean quantiles on validation seeds, requiring variance fidelity for B.
Compare with unfiltered training and matched random discard on shared test seeds.
Write canonical results to results/method1; --plot-only redraws saved data.
"""
import argparse
import csv
import json
from pathlib import Path

from linear.linreg_recursion import MODES, DEFAULT_REPLENISH_WEIGHTS, error_scale
from linear.method1 import (ON_INFEASIBLE, simulate_method1,
                            delta_for_quantile, default_n_min, DEFAULT_VARIANCE_TOLERANCE,
                            DEFAULT_MEAN_RELAXATION_CAP)
import numpy as np
from util.csv_io import summary_rows, write_long_csv
from util.method1_plotting import plot_regime, plot_sweep, plot_variance_diagnostics, plot_overview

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
    s2 = r.sigma2[-1] if r.reestimate_sigma else sigma**2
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
                unfiltered_predictive_kl_median=float(np.median(predictive_kl(unf, sigma))),
                base_infeasible=float((~test.base_feasible[1:]).mean()),
                relaxed_fraction=float(test.relaxed[1:].mean()),
                mean_relaxation_factor=float(np.mean(test.mean_threshold_used[1:] / delta)),
                max_mean_relaxation_factor=float(np.max(test.mean_threshold_used[1:] / delta)))


def curve_rows(variant, mode, method, r, c, sigma):
    n = np.arange(1, r.err.shape[0] + 1)
    metrics = [('error', r.err / c, 0), ('real_error', r.real_err / c, 0), ('sigma2', r.sigma2 / sigma**2, 0),
               ('kept', r.kept, 1), ('infeasible', (~r.feasible).astype(float), 1),
               ('D_full', r.D_full, 1), ('D_selected', r.D_selected, 1),
               ('r_full', r.full_var_ratio, 1), ('r_selected', r.var_ratio, 1), ('rho', r.sigma2 / r.s0_sq, 0)]
    metrics += [('mean_infeasible', (~r.mean_feasible).astype(float), 1),
                ('variance_infeasible', (~r.variance_feasible).astype(float), 1),
                ('constraint_violation', r.constraint_violation, 1),
                ('base_infeasible', (~r.base_feasible).astype(float), 1),
                ('relaxed', r.relaxed.astype(float), 1),
                ('base_constraint_violation', r.base_constraint_violation, 1)]
    if method != 'unfiltered':
        metrics.append(('mean_threshold_used', r.mean_threshold_used, 1))
    return [row for metric, x, start in metrics
            for row in summary_rows(variant, mode, method, n[start:], x[start:], metric)]


def validation_status(result, tolerance, max_infeasible):
    """A fidelity requirement evaluated on validation seeds, never on test seeds."""
    rho = result.sigma2[1:] / result.s0_sq[1:]
    infeasible = float((~result.feasible[1:]).mean())
    worst_median_log_ratio = float(np.max(np.abs(np.log(np.median(rho, axis=1)))))
    eligible = infeasible <= max_infeasible and worst_median_log_ratio <= tolerance + 1e-10
    return dict(validation_infeasible=infeasible,
                validation_base_infeasible=float((~result.base_feasible[1:]).mean()),
                validation_relaxed_fraction=float(result.relaxed[1:].mean()),
                validation_worst_median_log_ratio=worst_median_log_ratio,
                validation_eligible=int(eligible))


def choose_setting(rows, require_fidelity):
    """Minimize validation error among admissible settings; flag an exploratory fallback."""
    eligible = [r for r in rows if r['validation_eligible']]
    if not require_fidelity:
        eligible = rows
    if eligible:
        return min(eligible, key=lambda r: (r['validation_error'], -r['q'], r['variance_tolerance']))
    return min(rows, key=lambda r: (r['validation_infeasible'], r['validation_worst_median_log_ratio'],
                                   r['validation_error'], -r['q'], r['variance_tolerance']))


def run_variant(args, variant):
    T = T_BY_VARIANT[variant]
    c = error_scale(args.d, T, args.sigma)
    common = dict(d=args.d, T=T, sigma=args.sigma, n_gens=args.gens, reestimate_sigma=variant == 'B',
                  weights=args.weights, n_min=args.n_min, on_infeasible=args.on_infeasible,
                  mean_relaxation_cap=args.mean_relaxation_cap)
    test = dict(seed=args.seed, n_seeds=args.seeds)
    validation = dict(seed=args.seed + 20000, n_seeds=args.validation_seeds)
    tolerances = args.variance_tolerances if variant == 'B' else [np.inf]
    deltas = {q: delta_for_quantile(q, args.d, T, seed=args.seed + 10000)
              for q in args.quantiles}
    sweep, curves, chosen, trajectories = [], [], {}, {}
    for mode in MODES:
        unf = simulate_method1(**common, **test, mode=mode, variance_tolerance=np.inf)
        runs = {}
        for tolerance in tolerances:
            for q, delta in deltas.items():
                settings = dict(mode=mode, delta=delta, variance_tolerance=tolerance)
                val = simulate_method1(**common, **validation, **settings)
                sel = simulate_method1(**common, **test, **settings)
                rand = simulate_method1(**common, **test, **settings, matched_counts=sel.kept)
                runs[q, tolerance] = sel, rand
                row = sweep_row(variant, mode, q, delta, val, sel, rand, unf, c, args.sigma)
                row.update(variance_tolerance=tolerance,
                           mean_infeasible=float((~sel.mean_feasible[1:]).mean()),
                           variance_infeasible=float((~sel.variance_feasible[1:]).mean()),
                           **validation_status(val, tolerance, args.max_validation_infeasible))
                sweep.append(row)
                print(f"{variant} {mode:10s} q={q:<5g} eps={tolerance:.3g} "
                      f"error {row['error']:.3f}c (unfiltered {row['unfiltered_error']:.3f}c, "
                      f"random {row['random_error']:.3f}c) kept {row['kept']:.1f}/{T} "
                      f"infeasible {row['infeasible']:.0%} "
                      f"variance failures {row['variance_infeasible']:.0%} "
                      f"relaxed {row['relaxed_fraction']:.0%} "
                      f"validation eligible={bool(row['validation_eligible'])}", flush=True)
        rows = [r for r in sweep if r['regime'] == mode]
        choice = choose_setting(rows, require_fidelity=variant == 'B')
        q, tolerance = choice['q'], choice['variance_tolerance']
        chosen[mode] = dict(q=q, delta=deltas[q],
                            variance_tolerance=None if np.isinf(tolerance) else tolerance,
                            validation_eligible=bool(choice['validation_eligible']),
                            mean_relaxation_cap=args.mean_relaxation_cap if variant == 'B' else 1.,
                            at_grid_edge=q == min(args.quantiles))
        sel, rand = runs[q, tolerance]
        for method, r in (('unfiltered', unf), ('method1', sel), ('random', rand)):
            curves += curve_rows(variant, mode, method, r, c, args.sigma)
            for metric, values in vars(r).items():
                if isinstance(values, np.ndarray):
                    trajectories[f'{mode}_{method}_{metric}'] = values
        print(f'{variant} {mode}: chosen q={q:g} (delta={deltas[q]:.4f})', flush=True)
        if variant == 'B' and not choice['validation_eligible']:
            print('WARNING: no setting met the validation fidelity requirement; '
                  'saved choice is exploratory and does not establish variance preservation.', flush=True)

    out = args.out
    write_long_csv(out / f'sweep_{variant}.csv', sweep)
    write_long_csv(out / f'curves_{variant}.csv', curves)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    info = dict(settings, variant=variant, T=T, c=c, method='capped_mean_and_mixture_variance',
                n_min=args.n_min or default_n_min(args.d, T),
                deltas=deltas, chosen=chosen,
                streams=dict(calibration=args.seed + 10000, validation=args.seed + 20000, test=args.seed))
    np.savez_compressed(out / f'trajectories_{variant}.npz', **trajectories)
    (out / f'run_{variant}.json').write_text(json.dumps(info, indent=2) + '\n')


def read_rows(path):
    with open(path) as f:
        return [{k: (v if k in ('variant', 'regime', 'method', 'metric') else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def plot_all(out, variants):
    info = {v: json.loads((out / f'run_{v}.json').read_text()) for v in variants}
    curves = {v: read_rows(out / f'curves_{v}.csv') for v in variants}
    summary = []
    for v in variants:
        sweep = read_rows(out / f'sweep_{v}.csv')
        plot_sweep(out / f'sweep_{v}.png', sweep, info[v])
        for mode, choice in info[v]['chosen'].items():
            row = next(r for r in sweep if r['regime'] == mode and r['q'] == choice['q']
                       and (choice['variance_tolerance'] is None or
                            np.isclose(r['variance_tolerance'], choice['variance_tolerance'])))
            summary.append(dict(row, mean_relaxation_cap=choice['mean_relaxation_cap']))
    write_long_csv(out / 'summary.csv', summary)
    plot_overview(out / 'overview.png', curves, info)
    for mode in MODES:
        plot_regime(out / f'method1_{mode}.png', mode, curves, info)
    if 'B' in variants:
        plot_variance_diagnostics(out / 'variance_B.png', curves['B'], info['B'])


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
    p.add_argument('--n-min', type=int)
    p.add_argument('--weights', type=float, nargs=3, default=DEFAULT_REPLENISH_WEIGHTS)
    p.add_argument('--on-infeasible', choices=ON_INFEASIBLE, default='best',
                   help='best/keep_min train on flagged fallbacks; raise enforces strict feasibility')
    p.add_argument('--variance-tolerances', type=float, nargs='+', default=[DEFAULT_VARIANCE_TOLERANCE],
                   help='Variant B bounds on abs(log(mixture variance / reference variance)); '
                        'default log(1.25), i.e. ratio in [0.8, 1.25]')
    p.add_argument('--max-validation-infeasible', type=float, default=.05,
                   help='maximum validation fraction failing either constraint for an eligible B setting')
    p.add_argument('--mean-relaxation-cap', type=float, default=DEFAULT_MEAN_RELAXATION_CAP,
                   help='B: after failed search, allow the mean threshold to '
                        'increase by at most this factor while preserving variance; 1 disables adaptation')
    p.add_argument('--out', type=Path, default=Path('results/method1'))
    p.add_argument('--plot-only', action='store_true', help='redraw figures from saved CSVs')
    args = p.parse_args()
    if any(not 0 < q < 1 for q in args.quantiles) or min(args.seeds, args.validation_seeds) < 3:
        p.error('need quantiles in (0, 1) and at least 3 trajectories')
    if (args.gens < 2 or any(not np.isfinite(e) or e <= 0 for e in args.variance_tolerances)
            or not 0 <= args.max_validation_infeasible <= 1):
        p.error('need at least 2 generations, positive finite tolerances and validation fraction in [0, 1]')
    if not np.isfinite(args.mean_relaxation_cap) or args.mean_relaxation_cap < 1:
        p.error('mean relaxation cap must be finite and >= 1')
    args.variance_tolerances = sorted(set(args.variance_tolerances))
    args.quantiles = sorted(set(args.quantiles), reverse=True)
    variants = ['A', 'B'] if args.variant == 'both' else [args.variant]
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.plot_only:
        for variant in variants:
            run_variant(args, variant)
    plot_all(args.out, variants)
    print(f'Saved results to {args.out}/')


if __name__ == '__main__':
    main()
