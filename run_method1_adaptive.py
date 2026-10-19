"""Paired Variant B experiment: fixed thresholds versus capped mean relaxation.

All caps share validation/test seeds, mean-quantile grid and variance band. Select
q independently for each cap using validation fidelity then validation error.
Also report paired differences at each fixed q to isolate adaptation from tuning.

    python3 run_method1_adaptive.py
"""
import argparse
import json
from pathlib import Path

from linear.linreg_recursion import MODES, error_scale
from linear.method1 import simulate_method1, delta_for_quantile, DEFAULT_VARIANCE_TOLERANCE
import numpy as np
from run_method1 import paired, choose_setting, validation_status, predictive_kl
from util.csv_io import write_long_csv


def summarize(result, delta, c):
    factor = result.mean_threshold_used[1:] / delta
    return dict(error=float(result.err[-1].mean() / c),
                error_se=float(result.err[-1].std(ddof=1) / np.sqrt(result.err.shape[1]) / c),
                base_infeasible=float((~result.base_feasible[1:]).mean()),
                relaxed_fraction=float(result.relaxed[1:].mean()),
                infeasible=float((~result.feasible[1:]).mean()),
                variance_infeasible=float((~result.variance_feasible[1:]).mean()),
                sigma2_s0_median=float(np.median(result.mix_var_ratio[-1])),
                sigma2_median=float(np.median(result.sigma2[-1])),
                mean_relaxation_factor=float(np.mean(factor)),
                max_mean_relaxation_factor=float(np.max(factor)))


def plot_comparison(path, selected, tolerance, seeds):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#2a78d6', '#eb6834', '#1baf7a', '#8557a0']
    fig, axes = plt.subplots(3, 3, figsize=(16, 11), squeeze=False)
    for i, mode in enumerate(MODES):
        for j, (cap, (q, r, c, eligible)) in enumerate(sorted(selected[mode].items())):
            color = colors[j % len(colors)]
            n = np.arange(1, len(r.err) + 1)
            mean = r.err.mean(axis=1) / c
            se = r.err.std(axis=1, ddof=1) / np.sqrt(seeds) / c
            label = f'cap={cap:g}, q={q:g}' + ('' if eligible else ' (exploratory)')
            axes[i, 0].plot(n, mean, color=color, label=label)
            axes[i, 0].fill_between(n, mean - se, mean + se, color=color, alpha=.12)
            axes[i, 1].plot(n, np.median(r.mix_var_ratio, axis=1), color=color)
            lo, hi = np.quantile(r.mix_var_ratio, [.25, .75], axis=1)
            axes[i, 1].fill_between(n, lo, hi, color=color, alpha=.1)
            axes[i, 2].plot(n[1:], (~r.feasible[1:]).mean(axis=1), color=color)
            axes[i, 2].plot(n[1:], r.relaxed[1:].mean(axis=1), ':', color=color, alpha=.8)
        axes[i, 0].set_ylabel(mode)
        axes[i, 0].legend(fontsize=9)
        axes[i, 1].axhspan(np.exp(-tolerance), np.exp(tolerance), color='gray', alpha=.12)
        axes[i, 1].axhline(1, color='gray', lw=1, ls='--')
        axes[i, 2].set_ylim(-.02, 1.02)
        for ax in axes[i]:
            ax.grid(alpha=.15)
            ax.set_xlabel('generation')
    axes[0, 0].set_title('Test error / c (mean ± SE)')
    axes[0, 1].set_title('Mixture/reference variance (median, IQR)')
    axes[0, 2].set_title('Remaining failures (solid); relaxed rounds (dotted)')
    fig.suptitle(f'Variant B: capped mean relaxation; {seeds} paired test trajectories; '
                 'q chosen independently on validation; see CSV for eligibility')
    fig.tight_layout(rect=(0, 0, 1, .97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--caps', type=float, nargs='+', default=[1., 2., 4.])
    p.add_argument('--quantiles', type=float, nargs='+', default=[.9, .3, .05])
    p.add_argument('--seeds', type=int, default=50)
    p.add_argument('--validation-seeds', type=int, default=50)
    p.add_argument('--gens', type=int, default=50)
    p.add_argument('--d', type=int, default=10)
    p.add_argument('--T', type=int, default=20)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--variance-tolerance', type=float, default=DEFAULT_VARIANCE_TOLERANCE)
    p.add_argument('--max-validation-infeasible', type=float, default=.05)
    p.add_argument('--out', type=Path, default=Path('results/method1_adaptive_pilot'))
    args = p.parse_args()
    if (args.gens < 2 or min(args.seeds, args.validation_seeds) < 3 or args.T < args.d + 2
            or any(not np.isfinite(cap) or cap < 1 for cap in args.caps)
            or any(not 0 < q < 1 for q in args.quantiles)
            or not np.isfinite(args.variance_tolerance) or args.variance_tolerance <= 0
            or not 0 <= args.max_validation_infeasible <= 1):
        p.error('invalid sizes, cap, quantile, variance tolerance or validation failure limit')
    caps = sorted(set([1., *args.caps]))
    qs = sorted(set(args.quantiles), reverse=True)
    args.out.mkdir(parents=True, exist_ok=True)
    c = error_scale(args.d, args.T, 1.)
    common = dict(d=args.d, T=args.T, sigma=1., n_gens=args.gens, reestimate_sigma=True,
                  variance_check='separate', variance_tolerance=args.variance_tolerance)
    deltas = {q: delta_for_quantile(q, args.d, args.T, 'mean', seed=args.seed + 10000) for q in qs}
    rows, chosen_rows, selected, archive = [], [], {}, {}
    for mode in MODES:
        runs, mode_rows = {}, []
        for cap in caps:
            for q in qs:
                settings = dict(common, mode=mode, delta=deltas[q], mean_relaxation_cap=cap)
                val = simulate_method1(**settings, seed=args.seed + 20000, n_seeds=args.validation_seeds)
                test = simulate_method1(**settings, seed=args.seed, n_seeds=args.seeds)
                runs[cap, q] = test
                row = dict(regime=mode, cap=cap, q=q, delta=deltas[q],
                           variance_tolerance=args.variance_tolerance,
                           validation_error=float(val.err[-1].mean() / c),
                           **validation_status(val, args.variance_tolerance, args.max_validation_infeasible),
                           **summarize(test, deltas[q], c),
                           predictive_kl_median=float(np.median(predictive_kl(test, 1.))))
                fixed = runs[1., q]
                diff, se = paired(test.err[-1] / c, fixed.err[-1] / c)
                row.update(vs_fixed_same_q=diff, vs_fixed_same_q_se=se)
                mode_rows.append(row)
                print(f'{mode:10s} cap={cap:g} q={q:g}: error={row["error"]:.4f}c '
                      f'paired change={diff:+.4f}±{se:.4f}c; relaxed={row["relaxed_fraction"]:.1%}, '
                      f'failures={row["infeasible"]:.1%}, variance failures={row["variance_infeasible"]:.1%}, '
                      f'eligible={bool(row["validation_eligible"])}', flush=True)
                prefix = f'{mode}_cap{cap:g}_q{q:g}'
                for metric in ('err', 'sigma2', 'mix_var_ratio', 'base_feasible', 'feasible',
                               'relaxed', 'mean_threshold_used', 'D_selected', 'variance_feasible'):
                    archive[f'{prefix}_{metric}'] = getattr(test, metric)
        selected[mode] = {}
        choices = {cap: choose_setting([r for r in mode_rows if r['cap'] == cap], True) for cap in caps}
        fixed = runs[1., choices[1.]['q']]
        for cap, choice in choices.items():
            test = runs[cap, choice['q']]
            diff, se = paired(test.err[-1] / c, fixed.err[-1] / c)
            chosen_rows.append(dict(choice, fixed_chosen_q=choices[1.]['q'],
                                    vs_fixed_chosen=diff, vs_fixed_chosen_se=se))
            selected[mode][cap] = choice['q'], test, c, bool(choice['validation_eligible'])
            print(f'CHOSEN {mode} cap={cap:g}: q={choice["q"]:g}, '
                  f'eligible={bool(choice["validation_eligible"])}', flush=True)
        rows.extend(mode_rows)
        # Save completed regimes even if a later regime is interrupted.
        write_long_csv(args.out / 'sweep.csv', rows)
        write_long_csv(args.out / 'chosen.csv', chosen_rows)
        np.savez_compressed(args.out / 'trajectories.npz', **archive)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings.update(caps=caps, quantiles=qs, c=c,
                    streams=dict(test=args.seed, validation=args.seed + 20000, calibration=args.seed + 10000))
    (args.out / 'run.json').write_text(json.dumps(settings, indent=2) + '\n')
    plot_comparison(args.out / 'comparison.png', selected, args.variance_tolerance, args.seeds)
    print(f'Saved paired comparison to {args.out}/', flush=True)


if __name__ == '__main__':
    main()
