"""Independent bandwidth/KL validation, paired test trajectories and three curves."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-mpl')
import argparse
import csv
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .core import Config, METHODS, METRICS, simulate, truth, grid

ROOT = Path(__file__).resolve().parent
VALIDATION_SEED, TEST_SEED = 122025, 132025
BANDWIDTHS, LAMBDAS = (.15, .25, .4, .5, .6, .8, 1.), (1., 5., 10., 20., 30.)


def task(args):
    config, strength, seed, start, count, final_only = args
    return start, simulate(config, strength, seed, start, count, final_only)


def mean_se(a):
    return a.mean(axis=0), a.std(axis=0, ddof=1) / np.sqrt(len(a))


def validate_bandwidth(c, trajectories):
    """Fresh-only validation NLL for every candidate bandwidth; the common bandwidth is the minimizer."""
    rows = []
    for h in BANDWIDTHS:
        r = simulate(replace(c, bandwidth=h), 0., VALIDATION_SEED, 0, trajectories, True)['fresh_only']['sampled_nll'][:, -1]
        mu, se = mean_se(r)
        rows.append(dict(bandwidth=h, validation_nll=float(mu), se=float(se)))
    return rows, min(rows, key=lambda r: (r['validation_nll'], r['bandwidth']))['bandwidth']


def render(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    meta = json.loads((out / 'run.json').read_text())
    c = Config(**meta['config'])
    with np.load(out / 'trajectories.npz') as z:
        data = {m: {k: z[f'{m}__{k}'] for k in METRICS + ('density_mass',)} for m in METHODS}
    styles = {'fresh_only': ('200 fresh real each round', '#777777', '--'),
              'mixed_unregularized': ('Mixed batch: unregularized', '#2779bd', '-'),
              'method2': (f'Mixed batch: Method 2 (λ={meta["strength"]:g})', '#00845a', '-')}
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.4))
    plots = (('grid_kl', 'True-to-model KL (grid approximation)'),
             ('wasserstein_1', 'Wasserstein-1 distance'),
             ('tv', 'Total variation'), ('variance_ratio', 'Modeled variance / true variance'),
             ('mean_error_squared', 'Squared mean error'))
    n = np.arange(c.rounds + 1)
    for ax, (metric, label) in zip(axes.flat, plots):
        for m, (name, color, line) in styles.items():
            mean, se = mean_se(data[m][metric])
            ax.plot(n, mean, label=name, color=color, ls=line)
            ax.fill_between(n, mean - se, mean + se, color=color, alpha=.13)
        if metric == 'variance_ratio': ax.axhline(1, color='goldenrod', lw=1, ls=':')
        ax.set(xlabel='generation n', ylabel=label)
        ax.grid(alpha=.2)
    x, _, dx = grid(c)
    for m, (name, color, line) in styles.items():
        axes[1, 2].plot(x, data[m]['density_mass'][:, -1].mean(axis=0) / dx,
                        label=name, color=color, ls=line)
    axes[1, 2].plot(x, truth(c) / dx, color='black', ls=':', label='True density')
    axes[1, 2].set(xlim=(-6, 7), xlabel='observation', ylabel='Final density, mean across runs')
    axes[1, 2].grid(alpha=.2)
    for ax in axes.flat:
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'Grid Gaussian KDE: N={c.batch}, {c.batch-c.fresh} synthetic + {c.fresh} fresh; '
                 f'h={c.bandwidth:g}; {meta["trajectories"]} test trajectories; bands ±1 SE')
    handles, labels = axes[1, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0, .055, 1, .95))
    fig.savefig(out / 'kde.png', dpi=180)
    plt.close(fig)
    rows = []
    for m in METHODS:
        for metric in METRICS:
            mu, se = mean_se(data[m][metric])
            rows.append(dict(method=m, metric=metric, mean=float(mu[-1]), se=float(se[-1])))
    with (out / 'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    for m in METHODS:
        mu, se = mean_se(data[m]['grid_kl'])
        print(f'{m}: final grid KL {mu[-1]:.7f} ± {se[-1]:.7f}', flush=True)
    from _shared.reporting import write_report
    write_report('kde', out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--validation-trajectories', type=int, default=30)
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--cells', type=int, default=512)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--bandwidth-validation', action='store_true',
                        help='only rerun the bandwidth selection over BANDWIDTHS and write bandwidth_validation.json')
    args = parser.parse_args()
    if args.plot_only: render(args.out); return
    if min(args.trajectories, args.validation_trajectories) < 2 or args.workers < 1:
        parser.error('at least two independent trajectories and one worker required')
    c = Config(rounds=args.rounds, cells=args.cells)
    c.validate()
    if args.bandwidth_validation:
        # Selection only: nothing is retrained and the saved trajectories are not touched.
        rows, h = validate_bandwidth(c, args.validation_trajectories)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'bandwidth_validation.json').write_text(json.dumps(dict(
            selected_bandwidth=h, candidates=rows, validation_trajectories=args.validation_trajectories,
            validation_seed=VALIDATION_SEED, rounds=args.rounds, cells=args.cells,
            criterion='Minimum final sampled NLL of the fresh-only learner on independent validation data.'),
            indent=2) + '\n')
        for row in rows:
            print(f'h={row["bandwidth"]:g}: validation NLL {row["validation_nll"]:.4f} ± {row["se"]:.4f}', flush=True)
        print(f'Selected bandwidth: {h}', flush=True)
        return
    if (args.out / 'run.json').exists(): raise ValueError('use a new --out to preserve existing data')
    args.out.mkdir(parents=True, exist_ok=True)
    lambda_rows = []
    # Common bandwidth is chosen using the fresh-only baseline, never test outcomes.
    bandwidth_rows, h = validate_bandwidth(c, args.validation_trajectories)
    c = replace(c, bandwidth=h)
    print(f'Common validation-selected bandwidth: {h}', flush=True)
    for lam in LAMBDAS:
        r = simulate(c, lam, VALIDATION_SEED, 0, args.validation_trajectories, True)
        mu, se = mean_se(r['method2']['sampled_nll'][:, -1])
        lambda_rows.append(dict(strength=lam, validation_nll=float(mu), se=float(se)))
    strength = min(lambda_rows, key=lambda r: (r['validation_nll'], r['strength']))['strength']
    print(f'Validation-selected constant lambda: {strength}', flush=True)
    pieces = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(task, (c, strength, TEST_SEED, start,
                                  min(25, args.trajectories-start), False))
                for start in range(0, args.trajectories, 25)]
        for job in as_completed(jobs):
            start, result = job.result()
            pieces[start] = result
            print(f'Completed KDE test trajectories starting at {start}', flush=True)
    combined = {f'{m}__{k}': np.concatenate([pieces[s][m][k] for s in sorted(pieces)])
                for m in METHODS for k in METRICS + ('density_mass',)}
    np.savez_compressed(args.out / 'trajectories.npz', **combined)
    code_hash = hashlib.sha256((ROOT / 'core.py').read_bytes() + Path(__file__).read_bytes()).hexdigest()
    meta = dict(config=asdict(c), strength=strength, trajectories=args.trajectories,
                validation_trajectories=args.validation_trajectories,
                validation_seed=VALIDATION_SEED, test_seed=TEST_SEED, code_hash=code_hash,
                bandwidth_validation=bandwidth_rows, strength_validation=lambda_rows,
                objective='Kernel-smoothed cross entropy + lambda KL(previous||new).',
                representation='Piecewise-uniform Gaussian KDE approximation on a fixed grid; float32 saved masses.')
    (args.out / 'run.json').write_text(json.dumps(meta, indent=2) + '\n')
    render(args.out)


if __name__ == '__main__': main()
