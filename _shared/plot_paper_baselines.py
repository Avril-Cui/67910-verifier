"""Export paper comparison figures from existing, untouched trajectories.

Run from the repository root: python -m _shared.plot_paper_baselines
Add --include-proposed for the constant-KL method comparison.
The PNG goes to reports/; PDF, CSV, and metadata go to writeup/figures/.
No models are fitted and no results or paper prose are overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-paper-mpl')
import numpy as np

from _shared.stats import csv_write, mean_se
from logistic_regression.metrics import conditional_moments
from logistic_regression.model import prevalence_intercept

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('fresh_only', 'mixed_unregularized')
CASES = (
    ('logistic_balanced', 'logistic_regression/results/balanced',
     'Logistic regression (50% positive)', 'excess_ce', .5),
    ('gaussian', 'gaussian/results', 'Gaussian density', 'excess_nll', None),
    ('kde', 'kde/results', 'KDE density', 'grid_kl', None),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'writeup/figures',
                        help='Output directory for the PDF, CSV, and metadata.')
    parser.add_argument('--png-out', type=Path, default=ROOT / 'reports',
                        help='Output directory for the PNG preview.')
    parser.add_argument('--include-proposed', action='store_true',
                        help='Include the validation-selected constant-KL method.')
    parser.add_argument('--include-growing', action='store_true',
                        help='Also draw the Prop. 4.2 growing-anchor schedule (Gaussian only).')
    args = parser.parse_args()
    methods = METHODS + ('method2',) if args.include_proposed else METHODS
    figure_name = 'proposed_method_fixed_budget' if args.include_proposed else 'baseline_fixed_budget'
    args.out.mkdir(parents=True, exist_ok=True)
    args.png_out.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
        'mathtext.fontset': 'dejavuserif', 'font.size': 9,
        'axes.titlesize': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8, 'ytick.labelsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
        'text.color': '#243447', 'axes.labelcolor': '#243447',
        'xtick.color': '#526171', 'ytick.color': '#526171',
        'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'grid.alpha': .65,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    styles = {
        'fresh_only': ('Fresh-only (200 real)', '#168A80', '--'),
        'mixed_unregularized': ('Recursive (40 real + 160 synthetic)', '#D66545', '-'),
    }
    if args.include_proposed:
        styles = {
            'fresh_only': ('Fresh-only', '#168A80', '--'),
            'mixed_unregularized': ('Unregularized', '#D66545', '-'),
            'method2': ('Proposed (constant KL)', '#6654A3', '-'),
        }
    if args.include_growing:
        styles['method2_growing'] = ('Growing anchor (Prop. 4.2)', '#C08A1E', '-')
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.0), sharex=True)
    fig.subplots_adjust(left=.09, right=.975, bottom=.19, top=.89,
                        wspace=.30, hspace=.43)
    rows, sources = [], []
    for col, (case, relative, title, risk_metric, prevalence) in enumerate(CASES):
        folder = ROOT / relative
        raw = folder / 'trajectories.npz'
        meta = json.loads((folder / 'run.json').read_text())
        signature = meta.get('signature', meta)
        config = signature['config']
        assert (config['batch'], config['fresh'], config['rounds']) == (200, 40, 100)
        assert signature['trajectories'] == 200
        generations = np.arange(config['rounds'] + 1)
        denominator = 1.
        if prevalence is not None:
            theta = np.r_[1.5, np.zeros(config['d'] - 1),
                          prevalence_intercept(prevalence, 1.5)]
            denominator = float(conditional_moments(theta)[1])
        variance_metric = 'conditional_variance' if prevalence is not None else 'variance_ratio'
        with np.load(raw) as saved:
            np.testing.assert_allclose(saved[f'{METHODS[0]}__{risk_metric}'][:, 0],
                                       saved[f'{METHODS[1]}__{risk_metric}'][:, 0], atol=1e-13)
            case_methods = methods + (('method2_growing',) if args.include_growing and case == 'gaussian' else ())
            for method in case_methods:
                np.testing.assert_allclose(saved[f'{method}__{risk_metric}'][:, 0],
                                           saved[f'fresh_only__{risk_metric}'][:, 0], atol=1e-13)
                count_key = 'training_count' if case == 'kde' else 'selected_count'
                np.testing.assert_array_equal(saved[f'{method}__{count_key}'], config['batch'])
                label, color, line = styles[method]
                for row, metric in enumerate((risk_metric, variance_metric)):
                    values = saved[f'{method}__{metric}']
                    assert values.shape == (200, 101) and np.isfinite(values).all()
                    if row == 1:
                        values = values / denominator
                    mean, se = mean_se(values)
                    ax = axes[row, col]
                    ax.plot(generations, mean, color=color, ls=line, lw=1.65,
                            label=label, solid_capstyle='round')
                    ax.fill_between(generations, mean - se, mean + se,
                                    color=color, alpha=.14, linewidth=0)
                    for n in generations:
                        rows.append(dict(case=case, method=method,
                                         metric='kl' if row == 0 else 'variance_ratio',
                                         generation=int(n), mean=float(mean[n]), se=float(se[n])))
        sources.append(dict(case=case, path=str(raw.relative_to(ROOT)),
                            sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                            risk_metric=risk_metric, variance_metric=variance_metric,
                            variance_normalizer=denominator,
                            constant_lambda=float(meta['strength']) if args.include_proposed else None))
        # One letter identifies the entire column; both rows use that model.
        header = 'Logistic regression' if prevalence is not None else title
        pos = axes[0, col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, .965, f'({chr(97+col)}) {header}',
                 ha='center', va='top', fontsize=10, fontweight='semibold')
        subtitle = '50% positive labels' if prevalence is not None else (
            '5 dimensions, full covariance' if case == 'gaussian' else '1D bimodal target')
        if args.include_proposed:
            subtitle = ('50% positive' if prevalence is not None else
                        '5D, full covariance' if case == 'gaussian' else '1D bimodal')
            subtitle += rf'; $\lambda={meta["strength"]:g}$'
        fig.text((pos.x0 + pos.x1) / 2, .918, subtitle,
                 ha='center', va='top', fontsize=8, color='#657587')
        axes[0, col].set_ylim(bottom=0)
        axes[1, col].axhline(1., color='#7D8793', ls=':', lw=1.2, zorder=0)
        axes[1, col].set_title(
            'Conditional label variance' if prevalence is not None else
            'Covariance trace' if case == 'gaussian' else 'Density variance',
            pad=8, fontsize=8.5, color='#657587')
        axes[1, col].set_xlabel('Generation $n$', labelpad=4)
        for row in range(2):
            ax = axes[row, col]
            ax.set_xlim(0, config['rounds'])
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
            ax.grid(True, axis='y')
            ax.tick_params(width=.6, length=2.5, pad=3)
    axes[0, 0].set_ylabel('True-to-model KL (nats)', labelpad=6)
    axes[1, 0].set_ylabel('Variance / true value', labelpad=6)
    axes[1, 0].set_ylim(.87, 1.015)
    axes[1, 0].set_yticks([.90, .95, 1.])
    axes[1, 1].set_ylim(.96, 1.02)
    axes[1, 1].set_yticks([.96, .98, 1., 1.02])
    axes[1, 2].set_ylim(.99, 1.23)
    axes[1, 2].set_yticks([1., 1.1, 1.2])
    handles = [Line2D([], [], color=color, ls=line, lw=1.4, label=label)
               for label, color, line in styles.values()]
    handles.append(Line2D([], [], color='#7D8793', ls=':', lw=1.2, label='True variance ratio = 1'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .015),
               ncol=len(handles), frameon=False, handlelength=2.0 if len(handles) <= 4 else 1.6,
               columnspacing=1.35 if len(handles) <= 4 else .9,
               fontsize=None if len(handles) <= 4 else 7.2)
    stem = args.out / figure_name
    png_path = args.png_out / f'{figure_name}.png'
    fig.savefig(stem.with_suffix('.pdf'))
    fig.savefig(png_path, dpi=320)
    plt.close(fig)
    csv_write(stem.with_suffix('.csv'), rows)
    manifest = dict(
        figure='Constant-KL proposed method comparison' if args.include_proposed else
               'Baseline-only fixed-budget recursive learning',
        methods=list(methods), batch=200, fresh=40, synthetic=160,
        generations=100, trajectories=200, bands='pointwise mean +/- 1 SE',
        method_note='Existing constant-KL experiments; no scheduled-KL trajectories or '
                    'known-covariance theoretical curves are included.' if args.include_proposed else None,
        variance_note='Conditional label variance for logistic; covariance trace for Gaussian; '
                      'full represented density variance for KDE. All divided by the true value. '
                      'These measure modeled spread, not estimator variance across runs.',
        sources=sources,
        plot_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    stem.with_suffix('.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for case, *_ in CASES:
        for method in methods:
            final = {row['metric']: (row['mean'], row['se']) for row in rows
                     if row['case'] == case and row['method'] == method and row['generation'] == 100}
            print(case, method, final)
    print(f'Wrote {png_path}; PDF, source curves, and hashes saved at {stem}.pdf/.csv/.json')


if __name__ == '__main__':
    main()
