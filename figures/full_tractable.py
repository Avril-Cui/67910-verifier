"""Tractable-model figures of the full report (writeup/full).

  python3 figures/full_tractable.py

Writes to writeup/full/:
  baseline_fixed_budget.png          fresh-only vs. unregularized recursion
  proposed_method_fixed_budget.png   adds the constant KL anchor and, for the Gaussian, the growing anchor
Reads the saved trajectories; no models are fitted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from logistic_regression.metrics import conditional_moments  # noqa: E402
from logistic_regression.model import prevalence_intercept  # noqa: E402

OUT = ROOT / 'writeup' / 'full'
METHODS = ('fresh_only', 'mixed_unregularized')
CASES = (
    ('logistic_balanced', 'logistic_regression/results/balanced',
     'Logistic regression (50% positive)', 'excess_ce', .5),
    ('gaussian', 'gaussian/results_lambda_grid5', 'Gaussian density', 'excess_nll', None),
    ('kde', 'kde/results', 'KDE density', 'grid_kl', None),
)


def mean_se(v):
    return v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))


def figure(proposed):
    methods = METHODS + ('method2',) if proposed else METHODS
    figure_name = 'proposed_method_fixed_budget' if proposed else 'baseline_fixed_budget'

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
    if proposed:
        styles = {
            'fresh_only': ('Fresh-only', '#168A80', '--'),
            'mixed_unregularized': ('Unregularized', '#D66545', '-'),
            'method2': ('Proposed (constant KL)', '#6654A3', '-'),
            'method2_growing': ('Growing anchor (Prop. 4.2)', '#C08A1E', '-'),
        }
    fig, axes = plt.subplots(2, 3, figsize=(7.5, 4.0), sharex=True)
    fig.subplots_adjust(left=.09, right=.975, bottom=.19, top=.89,
                        wspace=.30, hspace=.43)
    for col, (case, relative, title, risk_metric, prevalence) in enumerate(CASES):
        folder = ROOT / relative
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
        with np.load(folder / 'trajectories.npz') as saved:
            np.testing.assert_allclose(saved[f'{METHODS[0]}__{risk_metric}'][:, 0],
                                       saved[f'{METHODS[1]}__{risk_metric}'][:, 0], atol=1e-13)
            case_methods = methods + (('method2_growing',) if proposed and case == 'gaussian' else ())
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
        # One letter identifies the entire column; both rows use that model.
        header = 'Logistic regression' if prevalence is not None else title
        pos = axes[0, col].get_position()
        fig.text((pos.x0 + pos.x1) / 2, .965, f'({chr(97+col)}) {header}',
                 ha='center', va='top', fontsize=10, fontweight='semibold')
        subtitle = '50% positive labels' if prevalence is not None else (
            '5 dimensions, full covariance' if case == 'gaussian' else '1D bimodal target')
        if proposed:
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
    fig.savefig(OUT / f'{figure_name}.png', dpi=320)
    plt.close(fig)


if __name__ == '__main__':
    figure(proposed=False)
    figure(proposed=True)
