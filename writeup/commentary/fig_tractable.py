"""Fig. 1 of the commentary: true-to-model KL for the three tractable families (baseline, fresh-only,
constant KL anchor, and the growing anchor for the Gaussian). Reads the saved trajectories; fits nothing."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(sys.argv[1])  # repository root with the tractable results
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
                     'font.size': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 7.5, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'axes.edgecolor': '#A9B1BB', 'text.color': '#243447',
                     'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
                     'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42})
cases = [('logistic_regression/results/balanced', 'excess_ce', '(a) Logistic regression'),
         ('gaussian/results', 'excess_nll', '(b) Gaussian density (5D)'),
         ('kde/results', 'grid_kl', '(c) KDE (1D bimodal)')]
styles = {'fresh_only': ('Fresh-only (200 real)', '#168A80', '--'),
          'mixed_unregularized': ('Unregularized recursion', '#D66545', '-'),
          'method2': ('Constant KL anchor', '#6654A3', '-'),
          'method2_growing': ('Growing KL anchor', '#C08A1E', '-')}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.75))
fig.subplots_adjust(left=.075, right=.975, bottom=.33, top=.87, wspace=.28)
for ax, (rel, metric, title) in zip(axes, cases):
    lam = json.loads((ROOT / rel / 'run.json').read_text())['strength']
    with np.load(ROOT / rel / 'trajectories.npz') as z:
        for m, (label, color, ls) in styles.items():
            key = f'{m}__{metric}'
            if key not in z:
                continue
            v = z[key]
            mean, se = v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))
            g = np.arange(len(mean))
            ax.plot(g, mean, color=color, ls=ls, lw=1.4)
            ax.fill_between(g, mean - se, mean + se, color=color, alpha=.15, lw=0)
    ax.set_title(f'{title}; $\\lambda={lam:g}$')
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_ylim(bottom=0)
    ax.set_xlabel('Generation $n$', labelpad=2); ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
axes[0].set_ylabel('True-to-model KL')
fig.legend(handles=[Line2D([], [], color=c, ls=l, lw=1.4, label=s) for s, c, l in styles.values()],
           loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(.52, -.01), columnspacing=1.2)
fig.savefig('fig_tractable.pdf'); fig.savefig('fig_tractable.png', dpi=250)
