"""Absorption loss in a histogram lineage, for writeup/final.

  python3 -m histogram.simulate && python3 figures/final_histogram.py

Writes writeup/final/fig_histogram.pdf (and .png), two panels (N = 4,000 examples, f = 0.5, mean of 300 runs):
  (a) m_eff / N and (b) efficiency eta_n = m_eff / M_n over 200 generations of a histogram learner with growing trust
      and an exact copy, for three ways of choosing its resolution: fixed at the value that is best for one batch
      (with the paper's prediction B + V_0 / (1 + n f^2) and its ceiling), growing with the evidence N (1 + n f^2),
      and fixed 8 times finer. The exact-copy theory 1 + n f^2 is dotted.
The colours of the first two arms are those of the levels they end in (saturation, no collapse).
Data: histogram/results/summary.json (histogram/simulate.py). Nothing is refitted.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'writeup' / 'final'
plt.rcParams.update({    # the two-pager style (figures/two_pager.py)
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
SATURATION, NOCOLLAPSE, FINE, INK = '#C47F00', '#00795C', '#6B7A8C', '#243447'   # the paper's level colours
F = '0.5'

data = json.loads((ROOT / 'histogram' / 'results' / 'summary.json').read_text())
entry = data['fractions'][F]
f = float(F)
theory = np.array(entry['theory'])
G = len(theory) - 1
n = np.arange(G + 1)
M = 1 + f * n
base = data['setting']['batch_resolution']
arms = [('grow', NOCOLLAPSE, 'Resolution grows with the evidence'),
        ('batch', SATURATION, f'Resolution fixed, best for one batch ({base} bins)'),
        ('fine', FINE, f'Resolution fixed, 8 times finer ({8 * base} bins)')]

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75))
fig.subplots_adjust(left=.07, right=.985, bottom=.33, top=.9, wspace=.2)
for k, ax in enumerate(axes):
    scale = np.ones(G + 1) if k == 0 else M
    ax.plot(n, theory / scale, ':', color=INK, lw=1.2, zorder=6)
    ax.plot(n, np.array(entry['batch_prediction']) / scale, '--', color=INK, lw=.9, zorder=5)
    for arm, color, _ in arms:
        size = np.array(entry['arms'][arm]['meff_over_N'])
        low, high = np.array(entry['arms'][arm]['meff_low']), np.array(entry['arms'][arm]['meff_high'])
        ax.fill_between(n, low / scale, high / scale, color=color, alpha=.2, lw=0)
        ax.plot(n, size / scale, '-', color=color, lw=2.0, alpha=.85, zorder=4)
    ax.set_xlim(0, G)
    ax.set_xticks(range(0, G + 1, 50))
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
label = dict(fontsize=6.8, va='center', ha='right')
ceiling = entry['batch_ceiling']
axes[0].axhline(ceiling, color=SATURATION, lw=.7, ls=(0, (1, 2)), zorder=1)
axes[0].set(title='(a) Effective sample size', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(0, theory[-1] * 1.06))
axes[0].text(G - 2, ceiling + 2.0, f'ceiling {ceiling:.1f}', color=INK, **label)
for arm, color, _ in arms:
    last = entry['arms'][arm]['meff_over_N'][-1]
    lift = {'grow': -8.5, 'batch': -2.6, 'fine': 2.6}[arm]
    axes[0].text(G - 2, last + lift, f'{last:.1f}', color=INK, **label)
axes[1].set(title=r'(b) Efficiency $\eta_n=m_{\mathrm{eff}}/M_n$', ylim=(0, 1.04))
for arm, color, _ in arms:
    last = entry['arms'][arm]['efficiency'][-1]
    lift = {'grow': .07, 'batch': .06, 'fine': .07}[arm]
    axes[1].text(G - 2, last + lift, f'{last:.2f}', color=INK, **label)
handles = [plt.Line2D([], [], color=color, lw=2.0, alpha=.85) for _, color, _ in arms]
handles += [plt.Line2D([], [], color=INK, lw=1.2, ls=':'), plt.Line2D([], [], color=INK, lw=.9, ls='--')]
names = [name for _, _, name in arms] + [r'Exact-copy theory $1+nf^2$',
                                         r'Prediction for the fixed resolution, $B+V_0/(1+nf^2)$']
fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, 0), ncol=2, frameon=False, handlelength=2.3,
           columnspacing=1.6)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_histogram.{suffix}', **options)
show = [0, 10, 20, 50, 100, 200]
print('generation', show)
print('theory    ', np.round(theory[show], 2))
print('prediction', np.round(np.array(entry['batch_prediction'])[show], 2), f'(ceiling {ceiling:.2f})')
for arm, _, _ in arms:
    print(f'{arm:10s}', np.round(np.array(entry['arms'][arm]['meff_over_N'])[show], 2),
          'efficiency', np.round(np.array(entry['arms'][arm]['efficiency'])[show], 3))
