"""Absorption loss with a capacity dial (regression on the first k features), for writeup/final.

  python3 -m regression.simulate && python3 figures/final_capacity.py

Writes writeup/final/fig_capacity.pdf (and .png), two panels (N = 10,000 examples, f = 0.5, mean of 300 runs):
  (a) m_eff / N over 200 generations of a least-squares learner with growing trust and an exact copy, for six fixed
      capacities (1/4 to 8 times the capacity that is best for one batch) and for a capacity that grows with the
      evidence N (1 + n f^2). Dashed: the paper's prediction for each lineage, nothing fitted. Dotted: 1 + n f^2.
  (b) the dial: m_eff / N against the capacity at generations 0, 10, 50 and 200. Curves: the prediction for every
      capacity. Points: the six simulated capacities. The peak of each curve is the best capacity at that generation.
The fixed capacities all end in saturation and share its colour, light to dark with the capacity; the growing one
has the colour of no collapse.
Data: regression/results/summary.json (regression/simulate.py). Nothing is refitted.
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
NOCOLLAPSE, INK, MUTED = '#00795C', '#243447', '#526171'
RAMP = ('#EBCB8B', '#DDAA4A', '#C47F00', '#9C6200', '#754700', '#4D2E00')     # saturation, light to dark
TIMES = ('#B9C2CC', '#8B98A7', '#5C6B7C', '#243447')                          # generations, light to dark
F = '0.5'

data = json.loads((ROOT / 'regression' / 'results' / 'summary.json').read_text())
entry = data['fractions'][F]
theory = np.array(entry['theory'])
G = len(theory) - 1
n = np.arange(G + 1)
base = data['setting']['batch_capacity']
fixed = [arm for arm in entry['arms'] if arm != 'grow']
colors = dict(zip(fixed, RAMP), grow=NOCOLLAPSE)

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
fig.subplots_adjust(left=.075, right=.985, bottom=.3, top=.9, wspace=.24)

ax = axes[0]
ax.plot(n, theory, ':', color=INK, lw=1.2, zorder=8)
ends = np.array([entry['arms'][arm]['meff_over_N'][-1] for arm in fixed])
place = np.log(ends)                                            # label heights, pushed apart where two would touch
for i in range(1, len(place)):
    place[i] = max(place[i], place[i - 1] + .42)
for arm, height in zip(fixed + ['grow'], list(np.exp(place)) + [None]):
    run = entry['arms'][arm]
    ax.plot(n, run['meff_over_N'], '-', color=colors[arm], lw=2.6 if arm != 'grow' else 1.7, alpha=.8,
            zorder=4 if arm != 'grow' else 6)
    ax.plot(n, run['predicted'], '--', color=INK, lw=.55, zorder=7)
    if arm != 'grow':                                           # name each fixed capacity at its line's end
        ax.annotate(f'$k={arm}$', (G, run['meff_over_N'][-1]), xytext=(G * 1.015, height), va='center',
                    fontsize=6.6, color=INK, annotation_clip=False)
ax.set(title='(a) Six fixed capacities and a growing one', yscale='log', xlim=(0, G), ylim=(.04, 90),
       ylabel=r'$m_{\mathrm{eff}}/N$')
ax.set_xlabel('Generation $n$', labelpad=1)
ax.set_xticks(range(0, G + 1, 50))
ax.set_yticks([.1, 1, 10], ['0.1', '1', '10'])
ax.grid(True, axis='y')
ax.tick_params(width=.6, length=2.5, pad=2)

ax = axes[1]
dial = entry['dial']
capacities = np.array(dial['capacities'])
for g, predicted, shade in zip(dial['generations'], dial['predicted'], TIMES):
    predicted = np.array(predicted)
    ax.plot(capacities, predicted, '-', color=shade, lw=1.3, zorder=3)
    points = [entry['arms'][arm]['meff_over_N'][g] for arm in fixed]
    ax.scatter([int(arm) for arm in fixed], points, s=17, color=[colors[arm] for arm in fixed], edgecolors='white',
               linewidths=.6, zorder=5)
    peak = predicted.argmax()
    ax.annotate(f'$n={g}$', (capacities[peak], predicted[peak]), xytext=(9, 3), textcoords='offset points',
                ha='left', va='bottom', fontsize=6.6, color=INK)
ax.axvline(base, color=MUTED, lw=.7, ls=(0, (1, 2)), zorder=1)
ax.annotate('best for\none batch', (base, .05), xytext=(-3, 0), textcoords='offset points', ha='right', va='bottom',
            fontsize=6.4, color=MUTED, linespacing=1.1)
ax.set(title='(b) The capacity dial', xscale='log', yscale='log', xlim=(3.5, 400), ylim=(.04, 90))
ax.set_xlabel('Capacity $k$ (features fitted)', labelpad=1)
ax.set_xticks([5, 10, 20, 40, 80, 160, 320], ['5', '10', '20', '40', '80', '160', '320'])
ax.set_xticks([], minor=True)
ax.set_yticks([.1, 1, 10], ['0.1', '1', '10'])
ax.grid(True, axis='y')
ax.tick_params(width=.6, length=2.5, pad=2)

handles = [plt.Line2D([], [], color=RAMP[2], lw=1.9), plt.Line2D([], [], color=NOCOLLAPSE, lw=1.9),
           plt.Line2D([], [], color=INK, lw=1.2, ls=':'), plt.Line2D([], [], color=INK, lw=.7, ls='--'),
           plt.Line2D([], [], color=TIMES[2], lw=1.3),
           plt.Line2D([], [], color=RAMP[2], lw=0, marker='o', ms=4.2, mec='white', mew=.6)]
names = ['Capacity fixed (light: small, dark: large)', 'Capacity grows with the evidence',
         r'Theory $1+nf^2$', 'Prediction, nothing fitted', 'Prediction for every capacity', 'Simulated']
fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False, handlelength=2.3,
           columnspacing=1.6)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_capacity.{suffix}', **options)
show = [g for g in (0, 10, 50, 100, 200) if g <= G]
print('generation', show)
print('theory    ', np.round(theory[show], 2))
for arm in fixed + ['grow']:
    run = entry['arms'][arm]
    print(f'{arm:>5s} measured ', np.round(np.array(run['meff_over_N'])[show], 2), ' predicted',
          np.round(np.array(run['predicted'])[show], 2), '' if run['ceiling'] is None else f'ceiling {run["ceiling"]:.1f}')
