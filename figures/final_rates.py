"""The rate at which the resolution grows sets the rate at which the lineage grows, for writeup/final.

  python3 figures/final_rates.py

Writes writeup/final/fig_rates.pdf (and .png), two panels for the histogram lineages of histogram/rates.py (exact
copy, growing trust, 3,000 generations, 200 runs), whose number of bins grows as k_n = k_0 (1 + n f^2)^(gamma / 3):
  (a) m_eff / N against the evidence 1 + n f^2 on logarithmic axes for nine rates gamma (f = 0.8), with the
      prediction of the two recursions in histogram/rates.py (dotted; nothing fitted);
  (b) the exponent of m_eff against the evidence where the evidence is at least 30 N, measured and predicted by the
      same recursions, for f = 0.5 and f = 0.8, against the asymptotic law gamma.
Colours are the levels of the paper: gamma = 0 saturates, gamma = 1 does not collapse, the rates in between show
vanishing efficiency (lighter to darker with gamma).
Data, nothing is refitted: histogram/results/rates.json.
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
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.4,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
SATURATION, NO_COLLAPSE, INK = '#C47F00', '#00795C', '#243447'
BLUES = ('#B9CBF3', '#9CB5EE', '#7F9FE8', '#628AE2', '#4674DB', '#2F5FD0', '#1F479F')   # vanishing efficiency
SHOWN = '0.8'

data = json.loads((ROOT / 'histogram' / 'results' / 'rates.json').read_text())
rates = data['setting']['rates']
colors = dict(zip([f'{r:g}' for r in rates], (SATURATION,) + BLUES + (NO_COLLAPSE,)))

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7))
fig.subplots_adjust(left=.07, right=.975, bottom=.26, top=.9, wspace=.34)

ax = axes[0]                                                        # (a) m_eff against the evidence
entry = data['fractions'][SHOWN]
evidence = np.array(entry['evidence'])
for key in [f'{r:g}' for r in rates]:
    arm = entry['arms'][key]
    ax.plot(evidence, arm['meff_over_N'], '-', color=colors[key], lw=1.7, alpha=.95)
    ax.plot(evidence, arm['predicted_meff_over_N'], ':', color=INK, lw=.7, zorder=6)
    nudge = {'1': 1.3, '0.875': .88, '0.125': 1.12, '0': .88}.get(key, 1)       # keep neighbouring labels apart
    ax.annotate(f'{float(key):g}', (evidence[-1], arm['meff_over_N'][-1]), xytext=(evidence[-1] * 1.12,
                arm['meff_over_N'][-1] * nudge), va='center', fontsize=6, color=INK, annotation_clip=False)
ax.annotate(r'$\gamma$', (evidence[-1], entry['arms']['1']['meff_over_N'][-1]),
            xytext=(evidence[-1] * 1.12, entry['arms']['1']['meff_over_N'][-1] * 2.9), va='center', fontsize=7,
            color=INK, annotation_clip=False)
ax.set(title=rf'(a) Histogram, $f={float(SHOWN):g}$', xscale='log', yscale='log', xlim=(1, evidence[-1]),
       ylim=(.9, 3000), xlabel=r'Evidence $1+nf^2$', ylabel=r'$m_{\mathrm{eff}}/N$')

ax = axes[1]                                                        # (b) the exponent
ax.plot([0, 1], [0, 1], ':', color=INK, lw=1.1, zorder=1)
for f, marker in (('0.5', 'o'), ('0.8', 's')):
    arms = data['fractions'][f]['arms']
    keys = [f'{r:g}' for r in rates]
    ax.plot(rates, [arms[k]['predicted_exponent'] for k in keys], '-', color='#A9B1BB', lw=.8, zorder=2)
    ax.scatter(rates, [arms[k]['exponent'] for k in keys], marker=marker, s=16, color=[colors[k] for k in keys],
               edgecolor='white', linewidth=.4, zorder=4)
ax.set(title='(b) Growth exponent', xlim=(-.04, 1.04), ylim=(-.04, 1.08),
       xlabel=r'Rate $\gamma$ of the resolution', ylabel=r'Exponent of $m_{\mathrm{eff}}$')
ax.set_xticks([0, .25, .5, .75, 1])
ax.set_yticks([0, .25, .5, .75, 1])
ax.set_xticklabels(['0', '0.25', '0.5', '0.75', '1'])
ax.set_yticklabels(['0', '0.25', '0.5', '0.75', '1'])
ax.legend([plt.Line2D([], [], color='#526171', marker='o', ms=3.6, lw=0, mec='white', mew=.4),
           plt.Line2D([], [], color='#526171', marker='s', ms=3.4, lw=0, mec='white', mew=.4),
           plt.Line2D([], [], color='#A9B1BB', lw=.8), plt.Line2D([], [], color=INK, lw=1.1, ls=':')],
          ['$f=0.5$', '$f=0.8$', 'Recursion, same generations', r'Limit: exponent $\gamma$'], loc='upper left',
          frameon=False, handlelength=1.6, borderaxespad=.1, labelspacing=.25)
for ax in axes:
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
STYLE = '#526171'
fig.legend([plt.Line2D([], [], color=STYLE, lw=1.7), plt.Line2D([], [], color=INK, lw=.7, ls=':')],
           ['Measured', 'Theory, nothing fitted'], loc='lower center', bbox_to_anchor=(.5, 0), ncol=2, frameon=False,
           handlelength=2.4, columnspacing=2.4, fontsize=6.8)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_rates.{suffix}', **options)

for f, e in data['fractions'].items():
    arms = e['arms']
    print(f'f={f}: m_eff/N at the end', {k: round(a['meff_over_N'][-1], 1) for k, a in arms.items()})
    print('   exponent', {k: round(a['exponent'], 2) for k, a in arms.items()})
    print('   predicted', {k: round(a['predicted_exponent'], 2) for k, a in arms.items()})
    print('   largest gap to the prediction', round(max(a['largest_gap_to_prediction'] for a in arms.values()), 3),
          ' at the end', round(max(a['gap_at_end'] for a in arms.values()), 3),
          ' efficiency at the end', {k: round(a['efficiency_at_end'], 3) for k, a in arms.items()})
