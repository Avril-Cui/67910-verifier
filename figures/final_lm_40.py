"""The matched-mask learner over 40 generations, for writeup/final.

  python3 figures/final_lm_40.py

Writes writeup/final/fig_lm_40.pdf (and .png), two panels (N = 10,000 stories, f = 0.5, seed 3100):
  (a) m_eff / N and (b) efficiency eta_n = m_eff / M_n of the growing KL anchor with a warm start and matched dropout
      masks, generations 0-40, against the exact-copy theory 1 + n f^2 and the square-root law m_eff^2 = a + b n fitted
      on generations 0-20 only (so generations 21-40 are a prediction). The band is the range of the three seeds, which
      exist through generation 20.
The learning curve of the main sweep ends at 4N, which the learner passes at generation 29. From there (open markers)
the test loss is converted with the longer curve: log-linear interpolation between the sweep's 4N point and the 6N
and 8N fits of reports/tinystory_sweepx_curve.json (one seed).
Data: reports/tinystory_warm40_summary.json, reports/tinystory_warmmatch{,2,3}_summary.json,
reports/tinystory_sweepx_curve.json. Nothing is refitted except the two coefficients of the square-root law.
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
MATCH, LAW, INK = '#C08A1E', '#243447', '#243447'
f = 0.5


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


long = method('warm40', 'wm_grow')
loss = np.array(long['test_nll'])
meff = np.array(long['measured_meff_over_N'], dtype=float)       # nan where the 4N curve ends
extra = json.loads((ROOT / 'reports' / 'tinystory_sweepx_curve.json').read_text())
at = dict(zip(extra['sizes'], extra['test_nll']))
four = long['predicted_test_nll'][12]                            # the sweep's loss at 4N (theory is 4N at generation 12)
sizes, losses = np.log([4, 6, 8]), np.array([four, at[60000], at[80000]])
beyond = np.isnan(meff)
if (loss[beyond] < losses[-1]).any():
    raise ValueError('A loss is below the 8N point of the longer curve.')
meff[beyond] = np.exp(np.interp(loss[beyond], losses[::-1], sizes[::-1]))
seeds = np.array([method(r, 'wm_grow')['measured_meff_over_N'] for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])

G = len(meff) - 1
n = np.arange(G + 1)
M = 1 + f * n                                                    # M_n / N
fitted = np.arange(seeds.shape[1])                               # generations 0-20
b, a = np.polyfit(fitted, meff[fitted] ** 2, 1)
law = np.sqrt(a + b * n)
first = int(np.argmax(beyond))                                   # first generation converted with the longer curve

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75))
fig.subplots_adjust(left=.07, right=.985, bottom=.3, top=.9, wspace=.2)
for k, ax in enumerate(axes):
    scale = np.ones(G + 1) if k == 0 else M
    ax.plot(n, (1 + n * f * f) / scale, ':', color=MATCH, lw=1.2)
    ax.plot(n, law / scale, '--', color=LAW, lw=1.0, zorder=6)
    ax.axvspan(fitted[-1], G + .5, color='#EEF2F6', lw=0, zorder=0)
    ax.fill_between(fitted, seeds.min(0) / scale[fitted], seeds.max(0) / scale[fitted], color=MATCH, alpha=.25, lw=0)
    ax.plot(n, meff / scale, '-', color=MATCH, lw=2.2, alpha=.75, zorder=4)
    ax.plot(n[:first], (meff / scale)[:first], 'o', color=MATCH, ms=2.6, mec='white', mew=.4, zorder=5)
    ax.plot(n[first:], (meff / scale)[first:], 'o', color='white', ms=2.6, mec=MATCH, mew=.7, zorder=5)
    ax.set_xticks(range(0, G + 1, 5))
    ax.set_xlim(0, G + .5)
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
label = dict(fontsize=6.8, va='center')
axes[0].set(title='(a) Effective sample size', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(.8, 11.4), yticks=range(1, 12, 2))
axes[0].annotate(f'{meff[-1]:.2f}', (G, meff[-1]), xytext=(G - .4, meff[-1] - .75), color=MATCH, ha='right', **label)
axes[0].annotate(f'{1 + G * f * f:.0f}', (G, 1 + G * f * f), xytext=(G - .2, 1 + G * f * f - 1.05), color=MATCH,
                 ha='right', **label)
axes[0].text(fitted[-1] + .6, .8 + .035 * 10.6, 'not used in the fit', fontsize=6.2, color='#526171', va='bottom')
axes[1].set(title=r'(b) Efficiency $\eta_n=m_{\mathrm{eff}}/M_n$', ylim=(0, 1.04))
axes[1].annotate(f'{meff[-1] / M[-1]:.2f}', (G, meff[-1] / M[-1]), xytext=(G - .4, meff[-1] / M[-1] - .07), color=MATCH,
                 ha='right', **label)
axes[1].annotate(f'{(1 + G * f * f) / M[-1]:.2f}', (G, (1 + G * f * f) / M[-1]),
                 xytext=(G - .4, (1 + G * f * f) / M[-1] + .06), color=MATCH, ha='right', **label)
handles = [plt.Line2D([], [], color=MATCH, lw=2.2, alpha=.75, marker='o', ms=3, mec='white', mew=.4),
           plt.Line2D([], [], color=MATCH, lw=2.2, alpha=.75, marker='o', ms=3, mfc='white', mec=MATCH, mew=.7),
           plt.Line2D([], [], color=MATCH, lw=1.2, ls=':'), plt.Line2D([], [], color=LAW, lw=1.0, ls='--')]
names = ['Warm start, matched masks (seed 3100; band: 3 seeds)', 'the same, converted with the 8N learning curve',
         r'Exact-copy theory $1+nf^2$', rf'$m_{{\mathrm{{eff}}}}^2={a:.2f}+{b:.2f}\,n$, fitted on generations 0-20']
legend = fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, 0), ncol=2, frameon=False, handlelength=2.3,
                    columnspacing=1.6)
for text, color in zip(legend.get_texts(), (MATCH, MATCH, MATCH, LAW)):
    text.set_color(color)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_40.{suffix}', **options)
show = [10, 20, 30, 40]
print('m_eff/N', np.round(meff[show], 2), 'law', np.round(law[show], 2), 'theory', 1 + np.array(show) * f * f)
print('efficiency', np.round((meff / M)[show], 3), 'first generation on the 8N curve', first)
print('gain per generation', {f'{i}-{j}': round((meff[j] - meff[i]) / (j - i), 3) for i, j in ((10, 20), (20, 30), (30, 40))})
print(f'law m^2 = {a:.3f} + {b:.3f} n; slope of m^2 over 20-40: {(meff[40] ** 2 - meff[20] ** 2) / 20:.3f}')
