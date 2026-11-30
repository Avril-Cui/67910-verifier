"""The systematic-error prediction against the language model, for writeup/final.

  python3 curve_fitting/average_only.py && python3 figures/final_toy.py

Writes writeup/final/fig_toy.pdf (and .png), two panels (N = 10,000 stories, f = 0.5):
  (a) m_eff / N by generation: the exact-copy theory 1 + n f^2, the report's corollary for a learner that can only
      average (learning-curve exponent alpha = 0.40, nothing fitted), and the warm-started growing anchor with
      matched masks (mean of 3 seeds);
  (b) gain in effective samples per fresh story from one anchored update on b fresh stories, starting from a model
      trained on N real stories (generation 0) and from the matched-mask learner at generation 6: measured (seed
      3100) and predicted by the same proposition. Predictions are drawn for b <= N, where the fixed-family
      assumption applies.
Data: curve_fitting/results/average_only.json (curve_fitting/average_only.py), reports/tinystory_warmmatch{,2,3}_summary.json,
reports/tinystory_batch0_summary.json and reports/tinystory_batch6_summary.json. Nothing is refitted.
"""
import json
import re
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
MATCH, PREDICTED, INK = '#C08A1E', '#407BA7', '#243447'


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


def level(run):
    """Measured gain per fresh story by batch size (units of N) from a batch-size run."""
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    out = {}
    for label, entry in data.items():
        b = int(re.search(r'([\d,]+) fresh stories', label).group(1).replace(',', ''))/10000
        before, after = entry['measured_meff_over_N'][:2]
        out[b] = (after - before)/b
    return dict(sorted(out.items()))


toy = json.loads((ROOT / 'curve_fitting' / 'results' / 'average_only.json').read_text())
rows = toy['mixed']['rows']
matched = np.array([method(r, 'wm_grow')['measured_meff_over_N'] for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
n = np.arange(matched.shape[1])

fig, (a, b) = plt.subplots(1, 2, figsize=(6.8, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1]))
fig.subplots_adjust(left=.07, right=.985, bottom=.3, top=.9, wspace=.27)
a.plot(n, [r['theory'] for r in rows], color=INK, lw=1, ls=':', zorder=2)
a.plot(n, [r['closed_form'] for r in rows], color=PREDICTED, lw=1.5, zorder=3)
a.fill_between(n, matched.min(0), matched.max(0), color=MATCH, alpha=.2, lw=0, zorder=3)
a.plot(n, matched.mean(0), color=MATCH, lw=1.5, marker='o', ms=2.6, zorder=4)
a.set(xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$', xlim=(0, 20), ylim=(.9, 6.2), xticks=range(0, 21, 4))
a.set_title('(a) Effective sample size')
a.grid(axis='y')

x = toy['batches']
keep = [i for i, v in enumerate(x) if v <= 1]
for key, run, marker, fill in (('real_data_1N', 'batch0', 'o', MATCH), ('learner_generation_6', 'batch6', 's', 'white')):
    measured = level(run)
    b.plot([x[i] for i in keep], [toy['level_test'][key][i] for i in keep], color=PREDICTED, lw=1.5, zorder=3)
    b.plot(list(measured), list(measured.values()), ls='none', marker=marker, ms=4, color=MATCH,
           markerfacecolor=fill, markeredgewidth=1, zorder=4)
b.axhline(1, color=INK, lw=1, ls=':', zorder=1)
b.text(.42, .905, 'start: $N$ real stories', fontsize=6.8, va='bottom')
b.text(.118, .62, 'start: learner at generation 6', fontsize=6.8, va='bottom')
b.set_xscale('log')
b.set_xticks(x)
b.set_xticklabels([f'{v:g}' for v in x])
b.minorticks_off()
b.set(xlabel='Fresh stories in the update, $b/N$', ylabel='Gain per fresh story', xlim=(.11, 2.3), ylim=(0, 1.12))
b.set_title('(b) One update, by start model')
b.grid(axis='y')

handles = [Line2D([0], [0], color=INK, lw=1, ls=':', label=r'Theory, all error noise ($1+nf^2$)'),
           Line2D([0], [0], color=PREDICTED, lw=1.5, label=rf'Systematic error, $\alpha={toy["alpha"]:.2f}$ (no fit)'),
           Line2D([0], [0], color=MATCH, lw=1.5, marker='o', ms=2.6, label='Language model, measured')]
fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(.5, .01), handlelength=2.2,
           columnspacing=1.6)
OUT.mkdir(parents=True, exist_ok=True)
for suffix in ('pdf', 'png'):
    fig.savefig(OUT / f'fig_toy.{suffix}', dpi=300)
print('wrote', OUT / 'fig_toy.pdf')
