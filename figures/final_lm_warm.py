"""TinyStories with a warm start and matched dropout masks, for writeup/final.

  python3 figures/final_lm_warm.py

Writes writeup/final/fig_lm_warm.pdf (and .png), two panels of m_eff / N (N = 10,000 stories, f = 0.5):
  (a) growing KL anchor lambda_n = (1 + n f^2)/f - 1, warm start with matched masks (3 seeds, 20 generations), warm
      start with an eval-mode teacher (2 seeds, 11 generations), from scratch (2 seeds, 12 generations), against the
      exact-copy theory 1 + n f^2 and Eq. (3) driven by the eval-mode copy-only control (dash-dot);
  (b) copy-only controls (no fresh data, KL term only): warm with matched masks, warm with an eval-mode teacher, and
      from scratch (+2N KL contexts, 2x epochs).
Data: reports/tinystory_warmmatch{,2,3}_summary.json, reports/tinystory_warm12_summary.json (eval-mode teacher),
figures/data/growing_summary.json and summ.json (from scratch). Nothing is refitted.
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
MATCH, EVAL, SCRATCH, INK = '#C08A1E', '#407BA7', '#8A939D', '#243447'
f = 0.5


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


matched = np.array([method(r, 'wm_grow')['measured_meff_over_N'] for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
evalmode = method('warm12', 'wf_grow')
scratch = list(json.loads((HERE / 'data' / 'growing_summary.json').read_text())['methods'].values())[0]
controls = {'matched': method('warmmatch', 'wmcp')['measured_meff_over_N'],
            'eval': method('warm12', 'wcp')['measured_meff_over_N'],
            'scratch': json.loads((HERE / 'data' / 'summ.json').read_text())['predict']['distillctx2ep2']['meff']}

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(width_ratios=[1.45, 1]))
fig.subplots_adjust(left=.07, right=.97, bottom=.17, top=.9, wspace=.24)
ax = axes[0]
G = matched.shape[1] - 1
n = np.arange(G + 1)
ax.plot(n, 1 + n * f * f, ':', color=MATCH, lw=1.2)
ax.fill_between(n, matched.min(0), matched.max(0), color=MATCH, alpha=.2, lw=0)
ax.plot(n, matched.mean(0), '-', color=MATCH, lw=1.8, marker='^', ms=3, mec='white', mew=.4, zorder=4)
e = np.array(evalmode['measured_meff_over_N'])
ax.plot(np.arange(len(e)), e, '-', color=EVAL, lw=1.4, marker='o', ms=2.6, mec='white', mew=.4)
lossy = np.array(evalmode['lossy_meff_over_N'][:len(e)])
ax.plot(np.arange(len(lossy)), lossy, '-.', color=EVAL, lw=.9, alpha=.8)
s = np.array(scratch['measured_meff_over_N'])
ax.plot(np.arange(len(s)), s, '-', color=SCRATCH, lw=1.4, marker='s', ms=2.6, mec='white', mew=.4)
label = dict(fontsize=6.8, va='center', ha='left')
ax.text(6.0, 4.15, 'exact-copy theory\n' + r'$1+nf^2$', color=MATCH, **label)
ax.text(13.0, 3.78, f'warm start, matched masks\n3 seeds, {matched.mean(0)[-1]:.2f} at $n={G}$', color=MATCH, **label)
ax.text(11.4, 2.06, 'warm start, eval-mode teacher', color=EVAL, **label)
ax.text(11.4, 1.66, 'Eq. (3), its measured copy loss', color=EVAL, alpha=.9, **label)
ax.text(12.4, 1.3, 'from scratch', color=SCRATCH, **label)
ax.set(title='(a) Growing KL anchor', ylabel=r'$m_{\mathrm{eff}}/N$', xlim=(0, G + .3), ylim=(.9, 6.1))
ax.set_xticks(range(0, G + 1, 2))

ax = axes[1]
for key, color, marker, text, xy in (('matched', MATCH, '^', 'warm, matched masks', (6.3, 1.06)),
                                       ('eval', EVAL, 'o', 'warm,\neval-mode teacher', (1.0, .6)),
                                       ('scratch', SCRATCH, 's', 'from scratch', (0.4, .79))):
    v = np.array(controls[key])
    ax.plot(np.arange(len(v)), v, '-', color=color, lw=1.4, marker=marker, ms=2.6, mec='white', mew=.4)
    ax.text(*xy, text, color=color, **label)
ax.axhline(1, color=SCRATCH, lw=.5, zorder=0)
ax.set(title='(b) Copy-only controls', xlim=(0, G + .3), ylim=(.5, 1.15))
ax.set_xticks(range(0, G + 1, 4))
for ax in axes:
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_warm.{suffix}', **extra)
print('matched mean', np.round(matched.mean(0)[[1, 3, 6, 12, 20]], 2), 'range at 20', matched[:, -1].round(2))
print('eval-mode', np.round(e[[1, 3, 6, 11]], 2), 'lossy', np.round(lossy[:8], 2))
print('controls', {k: np.round(np.array(v)[[1, -1]], 2) for k, v in controls.items()})
