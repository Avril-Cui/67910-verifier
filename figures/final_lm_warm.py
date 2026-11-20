"""TinyStories with a warm start and matched dropout masks, for writeup/final.

  python3 figures/final_lm_warm.py

Writes writeup/final/fig_lm_warm.pdf (and .png), three panels (N = 10,000 stories, f = 0.5, 20 generations):
  (a) m_eff / N and (b) efficiency eta_n = m_eff / M_n of the growing KL anchor lambda_n = (1 + n f^2)/f - 1: warm start
      with matched masks (3 seeds), warm start with an eval-mode teacher (2 seeds), warm start with no explicit anchor
      (lambda = 0, 1x epochs, no extra KL contexts; 1 seed), from scratch (2 seeds), against the exact-copy theory
      1 + n f^2 and Eq. (5) of the report driven by the eval-mode copy-only control (dash-dot);
  (c) m_eff / N of the copy-only controls (no fresh data, KL term only): warm with matched masks, warm with an
      eval-mode teacher, and from scratch (+2N KL contexts, 2x epochs). m_eff is not defined below the smallest
      learning-curve size (0.25 N), which the from-scratch control reaches after generation 17.
Data: reports/tinystory_warmmatch{,2,3}_summary.json, reports/tinystory_evalmode20_summary.json (eval-mode teacher and
its control), reports/tinystory_warm24_summary.json (no anchor), reports/tinystory_growing20_summary.json (from scratch)
and reports/tinystory_control20_summary.json (from-scratch control). Nothing is refitted.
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
MATCH, EVAL, NOANCHOR, SCRATCH, INK = '#C08A1E', '#407BA7', '#D66545', '#8A939D', '#243447'
f = 0.5


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


matched = np.array([method(r, 'wm_grow')['measured_meff_over_N'] for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
evalmode = method('evalmode20', 'wf_grow')
noanchor = np.array(method('warm24', 'wf_unreg')['measured_meff_over_N'])   # lambda = 0, 1x epochs, no extra contexts
scratch = method('growing20', 'klgrowctx2ep2')
controls = {'matched': method('warmmatch', 'wmcp')['measured_meff_over_N'],
            'eval': method('evalmode20', 'wcp')['measured_meff_over_N'],
            'scratch': method('control20', 'distillctx2ep2')['measured_meff_over_N']}   # None once below 0.25 N

fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
fig.subplots_adjust(left=.065, right=.985, bottom=.3, top=.9, wspace=.3)
G = matched.shape[1] - 1
n = np.arange(G + 1)
M = 1 + f * n                                    # M_n / N
e = np.array(evalmode['measured_meff_over_N'])
lossy = np.array(evalmode['lossy_meff_over_N'][:len(e)])
s = np.array(scratch['measured_meff_over_N'])
for k, ax in enumerate(axes[:2]):                # (a) m_eff / N, (b) eta_n = m_eff / M_n
    scale = np.ones(G + 1) if k == 0 else M
    ax.plot(n, (1 + n * f * f) / scale, ':', color=MATCH, lw=1.2)
    ax.fill_between(n, matched.min(0) / scale, matched.max(0) / scale, color=MATCH, alpha=.2, lw=0)
    ax.plot(n, matched.mean(0) / scale, '-', color=MATCH, lw=1.8, marker='^', ms=2.6, mec='white', mew=.4, zorder=4)
    ax.plot(np.arange(len(e)), e / scale[:len(e)], '-', color=EVAL, lw=1.4, marker='o', ms=2.4, mec='white', mew=.4)
    ax.plot(np.arange(len(lossy)), lossy / scale[:len(lossy)], '-.', color=EVAL, lw=.9, alpha=.8)
    u = noanchor[:G + 1]
    ax.plot(n, u / scale, '-', color=NOANCHOR, lw=1.4, marker='D', ms=2.2, mec='white', mew=.4)
    ax.plot(np.arange(len(s)), s / scale[:len(s)], '-', color=SCRATCH, lw=1.4, marker='s', ms=2.4, mec='white', mew=.4)
    ax.set_xticks(range(0, G + 1, 4))
    ax.set_xlim(0, G + .3)
label = dict(fontsize=6.8, va='center', ha='left')
axes[0].annotate(f'{matched.mean(0)[-1]:.2f}', (G, matched.mean(0)[-1]), xytext=(G - 2.6, matched.mean(0)[-1] + .45),
                 color=MATCH, **label)
axes[0].set(title='(a) Effective sample size', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(.9, 6.1))
axes[1].annotate(f'{matched.mean(0)[-1] / M[-1]:.2f}', (G, matched.mean(0)[-1] / M[-1]),
                 xytext=(G - 2.6, matched.mean(0)[-1] / M[-1] + .08), color=MATCH, **label)
axes[1].set(title=r'(b) Efficiency $\eta_n=m_{\mathrm{eff}}/M_n$', ylim=(0, 1.04))
ax = axes[2]
for key, color, marker in (('matched', MATCH, '^'), ('eval', EVAL, 'o'), ('scratch', SCRATCH, 's')):
    v = np.array(controls[key], dtype=float)            # None (not measurable) becomes nan and is not drawn
    ax.plot(np.arange(len(v)), v, '-', color=color, lw=1.4, marker=marker, ms=2.4, mec='white', mew=.4)
ax.axhline(1, color=SCRATCH, lw=.5, zorder=0)
ax.set(title=r'(c) Copy-only controls, $m_{\mathrm{eff}}/N$', xlim=(0, G + .3), ylim=(.2, 1.12),
       yticks=[.2, .4, .6, .8, 1])
ax.set_xticks(range(0, G + 1, 4))
for ax in axes:
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
handles = [plt.Line2D([], [], color=MATCH, lw=1.8, marker='^', ms=3, mec='white', mew=.4),
           plt.Line2D([], [], color=EVAL, lw=1.4, marker='o', ms=3, mec='white', mew=.4),
           plt.Line2D([], [], color=NOANCHOR, lw=1.4, marker='D', ms=2.6, mec='white', mew=.4),
           plt.Line2D([], [], color=SCRATCH, lw=1.4, marker='s', ms=3, mec='white', mew=.4),
           plt.Line2D([], [], color=MATCH, lw=1.2, ls=':'), plt.Line2D([], [], color=EVAL, lw=.9, ls='-.')]
names = ['Warm start, matched masks (3 seeds)', 'Warm start, eval-mode teacher', 'Warm start, no anchor',
         'From scratch', r'Exact-copy theory (Prop. 5.2)', 'Eq. (5), eval-mode copy loss']
legend = fig.legend(handles, names, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False, handlelength=2.3,
                    columnspacing=1.6)
for text, color in zip(legend.get_texts(), (MATCH, EVAL, NOANCHOR, SCRATCH, MATCH, EVAL)):
    text.set_color(color)
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_warm.{suffix}', **extra)
print('matched mean', np.round(matched.mean(0)[[1, 3, 6, 12, 20]], 2), 'range at 20', matched[:, -1].round(2))
print('no anchor', np.round(noanchor[[1, 3, 6, 12, 20]], 2))
print('eval-mode', np.round(e[[1, 3, 6, 12, 20]], 2), 'peak', e.max().round(2), 'at', int(e.argmax()),
      'Eq. (5)', np.round(lossy[[7, 12, 20]], 2), 'largest gap through 7', np.abs(e - lossy)[:8].max().round(3))
print('from scratch', np.round(s[[1, 3, 6, 12, 20]], 2))
print('controls', {k: np.round(np.array(v, dtype=float)[[1, 12, 17, 20]], 2) for k, v in controls.items()})
