"""Test cross-entropy by generation for the TinyStories learners of fig_lm_warm, for writeup/final.

  python3 figures/final_lm_loss.py

Writes writeup/final/fig_lm_loss.pdf (and .png), two panels (N = 10,000 stories, f = 0.5, 20 generations):
  (a) test cross-entropy (nats per token) of the growing KL anchor: warm start with matched masks (3 seeds), warm start
      with an eval-mode teacher (2 seeds), warm start with no explicit anchor (1 seed) and from scratch (2 seeds).
      Dotted lines: models trained on N, 2N, 3N and 4N real stories only (the learning curve that converts test
      cross-entropy to m_eff). Dashed: the exact-copy theory for this anchor, m_eff/N = 1 + n/4, read off the
      learning curve up to 4N (generation 12) and, beyond it, off a power law E + A m^-alpha fitted to the nine
      learning-curve points (reports/tinystory_diagnose.json), drawn thinner;
  (b) the copy-only controls (no fresh data, KL term only).
It also prints the values at generations 0, 1, 3, 6, 12 and 20 (the appendix table of the report).
Data: the summaries read by figures/final_lm_warm.py; only the power law of the extrapolated theory is fitted here.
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
MATCH, EVAL, NOANCHOR, SCRATCH, SUB = '#C08A1E', '#407BA7', '#D66545', '#8A939D', '#657587'
G = 20


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


def loss(run, name):
    return np.array(method(run, name)['test_nll'][:G + 1])


matched = np.array([loss(r, 'wm_grow') for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
learners = [('Warm start, matched masks (3 seeds)', matched.mean(0), MATCH, '^', 1.8),
            ('Warm start, eval-mode teacher', loss('evalmode20', 'wf_grow'), EVAL, 'o', 1.4),
            ('Warm start, no anchor', loss('warm24', 'wf_unreg'), NOANCHOR, 'D', 1.4),
            ('From scratch', loss('growing20', 'klgrowctx2ep2'), SCRATCH, 's', 1.4)]
controls = [(loss('warmmatch', 'wmcp'), MATCH, '^'), (loss('evalmode20', 'wcp'), EVAL, 'o'),
            (loss('control20', 'distillctx2ep2'), SCRATCH, 's')]
# Real-data-only fits: the exact-copy theory of wf_grow has m_eff/N = 1 + n/4, so its predicted test cross-entropy at
# generations 0, 4, 8 and 12 is the learning curve at N, 2N, 3N and 4N.
curve = method('evalmode20', 'wf_grow')
assert np.allclose(np.array(curve['theory_meff_over_N'])[[0, 4, 8, 12]], [1, 2, 3, 4])
reference = {m: curve['predicted_test_nll'][4 * (m - 1)] for m in (1, 2, 3, 4)}
# Theory beyond the measured curve: a power law E + A m^-alpha fitted (least squares, grid over E) to the learning curve.
sweep = json.loads((ROOT / 'reports' / 'tinystory_diagnose.json').read_text())['reference']
sizes, values = np.array(sweep['sizes'], float) / 1e4, np.array(sweep['test_nll'])
fits = []
for floor in np.linspace(.5, values.min() - 1e-3, 1200):
    slope, intercept = np.polyfit(np.log(sizes), np.log(values - floor), 1)
    fits.append((np.sum((floor + np.exp(intercept + slope * np.log(sizes)) - values) ** 2), floor, slope, intercept))
_, FLOOR, SLOPE, INTERCEPT = min(fits)
power = lambda m: FLOOR + np.exp(INTERCEPT + SLOPE * np.log(m))
assert np.max(np.abs(power(sizes) - values)) < .01
theory_meff = 1 + np.arange(G + 1) / 4
measured = np.array([v if v is not None else np.nan for v in curve['predicted_test_nll'][:G + 1]])
theory = np.where(np.isnan(measured), power(theory_meff), measured)

fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.55))
fig.subplots_adjust(left=.085, right=.985, bottom=.3, top=.9, wspace=.27)
n = np.arange(G + 1)
a, b = axes
for m, value in reference.items():
    a.axhline(value, color=SUB, ls=':', lw=.8, zorder=0)
    a.text(G + .2, value + .006, f'{"" if m == 1 else m}$N$ real', ha='right', va='bottom', fontsize=6, color=SUB)
a.fill_between(n, matched.min(0), matched.max(0), color=MATCH, alpha=.2, lw=0)
inside = theory_meff <= 4
a.plot(n[inside], theory[inside], '--', color='#243447', lw=1.1, label='Theory, exact copy ($1+n/4$)', zorder=2)
a.plot(n[~inside | (n == 12)], theory[~inside | (n == 12)], '--', color='#243447', lw=.7, alpha=.6, zorder=2)
for name, y, color, marker, width in learners:
    a.plot(n, y, '-', color=color, lw=width, marker=marker, ms=2.5, mec='white', mew=.4, label=name,
           zorder=4 if color == MATCH else 3)
a.set(title='(a) Anchored learners', ylabel='Test cross-entropy (nats/token)', ylim=(1.64, 2.26))
for y, color, marker in controls:
    b.plot(n, y, '-', color=color, lw=1.4, marker=marker, ms=2.5, mec='white', mew=.4)
b.set(title='(b) Copy-only controls', ylim=(2.1, 3.2))
for ax in axes:
    ax.set_xticks(range(0, G + 1, 4))
    ax.set_xlim(0, G + .3)
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
legend = fig.legend(*a.get_legend_handles_labels(), loc='lower center', bbox_to_anchor=(.5, 0), ncol=2, frameon=False,
                    handlelength=2.3, columnspacing=1.6, labelcolor='linecolor')
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_loss.{suffix}', **extra)
pick = [0, 1, 3, 6, 12, 20]
for name, y, *_ in learners:
    print(f'{name:38s}', ' & '.join(f'{v:.3f}' for v in y[pick]))
for name, (y, *_) in zip(('control, matched masks', 'control, eval-mode teacher', 'control, from scratch'), controls):
    print(f'{name:38s}', ' & '.join(f'{v:.3f}' for v in y[pick]))
print('real stories only', {f'{m}N': round(v, 3) for m, v in reference.items()})
print(f'power law: {FLOOR:.3f} + m^{SLOPE:.3f} * {np.exp(INTERCEPT):.3f}; theory at generations 16, 20:',
      theory[[16, 20]].round(3))
print('matched seeds at 20:', matched[:, -1].round(3), 'lowest generation:', {name: int(y.argmin()) for name, y, *_ in learners})
