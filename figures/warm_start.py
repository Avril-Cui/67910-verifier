"""Warm start versus the two-pager Fig. 3 scratch runs on TinyStories (N = 10,000, f = 0.5, generations 0-6).

  python3 figures/warm_start.py

Writes writeup/two_pager/fig_warm_eta.pdf (and .png), two panels:
  (a) effective sample size m_eff / N, (b) efficiency eta_n = m_eff / M_n with M_n = N (1 + f n).

What differs between the warm and scratch arms (language_model/tinystory_v2/config_fig3_warm.json vs. the Fig. 3 runs):
  * initialization: from generation 1 each warm learner starts from the previous generation's weights, and carries its
    AdamW state; scratch learners start from random weights with a fresh optimizer;
  * optimizer: warm uses lr 1e-4 (50 warmup steps, cosine decay to 0) and weight decay 0; scratch uses lr 3e-4 (constant
    after warmup) and weight decay 0.1;
  * compute is the same within each arm across the two protocols: anchored arms train 2x E* epochs with +2N KL contexts,
    the lambda = 0 arm 1x E*.
Fresh-only reset refits from scratch in both protocols, so it is drawn once (from the warm run).

Exact-copy theory (dotted) is drawn for the anchored arms only: Prop. 1 (lambda = 5) and Prop. 2 (growing). It assumes
each fit reaches the penalized optimum from a fresh start. A warm fine-tune starts at the previous model and stops short
of that optimum, which acts as an extra anchor, so the lambda = 0 theory (Prop. 1 with lambda = 0) does not describe the
warm no-anchor arm and is omitted.

Data: figures/data/warm_fig3.json (warm test NLL per seed, and the learning-curve sweep used for both protocols), and
the scratch runs in figures/data/{summ,long_summary,growing_summary}.json. Converting with the original sweep
(ts2-sweep) instead of ts2-sweep-f20 changes every value by at most 0.01. Nothing is refitted.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE / 'data'
OUT = HERE.parent / 'writeup' / 'two_pager'

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
UNREG, FRESH, DARK, GOLD, GREY, INK = '#D66545', '#168A80', '#4B3A8F', '#C08A1E', '#8A939D', '#243447'

W = json.loads((DATA / 'warm_fig3.json').read_text())
N, f, G = W['stories'], W['fresh_fraction'], 6
n = np.arange(G + 1)
M = N * (1 + f * n)
SEEDS = (3100, 3101, 3102)
LX, SWEEP = np.log(W['sweep']['sizes']), np.array(W['sweep']['test_nll'])


def meff(nll):
    """Learning-curve inversion, in units of N (sweep NLL decreases in m). Outside the sweep's range: NaN, not clamped."""
    nll = np.asarray(nll, float)
    inside = (nll >= SWEEP.min()) & (nll <= SWEEP.max())
    if not inside.all():
        print(f'Note: {int((~inside).sum())} test NLL value(s) outside the sweep range; left undefined.')
    return np.where(inside, np.exp(np.interp(-nll, -SWEEP, LX)), np.nan) / N


def warm(arm):
    """Per-seed m_eff / N; generation 0 is that seed's initial model."""
    rows = [meff([W['test_nll'][f'initial_s{s}']['0']] + [W['test_nll'][f'{arm}_s{s}'][str(g)] for g in range(1, G + 1)])
            for s in SEEDS if f'{arm}_s{s}' in W['test_nll']]
    return np.array(rows)


def prop1(lam):
    """Prop. 1 (exact copy, constant lambda), m_eff / N."""
    rho = 1 - f / (1 + lam)
    floor = 1 / (f * (2 * (1 + lam) - f))
    return 1 / (rho ** (2 * n) + (1 - rho ** (2 * n)) * floor)


summary = lambda name: list(json.loads((DATA / name).read_text())['methods'].values())[0]
S = json.loads((DATA / 'summ.json').read_text())['overnight']
# key, warm arm, label, colour, marker, scratch test NLL (None: same protocol in both), exact-copy theory (None: omitted)
ARMS = [('grow', 'wf_grow', 'Growing KL anchor', GOLD, '^', summary('growing_summary.json'), 1 + n * f * f),
        ('const', 'wf_const5', r'Constant KL anchor ($\lambda=5$)', DARK, 'D', summary('long_summary.json'), prop1(5)),
        ('unreg', 'wf_unreg', r'No anchor ($\lambda=0$)', UNREG, 'o', dict(test_nll=S['Mixed unregularized']['test_nll'],
                                                                         seeds=3), None),
        ('fresh', 'fresh_reset', 'Fresh-only reset', FRESH, 's', None, None)]

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
fig.subplots_adjust(left=.07, right=.94, bottom=.31, top=.9, wspace=.32)
for k, ax in enumerate(axes):
    scale = np.ones(G + 1) if k == 0 else N / M          # (a) m_eff / N, (b) eta_n = m_eff / M_n
    ends = []                                            # end-of-line value labels: [position, value, colour]
    for key, arm, label, color, marker, scratch, theory in ARMS:
        if theory is not None:
            ax.plot(n, theory * scale, ':', color=color, lw=1.2)
        if scratch is not None:
            ax.plot(n, meff(scratch['test_nll'][:G + 1]) * scale, '--', color=color, lw=.9, alpha=.6, marker=marker,
                    ms=2.6, mfc='white', mew=.7)
        e = warm(arm) * scale
        mean = e.mean(0)
        if len(e) > 1:
            ax.fill_between(n, e.min(0), e.max(0), color=color, alpha=.16, lw=0)
        ax.plot(n, mean, '-', color=color, lw=1.8, marker=marker, ms=3.6, mec='white', mew=.5, zorder=4)
        ends.append([mean[-1], mean[-1], color])
        if k == 0:
            print(f'{key:6s} warm m_eff/N {np.round(mean, 3)} ({len(e)} seeds)'
                  + (f'  scratch {np.round(meff(scratch["test_nll"][:G + 1]), 3)}' if scratch is not None else '')
                  + (f'  theory {np.round(theory, 3)}' if theory is not None else ''))
    gap = .1 if k == 0 else .045                       # keep value labels from overlapping
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, value, color in ends:
        ax.annotate(f'{value:.2f}', (n[-1], value), xytext=(n[-1] + .2, y), textcoords='data', va='center',
                    fontsize=6.6, color=color, annotation_clip=False)
    ax.axhline(1, color=GREY, lw=.5, zorder=0)
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xticks(n)
    ax.set_xlim(0, G + .15)
    ax.set_xlabel('Generation $n$', labelpad=1)
axes[0].set(title='(a) Effective sample size', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(.55, 2.6))
axes[1].set(title=r'(b) Efficiency $\eta_n=m_{\mathrm{eff}}/M_n$', ylabel=r'$\eta_n$', ylim=(0, 1.05))

arm_handles = [Line2D([], [], color=c, marker=m, ms=3.6, mec='white', mew=.5, lw=1.8, label=l)
               for _, _, l, c, m, _, _ in ARMS]
style_handles = [Line2D([], [], color=INK, lw=1.8, label='warm start (band: seed range)'),
                 Line2D([], [], color=INK, lw=.9, ls='--', alpha=.6, label='from scratch (two-pager Fig. 3)'),
                 Line2D([], [], color=INK, lw=1.2, ls=':', label='exact-copy theory (Props. 1, 2)')]
fig.legend(handles=arm_handles, loc='lower center', bbox_to_anchor=(.5, .075), ncol=4, frameon=False,
           columnspacing=1.6, handlelength=2.3)
fig.legend(handles=style_handles, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False,
           columnspacing=1.6, handlelength=2.3)
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_warm_eta.{suffix}', **extra)
print(OUT / 'fig_warm_eta.pdf')
