"""Warm-start version of the two-pager Fig. 3 (b): eta_n = m_eff / M_n, warm start against the Fig. 3 scratch runs.

  python3 figures/warm_start.py

Writes writeup/two_pager/fig_warm_eta.pdf (and .png). Settings are the Fig. 3 ones (N = 10,000, f = 0.5; anchors with
+2N KL contexts and 2x E*); the only change is the warm start (language_model/tinystory_v2/config_fig3_warm.json).
Data: figures/data/warm_fig3.json (warm test NLL per seed and the learning-curve sweep), and the scratch runs in
summ.json, long_summary.json and growing_summary.json. Both are converted to m_eff with the same sweep curve.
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
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
UNREG, FRESH, DARK, GOLD, GREY = '#D66545', '#168A80', '#4B3A8F', '#C08A1E', '#8A939D'

W = json.loads((DATA / 'warm_fig3.json').read_text())
N, f, G = W['stories'], W['fresh_fraction'], 6
n = np.arange(G + 1)
M = N * (1 + f * n)
SEEDS = (3100, 3101, 3102)
lx, sweep = np.log(W['sweep']['sizes']), np.array(W['sweep']['test_nll'])


def meff(nll):
    """Learning-curve inversion: test NLL -> number of real stories (sweep NLL decreases in m)."""
    return np.exp(np.interp(-np.asarray(nll, float), -sweep, lx))


def warm(arm):
    """Per-seed eta curves; generation 0 is that seed's initial model."""
    rows = []
    for s in SEEDS:
        d = W['test_nll'].get(f'{arm}_s{s}')
        if d:
            rows.append(meff([W['test_nll'][f'initial_s{s}']['0']] + [d.get(str(g), np.nan) for g in range(1, G + 1)]) / M)
    return np.array(rows)


def theory(lam):
    """Prop. 1 (exact copy), as m_eff / N."""
    rho = 1 - f / (1 + lam)
    floor = 1 / (f * (2 * (1 + lam) - f))
    return np.array([1 / (rho ** (2 * k) + (1 - rho ** (2 * k)) * floor) for k in n])


S = json.loads((DATA / 'summ.json').read_text())['overnight']
first = lambda name: list(json.loads((DATA / name).read_text())['methods'].values())[0]['test_nll'][:G + 1]
scratch = {'grow': first('growing_summary.json'), 'const': first('long_summary.json'),
           'unreg': S['Mixed unregularized']['test_nll'], 'fresh': S['Fresh-only reset']['test_nll']}
exact = {'grow': 1 + n * f * f, 'const': theory(5), 'unreg': theory(0), 'fresh': np.ones(G + 1)}
arms = [('grow', 'wf_grow', 'Growing KL', GOLD, '^'),
        ('const', 'wf_const5', r'Constant KL ($\lambda=5$)', DARK, 'D'),
        ('unreg', 'wf_unreg', r'Unregularized ($\lambda=0$)', UNREG, 'o'),
        ('fresh', 'fresh_reset', 'Fresh-only reset', FRESH, 's')]

fig, ax = plt.subplots(figsize=(7.6, 4.6))
ax.grid(True, axis='y')
ax.axhline(1, color=GREY, lw=.6)
for key, arm, label, color, marker in arms:
    ax.plot(n, exact[key] * N / M, ':', color=color, lw=1.4)
    ax.plot(n, meff(scratch[key]) / M, '--', color=color, lw=1.0, alpha=.55, marker=marker, ms=3, mfc='none')
    e = warm(arm)
    mean = np.nanmean(e, 0)
    ax.plot(n, mean, '-', color=color, lw=2.2, marker=marker, ms=5.5, mec='white', mew=1,
            label=f'{label}  ({len(e)} seed{"s" if len(e) > 1 else ""})')
    if len(e) > 1:
        ax.fill_between(n, np.nanmin(e, 0), np.nanmax(e, 0), color=color, alpha=.15, lw=0)
    ax.annotate(f'{mean[-1]:.2f}', (n[-1], mean[-1]), xytext=(6, 0), textcoords='offset points', va='center',
                fontsize=8, color=color)
    print(f'{key:6s} warm {np.round(mean, 3)}  scratch {np.round(meff(scratch[key]) / M, 3)}  '
          f'theory {np.round(exact[key] * N / M, 3)}')
ax.set(xlabel='Generation $n$', ylabel=r'$\eta_n = m_{\mathrm{eff}}/M_n$', ylim=(0, 1.1), xlim=(-.15, G + .5))
ax.set_xticks(n)
handles, _ = ax.get_legend_handles_labels()
handles += [Line2D([], [], color='#526171', lw=2.2, label='solid: warm start'),
            Line2D([], [], color='#526171', lw=1, ls='--', alpha=.6, label='dashed: Fig. 3 scratch start'),
            Line2D([], [], color='#526171', lw=1.4, ls=':', label='dotted: exact-copy theory')]
ax.legend(handles=handles, frameon=False, fontsize=7.5, loc='lower left', ncol=2)
fig.suptitle(f'TinyStories, Fig. 3 settings with warm start ($N={N:,}$, $f={f}$; anchors +2N KL contexts, 2×E*)\n'
             r'$M_n=N(1+fn)$; $m_{\mathrm{eff}}$ from the learning-curve sweep; band = seed range',
             x=.01, ha='left', fontsize=9.5)
fig.tight_layout(rect=(0, 0, 1, .9))
for suffix, extra in (('pdf', {}), ('png', dict(dpi=160, facecolor='white'))):
    fig.savefig(OUT / f'fig_warm_eta.{suffix}', **extra)
print(OUT / 'fig_warm_eta.pdf')
