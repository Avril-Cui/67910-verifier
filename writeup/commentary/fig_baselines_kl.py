"""TinyStories: baselines vs. KL anchoring on one figure.

Baselines come from the overnight run (generations 0-6, 3 seeds);
lambda=5 with both fixes comes from the long run (2 seeds), and the growing anchor from the growing run (2 seeds), both shown to generation 6 like the others. Bands are +/-1 SE over seeds; m_eff bands map the cross-entropy band through the
real-data learning curve.
Run: python3 fig_baselines_kl.py   (reads summ.json, long_summary.json and growing_summary.json in this folder)
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

O = json.load(open('summ.json'))['overnight']
L = list(json.load(open('long_summary.json'))['methods'].values())[0]
GR = list(json.load(open('growing_summary.json'))['methods'].values())[0]
SIZES = np.array([2500, 3750, 5000, 7500, 10000, 15000, 20000, 30000, 40000.])
SWEEP = np.array([3.0012, 2.7300, 2.5472, 2.3426, 2.2107, 2.0546, 1.9524, 1.8327, 1.7549])
N, G = 10000, 6


def meff(ce):  # invert the real-data learning curve (log-linear in m), in units of N
    return np.exp(np.interp(ce, SWEEP[::-1], np.log(SIZES[::-1]))) / N


# Validated categorical palette (dataviz validator, light surface): red, aqua, violet, amber.
SERIES = [
    dict(d=O['Mixed unregularized'], label='Unregularized recursion', color='#e34948', ls='-', marker='o', extend=True),
    dict(d=O['Fresh-only reset'], label='Fresh-only reset', color='#199e70', ls='--', marker='s', extend=True),
    dict(d=dict(test_nll=L['test_nll'][:G + 1], se=L['standard_error'][:G + 1]), label=r'Constant KL anchor, $\lambda{=}5$ (ours)',
         color='#6250d6', ls='-', marker='D', extend=False, lw=2.2),
    dict(d=dict(test_nll=GR['test_nll'][:G + 1], se=GR['standard_error'][:G + 1]),
         label=r'Growing KL anchor, $\lambda_n=(1+nf^2)/f-1$ (ours)', color='#c98500', ls='-', marker='^', lw=2.2),
]
INK, MUTED, GRID = '#1f2933', '#6b7480', '#e3e7ec'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
                     'font.size': 8.5, 'axes.titlesize': 9.5, 'axes.labelsize': 8.5, 'xtick.labelsize': 7.5,
                     'ytick.labelsize': 7.5, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'axes.edgecolor': '#a9b1bb', 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'pdf.fonttype': 42})

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
fig.subplots_adjust(left=.075, right=.985, bottom=.27, top=.905, wspace=.26)
gen0 = SERIES[0]['d']['test_nll'][0]
for panel, ax in enumerate(axes):
    for s in SERIES:
        ce, se = np.array(s['d']['test_nll']), np.array(s['d']['se'])
        x = np.arange(len(ce))
        y, lo, hi = (ce, ce - se, ce + se) if panel == 0 else (meff(ce), meff(ce + se), meff(ce - se))
        ax.fill_between(x, lo, hi, color=s['color'], alpha=.16, lw=0)
        ax.plot(x, y, color=s['color'], ls=s['ls'], lw=s.get('lw', 1.5), marker=s['marker'], ms=3.2,
                markeredgecolor='white', markeredgewidth=.5, zorder=3)
    ax.axhline(gen0 if panel == 0 else 1.0, color=MUTED, lw=.8, ls=(0, (1, 2)), zorder=1)
    ax.set_xlim(0, G + .2)
    ax.set_xticks(range(0, G + 1))
    ax.set_xlabel('Generation $n$')
    ax.grid(True, axis='y', color=GRID, lw=.6)
    ax.tick_params(width=.6, length=2.5, pad=2)

axes[0].set(ylabel='Test cross-entropy (nats/token)', title='(a) Test loss  (lower is better)', ylim=(2.03, 2.43))
axes[1].set(ylabel=r'Effective sample size $m_{\mathrm{eff}}/N$', title='(b) Effective sample size  (higher is better)',
            ylim=(.55, 1.6))
axes[0].set_yticks(np.arange(2.05, 2.41, .05))
axes[0].text(G, gen0 + .004, 'generation 0', color=MUTED, fontsize=7, va='bottom', ha='right')
axes[1].text(G, .988, 'generation 0', color=MUTED, fontsize=7, va='top', ha='right')
from matplotlib.lines import Line2D
handles = [Line2D([], [], color=s['color'], ls=s['ls'], lw=s.get('lw', 1.5), marker=s['marker'], ms=4,
                  markeredgecolor='white', markeredgewidth=.5, label=s['label']) for s in SERIES]
fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, -.01), ncol=2, frameon=False,
           fontsize=7.3, columnspacing=1.4, handlelength=2.4)
fig.savefig('fig_baselines_kl.pdf')
fig.savefig('fig_baselines_kl.png', dpi=300)
print('saved fig_baselines_kl.pdf / .png')
