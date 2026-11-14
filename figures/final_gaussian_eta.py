"""Gaussian effective sample size and efficiency against the exact-copy theory, for writeup/final.

  python3 figures/final_gaussian_eta.py

Writes writeup/final/fig_gaussian_eta.pdf (and .png), two panels over 300 generations:
  (a) effective sample size m_eff / N, (b) efficiency eta_n = m_eff / M_n with M_n = N (1 + f n).

Setting (gaussian/eta_simulate.py): 5-dimensional Gaussian with full covariance, N = 200 rows per generation, fresh
fraction f = 0.2, 200 trajectories per learner. Learners: growing anchor lambda_n = (1 + n f^2)/f - 1, constant
lambda = 10, no anchor, and fresh-only (N new real rows each generation, no memory).
m_eff inverts the Monte Carlo calibration curve stored with the run (expected excess NLL of a plain fit on m real rows,
m = 60 ... 24,400). Solid: mean over trajectories, band: 95% interval of the mean. Dotted: the exact-copy recursion
V_n = (1 - f a_n)^2 V_{n-1} + a_n^2, a_n = 1 / (1 + lambda_n), m_eff / N = 1 / V_n (Props. 1 and 2).
Data: gaussian/results_eta/gauss_eta.npz. Nothing is refitted.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'writeup' / 'final'
z = np.load(HERE.parent / 'gaussian' / 'results_eta' / 'gauss_eta.npz')

plt.rcParams.update({    # the two-pager style (figures/two_pager.py)
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
FRESH, UNREG, KL, GROW, GREY = '#168A80', '#D66545', '#6654A3', '#C08A1E', '#8A939D'

N, f = 200, 0.2
sizes, curve, M = z['sizes'], z['curve'], z['M']
G = len(M) - 1
n = np.arange(G + 1)


def meff(excess):
    """Calibration inversion (excess NLL decreases in m); NaN outside the calibrated range, not clamped."""
    excess = np.asarray(excess, float)
    inside = (excess <= curve.max()) & (excess >= curve.min())
    return np.where(inside, np.exp(np.interp(-np.log(np.maximum(excess, 1e-300)), -np.log(curve), np.log(sizes))), np.nan)


def theory(strengths):
    V, out = 1.0, [1.0]
    for lam in strengths:
        a = 1 / (1 + lam)
        V = (1 - f * a) ** 2 * V + a * a
        out.append(1 / V)
    return np.array(out)


ARMS = [('method2_growing', r'Growing anchor $\lambda_n=(1+nf^2)/f-1$', GROW,
         theory([(1 + k * f * f) / f - 1 for k in range(1, G + 1)])),
        ('method2', r'Constant anchor $\lambda=10$', KL, theory([10.0] * G)),
        ('mixed_unregularized', r'No anchor $\lambda=0$', UNREG, theory([0.0] * G)),
        ('fresh_only', 'Fresh-only (no memory)', FRESH, np.ones(G + 1))]

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75))
fig.subplots_adjust(left=.07, right=.93, bottom=.31, top=.9, wspace=.3)
for k, ax in enumerate(axes):
    scale = np.full(G + 1, N, float) if k == 0 else M          # (a) m_eff / N, (b) m_eff / M_n
    ends = []
    for key, label, color, th in ARMS:
        e = z[key]
        mean, se = e.mean(0), e.std(0, ddof=1) / np.sqrt(len(e))
        value = meff(mean) / scale
        lo, hi = meff(mean + 1.96 * se) / scale, meff(np.maximum(mean - 1.96 * se, 1e-12)) / scale
        ax.fill_between(n, lo, hi, color=color, alpha=.18, lw=0)
        ax.plot(n, th * N / scale, ':', color=color, lw=1.1)
        ax.plot(n, value, '-', color=color, lw=1.5)
        ends.append([value[-1], value[-1], color, label])
        if k == 0:
            print(f'{key:20s} m_eff/N ' + ' '.join(f'n={g}: {value[g]:.2f} (th {th[g]:.2f})' for g in (1, 10, 50, 100, G))
                  + f'   eta_{G} = {value[G] * N / M[G]:.3f} (th {th[G] * N / M[G]:.3f})')
    gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * .07
    ends.sort(key=lambda r: r[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, value, color, label in ends:
        ax.annotate(f'{value:.2f}', (G, value), xytext=(G + 6, y), textcoords='data', va='center', fontsize=6.6,
                    color=color, annotation_clip=False)
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlim(0, G)
    ax.set_xlabel('Generation $n$', labelpad=1)
axes[0].set(title='(a) Effective sample size', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(0, None))
axes[1].set(title=r'(b) Efficiency $\eta_n=m_{\mathrm{eff}}/M_n$', ylabel=r'$\eta_n$', ylim=(0, 1.04))

# Legend: one entry per learner, text in the line colour; then the line styles.
handles = [plt.Line2D([], [], color=c, lw=1.5) for _, _, c, _ in ARMS]
handles += [plt.Line2D([], [], color='#243447', lw=1.5), plt.Line2D([], [], color='#243447', lw=1.1, ls=':')]
labels = [l for _, l, _, _ in ARMS] + ['measured (95% band)', 'exact-copy theory']
legend = fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False,
                    handlelength=2.2, columnspacing=1.6)
for text, (_, _, c, _) in zip(legend.get_texts(), ARMS):
    text.set_color(c)
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_gaussian_eta.{suffix}', **extra)
print(OUT / 'fig_gaussian_eta.pdf')
