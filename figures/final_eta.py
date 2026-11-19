"""Effective sample size and efficiency over 300 generations against the exact-copy theory, for writeup/final.

  python3 figures/final_eta.py

Writes writeup/final/fig_eta.pdf (and .png), four panels: for the Gaussian and for logistic regression,
the effective sample size m_eff / N and the efficiency eta_n = m_eff / M_n with M_n = N (1 + f n).

Setting: N = 200 rows per generation, fresh fraction f = 0.2, 200 trajectories per learner. Learners: growing anchor
lambda_n = (1 + n f^2)/f - 1, the constant anchor each model's validation selected (lambda = 20 for the Gaussian, 10
for logistic regression), no anchor, and fresh-only (N new real rows each generation, no memory). m_eff inverts each model's Monte Carlo calibration curve (expected risk of a plain fit on m real rows,
m = 60 ... 24,400). Solid: mean over trajectories, band: 95% interval of the mean. Dotted: the exact-copy recursion
V_n = (1 - f a_n)^2 V_{n-1} + a_n^2, a_n = 1 / (1 + lambda_n), m_eff / N = 1 / V_n (Props. 5.1 and 5.2).

Data, nothing is refitted:
  gaussian/results_growing/trajectories.npz                   5-D Gaussian, full covariance (gaussian/growing_simulate.py)
  gaussian/results_eta/gauss_eta.npz                          its calibration curve (gaussian/eta_simulate.py)
  logistic_regression/results_growing/balanced/*.npz          logistic regression (logistic_regression/growing_simulate.py)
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
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
FRESH, UNREG, KL, GROW = '#168A80', '#D66545', '#6654A3', '#C08A1E'
N, f, G = 200, 0.2, 300
KEYS = ('method2_growing', 'method2', 'mixed_unregularized', 'fresh_only')
n = np.arange(G + 1)
M = N * (1 + f * n)


def load():
    """Per model: constant anchor strength, risk trajectories by learner, and the calibration curve."""
    out = []
    for model, folder, risk, calibration in [
            ('Gaussian', ROOT / 'gaussian' / 'results_growing', 'excess_nll',
             ROOT / 'gaussian' / 'results_eta' / 'gauss_eta.npz'),
            ('Logistic', ROOT / 'logistic_regression' / 'results_growing' / 'balanced', 'excess_ce',
             ROOT / 'logistic_regression' / 'results_growing' / 'balanced' / 'calibration.npz')]:
        t, c = np.load(folder / 'trajectories.npz'), np.load(calibration)
        strength = json.loads((folder / 'run.json').read_text())['strength']      # the validated constant anchor
        out.append((model, strength, {k: t[f'{k}__{risk}'] for k in KEYS}, c['sizes'], c['curve']))
    return out


def meff(risk, sizes, curve):
    """Calibration inversion (risk decreases in m); NaN outside the calibrated range, not clamped."""
    risk = np.asarray(risk, float)
    inside = (risk <= curve.max()) & (risk >= curve.min())
    return np.where(inside, np.exp(np.interp(-np.log(np.maximum(risk, 1e-300)), -np.log(curve), np.log(sizes))), np.nan)


def theory(strengths):
    V, out = 1.0, [1.0]
    for lam in strengths:
        a = 1 / (1 + lam)
        V = (1 - f * a) ** 2 * V + a * a
        out.append(1 / V)
    return np.array(out)


MODELS = load()
STRENGTHS = ', '.join(f'${strength:g}$ {model.lower() if model != "Gaussian" else model}' for model, strength, *_ in MODELS)


def arms(strength):
    """(learner, legend label, colour, exact-copy theory) for a model whose constant anchor is `strength`."""
    return [('method2_growing', r'Growing anchor $\lambda_n=(1+nf^2)/f-1$', GROW,
             theory([(1 + k * f * f) / f - 1 for k in range(1, G + 1)])),
            ('method2', rf'Constant anchor ($\lambda=$' + f'{STRENGTHS})', KL, theory([strength] * G)),
            ('mixed_unregularized', r'No anchor $\lambda=0$', UNREG, theory([0.0] * G)),
            ('fresh_only', 'Fresh-only (no memory)', FRESH, np.ones(G + 1))]


ARMS = arms(MODELS[0][1])       # labels and colours for the legend

fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.5))
fig.subplots_adjust(left=.055, right=.955, bottom=.34, top=.9, wspace=.52)
for j, (model, strength, risks, sizes, curve) in enumerate(MODELS):
    for k in range(2):
        ax = axes[2 * j + k]
        scale = np.full(G + 1, N, float) if k == 0 else M          # m_eff / N, then m_eff / M_n
        ends = []
        for key, label, color, th in arms(strength):
            e = risks[key]
            mean, se = e.mean(0), e.std(0, ddof=1) / np.sqrt(len(e))
            value = meff(mean, sizes, curve) / scale
            lo = meff(mean + 1.96 * se, sizes, curve) / scale
            hi = meff(np.maximum(mean - 1.96 * se, 1e-12), sizes, curve) / scale
            ax.fill_between(n, lo, hi, color=color, alpha=.18, lw=0)
            ax.plot(n, th * N / scale, ':', color=color, lw=1.0)
            ax.plot(n, value, '-', color=color, lw=1.3)
            ends.append([value[-1], value[-1], color])
            if k == 0:
                print(f'{model:9s}{key:20s} m_eff/N ' + ' '.join(f'n={g}: {value[g]:.2f} (th {th[g]:.2f})'
                                                               for g in (1, 10, 50, 100, 200, G))
                      + f'   eta_{G} = {value[G] * N / M[G]:.3f} (th {th[G] * N / M[G]:.3f})')
        ax.set_ylim((0, None) if k == 0 else (0, 1.04))
        gap = (ax.get_ylim()[1] - ax.get_ylim()[0]) * .085
        ends.sort(key=lambda r: r[0])
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for y, value, color in ends:
            ax.annotate(f'{value:.2f}', (G, value), xytext=(G + 8, y), textcoords='data', va='center', fontsize=6.2,
                        color=color, annotation_clip=False)
        ax.grid(True, axis='y')
        ax.tick_params(width=.6, length=2.5, pad=2)
        ax.set_xlim(0, G)
        ax.set_xticks([0, 100, 200, 300])
        ax.set_xlabel('Generation $n$', labelpad=1)
        quantity = r'$m_{\mathrm{eff}}/N$' if k == 0 else r'$\eta_n=m_{\mathrm{eff}}/M_n$'
        ax.set_title(f'({"abcd"[2 * j + k]}) {model}: {quantity}')

# Legend: one entry per learner, text in the line colour; then the line styles.
handles = [plt.Line2D([], [], color=c, lw=1.5) for _, _, c, _ in ARMS]
handles += [plt.Line2D([], [], color='#243447', lw=1.5), plt.Line2D([], [], color='#243447', lw=1.1, ls=':')]
labels = [l for _, l, _, _ in ARMS] + ['measured (95% band)', 'exact-copy theory']
legend = fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False,
                    handlelength=2.2, columnspacing=1.6)
for text, (_, _, c, _) in zip(legend.get_texts(), ARMS):
    text.set_color(c)
for suffix, extra in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_eta.{suffix}', **extra)
print(OUT / 'fig_eta.pdf')
