"""Each cause of collapse in isolation, in tractable models, for writeup/final (Section 7).

  python3 figures/final_causes.py

Writes writeup/final/fig_causes.pdf (and .png), three panels of m_eff / N by generation, one per cause:
  (a) trust: the 5-D Gaussian (N = 200, f = 0.2, 200 trajectories) with no anchor, the validated constant anchor
      and the growing anchor;
  (b) copy loss: the same Gaussian with a copy error injected into the model the anchor copies: 1% of the
      generation-0 risk at every generation (growing anchor, and the best schedule), or a copy loss that fades as
      1/n^2 (growing anchor);
  (c) absorption loss: the histogram lineage (N = 4,000, f = 0.8, 300 runs, 300 generations) with its resolution
      fixed at the best value for one batch (saturation), growing with the evidence N (1 + n f^2) (no collapse), or
      growing with its square root (vanishing efficiency).
Solid: mean (band: 95% interval of the mean). Dotted, in the colour of the arm: its prediction from Lemma 5.1 of the
paper, with nothing fitted; black dotted: the exact-copy theory 1 + n f^2. Colours rank the arms of a panel from best (green)
to worst (red).
Data, nothing is refitted: gaussian/results_growing/ and gaussian/results_eta/gauss_eta.npz (gaussian/growing_simulate.py,
gaussian/eta_simulate.py), gaussian/results_copy/summary.json (gaussian/copy_loss.py), histogram/results/levels.json
(histogram/levels.py).
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / 'writeup' / 'final'
plt.rcParams.update({    # the two-pager style (figures/two_pager.py)
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.4,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
DEGRADATION, SATURATION, VANISHING, NOCOLLAPSE, OTHER, INK = ('#B5351B', '#C47F00', '#2F5FD0', '#00795C', '#6B7A8C',
                                                             '#243447')


def meff(risk, sizes, curve):
    """Invert a calibration curve (risk decreases in m); NaN outside the calibrated range."""
    risk = np.asarray(risk, float)
    inside = (risk <= curve.max()) & (risk >= curve.min())
    return np.where(inside, np.exp(np.interp(-np.log(np.maximum(risk, 1e-300)), -np.log(curve), np.log(sizes))), np.nan)


def recursion(f, strengths):
    V, out = 1.0, [1.0]
    for strength in strengths:
        a = 1 / (1 + strength)
        V = (1 - f * a) ** 2 * V + a * a
        out.append(1 / V)
    return np.array(out)


def trust():
    """Panel (a): (label, colour, mean, low, high, prediction) per arm, and the exact-copy theory."""
    N, f = 200, 0.2
    folder = ROOT / 'gaussian' / 'results_growing'
    risks, calibration = np.load(folder / 'trajectories.npz'), np.load(ROOT / 'gaussian' / 'results_eta' / 'gauss_eta.npz')
    strength = json.loads((folder / 'run.json').read_text())['strength']
    G = risks['method2__excess_nll'].shape[1] - 1
    growing = [(1 + k * f * f) / f - 1 for k in range(1, G + 1)]
    arms = []
    for key, label, color, strengths in [
            ('method2_growing', 'Growing anchor', NOCOLLAPSE, growing),
            ('method2', rf'Constant anchor ($\lambda={strength:g}$)', SATURATION, [strength] * G),
            ('mixed_unregularized', 'No anchor', DEGRADATION, [0.0] * G)]:
        e = risks[f'{key}__excess_nll']
        mean, error = e.mean(0), 1.96 * e.std(0, ddof=1) / np.sqrt(len(e))
        size = lambda r: meff(r, calibration['sizes'], calibration['curve']) / N
        arms.append((label, color, size(mean), size(mean + error), size(np.maximum(mean - error, 1e-12)),
                     recursion(f, strengths)))
    return arms, 1 + np.arange(G + 1) * f * f


def copy():
    data = json.loads((ROOT / 'gaussian' / 'results_copy' / 'summary.json').read_text())
    kappa = data['setting']['kappa']
    arms = [(label, color, *(np.array(data['arms'][key][field]) for field in
                             ('meff_over_N', 'meff_low', 'meff_high', 'recursion')))
            for key, label, color in [('fading', r'Fading as $1/n^2$', NOCOLLAPSE),
                                      ('best', 'Constant, best schedule', SATURATION),
                                      ('growing', 'Constant, growing anchor', DEGRADATION)]]
    f, G = data['setting']['f'], data['setting']['rounds']
    return arms, 1 + np.arange(G + 1) * f * f, data['setting']['ceiling'], kappa


FRESH_C = '0.8'


def absorption():
    """Panel (c): histogram lineages whose resolution grows at three rates (histogram/levels.py, nested bins)."""
    data = json.loads((ROOT / 'histogram' / 'results' / 'levels.json').read_text())
    entry = data['fractions'][FRESH_C]
    base = entry['arms']['0']['resolution'][0]
    theory = np.array(entry['theory'])
    arms = [(label, color, *(np.array(entry['arms'][key][field]) for field in ('meff_over_N', 'meff_low', 'meff_high')),
             prediction)
            for key, label, color, prediction in [
                ('1', 'Grows with the evidence', NOCOLLAPSE, None),
                ('0.5', 'Grows with its square root', SATURATION, None),
                ('0', f'Fixed for one batch ({base} bins)', DEGRADATION, np.array(entry['fixed_prediction']))]]
    return arms, theory, entry['fixed_ceiling']


def draw(ax, arms, theory, title, legend, ceiling=None, ceiling_color=SATURATION):
    G = len(theory) - 1
    n = np.arange(G + 1)
    ax.plot(n, theory, ':', color=INK, lw=1.1, zorder=6)
    if ceiling is not None:
        ax.axhline(ceiling, color=ceiling_color, lw=.7, ls=(0, (4, 2)), zorder=1)
    ends = []
    for label, color, mean, low, high, prediction in arms:
        ax.fill_between(n, low, high, color=color, alpha=.2, lw=0)
        if prediction is not None:
            ax.plot(n, prediction, ':', color=color, lw=1.1, zorder=5)
        ax.plot(n, mean, '-', color=color, lw=1.7, alpha=.9, zorder=4, label=label)
        ends.append([mean[-1], mean[-1]])
    ax.set_xlim(0, G)
    ax.set_ylim(0, theory[-1] * 1.3)       # headroom for the legend
    gap = ax.get_ylim()[1] * .065
    order = sorted(range(len(ends)), key=lambda i: ends[i][0])
    for a, b in zip(order, order[1:]):
        ends[b][0] = max(ends[b][0], ends[a][0] + gap)
    for y, value in ends:
        ax.annotate(f'{value:.0f}' if value >= 100 else f'{value:.1f}' if value >= 1 else f'{value:.2f}', (G, value), xytext=(G * 1.02, y), va='center',
                    fontsize=6.4, color=INK, annotation_clip=False)
    ax.set_xticks(range(0, G + 1, 100 if G <= 300 else 250))
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5 if theory[-1] < 20 else 10 if theory[-1] < 60 else 25 if theory[-1] < 120 else 50))
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
    ax.set_title(title)
    ax.legend(loc='upper left', frameon=False, handlelength=1.4, borderaxespad=.1, labelspacing=.25, title=legend,
              title_fontsize=6.4, alignment='left')


fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.5))
fig.subplots_adjust(left=.06, right=.965, bottom=.235, top=.91, wspace=.3)
arms_a, theory_a = trust()
arms_b, theory_b, ceiling_b, kappa = copy()
arms_c, theory_c, ceiling_c = absorption()
draw(axes[0], arms_a, theory_a, '(a) Trust: Gaussian', None)
draw(axes[1], arms_b, theory_b, '(b) Copy loss: Gaussian', 'Copy loss', ceiling_b)
draw(axes[2], arms_c, theory_c, '(c) Absorption loss: histogram', 'Resolution', ceiling_c, DEGRADATION)
axes[0].set_ylabel(r'$m_{\mathrm{eff}}/N$')
STYLE = '#526171'                                                   # line styles, explained once under the panels
fig.legend([plt.Line2D([], [], color=STYLE, lw=1.7), plt.Line2D([], [], color=STYLE, lw=1.1, ls=':'),
            plt.Line2D([], [], color=STYLE, lw=.8, ls=(0, (4, 2)))],
           ['Measured', 'Theory, nothing fitted', 'Ceiling from theory'], loc='lower center', bbox_to_anchor=(.5, 0),
           ncol=3, frameon=False, handlelength=2.4, columnspacing=2.4, fontsize=6.8)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_causes.{suffix}', **options)
for name, arms, theory in (('(a) trust', arms_a, theory_a), ('(b) copy loss', arms_b, theory_b),
                           ('(c) absorption', arms_c, theory_c)):
    G = len(theory) - 1
    print(name, f'theory at {G}: {theory[-1]:.2f}')
    for label, _, mean, low, high, prediction in arms:
        peak = int(np.nanargmax(mean))
        print(f'   {label:48s} n={G}: {mean[-1]:.2f} [{low[-1]:.2f}, {high[-1]:.2f}]'
              + (f'  prediction {prediction[-1]:.2f}' if prediction is not None else '')
              + f'  peak {mean[peak]:.2f} at n={peak}')
print(f'ceilings: copy loss kappa = {kappa:g}: {ceiling_b:.2f} N; histogram, one-batch resolution: {ceiling_c:.2f} N')
