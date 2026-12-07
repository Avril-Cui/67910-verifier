"""The exact-copy lineage at four model sizes, for writeup/final.

  python3 figures/final_lm_sizes.py

Writes writeup/final/fig_lm_sizes.pdf (and .png), two panels over 15 generations (TinyStories, N = 10,000 stories,
f = 0.5, growing anchor with a warm start and matched dropout masks), for GPTs of 0.66M, 4.34M, 8.55M (the main
model) and 24.6M parameters:
  (a) the learner's m_eff, against the exact-copy theory 1 + n f^2;
  (b) its copy-only control (the anchor alone, no fresh data; an exact copy stays at 1).
Each model's loss is converted on the learning curve of its own size, and each line is divided by its value at
generation 0 (a generation 0 is not exactly at N on its curve: 0.95, 1.01, 1.00 and 0.97 N).
Main model: mean of three seeds, band from the lowest to the highest seed; its control and the other sizes: seed 3100
(the 0.66M learner: two seeds through generation 8). The 0.66M control is the run with null steps skipped
(language_model/tinystory_v2/README.md, "The small model's control is not flat").
The 24.6M learning curve starts at N, and that model's generation 0 and its control lie just above the loss at N.
Those losses are converted by extending the curve's first segment (N to 2N, linear in log size) below N.
Data, nothing is refitted: reports/tinystory_{small15,small15exact,size4m1,warmmatch,warmmatch2,warmmatch3,big}_summary.json
and reports/tinystory_bigsweep_curve.json.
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
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.4,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
INK = '#243447'
f, G = 0.5, 15
# One hue, light to dark with the number of parameters; the main model keeps the blue it has in the other figures.
SIZES = (('0.66M', '#A9BEEF'), ('4.34M', '#6C8FE0'), ('8.55M', '#2F5FD0'), ('24.6M', '#16307A'))


def method(run, name):
    data = json.loads((ROOT / 'reports' / f'tinystory_{run}_summary.json').read_text())['methods']
    return next(e for k, e in data.items() if k.endswith(f'[{name}]'))


def sizes(entry, curve=None):
    """m_eff / N by generation. With `curve`, a loss above the curve's loss at N is converted by extending its first
    segment (linear in log size) below N."""
    out = np.array([np.nan if x is None else x for x in entry['measured_meff_over_N']], dtype=float)[:G + 1]
    if curve is not None:
        (m0, m1), (l0, l1) = curve['sizes'][:2], curve['test_nll'][:2]
        loss = np.array(entry['test_nll'])[:G + 1]
        missing = np.isnan(out)
        if (loss[missing] < l0).any():
            raise ValueError('A loss without a size is inside the learning curve.')
        out[missing] = np.exp(np.log(m0) + (loss[missing] - l0) * (np.log(m1) - np.log(m0)) / (l1 - l0)) / m0
    if len(out) != G + 1 or np.isnan(out).any():
        raise ValueError('A lineage has fewer than 15 generations.')
    return out


big_curve = json.loads((ROOT / 'reports' / 'tinystory_bigsweep_curve.json').read_text())
main = np.array([sizes(method(r, 'wm_grow')) for r in ('warmmatch', 'warmmatch2', 'warmmatch3')])
learners = {'0.66M': sizes(method('small15', 'wm_grow')), '4.34M': sizes(method('size4m1', 'wm_grow')),
            '8.55M': main.mean(0), '24.6M': sizes(method('big', 'wm_grow'), big_curve)}
controls = {'0.66M': sizes(method('small15exact', 'wmcp')), '4.34M': sizes(method('size4m1', 'wmcp')),
            '8.55M': sizes(method('warmmatch', 'wmcp')), '24.6M': sizes(method('big', 'wmcp'), big_curve)}
start = {k: v[0] for k, v in learners.items()}
learners = {k: v / v[0] for k, v in learners.items()}
controls = {k: v / v[0] for k, v in controls.items()}
band = main / main.mean(0)[0]

n = np.arange(G + 1)
fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
fig.subplots_adjust(left=.075, right=.945, bottom=.25, top=.9, wspace=.32)


def end(ax, y, text, lift=0.0):
    ax.annotate(text, (G, y), xytext=(G * 1.02, y + lift), va='center', fontsize=6.4, color=INK, annotation_clip=False)


ax = axes[0]                                                        # (a) the learners
ax.plot(n, 1 + n * f * f, ':', color=INK, lw=1.1, zorder=6)
ax.fill_between(n, band.min(0), band.max(0), color=SIZES[2][1], alpha=.2, lw=0)
for name, color in SIZES[::-1]:
    ax.plot(n, learners[name], '-', color=color, lw=1.7, alpha=.95,
            label=f'{name} parameters' + (' (main model)' if name == '8.55M' else ''))
lifts = {'24.6M': .13, '8.55M': 0, '4.34M': -.13, '0.66M': 0}
for name, _ in SIZES:
    end(ax, learners[name][-1], f'{learners[name][-1]:.2f}', lifts[name])
end(ax, 1 + G * f * f, f'{1 + G * f * f:.2f}')
ax.set(title='(a) Growing anchor, exact copy', xlim=(0, G), ylim=(.8, 5.4),
       ylabel=r'$m_{\mathrm{eff}}(n)\,/\,m_{\mathrm{eff}}(0)$')
ax.set_yticks(range(1, 6))
ax.legend(loc='upper left', frameon=False, handlelength=1.4, borderaxespad=.1, labelspacing=.25)

ax = axes[1]                                                        # (b) the copy-only controls
ax.axhline(1, color=INK, lw=.6, ls=':', zorder=1)
for name, color in SIZES[::-1]:
    ax.plot(n, controls[name], '-', color=color, lw=1.7, alpha=.95)
lifts = {'24.6M': .0002, '8.55M': .0004, '4.34M': .0002, '0.66M': -.0006}
for name, _ in SIZES:
    end(ax, controls[name][-1], f'{controls[name][-1]:.3f}', lifts[name])
ax.set(title='(b) Copy-only controls', xlim=(0, G), ylim=(.99, 1.01))
ax.set_yticks([.99, .995, 1, 1.005, 1.01])
ax.set_yticklabels(['0.99', '', '1.00', '', '1.01'])
for ax in axes:
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
    ax.set_xticks(range(0, G + 1, 5))
STYLE = '#526171'                                                   # line styles, explained once under the panels
fig.legend([plt.Line2D([], [], color=STYLE, lw=1.7), plt.Line2D([], [], color=STYLE, lw=1.1, ls=':')],
           ['Measured', r'Exact copy: $1+nf^2$ in (a), $1$ in (b)'], loc='lower center', bbox_to_anchor=(.5, 0),
           ncol=2, frameon=False, handlelength=2.4, columnspacing=2.4, fontsize=6.8)
OUT.mkdir(parents=True, exist_ok=True)
for suffix, options in (('pdf', {}), ('png', dict(dpi=250, facecolor='white'))):
    fig.savefig(OUT / f'fig_lm_sizes.{suffix}', **options)

print('generation 0, m_eff/N:', {k: round(float(v), 3) for k, v in start.items()})
for g in (8, 10, 15):
    print(f'learner at generation {g}:', {k: round(float(v[g]), 2) for k, v in learners.items()})
print('gain per generation, 12-15:', {k: round(float((v[15] - v[12]) / 3), 3) for k, v in learners.items()})
print('main model, seeds at 15:', np.round(band[:, -1], 2), ' theory:', 1 + G * f * f)
print('control at generation 15:', {k: round(float(v[-1]), 4) for k, v in controls.items()},
      ' lowest and highest over 15 generations:', {k: (round(float(v.min()), 4), round(float(v.max()), 4)) for k, v in controls.items()})
