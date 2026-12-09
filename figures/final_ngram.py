"""N-gram lineages on TinyStories, for writeup/final.

  python3 figures/final_ngram.py

Writes writeup/final/fig_ngram.pdf (and .png), three panels (N = 10,000 stories, f = 0.5, 20 generations, the trust
schedule a_n = f / (1 + n f^2), previous model kept exactly), for interpolated Witten-Bell n-gram models of order
3, 5 and 10:
  (a) the count tables are averaged and one model is smoothed from the result;
  (b) every batch gets its own model and the predictions are averaged (what the KL anchor does to a network);
  (c) generation 20 against the order, for both updates, with and without the synthetic stories (hollow: the
      synthetic stories are dropped, which needs labels and is a diagnostic only).
Each loss is converted on the real-data learning curve of the same order. Lines in (a), (b): mean of three seeds;
bands: lowest to highest seed. Dotted: 1 + n f^2. The unigram is left out: its learning curve is flat past N, so
its losses cannot be read as sizes (ngram/README.md).
Data, nothing is refitted: ngram/results/summary.json (python -m ngram.lineage summary).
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
MUTED = '#526171'
ORDERS = ((3, '#7FA0E8'), (5, '#2F5FD0'), (10, '#16307A'))   # one hue, light to dark with the order
PANELS = (('counts', '(a) Counts averaged'), ('predictions', '(b) Predictions averaged'))

data = json.loads((ROOT / 'ngram' / 'results' / 'summary.json').read_text())
theory = np.array(data['theory'])
G = len(theory) - 1
n = np.arange(G + 1)
lines = data['lineages']
top = 1.12 * max(theory[-1], max(lines[f'{order}/{update}']['mean_size'][-1] for order, _ in ORDERS for update, _ in PANELS))
fig = plt.figure(figsize=(6.8, 2.55))
grid = fig.add_gridspec(1, 3, width_ratios=(1, 1, .8), left=.065, right=.99, bottom=.27, top=.9, wspace=.4)
axes = [fig.add_subplot(grid[0])]
axes.append(fig.add_subplot(grid[1], sharey=axes[0]))
axes.append(fig.add_subplot(grid[2]))


def spread(values, gap):
    """Label heights: the values, pushed apart where two would overlap."""
    place = np.array(values, dtype=float)
    rank = np.argsort(place)
    for a, b in zip(rank[:-1], rank[1:]):
        place[b] = max(place[b], place[a] + gap)
    return place


for ax, (update, title) in zip(axes, PANELS):
    ax.plot(n, theory, ':', color=INK, lw=1.1, zorder=6)
    ends = []
    for order, color in ORDERS[::-1]:
        size = np.array(lines[f'{order}/{update}']['size'])
        ax.fill_between(n, size.min(0), size.max(0), color=color, alpha=.2, lw=0)
        ax.plot(n, size.mean(0), '-', color=color, lw=1.7, label=f'order {order}')
        ends.append(size.mean(0)[-1])
    ends.append(theory[-1])
    for value, y in zip(ends, spread(ends, .065 * top)):   # end-of-line values, in ink
        ax.annotate(f'{value:.1f}', (G, value), xytext=(G * 1.025, y), va='center', fontsize=6.4, color=INK,
                    annotation_clip=False)
    ax.set(title=title, xlim=(0, G), ylim=(0, top))
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    ax.set_xlabel('Generation $n$', labelpad=1)
    ax.set_xticks(range(0, G + 1, 5))
axes[0].set_ylabel(r'$m_{\mathrm{eff}}(n)\,/\,N$')
axes[0].legend(loc='upper left', frameon=False, handlelength=1.4, borderaxespad=.1, labelspacing=.25)
plt.setp(axes[1].get_yticklabels(), visible=False)

ax = axes[2]                                       # (c) the last generation against the order
x = np.arange(len(ORDERS))
colors = [color for _, color in ORDERS]
received = data['real_received'][-1]
ax.axhline(theory[-1], ls=':', color=INK, lw=1.1, zorder=1)
ax.axhline(received, color='#A9B1BB', lw=.8, zorder=1)
ax.annotate('real data received', (x[0] - .3, received), xytext=(0, 4.5), textcoords='offset points', fontsize=6.4,
            color=MUTED, va='bottom')
for update, marker, shift in (('counts', 'o', -.07), ('predictions', 's', .07)):   # side by side, not on top
    for suffix, filled in (('', True), ('_fresh', False)):
        y = [lines[f'{order}/{update}{suffix}']['mean_size'][-1] for order, _ in ORDERS]
        ax.plot(x + shift, y, '-' if filled else '--', color='#A9B1BB', lw=.9, zorder=2)
        ax.scatter(x + shift, y, marker=marker, s=22, zorder=3, linewidths=1.1, edgecolors=colors,
                   facecolors=colors if filled else 'white', label=update if filled else None)
ax.set(title=f'(c) Generation {G}', xlim=(-.35, len(ORDERS) - .65), ylim=(0, 1.2 * received))
ax.set_yticks(range(0, int(received), 2))
ax.set_ylabel(rf'$m_{{\mathrm{{eff}}}}({G})\,/\,N$', labelpad=2)
ax.set_xticks(x, [str(order) for order, _ in ORDERS])
ax.set_xlabel('N-gram order', labelpad=1)
ax.grid(True, axis='y')
ax.tick_params(width=.6, length=2.5, pad=2)
legend = ax.legend(loc='lower center', ncol=2, frameon=False, handletextpad=.1, columnspacing=1, borderaxespad=.2,
                   fontsize=6.4)
for handle in legend.legend_handles:               # the shape names the update; the colour is the order
    handle.set_facecolor(MUTED)
    handle.set_edgecolor(MUTED)
fig.legend([plt.Line2D([], [], color=MUTED, lw=1.7), plt.Line2D([], [], color=MUTED, lw=1.1, ls=':'),
            plt.Line2D([], [], color=MUTED, lw=0, marker='o', ms=4.2, mfc='white', mew=1.1)],
           ['Measured (three seeds)', r'Theory, nothing fitted: $1+nf^2$', 'Synthetic stories dropped (one seed)'],
           loc='lower center', bbox_to_anchor=(.5, 0), ncol=3, frameon=False, handlelength=2.4, columnspacing=2.2,
           fontsize=6.8)
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / 'fig_ngram.pdf')
fig.savefig(OUT / 'fig_ngram.png', dpi=300)
print('wrote', OUT / 'fig_ngram.pdf')
