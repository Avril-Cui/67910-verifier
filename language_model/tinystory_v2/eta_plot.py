"""Warm-start eta_n = m_eff / M_n for the growing, constant, no-anchor and fresh-only arms
(the language-model version of gaussian/results_eta/gauss_eta.png, drawn by gaussian/eta_plot.py).

python -m language_model.tinystory_v2.eta_plot --out RUN_DIR [RUN_DIR ...] --sweep SWEEP_DIR \
    [--arms GROWING CONSTANT NO_ANCHOR]
Several --out run directories are merged (each arm is read from the first run that has it; they must share
N, f and generation 0 settings); the figure is written to the first one. --arms names the growing, constant-lambda
and lambda=0 variants (default w_grow w_const w_none; the Fig. 3 warm run uses wf_grow wf_const5 wf_unreg).
"""
import argparse, json, os
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from .common import growing_meff, theory_meff, variant

parser = argparse.ArgumentParser()
parser.add_argument('--out', nargs='+', required=True)
parser.add_argument('--sweep', required=True, help='finished sweep at the same N (its curve.json converts NLL to m_eff)')
parser.add_argument('--arms', nargs=3, default=['w_grow', 'w_const', 'w_none'], metavar=('GROWING', 'CONSTANT', 'NONE'))
args = parser.parse_args()
configs = {o: json.load(open(f'{o}/config.json')) for o in args.out}
c = configs[args.out[0]]
for o, other in configs.items():
    if any(other[k] != c[k] for k in ('fresh_fraction', 'generations', 'stories')):
        raise ValueError(f'{o} has different N, f or generations from {args.out[0]}')
f, G, N, SEEDS = c['fresh_fraction'], c['generations'], c['stories'], c['seeds']
home = {}  # task -> (run dir, config) of the first run that has it
for o, other in configs.items():
    for v in other['variants']: home.setdefault(v['name'], (o, other))
    for b in other.get('baselines', []): home.setdefault(b, (o, other))
curve = json.load(open(f'{args.sweep}/curve.json'))
lx, y = np.log(curve['sizes']), np.array(curve['test_nll'])
LOW, HIGH = float(y.min()), float(y.max())


def meff(nll):
    """Real-data sample size with this test NLL, read off the sweep (test NLL decreases in m).

    Outside the sweep's range the curve cannot be extrapolated: return NaN (and say so) rather than clamping
    to the smallest or largest sweep size, which would silently cap eta."""
    if not LOW <= nll <= HIGH:
        print(f'Note: test NLL {nll:.4f} is outside the sweep range [{LOW:.4f}, {HIGH:.4f}]; m_eff undefined.')
        return np.nan
    return float(np.exp(np.interp(-nll, -y, lx)))
n = np.arange(G + 1); M = N * (1 + f * n)


def eta(task):
    """Per-seed eta curves, generation 0 from the shared initial model; returns (mean, min, max, seeds)."""
    if task not in home: return None
    out, cfg = home[task]
    runs = []
    for s in cfg['seeds']:
        v = []
        for g in n:
            p = f'{out}/{task}_s{s}/g{g:02d}/metrics.json' if g else f'{out}/initial_s{s}/g00/metrics.json'
            if not os.path.exists(p): break
            v.append(meff(json.load(open(p))['test_nll']) / M[g])
        if len(v) > 1: runs.append(v)
    if not runs: return None
    k = min(map(len, runs)); a = np.array([r[:k] for r in runs])
    return a.mean(0), a.min(0), a.max(0), len(runs)


GROW, CONST, NONE = args.arms
lam = variant(home[CONST][1], CONST)['lambda'] if CONST in home else 10
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#9a9890', '#1f1f1e', '#6b6a64', '#e6e5e0'
arms = [('Growing anchor  λₙ = (1+nf²)/f − 1', GROW, AQUA, [growing_meff(f, g) for g in n]),
        (f'Constant anchor  λ = {lam:g}', CONST, BLUE, [theory_meff(f, lam, g) for g in n]),
        ('No anchor  λ = 0', NONE, ORANGE, [theory_meff(f, 0, g) for g in n]),
        (f'Fresh-only ({N:,} new real, no memory)', 'fresh_reset', GRAY, [1.] * (G + 1))]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.axhline(1, color=MUTED, lw=1)
seeds = set()
for label, task, col, theory in arms:
    th = np.array(theory) * N / M
    ax.plot(n, th, ':', color=col, lw=1.6)
    r = eta(task)
    if r is None:
        ax.plot([], [], '-', color=col, lw=2, label=f'{label}  ({"pending" if task in home else "not run"})'); continue
    mean, lo, hi, k = r; x = n[:len(mean)]; seeds.add(k)
    ax.fill_between(x, lo, hi, color=col, alpha=.18, lw=0)
    ax.plot(x, mean, '-', color=col, lw=2, marker='o', ms=6, mec='white', mew=1.5, label=label)
    if task in (GROW, CONST):
        ax.annotate(f'{mean[-1]:.2f}', (x[-1], mean[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
    print(f'{task:12s} seeds={k} ' + ' '.join(f'n={g}: {mean[g]:.3f} (th {th[g]:.3f})' for g in x))
ax.set_xlabel('generation n'); ax.set_ylabel(r'$\eta_n = m_{\rm eff} / M_n$'); ax.set_xticks(n)
ax.set_ylim(0, 1.08); ax.set_xlim(-.2, G + .5)
ax.legend(frameon=False, fontsize=9, loc='upper right')
band = 'seed range' if max(seeds, default=1) > 1 else f'seed {SEEDS[0]} only'
FILE = f'{args.out[0]}/eta_warm.png'
fig.suptitle(f'TinyStories, warm start (N = {N:,}, f = {f})\nsolid = measured ({band}), dotted = exact-copy theory',
             x=.01, ha='left', fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, .92))
fig.savefig(FILE, dpi=130, facecolor='white'); print(FILE)
