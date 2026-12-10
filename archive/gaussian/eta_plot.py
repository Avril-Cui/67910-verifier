"""Plot eta_n = m_eff / M_n from results_eta/gauss_eta.npz (written by gaussian/eta_simulate.py)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results_eta'); z = np.load(f'{OUT}/gauss_eta.npz')
sizes, curve, M = z['sizes'], z['curve'], z['M']; R = len(M) - 1; f = 0.2; n = np.arange(R + 1)
meff = lambda excess: np.exp(np.interp(-np.log(excess), -np.log(curve), np.log(sizes)))  # curve decreases in m

def theory(strengths):  # mixed objective, exact copy: V = (1 - f a)^2 V + a^2, m_eff/N = 1/V
    V, out = 1., [1.]
    for w in strengths:
        a = 1 / (1 + w); V = (1 - f * a) ** 2 * V + a * a; out.append(1 / V)
    return np.array(out) * 200 / M

BLUE, ORANGE, AQUA, GRAY, INK, MUTED, GRID = '#2a78d6', '#eb6834', '#1baf7a', '#9a9890', '#1f1f1e', '#6b6a64', '#e6e5e0'
arms = [('Growing anchor  λₙ = (1+nf²)/f − 1', 'method2_growing', AQUA, theory([(1 + k * f * f) / f - 1 for k in range(1, R + 1)])),
        ('Constant anchor  λ = 10', 'method2', BLUE, theory([10.] * R)),
        ('No anchor  λ = 0', 'mixed_unregularized', ORANGE, theory([0.] * R)),
        ('Fresh-only (200 new real, no memory)', 'fresh_only', GRAY, 200 / M)]
plt.rcParams.update({'font.size': 10, 'axes.edgecolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.labelcolor': INK})
fig, ax = plt.subplots(figsize=(10, 5.2))
ax.grid(axis='y', color=GRID, lw=.8); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
ax.axhline(1, color=MUTED, lw=1)
for label, key, col, th in arms:
    e = z[key]; mean, se = e.mean(0), e.std(0, ddof=1) / np.sqrt(len(e))
    eta = meff(mean) / M
    lo, hi = meff(mean + 1.96 * se) / M, meff(np.maximum(mean - 1.96 * se, 1e-9)) / M
    ax.fill_between(n, lo, hi, color=col, alpha=.18, lw=0)
    ax.plot(n, eta, '-', color=col, lw=2, label=label)
    ax.plot(n, th, ':', color=col, lw=1.6)
    if key in ('method2_growing', 'method2'):
        ax.annotate(f'{eta[-1]:.2f}', (R, eta[-1]), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9, color=INK)
ax.set_xlabel('generation n'); ax.set_ylabel('η_n = m_eff / M_n')
ax.set_ylim(0, 1.08); ax.set_xlim(-3, R * 1.06)
ax.legend(frameon=False, fontsize=9, loc='upper right')
fig.suptitle('Gaussian density fitting (d = 5, N = 200, f = 0.2)\nsolid = measured (95% band, 200 trajectories), dotted = exact-copy theory',
             x=.01, ha='left', fontsize=11, color=INK)
fig.tight_layout(rect=(0, 0, 1, .92)); fig.savefig(f'{OUT}/gauss_eta.png', dpi=130, facecolor='white')
for label, key, col, th in arms:
    eta = meff(z[key].mean(0)) / M
    print(f'{key:20s}', ' '.join(f'n={g}: {eta[g]:.3f} (th {th[g]:.3f})' for g in (1, 6, 12, 50, 100, R)))
