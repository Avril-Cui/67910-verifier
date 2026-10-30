"""Figs. 2-3 of the commentary: TinyStories results. Fig. 2 uses the overnight/predict summaries
(generations 0-6) and the 12-generation long run; Fig. 3 draws the predictions for the growing anchor
and leaves the measured curve to be added when that run finishes."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

S = json.load(open('summ.json')); O, P = S['overnight'], S['predict']
f = .5
LONG = [1.0043, 1.2839, 1.3626, 1.3971, 1.4217, 1.4149, 1.4033, 1.4116, 1.3939, 1.3794, 1.3915, 1.3611, 1.3449]
LONG_SE_NLL = None
GROWING = None  # fill with the measured m_eff/N of the growing run (generations 0..12) when it finishes


def theory(lam, n):
    r = 1 - f / (1 + lam); fl = 1 / (f * (2 * (1 + lam) - f))
    return 1 / (r ** (2 * n) + (1 - r ** (2 * n)) * fl)


def lossy(lams, taus):
    V, out = 1., [1.]
    for lam, t in zip(lams, taus):
        a = 1 / (1 + lam); V = (1 - f * a) ** 2 * (V + t) + a * a; out.append(1 / V)
    return np.array(out)


copy = lambda m: np.diff(np.array(m)[0] / np.array(m))
G = 12
tau_fix = copy(P['distillctx2ep2']['meff'])            # generations 1-4 of the both-fixes copy-only control
tau_fix12 = np.r_[tau_fix, np.full(G - len(tau_fix), tau_fix[-1])]   # held at its last value (0.088)
tau = tau_fix[-1]
ceiling = 1 / (.5 * (-tau + np.sqrt(tau ** 2 + 4 * tau / f ** 2)))  # Prop. 4.3 with sigma^2 = 1
grow = [(1 + n * f * f) / f - 1 for n in range(1, G + 1)]
print('ceiling', ceiling, 'constant pred', lossy([5] * G, tau_fix12).round(3), 'growing pred', lossy(grow, tau_fix12).round(3))

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
                     'font.size': 8, 'axes.titlesize': 8.5, 'legend.fontsize': 6.8, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': .6, 'axes.edgecolor': '#A9B1BB', 'text.color': '#243447',
                     'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
                     'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42})
PURPLE, LILAC, RED, TEAL, GOLD, GREY = '#4B3A8F', '#A898D8', '#D66545', '#168A80', '#C08A1E', '#8A939D'

# ---------------- Fig. 2 ----------------
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
fig.subplots_adjust(left=.07, bottom=.40, top=.9, wspace=.38, right=.985)
a = ax[0]
for d, name, c, ls in [(O['Mixed unregularized'], 'Unregularized', RED, '-'),
                       (O['Fresh-only reset'], 'Fresh-only reset', TEAL, '--'),
                       (O['kl5'], r'$\lambda{=}5$, original', LILAC, '-')]:
    a.plot(range(len(d['meff'])), d['meff'], color=c, ls=ls, marker='o', ms=2.2, lw=1.3, label=name)
a.plot(range(G + 1), LONG, color=PURPLE, marker='o', ms=2.2, lw=1.5, label=r'$\lambda{=}5$, both fixes')
a.plot(range(G + 1), lossy([5] * G, tau_fix12), color=PURPLE, ls='-.', lw=1, label='Eq. (3), measured copy loss')
a.plot(range(G + 1), [theory(5, n) for n in range(G + 1)], color=GREY, ls=':', lw=1.1, label='Prop. 1, exact anchor')
a.axhline(ceiling, color='k', ls='--', lw=.8, label=f'Prop. 3 ceiling ({ceiling:.1f}N)')
a.axhline(1, color=GREY, lw=.6)
a.set(xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$', title='(a) Effective sample size',
      xticks=range(0, G + 1, 2), ylim=(.55, 2.3), xlim=(0, G))
a.legend(loc='upper center', bbox_to_anchor=(.5, -.25), ncol=2, frameon=False, columnspacing=.8, handlelength=1.8, fontsize=6.2, labelspacing=.25)
b = ax[1]
for d, name, c, m in [(O['distill'], 'original', '#555555', 'o'), (O['distillctx2'], r'$+2N$ contexts', '#8C564B', 's'),
                      (P['distillep2'], r'$2\times$ epochs', '#2E8B57', '^'), (P['distillctx2ep2'], 'both fixes', '#999999', 'D')]:
    t = copy(d['meff']); b.plot(range(1, len(t) + 1), t, color=c, marker=m, ms=3, lw=1.2, label=name)
b.axhline(0, color=GREY, lw=.6)
b.set(xlabel='Generation $n$', ylabel=r'copy loss $\tau_n^2$', title='(b) Copy-only controls', xticks=range(1, 7))
b.legend(loc='lower right', ncol=1, frameon=False, fontsize=6, labelspacing=.2)
c = ax[2]
pairs = [('kl5', 5, O['distill'], 'o'), ('kl5ctx2', 5, O['distillctx2'], 's'), ('kl5ep2', 5, P['distillep2'], '^'),
         ('kl5ctx2ep2', 5, P['distillctx2ep2'], 'D'), ('kl2', 2, O['distill'], 'o'), ('kl2ep2', 2, P['distillep2'], '^'),
         ('kl2ctx2ep2', 2, P['distillctx2ep2'], 'D')]
for k, lam, ctl, m in pairs:
    d = O.get(k) or P.get(k); meas = np.array(d['meff']); t = copy(ctl['meff'])[:len(meas) - 1]
    pred = lossy([lam] * len(t), t); meas = meas[:len(pred)]
    col = PURPLE if lam == 5 else GOLD
    c.scatter(pred[1:], meas[1:], marker=m, s=14, color=col, alpha=.85, lw=.6)
    c.scatter([theory(lam, n) for n in range(1, len(meas))], meas[1:], marker='x', s=10, color='#BBBBBB', lw=.7)
c.plot([.8, 2.4], [.8, 2.4], color='k', lw=.7, ls='--')
c.set(xlim=(.8, 2.4), ylim=(.8, 1.6), xlabel=r'predicted $m_{\mathrm{eff}}/N$', ylabel=r'measured $m_{\mathrm{eff}}/N$',
      title='(c) Predicted vs. measured')
c.legend(handles=[Line2D([], [], marker='o', ls='', color=PURPLE, ms=4, label=r'$\lambda{=}5$, Eq. (3)'),
                  Line2D([], [], marker='o', ls='', color=GOLD, ms=4, label=r'$\lambda{=}2$, Eq. (3)'),
                  Line2D([], [], marker='x', ls='', color='#BBBBBB', ms=4, label='Prop. 1 (exact)')],
         loc='lower right', bbox_to_anchor=(1.02, .0), ncol=1, frameon=True, framealpha=.9, edgecolor='none', fontsize=6, labelspacing=.2)
for x in ax:
    x.grid(True, axis='y'); x.tick_params(width=.6, length=2.5, pad=2)
fig.savefig('fig_lm.pdf'); fig.savefig('fig_lm.png', dpi=250)

# ---------------- Fig. 3: growing anchor (measured curve pending) ----------------
fig, a = plt.subplots(figsize=(3.3, 1.7))
fig.subplots_adjust(left=.14, right=.97, bottom=.22, top=.97)
n = np.arange(G + 1)
a.plot(n, 1 + n * f * f, color=GOLD, ls=':', lw=1.1, label='Prop. 2 (exact anchor)')
a.plot(n, lossy(grow, tau_fix12), color=GOLD, ls='-.', lw=1.2, label='Eq. (3), copy loss')
a.plot(n, LONG, color=PURPLE, marker='o', ms=2, lw=1.2, label=r'constant $\lambda{=}5$')
if GROWING is not None:
    a.plot(range(len(GROWING)), GROWING, color=GOLD, marker='o', ms=2.5, lw=1.6, label=r'growing $\lambda_n$ (measured)')
else:
    a.text(8.2, 1.1, 'growing $\\lambda_n$, measured:\nrun in progress', color=GOLD, fontsize=7, ha='center', style='italic')
a.axhline(ceiling, color='k', ls='--', lw=.8, label='Prop. 3 ceiling')
a.set(xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$', xticks=range(0, G + 1, 2), xlim=(0, G), ylim=(.9, 2.6))
a.legend(loc='upper right', frameon=False, fontsize=6.3, handlelength=1.8, labelspacing=.25)
a.grid(True, axis='y'); a.tick_params(width=.6, length=2.5, pad=2)
fig.savefig('fig_growing.pdf'); fig.savefig('fig_growing.png', dpi=250)
