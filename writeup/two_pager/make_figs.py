"""All figures of the two-pager, in the styling of the draft_v3 paper (serif, light grid, v3 palette).

  python3 make_figs.py [REPO_ROOT]     (default ../..: the repository holding the tractable results)

Writes, in this folder:
  fig_tractable.pdf           main Fig. 1  - true-to-model KL, three tractable families
  fig_lm.pdf                  main Fig. 2  - TinyStories: effective sample size, copy loss, prediction vs. measurement
  fig_lm_baselines.pdf        appendix     - TinyStories generations 0-6: baselines and both anchors
  fig_growing_measured.pdf    appendix     - 12 generations, both anchors against Eq. (3) and the Prop. 3 ceiling
  fig_tractable_variance.pdf  appendix     - modelled spread relative to the truth, three tractable families
Data: trajectories.npz under REPO_ROOT for the tractable models; summ.json, long_summary.json and
growing_summary.json in this folder for TinyStories. Nothing is refitted.
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parents[1]

# ---------------------------------------------------------------- style (draft_v3)
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'legend.fontsize': 6.8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .65, 'axes.edgecolor': '#A9B1BB',
    'text.color': '#243447', 'axes.labelcolor': '#243447', 'xtick.color': '#526171', 'ytick.color': '#526171',
    'grid.color': '#DAE1E8', 'grid.linewidth': .6, 'pdf.fonttype': 42, 'ps.fonttype': 42,
})
FRESH, UNREG, KL, GROW = '#168A80', '#D66545', '#6654A3', '#C08A1E'      # tractable palette (v3 Fig. 2)
DARK, LILAC, GOLD, BLUE, GREY = '#4B3A8F', '#A898D8', '#C08A1E', '#407BA7', '#8A939D'   # TinyStories palette
SUB = '#657587'


def tidy(ax, xticks=None):
    ax.grid(True, axis='y')
    ax.tick_params(width=.6, length=2.5, pad=2)
    if xticks is not None:
        ax.set_xticks(xticks)


def mean_se(v):
    return v.mean(0), v.std(0, ddof=1) / np.sqrt(len(v))


# ---------------------------------------------------------------- tractable models
def logistic_normalizer():
    sys.path.insert(0, str(ROOT))
    from logistic_regression.metrics import conditional_moments
    from logistic_regression.model import prevalence_intercept
    theta = np.r_[1.5, np.zeros(4), prevalence_intercept(.5, 1.5)]
    return float(conditional_moments(theta)[1])


CASES = [('logistic_regression/results/balanced', 'excess_ce', 'conditional_variance', '(a) Logistic regression',
          '50% positive', 'Conditional label variance'),
         ('gaussian/results', 'excess_nll', 'variance_ratio', '(b) Gaussian density', '5D, full covariance',
          'Covariance trace'),
         ('kde/results', 'grid_kl', 'variance_ratio', '(c) KDE density', '1D bimodal', 'Density variance')]
METHODS = [('fresh_only', 'Fresh-only (200 real)', FRESH, '--'), ('mixed_unregularized', 'Unregularized', UNREG, '-'),
           ('method2', r'Constant KL anchor', KL, '-'), ('method2_growing', r'Growing KL anchor (Prop. 2)', GROW, '-')]


def tractable(row):
    """row = 'kl' (main figure) or 'variance' (appendix figure)."""
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.25))
    fig.subplots_adjust(left=.075, right=.985, bottom=.3, top=.8, wspace=.3)
    norm = logistic_normalizer()
    for ax, (rel, risk, var, title, sub, vtitle) in zip(axes, CASES):
        lam = json.loads((ROOT / rel / 'run.json').read_text())['strength']
        with np.load(ROOT / rel / 'trajectories.npz') as z:
            for key, _, color, ls in METHODS:
                name = f'{key}__{risk if row == "kl" else var}'
                if name not in z:
                    continue
                v = z[name] / (norm if row == 'variance' and 'logistic' in rel else 1.)
                m, se = mean_se(v)
                g = np.arange(len(m))
                ax.plot(g, m, color=color, ls=ls, lw=1.5, solid_capstyle='round')
                ax.fill_between(g, m - se, m + se, color=color, alpha=.14, lw=0)
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, .975, title, ha='center', va='top', fontsize=9, fontweight='semibold')
        fig.text((pos.x0 + pos.x1) / 2, .9, f'{sub}; $\\lambda={lam:g}$', ha='center', va='top', fontsize=7.5,
                 color=SUB)
        ax.set_xlim(0, 100)
        ax.set_xlabel('Generation $n$', labelpad=2)
        tidy(ax, [0, 25, 50, 75, 100])
        if row == 'kl':
            ax.set_ylim(bottom=0)
        else:
            ax.axhline(1, color='#7D8793', ls=':', lw=1.1, zorder=0)
            ax.set_title(vtitle, fontsize=7.5, color=SUB, pad=3)
    if row == 'variance':
        fig.subplots_adjust(top=.74)
        axes[0].set(ylim=(.87, 1.015), yticks=[.90, .95, 1.])
        axes[1].set(ylim=(.96, 1.02), yticks=[.96, .98, 1., 1.02])
        axes[2].set(ylim=(.99, 1.23), yticks=[1., 1.1, 1.2])
    axes[0].set_ylabel('True-to-model KL (nats)' if row == 'kl' else 'Variance / true value')
    handles = [Line2D([], [], color=c, ls=l, lw=1.5, label=s) for _, s, c, l in METHODS]
    if row == 'variance':
        handles.append(Line2D([], [], color='#7D8793', ls=':', lw=1.1, label='True value'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.53, 0), ncol=len(handles), frameon=False,
               columnspacing=1.2, handlelength=2.0)
    name = 'fig_tractable.pdf' if row == 'kl' else 'fig_tractable_variance.pdf'
    fig.savefig(HERE / name)
    fig.savefig(HERE / name.replace('.pdf', '.png'), dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------- TinyStories
S = json.loads((HERE / 'summ.json').read_text())
O, P = S['overnight'], S['predict']
LONG = list(json.loads((HERE / 'long_summary.json').read_text())['methods'].values())[0]
GROWN = list(json.loads((HERE / 'growing_summary.json').read_text())['methods'].values())[0]
SIZES = np.array([2500, 3750, 5000, 7500, 10000, 15000, 20000, 30000, 40000.])
SWEEP = np.array([3.0012, 2.7300, 2.5472, 2.3426, 2.2107, 2.0546, 1.9524, 1.8327, 1.7549])
f, G = .5, 12
meff = lambda ce: np.exp(np.interp(ce, SWEEP[::-1], np.log(SIZES[::-1]))) / 1e4
copy_loss = lambda m: np.diff(np.asarray(m)[0] / np.asarray(m))
TAU = list(copy_loss(P['distillctx2ep2']['meff']))          # both-fixes control, generations 1-4
TAU12 = TAU + [TAU[-1]] * (G - len(TAU))                     # held at its last value (0.088)
tau = round(TAU[-1], 3)                                       # 0.088, as quoted in the text
CEILING = 1 / (.5 * (-tau + np.sqrt(tau ** 2 + 4 * tau / f ** 2)))   # Prop. 3, risk in units of R_0


def theory(lam, n):          # Prop. 1, exact anchor
    r = 1 - f / (1 + lam)
    return 1 / (r ** (2 * n) + (1 - r ** (2 * n)) / (f * (2 * (1 + lam) - f)))


def lossy(lams, taus):       # Eq. (3) in units of R_0
    V, out = 1., [1.]
    for lam, t in zip(lams, taus):
        a = 1 / (1 + lam)
        V = (1 - f * a) ** 2 * (V + t) + a * a
        out.append(1 / V)
    return np.array(out)


GROW_LAMS = [(1 + k * f * f) / f - 1 for k in range(1, G + 1)]


def lm_main():
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 1.95), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    fig.subplots_adjust(left=.065, right=.985, bottom=.21, top=.89, wspace=.33)
    a = ax[0]
    n = np.arange(G + 1)
    a.plot(n, [theory(5, k) for k in n], color=GREY, ls=':', lw=1.2)
    a.axhline(CEILING, color='#243447', ls='--', lw=.8)
    a.plot(n, lossy([5] * G, TAU12), color=DARK, ls='-.', lw=1.1)
    rows = [(O['Mixed unregularized']['meff'], UNREG, '-', 'o', 'Unreg.'),
            (O['Fresh-only reset']['meff'], FRESH, '--', 's', 'Reset'),
            (O['kl5']['meff'], LILAC, '-', '^', 'Original'),
            (meff(np.array(LONG['test_nll'])), DARK, '-', 'D', 'Both fixes')]
    for y, c, ls, mk, _ in rows:
        a.plot(range(len(y)), y, color=c, ls=ls, marker=mk, ms=2.6, lw=1.5 if c != DARK else 1.9,
               markeredgecolor='white', markeredgewidth=.4)
    # direct labels (ink colour), placed where they do not touch a line
    lab = dict(fontsize=6.6)   # each label in its line's colour
    a.text(5.9, 2.2, 'Prop. 1 (exact)', ha='right', va='center', color=GREY, **lab)
    a.text(G - .1, CEILING + .03, 'Prop. 3 ceiling', ha='right', va='bottom', color='#243447', **lab)
    a.text(G - .1, 1.57, 'Eq. (3)', ha='right', va='bottom', color=DARK, **lab)
    a.text(G - .1, 1.27, 'Both fixes', ha='right', va='top', color=DARK, **lab)
    a.text(6.25, 1.05, 'Reset', ha='left', va='center', color=FRESH, **lab)
    a.text(6.25, .89, 'Original', ha='left', va='center', color=LILAC, **lab)
    a.text(6.25, .665, 'Unreg.', ha='left', va='center', color=UNREG, **lab)
    a.axhline(1, color=GREY, lw=.5, zorder=0)
    a.set(xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$', title='(a) Effective sample size',
          xlim=(0, G), ylim=(.55, 2.35))
    tidy(a, range(0, G + 1, 2))

    b = ax[1]
    for d, name, c, m in [(O['distill'], 'Original', '#555555', 'o'), (O['distillctx2'], '+2N contexts', '#8C564B', 's'),
                          (P['distillep2'], r'2$\times$ epochs', '#2E8B57', '^'),
                          (P['distillctx2ep2'], 'Both fixes', '#999999', 'D')]:
        t = copy_loss(d['meff'])
        b.plot(range(1, len(t) + 1), t, color=c, marker=m, ms=3.2, lw=1.4, label=name)
    b.axhline(0, color='#7D8793', lw=.7)
    b.set(xlabel='Generation $n$', ylabel=r'Copy loss $\tau_n^2$', title='(b) Copy-only controls')
    b.legend(loc='lower right', frameon=False, fontsize=6.3, labelspacing=.25, handlelength=1.8)
    tidy(b, range(1, 7))

    c = ax[2]
    pairs = [('kl5', 5, O['distill'], 'o'), ('kl5ctx2', 5, O['distillctx2'], 's'), ('kl5ep2', 5, P['distillep2'], '^'),
             ('kl5ctx2ep2', 5, P['distillctx2ep2'], 'D'), ('kl2', 2, O['distill'], 'o'),
             ('kl2ep2', 2, P['distillep2'], '^'), ('kl2ctx2ep2', 2, P['distillctx2ep2'], 'D')]
    for key, lam, ctl, mk in pairs:
        d = O.get(key) or P.get(key)
        meas = np.array(d['meff'])
        t = copy_loss(ctl['meff'])[:len(meas) - 1]
        pred = lossy([lam] * len(t), t)
        meas = meas[:len(pred)]
        col = DARK if lam == 5 else GOLD
        c.scatter(pred[1:], meas[1:], marker=mk, s=15, color=col, alpha=.85, lw=0)
        c.scatter([theory(lam, k) for k in range(1, len(meas))], meas[1:], marker='x', s=11, color='#BBBBBB', lw=.7)
    c.plot([.8, 2.4], [.8, 2.4], color='k', lw=.7, ls='--')
    c.set(xlim=(.8, 2.4), ylim=(.5, 1.6), yticks=[.6, .8, 1., 1.2, 1.4, 1.6], xlabel=r'Predicted $m_{\mathrm{eff}}/N$', ylabel=r'Measured $m_{\mathrm{eff}}/N$',
          title='(c) Predicted vs. measured')
    c.legend(handles=[Line2D([], [], marker='o', ls='', color=DARK, ms=3.5, label=r'$\lambda=5$, Eq. (3)'),
                      Line2D([], [], marker='o', ls='', color=GOLD, ms=3.5, label=r'$\lambda=2$, Eq. (3)'),
                      Line2D([], [], marker='x', ls='', color='#BBBBBB', ms=3.5, label='Prop. 1 (exact)')],
             loc='lower right', frameon=False, fontsize=6.3, labelspacing=.25, handletextpad=.2)
    tidy(c)
    fig.savefig(HERE / 'fig_lm.pdf')
    fig.savefig(HERE / 'fig_lm.png', dpi=250)
    plt.close(fig)


def lm_baselines():
    series = [(O['Mixed unregularized'], 'Unregularized', UNREG, '-', 'o'),
              (O['Fresh-only reset'], 'Fresh-only', FRESH, '--', 's'),
              (dict(test_nll=LONG['test_nll'][:7], se=LONG['standard_error'][:7]), r'Constant KL ($\lambda=5$)', DARK,
               '-', 'D'),
              (dict(test_nll=GROWN['test_nll'][:7], se=GROWN['standard_error'][:7]), 'Growing KL', GOLD, '-', '^')]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.05))
    fig.subplots_adjust(left=.14, right=.98, bottom=.36, top=.89, wspace=.42)
    gen0 = O['Mixed unregularized']['test_nll'][0]
    for k, ax in enumerate(axes):
        for d, _, color, ls, mk in series:
            ce, se = np.array(d['test_nll']), np.array(d['se'])
            x = np.arange(len(ce))
            y, lo, hi = (ce, ce - se, ce + se) if k == 0 else (meff(ce), meff(ce + se), meff(ce - se))
            ax.fill_between(x, lo, hi, color=color, alpha=.16, lw=0)
            ax.plot(x, y, color=color, ls=ls, marker=mk, ms=2.4, lw=1.4, markeredgecolor='white',
                    markeredgewidth=.4)
        ax.axhline(gen0 if k == 0 else 1., color=GREY, ls=':', lw=.9, zorder=0)
        ax.set_xlim(0, 6.15)
        ax.set_xlabel('Generation $n$', labelpad=1)
        tidy(ax, range(0, 7, 2))
    axes[0].set(title='(a) Test loss', ylabel='Test cross-entropy', yticks=[2.1, 2.2, 2.3, 2.4])
    axes[1].set(title='(b) Effective samples', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(.55, 1.6))
    fig.legend(handles=[Line2D([], [], color=c, ls=l, marker=m, ms=3, lw=1.4, label=s) for _, s, c, l, m in series],
               loc='lower center', bbox_to_anchor=(.55, 0), ncol=2, frameon=False, fontsize=6.6, columnspacing=1.0,
               handlelength=2.2, labelspacing=.3)
    fig.savefig(HERE / 'fig_lm_baselines.pdf')
    fig.savefig(HERE / 'fig_lm_baselines.png', dpi=250)
    plt.close(fig)


def growing_measured():
    fig, ax = plt.subplots(figsize=(3.35, 2.2))
    fig.subplots_adjust(left=.14, right=.97, bottom=.36, top=.9)
    n = np.arange(G + 1)
    for d, color, lams, name in [(LONG, DARK, [5] * G, r'Constant ($\lambda=5$)'), (GROWN, GOLD, GROW_LAMS, 'Growing')]:
        ce, se = np.array(d['test_nll']), np.array(d['standard_error'])
        ax.fill_between(n, meff(ce + se), meff(ce - se), color=color, alpha=.18, lw=0)
        ax.plot(n, meff(ce), color=color, lw=1.8, marker='o', ms=2.4, markeredgecolor='white', markeredgewidth=.4,
                label=f'{name}, measured')
        ax.plot(n, lossy(lams, TAU12), color=color, lw=1.1, ls='-.', label=f'{name}, Eq. (3)')
    ax.axhline(CEILING, color='#243447', ls='--', lw=.8, label=f'Prop. 3 ceiling ({CEILING:.2f}$N$)')
    ax.axhline(1, color=GREY, ls=':', lw=.9)
    ax.set(xlim=(0, G), ylim=(.95, 1.9), xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$',
           title='Effective sample size, 12 generations')
    tidy(ax, range(0, G + 1, 2))
    ax.legend(loc='upper center', bbox_to_anchor=(.45, -.23), ncol=2, frameon=False, fontsize=6.4, columnspacing=.9,
              handlelength=2.2, labelspacing=.3)
    fig.savefig(HERE / 'fig_growing_measured.pdf')
    fig.savefig(HERE / 'fig_growing_measured.png', dpi=250)
    plt.close(fig)


if __name__ == '__main__':
    tractable('kl')
    tractable('variance')
    lm_main()
    lm_baselines()
    growing_measured()
    print('ceiling', round(CEILING, 3), 'tau', [round(t, 3) for t in TAU])
