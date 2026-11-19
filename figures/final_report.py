"""Figures for writeup/final that share the two-pager's drawing style.

  python3 figures/final_report.py              # all four figures
  python3 figures/final_report.py --lm-only    # skip fig_tractable.pdf (needs the tractable trajectories)
  python3 figures/final_report.py --tractable-only

Writes writeup/final/fig_tractable.pdf, fig_lm.pdf, fig_lm_baselines.pdf and fig_growing_measured.pdf.

fig_tractable.pdf is the two-pager figure with the final paper's result names (Props. 5.1-5.3, Eq. (5)), drawn over
300 generations with the growing anchor, for logistic regression and the Gaussian (the final paper leaves KDE out).
It reads results_growing/ in logistic_regression/ and gaussian/, written by each family's growing_simulate.py.
The three TinyStories figures are drawn here from the 12-generation from-scratch runs:
  reports/tinystory_scratch12_summary.json   baselines, the four copy-only controls and six anchored learners
  figures/data/long_summary.json             lambda=5 with both copying fixes
  figures/data/growing_summary.json          growing anchor with both copying fixes
All of these use seeds 3100 and 3101 (copy-only controls: seed 3100).
"""
import json
import re
import sys
from pathlib import Path

LM_ONLY, TRACTABLE_ONLY = '--lm-only' in sys.argv, '--tractable-only' in sys.argv
sys.argv = [a for a in sys.argv if not a.startswith('--')]      # two_pager reads argv[1] as the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_pager as tp  # noqa: E402
from two_pager import (DARK, FRESH, GOLD, GREY, GROW_LAMS, GROWN, LILAC, LONG, NAMES, UNREG, G, Line2D, f, lossy,  # noqa: E402
                       meff, np, plt, save, theory, tidy)

tp.OUT = tp.HERE.parent / 'writeup' / 'final'
NAMES.update(p1='Prop. 5.1', p2='Prop. 5.2', p3='Prop. 5.3', eq='Eq. (5)')
# The final paper shows logistic regression and the Gaussian (300 generations, four learners each); KDE is not in it.
tp.CASES[:] = [(folder,) + case[1:] for folder, case in zip(
    ('logistic_regression/results_growing/balanced', 'gaussian/results_growing'), tp.CASES)]
tp.HORIZON = 300
tp.RISK_LABEL = r'Risk $\mathcal{R}_n$ (nats)'      # the paper's name for the true-to-model KL

RAW = json.loads((tp.HERE.parent / 'reports' / 'tinystory_scratch12_summary.json').read_text())['methods']
S12 = {(re.search(r'\[(\w+)\]$', k).group(1) if k.endswith(']') else k): v for k, v in RAW.items()}
S12['kl5ctx2ep2'] = LONG
M = lambda key: np.array(S12[key]['measured_meff_over_N'])            # m_eff/N by generation
copy_loss = lambda key: np.diff(1 / M(key)) * M(key)[0]               # tau_n^2 of a copy-only control, units of R_0

CONTROL = dict(kl5='distill', kl2='distill', kl5ctx2='distillctx2', kl5ep2='distillep2', kl2ep2='distillep2',
               kl5ctx2ep2='distillctx2ep2', kl2ctx2ep2='distillctx2ep2')
TAU = copy_loss('distillctx2ep2')                # both-fixes control, every generation
EARLY = TAU[1:4].mean()                          # its level over generations 2-4, before the control drifts
TAU_HELD = np.r_[TAU[:4], [EARLY] * (G - 4)]     # measured through generation 4, then held at EARLY
CEILING = 1 / (.5 * (-EARLY + np.sqrt(EARLY ** 2 + 4 * EARLY / f ** 2)))   # Prop. 5.3 for tau^2 = EARLY
INK = '#243447'


def band(ax, lams, color):
    """Eq. (5) between its two inputs: the control's copy loss at every generation, and that loss held at EARLY."""
    n = np.arange(G + 1)
    lo, hi = lossy(lams, TAU), lossy(lams, TAU_HELD)
    ax.fill_between(n, lo, hi, color=color, alpha=.14, lw=0)
    for y in (lo, hi):
        ax.plot(n, y, color=color, ls='-.', lw=.8)


def lm_main():
    fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.5), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    fig.subplots_adjust(left=.065, right=.985, bottom=.365, top=.912, wspace=.33)
    # No text inside the panels: each panel's key sits below it, with every name in its line's colour (as in fig_lm_warm).
    below = dict(loc='upper center', bbox_to_anchor=(.5, -.27), frameon=False, fontsize=6.6, labelcolor='linecolor',
                 handlelength=2.1, columnspacing=1.2, labelspacing=.3, handletextpad=.5, borderaxespad=0)
    a = ax[0]
    n = np.arange(G + 1)
    a.axhline(CEILING, color=INK, ls='--', lw=.8)
    # Eq. (5) driven by the both-fixes control's copy loss at every generation (no fitted parameters): the copy loss
    # persists, so both anchored learners are predicted to peak early and then fall.
    for lams, color in (([5] * G, DARK), (GROW_LAMS, GOLD)):
        a.plot(n, lossy(lams, TAU), color=color, ls='-.', lw=.9)
    learners = []
    for key, name, c, ls, mk in [(None, 'Growing, both fixes', GOLD, '-', 'v'),
                                  ('kl5ctx2ep2', 'Constant, both fixes', DARK, '-', 'D'),
                                  ('kl5', 'Constant, no fixes', LILAC, '-', '^'),
                                  ('Fresh-only reset', 'Fresh-only', FRESH, '--', 's'),
                                  ('Mixed unregularized', 'Unregularized', UNREG, '-', 'o')]:
        y = np.array(GROWN['measured_meff_over_N']) if key is None else M(key)
        learners += a.plot(n, y, color=c, ls=ls, marker=mk, ms=2.6, lw=1.9 if c in (DARK, GOLD) else 1.5,
                           markeredgecolor='white', markeredgewidth=.4, label=name)
    a.axhline(1, color=GREY, lw=.5, zorder=0)
    # Filled column by column: the anchored learners and Eq. (5) on the left, the baselines and the ceiling on the right.
    a.legend(handles=learners[:3] + [Line2D([], [], color=INK, lw=.9, ls='-.', label=f'{NAMES["eq"]} prediction')]
             + learners[3:] + [Line2D([], [], ls='', label=' '),
                               Line2D([], [], color=INK, lw=.8, ls='--', label=f'{NAMES["p3"]} ceiling')], ncol=2, **below)
    a.set(xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$', title='(a) Effective sample size',
          xlim=(0, G), ylim=(.5, 2), yticks=[.5, 1, 1.5, 2])
    tidy(a, range(0, G + 1, 2))

    b = ax[1]
    for key, name, c, m in [('distill', 'Original', '#555555', 'o'), ('distillctx2', '+2N contexts', '#8C564B', 's'),
                            ('distillep2', r'2$\times$ epochs', '#2E8B57', '^'),
                            ('distillctx2ep2', 'Both fixes', '#999999', 'D')]:
        b.plot(range(1, G + 1), copy_loss(key), color=c, marker=m, ms=2.8, lw=1.3, label=name)
    b.axhline(0, color='#7D8793', lw=.7)
    b.set(xlabel='Generation $n$', ylabel=r'Copy loss $\tau_n^2$', title='(b) Copy-only controls', ylim=(-.09, .31))
    b.legend(ncol=2, **below).get_texts()[3].set_color('#777777')      # the line's own grey is too light for text
    tidy(b, range(2, G + 1, 2))

    c = ax[2]
    for key, mk in [('kl5', 'o'), ('kl5ctx2', 's'), ('kl5ep2', '^'), ('kl5ctx2ep2', 'D'), ('kl2', 'o'), ('kl2ep2', '^'),
                    ('kl2ctx2ep2', 'D')]:
        lam = int(key[2])
        meas, pred = M(key), lossy([lam] * G, copy_loss(CONTROL[key]))
        col = DARK if lam == 5 else GOLD
        c.scatter([theory(lam, k) for k in range(1, G + 1)], meas[1:], marker='x', s=9, color='#BBBBBB', lw=.6)
        c.scatter(pred[1:7], meas[1:7], marker=mk, s=15, color=col, alpha=.85, lw=0)                      # n <= 6
        c.scatter(pred[7:], meas[7:], marker=mk, s=13, facecolors='none', edgecolors=col, lw=.7)         # n > 6
    c.plot([.6, 2.4], [.6, 2.4], color='k', lw=.7, ls='--')
    c.set(xlim=(.6, 2.4), ylim=(.6, 1.6), yticks=[.6, .8, 1., 1.2, 1.4, 1.6],
          xlabel=r'Predicted $m_{\mathrm{eff}}/N$', ylabel=r'Measured $m_{\mathrm{eff}}/N$',
          title='(c) Predicted vs. measured')
    c.legend(handles=[Line2D([], [], marker='o', ls='', color=DARK, ms=3.5, label=rf'$\lambda=5$, {NAMES["eq"]}'),
                      Line2D([], [], marker='o', ls='', color=GOLD, ms=3.5, label=rf'$\lambda=2$, {NAMES["eq"]}'),
                      Line2D([], [], marker='x', ls='', color='#BBBBBB', ms=3.5, label=f'{NAMES["p1"]} (exact)')],
             ncol=1, **{**below, 'handletextpad': .1}).get_texts()[2].set_color('#777777')
    tidy(c)
    save(fig, 'fig_lm.pdf')


def lm_baselines():
    series = [('Mixed unregularized', 'Unregularized', UNREG, '-', 'o'), ('Fresh-only reset', 'Fresh-only', FRESH, '--', 's'),
              ('kl5ctx2ep2', r'Constant KL ($\lambda=5$)', DARK, '-', 'D'), (None, 'Growing KL', GOLD, '-', '^')]
    fig, axes = plt.subplots(1, 2, figsize=(3.35, 2.05))
    fig.subplots_adjust(left=.14, right=.98, bottom=.36, top=.89, wspace=.42)
    gen0 = S12['Mixed unregularized']['test_nll'][0]
    x = np.arange(G + 1)
    for k, ax in enumerate(axes):
        for key, _, color, ls, mk in series:
            d = GROWN if key is None else S12[key]
            ce, se = np.array(d['test_nll']), np.array(d['standard_error'])
            y, lo, hi = (ce, ce - se, ce + se) if k == 0 else (meff(ce), meff(ce + se), meff(ce - se))
            ax.fill_between(x, lo, hi, color=color, alpha=.16, lw=0)
            ax.plot(x, y, color=color, ls=ls, marker=mk, ms=2.2, lw=1.3, markeredgecolor='white', markeredgewidth=.4)
        ax.axhline(gen0 if k == 0 else 1., color=GREY, ls=':', lw=.9, zorder=0)
        ax.set_xlim(0, G + .2)
        ax.set_xlabel('Generation $n$', labelpad=1)
        tidy(ax, range(0, G + 1, 4))
    axes[0].set(title='(a) Test loss', ylabel='Test cross-entropy', yticks=[2.1, 2.2, 2.3, 2.4])
    axes[1].set(title='(b) Effective samples', ylabel=r'$m_{\mathrm{eff}}/N$', ylim=(.55, 1.6))
    fig.legend(handles=[Line2D([], [], color=c, ls=l, marker=m, ms=3, lw=1.4, label=s) for _, s, c, l, m in series],
               loc='lower center', bbox_to_anchor=(.55, 0), ncol=2, frameon=False, fontsize=6.6, columnspacing=1.0,
               handlelength=2.2, labelspacing=.3)
    save(fig, 'fig_lm_baselines.pdf')


def growing_measured():
    fig, ax = plt.subplots(figsize=(3.35, 2.2))
    fig.subplots_adjust(left=.14, right=.97, bottom=.36, top=.9)
    n = np.arange(G + 1)
    for d, color, lams, name in [(LONG, DARK, [5] * G, r'Constant ($\lambda=5$)'), (GROWN, GOLD, GROW_LAMS, 'Growing')]:
        ce, se = np.array(d['test_nll']), np.array(d['standard_error'])
        band(ax, lams, color)
        ax.fill_between(n, meff(ce + se), meff(ce - se), color=color, alpha=.3, lw=0)
        ax.plot(n, meff(ce), color=color, lw=1.8, marker='o', ms=2.4, markeredgecolor='white', markeredgewidth=.4)
    ax.axhline(CEILING, color=INK, ls='--', lw=.8)
    ax.axhline(1, color=GREY, ls=':', lw=.9)
    ax.set(xlim=(0, G), ylim=(.9, 1.9), xlabel='Generation $n$', ylabel=r'$m_{\mathrm{eff}}/N$',
           title='Effective sample size, 12 generations')
    tidy(ax, range(0, G + 1, 2))
    ax.legend(handles=[Line2D([], [], color=DARK, lw=1.8, marker='o', ms=2.4, label=r'Constant ($\lambda=5$), measured'),
                       Line2D([], [], color=GOLD, lw=1.8, marker='o', ms=2.4, label='Growing, measured'),
                       Line2D([], [], color=GREY, lw=.8, ls='-.', label=f'{NAMES["eq"]} range'),
                       Line2D([], [], color=INK, lw=.8, ls='--', label=f'{NAMES["p3"]} ceiling ({CEILING:.2f}$N$)')],
              loc='upper center', bbox_to_anchor=(.45, -.23), ncol=2, frameon=False, fontsize=6.4, columnspacing=.9,
              handlelength=2.2, labelspacing=.3)
    save(fig, 'fig_growing_measured.pdf')


if __name__ == '__main__':
    if not LM_ONLY:
        tp.tractable()
    if not TRACTABLE_ONLY:
        lm_main()
        lm_baselines()
        growing_measured()
    print(tp.OUT)
    print(f'early copy loss {EARLY:.3f}, ceiling {CEILING:.2f}N')
