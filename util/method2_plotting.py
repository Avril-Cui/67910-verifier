"""Method 2 overlays on the original unregularized experiment figures."""
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from linear.linreg_recursion import (
    MODES, REPLACE, ACCUMULATE, REPLENISH, DEFAULT_REPLENISH_WEIGHTS,
    error_scale, theory_err_mixture, theory_err_real_only,
    theory_sigma2_typical_replace, replenish_v_inf,
)
from linear.labels import mode_label
from run_experiments import COLORS, MARKERS
from util.stats import summarize
from util.plotting import style_axis


def plot_overlay(path, baseline, regularized, strength, args):
    n = np.arange(1, args.gens + 1)
    c = error_scale(args.d, args.T, args.sigma)
    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    for col, mode in enumerate(MODES):
        for row, metric in enumerate(('sigma2', 'err')):
            ax = axes[row, col]
            scale = args.sigma**2 if row == 0 else c
            for result, color, name in ((baseline[mode], '#777777', 'unregularized'),
                                        (regularized[mode], COLORS[mode], f'KL λ={strength:g}')):
                st = summarize(getattr(result, metric))
                ax.fill_between(n, st['q25']/scale, st['q75']/scale, color=color, alpha=.13)
                ax.plot(n, st['mean']/scale, color=color, lw=1.8, label=f'{name}: mean')
                ax.plot(n, st['median']/scale, '--', color=color, lw=1.8,
                        marker=MARKERS[mode], ms=4, markevery=max(1, args.gens//8),
                        label=f'{name}: median')
            if row == 0:
                ax.axhline(1, color='k', ls=':', lw=1)
                if mode == 'replace':
                    ax.plot(n, theory_sigma2_typical_replace(n, args.d, args.T, args.sigma)/scale,
                            'k:', lw=1.3, label='unregularized typical theory')
            else:
                ax.plot(n, theory_err_mixture(n, args.d, args.T, args.sigma, mode)/c,
                        'k:', lw=1.3, label='unregularized fixed-noise theory')
            style_axis(ax, xlabel='' if row == 0 else 'generation $n$', log=True,
                       ylabel=(r'$\hat\sigma_n^2 / \sigma^2$' if row == 0 else 'test error / c') if col == 0 else None)
            ax.legend(fontsize=7, loc='best')
        axes[0, col].set_title(mode_label(mode, DEFAULT_REPLENISH_WEIGHTS),
                               color=COLORS[mode], fontweight='bold')
        # All-regime comparison emphasizes medians; detailed panels include means and IQR.
        for row, metric in enumerate(('sigma2', 'err')):
            scale = args.sigma**2 if row == 0 else c
            for result, ls, alpha in ((baseline[mode], ':', .7), (regularized[mode], '-', 1)):
                axes[row, 3].plot(n, np.median(getattr(result, metric), axis=1)/scale,
                                  color=COLORS[mode], ls=ls, alpha=alpha, lw=2)
    for row in range(2):
        style_axis(axes[row, 3], xlabel='' if row == 0 else 'generation $n$', log=True)
    axes[0, 3].axhline(1, color='k', ls=':', lw=1)
    axes[0, 3].set_title('All regimes: medians', fontweight='bold')
    handles = [Line2D([], [], color=COLORS[m], lw=2, label=m) for m in MODES]
    handles += [Line2D([], [], color='k', ls=':', label='unregularized'),
                Line2D([], [], color='k', ls='-', label=f'KL λ={strength:g}')]
    axes[0, 3].legend(handles=handles, fontsize=8)
    fig.suptitle(f'Variant B + Method 2: d={args.d}, T={args.T}, σ={args.sigma:g}, '
                 f'{args.seeds} trajectories, λ={strength:g}, |R|={args.reference_size}\n'
                 f'First three columns: solid mean, dashed median, shaded IQR. '
                 f'c={c:.3f}; each panel has its own y-range.')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



def plot_variant_a(path, baseline, regularized, args):
    """Original two-panel Variant A layout with dashed lambda=.01 means."""
    n = np.arange(1, args.gens + 1)
    c = error_scale(args.d, args.T, args.sigma)
    weights = DEFAULT_REPLENISH_WEIGHTS
    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(13, 5.2))
    for mode in MODES:
        theory = theory_err_mixture(n, args.d, args.T, args.sigma, mode, weights)
        base = summarize(baseline[mode].err)
        kl = summarize(regularized[mode].err)
        for ax in ((ax_all,) if mode == REPLACE else (ax_all, ax_zoom)):
            ax.plot(n, theory/c, '-', lw=2, color=COLORS[mode], alpha=.45)
            ax.errorbar(n, base['mean']/c, yerr=base['se']/c, fmt=MARKERS[mode],
                        ms=6, capsize=3, color=COLORS[mode], label=mode_label(mode, weights))
            ax.plot(n, kl['mean']/c, '--', lw=2, color=COLORS[mode])
    real_only = theory_err_real_only(n, args.d, args.T, args.sigma)/c
    for ax in (ax_all, ax_zoom):
        ax.plot(n, real_only, '--', lw=1.5, color='#6b6b6b', label='real-only pooling: $1/n$')
        ax.axhline(1., ls=':', lw=1, color='#6b6b6b')
    v_inf = replenish_v_inf(weights)
    for level, color, label in ((math.pi**2/6, COLORS[ACCUMULATE], r'accumulate limit $\pi^2/6$'),
                                (v_inf, COLORS[REPLENISH], rf'replenish limit $v_\infty$ = {v_inf:.3f}')):
        ax_zoom.axhline(level, ls=(0, (1, 3)), lw=1.5, color=color)
        ax_zoom.annotate(label, (args.gens, level), xytext=(0,4), textcoords='offset points',
                         ha='right', va='bottom', fontsize=8)
    for level, label in ((1., 'real-data fit'), (real_only[-1], 'real-only pooling $1/n$')):
        ax_zoom.annotate(label, (args.gens, level), xytext=(0,4), textcoords='offset points',
                         ha='right', va='bottom', fontsize=8, color='#6b6b6b')
    style_axis(ax_all, ylabel=r'test error $\|\hat w_n-w^\star\|^2 / c$', log=True)
    ax_all.set_title('All regimes (log scale)')
    style_axis(ax_zoom, ylabel='test error / c')
    ax_zoom.set_ylim(0, 1.85)
    ax_zoom.set_title('Bounded regimes (linear scale)')
    handles, labels = ax_all.get_legend_handles_labels()
    handles.append(Line2D([], [], color='k', ls='--', lw=2))
    labels.append('KL regularization: λ=0.01 (matching colors)')
    ax_all.legend(handles, labels, fontsize=8, loc='upper left',
                  title='Unregularized: markers ± SE, solid theory', title_fontsize=8)
    fig.suptitle(f'Variant A + Method 2 (fixed σ): d={args.d}, T={args.T}, σ={args.sigma:g}, '
                 f'{args.seeds} seeds; c={c:.3f}\nDashed colored curves: KL λ=0.01; |R|=100')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
