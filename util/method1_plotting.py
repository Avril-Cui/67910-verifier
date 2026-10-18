"""Method 1 figures: one per regime (Variants A and B overlaid) and one sweep per variant."""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from linear.linreg_recursion import MODES
from util.plotting import style_axis

COLORS = {'unfiltered': '#2a78d6', 'method1': '#1baf7a', 'random': '#eb6834'}
LABELS = {'unfiltered': 'unfiltered', 'method1': 'Method 1', 'random': 'matched random discard'}
STYLES = {'A': '-', 'B': '--'}
GRAY = '#6b6b6b'


def _series(rows, mode, method, metric):
    sub = [r for r in rows if r['regime'] == mode and r['method'] == method and r['metric'] == metric]
    return (np.array([r['n'] for r in sub]), np.array([r['mean'] for r in sub]),
            np.array([r['se'] for r in sub]))


def _line(ax, n, mean, se, color, ls, lw=2, band=True):
    ax.plot(n, mean, ls=ls, color=color, lw=lw)
    if band:
        ax.fill_between(n, np.clip(mean - se, 1e-300, None), mean + se, color=color, alpha=.15, lw=0)


def _log_if_wide(ax, values):
    values = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in values])
    if values.size and values.max() / values.min() > 10:
        ax.set_yscale('log')


def plot_regime(path, mode, curves, info):
    """Error vs generation (main panel) plus rows kept, infeasible rounds, D and sigma^2."""
    fig = plt.figure(figsize=(17, 8.5))
    grid = fig.add_gridspec(2, 4)
    main = fig.add_subplot(grid[:, :2])
    kept, infeasible = fig.add_subplot(grid[0, 2]), fig.add_subplot(grid[0, 3])
    div, sigma2 = fig.add_subplot(grid[1, 2]), fig.add_subplot(grid[1, 3])
    plotted = {main: [], div: [], sigma2: []}
    for v, rows in curves.items():
        ls, T = STYLES[v], info[v]['T']
        n, mean, se = _series(rows, mode, 'method1', 'real_error')
        main.plot(n, mean, ls=ls, color=GRAY, lw=1.2)
        for method, color in COLORS.items():
            n, mean, se = _series(rows, mode, method, 'error')
            _line(main, n, mean, se, color, ls)
            plotted[main].append(mean)
            if v == 'B':
                n, mean, se = _series(rows, mode, method, 'sigma2')
                _line(sigma2, n, mean, se, color, ls)
                plotted[sigma2].append(mean)
        n, mean, se = _series(rows, mode, 'method1', 'kept')
        _line(kept, n, mean / T, se / T, COLORS['method1'], ls)
        n, mean, se = _series(rows, mode, 'method1', 'infeasible')
        _line(infeasible, n, mean, se, COLORS['method1'], ls)
        for metric, lw, alpha in (('D_full', 1, .45), ('D_selected', 2, 1)):
            n, mean, se = _series(rows, mode, 'method1', metric)
            div.plot(n, mean, ls=ls, color=COLORS['method1'], lw=lw, alpha=alpha)
            plotted[div].append(mean)
        div.axhline(info[v]['chosen'][mode]['delta'], ls=ls, color=GRAY, lw=1)

    _log_if_wide(main, plotted[main])
    if plotted[sigma2]:
        _log_if_wide(sigma2, plotted[sigma2])
    else:
        sigma2.text(.5, .5, 'Variant B only', transform=sigma2.transAxes, ha='center', color=GRAY)
    _log_if_wide(div, plotted[div])
    style_axis(main, ylabel=r'test error $\|\hat w_n - w^\star\|^2 / c$')
    main.set_title('Test error (± SE)', fontweight='bold')
    style_axis(kept, xlabel='')
    kept.set_title(r'rows kept $|S_n|/M$')
    style_axis(infeasible, xlabel='')
    infeasible.set_title('infeasible rounds')
    infeasible.set_ylim(-.02, 1.02)
    style_axis(div)
    div.set_title(r'$D$: full batch (thin), selected (thick), $\delta$ (gray)')
    style_axis(sigma2)
    sigma2.set_title(r'$\hat\sigma_n^2 / \sigma^2$ (Variant B: re-estimated noise)')

    qs = ', '.join(f"q={info[v]['chosen'][mode]['q']:g} ({v})" for v in curves)
    handles = [Line2D([], [], color=COLORS[m], lw=2) for m in COLORS]
    labels = [LABELS[m] + (f' [{qs}]' if m == 'method1' else '') for m in COLORS]
    handles += [Line2D([], [], color=GRAY, lw=1.2)] + [Line2D([], [], color='k', ls=STYLES[v]) for v in curves]
    labels += ['real-only (reference fit)'] + [f"Variant {v} (T={info[v]['T']})" for v in curves]
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    any_info = next(iter(info.values()))
    fig.suptitle(f"Method 1, {mode}: d={any_info['d']}, {any_info['seeds']} test trajectories; "
                 f"error in units of each variant's c = σ²d/(T−d−1); q chosen on validation seeds",
                 fontsize=12)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(path, rows, info):
    """Per regime: final error, gap closed, rows kept and infeasible rounds versus q."""
    fig, axes = plt.subplots(len(MODES), 4, figsize=(19, 3.8 * len(MODES)), squeeze=False)
    T = info['T']
    for j, mode in enumerate(MODES):
        sub = sorted((r for r in rows if r['regime'] == mode), key=lambda r: r['q'])
        q = np.array([r['q'] for r in sub])
        col = lambda key: np.array([r[key] for r in sub])
        ax = axes[j, 0]
        ax.errorbar(q, col('error'), yerr=col('error_se'), fmt='-o', color=COLORS['method1'],
                    capsize=3, label='Method 1 (test)')
        ax.plot(q, col('validation_error'), '--', color=COLORS['method1'], alpha=.5, label='Method 1 (validation)')
        ax.plot(q, col('random_error'), '-s', color=COLORS['random'], label=LABELS['random'])
        ax.axhline(sub[0]['unfiltered_error'], color=COLORS['unfiltered'], label='unfiltered')
        ax.axhline(sub[0]['real_error'], color=GRAY, ls=':', label='real-only')
        _log_if_wide(ax, [col('error'), col('random_error'), np.array([sub[0]['unfiltered_error']])])
        ax.set_title(f'{mode}: final error / c')
        axes[j, 1].errorbar(q, col('gap_closed'), yerr=col('gap_closed_se'), fmt='-o',
                            color=COLORS['method1'], capsize=3)
        axes[j, 1].axhline(0, color='k', lw=.8)
        axes[j, 1].axhline(1, color=GRAY, ls=':')
        axes[j, 1].set_title(f'{mode}: gap closed G (1 = real-only)')
        axes[j, 2].plot(q, col('kept') / T, '-o', color=COLORS['method1'])
        axes[j, 2].set_title(f'{mode}: rows kept |S|/M')
        axes[j, 3].plot(q, col('infeasible'), '-o', color=COLORS['method1'])
        axes[j, 3].set_ylim(-.02, 1.02)
        axes[j, 3].set_title(f'{mode}: infeasible rounds')
        for ax in axes[j]:
            style_axis(ax, xlabel='q (lower = stricter)')
            ax.set_xscale('log')
            ax.invert_xaxis()
            ax.axvline(info['chosen'][mode]['q'], color='#b33', ls=':', lw=1)
        axes[j, 0].legend(fontsize=8)
    fig.suptitle(f"Method 1 strictness sweep, Variant {info['variant']}: T={T}, d={info['d']}, "
                 f"{info['gens']} generations, {info['seeds']} test trajectories; "
                 f"red dotted line = q chosen on validation", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
