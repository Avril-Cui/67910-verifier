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
                n, mean, se = _series(rows, mode, method, 'rho')
                _line(sigma2, n, mean, se, color, ls)
                plotted[sigma2].append(mean)
        if v == 'B':
            eps = info[v]['chosen'][mode]['variance_tolerance']
            sigma2.axhspan(np.exp(-eps), np.exp(eps), color=GRAY, alpha=.12)
            sigma2.axhline(1, color=GRAY, ls=':', lw=1)
        n, mean, se = _series(rows, mode, 'method1', 'kept')
        _line(kept, n, mean / T, se / T, COLORS['method1'], ls)
        n, mean, se = _series(rows, mode, 'method1', 'infeasible')
        _line(infeasible, n, mean, se, COLORS['method1'], ls)
        if v == 'B' and info[v].get('mean_relaxation_cap', 1) > 1:
            for metric, color, label in (('base_infeasible', GRAY, 'original thresholds fail'),
                                         ('relaxed', COLORS['random'], 'accepted with relaxation')):
                n, mean, _ = _series(rows, mode, 'method1', metric)
                infeasible.plot(n, mean, ':', color=color, lw=1.4, label=label)
            infeasible.legend(fontsize=7, loc='upper right')
            n, mean, _ = _series(rows, mode, 'method1', 'mean_threshold_used')
            div.plot(n, mean, ':', color='#8557a0', lw=1.4, label='mean threshold used')
            div.legend(fontsize=7, loc='upper right')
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
    div.set_title(r'mean $D_\mu$: full (thin), selected (thick), base threshold (gray)')
    style_axis(sigma2)
    sigma2.set_title(r'$\hat\sigma_n^2 / s_{0,n}^2$ (B); shaded = allowed band')

    qs = ', '.join(f"q={info[v]['chosen'][mode]['q']:g} ({v})" for v in curves)
    handles = [Line2D([], [], color=COLORS[m], lw=2) for m in COLORS]
    labels = [LABELS[m] + (f' [{qs}]' if m == 'method1' else '') for m in COLORS]
    handles += [Line2D([], [], color=GRAY, lw=1.2)] + [Line2D([], [], color='k', ls=STYLES[v]) for v in curves]
    labels += ['real-only (reference fit)'] + [f"Variant {v} (T={info[v]['T']})" for v in curves]
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    any_info = next(iter(info.values()))
    warning = ('; B: no validation-eligible setting' if 'B' in info and
               not info['B']['chosen'][mode].get('validation_eligible', True) else '')
    fig.suptitle(f"Method 1, {mode}: d={any_info['d']}, {any_info['seeds']} test trajectories; "
                 f"error in units of each variant's c = σ²d/(T−d−1); q chosen on validation seeds",
                 fontsize=12)
    if warning:
        main.text(.02, .98, warning.lstrip('; '), transform=main.transAxes, va='top', color='#b33')
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(path, rows, info):
    """Per regime: final error, gap closed, rows kept and infeasible rounds versus q."""
    fig, axes = plt.subplots(len(MODES), 4, figsize=(19, 3.8 * len(MODES)), squeeze=False)
    T = info['T']
    for j, mode in enumerate(MODES):
        sub = sorted((r for r in rows if r['regime'] == mode), key=lambda r: r['q'])
        chosen_eps = info['chosen'][mode].get('variance_tolerance')
        if chosen_eps is not None:
            sub = [r for r in sub if np.isclose(r.get('variance_tolerance', np.inf), chosen_eps)]
        q = np.array([r['q'] for r in sub])
        col = lambda key: np.array([r[key] for r in sub])
        ax = axes[j, 0]
        ax.errorbar(q, col('error'), yerr=col('error_se'), fmt='-o', color=COLORS['method1'],
                    capsize=3, label='Method 1 (test)')
        ax.plot(q, col('validation_error'), '--', color=COLORS['method1'], alpha=.5, label='Method 1 (validation)')
        ax.plot(q, col('random_error'), '-s', color=COLORS['random'], label=LABELS['random'])
        if info['variant'] == 'B':
            bad = col('validation_eligible') == 0
            ax.scatter(q[bad], col('error')[bad], marker='x', color='#b33',
                       label='validation ineligible', zorder=5)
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
        eps_label = '' if chosen_eps is None else f' (eps={chosen_eps:.3g})'
        axes[j, 3].set_title(f'{mode}: infeasible rounds' + eps_label)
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


RATIO_SERIES = (('r_full', 'full candidate batch r', GRAY, 1.2),
                ('r_selected', r'selected batch $r_S$', COLORS['random'], 1.6),
                ('rho', r'training mixture $\rho_n=\hat\sigma_n^2/s_{0,n}^2$ (feeds back)', COLORS['method1'], 2.4))


def plot_variance_diagnostics(path, rows, info):
    """B's candidate, selected-batch and actual mixture variance; median and IQR."""
    fig, axes = plt.subplots(1, len(MODES), figsize=(17, 4.6), sharey=True)
    for j, mode in enumerate(MODES):
        ax = axes[j]
        for metric, label, color, lw in RATIO_SERIES:
            sub = [r for r in rows if r['regime'] == mode and r['method'] == 'method1' and r['metric'] == metric]
            n = np.array([r['n'] for r in sub])
            ax.fill_between(n, [r['q25'] for r in sub], [r['q75'] for r in sub], color=color, alpha=.15, lw=0)
            ax.plot(n, [r['median'] for r in sub], color=color, lw=lw, label=label)
        eps = info['chosen'][mode]['variance_tolerance']
        ax.axhspan(np.exp(-eps), np.exp(eps), color=GRAY, alpha=.12, label='allowed mixture band')
        if not info['chosen'][mode]['validation_eligible']:
            ax.text(.02, .98, 'No validation-eligible setting', transform=ax.transAxes, va='top', color='#b33')
        ax.axhline(1, color='k', ls=':', lw=.8)
        style_axis(ax, ylabel=r'variance ratio to $s_0^2$' if j == 0 else None)
        ax.set_title(f"{mode} (q={info['chosen'][mode]['q']:g}, cap={info['mean_relaxation_cap']:g})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False, fontsize=9)
    fig.suptitle(f"Variant B: noise variance relative to the real reference "
                 f"(median and IQR over {info['seeds']} trajectories)", fontsize=12)
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overview(path, curves, info):
    """Current A/B error comparisons with filtering failures and relaxations visible."""
    variants = list(curves)
    fig, axes = plt.subplots(len(variants), len(MODES), figsize=(16, 4.4 * len(variants)), squeeze=False)
    for i, variant in enumerate(variants):
        for j, mode in enumerate(MODES):
            ax, rows = axes[i, j], curves[variant]
            values = []
            for method, color in COLORS.items():
                n, mean, se = _series(rows, mode, method, 'error')
                _line(ax, n, mean, se, color, '-')
                values.append(mean)
            n, real, _ = _series(rows, mode, 'method1', 'real_error')
            ax.plot(n, real, color=GRAY, lw=1.3, ls=':')
            values.append(real)
            _log_if_wide(ax, values)
            choice = info[variant]['chosen'][mode]
            cap_label = 'mean only' if variant == 'A' else f"cap={choice['mean_relaxation_cap']:g}x"
            ax.set_title(f"{mode.capitalize()} | q={choice['q']:g}, {cap_label}", fontsize=11)
            failures = _series(rows, mode, 'method1', 'infeasible')[1].mean()
            relaxed = _series(rows, mode, 'method1', 'relaxed')[1].mean()
            note = f"failed rounds: {failures:.1%}"
            if variant == 'B':
                note += f"; relaxed: {relaxed:.1%}"
                if not choice['validation_eligible']:
                    note += '\nExploratory: validation fidelity requirement failed'
            ax.text(.03, .03, note, transform=ax.transAxes, fontsize=8,
                    color='#b33' if variant == 'B' and not choice['validation_eligible'] else GRAY,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
            ylabel = f"Variant {variant} (T={info[variant]['T']})\ntest error / c" if j == 0 else None
            style_axis(ax, ylabel=ylabel)
    handles = [Line2D([], [], color=color, lw=2) for color in COLORS.values()]
    handles.append(Line2D([], [], color=GRAY, lw=1.3, ls=':'))
    fig.legend(handles, [*LABELS.values(), 'real-only reference'], loc='lower center', ncol=4, frameon=False)
    first = info[variants[0]]
    fig.suptitle(f"Method 1: {first['gens']} generations, {first['seeds']} test trajectories; "
                 'thresholds chosen on independent validation seeds; bands = ±1 SE', fontsize=12)
    fig.tight_layout(rect=(0, .05, 1, .95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
