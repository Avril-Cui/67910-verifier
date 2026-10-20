"""Method 2 figures in the Method 1 layout, drawn from saved summary CSVs."""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from linear.linreg_recursion import MODES
from util.plotting import style_axis

BLUE, GREEN, ORANGE, GRAY = '#2a78d6', '#1baf7a', '#eb6834', '#6b6b6b'
STYLES = {'A': '-', 'B': '--'}


def load_curves(out, variants):
    """Read original raw-unit tables; deduplicate shared controls across lambda files."""
    curves, info = {}, {}
    for variant in variants:
        paths = sorted(out.glob(f'variant_{variant}_lambda_*.csv'))
        if not paths:
            paths = ([out / 'method2_A.csv'] if variant == 'A' else
                     sorted(out.glob('variant_B_kl_lambda_*.csv')))
        if not paths:
            raise FileNotFoundError(f'No saved Variant {variant} CSVs in {out}')
        unique, settings = {}, None
        for path in paths:
            with path.open() as f:
                for source in csv.DictReader(f):
                    row = {k: (v if k in ('variant', 'regime', 'method', 'metric', 'variance_protocol') or v == '' else float(v))
                           for k, v in source.items()}
                    if row['variant'] != variant:
                        raise ValueError(f'Unexpected variant in {path}')
                    row.setdefault('variance_protocol', 'mixture_residual')
                    current = tuple(row[k] for k in ('d', 'N0', 'M', 'sigma', 'seeds', 'seed',
                                                     'reference_size', 'kl_variance', 'variance_protocol'))
                    if settings is not None and settings != current:
                        raise ValueError(f'Incompatible experiment settings in {path}')
                    settings = current
                    key = (row['regime'], row['method'], row['kl_lambda'], row['metric'], row['n'])
                    if key in unique and unique[key] != row:
                        raise ValueError(f'Conflicting shared control rows in {path}: {key}')
                    unique[key] = row
        curves[variant] = sorted(unique.values(), key=lambda r: (r['regime'], r['method'],
                                              r['kl_lambda'], r['metric'], r['n']))
        first = curves[variant][0]
        info[variant] = dict(variance_protocol=first['variance_protocol'], T=int(first['N0']), d=int(first['d']), seeds=int(first['seeds']),
                             gens=int(max(r['n'] for r in curves[variant])),
                             lambdas=sorted({r['kl_lambda'] for r in curves[variant]
                                             if r['method'] == 'regularized'}))
    return curves, info


def _series(rows, mode, strength, metric, max_generation=None):
    method = 'unregularized' if strength == 0 else 'regularized'
    return sorted((r for r in rows if r['regime'] == mode and r['method'] == method
                   and r['kl_lambda'] == strength and r['metric'] == metric
                   and (max_generation is None or r['n'] <= max_generation)), key=lambda r: r['n'])


def _colors(info):
    strengths = sorted({s for i in info.values() for s in i['lambdas']})
    palette = [GREEN, ORANGE, '#8557b0', '#c33c54', '#00a3ad', '#9a7522']
    return {0.: BLUE, **{s: palette[j % len(palette)] for j, s in enumerate(strengths)}}


def _line(ax, rows, color, ls, stat='mean', band='se'):
    n = np.array([r['n'] for r in rows])
    scale = np.array([r['plot_scale'] for r in rows])
    y = np.array([r[stat] for r in rows]) / scale
    ax.plot(n, y, color=color, ls=ls, lw=2)
    if band == 'se':
        se = np.array([r['se'] for r in rows]) / scale
        lo, hi = y - se, y + se
    else:
        lo = np.array([r['q25'] for r in rows]) / scale
        hi = np.array([r['q75'] for r in rows]) / scale
    ax.fill_between(n, np.clip(lo, 1e-300, None), hi, color=color, alpha=.15, lw=0)
    return y


def _auto_log(ax, values):
    positive = np.concatenate([v[np.isfinite(v) & (v > 0)] for v in values])
    if positive.size and positive.max() / positive.min() > 10:
        ax.set_yscale('log')


def _reference(ax, rows, mode, ls):
    # Pooling fresh real labels is available only in replenishment.
    values = np.array([r['real_pool_error_theory'] if mode == 'replenish'
                       else r['initial_expected_error'] for r in rows])
    values /= np.array([r['plot_scale'] for r in rows])
    ax.plot([r['n'] for r in rows], values, color=GRAY, ls=ls, lw=1.3)
    return values


def _legend(fig, colors, variants=False):
    handles = [Line2D([], [], color=c, lw=2) for c in colors.values()]
    labels = ['unfiltered' if s == 0 else f'Method 2, λ={s:g}' for s in colors]
    handles.append(Line2D([], [], color=GRAY, ls=':', lw=1.3))
    labels.append('real-only expected error')
    if variants:
        handles.extend(Line2D([], [], color='k', ls=STYLES[v]) for v in variants)
        labels.extend(f'Variant {v}' for v in variants)
    fig.legend(handles, labels, loc='lower center', ncol=min(5, len(labels)), frameon=False, fontsize=9)


def plot_overview(path, curves, info, max_generation=None):
    """A/B rows, regime columns; method colors and ±SE match Method 1."""
    colors = _colors(info)
    fig, axes = plt.subplots(len(curves), 3, figsize=(16, 4.4 * len(curves)), squeeze=False)
    for i, (variant, rows) in enumerate(curves.items()):
        for j, mode in enumerate(MODES):
            ax, values = axes[i, j], []
            for strength in (0., *info[variant]['lambdas']):
                series = _series(rows, mode, strength, 'err', max_generation)
                values.append(_line(ax, series, colors[strength], '-'))
            base = _series(rows, mode, 0., 'err', max_generation)
            values.append(_reference(ax, base, mode, ':'))
            _auto_log(ax, values)
            ax.set_title(mode.capitalize(), fontsize=11)
            gens = int(base[-1]['n'])
            ax.text(.03, .03, f"{info[variant]['seeds']:,} trajectories; {gens} generations",
                    transform=ax.transAxes, fontsize=8, color=GRAY,
                    bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
            style_axis(ax, ylabel=f"Variant {variant} (T={info[variant]['T']})\nexcess prediction error / c"
                       if j == 0 else None)
    _legend(fig, colors)
    protocols = ', '.join(sorted({i['variance_protocol'] for i in info.values()}))
    fig.suptitle(f'Method 2: KL-regularized training | variance protocol: {protocols} | bands = ±1 SE\n'
                 'Error in units of each variant\'s c; real-only curves are theoretical expectations', fontsize=12)
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_regime(path, mode, curves, info, max_generation=None):
    """Large A/B error panel plus Variant B noise diagnostics, as in Method 1."""
    colors = _colors(info)
    fig = plt.figure(figsize=(17, 8.5))
    grid = fig.add_gridspec(2, 4)
    main = fig.add_subplot(grid[:, :2])
    noise = fig.add_subplot(grid[0, 2:])
    typical = fig.add_subplot(grid[1, 2:])
    values = []
    for variant, rows in curves.items():
        for strength in (0., *info[variant]['lambdas']):
            series = _series(rows, mode, strength, 'err', max_generation)
            values.append(_line(main, series, colors[strength], STYLES[variant]))
            if variant == 'B' and (strength == 0 or info[variant]['variance_protocol'] != 'within_batch'):
                variance = _series(rows, mode, strength, 'sigma2', max_generation)
                _line(noise, variance, colors[strength], '-')
                _line(typical, variance, colors[strength], '-', stat='median', band='iqr')
        base = _series(rows, mode, 0., 'err', max_generation)
        values.append(_reference(main, base, mode, STYLES[variant]))
    _auto_log(main, values)
    style_axis(main, ylabel='excess prediction error / c')
    main.set_title('Test error (mean ± SE)', fontweight='bold')
    for ax, title in ((noise, 'Variant B variance: mean ± SE'),
                      (typical, 'Variant B variance: median and IQR')):
        if 'B' in curves:
            ax.set_yscale('log')
            ax.axhline(1, color=GRAY, ls=':', lw=1)
        else:
            ax.text(.5, .5, 'Variant B not selected', transform=ax.transAxes, ha='center', color=GRAY)
        style_axis(ax, ylabel=r'$\hat\sigma_n^2 / \sigma^2$')
        shared = ('B' in info and info['B']['variance_protocol'] == 'within_batch')
        ax.set_title(title + ('\nShared across all λ' if shared else ''))
    horizons = ', '.join(f"{v}: {min(i['gens'], max_generation or i['gens'])} generations, "
                         f"{i['seeds']:,} trajectories" for v, i in info.items())
    fig.suptitle(f'Method 2, {mode}: {horizons}\n'
                 'Variance protocol: ' + ', '.join(sorted({i['variance_protocol'] for i in info.values()})) +
                 '; real-only curves show expected error', fontsize=12)
    _legend(fig, colors, variants=list(curves))
    fig.tight_layout(rect=(0, .09, 1, .94))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all(out, variants, max_generation=None):
    curves, info = load_curves(Path(out), variants)
    plot_overview(Path(out) / 'overview.png', curves, info, max_generation)
    for mode in MODES:
        plot_regime(Path(out) / f'method2_{mode}.png', mode, curves, info, max_generation)
