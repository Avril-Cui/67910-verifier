"""Method 3 figures using the baseline verifier comparison style."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from util.plotting import style_axis, shared_legend, VERIFIER_COLORS, VERIFIER_MARKERS
from linear.labels import mode_label
from linear.linreg_recursion import DEFAULT_REPLENISH_WEIGHTS


def plot_method3(path, rows, best, variant, scale, sigma2=1.):
    metrics = ('error',) if variant == 'A' else ('sigma2', 'error')
    fig, axes = plt.subplots(len(metrics), 3, figsize=(17, 5 if variant=='A' else 9),
                             sharey=variant=='A', squeeze=False)
    methods = ('random', 'oracle', 'single', 'voting', 'identical')
    labels = ('random discard', 'oracle verifier', 'single verifier (validation best)',
              'approval voting', 'identical verifiers')
    for col, mode in enumerate(('replace', 'accumulate', 'replenish')):
        for method in methods:
            name = best[mode] if method=='single' else method
            color, marker = VERIFIER_COLORS[method], VERIFIER_MARKERS[method]
            for row, metric in enumerate(metrics):
                subset = [r for r in rows if r['regime']==mode and r['method']==name and r['metric']==metric]
                n = np.array([int(r['n']) for r in subset])
                divisor = scale if metric=='error' else sigma2
                mean = np.array([float(r['mean']) for r in subset])/divisor
                ax = axes[row, col]
                if variant == 'A':
                    se = np.array([float(r['se']) for r in subset])/divisor
                    ax.fill_between(n, mean-se, mean+se, color=color, alpha=.2, lw=0)
                    ax.plot(n, mean, '-', color=color, marker=marker, lw=2, ms=6)
                else:
                    median = np.array([float(r['median']) for r in subset])/divisor
                    se = np.array([float(r['se']) for r in subset])/divisor
                    ax.fill_between(n, np.clip(mean-se, 1e-300, None), mean+se,
                                    color=color, alpha=.15, lw=0)
                    ax.plot(n, median, '-', color=color, lw=2)
                    ax.plot(n, mean, '--', color=color, lw=1, alpha=.8)
        for row, metric in enumerate(metrics):
            ylabel = (r'test error $\|\hat w_n-w^\star\|^2 / c$' if metric=='error'
                      else r'$\hat\sigma_n^2 / \sigma^2$') if col==0 else None
            style_axis(axes[row,col], xlabel='generation $n$' if row==len(metrics)-1 else '',
                       ylabel=ylabel, log=True)
            if metric=='sigma2':
                axes[row,col].axhline(1., ls=':', lw=1.2, color='#6b6b6b')
        title = mode_label(mode, DEFAULT_REPLENISH_WEIGHTS)
        axes[0,col].set_title(title, fontweight='bold')
        axes[0,col].text(.02,.02,f'validation best: {best[mode]}',
                         transform=axes[0,col].transAxes, fontsize=8, color='#555555')
    handles = [Line2D([],[],color=VERIFIER_COLORS[m],
                      marker=VERIFIER_MARKERS[m] if variant=='A' else None,lw=2,ms=6)
               for m in methods]
    legend_labels = list(labels)
    if variant=='B':
        handles += [Line2D([],[],color='k',lw=2), Line2D([],[],color='k',lw=1,ls='--'),
                    Line2D([],[],color='#6b6b6b',lw=1.2,ls=':')]
        legend_labels += ['median','mean',r'true $\sigma^2$ (top)']
    shared_legend(fig, handles, legend_labels, ncol=3 if variant=='A' else 4)
    convention = 'fixed $\\sigma$; mean ± SE' if variant=='A' else 're-estimated $\\sigma$; solid: median, dashed: mean; bands: ±1 SE'
    fig.suptitle(f'Method 3, Variant {variant} ({convention}); c = {scale:.3f}')
    fig.tight_layout(rect=(0,.09 if variant=='A' else .06,1,1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
