"""Gaussian mean, covariance and distribution-distance figures."""
from _shared.plotting import Figures, STYLES
from _shared.stats import mean_se
from _shared.reporting import write_report


def plot_and_report(root):
    f = Figures(root, ('gaussian',), single=True)
    fig, axes = f.plt.subplots(2, 2, figsize=(13, 8))
    for ax, metric, title in zip(axes.flat,
        ('excess_nll','wasserstein','mean_squared_error','variance_ratio'),
        ('Excess population NLL = KL(P* || Pn)', 'Wasserstein-2 distance to truth',
         'Mean estimation error E[||μn−μ*||²]', 'Fitted average variance / true average variance')):
        f.draw(ax, 'gaussian', metric, metric != 'variance_ratio')
        ax.set_ylabel(title)
        if metric == 'variance_ratio': ax.axhline(1, color='#9a7c17', ls=':')
    f.finish(fig, 'Gaussian fitting: every model trains on exactly N observations', 'gaussian.png')
    fig, axes = f.plt.subplots(1, 2, figsize=(13, 4.8))
    f.draw(axes[0], 'gaussian', 'covariance_relative_mse', True)
    axes[0].set_ylabel('Whitened covariance MSE per dimension')
    for method, (label, color, _) in STYLES.items():
        low, _ = mean_se(f.data['gaussian'][method]['min_relative_eigenvalue'])
        high, _ = mean_se(f.data['gaussian'][method]['max_relative_eigenvalue'])
        axes[1].plot(f.n, low, color=color, ls='--')
        axes[1].plot(f.n, high, color=color, ls='-', label=label)
    axes[1].axhline(1, color='#9a7c17', ls=':'); axes[1].grid(alpha=.2)
    axes[1].set(xlabel='generation n', ylabel='Relative covariance eigenvalues: min dashed / max solid')
    f.finish(fig, 'Gaussian covariance fidelity: trace alone can hide directional distortion', 'gaussian_covariance.png')
    f.tables('excess_nll')
    write_report('gaussian', f.root)
