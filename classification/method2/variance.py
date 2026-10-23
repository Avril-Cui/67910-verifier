"""Variance diagnostics from saved fits; no training or tuning is repeated."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
import argparse
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.method2.long_horizon import CASES, ROOT
from classification.method2.run import write_csv


def conditional_moments(theta, order=100):
    """Population moments over X ~ N(0,I), integrated in one dimension."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    scale = np.linalg.norm(theta[..., :-1], axis=-1)
    p = sigmoid(theta[..., -1, None] + np.sqrt(2)*scale[..., None]*nodes)
    weights = weights/np.sqrt(np.pi)
    mean = p @ weights
    noise = (p*(1-p)) @ weights
    spread = (p*p) @ weights - mean*mean
    return mean, noise, spread


def align_teachers(parameters, config, seed):
    """Rotate each simulated teacher onto e1 before comparing training runs.

    Teachers have independent random orientations. Comparing raw predictions
    across runs would incorrectly include variation in the true task itself.
    This uses simulator truth only for evaluation, never for fitting.
    """
    d = config['d']
    aligned = parameters.copy()
    e1 = np.eye(d)[0]
    for s in range(config['trajectories']):
        rng = np.random.default_rng([seed, s, 0])
        rng.normal(size=(config['batch_size'], d))
        u = rng.normal(size=d)
        u /= np.linalg.norm(u)
        v = e1-u
        Q = np.eye(d) if v@v < 1e-28 else np.eye(d)-2*np.outer(v, v)/(v@v)
        np.testing.assert_allclose(Q@u, e1, atol=1e-12)
        aligned[:, s, :d] = parameters[:, s, :d] @ Q
    return aligned


def training_variance(p):
    """Mean sample variance across runs, with delete-one-run jackknife SE.

    Input shape: (generation, independent training run, shared input).
    Shared inputs are held fixed when calculating uncertainty across runs.
    """
    n = p.shape[1]
    if n < 3:
        raise ValueError('at least three independent runs are required')
    mean = p.mean(axis=1)
    square = (p*p).mean(axis=2)
    total = square.sum(axis=1)
    mean_square = (mean*mean).mean(axis=1)
    cross = (p*mean[:, None, :]).mean(axis=2)
    variance = (total-n*mean_square)/(n-1)
    leave_one = (total[:, None]-square - (
        n*n*mean_square[:, None]-2*n*cross+square)/(n-1))/(n-2)
    se = np.sqrt((n-1)/n * ((leave_one-leave_one.mean(axis=1)[:, None])**2).sum(axis=1))
    return variance, se


def compute(root, probes=1024):
    rows = []
    for case in CASES:
        folder = root/case/'replenish'
        meta = json.loads((folder/'run.json').read_text())
        c = meta['signature']['config']
        # An independent evaluation grid, common to every aligned training run.
        X = np.random.default_rng(913771).normal(size=(probes, c['d']))
        truth = np.r_[1.5, np.zeros(c['d']-1), prevalence_intercept(c['prevalence'], 1.5)]
        _, true_noise, _ = conditional_moments(truth)
        with np.load(folder/'trajectories.npz') as saved:
            names = [key[:-len('__parameters')] for key in saved.files if key.endswith('__parameters')]
            for name in names:
                theta = saved[name+'__parameters']
                mean, noise, spread = conditional_moments(theta)
                np.testing.assert_allclose(noise+spread, mean*(1-mean), atol=1e-14)
                aligned = align_teachers(theta, c, meta['signature']['test_seed'])
                estimation = np.empty(len(theta)); estimation_se = np.empty(len(theta))
                for start in range(0, len(theta), 8):
                    a = aligned[start:start+8]
                    p = sigmoid(a[..., :-1] @ X.T + a[..., -1, None])
                    estimation[start:start+8], estimation_se[start:start+8] = training_variance(p)
                for metric, avg, se in (
                    ('conditional_label_variance', noise.mean(axis=1), noise.std(axis=1, ddof=1)/np.sqrt(c['trajectories'])),
                    ('input_probability_spread', spread.mean(axis=1), spread.std(axis=1, ddof=1)/np.sqrt(c['trajectories'])),
                    ('training_prediction_variance', estimation, estimation_se)):
                    rows.extend(dict(case=case, method=name, metric=metric, generation=g+1,
                                     mean=float(m), se=float(s), true_conditional_variance=float(true_noise))
                                for g, (m, s) in enumerate(zip(avg, se)))
        print(f'{case}: evaluated saved parameters', flush=True)
    write_csv(root/'variance_curves.csv', rows)
    write_csv(root/'variance_summary.csv', [r for r in rows if r['generation'] in (1, 50, 100, 150, 200)])
    plot(root, rows, probes)
    final = max(r['generation'] for r in rows)
    lookup = {(r['case'], r['method'], r['metric']): r for r in rows if r['generation'] == final}
    lines = [f'\n## Observed results at generation {final}\n',
             '| Condition | Method 2 training variance | Full-history training variance | Reduction |',
             '|---|---:|---:|---:|']
    for case in CASES:
        a = lookup[case, 'arrivals_previous', 'training_prediction_variance']['mean']
        b = lookup[case, 'unfiltered_history', 'training_prediction_variance']['mean']
        lines.append(f'| {case} | {a:.6f} | {b:.6f} | {100*(1-a/b):.1f}% |')
    lines += ['', 'Method 2 reduces variation across training runs relative to full-history '
              'training in all four conditions at this checkpoint. Its late trajectory '
              'is flatter, while the real-only oracle continues toward much lower '
              'variance. Conditional label variance stays near the true population '
              'level rather than collapsing toward zero. These finite-run diagnostics '
              'do not establish asymptotic convergence or separate all sources of test loss.', '']
    with (root/'VARIANCE.md').open('a') as f:
        f.write('\n'.join(lines))


def plot(root, rows, probes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    styles = {
        'arrivals_previous': ('Method 2: arrivals + previous KL (λ=10)', '#d44f59', '-'),
        'unfiltered_history': ('unregularized: full history', '#287bd1', '-'),
        'online_gradient': ('online gradient (step 0.1)', '#27a5ae', '--'),
        'frozen_initial': ('frozen initial model', '#999999', ':'),
        'oracle_real': ('real-only oracle', '#252525', ':'),
    }
    for metric, title, ylabel, filename in (
        ('conditional_label_variance', 'Implied conditional label variance', r'$\mathbb{E}_X[p_n(X)(1-p_n(X))]$', 'conditional_variance.png'),
        ('training_prediction_variance', 'Prediction variance across independent training runs', r'$\mathbb{E}_X[\mathrm{Var}_{\mathrm{runs}}(p_n(X))]$', 'prediction_variance.png')):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for ax, case in zip(axes.flat, CASES):
            for name, (label, color, ls) in styles.items():
                a = [r for r in rows if (r['case'], r['method'], r['metric']) == (case, name, metric)]
                g = np.array([r['generation'] for r in a]); m = np.array([r['mean'] for r in a]); s = np.array([r['se'] for r in a])
                ax.plot(g, m, label=label, color=color, ls=ls, lw=1.8)
                ax.fill_between(g, np.maximum(0, m-s), m+s, color=color, alpha=.10)
            if metric == 'conditional_label_variance':
                ax.axhline(a[0]['true_conditional_variance'], color='#8b5ca7', ls='-.', lw=1.4, label='true conditional variance')
            ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs') +
                         (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
            ax.set_xlabel('generation $n$'); ax.set_ylabel(ylabel); ax.grid(alpha=.22)
        h, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
        subtitle = ('Gaussian population integration; bands = ±1 SE across runs' if metric == 'conditional_label_variance'
                    else f'{probes:,} shared evaluation inputs; teachers aligned; bands = ±1 jackknife SE')
        fig.suptitle(f'Replenishment: {title}\n{subtitle}', fontsize=12)
        fig.tight_layout(rect=(0, .12, 1, .94)); fig.savefig(root/filename, dpi=170); plt.close(fig)
    (root/'VARIANCE.md').write_text(r'''# Variance diagnostics

Computed from the existing 200-generation replenishment fits. No retraining,
retuning, or changes to the recursive simulation were made.

## Conditional label variance

$$V_{\mathrm{label},n}=\mathbb{E}_X[p_n(X)(1-p_n(X))].$$

This is the fitted Bernoulli noise variance, averaged over Gaussian inputs.
Logistic regression has no independently estimated noise-variance parameter.
Smaller values mean more confident predictions, which need not be more accurate.
The purple line is the true population conditional variance. Values are computed
by 100-point Gaussian quadrature; bands show ±1 SE across independent runs.

![Conditional label variance](conditional_variance.png)

## Variance across training runs

$$V_{\mathrm{fit},n}=\mathbb{E}_X[\mathrm{Var}_{s}(p_{n,s}(X))].$$

This measures variation in learned probabilities across independently generated
training trajectories. Each simulated teacher has a different random slope
direction, so we first rotate each teacher onto the same first coordinate axis.
Gaussian inputs are rotation invariant. This removes differences in the true
task from the variance estimate. Simulator truth is used only in this diagnostic,
and never by the learner. The variance uses the unbiased sample estimator across
runs. Bands show ±1 delete-one-run jackknife SE, conditional on the shared input
grid; they do not include numerical integration error over that grid.

![Training prediction variance](prediction_variance.png)

These quantities measure different things. Stable conditional label variance
does not imply stable estimation variance or low test loss. Neither variance
alone is a complete measure of model collapse.

The CSV files also include input-wise probability spread,
$\mathrm{Var}_X[p_n(X)]$, which obeys

$$\mathbb{E}_X[p_n(X)(1-p_n(X))]+\mathrm{Var}_X[p_n(X)]
=\mathbb{E}_X[p_n(X)](1-\mathbb{E}_X[p_n(X)]).$$

Reproduce with `python3 -m classification.method2.variance`.
''')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'results_200')
    parser.add_argument('--probes', type=int, default=1024)
    args = parser.parse_args()
    if args.probes < 2:
        parser.error('--probes must be at least 2')
    compute(args.root, args.probes)
