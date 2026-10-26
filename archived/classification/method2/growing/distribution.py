"""Distribution-to-truth diagnostics from saved fits, using original test inputs."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
import argparse
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.simulation import augment
from classification.method2.run import write_csv, mean_se
from classification.method2.growing.plotting import CASES, STYLES, load

METRICS = ('model_to_truth_kl', 'truth_to_model_kl', 'total_variation',
           'hellinger_squared', 'jensen_shannon', 'probability_mse')


def pointwise_metrics(truth_logits, model_logits):
    """Bernoulli divergences, stable for finite logits even at ±1,000.

    Hellinger normalization: H²(P,Q) = 1/2 sum_y (sqrt(P_y)-sqrt(Q_y))².
    All logarithms are natural. Broadcasting supports generation-by-input arrays.
    """
    a, b = np.asarray(truth_logits), np.asarray(model_logits)
    logq1, logq0 = -np.logaddexp(0., -a), -np.logaddexp(0., a)
    logp1, logp0 = -np.logaddexp(0., -b), -np.logaddexp(0., b)
    q, q0, p, p0 = np.exp(logq1), np.exp(logq0), np.exp(logp1), np.exp(logp0)
    true_to_model = q*(logq1-logp1)+q0*(logq0-logp0)
    model_to_true = p*(logp1-logq1)+p0*(logp0-logq0)
    logm1 = np.logaddexp(logp1, logq1)-np.log(2.)
    logm0 = np.logaddexp(logp0, logq0)-np.log(2.)
    js = .5*(p*(logp1-logm1)+p0*(logp0-logm0)
             +q*(logq1-logm1)+q0*(logq0-logm0))
    h2 = .5*((np.sqrt(p)-np.sqrt(q))**2+(np.sqrt(p0)-np.sqrt(q0))**2)
    return dict(model_to_truth_kl=np.maximum(0., model_to_true),
                truth_to_model_kl=np.maximum(0., true_to_model),
                total_variation=np.abs(p-q), hellinger_squared=h2,
                jensen_shannon=np.maximum(0., js), probability_mse=(p-q)**2)


def test_design(config, seed, s):
    """Exactly reconstruct the held-out design and true teacher, without fitting."""
    rx = np.random.default_rng([seed, s, 0])
    rx.normal(size=(config['initial_size'], config['d']))
    direction = rx.normal(size=config['d'])
    truth = np.r_[1.5*direction/np.linalg.norm(direction),
                  prevalence_intercept(config['prevalence'], 1.5)]
    X = np.random.default_rng([seed, s, 5]).normal(size=(config['test_size'], config['d']))
    Z = augment(X)
    return Z, Z@truth


def case_task(payload):
    root, case = payload
    root = Path(root); out = root/'distribution'/case
    out.mkdir(parents=True, exist_ok=True)
    meta, result = load(root/case)
    c, seed = meta['signature']['config'], meta['signature']['test_seed']
    values = {name: {metric: np.empty(metrics['parameters'].shape[:2]) for metric in METRICS}
              for name, metrics in result.items()}
    for s in range(c['trajectories']):
        Z, truth_logits = test_design(c, seed, s)
        for name, metrics in result.items():
            theta = metrics['parameters'][:, s]
            # Moderate blocks avoid holding every divergence at all inputs and
            # generations in memory at once. No training data are reconstructed.
            for start in range(0, len(theta), 16):
                b = theta[start:start+16]@Z.T
                points = pointwise_metrics(truth_logits, b)
                for metric, array in points.items():
                    values[name][metric][start:start+16, s] = array.mean(axis=-1)
        if (s+1) % 50 == 0:
            print(f'{case}: distribution diagnostics {s+1}/{c["trajectories"]}', flush=True)
    maximum_kl_error = 0.; maximum_brier_error = 0.
    for name, metrics in result.items():
        error = np.max(np.abs(values[name]['truth_to_model_kl']-metrics['excess_ce']))
        maximum_kl_error = max(maximum_kl_error, float(error))
        np.testing.assert_allclose(values[name]['truth_to_model_kl'], metrics['excess_ce'], atol=1e-12, rtol=0)
        for s in range(c['trajectories']):
            _, a = test_design(c, seed, s)
            q = sigmoid(a)
            expected = metrics['brier'][:, s]-(q*(1-q)).mean()
            error = np.abs(values[name]['probability_mse'][:, s]-expected).max()
            maximum_brier_error = max(maximum_brier_error, float(error))
            np.testing.assert_allclose(values[name]['probability_mse'][:, s], expected, atol=1e-12, rtol=0)
        v = values[name]
        assert np.all(v['total_variation']**2 <= v['truth_to_model_kl']/2+1e-12)
        assert np.all(v['hellinger_squared'] <= v['total_variation']+1e-12)
        assert np.all(v['jensen_shannon'] <= np.log(2.)+1e-12)
    np.savez_compressed(out/'metrics.npz', **{
        name+'__'+metric: array for name, metrics in values.items() for metric, array in metrics.items()})
    (out/'run.json').write_text(json.dumps(dict(source=str(root/case/'trajectories.npz'),
        config=c, test_seed=seed, test_inputs='exact original per-trajectory held-out inputs',
        maximum_absolute_KL_vs_saved_excess_CE_error=maximum_kl_error,
        maximum_absolute_probability_MSE_vs_excess_Brier_error=maximum_brier_error,
        training='none: saved parameters only',
        diagnostic_code_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()), indent=2)+'\n')
    return case


def plot_and_report(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    root = Path(root); out = root/'distribution'; data = {}; metadata = {}; curves = []; summary = []
    for case in CASES:
        metadata[case] = json.loads((out/case/'run.json').read_text())
        with np.load(out/case/'metrics.npz') as saved:
            names = {key.split('__', 1)[0] for key in saved.files}
            data[case] = {name: {metric: saved[name+'__'+metric] for metric in METRICS} for name in names}
        for name, metrics in data[case].items():
            for metric, array in metrics.items():
                for n, values in enumerate(array):
                    mean, se = mean_se(values)
                    row = dict(case=case, method=name, metric=metric, round=n, mean=mean, se=se)
                    curves.append(row)
                    if n in (0, 50, 100, 150, 199, metadata[case]['config']['rounds']):
                        summary.append(row)
    write_csv(out/'curves.csv', curves); write_csv(out/'summary.csv', summary)
    labels = {'model_to_truth_kl': r'$D_{\mathrm{KL}}(P_n\|P_\star)$ (nats)',
              'truth_to_model_kl': r'$D_{\mathrm{KL}}(P_\star\|P_n)$ (nats)',
              'total_variation': 'total variation distance',
              'hellinger_squared': 'squared Hellinger distance',
              'jensen_shannon': 'Jensen–Shannon divergence (nats)',
              'probability_mse': 'squared probability error (excess Brier)'}

    def figure(metrics, filename, title):
        fig, axes = plt.subplots(len(metrics), 2, figsize=(13, 3.7*len(metrics)+1.4), squeeze=False)
        for i, metric in enumerate(metrics):
            for j, case in enumerate(CASES):
                ax = axes[i, j]
                for name, (label, color, ls) in STYLES.items():
                    array = data[case][name][metric]
                    mean = array.mean(axis=1); se = array.std(axis=1, ddof=1)/np.sqrt(array.shape[1])
                    n = np.arange(len(mean))
                    ax.plot(n, mean, color=color, ls=ls, lw=2 if name == 'scheduled_kl' else 1.6, label=label)
                    ax.fill_between(n, np.maximum(0, mean-se), mean+se, color=color, alpha=.10)
                ax.set_title('Fresh inputs | '+('50% positive' if 'balanced' in case else '10% positive'))
                ax.set_ylabel(labels[metric]); ax.set_xlabel('recursive round $n$ (0 = initialization)')
                ax.grid(alpha=.22)
        h, legend = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, legend, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
        reps = metadata[CASES[0]]['config']['trajectories']
        fig.suptitle(f'{title}\nOriginal 4,096 test inputs per trajectory; {reps} trajectories; bands = ±1 SE', fontsize=12)
        fig.tight_layout(rect=(0, .11 if len(metrics) > 2 else .14, 1, .94))
        fig.savefig(out/filename, dpi=170); plt.close(fig)
    figure(('model_to_truth_kl', 'truth_to_model_kl'), 'kl_to_truth.png', 'Growing synthetic arrivals: KL divergence to the true distribution')
    figure(('total_variation', 'hellinger_squared', 'jensen_shannon', 'probability_mse'),
           'other_distances.png', 'Growing synthetic arrivals: complementary distribution differences')
    report(out, metadata, data)


def report(out, metadata, data):
    lines = [r'# Distribution differences from truth', '',
        'Postprocessing of saved growing-arrival models; no fitting, tuning, or '
        'changes to the training trajectories. All diagnostics use the original '
        '4,096 held-out inputs and the correct simulated teacher for each run.', '',
        r'Write $q(x)=p_\star(x)$ and $p(x)=p_n(x)$. We compare the joint laws '
        r'$P_\star(X,Y)=P_X(X)\operatorname{Bern}(q(X))$ and '
        r'$P_n(X,Y)=P_X(X)\operatorname{Bern}(p(X))$. Because their input law '
        r'$P_X$ is shared, joint KL, TV, squared Hellinger, and JS reduce to '
        'averages of their conditional Bernoulli divergences over inputs. The '
        'plots estimate these expectations on the test design. They do not '
        'compare only marginal positive-label frequencies, nor the distribution '
        'of parameter estimates across training runs.', '',
        '## KL in both directions', '',
        r'$$D_{\rm KL}(P_n\|P_\star)=\mathbb E_X\left['
        r'p\log\frac p q+(1-p)\log\frac{1-p}{1-q}\right].$$', '',
        r'$$D_{\rm KL}(P_\star\|P_n)=\mathbb E_X\left['
        r'q\log\frac q p+(1-q)\log\frac{1-q}{1-p}\right]'
        r'=R_\star(p_n)-R_\star(p_\star).$$', '',
        'The second direction is exactly the existing excess test cross-entropy. '
        'Its relabeled plot is not an independent finding. The first direction '
        'is an additional diagnostic. Both are asymmetric, unbounded in general, '
        'and measured in nats. Neither is the training regularizer, which compares '
        'consecutive fitted models on the unlabeled reference set.', '',
        '![KL to truth](kl_to_truth.png)', '',
        '## Complementary measures', '',
        '| Measure | Formula in this experiment | Interpretation |', '|---|---|---|',
        r'| Total variation | $\mathbb E_X|p-q|$ | Average absolute probability discrepancy; range 0–1. |',
        r'| Squared Hellinger | $\frac12\mathbb E_X[(\sqrt p-\sqrt q)^2+(\sqrt{1-p}-\sqrt{1-q})^2]$ | Symmetric discrepancy based on distribution overlap; range 0–1. |',
        r'| Jensen–Shannon | $\frac12 D_{\rm KL}(P_n\|M)+\frac12D_{\rm KL}(P_\star\|M)$, $M=(P_n+P_\star)/2$ | Symmetric, bounded by $\log 2$ nats. |',
        r'| Excess Brier | $\mathbb E_X[(p-q)^2]$ | Squared probability estimation error; equals Brier score minus true irreducible Brier loss. |', '',
        'Hellinger distance itself is the square root of the reported squared '
        'joint Hellinger distance. The square root of JS is also a distance. '
        'The raw divergences are not all metrics in the strict mathematical sense.', '',
        '![Other discrepancies](other_distances.png)', '',
        '## Final-round values', '',
        '| Condition | Method | Model→truth KL | Truth→model KL | TV | Squared Hellinger | JS | Excess Brier |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for case in CASES:
        for name in ('scheduled_kl', 'constant_kl', 'unfiltered_arrivals', 'frozen_initial', 'oracle_real'):
            values = [data[case][name][metric][-1].mean() for metric in METRICS]
            lines.append('| '+case+' | '+name+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    maximum_kl = max(m['maximum_absolute_KL_vs_saved_excess_CE_error'] for m in metadata.values())
    maximum_brier = max(m['maximum_absolute_probability_MSE_vs_excess_Brier_error'] for m in metadata.values())
    lines += ['', '## Verification and scope', '',
        f'Maximum absolute discrepancy between reconstructed true→model KL and '
        f'saved excess cross-entropy: {maximum_kl:.3g}. Maximum discrepancy between '
        f'probability MSE and excess Brier: {maximum_brier:.3g}. The computation '
        'also checks Pinsker’s bound, Hellinger/TV ordering, and the JS bound. '
        'Means and SEs are across independent training trajectories; the fixed '
        'finite test design adds numerical integration error not separately shown '
        'by the bands. The earlier fixed-ratio reference stops at round 199.', '',
        'All distances use simulator truth only for evaluation. Low discrepancy '
        'here is a conditional prediction-distribution result: the simulator '
        'does not learn or generate the Gaussian covariate distribution. It does '
        'not establish that generated language has matching topic or tail coverage.', '',
        'References: [Lin (1991), Divergence measures based on the Shannon entropy]'
        '(https://doi.org/10.1109/18.61115); '
        '[Sason and Verdú (2016), f-divergence inequalities]'
        '(https://arxiv.org/abs/1508.00335).', '',
        '[Growing-arrival experiment](../RESULTS.md) · '
        '[Implementation](../../README.md)', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'results')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not args.plot_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(case_task, (str(args.root), case)) for case in CASES]
            for future in as_completed(futures):
                future.result()
    plot_and_report(args.root)


if __name__ == '__main__':
    main()
