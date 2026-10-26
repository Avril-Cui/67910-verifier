"""Test risk and two distinct variance diagnostics for growing arrivals."""
import csv
import json
from pathlib import Path
import numpy as np
from classification.model import sigmoid, prevalence_intercept
from classification.method2.variance import conditional_moments, align_teachers, training_variance
from classification.method2.run import mean_se, write_csv
from classification.method2.growing.core import Supply

CASES = ('fresh_balanced', 'fresh_minority_0.1')
STYLES = {
    'scheduled_kl': ('scheduled KL, growing arrivals', '#8254ad', '-'),
    'constant_kl': ('constant KL (λ=30), growing arrivals', '#d44f59', '-'),
    'unfiltered_arrivals': ('unregularized: current growing arrivals', '#287bd1', '-'),
    'oracle_real': ('pooled real-only oracle', '#252525', ':'),
    'frozen_initial': ('frozen initial model', '#999999', ':'),
    'fixed_ratio_scheduled_kl': ('scheduled KL, earlier fixed 20% real', '#1c9c73', '--'),
}


def load(folder):
    meta = json.loads((folder/'run.json').read_text())
    with np.load(folder/'trajectories.npz') as saved:
        names = {key.split('__', 1)[0] for key in saved.files}
        result = {name: {key.split('__', 1)[1]: saved[key] for key in saved.files
                         if key.startswith(name+'__')} for name in names}
    return meta, result


def plot_results(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    root = Path(root); data = {}; metadata = {}; curves = []; summary = []; pairs = []; late = []
    for case in CASES:
        meta, result = load(root/case)
        metadata[case], data[case] = meta, result
        c = meta['signature']['config']
        # Same canonical grid and teacher alignment as the previous variance study.
        X = np.random.default_rng(913771).normal(size=(1024, c['d']))
        alignment = {**c, 'batch_size': c['initial_size']}
        truth = np.r_[1.5, np.zeros(c['d']-1), prevalence_intercept(c['prevalence'], 1.5)]
        _, true_noise, _ = conditional_moments(truth)
        meta['true_conditional_variance'] = float(true_noise)
        for name, metrics in result.items():
            theta = metrics['parameters']
            mean, noise, spread = conditional_moments(theta)
            np.testing.assert_allclose(noise+spread, mean*(1-mean), atol=1e-14)
            metrics['conditional_label_variance'] = noise
            aligned = align_teachers(theta, alignment, meta['signature']['test_seed'])
            var, err = np.empty(len(theta)), np.empty(len(theta))
            for start in range(0, len(theta), 8):
                a = aligned[start:start+8]
                p = sigmoid(a[..., :-1]@X.T+a[..., -1, None])
                var[start:start+8], err[start:start+8] = training_variance(p)
            metrics['_training_variance'], metrics['_training_variance_se'] = var, err
            for n, (m, s) in enumerate(zip(var, err)):
                curves.append(dict(case=case, method=name, metric='training_prediction_variance',
                                   round=n, mean=m, se=s))
            for metric in ('excess_ce', 'cross_entropy', 'brier', 'minority_recall', 'conditional_label_variance'):
                values = metrics[metric]
                for n, sample in enumerate(values):
                    m, s = mean_se(sample)
                    curves.append(dict(case=case, method=name, metric=metric, round=n, mean=m, se=s))
        for filename, target in [('summary.csv', summary), ('paired.csv', pairs), ('late_trend.csv', late)]:
            path = root/case/filename
            if path.exists():
                with path.open() as f:
                    target.extend(csv.DictReader(f))
        print(f'{case}: evaluated saved test curves and variance', flush=True)
    for filename, rows in [('curves.csv', curves), ('summary.csv', summary), ('paired.csv', pairs), ('late_trend.csv', late)]:
        if rows:
            write_csv(root/filename, rows)

    def figure(metric, filename, title, logarithmic=False):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, case in zip(axes, CASES):
            for name, (label, color, ls) in STYLES.items():
                metrics = data[case][name]
                if metric == 'training_prediction_variance':
                    mean, se = metrics['_training_variance'], metrics['_training_variance_se']
                else:
                    a = metrics[metric]
                    mean, se = a.mean(axis=1), a.std(axis=1, ddof=1)/np.sqrt(a.shape[1])
                n = np.arange(len(mean))
                ax.plot(n, mean, color=color, ls=ls, lw=2.1 if name == 'scheduled_kl' else 1.6, label=label)
                ax.fill_between(n, np.maximum(1e-10 if logarithmic else 0, mean-se), mean+se,
                                color=color, alpha=.10)
            if metric == 'conditional_label_variance':
                ax.axhline(metadata[case]['true_conditional_variance'], color='#b58b1e', ls='-.',
                           lw=1.5, label='true conditional label variance')
            if logarithmic:
                ax.set_yscale('log')
            ax.set_title('Fresh Gaussian inputs | '+('50% positive' if 'balanced' in case else '10% positive'))
            ax.set_xlabel('recursive round $n$ (0 = initialization)')
            ax.set_ylabel({'excess_ce': 'excess test cross-entropy (nats)',
                           'cross_entropy': 'test cross-entropy (nats)',
                           'training_prediction_variance': r'$\mathbb{E}_X[\mathrm{Var}_{\mathrm{runs}}(p_n(X))]$',
                           'conditional_label_variance': r'$\mathbb{E}_X[p_n(X)(1-p_n(X))]$'}[metric])
            ax.grid(alpha=.22)
        h, labels = axes[0].get_legend_handles_labels()
        fig.legend(h, labels, loc='lower center', ncol=3, frameon=False, fontsize=8.5)
        reps = metadata[CASES[0]]['signature']['config']['trajectories']
        error = '±1 jackknife SE on 1,024 shared aligned inputs' if metric == 'training_prediction_variance' else '±1 SE across trajectories'
        fig.suptitle(f'{title}\n{reps} trajectories per condition; bands = {error}', fontsize=11)
        fig.tight_layout(rect=(0, .20, 1, .90)); fig.savefig(root/filename, dpi=180); plt.close(fig)
    figure('excess_ce', 'test_error.png', 'Fixed fresh supply with growing synthetic arrivals')
    figure('excess_ce', 'test_error_log.png', 'Fixed fresh supply: test error on a logarithmic scale', True)
    figure('cross_entropy', 'cross_entropy.png', 'Fixed fresh supply: total test cross-entropy')
    figure('training_prediction_variance', 'prediction_variance.png', 'Growing arrivals: prediction variance across training runs')
    figure('conditional_label_variance', 'conditional_variance.png', 'Growing arrivals: implied conditional label variance')

    c = metadata[CASES[0]]['signature']['config']
    supply = Supply(**metadata[CASES[0]]['signature']['supply'])
    counts = []; synthetic_stock = 0
    for n in range(1, c['rounds']+1):
        real, synthetic = supply.counts(n)
        synthetic_stock += synthetic
        real_stock = c['initial_size']+n*real
        counts.append(dict(round=n, fresh_real=real, synthetic=synthetic, arrival_size=real+synthetic,
                           arrival_real_fraction=real/(real+synthetic),
                           archive_real_fraction=real_stock/(real_stock+synthetic_stock),
                           cumulative_fresh_real=n*real, cumulative_arrival_rows=real_stock+synthetic_stock-c['initial_size']))
    write_csv(root/'arrival_supply.csv', counts)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    n = [r['round'] for r in counts]
    for key, label, color in [('fresh_real', 'fresh real arrivals', '#252525'),
                               ('synthetic', 'synthetic arrivals', '#8254ad')]:
        axes[0].plot(n, [r[key] for r in counts], label=label, color=color)
    axes[0].set_ylabel('observations per round'); axes[0].legend(frameon=False)
    axes[1].plot(n, [100*r['arrival_real_fraction'] for r in counts], label='fresh-real share of current arrivals', color='#8254ad')
    axes[1].plot(n, [100*r['archive_real_fraction'] for r in counts], label='real share of hypothetical full archive', color='#287bd1', ls='--')
    axes[1].set_ylabel('real-data share (%)'); axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.set_xlabel('recursive round $n$'); ax.grid(alpha=.2)
    fig.suptitle('Supply diagnostics: ratios are recorded by the simulator, never given to learners')
    fig.tight_layout(); fig.savefig(root/'arrival_supply.png', dpi=180); plt.close(fig)
    report(root, metadata, data, summary, pairs, late, counts)


def report(root, metadata, data, summaries, pairs, late, counts):
    c = metadata[CASES[0]]['signature']['config']
    final = c['rounds']; reps = c['trajectories']; last = counts[-1]
    with (root/'curves.csv').open() as f:
        variance_rows = [r for r in csv.DictReader(f)
                         if r['metric'] in ('training_prediction_variance', 'conditional_label_variance')
                         and int(r['round']) in (0, 50, 100, 150, 199, final)]
    write_csv(root/'variance_summary.csv', variance_rows)
    variance_lookup = {(r['case'], r['method'], r['metric'], int(r['round'])): r for r in variance_rows}
    variance_table = ['Prediction variance at the final round, mean ±1 jackknife SE:', '',
                      '| Condition | Scheduled KL | Constant KL | Unfiltered arrivals |',
                      '|---|---:|---:|---:|']
    for case in CASES:
        cells = []
        for name in ('scheduled_kl', 'constant_kl', 'unfiltered_arrivals'):
            r = variance_lookup[case, name, 'training_prediction_variance', final]
            cells.append(f"{float(r['mean']):.6f} ± {float(r['se']):.6f}")
        variance_table.append('| '+case+' | '+' | '.join(cells)+' |')
    variance_table.append('')
    lines = ['# Fixed fresh supply, growing synthetic arrivals', '',
             f'**{final} recursive rounds after initialization; {reps} independent '
             'trajectories per class condition. No hyperparameters were retuned.**', '',
             '## Protocol', '',
             'Fresh independent Gaussian inputs, dimension 5, 200 trusted initial real '
             'observations, and true slope norm 1.5. Class prevalence is 50% or 10%. '
             'Each current batch combines exactly 40 new real labels with '
             '$s_n=160+40(n-1)$ labels sampled from each learner’s own previous model. '
             r'Thus $\alpha_n=1/(n+4)$ is the real fraction of arrivals. The first mixed '
             'batch contains 200 rows, as in the earlier fixed-ratio experiment. At '
             f'round {final}, the batch contains {last["fresh_real"]:,} real and '
             f'{last["synthetic"]:,} synthetic rows ({100*last["arrival_real_fraction"]:.2f}% real). '
             'Origins and mixture fractions are simulator-only information.', '',
             'The transferred scheduled method uses '
             r'$\lambda_n=11(1+(n-1)/20)^{0.6}-1$ for arrival round $n\ge1$. '
             'Constant KL retains lambda 30. Both settings come from the previous '
             'independent 20%-real validation, and both objectives use mean arrival '
             'cross-entropy plus forward predictive KL to the previous model and '
             'fixed ridge 0.0001. No parameter averaging is used.', '',
             '**The unfiltered baseline here fits current arrivals only. It is not '
             'the full-history baseline in the previous study.** A growing full archive '
             'is not refitted in this experiment. The real-only oracle accumulates '
             'all initial and fresh real observations, solely as a privileged evaluation '
             'reference. The frozen model receives no updates.', '',
             'The earlier fixed-20%-real scheduled-KL run is shown as a separate '
             'environment reference. Its original 200 generations cover initialization '
             'plus 199 arrival rounds, so that curve stops at round 199. The initial '
             'fit and first mixed-batch parameters match it exactly; all runs use '
             'the same initial teachers and independent test inputs. Different later '
             'batch sizes consume different training random draws. Within each new '
             'trajectory, every learner shares the same arrival inputs, origins, and '
             'label uniforms, while generating from its own preceding parameters.', '',
             '![Arrival supply](arrival_supply.png)', '',
             '## Final test outcomes', '',
             'Excess cross-entropy is expected test cross-entropy minus the true '
             'conditional entropy, evaluated on 4,096 independent Gaussian inputs. '
             'Means ±1 SE are across independent training trajectories.', '',
             '| Method | Balanced | Minority |', '|---|---:|---:|']
    for name in ('scheduled_kl', 'constant_kl', 'unfiltered_arrivals', 'frozen_initial', 'oracle_real'):
        cells = []
        for case in CASES:
            m, se = mean_se(data[case][name]['excess_ce'][final])
            cells.append(f'{m:.6f} ± {se:.6f}')
        lines.append('| '+STYLES[name][0]+' | '+' | '.join(cells)+' |')
    lines += ['', '### Interpretation', '',
              'The transferred schedule improves on both unfiltered current-arrival '
              'training and retaining the initial model. It also improves on the '
              'transferred constant-KL setting. Its loss remains far above the '
              'real-only oracle, and above its own earlier fixed-ratio trajectory. '
              'Learning slows markedly as the fresh fraction falls; these observations '
              'do not establish an asymptotic plateau or long-term avoidance of collapse.', '',
              '| Condition | Reduction vs unfiltered arrivals | Reduction vs constant KL | Reduction vs frozen initial |',
              '|---|---:|---:|---:|']
    for case in CASES:
        a = data[case]['scheduled_kl']['excess_ce'][final].mean()
        reductions = [100*(1-a/data[case][name]['excess_ce'][final].mean())
                      for name in ('unfiltered_arrivals', 'constant_kl', 'frozen_initial')]
        lines.append('| '+case+' | '+' | '.join(f'{v:.1f}%' for v in reductions)+' |')
    lines += ['', '![Excess test cross-entropy](test_error.png)', '',
              '![Logarithmic test-error view](test_error_log.png)', '',
              '## Paired comparisons', '',
              'Scheduled KL minus comparator at the final round; negative favors '
              'scheduled KL. Each difference is paired within a trajectory.', '',
              '| Condition | Minus constant KL | Minus unfiltered arrivals | Minus frozen initial |',
              '|---|---:|---:|---:|']
    for case in CASES:
        cells = []
        for baseline in ('constant_kl', 'unfiltered_arrivals', 'frozen_initial'):
            r = next(r for r in pairs if r['case'] == case and int(r['round']) == final and r['baseline'] == baseline)
            cells.append(f"{float(r['difference']):+.6f} ± {float(r['paired_se']):.6f}")
        lines.append('| '+case+' | '+' | '.join(cells)+' |')
    matched = min(final, len(data[CASES[0]]['fixed_ratio_scheduled_kl']['excess_ce'])-1)
    lines += ['', f'At the common round {matched}, compare the changed environment with '
              'the earlier fixed-20%-real environment. These conditions have the same '
              'fresh real count per round but different synthetic counts and training '
              'batch sizes; this is not an isolation of mixture ratio at fixed compute.', '',
              '| Condition | Growing synthetic supply | Earlier fixed-ratio supply |', '|---|---:|---:|']
    for case in CASES:
        cells = []
        for name in ('scheduled_kl', 'fixed_ratio_scheduled_kl'):
            m, se = mean_se(data[case][name]['excess_ce'][matched])
            cells.append(f'{m:.6f} ± {se:.6f}')
        lines.append('| '+case+' | '+' | '.join(cells)+' |')
    lines += ['', '## Variance', '', *variance_table,
              r'Prediction variance is $\mathbb{E}_X[\operatorname{Var}_s(p_{n,s}(X))]$, '
              'computed on 1,024 shared Gaussian inputs after rotating each simulated '
              'teacher onto a common direction. This removes variation in the true task '
              'from the estimate. Bands are ±1 delete-one-trajectory jackknife SE. '
              'Simulator truth is used only in this evaluation diagnostic.', '',
              '![Prediction variance](prediction_variance.png)', '',
              r'Conditional label variance is $\mathbb{E}_X[p_n(X)(1-p_n(X))]$, computed '
              'by 100-point Gaussian quadrature. Its bands are ±1 SE across trajectories. '
              'The horizontal gold reference is true conditional variance. Smaller '
              'values need not indicate better predictions.', '',
              '![Conditional label variance](conditional_variance.png)', '',
              '## Scope and verification', '',
              f'{sum(m["reconstructed_updates"] for m in metadata.values()):,} saved '
              'fits were independently checked by reconstructing their exact arrival '
              'batches, own-generator labels, KL objectives, fitted gradients, '
              'step divergences, and supervised counts. Unit tests verify that zero '
              'synthetic growth reproduces the prior scheduled-KL simulator exactly, '
              'that shards are identical to an unsplit run, and that changing evaluation '
              'size or horizon does not change training prefixes.', '',
              'This is an inverse-real-share stress test motivated by ForTIFAI, not '
              'a calibrated forecast of the web. There is no tuning to this new '
              'environment. The existing cooling schedule can reduce correction '
              'too quickly as real-data share falls. Both the changing fraction '
              'and increasing batch size matter. The hypothetical archive fraction '
              'in the supply chart is a simulator diagnostic, not a trained archive '
              'baseline. Real-only performance and conditional label variance '
              'do not constitute an achievable learner guarantee.', '',
              '[Experiment plan](../../FIXED_FRESH_PLAN.md) · '
              '[Implementation and reproduction](../README.md) · '
              '[KL and other distribution-to-truth diagnostics](distribution/RESULTS.md)', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))
