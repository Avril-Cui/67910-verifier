"""Scientific plots and a report built from the saved paired experiments."""
import csv
import json
from pathlib import Path
import numpy as np
from classification.method2.long_horizon import CASES
from classification.method2.run import mean_se, write_csv
from classification.method2.variance import conditional_moments, align_teachers, training_variance

LABELS = {'kl_constant': 'constant KL', 'kl_constant_average': 'constant KL + averaging',
          'kl_scheduled': 'scheduled KL', 'kl_scheduled_average': 'scheduled KL + averaging',
          'gradient_constant': 'constant gradient', 'gradient_constant_average': 'constant gradient + averaging',
          'gradient_scheduled': 'decreasing gradient', 'gradient_scheduled_average': 'decreasing gradient + averaging',
          'unfiltered_history': 'unregularized: full history', 'oracle_real': 'real-only oracle',
          'online_gradient': 'existing online gradient', 'unfiltered_arrivals': 'unregularized: arrivals',
          'frozen_initial': 'frozen initial'}
COLORS = ['#d44f59', '#e89b37', '#8254ad', '#1c9c73', '#287bd1', '#252525']


def read_result(folder):
    meta = json.loads((folder/'run.json').read_text())
    with np.load(folder/'trajectories.npz') as saved:
        names = sorted({key.split('__', 1)[0] for key in saved.files})
        result = {name: {key.split('__', 1)[1]: saved[key]
                         for key in saved.files if key.startswith(name+'__')}
                  for name in names}
    return meta, result


def plot_results(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    root = Path(root)
    data = {}; metadata = {}; curves = []; summaries = []; pairs = []; trends = []; validation = []
    for case in CASES:
        meta, result = read_result(root/case)
        metadata[case], data[case] = meta, result
        c = meta['signature']['config']
        # Variance diagnostics share the same evaluation grid and alignment as
        # the original 200-generation variance study. No labels enter fitting.
        X = np.random.default_rng(913771).normal(size=(1024, c['d']))
        variance_names = ['kl_constant', 'kl_constant_average', 'kl_scheduled', 'kl_scheduled_average',
                          'unfiltered_history', 'oracle_real']
        for name, metrics in result.items():
            if name in variance_names:
                theta = metrics['parameters']
                _, noise, _ = conditional_moments(theta)
                metrics['conditional_label_variance'] = noise
                aligned = align_teachers(theta, c, meta['signature']['test_seed'])
                variance, se = np.empty(len(theta)), np.empty(len(theta))
                for start in range(0, len(theta), 8):
                    a = aligned[start:start+8]
                    p = 1/(1+np.exp(-(a[..., :-1]@X.T+a[..., -1, None])))
                    variance[start:start+8], se[start:start+8] = training_variance(p)
                metrics['_training_variance'], metrics['_training_variance_se'] = variance, se
                for g, (m, s) in enumerate(zip(variance, se)):
                    curves.append(dict(case=case, method=name, metric='training_prediction_variance',
                                       generation=g+1, mean=m, se=s))
            for metric in ('excess_ce', 'brier', 'minority_recall', 'predictive_entropy', 'conditional_label_variance'):
                if metric not in metrics:
                    continue
                for g, values in enumerate(metrics[metric]):
                    m, s = mean_se(values)
                    curves.append(dict(case=case, method=name, metric=metric, generation=g+1, mean=m, se=s))
        for filename, target in [('summary.csv', summaries), ('paired.csv', pairs),
                                  ('late_trend.csv', trends), ('validation.csv', validation)]:
            with (root/case/filename).open() as f:
                target.extend(csv.DictReader(f))
        print(f'{case}: plotted saved risks and variance diagnostics', flush=True)
    for filename, rows in [('curves.csv', curves), ('summary.csv', summaries),
                            ('paired.csv', pairs), ('late_trend.csv', trends), ('validation.csv', validation)]:
        write_csv(root/filename, rows)

    def figure(family, metric, filename, title, zoom=False):
        names = [family+'_constant', family+'_constant_average', family+'_scheduled',
                 family+'_scheduled_average', 'unfiltered_history', 'oracle_real']
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        for ax, case in zip(axes.flat, CASES):
            for name, color in zip(names, COLORS):
                metrics = data[case][name]
                if metric == 'training_prediction_variance':
                    mean, se = metrics['_training_variance'], metrics['_training_variance_se']
                else:
                    values = metrics[metric]
                    mean, se = values.mean(axis=1), values.std(axis=1, ddof=1)/np.sqrt(values.shape[1])
                g = np.arange(1, len(mean)+1)
                mask = g >= 50 if zoom else g >= 1
                g, mean, se = g[mask], mean[mask], se[mask]
                ls = ':' if name == 'oracle_real' else '--' if name.endswith('_average') else '-'
                ax.plot(g, mean, color=color, ls=ls, lw=1.8, label=LABELS[name])
                ax.fill_between(g, np.maximum(0, mean-se), mean+se, color=color, alpha=.10)
            ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')+
                         (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
            ax.set_xlabel('generation $n$')
            ax.set_ylabel({'excess_ce': 'excess cross-entropy (nats)',
                           'training_prediction_variance': 'prediction variance across runs',
                           'conditional_label_variance': r'$\mathbb{E}_X[p_n(X)(1-p_n(X))]$'}[metric])
            ax.grid(alpha=.22)
        h, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
        uncertainty = '±1 jackknife SE; 1,024 aligned shared inputs' if metric == 'training_prediction_variance' else '±1 SE across runs'
        fig.suptitle(f'Replenishment: {title}\n200 independent trajectories; bands = {uncertainty}', fontsize=12)
        fig.tight_layout(rect=(0, .12, 1, .94)); fig.savefig(root/filename, dpi=170); plt.close(fig)
    figure('kl', 'excess_ce', 'kl_comparison.png', 'constant / scheduled KL, with / without averaging')
    figure('kl', 'excess_ce', 'kl_after_generation_50.png', 'KL comparison after generation 50', True)
    figure('gradient', 'excess_ce', 'gradient_comparison.png', 'constant / decreasing plain-gradient steps')
    figure('kl', 'training_prediction_variance', 'prediction_variance.png', 'KL schedules and prediction variance')
    figure('kl', 'conditional_label_variance', 'conditional_variance.png', 'KL schedules and conditional label variance')

    robust = []
    folders = sorted((root/'robustness').glob('*/run.json')) if (root/'robustness').exists() else []
    if folders:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9), squeeze=False)
        for manifest in folders:
            meta, result = read_result(manifest.parent)
            c = meta['signature']['config']
            f = c['real_fraction']
            fractions = sorted({json.loads(p.read_text())['signature']['config']['real_fraction'] for p in folders})
            ax = axes[0 if c['prevalence'] == .5 else 1, fractions.index(f)]
            names = ['kl_constant', 'kl_constant_average', 'kl_scheduled_average',
                     'gradient_scheduled_average', 'unfiltered_history', 'oracle_real']
            for name, color in zip(names, COLORS):
                values = result[name]['excess_ce']
                mean = values.mean(axis=1); se = values.std(axis=1, ddof=1)/np.sqrt(values.shape[1])
                g = np.arange(1, len(mean)+1)
                ax.plot(g, mean, lw=1.5, color=color, label=LABELS[name], ls=':' if name == 'oracle_real' else '-')
                ax.fill_between(g, np.maximum(0, mean-se), mean+se, color=color, alpha=.10)
            ax.set_title(f'{100*c["prevalence"]:g}% positive | {100*f:g}% real (hidden)')
            ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)'); ax.grid(alpha=.2)
            with (manifest.parent/'summary.csv').open() as stream:
                robust.extend(csv.DictReader(stream))
        h, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, labels, loc='lower center', ncol=3, frameon=False, fontsize=9)
        fig.suptitle('Fresh-input transfer: choices frozen from 20%-real validation; 50 trajectories; bands = ±1 SE', fontsize=12)
        fig.tight_layout(rect=(0, .12, 1, .96)); fig.savefig(root/'robustness.png', dpi=170); plt.close(fig)
        write_csv(root/'robustness_summary.csv', robust)
    report(root, metadata, summaries, pairs, trends, robust)


def report(root, metadata, rows, pairs, trends, robust):
    lookup = {(r['case'], r['method'], int(r['generation'])): r for r in rows}
    labels = ('Fixed / 50%', 'Fresh / 50%', 'Fixed / 10%', 'Fresh / 10%')
    lines = ['# Replenishment: scheduled updates and averaging', '',
             'Literature and derivation: [LITERATURE_PLAN.md](../../LITERATURE_PLAN.md).', '',
             '## Protocol', '',
             '200 generations, 200 paired test trajectories per primary condition, '
             '20% fresh real arrivals with hidden origins and unknown mixture fraction. '
             'Each family receives six candidates, selected on final sampled cross-entropy '
             'over 30 independent validation trajectories (seed 30000; 1,024 labeled '
             'evaluation examples each). Test seed is 0, with 4,096 evaluation examples. '
             'Averaging shares the selected base rule and starts at generation 20; before '
             'then the displayed average equals the current model. The unaveraged model '
             'always generates the next batch. No test feedback, origins, or mixture ratio '
             'enters the learner. Fixed ridge remains 0.0001. Full-history and other existing '
             'baseline trajectories are reused only after checking identical configuration '
             'and initial parameters. Their original settings are preserved.', '',
             'Plain gradient here means an unpreconditioned arrival-batch gradient. The '
             'existing online-gradient baseline uses empirical Fisher preconditioning and '
             'a KL step cap; it is retained separately. There is no projection added to '
             'the new methods, so the reference papers are methodological motivation, '
             'not a verified theorem for this implementation.', '',
             '## Selected settings', '',
             '| Condition | Constant KL | Scheduled KL | Constant gradient | Decreasing gradient |',
             '|---|---|---|---|---|']
    for case, label in zip(CASES, labels):
        cells = []
        for family in ('kl_constant', 'kl_scheduled', 'gradient_constant', 'gradient_scheduled'):
            p = metadata[case]['chosen'][family]
            cells.append(f"initial={p['initial']:g}"+(f", exponent={p['exponent']:g}" if p['exponent'] else ''))
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines += ['', 'All scheduled rules use scale 20. KL increases as '
              '$\lambda_n=(1+\lambda_2)(1+(n-2)/20)^\nu-1$; gradient step sizes decrease '
              'as $\eta_n=\eta_2(1+(n-2)/20)^{-\nu}$.', '',
              '## Final excess cross-entropy', '', 'Mean ±1 SE; lower is better.', '',
              '| Method | '+' | '.join(labels)+' |', '|---|'+'---:|'*4]
    methods = ['kl_constant', 'kl_constant_average', 'kl_scheduled', 'kl_scheduled_average',
               'gradient_constant', 'gradient_constant_average', 'gradient_scheduled', 'gradient_scheduled_average',
               'unfiltered_history', 'online_gradient', 'unfiltered_arrivals', 'frozen_initial', 'oracle_real']
    for name in methods:
        cells = []
        for case in CASES:
            r = lookup[case, name, 200]
            cells.append(f"{float(r['excess_ce']):.5f} ± {float(r['excess_ce_se']):.5f}")
        lines.append('| '+LABELS[name]+' | '+' | '.join(cells)+' |')
    lines += ['', '## Scheduled KL plus averaging: paired comparisons at generation 200', '',
              'Differences are proposed method minus comparator; negative favors the proposal. '
              'SEs are computed across paired independent trajectories.', '',
              '| Condition | Minus full history | Minus constant KL | Minus constant KL + averaging |',
              '|---|---:|---:|---:|']
    pair_lookup = {(r['case'], r['method'], r['baseline'], int(r['generation'])): r for r in pairs}
    for case, label in zip(CASES, labels):
        cells = []
        for baseline in ('unfiltered_history', 'kl_constant'):
            r = pair_lookup[case, 'kl_scheduled_average', baseline, 200]
            cells.append(f"{float(r['difference']):+.6f} ± {float(r['paired_se']):.6f}")
        _, results = read_result(root/case)
        diff, se = mean_se(results['kl_scheduled_average']['excess_ce'][-1]-results['kl_constant_average']['excess_ce'][-1])
        cells.append(f'{diff:+.6f} ± {se:.6f}')
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines += ['', '![KL comparison](kl_comparison.png)', '',
              '![Later generations](kl_after_generation_50.png)', '',
              '![Plain gradient comparison](gradient_comparison.png)', '',
              '## Variance diagnostics', '',
              'Conditional label variance is $\mathbb{E}_X[p_n(X)(1-p_n(X))]$, '
              'computed by Gaussian quadrature. Lower is not necessarily better. '
              'Prediction variance is $\mathbb{E}_X[\operatorname{Var}_{s}(p_{n,s}(X))]$ '
              'after aligning true teacher directions, on 1,024 common independent '
              'Gaussian inputs. Its bands are ±1 delete-one-run jackknife SE. '
              'Alignment uses simulator truth only for evaluation.', '',
              '![Prediction variance](prediction_variance.png)', '',
              '![Conditional label variance](conditional_variance.png)', '']
    if robust:
        final = [r for r in robust if int(r['generation']) == 200]
        lines += ['## Hidden-mixture transfer tests', '',
                  'Fresh inputs only; 50 independent test trajectories per condition; seed 40000. '
                  'Rules are transferred unchanged from 20%-real validation. All control '
                  'recursions are rerun with the matching mixture and seed. The zero-real '
                  'case tests whether a method merely reduces variance or shrinkage bias '
                  'without obtaining any new truth information.', '',
                  '| Condition | Scheduled KL + average | Constant KL + average | Full history | Real-only oracle |',
                  '|---|---:|---:|---:|---:|']
        for case in sorted({r['case'] for r in final}):
            cells = []
            for name in ('kl_scheduled_average', 'kl_constant_average', 'unfiltered_history', 'oracle_real'):
                r = next(r for r in final if r['case'] == case and r['method'] == name)
                cells.append(f"{float(r['excess_ce']):.5f} ± {float(r['excess_ce_se']):.5f}")
            lines.append('| '+case+' | '+' | '.join(cells)+' |')
        lines += ['', '![Transfer tests](robustness.png)', '']
    checks = sum(m['independent_saved_update_checks'] for m in metadata.values())
    lines += ['## Verification and limits', '',
              f'{checks:,} primary saved updates were independently reconstructed from '
              'their arrival batches: exact gradient steps or original KL-objective '
              'stationarity checks, plus step KL and arithmetic-average checks. Unit '
              'tests verify exact agreement with the original constant-KL simulator, '
              'unchanged training under evaluation/averaging changes, and horizon prefixes.', '',
              'These are finite-horizon results in a stationary, correctly specified logistic '
              'simulator. Fixed ridge can introduce bias. Scheduled rules may learn too slowly '
              'when the hidden fresh fraction is small. Averaging correlated models can retain '
              'early bias. Gains do not establish convergence or guarantees for language models. '
              'The constant and scheduled families have equal candidate counts, but different '
              'grids; tuning uncertainty is not included in test SEs. Averaging is not '
              'independently retuned. No empirical variance reduction alone proves better risk.', '']
    (root/'RESULTS.md').write_text('\n'.join(lines))
