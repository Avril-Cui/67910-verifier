"""Summarize the predeclared ablations, including unsuccessful averaging."""
import argparse
import csv
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
from pathlib import Path
import numpy as np
from classification.method2.long_horizon import CASES
from classification.method2.run import mean_se, write_csv
from classification.method2.annealing.plotting import read_result


def plot_transfer(root, manifests):
    """Highlight the scheduled rule itself separately from its averaging ablation."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fractions = sorted({json.loads(p.read_text())['signature']['config']['real_fraction'] for p in manifests})
    fig, axes = plt.subplots(2, len(fractions), figsize=(5*len(fractions), 9), squeeze=False)
    styles = [('kl_constant', 'constant KL (transferred)', '#d44f59'),
              ('kl_scheduled', 'scheduled KL (transferred)', '#8254ad'),
              ('unfiltered_history', 'unregularized: full history', '#287bd1'),
              ('oracle_real', 'real-only oracle', '#252525')]
    for manifest in manifests:
        meta, result = read_result(manifest.parent)
        c = meta['signature']['config']
        ax = axes[0 if c['prevalence'] == .5 else 1, fractions.index(c['real_fraction'])]
        for name, label, color in styles:
            values = result[name]['excess_ce']
            mean = values.mean(axis=1); se = values.std(axis=1, ddof=1)/np.sqrt(values.shape[1])
            g = np.arange(1, len(mean)+1)
            ax.plot(g, mean, color=color, label=label, lw=1.8, ls=':' if name == 'oracle_real' else '-')
            ax.fill_between(g, np.maximum(0, mean-se), mean+se, color=color, alpha=.10)
        ax.set_title(f'{100*c["prevalence"]:g}% positive | {100*c["real_fraction"]:g}% real (hidden)')
        ax.set_xlabel('generation $n$'); ax.set_ylabel('excess cross-entropy (nats)')
        ax.spines[['top', 'right']].set_visible(False); ax.grid(alpha=.2)
    h, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, labels, loc='lower center', ncol=2, frameon=False)
    fig.suptitle('Fresh-input transfer: scheduled KL without averaging\nChoices frozen from 20%-real validation; 50 trajectories; bands = ±1 SE')
    fig.tight_layout(rect=(0, .12, 1, .94))
    fig.savefig(root/'robustness_scheduled_kl.png', dpi=170); plt.close(fig)


def findings(root):
    root = Path(root)
    rows = []; paired = []; raw = {}; metadata = {}
    labels = ('Fixed / 50%', 'Fresh / 50%', 'Fixed / 10%', 'Fresh / 10%')
    for case in CASES:
        meta, result = read_result(root/case)
        raw[case], metadata[case] = result, meta
        source = Path(meta['signature']['source'])/case/'replenish'
        with np.load(source/'trajectories.npz') as old:
            result['original_kl10'] = {'excess_ce': old['arrivals_previous__excess_ce']}
        for name, metrics in result.items():
            mean, se = mean_se(metrics['excess_ce'][-1])
            rows.append(dict(case=case, method=name, generation=200, mean=mean, se=se))
        for baseline in ('unfiltered_history', 'original_kl10', 'kl_constant', 'kl_scheduled_average'):
            a = result['kl_scheduled']['excess_ce'][-1]
            b = result[baseline]['excess_ce'][-1]
            difference, se = mean_se(a-b)
            paired.append(dict(case=case, method='kl_scheduled', baseline=baseline,
                               difference=difference, paired_se=se, reduction_percent=100*(1-a.mean()/b.mean())))
    write_csv(root/'scheduled_kl_comparisons.csv', paired)
    lines = ['# What improved in replenishment?', '',
             '**Scheduled KL without averaging is the most consistently useful KL '
             'variant in these tests. Early arithmetic averaging made the 200-generation '
             'result worse.** This is a finding from the predeclared ablation, rather '
             'than a claim that the entire proposed combination succeeded.', '',
             '## Primary test at generation 200', '',
             '200 independent paired test trajectories per condition; entries are '
             'mean excess cross-entropy. Schedule parameters were selected using '
             'independent validation. The selected schedule starts at lambda 10, '
             'has exponent 0.6, and scale 20 in all four conditions. The retuned '
             'constant-KL comparison uses lambda 30 in all four conditions. The '
             'original study used lambda 10 selected at a shorter horizon.', '',
             '| Condition | Full history | Original KL, λ=10 | Retuned constant KL, λ=30 | Scheduled KL | Scheduled KL + average | Reduction vs full history |',
             '|---|---:|---:|---:|---:|---:|---:|']
    lookup = {(r['case'], r['method']): r for r in rows}
    for case, label in zip(CASES, labels):
        names = ('unfiltered_history', 'original_kl10', 'kl_constant', 'kl_scheduled', 'kl_scheduled_average')
        values = [lookup[case, name]['mean'] for name in names]
        lines.append('| '+label+' | '+' | '.join(f'{v:.5f}' for v in values)+f' | {100*(1-values[3]/values[0]):.1f}% |')
    lines += ['', '## Is the schedule helping beyond retuning a constant?', '',
              'Paired differences are scheduled KL minus retuned constant KL, mean ±1 '
              'paired SE. Negative favors scheduling. Both families received six '
              'validation candidates, though their grids differ.', '',
              '| Condition | Paired difference | Relative reduction |', '|---|---:|---:|']
    for case, label in zip(CASES, labels):
        r = next(r for r in paired if r['case'] == case and r['baseline'] == 'kl_constant')
        lines.append(f"| {label} | {r['difference']:+.6f} ± {r['paired_se']:.6f} | {r['reduction_percent']:.1f}% |")
    lines += ['', '![KL methods](kl_comparison.png)', '',
              '## What did not work?', '',
              'Averaging parameters from generation 20 increases final loss for both '
              'constant and scheduled KL. The earlier, less accurate models remain '
              'in the average; these correlated trajectory errors do not disappear '
              'just because parameters are averaged. This interpretation should not '
              'be confused with a proof of a particular bias/variance decomposition. '
              'It also does not contradict asymptotic averaging results. A later '
              'predeclared burn-in or longer horizon is a future experiment, not '
              'something selected using these test outcomes.', '',
              'Decreasing plain-gradient steps perform well in the balanced cases, '
              'but are weaker in the minority cases. The full comparison is shown '
              'below; KL is therefore not the sole way to improve the balanced setting.', '',
              '![Gradient controls](gradient_comparison.png)', '',
              '## Variance and late learning', '',
              '![Prediction variance](prediction_variance.png)', '',
              'The plotted variance is variation in learned probabilities across '
              'teacher-aligned independent runs. It is different from the conditional '
              'Bernoulli variance. Both diagnostics, checkpoint metrics, and late-window '
              'paired changes are included in [the full report](RESULTS.md).', '']
    robust_folders = sorted((root/'robustness').glob('*/run.json'))
    if robust_folders:
        plot_transfer(root, robust_folders)
        lines += ['## Does this require knowing the mixture fraction?', '',
                  'No mixture ratio enters any learner. Additional fresh-input tests '
                  'transfer the 20%-real settings unchanged, using 50 independent '
                  'trajectories per condition. The ratios below are simulator settings '
                  'used only to construct and evaluate the experiment.', '',
                  '| Positive prevalence | Hidden real fraction | Scheduled KL | Retuned constant KL (transferred) | Full history | Real-only oracle |',
                  '|---|---:|---:|---:|---:|---:|']
        for manifest in robust_folders:
            meta, result = read_result(manifest.parent)
            c = meta['signature']['config']
            values = [result[name]['excess_ce'][-1].mean() for name in
                      ('kl_scheduled', 'kl_constant', 'unfiltered_history', 'oracle_real')]
            lines.append(f"| {100*c['prevalence']:g}% | {100*c['real_fraction']:g}% | "+' | '.join(f'{v:.5f}' for v in values)+' |')
        lines += ['', 'The zero-fresh case contains no new real-distribution information. '
                  'Its real-only oracle is the frozen initial model. Any fluctuation '
                  'or occasional improvement there can arise from sampling or '
                  'regularization, and does not demonstrate learning from synthetic '
                  'labels alone.', '', '![Transfer tests](robustness_scheduled_kl.png)', '']
    lines += ['## Scope', '',
              'The original code and results remain intact. All new learners train on '
              'current arrivals only, carrying past information through parameters; '
              'the unfiltered full-history baseline stores all previous rows. The '
              'retuned constant-KL comparison is the control that isolates the '
              'schedule from this data-memory difference. No correct-label verifier, '
              'source detector, mixture-ratio estimate, or within-run test feedback '
              'is used. Fixed ridge and finite horizons remain limitations.', '',
              '[Protocol and literature](../../LITERATURE_PLAN.md) · '
              '[Detailed results](RESULTS.md) · [Reproduction instructions](../README.md)', '']
    (root/'FINDINGS.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent/'results')
    findings(parser.parse_args().root)
