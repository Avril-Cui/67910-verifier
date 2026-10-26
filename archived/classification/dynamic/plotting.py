"""Standalone scientific figures from saved curves, without rerunning learners."""
import csv
from pathlib import Path
import numpy as np

COLORS = dict(filter_frozen='#16a579', filter_ema='#9363bd', filter_gated='#d54e4e',
              unfiltered_split='#287bd1', unfiltered_full='#17446d',
              frozen_full='#909090', frozen_split='#b0b0b0', oracle_real='#252525')
LABELS = dict(filter_frozen='KL: frozen reference', filter_ema='KL: EMA reference',
              filter_gated='KL: gated EMA reference', unfiltered_split='unfiltered (160 initial fit)',
              unfiltered_full='unfiltered (all 200 initial fit)', frozen_full='frozen initial (200)',
              frozen_split='frozen initial (160)', oracle_real='real-only oracle')
CASES = ('fixed_balanced', 'fresh_balanced', 'fixed_minority_0.1', 'fresh_minority_0.1')


def plot_results(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
    root = Path(root)
    data = {}
    for case in CASES:
        with (root/case/'curves.csv').open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            key = (case, row['method'], row['metric'])
            data.setdefault(key, []).append([float(row[k]) for k in ('generation', 'mean', 'se')])
    def draw(ax, case, method, metric, label=None, dashed=False, band=True):
        values = data.get((case, method, metric))
        if values is None:
            return
        a = np.asarray(values)
        color = COLORS.get(method, COLORS.get(method.replace('random_', 'filter_'), '#888888'))
        style = '--' if dashed else (':' if method in ('oracle_real', 'frozen_full', 'frozen_split') else '-')
        ax.plot(a[:,0], a[:,1], color=color, ls=style, lw=1.8,
                label=label or LABELS.get(method, method))
        if band:
            ax.fill_between(a[:,0], a[:,1]-a[:,2], a[:,1]+a[:,2], color=color, alpha=.09)
    def decorate(ax, case, ylabel):
        ax.set_title(('Fixed inputs' if case.startswith('fixed') else 'Fresh inputs')
                     + (' | 50% positive' if 'balanced' in case else ' | 10% positive'))
        ax.set_xlabel('generation $n$')
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.22)
    def finish(fig, axes, filename, title):
        fig.suptitle(title, fontsize=12, y=.99)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0,.12,1,.96))
        fig.savefig(root/filename, dpi=170)
        plt.close(fig)
    fig, axes = plt.subplots(2,2,figsize=(13,9))
    methods = ['unfiltered_split', 'unfiltered_full', 'filter_frozen', 'filter_ema',
               'filter_gated', 'frozen_full', 'oracle_real']
    for ax, case in zip(axes.flat, CASES):
        for method in methods:
            draw(ax, case, method, 'excess_ce', dashed=method=='unfiltered_full')
        decorate(ax, case, 'excess cross-entropy (nats)')
    finish(fig, axes, 'overview.png',
           'Replenishment: arrivals-only KL selection; protected history; bands = ±1 SE')
    fig, axes = plt.subplots(2,2,figsize=(13,9))
    for ax, case in zip(axes.flat, CASES):
        for p in ('frozen', 'ema', 'gated'):
            draw(ax, case, 'filter_'+p, 'excess_ce')
            draw(ax, case, 'random_'+p, 'excess_ce', label='matched random: '+p, dashed=True)
        decorate(ax, case, 'excess cross-entropy (nats)')
    finish(fig, axes, 'matched_controls.png', 'Each random learner matches its filter’s admissions at every generation')
    fig, axes = plt.subplots(3,4,figsize=(18,10))
    for col, case in enumerate(CASES):
        for row, (metric, label) in enumerate([
                ('admission_rate', 'fraction of arrivals admitted'),
                ('promoted', 'fraction updating reference'),
                ('reference_drift', 'KL(initial reference || current reference)')]):
            ax = axes[row,col]
            for p in ('frozen', 'ema', 'gated'):
                draw(ax, case, 'filter_'+p, metric)
            decorate(ax, case, label)
    finish(fig, axes, 'diagnostics.png', 'Dynamic references: admission, reference updates, and cumulative movement')
    fig, axes = plt.subplots(2,4,figsize=(18,8))
    for col, case in enumerate(CASES):
        for row, (metric, label) in enumerate([('predictive_entropy', 'predictive entropy (nats)'),
                                               ('brier', 'Brier score')]):
            for method in ['unfiltered_split', 'filter_frozen', 'filter_ema', 'filter_gated', 'oracle_real']:
                draw(axes[row,col], case, method, metric)
            decorate(axes[row,col], case, label)
    finish(fig, axes, 'probabilities.png', 'Probability diagnostics; lower entropy is not necessarily an improvement')
    summaries, pairs = [], []
    for case in CASES:
        with (root/case/'summary.csv').open() as f:
            summaries.extend(csv.DictReader(f))
        with (root/case/'paired.csv').open() as f:
            pairs.extend(csv.DictReader(f))
    for filename, rows in [('summary.csv', summaries), ('paired_comparisons.csv', pairs)]:
        with (root/filename).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
