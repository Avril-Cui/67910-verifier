import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Plot completed, matched final seeds without changing training.')
    parser.add_argument('--state', required=True, type=Path)
    args = parser.parse_args()

    # Validate scores against the workflow's frozen training implementation.
    import json
    state = json.loads(args.state.read_text())
    sys.path.insert(0, state['code'])
    from language_model.common import config, digest, read, source_hash, write
    from language_model.experiment import completed, final_tasks
    root = Path(state['phases']['final']['out'])
    c = config(state['phases']['final']['config'])
    plan, selection = read(root / 'test_tasks.json'), read(root / 'selection.json')
    if source_hash() != state['source_hash']:
        raise ValueError('Frozen training source changed.')
    for record in (plan, selection):
        if record['config_hash'] != digest(c) or record['source_hash'] != state['source_hash']:
            raise ValueError('Final inputs differ from the frozen workflow.')
    if plan['tasks'] != final_tasks(c, selection['strength']):
        raise ValueError('Final tasks differ from the selected lambda and configured seeds.')

    labels = ('unregularized', 'proposed', 'fresh_only')
    values = {label: [] for label in labels}
    seeds, included, skipped = [], [], []
    for seed in c['test_seeds']:
        tasks = [task for task in plan['tasks'] if task['seed'] == seed]
        if not all((root / task['id'] / 'done.json').exists() for task in tasks):
            skipped.append(seed)
            continue
        for task in tasks:
            history, dataset = completed(c, task, root)
            if dataset != selection['data_signature']:
                raise ValueError('Final scores and CV use different prepared data.')
            values[task['label']].append([row['nll'] for row in history])
            included.append(task['id'])
        seeds.append(seed)
    if not seeds:
        raise SystemExit('No seed has all three methods complete yet. Leave the jobs running and try later.')
    values = {label: np.asarray(rows) for label, rows in values.items()}
    for label in labels:
        if not np.allclose(values[label][:, 0], values['unregularized'][:, 0], rtol=0, atol=1e-6):
            raise ValueError('Paired methods have different generation-0 scores.')

    # Keep the same paired seeds throughout each curve; save outside final outputs.
    output = root.parent / 'progress'
    output.mkdir(exist_ok=True)
    styles = {
        'unregularized': ('Unregularized', '#D66545', '-'),
        'proposed': (rf'KL anchoring ($\lambda={selection["strength"]:g}$)', '#6654A3', '-'),
        'fresh_only': ('Fresh-only (reset)', '#168A80', '--'),
    }
    summaries = {}
    x = np.arange(c['generations'] + 1)
    style = {'font.family': 'serif', 'font.size': 11,
             'axes.spines.top': False, 'axes.spines.right': False,
             'axes.labelcolor': '#303744', 'xtick.color': '#505866', 'ytick.color': '#505866'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
        for label, (name, color, line) in styles.items():
            nll = values[label]
            for ax, array in zip(axes, (nll, np.exp(nll))):
                mean = array.mean(0)
                ax.plot(x, mean, label=name, color=color, linestyle=line,
                        linewidth=2.1, marker='o', markersize=3)
                if len(seeds) > 1:
                    se = array.std(0, ddof=1) / np.sqrt(len(seeds))
                    ax.fill_between(x, mean - se, mean + se, color=color, alpha=.14)
            summaries[label] = {'mean_nll': nll.mean(0).tolist(),
                                'final_nll': float(nll[:, -1].mean())}
        initial = values['unregularized'][:, 0]
        for ax, value in zip(axes, (initial.mean(), np.exp(initial).mean())):
            ax.axhline(value, color='#7D8793', linestyle=':', label='Generation 0 (frozen)')
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(x)
            ax.grid(alpha=.18)
        axes[0].set_ylabel('Test cross-entropy (nats/token)')
        axes[1].set_ylabel('Test perplexity')
        uncertainty = 'bands = ±1 SE' if len(seeds) > 1 else 'no uncertainty estimate'
        fig.suptitle(f'OPT-125M on WikiText-103 | Interim results\n'
                     f'{len(seeds)}/{len(c["test_seeds"])} matched seeds complete | {uncertainty}', fontsize=11)
        handles, names = axes[0].get_legend_handles_labels()
        fig.legend(handles, names, loc='lower center', ncol=2, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, .16, 1, .9))
        temporary = output / 'comparison.tmp.png'
        fig.savefig(temporary, dpi=300, bbox_inches='tight', facecolor='white')
        temporary.replace(output / 'comparison.png')
        plt.close(fig)
    write(output / 'summary.json', dict(interim=True, selected_lambda=selection['strength'],
          generations=c['generations'], paired_seeds=seeds, skipped_seeds=skipped,
          included_tasks=included, config_hash=digest(c), source_hash=state['source_hash'],
          results=summaries))
    print(f'Included matched seeds: {seeds}; not yet complete: {skipped}')
    for label, summary in summaries.items():
        print(f'{label}: generation {c["generations"]} mean test NLL={summary["final_nll"]:.5f}')
    print(f'Interim PNG: {output / "comparison.png"}')


if __name__ == '__main__':
    main()
