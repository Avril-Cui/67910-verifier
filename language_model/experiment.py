import argparse
from pathlib import Path

import numpy as np

from .common import config, digest, read, source_hash, write


def cv_tasks(c):
    return [dict(id=f'cv_f{fold}_l{index:02d}', stage='cv', fold=fold,
                 seed=c['cv_seeds'][fold], method='mixed', strength=strength)
            for index, strength in enumerate(c['lambdas']) for fold in range(c['folds'])]


def select(c, jobs, root):
    grouped = {strength: [] for strength in c['lambdas']}
    data_signature = None
    for task in jobs:
        path = root / task['id'] / 'done.json'
        if not path.exists():
            raise ValueError(f'Incomplete CV run: {path.parent}')
        saved = read(path)
        info = read(path.parent / 'run.json')
        if saved['task'] != task or info['config'] != c:
            raise ValueError(f'CV inputs differ: {path}')
        current_data = digest(info['data'])
        if data_signature is not None and current_data != data_signature:
            raise ValueError('CV runs used different prepared datasets.')
        data_signature = current_data
        expected = digest(dict(config=c, data=info['data'], task=task, code=source_hash()))
        if saved['signature'] != expected or info['signature'] != expected:
            raise ValueError(f'CV source/data signature differs: {path}')
        history = saved['history']
        if [r['generation'] for r in history] != list(range(c['generations'] + 1)):
            raise ValueError(f'Incomplete generations: {path}')
        grouped[task['strength']].append(history[-1]['nll'])
    scores = [dict(strength=s, fold_nll=values, mean_nll=float(np.mean(values)))
              for s, values in grouped.items()]
    best = min(scores, key=lambda row: (row['mean_nll'], row['strength']))['strength']
    return dict(strength=best, criterion='Mean held-out NLL at generation 8 (or configured final generation)',
                scores=scores, boundary=best in (min(c['lambdas']), max(c['lambdas'])))


def final_tasks(c, strength):
    methods = [('unregularized', 'mixed', 0.0), ('proposed', 'mixed', strength),
               ('fresh_only', 'fresh_only', 0.0)]
    return [dict(id=f'test_{label}_s{seed}', stage='test', seed=seed, method=method,
                 strength=value, label=label)
            for seed in c['test_seeds'] for label, method, value in methods]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('plan', 'select', 'plot'))
    parser.add_argument('--config', default='language_model/config.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    c, root = config(args.config), Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    header = dict(config_hash=digest(c), source_hash=source_hash())
    if args.command == 'plan':
        tasks = cv_tasks(c)
        write(root / 'cv_tasks.json', dict(**header, tasks=tasks))
        print(f'{len(tasks)} CV tasks: array indices 0-{len(tasks) - 1}')
    elif args.command == 'select':
        plan = read(root / 'cv_tasks.json')
        if any(plan[k] != v for k, v in header.items()):
            raise ValueError('CV plan is stale.')
        result = select(c, plan['tasks'], root)
        write(root / 'selection.json', dict(**header, **result))
        tasks = final_tasks(c, result['strength'])
        write(root / 'test_tasks.json', dict(**header, tasks=tasks))
        print(f'Selected constant lambda={result["strength"]}; {len(tasks)} final tasks.')
        if result['boundary']:
            print('Grid boundary selected. Inspect CV scores before claiming the optimum is bracketed.')
    else:
        plot(c, root)


def plot(c, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plan = read(root / 'test_tasks.json')
    if plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash():
        raise ValueError('Final task list is stale.')
    values = {}
    for task in plan['tasks']:
        saved = read(root / task['id'] / 'done.json')
        if saved['task'] != task or len(saved['history']) != c['generations'] + 1:
            raise ValueError(f'Invalid final run: {task["id"]}')
        values.setdefault(task['label'], []).append([r['nll'] for r in saved['history']])
    styles = {'fresh_only': ('Fresh-only (reset)', '#168A80', '--'),
              'unregularized': ('Unregularized', '#D66545', '-'),
              'proposed': ('Proposed (constant KL)', '#6654A3', '-')}
    plt.rcParams.update({'font.family': 'serif', 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    summaries = {}
    for label, (name, color, line) in styles.items():
        nll = np.asarray(values[label])
        if len(nll) != len(c['test_seeds']):
            raise ValueError('Missing final trajectories.')
        for ax, array in zip(axes, (nll, np.exp(nll))):
            mean = array.mean(0)
            se = array.std(0, ddof=1) / np.sqrt(len(array)) if len(array) > 1 else np.zeros_like(mean)
            ax.plot(mean, color=color, ls=line, label=name)
            ax.fill_between(np.arange(len(mean)), mean - se, mean + se, color=color, alpha=.14)
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(range(c['generations'] + 1))
            ax.grid(alpha=.2)
        summaries[label] = {'final_nll': float(nll[:, -1].mean()),
                            'final_nll_se': float(nll[:, -1].std(ddof=1) / np.sqrt(len(nll))) if len(nll) > 1 else None}
    initial = np.asarray(values['unregularized'])[:, 0]
    for ax, value in zip(axes, (initial.mean(), np.exp(initial).mean())):
        ax.axhline(value, color='#7D8793', ls=':', label='Frozen initialization')
    axes[0].set_ylabel('Test cross-entropy (nats/token)')
    axes[1].set_ylabel('Test perplexity')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .16, 1, 1))
    fig.savefig(root / 'comparison.png', dpi=240)
    plt.close(fig)
    paired = np.asarray(values['proposed'])[:, -1] - np.asarray(values['unregularized'])[:, -1]
    summaries['paired_proposed_minus_unregularized'] = {
        'mean': float(paired.mean()),
        'se': float(paired.std(ddof=1) / np.sqrt(len(paired))) if len(paired) > 1 else None}
    write(root / 'summary.json', summaries)
    print(f'Wrote {root / "comparison.png"}')


if __name__ == '__main__':
    main()
