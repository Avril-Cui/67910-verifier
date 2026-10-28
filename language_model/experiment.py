import argparse
from pathlib import Path

import numpy as np

from .common import check_data, config, digest, generation_count, read, source_hash, write


def cv_tasks(c):
    return [dict(id=f'cv_f{fold}_l{index:02d}', stage='cv', fold=fold,
                 seed=c['cv_seeds'][fold], method='mixed', strength=strength)
            for index, strength in enumerate(c['lambdas']) for fold in range(c['folds'])]


def completed(c, task, root):
    path = root / task['id'] / 'done.json'
    if not path.exists():
        raise ValueError(f'Incomplete run: {path.parent}')
    saved, info = read(path), read(path.parent / 'run.json')
    if saved['task'] != task or info['task'] != task or info['config'] != c:
        raise ValueError(f'Run inputs differ: {path}')
    expected = digest(dict(config=c, data=info['data'], task=task, code=source_hash()))
    if saved['signature'] != expected or info['signature'] != expected:
        raise ValueError(f'Run source/data signature differs: {path}')
    history = saved['history']
    if [r['generation'] for r in history] != list(range(generation_count(c, task['stage']) + 1)):
        raise ValueError(f'Incomplete generations: {path}')
    if not np.all(np.isfinite([r['nll'] for r in history])):
        raise ValueError(f'Invalid held-out scores: {path}')
    return history, digest(info['data'])


def select(c, jobs, root):
    if jobs != cv_tasks(c):
        raise ValueError('Selection requires every configured lambda and fold exactly once.')
    grouped = {strength: [] for strength in c['lambdas']}
    datasets = set()
    for task in jobs:
        history, data_signature = completed(c, task, root)
        datasets.add(data_signature)
        grouped[task['strength']].append(history[-1]['nll'])
    if len(datasets) != 1:
        raise ValueError('CV runs used different prepared datasets.')
    scores = [dict(strength=s, fold_nll=values, mean_nll=float(np.mean(values)))
              for s, values in grouped.items()]
    best = min(scores, key=lambda row: (row['mean_nll'], row['strength']))['strength']
    return dict(strength=best, criterion=f'Mean held-out NLL at generation {generation_count(c, "cv")}',
                selection_generations=generation_count(c, 'cv'), final_generations=c['generations'],
                scores=scores, data_signature=next(iter(datasets)),
                boundary=best in (min(c['lambdas']), max(c['lambdas'])))


def final_tasks(c, strength):
    methods = [('unregularized', 'mixed', 0.0), ('proposed', 'mixed', strength),
               ('fresh_only', 'fresh_only', 0.0)]
    return [dict(id=f'test_{label}_s{seed}', stage='test', seed=seed, method=method,
                 strength=value, label=label)
            for seed in c['test_seeds'] for label, method, value in methods]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('pilot', 'plan', 'status', 'select', 'plot-cv', 'plot'))
    parser.add_argument('--config', default='language_model/config.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--data')
    parser.add_argument('--stage', choices=('cv', 'test'), default='cv')
    args = parser.parse_args()
    c, root = config(args.config), Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    header = dict(config_hash=digest(c), source_hash=source_hash())
    if args.command in ('pilot', 'plan'):
        if args.data:
            check_data(c, args.data)
        tasks = cv_tasks(c)
        if args.command == 'pilot':
            tasks = [t for t in tasks if t['fold'] == args.fold and t['strength'] in (0.0, 1.0)]
            if len(tasks) != 2 or {t['strength'] for t in tasks} != {0.0, 1.0}:
                raise ValueError('Pilot requires lambda 0 and 1 in the config and a valid fold.')
            header['scope'] = 'pilot'
        if (root / 'cv_tasks.json').exists():
            existing = read(root / 'cv_tasks.json')
            if existing != dict(**header, tasks=tasks):
                raise ValueError('A different task list already exists. Use a new output directory.')
        write(root / 'cv_tasks.json', dict(**header, tasks=tasks))
        print(f'{len(tasks)} {"pilot" if args.command == "pilot" else "CV"} tasks: array indices 0-{len(tasks) - 1}')
        if args.command == 'pilot':
            for index, task in enumerate(tasks):
                print(f'  {index}: {task["id"]}, lambda={task["strength"]:g}, fold={task["fold"]}')
    elif args.command == 'status':
        plan = read(root / f'{args.stage}_tasks.json')
        if any(plan[k] != v for k, v in header.items()):
            raise ValueError('Task list is stale.')
        count = 0
        for index, task in enumerate(plan['tasks']):
            folder = root / task['id']
            if (folder / 'done.json').exists():
                completed(c, task, root)
                state = 'complete'
                count += 1
            else:
                generations = sorted(folder.glob('g[0-9][0-9]/metrics.json'))
                state = f'last evaluated {generations[-1].parent.name}' if generations else 'no evaluated generation'
            print(f'{index:>2}: {task["id"]:<28} {state}')
        print(f'{count}/{len(plan["tasks"])} trajectories complete; use squeue for scheduler state.')
    elif args.command in ('select', 'plot-cv'):
        plan = read(root / 'cv_tasks.json')
        if plan.get('scope') == 'pilot':
            raise ValueError('This is a two-run pilot, not full CV. Use a separate output directory for CV.')
        if any(plan[k] != v for k, v in header.items()):
            raise ValueError('CV plan is stale.')
        result = select(c, plan['tasks'], root)
        if args.command == 'plot-cv':
            values, styles = {}, {}
            colors = ['#D66545', '#168A80', '#407BA7', '#B68936', '#7D8793']
            for index, strength in enumerate(c['lambdas']):
                key = 'proposed' if strength == result['strength'] else f'lambda_{strength:g}'
                values[key] = []
                name = rf'$\lambda={strength:g}$' + (' (selected)' if key == 'proposed' else '')
                styles[key] = (name, '#6654A3' if key == 'proposed' else colors[index % len(colors)], '-')
            for task in plan['tasks']:
                history, _ = completed(c, task, root)
                key = 'proposed' if task['strength'] == result['strength'] else f'lambda_{task["strength"]:g}'
                values[key].append([r['nll'] for r in history])
            render(c, root, values, result['strength'], validation=True, styles=styles)
            return
        write(root / 'selection.json', dict(**header, **result))
        tasks = final_tasks(c, result['strength'])
        write(root / 'test_tasks.json', dict(**header, tasks=tasks))
        print(f'Selected constant lambda={result["strength"]}; {len(tasks)} final tasks.')
        if result['boundary']:
            print('Grid boundary selected. Inspect CV scores before claiming the optimum is bracketed.')
    else:
        plot(c, root)


def plot(c, root):
    plan = read(root / 'test_tasks.json')
    if plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash():
        raise ValueError('Final task list is stale.')
    selection = read(root / 'selection.json')
    if selection['config_hash'] != digest(c) or selection['source_hash'] != source_hash():
        raise ValueError('Selection is stale.')
    if plan['tasks'] != final_tasks(c, selection['strength']):
        raise ValueError('Final task list does not match selected lambda and configured seeds.')
    values, datasets = {}, set()
    for task in plan['tasks']:
        history, data_signature = completed(c, task, root)
        datasets.add(data_signature)
        values.setdefault(task['label'], []).append([r['nll'] for r in history])
    if datasets != {selection['data_signature']}:
        raise ValueError('Final runs must use the same prepared dataset as CV.')
    render(c, root, values, selection['strength'])


def render(c, root, values, strength, validation=False, styles=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if styles is None:
        styles = {'fresh_only': ('Fresh-only (reset)', '#168A80', '--'),
                  'unregularized': ('Unregularized', '#D66545', '-'),
                  'proposed': (rf'KL anchoring ($\lambda={strength:g}$)', '#6654A3', '-')}
    plt.rcParams.update({'font.family': 'serif', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    rounds = generation_count(c, 'cv' if validation else 'test')
    summaries = {'selected_lambda': strength, 'stage': 'validation' if validation else 'test',
                 'generations': rounds, 'selection_generations': generation_count(c, 'cv'),
                 'config_hash': digest(c), 'source_hash': source_hash()}
    for label, (name, color, line) in styles.items():
        if label not in values:
            continue
        nll = np.asarray(values[label])
        count = c['folds'] if validation else len(c['test_seeds'])
        if nll.shape != (count, rounds + 1):
            raise ValueError(f'Missing or incompatible trajectories: {label}')
        for ax, array in zip(axes, (nll, np.exp(nll))):
            mean = array.mean(0)
            se = array.std(0, ddof=1) / np.sqrt(len(array)) if len(array) > 1 else np.zeros_like(mean)
            ax.plot(mean, color=color, ls=line, label=name, linewidth=2.1, marker='o', markersize=3)
            if not validation:
                ax.fill_between(np.arange(len(mean)), mean - se, mean + se, color=color, alpha=.14)
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(range(rounds + 1))
            ax.grid(alpha=.2)
        summaries[label] = {'mean_nll': nll.mean(0).tolist(),
                            'final_nll': float(nll[:, -1].mean()),
                            'final_nll_se': float(nll[:, -1].std(ddof=1) / np.sqrt(len(nll)))
                            if not validation and len(nll) > 1 else None}
    initial = np.asarray(values['unregularized'] if 'unregularized' in values else values['proposed'])[:, 0]
    for ax, value in zip(axes, (initial.mean(), np.exp(initial).mean())):
        ax.axhline(value, color='#7D8793', ls=':', label='Generation 0 (frozen)')
    stage = 'Validation' if validation else 'Test'
    axes[0].set_ylabel(f'{stage} cross-entropy (nats/token)')
    axes[1].set_ylabel(f'{stage} perplexity')
    protocol = 'Reset to pretrained' if c.get('student_initialization', 'previous') == 'pretrained' else 'Warm start'
    details = (f'{c["folds"]}-fold CV mean; selection at generation {generation_count(c, "cv")}'
               if validation else f'Lambda selected at generation {generation_count(c, "cv")} | '
               f'{len(c["test_seeds"])} seeds | bands = ±1 SE')
    fig.suptitle(f'OPT-125M on WikiText-103 | {protocol}\n{details}', fontsize=11)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3 if validation else 2, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, .11 if validation and len(handles) <= 3 else .17, 1, .9))
    prefix = 'cv_' if validation else ''
    fig.savefig(root / f'{prefix}comparison.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    if 'unregularized' in values:
        paired = np.asarray(values['proposed'])[:, -1] - np.asarray(values['unregularized'])[:, -1]
        summaries['paired_proposed_minus_unregularized'] = {
            'mean': float(paired.mean()),
            'se': float(paired.std(ddof=1) / np.sqrt(len(paired))) if not validation and len(paired) > 1 else None}
    write(root / f'{prefix}summary.json', summaries)
    print(f'Wrote {root / (prefix + "comparison.png")}')


if __name__ == '__main__':
    main()
