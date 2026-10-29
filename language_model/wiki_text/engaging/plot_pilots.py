import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description='Plot completed paired CV pilots without changing training inputs.')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--strength', type=float, default=1.0)
    args = parser.parse_args()
    if not np.isfinite(args.strength) or args.strength <= 0:
        parser.error('--strength must be positive and finite')
    plan = read(args.out / 'cv_tasks.json')
    runs, infos = [], []

    # Read completed pilot scores; no training or model loading.
    for strength in (0.0, args.strength):
        tasks = [t for t in plan['tasks'] if t['fold'] == args.fold and t['strength'] == strength]
        if len(tasks) != 1:
            raise SystemExit(f'Expected one CV task for fold {args.fold}, lambda {strength:g}.')
        task = tasks[0]
        folder = args.out / task['id']
        if not (folder / 'done.json').exists():
            raise SystemExit(f'Pilot is not complete: {folder / "done.json"}')
        saved, info = read(folder / 'done.json'), read(folder / 'run.json')
        if saved['task'] != task or info['task'] != task or saved['signature'] != info['signature']:
            raise SystemExit(f'Inconsistent saved pilot: {folder}')
        history = saved['history']
        generations = list(range(info['config']['generations'] + 1))
        if [row['generation'] for row in history] != generations:
            raise SystemExit(f'Incomplete generation history: {folder}')
        nll = np.asarray([row['nll'] for row in history], dtype=float)
        if not np.all(np.isfinite(nll)) or not np.all(np.isfinite(np.exp(nll))):
            raise SystemExit(f'Invalid validation scores: {folder}')
        runs.append((task, generations, nll))
        infos.append(info)
    if (infos[0]['config'] != infos[1]['config'] or infos[0]['data'] != infos[1]['data']
            or runs[0][0]['seed'] != runs[1][0]['seed']):
        raise SystemExit('Pilots must share configuration, prepared data, fold, and seed.')

    # Match the paper figures, with no uncertainty band for a single paired seed.
    style = {'font.family': 'serif', 'font.size': 11,
             'axes.spines.top': False, 'axes.spines.right': False,
             'axes.labelcolor': '#303744', 'xtick.color': '#505866',
             'ytick.color': '#505866', 'savefig.facecolor': 'white'}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        labels = ['Unregularized', rf'KL anchoring ($\lambda={args.strength:g}$)']
        colors = ['#D66545', '#6654A3']
        for (_, generations, nll), label, color in zip(runs, labels, colors):
            for ax, scores in zip(axes, (nll, np.exp(nll))):
                ax.plot(generations, scores, label=label, color=color,
                        linewidth=2.2, marker='o', markersize=4)
        for ax, value in zip(axes, (runs[0][2][0], np.exp(runs[0][2][0]))):
            ax.axhline(value, color='#7D8793', linestyle=':', linewidth=1.5,
                       label='Generation 0 (frozen)')
        axes[0].set_ylabel('Validation cross-entropy (nats/token)')
        axes[1].set_ylabel('Validation perplexity')
        for ax in axes:
            ax.set_xlabel('Generation $n$')
            ax.set_xticks(runs[0][1])
            ax.grid(alpha=.18)
        c = infos[0]['config']
        protocol = 'Reset to pretrained' if c.get('student_initialization', 'previous') == 'pretrained' else 'Warm start'
        fig.suptitle(f'OPT-125M on WikiText-103 | {protocol}\n'
                     f'CV fold {args.fold}, one paired seed | {c["epochs"]} passes/update', fontsize=11)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, loc='lower center', ncol=3, frameon=False, fontsize=10)
        fig.tight_layout(rect=(0, .09, 1, .93))
        output = args.out / f'pilot_fold{args.fold}_lambda{args.strength:g}.png'
        fig.savefig(output, dpi=300, bbox_inches='tight', metadata={
            'Description': 'Single-fold pilot validation scores; lower is better. No uncertainty estimate.',
            'Source': ', '.join(task['id'] for task, _, _ in runs)})
        plt.close(fig)
    print(f'Wrote {output}')
    for (task, _, nll), label in zip(runs, labels):
        print(f'{task["id"]}: final validation NLL={nll[-1]:.5f}, perplexity={np.exp(nll[-1]):.3f}')
    print(f'Final KL minus baseline NLL: {runs[1][2][-1] - runs[0][2][-1]:+.5f}')


if __name__ == '__main__':
    main()
