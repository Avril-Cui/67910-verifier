import argparse
import fcntl
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from .common import METHODS, check_data, completed, config, digest, read, source_hash, tasks, write


def plan(c, data, root):
    manifest = check_data(c, data, verify=True)
    value = dict(config_hash=digest(c), source_hash=source_hash(), data_signature=digest(manifest),
                 data=str(data.resolve()), tasks=tasks(c))
    if (root / 'tasks.json').exists():
        if read(root / 'tasks.json') != value:
            raise ValueError('Different inputs already exist here. Use a new output directory.')
    else:
        code = root / 'code/language_model'
        code.mkdir(parents=True, exist_ok=True)
        (code / '__init__.py').write_text('')
        shutil.copytree(Path(__file__).parent, code / 'tinystory',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'), dirs_exist_ok=True)
        write(root / 'config.json', c)
        write(root / 'tasks.json', value)
    print(f'Model fits: one shared generation 0 per seed, then {len(METHODS)} methods × {c["generations"]} updates.')
    for index, task in enumerate(value['tasks']):
        print(f'{index}: {task["id"]}')
    print(f'Frozen training code: {root / "code"}')


def inputs(root):
    c, plan = config(root / 'config.json'), read(root / 'tasks.json')
    if plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash() or plan['tasks'] != tasks(c):
        raise ValueError('Plan and current source differ. Use the frozen code in OUTPUT/code.')
    manifest = read(Path(plan['data']) / 'manifest.json')
    if plan['data_signature'] != digest(manifest):
        raise ValueError('Prepared data differ from the saved plan.')
    return c, plan, manifest


def pending(c, plan, manifest, root):
    missing = []
    for index, task in enumerate(plan['tasks']):
        if (root / task['id'] / 'done.json').exists():
            completed(c, manifest, root, task)
        else:
            missing.append(index)
    return missing


def submit(root):
    c, plan, manifest = inputs(root)
    (root / 'logs').mkdir(exist_ok=True)
    state_path = root / 'jobs.json'
    jobs = read(state_path) if state_path.exists() else []
    for job in jobs:
        result = subprocess.run(['squeue', '-h', '-j', job['job'], '-o', '%i'], capture_output=True, text=True)
        if result.returncode and 'Invalid job id' not in result.stderr:
            raise RuntimeError(result.stderr.strip())
        if result.stdout.strip():
            print(f'Job {job["job"]} is already queued/running. No duplicate submitted.')
            return
    missing = pending(c, plan, manifest, root)
    env = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
    env.update(TS_DATA=plan['data'], TS_OUT=str(root), TS_CONFIG=str(root / 'config.json'),
               TS_CODE=str(root / 'code'), TOKENIZERS_PARALLELISM='false')
    def dispatch(indices=None, dependency=None):
        args = ['sbatch', '--parsable', '--account=mit_general', '--export=ALL',
                f'--chdir={root / "code"}']
        if indices:
            args += [f'--array={",".join(map(str, indices))}%2', f'--output={root}/logs/train-%A_%a.out']
        else:
            args += [f'--output={root}/logs/plot-%j.out']
        if dependency:
            args += [f'--dependency=afterok:{dependency}']
        script = 'run.sbatch' if indices else 'plot.sbatch'
        args += [str(root / 'code/language_model/tinystory/engaging' / script)]
        result = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError(f'Unexpected sbatch response: {result.stdout}')
        jobs.append(dict(job=job, indices=indices))
        write(state_path, jobs)
        print(f'Submitted {job}: {indices if indices else "plot after training"}', flush=True)
        return job
    initial = [i for i in missing if plan['tasks'][i]['method'] == 'initial']
    rest = [i for i in missing if plan['tasks'][i]['method'] != 'initial']
    dependency = dispatch(initial) if initial else None
    if rest:
        dependency = dispatch(rest, dependency)
    if dependency:
        dispatch(dependency=dependency)
    else:
        plot(c, plan, manifest, root)


def status(c, plan, manifest, root):
    missing = pending(c, plan, manifest, root)
    for index, task in enumerate(plan['tasks']):
        metrics = sorted((root / task['id']).glob('g[0-9][0-9]/metrics.json'))
        state = 'complete' if index not in missing else (
            f'last evaluated {metrics[-1].parent.name}' if metrics else 'not yet evaluated')
        print(f'{index}: {task["id"]:<30} {state}')
    print(f'{len(plan["tasks"]) - len(missing)}/{len(plan["tasks"])} trajectories complete; use squeue for scheduler state.')
    print(f'Logs: {root / "logs"}\nFigure when complete: {root / "comparison.png"}')


def plot(c, plan, manifest, root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    missing = pending(c, plan, manifest, root)
    if missing:
        raise ValueError(f'Training is not complete; unfinished task indices: {missing}')
    values = {method: [] for method in METHODS}
    records = {}
    for task in plan['tasks']:
        if task['method'] == 'initial':
            continue
        history = completed(c, manifest, root, task)
        values[task['method']].append([row['test_nll'] for row in history])
        records[task['id']] = history
    values = {k: np.asarray(v) for k, v in values.items()}
    initial = values['unregularized'][:, :1]
    for value in values.values():
        np.testing.assert_allclose(value[:, :1], initial, rtol=0, atol=1e-7)
    styles = {
        'unregularized': ('Mixed unregularized', '#D66545', '-'),
        'kl': (rf'KL anchoring ($\lambda={c["lambda"]:g}$)', '#6654A3', '-'),
        'fresh_reset': ('Fresh-only reset (N new)', '#168A80', '--'),
        'real_continual': ('Real-only continual (fN new)', '#B68936', '-.'),
        'cumulative_real': ('Cumulative real (archive)', '#407BA7', '--'),
    }
    plt.rcParams.update({'font.family': 'serif', 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    x = np.arange(c['generations'] + 1)
    summary = dict(config=c, source_hash=source_hash(), data_signature=digest(manifest),
                   seeds=c['seeds'], pilot=len(c['seeds']) == 1, records=records, results={})
    for method, (name, color, line) in styles.items():
        scores = values[method]
        for ax, array in zip(axes, (scores, scores - initial)):
            mean = array.mean(0)
            ax.plot(x, mean, color=color, linestyle=line, label=name, marker='o', markersize=3, linewidth=2)
            if len(array) > 1:
                se = array.std(0, ddof=1) / np.sqrt(len(array))
                ax.fill_between(x, mean - se, mean + se, alpha=.13, color=color)
        summary['results'][method] = dict(mean_test_nll=scores.mean(0).tolist(),
            mean_test_perplexity=np.exp(scores).mean(0).tolist(),
            paired_change_from_initial=(scores - initial).mean(0).tolist())
    for ax, value in zip(axes, (float(initial.mean()), 0.0)):
        ax.axhline(value, color='#7D8793', linestyle=':', label='Generation 0 (frozen)')
        ax.set_xlabel('Generation $n$')
        ax.set_xticks(x)
        ax.grid(alpha=.18)
    axes[0].set_ylabel('Test cross-entropy (nats/token)')
    axes[1].set_ylabel('Change from generation 0 (lower is better)')
    count = len(c['seeds'])
    uncertainty = 'one paired seed; no uncertainty estimate' if count == 1 else f'{count} paired seeds; bands = ±1 SE'
    fig.suptitle(f'TinyStories | ~9M GPT from random initialization | {100 * c["fresh_fraction"]:g}% fresh\n'
                 f'N = {c["stories"]:,} stories | {uncertainty}', fontsize=11)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc='lower center', ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, .16, 1, .9))
    fig.savefig(root / 'comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    write(root / 'summary.json', summary)
    print(f'Wrote {root / "comparison.png"}')
    for method, scores in values.items():
        print(f'{method}: final test NLL={scores[:, -1].mean():.5f}; '
              f'change from initial={(scores[:, -1] - initial[:, 0]).mean():+.5f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('plan', 'submit', 'status', 'plot'))
    parser.add_argument('--config', default='language_model/tinystory/config.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.command in ('plan', 'submit'):
        with (root / '.plan.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == 'plan':
                if args.data is None:
                    parser.error('plan requires --data')
                plan(config(args.config), args.data.expanduser().resolve(), root)
            else:
                submit(root)
    else:
        c, value, manifest = inputs(root)
        (status if args.command == 'status' else plot)(c, value, manifest, root)


if __name__ == '__main__':
    main()
