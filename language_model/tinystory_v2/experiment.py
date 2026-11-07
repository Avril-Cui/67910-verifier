import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .common import STAGES, check_data, check_recursion, config, digest, read, rows_needed, source_hash, tasks, write

# Keys that may differ between the sweep and a recursion run without invalidating the learning curve.
RECURSION_ONLY = ('stories', 'fresh_fraction', 'generations', 'epochs', 'lambdas', 'variants', 'seeds',
                  'generation_batch', 'baselines', 'plasticity')  # plasticity: recorded by older sweeps only


def resolve_epochs(c, sweep):
    """Recursion fits train for the epoch count that was best for N real stories in the sweep."""
    if sweep is None:
        if c.get('epochs') is None:
            raise ValueError('The recursion stage needs --sweep (or an explicit "epochs" in the config).')
        print(f'No sweep: using config epochs={c["epochs"]}; reports give test NLL only (no m_eff curve).')
        return c, None
    sweep = Path(sweep).expanduser().resolve()
    frozen = read(sweep / 'config.json')
    shared = {k: v for k, v in c.items() if k not in RECURSION_ONLY}
    if {k: v for k, v in frozen.items() if k not in RECURSION_ONLY} != shared:
        raise ValueError('Sweep used different model/optimizer/data settings; the learning curve would not apply.')
    plan = read(sweep / 'tasks.json')
    fits = [sweep / t['id'] / 'fit/metrics.json' for t in plan['tasks'] if t['size'] == c['stories']]
    if not fits:
        raise ValueError(f'stories={c["stories"]} is not one of the sweep sizes {frozen["sweep_sizes"]}.')
    if not all(p.exists() for p in fits):
        raise ValueError('The sweep fit at m = stories has not finished.')
    best = [read(p)['best_epoch'] for p in fits]
    resolved = int(round(float(np.median(best))))
    if c.get('epochs') not in (None, resolved):
        print(f'Note: config epochs={c["epochs"]} overrides the sweep choice {resolved}.')
        resolved = c['epochs']
    return dict(c, epochs=resolved), str(sweep)


def plan(c, stage, data, root, sweep=None):
    value = dict(stage=stage)
    if stage == 'recursion':
        c, value['sweep'] = resolve_epochs(c, sweep)
        check_recursion(c)
    manifest = check_data(c, data, verify=True, required=rows_needed(c, stage))
    value.update(config_hash=digest(c), source_hash=source_hash(), data_signature=digest(manifest),
                 data=str(data.resolve()), tasks=tasks(c, stage))
    if (root / 'tasks.json').exists():
        if read(root / 'tasks.json') != value:
            raise ValueError('Different inputs already exist here. Use a new output directory.')
    else:
        code = root / 'code/language_model'
        code.mkdir(parents=True, exist_ok=True)
        (code / '__init__.py').write_text('')
        shutil.copytree(Path(__file__).parent, code / 'tinystory_v2',
                        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'), dirs_exist_ok=True)
        write(root / 'config.json', c)
        write(root / 'tasks.json', value)
    if stage == 'recursion':
        print(f'Recursion: N={c["stories"]:,}, f={c["fresh_fraction"]}, {c["generations"]} generations, '
              f'{c["epochs"]} epochs per fit (from the sweep), seeds={c["seeds"]}')
        for v in c['variants']:
            print(f'  variant {v["name"]}: {v}')
    else:
        print(f'Sweep sizes: {c["sweep_sizes"]}, early stopping (patience {c["patience"]}, max {c["max_epochs"]})')
    for index, task in enumerate(value['tasks']):
        print(f'{index}: {task["id"]}')
    print(f'Frozen training code: {root / "code"}')


def inputs(root):
    c, value = config(root / 'config.json'), read(root / 'tasks.json')
    if value['stage'] == 'recursion':
        check_recursion(c)
    if value['config_hash'] != digest(c) or value['source_hash'] != source_hash() or value['tasks'] != tasks(c, value['stage']):
        raise ValueError('Plan and current source differ. Run commands from OUT/code (the frozen copy).')
    if value['data_signature'] != digest(read(Path(value['data']) / 'manifest.json')):
        raise ValueError('Prepared data differ from the saved plan.')
    return c, value


def pending(value, root):
    return [i for i, task in enumerate(value['tasks']) if not (root / task['id'] / 'done.json').exists()]


def submit(root, parallel):
    c, value = inputs(root)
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
    missing = pending(value, root)
    env = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
    env.update(TS_OUT=str(root), TOKENIZERS_PARALLELISM='false')
    scripts = root / 'code/language_model/tinystory_v2/engaging'

    def dispatch(indices=None, dependency=None):
        args = ['sbatch', '--parsable', '--account=mit_general', '--export=ALL', f'--chdir={root / "code"}']
        if indices:
            args += [f'--array={",".join(map(str, indices))}%{parallel}', f'--output={root}/logs/train-%A_%a.out']
        else:
            args += [f'--output={root}/logs/plot-%j.out']
        if dependency:
            args += [f'--dependency=afterok:{dependency}']
        args += [str(scripts / ('run.sbatch' if indices else 'plot.sbatch'))]
        result = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
        job = result.stdout.strip().split(';')[0]
        if not job.isdigit():
            raise RuntimeError(f'Unexpected sbatch response: {result.stdout}')
        jobs.append(dict(job=job, indices=indices))
        write(state_path, jobs)
        print(f'Submitted {job}: {"array " + str(indices) if indices else "plot after training"}', flush=True)
        return job

    dependency = None
    if value['stage'] == 'sweep':
        if missing:
            dependency = dispatch(missing)
    else:
        initial = [i for i in missing if value['tasks'][i]['method'] == 'initial']
        rest = [i for i in missing if value['tasks'][i]['method'] != 'initial']
        dependency = dispatch(initial) if initial else None
        if rest:
            dependency = dispatch(rest, dependency)
    if dependency:
        dispatch(dependency=dependency)
    else:
        print('All tasks are complete; making the figure now.')
        report(root)


def local(root, parallel):
    """Run pending tasks on this machine (no Slurm), `parallel` processes sharing the visible GPU(s).

    Generation 0 runs first; each task is a `run` subprocess from the frozen code in OUT/code, retried
    after exit 75 (checkpoint saved). The figures are drawn at the end."""
    c, value = inputs(root)
    (root / 'logs').mkdir(exist_ok=True)
    env = dict(os.environ, TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='4')
    missing = pending(value, root)
    first = [i for i in missing if value['tasks'][i]['method'] == 'initial']
    later = [i for i in missing if value['tasks'][i]['method'] != 'initial']

    def launch(index):
        log = (root / 'logs' / f'local-{index:03d}-{value["tasks"][index]["id"]}.out').open('a')
        return subprocess.Popen([sys.executable, '-u', '-m', 'language_model.tinystory_v2.run', '--out', str(root),
                                 '--index', str(index), '--max-seconds', str(10 ** 9)],
                                cwd=root / 'code', env=env, stdout=log, stderr=subprocess.STDOUT)

    for wave in (first, later):
        queue, running, failed = list(wave), {}, []
        while queue or running:
            while queue and len(running) < parallel:
                index = queue.pop(0)
                running[index] = launch(index)
                print(f'{time.strftime("%H:%M:%S")} started {index}: {value["tasks"][index]["id"]}', flush=True)
            time.sleep(10)
            for index, process in list(running.items()):
                code = process.poll()
                if code is None:
                    continue
                del running[index]
                task = value['tasks'][index]['id']
                if code == 75:
                    queue.insert(0, index)
                elif code:
                    failed.append(index)
                    print(f'{time.strftime("%H:%M:%S")} FAILED {index}: {task} (exit {code})', flush=True)
                else:
                    print(f'{time.strftime("%H:%M:%S")} finished {index}: {task}', flush=True)
        if failed:
            raise SystemExit(f'Tasks failed: {failed}; see {root / "logs"}')
    report(root)


def status(root):
    c, value = inputs(root)
    missing = pending(value, root)
    for index, task in enumerate(value['tasks']):
        folder = root / task['id']
        if index not in missing:
            state = 'complete'
        elif value['stage'] == 'sweep':
            state = 'running or queued' if (folder / 'fit/training.pt').exists() else 'not started'
        else:
            done = sorted(folder.glob('g[0-9][0-9]/metrics.json'))
            state = f'finished {done[-1].parent.name}' if done else 'no generation finished'
        print(f'{index}: {task["id"]:<28} {state}')
    print(f'{len(value["tasks"]) - len(missing)}/{len(value["tasks"])} tasks complete; use squeue for scheduler state.')
    print(f'Logs: {root / "logs"}')


def report(root):
    from .analysis import report_recursion, report_sweep
    c, value = inputs(root)
    if value['stage'] == 'sweep':
        report_sweep(root)
    elif value.get('sweep') is None:
        report_nll(root, c, value)
    else:
        report_recursion(root, c, value)


def report_nll(root, c, value):
    """Without a sweep: test NLL per task and generation (mean over seeds) -> nll_table.json."""
    table = {}
    for task in value['tasks']:
        key = task.get('variant', task['method'])
        for path in sorted((root / task['id']).glob('g[0-9][0-9]/metrics.json')):
            table.setdefault(key, {}).setdefault(int(path.parent.name[1:]), []).append(read(path)['test_nll'])
    summary = {k: {g: float(np.mean(v)) for g, v in sorted(rows.items())} for k, rows in table.items()}
    write(root / 'nll_table.json', summary)
    for k, rows in summary.items():
        print(f'{k:14s} ' + '  '.join(f'g{g}:{v:.4f}' for g, v in rows.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('plan', 'submit', 'local', 'status', 'plot'))
    parser.add_argument('--stage', choices=STAGES)
    parser.add_argument('--config', default='language_model/tinystory_v2/config.json')
    parser.add_argument('--data', type=Path)
    parser.add_argument('--sweep', type=Path, help='finished sweep output (recursion plan only)')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--parallel', type=int, default=2, help='maximum array tasks running at once')
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.command == 'local':
        with (root / '.local.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            local(root, args.parallel)
    elif args.command in ('plan', 'submit'):
        with (root / '.plan.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == 'plan':
                if args.data is None or args.stage is None:
                    parser.error('plan requires --stage and --data')
                plan(config(args.config), args.stage, args.data.expanduser().resolve(), root, args.sweep)
            else:
                submit(root, args.parallel)
    else:
        (status if args.command == 'status' else report)(root)


if __name__ == '__main__':
    main()
