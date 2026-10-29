import argparse
import contextlib
import fcntl
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = PACKAGE.parent if PACKAGE.name == 'language_model' else PACKAGE.parent.parent
sys.path.insert(0, str(PROJECT))

import numpy as np

from language_model.common import check_data, config, digest, generation_count, read, source_hash, write
from language_model.experiment import completed, cv_tasks, final_tasks, plot, render


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def active(job):
    if not job:
        return False
    result = subprocess.run(['squeue', '-h', '-j', str(job), '-o', '%i'],
                            capture_output=True, text=True)
    if result.returncode and 'Invalid job id' not in result.stderr:
        raise RuntimeError(result.stderr.strip())
    return bool(result.stdout.strip())


def submit(state, script, dependency=None, phase=None, indices=None):
    code = Path(state['code'])
    env = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
    env.update(LM_FOLLOWUP_CODE=str(code), LM_FOLLOWUP_STATE=state['state_path'],
               LM_DATA=state['data'], TOKENIZERS_PARALLELISM='false')
    args = ['sbatch', '--parsable', '--account=mit_general', '--export=ALL',
            f'--chdir={code}']
    if dependency:
        args.append(f'--dependency=afterany:{dependency}')
    if phase:
        folder = Path(state['phases'][phase]['out'])
        env.update(LM_OUT=str(folder), LM_CONFIG=state['phases'][phase]['config'],
                   LM_TASKS=str(folder / ('test_tasks.json' if phase == 'final' else 'cv_tasks.json')))
        args += ['--partition=mit_normal_gpu',
                 f'--array={",".join(map(str, indices))}%2',
                 f'--output={state["out"]}/logs/{phase}-%A_%a.out']
    else:
        args += ['--partition=mit_normal', f'--output={state["out"]}/logs/controller-%j.out']
    args.append(str(code / script))
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f'sbatch failed: {result.stderr.strip()}')
    job = result.stdout.strip().split(';')[0]
    if not job.isdigit():
        raise RuntimeError(f'Unexpected sbatch response: {result.stdout!r}')
    print(f'Submitted {phase or "controller"} job {job}', flush=True)
    state['jobs'].append(dict(job=job, phase=phase or 'controller', indices=indices))
    return job


def controller(state, dependency=None):
    state['controller'] = submit(state, 'language_model/engaging/overnight/advance.sbatch', dependency)
    write(state['state_path'], state)


def guarded_write(path, value):
    if path.exists() and read(path) != value:
        raise ValueError(f'Refusing to replace different workflow inputs: {path}')
    write(path, value)


def phase_inputs(state, name):
    phase = state['phases'][name]
    c = config(phase['config'])
    root = Path(phase['out'])
    plan = read(root / ('test_tasks.json' if name == 'final' else 'cv_tasks.json'))
    if plan['config_hash'] != digest(c) or plan['source_hash'] != state['source_hash']:
        raise ValueError(f'Incompatible task list: {name}')
    if name != 'final' and plan['tasks'] != cv_tasks(c):
        raise ValueError(f'Incomplete CV task grid: {name}')
    return c, root, plan['tasks']


def unfinished(state, name):
    c, root, tasks = phase_inputs(state, name)
    missing = []
    for index, task in enumerate(tasks):
        if not (root / task['id'] / 'done.json').exists():
            missing.append(index)
        else:
            completed(c, task, root)
    return missing


def setup(args):
    out = Path(args.out).expanduser().resolve()
    state_path = out / 'workflow.json'
    with locked(out / '.workflow.lock'):
        if state_path.exists():
            state = read(state_path)
            if (state['after'] != args.after or state['phases']['base']['out'] != str(Path(args.base_out).resolve())
                    or state['data'] != str(Path(args.data).resolve())):
                raise ValueError('This output directory belongs to a different workflow.')
            if state['status'] in ('complete', 'failed'):
                print(f'Workflow is {state["status"]}; inspect {state_path}. No jobs submitted.')
            elif active(state.get('controller')):
                print(f'Controller {state["controller"]} is already queued/running; no duplicate submitted.')
            else:
                dependency = state.get('active_array')
                controller(state, dependency if active(dependency) else None)
            return
        base = config(args.base_config)
        if (base['lambdas'] != [0.5, 1.0, 3.0, 5.0] or base['folds'] != 3
                or generation_count(base, 'cv') != 5):
            raise ValueError('Expected the current four-lambda, three-fold, five-update CV config.')
        base_out = Path(args.base_out).resolve()
        plan = read(base_out / 'cv_tasks.json')
        signature = source_hash()
        if (plan['source_hash'] != signature or plan['config_hash'] != digest(base)
                or plan['tasks'] != cv_tasks(base)):
            raise ValueError('Existing CV inputs/source differ. Do not overwrite the running training code.')
        final = dict(base, generations=12, lambdas=base['lambdas'] + [10.0, 15.0])
        check_data(final, args.data)
        # Snapshot the exact running training implementation; nested tools are not hashed inputs.
        code = out / 'code'
        destination = code / 'language_model'
        if not destination.exists():
            shutil.copytree(PACKAGE, destination,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        copied_hash = digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in sorted(destination.glob('*.py'))})
        if copied_hash != signature:
            raise ValueError('Frozen code snapshot does not match the existing CV source hash.')
        (out / 'logs').mkdir(exist_ok=True)
        extra = dict(base, lambdas=[10.0, 15.0])
        for name, value in [('base_config.json', base), ('extra_cv/config.json', extra), ('final/config.json', final)]:
            guarded_write(out / name, value)
        guarded_write(out / 'extra_cv/cv_tasks.json',
                      dict(config_hash=digest(extra), source_hash=signature, tasks=cv_tasks(extra)))
        state = dict(state_path=str(state_path), out=str(out), code=str(code),
                     data=str(Path(args.data).resolve()), source_hash=signature,
                     after=args.after, active_array=args.after, controller=None,
                     status='waiting for current CV', jobs=[], attempts={}, max_attempts=3,
                     phases={
                         'base': dict(out=str(base_out), config=str(out / 'base_config.json')),
                         'extra': dict(out=str(out / 'extra_cv'), config=str(out / 'extra_cv/config.json')),
                         'final': dict(out=str(out / 'final'), config=str(out / 'final/config.json'))})
        write(state_path, state)
        controller(state, args.after if active(args.after) else None)
        print(f'Workflow ready: {state_path}\nOriginal array {args.after} is unchanged.', flush=True)


def queue_missing(state, phase, indices):
    attempt = state['attempts'].get(phase, 0) + 1
    if attempt > state['max_attempts']:
        raise RuntimeError(f'{phase}: unfinished indices {indices} after three allocations; inspect logs.')
    state['attempts'][phase] = attempt
    state['status'] = f'{phase}: allocation {attempt}, indices {indices}'
    state['active_array'] = submit(state, 'language_model/engaging/run.sbatch', phase=phase, indices=indices)
    write(state['state_path'], state)
    controller(state, state['active_array'])


def choose(state):
    final = config(state['phases']['final']['config'])
    grouped = {strength: {} for strength in final['lambdas']}
    values = {strength: {} for strength in final['lambdas']}
    datasets = set()
    sources = []
    base = config(state['phases']['base']['config'])
    for name in ('base', 'extra'):
        c, root, tasks = phase_inputs(state, name)
        if {k: v for k, v in c.items() if k != 'lambdas'} != {k: v for k, v in base.items() if k != 'lambdas'}:
            raise ValueError('CV sources differ in training settings beyond the lambda grid.')
        sources.append(dict(out=str(root), config=c))
        for task in tasks:
            history, dataset = completed(c, task, root)
            strength, fold = task['strength'], task['fold']
            if fold in grouped[strength]:
                raise ValueError('Duplicate CV candidate/fold.')
            grouped[strength][fold] = history[-1]['nll']
            values[strength][fold] = [row['nll'] for row in history]
            datasets.add(dataset)
    if len(datasets) != 1 or any(set(scores) != set(range(final['folds'])) for scores in grouped.values()):
        raise ValueError('CV sources must share prepared data and contain every fold exactly once.')
    scores = [dict(strength=s, fold_nll=[rows[f] for f in range(final['folds'])],
                   mean_nll=float(np.mean(list(rows.values())))) for s, rows in grouped.items()]
    best = min(scores, key=lambda row: (row['mean_nll'], row['strength']))['strength']
    header = dict(config_hash=digest(final), source_hash=state['source_hash'])
    selection = dict(**header, strength=best, criterion='Mean held-out NLL at generation 5',
                     selection_generations=5, final_generations=12, scores=scores,
                     data_signature=next(iter(datasets)), cv_sources=sources,
                     boundary=best in (min(grouped), max(grouped)))
    guarded_write(Path(state['out']) / 'selection.json', selection)
    root = Path(state['phases']['final']['out'])
    guarded_write(root / 'selection.json', selection)
    guarded_write(root / 'test_tasks.json', dict(**header, tasks=final_tasks(final, best)))
    colors = ['#D66545', '#168A80', '#407BA7', '#B68936', '#7D8793', '#B16D93']
    curves, styles = {}, {}
    for index, strength in enumerate(final['lambdas']):
        key = 'proposed' if strength == best else f'lambda_{strength:g}'
        curves[key] = [values[strength][f] for f in range(final['folds'])]
        styles[key] = (rf'$\lambda={strength:g}$' + (' (selected)' if strength == best else ''),
                       '#6654A3' if strength == best else colors[index], '-')
    render(final, Path(state['out']), curves, best, validation=True, styles=styles)
    state['selected_lambda'] = best
    write(state['state_path'], state)
    print(f'Selected lambda={best:g} from all six candidates; final horizon=12.', flush=True)


def advance(path):
    with locked(path.parent / '.workflow.lock'):
        state = read(path)
        if state['status'] == 'complete':
            return
        try:
            if source_hash() != state['source_hash']:
                raise ValueError('Frozen training source changed.')
            own_job = os.environ.get('SLURM_JOB_ID')
            if state.get('controller') != own_job and active(state.get('controller')):
                print('A controller is already queued/running; no duplicate work submitted.')
                return
            if active(state.get('active_array')):
                controller(state, state['active_array'])
                return
            for phase in ('base', 'extra'):
                missing = unfinished(state, phase)
                if missing:
                    queue_missing(state, phase, missing)
                    return
            choose(state)
            missing = unfinished(state, 'final')
            if missing:
                queue_missing(state, 'final', missing)
                return
            c, root, _ = phase_inputs(state, 'final')
            plot(c, root)
            state['status'], state['active_array'] = 'complete', None
            write(path, state)
            write(path.parent / 'FINISHED.json', dict(selected_lambda=state['selected_lambda'],
                  final_generations=12, figure=str(root / 'comparison.png')))
            print(f'Finished. Figure: {root / "comparison.png"}', flush=True)
        except Exception as exc:
            state['status'], state['error'] = 'failed', str(exc)
            write(path, state)
            raise


def status(path):
    state = read(path)
    print(f'Status: {state["status"]}\nController: {state.get("controller")}')
    if 'selected_lambda' in state:
        print(f'Selected lambda: {state["selected_lambda"]}')
    if 'error' in state:
        print(f'Error: {state["error"]}')
    for name in ('base', 'extra', 'final'):
        if name == 'final' and not (Path(state['phases'][name]['out']) / 'test_tasks.json').exists():
            print('final: waiting for lambda selection')
            continue
        _, _, tasks = phase_inputs(state, name)
        missing = unfinished(state, name)
        print(f'{name}: {len(tasks) - len(missing)}/{len(tasks)} trajectories complete')
    print(f'Logs: {path.parent / "logs"}\nFinal PNG: {path.parent / "final/comparison.png"}')


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    setup_parser = sub.add_parser('setup')
    setup_parser.add_argument('--base-config', required=True)
    setup_parser.add_argument('--base-out', required=True)
    setup_parser.add_argument('--data', required=True)
    setup_parser.add_argument('--out', required=True)
    setup_parser.add_argument('--after', required=True)
    for name in ('advance', 'status'):
        sub.add_parser(name).add_argument('--state', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'setup':
        setup(args)
    elif args.command == 'advance':
        advance(args.state)
    else:
        status(args.state)


if __name__ == '__main__':
    main()
