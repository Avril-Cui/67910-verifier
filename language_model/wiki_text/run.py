import argparse
import gc
import fcntl
import importlib.metadata
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .common import config, digest, file_hash, generation_count, initial_checkpoint, pool_indices, read, real_rows, required_rows, source_hash, write
from .model import evaluate, fit, load_model, sample


def run(c, data, out, task, max_seconds, allow_cpu=False):
    data, out = Path(data), Path(out)
    manifest = read(data / 'manifest.json')
    for key in ('model', 'dataset', 'dataset_config', 'length', 'folds',
                'calibration_fraction', 'split_seed'):
        if manifest[key] != c[key]:
            raise ValueError(f'Prepared data do not match config: {key}')
    for filename, expected in manifest['files'].items():
        if file_hash(data / filename) != expected:
            raise ValueError(f'Prepared data checksum mismatch: {filename}')
    signature = digest(dict(config=c, data=manifest, task=task, code=source_hash()))
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        if read(out / 'run.json')['signature'] != signature:
            raise ValueError('Run inputs/code changed. Use a new output directory.')
    else:
        write(out / 'run.json', dict(signature=signature, config=c, task=task,
                                    data=manifest, versions={name: importlib.metadata.version(name)
                                    for name in ('torch', 'transformers', 'numpy')}))
    if (out / 'done.json').exists():
        print(f'Already complete: {out}', flush=True)
        return True
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('This job needs a GPU allocation. CPU execution requires --allow-cpu.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use an L40S/A100/H100/H200 GPU supporting bfloat16.')
    torch.set_num_threads(4)
    start, interrupted = time.monotonic(), [False]
    def stop_signal(signum, frame):
        interrupted[0] = True
    for name in ('SIGUSR1', 'SIGTERM'):
        signal.signal(getattr(signal, name), stop_signal)
    def should_stop():
        return interrupted[0] or time.monotonic() - start > max_seconds

    training = np.load(data / 'train.npy', mmap_mode='r')
    pool, heldout = pool_indices(data, task['stage'], task.get('fold'))
    if len(pool) < required_rows(c, task['stage']):
        raise ValueError(f'Need {required_rows(c, task["stage"])} available real rows; pool has {len(pool)}.')
    if task['stage'] == 'cv':
        order = np.random.default_rng(c['split_seed'] + task['fold']).permutation(heldout)
        evaluation = np.array(training[order[:c['eval_sequences']]])
    else:
        test = np.load(data / 'test.npy', mmap_mode='r')
        order = np.random.default_rng(c['split_seed']).permutation(len(test))
        evaluation = np.array(test[order[:c['eval_sequences']]])
    if len(evaluation) < c['eval_sequences']:
        raise ValueError('Insufficient held-out evaluation sequences.')
    history = []
    rounds = generation_count(c, task['stage'])
    for generation in range(rounds + 1):
        folder = out / f'g{generation:02d}'
        folder.mkdir(exist_ok=True)
        metrics_path, model_path = folder / 'metrics.json', folder / 'model'
        if metrics_path.exists():
            if not model_path.exists():
                raise RuntimeError(f'Missing completed checkpoint: {model_path}')
            history.append(read(metrics_path))
            continue
        print(f'{task["id"]}: generation {generation}/{rounds}', flush=True)
        seed = task['seed'] + 10000 * generation
        torch.manual_seed(seed)
        previous = data / 'model' if generation == 0 else out / f'g{generation - 1:02d}' / 'model'
        initial = initial_checkpoint(c, data, previous, task['method'])
        print(f'  initialization: {initial}', flush=True)
        checkpoint = folder / 'training.pt'
        if model_path.exists():
            student = load_model(model_path, device)
        else:
            rows = real_rows(pool, c, task['seed'], generation, task['method'])
            batch = np.array(training[rows])
            teacher = None
            if generation and task['method'] != 'fresh_only':
                teacher = load_model(previous, device).eval().requires_grad_(False)
                synthetic = sample(teacher, c['sequences'] - c['fresh_sequences'], c,
                                   seed, manifest['bos'], folder, device, should_stop)
                if synthetic is None:
                    return False
                batch = np.concatenate([batch, synthetic])
                if task['strength'] == 0:
                    del teacher
                    teacher = None
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
            assert batch.shape == (c['sequences'], c['length'] + 1)
            batch = batch[np.random.default_rng(seed).permutation(len(batch))]
            student = load_model(initial, device)
            strength = task['strength'] if generation else 0.0
            epochs = c['initial_epochs'] if generation == 0 else c['epochs']
            complete = fit(student, teacher, batch, strength, c, seed, epochs, checkpoint,
                           device, should_stop)
            if not complete:
                return False
            temporary = folder / 'model.tmp'
            student.save_pretrained(temporary, safe_serialization=True)
            temporary.replace(model_path)
            del teacher, batch
        nll = evaluate(student, evaluation, c['eval_batch'], device)
        metric = dict(generation=generation, nll=nll, perplexity=float(np.exp(nll)),
                      sequences=c['sequences'], target_tokens=c['sequences'] * c['length'],
                      fresh_sequences=c['sequences'] if generation == 0 or task['method'] == 'fresh_only'
                      else c['fresh_sequences'],
                      evaluation_tokens=len(evaluation) * c['length'])
        write(metrics_path, metric)
        label = 'validation' if task['stage'] == 'cv' else 'test'
        print(f'  {label} NLL={nll:.5f}, perplexity={np.exp(nll):.3f}', flush=True)
        history.append(metric)
        if checkpoint.exists():
            checkpoint.unlink()
        del student
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if should_stop() and generation < rounds:
            return False
    write(out / 'done.json', dict(signature=signature, task=task, history=history))
    print(f'Complete: {out}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='language_model/config.json')
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--max-seconds', type=int, default=19500)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    c, jobs = config(args.config), read(args.tasks)
    if jobs['config_hash'] != digest(c) or jobs['source_hash'] != source_hash():
        raise ValueError('Task list is stale. Regenerate it after changing configuration/code.')
    task = jobs['tasks'][args.index]
    folder = Path(args.out) / task['id']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('This trajectory is already running.')
        complete = run(c, args.data, folder, task, args.max_seconds, args.allow_cpu)
    if not complete:
        print('Checkpoint saved. Resubmit the same array task to continue.', flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
