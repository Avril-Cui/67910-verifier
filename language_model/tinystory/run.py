import argparse
import fcntl
import gc
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .common import check_data, completed, config, digest, file_hash, read, reference_rows, source_hash, tasks, write
from .model import atomic_save, evaluate, fit, load_model, sample, seed_all


def run(c, data, root, task, max_seconds, allow_cpu=False):
    manifest = check_data(c, data, verify=True)
    signature = digest(dict(config=c, data=manifest, task=task, code=source_hash()))
    folder = root / task['id']
    record = dict(signature=signature, config=c, data=manifest, task=task)
    if (folder / 'run.json').exists() and read(folder / 'run.json') != record:
        raise ValueError('Run inputs changed. Use a new output directory.')
    write(folder / 'run.json', record)
    if (folder / 'done.json').exists():
        completed(c, manifest, root, task)
        print(f'Already complete: {task["id"]}', flush=True)
        return True
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Training requires a GPU allocation. CPU is only for explicit smoke tests.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use a GPU supporting bfloat16, such as L40S.')
    torch.set_num_threads(4)
    started, interrupted = time.monotonic(), [False]
    def handle(signum, frame):
        interrupted[0] = True
    for name in ('SIGUSR1', 'SIGTERM'):
        signal.signal(getattr(signal, name), handle)
    def stop():
        return interrupted[0] or time.monotonic() - started >= max_seconds

    rows = np.load(data / 'train.npy', mmap_mode='r')
    lengths = np.load(data / 'train_lengths.npy', mmap_mode='r')
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    evaluation = {split: (np.load(data / f'{split}.npy', mmap_mode='r')[:c['eval_stories']],
                         np.load(data / f'{split}_lengths.npy', mmap_mode='r')[:c['eval_stories']])
                  for split in ('validation', 'test')}
    history = []
    first, last = (0, 0) if task['method'] == 'initial' else (1, c['generations'])
    if first:
        initial_task = dict(id=f'initial_s{task["seed"]}', seed=task['seed'], method='initial')
        history = completed(c, manifest, root, initial_task)
    for generation in range(first, last + 1):
        current = folder / f'g{generation:02d}'
        current.mkdir(exist_ok=True)
        model_path, metric_path = current / 'model.pt', current / 'metrics.json'
        if metric_path.exists():
            metric = read(metric_path)
            if file_hash(model_path) != metric['checkpoint_hash']:
                raise ValueError('Completed checkpoint differs from its saved checksum.')
            history.append(metric)
            continue
        seed = task['seed'] + 10000 * generation
        previous = (root / f'initial_s{task["seed"]}/g00/model.pt' if generation == 1 else
                    folder / f'g{generation - 1:02d}/model.pt')
        print(f'{task["id"]}: generation {generation}/{last}', flush=True)
        teacher = None
        if model_path.exists():
            model = load_model(c, device, model_path)
            exposure = read(current / 'exposure.json')
        else:
            indices = reference_rows(order, c, generation, task['method'])
            batch, sizes = np.array(rows[indices]), np.array(lengths[indices])
            reference_count, reference_tokens = len(batch), int(sizes.sum(dtype=np.int64))
            if generation and task['method'] in ('unregularized', 'kl'):
                teacher = load_model(c, device, previous).eval().requires_grad_(False)
                synthetic = sample(teacher, c['stories'] - len(batch), c, seed, current, device, stop)
                if synthetic is None:
                    return False
                batch = np.concatenate([batch, synthetic[0]])
                sizes = np.concatenate([sizes, synthetic[1]])
                if task['method'] == 'unregularized':
                    del teacher
                    teacher = None
            permutation = np.random.default_rng(seed).permutation(len(batch))
            batch, sizes = batch[permutation], sizes[permutation]
            seed_all(seed)
            warm_start = generation and task['method'] == 'real_continual'
            model = load_model(c, device, previous if warm_start else None)
            print(f'  initialization={"previous model" if warm_start else "random"}; '
                  f'parameters={sum(p.numel() for p in model.parameters()):,}; stories={len(batch):,}', flush=True)
            exposure = dict(training_stories=len(batch), training_tokens=int(sizes.sum(dtype=np.int64)),
                            reference_stories=reference_count, reference_tokens=reference_tokens,
                            reference_token_fraction=reference_tokens / int(sizes.sum(dtype=np.int64)),
                            recursive_stories=len(batch) - reference_count,
                            initialization='previous' if warm_start else 'random')
            strength = c['lambda'] if task['method'] == 'kl' else 0.0
            if not fit(model, teacher, batch, sizes, strength, c, seed, current / 'training.pt', device, stop):
                return False
            write(current / 'exposure.json', exposure)
            atomic_save(model_path, model.state_dict())
            del teacher, batch, sizes
        scores = {f'{split}_nll': evaluate(model, values[0], values[1], c, device)
                  for split, values in evaluation.items()}
        supplied = c['stories'] * (generation + 1) if task['method'] == 'fresh_reset' else (
            c['stories'] + generation * round(c['fresh_fraction'] * c['stories']))
        metric = dict(generation=generation, **scores, **exposure,
            test_perplexity=float(np.exp(scores['test_nll'])), reference_stories_supplied=supplied,
            tokenizer_reference_stories=c['tokenizer_stories'], checkpoint_hash=file_hash(model_path))
        write(metric_path, metric)
        history.append(metric)
        print(f'  validation NLL={scores["validation_nll"]:.5f}; test NLL={scores["test_nll"]:.5f}', flush=True)
        (current / 'training.pt').unlink(missing_ok=True)
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if stop() and generation < last:
            return False
    write(folder / 'done.json', dict(signature=signature, task=task, history=history))
    print(f'Complete: {task["id"]}', flush=True)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='language_model/tinystory/config.json')
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--index', required=True, type=int)
    parser.add_argument('--max-seconds', type=int, default=19500)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    c = config(args.config)
    plan = read(args.out / 'tasks.json')
    if plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash() or plan['tasks'] != tasks(c):
        raise ValueError('Task plan differs from current configuration/source.')
    if plan['data_signature'] != digest(read(args.data / 'manifest.json')):
        raise ValueError('Task plan uses different prepared data.')
    task = plan['tasks'][args.index]
    folder = args.out / task['id']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = run(c, args.data, args.out, task, args.max_seconds, args.allow_cpu)
    if not complete:
        print('Checkpoint saved; exit 75 requests a continuation allocation.', flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
