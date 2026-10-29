import hashlib
import json
from pathlib import Path

import numpy as np

METHODS = ('unregularized', 'kl', 'fresh_reset', 'real_continual', 'cumulative_real')
PAD, BOS, EOS = 0, 1, 2
DATA_KEYS = ('dataset', 'split_seed', 'tokenizer_stories', 'vocab_size', 'length')


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def source_hash():
    return digest({p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


def config(path):
    c = read(path)
    for name in ('stories', 'generations', 'length', 'layers', 'width', 'heads',
                 'tokenizer_stories', 'epochs', 'microbatch', 'accumulation',
                 'generation_batch', 'eval_batch', 'eval_stories', 'checkpoint_steps'):
        if not isinstance(c[name], int) or c[name] < 1:
            raise ValueError(f'{name} must be a positive integer.')
    if not 0 < c['fresh_fraction'] < 1 or not (c['stories'] * c['fresh_fraction']).is_integer():
        raise ValueError('fresh_fraction must give an integer number of stories between 0 and N.')
    if c['width'] % c['heads'] or not 260 <= c['vocab_size'] <= 65535:
        raise ValueError('Invalid model dimensions or vocabulary size.')
    if not np.isfinite(c['lambda']) or c['lambda'] < 0 or c['learning_rate'] <= 0:
        raise ValueError('Invalid loss coefficient or learning rate.')
    if not 0 <= c['warmup_fraction'] < 1 or c['weight_decay'] < 0:
        raise ValueError('Invalid optimizer configuration.')
    if not c['seeds'] or len(c['seeds']) != len(set(c['seeds'])):
        raise ValueError('Use at least one distinct seed.')
    return c


def tasks(c):
    initial = [dict(id=f'initial_s{s}', seed=s, method='initial') for s in c['seeds']]
    return initial + [dict(id=f'{m}_s{s}', seed=s, method=m) for s in c['seeds'] for m in METHODS]


def reference_rows(order, c, generation, method):
    n = c['stories']
    fresh = round(n * c['fresh_fraction'])
    if generation == 0:
        return order[:n]
    if method == 'cumulative_real':
        return np.concatenate([order[:n]] + [order[g * n:g * n + fresh]
                                            for g in range(1, generation + 1)])
    count = n if method == 'fresh_reset' else fresh
    return order[generation * n:generation * n + count]


def model_config(c):
    return {k: c[k] for k in ('vocab_size', 'length', 'layers', 'width', 'heads')}


def check_data(c, data, verify=False):
    data = Path(data)
    manifest = read(data / 'manifest.json')
    if manifest['preparation'] != {k: c[k] for k in DATA_KEYS}:
        raise ValueError('Prepared dataset/tokenizer differs from this configuration.')
    for split in ('train', 'validation', 'test'):
        ids = np.load(data / f'{split}.npy', mmap_mode='r')
        lengths = np.load(data / f'{split}_lengths.npy', mmap_mode='r')
        required = c['stories'] * (c['generations'] + 1) if split == 'train' else c['eval_stories']
        if ids.shape != (len(lengths), c['length'] + 1) or len(ids) < required:
            raise ValueError(f'{split}: need at least {required:,} stories with the configured shape.')
    if verify:
        for name, expected in manifest['files'].items():
            if file_hash(data / name) != expected:
                raise ValueError(f'Prepared file checksum differs: {name}')
    return manifest


def completed(c, data, root, task):
    folder = Path(root) / task['id']
    record = read(folder / 'run.json')
    expected = digest(dict(config=c, data=data, task=task, code=source_hash()))
    done = read(folder / 'done.json')
    if (record['signature'] != expected or done['signature'] != expected
            or record['task'] != task or done['task'] != task):
        raise ValueError(f'Run inputs/source differ: {folder}')
    rounds = 0 if task['method'] == 'initial' else c['generations']
    history = done['history']
    if [r['generation'] for r in history] != list(range(rounds + 1)):
        raise ValueError(f'Incomplete history: {folder}')
    if not np.all(np.isfinite([[r['test_nll'], r['validation_nll']] for r in history])):
        raise ValueError(f'Nonfinite evaluation: {folder}')
    for row in history:
        saved = folder if row['generation'] else Path(root) / f'initial_s{task["seed"]}'
        saved = saved / f'g{row["generation"]:02d}'
        if read(saved / 'metrics.json') != row or file_hash(saved / 'model.pt') != row['checkpoint_hash']:
            raise ValueError(f'Completed metrics/checkpoint differ: {saved}')
    return history
