import hashlib
import json
from pathlib import Path

import numpy as np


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


def config(path):
    c = read(path)
    assert c.get('student_initialization', 'previous') in ('previous', 'pretrained')
    assert c['generations'] >= 1 and c['sequences'] > c['fresh_sequences'] > 0
    assert 1 <= c.get('cv_generations', c['generations']) <= c['generations']
    assert 0 < c['calibration_fraction'] < 1 and c['folds'] >= 2
    assert len(c['cv_seeds']) == c['folds']
    assert len(set(c['cv_seeds'] + c['test_seeds'])) == len(c['cv_seeds'] + c['test_seeds'])
    assert len(set(c['lambdas'])) == len(c['lambdas'])
    assert all(np.isfinite(x) and x >= 0 for x in c['lambdas'])
    for key in ('length', 'microbatch', 'accumulation', 'generation_batch',
                'eval_batch', 'eval_sequences', 'checkpoint_steps', 'initial_epochs', 'epochs'):
        assert c[key] >= 1
    return c


def initial_checkpoint(c, data, previous, method):
    reset = c.get('student_initialization', 'previous') == 'pretrained'
    return Path(data) / 'model' if reset or method == 'fresh_only' else Path(previous)


def source_hash():
    paths = sorted(Path(__file__).parent.glob('*.py'))
    return digest({p.name: file_hash(p) for p in paths})


def pool_indices(data, stage, fold):
    groups = np.load(Path(data) / 'groups.npy')
    if stage == 'cv':
        return np.flatnonzero((groups >= 0) & (groups != fold)), np.flatnonzero(groups == fold)
    return np.flatnonzero(groups == -1), None


# Common shuffled real-data streams pair methods without reusing training rows.
def real_rows(pool, c, seed, generation, method):
    order = np.random.default_rng(seed).permutation(pool)
    n, r = c['sequences'], c['fresh_sequences']
    if generation == 0:
        return order[:n]
    start = n + (generation - 1) * n
    arrivals = order[start:start + n]
    return arrivals if method == 'fresh_only' else arrivals[:r]


def generation_count(c, stage):
    return c.get('cv_generations', c['generations']) if stage == 'cv' else c['generations']


def required_rows(c, stage='test'):
    return c['sequences'] * (generation_count(c, stage) + 1)


def check_data(c, data):
    data = Path(data)
    manifest = read(data / 'manifest.json')
    for key in ('model', 'dataset', 'dataset_config', 'length', 'folds',
                'calibration_fraction', 'split_seed'):
        if manifest[key] != c[key]:
            raise ValueError(f'Prepared data do not match config: {key}')
    if not (data / 'model/config.json').exists():
        raise ValueError('Missing prepared model config. Finish dataset preparation first.')
    training = np.load(data / 'train.npy', mmap_mode='r')
    groups = np.load(data / 'groups.npy', mmap_mode='r')
    if training.shape != (len(groups), c['length'] + 1):
        raise ValueError('Prepared training arrays have incompatible shapes.')
    for fold in range(c['folds']):
        available = np.count_nonzero((groups >= 0) & (groups != fold))
        if available < required_rows(c, 'cv'):
            raise ValueError(f'CV fold {fold} needs {required_rows(c, "cv")} real rows; found {available}.')
        if np.count_nonzero(groups == fold) < c['eval_sequences']:
            raise ValueError(f'Insufficient validation rows in fold {fold}.')
    if np.count_nonzero(groups == -1) < required_rows(c):
        raise ValueError('Insufficient reserved real rows for final trajectories.')
    test = np.load(data / 'test.npy', mmap_mode='r')
    if test.ndim != 2 or test.shape[1] != c['length'] + 1 or len(test) < c['eval_sequences']:
        raise ValueError('Insufficient or incompatible prepared test rows.')
    print(f'Prepared data support {generation_count(c, "cv")} CV updates and '
          f'{generation_count(c, "test")} final updates.', flush=True)
