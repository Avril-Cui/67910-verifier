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
    assert c['generations'] >= 1 and c['sequences'] > c['fresh_sequences'] > 0
    assert 0 < c['calibration_fraction'] < 1 and c['folds'] >= 2
    assert len(c['cv_seeds']) == c['folds']
    assert len(set(c['cv_seeds'] + c['test_seeds'])) == len(c['cv_seeds'] + c['test_seeds'])
    assert len(set(c['lambdas'])) == len(c['lambdas'])
    assert all(np.isfinite(x) and x >= 0 for x in c['lambdas'])
    for key in ('length', 'microbatch', 'accumulation', 'generation_batch',
                'eval_batch', 'eval_sequences', 'checkpoint_steps', 'initial_epochs', 'epochs'):
        assert c[key] >= 1
    return c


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


def required_rows(c):
    return c['sequences'] * (c['generations'] + 1)
