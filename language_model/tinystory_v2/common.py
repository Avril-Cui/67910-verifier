import hashlib
import json
from pathlib import Path

import numpy as np

PAD, BOS, EOS = 0, 1, 2
DATA_KEYS = ('dataset', 'split_seed', 'tokenizer_stories', 'vocab_size', 'length')
STAGES = ('sweep', 'recursion')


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


def positive_int(c, *names):
    for name in names:
        if not isinstance(c[name], int) or isinstance(c[name], bool) or c[name] < 1:
            raise ValueError(f'{name} must be a positive integer.')


def config(path):
    """Read and check the fields shared by both stages."""
    c = read(path)
    positive_int(c, 'length', 'layers', 'width', 'heads', 'tokenizer_stories', 'microbatch',
                 'accumulation', 'generation_batch', 'eval_batch', 'eval_stories', 'checkpoint_steps',
                 'warmup_steps', 'max_epochs', 'patience')
    if c['width'] % c['heads'] or not 260 <= c['vocab_size'] <= 65535:
        raise ValueError('Invalid model dimensions or vocabulary size.')
    if not 0 <= c['dropout'] < 1 or c['learning_rate'] <= 0 or c['weight_decay'] < 0:
        raise ValueError('Invalid dropout or optimizer configuration.')
    if not c['seeds'] or len(c['seeds']) != len(set(c['seeds'])):
        raise ValueError('Use at least one distinct seed.')
    sizes = c['sweep_sizes']
    if not sizes or sizes != sorted(set(sizes)) or not all(isinstance(m, int) and m > 0 for m in sizes):
        raise ValueError('sweep_sizes must be distinct positive integers in increasing order.')
    return c


VARIANT_KEYS = {'name', 'lambda', 'anchor_factor', 'epoch_factor', 'fresh', 'ce', 'seeds', 'control', 'schedule',
                'init'}
OPTIONAL_KEYS = {'seeds', 'control', 'schedule', 'lambda', 'init'}
SCHEDULES = ('constant', 'growing')
INITS = ('scratch', 'warm')  # random parameters each generation, or start from the previous model's weights
BASELINES = ('unregularized', 'fresh_reset')


def check_recursion(c):
    """Fields used only by the recursion stage. epochs must already be resolved."""
    positive_int(c, 'stories', 'generations', 'epochs')
    fresh = c['stories'] * c['fresh_fraction']
    if not 0 < c['fresh_fraction'] < 1 or not fresh.is_integer():
        raise ValueError('fresh_fraction must give an integer number of fresh stories between 0 and N.')
    names = [v['name'] for v in c['variants']]
    if not names and not c.get('baselines', BASELINES):
        raise ValueError('Run at least one variant or baseline.')
    if len(names) != len(set(names)) or not all(n.replace('_', '').isalnum() for n in names):
        raise ValueError('variants need distinct alphanumeric names.')
    for v in c['variants']:
        if set(v) - VARIANT_KEYS or not VARIANT_KEYS - OPTIONAL_KEYS <= set(v):
            raise ValueError(f'variant {v["name"]}: use the keys {sorted(VARIANT_KEYS)} (seeds, control optional).')
        if v.get('schedule', 'constant') not in SCHEDULES:
            raise ValueError(f'variant {v["name"]}: schedule must be one of {SCHEDULES}.')
        if v.get('schedule', 'constant') == 'constant' and 'lambda' not in v:
            raise ValueError(f'variant {v["name"]}: a constant schedule needs lambda.')
        if v.get('init', 'scratch') not in INITS:
            raise ValueError(f'variant {v["name"]}: init must be one of {INITS}.')
        if 'control' in v and (v['control'] not in names or variant(c, v['control'])['fresh']):
            raise ValueError(f'variant {v["name"]}: control must name a distillation (fresh=false) variant.')
        # lambda = 0 (no anchor) is allowed when the variant trains on fresh data: plain CE on the mixed batch.
        floor = 0 if v['fresh'] else 1e-300
        if not (np.isfinite(v.get('lambda', 1.0)) and v.get('lambda', 1.0) >= floor and v['anchor_factor'] >= 0
                and v['epoch_factor'] > 0):
            raise ValueError(f'variant {v["name"]}: lambda > 0 (>= 0 with fresh data), anchor_factor >= 0, '
                             f'epoch_factor > 0.')
        if not set(v.get('seeds', c['seeds'])) <= set(c['seeds']):
            raise ValueError(f'variant {v["name"]}: seeds must be a subset of seeds.')
    if not set(c.get('baselines', BASELINES)) <= set(BASELINES):
        raise ValueError(f'baselines must be a subset of {BASELINES}.')


def variant(c, name):
    return next(v for v in c['variants'] if v['name'] == name)


def variant_strength(c, v, generation):
    """Anchor strength at a generation: constant lambda, or the Prop. 4.2 schedule
    lambda_n = (1 + n f^2)/f - 1 with f the fresh fraction (an oracle choice: the learner's
    objective still never sees provenance, but the schedule uses the known mixture fraction)."""
    if v.get('schedule', 'constant') == 'growing':
        f = c['fresh_fraction']
        return (1 + generation * f * f) / f - 1
    return v['lambda']


def growing_meff(f, n):
    """Prop. 4.2 with an exact anchor: m_eff / N = 1 + n f^2."""
    return 1 + n * f * f


def variant_epochs(c, v):
    return max(1, round(c['epochs'] * v['epoch_factor']))


def fresh_count(c):
    return round(c['stories'] * c['fresh_fraction'])


def reset_offset(c):
    # Fresh-only reset draws from a region no other learner touches.
    return max(c['sweep_sizes'][-1], c['stories'] + c['generations'] * fresh_count(c))


def rows_needed(c, stage):
    if stage == 'sweep':
        return c['sweep_sizes'][-1]
    return reset_offset(c) + c['generations'] * c['stories']


def tasks(c, stage):
    if stage == 'sweep':
        return [dict(id=f'sweep_m{m}_s{s}', seed=s, method='sweep', size=m)
                for s in c['seeds'] for m in c['sweep_sizes']]
    result = [dict(id=f'initial_s{s}', seed=s, method='initial') for s in c['seeds']]
    for s in c['seeds']:
        result += [dict(id=f'{b}_s{s}', seed=s, method=b) for b in BASELINES if b in c.get('baselines', BASELINES)]
        result += [dict(id=f'{v["name"]}_s{s}', seed=s, method='kl', variant=v['name'])
                   for v in c['variants'] if s in v.get('seeds', c['seeds'])]
    return result


def reference_rows(order, c, generation, method):
    """Indices of reference (fresh) stories a learner receives at this generation.

    Generation 0 uses order[:N]; mixed learners then receive order[N + (n-1)fN : N + n fN].
    So every real story a mixed learner has seen by generation n is exactly order[:M_n],
    which is the sweep subset of size M_n: the sweep fit is the cumulative-real learner.
    """
    n, fresh = c['stories'], fresh_count(c)
    if generation == 0:
        return order[:n]
    if method == 'fresh_reset':
        start = reset_offset(c) + (generation - 1) * n
        return order[start:start + n]
    start = n + (generation - 1) * fresh
    return order[start:start + fresh]


def theory_meff(f, lam, n):
    """Prop. 3.1: effective sample size after n generations, in units of N (generation 0 = 1)."""
    rho = 1 - f / (1 + lam)
    floor = 1 / (f * (2 * (1 + lam) - f))
    return 1 / (rho ** (2 * n) + (1 - rho ** (2 * n)) * floor)


def lossy_meff(f, lam, copy_loss):
    """Prop. 3.1 recursion with a copying loss: V_n = (1 - f a)^2 (V_{n-1} + tau2_n) + a^2, V = N / m_eff.

    tau2_n is the per-generation increase of N/m_eff in a distillation-only control (no fresh data,
    KL only), i.e. what re-learning the previous model from scratch loses. tau2 = 0 gives Prop. 3.1.
    Returns m_eff / N for generations 0..len(copy_loss).
    """
    value, out = 1.0, [1.0]
    for n, tau2 in enumerate(copy_loss, start=1):
        strength = lam[n - 1] if isinstance(lam, (list, tuple)) else lam  # per-generation schedule allowed
        a = 1 / (1 + strength)
        value = (1 - f * a) ** 2 * (value + tau2) + a * a
        out.append(1 / value)
    return out


def model_config(c):
    return {k: c[k] for k in ('vocab_size', 'length', 'layers', 'width', 'heads', 'dropout')}


def check_data(c, data, verify=False, required=0):
    data = Path(data)
    manifest = read(data / 'manifest.json')
    if manifest['preparation'] != {k: c[k] for k in DATA_KEYS}:
        raise ValueError('Prepared dataset/tokenizer differs from this configuration.')
    for split in ('train', 'validation', 'test'):
        ids = np.load(data / f'{split}.npy', mmap_mode='r')
        lengths = np.load(data / f'{split}_lengths.npy', mmap_mode='r')
        need = required if split == 'train' else c['eval_stories']
        if ids.shape != (len(lengths), c['length'] + 1) or len(ids) < need:
            raise ValueError(f'{split}: need at least {need:,} stories with the configured shape.')
    if verify:
        for name, expected in manifest['files'].items():
            if file_hash(data / name) != expected:
                raise ValueError(f'Prepared file checksum differs: {name}')
    return manifest
