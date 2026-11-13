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


# Per-variant optimizer overrides, applied from generation 1 on (generation 0 and the sweep keep the shared
# settings, so the learning curve still converts cross-entropy to m_eff).
# carry_optimizer: start from the AdamW state the previous generation ended with (warm start only).
# lr_generation_decay c: the peak learning rate of generation n >= 1 is learning_rate / (1 + c (n - 1)), so later
# generations take smaller steps from their predecessor (the optimizer analogue of the anchor weight a_n ~ 1/n).
# dropout p: the student's dropout from generation 1 on (generation 0 and the sweep keep the shared value). Dropout
# makes the trained network differ from the eval-mode teacher, so even a warm start's copy objective moves the model
# off its predecessor every generation; p = 0 removes that drift.
# kl_without_dropout true: the student keeps its dropout for the CE (data) term but runs without it for the KL (anchor)
# term, so the anchor compares like with like (both networks in eval mode) and an exact copy has zero KL gradient,
# while the data fit stays regularized. Costs one extra student pass on the train rows when both terms are on.
OPTIMIZER_KEYS = ('learning_rate', 'weight_decay', 'warmup_steps', 'lr_decay', 'carry_optimizer', 'lr_generation_decay',
                  'dropout', 'kl_without_dropout', 'matched_masks')
# matched_masks true: the teacher runs in training mode with the student's dropout masks (same random stream), so the
# anchor compares the two networks under the same mask. An exact copy then has zero KL and zero gradient under every
# mask (the copy step is idempotent), while both terms keep dropout. Costs nothing extra.
VARIANT_KEYS = {'name', 'lambda', 'anchor_factor', 'epoch_factor', 'fresh', 'ce', 'seeds', 'control', 'schedule',
                'init', 'teacher', 'anchor', 'lambda_max', *OPTIMIZER_KEYS}
OPTIONAL_KEYS = {'seeds', 'control', 'schedule', 'lambda', 'init', 'teacher', 'anchor', 'lambda_max', *OPTIMIZER_KEYS}
# lambda_max (growing schedule only): lambda_n = min((1 + n f^2)/f - 1, lambda_max), i.e. grow, then hold.
# anchor "kl" (default): the KL term in the loss. anchor "weights": no KL term; the generation fine-tunes from the
# previous weights on its batch and the new model is previous + a_n (fine-tuned - previous) with a_n = 1 / (1 + lambda_n),
# the closed-form minimizer of the anchored objective when both terms are quadratic (exact in the Gaussian model).
ANCHORS = ('kl', 'weights')
SCHEDULES = ('constant', 'growing')
INITS = ('scratch', 'warm')  # random parameters each generation, or start from the previous model's weights
LR_DECAYS = ('constant', 'cosine')  # after warmup: hold the peak, or cosine-decay to 0 by the last step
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
        if v.get('lr_decay', 'constant') not in LR_DECAYS:
            raise ValueError(f'variant {v["name"]}: lr_decay must be one of {LR_DECAYS}.')
        if not (np.isfinite(v.get('learning_rate', 1.0)) and v.get('learning_rate', 1.0) > 0
                and np.isfinite(v.get('weight_decay', 0.0)) and v.get('weight_decay', 0.0) >= 0
                and isinstance(v.get('warmup_steps', 1), int) and v.get('warmup_steps', 1) >= 1):
            raise ValueError(f'variant {v["name"]}: learning_rate > 0, weight_decay >= 0, integer warmup_steps >= 1.')
        if 'dropout' in v and (isinstance(v['dropout'], bool) or not isinstance(v['dropout'], (int, float))
                               or not 0 <= v['dropout'] < 1):
            raise ValueError(f'variant {v["name"]}: dropout must be in [0, 1).')
        if 'lambda_max' in v and (v.get('schedule') != 'growing' or not isinstance(v['lambda_max'], (int, float))
                                  or isinstance(v['lambda_max'], bool) or v['lambda_max'] <= 0):
            raise ValueError(f'variant {v["name"]}: lambda_max needs the growing schedule and a positive number.')
        if not isinstance(v.get('matched_masks', False), bool) or (
                v.get('matched_masks') and (v.get('kl_without_dropout') or v.get('anchor') == 'weights')):
            raise ValueError(f'variant {v["name"]}: matched_masks must be true or false, and cannot be combined with '
                             f'kl_without_dropout or the weight-space anchor.')
        if not isinstance(v.get('kl_without_dropout', False), bool):
            raise ValueError(f'variant {v["name"]}: kl_without_dropout must be true or false.')
        decay = v.get('lr_generation_decay', 0)
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not np.isfinite(decay) or decay < 0:
            raise ValueError(f'variant {v["name"]}: lr_generation_decay must be a number >= 0.')
        if v.get('anchor', 'kl') not in ANCHORS:
            raise ValueError(f'variant {v["name"]}: anchor must be one of {ANCHORS}.')
        if v.get('anchor') == 'weights' and (v.get('init', 'scratch') != 'warm' or v['anchor_factor'] or not v['ce']
                                             or not v['fresh'] or v.get('kl_without_dropout')):
            raise ValueError(f'variant {v["name"]}: the weight-space anchor needs init "warm", anchor_factor 0, '
                             f'fresh and ce true, and no kl_without_dropout.')
        if not isinstance(v.get('carry_optimizer', False), bool) or (
                v.get('carry_optimizer') and v.get('init', 'scratch') != 'warm'):
            raise ValueError(f'variant {v["name"]}: carry_optimizer is a boolean and needs init "warm".')
        if 'teacher' in v:
            # Teacher-state probe: one copy-only generation from an external checkpoint.
            if v['fresh'] or v['ce'] or v.get('init', 'scratch') != 'scratch' or 'control' in v:
                raise ValueError(f'variant {v["name"]}: a teacher probe must be copy-only (fresh=false, ce=false, '
                                 f'scratch init, no control).')
            if not isinstance(v['teacher'], str) or not Path(v['teacher']).is_absolute() or not Path(v['teacher']).is_file():
                raise ValueError(f'variant {v["name"]}: teacher must be an absolute path to an existing model.pt.')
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
        return min((1 + generation * f * f) / f - 1, v.get('lambda_max', float('inf')))
    return v['lambda']


def schedule_strengths(c, v, generations):
    """lambda_1..lambda_G of a variant (for theory curves with a per-generation schedule)."""
    return [variant_strength(c, v, n) for n in range(1, generations + 1)]


def weight_step(c, v, generation):
    """Step a_n = 1 / (1 + lambda_n) of the weight-space anchor (None for the KL anchor)."""
    if v is None or v.get('anchor', 'kl') != 'weights':
        return None
    return 1 / (1 + variant_strength(c, v, generation))


def growing_meff(f, n):
    """Prop. 4.2 with an exact anchor: m_eff / N = 1 + n f^2."""
    return 1 + n * f * f


def optimizer_settings(c, v=None, generation=1):
    """Optimizer for a fit: the shared settings, with a variant's overrides (used from generation 1 on).

    With `lr_generation_decay` c the peak learning rate falls across generations, learning_rate / (1 + c (n - 1));
    generation 1 keeps the full rate. The key is recorded only when the variant sets it, so earlier runs' recorded
    settings are unchanged."""
    v = v or {}
    out = dict(learning_rate=v.get('learning_rate', c['learning_rate']),
               weight_decay=v.get('weight_decay', c['weight_decay']),
               warmup_steps=v.get('warmup_steps', c['warmup_steps']), lr_decay=v.get('lr_decay', 'constant'),
               carry_optimizer=v.get('carry_optimizer', False))
    if 'lr_generation_decay' in v:
        decay = v['lr_generation_decay']
        out.update(learning_rate=out['learning_rate'] / (1 + decay * (max(generation, 1) - 1)),
                   lr_generation_decay=decay)
    if 'dropout' in v:
        out['dropout'] = v['dropout']
    if v.get('kl_without_dropout'):
        out['kl_without_dropout'] = True
    if v.get('matched_masks'):
        out['matched_masks'] = True
    return out


def variant_generations(c, v):
    """Last generation a variant trains: a teacher probe runs generation 1 only."""
    return 1 if v is not None and v.get('teacher') else c['generations']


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


def plateau_meff(f, lam, tau2):
    """Fixed point of the lossy recursion with constant lambda and constant copy loss tau2, as m_eff / N.

    V* = (rho^2 tau2 + a^2) / (1 - rho^2) with a = 1/(1+lam), rho = 1 - f a. tau2 = 0 gives the Prop. 3.1 floor.
    """
    a = 1 / (1 + lam)
    rho2 = (1 - f * a) ** 2
    return (1 - rho2) / (rho2 * tau2 + a * a)


def copy_loss(meff):
    """Copy loss from a copy-only control's m_eff / N sequence (generation 0 first).

    Returns dict(per_generation=tau2_n for n >= 1, where V_n = meff[0]/meff[n] and tau2_n = V_n - V_{n-1};
    first=tau2_1; steady=OLS slope of V_n on n over n >= 1 (needs >= 3 points), steady_se its standard error).
    Generation 1 copies the real-data fit and often differs (self-distillation can even gain), so the steady
    value excludes it.
    """
    meff = np.asarray(meff, dtype=float)
    value = meff[0] / meff
    per = np.diff(value)
    out = dict(per_generation=per.tolist(), first=float(per[0]) if len(per) else None, steady=None, steady_se=None)
    n = np.arange(1, len(value))
    if len(n) >= 2:
        slope, intercept = np.polyfit(n, value[1:], 1)
        out['steady'] = float(slope)
        if len(n) >= 3:
            residual = value[1:] - (slope * n + intercept)
            out['steady_se'] = float(np.sqrt(residual @ residual / (len(n) - 2) / np.sum((n - n.mean()) ** 2)))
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
