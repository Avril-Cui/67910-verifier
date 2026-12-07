import hashlib
import math
import json
from pathlib import Path

import numpy as np

PAD, BOS, EOS = 0, 1, 2
DATA_KEYS = ('dataset', 'split_seed', 'tokenizer_stories', 'vocab_size', 'length')
# Optional data keys (prepare.py): recorded only when present, so TinyStories manifests stay valid.
OPTIONAL_DATA_KEYS = ('dataset_config', 'unit', 'heldout_articles')


def preparation(c):
    return {k: c[k] for k in DATA_KEYS + tuple(k for k in OPTIONAL_DATA_KEYS if k in c)}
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
# matched_masks true: the teacher runs in training mode with the student's dropout masks (same random stream), so the
# anchor compares the two networks under the same mask. An exact copy then has zero KL and zero gradient under every
# mask (the copy step is idempotent), while both terms keep dropout. Costs nothing extra. With an eval-mode teacher
# (the default) a dropout student is pulled towards a network it is not, so even a warm copy drifts each generation.
# anchor_temperature T > 0 (default 1): the KL anchor compares the two models at temperature T, i.e. both sets of logits
# are divided by T, and the KL is multiplied by T^2 (the distillation scaling). An exact copy still has zero KL and zero
# gradient. T > 1 gives low-probability tokens more weight in the anchor, T < 1 less. It changes only the training loss:
# the synthetic stories, the anchor contexts and the reported validation KL stay at temperature 1.
# null_step_tolerance t in (0, 1e-4] nats per token (off by default): a step whose loss is below t is not applied and
# leaves the AdamW state as it was. At an exact copy with matched masks the anchor's loss and gradient are zero, but
# AdamW still moves the weights: it applies the momentum it carried, and once its second-moment estimate has decayed it
# rescales rounding-level gradients to steps of the size of the learning rate. A copy-only control then drifts for a
# reason that has nothing to do with copying, and the drift grows with the learning rate and the number of steps. With
# this option such a control stays at its teacher, bit for bit. A fit with a cross-entropy term is unaffected, since its
# loss is never that small.
OPTIMIZER_KEYS = ('learning_rate', 'weight_decay', 'warmup_steps', 'lr_decay', 'carry_optimizer', 'matched_masks',
                  'anchor_temperature', 'null_step_tolerance')
# synthetic_temperature T in [0, 2] (default 1): from generation 1 on, the (1-f)N synthetic training stories are sampled
# from the previous model at temperature T (logits / T; T = 0 is greedy decoding). The anchor contexts and the KL
# target stay at temperature 1. For a Gaussian, tempering keeps the mean and scales the variance by T, so the
# synthetic noise term of the theory shrinks by T: V' = (1 - f a)^2 V + a^2 (f + (1 - f) T).
# Diagnostic variants (oracles that the fixed-budget setting does not allow; they locate where information is lost):
# batch 'fresh': the training batch is only the fN fresh stories, as if provenance were known and the synthetic rows
#   removed. With schedule 'growing_fresh' (lambda_n = (1 + n f)/f - 1) the exact-copy theory gives m_eff/N = 1 + n f.
# batch 'cumulative': the training batch is every real story received so far, order[:M_n], as if all data were
#   archived; no synthetic rows and no anchor (lambda 0). A from-scratch fit on these rows is the sweep fit at M_n.
# early_stop true: train for up to max_epochs and keep the epoch with the best validation NLL, as the sweep does
#   (needs a constant learning rate). With batch 'cumulative' and init 'warm' this is the sweep recipe started from
#   the previous weights, so it measures what warm-starting alone costs.
# anchor_previous_real true: the real stories of the previous generation are added to the KL contexts (it keeps one
#   generation of real data, which the setting forbids): does protecting recently learned real contexts close the gap?
# fresh_count b (with batch 'fresh'): each generation's batch is b fresh stories instead of fN, taken from
#   order[fresh_start + (n-1) b : fresh_start + n b]; fresh_start defaults to N. Used to measure what a batch of a given
#   size adds to a fixed model: with the anchor at lambda = m/b for a model worth m stories, the exact-copy theory
#   gives m + b. fresh_start is the number of real stories the starting model has already seen (engaging/start_from.py
#   makes a later generation of an earlier run the starting model).
# fresh_start alone (with the usual 'mixed' batch): the batch keeps its fN fresh stories, taken from
#   order[fresh_start + (n-1) fN : fresh_start + n fN]. With fresh_start = N + K fN, generation 1 of a run started
#   from generation K of a mixed learner gets exactly the fresh stories of that learner's generation K+1.
BATCHES = ('mixed', 'fresh', 'cumulative')
# shrink_perturb [s, e] (warm start only): before each generation's fit the warm-started weights become
#   s * previous + e * (a fresh random initialization), as in Ash & Adams (2020); the anchor's teacher is unchanged.
# anchor_space 'ewc' or 'l2' (warm start, with an anchor): the KL anchor is replaced by its second-order expansion in
#   weight space, strength * 1/2 sum_j F_j (theta_j - theta_prev_j)^2 per token, with F the diagonal Fisher of the
#   previous model per token (model.diagonal_fisher, once per generation, on up to FISHER_STORIES of the training and
#   anchor contexts); 'l2' puts the mean of F on every weight. The model is then never trained toward its own outputs
#   through the anchor (EWC, Kirkpatrick et al. 2017; for a Gaussian model it is the KL anchor exactly).
# strength_factor k > 0: every generation's anchor strength (constant or scheduled) is multiplied by k, e.g. to give
#   the weight-space anchor, whose diagonal Fisher drops most of the curvature, the KL anchor's effective strength.
DIAGNOSTIC_KEYS = ('batch', 'early_stop', 'anchor_previous_real', 'fresh_count', 'fresh_start', 'shrink_perturb',
                   'anchor_space', 'strength_factor')
ANCHOR_SPACES = ('kl', 'ewc', 'l2')
FISHER_STORIES = 8192
VARIANT_KEYS = {'name', 'lambda', 'anchor_factor', 'epoch_factor', 'fresh', 'ce', 'seeds', 'control', 'schedule',
                'init', 'synthetic_temperature', *DIAGNOSTIC_KEYS, *OPTIMIZER_KEYS}
OPTIONAL_KEYS = {'seeds', 'control', 'schedule', 'lambda', 'init', 'synthetic_temperature', *DIAGNOSTIC_KEYS,
                 *OPTIMIZER_KEYS}
SCHEDULES = ('constant', 'growing', 'growing_fresh')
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
        if not isinstance(v.get('matched_masks', False), bool):
            raise ValueError(f'variant {v["name"]}: matched_masks must be true or false.')
        anchor_temperature = v.get('anchor_temperature', 1.0)
        if isinstance(anchor_temperature, bool) or not isinstance(anchor_temperature, (int, float)) \
                or not 0 < anchor_temperature <= 100:
            raise ValueError(f'variant {v["name"]}: anchor_temperature must be a number in (0, 100].')
        tolerance = v.get('null_step_tolerance', 1e-7)
        if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)) or not 0 < tolerance <= 1e-4:
            raise ValueError(f'variant {v["name"]}: null_step_tolerance must be a number in (0, 1e-4] nats per token.')
        kind, no_anchor = v.get('batch', 'mixed'), v.get('schedule', 'constant') == 'constant' and v.get('lambda') == 0
        if kind not in BATCHES or not all(isinstance(v.get(k, False), bool) for k in ('early_stop', 'anchor_previous_real')):
            raise ValueError(f'variant {v["name"]}: batch must be one of {BATCHES}; early_stop and '
                             f'anchor_previous_real are booleans.')
        if kind != 'mixed' and not (v['fresh'] and v['ce'] and 'synthetic_temperature' not in v):
            raise ValueError(f'variant {v["name"]}: batch "{kind}" trains on fresh data with the cross-entropy and '
                             f'has no synthetic rows.')
        if kind == 'cumulative' and not (no_anchor and v['anchor_factor'] == 0):
            raise ValueError(f'variant {v["name"]}: batch "cumulative" has no anchor (lambda 0, anchor_factor 0).')
        if v.get('early_stop') and v.get('lr_decay', 'constant') != 'constant':
            raise ValueError(f'variant {v["name"]}: early_stop needs a constant learning rate.')
        if v.get('anchor_previous_real') and (no_anchor or not v['fresh']):
            raise ValueError(f'variant {v["name"]}: anchor_previous_real needs a KL anchor and fresh data.')
        if 'fresh_count' in v or 'fresh_start' in v:
            count, start = v.get('fresh_count'), v.get('fresh_start', c['stories'])
            whole = lambda x: isinstance(x, int) and not isinstance(x, bool)
            sized = kind == 'fresh' and whole(count) and count >= 1      # a batch of its own size
            moved = kind == 'mixed' and count is None and v['fresh']     # the usual mixed batch, later in the data
            if not (sized or moved) or not whole(start) or start < c['stories']:
                raise ValueError(f'variant {v["name"]}: fresh_count (a positive integer) needs batch "fresh"; '
                                 f'fresh_start (an integer >= stories) needs it too, or a mixed batch with fresh data.')
        if v.get('anchor_space', 'kl') not in ANCHOR_SPACES:
            raise ValueError(f'variant {v["name"]}: anchor_space must be one of {ANCHOR_SPACES}.')
        if v.get('anchor_space', 'kl') != 'kl' and (v.get('init', 'scratch') != 'warm' or no_anchor
                                                    or v.get('matched_masks') or 'anchor_temperature' in v):
            raise ValueError(f'variant {v["name"]}: a weight-space anchor needs a warm start and an anchor, and does '
                             f'not use matched_masks or anchor_temperature (there is no KL term).')
        factor = v.get('strength_factor', 1)
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not factor > 0:
            raise ValueError(f'variant {v["name"]}: strength_factor must be a positive number.')
        if 'shrink_perturb' in v:
            sp = v['shrink_perturb']
            if v.get('init', 'scratch') != 'warm' or not isinstance(sp, list) or len(sp) != 2 \
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) for x in sp) \
                    or not (0 < sp[0] <= 1 and 0 <= sp[1] <= 1):
                raise ValueError(f'variant {v["name"]}: shrink_perturb is [shrink in (0, 1], noise in [0, 1]] and '
                                 f'needs a warm start.')
        temperature = v.get('synthetic_temperature', 1.0)
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
            raise ValueError(f'variant {v["name"]}: synthetic_temperature must be a number in [0, 2] (0 = greedy).')
        if not isinstance(v.get('carry_optimizer', False), bool) or (
                v.get('carry_optimizer') and v.get('init', 'scratch') != 'warm'):
            raise ValueError(f'variant {v["name"]}: carry_optimizer is a boolean and needs init "warm".')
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
    f = c['fresh_fraction']
    factor = v.get('strength_factor', 1)       # DIAGNOSTIC_KEYS; 1 for every earlier run
    if v.get('schedule', 'constant') == 'growing':
        return factor * ((1 + generation * f * f) / f - 1)
    if v.get('schedule') == 'growing_fresh':    # optimal when the batch is the fN fresh rows only: a_n = f/(1 + n f)
        return factor * ((1 + generation * f) / f - 1)
    return factor * v['lambda']


def growing_meff(f, n):
    """Prop. 4.2 with an exact anchor: m_eff / N = 1 + n f^2."""
    return 1 + n * f * f


def optimizer_settings(c, v=None):
    """Optimizer for a fit: the shared settings, with a variant's overrides (used from generation 1 on).
    matched_masks, anchor_temperature and null_step_tolerance are recorded only when the variant sets them, so earlier
    runs' recorded settings are unchanged."""
    v = v or {}
    out = dict(learning_rate=v.get('learning_rate', c['learning_rate']),
               weight_decay=v.get('weight_decay', c['weight_decay']),
               warmup_steps=v.get('warmup_steps', c['warmup_steps']), lr_decay=v.get('lr_decay', 'constant'),
               carry_optimizer=v.get('carry_optimizer', False))
    if v.get('matched_masks'):
        out['matched_masks'] = True
    if 'anchor_temperature' in v:
        out['anchor_temperature'] = v['anchor_temperature']
    if 'null_step_tolerance' in v:
        out['null_step_tolerance'] = v['null_step_tolerance']
    return out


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
    custom = [v.get('fresh_start', c['stories']) + c['generations'] * v.get('fresh_count', fresh_count(c))
              for v in c['variants'] if 'fresh_count' in v or 'fresh_start' in v]
    return max([reset_offset(c) + c['generations'] * c['stories']] + custom)


def fresh_rows(order, c, v, generation):
    """Fresh stories of a variant with its own batch size (fresh_count) or place in the data (fresh_start), see
    DIAGNOSTIC_KEYS. Without fresh_count the batch has the usual fN fresh stories."""
    count = v.get('fresh_count', fresh_count(c))
    start = v.get('fresh_start', c['stories']) + (generation - 1) * count
    return order[start:start + count]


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


def lossy_meff(f, lam, copy_loss, noise=1.0):
    """Prop. 3.1 recursion with a copying loss: V_n = (1 - f a)^2 (V_{n-1} + tau2_n) + a^2 s, V = N / m_eff.

    tau2_n is the per-generation increase of N/m_eff in a distillation-only control (no fresh data,
    KL only), i.e. what re-learning the previous model from scratch loses. tau2 = 0 gives Prop. 3.1.
    s (`noise`) is the batch noise in V units: sigma^2 (f + (1 - f) / M) for synthetic multiplicity M
    (see multiplicity_noise); the paper's setting M = 1 is s = 1.
    Returns m_eff / N for generations 0..len(copy_loss).
    """
    value, out = 1.0, [1.0]
    for n, tau2 in enumerate(copy_loss, start=1):
        strength = lam[n - 1] if isinstance(lam, (list, tuple)) else lam  # per-generation schedule allowed
        a = 1 / (1 + strength)
        value = (1 - f * a) ** 2 * (value + tau2) + a * a * noise
        out.append(1 / value)
    return out


def multiplicity_noise(f, multiplicity, sigma2=1.0):
    """Batch noise s = sigma^2 (f + (1 - f) / M): fresh rows carry f sigma^2, the synthetic rows (total weight
    1 - f, M samples per row) carry (1 - f) sigma^2 / M of pure noise. M = inf is an exact KL to the predecessor."""
    return sigma2 * (f + (1 - f) / multiplicity)


def effective_step(f, previous, current, noise=1.0, tau2=0.0):
    """Invert one step of lossy_meff: the steps a with (1 - f a)^2 (V_prev + tau2) + a^2 s = V_cur.

    Arguments are V = N / m_eff. Returns (short, long) roots, short <= a* <= long, where a* = f V' / (s + f^2 V')
    (V' = V_prev + tau2) is the optimal step; (nan, nan) if V_cur is below the smallest attainable risk (the
    generation beat the recursion's optimum). A step that undershoots is the short root."""
    inherited = previous + tau2
    A, B, C = f * f * inherited + noise, -2 * f * inherited, inherited - current
    disc = B * B - 4 * A * C
    if disc < 0:
        return math.nan, math.nan
    root = math.sqrt(disc)
    return (-B - root) / (2 * A), (-B + root) / (2 * A)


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
    if manifest['preparation'] != preparation(c):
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
