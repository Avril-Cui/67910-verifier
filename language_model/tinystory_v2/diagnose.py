"""Where does the anchored learner fall short of the reference models? Evaluation of saved models only, no training.

  python -m language_model.tinystory_v2.diagnose --pool ~/orcd/pool/recursive-lm --data $TS_DATA --out OUT

For every saved generation of the LEARNERS and for every model of the learning-curve sweep (the reference models,
trained from scratch on m real stories), it measures on the held-out stories:

  frequency  test NLL by how common the target token is: the test tokens are split into BUCKETS groups of equal token
             mass, from the most to the least frequent token types. For each group the learner's NLL is converted
             to an effective sample size on that group's own learning curve. Even knowledge gives the same m_eff in
             every group; a learner that accumulates common patterns but not rare ones falls behind in the rare groups.
  position   the same by position in the story (bins of POSITION_BIN tokens).
  calibration  test and validation NLL with the logits divided by each of TEMPERATURES; the best temperature is chosen
             on validation. If rescaling helps the learner more than the reference models, part of its shortfall is
             miscalibration, not missing knowledge.
  forgetting for the first learner source: NLL of every generation's model on the fresh stories of generations
             FORGET_BATCHES (FORGET_STORIES each). Stories of a later generation are unseen; at its own generation
             they were just trained on; afterwards they show what is kept.
  training   from each generation's metrics.json: training cross-entropy on the fresh and synthetic rows, KL to the
             previous model on the anchored contexts (final epoch, with dropout) and on held-out stories.

Writes OUT/diagnose.json after every model (a rerun skips what is done), OUT/tokens/<model>.npy (summed NLL by token
id, so other groupings can be made later) and, at the end, OUT/diagnose.npz with those arrays stacked.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .analysis import Curve
from .common import model_config, read, reference_rows, write
from .diversity import model_path
from .model import autocast, evaluate, load_model, tensors

# (run folder under the pool, seed) pairs that share a task name; `fallback` is used if no source exists. The first
# learner's first source is used for `forgetting`. Runs or generations that do not exist (yet) are skipped, and a
# later rerun scores them.
LEARNERS = [
    dict(key='matched', label='Warm start, matched masks, growing anchor', task='wm_grow',
         sources=[('ts2-warmmatch-f50', 3100), ('ts2-warmmatch2-f50', 3101), ('ts2-warmmatch3-f50', 3102)]),
    dict(key='evalmode', label='Warm start, eval-mode teacher, growing anchor', task='wf_grow',
         sources=[('ts2-warmeval-g20-f50', 3100), ('ts2-warmeval-g20-f50', 3101)]),
    dict(key='scratch', label='From scratch, growing anchor, both fixes', task='klgrowctx2ep2',
         sources=[('ts2-growing-ctx2ep2-g20', 3100), ('ts2-growing-ctx2ep2-g20', 3101)]),
    dict(key='noanchor', label='Warm start, no anchor', task='wf_unreg',
         sources=[('ts2-warm24-f50', 3100)], fallback=[('ts2-warm12-f50', 3100)]),
    # The diagnostic training run (config_warm_oracles.json) and the fewer-epochs run; scored once they exist.
    dict(key='fresh_only', label='Fresh rows only, anchor for that batch', task='wo_fresh', sources=[('ts2-oracles-f50', 3100)]),
    dict(key='previous_real', label='Matched masks + previous real stories as KL contexts', task='wr_prev',
         sources=[('ts2-oracles-f50', 3100)]),
    dict(key='archive', label='All real data so far, warm start, early stopping', task='wo_cumulative',
         sources=[('ts2-oracles-f50', 3100)]),
    dict(key='archive_recipe', label="All real data so far, warm start, the learner's optimizer", task='wo_recipe',
         sources=[('ts2-oracles-f50', 3100)]),
    dict(key='epochs1', label='Matched masks, 1x epochs', task='we_e1', sources=[('ts2-epochs-f50', 3100)]),
]
SWEEP = 'ts2-sweep'
TEMPERATURES = (.85, .9, .95, 1., 1.05, 1.1, 1.15)
BUCKETS = 5
POSITION_BIN = 64
FORGET_BATCHES = (0, 1, 4, 8, 12, 16, 20)
FORGET_STORIES = 1024


@torch.no_grad()
def profile(model, rows, lengths, c, device):
    """Summed NLL over the stories: at each temperature, and at temperature 1 by target token id and position bin."""
    model.eval()
    bins = c['length'] // POSITION_BIN + 1
    zeros = lambda n: torch.zeros(n, dtype=torch.float64, device=device)
    by_temperature, by_token, token_count = zeros(len(TEMPERATURES)), zeros(c['vocab_size']), zeros(c['vocab_size'])
    by_position, position_count = zeros(bins), zeros(bins)
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        with autocast(device):
            logits = model(ids[:, :-1])
        logits, targets = logits[mask].float(), ids[:, 1:][mask]
        position = torch.arange(mask.shape[1], device=device)[None].expand_as(mask)[mask] // POSITION_BIN
        for i, temperature in enumerate(TEMPERATURES):
            nll = F.cross_entropy(logits / temperature, targets, reduction='none').double()
            by_temperature[i] += nll.sum()
            if temperature == 1:
                by_token.index_add_(0, targets, nll)
                by_position.index_add_(0, position, nll)
        token_count.index_add_(0, targets, torch.ones_like(targets, dtype=torch.float64))
        position_count.index_add_(0, position, torch.ones_like(position, dtype=torch.float64))
    numpy = lambda x: x.cpu().numpy()
    return dict(temperature=numpy(by_temperature), token=numpy(by_token), token_count=numpy(token_count),
                position=numpy(by_position), position_count=numpy(position_count))


def token_counts(rows, lengths, c):
    """How many test tokens have each target token id, and how many fall in each position bin."""
    by_token = np.zeros(c['vocab_size'])
    by_position = np.zeros(c['length'] // POSITION_BIN + 1)
    for row, size in zip(np.asarray(rows), np.asarray(lengths)):
        np.add.at(by_token, row[1:int(size) + 1].astype(np.int64), 1)
        np.add.at(by_position, np.arange(int(size)) // POSITION_BIN, 1)
    return dict(token=by_token, position=by_position)


def frequency_buckets(count, buckets=BUCKETS):
    """Token ids grouped from the most to the least frequent so that each group holds about the same number of test
    tokens. Returns a list of id arrays (fewer than `buckets` if a few token types dominate)."""
    order = np.argsort(-count, kind='stable')
    order = order[count[order] > 0]
    mass = np.cumsum(count[order]) / count.sum()
    group = np.minimum((mass - 1e-12) * buckets, buckets - 1).astype(int)   # a type goes where its mass ends
    return [order[group == b] for b in range(buckets) if np.any(group == b)]


def sources(pool, learner):
    """The learner's runs that exist under the pool (its fallback runs if none of the listed ones does)."""
    found = [(run, seed) for run, seed in learner['sources'] if (pool / run / 'config.json').exists()]
    return found or [(run, seed) for run, seed in learner.get('fallback', []) if (pool / run / 'config.json').exists()]


def models(pool, learners, sweep):
    """Every model to score: (name, record, run config, checkpoint path). Missing checkpoints are skipped."""
    out = []
    root = pool / sweep
    if (root / 'config.json').exists():
        c = read(root / 'config.json')
        for size in c['sweep_sizes']:
            for seed in c['seeds']:
                path = root / f'sweep_m{size}_s{seed}/fit/model.pt'
                if (path.parent / 'metrics.json').exists():
                    out.append((f'reference/m{size}/s{seed}', dict(kind='reference', size=size, seed=seed), c, path))
    for learner in learners:
        if not sources(pool, learner):
            print(f'{learner["key"]}: no run found ({", ".join(run for run, _ in learner["sources"])}), skipped', flush=True)
        for run, seed in sources(pool, learner):
            root = pool / run
            c = read(root / 'config.json')
            for generation in range(c['generations'] + 1):
                path = model_path(root, learner['task'], seed, generation)
                if (path.parent / 'metrics.json').exists():
                    out.append((f'{learner["key"]}/s{seed}/g{generation:02d}',
                                dict(kind=learner['key'], seed=seed, generation=generation, run=run), c, path))
    return out


def training_table(pool, learners):
    """Per generation, from metrics.json: how hard the batch is fitted and how far the model moved."""
    table = {}
    for learner in learners:
        for run, seed in sources(pool, learner):
            root = pool / run
            rows = []
            for generation in range(1, read(root / 'config.json')['generations'] + 1):
                path = root / f'{learner["task"]}_s{seed}/g{generation:02d}/metrics.json'
                if not path.exists():
                    break
                m = read(path)
                last, d = m['history'][-1], m.get('diagnostics') or {}
                rows.append(dict(generation=generation, strength=m.get('strength'), epochs=len(m['history']),
                                 best_epoch=d.get('best_epoch'), test_nll=m['test_nll'],
                                 validation_nll=m['validation_nll'], train_ce=last.get('train_ce'),
                                 train_kl_anchored_contexts=last.get('train_kl'),
                                 validation_kl_to_previous=last.get('validation_kl_to_previous'),
                                 train_nll_fresh_rows=d.get('train_nll_reference_rows'),
                                 train_nll_synthetic_rows=d.get('train_nll_recursive_rows')))
            if rows:
                table[f'{learner["key"]}/s{seed}'] = rows
    return table


def forgetting(pool, data, learner, device, stories=FORGET_STORIES, batches=FORGET_BATCHES):
    """NLL of each generation's model on the fresh stories that generation k received, for k in `batches`."""
    run, seed = sources(pool, learner)[0]
    root = pool / run
    c = read(root / 'config.json')
    rows = np.load(data / 'train.npy', mmap_mode='r')
    lengths = np.load(data / 'train_lengths.npy', mmap_mode='r')
    order = np.random.default_rng(seed).permutation(len(rows))
    batches = [k for k in batches if k <= c['generations']]
    held = {}
    for k in batches:
        index = np.sort(reference_rows(order, c, k, 'kl')[:stories])
        held[k] = (np.array(rows[index]), np.array(lengths[index]))
    matrix = []
    for generation in range(c['generations'] + 1):
        path = model_path(root, learner['task'], seed, generation)
        if not (path.parent / 'metrics.json').exists():
            break
        model = load_model(c, device, path).eval().requires_grad_(False)
        matrix.append([evaluate(model, *held[k], c, device) for k in batches])
        print(f'forgetting g{generation:02d}: ' + '  '.join(f'{v:.3f}' for v in matrix[-1]), flush=True)
        del model
    return dict(run=run, seed=seed, stories=stories, batch_generations=batches, nll=matrix,
                note='nll[m][j]: generation m model on the fresh stories of generation batch_generations[j]')


def summarize(result, tokens, counts):
    """Bucket NLLs, calibration and per-bucket effective sample sizes from the per-model sums."""
    entries = result['entries']
    buckets = frequency_buckets(counts['token'])
    result['buckets'] = [dict(token_types=int(len(b)), share_of_test_tokens=float(counts['token'][b].sum() / counts['token'].sum()))
                         for b in buckets]
    keep = counts['position'] > 0
    for name, e in entries.items():
        e['bucket_nll'] = [float(tokens[name][b].sum() / counts['token'][b].sum()) for b in buckets]
        e['position_nll'] = (np.array(e['position_sum'])[keep] / counts['position'][keep]).tolist()
        best = int(np.argmin(e['validation_nll_by_temperature']))
        e.update(best_temperature=TEMPERATURES[best], test_nll=e['test_nll_by_temperature'][TEMPERATURES.index(1.)],
                 test_nll_calibrated=e['test_nll_by_temperature'][best])
    reference = [e for e in entries.values() if e['kind'] == 'reference']
    sizes = sorted({e['size'] for e in reference})
    if len(sizes) < 2:
        return result
    mean = lambda key, size: np.mean([np.array(e[key]) for e in reference if e['size'] == size], 0)
    curve = Curve(sizes, [mean('test_nll', m) for m in sizes])
    calibrated = Curve(sizes, [mean('test_nll_calibrated', m) for m in sizes])
    by_bucket = [Curve(sizes, [mean('bucket_nll', m)[b] for m in sizes]) for b in range(len(buckets))]
    result['reference'] = dict(sizes=sizes, test_nll=curve.nll.tolist(), test_nll_calibrated=calibrated.nll.tolist(),
                               bucket_nll=[c.nll.tolist() for c in by_bucket],
                               best_temperature=[float(np.mean([e['best_temperature'] for e in reference if e['size'] == m]))
                                                 for m in sizes])
    number = lambda value: None if np.isnan(value) else float(value)
    for e in entries.values():
        if e['kind'] != 'reference':
            n = e['stories']
            e.update(meff=number(curve.size(e['test_nll']) / n),
                     meff_calibrated=number(calibrated.size(e['test_nll_calibrated']) / n),
                     bucket_meff=[number(by_bucket[b].size(v) / n) for b, v in enumerate(e['bucket_nll'])])
    return result


def show(result):
    """The tables a reader needs, for the job log."""
    fmt = lambda v: '   -  ' if v is None else f'{v:6.2f}'
    if 'reference' in result:
        print('\nTest tokens by frequency of the target token: ' + ', '.join(
            f'group {i + 1}: {b["token_types"]} types, {100 * b["share_of_test_tokens"]:.0f}% of tokens'
            for i, b in enumerate(result['buckets'])))
        print('m_eff/N overall, after calibration, and within each frequency group (1 = most frequent tokens):')
    for name, e in sorted(result['entries'].items()):
        if e['kind'] != 'reference' and 'meff' in e and (e['generation'] % 2 == 0 or e['generation'] == 1):
            print(f'  {name:24s} overall {fmt(e["meff"])}  calibrated {fmt(e["meff_calibrated"])} (T={e["best_temperature"]:g})'
                  f'  groups ' + ' '.join(fmt(v) for v in e['bucket_meff']), flush=True)
    for key, rows in result.get('training', {}).items():
        print(f'\n{key}: generation, train NLL fresh / synthetic rows, test NLL, KL to previous on anchored / held-out contexts')
        for r in rows:
            g = lambda k: float('nan') if r[k] is None else r[k]
            print(f'  {r["generation"]:2d}  {g("train_nll_fresh_rows"):.3f} / {g("train_nll_synthetic_rows"):.3f}   '
                  f'{r["test_nll"]:.3f}   {g("train_kl_anchored_contexts"):.4f} / {g("validation_kl_to_previous"):.4f}')


def analyze(pool, data, out, device, learners=LEARNERS, sweep=SWEEP, forget_stories=FORGET_STORIES):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'tokens').mkdir(exist_ok=True)
    path = out / 'diagnose.json'
    result = read(path) if path.exists() else dict(entries={})
    settings = dict(temperatures=list(TEMPERATURES), buckets=BUCKETS, position_bin=POSITION_BIN, sweep=sweep,
                    learners=[dict(key=l['key'], label=l['label'], task=l['task'],
                                   sources=[list(s) for s in l['sources'] + l.get('fallback', [])]) for l in learners])
    if result.get('settings', settings) != settings:
        raise ValueError('Settings differ from the saved results. Use a new --out.')
    result['settings'] = settings
    todo = models(pool, learners, sweep)
    if not todo:
        raise ValueError(f'No finished models found under {pool}.')
    first = todo[0][2]
    splits = {split: (np.load(data / f'{split}.npy', mmap_mode='r')[:first['eval_stories']],
                      np.load(data / f'{split}_lengths.npy', mmap_mode='r')[:first['eval_stories']])
              for split in ('test', 'validation')}
    counts = token_counts(*splits['test'], first)
    for name, record, c, checkpoint in todo:
        if model_config(c) != model_config(first) or c['eval_stories'] != first['eval_stories']:
            raise ValueError(f'{name} uses a different model or evaluation set than the others.')
        file = out / 'tokens' / (name.replace('/', '_') + '.npy')
        if name in result['entries'] and file.exists():
            continue
        model = load_model(c, device, checkpoint).eval().requires_grad_(False)
        test = profile(model, *splits['test'], c, device)
        validation = profile(model, *splits['validation'], c, device)
        np.testing.assert_array_equal(test['token_count'], counts['token'])
        np.save(file, test['token'].astype(np.float32))
        result['entries'][name] = dict(
            record, stories=c['stories'],
            test_nll_by_temperature=(test['temperature'] / test['token_count'].sum()).tolist(),
            validation_nll_by_temperature=(validation['temperature'] / validation['token_count'].sum()).tolist(),
            position_sum=test['position'].tolist())
        write(path, result)
        e = result['entries'][name]
        print(f'{name}: test NLL {e["test_nll_by_temperature"][TEMPERATURES.index(1.)]:.4f}', flush=True)
        del model
    tokens = {name: np.load(out / 'tokens' / (name.replace('/', '_') + '.npy')).astype(np.float64)
              for name in result['entries']}
    result = summarize(result, tokens, counts)
    result['training'] = training_table(pool, learners)
    write(path, result)
    if 'forgetting' not in result and learners and sources(pool, learners[0]):
        result['forgetting'] = forgetting(pool, data, learners[0], device, forget_stories)
        write(path, result)
    names = sorted(tokens)
    np.savez_compressed(out / 'diagnose.npz', names=np.array(names), token_nll_sum=np.stack([tokens[n] for n in names]),
                        token_count=counts['token'])
    show(result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, required=True, help='folder holding the run folders (ts2-...)')
    parser.add_argument('--data', type=Path, required=True, help='prepared TinyStories data')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('Scoring needs a GPU allocation.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    analyze(args.pool.expanduser().resolve(), args.data.expanduser().resolve(), args.out.expanduser().resolve(), device)
    print(args.out.expanduser().resolve() / 'diagnose.json')


if __name__ == '__main__':
    main()
