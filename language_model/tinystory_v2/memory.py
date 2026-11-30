"""Does remembering counts help? A count memory in a fixed representation, beside a saved lineage. No LM is trained.

  python -m language_model.tinystory_v2.memory --pool ~/orcd/pool/recursive-lm --data $TS_DATA --out OUT

The learner carries one model from generation to generation, and gains about half of what the theory allows. This
asks whether evidence the model has not absorbed can be kept beside it, in a form that stays valid when the model
changes. It scores saved models only and feeds nothing back into the lineage.

The memory. A frozen map sends every context (story prefix) to one of G groups: the nearest of G centers in the
final-layer features of the generation-0 model, fitted once on the generation-0 stories. The memory is a table of
G x V numbers, how often each next token followed each group in real stories. The map never changes, so a count
written at generation 2 means the same thing at generation 20. No story is kept.

No provenance. A batch is fN real stories and (1-f)N stories sampled from the previous model, unlabelled. Counts add
over stories, so counts(real) = counts(batch) - counts(synthetic), and the second term is estimated from an
independent sample of the previous model (the run's extra KL contexts), rescaled to (1-f)N stories. The estimate is
unbiased, noisier than counting the real stories alone, and can be negative in single cells. It is stored as it is
and clipped at zero only when a prediction is formed.

The predictor. For a context c in group g,   p(y | c)  proportional to  p_LM(y | c) (O_gy + k) / (E_gy + k),
where O_gy is the memory's count (clipped at 0) and E_gy the count the LM expects: the memory's total for the group
times the LM's average prediction over the contexts of that group. With no memory, or when the LM already agrees with
it, the factor is 1. The strength k is the usual shrinkage of an observed/expected ratio: cells with little evidence
keep a factor near 1. The LM's average prediction is measured on the validation contexts (tokens not used), which the
LM never trained on; on its own training batch it would be biased toward that batch. k is chosen on validation with
two-fold cross-fitting (each half scored with the other half's averages), per memory, size and generation; if no k
beats the LM on validation the memory is not used. Test numbers use the averages of the whole validation set.

Arms, at every generation n, for each memory size G:
  LM          the saved model alone
  reset       LM + a memory holding generation n's corrected counts only
  cumulative  LM + a memory holding the corrected counts of generations 0..n
  oracle      LM + a memory holding the counts of every real story so far (true provenance; a ceiling, diagnostic only)
Reset and cumulative use the same map, the same table size and the same rule. The question is whether cumulative
increasingly beats reset as generations pass, and by how much it beats the LM alone.

Writes OUT/memory.json (and OUT/state.pt, the tables, so a rerun continues after the last finished generation).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .analysis import Curve
from .common import read, reference_rows, variant, write
from .diversity import model_path
from .model import atomic_save, autocast, load_model, sample, tensors

RUN, SEED, TASK, SWEEP = 'ts2-warmmatch-f50', 3100, 'wm_grow', 'ts2-sweep'
SETTINGS = dict(groups=[1024, 4096], cluster_tokens=400_000, cluster_iterations=20, reference_factor=2,
                strengths=[4, 16, 64, 256, 1024, 4096])
ARMS = ('reset', 'cumulative', 'oracle')


def batches(rows, lengths, c, device):
    for start in range(0, len(rows), c['eval_batch']):
        yield tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)


def features(frozen, ids, mask):
    """Unit-length final-layer features of the frozen model at every valid context (causal: the target is not seen).
    Full precision, so that the map does not depend on the batch a context arrives in."""
    return F.normalize(frozen(ids[:, :-1], features_only=True)[mask].float(), dim=-1)


def nearest(x, centers, chunk=65536):
    return torch.cat([(x[i:i + chunk] @ centers.T).argmax(-1) for i in range(0, len(x), chunk)])


@torch.no_grad()
def fit_centers(frozen, rows, lengths, c, settings, device, seed):
    """The fixed map, {G: centers}: spherical k-means on a uniform sample of the contexts of these stories."""
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    pick = np.sort(np.random.default_rng(seed).choice(int(offsets[-1]), min(settings['cluster_tokens'], int(offsets[-1])),
                                                      replace=False))
    samples = []
    for start in range(0, len(rows), c['eval_batch']):
        end = min(start + c['eval_batch'], len(rows))
        chosen = pick[(pick >= offsets[start]) & (pick < offsets[end])] - offsets[start]
        if len(chosen):
            ids, mask = tensors(rows[start:end], lengths[start:end], device)
            samples.append(features(frozen, ids, mask)[torch.as_tensor(chosen, device=device)])
    x = torch.cat(samples)
    centers = {}
    for groups in settings['groups']:
        if len(x) < groups:
            raise ValueError('Fewer sampled contexts than groups.')
        generator = torch.Generator().manual_seed(seed + groups)
        current = x[torch.randperm(len(x), generator=generator)[:groups].to(device)].clone()
        for _ in range(settings['cluster_iterations']):
            sums = torch.zeros_like(current).index_add_(0, nearest(x, current), x)
            current = torch.where(sums.norm(dim=1, keepdim=True) > 0, F.normalize(sums, dim=1), current)
        centers[groups] = current
    return centers


@torch.no_grad()
def count(frozen, centers, rows, lengths, c, device):
    """{G: [G, V]}: how often each next token followed each context group in these stories."""
    vocabulary = c['vocab_size']
    tables = {g: torch.zeros(g * vocabulary, dtype=torch.float64, device=device) for g in centers}
    for ids, mask in batches(rows, lengths, c, device):
        x, targets = features(frozen, ids, mask), ids[:, 1:][mask]
        one = torch.ones(len(targets), dtype=torch.float64, device=device)
        for g, table in tables.items():
            table.index_add_(0, nearest(x, centers[g]) * vocabulary + targets, one)
    return {g: table.view(g, vocabulary) for g, table in tables.items()}


@torch.no_grad()
def expected(frozen, centers, model, rows, lengths, c, device):
    """{G: [2, G, V]}: the model's predictive distribution summed over the contexts of each group, kept apart for
    the stories with even and with odd index (the two folds of the cross-fit). The target tokens are not used."""
    vocabulary = c['vocab_size']
    tables = {g: torch.zeros(2 * g, vocabulary, dtype=torch.float64, device=device) for g in centers}
    start = 0
    for ids, mask in batches(rows, lengths, c, device):
        with autocast(device):
            logits = model(ids[:, :-1])
        p = F.softmax(logits[mask].float(), -1).double()
        fold = (torch.arange(start, start + len(ids), device=device) % 2)[:, None].expand_as(mask)[mask]
        x = features(frozen, ids, mask)
        for g, table in tables.items():
            table.index_add_(0, fold * g + nearest(x, centers[g]), p)
        start += len(ids)
    return {g: table.view(2, g, vocabulary) for g, table in tables.items()}


def corrected(batch, reference, synthetic_stories, reference_stories):
    """Counts of the real stories of a batch, estimated without knowing which stories are real.

    `batch` counts the whole mixed batch, `reference` an independent sample of `reference_stories` stories from the
    model that wrote the batch's `synthetic_stories` synthetic ones. Unbiased; single entries can be negative and
    are kept so (clipping stored evidence would bias the sum over generations)."""
    return batch - synthetic_stories / reference_stories * reference


def tilts(memory, model_side, strengths):
    """[K, G, V] float32: log((O + k) / (E + k)) for every strength k.

    O is the memory clipped at zero, E the count the model expects: the group's total of O times the model's average
    prediction in that group (`model_side`, its predictive distribution summed over contexts). A group without
    model-side contexts, or without evidence, gets no tilt."""
    observed = memory.clamp(min=0)
    mass = model_side.sum(1, keepdim=True)
    wanted = observed.sum(1, keepdim=True) * model_side / mass.clamp(min=1e-300)
    out = torch.empty(len(strengths), *memory.shape, dtype=torch.float32, device=memory.device)
    for i, k in enumerate(strengths):
        out[i] = (observed + k).log_().sub_((wanted + k).log_())
    out[:, mass[:, 0] <= 0] = 0
    return out


@torch.no_grad()
def score(model, frozen, centers, tilt, rows, lengths, c, device):
    """Summed NLL of the model alone and, {G: [arms, K]}, of every tilted predictor; and the token count.
    `tilt` is {G: [arms, K, G, V]}."""
    plain, tokens = 0.0, 0
    sums = {g: torch.zeros(table.shape[:2], dtype=torch.float64, device=device) for g, table in tilt.items()}
    for ids, mask in batches(rows, lengths, c, device):
        with autocast(device):
            logits = model(ids[:, :-1])
        logp = F.log_softmax(logits[mask].float(), -1)
        targets = ids[:, 1:][mask][:, None]
        plain -= logp.gather(1, targets).double().sum().item()
        x = features(frozen, ids, mask)
        for g, table in tilt.items():
            group = nearest(x, centers[g])
            for a in range(table.size(0)):
                for k in range(table.size(1)):
                    shifted = logp + table[a, k][group]
                    sums[g][a, k] -= (shifted.gather(1, targets) - shifted.logsumexp(1, keepdim=True)).double().sum()
        tokens += int(mask.sum())
    return plain, sums, tokens


def evaluate(model, frozen, centers, memory, splits, c, settings, device):
    """One generation: validation NLL (cross-fitted) and test NLL of the model and of every arm, size and strength."""
    strengths = settings['strengths']
    rows, lengths = splits['validation']
    side = expected(frozen, centers, model, rows, lengths, c, device)

    def tables(fold):  # fold None: the model side from all validation stories
        out = {}
        for g in centers:
            model_side = side[g].sum(0) if fold is None else side[g][fold]
            out[g] = torch.empty(len(ARMS), len(strengths), *model_side.shape, dtype=torch.float32, device=device)
            for i, arm in enumerate(ARMS):
                out[g][i] = tilts(memory[g][arm], model_side, strengths)
        return out

    plain, tokens, sums = 0.0, 0, {g: 0.0 for g in centers}
    for fold in (0, 1):  # stories of this fold are scored with the other fold's model side
        tilt = tables(1 - fold)
        a, b, t = score(model, frozen, centers, tilt, rows[fold::2], lengths[fold::2], c, device)
        plain, tokens, sums = plain + a, tokens + t, {g: sums[g] + b[g] for g in centers}
        del tilt
    validation_plain, validation = plain / tokens, {g: (sums[g] / tokens).tolist() for g in centers}
    tilt = tables(None)
    plain, sums, tokens = score(model, frozen, centers, tilt, *splits['test'], c, device)
    test_plain, test = plain / tokens, {g: (sums[g] / tokens).tolist() for g in centers}
    row = dict(lm=dict(validation_nll=validation_plain, test_nll=test_plain))
    for g in centers:
        row[str(g)] = {}
        for i, arm in enumerate(ARMS):
            table = memory[g][arm]
            best = int(np.argmin(validation[g][i]))
            use = validation[g][i][best] < validation_plain
            row[str(g)][arm] = dict(
                tokens=table.sum().item(),
                negative_share=(table.clamp(max=0).abs().sum() / table.abs().sum().clamp(min=1e-300)).item(),
                validation_nll=validation[g][i], test_nll=test[g][i], strength=strengths[best] if use else None,
                selected_test_nll=test[g][i][best] if use else test_plain)
    return row


def saved(folder, prefix, count, c):
    """The run's own stories sampled from the previous model, if it kept them complete; else None."""
    paths, progress = (folder / f'{prefix}.npy', folder / f'{prefix}_lengths.npy'), folder / f'{prefix}_sampling.json'
    if not (all(path.exists() for path in paths) and progress.exists()
            and read(progress) == dict(done=count, total=count)):
        return None
    rows, lengths = (np.load(path, mmap_mode='r') for path in paths)
    return (rows, lengths) if rows.shape == (count, c['length'] + 1) and lengths.shape == (count,) else None


def teacher_stories(run_folder, own_folder, prefix, count, teacher, c, seed, device):
    """`count` stories from the previous model: the run's own file, or a fresh sample with the run's seed."""
    found = saved(run_folder, prefix, count, c)
    if found is not None:
        return found, 'run'
    own_folder.mkdir(parents=True, exist_ok=True)
    return sample(teacher(), count, c, seed, own_folder, device, lambda: False, prefix=prefix), 'resampled'


def analyze(pool, data, out, device, run=RUN, seed=SEED, task=TASK, sweep=SWEEP, settings=SETTINGS, last=None):
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads(json.dumps(settings))
    c = read(pool / run / 'config.json')
    v = variant(c, task)
    if v.get('batch', 'mixed') != 'mixed' or not v['fresh'] or v.get('synthetic_temperature', 1.0) != 1:
        raise ValueError('The correction assumes mixed batches whose synthetic stories are sampled at temperature 1.')
    s = read(pool / sweep / 'config.json')
    sizes = [m for m in s['sweep_sizes'] if (pool / sweep / f'sweep_m{m}_s{s["seeds"][0]}/fit/metrics.json').exists()]
    curve = Curve(sizes, [np.mean([read(p)['test_nll'] for p in (pool / sweep).glob(f'sweep_m{m}_s*/fit/metrics.json')])
                          for m in sizes])
    meff = lambda nll: None if np.isnan(curve.size(nll)) else float(curve.size(nll)) / c['stories']
    rows = np.load(data / 'train.npy', mmap_mode='r')
    lengths = np.load(data / 'train_lengths.npy', mmap_mode='r')
    order = np.random.default_rng(seed).permutation(len(rows))
    splits = {name: (np.load(data / f'{name}.npy', mmap_mode='r')[:c['eval_stories']],
                     np.load(data / f'{name}_lengths.npy', mmap_mode='r')[:c['eval_stories']])
              for name in ('validation', 'test')}
    load = lambda n: load_model(c, device, model_path(pool / run, task, seed, n)).eval().requires_grad_(False)
    frozen = load(0)
    header = dict(run=run, seed=seed, task=task, sweep=sweep, settings=settings, stories=c['stories'],
                  fresh_fraction=c['fresh_fraction'], vocabulary=c['vocab_size'], arms=list(ARMS),
                  model_parameters=sum(p.numel() for p in frozen.parameters()),
                  memory_numbers={str(g): g * c['vocab_size'] for g in settings['groups']})
    if (out / 'state.pt').exists() and (out / 'memory.json').exists() and read(out / 'memory.json')['header'] == header:
        state = torch.load(out / 'state.pt', map_location=device, weights_only=True)
        result = read(out / 'memory.json')
        result['generations'] = {k: x for k, x in result['generations'].items() if int(k) < state['next']}
    else:
        first = np.sort(reference_rows(order, c, 0, 'kl'))
        centers = fit_centers(frozen, rows[first], lengths[first], c, settings, device, seed)
        zeros = lambda: {g: torch.zeros(g, c['vocab_size'], dtype=torch.float64, device=device) for g in centers}
        state, result = dict(next=0, centers=centers, cumulative=zeros(), oracle=zeros()), dict(header=header, generations={})
    centers, previous, n = state['centers'], None, state['next']
    print('test NLL of the LM (m_eff/N), then the test gain of LM + memory over the LM in millinats (0 = not used)')
    while (last is None or n <= last) and n <= c['generations'] and \
            (model_path(pool / run, task, seed, n).parent / 'metrics.json').exists():
        real_rows = np.sort(reference_rows(order, c, n, 'kl'))
        real = count(frozen, centers, rows[real_rows], lengths[real_rows], c, device)
        samples = {}
        if n == 0:
            evidence = real
        else:
            teacher = lambda: previous if previous is not None else load(n - 1)
            folders = pool / run / f'{task}_s{seed}/g{n:02d}', out / 'samples' / f'g{n:02d}'
            step = seed + 10000 * n
            synthetic, samples['synthetic'] = teacher_stories(*folders, 'synthetic', c['stories'] - len(real_rows),
                                                              teacher, c, step, device)
            reference, samples['reference'] = teacher_stories(*folders, 'anchor',
                                                              round(settings['reference_factor'] * c['stories']),
                                                              teacher, c, step + 500000, device)
            written = count(frozen, centers, *synthetic, c, device)
            sampled = count(frozen, centers, *reference, c, device)
            # real + written is the count of the batch as the learner received it: a sum over its stories, no labels.
            evidence = {g: corrected(real[g] + written[g], sampled[g], len(synthetic[0]), len(reference[0]))
                        for g in centers}
        for g in centers:
            state['cumulative'][g] += evidence[g]
            state['oracle'][g] += real[g]
        memory = {g: dict(reset=evidence[g], cumulative=state['cumulative'][g], oracle=state['oracle'][g])
                  for g in centers}
        model = frozen if n == 0 else load(n)
        row = evaluate(model, frozen, centers, memory, splits, c, settings, device)
        known = read(model_path(pool / run, task, seed, n).parent / 'metrics.json')['test_nll']
        if abs(row['lm']['test_nll'] - known) > 2e-3:
            raise RuntimeError(f'generation {n}: rescored test NLL {row["lm"]["test_nll"]} differs from the saved {known}.')
        row['lm']['meff'], row['samples'] = meff(row['lm']['test_nll']), samples
        text = f'g{n:02d}  LM {row["lm"]["test_nll"]:.4f} ' + ('(  -  )' if row['lm']['meff'] is None
                                                               else f'({row["lm"]["meff"]:.2f}N)')
        for g in centers:
            for arm in ARMS:
                entry = row[str(g)][arm]
                entry['gain'] = row['lm']['test_nll'] - entry['selected_test_nll']
                entry['meff'] = meff(entry['selected_test_nll'])
            text += f' | G={g}: ' + ' '.join(f'{arm} {1000 * row[str(g)][arm]["gain"]:+.2f}' for arm in ARMS)
        print(text, flush=True)
        result['generations'][str(n)] = row
        write(out / 'memory.json', result)
        state['next'] = n + 1
        atomic_save(out / 'state.pt', state)
        previous, n = model, n + 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--last', type=int, help='stop after this generation')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('Scoring needs a GPU allocation.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    analyze(args.pool.expanduser().resolve(), args.data.expanduser().resolve(), args.out.expanduser().resolve(), device,
            last=args.last)
    print(args.out.expanduser().resolve() / 'memory.json')


if __name__ == '__main__':
    main()
