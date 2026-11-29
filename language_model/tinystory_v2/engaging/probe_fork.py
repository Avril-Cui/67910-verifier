"""Fork one generation of a finished learner with controlled changes (A3 batch resampling, A4 lambda, epochs).

    python -m language_model.tinystory_v2.engaging.probe_fork run --out RUN --task wm_grow_s3100 --generation 7 \
        --name repro                                       # no override: must reproduce gG/model.pt's test NLL
    ... run ... --name lam64 --strength 64                  # A4 lambda sweep
    ... run ... --name syn1 --resample synthetic --resample-seed 1      # A3 child on a fresh synthetic draw
    ... run ... --name both1 --resample both --resample-seed 1          # A3 child, synthetic and real rows redrawn
    ... run ... --name ep025 --epoch-scale 0.25                          # a quarter of the variant's epochs
    python -m language_model.tinystory_v2.engaging.probe_fork ensemble --out RUN --task wm_grow_s3100 \
        --generation 7 --names repro syn1 syn2 syn3            # A3: ensemble gain and pairwise KL
    python -m language_model.tinystory_v2.engaging.probe_fork memo --out RUN --task wm_grow_s3100 \
        --generation 7 --names ep05 ep025 --label epochs         # NLL on own rows vs unseen rows (memorization)

`run` rebuilds generation G exactly as run.run_recursion did: start and teacher g(G-1)/model.pt with its AdamW state,
the fresh real rows reference_rows(order, c, G), the saved synthetic and anchor stories of gG/, the same batch
permutation, lambda, epochs, optimizer settings and seeds. Overrides change one thing each:
  --strength            the anchor lambda
  --resample            synthetic: a new (1-f)N synthetic draw from the teacher; fresh: fN real stories from a region
                        no learner of the run touched; both: both. --resample-seed picks the draw.
  --epoch-scale         multiply the variant's epochs (the cosine schedule stretches with it)
Outputs RUN/<task>/gG/fork_<name>/{model.pt, result.json}; result.json has test and validation NLL and
KL(theta_{G-1} || fork) on the test split.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..common import (config, fresh_count, optimizer_settings, reference_rows, reset_offset, variant,
                      variant_epochs, variant_strength, write)
from ..model import evaluate, fit, load_model, sample, seed_all
from ..run import load_split
from .probe_kl import compare, ensemble_nll, stats


def setup(args):
    root = args.out.expanduser().resolve()
    c = config(root / 'config.json')
    plan = json.loads((root / 'tasks.json').read_text())
    task = next(t for t in plan['tasks'] if t['id'] == args.task)
    folder = root / task['id']
    g = args.generation
    previous = root / f'initial_s{task["seed"]}/g00/model.pt' if g == 1 else folder / f'g{g - 1:02d}/model.pt'
    return root, c, plan, task, folder, g, previous


def run(args):
    root, c, plan, task, folder, g, previous = setup(args)
    v = variant(c, task['variant'])
    current = folder / f'g{g:02d}'
    dest = current / f'fork_{args.name}'
    dest.mkdir(exist_ok=True)
    if (dest / 'result.json').exists():
        print(f'done already: {dest}', flush=True)
        return
    device = torch.device('cuda')
    never = lambda: False
    data = Path(plan['data'])
    seed = task['seed'] + 10000 * g
    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    evaluation = {split: load_split(data, split, c['eval_stories']) for split in ('validation', 'test')}
    teacher = load_model(c, device, previous).eval().requires_grad_(False)
    fresh = fresh_count(c)

    indices = reference_rows(order, c, g, 'kl')
    if args.resample in ('fresh', 'both'):
        start = reset_offset(c) + c['generations'] * c['stories'] + (args.resample_seed - 1) * fresh
        if task['method'] == 'fresh_reset' or start + fresh > len(order):
            raise ValueError('no unused real region for a fresh redraw')
        indices = order[start:start + fresh]
    batch, sizes = np.array(rows[indices]), np.array(lengths[indices])
    if args.resample in ('synthetic', 'both'):
        synthetic = sample(teacher, c['stories'] - len(batch), c, 7_000_000 + 1000 * g + args.resample_seed, dest,
                           device, never)
    else:
        synthetic = (np.load(current / 'synthetic.npy'), np.load(current / 'synthetic_lengths.npy'))
    batch = np.concatenate([batch, np.asarray(synthetic[0])])
    sizes = np.concatenate([sizes, np.asarray(synthetic[1])])
    extra = (np.load(current / 'anchor.npy'), np.load(current / 'anchor_lengths.npy')) if v['anchor_factor'] > 0 \
        else None
    permutation = np.random.default_rng(seed).permutation(len(batch))
    batch, sizes = batch[permutation], sizes[permutation]
    strength = variant_strength(c, v, g) if args.strength is None else args.strength
    epochs = round(variant_epochs(c, v) * args.epoch_scale)
    optim = optimizer_settings(c, v)
    state = torch.load(previous.parent / 'optimizer.pt', map_location=device, weights_only=False) \
        if optim['carry_optimizer'] else None
    seed_all(seed)
    model = load_model(c, device, previous)  # warm start
    print(f'fork {args.name}: g{g:02d}, lambda={strength:g}, epochs={epochs}, anchor contexts='
          f'{0 if extra is None else len(extra[0]):,}, resample={args.resample}:{args.resample_seed}', flush=True)
    monitor = lambda m: dict(zip(('validation_nll', 'validation_kl_to_previous'),
                                 evaluate(m, *evaluation['validation'], c, device, teacher)))
    complete, history = fit(model, teacher if strength > 0 else None, batch, sizes, strength, c,
                            seed, dest / 'training.pt', device, never, epochs, monitor,
                            anchor=extra, ce_weight=1.0 if v['ce'] else 0.0, optim=optim, optimizer_state=state)
    assert complete
    torch.save(model.state_dict(), dest / 'model.pt')
    (dest / 'training.pt').unlink(missing_ok=True)
    test_nll, test_kl = evaluate(model, *evaluation['test'], c, device, teacher)
    saved = json.loads((current / 'metrics.json').read_text())
    result = dict(name=args.name, generation=g, strength=strength, epochs=epochs,
                  anchor_contexts=0 if extra is None else len(extra[0]), resample=args.resample,
                  resample_seed=args.resample_seed,
                  test_nll=test_nll, validation_nll=evaluate(model, *evaluation['validation'], c, device),
                  test_kl_to_previous=test_kl, lineage_test_nll=saved['test_nll'],
                  previous_test_nll=evaluate(teacher, *evaluation['test'], c, device), history=history)
    write(dest / 'result.json', result)
    print(f'fork {args.name}: test NLL {test_nll:.5f} (lineage {saved["test_nll"]:.5f}), '
          f'KL to previous {test_kl:.4f}', flush=True)


def ensemble(args):
    root, c, plan, task, folder, g, previous = setup(args)
    device = torch.device('cuda')
    data = Path(plan['data'])
    current = folder / f'g{g:02d}'
    paths = {n: (current / 'model.pt' if n == 'lineage' else current / f'fork_{n}/model.pt') for n in args.names}
    models = {n: load_model(c, device, p).eval() for n, p in paths.items()}
    test = tuple(np.asarray(x) for x in load_split(data, 'test', c['eval_stories']))
    result = dict(generation=g, names=args.names, ensemble=ensemble_nll(list(models.values()), *test, c, device))
    names = list(models)
    _, kl = compare(models, *test, c, device, [(i, j) for i in names for j in names if i < j], fp32=False)
    result['pairwise_kl'] = {f'{i}||{j}': stats(v) for (i, j), v in kl.items()}
    dest = current / f'ensemble_{args.label}.json'
    write(dest, result)
    print(json.dumps(result['ensemble']), flush=True)
    print('pairwise KL means: ' + ', '.join(f'{k} {v["mean"]:.4f}' for k, v in result['pairwise_kl'].items()))


def memo(args):
    """Memorization gaps: NLL of theta_{G-1}, the lineage gG model and each fork on the generation's own real rows,
    its own synthetic rows, fresh teacher samples (saved by probe_kl) and held-out real stories."""
    root, c, plan, task, folder, g, previous = setup(args)
    device = torch.device('cuda')
    data = Path(plan['data'])
    current = folder / f'g{g:02d}'
    k = args.stories
    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    real = np.sort(reference_rows(order, c, g, 'kl'))[:k]
    teacher_dir = root / 'probe_kl_samples' / f'g{g:02d}'
    sets = dict(own_real=(np.asarray(rows[real]), np.asarray(lengths[real])),
                own_synthetic=(np.load(current / 'synthetic.npy')[:k], np.load(current / 'synthetic_lengths.npy')[:k]),
                fresh_teacher=(np.load(teacher_dir / 'fresh_teacher.npy'), np.load(teacher_dir / 'fresh_teacher_lengths.npy')),
                heldout_real=tuple(np.asarray(x[:k]) for x in load_split(data, 'test', k)))
    paths = {'previous': previous, 'lineage': current / 'model.pt',
             **{n: current / f'fork_{n}/model.pt' for n in args.names}}
    out = {}
    for name, p in paths.items():
        model = load_model(c, device, p).eval()
        out[name] = {s: evaluate(model, *v, c, device) for s, v in sets.items()}
        print(f'{name:10s} ' + '  '.join(f'{s} {x:.4f}' for s, x in out[name].items()), flush=True)
    write(current / f'memo_{args.label}.json', out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('run', 'ensemble', 'memo'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True, type=Path)
        p.add_argument('--task', required=True)
        p.add_argument('--generation', required=True, type=int)
    p = sub.choices['run']
    p.add_argument('--name', required=True)
    p.add_argument('--strength', type=float)
    p.add_argument('--resample', choices=('none', 'synthetic', 'fresh', 'both'), default='none')
    p.add_argument('--resample-seed', type=int, default=1)
    p.add_argument('--epoch-scale', type=float, default=1.0)
    p = sub.choices['ensemble']
    p.add_argument('--names', nargs='+', required=True, help="fork names; 'lineage' is the saved gG model")
    p.add_argument('--label', required=True)
    p = sub.choices['memo']
    p.add_argument('--names', nargs='*', default=[], help='fork names to compare with previous and lineage')
    p.add_argument('--label', required=True)
    p.add_argument('--stories', type=int, default=1024)
    args = parser.parse_args()
    dict(run=run, ensemble=ensemble, memo=memo)[args.command](args)


if __name__ == '__main__':
    main()
