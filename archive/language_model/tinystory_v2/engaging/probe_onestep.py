"""One-step map of a recursive learner: from a model worth m stories, what is the model one generation later worth?

Starts from an independent model whose data is known: a learning-curve fit on order[:m] (or generation 0, which is
the fit on order[:N]). It is first cooled down: a short fine-tune on its own data order[:m] with the warm settings
(lr 1e-4, cosine to 0, no weight decay). This removes the one-time gain a warm cosine fit gets from a model trained at
a constant learning rate, and gives the AdamW state the step carries, as in the recursion. Then exactly one generation
of a variant runs from it: fresh stories order[m : m + fN] (never seen by the model), (1-f)N synthetic stories and
anchor_factor * N anchor contexts sampled from it, the variant's optimizer settings, and the given anchor strength.

Reports test NLL of the start model, of the cooled model and of the stepped model; converting them to m_eff with the
learning curve gives one point (m_start, m_end) of the map, and iterating the map gives a projection for the
recursion that uses no recursion data.

    python -m language_model.tinystory_v2.engaging.probe_onestep --out RUN --variant wm_grow --start MODEL.pt \
        --size 20000 --strength 3.8 --dest DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..common import config, fresh_count, optimizer_settings, variant, variant_epochs, write
from ..model import evaluate, fit, load_model, sample, seed_all
from ..run import load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path, help='a recursion run: config, data and the variant')
    parser.add_argument('--variant', required=True)
    parser.add_argument('--start', required=True, type=Path, help='model trained on order[:size]')
    parser.add_argument('--size', required=True, type=int)
    parser.add_argument('--strength', required=True, type=float, help='anchor lambda for this step')
    parser.add_argument('--cool-epochs', type=int, default=2)
    parser.add_argument('--seed', type=int, default=3100)
    parser.add_argument('--dest', required=True, type=Path)
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    c = config(root / 'config.json')
    plan = json.loads((root / 'tasks.json').read_text())
    data = Path(plan['data'])
    v = variant(c, args.variant)
    dest = args.dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    never = lambda: False
    m, fresh = args.size, fresh_count(c)

    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(args.seed).permutation(len(rows))  # the sweep's and the recursion's order
    evaluation = {split: load_split(data, split, c['eval_stories']) for split in ('validation', 'test')}
    monitor = lambda model: dict(validation_nll=evaluate(model, *evaluation['validation'], c, device))
    result = dict(size=m, variant=args.variant, strength=args.strength, cool_epochs=args.cool_epochs,
                  start=str(args.start), fresh_rows=[m, m + fresh])
    result['start_test_nll'] = evaluate(load_model(c, device, args.start), *evaluation['test'], c, device)
    print(f'start model (order[:{m}]): test NLL {result["start_test_nll"]:.5f}', flush=True)

    # 1. Cool-down on its own data.
    cool = dest / 'cooled.pt'
    optim = optimizer_settings(c, v)
    optim = dict(optim, matched_masks=False)
    if not cool.exists():
        seed_all(args.seed + 1)
        model = load_model(c, device, args.start)
        own = np.sort(order[:m])
        complete, history = fit(model, None, np.array(rows[own]), np.array(lengths[own]), 0.0, c, args.seed + 1,
                                dest / 'cool_training.pt', device, never, args.cool_epochs, monitor, optim=optim,
                                optimizer_out=dest / 'cooled_optimizer.pt')
        assert complete
        torch.save(model.state_dict(), cool)
        write(dest / 'cool_history.json', history)
        (dest / 'cool_training.pt').unlink(missing_ok=True)
    result['cool_history'] = json.loads((dest / 'cool_history.json').read_text())
    teacher = load_model(c, device, cool).eval().requires_grad_(False)
    result['cooled_test_nll'] = evaluate(teacher, *evaluation['test'], c, device)
    print(f'cooled: test NLL {result["cooled_test_nll"]:.5f}', flush=True)

    # 2. One generation of the variant from the cooled model.
    seed = args.seed + 777
    step = dest / 'step'
    step.mkdir(exist_ok=True)
    indices = order[m:m + fresh]
    batch, sizes = np.array(rows[indices]), np.array(lengths[indices])
    synthetic = sample(teacher, c['stories'] - len(batch), c, seed, step, device, never)
    batch = np.concatenate([batch, np.asarray(synthetic[0])])
    sizes = np.concatenate([sizes, np.asarray(synthetic[1])])
    extra = None
    if v['anchor_factor'] > 0:
        extra = sample(teacher, round(v['anchor_factor'] * c['stories']), c, seed + 500000, step, device, never,
                       prefix='anchor')
        extra = (np.asarray(extra[0]), np.asarray(extra[1]))
    permutation = np.random.default_rng(seed).permutation(len(batch))
    batch, sizes = batch[permutation], sizes[permutation]
    optim, epochs = optimizer_settings(c, v), variant_epochs(c, v)
    seed_all(seed)
    model = load_model(c, device, cool)
    state = torch.load(dest / 'cooled_optimizer.pt', map_location=device, weights_only=False)
    print(f'step: lambda={args.strength:g}, epochs={epochs}, stories={len(batch):,} ({fresh:,} fresh), '
          f'anchor contexts={0 if extra is None else len(extra[0]):,}', flush=True)
    complete, history = fit(model, teacher if args.strength > 0 else None, batch, sizes, args.strength, c, seed,
                            step / 'training.pt', device, never, epochs,
                            lambda mm: dict(zip(('validation_nll', 'validation_kl_to_previous'),
                                                evaluate(mm, *evaluation['validation'], c, device, teacher))),
                            anchor=extra, optim=optim, optimizer_state=state)
    assert complete
    torch.save(model.state_dict(), step / 'model.pt')
    (step / 'training.pt').unlink(missing_ok=True)
    result['step_history'] = history
    result['step_test_nll'] = evaluate(model, *evaluation['test'], c, device)
    print(f'stepped: test NLL {result["step_test_nll"]:.5f}', flush=True)
    write(dest / 'result.json', result)


if __name__ == '__main__':
    main()
