"""Pilot for the weight-space anchor: average saved checkpoints of a finished warm run and evaluate them. No training.

  python -m language_model.tinystory_v2.engaging.pilot_average --out RUN_DIR --data DATA [--learner wf_unreg_s3100]

For the learner's chain theta_0 (the initial model), theta_1, ..., theta_G it reports test NLL of
  * each theta_n (read from its metrics.json),
  * the running average bar_n = bar_{n-1} + a_n (theta_n - bar_{n-1}), a_n = f / (1 + n f^2), bar_0 = theta_0
    (the growing anchor's step, applied after the fact),
  * the plain average of theta_1..theta_G and of the last half.
This is only a check that weight averaging works in this basin: the chain itself was trained without averaging, so
the numbers are not the weight-space anchor's (there each generation samples from, and starts at, the average).
"""
import argparse
import json
from pathlib import Path

import torch

from ..model import evaluate, load_model
from ..run import load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--learner', default='wf_unreg_s3100')
    args = parser.parse_args()
    c = json.loads((args.out / 'config.json').read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    test = load_split(args.data, 'test', c['eval_stories'])
    seed = args.learner.rsplit('_s', 1)[1]
    folders = [args.out / f'initial_s{seed}/g00'] + sorted((args.out / args.learner).glob('g*'))
    folders = [p for p in folders if (p / 'metrics.json').exists()]
    states = [torch.load(p / 'model.pt', map_location=device, weights_only=True) for p in folders]
    own = [json.loads((p / 'metrics.json').read_text())['test_nll'] for p in folders]
    model = load_model(c, device)

    def score(state):
        model.load_state_dict(state)
        return evaluate(model, *test, c, device)

    def mean(group):
        return {k: torch.stack([s[k].float() for s in group]).mean(0).to(group[0][k].dtype) for k in group[0]}

    f = c['fresh_fraction']
    bar = {k: v.clone().float() for k, v in states[0].items()}
    print(f'{args.learner}: {len(states) - 1} generations, f = {f}')
    print('  n   theta_n   running average (a_n)')
    print(f'  0   {own[0]:.4f}   {own[0]:.4f}')
    for n in range(1, len(states)):
        a = f / (1 + n * f * f)
        for k in bar:
            bar[k] += a * (states[n][k].float() - bar[k])
        print(f'{n:3d}   {own[n]:.4f}   {score(bar):.4f}  (a = {a:.3f})', flush=True)
    last = len(states) - 1
    print(f'plain average of theta_1..theta_{last}: {score(mean(states[1:])):.4f}')
    print(f'plain average of the last half:        {score(mean(states[1 + last // 2:])):.4f}')
    print(f'best single checkpoint:                {min(own):.4f}')


if __name__ == '__main__':
    main()
