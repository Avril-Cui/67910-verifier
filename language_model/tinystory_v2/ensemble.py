"""Does averaging predictions pool data? Evaluation of saved models only, no training.

  python -m language_model.tinystory_v2.ensemble --pool ~/orcd/pool/recursive-lm --data $TS_DATA --out OUT

The anchored update is an average, in prediction space, of the previous model and what the new batch says, and the
theory counts the result as worth the sum of the two. This measures that claim in its simplest form: the models of
the three seeds were each trained on their own N real stories (generation 0) or their own lineage (later
generations). For every GENERATION it scores, on the held-out test stories, each model alone and the average of the
first two and of all three, both as a mixture of the predictive distributions (arithmetic mean of probabilities) and
as a product (mean of log-probabilities, renormalized), and converts each test NLL to m_eff on the learning curve.
For a Gaussian mean the average of k models worth m is worth k m.

Writes OUT/ensemble.json and prints the table.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .analysis import Curve
from .common import model_config, read, write
from .diversity import model_path
from .model import autocast, load_model, tensors

SOURCES = [('ts2-warmmatch-f50', 3100), ('ts2-warmmatch2-f50', 3101), ('ts2-warmmatch3-f50', 3102)]
TASK = 'wm_grow'
GENERATIONS = (0, 1, 3, 6, 12, 20)
SWEEP = 'ts2-sweep'


@torch.no_grad()
def score(models, rows, lengths, c, device):
    """Test NLL per token of each model, and of the mixture and the product of the first k models, k = 2..len."""
    k = len(models)
    single, mixture, product, tokens = np.zeros(k), np.zeros(k + 1), np.zeros(k + 1), 0
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        targets = ids[:, 1:][mask]
        logps = []
        for model in models:
            with autocast(device):
                logits = model(ids[:, :-1])
            logps.append(F.log_softmax(logits[mask].float(), -1).double())
        for i, logp in enumerate(logps):
            single[i] -= logp.gather(1, targets[:, None]).sum().item()
        for j in range(2, k + 1):
            stack = torch.stack(logps[:j])
            mix = torch.logsumexp(stack, 0) - np.log(j)
            mixture[j] -= mix.gather(1, targets[:, None]).sum().item()
            prod = F.log_softmax(stack.mean(0), -1)
            product[j] -= prod.gather(1, targets[:, None]).sum().item()
        tokens += int(mask.sum())
    return single / tokens, mixture[2:] / tokens, product[2:] / tokens


def analyze(pool, data, out, device, sources=SOURCES, task=TASK, generations=GENERATIONS, sweep=SWEEP):
    out.mkdir(parents=True, exist_ok=True)
    configs = [read(pool / run / 'config.json') for run, _ in sources]
    c = configs[0]
    if any(model_config(x) != model_config(c) or x['eval_stories'] != c['eval_stories'] for x in configs):
        raise ValueError('The runs use different models or evaluation sets.')
    s = read(pool / sweep / 'config.json')
    sizes = [m for m in s['sweep_sizes'] if (pool / sweep / f'sweep_m{m}_s{s["seeds"][0]}/fit/metrics.json').exists()]
    curve = Curve(sizes, [np.mean([read(p)['test_nll'] for p in (pool / sweep).glob(f'sweep_m{m}_s*/fit/metrics.json')])
                          for m in sizes])
    rows = np.load(data / 'test.npy', mmap_mode='r')[:c['eval_stories']]
    lengths = np.load(data / 'test_lengths.npy', mmap_mode='r')[:c['eval_stories']]
    number = lambda v: None if np.isnan(v) else float(v)
    meff = lambda nll: number(float(curve.size(nll)) / c['stories'])
    result = dict(sources=[list(x) for x in sources], task=task, stories=c['stories'], generations={})
    print('generation: each model alone | mixture of 2, 3 | product of 2, 3   (test NLL, then m_eff/N; - = above 4N)')
    for g in generations:
        paths = [model_path(pool / run, task, seed, g) for run, seed in sources]
        if not all((p.parent / 'metrics.json').exists() for p in paths):
            print(f'generation {g}: not finished for every seed, skipped', flush=True)
            continue
        models = [load_model(c, device, p).eval().requires_grad_(False) for p in paths]
        single, mixture, product = score(models, rows, lengths, c, device)
        saved = [read(p.parent / 'metrics.json')['test_nll'] for p in paths]
        if max(abs(a - b) for a, b in zip(single, saved)) > 2e-3:
            raise RuntimeError(f'generation {g}: rescored test NLL {single} differs from the saved {saved}.')
        row = dict(single_nll=single.tolist(), mixture_nll=mixture.tolist(), product_nll=product.tolist(),
                   single_meff=[meff(v) for v in single], mixture_meff=[meff(v) for v in mixture],
                   product_meff=[meff(v) for v in product], mean_single_meff=meff(float(np.mean(single))))
        result['generations'][str(g)] = row
        write(out / 'ensemble.json', result)
        f = lambda v: '   - ' if v is None else f'{v:5.2f}'
        print(f'g{g:02d}  NLL  ' + ' '.join(f'{v:.4f}' for v in single) + ' | ' + ' '.join(f'{v:.4f}' for v in mixture)
              + ' | ' + ' '.join(f'{v:.4f}' for v in product))
        print(f'     m_eff ' + ' '.join(f(v) for v in row['single_meff']) + '    | ' + ' '.join(f(v) for v in row['mixture_meff'])
              + '    | ' + ' '.join(f(v) for v in row['product_meff']), flush=True)
        del models
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('Scoring needs a GPU allocation.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    analyze(args.pool.expanduser().resolve(), args.data.expanduser().resolve(), args.out.expanduser().resolve(), device)
    print(args.out.expanduser().resolve() / 'ensemble.json')


if __name__ == '__main__':
    main()
