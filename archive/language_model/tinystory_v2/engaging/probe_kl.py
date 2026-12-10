"""KL probes on a finished warm learner (no training): C2 refit anomaly, A4 anchor-coverage leak, C1 logit precision.

    python -m language_model.tinystory_v2.engaging.probe_kl --out RUN --task wm_grow_s3100 \
        --generations 2 3 4 5 6 7 8 --refit-generation 6 --stories 1024 --dest RUN/probe_kl.json

Every KL is per token, eval mode (no dropout), forward KL(first || second) over the full vocabulary, reported as the
mean and the 50/90/99/99.9% quantiles of the per-token values, in bf16 autocast (as evaluate() and training use) and
in fp32.

A4 leak check, for each generation n: KL(theta_{n-1} || theta_n) and both models' NLL on five context sets:
  anchor          the anchor contexts nu of generation n (gN/anchor.npy), trained on inside the KL term
  synthetic       the synthetic batch rows of generation n (gN/synthetic.npy), trained on by CE and KL
  fresh_real      the fresh real rows of generation n, trained on by CE and KL
  fresh_teacher   new stories sampled from theta_{n-1} (a seed the run never used): the anchor's distribution, unseen
  heldout_real    the first stories of the test split
If the anchor binds only on its own contexts, KL on fresh_teacher is much larger than on anchor.

C2, at the refit generation: the original fit and the seed refits in gG/probe_refit/model_seed*.pt (made by the
probe_refit script, since removed; C2 is skipped when there are none), pairwise KL
in both directions on heldout_real and fresh_teacher, plus test NLL of the log-prob-averaged (normalized geometric)
ensemble and of the probability mixture, against the mean single-fit NLL.

C1: KL(fp32 logits || bf16 logits) of theta_{n-1} on fresh_teacher (the sampler runs under bf16 autocast), and the
truncated fraction of every generation's synthetic and anchor stories.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from ..common import config, reference_rows, write
from ..model import autocast, load_model, sample, tensors
from ..run import load_split

QUANTILES = (0.5, 0.9, 0.99, 0.999)


@torch.no_grad()
def log_probs(model, ids, mask, device, fp32):
    if fp32:
        logits = model(ids[:, :-1]).float()
    else:
        with autocast(device):
            logits = model(ids[:, :-1])
    return F.log_softmax(logits[mask].float(), -1)


@torch.no_grad()
def compare(models, rows, lengths, c, device, pairs, fp32):
    """Per-token NLL of every model and per-token KL(models[i] || models[j]) for (i, j) in pairs."""
    nll = {k: [] for k in models}
    kl = {p: [] for p in pairs}
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        targets = ids[:, 1:][mask]
        lp = {k: log_probs(m, ids, mask, device, fp32) for k, m in models.items()}
        for k, v in lp.items():
            nll[k].append(-v.gather(1, targets[:, None]).squeeze(1).cpu())
        for i, j in pairs:
            kl[(i, j)].append((lp[i].exp() * (lp[i] - lp[j])).sum(-1).cpu())
    return {k: torch.cat(v) for k, v in nll.items()}, {p: torch.cat(v) for p, v in kl.items()}


def stats(x):
    x = x.double()
    q = torch.quantile(x[:min(len(x), 2 ** 24)], torch.tensor(QUANTILES, dtype=torch.double))
    return dict(mean=float(x.mean()), **{f'q{p:g}': float(v) for p, v in zip(QUANTILES, q)})


@torch.no_grad()
def ensemble_nll(models, rows, lengths, c, device):
    """Test NLL of the normalized geometric mean (log-prob average) and of the probability mixture."""
    geo, mix, single, tokens = 0.0, 0.0, np.zeros(len(models)), 0
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        targets = ids[:, 1:][mask][:, None]
        lps = torch.stack([log_probs(m, ids, mask, device, False) for m in models])
        single += np.array([-float(lp.gather(1, targets).sum()) for lp in lps])
        g = F.log_softmax(lps.mean(0), -1)
        geo -= float(g.gather(1, targets).sum())
        m = torch.logsumexp(lps, 0) - np.log(len(models))
        mix -= float(m.gather(1, targets).sum())
        tokens += int(mask.sum())
    return dict(single=(single / tokens).tolist(), single_mean=float(single.mean() / tokens),
                geometric=geo / tokens, mixture=mix / tokens)


def truncation(lengths, c):
    return float((np.asarray(lengths) >= c['length']).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--task', required=True)
    parser.add_argument('--generations', type=int, nargs='+', default=[2, 3, 4, 5, 6, 7, 8])
    parser.add_argument('--refit-generation', type=int, default=6)
    parser.add_argument('--stories', type=int, default=1024)
    parser.add_argument('--dest', required=True, type=Path)
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    c = config(root / 'config.json')
    plan = json.loads((root / 'tasks.json').read_text())
    task = next(t for t in plan['tasks'] if t['id'] == args.task)
    data = Path(plan['data'])
    folder = root / task['id']
    device = torch.device('cuda')
    never = lambda: False
    k = args.stories
    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    test_rows, test_lengths = (np.asarray(x[:k]) for x in load_split(data, 'test', k))
    scratch = args.dest.parent / f'{args.dest.stem}_samples'
    scratch.mkdir(parents=True, exist_ok=True)
    result = dict(task=task['id'], stories=k, generations={}, truncation={})

    def previous_path(g):
        return root / f'initial_s{task["seed"]}/g00/model.pt' if g == 1 else folder / f'g{g - 1:02d}/model.pt'

    def fresh_teacher(g, teacher):
        current = scratch / f'g{g:02d}'
        return tuple(np.asarray(x) for x in sample(teacher, k, c, 9_000_000 + 1000 * g, current, device, never,
                                                   prefix='fresh_teacher'))

    for g in sorted(set(args.generations) | {args.refit_generation}):
        current = folder / f'g{g:02d}'
        if not (current / 'model.pt').exists():
            print(f'skip g{g:02d}: no model', flush=True)
            continue
        result['truncation'][g] = dict(
            synthetic=truncation(np.load(current / 'synthetic_lengths.npy'), c),
            anchor=truncation(np.load(current / 'anchor_lengths.npy'), c))
        if g not in args.generations:
            continue
        teacher = load_model(c, device, previous_path(g)).eval()
        student = load_model(c, device, current / 'model.pt').eval()
        real = np.sort(reference_rows(order, c, g, 'kl'))[:k]
        sets = dict(anchor=(np.load(current / 'anchor.npy')[:k], np.load(current / 'anchor_lengths.npy')[:k]),
                    synthetic=(np.load(current / 'synthetic.npy')[:k], np.load(current / 'synthetic_lengths.npy')[:k]),
                    fresh_real=(np.asarray(rows[real]), np.asarray(lengths[real])),
                    fresh_teacher=fresh_teacher(g, teacher),
                    heldout_real=(test_rows, test_lengths))
        entry = {}
        for name, (r, l) in sets.items():
            nll, kl = compare(dict(previous=teacher, current=student), r, l, c, device, [('previous', 'current')],
                              fp32=False)
            entry[name] = dict(kl_previous_current=stats(kl[('previous', 'current')]),
                               nll_previous=float(nll['previous'].mean()), nll_current=float(nll['current'].mean()))
        _, kl32 = compare(dict(previous=teacher, current=student), *sets['fresh_teacher'], c, device,
                          [('previous', 'current')], fp32=True)
        entry['fresh_teacher']['kl_previous_current_fp32'] = stats(kl32[('previous', 'current')])
        # C1: precision of the sampler's logits.
        ids_kl = []
        for start in range(0, k, c['eval_batch']):
            ids, mask = tensors(sets['fresh_teacher'][0][start:start + c['eval_batch']],
                                sets['fresh_teacher'][1][start:start + c['eval_batch']], device)
            lp32, lp16 = log_probs(teacher, ids, mask, device, True), log_probs(teacher, ids, mask, device, False)
            ids_kl.append((lp32.exp() * (lp32 - lp16)).sum(-1).cpu())
        entry['sampler_fp32_vs_bf16_kl'] = stats(torch.cat(ids_kl))
        result['generations'][g] = entry
        a, f = entry['anchor']['kl_previous_current']['mean'], entry['fresh_teacher']['kl_previous_current']['mean']
        print(f'g{g:02d}: KL(prev||cur) anchor {a:.4f}  synthetic {entry["synthetic"]["kl_previous_current"]["mean"]:.4f}'
              f'  fresh_teacher {f:.4f}  fresh_real {entry["fresh_real"]["kl_previous_current"]["mean"]:.4f}'
              f'  heldout_real {entry["heldout_real"]["kl_previous_current"]["mean"]:.4f}'
              f'  | sampler fp32-vs-bf16 {entry["sampler_fp32_vs_bf16_kl"]["mean"]:.2e}', flush=True)
        write(args.dest, result)

    # C2: the refit anomaly.
    g = args.refit_generation
    refits = sorted((folder / f'g{g:02d}/probe_refit').glob('model_seed*.pt'))
    if refits:
        paths = {'original': folder / f'g{g:02d}/model.pt', **{p.stem.replace('model_', ''): p for p in refits}}
        models = {name: load_model(c, device, p).eval() for name, p in paths.items()}
        models['previous'] = load_model(c, device, previous_path(g)).eval()
        names = list(paths)
        pairs = [(i, j) for i in names + ['previous'] for j in names if i != j]
        teacher_set = fresh_teacher(g, models['previous'])
        c2 = {}
        for set_name, (r, l) in dict(heldout_real=(test_rows, test_lengths), fresh_teacher=teacher_set).items():
            for precision in ('bf16', 'fp32'):
                nll, kl = compare(models, r, l, c, device, pairs, fp32=precision == 'fp32')
                c2[f'{set_name}/{precision}'] = dict(
                    nll={n: float(v.mean()) for n, v in nll.items()},
                    kl={f'{i}||{j}': stats(v) for (i, j), v in kl.items()})
        c2['ensemble_test'] = ensemble_nll([models[n] for n in names], test_rows, test_lengths, c, device)
        result['refit'] = c2
        for key in ('heldout_real/bf16', 'heldout_real/fp32', 'fresh_teacher/bf16'):
            row = c2[key]['kl']
            print(f'C2 {key}: ' + '  '.join(f'{p} {v["mean"]:.4f} (q99.9 {v["q0.999"]:.2f})'
                                            for p, v in row.items() if 'original' in p or 'previous' in p), flush=True)
        print(f'C2 ensemble test NLL: {c2["ensemble_test"]}', flush=True)
    write(args.dest, result)
    print(f'wrote {args.dest}', flush=True)


if __name__ == '__main__':
    main()
