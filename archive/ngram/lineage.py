"""Fixed-budget lineages of n-gram models on TinyStories, measured in effective sample size.

Every generation gets N stories: a fraction f fresh, the rest sampled from the previous model, mixed with no
labels. The new model is the paper's trust-weighted average, theta_n = a_n * (fit to the batch) + (1 - a_n) *
(previous model), a_n = f / (1 + n f^2), and the previous model is kept as it is, so the copy is exact. An n-gram
model can be averaged in two ways:

  predictions  p_n(w | h) = a_n * p_batch(w | h) + (1 - a_n) * p_{n-1}(w | h): every batch gets its own smoothed
               n-gram model and the predictions are averaged. This is what the KL anchor does to a network.
  counts       the count tables are averaged and one model is smoothed from the result. In units of one batch the
               table is Q_n = rho_n * Q_{n-1} + f * (counts of batch n), rho_n = (1 + n f^2 - f) / (1 + (n-1) f^2),
               so its total mass is 1 + n f^2 batches: the evidence the theory credits the lineage with.

The ESS of a generation is the number of real stories the same n-gram model needs to reach the same test loss.

Two diagnostics break the no-labels rule to show what the synthetic stories cost: they drop them.
  predictions_fresh  the batch model is fit to the fresh stories alone (same shares in the average).
  counts_fresh       the table is the first batch plus every fresh story with weight f: Q_n = Q_{n-1} + f * (fresh
                     counts), which is what `counts` would hold if synthetic stories reproduced the table exactly.

    python -m ngram.lineage curve                       # the real-data learning curves (once)
    python -m ngram.lineage run --order 5 --update counts --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .model import Model, generate, layout

HERE = Path(__file__).parent
CONFIG = dict(data=str(HERE / 'data/tinystories_tokens.npz'), vocab=8192, stories=10_000, fresh_fraction=0.5,
              generations=20, orders=[1, 3, 5, 10], kappa='tuned', test_stories=10_995, length=512, curve_draws=8,
              curve_sizes=[0.5, 0.71, 1, 1.41, 2, 2.83, 4, 5.66, 8, 11.31, 16], seed_stories=110_000)


class Pool:
    def __init__(self, tokens, lengths):
        self.tokens, self.lengths = tokens, lengths.astype(np.int64)
        self.ends = np.concatenate([[0], np.cumsum(self.lengths)])

    def take(self, start, count):
        if start + count > len(self.lengths):
            raise ValueError('not enough real stories')
        return self.tokens[self.ends[start]:self.ends[start + count]], self.lengths[start:start + count]


def load(c, split='test'):
    data = np.load(c['data'])
    held = Pool(data[split], data[f'{split}_lengths']).take(0, c['test_stories'])   # 10,995: the whole split
    return Pool(data['train'], data['train_lengths']), layout(*held)


GRID = [2.0 ** k for k in range(-3, 11)]


def tune(c, out):
    """Smoothing strength for every history length, on validation stories, from a model of N real stories.
    Greedy from the shortest history: kappa[L] minimizes the validation loss of the model of order L + 1."""
    pool, held = load(c, 'validation')
    depth = max(c['orders'])
    model = Model(*layout(*pool.take(0, c['stories'])), depth, c['vocab'], sampling=False)
    levels, target = model.statistics(*held, depth), held[1] > 0
    kappa, table = [], []
    for length in range(depth):
        losses = [loss(model.combine(levels[:length + 1], target, [length + 1], kappa + [k])[length + 1]) for k in GRID]
        kappa.append(GRID[int(np.argmin(losses))])
        table.append(losses)
        print(f'history {length}: kappa {kappa[-1]:g}, validation loss {min(losses):.4f} '
              f'(kappa 1: {losses[GRID.index(1.0)]:.4f})', flush=True)
    out.write_text(json.dumps(dict(kappa=kappa, grid=GRID, validation_loss=table, stories=c['stories']), indent=1))


def loss(p):
    return float(-np.log(p).mean())


def curve(c, out):
    """Test loss of every order after training on m real stories; one sorted corpus serves all orders. The loss at
    a size is the mean over up to `curve_draws` disjoint sets of stories from the first max(curve_sizes) * N."""
    pool, test = load(c)
    sizes = [int(round(s * c['stories'])) for s in c['curve_sizes']]
    result = dict(config=c, sizes=sizes, draws=[], loss={str(order): [] for order in c['orders']},
                  spread={str(order): [] for order in c['orders']})
    for size in sizes:
        began = time.time()
        draws = min(c['curve_draws'], max(sizes) // size)
        losses = []
        for draw in range(draws):
            model = Model(*layout(*pool.take(draw * size, size)), max(c['orders']), c['vocab'], kappa=c['kappa'],
                          sampling=False)
            p = model.probabilities(*test, c['orders'])
            losses.append([loss(p[order]) for order in c['orders']])
            del model, p
        result['draws'].append(draws)
        for i, order in enumerate(c['orders']):
            result['loss'][str(order)].append(float(np.mean([row[i] for row in losses])))
            result['spread'][str(order)].append(float(np.std([row[i] for row in losses])))   # between draws
        print(size, draws, [round(result['loss'][str(order)][-1], 4) for order in c['orders']],
              f'{time.time() - began:.0f}s', flush=True)
        out.write_text(json.dumps(result, indent=1))


def ensemble(c, out):
    """What averaging predictions can do with real data alone: K models, each fit to its own N real stories, with
    their predictions averaged with equal weights, against one model fit to all K * N stories (the learning curve).
    No recursion and no synthetic stories. Uses the learning curve's stories."""
    pool, test = load(c)
    count = int(max(c['curve_sizes']))
    result = dict(config=c, models=list(range(1, count + 1)), loss={str(order): [] for order in c['orders']})
    total = None
    for k in range(count):
        model = Model(*layout(*pool.take(k * c['stories'], c['stories'])), max(c['orders']), c['vocab'],
                      kappa=c['kappa'], sampling=False)
        p = model.probabilities(*test, c['orders'])
        total = p if total is None else {order: total[order] + p[order] for order in c['orders']}
        for order in c['orders']:
            result['loss'][str(order)].append(loss(total[order] / (k + 1)))
        print(k + 1, [round(result['loss'][str(order)][-1], 4) for order in c['orders']], flush=True)
        out.write_text(json.dumps(result, indent=1))


def run(c, order, update, seed, out):
    pool, test = load(c)
    n_stories, f = c['stories'], c['fresh_fraction']
    fresh = int(round(f * n_stories))
    start = int(round(max(c['curve_sizes']) * n_stories)) + seed * c['seed_stories']   # after the curve's stories
    rng = np.random.default_rng(1000 + seed)
    kappa = c['kappa'][:order] if isinstance(c['kappa'], list) else c['kappa']

    def fit(corpus, weights=None):
        tok, dist = layout(*corpus)
        weight = None if weights is None else np.repeat(
            np.repeat(np.asarray(weights[0], dtype=np.float32), weights[1]), corpus[1] + 1)
        return Model(tok, dist, order, c['vocab'], weight=weight, kappa=kappa)

    batch = pool.take(start, n_stories)
    start += n_stories
    corpora, masses = [batch], [1.0]                 # counts: every batch, and its weight in the table
    models, mixture = [fit(batch)], np.array([1.0])  # predictions: one model per batch, and its share
    p = models[0].probabilities(*test, [order])[order]
    result = dict(config=c, order=order, update=update, seed=seed, loss=[loss(p)], synthetic_length=[None])
    print(0, round(result['loss'][0], 4), flush=True)
    for n in range(1, c['generations'] + 1):
        began = time.time()
        a = f / (1 + n * f * f)
        real = pool.take(start, fresh)
        start += fresh
        if update.endswith('_fresh'):                # diagnostics that know which stories are fresh
            synthetic = (np.zeros(0, dtype=np.uint16), np.zeros(0, dtype=np.int64))
        else:
            synthetic = generate(models, mixture, order, n_stories - fresh, rng, length=c['length'])
        batch = (np.concatenate([real[0], synthetic[0]]), np.concatenate([real[1], synthetic[1]]))
        if update.startswith('predictions'):
            models.append(fit(batch))
            mixture = np.append((1 - a) * mixture, a)
            p = a * models[-1].probabilities(*test, [order])[order] + (1 - a) * p
        else:
            rho = 1.0 if update == 'counts_fresh' else (1 + n * f * f - f) / (1 + (n - 1) * f * f)
            corpora.append(batch)
            masses = [rho * mass for mass in masses] + [f]
            models.clear()                           # free the previous table before the new one is built
            everything = (np.concatenate([b[0] for b in corpora]), np.concatenate([b[1] for b in corpora]))
            models.append(fit(everything, (masses, [len(b[1]) for b in corpora])))
            del everything
            p = models[0].probabilities(*test, [order])[order]
        result['loss'].append(loss(p))
        result['synthetic_length'].append(float(synthetic[1].mean()) if len(synthetic[1]) else None)
        print(n, round(result['loss'][-1], 4), f'synthetic length {result["synthetic_length"][-1]}',
              f'{time.time() - began:.0f}s', flush=True)
        out.write_text(json.dumps(result, indent=1))


def effective_size(sizes, losses, loss):
    """The number of real stories at which the learning curve (linear in log size between its points) has this
    loss; nan outside the curve."""
    return np.exp(np.interp(-np.asarray(loss), -np.asarray(losses), np.log(sizes), left=np.nan, right=np.nan))


def summary(out):
    """m_eff / N by generation for every finished lineage in the folder, and the mean over seeds. An order whose
    learning curve stops decreasing has no size to read: its losses are kept and its sizes are left out."""
    reference = json.loads((out / 'curve.json').read_text())
    c = dict(reference['config'], data=Path(reference['config']['data']).name)
    n, f = np.arange(c['generations'] + 1), c['fresh_fraction']
    readable = {order: bool((np.diff(losses) < 0).all()) for order, losses in reference['loss'].items()}
    result = dict(config=c, theory=(1 + n * f * f).tolist(), real_received=(1 + n * f).tolist(),
                  curve=dict(sizes=reference['sizes'], loss=reference['loss'], decreasing=readable), lineages={})
    for path in sorted(out.glob('lineage_n*_s*.json')):
        run = json.loads(path.read_text())
        if len(run['loss']) != len(n):
            print('unfinished:', path.name)
            continue
        entry = result['lineages'].setdefault(f"{run['order']}/{run['update']}", dict(seeds=[], loss=[], size=[]))
        entry['seeds'].append(run['seed'])
        entry['loss'].append(run['loss'])
        if readable[str(run['order'])]:
            size = effective_size(reference['sizes'], reference['loss'][str(run['order'])], run['loss'])
            entry['size'].append((size / c['stories']).tolist())
    shown = [g for g in (0, 5, 10, 15, 20) if g < len(n)]
    print(f'{"m_eff / N at generation":28s}' + ' '.join(f'{g:5d}' for g in shown))
    for name, entry in result['lineages'].items():
        entry['mean_loss'] = np.mean(entry['loss'], axis=0).tolist()
        if entry['size']:
            entry['mean_size'] = np.mean(entry['size'], axis=0).tolist()
            print(f'{name:22s} x{len(entry["seeds"])}   ' + ' '.join(f'{entry["mean_size"][g]:5.2f}' for g in shown))
        else:
            del entry['size']
            print(f'{name:22s} x{len(entry["seeds"])}   flat learning curve; loss ' +
                  ' '.join(f'{entry["mean_loss"][g]:.4f}' for g in shown))
    print(f'{"theory 1 + n f^2":28s}' + ' '.join(f'{result["theory"][g]:5.2f}' for g in shown))
    print(f'{"real data received 1 + n f":28s}' + ' '.join(f'{result["real_received"][g]:5.2f}' for g in shown))
    (out / 'summary.json').write_text(json.dumps(result, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['tune', 'curve', 'ensemble', 'run', 'summary'])
    parser.add_argument('--order', type=int)
    parser.add_argument('--update', choices=['predictions', 'counts', 'predictions_fresh', 'counts_fresh'])
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    args = parser.parse_args()
    c = dict(CONFIG, **(json.loads(args.config.read_text()) if args.config else {}))
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == 'summary':
        return summary(args.out)
    if args.action == 'tune':
        return tune(c, args.out / 'kappa.json')
    if c['kappa'] == 'tuned':
        c['kappa'] = json.loads((args.out / 'kappa.json').read_text())['kappa']
    if args.action == 'curve':
        curve(c, args.out / 'curve.json')
    elif args.action == 'ensemble':
        ensemble(c, args.out / 'ensemble.json')
    else:
        run(c, args.order, args.update, args.seed, args.out / f'lineage_n{args.order}_{args.update}_s{args.seed}.json')


if __name__ == '__main__':
    main()
