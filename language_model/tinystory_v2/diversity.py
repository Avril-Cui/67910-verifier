"""Precision and recall of generated stories against real stories, generation by generation. No training.

  python -m language_model.tinystory_v2.diversity --pool ~/orcd/pool/recursive-lm --data $TS_DATA --out OUT
  python -m language_model.tinystory_v2.diversity --plot reports/tinystory_diversity.json      # redraw only

For every saved generation of each learner in LEARNERS, take STORIES temperature-1 samples from that generation's
model and compare them with STORIES held-out real stories (the test split):

  precision  share of generated stories that lie inside the real stories' neighbourhoods (quality)
  recall     share of real stories that lie inside the generated stories' neighbourhoods (diversity)

These are the k-nearest-neighbour estimates of Kynkaanniemi et al. (2019), with k = 3: a point lies inside a set's
neighbourhoods if it is within some member's distance to its k-th nearest neighbour in that set. Density and coverage
(Naeem et al., 2020) are stored too. Stories are embedded by one fixed model for every learner, the generation-0
model of seed 3100: the mean of its final hidden states over the story's tokens.

Samples: generation n's model has usually already been sampled, because generation n+1 trained on those stories
(saved as g<n+1>/synthetic.npy); they are reused. Models never sampled (fresh-only learners, last generations) are
sampled here into OUT/samples/. The "real vs real" reference compares the validation split with the test split and
shows what a perfect model would score with this many stories.

Writes OUT/diversity.json after every model (a rerun skips what is done) and OUT/diversity.png.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .common import model_config, read, write
from .model import autocast, load_model, sample, story_statistics

# Learners to score: (run folder under the pool, seed) pairs that share a task name.
LEARNERS = [
    dict(key='fresh', label='Fresh-only (no memory)', task='fresh_reset', color='#168A80',
         sources=[('ts2-scratch12-f50', 3100), ('ts2-scratch12-f50', 3101)]),
    dict(key='unregularized', label='Unregularized', task='unregularized', color='#D66545',
         sources=[('ts2-scratch12-f50', 3100), ('ts2-scratch12-f50', 3101)]),
    dict(key='growing_scratch', label='Growing anchor, from scratch', task='klgrowctx2ep2', color='#6654A3',
         sources=[('ts2-growing-ctx2ep2-g12', 3100), ('ts2-growing-ctx2ep2-g12', 3101)]),
    dict(key='growing_matched', label='Growing anchor, warm start + matched masks', task='wm_grow', color='#C08A1E',
         sources=[('ts2-warmmatch-f50', 3100), ('ts2-warmmatch2-f50', 3101), ('ts2-warmmatch3-f50', 3102)]),
]
EMBEDDER = ('ts2-scratch12-f50', 3100)      # generation-0 model used to embed every story
SAMPLE_SEED = 271828


@torch.no_grad()
def features(model, rows, lengths, c, device, batch=128):
    """Mean final hidden state over each story's tokens (BOS through EOS), as float32."""
    model.eval()
    out = []
    for start in range(0, len(rows), batch):
        size = torch.as_tensor(np.asarray(lengths[start:start + batch]).astype(np.int64), device=device)
        width = min(c['length'], int(size.max()) + 1)
        ids = torch.as_tensor(np.asarray(rows[start:start + batch, :width]).astype(np.int64), device=device)
        keep = torch.arange(width, device=device)[None, :] <= size[:, None]
        with autocast(device):
            x = model.tokens(ids) + model.positions(torch.arange(width, device=device))
            for block in model.blocks:
                x, _ = block(x)
            x = model.norm(x)
        x = x.float() * keep[..., None]
        out.append(x.sum(1) / keep.sum(1, keepdim=True))
    return torch.cat(out)


@torch.no_grad()
def precision_recall(real, fake, k=3):
    """k-NN precision, recall, density and coverage of `fake` against `real` (rows are points)."""
    real, fake = real.double(), fake.double()
    radius_real = torch.cdist(real, real).kthvalue(k + 1, dim=1).values       # k-th neighbour, excluding itself
    radius_fake = torch.cdist(fake, fake).kthvalue(k + 1, dim=1).values
    distance = torch.cdist(real, fake)                                         # real x fake
    inside_real = distance <= radius_real[:, None]
    return dict(precision=inside_real.any(0).double().mean().item(),
                recall=(distance <= radius_fake[None, :]).any(1).double().mean().item(),
                density=inside_real.sum(0).double().mean().item() / k,
                coverage=(distance.min(1).values <= radius_real).double().mean().item())


def saved_stories(folder, count):
    """Stories the next generation trained on, if that sampling finished and holds at least `count`."""
    paths = (folder / 'synthetic.npy', folder / 'synthetic_lengths.npy', folder / 'synthetic_sampling.json')
    if not all(p.exists() for p in paths):
        return None
    progress = read(paths[2])
    if progress['done'] < progress['total'] or progress['total'] < count:
        return None
    return np.load(paths[0], mmap_mode='r')[:count], np.load(paths[1], mmap_mode='r')[:count]


def model_path(root, task, seed, generation):
    if generation == 0:
        return root / f'initial_s{seed}/g00/model.pt'
    return root / f'{task}_s{seed}/g{generation:02d}/model.pt'


def score(pool, data, out, stories, k, device):
    out.mkdir(parents=True, exist_ok=True)
    (out / 'samples').mkdir(exist_ok=True)
    path = out / 'diversity.json'
    result = read(path) if path.exists() else dict(entries={})
    settings = dict(stories=stories, k=k, embedder=f'{EMBEDDER[0]}/initial_s{EMBEDDER[1]}/g00', sample_seed=SAMPLE_SEED,
                    feature='mean final hidden state over story tokens')
    if result.get('settings', settings) != settings:
        raise ValueError('Settings differ from the saved results. Use a new --out.')
    result['settings'] = settings
    result['learners'] = [dict(key=l['key'], label=l['label'], task=l['task'], color=l['color'],
                               seeds=[seed for _, seed in l['sources']]) for l in LEARNERS]
    embed_config = read(pool / EMBEDDER[0] / 'config.json')
    embedder = load_model(embed_config, device, model_path(pool / EMBEDDER[0], None, EMBEDDER[1], 0))
    real = {}
    for split in ('test', 'validation'):
        rows = np.load(data / f'{split}.npy', mmap_mode='r')[:stories]
        lengths = np.load(data / f'{split}_lengths.npy', mmap_mode='r')[:stories]
        real[split] = features(embedder, rows, lengths, embed_config, device)
        if split == 'test':
            result['real_stories'] = story_statistics(rows, lengths, embed_config)
    if len(real['test']) < stories:
        raise ValueError(f'Only {len(real["test"])} test stories; lower --stories.')
    result['real_vs_real'] = precision_recall(real['test'], real['validation'], k)
    print(f'real vs real: {result["real_vs_real"]}', flush=True)
    write(path, result)
    for learner in LEARNERS:
        for run, seed in learner['sources']:
            root = pool / run
            if not (root / 'config.json').exists():
                print(f'{learner["key"]} s{seed}: run {run} not found, skipped', flush=True)
                continue
            c = read(root / 'config.json')
            if model_config(c) != model_config(embed_config):
                raise ValueError(f'{run} uses a different model than the embedder.')
            for generation in range(c['generations'] + 1):
                name = f'{learner["key"]}/s{seed}/g{generation:02d}'
                checkpoint = model_path(root, learner['task'], seed, generation)
                if name in result['entries'] or not checkpoint.exists():
                    continue
                batch = saved_stories(root / f'{learner["task"]}_s{seed}/g{generation + 1:02d}', stories)
                source = 'saved'
                if batch is None:
                    source = 'sampled'
                    model = load_model(c, device, checkpoint).eval().requires_grad_(False)
                    batch = sample(model, stories, c, SAMPLE_SEED, out / 'samples' / name.replace('/', '_'),
                                      device, lambda: False)
                    del model
                rows, lengths = batch
                entry = precision_recall(real['test'], features(embedder, rows, lengths, embed_config, device), k)
                entry.update(story_statistics(rows, lengths, c), samples=source)
                result['entries'][name] = entry
                write(path, result)
                print(f'{name}: precision {entry["precision"]:.3f} recall {entry["recall"]:.3f} '
                      f'distinct 4-grams {entry["distinct_4gram_ratio"]:.3f} ({source} stories)', flush=True)
    return result


def curves(result, metric):
    """{learner key: {seed: [value by generation]}} for the generations present."""
    table = {}
    for name, entry in result['entries'].items():
        key, seed, generation = name.split('/')
        table.setdefault(key, {}).setdefault(seed, {})[int(generation[1:])] = entry[metric]
    return {key: {seed: [values[g] for g in sorted(values)] for seed, values in seeds.items()}
            for key, seeds in table.items()}


def plot(result, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    panels = [('precision', 'Precision (quality)', result['real_vs_real']['precision']),
              ('recall', 'Recall (diversity)', result['real_vs_real']['recall']),
              ('distinct_4gram_ratio', 'Distinct 4-grams', result['real_stories']['distinct_4gram_ratio'])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, (metric, title, reference) in zip(axes, panels):
        table = curves(result, metric)
        for learner in result['learners']:
            seeds = table.get(learner['key'], {})
            if not seeds:
                continue
            for values in seeds.values():
                ax.plot(range(len(values)), values, color=learner['color'], lw=.7, alpha=.45)
            shared = min(len(v) for v in seeds.values())
            mean = np.mean([v[:shared] for v in seeds.values()], axis=0)
            ax.plot(range(shared), mean, color=learner['color'], lw=2, marker='o', ms=3, label=learner['label'])
        ax.axhline(reference, color='#555555', ls='--', lw=1, label='Real stories')
        ax.set(title=title, xlabel='Generation')
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.grid(alpha=.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=len(labels), frameon=False)
    s = result['settings']
    fig.suptitle(f'Generated vs. real TinyStories: {s["stories"]:,} stories per model, k = {s["k"]} nearest neighbours; '
                 'thick line: mean over seeds')
    fig.tight_layout(rect=(0, .07, 1, .94))
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=Path, help='folder holding the run folders (ts2-...)')
    parser.add_argument('--data', type=Path, help='prepared TinyStories data')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stories', type=int, default=4096)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--plot', type=Path, help='redraw the figure next to this diversity.json and exit')
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    if args.plot:
        plot(json.loads(args.plot.read_text()), args.plot.with_suffix('.png'))
        print(args.plot.with_suffix('.png'))
        return
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError('Scoring needs a GPU allocation.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = args.out.expanduser().resolve()
    result = score(args.pool.expanduser().resolve(), args.data.expanduser().resolve(), out, args.stories, args.k, device)
    plot(result, out / 'diversity.png')
    print(out / 'diversity.png')


if __name__ == '__main__':
    main()
