"""Evaluate MNIST generators and render samples, plots, and the experiment report."""
import csv
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import torch.nn.functional as F
from .data import partition, images, sample_images, generation_schedule
from .model import make_scheduler, make_model, load_ema
from .utils import (atomic_json, atomic_torch, read_json, sha256, source_hash,
                    seed_all, autocast, log, signatures_compatible)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.hidden = nn.Linear(64*7*7, 128)
        self.output = nn.Linear(128, 10)

    def forward(self, x, features=False):
        if x.shape[-1] == 32:
            x = x[:, :, 2:-2, 2:-2]
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        z = F.relu(self.hidden(x.flatten(1)))
        logits = self.output(z)
        return (logits, z) if features else logits


@torch.no_grad()
def classify(model, x, device):
    probabilities, features = [], []
    for chunk in x.split(256):
        a, b = model(chunk.to(device), features=True)
        probabilities.append(a.softmax(-1).cpu())
        features.append(b.cpu())
    return torch.cat(probabilities), torch.cat(features)


def train_classifier(c, device):
    root = Path(c.run_dir)
    path = root/'classifier.pt'
    signature = dict(config_hash=c.digest, partition_hash=sha256(root/'partitions.json'),
                     source_hash=source_hash('classifier'))
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=False)
        if not signatures_compatible(saved['signature'], signature, c):
            raise ValueError('Classifier signature changed')
        model = Classifier().to(device)
        model.load_state_dict(saved['model'])
        return model.eval(), saved
    seed_all(c.seed+71)
    p = partition(c)
    x, y = images(c, p['classifier'])
    vx, vy = images(c, p['validation'])
    x, y = x.to(device), y.to(device)
    model = Classifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, history = 0., []
    started = time.monotonic()
    best_state = None
    for epoch in range(1, 21):
        model.train()
        order = torch.randperm(len(x), device=device)
        for ids in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[ids]), y[ids])
            loss.backward()
            optimizer.step()
        model.eval()
        probabilities, _ = classify(model, vx, device)
        accuracy = float((probabilities.argmax(-1) == vy).float().mean())
        history.append(dict(epoch=epoch, validation_accuracy=accuracy))
        log(f'Classifier epoch {epoch}: validation accuracy {accuracy:.4%}')
        if accuracy > best:
            best = accuracy
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    saved = dict(signature=signature, model=best_state, validation_accuracy=best,
        history=history, elapsed_seconds=time.monotonic()-started)
    atomic_torch(path, saved)
    atomic_json(root/'classifier.json', {k: v for k, v in saved.items() if k != 'model'})
    model.load_state_dict(best_state)
    return model.eval(), saved


@torch.no_grad()
def denoising_loss(c, model, x, device, seed=98231):
    rng = torch.Generator(device=device).manual_seed(seed)
    scheduler = make_scheduler(c)
    total = 0.
    for chunk in x.split(128):
        chunk = chunk.to(device)
        times = torch.randint(c.timesteps, (len(chunk),), generator=rng, device=device)
        noise = torch.randn(chunk.shape, generator=rng, device=device)
        noisy = scheduler.add_noise(chunk, noise, times)
        with autocast(c, device):
            prediction = model(noisy, times).sample
        total += float((prediction.float()-noise).square().flatten(1).mean(1).sum())
    return total/len(x)


def kernel_distance(real, generated, seed=781):
    """Unbiased polynomial MMD²; subset SD is not a cross-training-run SE."""
    rng = np.random.default_rng(seed)
    r, g = real.double().numpy(), generated.double().numpy()
    size = min(1000, len(r), len(g))
    if size < 2:
        raise ValueError('At least two images required')
    values = []
    for _ in range(20):
        a = r[rng.choice(len(r), size, replace=False)]
        b = g[rng.choice(len(g), size, replace=False)]
        aa, bb, ab = (a@a.T/128+1)**3, (b@b.T/128+1)**3, (a@b.T/128+1)**3
        values.append(float((aa.sum()-np.trace(aa)+bb.sum()-np.trace(bb))/(size*(size-1))-2*ab.mean()))
    return dict(mean=float(np.mean(values)), subset_std=float(np.std(values, ddof=1)),
                subsets=20, subset_size=size, representation='MNIST classifier hidden ReLU features, 128 dimensions')


@torch.no_grad()
def precision_recall(real, generated, k=3, chunk_size=256):
    """Kynkaanniemi et al. (2019) support-ball precision/recall, in caller features.

    Each ball reaches its center's kth OTHER neighbor. Precision tests generated
    points against the union of real balls; recall reverses the two sets.
    Uses unnormalized Euclidean features, inclusive boundaries, no radius pruning.
    """
    if (real.ndim != 2 or generated.ndim != 2 or real.shape[1] != generated.shape[1]
            or real.shape[1] == 0 or not isinstance(k, int) or k < 1
            or min(len(real), len(generated)) <= k or chunk_size < 1):
        raise ValueError('Expected matching feature dimensions, positive k/chunk size, and more than k samples')
    real, generated = real.detach().cpu().double(), generated.detach().cpu().double()
    if not torch.isfinite(real).all() or not torch.isfinite(generated).all():
        raise ValueError('Features must be finite')

    def distances(a, b):
        # Direct differences avoid cancellation for duplicates and close neighbors.
        return torch.cdist(a, b, compute_mode='donot_use_mm_for_euclid_dist')

    def radii(features):
        values = []
        for start in range(0, len(features), chunk_size):
            d = distances(features[start:start+chunk_size], features)
            rows = torch.arange(len(d))
            d[rows, rows+start] = torch.inf  # Exclude self, retain other duplicates.
            values.append(d.kthvalue(k, dim=1).values)
        return torch.cat(values)

    real_radii, generated_radii = radii(real), radii(generated)
    precision_hits = recall_hits = 0
    generated_covered = torch.zeros(len(generated), dtype=torch.bool)
    for start in range(0, len(real), chunk_size):
        d = distances(real[start:start+chunk_size], generated)
        generated_covered |= (d <= real_radii[start:start+len(d), None]).any(dim=0)
        recall_hits += int((d <= generated_radii[None, :]).any(dim=1).sum())
    precision_hits = int(generated_covered.sum())
    return dict(precision=precision_hits/len(generated), recall=recall_hits/len(real),
        precision_hits=precision_hits, recall_hits=recall_hits, k=k,
        real_count=len(real), generated_count=len(generated),
        feature_dimensions=real.shape[1], distance='Euclidean, unnormalized features',
        estimator='Kynkaanniemi et al. 2019, union of kth-neighbor balls',
        reference='https://arxiv.org/abs/1904.06991')


def evaluation_signature(c, checkpoint, split):
    return dict(config_hash=c.digest, checkpoint_hash=sha256(checkpoint), split=split,
        classifier_hash=sha256(Path(c.run_dir)/'classifier.pt'),
        partition_hash=sha256(Path(c.run_dir)/'partitions.json'),
        evaluation_source_hash=source_hash('evaluation'))


def evaluate_model(c, checkpoint, folder, generation, device, split='validation'):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    classifier, classifier_record = train_classifier(c, device)
    signature = evaluation_signature(c, checkpoint, split)
    result_path = folder/f'{split}.json'
    cached = read_json(result_path) if result_path.exists() else None
    if cached and not signatures_compatible(cached['signature'], signature, c):
        cached = None
    if cached and cached.get('sample_grid_layout') == 'predicted_digit_rows_v1':
        if (folder/'samples.png').exists() and cached.get('sample_grid_hash') == sha256(folder/'samples.png'):
            return cached
    p = partition(c)
    real, _ = images(c, p['validation'] if split == 'validation' else None, test=split == 'test')
    # Fixed 2000 held-out images for feature and noise metrics, never for fitting.
    real = real[:c.eval_samples]
    synthetic = sample_images(c, checkpoint, folder/'samples', c.eval_samples,
        c.seed+1000000+10000*generation, device)
    prob, gen_features = classify(classifier, synthetic, device)
    # Keep a frequency-representative grid for inspection as well as the requested
    # balanced display. All numerical metrics still use the complete sample set.
    grid_image(synthetic[:100], folder/'random_samples.png')
    layout = digit_grid(synthetic, prob.argmax(-1), folder/'samples.png')
    if cached:
        cached.update(sample_grid_layout='predicted_digit_rows_v1',
                      sample_grid_hash=sha256(folder/'samples.png'), display=layout)
        atomic_json(result_path, cached)
        return cached
    real_prob, real_features = classify(classifier, real, device)
    confidence, predicted = prob.max(-1)
    freq = torch.bincount(predicted, minlength=10).float()/len(prob)
    real_freq = torch.bincount(real_prob.argmax(-1), minlength=10).float()/len(real_prob)
    model = load_ema(c, checkpoint, device)
    loss = denoising_loss(c, model, real, device)
    # Compare against the actual real arrivals accessible to this method's fit.
    dataset_file = Path(checkpoint).parent/'dataset.json'
    dataset = read_json(dataset_file)
    real_training, _ = images(c, dataset['real_indices'])
    _, train_features = classify(classifier, real_training, device)
    distances = torch.cdist(gen_features[:100], train_features)
    nearest_dist, nearest = distances.min(-1)
    pairs = torch.stack([synthetic[:100], real_training[nearest]], 1).flatten(0, 1)
    grid_image(pairs, folder/'nearest_training_pairs.png', columns=10)
    metrics = dict(signature=signature, generation=generation, samples=len(synthetic),
        classifier_validation_accuracy=classifier_record['validation_accuracy'],
        confidence_mean=float(confidence.mean()), confidence_ge_09=float((confidence >= .9).float().mean()),
        digit_frequencies=freq.tolist(), real_digit_frequencies=real_freq.tolist(),
        class_entropy=float(-(freq[freq > 0]*freq[freq > 0].log()).sum()),
        confidence_quantiles=torch.quantile(confidence, torch.tensor([0., .1, .5, .9, 1.])).tolist(),
        classifier_feature_kernel_distance=kernel_distance(real_features, gen_features),
        classifier_feature_precision_recall=precision_recall(real_features, gen_features),
        denoising_loss=loss, nearest_training_distances=nearest_dist.tolist(),
        nearest_training_indices=[dataset['real_indices'][i] for i in nearest.tolist()],
        sampling=read_json(folder/'samples'/'complete.json'),
        training=read_json(Path(checkpoint).parent/'training.json'),
        sample_grid=str(folder/'samples.png'), sample_grid_layout='predicted_digit_rows_v1',
        sample_grid_hash=sha256(folder/'samples.png'), display=layout)
    atomic_json(result_path, metrics)
    log(f'Evaluated g{generation} {checkpoint}: confidence>=.9 {metrics["confidence_ge_09"]:.3f}, '
        f'min digit {min(metrics["digit_frequencies"]):.3f}, denoising {loss:.5f}')
    return metrics


def digit_grid(images, predictions, path, columns=10):
    """Rows 0..9, stable first-N selection, no confidence filtering or duplication.

    Labels are evaluator predictions: the unconditional generator has no labels.
    Missing examples remain visibly empty and counts are recorded alongside the grid.
    """
    if len(images) != len(predictions) or images.ndim != 4 or images.shape[1:] != (1, 32, 32):
        raise ValueError('Expected matching predictions and N×1×32×32 images')
    if columns < 1 or predictions.ndim != 1 or ((predictions < 0) | (predictions > 9)).any():
        raise ValueError('Predicted digits must be in 0..9')
    pixels = ((images.detach().cpu().clamp(-1, 1)+1)*127.5).round().byte().numpy()[:, 0]
    predictions = predictions.detach().cpu()
    left, top, cell = 30, 24, 36
    canvas = Image.new('RGB', (left+columns*cell+4, top+10*cell+4), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    draw.text((left, 6), 'Predicted digit: first samples in generation order', fill='black')
    rows = []
    for digit in range(10):
        matching = torch.nonzero(predictions == digit, as_tuple=True)[0].tolist()
        selected = matching[:columns]
        y = top+digit*cell
        draw.text((10, y+10), str(digit), fill='black')
        for column in range(columns):
            x = left+column*cell
            if column < len(selected):
                canvas.paste(Image.fromarray(pixels[selected[column]]).convert('RGB'), (x, y))
            else:
                draw.rectangle((x, y, x+31, y+31), fill='#dddddd', outline='#aaaaaa')
                draw.text((x+13, y+9), '-', fill='#666666')
        rows.append(dict(digit=digit, available=len(matching), indices=selected,
                         missing=columns-len(selected)))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)
    layout = dict(label_source='frozen evaluation classifier', columns=columns, rows=rows,
                  selection='first occurrences in original sample order; no confidence filtering')
    atomic_json(Path(path).with_suffix('.json'), layout)
    return layout


def grid_image(images, path, columns=10):
    x = ((images.detach().cpu().clamp(-1, 1)+1)*127.5).round().byte().numpy()[:, 0]
    rows = (len(x)+columns-1)//columns
    canvas = np.full((rows*34, columns*34), 128, dtype=np.uint8)
    for i, im in enumerate(x):
        row, column = divmod(i, columns)
        canvas[row*34:row*34+32, column*34:column*34+32] = im
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(path)


def report(c):
    root = Path(c.run_dir)
    records = []
    schedule = generation_schedule(c)
    through_generation = schedule[-1]['generation']
    for arrival in schedule:
        generation, methods = arrival['generation'], arrival['methods']
        for method in methods:
            folder = root/'generation_0' if generation == 0 else root/f'generation_{generation}'/method
            for split in ('validation', 'test'):
                path = folder/'evaluation'/f'{split}.json'
                if path.exists():
                    m = read_json(path)
                    if 'classifier_feature_precision_recall' not in m:
                        # During an evaluation upgrade, the other split may still
                        # have legacy results. Plot only complete metric records.
                        continue
                    records.append(dict(generation=generation, method=method, split=split,
                        denoising_loss=m['denoising_loss'], confidence_ge_09=m['confidence_ge_09'],
                        class_entropy=m['class_entropy'], minimum_digit_frequency=min(m['digit_frequencies']),
                        kernel_distance=m['classifier_feature_kernel_distance']['mean'],
                        precision=m['classifier_feature_precision_recall']['precision'],
                        recall=m['classifier_feature_precision_recall']['recall'],
                        training_seconds=m['training']['elapsed_seconds'],
                        sampling_seconds=m['sampling']['elapsed_seconds']))
    if not records:
        return
    with (root/'summary.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    expected_fits = sum(len(arrival['methods']) for arrival in schedule)
    split = 'test' if sum(r['split'] == 'test' for r in records) == expected_fits else 'validation'
    selected = [r for r in records if r['split'] == split]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    labels = dict(fresh_only='Fresh-only', mixed_unregularized='Mixed unregularized',
                  method2='Mixed + KL anchor')
    for method in ('fresh_only', 'mixed_unregularized', 'method2'):
        rows = [r for r in selected if r['method'] in (method, 'initial')]
        for ax, key, title in zip(axes, ('kernel_distance', 'precision', 'recall'),
                ('Classifier-feature MMD² ↓', 'Generative precision ↑', 'Generative recall ↑')):
            ax.plot([r['generation'] for r in rows], [r[key] for r in rows], marker='o', label=labels[method])
            ax.set(xlabel='Generation', title=title, xticks=range(through_generation+1))
            ax.grid(alpha=.25)
    axes[0].set_ylabel('Unbiased polynomial MMD²')
    for ax in axes[1:]:
        ax.set(ylim=(0, 1.02), ylabel='Fraction', yticks=np.linspace(0, 1, 6))
    axes[0].legend(fontsize=8)
    fig.suptitle(f'MNIST classifier features — {split}; 2,000 real / 2,000 generated; k=3; one seed')
    fig.tight_layout()
    fig.savefig(root/'trajectories.png', dpi=160)
    fig.savefig(root/'trajectories.pdf')
    plt.close(fig)
    gate = read_json(root/'generation_0_validation.json') if (root/'generation_0_validation.json').exists() else {}
    lines = ['# MNIST diffusion pilot', '',
        'Unconditional 32×32 DDPM; 10,000 images per fit; 2,000 fresh + 8,000 own-model images for mixed fits. '
        'Students restart from random weights. Method 2 uses normalized transition KL with λ=1.', '',
        f'Planned horizon: generation {through_generation}. Fresh-only ends at generation {c.generations}; '
        'any later generations continue the two mixed lineages using previously unseen real images '
        'within each lineage. These images may have appeared in the separate fresh-only baseline. '
        'Classifier, validation, and test data remain reserved. The original fit configuration '
        'is unchanged; `continuation.json` records the extended data allocation.', '',
        f'Generation-0 validation passed: **{gate.get("passed", False)}**. '
        f'Visual assessment: {gate.get("visual_notes", "pending")}', '',
        'The feature distance uses a separately trained MNIST classifier, not Inception features. '
        'Transition KL is not image-distribution KL. One seed provides no across-run uncertainty.', '',
        'MMD² uses the unbiased polynomial-kernel estimator with kernel `(aᵀb/128 + 1)³`, '
        'averaged over 20 subsets of 1,000 samples. Negative estimates are retained. '
        'Precision and recall use [Kynkaanniemi et al. (2019)](https://arxiv.org/abs/1904.06991) '
        'with k=3, Euclidean distances in the same unnormalized 128-dimensional classifier features, '
        'and all 2,000 real / 2,000 generated examples. Precision is the generated fraction inside '
        'the union of real-neighbor balls; recall is the real fraction inside generated-neighbor balls. '
        'These are generative support metrics, not digit-label classification precision/recall. '
        'The real reference set is fixed across methods and generations within each split; '
        'all curves share generation 0. Higher precision/recall and lower MMD² are preferred. '
        'No error bars imply uncertainty across training seeds; only one seed was run.', '',
        'The displayed grid has rows 0–9 according to the frozen classifier, with the first ten '
        'examples per predicted digit and no confidence filtering. Metrics use all 2,000 samples; '
        '`random_samples.png` retains the original first 100 images.', '',
        f'## {split.capitalize()} results', '',
        '| Generation | Method | Classifier-feature MMD² | Precision | Recall | Confidence ≥0.9 | Class entropy | Denoising loss |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in selected:
        lines.append(f'| {r["generation"]} | {r["method"]} | {r["kernel_distance"]:.5f} | '
            f'{r["precision"]:.4f} | {r["recall"]:.4f} | '
            f'{r["confidence_ge_09"]:.3f} | {r["class_entropy"]:.4f} | {r["denoising_loss"]:.5f} |')
    lines += ['', '![Trajectories](../diffusion/results/mnist/trajectories.png)', '',
              '![Initial samples](../diffusion/results/mnist/generation_0/evaluation/samples.png)', '',
              'Full configurations, checkpoint lineage, images, timings, audits, and per-digit frequencies '
              'are saved in `diffusion/results/mnist/`.', '']
    Path('reports').mkdir(exist_ok=True)
    Path('reports/diffusion_mnist.md').write_text('\n'.join(lines))
