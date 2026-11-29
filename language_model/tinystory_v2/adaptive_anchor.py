"""Frozen context gates from out-of-fold evidence. No provenance or evaluation labels enter this module."""
import numpy as np
import torch
from torch.nn import functional as F

from .model import autocast, tensors


def story_folds(count, seed):
    """Two balanced folds; all positions in a story stay in the same fold."""
    if count < 4:
        raise ValueError('Cross-fitting needs at least four stories.')
    fold = np.empty(count, dtype=np.int8)
    fold[np.random.default_rng(seed).permutation(count)] = np.arange(count) % 2
    return fold


@torch.no_grad()
def cluster_contexts(teacher, rows, lengths, c, settings, device, seed, stop):
    """Spherical k-means on a uniform sample of valid prefix representations, CPU clustering.

    Only causal input prefixes are embedded; target tokens are never used for cluster assignment.
    Interrupted extraction restarts deterministically; training phases checkpoint separately.
    """
    teacher.eval()
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)])
    pick = np.sort(np.random.default_rng(seed).choice(int(offsets[-1]),
                   min(settings['cluster_tokens'], int(offsets[-1])), replace=False))
    samples = []
    for start in range(0, len(rows), c['eval_batch']):
        end = min(start + c['eval_batch'], len(rows))
        chosen = pick[(pick >= offsets[start]) & (pick < offsets[end])] - offsets[start]
        if len(chosen):
            ids, mask = tensors(rows[start:end], lengths[start:end], device)
            with autocast(device):
                h = teacher(ids[:, :-1], features_only=True)
            features = F.normalize(h[mask].float(), dim=-1)
            samples.append(features[torch.as_tensor(chosen, device=device)].cpu())
        if stop():
            return None
    x = torch.cat(samples)
    if len(x) < settings['groups']:
        raise ValueError('Fewer sampled contexts than groups.')
    generator = torch.Generator().manual_seed(seed)
    centers = x[torch.randperm(len(x), generator=generator)[:settings['groups']]].clone()
    for _ in range(settings['cluster_iterations']):
        assigned = (x @ centers.T).argmax(-1)
        for g in range(len(centers)):
            part = x[assigned == g]
            if len(part):
                centers[g] = F.normalize(part.mean(0), dim=0)
        if stop():
            return None
    return centers.numpy()


@torch.no_grad()
def assign_contexts(teacher, rows, lengths, centers, c, device, stop):
    teacher.eval()
    centers = torch.as_tensor(centers, device=device)
    groups = np.full((len(rows), c['length']), -1, dtype=np.int16)
    for start in range(0, len(rows), c['eval_batch']):
        end = min(start + c['eval_batch'], len(rows))
        ids, mask = tensors(rows[start:end], lengths[start:end], device)
        with autocast(device):
            h = teacher(ids[:, :-1], features_only=True)
        labels = (F.normalize(h.float(), dim=-1) @ centers.T).argmax(-1)
        groups[start:end, :mask.size(1)] = torch.where(mask, labels, -1).cpu().numpy()
        if stop():
            return None
    return groups


@torch.no_grad()
def score_evidence(teacher, pilot, rows, lengths, groups, count, c, device, stop):
    """Per-story/group sums of log p_pilot(y|c) - log p_teacher(y|c), scored without dropout."""
    teacher.eval()
    pilot.eval()
    sums = np.zeros((len(rows), count), dtype=np.float64)
    counts = np.zeros_like(sums, dtype=np.int64)
    for start in range(0, len(rows), c['eval_batch']):
        end = min(start + c['eval_batch'], len(rows))
        ids, mask = tensors(rows[start:end], lengths[start:end], device)
        selected = ids[:, 1:][mask].unsqueeze(-1)
        logps = []
        for model in (teacher, pilot):
            with autocast(device):
                logits = model(ids[:, :-1])
            logps.append(F.log_softmax(logits[mask].float(), -1).gather(1, selected).squeeze(1))
        delta = (logps[1] - logps[0]).cpu().numpy()
        local_stories = np.broadcast_to(np.arange(end - start)[:, None], mask.shape)[mask.cpu().numpy()]
        labels = groups[start:end, :mask.size(1)][mask.cpu().numpy()]
        np.add.at(sums[start:end], (local_stories, labels), delta)
        np.add.at(counts[start:end], (local_stories, labels), 1)
        if stop():
            return None
    return sums, counts


def gate_statistics(sums, counts, folds, settings):
    """Token-weighted means, story-clustered ratio-estimator SEs, and agreement across both folds.

    The lower bounds are heuristics, not simultaneous confidence guarantees: pilots share data across folds.
    Both folds must have adequate support and positive mean-minus-z*SE to weaken a group.
    """
    groups = sums.shape[1]
    if sums.shape != counts.shape or len(folds) != len(sums) or set(np.unique(folds)) != {0, 1}:
        raise ValueError('Invalid cross-fitted evidence arrays.')
    if not np.isfinite(sums).all() or np.any(counts < 0):
        raise ValueError('Invalid evidence values.')
    table, weights = [], []
    for g in range(groups):
        stats = []
        for fold in (0, 1):
            keep = (folds == fold) & (counts[:, g] > 0)
            s, n = sums[keep, g], counts[keep, g]
            stories, tokens = len(s), int(n.sum())
            mean = float(s.sum() / tokens) if tokens else 0.0
            se = float(np.sqrt(stories / (stories - 1) * np.sum((s - mean * n) ** 2)) / tokens) \
                if stories > 1 else None
            enough = stories >= settings['min_stories_per_fold'] and tokens >= settings['min_tokens_per_fold']
            lower = mean - settings['confidence_z'] * se if enough and se is not None else None
            stats.append(dict(fold=fold, stories=stories, tokens=tokens, mean_gain=mean,
                              story_cluster_se=se, lower_bound=lower))
        evidence = max(0.0, min(x['lower_bound'] for x in stats)) \
            if all(x['lower_bound'] is not None for x in stats) else 0.0
        weight = settings['weight_floor'] + (1 - settings['weight_floor']) * np.exp(
            -evidence / settings['gate_temperature'])
        weights.append(float(weight))
        table.append(dict(group=g, folds=stats, evidence=evidence, weight=float(weight)))
    return np.array(weights, dtype=np.float32), table


def token_weights(groups, weights):
    valid = groups >= 0
    if valid.any() and groups[valid].max() >= len(weights):
        raise ValueError('Group index outside gate.')
    out = np.zeros(groups.shape, dtype=np.float32)
    out[valid] = weights[groups[valid]]
    return out


def control_weights(train_groups, extra_groups, weights, seed):
    """Exact marginal-matched control: shuffle weights among valid tokens within each context pool.

    The uniform arm uses the combined token-weighted mean; padding always has zero weight.
    """
    adaptive = tuple(token_weights(g, weights) for g in (train_groups, extra_groups))
    masks = tuple(g >= 0 for g in (train_groups, extra_groups))
    total = sum(int(m.sum()) for m in masks)
    mean = sum(float(w[m].sum(dtype=np.float64)) for w, m in zip(adaptive, masks)) / total
    uniform = tuple(np.where(m, mean, 0).astype(np.float32) for m in masks)
    rng = np.random.default_rng(seed)
    shuffled = []
    for w, m in zip(adaptive, masks):
        out = np.zeros_like(w)
        out[m] = rng.permutation(w[m])
        shuffled.append(out)
    return dict(adaptive=adaptive, uniform=uniform, shuffled=tuple(shuffled)), mean
