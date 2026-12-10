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


def debiased_gate_statistics(sums, counts, folds, reference_sums, reference_counts, fresh_fraction, settings):
    """Estimate real-component weak-vs-strong gain without story provenance.

    Arrays contain per-STORY group sums/counts, including zeros. Under M=f R+(1-f)Q,
    E_M[S]-(1-f)E_Q[S] = f E_R[S]. Subtract counts too: story fractions are not token fractions.
    Reference stories must be independent of pilot fitting. Each fold has its own pilot-pair scores on that
    reference corpus. Ratio SEs include both mixture and reference sampling variability; shared pilots,
    learned groups and reference reuse mean these remain heuristic, not simultaneous coverage guarantees.
    """
    if not 0 < fresh_fraction <= 1 or sums.shape != counts.shape or len(folds) != len(sums) \
            or set(np.unique(folds)) != {0, 1} or reference_sums.shape != reference_counts.shape \
            or reference_sums.ndim != 3 or reference_sums.shape[0] != 2 \
            or reference_sums.shape[2] != sums.shape[1] or reference_sums.shape[1] < 2:
        raise ValueError('Invalid mixture/reference evidence arrays.')
    if any(not np.isfinite(x).all() for x in (sums, counts, reference_sums, reference_counts)) \
            or np.any(counts < 0) or np.any(reference_counts < 0):
        raise ValueError('Invalid evidence values.')
    synthetic_fraction = 1 - fresh_fraction
    weights, table = [], []
    for g in range(sums.shape[1]):
        stats = []
        for fold in (0, 1):
            sm, cm = sums[folds == fold, g], counts[folds == fold, g]
            sq, cq = reference_sums[fold, :, g], reference_counts[fold, :, g]
            denominator = float(cm.mean() - synthetic_fraction * cq.mean())
            numerator = float(sm.mean() - synthetic_fraction * sq.mean())
            mean = numerator / denominator if denominator > 0 else None
            se = float(np.sqrt(np.var(sm - mean*cm, ddof=1)/len(sm) + synthetic_fraction**2 *
                       np.var(sq - mean*cq, ddof=1)/len(sq)) / denominator) \
                if mean is not None and len(sm) > 1 else None
            # Refuse unstable ratios whose estimated real-context mass is indistinguishable from zero.
            mass_se = float(np.sqrt(np.var(cm, ddof=1)/len(cm) + synthetic_fraction**2 *
                                   np.var(cq, ddof=1)/len(cq))) if len(cm) > 1 else None
            enough = (int((cm > 0).sum()) >= settings['min_stories_per_fold'] and
                      denominator*len(cm) >= settings['min_tokens_per_fold'] and mass_se is not None and
                      denominator > settings['confidence_z']*mass_se)
            lower = mean - settings['confidence_z']*se if enough and se is not None else None
            stats.append(dict(fold=fold, stories=int((cm > 0).sum()), tokens=int(cm.sum()),
                              reference_stories=len(sq), reference_tokens=int(cq.sum()),
                              mixed_mean_gain=float(sm.sum()/cm.sum()) if cm.sum() else None,
                              synthetic_mean_gain=float(sq.sum()/cq.sum()) if cq.sum() else None,
                              estimated_real_tokens=denominator*len(cm), real_mass_se=mass_se,
                              mean_gain=mean, story_cluster_se=se, lower_bound=lower))
        evidence = max(0., min(x['lower_bound'] for x in stats)) \
            if all(x['lower_bound'] is not None for x in stats) else 0.
        weight = settings['weight_floor'] + (1-settings['weight_floor'])*np.exp(-evidence/settings['gate_temperature'])
        weights.append(float(weight))
        table.append(dict(group=g, folds=stats, evidence=evidence, weight=float(weight)))
    return np.asarray(weights, dtype=np.float32), table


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


def threeway_gate_statistics(candidate_sums, counts, folds, candidate_reference_sums, reference_counts,
                            fresh_fraction, settings):
    """Select weak/standard/strong by paired evidence, retaining standard when no clear winner exists.

    Input scores are weak-minus-standard and strong-minus-standard on the SAME stories. Subtract the raw
    per-story scores before estimating weak-versus-strong uncertainty, preserving covariance. A nonstandard
    choice must beat BOTH other choices in BOTH folds by a positive heuristic lower bound. No forced routing.
    """
    if set(candidate_sums) != {'weak', 'strong'} or set(candidate_reference_sums) != {'weak', 'strong'}:
        raise ValueError('Three-way selection needs weak and strong scores relative to standard.')
    comparisons = {}
    for name in ('weak', 'strong'):
        _, comparisons[name + '_vs_standard'] = debiased_gate_statistics(
            candidate_sums[name], counts, folds, candidate_reference_sums[name], reference_counts,
            fresh_fraction, settings)
    difference = candidate_sums['weak'] - candidate_sums['strong']
    reference_difference = candidate_reference_sums['weak'] - candidate_reference_sums['strong']
    for name, sign in (('weak_vs_strong', 1.), ('strong_vs_weak', -1.)):
        _, comparisons[name] = debiased_gate_statistics(sign*difference, counts, folds,
            sign*reference_difference, reference_counts, fresh_fraction, settings)
    factors = dict(weak=settings['pilot_strength_factor'], standard=1., strong=settings['strong_pilot_strength_factor'])
    weights, table = [], []
    for g in range(counts.shape[1]):
        weak_wins = comparisons['weak_vs_standard'][g]['evidence'] > 0 and comparisons['weak_vs_strong'][g]['evidence'] > 0
        strong_wins = comparisons['strong_vs_standard'][g]['evidence'] > 0 and comparisons['strong_vs_weak'][g]['evidence'] > 0
        choice = 'weak' if weak_wins else 'strong' if strong_wins else 'standard'
        weights.append(factors[choice])
        table.append(dict(group=g, choice=choice, weight=factors[choice],
                          comparisons={name: values[g] for name, values in comparisons.items()}))
    return np.asarray(weights, dtype=np.float32), table
