"""Lossless reference-event storage avoids saving unchanged anchors repeatedly."""
import numpy as np


def save(path, result):
    arrays = {}
    for name, metrics in result.items():
        for key, a in metrics.items():
            if key not in ('reference_prob', 'reference_before'):
                arrays[f'{name}__{key}'] = a
        if 'reference_prob' in metrics:
            reference = metrics['reference_prob']
            events = np.column_stack(np.nonzero(metrics['promoted']))
            arrays[f'{name}__reference_initial'] = reference[0]
            arrays[f'{name}__reference_events'] = events
            arrays[f'{name}__reference_updates'] = reference[events[:,0], events[:,1]]
    np.savez_compressed(path, **arrays)


def load(path):
    result = {}
    with np.load(path) as arrays:
        for key in arrays.files:
            name, metric = key.split('__', 1)
            result.setdefault(name, {})[metric] = arrays[key]
    for metrics in result.values():
        if 'reference_initial' not in metrics:
            continue
        initial = metrics.pop('reference_initial')
        events = metrics.pop('reference_events')
        updates = metrics.pop('reference_updates')
        reference = np.broadcast_to(initial, (*metrics['promoted'].shape, initial.shape[-1])).copy()
        by_generation = {}
        for (g, s), p in zip(events, updates):
            by_generation.setdefault(g, []).append((s, p))
        for g in range(1, len(reference)):
            reference[g] = reference[g-1]
            for s, p in by_generation.get(g, []):
                reference[g, s] = p
        metrics['reference_prob'] = reference
        metrics['reference_before'] = np.concatenate((reference[:1], reference[:-1]), axis=0)
    return result
