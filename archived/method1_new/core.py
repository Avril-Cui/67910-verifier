"""Method 1 with a frozen trusted reference and provenance-blind pool selection.

Only the simulator knows data origin. The selector receives X, y, a trusted
initial reference and fixed thresholds. Every row has unit training weight.
"""
from dataclasses import dataclass
import numpy as np
from linear.method1 import (Selection, mean_divergence, constraint_score,
                            default_n_min, DEFAULT_VARIANCE_TOLERANCE)

MODES = ('replace', 'accumulate', 'replenish')
METHODS = ('method1_new', 'unfiltered', 'random')


def fit(X, y):
    """OLS plus fitted-pool residual spread, not an unbiased post-selection noise estimate."""
    w = np.linalg.lstsq(X, y, rcond=None)[0]
    residual = y - X @ w
    return w, float(residual @ residual / (len(y) - X.shape[1]))


def select_pool(X, y, ref, delta, variance_tolerance=np.inf, mean_cap=1.):
    """Exact greedy leave-one-out path, using rank-one updates for large pools.

    Optimize both constraints on the entire selected training pool. If the
    original thresholds fail, allow a capped mean relaxation among variance-valid
    visited subsets. Otherwise return the best visited subset, flagged infeasible.
    No source labels, source weights, truth, or fresh-real reference are accepted.
    """
    d, size = X.shape[1], len(y)
    if size <= d + 1:
        raise ValueError('pool must have more than d+1 rows')
    if delta < 0 or not np.isfinite(delta) or variance_tolerance < 0 or np.isnan(variance_tolerance):
        raise ValueError('invalid thresholds')
    if not np.isfinite(mean_cap) or mean_cap < 1:
        raise ValueError('mean_cap must be finite and >= 1')
    rows = np.arange(size)
    n_min = default_n_min(d, size)

    def state(rows):
        A, b = X[rows], y[rows]
        inverse = np.linalg.inv(A.T @ A)
        w = inverse @ (A.T @ b)
        residual = b - A @ w
        V = A @ inverse
        h = np.einsum('ij,ij->i', V, A)
        return w, inverse, residual, float(residual @ residual), V, h

    w, inverse, residual, rss, V, h = state(rows)
    D = full_D = float(mean_divergence(w, *ref))
    rho = rss / (size - d) / ref[1]
    score = float(constraint_score(D, rho, delta, variance_tolerance))
    best = (score, D, rows.copy())
    var_best = (D, rows.copy()) if constraint_score(D, rho, np.inf, variance_tolerance) <= 1 else (np.inf, None)
    while score > 1 and len(rows) > n_min:
        denom = 1 - h
        safe = denom > 1e-10
        scales = np.divide(residual, denom, out=np.zeros_like(residual), where=safe)
        loo_w = w - V * scales[:, None]
        Ds = mean_divergence(loo_w, *ref)
        rhos = np.maximum(rss - residual * scales, 0.) / (len(rows) - 1 - d) / ref[1]
        scores = np.where(safe, constraint_score(Ds, rhos, delta, variance_tolerance), np.inf)
        j = int(np.lexsort((Ds, scores))[0])
        if not np.isfinite(scores[j]):
            break
        v, scale, den = V[j].copy(), scales[j], denom[j]
        cross = X[rows] @ v
        w = w - v * scale
        inverse = inverse + np.outer(v, v) / den
        residual = np.delete(residual + cross * scale, j)
        rss = max(float(rss - scale**2 * den), 0.)
        V = np.delete(V + cross[:, None] * v[None, :] / den, j, axis=0)
        h = np.delete(h + cross**2 / den, j)
        rows = np.delete(rows, j)
        D, rho, score = float(Ds[j]), float(rhos[j]), float(scores[j])
        if (size - len(rows)) % 40 == 0:
            w, inverse, residual, rss, V, h = state(rows)
            D = float(mean_divergence(w, *ref))
            rho = rss / (len(rows) - d) / ref[1]
            score = float(constraint_score(D, rho, delta, variance_tolerance))
        if (score, D) < best[:2]:
            best = (score, D, rows.copy())
        if constraint_score(D, rho, np.inf, variance_tolerance) <= 1 and D < var_best[0]:
            var_best = (D, rows.copy())
    feasible, used = score <= 1, delta
    if not feasible and var_best[1] is not None and var_best[0] <= mean_cap * delta:
        D, rows = var_best
        used, feasible = max(delta, D), True
    elif not feasible:
        _, D, rows = best
    mask = np.zeros(size, dtype=bool)
    mask[rows] = True
    # Independently refit the actual chosen pool before reporting constraint success.
    chosen_w, chosen_s2 = fit(X[mask], y[mask])
    D = float(mean_divergence(chosen_w, *ref))
    feasible = bool(constraint_score(D, chosen_s2 / ref[1], used * (1 + 1e-9),
                                     variance_tolerance * (1 + 1e-9)) <= 1)
    return Selection(mask, D, full_D, feasible, used, used > delta)


@dataclass(frozen=True)
class Config:
    d: int = 10
    T: int = 50
    generations: int = 50
    trajectories: int = 100
    real_fraction: float = .2
    variance_tolerance: float = DEFAULT_VARIANCE_TOLERANCE
    mean_cap: float = 2.


def simulate(config, variant, mode, delta, seed=0, controls=True):
    """Paired autonomous learner worlds; identical exogenous draws, own generated labels.

    Replace: incoming synthetic batch only. Accumulate: all raw batches retained.
    Replenish: all raw batches retained; each arrival has a hidden real fraction.
    Random discard matches the filter's current full-pool selected count in each
    trajectory. It resamples from its own full raw archive, just like the filter.
    All learners see the same initial clean sample and observable input batches.
    """
    if variant not in ('A', 'B') or mode not in MODES:
        raise ValueError('unknown variant or regime')
    c = config
    if c.T <= c.d + 1 or c.generations < 1 or c.trajectories < 1 or not 0 <= c.real_fraction <= 1:
        raise ValueError('invalid configuration')
    names = METHODS if controls else ('method1_new',)
    shape = (c.generations, c.trajectories)
    metrics = ('error', 'sigma2', 'kept', 'pool_size', 'feasible', 'base_feasible',
               'relaxed', 'delta_used', 'D', 'rho_ref', 'real_kept', 'synthetic_kept',
               'real_available', 'synthetic_available', 'initial_kept',
               'fresh_real_kept', 'fresh_real_available')
    out = {name: {key: np.full(shape, np.nan) for key in metrics} for name in names}
    out['oracle_real'] = {'error': np.zeros(shape)}
    out['frozen_initial'] = {'error': np.zeros(shape)}
    out['reference_sigma2'] = np.zeros(c.trajectories)
    for s in range(c.trajectories):
        # Per-trajectory RNGs make test/validation trajectories disjoint and
        # adding trajectories cannot change any existing trajectory's draws.
        rng = np.random.default_rng([seed, s, 0])
        rng_real = np.random.default_rng([seed, s, 1])
        rng_origin = np.random.default_rng([seed, s, 2])
        rng_select = np.random.default_rng([seed, s, 3])
        X = rng.standard_normal((c.T, c.d))
        truth = rng.standard_normal(c.d)
        initial = X @ truth + rng.standard_normal(c.T)
        anchor, s0 = fit(X, initial)
        ref = (anchor, s0, X.T @ X / c.T)
        out['reference_sigma2'][s] = s0
        states = {name: (anchor.copy(), s0) for name in names}
        archives = {name: [initial.copy()] for name in names}
        designs, origins = [X], [np.ones(c.T, dtype=bool)]
        real_X, real_y = [X], [initial]
        nreal = int(round(c.real_fraction * c.T)) if mode == 'replenish' else 0
        cap = c.mean_cap if variant == 'B' else 1.
        tolerance = c.variance_tolerance if variant == 'B' else np.inf
        for g in range(c.generations):
            if g:
                # Fixed input design, but randomly shuffled hidden origins each round.
                real_mask = np.zeros(c.T, dtype=bool)
                real_mask[rng_origin.permutation(c.T)[:nreal]] = True
                synthetic_noise = rng.standard_normal(c.T)
                real_labels = X @ truth + rng_real.standard_normal(c.T)
                if nreal:
                    real_X.append(X[real_mask])
                    real_y.append(real_labels[real_mask])
                if mode == 'replace':
                    designs, origins = [X], [real_mask]
                else:
                    designs.append(X)
                    origins.append(real_mask)
                for name in names:
                    prev_w, prev_s2 = states[name]
                    labels = X @ prev_w + (1. if variant == 'A' else np.sqrt(max(prev_s2, 0.))) * synthetic_noise
                    labels[real_mask] = real_labels[real_mask]
                    if mode == 'replace':
                        archives[name] = [labels]
                    else:
                        archives[name].append(labels)
            pool_X = np.vstack(designs)
            # This vector is evaluation-only: it is never passed to select_pool.
            origin = np.concatenate(origins)
            matched_count = len(origin)
            for name in names:
                pool_y = np.concatenate(archives[name])
                selection = None
                if g and name == 'method1_new':
                    selection = select_pool(pool_X, pool_y, ref, delta, tolerance, cap)
                    mask = selection.mask
                    matched_count = int(mask.sum())
                elif g and name == 'random':
                    mask = np.zeros(len(pool_y), dtype=bool)
                    mask[rng_select.choice(len(pool_y), matched_count, replace=False)] = True
                else:
                    mask = np.ones(len(pool_y), dtype=bool)
                w, s2 = fit(pool_X[mask], pool_y[mask])
                states[name] = (w, s2)
                r = out[name]
                r['error'][g, s] = np.sum((w - truth)**2)
                r['sigma2'][g, s] = s2
                r['kept'][g, s], r['pool_size'][g, s] = mask.sum(), len(mask)
                r['real_kept'][g, s], r['synthetic_kept'][g, s] = origin[mask].sum(), (~origin[mask]).sum()
                r['real_available'][g, s], r['synthetic_available'][g, s] = origin.sum(), (~origin).sum()
                initial_kept = mask[:c.T].sum() if mode != 'replace' or g == 0 else 0
                initial_available = c.T if mode != 'replace' or g == 0 else 0
                r['initial_kept'][g, s] = initial_kept
                r['fresh_real_kept'][g, s] = origin[mask].sum() - initial_kept
                r['fresh_real_available'][g, s] = origin.sum() - initial_available
                D = float(mean_divergence(w, *ref))
                used = selection.delta_used if selection else delta
                r['D'][g, s], r['rho_ref'][g, s] = D, s2 / s0
                r['delta_used'][g, s] = used
                r['feasible'][g, s] = float(constraint_score(D, s2 / s0, used * (1+1e-9), tolerance * (1+1e-9)) <= 1)
                r['base_feasible'][g, s] = float(constraint_score(D, s2 / s0, delta, tolerance) <= 1)
                r['relaxed'][g, s] = float(selection.relaxed) if selection else 0.
            oracle, _ = fit(np.vstack(real_X), np.concatenate(real_y))
            out['oracle_real']['error'][g, s] = np.sum((oracle - truth)**2)
            out['frozen_initial']['error'][g, s] = np.sum((anchor - truth)**2)
    return out
