"""Variable-size KL-selected recursion, using the existing fixed-design protocol.

Separate from fixed-k verifiers: each trajectory may retain a different number
of rows. Weighted QR summaries keep O(d^2) historical state per trajectory.
"""
from dataclasses import dataclass

# Import the shared simulator first to honor its BLAS thread configuration.
from linear.linreg_recursion import MODES, DEFAULT_REPLENISH_WEIGHTS, check_weights
from linear.kl_selection import Moments, select_batch, gaussian_kl
import numpy as np


@dataclass
class Method1Result:
    mode: str
    reestimate_sigma: bool
    err: np.ndarray
    sigma2: np.ndarray
    accepted_counts: np.ndarray
    mixture_kl: np.ndarray
    full_pool_kl: np.ndarray
    feasible: np.ndarray
    selected_masks: np.ndarray | None


def simulate_method1(d, T, sigma, n_gens, n_seeds, mode, reestimate_sigma,
                     *, delta=1., n_min=None, reference_size=100, ridge=1e-6,
                     seed=0, initial_size=None, candidate_size=None,
                     weights=DEFAULT_REPLENISH_WEIGHTS, on_infeasible='raise',
                     record_masks=False):
    """Select against a fixed, independent real labeled reference set.

    Generation 1 is the unfiltered real OLS fit. Later generations use the same
    candidate budget and independent noise streams as simulate(). No extra
    candidates are generated after a failed constraint. Default failure policy
    raises; explicit keep_min returns the minimum-size greedy set and flags the
    round infeasible. This policy does not claim to satisfy the constraint.
    """
    N0 = T if initial_size is None else initial_size
    M = T if candidate_size is None else candidate_size
    n_min = d + 2 if n_min is None else n_min
    for name, value, lower in (('d', d, 1), ('N0', N0, d+2), ('M', M, d+2),
                               ('reference_size', reference_size, d+2),
                               ('n_gens', n_gens, 1), ('n_seeds', n_seeds, 1),
                               ('n_min', n_min, d+2)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    if n_min > M or mode not in MODES:
        raise ValueError('need n_min <= M and a supported recursion mode')
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    if np.isnan(delta) or delta < 0 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('need delta >= 0 (or inf), finite ridge > 0')
    if on_infeasible not in ('raise', 'keep_min'):
        raise ValueError("on_infeasible must be 'raise' or 'keep_min'")
    weights = check_weights(weights)
    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    rng_ref = np.random.default_rng([seed, 5])
    X_real = rng.standard_normal((n_seeds, N0, d))
    truth = rng.standard_normal((n_seeds, d))
    X_candidates = (X_real if M == N0 else
                    np.random.default_rng([seed, 3]).standard_normal((n_seeds, M, d)))
    X_ref = rng_ref.standard_normal((n_seeds, reference_size, d))
    y_ref = np.einsum('srd,sd->sr', X_ref, truth) + sigma * rng_ref.standard_normal((n_seeds, reference_size))
    reference = [Moments.from_rows(np.column_stack((X_ref[s], y_ref[s]))) for s in range(n_seeds)]
    shape = (n_gens, n_seeds)
    err, sigma2, kl, full_kl = [np.empty(shape) for _ in range(4)]
    accepted = np.zeros(shape, dtype=int)
    feasible = np.ones(shape, dtype=bool)
    masks = np.zeros((n_gens, n_seeds, M), dtype=bool) if record_masks else None
    w = truth.copy()
    scale = np.full(n_seeds, sigma)
    history = [None] * n_seeds
    roots = [None] * n_seeds
    K = np.zeros((n_seeds, d, d))
    for generation in range(n_gens):
        X = X_real if generation == 0 else X_candidates
        noise = rng.standard_normal((n_seeds, X.shape[1])) * scale[:, None]
        labels = np.einsum('smd,sd->sm', X, w) + noise
        fresh = None
        if generation > 0 and mode == 'replenish' and weights[2] > 0:
            fresh = np.einsum('smd,sd->sm', X_real, truth) + sigma * rng_real.standard_normal((n_seeds, N0))
        for s in range(n_seeds):
            candidates = np.column_stack((X[s], labels[s]))
            real_rows = None if fresh is None else np.column_stack((X_real[s], fresh[s]))
            if generation == 0:
                selected = candidates
                mixture = Moments.from_rows(selected)
                a, b, g = 1., 0., 0.
            else:
                if mode == 'replace':
                    background, mass = None, None
                    b, g = 0., 0.
                elif mode == 'accumulate':
                    background, mass = history[s], None
                    b, g = 1., 0.
                else:
                    mass, retained, real_mass = weights
                    b, g = retained / history[s].mass, real_mass / N0
                    background = history[s].scaled(b)
                    if real_rows is not None:
                        background = background.merge(Moments.from_rows(real_rows).scaled(g))
                try:
                    choice = select_batch(candidates, reference[s], delta=delta, n_min=n_min,
                                          background=background, synthetic_mass=mass, ridge=ridge,
                                          on_infeasible=on_infeasible)
                except ValueError as exc:
                    raise ValueError(f'generation {generation+1}, simulation {s}, {mode}: {exc}') from exc
                selected = candidates[choice.mask]
                mixture = choice.mixture
                a = 1. if mode != 'replenish' else weights[0] / len(selected)
                accepted[generation, s] = len(selected) if a > 0 else 0
                feasible[generation, s] = choice.feasible
                full_kl[generation, s] = choice.initial_kl
                if masks is not None and a > 0:
                    masks[generation, s] = choice.mask
            # QR of [X,y] summarizes the weighted data, including its residual.
            # Updating this square root avoids subtracting large RSS terms when
            # Variant B's synthetic noise nearly vanishes.
            pieces = []
            K[s] *= b*b
            if b > 0:
                pieces.append(np.sqrt(b) * roots[s])
            if a > 0:
                pieces.append(np.sqrt(a) * selected)
                K[s] += a*a * selected[:, :d].T @ selected[:, :d]
            if g > 0:
                pieces.append(np.sqrt(g) * real_rows)
                K[s] += g*g * X_real[s].T @ X_real[s]
            root = np.linalg.qr(np.vstack(pieces), mode='r')
            roots[s], history[s] = root, mixture
            w[s] = np.linalg.solve(root[:d, :d], root[:d, d])
            gram = root[:, :d].T @ root[:, :d]
            dof = mixture.mass - np.trace(np.linalg.solve(gram, K[s]))
            if dof <= 0:
                raise ValueError('nonpositive residual degrees of freedom')
            sigma2[generation, s] = root[d, d]**2 / dof
            err[generation, s] = np.sum((w[s] - truth[s])**2)
            kl[generation, s] = gaussian_kl(*reference[s].gaussian(ridge), *mixture.gaussian(ridge))
            if generation == 0:
                full_kl[generation, s] = kl[generation, s]
        if reestimate_sigma:
            scale = np.sqrt(sigma2[generation])
    return Method1Result(mode, reestimate_sigma, err, sigma2, accepted, kl, full_kl, feasible, masks)
