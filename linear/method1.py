"""Variable-size KL-selected recursion, using the existing fixed-design protocol.

Separate from fixed-k verifiers: each trajectory may retain a different number
of rows. Weighted QR summaries keep O(d^2) historical state per trajectory.

Reference distribution (the plan's P_0 hat):
* ``reference="initial"`` (default): a Gaussian fitted to the initial real
  sample (X_real, Y_1), i.e. the generation-1 training data. No real labels
  beyond the baselines' are used, and the mixture KL is exactly 0 at
  generation 1, so the constraint measures drift away from the original data.
* ``reference="independent"``: a separate labeled real set of size
  ``reference_size`` on fresh inputs (stream [seed, 5]). This adds real labels
  the baselines never see; kept to reproduce earlier results.
"""
from dataclasses import dataclass

# Import the shared simulator first to honor its BLAS thread configuration.
from linear.linreg_recursion import MODES, DEFAULT_REPLENISH_WEIGHTS, check_weights
from linear.kl_selection import Moments, select_batch, gaussian_kl
import numpy as np


REFERENCES = ('initial', 'independent')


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
                     record_masks=False, reference='initial', null_labels=False):
    """Select synthetic rows so the next training mixture stays close to a real reference.

    The reference is the initial real sample by default (see the module
    docstring); ``reference="independent"`` uses a separate labeled real set.

    ``delta`` is a scalar or an array of length ``n_gens`` (one threshold per
    generation; entry 0 is unused because generation 1 is the unfiltered real fit).

    ``null_labels=True`` replaces every synthetic batch with fresh real labels
    (true w_star, true sigma) on the candidate inputs. With delta=inf this gives
    the regime's noise floor: the mixture KL when synthetic data is as good as
    real. See ``calibrate_deltas``.

    Generation 1 is the unfiltered real OLS fit. Later generations use the same
    candidate budget and independent noise streams as simulate(). No extra
    candidates are generated after a failed constraint. Default failure policy
    raises; explicit keep_min returns the minimum-size greedy set and flags the
    round infeasible. This policy does not claim to satisfy the constraint.
    """
    N0 = T if initial_size is None else initial_size
    M = T if candidate_size is None else candidate_size
    n_min = d + 2 if n_min is None else n_min
    if reference not in REFERENCES:
        raise ValueError(f'reference must be one of {REFERENCES}, got {reference!r}')
    checks = [('d', d, 1), ('N0', N0, d+2), ('M', M, d+2), ('n_gens', n_gens, 1),
              ('n_seeds', n_seeds, 1), ('n_min', n_min, d+2)]
    if reference == 'independent':
        checks.append(('reference_size', reference_size, d+2))
    for name, value, lower in checks:
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    if n_min > M or mode not in MODES:
        raise ValueError('need n_min <= M and a supported recursion mode')
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('sigma must be finite and positive')
    deltas = np.broadcast_to(np.asarray(delta, dtype=float), (n_gens,)).copy() \
        if np.ndim(delta) == 0 else np.asarray(delta, dtype=float)
    if deltas.shape != (n_gens,):
        raise ValueError(f'delta must be a scalar or have length n_gens={n_gens}')
    if np.isnan(deltas).any() or (deltas < 0).any() or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('need delta >= 0 (or inf), finite ridge > 0')
    if on_infeasible not in ('raise', 'keep_min'):
        raise ValueError("on_infeasible must be 'raise' or 'keep_min'")
    weights = check_weights(weights)
    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    X_real = rng.standard_normal((n_seeds, N0, d))
    truth = rng.standard_normal((n_seeds, d))
    X_candidates = (X_real if M == N0 else
                    np.random.default_rng([seed, 3]).standard_normal((n_seeds, M, d)))
    if reference == 'independent':
        rng_ref = np.random.default_rng([seed, 5])
        X_ref = rng_ref.standard_normal((n_seeds, reference_size, d))
        y_ref = (np.einsum('srd,sd->sr', X_ref, truth)
                 + sigma * rng_ref.standard_normal((n_seeds, reference_size)))
        ref_moments = [Moments.from_rows(np.column_stack((X_ref[s], y_ref[s])))
                       for s in range(n_seeds)]
    else:
        ref_moments = [None] * n_seeds  # filled from (X_real, Y_1) at generation 1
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
        if null_labels and generation > 0:
            # Fresh real labels in place of synthetic ones (calibration only).
            noise = rng.standard_normal((n_seeds, X.shape[1])) * sigma
            labels = np.einsum('smd,sd->sm', X, truth) + noise
        else:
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
                if reference == 'initial':
                    ref_moments[s] = mixture  # the initial real sample (X_real, Y_1)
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
                    choice = select_batch(candidates, ref_moments[s], delta=deltas[generation], n_min=n_min,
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
            kl[generation, s] = gaussian_kl(*ref_moments[s].gaussian(ridge), *mixture.gaussian(ridge))
            if generation == 0:
                full_kl[generation, s] = kl[generation, s]
        if reestimate_sigma:
            scale = np.sqrt(sigma2[generation])
    return Method1Result(mode, reestimate_sigma, err, sigma2, accepted, kl, full_kl, feasible, masks)


def null_reference_kl(d, T, n_seeds, *, seed=0, ridge=1e-6, initial_size=None,
                      candidate_size=None):
    """Method 1 statistic when synthetic labels are exactly as good as real ones.

    For each draw: fit a Gaussian to an initial real sample (X_real, Y_1), relabel
    the candidate inputs with independent real labels Y' = X w_star + sigma E',
    and return KL(initial || relabelled). This is the noise floor of the
    ``reference="initial"`` constraint for a full replacement batch; quantiles of
    it are a natural scale for delta.

    The value does not depend on w_star or sigma: the map (x, y) -> (x, (y - x^T w_star)/sigma)
    is the same invertible linear map for both Gaussians, and KL is invariant to it
    (up to the tiny numerical ridge). So only d, N0 and M matter. Uses its own random stream ([seed, 6]).
    """
    N0 = T if initial_size is None else initial_size
    M = T if candidate_size is None else candidate_size
    if min(N0, M) < d + 2 or n_seeds < 1:
        raise ValueError('need N0, M >= d + 2 and n_seeds >= 1')
    rng = np.random.default_rng([seed, 6])
    X0 = rng.standard_normal((n_seeds, N0, d))
    Xc = X0 if M == N0 else rng.standard_normal((n_seeds, M, d))
    y0 = rng.standard_normal((n_seeds, N0))  # w_star = 0, sigma = 1 without loss of generality
    yc = rng.standard_normal((n_seeds, M))
    return np.array([
        gaussian_kl(*Moments.from_rows(np.column_stack((X0[s], y0[s]))).gaussian(ridge),
                    *Moments.from_rows(np.column_stack((Xc[s], yc[s]))).gaussian(ridge))
        for s in range(n_seeds)])


def calibrate_deltas(quantile, d, T, n_gens, n_seeds, mode, *, seed=0, ridge=1e-6,
                     initial_size=None, candidate_size=None,
                     weights=DEFAULT_REPLENISH_WEIGHTS):
    """Per-generation thresholds from the regime's real-data noise floor.

    Runs the regime with every synthetic batch replaced by fresh real labels
    (``null_labels=True``, no selection) and returns, for each generation, the
    ``quantile`` of the mixture KL across ``n_seeds`` draws. Rejecting batches
    above it means "reject synthetic data that looks less real than a fresh real
    batch would, ``quantile`` of the time". Entry 0 (the real fit) is inf.

    The null runs use the true sigma throughout, so the thresholds are the same
    for Variants A and B. Use a seed disjoint from evaluation runs.
    """
    if not 0 < quantile < 1:
        raise ValueError('quantile must be in (0, 1)')
    null = simulate_method1(d, T, 1., n_gens, n_seeds, mode, False, delta=np.inf,
                            ridge=ridge, seed=seed, initial_size=initial_size,
                            candidate_size=candidate_size, weights=weights,
                            reference='initial', null_labels=True)
    deltas = np.quantile(null.mixture_kl, quantile, axis=1)
    deltas[0] = np.inf
    return deltas
