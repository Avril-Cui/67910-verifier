"""Method 1: KL-guided batch selection (docs/method_1.md).

Each synthetic candidate batch is trimmed by greedy backward elimination until the
conditional Gaussian fitted to the kept rows is within ``delta`` of a reference
fitted to real data. Training then follows the usual regime on the kept rows.
"""
from dataclasses import dataclass

from linear.linreg_recursion import MODES, REPLACE, ACCUMULATE, REPLENISH, DEFAULT_REPLENISH_WEIGHTS, check_weights
import numpy as np

REFERENCES = ('real_pool', 'initial')
STATISTICS = ('decoupled', 'jeffreys')
ON_INFEASIBLE = ('best', 'keep_min', 'raise')


def default_n_min(d, M):
    return max(d + 2, min(2 * d, M // 2))


def divergence(w, s2, w_ref, s0_sq, sigma_x, statistic='decoupled'):
    """D between N(x^T w_ref, s0^2) and N(x^T w, s^2), averaged over sigma_x.

    Returns (D, Delta / s0^2, r = s^2 / s0^2); w and s2 may carry a leading batch axis.
    """
    diff = w - w_ref
    delta = np.einsum('...i,ij,...j->...', diff, sigma_x, diff)
    r = s2 / s0_sq
    with np.errstate(divide='ignore'):
        variance = (r + 1 / r - 2) / 4
        if statistic == 'decoupled':
            D = delta / (2 * s0_sq) + variance
        else:
            D = variance + delta * (1 / s2 + 1 / s0_sq) / 4
    return D, delta / s0_sq, r


def null_divergence(d, M, n_draws, statistic='decoupled', seed=0):
    """D of a full batch drawn from the reference model (shared inputs, N0 = M)."""
    rng = np.random.default_rng(seed)
    delta = rng.chisquare(d, n_draws) / M
    r = rng.chisquare(M - d, n_draws) / (M - d)
    variance = (r + 1 / r - 2) / 4
    if statistic == 'decoupled':
        return delta / 2 + variance
    return variance + delta * (1 / r + 1) / 4


def delta_for_quantile(q, d, M, statistic='decoupled', n_draws=10**6, seed=10000):
    if not 0 < q < 1:
        raise ValueError('q must be in (0, 1)')
    return float(np.quantile(null_divergence(d, M, n_draws, statistic, seed), q))


def _fit(X, y):
    gram_inv = np.linalg.inv(X.T @ X)
    w = gram_inv @ (X.T @ y)
    resid = y - X @ w
    return w, resid @ resid, gram_inv, resid


def _drop_one_divergences(X, y, ref, statistic):
    """D after deleting each row, from exact leave-one-out OLS updates."""
    w, rss, gram_inv, resid = _fit(X, y)
    lever = np.einsum('id,de,ie->i', X, gram_inv, X)
    keep = 1 - lever
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = resid / keep
        w_loo = w - (X @ gram_inv) * scale[:, None]
        s2_loo = (rss - resid * scale) / (len(y) - 1 - X.shape[1])
        D = divergence(w_loo, s2_loo, *ref, statistic)[0]
    return np.where(keep > 1e-10, D, np.inf)


def _batch_divergence(X, y, ref, statistic):
    w, rss, _, _ = _fit(X, y)
    return divergence(w, rss / (len(y) - X.shape[1]), *ref, statistic)


@dataclass
class Selection:
    mask: np.ndarray
    D: float
    D_full: float
    feasible: bool


def select_batch(X, y, ref, delta, n_min, statistic='decoupled', on_infeasible='best'):
    """Largest greedy subset with D <= delta; ``ref`` is (w_ref, s0^2, sigma_x)."""
    mask = np.ones(len(y), dtype=bool)
    D = D_full = float(_batch_divergence(X, y, ref, statistic)[0])
    best_D, best_mask = D, mask.copy()
    while D > delta and mask.sum() > n_min:
        rows = np.flatnonzero(mask)
        scores = _drop_one_divergences(X[rows], y[rows], ref, statistic)
        j = int(np.argmin(scores))
        mask[rows[j]] = False
        D = float(scores[j])
        if D < best_D:
            best_D, best_mask = D, mask.copy()
    feasible = D <= delta
    if not feasible:
        if on_infeasible == 'raise':
            raise ValueError(f'D={D:.4g} > delta={delta:.4g} at n_min={n_min}')
        if on_infeasible == 'best':
            D, mask = best_D, best_mask
    return Selection(mask, D, D_full, feasible)


@dataclass
class Method1Result:
    """Arrays have shape (n_gens, n_seeds); selection diagnostics are NaN at generation 1."""
    mode: str
    reestimate_sigma: bool
    err: np.ndarray
    sigma2: np.ndarray
    real_err: np.ndarray
    kept: np.ndarray
    feasible: np.ndarray
    D_full: np.ndarray
    D_selected: np.ndarray
    delta_ratio: np.ndarray
    var_ratio: np.ndarray


def _qr_root(blocks):
    return np.linalg.qr(np.concatenate(blocks, axis=1), mode='r')


def _solve_root(root, d):
    return np.linalg.solve(root[:, :d, :d], root[:, :d, d, None])[..., 0]


def simulate_method1(d, T, sigma, n_gens, n_seeds, mode, reestimate_sigma, *,
                     delta=np.inf, seed=0, weights=DEFAULT_REPLENISH_WEIGHTS, n_min=None,
                     reference='real_pool', statistic='decoupled', on_infeasible='best',
                     matched_counts=None):
    """Recursive regression with Method 1 selection; shares random streams with simulate().

    Real and synthetic rows share one fixed design X (N0 = M = T). With
    ``matched_counts`` (n_gens, n_seeds), each batch instead keeps that many rows
    chosen uniformly at random (stream [seed, 7]); delta is then ignored.
    """
    if mode not in MODES or reference not in REFERENCES or statistic not in STATISTICS:
        raise ValueError(f'need mode in {MODES}, reference in {REFERENCES}, statistic in {STATISTICS}')
    if on_infeasible not in ON_INFEASIBLE:
        raise ValueError(f'on_infeasible must be one of {ON_INFEASIBLE}')
    n_min = default_n_min(d, T) if n_min is None else n_min
    if not d + 2 <= n_min <= T:
        raise ValueError('need d + 2 <= n_min <= T')
    alpha, beta, gamma = check_weights(weights)

    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    rng_random = np.random.default_rng([seed, 7])
    S = n_seeds
    X = rng.standard_normal((S, T, d))
    w_star = rng.standard_normal((S, d))
    gram = np.einsum('std,ste->sde', X, X)
    sigma_x = gram / T

    shape = (n_gens, S)
    err, sigma2, real_err = (np.empty(shape) for _ in range(3))
    kept = np.full(shape, np.nan)
    D_full, D_selected, delta_ratio, var_ratio = (np.full(shape, np.nan) for _ in range(4))
    feasible = np.ones(shape, dtype=bool)

    y = np.einsum('std,sd->st', X, w_star) + sigma * rng.standard_normal((S, T))
    rows = np.concatenate([X, y[..., None]], axis=2)
    root = ref_root = _qr_root([rows])
    n_real = T
    K = gram.copy()
    total = np.full(S, float(T))
    w = _solve_root(root, d)
    scale = np.full(S, sigma)

    for n in range(n_gens):
        if n > 0:
            noise = scale[:, None] * rng.standard_normal((S, T))
            y = np.einsum('std,sd->st', X, w) + noise
            real = None
            if mode == REPLENISH:
                y_real = np.einsum('std,sd->st', X, w_star) + sigma * rng_real.standard_normal((S, T))
                real = np.concatenate([X, y_real[..., None]], axis=2)
                if reference == 'real_pool':
                    ref_root = _qr_root([ref_root, real])
                    n_real += T
            w_ref = _solve_root(ref_root, d)
            s0_sq = ref_root[:, d, d] ** 2 / (n_real - d)
            keys = rng_random.random((S, T)) if matched_counts is not None else None

            mask = np.ones((S, T), dtype=bool)
            for s in range(S):
                ref = (w_ref[s], s0_sq[s], sigma_x[s])
                if matched_counts is not None:
                    mask[s] = False
                    mask[s, np.argsort(keys[s])[:int(matched_counts[n, s])]] = True
                    D_full[n, s] = _batch_divergence(X[s], y[s], ref, statistic)[0]
                else:
                    choice = select_batch(X[s], y[s], ref, delta, n_min, statistic, on_infeasible)
                    mask[s], feasible[n, s], D_full[n, s] = choice.mask, choice.feasible, choice.D_full
                D_selected[n, s], delta_ratio[n, s], var_ratio[n, s] = _batch_divergence(
                    X[s, mask[s]], y[s, mask[s]], ref, statistic)
            k = mask.sum(axis=1)
            kept[n] = k

            selected = np.concatenate([X, y[..., None]], axis=2) * mask[..., None]
            gram_sel = np.einsum('st,std,ste->sde', mask, X, X)
            if mode == REPLACE:
                a, b, g = np.ones(S), 0., 0.
            elif mode == ACCUMULATE:
                a, b, g = np.ones(S), 1., 0.
            else:
                a, b, g = alpha / k, beta / total, gamma / T
            b = np.broadcast_to(b, (S,))
            blocks = [np.sqrt(a)[:, None, None] * selected]
            if np.any(b > 0):
                blocks.insert(0, np.sqrt(b)[:, None, None] * root)
            if real is not None:
                blocks.append(np.sqrt(g) * real)
            root = _qr_root(blocks)
            K = (b ** 2)[:, None, None] * K + (a ** 2)[:, None, None] * gram_sel
            total = b * total + a * k
            if real is not None:
                K = K + g ** 2 * gram
                total = total + g * T
            w = _solve_root(root, d)

        G = np.einsum('sji,sjk->sik', root[:, :d, :d], root[:, :d, :d])
        dof = total - np.trace(np.linalg.solve(G, K), axis1=1, axis2=2)
        sigma2[n] = root[:, d, d] ** 2 / dof
        err[n] = np.sum((w - w_star) ** 2, axis=1)
        real_err[n] = np.sum((_solve_root(ref_root, d) - w_star) ** 2, axis=1)
        if reestimate_sigma:
            scale = np.sqrt(sigma2[n])

    return Method1Result(mode, reestimate_sigma, err, sigma2, real_err, kept, feasible,
                         D_full, D_selected, delta_ratio, var_ratio)
