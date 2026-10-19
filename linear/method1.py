"""Method 1: KL-guided batch selection (docs/method_1.md).

By default, Variant A checks only the selected batch's mean drift. Variant B also
requires the next training mixture's noise variance to be within a separate log
ratio tolerance of the real-data reference. Greedy elimination minimizes the
maximum normalized violation and stops only when both constraints pass.
Optional capped mean relaxation can rescue a failed search by revisiting a subset
that satisfies the unchanged variance band (docs/method_1.md, Section 12).

``variance_check='batch'`` scores the variance of the kept batch (D, Section 2.3);
``'mixture'`` scores the residual variance of the next training mixture instead, the
noise level that feeds back in Variant B (D', Section 10.3).
"""
from dataclasses import dataclass

from linear.linreg_recursion import MODES, REPLACE, ACCUMULATE, REPLENISH, DEFAULT_REPLENISH_WEIGHTS, check_weights
import numpy as np

REFERENCES = ('real_pool', 'initial')
STATISTICS = ('mean', 'decoupled', 'jeffreys')
ON_INFEASIBLE = ('best', 'keep_min', 'raise')
VARIANCE_CHECKS = ('separate', 'batch', 'mixture')
DEFAULT_VARIANCE_TOLERANCE = float(np.log(1.25))


def default_n_min(d, M):
    return max(d + 2, min(2 * d, M // 2))


def divergence(w, s2, w_ref, s0_sq, sigma_x, statistic='decoupled', var_ratio=None):
    """Mean-only or combined conditional discrepancy, averaged over sigma_x.

    Returns (D, Delta / s0^2, r = s^2 / s0^2); w and s2 may carry a leading batch axis.
    ``var_ratio`` replaces r in the variance term (D' uses the mixture's ratio rho).
    """
    diff = w - w_ref
    delta = np.einsum('...i,ij,...j->...', diff, sigma_x, diff)
    r = s2 / s0_sq
    v = r if var_ratio is None else var_ratio
    with np.errstate(divide='ignore'):
        variance = (v + 1 / v - 2) / 4
        if statistic == 'mean':
            D = delta / (2 * s0_sq)
        elif statistic == 'decoupled':
            D = delta / (2 * s0_sq) + variance
        else:
            D = variance + delta * (1 / s2 + 1 / s0_sq) / 4
    return D, delta / s0_sq, r


def r_min(delta):
    """Smallest variance ratio allowed by the variance term alone: (r + 1/r - 2)/4 = delta."""
    return 1 + 2 * delta - np.sqrt((1 + 2 * delta) ** 2 - 1)


def null_divergence(d, M, n_draws, statistic='decoupled', seed=0):
    """D of a full batch drawn from the reference model (shared inputs, N0 = M)."""
    rng = np.random.default_rng(seed)
    delta = rng.chisquare(d, n_draws) / M
    if statistic == 'mean':
        return delta / 2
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


@dataclass
class Rest:
    """The rest of the next training mixture: history and, in replenishment, the fresh real batch.

    ``gram`` is the weighted [X, y]^T [X, y]; ``share`` is the batch's total weight
    (replenishment, alpha) or None for unit row weights (accumulation).
    """
    gram: np.ndarray
    K: np.ndarray
    mass: float
    share: float | None


def mixture_var_ratios(X, y, rest, s0_sq):
    """rho = sigma_hat^2 / s0^2 of the next mixture with all rows of (X, y), then without each row.

    Every single-row deletion is a rank-one downdate of one shared matrix (Sherman-Morrison).
    """
    d, m = X.shape[1], len(y)
    Z = np.column_stack([X, y])
    gram_S = Z.T @ Z
    weight = (lambda k: 1.) if rest.share is None else (lambda k: rest.share / k)

    a = weight(m)
    total = rest.gram + a * gram_S
    G, K = total[:d, :d], rest.K + a ** 2 * gram_S[:d, :d]
    rss = total[d, d] - total[:d, d] @ np.linalg.solve(G, total[:d, d])
    full = rss / (rest.mass + a * m - np.trace(np.linalg.solve(G, K))) / s0_sq

    a = weight(m - 1)
    total = rest.gram + a * gram_S
    G, K = total[:d, :d], rest.K + a ** 2 * gram_S[:d, :d]
    total_inv, G_inv = np.linalg.inv(total), np.linalg.inv(G)
    u, v = Z @ total_inv, X @ G_inv
    rss = 1 / (total_inv[d, d] + a * u[:, d] ** 2 / (1 - a * np.einsum('ij,ij->i', u, Z)))
    h = np.einsum('ij,ij->i', v, X)
    c = a / (1 - a * h)
    trace = (np.trace(G_inv @ K) - a ** 2 * h + c * np.einsum('ij,jk,ik->i', v, K, v) - c * a ** 2 * h ** 2)
    drops = rss / (rest.mass + a * (m - 1) - trace) / s0_sq
    return full, drops


def _drop_one_divergences(X, y, ref, statistic, rest=None, return_ratio=False):
    """D (or D' with ``rest``) after deleting each row, from exact leave-one-out updates."""
    w, rss, gram_inv, resid = _fit(X, y)
    lever = np.einsum('id,de,ie->i', X, gram_inv, X)
    keep = 1 - lever
    rho = None if rest is None else mixture_var_ratios(X, y, rest, ref[1])[1]
    with np.errstate(divide='ignore', invalid='ignore'):
        scale = resid / keep
        w_loo = w - (X @ gram_inv) * scale[:, None]
        s2_loo = (rss - resid * scale) / (len(y) - 1 - X.shape[1])
        D = divergence(w_loo, s2_loo, *ref, statistic, var_ratio=rho)[0]
    D = np.where(keep > 1e-10, D, np.inf)
    if return_ratio:
        return D, s2_loo / ref[1] if rho is None else rho
    return D


def _batch_divergence(X, y, ref, statistic, rest=None):
    w, rss, _, _ = _fit(X, y)
    rho = None if rest is None else mixture_var_ratios(X, y, rest, ref[1])[0]
    return divergence(w, rss / (len(y) - X.shape[1]), *ref, statistic, var_ratio=rho)


@dataclass
class Selection:
    mask: np.ndarray
    D: float
    D_full: float
    feasible: bool
    delta_used: float
    relaxed: bool


def constraint_score(D, rho, delta, variance_tolerance):
    """Maximum normalized violation; <= 1 means both constraints pass.

    Infinite thresholds disable their constraint; zero thresholds require equality.
    Invalid fits always fail, including when a threshold is infinite.
    """
    def normalize(value, threshold):
        value, threshold = np.asarray(value), np.asarray(threshold)
        with np.errstate(divide='ignore', invalid='ignore'):
            normalized = np.where(threshold == 0, np.where(value <= 0, 0., np.inf), value / threshold)
        return np.where(np.isinf(threshold), 0., normalized)

    with np.errstate(divide='ignore', invalid='ignore'):
        log_ratio = np.abs(np.log(rho))
    score = np.maximum(normalize(D, delta), normalize(log_ratio, variance_tolerance))
    valid = np.isfinite(D) & (np.isinf(variance_tolerance) | (np.isfinite(rho) & (np.asarray(rho) > 0)))
    return np.where(valid & np.isfinite(score), score, np.inf)


def select_batch(X, y, ref, delta, n_min, statistic='decoupled', on_infeasible='best', rest=None,
                 variance_tolerance=np.inf, mean_relaxation_cap=1.):
    """First feasible subset on the greedy path; ref is (w_ref, s0^2, sigma_x).

    With ``rest`` (a Rest), the variance term uses the next mixture's rho, i.e. D'.
    With statistic='mean' and finite variance_tolerance, require D <= delta and
    abs(log(rho)) <= variance_tolerance separately. For replacement, rho is the
    selected batch's residual variance ratio. Fallbacks are flagged infeasible.
    After a failed original search, cap > 1 permits the lowest-mean-score visited
    variance-valid subset, provided D <= cap * delta. The variance band is fixed.
    """
    if np.isnan(delta) or delta < 0 or np.isnan(variance_tolerance) or variance_tolerance < 0:
        raise ValueError('thresholds must be nonnegative (infinity disables a constraint)')
    if not np.isfinite(mean_relaxation_cap) or mean_relaxation_cap < 1:
        raise ValueError('mean_relaxation_cap must be finite and >= 1')
    if mean_relaxation_cap > 1 and statistic != 'mean':
        raise ValueError('mean relaxation requires statistic="mean"')
    mask = np.ones(len(y), dtype=bool)
    D, _, rho = _batch_divergence(X, y, ref, statistic, rest)
    D = D_full = float(D)
    if rest is not None:
        rho = mixture_var_ratios(X, y, rest, ref[1])[0]
    score = float(constraint_score(D, rho, delta, variance_tolerance))
    best_score, best_D, best_mask = score, D, mask.copy()
    var_best_D, var_best_mask = np.inf, None
    if constraint_score(D, rho, np.inf, variance_tolerance) <= 1:
        var_best_D, var_best_mask = D, mask.copy()
    while score > 1 and mask.sum() > n_min:
        rows = np.flatnonzero(mask)
        divergences, ratios = _drop_one_divergences(X[rows], y[rows], ref, statistic, rest, return_ratio=True)
        scores = constraint_score(divergences, ratios, delta, variance_tolerance)
        j = int(np.lexsort((divergences, scores))[0])
        mask[rows[j]] = False
        D, score = float(divergences[j]), float(scores[j])
        if (constraint_score(D, ratios[j], np.inf, variance_tolerance) <= 1
                and D < var_best_D):
            var_best_D, var_best_mask = D, mask.copy()
        if score < best_score or (score == best_score and D < best_D):
            best_score, best_D, best_mask = score, D, mask.copy()
    feasible = score <= 1
    delta_used, relaxed = delta, False
    if (not feasible and mean_relaxation_cap > 1 and var_best_mask is not None
            and var_best_D <= mean_relaxation_cap * delta):
        D, mask = var_best_D, var_best_mask
        delta_used = max(delta, D)
        feasible, relaxed = True, delta_used > delta
    if not feasible:
        if on_infeasible == 'raise':
            raise ValueError(f'No feasible subset on greedy path: D={D:.4g}, '
                             f'delta={delta:.4g}, normalized violation={score:.4g}, n_min={n_min}')
        if on_infeasible == 'best':
            D, mask = best_D, best_mask
    return Selection(mask, D, D_full, feasible, delta_used, relaxed)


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
    full_var_ratio: np.ndarray
    mix_var_ratio: np.ndarray
    s0_sq: np.ndarray
    mean_feasible: np.ndarray
    variance_feasible: np.ndarray
    constraint_violation: np.ndarray
    base_feasible: np.ndarray
    relaxed: np.ndarray
    mean_threshold_used: np.ndarray
    base_constraint_violation: np.ndarray


def _qr_root(blocks):
    return np.linalg.qr(np.concatenate(blocks, axis=1), mode='r')


def _mixture_rests(mode, root, K, total, real, gram, alpha, beta, gamma):
    """Rest of each trajectory's next mixture: weighted history plus the fresh real batch."""
    b = np.ones(len(total)) if mode == ACCUMULATE else beta / total
    rest_gram = b[:, None, None] * np.einsum('sji,sjk->sik', root, root)
    rest_K = (b ** 2)[:, None, None] * K
    mass = b * total
    if real is not None:
        g = gamma / real.shape[1]
        rest_gram = rest_gram + g * np.einsum('sti,stj->sij', real, real)
        rest_K = rest_K + g ** 2 * gram
        mass = mass + gamma
    share = None if mode == ACCUMULATE else alpha
    return [Rest(rest_gram[s], rest_K[s], mass[s], share) for s in range(len(total))]


def _solve_root(root, d):
    return np.linalg.solve(root[:, :d, :d], root[:, :d, d, None])[..., 0]


def simulate_method1(d, T, sigma, n_gens, n_seeds, mode, reestimate_sigma, *,
                     delta=np.inf, seed=0, weights=DEFAULT_REPLENISH_WEIGHTS, n_min=None,
                     reference='real_pool', statistic='decoupled', on_infeasible='best',
                     variance_check='separate', variance_tolerance=DEFAULT_VARIANCE_TOLERANCE,
                     mean_relaxation_cap=1., matched_counts=None):
    """Recursive regression with Method 1 selection; shares random streams with simulate().

    Real and synthetic rows share one fixed design X (N0 = M = T). With
    ``matched_counts`` (n_gens, n_seeds), each batch instead keeps that many rows
    chosen uniformly at random (stream [seed, 7]); constraints are measured but
    do not affect selection. The default uses only the mean score for A, and adds
    |log(next mixture variance / reference variance)| <= variance_tolerance for B.
    Use delta=variance_tolerance=inf for an unfiltered B control. Legacy combined
    scores are available with variance_check='batch' or 'mixture'.
    mean_relaxation_cap > 1 enables post-search mean relaxation for Variant B only;
    it never widens the variance band. base_feasible records the original checks,
    feasible records the checks against mean_threshold_used, and relaxed marks
    accepted mean relaxations. Remaining failures follow on_infeasible.
    """
    if mode not in MODES or reference not in REFERENCES or statistic not in STATISTICS:
        raise ValueError(f'need mode in {MODES}, reference in {REFERENCES}, statistic in {STATISTICS}')
    if on_infeasible not in ON_INFEASIBLE or variance_check not in VARIANCE_CHECKS:
        raise ValueError(f'need on_infeasible in {ON_INFEASIBLE}, variance_check in {VARIANCE_CHECKS}')
    if np.isnan(delta) or delta < 0 or np.isnan(variance_tolerance) or variance_tolerance < 0:
        raise ValueError('thresholds must be nonnegative')
    if not np.isfinite(mean_relaxation_cap) or mean_relaxation_cap < 1:
        raise ValueError('mean_relaxation_cap must be finite and >= 1')
    separate = variance_check == 'separate'
    statistic = 'mean' if separate else statistic
    tolerance = variance_tolerance if separate and reestimate_sigma else np.inf
    relaxation_cap = mean_relaxation_cap if separate and reestimate_sigma else 1.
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
    D_full, D_selected, delta_ratio, var_ratio, full_var_ratio, mix_var_ratio = (
        np.full(shape, np.nan) for _ in range(6))
    s0_record = np.empty(shape)
    feasible = np.ones(shape, dtype=bool)
    mean_feasible, variance_feasible = (np.ones(shape, dtype=bool) for _ in range(2))
    violations = np.full(shape, np.nan)
    base_violations, delta_used = (np.full(shape, np.nan) for _ in range(2))
    base_feasible = np.ones(shape, dtype=bool)
    relaxed = np.zeros(shape, dtype=bool)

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
            rests = ([None] * S if variance_check == 'batch' or mode == REPLACE or
                     (separate and (not reestimate_sigma or np.isinf(tolerance))) else
                     _mixture_rests(mode, root, K, total, real, gram, alpha, beta, gamma))

            mask = np.ones((S, T), dtype=bool)
            for s in range(S):
                ref = (w_ref[s], s0_sq[s], sigma_x[s])
                D_full[n, s], _, full_var_ratio[n, s] = _batch_divergence(X[s], y[s], ref, statistic, rests[s])
                if matched_counts is not None:
                    mask[s] = False
                    mask[s, np.argsort(keys[s])[:int(matched_counts[n, s])]] = True
                else:
                    choice = select_batch(X[s], y[s], ref, delta, n_min, statistic, on_infeasible, rests[s],
                                          variance_tolerance=tolerance, mean_relaxation_cap=relaxation_cap)
                    mask[s], feasible[n, s] = choice.mask, choice.feasible
                    relaxed[n, s] = choice.relaxed
                X_sel, y_sel = X[s, mask[s]], y[s, mask[s]]
                D_selected[n, s], delta_ratio[n, s], var_ratio[n, s] = _batch_divergence(
                    X_sel, y_sel, ref, statistic, rests[s])
                delta_used[n, s] = max(delta, D_selected[n, s]) if relaxed[n, s] else delta
                if relaxed[n, s] and delta_used[n, s] > relaxation_cap * delta + 1e-10:
                    raise ValueError('Refitted selected subset exceeds the mean relaxation cap')
                if rests[s] is not None:
                    mix_var_ratio[n, s] = mixture_var_ratios(X_sel, y_sel, rests[s], s0_sq[s])[0]
            k = mask.sum(axis=1)
            kept[n] = k
            s0_record[n] = s0_sq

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

        if n == 0:
            s0_record[0] = ref_root[:, d, d] ** 2 / (T - d)
        G = np.einsum('sji,sjk->sik', root[:, :d, :d], root[:, :d, :d])
        dof = total - np.trace(np.linalg.solve(G, K), axis1=1, axis2=2)
        sigma2[n] = root[:, d, d] ** 2 / dof
        mix_var_ratio[n] = sigma2[n] / s0_record[n]
        if n > 0:
            mean_feasible[n] = delta_ratio[n] / 2 <= delta
            with np.errstate(divide='ignore', invalid='ignore'):
                variance_feasible[n] = np.abs(np.log(mix_var_ratio[n])) <= tolerance + 1e-10
            base_violations[n] = constraint_score(D_selected[n], mix_var_ratio[n], delta, tolerance)
            violations[n] = constraint_score(D_selected[n], mix_var_ratio[n], delta_used[n], tolerance)
            base_feasible[n] = np.isfinite(D_selected[n]) & (D_selected[n] <= delta) & variance_feasible[n]
            feasible[n] = np.isfinite(D_selected[n]) & (D_selected[n] <= delta_used[n]) & variance_feasible[n]
            if matched_counts is None and on_infeasible == 'raise' and not feasible[n].all():
                raise ValueError(f'Generation {n + 1}: fitted mixture violates a selection constraint')
        err[n] = np.sum((w - w_star) ** 2, axis=1)
        real_err[n] = np.sum((_solve_root(ref_root, d) - w_star) ** 2, axis=1)
        if reestimate_sigma:
            scale = np.sqrt(sigma2[n])

    return Method1Result(mode, reestimate_sigma, err, sigma2, real_err, kept, feasible,
                         D_full, D_selected, delta_ratio, var_ratio, full_var_ratio, mix_var_ratio,
                         s0_record, mean_feasible, variance_feasible, violations,
                         base_feasible, relaxed, delta_used, base_violations)
