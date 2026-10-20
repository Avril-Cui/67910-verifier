"""
Linear-regression recursion: replacement vs. accumulation vs. replenishment.
Implements the setup in ``docs/linear_model_set_up.md``:

* Variant A (Gerstgrasser et al. 2024): synthetic labels get fresh noise at the
    true variance sigma^2.
* Variant B (Shumailov-style): sigma is re-estimated from the residuals of each
    fit and used to generate the next generation's labels.

Baselines (Section 6 of the setup):
* Recursion baselines: no verification uses all M candidates; random discard
  samples k uniformly; oracle filters |y - x^T w*| <= oracle_threshold then
  samples k uniformly among eligible candidates, without replacement.
  Insufficient eligible candidates raise an error; no retries or skipped rounds.
* Reference levels, as extra modes: real-only fit (w_hat_1, never retrained) and
  real-only pooling (OLS on all real batches supplied to replenishment).
"""

from __future__ import annotations

import os

# The batched solves are tiny (d x d), so multithreaded BLAS mostly adds overhead
# Set these before importing numpy; explicitly exported values take precedence.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import math
from dataclasses import dataclass

import numpy as np

from linear.verifiers import (DEFAULT_ORACLE_THRESHOLD, oracle_eligible, uniform_mask,
                              BallVerifiers, approval_mask, vote_diagnostics)

REPLACE = "replace"
ACCUMULATE = "accumulate"
REPLENISH = "replenish"
MODES = (REPLACE, ACCUMULATE, REPLENISH)

REAL_FIT = "real_fit"    # reference: w_hat_1 forever, mixture (0, 1, 0)
REAL_POOL = "real_pool"  # reference: pool all real batches, mixture (0, (n-1)/n, 1/n)
REFERENCE_MODES = (REAL_FIT, REAL_POOL)

NO_VERIFIER = "none"
RANDOM_DISCARD = "random"
ORACLE = "oracle"
VERIFIERS = (NO_VERIFIER, RANDOM_DISCARD, ORACLE)
IMPERFECT = "imperfect"
VOTING = "approval_voting"

# Normalized replenishment source masses. Equal complete designs give v_inf = 5/9.
DEFAULT_REPLENISH_WEIGHTS = (0.4, 0.4, 0.2)


@dataclass
class RunResult:
    """
    Per-seed (per-sim) trajectories for one case. Arrays have shape (n_gens, n_seeds).
    Row ``n - 1`` holds generation ``n`` (generation 1 is the fit on real data).
    """

    mode: str
    reestimate_sigma: bool
    weights: tuple[float, float, float] | None  # replenishment (alpha, beta, gamma)
    verifier: str  # filter applied to synthetic labels
    n_accept: int  # synthetic labels kept per generation (M when verifier == "none")
    err: np.ndarray # ||w_hat_n - w_star||^2  (excess test error)
    sigma2: np.ndarray # noise estimate under variance_protocol
    initial_size: int
    candidate_size: int
    oracle_threshold: float
    eligible_counts: np.ndarray  # before uniform sampling; zero in real-only rounds
    kl_lambda: float
    reference_size: int
    kl_variance: float
    drift: np.ndarray  # squared parameter distance from the frozen initial fit
    reference_kl: np.ndarray  # mean Gaussian predictive KL on fixed reference inputs
    variance_protocol: str = "mixture_residual"
    verifier_diagnostics: dict[str, np.ndarray] | None = None


def _batched_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A[s] x[s] = b[s] for each seed s. A: (S, d, d), b: (S, d)."""
    return np.linalg.solve(A, b[..., None])[..., 0]


def check_weights(weights) -> tuple[float, float, float]:
    alpha, beta, gamma = (float(w) for w in weights)
    if min(alpha, beta, gamma) < 0 or not math.isclose(alpha + beta + gamma, 1.0):
        raise ValueError(f"weights must be >= 0 and sum to 1, got {weights}")
    return alpha, beta, gamma


def mixture_weights(mode: str, n: int, weights=DEFAULT_REPLENISH_WEIGHTS):
    """(alpha_n, beta_n, gamma_n) for generation n >= 2. Generation 1 is the real fit."""
    if mode == REPLACE:
        return 1.0, 0.0, 0.0
    if mode == ACCUMULATE:
        return 1.0 / n, (n - 1) / n, 0.0
    if mode == REAL_FIT:
        return 0.0, 1.0, 0.0
    if mode == REAL_POOL:
        return 0.0, (n - 1) / n, 1.0 / n
    return check_weights(weights)


def n_accepted(T: int, d: int, verifier: str, accept_rate: float) -> int:
    """Synthetic labels kept per generation. Must exceed d so each batch is identifiable."""
    if verifier == NO_VERIFIER:
        return T
    k = int(round(accept_rate * T))
    if not d < k <= T:
        raise ValueError(f"accept_rate={accept_rate} keeps k={k} of T={T} labels; need d={d} < k <= T")
    return k


def simulate(
    d: int, # num features
    T: int, # fallback initial and candidate sample count
    sigma: float, # true std
    n_gens: int, # num of generations
    n_seeds: int, # number of independent simulated trajectories
    mode: str, # replace, accumulate, replenish, or a reference mode
    reestimate_sigma: bool,
    seed: int = 0,
    weights=DEFAULT_REPLENISH_WEIGHTS, # (alpha, beta, gamma), replenish only
    verifier: str = NO_VERIFIER, # none, random, or oracle
    accept_rate: float = 1.0, # fallback k/M for filtered methods
    initial_size: int | None = None,  # N0; defaults to T
    candidate_size: int | None = None,  # M each synthetic round; defaults to T
    k: int | None = None,  # exact count for random/oracle; ignored by no-verification
    oracle_threshold: float = DEFAULT_ORACLE_THRESHOLD,
    kl_lambda: float = 0.0,
    reference_size: int = 100,
    kl_variance: float = 1.0,
    verifier_config: BallVerifiers | None = None,
    variance_protocol: str = "mixture_residual",
) -> RunResult:
    """Run one case (regime x fixed/re-estimated sigma x verifier).

    Draw N0 real inputs once. When M=N0, synthetic candidates reuse those inputs
    (a shared fixed design). Otherwise draw a separate fixed M-row
    Gaussian design on an independent stream. Replenishment introduces one fresh real-label batch per round;
    historical real and synthetic labels remain unchanged. N0 and M each default to T.

    Generation 1 fits all N0 real labels, without verification. Later generations
    generate M labels with true sigma (A) or the previous residual estimate (B).
    Random discard and oracle both train on exactly k selected labels. The oracle
    applies its fixed absolute tolerance first, then samples uniformly; it never
    ranks by error. The same selection protocol is used in A and B.

    Training is weighted least squares on every stored batch b, with per-row loss
    weight omega_b. Replenishment normalizes each source before applying its mass;
    retained batches keep their existing labels.
    With equal complete designs the fit is the weighted mixture of batch fits.
    With different designs or selection we solve the full weighted normal equations.
    Accumulation gives equal per-row weight, even when N0 differs from k.

    sigma_hat_n^2 = weighted RSS / (sum of row weights - tr(G^{-1} K)), with
    G = sum_b omega_b X_b^T X_b and K = sum_b omega_b^2 X_b^T X_b: the unbiased
    weighted-least-squares estimate for independent batches with a common mean. It
    reduces to RSS / (k - d) for replacement, RSS / (#rows - d) for accumulation, and
    weighted RSS / (T - d sum_b omega_b^2) for equal-size full-batch replenishment,
    where omega_b is the weight of each independently generated batch.
    Filtering, recursive dependence, and KL regularization do not preserve the
    unbiased-noise interpretation. Positive kl_lambda anchors mean predictions to
    the frozen generation-1 fit on independent reference_size inputs, using fixed
    Gaussian variance kl_variance. See docs/method_2.md for the normalized objective.

    Optional variance_protocol="within_batch" pools each batch's unregularized
    RSS/(batch_size-d), weighted by its training row mass. This separates noise
    from batch mean disagreement and anchoring bias. It supports full batches
    and random discard only. The default mixture_residual preserves old runs.

    Calls with the same ``seed`` and sizes consume the random stream in the same
    order, so all cases share X, w_star and the standard-normal draws E_n
    (common random numbers). Selection uses a separate stream. Replenishment and REAL_POOL share
    an independent fresh-real stream.
    """
    if variance_protocol not in ("mixture_residual", "within_batch"):
        raise ValueError("variance_protocol must be mixture_residual or within_batch")
    if variance_protocol == "within_batch" and verifier not in (NO_VERIFIER, RANDOM_DISCARD):
        raise ValueError("within_batch noise estimation requires label-independent selection")
    # Method 2 uses mean half-squared supervised loss and fixed-variance
    # Gaussian predictive KL. See docs/method_2.md for the objective.
    if not np.isfinite(kl_lambda) or kl_lambda < 0:
        raise ValueError("kl_lambda must be finite and nonnegative")
    if not np.isfinite(kl_variance) or kl_variance <= 0:
        raise ValueError("kl_variance must be finite and positive")
    if (isinstance(reference_size, bool) or not isinstance(reference_size, (int, np.integer))
            or reference_size < 1):
        raise ValueError("reference_size must be a positive integer")
    if kl_lambda > 0 and mode in REFERENCE_MODES:
        raise ValueError("real-only reference modes do not use KL regularization")
    if mode not in MODES + REFERENCE_MODES:
        raise ValueError(f"mode must be one of {MODES + REFERENCE_MODES}, got {mode!r}")
    if verifier not in VERIFIERS + (IMPERFECT, VOTING):
        raise ValueError(f"verifier must be one of {VERIFIERS + (IMPERFECT, VOTING)}, got {verifier!r}")
    if verifier in (IMPERFECT, VOTING):
        if not isinstance(verifier_config, BallVerifiers) or verifier_config.offsets.shape[1] != d:
            raise ValueError("imperfect/voting selection requires a BallVerifiers configuration with dimension d")
        if verifier == IMPERFECT and len(verifier_config.offsets) != 1:
            raise ValueError("single imperfect verification requires exactly one center")
    elif verifier_config is not None:
        raise ValueError("verifier_config is only used by imperfect/voting selection")
    N0 = T if initial_size is None else initial_size
    M = T if candidate_size is None else candidate_size
    for name, size in (("N0", N0), ("M", M)):
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= d + 1:
            raise ValueError(f"need integer {name} > d + 1, got {size}")
    if np.isnan(oracle_threshold) or oracle_threshold < 0:
        raise ValueError("oracle_threshold must be nonnegative (or inf)")
    if mode == REPLENISH:
        weights = check_weights(weights)
    if k is not None and (isinstance(k, bool) or not isinstance(k, (int, np.integer))
                          or not d < k <= M):
        raise ValueError(f"need integer d < k <= M, got d={d}, k={k}, M={M}")
    k = M if verifier == NO_VERIFIER else (n_accepted(M, d, verifier, accept_rate) if k is None else k)

    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])  # fresh real batches
    rng_select = np.random.default_rng([seed, 2])  # random-discard choices
    S = n_seeds # total num of sims for expectation estimates
    X_real = rng.standard_normal((S, N0, d))
    w_star = rng.standard_normal((S, d))
    # Controlled simulator construction; these centers remain fixed across rounds.
    centers = (w_star[:, None, :] + verifier_config.offsets[None, :, :]
               if verifier_config is not None else None)
    verifier_diagnostics = {}

    X_candidates = (X_real if M == N0 else
                    np.random.default_rng([seed, 3]).standard_normal((S, M, d)))
    G_real = np.einsum("std,ste->sde", X_real, X_real)
    G_candidates = (G_real if M == N0 else
                    np.einsum("std,ste->sde", X_candidates, X_candidates))

    # Independent inputs, no labels, never added to training or evaluation data.
    X_ref = np.random.default_rng([seed, 4]).standard_normal((S, reference_size, d))
    C_ref = np.einsum("std,ste->sde", X_ref, X_ref) / reference_size
    drift = np.zeros((n_gens, S))
    reference_kl = np.zeros((n_gens, S))
    w_initial = None
    data_gradient = np.zeros((S, d))  # sum omega X^T(y-Xw), nonzero under KL

    def Xt(v):  # X^T v, v: (S, T) -> (S, d)
        return np.einsum("std,st->sd", X, v)

    def Xw(w):  # X w, w: (S, d) -> (S, T)
        return np.einsum("std,sd->st", X, w)

    def M_norm(v, M):  # v^T M v
        return np.einsum("sd,sde,se->s", v, M, v)

    err = np.empty((n_gens, S))
    sigma2 = np.empty((n_gens, S))
    eligible_counts = np.zeros((n_gens, S), dtype=int)
    noise_scale = np.full(S, float(sigma))
    w_hat = w_star.copy()

    # Weighted least squares over all stored batches b (rows X_b, labels Y_b, weight omega_b):
    #   G = sum_b omega_b X_b^T X_b,  K = sum_b omega_b^2 X_b^T X_b,  wsum = sum_b omega_b |b|
    #   within  = sum_b omega_b ||(I - H_b) Y_b||^2
    #   between = sum_b omega_b (u_b - w_hat_n)^T X_b^T X_b (u_b - w_hat_n),  u_b = OLS fit of b
    # Weighted RSS = within + between. Every term is >= 0 and every update works with
    # deviations from w_hat_{n-1}, which keeps it accurate when sigma_hat collapses.
    G = np.zeros((S, d, d))
    K = np.zeros((S, d, d))
    wsum = np.zeros(S)
    within = np.zeros(S)
    noise_mass = np.zeros(S)  # sum_b omega_b N_b RSS_OLS,b/(N_b-d)
    between = np.zeros(S)

    for n in range(1, n_gens + 1):
        X = X_real if n == 1 else X_candidates
        XtX = G_real if n == 1 else G_candidates
        batch_size = N0 if n == 1 else M
        E = rng.standard_normal((S, batch_size))
        if n == 1:
            alpha, beta, gamma = 1.0, 0.0, 0.0  # real fit (labels centred on w_star)
        else:
            alpha, beta, gamma = mixture_weights(mode, n, weights)
            if mode == REPLENISH:
                # Convert source masses into row weights; the retained pool has
                # its own total weight. Historical labels remain unchanged.
                alpha /= k
                beta /= float(wsum[0])
                gamma /= N0

        step = np.zeros((S, d))  # G_new (w_hat_n - w_hat_{n-1}) before solving
        G_new = beta * G
        parts = []  # (weight, G_b, a_b = u_b - w_hat_{n-1}) for the between term

        # New synthetic batch: Y = X w_hat_{n-1} + s E, filtered by the verifier.
        if alpha > 0:
            noise = noise_scale[:, None] * E
            if n == 1 or verifier == NO_VERIFIER:
                mask = np.ones((S, batch_size))
                G_s = XtX
            else:
                if verifier in (IMPERFECT, VOTING):
                    votes = verifier_config.votes(X, Xw(w_hat) + noise, centers)
                    eligible = votes.any(axis=-1)
                    try:
                        selected = (approval_mask(votes, k, rng_select) if verifier == VOTING
                                    else uniform_mask(votes[:, :, 0], k, rng_select))
                    except ValueError as exc:
                        raise ValueError(f"generation {n}, {mode}/{verifier}: {exc}") from exc
                    for name, values in vote_diagnostics(votes, selected).items():
                        if name not in verifier_diagnostics:
                            verifier_diagnostics[name] = np.zeros((n_gens, S))
                        verifier_diagnostics[name][n - 1] = values
                    mask = selected.astype(float)
                else:
                    eligible = (np.ones((S, M), dtype=bool) if verifier == RANDOM_DISCARD else
                                oracle_eligible(Xw(w_hat - w_star) + noise, oracle_threshold))
                    try:
                        mask = uniform_mask(eligible, k, rng_select).astype(float)
                    except ValueError as exc:
                        raise ValueError(f"generation {n}, {mode}/{verifier}, "
                                         f"oracle_threshold={oracle_threshold}: {exc}") from exc
                eligible_counts[n - 1] = eligible.sum(axis=1)
                G_s = np.einsum("st,std,ste->sde", mask, X, X)
            if n > 1 and verifier == NO_VERIFIER:
                eligible_counts[n - 1] = M
            g_s = Xt(mask * noise)  # = G_s a_s
            a_s = _batched_solve(G_s, g_s)
            resid = mask * (noise - Xw(a_s))
            within_s = np.einsum("st,st->s", resid, resid)
            step += alpha * g_s
            G_new = G_new + alpha * G_s
            K = beta**2 * K + alpha**2 * G_s
            wsum_new = beta * wsum + alpha * mask.sum(axis=1)
            parts.append((alpha, G_s, a_s))
        else:
            within_s = 0.0
            K = beta**2 * K
            wsum_new = beta * wsum

        # Introduce one new real batch; retained batches keep their original labels.
        if gamma > 0:
            E_r = rng_real.standard_normal((S, N0))
            u_r = _batched_solve(G_real, np.einsum("std,st->sd", X_real, E_r))
            resid_r = E_r - np.einsum("std,sd->st", X_real, u_r)
            within_r = sigma**2 * np.einsum("st,st->s", resid_r, resid_r)
            a_r = (w_star - w_hat) + sigma * u_r
            step += gamma * np.einsum("sde,se->sd", G_real, a_r)
            G_new = G_new + gamma * G_real
            K = K + gamma**2 * G_real
            wsum_new = wsum_new + gamma * N0
            parts.append((gamma, G_real, a_r))
        else:
            within_r = 0.0

        if kl_lambda > 0 and n > 1:
            penalty = (kl_lambda / kl_variance) * wsum_new[:, None, None] * C_ref
            step += beta * data_gradient
            step += np.einsum("sde,se->sd", penalty, w_initial - w_hat)
            m = _batched_solve(G_new + penalty, step)
        else:
            m = _batched_solve(G_new, step) if parts else np.zeros((S, d))
        w_hat = w_hat + m
        if n == 1:
            w_initial = w_hat.copy()

        # Parallel-axis update of the stored data residual sum of squares.
        within = beta * within + alpha * within_s + gamma * within_r
        # A regularized fit is not the data-only least-squares centre: retain
        # the cross term when shifting historical residuals to the new fit.
        old_cross = 2 * np.einsum("sd,sd->s", m, data_gradient)
        between = beta * (between + M_norm(m, G) - old_cross) if beta > 0 else np.zeros(S)
        for wt, G_b, a_b in parts:
            between = between + wt * M_norm(a_b - m, G_b)
        if kl_lambda > 0:
            data_gradient = beta * (data_gradient - np.einsum("sde,se->sd", G, m))
            for wt, G_b, a_b in parts:
                data_gradient += wt * np.einsum("sde,se->sd", G_b, a_b - m)
        if variance_protocol == "within_batch":
            noise_mass = beta * noise_mass
            if alpha > 0:
                count = mask.sum(axis=1)
                noise_mass += alpha * count * within_s / (count - d)
            if gamma > 0:
                noise_mass += gamma * N0 * within_r / (N0 - d)
        G, wsum = G_new, wsum_new
        delta_initial = w_hat - w_initial
        drift[n - 1] = np.einsum("sd,sd->s", delta_initial, delta_initial)
        reference_kl[n - 1] = M_norm(delta_initial, C_ref) / (2 * kl_variance)

        dof = wsum - np.trace(np.linalg.solve(G, K), axis1=1, axis2=2)
        s2 = (noise_mass / wsum if variance_protocol == "within_batch"
              else (within + between) / dof)
        diff = w_hat - w_star
        err[n - 1] = np.einsum("sd,sd->s", diff, diff)
        sigma2[n - 1] = s2

        if reestimate_sigma:
            noise_scale = np.sqrt(np.maximum(s2, 0.0))

    return RunResult(mode=mode, reestimate_sigma=reestimate_sigma,
                     weights=tuple(weights) if mode == REPLENISH else None,
                     verifier=verifier, n_accept=k, err=err, sigma2=sigma2,
                     initial_size=N0, candidate_size=M, oracle_threshold=oracle_threshold,
                     eligible_counts=eligible_counts, kl_lambda=kl_lambda,
                     reference_size=reference_size, kl_variance=kl_variance,
                     drift=drift, reference_kl=reference_kl, variance_protocol=variance_protocol,
                     verifier_diagnostics=verifier_diagnostics)


def error_scale(d: int, T: int, sigma: float) -> float:
    """c = sigma^2 d / (T - d - 1): expected test error of the real-data OLS fit."""
    return sigma**2 * d / (T - d - 1)

def theory_err_replace(n: np.ndarray, d: int, T: int, sigma: float) -> np.ndarray:
    """E||w_hat_n - w*||^2 under replacement (both fixed and re-estimated sigma)."""
    return error_scale(d, T, sigma) * np.asarray(n, dtype=float)

def theory_err_accumulate(n: np.ndarray, d: int, T: int, sigma: float) -> np.ndarray:
    """E||w_hat_n - w*||^2 under accumulation with fixed sigma: c * sum_{i<=n} 1/i^2."""
    n = np.asarray(n, dtype=int)
    partial = np.cumsum(1.0 / np.arange(1, n.max() + 1) ** 2)
    return error_scale(d, T, sigma) * partial[n - 1]

def theory_err_mixture(n: np.ndarray, d: int, T: int, sigma: float,
                       mode: str, weights=DEFAULT_REPLENISH_WEIGHTS) -> np.ndarray:
    """E||w_hat_n - w*||^2 with fixed sigma, any regime (Section 4 recursion).

    v_n = (1 - gamma_n)^2 v_{n-1} + alpha_n^2 + gamma_n^2, v_1 = 1.
    New real labels supply independent information each generation.
    Assumes equal complete designs, no filtering, and fixed generation noise.
    """
    n = np.asarray(n, dtype=int)
    v = np.empty(n.max())
    v[0] = 1.0
    for k in range(2, n.max() + 1):
        alpha, _, gamma = mixture_weights(mode, k, weights)
        v[k - 1] = (1 - gamma) ** 2 * v[k - 2] + alpha**2 + gamma**2
    return error_scale(d, T, sigma) * v[n - 1]

def replenish_v_inf(weights=DEFAULT_REPLENISH_WEIGHTS) -> float:
    """Fresh-real replenishment limit: (a^2 + g^2) / (g (2 - g)), unfiltered fixed noise."""
    alpha, _, gamma = check_weights(weights)
    if gamma <= 0:
        raise ValueError("v_inf is finite only for gamma > 0")
    return (alpha**2 + gamma**2) / (gamma * (2 - gamma))

def theory_err_replace_discard(n: np.ndarray, d: int, T: int, k: int, sigma: float) -> np.ndarray:
    """Replacement, fixed sigma, keeping k random labels per generation (n >= 2).

    Each kept subset is k i.i.d. Gaussian rows, so each step adds sigma^2 d / (k - d - 1):
    error = c + (n - 1) sigma^2 d / (k - d - 1).
    """
    n = np.asarray(n, dtype=float)
    return error_scale(d, T, sigma) + (n - 1) * sigma**2 * d / (k - d - 1)

def theory_err_real_only(n: np.ndarray, d: int, T: int, sigma: float) -> np.ndarray:
    """Real-only pooling baseline (OLS on n fresh real batches): c / n."""
    return error_scale(d, T, sigma) / np.asarray(n, dtype=float)

def digamma_half_integer(x: float) -> float:
    """Digamma at a positive integer or half-integer."""
    if x <= 0 or (2 * x) != int(2 * x):
        raise ValueError("x must be a positive integer or half-integer")
    euler_gamma = 0.5772156649015329
    if float(x).is_integer():
        base, val = 1.0, -euler_gamma
    else:
        base, val = 0.5, -euler_gamma - 2 * math.log(2)
    while base < x:
        val += 1.0 / base
        base += 1.0
    return val

def mean_log_xi(T: int, d: int) -> float:
    """E[log xi] for xi ~ chi^2_k / k with k = T - d. Negative by Jensen."""
    k = T - d
    return digamma_half_integer(k / 2) - math.log(k / 2)

def theory_sigma2_typical_replace(n: np.ndarray, d: int, T: int, sigma: float) -> np.ndarray:
    """Typical (approx. median) sigma_hat_n^2 under replacement with re-estimation.

    sigma_hat_n^2 = sigma^2 * prod_{i=1}^n xi_i, so log sigma_hat_n^2 is a random
    walk with drift E[log xi] < 0 and its median is about sigma^2 exp(n E[log xi]).
    """
    return sigma**2 * np.exp(np.asarray(n, dtype=float) * mean_log_xi(T, d))


