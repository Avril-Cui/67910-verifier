"""
Linear-regression recursion: replacement vs. accumulation vs. replenishment.
Implements the setup in ``linear_model_set_up.md``:

* Variant A (Gerstgrasser et al. 2024): synthetic labels get fresh noise at the
    true variance sigma^2.
* Variant B (Shumailov-style): sigma is re-estimated from the residuals of each
    fit and used to generate the next generation's labels.

All three regimes are the training mixture (Eq. 1 of the plan)
    P_n = alpha_n Yhat_n + beta_n P_{n-1} + gamma_n Y_n^real,
fitted by weighted OLS, with
    replacement   (alpha, beta, gamma) = (1, 0, 0)
    accumulation  (alpha, beta, gamma) = (1/n, (n-1)/n, 0)
    replenishment (alpha, beta, gamma) = constant, gamma > 0 (fresh real batch).

Baselines (Section 6 of the setup):
* Recursion baselines, via ``verifier``: no verification, random discard, and the
  oracle verifier (accept iff |y - x^T w*| <= tau). The verifiers keep exactly
  k = round(accept_rate * T) synthetic labels per generation (tau is the per-batch
  k-th smallest |y - x^T w*|, so random discard and the oracle are matched). Rejected
  labels are dropped (Option A): the training set shrinks.
* Reference levels, as extra modes: real-only fit (w_hat_1, never retrained) and
  real-only pooling (OLS on every real batch used so far, the same fresh real batches
  replenishment sees).
"""

from __future__ import annotations

import os

# The batched solves are tiny (d x d), so multithreaded BLAS mostly adds overhead
# (about 6x slower here). Must be set before numpy is imported; override by exporting.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import math
from dataclasses import dataclass

import numpy as np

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

# (alpha, beta, gamma) for replenishment; Section 4 example, v_inf = 5/9 ~ 0.56.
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
    n_accept: int  # synthetic labels kept per generation (T when verifier == "none")
    err: np.ndarray # ||w_hat_n - w_star||^2  (excess test error)
    sigma2: np.ndarray # sigma_hat_n^2 (weighted RSS / effective dof)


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
    T: int, # num data points
    sigma: float, # true std
    n_gens: int, # num of generations
    n_seeds: int, # num indep runs
    mode: str, # replace, accumulate, replenish, or a reference mode
    reestimate_sigma: bool,
    seed: int = 0,
    weights=DEFAULT_REPLENISH_WEIGHTS, # (alpha, beta, gamma), replenish only
    verifier: str = NO_VERIFIER, # none, random, or oracle
    accept_rate: float = 1.0, # fraction of synthetic labels kept (verifiers only)
) -> RunResult:
    """Run one case (regime x fixed/re-estimated sigma x verifier).

    For each seed: draw X (T x d, rows N(0, I_d)) and w_star ~ N(0, I_d) once,
    generate real labels Y_1 = X w_star + sigma E_1, then for n >= 2 generate
    Y_n = X w_hat_{n-1} + s_{n-1} E_n, where s = sigma (Variant A) or
    s = sigma_hat_{n-1} (Variant B), and E_n ~ N(0, I_T). The verifier keeps a
    subset of the rows of Y_n (generation 1 is real data and is never filtered).

    Replenishment and real-only pooling also add a fresh real batch
    Y_n^real = X w_star + sigma E'_n each generation (always at the true sigma).

    Training is weighted least squares on every stored batch b, with per-row loss
    weight omega_b (mixture weights; old batches are scaled by beta each generation).
    With full batches the omega_b sum to 1 and the fit of the mixture is the mixture
    of the fits; with discards the batches have different row counts.

    sigma_hat_n^2 = weighted RSS / (sum of row weights - tr(G^{-1} K)), with
    G = sum_b omega_b X_b^T X_b and K = sum_b omega_b^2 X_b^T X_b: the unbiased
    weighted-least-squares estimate for independent batches with a common mean. It
    reduces to RSS / (k - d) for replacement, RSS / (#rows - d) for accumulation, and
    weighted RSS / (T - d sum_b omega_b^2) for full-batch replenishment.

    Calls with the same ``seed`` and sizes consume the random stream in the same
    order, so all cases share X, w_star and the standard-normal draws E_n
    (common random numbers). Fresh real batches E'_n and the random-discard choices
    come from separate streams, so they do not change the other cases' draws.
    """
    if mode not in MODES + REFERENCE_MODES:
        raise ValueError(f"mode must be one of {MODES + REFERENCE_MODES}, got {mode!r}")
    if verifier not in VERIFIERS:
        raise ValueError(f"verifier must be one of {VERIFIERS}, got {verifier!r}")
    if T <= d + 1:
        raise ValueError("need T > d + 1 so that X^T X is invertible")
    if mode == REPLENISH:
        weights = check_weights(weights)
    k = n_accepted(T, d, verifier, accept_rate)

    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])  # fresh real batches
    rng_select = np.random.default_rng([seed, 2])  # random-discard choices
    S = n_seeds # total num of sims for expectation estimates
    X = rng.standard_normal((S, T, d)) # each x is a standard normal
    w_star = rng.standard_normal((S, d))

    XtX = np.einsum("std,ste->sde", X, X)

    def Xt(v):  # X^T v, v: (S, T) -> (S, d)
        return np.einsum("std,st->sd", X, v)

    def Xw(w):  # X w, w: (S, d) -> (S, T)
        return np.einsum("std,sd->st", X, w)

    def M_norm(v, M):  # v^T M v
        return np.einsum("sd,sde,se->s", v, M, v)

    err = np.empty((n_gens, S))
    sigma2 = np.empty((n_gens, S))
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
    between = np.zeros(S)
    rows = np.arange(S)[:, None]

    for n in range(1, n_gens + 1):
        E = rng.standard_normal((S, T))
        if n == 1:
            alpha, beta, gamma = 1.0, 0.0, 0.0  # real fit (labels centred on w_star)
        else:
            alpha, beta, gamma = mixture_weights(mode, n, weights)

        step = np.zeros((S, d))  # G_new (w_hat_n - w_hat_{n-1}) before solving
        G_new = beta * G
        parts = []  # (weight, G_b, a_b = u_b - w_hat_{n-1}) for the between term

        # New synthetic batch: Y = X w_hat_{n-1} + s E, filtered by the verifier.
        if alpha > 0:
            noise = noise_scale[:, None] * E
            if n == 1 or verifier == NO_VERIFIER:
                mask = np.ones((S, T))
                G_s = XtX
            else:
                if verifier == RANDOM_DISCARD:
                    score = rng_select.random((S, T))
                else:  # oracle: |y - x^T w_star|
                    score = np.abs(Xw(w_hat - w_star) + noise)
                keep = np.argpartition(score, k - 1, axis=1)[:, :k]
                mask = np.zeros((S, T))
                mask[rows, keep] = 1.0
                G_s = np.einsum("st,std,ste->sde", mask, X, X)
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

        # Fresh real batch: Y = X w_star + sigma E'.
        if gamma > 0:
            E_r = rng_real.standard_normal((S, T))
            u_r = _batched_solve(XtX, Xt(E_r))
            resid_r = E_r - Xw(u_r)
            within_r = sigma**2 * np.einsum("st,st->s", resid_r, resid_r)
            a_r = (w_star - w_hat) + sigma * u_r
            step += gamma * np.einsum("sde,se->sd", XtX, a_r)
            G_new = G_new + gamma * XtX
            K = K + gamma**2 * XtX
            wsum_new = wsum_new + gamma * T
            parts.append((gamma, XtX, a_r))
        else:
            within_r = 0.0

        m = _batched_solve(G_new, step) if parts else np.zeros((S, d))
        w_hat = w_hat + m

        # Parallel-axis update. The old pool's G-weighted deviations from w_hat_{n-1}
        # sum to zero (normal equations), so shifting its centre adds m^T G m.
        within = beta * within + alpha * within_s + gamma * within_r
        between = beta * (between + M_norm(m, G)) if beta > 0 else np.zeros(S)
        for wt, G_b, a_b in parts:
            between = between + wt * M_norm(a_b - m, G_b)
        G, wsum = G_new, wsum_new

        dof = wsum - np.trace(np.linalg.solve(G, K), axis1=1, axis2=2)
        s2 = (within + between) / dof
        diff = w_hat - w_star
        err[n - 1] = np.einsum("sd,sd->s", diff, diff)
        sigma2[n - 1] = s2

        if reestimate_sigma:
            noise_scale = np.sqrt(np.maximum(s2, 0.0))

    return RunResult(mode=mode, reestimate_sigma=reestimate_sigma,
                     weights=tuple(weights) if mode == REPLENISH else None,
                     verifier=verifier, n_accept=k, err=err, sigma2=sigma2)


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

    v_n = (1 - gamma_n)^2 v_{n-1} + alpha_n^2 + gamma_n^2, v_1 = 1, error = c v_n.
    """
    n = np.asarray(n, dtype=int)
    v = np.empty(n.max())
    v[0] = 1.0
    for k in range(2, n.max() + 1):
        alpha, _, gamma = mixture_weights(mode, k, weights)
        v[k - 1] = (1 - gamma) ** 2 * v[k - 2] + alpha**2 + gamma**2
    return error_scale(d, T, sigma) * v[n - 1]

def replenish_v_inf(weights=DEFAULT_REPLENISH_WEIGHTS) -> float:
    """Limit of error / c under constant-weight replenishment: (a^2 + g^2) / (g (2 - g))."""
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


def summarize(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-generation statistics over seeds. x: (n_gens, n_seeds)."""
    S = x.shape[1]
    return {
        "mean": x.mean(axis=1),
        "se": x.std(axis=1, ddof=1) / np.sqrt(S),
        "median": np.median(x, axis=1),
        "q25": np.quantile(x, 0.25, axis=1),
        "q75": np.quantile(x, 0.75, axis=1),
    }
