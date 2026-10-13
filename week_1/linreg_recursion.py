"""
Linear-regression recursion: replacement vs. accumulation.
Implements the setup in ``gerstgrasser_setup.md``:

* Variant A (Gerstgrasser et al. 2024): synthetic labels get fresh noise at the
    true variance sigma^2.
* Variant B (Shumailov-style): sigma is re-estimated from the residuals of each
    fit and used to generate the next generation's labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REPLACE = "replace"
ACCUMULATE = "accumulate"
MODES = (REPLACE, ACCUMULATE)


@dataclass
class RunResult:
    """
    Per-seed (per-sim) trajectories for one case. Arrays have shape (n_gens, n_seeds).
    Row ``n - 1`` holds generation ``n`` (generation 1 is the fit on real data).
    """

    mode: str
    reestimate_sigma: bool
    err: np.ndarray # ||w_hat_n - w_star||^2  (excess test error)
    sigma2: np.ndarray # sigma_hat_n^2 = RSS_n / (#labels - d)


def _batched_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve A[s] x[s] = b[s] for each seed s. A: (S, d, d), b: (S, d)."""
    return np.linalg.solve(A, b[..., None])[..., 0]


def simulate(
    d: int, # num features
    T: int, # num data points
    sigma: float, # true std
    n_gens: int, # num of generations
    n_seeds: int, # num indep runs
    mode: str, # replace of accumulate
    reestimate_sigma: bool,
    seed: int = 0,
) -> RunResult:
    """Run one case (replace/accumulate x fixed/re-estimated sigma).

    For each seed: draw X (T x d, rows N(0, I_d)) and w_star ~ N(0, I_d) once,
    generate real labels Y_1 = X w_star + sigma E_1, then for n >= 2 generate
    Y_n = X w_hat_{n-1} + s_{n-1} E_n, where s = sigma (Variant A) or
    s = sigma_hat_{n-1} (Variant B), and E_n ~ N(0, I_T)

    Calls with the same ``seed`` and sizes consume the random stream in the same
    order, so all four cases share X, w_star and the standard-normal draws E_n
    (common random numbers).
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if T <= d + 1:
        raise ValueError("need T > d + 1 so that X^T X is invertible")

    rng = np.random.default_rng(seed)
    S = n_seeds # total num of sims for expectation estimates
    X = rng.standard_normal((S, T, d)) # each x is a standard normal
    w_star = rng.standard_normal((S, d))

    XtX = np.einsum("std,ste->sde", X, X)

    def Xt(v):  # X^T v, v: (S, T) -> (S, d)
        return np.einsum("std,st->sd", X, v)

    def Xw(w):  # X w, w: (S, d) -> (S, T)
        return np.einsum("std,sd->st", X, w)

    err = np.empty((n_gens, S))
    sigma2 = np.empty((n_gens, S))

    noise_scale = np.full(S, float(sigma))
    w_hat = w_star  # generation 1 labels come from the true parameter
    XtY_sum = np.zeros((S, d))
    YtY_sum = np.zeros(S)

    for n in range(1, n_gens + 1):
        E = rng.standard_normal((S, T))
        Y = Xw(w_hat) + noise_scale[:, None] * E

        if mode == REPLACE:
            XtY = Xt(Y)
            w_hat = _batched_solve(XtX, XtY)
            resid = Y - Xw(w_hat)
            rss = np.einsum("st,st->s", resid, resid)
            dof = T - d
        else: # accumulate
            # training set is all n batches stacked: X_n^T X_n = n X^T X,
            # X_n^T Y_n = sum_i X^T Y_i, Y_n^T Y_n = sum_i Y_i^T Y_i.
            XtY_sum += Xt(Y)
            YtY_sum += np.einsum("st,st->s", Y, Y)
            w_hat = _batched_solve(n * XtX, XtY_sum)
            # RSS = Y^T Y - w_hat^T X^T Y at the OLS solution.
            rss = YtY_sum - np.einsum("sd,sd->s", w_hat, XtY_sum)
            dof = n * T - d

        s2 = rss / dof
        diff = w_hat - w_star
        err[n - 1] = np.einsum("sd,sd->s", diff, diff)
        sigma2[n - 1] = s2

        if reestimate_sigma:
            noise_scale = np.sqrt(np.maximum(s2, 0.0))

    return RunResult(mode=mode, reestimate_sigma=reestimate_sigma, err=err, sigma2=sigma2)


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
