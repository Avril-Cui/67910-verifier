"""Sanity checks for linreg_recursion.py. Run with `python test_linreg_recursion.py` or pytest."""

import math

import numpy as np

from linreg_recursion import (
    ACCUMULATE,
    REPLACE,
    digamma_half_integer,
    simulate,
    theory_err_accumulate,
)


def _reference(d, T, sigma, n_gens, mode, reestimate_sigma, seed):
    """Literal, unvectorized implementation: explicitly stack data and call lstsq."""
    rng = np.random.default_rng(seed)
    S = 1
    X = rng.standard_normal((S, T, d))[0]
    w_star = rng.standard_normal((S, d))[0]
    w_hat, scale = w_star, sigma
    Xs, Ys, errs, sig2s = [], [], [], []
    for _ in range(n_gens):
        Y = X @ w_hat + scale * rng.standard_normal((S, T))[0]
        if mode == REPLACE:
            Xs, Ys = [X], [Y]
        else:
            Xs.append(X)
            Ys.append(Y)
        Xn, Yn = np.vstack(Xs), np.concatenate(Ys)
        w_hat = np.linalg.lstsq(Xn, Yn, rcond=None)[0]
        s2 = np.sum((Yn - Xn @ w_hat) ** 2) / (len(Yn) - d)
        errs.append(np.sum((w_hat - w_star) ** 2))
        sig2s.append(s2)
        if reestimate_sigma:
            scale = math.sqrt(s2)
    return np.array(errs), np.array(sig2s)


def test_matches_explicit_stacked_lstsq():
    for mode in (REPLACE, ACCUMULATE):
        for reest in (False, True):
            r = simulate(d=4, T=12, sigma=0.7, n_gens=15, n_seeds=1, mode=mode,
                         reestimate_sigma=reest, seed=123)
            err, s2 = _reference(4, 12, 0.7, 15, mode, reest, seed=123)
            np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-8, atol=1e-12)


def test_common_random_numbers_generation_1():
    """All four cases see the same real data, so generation-1 fits coincide."""
    runs = [simulate(5, 20, 1.0, 3, 50, m, re, seed=7) for m in (REPLACE, ACCUMULATE) for re in (False, True)]
    for r in runs[1:]:
        np.testing.assert_allclose(r.err[0], runs[0].err[0])
        np.testing.assert_allclose(r.sigma2[0], runs[0].sigma2[0])


def test_accumulation_is_average_of_batch_fits():
    """Section 3, Step 1: pooled OLS = (1/n) sum of per-batch OLS fits (fixed sigma)."""
    rng = np.random.default_rng(0)
    d, T, n = 3, 10, 5
    X = rng.standard_normal((T, d))
    Ys = [rng.standard_normal(T) for _ in range(n)]
    A = np.linalg.solve(X.T @ X, X.T)
    pooled = np.linalg.lstsq(np.vstack([X] * n), np.concatenate(Ys), rcond=None)[0]
    np.testing.assert_allclose(pooled, np.mean([A @ Y for Y in Ys], axis=0))


def test_digamma():
    gamma = 0.5772156649015329
    assert abs(digamma_half_integer(1) + gamma) < 1e-12
    assert abs(digamma_half_integer(5) - (-gamma + 1 + 1 / 2 + 1 / 3 + 1 / 4)) < 1e-12
    assert abs(digamma_half_integer(0.5) - (-gamma - 2 * math.log(2))) < 1e-12
    assert abs(digamma_half_integer(2.5) - (-gamma - 2 * math.log(2) + 2 + 2 / 3)) < 1e-12


def test_accumulate_theory_limit():
    big = theory_err_accumulate(np.array([10_000]), d=10, T=50, sigma=1.0)[0]
    assert abs(big / (10 / 39) - math.pi**2 / 6) < 1e-3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
