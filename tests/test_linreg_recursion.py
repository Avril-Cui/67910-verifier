"""Sanity checks for linreg_recursion.py. Run with `python -m tests.test_linreg_recursion` or pytest."""

import math

import numpy as np

from linear.linreg_recursion import (
    ACCUMULATE,
    NO_VERIFIER,
    ORACLE,
    RANDOM_DISCARD,
    REAL_FIT,
    REAL_POOL,
    REPLACE,
    REPLENISH,
    mixture_weights,
    digamma_half_integer,
    replenish_v_inf,
    simulate,
    theory_err_accumulate,
    theory_err_mixture,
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


def _reference_replenish(d, T, sigma, n_gens, weights, reestimate_sigma, seed):
    """Literal replenishment: keep every batch with its mixture weight, weighted lstsq."""
    alpha, beta, gamma = weights
    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    X = rng.standard_normal((1, T, d))[0]
    w_star = rng.standard_normal((1, d))[0]
    w_hat, scale = w_star, sigma
    Ys, omegas, errs, sig2s = [], [], [], []
    for n in range(1, n_gens + 1):
        Y = X @ w_hat + scale * rng.standard_normal((1, T))[0]
        if n == 1:
            Ys, omegas = [Y], [1.0]
        else:
            omegas = [beta * o for o in omegas] + [alpha]
            Ys.append(Y)
            Ys.append(X @ w_star + sigma * rng_real.standard_normal((1, T))[0])
            omegas.append(gamma)
        sw = np.sqrt(np.repeat(omegas, T))
        Xn, Yn = np.vstack([X] * len(Ys)), np.concatenate(Ys)
        w_hat = np.linalg.lstsq(sw[:, None] * Xn, sw * Yn, rcond=None)[0]
        wrss = sum(o * np.sum((Yb - X @ w_hat) ** 2) for o, Yb in zip(omegas, Ys))
        s2 = wrss / (T - d * sum(o**2 for o in omegas))
        errs.append(np.sum((w_hat - w_star) ** 2))
        sig2s.append(s2)
        if reestimate_sigma:
            scale = math.sqrt(s2)
    return np.array(errs), np.array(sig2s)


def test_replenish_matches_explicit_weighted_lstsq():
    for weights in ((0.4, 0.4, 0.2), (0.5, 0.2, 0.3)):
        for reest in (False, True):
            r = simulate(d=4, T=12, sigma=0.7, n_gens=12, n_seeds=1, mode=REPLENISH,
                         reestimate_sigma=reest, seed=123, weights=weights)
            err, s2 = _reference_replenish(4, 12, 0.7, 12, weights, reest, seed=123)
            np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-8, atol=1e-12)


def _reference_general(d, T, sigma, n_gens, mode, weights, verifier, k, reestimate_sigma, seed):
    """Literal version of everything: store accepted rows per batch, weighted lstsq."""
    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    rng_select = np.random.default_rng([seed, 2])
    X = rng.standard_normal((1, T, d))[0]
    w_star = rng.standard_normal((1, d))[0]
    w_hat, scale = w_star, sigma
    batches, errs, sig2s = [], [], []  # (X_b, Y_b, omega_b)
    for n in range(1, n_gens + 1):
        Y = X @ w_hat + scale * rng.standard_normal((1, T))[0]
        alpha, beta, gamma = (1.0, 0.0, 0.0) if n == 1 else mixture_weights(mode, n, weights)
        batches = [(Xb, Yb, beta * o) for Xb, Yb, o in batches]
        if alpha > 0:
            keep = np.arange(T)
            if n > 1 and verifier != NO_VERIFIER:
                if verifier == RANDOM_DISCARD:
                    score = rng_select.random((1, T))[0]
                else:
                    score = np.abs(Y - X @ w_star)
                keep = np.argpartition(score, k - 1)[:k]
            batches.append((X[keep], Y[keep], alpha))
        if gamma > 0:
            batches.append((X, X @ w_star + sigma * rng_real.standard_normal((1, T))[0], gamma))
        batches = [b for b in batches if b[2] > 0]
        sw = np.concatenate([np.full(len(Yb), np.sqrt(o)) for _, Yb, o in batches])
        Xn = np.vstack([Xb for Xb, _, _ in batches])
        Yn = np.concatenate([Yb for _, Yb, _ in batches])
        w_hat = np.linalg.lstsq(sw[:, None] * Xn, sw * Yn, rcond=None)[0]
        G = sum(o * Xb.T @ Xb for Xb, _, o in batches)
        Kmat = sum(o**2 * Xb.T @ Xb for Xb, _, o in batches)
        wrss = sum(o * np.sum((Yb - Xb @ w_hat) ** 2) for Xb, Yb, o in batches)
        dof = sum(o * len(Yb) for _, Yb, o in batches) - np.trace(np.linalg.solve(G, Kmat))
        s2 = wrss / dof
        errs.append(np.sum((w_hat - w_star) ** 2))
        sig2s.append(s2)
        if reestimate_sigma:
            scale = math.sqrt(s2)
    return np.array(errs), np.array(sig2s)


def test_verifiers_and_references_match_explicit_weighted_lstsq():
    d, T, sigma, N = 4, 15, 0.7, 10
    k = 9
    cases = [(m, v) for m in (REPLACE, ACCUMULATE, REPLENISH) for v in (NO_VERIFIER, RANDOM_DISCARD, ORACLE)]
    cases += [(REAL_FIT, NO_VERIFIER), (REAL_POOL, NO_VERIFIER)]
    for mode, verifier in cases:
        for reest in (False, True):
            r = simulate(d, T, sigma, N, 1, mode, reest, seed=11, weights=(0.5, 0.3, 0.2),
                         verifier=verifier, accept_rate=k / T)
            err, s2 = _reference_general(d, T, sigma, N, mode, (0.5, 0.3, 0.2), verifier, k, reest, seed=11)
            np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-7, atol=1e-12,
                                       err_msg=f"{mode}/{verifier}/{reest}")
            np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-7, atol=1e-12,
                                       err_msg=f"{mode}/{verifier}/{reest}")


def test_reference_levels():
    """Real-only fit never moves; real-only pooling uses replenishment's real batches."""
    fit = simulate(5, 20, 1.0, 6, 200, REAL_FIT, False, seed=3)
    np.testing.assert_allclose(fit.err, np.broadcast_to(fit.err[0], fit.err.shape))
    pool = simulate(5, 20, 1.0, 400, 2000, REAL_POOL, False, seed=3)
    # error / c ~ 1/n
    c = 5 / 14
    assert abs(pool.err[-1].mean() / c * 400 - 1) < 0.15


def test_replenish_theory():
    """Recursion reduces to Sections 2-3 and converges to v_inf for constant weights."""
    n = np.arange(1, 8)
    np.testing.assert_allclose(theory_err_mixture(n, 10, 50, 1.0, REPLACE) / (10 / 39), n)
    np.testing.assert_allclose(theory_err_mixture(n, 10, 50, 1.0, ACCUMULATE),
                               theory_err_accumulate(n, 10, 50, 1.0))
    far = theory_err_mixture(np.array([500]), 10, 50, 1.0, REPLENISH, (0.4, 0.4, 0.2))[0]
    assert abs(far / (10 / 39) - replenish_v_inf((0.4, 0.4, 0.2))) < 1e-10
    assert abs(replenish_v_inf((0.4, 0.4, 0.2)) - 5 / 9) < 1e-12  # doc: 0.56


def test_common_random_numbers_generation_1():
    """All six cases see the same real data, so generation-1 fits coincide."""
    runs = [simulate(5, 20, 1.0, 3, 50, m, re, seed=7)
            for m in (REPLACE, ACCUMULATE, REPLENISH) for re in (False, True)]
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
