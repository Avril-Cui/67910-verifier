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
    for weights in ((0.4, 0.4, 0.2), (0.5, 0.2, 0.3), (1.0, 0.0, 0.0), (0.6, 0.0, 0.4)):
        for reest in (False, True):
            r = simulate(d=4, T=12, sigma=0.7, n_gens=12, n_seeds=1, mode=REPLENISH,
                         reestimate_sigma=reest, seed=123, weights=weights)
            err, s2 = _reference_replenish(4, 12, 0.7, 12, weights, reest, seed=123)
            np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-8, atol=1e-12)
            np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-8, atol=1e-12)


def _reference_general(d, T, sigma, n_gens, mode, weights, verifier, k, reestimate_sigma, seed,
                       initial_size=None, candidate_size=None, oracle_threshold=np.inf,
                       kl_lambda=0.0, reference_size=100, kl_variance=1.0,
                       variance_protocol="mixture_residual"):
    """Literal version of everything: store accepted rows per batch, weighted lstsq."""
    rng = np.random.default_rng(seed)
    rng_real = np.random.default_rng([seed, 1])
    rng_select = np.random.default_rng([seed, 2])
    N0 = T if initial_size is None else initial_size
    M = T if candidate_size is None else candidate_size
    X_real = rng.standard_normal((1, N0, d))[0]
    w_star = rng.standard_normal((1, d))[0]
    X_candidates = (X_real if M == N0 else
                    np.random.default_rng([seed, 3]).standard_normal((1, M, d))[0])
    Xref = np.random.default_rng([seed, 4]).standard_normal((1, reference_size, d))[0]
    w_hat, scale = w_star, sigma
    batches, errs, sig2s = [], [], []  # (X_b, Y_b, omega_b)
    for n in range(1, n_gens + 1):
        X = X_real if n == 1 else X_candidates
        size = len(X)
        Y = X @ w_hat + scale * rng.standard_normal((1, size))[0]
        alpha, beta, gamma = (1.0, 0.0, 0.0) if n == 1 else mixture_weights(mode, n, weights)
        if n == 1:
            original_Y = Y
        if mode == REPLENISH and n > 1:
            beta /= sum(o * len(Yb) for _, Yb, o in batches)
            alpha /= (M if verifier == NO_VERIFIER else k)
            gamma /= N0
        batches = [(Xb, Yb, beta * o) for Xb, Yb, o in batches]
        if alpha > 0:
            keep = np.arange(size)
            if n > 1 and verifier != NO_VERIFIER:
                eligible = np.ones(size, dtype=bool)
                if verifier == ORACLE:
                    eligible = np.abs(Y - X @ w_star) <= oracle_threshold
                assert eligible.sum() >= k
                priorities = rng_select.random((1, size))[0]
                # Full sort is independent of the simulator's partition implementation.
                keep = np.flatnonzero(eligible)
                keep = keep[np.argsort(priorities[keep])[:k]]
            batches.append((X, original_Y, alpha) if n == 1 else (X[keep], Y[keep], alpha))
        if gamma > 0:
            batches.append((X_real, X_real @ w_star + sigma * rng_real.standard_normal((1, N0))[0], gamma))
        batches = [b for b in batches if b[2] > 0]
        sw = np.concatenate([np.full(len(Yb), np.sqrt(o)) for _, Yb, o in batches])
        Xn = np.vstack([Xb for Xb, _, _ in batches])
        Yn = np.concatenate([Yb for _, Yb, _ in batches])
        if n == 1 or kl_lambda == 0:
            w_hat = np.linalg.lstsq(sw[:, None] * Xn, sw * Yn, rcond=None)[0]
            if n == 1:
                anchor = w_hat.copy()
        else:
            weight = np.sqrt(kl_lambda / kl_variance * np.sum(sw**2) / len(Xref))
            design = np.vstack([sw[:, None] * Xn, weight * Xref])
            targets = np.concatenate([sw * Yn, weight * (Xref @ anchor)])
            w_hat = np.linalg.lstsq(design, targets, rcond=None)[0]
        G = sum(o * Xb.T @ Xb for Xb, _, o in batches)
        Kmat = sum(o**2 * Xb.T @ Xb for Xb, _, o in batches)
        wrss = sum(o * np.sum((Yb - Xb @ w_hat) ** 2) for Xb, Yb, o in batches)
        dof = sum(o * len(Yb) for _, Yb, o in batches) - np.trace(np.linalg.solve(G, Kmat))
        s2 = wrss / dof
        if variance_protocol == "within_batch":
            batch_variances = [np.sum((Yb - Xb @ np.linalg.lstsq(Xb, Yb, rcond=None)[0])**2)
                               / (len(Yb) - d) for Xb, Yb, _ in batches]
            masses = [o * len(Yb) for _, Yb, o in batches]
            s2 = np.dot(masses, batch_variances) / sum(masses)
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
                         verifier=verifier, accept_rate=k / T, oracle_threshold=np.inf)
            err, s2 = _reference_general(d, T, sigma, N, mode, (0.5, 0.3, 0.2), verifier, k, reest, seed=11)
            np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-7, atol=1e-12,
                                       err_msg=f"{mode}/{verifier}/{reest}")
            np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-7, atol=1e-12,
                                       err_msg=f"{mode}/{verifier}/{reest}")


def test_reference_levels():
    """Frozen fit and pooling on the same real batches supplied to replenishment."""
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
    assert abs(replenish_v_inf((0.4, 0.4, 0.2)) - 5 / 9) < 1e-12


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


def test_unequal_sizes_match_explicit_weighted_lstsq():
    for N0, M in ((12, 300), (40, 20)):
        for mode in (REPLACE, ACCUMULATE, REPLENISH, REAL_FIT, REAL_POOL):
            for reest in (False, True):
                for verifier in (NO_VERIFIER, RANDOM_DISCARD, ORACLE):
                    threshold = 0.3 if M == 300 else np.inf
                    result = simulate(3, 12, 0.7, 8, 1, mode, reest, seed=11,
                                      initial_size=N0, candidate_size=M, k=8,
                                      verifier=verifier, oracle_threshold=threshold)
                    err, s2 = _reference_general(3, 12, 0.7, 8, mode, (0.4, 0.4, 0.2),
                                                 verifier, 8, reest, seed=11,
                                                 initial_size=N0, candidate_size=M,
                                                 oracle_threshold=threshold)
                    np.testing.assert_allclose(result.err[:, 0], err, rtol=1e-7, atol=1e-12)
                    np.testing.assert_allclose(result.sigma2[:, 0], s2, rtol=1e-7, atol=1e-12)


def test_oracle_uniform_selection_and_threshold():
    from linear.verifiers import oracle_eligible, uniform_mask
    errors = np.tile([0.0, 0.05, 0.1, 0.1001, -0.1], (10000, 1))
    eligible = oracle_eligible(errors, 0.1)
    mask = uniform_mask(eligible, 2, np.random.default_rng(0))
    assert np.all(mask.sum(axis=1) == 2)
    assert not mask[:, 3].any()
    # Equal probability for all passing labels, including boundary errors.
    assert np.all(np.abs(mask[:, [0, 1, 2, 4]].mean(axis=0) - 0.5) < 0.025)
    np.testing.assert_array_equal(mask, uniform_mask(eligible, 2, np.random.default_rng(0)))
    for mode in MODES_FOR_TEST:
        for reest in (False, True):
            with np.testing.assert_raises_regex(ValueError, "generation 2.*only 0 eligible"):
                simulate(3, 12, 1.0, 2, 2, mode, reest, verifier=ORACLE,
                         k=5, oracle_threshold=0.0)
    with np.testing.assert_raises_regex(ValueError, "only 2 eligible"):
        uniform_mask(np.array([[True, False, True]]), 3, np.random.default_rng(0))
    for tau in (-1, np.nan):
        with np.testing.assert_raises(ValueError):
            oracle_eligible(errors, tau)


MODES_FOR_TEST = (REPLACE, ACCUMULATE, REPLENISH)


def test_initial_fit_independent_of_candidate_budget_and_noise_variant():
    runs = [simulate(3, 12, 1.0, 3, 5, mode, reest, seed=7,
                     initial_size=12, candidate_size=M, verifier=RANDOM_DISCARD, k=8)
            for M in (12, 50, 100) for mode in MODES_FOR_TEST for reest in (False, True)]
    for result in runs[1:]:
        np.testing.assert_array_equal(result.err[0], runs[0].err[0])
        np.testing.assert_array_equal(result.sigma2[0], runs[0].sigma2[0])
    # With all candidates eligible, oracle is exactly the matched random control.
    for reest in (False, True):
        kwargs = dict(d=3, T=12, sigma=1.0, n_gens=5, n_seeds=4,
                      mode=REPLACE, reestimate_sigma=reest, candidate_size=50, k=8)
        oracle = simulate(**kwargs, verifier=ORACLE, oracle_threshold=np.inf)
        random = simulate(**kwargs, verifier=RANDOM_DISCARD)
        np.testing.assert_array_equal(oracle.err, random.err)
        np.testing.assert_array_equal(oracle.sigma2, random.sigma2)


def test_retained_only_data_preserves_fit_and_noise():
    for reest in (False, True):
        r = simulate(4, 15, 0.7, 30, 20, REPLENISH, reest,
                     weights=(0.0, 1.0, 0.0), candidate_size=50, k=8)
        np.testing.assert_allclose(r.err, np.broadcast_to(r.err[0], r.err.shape), atol=1e-12)
        np.testing.assert_allclose(r.sigma2, np.broadcast_to(r.sigma2[0], r.sigma2.shape), atol=1e-12)


def test_new_real_batch_is_independent_of_initial_labels():
    for reest in (False, True):
        r = simulate(4, 15, .7, 5, 20, REPLENISH, reest, weights=(0., 0., 1.))
        assert not np.array_equal(r.err[0], r.err[1])
        one = simulate(4, 15, .7, 5, 1, REPLENISH, reest, weights=(0., 0., 1.))
        err, s2 = _reference_general(4, 15, .7, 5, REPLENISH,
                                    (0., 0., 1.), NO_VERIFIER, 15, reest, 0)
        np.testing.assert_allclose(one.err[:, 0], err, atol=1e-12)
        np.testing.assert_allclose(one.sigma2[:, 0], s2, atol=1e-12)


def test_fresh_real_replenishment_matches_population_theory():
    n = np.arange(1, 11)
    r = simulate(4, 20, 1.0, 10, 5000, REPLENISH, False, seed=23)
    theory = theory_err_mixture(n, 4, 20, 1.0, REPLENISH)
    se = r.err.std(axis=1, ddof=1) / np.sqrt(5000)
    assert np.max(np.abs(r.err.mean(axis=1) - theory) / se) < 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
