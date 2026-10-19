"""Checks of Method 1 (docs/method_1.md, Section 5.7)."""
from linear.linreg_recursion import simulate, MODES
import numpy as np
from linear.method1 import (REFERENCES, STATISTICS, Rest, divergence, delta_for_quantile, select_batch,
                            simulate_method1, mixture_var_ratios, r_min, _drop_one_divergences,
                            _batch_divergence)


def _forward_kl(delta, s2, s0_sq):
    return .5 * (s0_sq / s2 - 1 + np.log(s2 / s0_sq) + delta / s2)


def test_divergence_properties():
    rng = np.random.default_rng(0)
    w_ref, sigma_x = rng.standard_normal(3), np.eye(3)
    assert divergence(w_ref, 2., w_ref, 2., sigma_x)[0] == 0
    assert divergence(w_ref + .1, 2., w_ref, 2., sigma_x)[0] > 0
    assert divergence(w_ref, 2.2, w_ref, 2., sigma_x)[0] > 0
    for r in (.3, 1.7, 4.):
        assert np.isclose(divergence(w_ref, 2 * r, w_ref, 2., sigma_x)[0],
                          divergence(w_ref, 2 / r, w_ref, 2., sigma_x)[0])
    w = w_ref + np.array([.5, 0, 0])
    s2 = np.linspace(.5, 5, 9001)
    D = divergence(np.broadcast_to(w, (len(s2), 3)), s2, w_ref, 2., sigma_x)[0]
    assert np.isclose(s2[np.argmin(D)], 2., atol=1e-3)
    assert np.isclose(s2[np.argmin(_forward_kl(.25, s2, 2.))], 2.25, atol=1e-3)


def test_leave_one_out_matches_refit():
    rng = np.random.default_rng(1)
    X, y = rng.standard_normal((20, 4)), rng.standard_normal(20)
    ref = (rng.standard_normal(4), 1.3, np.cov(rng.standard_normal((50, 4)).T))
    for statistic in STATISTICS:
        fast = _drop_one_divergences(X, y, ref, statistic)
        slow = [_batch_divergence(np.delete(X, i, 0), np.delete(y, i), ref, statistic)[0] for i in range(20)]
        np.testing.assert_allclose(fast, slow, rtol=1e-9)


def test_selection_meets_threshold_or_keeps_best():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((30, 4))
    y = X @ np.ones(4) + rng.standard_normal(30)
    y[:5] += 4
    ref = (np.ones(4), 1., X.T @ X / 30)
    full = _batch_divergence(X, y, ref, 'decoupled')[0]
    loose = select_batch(X, y, ref, full / 3, n_min=8)
    assert loose.feasible and loose.D <= full / 3 and set(np.flatnonzero(~loose.mask)) <= set(range(5))
    strict = select_batch(X, y, ref, full / 30, n_min=8)
    assert strict.feasible and strict.mask.sum() >= 8 and not strict.mask[:5].any()
    hopeless = select_batch(X, y, ref, 0., n_min=8)
    assert not hopeless.feasible and hopeless.D <= full


def test_reference_model_batches_trimmed_at_rate_one_minus_q():
    d, M, q, n = 4, 20, .3, 4000
    rng = np.random.default_rng(3)
    delta = delta_for_quantile(q, d, M, n_draws=200000)
    trimmed = 0
    for _ in range(n):
        X = rng.standard_normal((M, d))
        w_ref, rss = np.linalg.lstsq(X, rng.standard_normal(M), rcond=None)[:2]
        s0_sq = rss[0] / (M - d)
        y = X @ w_ref + np.sqrt(s0_sq) * rng.standard_normal(M)
        trimmed += _batch_divergence(X, y, (w_ref, s0_sq, X.T @ X / M), 'decoupled')[0] > delta
    assert abs(trimmed / n - (1 - q)) < .03


def test_unfiltered_matches_simulate():
    for mode in MODES:
        for reest in (False, True):
            expected = simulate(4, 14, .7, 6, 5, mode, reest, seed=4)
            for reference in REFERENCES:
                for statistic in STATISTICS:
                    r = simulate_method1(4, 14, .7, 6, 5, mode, reest, seed=4,
                                         reference=reference, statistic=statistic)
                    np.testing.assert_allclose(r.err, expected.err, rtol=1e-8)
                    np.testing.assert_allclose(r.sigma2, expected.sigma2, rtol=1e-8)


def test_reference_pools_real_batches():
    d, T, N, S = 3, 10, 5, 4
    for mode in ('replace', 'accumulate'):
        a, b = (simulate_method1(d, T, 1., N, S, mode, False, delta=.05, seed=5, reference=ref)
                for ref in REFERENCES)
        np.testing.assert_array_equal(a.err, b.err)
    r = simulate_method1(d, T, 1., N, S, 'replenish', False, delta=.05, seed=5)
    rng, rng_real = np.random.default_rng(5), np.random.default_rng([5, 1])
    X, w_star = rng.standard_normal((S, T, d)), rng.standard_normal((S, d))
    batches = [np.einsum('std,sd->st', X, w_star) + rng.standard_normal((S, T))]
    for n in range(1, N):
        batches.append(np.einsum('std,sd->st', X, w_star) + rng_real.standard_normal((S, T)))
        for s in range(S):
            w_pool = np.linalg.lstsq(np.vstack([X[s]] * len(batches)),
                                     np.concatenate([y[s] for y in batches]), rcond=None)[0]
            assert np.isclose(r.real_err[n, s], np.sum((w_pool - w_star[s]) ** 2))


def _explicit_rho(blocks, s0_sq):
    """Weighted least squares on stacked (X, y, per-row weight) blocks, refitted from scratch."""
    X = np.vstack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    w = np.concatenate([np.full(len(b[1]), b[2]) for b in blocks])
    coef = np.linalg.lstsq(np.sqrt(w)[:, None] * X, np.sqrt(w) * y, rcond=None)[0]
    rss = w @ (y - X @ coef) ** 2
    G = sum(b[2] * b[0].T @ b[0] for b in blocks)
    K = sum(b[2] ** 2 * b[0].T @ b[0] for b in blocks)
    return rss / (w.sum() - np.trace(np.linalg.solve(G, K))) / s0_sq


def test_mixture_var_ratios_match_refit():
    rng = np.random.default_rng(7)
    d, s0_sq = 3, 1.4
    hist = (rng.standard_normal((25, d)), rng.standard_normal(25), .03)
    real = (rng.standard_normal((12, d)), rng.standard_normal(12), .2 / 12)
    X, y = rng.standard_normal((10, d)), rng.standard_normal(10)
    for rest_blocks, share in (([(hist[0], hist[1], 1.)], None), ([hist, real], .4)):
        gram = sum(wt * np.column_stack([A, b]).T @ np.column_stack([A, b]) for A, b, wt in rest_blocks)
        K = sum(wt ** 2 * A.T @ A for A, _, wt in rest_blocks)
        mass = sum(wt * len(b) for _, b, wt in rest_blocks)
        full, drops = mixture_var_ratios(X, y, Rest(gram, K, mass, share), s0_sq)
        weight = lambda k: 1. if share is None else share / k
        assert np.isclose(full, _explicit_rho(rest_blocks + [(X, y, weight(10))], s0_sq))
        for i in range(10):
            batch = (np.delete(X, i, 0), np.delete(y, i), weight(9))
            assert np.isclose(drops[i], _explicit_rho(rest_blocks + [batch], s0_sq))


def test_mixture_check():
    for mode in MODES:
        kw = dict(d=4, T=14, sigma=1., n_gens=6, n_seeds=5, mode=mode, reestimate_sigma=True, delta=.05, seed=8)
        batch = simulate_method1(**kw, variance_check='batch')
        mixture = simulate_method1(**kw, variance_check='mixture')
        if mode == 'replace':
            np.testing.assert_array_equal(mixture.kept, batch.kept)
            np.testing.assert_array_equal(mixture.err, batch.err)
        else:
            np.testing.assert_allclose(mixture.mix_var_ratio[1:], (mixture.sigma2 / mixture.s0_sq)[1:], rtol=1e-6)
    delta = .1
    r = simulate_method1(10, 20, 1., 10, 20, 'accumulate', True, delta=delta, seed=9, variance_check='mixture')
    ok = r.feasible[1:]
    assert (r.D_selected[1:][ok] <= delta + 1e-12).all()
    assert (r.mix_var_ratio[1:][ok] >= r_min(delta) - 1e-12).all()


def test_matched_counts():
    counts = np.random.default_rng(6).integers(8, 15, size=(5, 4)).astype(float)
    counts[0] = np.nan
    for mode in MODES:
        r = simulate_method1(3, 14, 1., 5, 4, mode, True, seed=6, matched_counts=counts)
        np.testing.assert_array_equal(r.kept[1:], counts[1:])


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'ok  {name}')
