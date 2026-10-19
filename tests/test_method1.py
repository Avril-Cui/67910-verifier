"""Checks of Method 1 (docs/method_1.md, Section 5.7)."""
from linear.linreg_recursion import simulate, MODES
import numpy as np
from linear.method1 import (REFERENCES, STATISTICS, Rest, divergence, delta_for_quantile, select_batch,
                            simulate_method1, mixture_var_ratios, r_min, _drop_one_divergences,
                            _batch_divergence, constraint_score, VARIANCE_CHECKS)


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
                    for check in VARIANCE_CHECKS:
                        r = simulate_method1(4, 14, .7, 6, 5, mode, reest, seed=4,
                                             reference=reference, statistic=statistic,
                                             variance_check=check, variance_tolerance=np.inf)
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
        rest = Rest(gram, K, mass, share)
        full, drops = mixture_var_ratios(X, y, rest, s0_sq)
        ref = (np.ones(d), s0_sq, np.eye(d))
        mean_scores, ratios = _drop_one_divergences(X, y, ref, 'mean', rest, return_ratio=True)
        fast_scores = constraint_score(mean_scores, ratios, .2, .3)
        weight = lambda k: 1. if share is None else share / k
        assert np.isclose(full, _explicit_rho(rest_blocks + [(X, y, weight(10))], s0_sq))
        for i in range(10):
            batch = (np.delete(X, i, 0), np.delete(y, i), weight(9))
            rho = _explicit_rho(rest_blocks + [batch], s0_sq)
            assert np.isclose(drops[i], rho)
            coef = np.linalg.lstsq(batch[0], batch[1], rcond=None)[0]
            mean_score = np.sum((coef - ref[0]) ** 2) / (2 * s0_sq)
            np.testing.assert_allclose(fast_scores[i], max(mean_score / .2, abs(np.log(rho)) / .3))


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


def test_mean_score_ignores_batch_variance_and_has_its_own_null():
    ref = (np.zeros(2), 1.7, np.eye(2))
    for s2 in (.01, 1., 100.):
        assert np.isclose(divergence(np.ones(2), s2, *ref, 'mean')[0], 1 / 1.7)
    d, M, q = 3, 16, .3
    threshold = delta_for_quantile(q, d, M, 'mean', n_draws=200000)
    rng = np.random.default_rng(20)
    X = rng.standard_normal((M, d))
    y = rng.standard_normal((5000, M))
    w = np.linalg.lstsq(X, y.T, rcond=None)[0].T
    D = divergence(w, np.ones(5000), np.zeros(d), 1., X.T @ X / M, 'mean')[0]
    assert abs(np.mean(D <= threshold) - q) < .025


def test_separate_constraint_can_remove_low_residual_rows():
    X = np.ones((8, 1))
    y = np.array([0., 0., 0., 0., -1., 1., -2., 2.])
    ref = (np.zeros(1), 4., np.ones((1, 1)))
    result = select_batch(X, y, ref, .01, 3, 'mean', variance_tolerance=.25)
    assert result.feasible
    assert result.mask.sum() == 4
    assert not result.mask[:4].any()
    D, _, rho = _batch_divergence(X[result.mask], y[result.mask], ref, 'mean')
    assert D <= .01 and abs(np.log(rho)) <= .25


def test_separate_infeasibility_is_never_reported_as_success():
    X = np.ones((8, 1))
    y = np.array([0., 0., 0., 0., -1., 1., -2., 2.])
    ref = (np.zeros(1), 100., np.ones((1, 1)))
    for policy in ('best', 'keep_min'):
        result = select_batch(X, y, ref, .01, 3, 'mean', policy, variance_tolerance=.01)
        assert not result.feasible
        assert abs(np.log(_batch_divergence(X[result.mask], y[result.mask], ref, 'mean')[2])) > .01
    try:
        select_batch(X, y, ref, .01, 3, 'mean', 'raise', variance_tolerance=.01)
    except ValueError as exc:
        assert 'No feasible subset' in str(exc)
    else:
        raise AssertionError('strict infeasibility must raise')
    assert constraint_score(1., 1., np.inf, np.inf) == 0
    assert constraint_score(.01, .5, .1, .1) > 1
    assert constraint_score(.1, 1., .1, .1) == 1
    assert constraint_score(0., 0., .1, np.inf) == 0  # A ignores residual variance.


def test_variant_a_is_mean_only_regardless_of_variance_tolerance():
    for mode in MODES:
        kw = dict(d=3, T=12, sigma=1., n_gens=5, n_seeds=5, mode=mode,
                  reestimate_sigma=False, delta=.08, seed=21)
        tight = simulate_method1(**kw, variance_tolerance=0.)
        loose = simulate_method1(**kw, variance_tolerance=np.inf)
        np.testing.assert_array_equal(tight.err, loose.err)
        np.testing.assert_array_equal(tight.kept, loose.kept)
        np.testing.assert_allclose(tight.D_selected[1:], tight.delta_ratio[1:] / 2)
        assert tight.variance_feasible.all()


def test_variant_b_both_constraints_use_actual_next_mixture():
    for mode in MODES:
        r = simulate_method1(3, 12, 1., 6, 12, mode, True, delta=.2,
                             variance_tolerance=.4, seed=22)
        np.testing.assert_allclose(r.mix_var_ratio, r.sigma2 / r.s0_sq)
        np.testing.assert_allclose(r.D_selected[1:], r.delta_ratio[1:] / 2)
        mean_ok = r.D_selected[1:] <= .2
        var_ok = np.abs(np.log(r.sigma2[1:] / r.s0_sq[1:])) <= .4 + 1e-10
        np.testing.assert_array_equal(r.feasible[1:], mean_ok & var_ok)
        assert r.feasible[1:].any()
        assert np.all(r.constraint_violation[1:][r.feasible[1:]] <= 1 + 1e-8)


def test_validation_selection_requires_fidelity_and_uses_no_test_error():
    from run_method1 import choose_setting
    def row(q, val_error, eligible, failures, test_error):
        return dict(q=q, validation_error=val_error, validation_eligible=eligible,
                    validation_infeasible=failures, validation_worst_median_log_ratio=.1,
                    variance_tolerance=.2, error=test_error)
    bad = row(.02, .01, 0, .5, .01)
    good = row(.5, .8, 1, .02, 10.)
    other = row(.9, 1., 1, .01, .1)
    assert choose_setting([bad, good, other], True) is good
    assert choose_setting([bad, good, other], False) is bad
    fallback = row(.1, .5, 0, .1, 0.)
    assert choose_setting([bad, fallback], True) is fallback
    assert not choose_setting([bad, fallback], True)['validation_eligible']


def test_predictive_kl_uses_variant_a_generator_variance():
    from types import SimpleNamespace
    from run_method1 import predictive_kl
    r = SimpleNamespace(reestimate_sigma=False, err=np.array([[1., 2.]]),
                        sigma2=np.array([[.01, 100.]]))
    np.testing.assert_allclose(predictive_kl(r, 2.), np.array([1., 2.]) / 8)


def test_adaptive_mean_threshold_rescues_only_within_cap():
    X, y = np.ones((4, 1)), np.array([-1., -1., 1., 1.])
    ref = (np.ones(1), 1., np.ones((1, 1)))
    kw = dict(delta=.1, n_min=3, statistic='mean', variance_tolerance=np.log(1.5))
    fixed = select_batch(X, y, ref, **kw)
    too_small = select_batch(X, y, ref, **kw, mean_relaxation_cap=2.)
    rescued = select_batch(X, y, ref, **kw, mean_relaxation_cap=3., on_infeasible='raise')
    assert not fixed.feasible and not too_small.feasible
    assert not too_small.relaxed and too_small.delta_used == .1
    assert rescued.feasible and rescued.relaxed
    assert np.isclose(rescued.D, 2 / 9)
    assert np.isclose(rescued.delta_used, rescued.D)
    assert rescued.delta_used <= 3 * .1
    assert abs(np.log(_batch_divergence(X[rescued.mask], y[rescued.mask], ref, 'mean')[2])) <= np.log(1.5)
    # A successful original search takes precedence over any adaptive choice.
    loose = dict(kw, delta=.6)
    a = select_batch(X, y, ref, **loose)
    b = select_batch(X, y, ref, **loose, mean_relaxation_cap=4.)
    np.testing.assert_array_equal(a.mask, b.mask)
    assert not b.relaxed and b.delta_used == .6


def test_adaptive_mean_threshold_never_relaxes_variance():
    X, y = np.ones((4, 1)), np.array([-1., -1., 1., 1.])
    ref = (np.ones(1), 100., np.ones((1, 1)))
    result = select_batch(X, y, ref, .1, 3, 'mean', variance_tolerance=.1, mean_relaxation_cap=100.)
    assert not result.feasible and not result.relaxed and result.delta_used == .1
    try:
        select_batch(X, y, ref, .1, 3, 'mean', 'raise', variance_tolerance=.1, mean_relaxation_cap=100.)
    except ValueError:
        pass
    else:
        raise AssertionError('variance failure must still raise after adaptation')


def test_adaptive_simulation_records_original_and_effective_constraints():
    rescued = 0
    for mode in MODES:
        r = simulate_method1(3, 12, 1., 7, 16, mode, True, delta=.05, variance_tolerance=.3,
                             mean_relaxation_cap=4., seed=23)
        np.testing.assert_array_equal(r.base_feasible[1:], r.mean_feasible[1:] & r.variance_feasible[1:])
        effective = (r.D_selected[1:] <= r.mean_threshold_used[1:]) & r.variance_feasible[1:]
        np.testing.assert_array_equal(r.feasible[1:], effective)
        assert np.all(r.mean_threshold_used[1:] <= .2 + 1e-10)
        assert r.variance_feasible[r.relaxed].all()
        assert not r.base_feasible[r.relaxed].any()
        assert r.feasible[r.relaxed].all()
        np.testing.assert_allclose(r.mean_threshold_used[r.relaxed], r.D_selected[r.relaxed])
        rescued += r.relaxed.sum()
        # A continues using only the original mean threshold.
        kw = dict(d=3, T=12, sigma=1., n_gens=5, n_seeds=4, mode=mode,
                  reestimate_sigma=False, delta=.05, seed=23)
        a, b = simulate_method1(**kw), simulate_method1(**kw, mean_relaxation_cap=4.)
        np.testing.assert_array_equal(a.err, b.err)
        assert not b.relaxed.any()
    assert rescued > 0


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'ok  {name}')
