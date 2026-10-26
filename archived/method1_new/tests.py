"""Independent numerical and hidden-provenance protocol checks."""
import numpy as np
from linear.method1 import select_batch
from method1_new.core import Config, MODES, METHODS, fit, select_pool, simulate


def test_greedy_matches_explicit_deletions():
    # Original selector refits each subset and recomputes every leave-one-out
    # fit, independently of the new selector's incremental rank-one updates.
    rng = np.random.default_rng(8)
    for size in (20, 100, 300):
        X = rng.normal(size=(size, 4))
        y = X @ np.ones(4) + rng.normal(size=size)
        ref = (np.zeros(4), 1., np.eye(4))
        for delta, tolerance, cap in ((.05, np.inf, 1.), (.2, np.log(1.25), 2.),
                                      (10., np.log(1.25), 1.)):
            a = select_pool(X, y, ref, delta, tolerance, cap)
            b = select_batch(X, y, ref, delta, 8, variance_tolerance=tolerance,
                             mean_relaxation_cap=cap)
            np.testing.assert_array_equal(a.mask, b.mask)
            np.testing.assert_allclose(a.D, b.D, rtol=1e-7, atol=1e-10)
            assert a.feasible == b.feasible and a.relaxed == b.relaxed


def test_selection_is_row_permutation_equivariant():
    rng = np.random.default_rng(10)
    X, y = rng.normal(size=(70, 4)), rng.normal(size=70)
    ref = (np.ones(4), 1., np.eye(4))
    permutation = rng.permutation(len(y))
    a = select_pool(X, y, ref, .1)
    b = select_pool(X[permutation], y[permutation], ref, .1)
    recovered = np.zeros(len(y), dtype=bool)
    recovered[permutation] = b.mask
    np.testing.assert_array_equal(a.mask, recovered)


def explicit_unfiltered(c, variant, mode, seed):
    rng = np.random.default_rng([seed, 0, 0])
    rr, ro = np.random.default_rng([seed, 0, 1]), np.random.default_rng([seed, 0, 2])
    X = rng.normal(size=(c.T, c.d))
    truth = rng.normal(size=c.d)
    ys = [X @ truth + rng.normal(size=c.T)]
    w, s2 = fit(X, ys[0])
    errors, variances = [np.sum((w-truth)**2)], [s2]
    for g in range(1, c.generations):
        mask = np.zeros(c.T, dtype=bool)
        mask[ro.permutation(c.T)[:int(round(c.real_fraction*c.T)) if mode == 'replenish' else 0]] = True
        noise = rng.normal(size=c.T)
        real = X @ truth + rr.normal(size=c.T)
        y = X @ w + (1. if variant == 'A' else np.sqrt(s2)) * noise
        y[mask] = real[mask]
        ys = [y] if mode == 'replace' else ys + [y]
        design = np.vstack([X] * len(ys))
        w = np.linalg.lstsq(design, np.concatenate(ys), rcond=None)[0]
        residual = np.concatenate(ys) - design @ w
        s2 = residual @ residual / (len(residual)-c.d)
        errors.append(np.sum((w-truth)**2))
        variances.append(s2)
    return errors, variances


def test_simulator_protocol_and_controls():
    c = Config(d=3, T=15, generations=7, trajectories=3)
    for variant in ('A', 'B'):
        for mode in MODES:
            out = simulate(c, variant, mode, .04, seed=31)
            err, var = explicit_unfiltered(c, variant, mode, 31)
            np.testing.assert_allclose(out['unfiltered']['error'][:, 0], err)
            np.testing.assert_allclose(out['unfiltered']['sigma2'][:, 0], var)
            np.testing.assert_array_equal(out['method1_new']['kept'], out['random']['kept'])
            for method in METHODS:
                r = out[method]
                np.testing.assert_array_equal(r['real_kept']+r['synthetic_kept'], r['kept'])
                expected = c.T * (np.arange(c.generations)+1) if mode != 'replace' else c.T
                np.testing.assert_array_equal(r['pool_size'][:, 0], np.broadcast_to(expected, (c.generations,)))
                np.testing.assert_allclose(r['rho_ref'], r['sigma2']/out['reference_sigma2'])
            if mode != 'replenish':
                np.testing.assert_array_equal(out['oracle_real']['error'], out['frozen_initial']['error'])
            else:
                np.testing.assert_array_equal(out['method1_new']['real_available'][:, 0],
                    c.T + np.arange(c.generations)*round(c.real_fraction*c.T))


def test_disabled_filter_and_seed_prefix():
    c = Config(d=3, T=15, generations=5, trajectories=2, variance_tolerance=np.inf)
    for mode in MODES:
        out = simulate(c, 'B', mode, 1e12, seed=15)
        for name in ('unfiltered', 'random'):
            np.testing.assert_array_equal(out['method1_new']['error'], out[name]['error'])
            np.testing.assert_array_equal(out['method1_new']['sigma2'], out[name]['sigma2'])
        one = simulate(Config(d=3, T=15, generations=5, trajectories=1, variance_tolerance=np.inf),
                       'B', mode, 1e12, seed=15, controls=False)
        np.testing.assert_array_equal(out['method1_new']['error'][:, 0], one['method1_new']['error'][:, 0])



def test_frozen_reference_and_constraint_reporting():
    import method1_new.core as core
    captured = []
    actual = core.select_pool
    def recording(X, y, ref, *args, **kwargs):
        captured.append((len(y), ref[0].copy(), ref[1], ref[2].copy()))
        return actual(X, y, ref, *args, **kwargs)
    core.select_pool = recording
    try:
        c = Config(d=3, T=15, generations=8, trajectories=1)
        result = core.simulate(c, 'B', 'replenish', .03, seed=48, controls=False)
    finally:
        core.select_pool = actual
    assert [r[0] for r in captured] == list(range(30, 121, 15))
    for _, w, s2, covariance in captured:
        np.testing.assert_array_equal(w, captured[0][1])
        assert s2 == captured[0][2]
        np.testing.assert_array_equal(covariance, captured[0][3])
    r = result['method1_new']
    assert np.all(r['delta_used'] <= .06*(1+1e-9))
    passed = r['feasible'].astype(bool)
    assert np.all(r['D'][passed] <= r['delta_used'][passed]*(1+1e-9))
    assert np.all(np.abs(np.log(r['rho_ref'][passed])) <= c.variance_tolerance*(1+1e-9))


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(f'ok {name}', flush=True)
