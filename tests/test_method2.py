"""Independent explicit augmented-design checks of Method 2."""
import numpy as np
from linear.linreg_recursion import simulate, MODES, REPLENISH, RANDOM_DISCARD
from tests.test_linreg_recursion import _reference_general


def test_method2_matches_explicit_augmented_lstsq():
    for mode in MODES:
        for reest in (False, True):
            for weights in ((.4, .4, .2), (0., 1., 0.), (.7, 0., .3)):
                r = simulate(3, 12, .7, 8, 1, mode, reest, seed=11, weights=weights,
                             candidate_size=25, verifier=RANDOM_DISCARD, k=8,
                             kl_lambda=2.3, reference_size=7, kl_variance=.8)
                err, s2 = _reference_general(3, 12, .7, 8, mode, weights,
                                            RANDOM_DISCARD, 8, reest, 11, candidate_size=25,
                                            kl_lambda=2.3, reference_size=7, kl_variance=.8)
                np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-8, atol=1e-12)
                np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-8, atol=1e-12)


def test_zero_lambda_and_frozen_anchor():
    for mode in MODES:
        for reest in (False, True):
            kw = dict(d=3, T=12, sigma=.7, n_gens=8, n_seeds=4, mode=mode,
                      reestimate_sigma=reest)
            base = simulate(**kw)
            zero = simulate(**kw, kl_lambda=0, reference_size=5)
            np.testing.assert_array_equal(base.err, zero.err)
            np.testing.assert_array_equal(base.sigma2, zero.sigma2)
            strong = simulate(**kw, kl_lambda=1e9)
            np.testing.assert_array_equal(base.err[0], strong.err[0])
            assert strong.drift.max() < 1e-14
            assert np.all(strong.reference_kl >= 0)
            assert np.all(strong.reference_kl[0] == 0)


def test_invalid_regularization_parameters():
    for args in ({'kl_lambda': -1}, {'kl_lambda': np.nan}, {'kl_lambda': np.inf},
                 {'reference_size': 0}, {'reference_size': 1.5}, {'reference_size': True},
                 {'kl_variance': 0}, {'kl_variance': np.inf}):
        with np.testing.assert_raises(ValueError):
            simulate(3, 12, 1, 3, 2, REPLENISH, False, **args)


def test_long_replacement_matches_explicit_lstsq():
    # In the original Variant B setup, regularized residuals feed back into
    # generation noise. Check even the rapidly growing trajectories directly.
    for strength in (.1, 1., 10.):
        r = simulate(10, 20, 1., 300, 1, 'replace', True, kl_lambda=strength)
        err, s2 = _reference_general(10, 20, 1., 300, 'replace', (.4, .4, .2),
                                     'none', 20, True, 0, kl_lambda=strength)
        np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-7, atol=1e-10)


def test_within_batch_matches_explicit_batches():
    # Unequal sizes, random selection, and zero source masses exercise the
    # distinction between pooling batch estimates and dividing pooled RSS.
    for mode in MODES:
        for reest in (False, True):
            for weights in ((.4, .4, .2), (0., 1., 0.), (.7, 0., .3)):
                kw = dict(candidate_size=25, kl_lambda=2.3, reference_size=7,
                          kl_variance=.8, variance_protocol="within_batch")
                r = simulate(3, 12, .7, 8, 1, mode, reest, seed=11, weights=weights,
                             verifier=RANDOM_DISCARD, k=8, **kw)
                err, s2 = _reference_general(3, 12, .7, 8, mode, weights,
                                            RANDOM_DISCARD, 8, reest, 11, **kw)
                np.testing.assert_allclose(r.err[:, 0], err, rtol=1e-8, atol=1e-12)
                np.testing.assert_allclose(r.sigma2[:, 0], s2, rtol=1e-8, atol=1e-12)


def test_within_batch_separates_noise_and_mean():
    for mode in MODES:
        kw = dict(d=3, T=12, sigma=.7, n_gens=30, n_seeds=50, mode=mode)
        for reest in (False, True):
            base = simulate(**kw, reestimate_sigma=reest, variance_protocol="within_batch")
            anchored = simulate(**kw, reestimate_sigma=reest, kl_lambda=1.,
                                variance_protocol="within_batch")
            np.testing.assert_allclose(base.sigma2, anchored.sigma2, rtol=1e-12, atol=1e-14)
            assert not np.allclose(base.err[-1], anchored.err[-1])
        old_a = simulate(**kw, reestimate_sigma=False, kl_lambda=1.)
        np.testing.assert_array_equal(old_a.err, simulate(**kw, reestimate_sigma=False,
                                      kl_lambda=1., variance_protocol="within_batch").err)
    for protocol, verifier in (("unknown", "none"), ("within_batch", "oracle")):
        with np.testing.assert_raises(ValueError):
            simulate(3, 12, 1., 3, 2, REPLENISH, True,
                     variance_protocol=protocol, verifier=verifier)


if __name__ == '__main__':
    test_method2_matches_explicit_augmented_lstsq()
    test_zero_lambda_and_frozen_anchor()
    test_invalid_regularization_parameters()
    test_long_replacement_matches_explicit_lstsq()
    test_within_batch_matches_explicit_batches()
    test_within_batch_separates_noise_and_mean()
    print('Method 2 checks passed')
