"""Exactly N rows per generation: fresh-only, mixed MLE, and mixed Method 2 (constant or growing anchor).

The simulator owns provenance; neither fitting routine receives row origins or
the mixture fraction. Stream IDs and summation order preserve the saved study.
"""
import numpy as np
from _shared.config import Budget
from .model import fit, sigmoid, prevalence_intercept, predictive_kl
from .method2 import fit_regularized, objective_gradient_hessian
from .metrics import metric_values
from ._schema import SCALARS

METHODS = ('fresh_only', 'mixed_unregularized', 'method2')
GROWING = 'method2_growing'     # optional fourth learner; pass methods=METHODS + (GROWING,)


def growing_strength(c, n):
    """Growing anchor lambda_n = (1 + n f^2)/f - 1 with f = fresh/batch (optimal for a Gaussian mean).

    The schedule uses the fresh fraction f, which a learner would not know in practice.
    """
    f = c.fresh / c.batch
    return (1 + n * f * f) / f - 1


def augment(X):
    return np.column_stack((X, np.ones(len(X))))


def simulate_logistic(c, strength, prevalence, seed, start, count, final_only=False, methods=METHODS):
    c.validate()
    if not np.isfinite(strength) or strength < 0 or not 0 < prevalence < 1:
        raise ValueError('invalid KL strength or prevalence')
    shape = (count, c.rounds + 1)
    result = {m: {k: np.full(shape, np.nan) for k in SCALARS} for m in methods}
    for m in methods:
        result[m]['parameters'] = np.empty(shape + (c.d + 1,))
    truth = np.r_[1.5, np.zeros(c.d - 1), prevalence_intercept(prevalence, 1.5)]
    for local, s in enumerate(range(start, start + count)):
        r0, ra, rr, rt, rp = [np.random.default_rng([seed, s, j]) for j in range(5)]
        Z0 = augment(r0.normal(size=(c.batch, c.d)))
        y0 = (r0.random(c.batch) < sigmoid(Z0 @ truth)).astype(float)
        initial = fit(Z0, np.ones(c.batch), y0, c.ridge).theta
        reference = augment(rr.normal(size=(c.reference_size, c.d)))
        test = augment(rt.normal(size=(c.test_size, c.d)))
        test_y = (rt.random(c.test_size) < sigmoid(test @ truth)).astype(float)
        state = {m: initial.copy() for m in methods}
        for n in range(c.rounds + 1):
            if not n:
                Z, real_y = Z0, y0
            else:
                Z = augment(ra.normal(size=(c.batch, c.d)))
                origin = np.zeros(c.batch, dtype=bool)
                origin[ra.permutation(c.batch)[:c.fresh]] = True
                real_y = (ra.random(c.batch) < sigmoid(Z @ truth)).astype(float)
                uniform = ra.random(c.batch)
                # A permutation of ALL N rows, retained for numerical continuity.
                indices = np.argsort(rp.random(c.batch), kind='stable')
            for m in methods:
                previous = state[m]
                r = result[m]
                if m == 'fresh_only':
                    fitted = fit(Z, np.ones(c.batch), real_y, c.ridge)
                    theta = fitted.theta
                    stats = dict(selected_count=c.batch, gradient_norm=fitted.gradient_norm)
                else:
                    stats = dict(selected_count=c.batch, fit_count=0, gradient_norm=np.nan)
                    if not n:
                        theta = initial.copy()
                    else:
                        y = (uniform < sigmoid(Z @ previous)).astype(float)
                        y[origin] = real_y[origin]
                        A, labels = Z[indices], y[indices]
                        if m in ('method2', GROWING):
                            lam = strength if m == 'method2' else growing_strength(c, n)
                            fitted = fit_regularized(A, np.ones(c.batch), labels, reference,
                                sigmoid(reference @ previous), lam, c.ridge, previous)
                            _, gradient, _ = objective_gradient_hessian(fitted.theta, A,
                                np.ones(c.batch), labels, reference, sigmoid(reference @ previous),
                                lam, c.ridge)
                            stats['update_value'] = lam
                        else:
                            fitted = fit(A, np.ones(c.batch), labels, c.ridge, previous)
                            gradient = A.T @ (sigmoid(A @ fitted.theta) - labels) / c.batch + c.ridge * fitted.theta
                        if np.max(np.abs(gradient)) > 1.1e-8:
                            raise AssertionError('objective stationarity failed')
                        theta = fitted.theta
                        stats.update(fit_count=1, gradient_norm=fitted.gradient_norm,
                            selected_real_share=float(origin[indices].mean()),
                            retained_real_fraction=float(origin[indices].sum() / c.fresh) if c.fresh else np.nan)
                    stats['step_kl'] = predictive_kl(reference @ previous, reference @ theta)
                    stats['anchor_kl'] = predictive_kl(reference @ initial, reference @ theta)
                state[m] = theta
                r['parameters'][local, n] = theta
                for key, value in stats.items():
                    r[key][local, n] = value
        for m in methods:
            for n in ([c.rounds] if final_only else range(c.rounds + 1)):
                for key, value in metric_values(result[m]['parameters'][local, n], test, truth, test_y).items():
                    result[m][key][local, n] = value
    for m in methods:
        np.testing.assert_allclose(result[m]['parameters'][:, 0], result['fresh_only']['parameters'][:, 0], atol=1e-13)
        np.testing.assert_array_equal(result[m]['selected_count'], c.batch)
    return result
