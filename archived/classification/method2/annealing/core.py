"""Arrival-only updates; learner receives no row origins or mixture fraction."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, sigmoid, evaluate, predictive_kl, prevalence_intercept
from classification.simulation import augment
from classification.method2.model import fit_regularized, objective_gradient_hessian

RISK_METRICS = ('cross_entropy', 'excess_ce', 'sampled_cross_entropy', 'accuracy',
                'brier', 'prevalence', 'predictive_entropy', 'minority_recall', 'parameter_norm')


@dataclass(frozen=True)
class Update:
    kind: str
    initial: float
    exponent: float = 0.
    scale: float = 20.

    def validate(self):
        if (self.kind not in ('kl', 'gradient') or not np.isfinite(self.initial)
                or self.initial <= 0 or self.exponent not in (0., .6, .8)
                or not np.isfinite(self.scale) or self.scale <= 0):
            raise ValueError('invalid update schedule')

    def value(self, generation):
        """Generation 1 is initial training; first recursive update is n=2."""
        if generation < 2:
            raise ValueError('no recursive update before generation 2')
        factor = (1+(generation-2)/self.scale)**self.exponent
        return (1+self.initial)*factor-1 if self.kind == 'kl' else self.initial/factor


def update(previous, Z, y, R, rule, generation, ridge):
    """The complete learner interface: observed arrivals and unlabeled reference."""
    value = rule.value(generation)
    if rule.kind == 'kl':
        fitted = fit_regularized(Z, np.ones(len(y)), y, R, sigmoid(R@previous),
                                 value, ridge, previous)
        return fitted.theta, value, fitted.gradient_norm
    gradient = Z.T@(sigmoid(Z@previous)-y)/len(y) + ridge*previous
    return previous-value*gradient, value, np.nan


def environment(c, seed, s):
    """Simulator-only state, using the original experiment's random streams."""
    rx, ry, ro, _, rr, rt, rv = [np.random.default_rng([seed, s, j]) for j in range(7)]
    Z0 = augment(rx.normal(size=(c.batch_size, c.d)))
    direction = rx.normal(size=c.d)
    truth = np.r_[1.5*direction/np.linalg.norm(direction), prevalence_intercept(c.prevalence, 1.5)]
    y0 = (ry.random(c.batch_size) < sigmoid(Z0@truth)).astype(float)
    R = augment(rr.normal(size=(c.reference_size, c.d)))
    test_Z = augment(rt.normal(size=(c.test_size, c.d)))
    truth_logits = test_Z@truth
    test_y = (rv.random(c.test_size) < sigmoid(truth_logits)).astype(float)
    return Z0, y0, R, test_Z, truth_logits, test_y, truth, rx, ry, ro


def arrivals(c, Z0, truth, rx, ry, ro):
    """Only this simulator function uses real_fraction or per-row origins."""
    Z = augment(rx.normal(size=(c.batch_size, c.d))) if c.input_mode == 'fresh' else Z0
    real = np.zeros(c.batch_size, dtype=bool)
    real[ro.permutation(c.batch_size)[:round(c.real_fraction*c.batch_size)]] = True
    u_syn, u_real = ry.random(c.batch_size), ry.random(c.batch_size)
    real_y = (u_real < sigmoid(Z@truth)).astype(float)
    return Z, real, real_y, u_syn


def simulate(c, rules, seed=0, burnin=20, final_only=False, averaging=True):
    c.validate()
    if not rules or burnin < 1:
        raise ValueError('rules and positive averaging burn-in required')
    for rule in rules.values():
        rule.validate()
    outputs = list(rules)+([name+'_average' for name in rules] if averaging else [])
    result = {name: {metric: np.full((c.generations, c.trajectories), np.nan)
                     for metric in RISK_METRICS+('step_kl', 'update_value', 'stationarity')}
              for name in outputs}
    for name in outputs:
        result[name]['parameters'] = np.empty((c.generations, c.trajectories, c.d+1))
    for s in range(c.trajectories):
        Z0, y0, R, test_Z, truth_logits, test_y, truth, rx, ry, ro = environment(c, seed, s)
        initial = fit(Z0, np.ones(len(y0)), y0, c.ridge).theta
        states = {name: initial.copy() for name in rules}
        sums = {name: np.zeros_like(initial) for name in rules}
        pstar = sigmoid(truth_logits)
        for g in range(c.generations):
            n = g+1
            if g:
                Z, real, real_y, uniform = arrivals(c, Z0, truth, rx, ry, ro)
            cache = {}
            for name, rule in rules.items():
                previous = states[name]
                if g:
                    y = (uniform < sigmoid(Z@previous)).astype(float)
                    y[real] = real_y[real]
                    theta, value, stationarity = update(previous, Z, y, R, rule, n, c.ridge)
                else:
                    theta, value, stationarity = initial.copy(), np.nan, np.nan
                states[name] = theta
                r = result[name]
                r['update_value'][g, s] = value
                r['stationarity'][g, s] = stationarity
                r['step_kl'][g, s] = predictive_kl(R@previous, R@theta)
                evaluation = [(name, theta)]
                if averaging:
                    if n >= burnin:
                        sums[name] += theta
                        average = sums[name]/(n-burnin+1)
                    else:
                        average = theta.copy()
                    evaluation.append((name+'_average', average))
                for evaluated_name, evaluated_theta in evaluation:
                    r = result[evaluated_name]
                    r['parameters'][g, s] = evaluated_theta
                    if not final_only or g == c.generations-1:
                        key = evaluated_theta.tobytes()
                        if key not in cache:
                            metrics = evaluate(evaluated_theta, test_Z, truth_logits, pstar)
                            a = test_Z@evaluated_theta
                            metrics['sampled_cross_entropy'] = float(np.mean(np.logaddexp(0., a)-test_y*a))
                            cache[key] = metrics
                        for metric, value in cache[key].items():
                            r[metric][g, s] = value
    return result


def audit(result, c, rules, seed=0, burnin=20):
    """Rebuild observed batches and independently verify each saved update."""
    checks = 0
    for s in range(c.trajectories):
        Z0, _, R, _, _, _, truth, rx, ry, ro = environment(c, seed, s)
        for g in range(1, c.generations):
            Z, real, real_y, uniform = arrivals(c, Z0, truth, rx, ry, ro)
            for name, rule in rules.items():
                r = result[name]
                previous, theta = r['parameters'][g-1, s], r['parameters'][g, s]
                y = (uniform < sigmoid(Z@previous)).astype(float)
                y[real] = real_y[real]
                value = rule.value(g+1)
                np.testing.assert_allclose(r['update_value'][g, s], value, atol=0., rtol=0.)
                if rule.kind == 'kl':
                    _, gradient, _ = objective_gradient_hessian(theta, Z, np.ones(len(y)), y,
                        R, sigmoid(R@previous), value, c.ridge)
                    norm = np.max(np.abs(gradient))
                    if norm > 1.05e-8:
                        raise AssertionError(f'{name}: original-objective gradient={norm}')
                    np.testing.assert_allclose(r['stationarity'][g, s], norm, atol=1e-12)
                else:
                    gradient = Z.T@(sigmoid(Z@previous)-y)/len(y)+c.ridge*previous
                    np.testing.assert_allclose(theta, previous-value*gradient, atol=1e-14)
                np.testing.assert_allclose(r['step_kl'][g, s], predictive_kl(R@previous, R@theta), atol=1e-12)
                checks += 1
    for name in rules:
        a = result[name]['parameters']
        if name+'_average' not in result:
            continue
        expected = a.copy()
        if len(a) >= burnin:
            expected[burnin-1:] = np.cumsum(a[burnin-1:], axis=0)/np.arange(1, len(a)-burnin+2)[:, None, None]
        np.testing.assert_allclose(result[name+'_average']['parameters'], expected, atol=1e-13)
    return checks
