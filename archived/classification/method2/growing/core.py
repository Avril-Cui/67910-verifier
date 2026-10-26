"""Hidden-origin arrivals with a fixed number of fresh real labels each round."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, sigmoid, evaluate, predictive_kl
from classification.simulation import augment
from classification.method2.model import objective_gradient_hessian
from classification.method2.annealing.core import environment, update, RISK_METRICS


@dataclass(frozen=True)
class Config:
    d: int = 5
    initial_size: int = 200
    rounds: int = 200
    trajectories: int = 200
    prevalence: float = .5
    ridge: float = 1e-4
    reference_size: int = 256
    test_size: int = 4096

    @property
    def batch_size(self):
        # Compatibility with the original initialization RNG and evaluation helper.
        return self.initial_size

    def validate(self):
        if (self.d < 1 or self.initial_size < 2*(self.d+1) or self.rounds < 1
                or self.trajectories < 1 or not 0 < self.prevalence < 1
                or not np.isfinite(self.ridge) or self.ridge <= 0
                or self.reference_size < 1 or self.test_size < 2):
            raise ValueError('invalid growing-arrival experiment')


@dataclass(frozen=True)
class Supply:
    real: int = 40
    synthetic_first: int = 160
    synthetic_increment: int = 40

    def validate(self):
        values = (self.real, self.synthetic_first, self.synthetic_increment)
        if any(not isinstance(v, int) or v < 0 for v in values) or self.real < 1:
            raise ValueError('integer counts and positive fresh supply required')

    def counts(self, n):
        if n < 1:
            raise ValueError('round 0 is initialization, not an arrival batch')
        return self.real, self.synthetic_first+self.synthetic_increment*(n-1)


def arrivals(c, supply, n, truth, rx, ry, ro):
    """Simulator-only origins; none are passed to the learner interface."""
    real_count, synthetic_count = supply.counts(n)
    size = real_count+synthetic_count
    Z = augment(rx.normal(size=(size, c.d)))
    real = np.zeros(size, dtype=bool)
    real[ro.permutation(size)[:real_count]] = True
    uniform, real_uniform = ry.random(size), ry.random(size)
    real_y = (real_uniform < sigmoid(Z@truth)).astype(float)
    return Z, real, real_y, uniform


def simulate(c, supply, rules, seed=0, final_only=False, trajectory_start=0):
    c.validate(); supply.validate()
    for rule in rules.values():
        rule.validate()
        if rule.kind != 'kl':
            raise ValueError('this experiment transfers only the selected KL methods')
    if not rules or set(rules) & {'unfiltered_arrivals', 'oracle_real', 'frozen_initial'}:
        raise ValueError('invalid learner names')
    names = list(rules)+['unfiltered_arrivals', 'oracle_real', 'frozen_initial']
    fields = RISK_METRICS+('step_kl', 'update_value', 'stationarity', 'supervised_rows')
    result = {name: {metric: np.full((c.rounds+1, c.trajectories), np.nan)
                     for metric in fields} for name in names}
    for name in names:
        result[name]['parameters'] = np.empty((c.rounds+1, c.trajectories, c.d+1))
    for s in range(c.trajectories):
        Z0, y0, R, test_Z, truth_logits, test_y, truth, rx, ry, ro = environment(c, seed, s+trajectory_start)
        initial_fit = fit(Z0, np.ones(len(y0)), y0, c.ridge)
        initial = initial_fit.theta
        states = {name: initial.copy() for name in names}
        oracle_Z = np.empty((c.initial_size+supply.real*c.rounds, c.d+1))
        oracle_y = np.empty(len(oracle_Z))
        oracle_Z[:c.initial_size], oracle_y[:c.initial_size] = Z0, y0
        pstar = sigmoid(truth_logits)

        def risk(theta):
            metrics = evaluate(theta, test_Z, truth_logits, pstar)
            logits = test_Z@theta
            metrics['sampled_cross_entropy'] = float(np.mean(np.logaddexp(0., logits)-test_y*logits))
            return metrics

        initial_risk = risk(initial)
        for name in names:
            r = result[name]
            r['parameters'][0, s] = initial
            r['stationarity'][0, s] = initial_fit.gradient_norm
            r['step_kl'][0, s] = 0.
            r['supervised_rows'][0, s] = c.initial_size
            if not final_only:
                for key, value in initial_risk.items():
                    r[key][0, s] = value
        for n in range(1, c.rounds+1):
            Z, real, real_y, uniform = arrivals(c, supply, n, truth, rx, ry, ro)
            start = c.initial_size+(n-1)*supply.real
            oracle_Z[start:start+supply.real], oracle_y[start:start+supply.real] = Z[real], real_y[real]
            for name in names:
                previous = states[name]
                if name == 'frozen_initial':
                    theta, value, norm, rows = initial, 0., np.nan, 0
                elif name == 'oracle_real':
                    rows = c.initial_size+n*supply.real
                    fitted = fit(oracle_Z[:rows], np.ones(rows), oracle_y[:rows], c.ridge, previous)
                    theta, value, norm = fitted.theta, 0., fitted.gradient_norm
                else:
                    y = (uniform < sigmoid(Z@previous)).astype(float)
                    y[real] = real_y[real]
                    if name == 'unfiltered_arrivals':
                        fitted = fit(Z, np.ones(len(y)), y, c.ridge, previous)
                        theta, value, norm = fitted.theta, 0., fitted.gradient_norm
                    else:
                        # Same learner function as the fixed-ratio study. It sees
                        # observations, the previous model, and unlabeled R only.
                        theta, value, norm = update(previous, Z, y, R, rules[name], n+1, c.ridge)
                    rows = len(y)
                states[name] = theta
                r = result[name]
                r['parameters'][n, s] = theta
                r['step_kl'][n, s] = predictive_kl(R@previous, R@theta)
                r['update_value'][n, s] = value
                r['stationarity'][n, s] = norm
                r['supervised_rows'][n, s] = rows
                if not final_only or n == c.rounds:
                    for key, val in (initial_risk if name == 'frozen_initial' else risk(theta)).items():
                        r[key][n, s] = val
    return result


def audit(result, c, supply, rules, seed=0, trajectory_start=0):
    """Reconstruct every observed batch, own-generator labels, and fitted gradient."""
    checked = 0
    for metrics in result.values():
        if not np.isfinite(metrics['parameters']).all():
            raise AssertionError('nonfinite parameters')
        np.testing.assert_array_equal(metrics['parameters'][0], result['frozen_initial']['parameters'][0])
    for s in range(c.trajectories):
        Z0, y0, R, _, _, _, truth, rx, ry, ro = environment(c, seed, s+trajectory_start)
        real_Z, real_y_history = [Z0], [y0]
        for n in range(1, c.rounds+1):
            Z, real, real_y, uniform = arrivals(c, supply, n, truth, rx, ry, ro)
            real_Z.append(Z[real]); real_y_history.append(real_y[real])
            assert real.sum() == supply.real
            for name in list(rules)+['unfiltered_arrivals', 'oracle_real']:
                r = result[name]
                previous, theta = r['parameters'][n-1, s], r['parameters'][n, s]
                strength = rules[name].value(n+1) if name in rules else 0.
                if name == 'oracle_real':
                    observed_Z, y = np.vstack(real_Z), np.concatenate(real_y_history)
                else:
                    observed_Z = Z
                    y = (uniform < sigmoid(Z@previous)).astype(float)
                    y[real] = real_y[real]
                _, gradient, _ = objective_gradient_hessian(theta, observed_Z, np.ones(len(y)), y,
                    R, sigmoid(R@previous), strength, c.ridge)
                norm = float(np.abs(gradient).max())
                if norm > 1.05e-8:
                    raise AssertionError(f'{name}, round {n}: gradient={norm}')
                np.testing.assert_allclose(r['stationarity'][n, s], norm, atol=1e-12)
                np.testing.assert_allclose(r['update_value'][n, s], strength, rtol=0, atol=0)
                np.testing.assert_allclose(r['step_kl'][n, s], predictive_kl(R@previous, R@theta), atol=1e-12)
                assert r['supervised_rows'][n, s] == len(y)
                checked += 1
        frozen = result['frozen_initial']['parameters'][:, s]
        np.testing.assert_array_equal(frozen, np.broadcast_to(frozen[0], frozen.shape))
    return checked
