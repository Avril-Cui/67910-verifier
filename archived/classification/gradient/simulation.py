"""Origin-blind replenishment with no per-trajectory trusted holdout."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, sigmoid, evaluate, predictive_kl, prevalence_intercept
from classification.simulation import augment
from classification.dynamic.core import select_arrivals, losses
from classification.gradient.core import select_gradient, arrival_gradient_step

METRICS = ('excess_ce', 'cross_entropy', 'sampled_cross_entropy', 'accuracy', 'brier',
           'prevalence', 'predictive_entropy', 'minority_recall', 'parameter_norm',
           'admitted', 'admission_rate', 'history_size', 'real_admission',
           'synthetic_admission', 'step_kl', 'initial_kl', 'empty', 'fits',
           'stationarity', 'step_fraction', 'fold_score_0', 'fold_score_1')


@dataclass(frozen=True)
class Config:
    d: int = 5
    batch_size: int = 200
    generations: int = 50
    trajectories: int = 200
    input_mode: str = 'fixed'
    prevalence: float = .5
    real_fraction: float = .2  # simulator only
    ridge: float = 1e-4
    reference_size: int = 256
    test_size: int = 4096

    def validate(self):
        if (self.input_mode not in ('fixed', 'fresh') or self.d < 1
                or self.batch_size < max(8, 2*(self.d+1))
                or self.generations < 2 or self.trajectories < 1
                or not 0 < self.prevalence < 1 or not 0 <= self.real_fraction <= 1
                or self.ridge <= 0 or self.reference_size < 1 or self.test_size < 2):
            raise ValueError('invalid experiment configuration')


def simulate(c, delta=.005, z=0., kl_delta=None, step=.1, step_delta=.02,
             seed=0, controls=True, final_only=False, trace=False,
             active=('gradient_select', 'kl_only', 'arrival_gradient')):
    c.validate()
    kl_delta = delta if kl_delta is None else kl_delta
    names = list(active)
    if controls:
        if set(active) != {'gradient_select', 'kl_only', 'arrival_gradient'}:
            raise ValueError('full controls require all tested learners')
        names += ['unfiltered', 'random_select', 'random_kl']
    outputs = names+(['frozen_initial', 'oracle_real'] if controls else [])
    result = {name: {k:np.full((c.generations, c.trajectories), np.nan) for k in METRICS}
              for name in outputs}
    for name in outputs:
        result[name]['parameters'] = np.zeros((c.generations, c.trajectories, c.d+1))
    for name in names:
        result[name]['mask'] = np.zeros((c.generations, c.trajectories, c.batch_size), dtype=bool)
    result['_audit'] = dict(reference_Z=np.zeros((c.trajectories, c.reference_size, c.d+1)),
                            folds=np.zeros((c.generations, c.trajectories, c.batch_size), dtype=np.uint8))
    if trace:
        result['_trace'] = {name:[] for name in names}
    bias = prevalence_intercept(c.prevalence, 1.5)
    nreal = round(c.real_fraction*c.batch_size)
    for s in range(c.trajectories):
        rx, ry, rorigin, rfold, rref, rtest, rtunelabels, rrandom, rrandomkl = [
            np.random.default_rng([seed, s, j]) for j in range(9)]
        initial_Z = augment(rx.normal(size=(c.batch_size, c.d)))
        direction = rx.normal(size=c.d)
        truth = np.r_[1.5*direction/np.linalg.norm(direction), bias]
        initial_y = (ry.random(c.batch_size) < sigmoid(initial_Z@truth)).astype(float)
        initial_fit = fit(initial_Z, np.ones(c.batch_size), initial_y, c.ridge)
        initial_theta = initial_fit.theta
        reference_Z = augment(rref.normal(size=(c.reference_size, c.d)))
        result['_audit']['reference_Z'][s] = reference_Z
        test_Z = augment(rtest.normal(size=(c.test_size, c.d)))
        truth_logits, truth_prob = test_Z@truth, sigmoid(test_Z@truth)
        test_y = (rtunelabels.random(c.test_size) < truth_prob).astype(float)
        states = {name:initial_theta.copy() for name in names}
        fitted = {name:initial_fit for name in names}
        counts = {name:np.ones(c.batch_size) for name in names}
        successes = {name:initial_y.copy() for name in names}
        oracle_counts, oracle_successes = np.ones(c.batch_size), initial_y.copy()
        oracle_theta = initial_theta.copy()
        Z = initial_Z.copy()
        if trace:
            for name in names:
                result['_trace'][name].append(dict(s=s, g=0, Z=Z.copy(),
                    ids=np.arange(c.batch_size), y=initial_y.copy(), mask=np.ones(c.batch_size, dtype=bool)))
        for g in range(c.generations):
            if g:
                if c.input_mode == 'fresh':
                    arrival_Z = augment(rx.normal(size=(c.batch_size, c.d)))
                    ids = np.arange(len(Z), len(Z)+c.batch_size)
                    Z = np.vstack((Z, arrival_Z))
                    for name in names:
                        counts[name] = np.pad(counts[name], (0, c.batch_size))
                        successes[name] = np.pad(successes[name], (0, c.batch_size))
                    oracle_counts = np.pad(oracle_counts, (0, c.batch_size))
                    oracle_successes = np.pad(oracle_successes, (0, c.batch_size))
                else:
                    arrival_Z, ids = initial_Z, np.arange(c.batch_size)
                real = np.zeros(c.batch_size, dtype=bool)
                real[rorigin.permutation(c.batch_size)[:nreal]] = True
                u_syn, u_real = ry.random(c.batch_size), ry.random(c.batch_size)
                real_y = (u_real < sigmoid(arrival_Z@truth)).astype(float)
                folds = np.zeros(c.batch_size, dtype=np.uint8)
                folds[rfold.permutation(c.batch_size)[:c.batch_size//2]] = 1
                result['_audit']['folds'][g,s] = folds
                matched = {}
            for name in names:
                previous = states[name].copy()
                chosen = None
                fit_count, fraction = 0, np.nan
                fold_scores = (np.nan, np.nan)
                if g:
                    y = (u_syn < sigmoid(arrival_Z@previous)).astype(float)
                    y[real] = real_y[real]
                    if name == 'gradient_select':
                        chosen = select_gradient(Z, ids, y, counts[name], successes[name],
                            fitted[name], reference_Z, delta, folds, z, c.ridge)
                        mask, fitted[name] = chosen.mask, chosen.fitted
                        theta, fit_count = chosen.fitted.theta, chosen.fits
                        fold_scores = chosen.fold_scores
                        matched['select'] = int(mask.sum())
                    elif name == 'kl_only':
                        admission = select_arrivals(Z, ids, y, counts[name], successes[name],
                            reference_Z, sigmoid(reference_Z@previous), kl_delta, previous,
                            ridge=c.ridge, budget=12)
                        mask = admission.mask if admission.feasible else np.zeros(c.batch_size, dtype=bool)
                        theta, fit_count = admission.theta, admission.fits
                        matched['kl'] = int(mask.sum())
                    elif name == 'arrival_gradient':
                        theta, _, fraction = arrival_gradient_step(previous, arrival_Z, y,
                            reference_Z, step, step_delta, c.ridge)
                        mask = np.ones(c.batch_size, dtype=bool)
                    else:
                        mask = np.ones(c.batch_size, dtype=bool)
                        if name.startswith('random_'):
                            p = name.removeprefix('random_')
                            mask[:] = False
                            rr = rrandom if p == 'select' else rrandomkl
                            mask[rr.choice(c.batch_size, matched[p], replace=False)] = True
                        theta = None
                    counts[name] += np.bincount(ids[mask], minlength=len(Z))
                    successes[name] += np.bincount(ids[mask], weights=y[mask], minlength=len(Z))
                    if name not in ('gradient_select', 'arrival_gradient'):
                        fitted[name] = (fit(Z, counts[name], successes[name], c.ridge,
                                            previous if theta is None else theta)
                                        if mask.any() else fitted[name])
                        theta = fitted[name].theta
                    states[name] = theta
                    if trace:
                        result['_trace'][name].append(dict(s=s, g=g, Z=Z.copy(),
                            ids=ids.copy(), y=y.copy(), mask=mask.copy()))
                else:
                    theta, mask = previous, np.ones(c.batch_size, dtype=bool)
                r = result[name]
                r['parameters'][g,s], r['mask'][g,s] = theta, mask
                r['history_size'][g,s] = counts[name].sum()
                r['initial_kl'][g,s] = predictive_kl(reference_Z@initial_theta, reference_Z@theta)
                r['step_kl'][g,s] = predictive_kl(reference_Z@previous, reference_Z@theta)
                if name != 'arrival_gradient':
                    r['stationarity'][g,s] = fitted[name].gradient_norm
                if g:
                    r['admitted'][g,s], r['admission_rate'][g,s] = mask.sum(), mask.mean()
                    r['real_admission'][g,s] = mask[real].mean() if real.any() else np.nan
                    r['synthetic_admission'][g,s] = mask[~real].mean() if (~real).any() else np.nan
                    r['empty'][g,s], r['fits'][g,s] = not mask.any(), fit_count
                    r['step_fraction'][g,s] = fraction
                    r['fold_score_0'][g,s], r['fold_score_1'][g,s] = fold_scores
                if not final_only or g == c.generations-1:
                    for k, value in evaluate(theta, test_Z, truth_logits, truth_prob).items():
                        r[k][g,s] = value
                    r['sampled_cross_entropy'][g,s] = losses(sigmoid(test_Z@theta), test_y).mean()
            if controls:
                if g:
                    oracle_counts += np.bincount(ids[real], minlength=len(Z))
                    oracle_successes += np.bincount(ids[real], weights=real_y[real], minlength=len(Z))
                    if nreal:
                        oracle_theta = fit(Z, oracle_counts, oracle_successes, c.ridge, oracle_theta).theta
                for name, theta in [('frozen_initial', initial_theta), ('oracle_real', oracle_theta)]:
                    result[name]['parameters'][g,s] = theta
                    if not final_only or g == c.generations-1:
                        for k, value in evaluate(theta, test_Z, truth_logits, truth_prob).items():
                            result[name][k][g,s] = value
                        result[name]['sampled_cross_entropy'][g,s] = losses(sigmoid(test_Z@theta), test_y).mean()
    return result
