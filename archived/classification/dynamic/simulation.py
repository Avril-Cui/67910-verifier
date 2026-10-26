"""Replenishment only: autonomous learners, protected history, hidden origins."""
from dataclasses import dataclass
import numpy as np
from classification.model import (fit, sigmoid, evaluate, predictive_kl,
                                  prevalence_intercept)
from classification.simulation import augment
from classification.dynamic.core import (select_arrivals, update_reference,
                                         logits_from_prob, losses)

POLICIES = ('frozen', 'ema', 'gated')
METRICS = ('excess_ce', 'cross_entropy', 'sampled_cross_entropy', 'accuracy',
           'brier', 'prevalence', 'predictive_entropy', 'minority_recall',
           'parameter_norm', 'admitted', 'admission_rate', 'history_size',
           'real_admission', 'synthetic_admission', 'selected_kl', 'full_kl',
           'feasible', 'fits', 'promoted', 'validation_improvement',
           'promotion_threshold', 'reference_drift', 'initial_drift',
           'reference_excess_ce')


@dataclass(frozen=True)
class Config:
    d: int = 5
    batch_size: int = 200
    holdout: int = 40
    generations: int = 50
    trajectories: int = 200
    input_mode: str = 'fixed'
    prevalence: float = .5
    real_fraction: float = .2  # simulator only; never passed to admission/gate
    ridge: float = 1e-4
    reference_size: int = 256
    test_size: int = 4096
    eta: float = .2
    margin: float = 1e-4
    z: float = 2.58
    search_budget: int = 24

    def validate(self):
        if (self.input_mode not in ('fixed', 'fresh') or self.d < 1
                or not 2 <= self.holdout < self.batch_size-self.d-1
                or self.generations < 2 or self.trajectories < 1
                or not 0 < self.prevalence < 1 or not 0 <= self.real_fraction <= 1
                or not 0 < self.eta <= 1 or self.margin < 0 or self.z < 0
                or self.reference_size < 1 or self.test_size < 2 or self.search_budget < 1):
            raise ValueError('invalid dynamic experiment configuration')


def simulate(c, deltas, seed=0, controls=True, final_only=False):
    c.validate()
    if set(deltas) != set(POLICIES):
        raise ValueError('all three reference policies required')
    learners = [f'filter_{p}' for p in POLICIES]
    if controls:
        learners += [f'random_{p}' for p in POLICIES]+['unfiltered_split', 'unfiltered_full']
    names = learners+(['frozen_split', 'frozen_full', 'oracle_real'] if controls else [])
    result = {name: {k: np.full((c.generations, c.trajectories), np.nan)
                     for k in METRICS} for name in names}
    for name in names:
        result[name]['parameters'] = np.zeros((c.generations, c.trajectories, c.d+1))
    for p in POLICIES:
        result['filter_'+p]['reference_prob'] = np.zeros(
            (c.generations, c.trajectories, c.reference_size))
        result['filter_'+p]['reference_before'] = np.zeros(
            (c.generations, c.trajectories, c.reference_size))
    # Retained only for independent audits; never read by selection or promotion.
    result['_audit'] = dict(reference_Z=np.zeros((c.trajectories, c.reference_size, c.d+1)),
                            validation_Z=np.zeros((c.trajectories, c.holdout, c.d+1)),
                            validation_y=np.zeros((c.trajectories, c.holdout)))
    bias = prevalence_intercept(c.prevalence, 1.5)
    ntrain = c.batch_size-c.holdout
    for s in range(c.trajectories):
        rx, ry, rorigin, rtie, rref, rvaltest, rtest = [
            np.random.default_rng([seed, s, j]) for j in range(7)]
        randoms = {p: np.random.default_rng([seed, s, 10+i]) for i, p in enumerate(POLICIES)}
        initial_Z = augment(rx.normal(size=(c.batch_size, c.d)))
        direction = rx.normal(size=c.d)
        truth = np.r_[1.5*direction/np.linalg.norm(direction), bias]
        initial_y = (ry.random(c.batch_size) < sigmoid(initial_Z@truth)).astype(float)
        validation_Z, validation_y = initial_Z[ntrain:], initial_y[ntrain:]
        initial_counts = np.r_[np.ones(ntrain), np.zeros(c.holdout)]
        initial_success = initial_counts*initial_y
        anchor = fit(initial_Z, initial_counts, initial_success, c.ridge).theta
        full_anchor = fit(initial_Z, np.ones(c.batch_size), initial_y, c.ridge).theta
        reference_Z = augment(rref.normal(size=(c.reference_size, c.d)))
        test_Z = augment(rtest.normal(size=(c.test_size, c.d)))
        test_logits = test_Z@truth
        test_prob = sigmoid(test_logits)
        # Labels for global hyperparameter tuning are also independent of the gate.
        test_y = (rvaltest.random(c.test_size) < test_prob).astype(float)
        anchor_prob = sigmoid(reference_Z@anchor)
        references = {p: anchor_prob.copy() for p in POLICIES}
        validation_refs = {p: sigmoid(validation_Z@anchor) for p in POLICIES}
        evaluation_refs = {p: sigmoid(test_Z@anchor) for p in POLICIES}
        result['_audit']['reference_Z'][s] = reference_Z
        result['_audit']['validation_Z'][s] = validation_Z
        result['_audit']['validation_y'][s] = validation_y
        states = {n: (full_anchor.copy() if n == 'unfiltered_full' else anchor.copy()) for n in learners}
        history_counts = {n: (np.ones(c.batch_size) if n == 'unfiltered_full'
                              else initial_counts.copy()) for n in learners}
        history_success = {n: (initial_y.copy() if n == 'unfiltered_full'
                               else initial_success.copy()) for n in learners}
        oracle_counts, oracle_success = np.ones(c.batch_size), initial_y.copy()
        oracle_theta = full_anchor.copy()
        Z = initial_Z.copy()
        nreal = round(c.real_fraction*c.batch_size)
        for g in range(c.generations):
            if g:
                if c.input_mode == 'fresh':
                    arrival_Z = augment(rx.normal(size=(c.batch_size, c.d)))
                    ids = np.arange(len(Z), len(Z)+c.batch_size)
                    Z = np.vstack((Z, arrival_Z))
                    for n in learners:
                        history_counts[n] = np.pad(history_counts[n], (0, c.batch_size))
                        history_success[n] = np.pad(history_success[n], (0, c.batch_size))
                    oracle_counts = np.pad(oracle_counts, (0, c.batch_size))
                    oracle_success = np.pad(oracle_success, (0, c.batch_size))
                else:
                    arrival_Z, ids = initial_Z, np.arange(c.batch_size)
                real = np.zeros(c.batch_size, dtype=bool)
                real[rorigin.permutation(c.batch_size)[:nreal]] = True
                u_syn, u_real = ry.random(c.batch_size), ry.random(c.batch_size)
                real_y = (u_real < sigmoid(arrival_Z@truth)).astype(float)
                priorities = rtie.random(c.batch_size)
                matched = {}
            for name in learners:
                selected = None
                policy = name.removeprefix('filter_') if name.startswith('filter_') else None
                promoted, improvement, threshold = False, np.nan, np.nan
                ref_before = references[policy].copy() if policy else None
                if g:
                    y = (u_syn < sigmoid(arrival_Z@states[name])).astype(float)
                    y[real] = real_y[real]
                    if policy:
                        selected = select_arrivals(Z, ids, y, history_counts[name],
                            history_success[name], reference_Z, references[policy],
                            deltas[policy], states[name], c.ridge, c.search_budget, priorities)
                        mask = selected.mask if selected.feasible else np.zeros(c.batch_size, dtype=bool)
                        theta = selected.theta
                        matched[policy] = int(mask.sum())
                    else:
                        mask = np.ones(c.batch_size, dtype=bool)
                        if name.startswith('random_'):
                            p = name.removeprefix('random_')
                            mask[:] = False
                            mask[randoms[p].choice(c.batch_size, matched[p], replace=False)] = True
                        counts = history_counts[name]+np.bincount(ids[mask], minlength=len(Z))
                        successes = history_success[name]+np.bincount(ids[mask], weights=y[mask], minlength=len(Z))
                        theta = (fit(Z, counts, successes, c.ridge, states[name]).theta
                                 if mask.any() else states[name].copy())
                    history_counts[name] += np.bincount(ids[mask], minlength=len(Z))
                    history_success[name] += np.bincount(ids[mask], weights=y[mask], minlength=len(Z))
                    states[name] = theta
                    if policy and mask.any() and selected.feasible:
                        references[policy], validation_refs[policy], promoted, improvement, threshold = update_reference(
                            references[policy], sigmoid(reference_Z@theta), validation_refs[policy],
                            sigmoid(validation_Z@theta), validation_y, policy, c.eta, c.margin, c.z)
                        if promoted:
                            evaluation_refs[policy] = ((1-c.eta)*evaluation_refs[policy]
                                                      + c.eta*sigmoid(test_Z@theta))
                else:
                    theta = states[name]
                r = result[name]
                r['parameters'][g, s] = theta
                r['history_size'][g, s] = history_counts[name].sum()
                r['initial_drift'][g, s] = predictive_kl(logits_from_prob(anchor_prob), reference_Z@theta)
                if not final_only or g == c.generations-1:
                    for k, value in evaluate(theta, test_Z, test_logits, test_prob).items():
                        r[k][g, s] = value
                    r['sampled_cross_entropy'][g, s] = losses(sigmoid(test_Z@theta), test_y).mean()
                if g:
                    r['admitted'][g, s], r['admission_rate'][g, s] = mask.sum(), mask.mean()
                    r['real_admission'][g, s] = mask[real].mean() if real.any() else np.nan
                    r['synthetic_admission'][g, s] = mask[~real].mean() if (~real).any() else np.nan
                if policy:
                    r['reference_before'][g, s] = ref_before
                    r['reference_prob'][g, s] = references[policy]
                    r['promoted'][g, s] = promoted
                    r['validation_improvement'][g, s] = improvement
                    r['promotion_threshold'][g, s] = threshold
                    r['reference_drift'][g, s] = predictive_kl(logits_from_prob(anchor_prob), logits_from_prob(references[policy]))
                    if not final_only or g == c.generations-1:
                        r['reference_excess_ce'][g, s] = (
                            losses(evaluation_refs[policy], test_prob).mean()-losses(test_prob, test_prob).mean())
                    if selected:
                        for k, value in dict(selected_kl=selected.kl, full_kl=selected.full_kl,
                                             feasible=selected.feasible, fits=selected.fits).items():
                            r[k][g, s] = value
            if controls:
                if g:
                    oracle_counts += np.bincount(ids[real], minlength=len(Z))
                    oracle_success += np.bincount(ids[real], weights=real_y[real], minlength=len(Z))
                    if nreal:
                        oracle_theta = fit(Z, oracle_counts, oracle_success, c.ridge, oracle_theta).theta
                for name, theta in [('frozen_split', anchor), ('frozen_full', full_anchor), ('oracle_real', oracle_theta)]:
                    result[name]['parameters'][g, s] = theta
                    if not final_only or g == c.generations-1:
                        for k, value in evaluate(theta, test_Z, test_logits, test_prob).items():
                            result[name][k][g, s] = value
                        result[name]['sampled_cross_entropy'][g, s] = losses(sigmoid(test_Z@theta), test_y).mean()
    return result
