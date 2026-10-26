"""Autonomous logistic learners; origin labels exist only in the simulator/evaluator."""
from dataclasses import dataclass
import numpy as np
from classification.model import (fit, row_stats, sigmoid, evaluate,
                                  predictive_kl, prevalence_intercept)
from classification.selection import select_pool

MODES = ('replace','accumulate','replenish')
POLICIES = ('fixed','adaptive')
RISK_METRICS = ('sampled_cross_entropy','cross_entropy','excess_ce','accuracy','brier','prevalence',
                'predictive_entropy','minority_recall','parameter_norm')
DIAGNOSTICS = ('pool_size','selected_count','retained_fraction','skipped','relaxed',
               'delta_used','reference_kl','full_kl','selected_kl','selection_fits',
               'real_available','synthetic_available','real_selected','synthetic_selected',
               'fresh_real_available','fresh_real_selected','real_retention',
               'synthetic_retention','fresh_real_retention','positive_labels_selected',
               'true_prevalence')


@dataclass(frozen=True)
class Config:
    d: int = 5
    batch_size: int = 200
    generations: int = 50
    trajectories: int = 200
    input_mode: str = 'fixed'
    prevalence: float = .5
    slope_norm: float = 1.5
    real_fraction: float = .2
    ridge: float = 1e-4
    reference_size: int = 256
    test_size: int = 4096
    search_budget: int = 24
    cap: float = 2.

    def validate(self):
        if (self.input_mode not in ('fixed','fresh') or self.d < 1
                or self.batch_size < 2*(self.d+1) or self.generations < 2
                or self.trajectories < 1 or not 0 < self.prevalence <= .5
                or not 0 <= self.real_fraction <= 1 or self.ridge <= 0
                or self.reference_size < 1 or self.test_size < 1
                or self.search_budget < 1 or self.cap < 1):
            raise ValueError('invalid logistic experiment configuration')


def augment(X):
    return np.column_stack((X,np.ones(len(X))))


def simulate(config, mode, thresholds, seed=0, controls=True, evaluate_each_generation=True):
    c = config
    c.validate()
    if mode not in MODES or not thresholds or any(p not in POLICIES for p in thresholds):
        raise ValueError('unknown regime or selection policy')
    names = [f'method1_{p}' for p in thresholds]
    if controls:
        names += ['unfiltered'] + [f'random_{p}' for p in thresholds]
    output_names = names + (['frozen_initial','oracle_real'] if controls else [])
    result = {name:{key:np.full((c.generations,c.trajectories),np.nan)
                    for key in RISK_METRICS+DIAGNOSTICS} for name in output_names}
    for name in output_names:
        result[name]['parameters'] = np.zeros((c.generations,c.trajectories,c.d+1))
    bias = prevalence_intercept(c.prevalence,c.slope_norm)
    for s in range(c.trajectories):
        streams = [np.random.default_rng([seed,s,j]) for j in range(9)]
        rx,rsyn,rreal,rorigin,rtie,rtest,rref,rrandom_fixed,rrandom_adaptive = streams
        Z = augment(rx.normal(size=(c.batch_size,c.d)))
        direction = rx.normal(size=c.d)
        truth = np.r_[c.slope_norm*direction/np.linalg.norm(direction),bias]
        initial_y = (rsyn.random(c.batch_size)<sigmoid(Z@truth)).astype(float)
        anchor = fit(Z,np.ones(c.batch_size),initial_y,c.ridge).theta
        reference_Z = augment(rref.normal(size=(c.reference_size,c.d)))
        reference_logits = reference_Z@anchor
        test_Z = augment(rtest.normal(size=(c.test_size,c.d)))
        truth_logits = test_Z@truth
        truth_prob = sigmoid(truth_logits)
        heldout_labels = (rtest.random(c.test_size)<truth_prob).astype(float)
        states = {name:anchor.copy() for name in names}
        labels = {name:initial_y.copy() for name in names}
        pool_ids = np.arange(c.batch_size)
        origins = np.ones(c.batch_size,dtype=bool)
        initial_flags = np.ones(c.batch_size,dtype=bool)
        oracle_theta = anchor.copy()
        nreal = round(c.real_fraction*c.batch_size) if mode=='replenish' else 0
        risk_cache = {}
        def risk(theta):
            key = theta.tobytes()
            if key not in risk_cache:
                values = evaluate(theta,test_Z,truth_logits,truth_prob)
                logits = test_Z@theta
                values['sampled_cross_entropy'] = float(np.mean(np.logaddexp(0.,logits)-heldout_labels*logits))
                risk_cache[key] = values
            return risk_cache[key]
        for g in range(c.generations):
            fit_cache = {}
            def fitted(Z,counts,successes,ridge,initial):
                # Identical sufficient statistics imply the same strictly convex fit.
                key = counts.tobytes()+successes.tobytes()
                if key not in fit_cache:
                    fit_cache[key] = fit(Z,counts,successes,ridge,initial)
                return fit_cache[key]
            if g:
                if c.input_mode=='fresh':
                    arrival_Z = augment(rx.normal(size=(c.batch_size,c.d)))
                    if mode=='replace':
                        Z = arrival_Z
                        incoming_ids = np.arange(c.batch_size)
                    else:
                        incoming_ids = np.arange(len(Z),len(Z)+c.batch_size)
                        Z = np.vstack((Z,arrival_Z))
                else:
                    arrival_Z = Z[:c.batch_size]
                    incoming_ids = np.arange(c.batch_size)
                real = np.zeros(c.batch_size,dtype=bool)
                real[rorigin.permutation(c.batch_size)[:nreal]] = True
                synthetic_uniform = rsyn.random(c.batch_size)
                real_y = (rreal.random(c.batch_size)<sigmoid(arrival_Z@truth)).astype(float)
                if mode=='replace':
                    pool_ids,origins = incoming_ids,real
                    initial_flags = np.zeros(c.batch_size,dtype=bool)
                else:
                    pool_ids = np.r_[pool_ids,incoming_ids]
                    origins = np.r_[origins,real]
                    initial_flags = np.r_[initial_flags,np.zeros(c.batch_size,dtype=bool)]
                for name in names:
                    y = (synthetic_uniform<sigmoid(arrival_Z@states[name])).astype(float)
                    y[real] = real_y[real]
                    labels[name] = y if mode=='replace' else np.r_[labels[name],y]
            priorities = rtie.random(len(pool_ids))
            matched_counts = {}
            for name in names:
                previous = states[name]
                y = labels[name]
                selection = None
                skip = False
                if g and name.startswith('method1_'):
                    policy = name.removeprefix('method1_')
                    selection = select_pool(Z,pool_ids,y,reference_Z,anchor,thresholds[policy],
                        cap=c.cap if policy=='adaptive' else 1.,ridge=c.ridge,
                        search_budget=c.search_budget,n_min=2*(c.d+1),initial=previous,
                        tie_priority=priorities,fitter=fitted)
                    skip = selection.mask is None
                    mask = np.zeros(len(y),dtype=bool) if skip else selection.mask
                    theta = previous.copy() if skip else selection.theta
                    matched_counts[policy] = int(mask.sum())
                elif g and name.startswith('random_'):
                    policy = name.removeprefix('random_')
                    count = matched_counts[policy]
                    mask = np.zeros(len(y),dtype=bool)
                    skip = count == 0
                    if count:
                        rr = rrandom_fixed if policy=='fixed' else rrandom_adaptive
                        mask[rr.choice(len(y),count,replace=False)] = True
                        counts,successes = row_stats(pool_ids[mask],y[mask],len(Z))
                        theta = fitted(Z,counts,successes,c.ridge,previous).theta
                    else:
                        theta = previous.copy()
                else:
                    mask = np.ones(len(y),dtype=bool)
                    if not g:
                        theta = anchor.copy()
                    else:
                        counts,successes = row_stats(pool_ids,y,len(Z))
                        theta = fitted(Z,counts,successes,c.ridge,previous).theta
                states[name] = theta
                r = result[name]
                r['parameters'][g,s] = theta
                if evaluate_each_generation or g in (0,c.generations-1):
                    for key,value in risk(theta).items():
                        r[key][g,s] = value
                r['true_prevalence'][g,s] = truth_prob.mean()
                r['pool_size'][g,s],r['selected_count'][g,s] = len(y),mask.sum()
                r['retained_fraction'][g,s] = mask.mean()
                r['skipped'][g,s] = skip
                r['reference_kl'][g,s] = predictive_kl(reference_logits,reference_Z@theta)
                r['positive_labels_selected'][g,s] = y[mask].sum()
                fresh = origins & ~initial_flags
                for key,source in (('real',origins),('synthetic',~origins),('fresh_real',fresh)):
                    available,selected = source.sum(),source[mask].sum()
                    r[f'{key}_available'][g,s],r[f'{key}_selected'][g,s] = available,selected
                    r[f'{key}_retention'][g,s] = selected/available if available else np.nan
                if selection:
                    r['full_kl'][g,s],r['selected_kl'][g,s] = selection.full_kl,selection.chosen_kl
                    r['delta_used'][g,s],r['relaxed'][g,s] = selection.delta_used,selection.relaxed
                    r['selection_fits'][g,s] = selection.fits
            if controls:
                if g and mode=='replenish' and nreal:
                    first_y = labels[names[0]]  # real rows agree in every learner world
                    counts,successes = row_stats(pool_ids[origins],first_y[origins],len(Z))
                    oracle_theta = fitted(Z,counts,successes,c.ridge,oracle_theta).theta
                for name,theta in (('oracle_real',oracle_theta),('frozen_initial',anchor)):
                    r = result[name]
                    r['parameters'][g,s] = theta
                    if evaluate_each_generation or g in (0,c.generations-1):
                        for key,value in risk(theta).items():
                            r[key][g,s] = value
                    r['true_prevalence'][g,s] = truth_prob.mean()
    return result
