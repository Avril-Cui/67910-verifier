"""Observed-data learners and a separate, provenance-aware simulator.

The simulator shares exogenous draws; each learner generates its own synthetic
labels. Learner functions never receive a source mask, mixture ratio, or truth.
"""
from dataclasses import dataclass, asdict
import numpy as np
from classification.model import fit, sigmoid, predictive_kl, prevalence_intercept
from classification.method2.model import fit_regularized, objective_gradient_hessian
from classification.method2.annealing.core import Update
from classification.simulation import augment

METHODS = ('random_budget', 'kl_frozen', 'kl_previous', 'confidence',
           'constant_kl', 'scheduled_kl', 'scheduled_gradient',
           'all_arrivals', 'frozen_initial', 'oracle_real')
SCALARS = ('excess_ce', 'cross_entropy', 'sampled_ce', 'reverse_kl', 'tv',
           'hellinger_squared', 'js', 'excess_brier', 'brier', 'accuracy',
           'positive_precision', 'minority_recall', 'predicted_prevalence',
           'conditional_variance', 'step_kl', 'anchor_kl', 'selected_real_share',
           'retained_real_fraction', 'selected_count', 'fit_count',
           'gradient_norm', 'selection_kl', 'random_candidate_kl', 'update_value')


@dataclass(frozen=True)
class Config:
    d: int = 5
    initial_size: int = 200
    arrivals: int = 400
    fresh_count: int = 80
    budget: int = 200
    rounds: int = 100
    reference_size: int = 256
    test_size: int = 2048
    prevalence: float = .5
    ridge: float = 1e-4
    search_steps: int = 8

    def validate(self):
        if (self.d < 1 or self.initial_size <= self.d+1
                or not self.d+1 < self.budget <= self.arrivals
                or not 0 <= self.fresh_count <= self.arrivals
                or self.rounds < 1 or self.reference_size < 1 or self.test_size < 1
                or not 0 < self.prevalence < 1 or self.ridge <= 0
                or self.search_steps < 1):
            raise ValueError('invalid configuration')


@dataclass
class Choice:
    indices: np.ndarray
    theta: np.ndarray
    kl: float
    random_kl: float
    fits: int
    gradient_norm: float


def budget_select(Z, y, R, anchor, budget, priority, ridge=1e-4,
                  steps=8, initial=None):
    """Greedy deletion to exactly N rows, compared to a uniform N-row start.

Influence scores only rank deletions. Every final candidate is fitted exactly.
Select the candidate with lower *exact* predictive KL. This is a heuristic, not
a global subset optimum or a threshold-feasibility guarantee.
"""
    if not Z.shape[1] < budget <= len(y) or steps < 1:
        raise ValueError('invalid selection budget')
    ref = R @ anchor
    random_indices = np.argsort(priority, kind='stable')[:budget]
    random_fit = fit(Z[random_indices], np.ones(budget), y[random_indices], ridge, initial)
    random_kl = predictive_kl(ref, R @ random_fit.theta)
    current = fit(Z, np.ones(len(y)), y, ridge, initial)
    rows = np.arange(len(y))
    fits = 2
    chunk = max(1, int(np.ceil((len(y)-budget)/steps)))
    while len(rows) > budget:
        derivative = R.T @ (sigmoid(R @ current.theta)-sigmoid(ref))/len(R)
        direction = np.linalg.solve(current.hessian, derivative)
        scores = (sigmoid(Z[rows] @ current.theta)-y[rows])*(Z[rows] @ direction)
        order = np.lexsort((priority[rows], scores))
        remove = min(chunk, len(rows)-budget)
        rows = rows[order[remove:]]
        current = fit(Z[rows], np.ones(len(rows)), y[rows], ridge, current.theta)
        fits += 1
    D = predictive_kl(ref, R @ current.theta)
    if random_kl < D:
        rows, current, D = random_indices, random_fit, random_kl
    return Choice(rows, current.theta, D, random_kl, fits, current.gradient_norm)


def confidence_indices(Z, y, anchor, budget, priority):
    """Frozen reference confidence in the *observed* label, not a verifier.

This adapts the LSF confidence idea; it has no learned diffusion embedding and
is explicitly not an implementation of that paper's full method.
"""
    p = sigmoid(Z @ anchor)
    score = np.where(y > .5, p, 1-p)
    return np.lexsort((priority, -score))[:budget]


def metric_values(theta, Z, truth, labels):
    a, b = Z @ truth, Z @ theta
    q, p = sigmoid(a), sigmoid(b)
    lq1, lq0 = -np.logaddexp(0., -a), -np.logaddexp(0., a)
    lp1, lp0 = -np.logaddexp(0., -b), -np.logaddexp(0., b)
    forward = np.mean(q*(lq1-lp1)+(1-q)*(lq0-lp0))
    reverse = np.mean(p*(lp1-lq1)+(1-p)*(lp0-lq0))
    lm1, lm0 = np.logaddexp(lp1,lq1)-np.log(2), np.logaddexp(lp0,lq0)-np.log(2)
    positive = b >= 0
    selected = positive.sum()
    return dict(excess_ce=max(float(forward),0.),
        cross_entropy=float(np.mean(np.logaddexp(0.,b)-q*b)),
        sampled_ce=float(np.mean(np.logaddexp(0.,b)-labels*b)),
        reverse_kl=max(float(reverse),0.), tv=float(np.abs(p-q).mean()),
        hellinger_squared=float(.5*np.mean((np.sqrt(p)-np.sqrt(q))**2
                                           +(np.sqrt(1-p)-np.sqrt(1-q))**2)),
        js=max(float(.5*np.mean(p*(lp1-lm1)+(1-p)*(lp0-lm0)
                                +q*(lq1-lm1)+(1-q)*(lq0-lm0))),0.),
        excess_brier=float(np.mean((p-q)**2)),
        brier=float(np.mean((p-q)**2+q*(1-q))),
        accuracy=float(np.mean(np.where(positive,q,1-q))),
        positive_precision=float(q[positive].mean()) if selected else np.nan,
        minority_recall=float(q[positive].sum()/q.sum()),
        predicted_prevalence=float(p.mean()), conditional_variance=float((p*(1-p)).mean()))


def simulate(c, settings, seed, start, count, methods=METHODS,
             final_only=False, save_indices=True):
    """Simulate independent trajectories indexed by absolute run ID.

Evaluation, arrivals, initialization, reference inputs and selection priorities
have separate RNG streams, so changing evaluation size cannot change training.
All tasks share one true orientation, enabling meaningful across-run variance.
"""
    c.validate()
    if set(methods)-set(METHODS):
        raise ValueError('unknown method')
    shape = (count, c.rounds+1)
    result = {m: {k: np.full(shape, np.nan) for k in SCALARS} for m in methods}
    for m in methods:
        result[m]['parameters'] = np.empty(shape+(c.d+1,))
        if save_indices:
            result[m]['indices'] = np.full(shape+(c.budget,), -1, dtype=np.int32)
    truth = np.r_[1.5, np.zeros(c.d-1), prevalence_intercept(c.prevalence,1.5)]
    for local, s in enumerate(range(start,start+count)):
        r0, ra, rr, rt, rp = [np.random.default_rng([seed,s,j]) for j in range(5)]
        Z0 = augment(r0.normal(size=(c.initial_size,c.d)))
        y0 = (r0.random(c.initial_size) < sigmoid(Z0@truth)).astype(float)
        initial = fit(Z0,np.ones(c.initial_size),y0,c.ridge).theta
        R = augment(rr.normal(size=(c.reference_size,c.d)))
        test = augment(rt.normal(size=(c.test_size,c.d)))
        test_y = (rt.random(c.test_size)<sigmoid(test@truth)).astype(float)
        state = {m: initial.copy() for m in methods}
        real_Z, real_y = [Z0], [y0]
        for n in range(c.rounds+1):
            if n:
                Z = augment(ra.normal(size=(c.arrivals,c.d)))
                origin = np.zeros(c.arrivals,dtype=bool)
                origin[ra.permutation(c.arrivals)[:c.fresh_count]] = True
                fresh_y = (ra.random(c.arrivals)<sigmoid(Z@truth)).astype(float)
                uniform = ra.random(c.arrivals)
                priority = rp.random(c.arrivals)
                random_indices = np.argsort(priority,kind='stable')[:c.budget]
                real_Z.append(Z[origin]); real_y.append(fresh_y[origin])
            for m in methods:
                prev = state[m]
                stats = dict(selected_count=c.initial_size if not n else 0,
                             fit_count=0, gradient_norm=np.nan)
                ids = None
                if not n or m == 'frozen_initial':
                    theta = initial.copy()
                elif m == 'oracle_real':
                    O, v = np.vstack(real_Z), np.concatenate(real_y)
                    fitted = fit(O,np.ones(len(v)),v,c.ridge,prev)
                    theta = fitted.theta
                    stats.update(selected_count=len(v),fit_count=1,
                                 gradient_norm=fitted.gradient_norm)
                else:
                    y = (uniform<sigmoid(Z@prev)).astype(float)
                    y[origin] = fresh_y[origin]
                    if m in ('kl_frozen','kl_previous'):
                        anchor = initial if m == 'kl_frozen' else prev
                        choice = budget_select(Z,y,R,anchor,c.budget,priority,c.ridge,
                                               c.search_steps,prev)
                        ids, theta = choice.indices, choice.theta
                        stats.update(fit_count=choice.fits,gradient_norm=choice.gradient_norm,
                                     selection_kl=choice.kl,random_candidate_kl=choice.random_kl)
                    else:
                        ids = (np.arange(c.arrivals) if m == 'all_arrivals' else
                               confidence_indices(Z,y,initial,c.budget,priority)
                               if m == 'confidence' else random_indices)
                        A, v = Z[ids], y[ids]
                        if m in ('constant_kl','scheduled_kl'):
                            strength = Update('kl',**settings[m]).value(n+1)
                            fitted = fit_regularized(A,np.ones(len(v)),v,R,sigmoid(R@prev),
                                                     strength,c.ridge,prev)
                            theta = fitted.theta
                            # Independent original-objective gradient check.
                            _, grad, _ = objective_gradient_hessian(theta,A,np.ones(len(v)),v,
                                R,sigmoid(R@prev),strength,c.ridge)
                            if np.max(np.abs(grad)) > 1.1e-8:
                                raise AssertionError('KL objective stationarity failed')
                            stats['update_value'] = strength
                        elif m == 'scheduled_gradient':
                            step = Update('gradient',**settings[m]).value(n+1)
                            gradient = A.T@(sigmoid(A@prev)-v)/len(v)+c.ridge*prev
                            theta = prev-step*gradient
                            fitted = None
                            stats['update_value'] = step
                        else:
                            fitted = fit(A,np.ones(len(v)),v,c.ridge,prev)
                            theta = fitted.theta
                        stats.update(fit_count=int(fitted is not None),
                                     gradient_norm=fitted.gradient_norm if fitted else np.nan)
                    stats.update(selected_count=len(ids),
                        selected_real_share=float(origin[ids].mean()),
                        retained_real_fraction=float(origin[ids].sum()/c.fresh_count)
                            if c.fresh_count else np.nan)
                    if len(ids) != (c.arrivals if m == 'all_arrivals' else c.budget):
                        raise AssertionError('training budget violated')
                    # Audit fitted subset independently, including selection fits.
                    if m in ('kl_frozen','kl_previous','confidence','random_budget','all_arrivals'):
                        grad = Z[ids].T@(sigmoid(Z[ids]@theta)-y[ids])/len(ids)+c.ridge*theta
                        if np.max(np.abs(grad)) > 1.1e-8:
                            raise AssertionError('selected-data stationarity failed')
                state[m] = theta
                r = result[m]
                r['parameters'][local,n] = theta
                if ids is not None and save_indices and len(ids) == c.budget:
                    r['indices'][local,n] = ids
                stats['step_kl'] = predictive_kl(R@prev,R@theta)
                stats['anchor_kl'] = predictive_kl(R@initial,R@theta)
                for key,value in stats.items():
                    r[key][local,n] = value
        # Vectorization over rounds is faster than repeated test-set operations.
        for m in methods:
            for n in ([c.rounds] if final_only else range(c.rounds+1)):
                for key,value in metric_values(result[m]['parameters'][local,n],test,truth,test_y).items():
                    result[m][key][local,n] = value
    return result


def flatten(result):
    return {m+'__'+k:v for m,r in result.items() for k,v in r.items()}


def unpack(saved):
    methods = sorted({k.split('__')[0] for k in saved})
    return {m:{k.split('__')[1]:saved[k] for k in saved if k.startswith(m+'__')}
            for m in methods}
