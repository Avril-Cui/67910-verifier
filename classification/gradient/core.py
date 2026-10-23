"""No row origins, mixture fraction, trusted validation labels, or test data."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, row_stats, sigmoid, predictive_kl

FRACTIONS = (1., .75, .5, .25, .125, 0.)


def gradients(theta, Z, y):
    return (sigmoid(Z@theta)-y)[:, None]*Z


def directional_score(row_gradients, displacement, hessian, z=0.):
    projections = row_gradients@displacement
    mean = float(projections.mean())
    se = float(projections.std(ddof=1)/np.sqrt(len(projections)))
    curvature = .5*float(displacement@hessian@displacement)
    return mean+z*se+curvature


def propose_half(theta, hessian, history_size, Z, y, guide_gradients, ridge,
                 delta, reference_Z, z=0.):
    """Rank one half using only the opposite half's aggregate gradient.

    Candidate masks have predeclared retention fractions. A local Newton model
    approximates their fitted updates. The other half supplies a directional
    score plus a curvature penalty and optional empirical SE penalty. Ranking
    adapts to the guide, so the SE penalty is NOT an honest confidence bound.
    """
    own = gradients(theta, Z, y)
    guide = guide_gradients.mean(axis=0)
    direction = np.linalg.solve(hessian, guide)
    alignment = own@direction
    order = np.argsort(-alignment, kind='stable')
    p = sigmoid(Z@theta)
    prior_curvature = history_size*(hessian-ridge*np.eye(len(theta)))
    best_score = 0.
    best = np.zeros(len(y), dtype=bool)
    for fraction in FRACTIONS[:-1]:
        k = max(1, round(fraction*len(y)))
        mask = np.zeros(len(y), dtype=bool)
        mask[order[:k]] = True
        total = history_size+k
        H = (prior_curvature+Z[mask].T@((p[mask]*(1-p[mask]))[:, None]*Z[mask]))/total
        H += ridge*np.eye(len(theta))
        g = (own[mask].sum(axis=0)+k*ridge*theta)/total
        displacement = -np.linalg.solve(H, g)
        if predictive_kl(reference_Z@theta, reference_Z@(theta+displacement)) > delta:
            continue
        score = directional_score(guide_gradients, displacement, hessian, z)
        if score < best_score:
            best_score, best = score, mask
    return best


@dataclass
class Selection:
    mask: np.ndarray
    fitted: object
    kl: float
    fold_masks: np.ndarray
    fold_scores: np.ndarray
    fits: int


def select_gradient(Z, ids, y, history_counts, history_successes, previous_fit,
                    reference_Z, delta, fold_assignment, z=0., ridge=1e-4):
    """Cross-fit two proposals, verify each score, then refit and KL-check union.

    History is immutable. If a union violates KL, try verified single-fold
    options in score order; otherwise admit nothing. The final fitted model is
    always trained on precisely the reported history + admitted rows.
    """
    folds = np.asarray(fold_assignment)
    if (not np.isfinite(delta) or delta <= 0 or not np.isfinite(z) or z < 0
            or len(folds) != len(ids) or not np.isin(folds, [0, 1]).all()
            or min(np.sum(folds == j) for j in (0, 1)) < 2):
        raise ValueError('invalid cross-fitting setup')
    theta, H = previous_fit.theta, previous_fit.hessian
    arrival_Z = Z[ids]
    row_gradients = gradients(theta, arrival_Z, y)
    masks = np.zeros((2, len(y)), dtype=bool)
    scores = np.zeros(2)
    fitted_halves = {}
    fits = 0

    def refit(mask):
        nonlocal fits
        counts, successes = row_stats(ids[mask], y[mask], len(Z))
        fits += 1
        return fit(Z, history_counts+counts, history_successes+successes, ridge, theta)

    for j in (0, 1):
        rows = np.flatnonzero(folds == j)
        guide = row_gradients[folds != j]
        proposed = propose_half(theta, H, history_counts.sum(), arrival_Z[rows], y[rows],
                                guide, ridge, delta, reference_Z, z)
        if not proposed.any():
            continue
        mask = np.zeros(len(y), dtype=bool)
        mask[rows[proposed]] = True
        candidate = refit(mask)
        score = directional_score(guide, candidate.theta-theta, H, z)
        D = predictive_kl(reference_Z@theta, reference_Z@candidate.theta)
        if score < 0 and D <= delta*(1+1e-9):
            masks[j], scores[j], fitted_halves[j] = mask, score, candidate
    union = masks.any(axis=0)
    if union.any():
        # A union of feasible half updates is not necessarily KL-feasible.
        if len(fitted_halves) == 1:
            final = next(iter(fitted_halves.values()))
        else:
            final = refit(union)
        D = predictive_kl(reference_Z@theta, reference_Z@final.theta)
        if D <= delta*(1+1e-9):
            return Selection(union, final, D, masks, scores, fits)
    for j in np.argsort(scores):
        if j in fitted_halves:
            candidate = fitted_halves[j]
            D = predictive_kl(reference_Z@theta, reference_Z@candidate.theta)
            if D <= delta*(1+1e-9):
                return Selection(masks[j], candidate, D, masks, scores, fits)
    return Selection(np.zeros(len(y), dtype=bool), previous_fit, 0., masks, scores, fits)


def arrival_gradient_step(theta, Z, y, reference_Z, step=.1, delta=.02, ridge=1e-4):
    """One Fisher-preconditioned full-arrival gradient step, with KL backtracking.

    This baseline does not refit growing history. Ridge and a tiny numerical
    floor stabilize the empirical Fisher matrix; it uses all observed labels.
    """
    if not 0 < step <= 1 or delta <= 0:
        raise ValueError('invalid gradient-step configuration')
    p = sigmoid(Z@theta)
    H = Z.T@((p*(1-p))[:, None]*Z)/len(y)+ridge*np.eye(len(theta))
    g = gradients(theta, Z, y).mean(axis=0)+ridge*theta
    direction = -np.linalg.solve(H, g)
    fraction = step
    while fraction >= 2**-30:
        candidate = theta+fraction*direction
        D = predictive_kl(reference_Z@theta, reference_Z@candidate)
        if D <= delta*(1+1e-9):
            return candidate, D, fraction
        fraction *= .5
    return theta.copy(), 0., 0.
