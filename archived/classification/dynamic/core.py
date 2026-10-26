"""Protected-history selection. The selector has no origin or validation labels."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, row_stats, sigmoid, predictive_kl


def logits_from_prob(p):
    p = np.clip(p, 1e-12, 1-1e-12)
    return np.log(p)-np.log1p(-p)


def losses(p, y):
    logits = logits_from_prob(p)
    return np.logaddexp(0., logits)-y*logits


def update_reference(reference, candidate, validation_reference, validation_candidate,
                     validation_y, policy, eta=.2, margin=1e-4, z=2.58):
    """EMA in probability space; a paired empirical gate is NOT a sequential CI.

    EMA uses no validation feedback. Gated updates require mean paired validation
    improvement > z * paired SE + margin. The finite holdout is reused, so this
    conservative-looking rule still has no adaptive generalization guarantee.
    """
    if policy not in ('frozen', 'ema', 'gated') or not 0 < eta <= 1:
        raise ValueError('invalid reference policy')
    difference = losses(validation_candidate, validation_y)-losses(validation_reference, validation_y)
    improvement = -float(difference.mean())
    threshold = margin+z*float(difference.std(ddof=1)/np.sqrt(len(difference)))
    promoted = policy == 'ema' or (policy == 'gated' and improvement > threshold)
    if promoted:
        return ((1-eta)*reference+eta*candidate,
                (1-eta)*validation_reference+eta*validation_candidate,
                True, improvement, threshold)
    return reference.copy(), validation_reference.copy(), False, improvement, threshold


@dataclass
class Admission:
    mask: np.ndarray
    theta: np.ndarray
    kl: float
    full_kl: float
    fits: int
    feasible: bool


def select_arrivals(Z, ids, y, history_counts, history_successes, reference_Z,
                    reference_prob, delta, initial, ridge=1e-4, budget=24,
                    tie_priority=None):
    """Delete arrivals only; refit history + each visited subset exactly.

    One influence-ranked greedy path, so admission count need not be globally
    maximal. History sufficient statistics cannot be removed. No mean-cap rescue
    is used, so all references are compared at the same declared KL tolerance.
    """
    if (delta <= 0 or not np.isfinite(delta) or budget < 1
            or len(ids) != len(y) or history_counts.sum() < Z.shape[1]+1):
        raise ValueError('invalid admission configuration')
    ref_logits = logits_from_prob(reference_prob)
    priorities = np.arange(len(ids)) if tie_priority is None else np.asarray(tie_priority)
    counts, successes = row_stats(ids, y, len(Z))
    counts += history_counts
    successes += history_successes
    mask = np.ones(len(y), dtype=bool)
    chunk = max(1, int(np.ceil(len(ids)/budget)))
    current = fit(Z, counts, successes, ridge, initial)
    full_kl = predictive_kl(ref_logits, reference_Z@current.theta)
    fits = 1
    while True:
        kl = predictive_kl(ref_logits, reference_Z@current.theta)
        if kl <= delta*(1+1e-9):
            return Admission(mask, current.theta, kl, full_kl, fits, True)
        if not mask.any():
            # No feasible candidate on this path: preserve history and model.
            return Admission(mask, initial.copy(), kl, full_kl, fits, False)
        gradient = reference_Z.T@(sigmoid(reference_Z@current.theta)-reference_prob)/len(reference_Z)
        direction = np.linalg.solve(current.hessian, gradient)
        rows = np.flatnonzero(mask)
        scores = (sigmoid(Z[ids[rows]]@current.theta)-y[rows])*(Z[ids[rows]]@direction)
        order = np.lexsort((priorities[rows], scores))
        removed = rows[order[:chunk]]
        mask[removed] = False
        counts -= np.bincount(ids[removed], minlength=len(Z))
        successes -= np.bincount(ids[removed], weights=y[removed], minlength=len(Z))
        current = fit(Z, counts, successes, ridge, current.theta)
        fits += 1
