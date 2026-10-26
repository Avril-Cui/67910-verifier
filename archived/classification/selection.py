"""Origin-blind predictive-KL pool selection, with exact feasibility checks."""
from dataclasses import dataclass
import numpy as np
from classification.model import fit, row_stats, sigmoid, predictive_kl


@dataclass
class Selection:
    mask: np.ndarray | None
    theta: np.ndarray
    full_kl: float
    chosen_kl: float
    delta_used: float
    relaxed: bool
    fits: int
    visited_min_kl: float


def select_pool(Z, ids, labels, reference_Z, anchor, delta, cap=1., ridge=1e-4,
                search_budget=24, n_min=12, initial=None, tie_priority=None, fitter=fit):
    """Search one batched greedy path; refit every visited subset exactly.

    Rank rows by a first-order leave-one-out change in predictive KL, then delete
    a block. The fixed block size reaches n_min within search_budget deletions.
    Returned feasibility always uses exact fitted KL, never the approximation.
    No truth, provenance, clean arrival labels, or source weights are accepted.
    """
    if (not np.isfinite(delta) or delta <= 0 or not np.isfinite(cap) or cap < 1
            or search_budget < 1 or n_min < Z.shape[1]+1 or n_min > len(ids)):
        raise ValueError('invalid selection configuration')
    if tie_priority is None:
        tie_priority = np.arange(len(ids))
    reference_logits = reference_Z @ anchor
    p0 = sigmoid(reference_logits)
    mask = np.ones(len(ids),dtype=bool)
    counts, successes = row_stats(ids,labels,len(Z))
    current = fitter(Z,counts,successes,ridge,initial)
    full_kl = predictive_kl(reference_logits, reference_Z @ current.theta)
    best_kl, best_mask, best_theta = full_kl, mask.copy(), current.theta.copy()
    chunk = max(1,int(np.ceil((len(ids)-n_min)/search_budget)))
    fits = 1
    while True:
        D = predictive_kl(reference_logits,reference_Z @ current.theta)
        if D < best_kl:
            best_kl,best_mask,best_theta = D,mask.copy(),current.theta.copy()
        if D <= delta*(1+1e-10):
            return Selection(mask,current.theta,full_kl,D,delta,False,fits,best_kl)
        if mask.sum() <= n_min or fits > search_budget:
            break
        derivative = reference_Z.T @ (sigmoid(reference_Z @ current.theta)-p0)/len(reference_Z)
        direction = np.linalg.solve(current.hessian,derivative)
        rows = np.flatnonzero(mask)
        p = sigmoid(Z @ current.theta)
        # Removing row i gives approximately H^{-1}[(p_i-y_i)z_i+ridge*theta]/(N-1).
        # The ridge term and denominator are common to all rankings.
        scores = (p[ids[rows]]-labels[rows])*(Z[ids[rows]] @ direction)
        order = np.lexsort((np.asarray(tie_priority)[rows],scores))
        removed = rows[order[:min(chunk,len(rows)-n_min)]]
        mask[removed] = False
        counts -= np.bincount(ids[removed],minlength=len(Z))
        successes -= np.bincount(ids[removed],weights=labels[removed],minlength=len(Z))
        current = fitter(Z,counts,successes,ridge,current.theta)
        fits += 1
    if best_kl <= cap*delta*(1+1e-10):
        return Selection(best_mask,best_theta,full_kl,best_kl,max(delta,best_kl),
                         best_kl>delta,fits,best_kl)
    # Caller freezes its previous model, and the matched control skips too.
    return Selection(None, np.asarray(initial if initial is not None else anchor).copy(),
                     full_kl,np.nan,delta,False,fits,best_kl)
