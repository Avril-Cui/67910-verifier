"""Convex forward-KL logistic optimization using exact soft-target augmentation."""
import numpy as np
from classification.model import Fit, fit, sigmoid, predictive_kl


def objective_gradient_hessian(theta, Z, counts, successes, reference_Z,
                               reference_prob, strength, ridge=1e-4):
    """Mean data CE + strength * mean KL(reference || model) + ridge/2 ||theta||²."""
    logits = Z@theta
    p = sigmoid(logits)
    total = counts.sum()
    value = float((counts@np.logaddexp(0.,logits)-successes@logits)/total
                  + .5*ridge*(theta@theta))
    gradient = Z.T@(counts*p-successes)/total+ridge*theta
    hessian = Z.T@((counts*p*(1-p))[:,None]*Z)/total+ridge*np.eye(len(theta))
    if strength:
        a = reference_Z@theta
        q = np.asarray(reference_prob)
        # q log q +(1-q) log(1-q), with exact continuous limits at 0 and 1.
        negative_entropy = np.zeros(len(q))
        interior = (q > 0)&(q < 1)
        negative_entropy[interior] = (q[interior]*np.log(q[interior])
            +(1-q[interior])*np.log1p(-q[interior]))
        value += strength*float(np.mean(np.logaddexp(0.,a)-q*a+negative_entropy))
        pref = sigmoid(a)
        gradient += strength*(reference_Z.T@(pref-q))/len(q)
        hessian += strength*(reference_Z.T@((pref*(1-pref))[:,None]*reference_Z))/len(q)
    return value, gradient, hessian


def fit_regularized(Z, counts, successes, reference_Z=None, reference_prob=None,
                    strength=0., ridge=1e-4, initial=None, tolerance=1e-8):
    """Exactly equivalent normalized pseudo-observations, not a surrogate KL.

    Total augmented observation mass is 1+strength. Divide ridge and solver
    tolerance by that mass so rescaling the objective leaves the stated ridge
    and original-objective stationarity tolerance unchanged. Constant teacher
    entropy is irrelevant to the optimizer. The fitted problem is strictly
    convex for ridge > 0. Lambda zero delegates to the original solver exactly.
    """
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('strength must be finite and nonnegative')
    if strength == 0:
        return fit(Z,counts,successes,ridge,initial,tolerance=tolerance)
    R,q = np.asarray(reference_Z),np.asarray(reference_prob)
    if (R.ndim != 2 or R.shape[1] != Z.shape[1] or len(R) < 1
            or q.shape != (len(R),) or not np.isfinite(q).all()
            or not np.isfinite(R).all() or np.any(q < 0) or np.any(q > 1)):
        raise ValueError('invalid predictive reference')
    total = counts.sum()
    if total <= 0:
        raise ValueError('empty supervised dataset')
    mass = 1+strength
    augmented_Z = np.vstack((Z,R))
    augmented_counts = np.r_[counts/total,np.full(len(R),strength/len(R))]
    augmented_successes = np.r_[successes/total,strength*q/len(R)]
    fitted = fit(augmented_Z,augmented_counts,augmented_successes,ridge/mass,
                 initial,tolerance=tolerance/mass)
    return Fit(fitted.theta,mass*fitted.hessian,fitted.iterations,mass*fitted.gradient_norm)
