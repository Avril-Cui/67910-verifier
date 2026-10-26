"""Stable logistic fits from row-count sufficient statistics (NumPy only)."""
from dataclasses import dataclass
import numpy as np


def sigmoid(z):
    return np.exp(-np.logaddexp(0., -np.asarray(z)))


def objective(theta, Z, counts, successes, ridge):
    logits = Z @ theta
    return float((counts @ np.logaddexp(0., logits) - successes @ logits) / counts.sum()
                 + .5 * ridge * (theta @ theta))


@dataclass
class Fit:
    theta: np.ndarray
    hessian: np.ndarray
    iterations: int
    gradient_norm: float


def fit(Z, counts, successes, ridge=1e-4, initial=None, tolerance=1e-8, max_iter=60):
    """Minimize mean cross-entropy + ridge*||theta||²/2, including intercept.

    counts[j] is the number of occurrences of input Z[j]; successes[j] is
    their sum of binary labels. This exactly compresses repeated fixed designs.
    """
    Z, counts, successes = np.asarray(Z), np.asarray(counts), np.asarray(successes)
    if ridge <= 0 or not np.isfinite(ridge):
        raise ValueError('ridge must be finite and positive')
    if (counts.shape != successes.shape or counts.shape != (len(Z),)
            or np.any(counts < 0) or np.any(successes < 0)
            or np.any(successes > counts) or counts.sum() <= 0):
        raise ValueError('invalid row counts or label sums')
    active = counts > 0
    if not active.all():
        Z, counts, successes = Z[active], counts[active], successes[active]
    total = counts.sum()
    theta = np.zeros(Z.shape[1]) if initial is None else np.asarray(initial).copy()
    identity = np.eye(Z.shape[1])
    for iteration in range(max_iter):
        logits = Z @ theta
        p = sigmoid(logits)
        gradient = Z.T @ (counts*p-successes)/total + ridge*theta
        hessian = Z.T @ ((counts*p*(1-p))[:,None]*Z)/total + ridge*identity
        norm = float(np.max(np.abs(gradient)))
        if norm <= tolerance:
            return Fit(theta, hessian, iteration, norm)
        step = np.linalg.solve(hessian, gradient)
        before = float((counts @ np.logaddexp(0.,logits)-successes @ logits)/total
                       + .5*ridge*(theta@theta))
        descent = float(gradient @ step)
        fraction = 1.
        while fraction > 2**-30:
            candidate = theta-fraction*step
            if objective(candidate,Z,counts,successes,ridge) <= before-1e-4*fraction*descent+1e-15:
                theta = candidate
                break
            fraction *= .5
        else:
            raise RuntimeError('Newton line search failed')
    raise RuntimeError(f'logistic fit did not converge: gradient={norm:g}')


def row_stats(ids, labels, size):
    return (np.bincount(ids,minlength=size).astype(float),
            np.bincount(ids,weights=labels,minlength=size))


def predictive_kl(reference_logits, logits):
    """Mean KL(Bernoulli(reference) || Bernoulli(model)), stable at extreme logits."""
    p = sigmoid(reference_logits)
    result = np.mean(np.logaddexp(0.,logits)-np.logaddexp(0.,reference_logits)
                     - p*(logits-reference_logits))
    return max(float(result),0.)


def prevalence_intercept(target, slope_norm):
    """Set population prevalence under Gaussian inputs using Gaussian quadrature."""
    if not 0 < target < 1:
        raise ValueError('prevalence must be in (0,1)')
    nodes, weights = np.polynomial.hermite.hermgauss(80)
    low, high = -40., 40.
    for _ in range(70):
        middle = (low+high)/2
        mass = weights @ sigmoid(np.sqrt(2)*slope_norm*nodes+middle)/np.sqrt(np.pi)
        if mass < target:
            low = middle
        else:
            high = middle
    return (low+high)/2


def evaluate(theta, Z, truth_logits, truth_prob=None):
    p_star = sigmoid(truth_logits) if truth_prob is None else truth_prob
    logits = Z @ theta
    p = sigmoid(logits)
    ce = float(np.mean(np.logaddexp(0.,logits)-p_star*logits))
    entropy_star = float(np.mean(np.logaddexp(0.,truth_logits)-p_star*truth_logits))
    positive = logits >= 0
    return dict(cross_entropy=ce, excess_ce=max(ce-entropy_star,0.),
                accuracy=float(np.mean(np.where(positive,p_star,1-p_star))),
                brier=float(np.mean((p-p_star)**2+p_star*(1-p_star))),
                prevalence=float(p.mean()),
                predictive_entropy=float(np.mean(np.logaddexp(0.,logits)-p*logits)),
                minority_recall=float(np.sum(p_star*positive)/np.sum(p_star)),
                parameter_norm=float(np.linalg.norm(theta)))
