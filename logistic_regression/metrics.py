"""Population conditional-distribution and across-run variance diagnostics."""
import numpy as np
from .model import sigmoid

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

def conditional_moments(theta, order=100):
    """Population moments over X ~ N(0,I), integrated in one dimension."""
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    scale = np.linalg.norm(theta[..., :-1], axis=-1)
    p = sigmoid(theta[..., -1, None] + np.sqrt(2)*scale[..., None]*nodes)
    weights = weights/np.sqrt(np.pi)
    mean = p @ weights
    noise = (p*(1-p)) @ weights
    spread = (p*p) @ weights - mean*mean
    return mean, noise, spread

def training_variance(p):
    """Mean sample variance across runs, with delete-one-run jackknife SE.

    Input shape: (generation, independent training run, shared input).
    Shared inputs are held fixed when calculating uncertainty across runs.
    """
    n = p.shape[1]
    if n < 3:
        raise ValueError('at least three independent runs are required')
    mean = p.mean(axis=1)
    square = (p*p).mean(axis=2)
    total = square.sum(axis=1)
    mean_square = (mean*mean).mean(axis=1)
    cross = (p*mean[:, None, :]).mean(axis=2)
    variance = (total-n*mean_square)/(n-1)
    leave_one = (total[:, None]-square - (
        n*n*mean_square[:, None]-2*n*cross+square)/(n-1))/(n-2)
    se = np.sqrt((n-1)/n * ((leave_one-leave_one.mean(axis=1)[:, None])**2).sum(axis=1))
    return variance, se
