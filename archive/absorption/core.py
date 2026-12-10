"""Tractable screening battery for the absorption (update) loss: which non-neural learner reproduces the language
model's leftover gap?

Data: high-dimensional linear regression with a power-law spectrum. x = z * sqrt(s), s_i = i^-alpha, y = <theta*, x> + e,
e ~ N(0, sigma^2). Risk is the excess test MSE, R(theta) = sum_i s_i (theta_i - theta*_i)^2.

One generation fits N rows, fN fresh and (1-f)N synthetic (fresh inputs, labels <theta_{n-1}, x> + e: exact samples of
the previous model's predictive Gaussian), with a function-space anchor on contexts nu (the batch inputs plus `extra`
fresh unlabeled inputs):

    L(theta) = mean_batch (y - <theta, x>)^2 + lam * mean_nu (<theta - theta_{n-1}, c>)^2     (+ ridge ||theta||^2)

For a Gaussian predictive with fixed variance this is the KL anchor of the paper (both terms are 1/(2 sigma^2) times
these), so the growing schedule lam_n = (1 + n f^2)/f - 1 is the paper's.

Learners differ in how the fit is solved and parameterized:
    exact     the minimizer (unique: ridge > 0 or contexts span R^D; otherwise the one closest to theta_{n-1})
    gd        T steps of gradient descent from the warm start theta_{n-1}
    dln       a diagonal linear network theta = u*u - v*v, T steps of gradient descent on (u, v) from the warm start

The yardstick (learning curve) fits m real rows from scratch with the same parameterization, early-stopped (or, for
ridge, regularization tuned) at its oracle best, the analogue of the language model's sweep with early stopping.
"""
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass(frozen=True)
class Problem:
    dim: int = 400
    alpha: float = 1.5          # spectrum s_i = i^-alpha
    source: float = 1.0         # theta*_i ~ i^-source / sqrt(...) scale, see theta_star
    sigma: float = 0.5

    def spectrum(self):
        return np.arange(1, self.dim + 1, dtype=float) ** -self.alpha

    def theta_star(self):
        t = np.arange(1, self.dim + 1, dtype=float) ** (-self.source / 2)
        return t / np.sqrt(np.sum(self.spectrum() * t * t))   # signal variance 1

    def inputs(self, rng, n):
        return rng.standard_normal((n, self.dim)) * np.sqrt(self.spectrum())

    def risk(self, theta):
        d = theta - self.theta_star()
        return float(np.sum(self.spectrum() * d * d))


@dataclass(frozen=True)
class Learner:
    solver: str = 'gd'          # exact | gd | dln
    steps: int = 100            # gd / dln steps per generation
    lr: float = 0.5             # in units of 1 / smoothness
    ridge: float = 0.0          # re-applied every generation (exact solver)
    init: float = 0.05          # dln initialization scale
    yard_steps: int = 4000      # longest path for the early-stopped yardstick
    tune: bool = True           # plain fits oracle-tuned (ridge / early stopping); False: plain least squares


def _state_theta(learner, state):
    if learner.solver == 'dln':
        u, v = state
        return u * u - v * v
    return state


def initial_state(learner, dim):
    if learner.solver == 'dln':
        return (np.full(dim, learner.init), np.full(dim, learner.init))
    return np.zeros(dim)


def fit(learner, state, X, y, C=None, target=None, lam=0.0, ridge=None, steps=None, path_risk=None, center=None):
    """One fit from `state`. C / target: anchor contexts and the previous model's predictions on them.
    path_risk: callable theta -> risk; then gradient descent records the best risk along the path (yardstick)."""
    ridge = learner.ridge if ridge is None else ridge
    n = len(X)
    H = X.T @ X / n
    b = X.T @ y / n
    if C is not None and lam > 0:
        K = C.T @ C / len(C)
        H_all, b_all = H + lam * K, b + lam * C.T @ target / len(C)
    else:
        H_all, b_all = H, b
    if center is not None and ridge:      # ridge toward `center` instead of 0: fold it into the quadratic
        H_all, b_all, ridge = H_all + ridge * np.eye(len(b)), b_all + ridge * center, 0.0
    if learner.solver == 'exact':
        A = H_all + ridge * np.eye(len(b))
        theta0 = _state_theta(learner, state)
        # minimizer closest to theta0 when A is singular: theta0 + pinv(A) (b - A theta0)
        return theta0 + np.linalg.lstsq(A, b_all - A @ theta0, rcond=1e-10)[0]
    smooth = 2 * (np.linalg.eigvalsh(H_all)[-1] + ridge)
    eta = learner.lr / smooth
    total = steps if steps is not None else learner.steps
    best = (np.inf, None)
    if learner.solver == 'gd':
        theta = state.copy()
        for _ in range(total):
            theta -= eta * (2 * (H_all @ theta - b_all) + 2 * ridge * theta)
            if path_risk is not None:
                r = path_risk(theta)
                if r < best[0]:
                    best = (r, theta.copy())
        return best[1] if path_risk is not None else theta
    u, v = state[0].copy(), state[1].copy()
    scale = max(1.0, 4 * float(np.max(u * u + v * v)))
    for _ in range(total):
        theta = u * u - v * v
        g = 2 * (H_all @ theta - b_all) + 2 * ridge * theta
        step = eta / scale
        u, v = u - step * 2 * u * g, v + step * 2 * v * g
        if path_risk is not None:
            r = path_risk(u * u - v * v)
            if r < best[0]:
                best = (r, (u.copy(), v.copy()))
    return best[1] if path_risk is not None else (u, v)


RIDGE_GRID = [0.0] + list(np.logspace(-6, 1, 29))


def plain_fit(problem, learner, X, y):
    """Oracle-tuned plain fit from scratch (no anchor): ridge tuned on the true risk for the exact solver, the best
    point of the gradient path otherwise (the analogue of the sweep's early stopping on validation)."""
    state0 = initial_state(learner, problem.dim)
    if learner.solver == 'exact' and not learner.tune:   # the learner's own fixed regularizer (as dropout 0.1)
        if learner.ridge == 0:
            return np.linalg.lstsq(X, y, rcond=None)[0]
        return fit(learner, state0, X, y)
    if learner.solver == 'exact':                       # whole ridge path from one eigendecomposition
        n = len(X)
        lam, Q = np.linalg.eigh(X.T @ X / n)
        z = Q.T @ (X.T @ y / n)
        best = None
        for r in RIDGE_GRID:
            inv = np.where(lam + r > 1e-10 * max(lam[-1], 1e-12), 1 / np.maximum(lam + r, 1e-300), 0.0)
            theta = Q @ (inv * z)
            risk = problem.risk(theta)
            if best is None or risk < best[0]:
                best = (risk, theta)
        return best[1]
    return fit(learner, state0, X, y, steps=learner.yard_steps, path_risk=problem.risk)


def learning_curve(problem, learner, sizes, reps, seed):
    """Oracle-tuned plain fit from scratch on m real rows: mean risk by m."""
    rng = np.random.default_rng(seed)
    out = []
    for m in sizes:
        risks = []
        for _ in range(reps):
            X = problem.inputs(rng, m)
            y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(m)
            risks.append(problem.risk(_state_theta(learner, plain_fit(problem, learner, X, y))))
        out.append(float(np.mean(risks)))
    return np.array(out)


@dataclass
class Yardstick:
    sizes: np.ndarray
    risks: np.ndarray

    def __post_init__(self):
        r = np.asarray(self.risks, float).copy()          # strictly decreasing (Monte Carlo noise)
        for i in range(1, len(r)):
            r[i] = min(r[i], r[i - 1] * (1 - 1e-4))
        self.risks = r
        self.slope = np.polyfit(np.log(r), np.log(np.asarray(self.sizes, float)), 1)[0]   # d log m / d log R

    def meff(self, risk):
        """m with R_real(m) = risk: log-log interpolation, extrapolated linearly in log-log past either end."""
        lr, lm = np.log(self.risks[::-1]), np.log(self.sizes[::-1].astype(float))
        x = np.log(risk)
        if x < lr[0]:
            return float(np.exp(lm[0] + self.slope * (x - lr[0])))
        if x > lr[-1]:
            return float(np.exp(lm[-1] + self.slope * (x - lr[-1])))
        return float(np.exp(np.interp(x, lr, lm)))


@dataclass(frozen=True)
class Arm:
    name: str
    kind: str = 'mixed'         # mixed | fresh (real-only, wo_fresh) | plain (no anchor)
    lam_scale: float = 1.0      # multiplies the growing schedule
    extra: int = 2              # extra anchor contexts, in units of N
    ridge_rule: str = 'fixed'   # fixed | anneal (r N / m_target, m_target = N(1 + n f^2)) | relative (toward theta_{n-1})


def schedule(kind, n, f, m_prev_over_N=None):
    if kind == 'fresh':          # lambda = m_{n-1} / b with the exact-absorption m_{n-1} = 1 + (n-1) f
        return (1 + (n - 1) * f) / f
    return (1 + n * f * f) / f - 1


def generation(problem, learner, arm, state, rng, N, f, n, lam):
    fresh = int(round(f * N))
    X_f = problem.inputs(rng, fresh)
    y_f = X_f @ problem.theta_star() + problem.sigma * rng.standard_normal(fresh)
    prev = _state_theta(learner, state)
    if arm.kind == 'fresh':
        X, y = X_f, y_f
    else:
        X_s = problem.inputs(rng, N - fresh)
        y_s = X_s @ prev + problem.sigma * rng.standard_normal(N - fresh)
        X, y = np.vstack([X_f, X_s]), np.concatenate([y_f, y_s])
    ridge, center = learner.ridge, None
    if arm.ridge_rule == 'anneal':
        ridge = learner.ridge / (1 + n * f * f)
    elif arm.ridge_rule == 'relative':
        center = prev
    if arm.kind == 'plain' or lam <= 0:
        return fit(learner, state, X, y, ridge=ridge, center=center)
    C = np.vstack([X, problem.inputs(rng, arm.extra * N)]) if arm.extra else X
    return fit(learner, state, X, y, C, C @ prev, lam, ridge=ridge, center=center)


def rls_lineage(problem, N, f, generations, rng):
    """Real-only sequential learner anchored with the accumulated precision (recursive least squares): the exact
    Bayesian update, equal to least squares on every real row seen. The control that loses nothing to weighting."""
    X = problem.inputs(rng, N)
    y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(N)
    P, b = X.T @ X, X.T @ y
    states = [np.linalg.lstsq(P, b, rcond=None)[0]]
    fresh = int(round(f * N))
    for _ in range(generations):
        X = problem.inputs(rng, fresh)
        y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(fresh)
        theta = states[-1]
        A = X.T @ X + P
        states.append(np.linalg.solve(A, X.T @ y + P @ theta))
        P = A
    return states


def lineage(problem, learner, arm, N, f, generations, rng, state0=None):
    """States theta_0..theta_G of one trajectory (generation 0: the oracle-tuned plain fit on N real rows)."""
    if state0 is None:
        X = problem.inputs(rng, N)
        y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(N)
        state0 = plain_fit(problem, learner, X, y)
    states = [state0]
    for n in range(1, generations + 1):
        lam = arm.lam_scale * schedule(arm.kind, n, f)
        states.append(generation(problem, learner, arm, states[-1], rng, N, f, n, lam))
    return states


def one_fresh_step(problem, learner, state, m, rng, B, extra_N, N):
    """The update-only control: one anchored update on B fresh rows with lambda = m / B (exact absorption m -> m+B)."""
    X = problem.inputs(rng, B)
    y = X @ problem.theta_star() + problem.sigma * rng.standard_normal(B)
    prev = _state_theta(learner, state)
    C = np.vstack([X, problem.inputs(rng, extra_N * N)])
    return fit(learner, state, X, y, C, C @ prev, m / B)
