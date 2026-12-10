"""A bounded grid representation of Gaussian KDE and its forward-KL extension.

The loss is kernel-smoothed cross entropy, NOT raw-observation likelihood.
All learners see only the current N observations and their own previous density.
"""
from dataclasses import dataclass
import numpy as np

METHODS = ('fresh_only', 'mixed_unregularized', 'method2')
GROWING = 'method2_growing'     # optional fourth learner; pass methods=METHODS + (GROWING,)
METRICS = ('grid_kl', 'reverse_kl', 'tv', 'hellinger_squared', 'js',
           'wasserstein_1', 'mean_error_squared', 'variance_ratio',
           'sampled_nll', 'boundary_mass', 'training_count')


@dataclass(frozen=True)
class Config:
    batch: int = 200
    fresh: int = 40
    rounds: int = 100
    cells: int = 512
    half_width: float = 16.
    bandwidth: float = .25
    test_size: int = 2048

    def validate(self):
        if (self.batch < 2 or not 0 <= self.fresh <= self.batch or self.rounds < 1
                or self.cells < 64 or self.half_width < 8 or self.test_size < 1
                or not np.isfinite(self.bandwidth) or self.bandwidth <= 0
                or self.bandwidth < self.half_width / self.cells):
            raise ValueError('invalid grid KDE configuration')


def grid(c):
    edges = np.linspace(-c.half_width, c.half_width, c.cells + 1)
    return (edges[1:] + edges[:-1]) / 2, edges, edges[1] - edges[0]


def truth(c):
    """Cell integrals of .65 N(-2,.7²) + .35 N(2,1²), normalized on the grid.

    Eight-point quadrature per cell avoids CDF cancellation in far tails.
    This grid law is the explicitly declared simulator truth.
    """
    centers, _, dx = grid(c)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    x = centers[:, None] + dx * nodes / 2
    density = (.65 / .7 * np.exp(-.5 * ((x + 2) / .7) ** 2)
               + .35 * np.exp(-.5 * (x - 2) ** 2)) / np.sqrt(2 * np.pi)
    mass = density @ weights * dx / 2
    return mass / mass.sum()


def sample(prob, uniforms, c):
    """Draw from the represented piecewise-uniform density by inverse CDF."""
    _, edges, dx = grid(c)
    cdf = np.r_[0., np.cumsum(prob)]
    cdf[-1] = 1.
    indices = np.minimum(np.searchsorted(cdf, uniforms, side='right') - 1, c.cells - 1)
    return edges[indices] + dx * (uniforms - cdf[indices]) / prob[indices]


def gaussian_kde(data, c):
    """Binned Gaussian KDE via zero-padded FFT convolution, then normalization.

    Inputs have shape (independent trajectories, observations). Binning error
    is checked separately against direct Gaussian kernels and a finer grid.
    The grid is a fixed-size model representation, not a training-row archive.
    """
    centers, edges, dx = grid(c)
    X = np.asarray(data)
    if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError('finite nonempty 2D data required')
    if X.min() < edges[0] or X.max() >= edges[-1]:
        raise ValueError('data outside declared grid support')
    ids = np.floor((X - edges[0]) / dx).astype(int)
    hist = np.zeros((len(X), c.cells))
    np.add.at(hist, (np.arange(len(X))[:, None], ids), 1 / X.shape[1])
    radius = int(np.ceil(8 * c.bandwidth / dx))
    offsets = np.arange(-radius, radius + 1) * dx
    kernel = np.exp(-.5 * (offsets / c.bandwidth) ** 2)
    kernel /= kernel.sum()
    size = 1 << (c.cells + len(kernel) - 2).bit_length()
    convolved = np.fft.irfft(np.fft.rfft(hist, size, axis=-1)
                            * np.fft.rfft(kernel, size), size, axis=-1)
    mass = np.maximum(convolved[:, radius:radius + c.cells], 1e-300)
    return mass / mass.sum(axis=-1, keepdims=True)


def growing_strength(c, n):
    """Growing anchor lambda_n = (1 + n f^2)/f - 1 with f = fresh/batch (optimal for a Gaussian mean)."""
    f = c.fresh / c.batch
    return (1 + n * f * f) / f - 1


def regularize(target, previous, strength):
    """Exact simplex minimizer of CE(target,p) + lambda KL(previous||p)."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError('invalid KL strength')
    return (target + strength * previous) / (1 + strength)


def metrics(prob, target, test_indices, c):
    centers, _, dx = grid(c)
    q = target[None, :]
    logp, logq = np.log(prob), np.log(q)
    mid = (prob + q) / 2
    mu = prob @ centers
    true_mu = float(target @ centers)
    variance = prob @ (centers ** 2 + dx ** 2 / 12) - mu ** 2
    true_var = float(target @ (centers ** 2 + dx ** 2 / 12) - true_mu ** 2)
    # Exact W1 for the two piecewise-uniform grid densities: integrate |CDF gap|.
    right = np.cumsum(prob - q, axis=-1)
    left = np.column_stack((np.zeros(len(prob)), right[:, :-1]))
    denom = np.abs(left) + np.abs(right)
    crossed = np.divide(left ** 2 + right ** 2, 2 * denom,
                        out=np.zeros_like(denom), where=denom > 0)
    area = np.where(left * right >= 0, denom / 2, crossed)
    return dict(grid_kl=np.maximum((q * (logq - logp)).sum(axis=-1), 0),
        reverse_kl=np.maximum((prob * (logp - logq)).sum(axis=-1), 0),
        tv=.5 * np.abs(prob - q).sum(axis=-1),
        hellinger_squared=.5 * ((np.sqrt(prob) - np.sqrt(q)) ** 2).sum(axis=-1),
        js=.5 * (prob * (logp - np.log(mid)) + q * (logq - np.log(mid))).sum(axis=-1),
        wasserstein_1=dx * area.sum(axis=-1),
        mean_error_squared=(mu - true_mu) ** 2, variance_ratio=variance / true_var,
        sampled_nll=-np.take_along_axis(logp - np.log(dx), test_indices, axis=-1).mean(axis=-1),
        boundary_mass=prob[:, :8].sum(axis=-1) + prob[:, -8:].sum(axis=-1),
        training_count=np.full(len(prob), c.batch))


def simulate(c, strength, seed, start, count, final_only=False, methods=METHODS):
    c.validate()
    target = truth(c)
    initial_rng = [np.random.default_rng([seed, s, 0]) for s in range(start, start + count)]
    arrival_rng = [np.random.default_rng([seed, s, 1]) for s in range(start, start + count)]
    test_rng = [np.random.default_rng([seed, s, 2]) for s in range(start, start + count)]
    X0 = np.array([sample(target, r.random(c.batch), c) for r in initial_rng])
    test_values = np.array([sample(target, r.random(c.test_size), c) for r in test_rng])
    test_ids = np.floor((test_values + c.half_width) * c.cells / (2 * c.half_width)).astype(int)
    initial = gaussian_kde(X0, c)
    state = {m: initial.copy() for m in methods}
    shape = (count, 1 if final_only else c.rounds + 1)
    result = {m: {k: np.empty(shape) for k in METRICS} for m in methods}
    for m in methods:
        result[m]['density_mass'] = np.empty(shape + (c.cells,), dtype=np.float32)
    for n in range(c.rounds + 1):
        if n:
            real = np.array([sample(target, r.random(c.batch), c) for r in arrival_rng])
            u = np.array([r.random(c.batch - c.fresh) for r in arrival_rng])
            for m in methods:
                previous = state[m]
                if m == 'fresh_only':
                    batch = real
                else:
                    synthetic = np.array([sample(p, v, c) for p, v in zip(previous, u)])
                    batch = np.column_stack((real[:, :c.fresh], synthetic))
                if batch.shape != (count, c.batch):
                    raise AssertionError('training budget changed')
                fitted = gaussian_kde(batch, c)
                lam = strength if m == 'method2' else growing_strength(c, n) if m == GROWING else 0.
                state[m] = regularize(fitted, previous, lam) if lam else fitted
        if not final_only or n == c.rounds:
            index = 0 if final_only else n
            for m in methods:
                for key, value in metrics(state[m], target, test_ids, c).items():
                    result[m][key][:, index] = value
                result[m]['density_mass'][:, index] = state[m]
    return result
