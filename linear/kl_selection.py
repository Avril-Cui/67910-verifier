"""Method 1: Gaussian forward-KL selection of the next training mixture."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Moments:
    """Weighted mass, mean, and unnormalized central second moment."""
    mass: float
    mean: np.ndarray
    scatter: np.ndarray

    @classmethod
    def from_rows(cls, rows):
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2 or len(rows) == 0 or not np.isfinite(rows).all():
            raise ValueError('rows must be a nonempty finite matrix')
        mean = rows.mean(axis=0)
        centered = rows - mean
        return cls(float(len(rows)), mean, centered.T @ centered)

    def scaled(self, factor):
        return Moments(self.mass * factor, self.mean, self.scatter * factor)

    def merge(self, other):
        if self.mass == 0:
            return other
        if other.mass == 0:
            return self
        mass = self.mass + other.mass
        shift = other.mean - self.mean
        return Moments(mass, self.mean + shift * (other.mass / mass),
                       self.scatter + other.scatter +
                       np.outer(shift, shift) * (self.mass * other.mass / mass))

    def gaussian(self, ridge):
        return self.mean, self.scatter / self.mass + ridge * np.eye(len(self.mean))


def gaussian_kl(reference_mean, reference_cov, mean, cov):
    """KL(N_ref || N_candidate), supporting batched candidate Gaussians."""
    dim = len(reference_mean)
    try:
        ref_root = np.linalg.cholesky(reference_cov)
        root = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError('Gaussian covariance must be positive definite') from exc
    log_ref = 2 * np.log(np.diag(ref_root)).sum()
    logdet = 2 * np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(axis=-1)
    shift = mean - reference_mean
    trace = np.trace(np.linalg.solve(cov, np.broadcast_to(reference_cov, cov.shape)), axis1=-2, axis2=-1)
    quadratic = np.einsum('...i,...i->...', shift, np.linalg.solve(cov, shift[..., None])[..., 0])
    return np.maximum(.5 * (trace + quadratic - dim + logdet - log_ref), 0.)


@dataclass
class Selection:
    mask: np.ndarray
    kl: float
    initial_kl: float
    feasible: bool
    mixture: Moments


def select_batch(candidates, reference, *, delta, n_min, background=None,
                 synthetic_mass=None, ridge=1e-6, on_infeasible='raise'):
    """Greedily remove the row giving the lowest next-mixture forward KL.

    With synthetic_mass=None, each selected row has unit mass (replacement or
    accumulation). Otherwise selected rows share a fixed total source mass
    (replenishment). Background contains weighted retained/fresh-real data.
    Ties use input order. The first feasible set on this greedy path is returned;
    there is no claim of globally optimal cardinality or monotonic improvement.
    """
    candidates = np.asarray(candidates, dtype=float)
    current = Moments.from_rows(candidates)
    count, dim = candidates.shape
    if isinstance(n_min, bool) or not isinstance(n_min, (int, np.integer)) or not 1 <= n_min <= count:
        raise ValueError('need integer 1 <= n_min <= candidate count')
    if np.isnan(delta) or delta < 0:
        raise ValueError('delta must be nonnegative (or inf)')
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    if synthetic_mass is not None and (not np.isfinite(synthetic_mass) or synthetic_mass < 0):
        raise ValueError('synthetic_mass must be finite and nonnegative')
    if on_infeasible not in ('raise', 'keep_min'):
        raise ValueError("on_infeasible must be 'raise' or 'keep_min'")
    if len(reference.mean) != dim or reference.mass <= 0:
        raise ValueError('reference dimension/mass mismatch')
    if background is None:
        background = Moments(0., np.zeros(dim), np.zeros((dim, dim)))
    if len(background.mean) != dim or background.mass < 0:
        raise ValueError('background dimension/mass mismatch')
    if synthetic_mass == 0 and background.mass == 0:
        raise ValueError('training mixture must have positive mass')
    ref_mean, ref_cov = reference.gaussian(ridge)

    def mixture(moments):
        factor = 1. if synthetic_mass is None else synthetic_mass / moments.mass
        return background.merge(moments.scaled(factor))

    mask = np.ones(count, dtype=bool)
    proposed = mixture(current)
    kl = float(gaussian_kl(ref_mean, ref_cov, *proposed.gaussian(ridge)))
    initial_kl = kl
    while kl > delta and mask.sum() > n_min:
        indices = np.flatnonzero(mask)
        size = len(indices)
        # Rank every possible single deletion using sufficient statistics.
        shifts = candidates[indices] - current.mean
        means = current.mean - shifts / (size - 1)
        scatters = current.scatter - size / (size - 1) * np.einsum('ni,nj->nij', shifts, shifts)
        mass = size - 1 if synthetic_mass is None else synthetic_mass
        total = background.mass + mass
        diff = means - background.mean
        mixed_mean = background.mean + diff * (mass / total)
        mixed_scatter = (background.scatter + scatters * (mass / (size - 1)) +
                         np.einsum('ni,nj->nij', diff, diff) * (background.mass * mass / total))
        cov = mixed_scatter / total + ridge * np.eye(dim)
        scores = gaussian_kl(ref_mean, ref_cov, mixed_mean, cov)
        choice = int(np.argmin(scores))
        mask[indices[choice]] = False
        current = Moments(float(size - 1), means[choice], scatters[choice])
        proposed = mixture(current)
        kl = float(scores[choice])
    feasible = kl <= delta
    if not feasible and on_infeasible == 'raise':
        raise ValueError(f'greedy KL constraint infeasible: KL={kl:.6g} > delta={delta:g} '
                         f'at n_min={n_min}; no retry or silent threshold relaxation')
    return Selection(mask, kl, initial_kl, feasible, proposed)
