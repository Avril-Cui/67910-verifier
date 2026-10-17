"""Frozen binary verifiers, uniform filtering, and approval-count selection."""

import numpy as np

DEFAULT_ORACLE_THRESHOLD = 0.1


def uniform_mask(eligible: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sample exactly k eligible candidates per simulation, without replacement.

    Independent random priorities implement uniform sampling. Label errors never
    enter the ordering; the verifier only supplies a binary eligibility mask.
    """
    if eligible.ndim != 2 or eligible.dtype != bool:
        raise ValueError("eligible must be a boolean simulation-by-candidate array")
    if not 1 <= k <= eligible.shape[1]:
        raise ValueError("need 1 <= k <= candidate count")
    counts = eligible.sum(axis=1)
    insufficient = np.flatnonzero(counts < k)
    if insufficient.size:
        s = int(insufficient[0])
        raise ValueError(f"simulation {s}: only {counts[s]} eligible candidates; need k={k}. "
                         "Increase the shared candidate budget M or lower k.")
    priorities = rng.random(eligible.shape)
    priorities[~eligible] = np.inf
    selected = np.argpartition(priorities, k - 1, axis=1)[:, :k]
    mask = np.zeros(eligible.shape, dtype=bool)
    mask[np.arange(len(mask))[:, None], selected] = True
    return mask


def oracle_eligible(errors: np.ndarray, threshold: float) -> np.ndarray:
    """Accept iff absolute error from the true conditional mean is <= threshold."""
    if np.isnan(threshold) or threshold < 0:
        raise ValueError("oracle_threshold must be nonnegative (or inf)")
    return np.abs(errors) <= threshold


class BallVerifiers:
    """Frozen Yi-style binary verifiers, configured by offsets from simulator truth.

    Truth is used only to construct controlled centers. Voting itself consumes
    candidate inputs, labels, and fixed centers, never oracle acceptance labels.
    """

    def __init__(self, offsets, radius=0.1, slack=0.1):
        self.offsets = np.array(offsets, dtype=float, copy=True)
        if self.offsets.ndim != 2 or min(self.offsets.shape) < 1 or not np.isfinite(self.offsets).all():
            raise ValueError("offsets must be a finite nonempty (J, d) matrix")
        J = len(self.offsets)
        self.radius = np.broadcast_to(np.asarray(radius, dtype=float), (J,)).copy()
        self.slack = np.broadcast_to(np.asarray(slack, dtype=float), (J,)).copy()
        for value in (self.radius, self.slack):
            if not np.isfinite(value).all() or (value < 0).any():
                raise ValueError("radius and slack must be finite and nonnegative")
        for value in (self.offsets, self.radius, self.slack):
            value.setflags(write=False)

    def subset(self, indices):
        return BallVerifiers(self.offsets[indices], self.radius[indices], self.slack[indices])

    @property
    def contains_truth(self):
        return np.linalg.norm(self.offsets, axis=1) <= self.radius + 1e-12

    def votes(self, X, y, centers):
        """Return boolean (simulation, candidate, verifier) decisions."""
        prediction = np.einsum("smd,sjd->smj", X, centers)
        tolerance = np.linalg.norm(X, axis=-1)[..., None] * self.radius + self.slack
        return np.abs(y[..., None] - prediction) <= tolerance


def make_verifier_offsets(d, count, bias, cosine=0.0, seed=0):
    """Offsets with norm bias and pairwise cosine in [0, 1].

    Orthogonal private directions plus a shared direction control redundancy.
    Cosine 1 gives identical verifiers; cosine 0 gives orthogonal biases.
    This controls parameter geometry, not the correlation of binary mistakes.
    """
    if not isinstance(count, int) or count < 1 or not isinstance(d, int) or d < 1:
        raise ValueError("d and verifier count must be positive integers")
    if not np.isfinite(bias) or bias < 0 or not np.isfinite(cosine) or not 0 <= cosine <= 1:
        raise ValueError("bias must be nonnegative and cosine must be in [0, 1]")
    if cosine < 1 and count + 1 > d:
        raise ValueError("this controlled geometry requires d >= verifier count + 1")
    rng = np.random.default_rng(seed)
    if cosine == 1:
        direction = rng.standard_normal(d)
        return np.tile(bias * direction / np.linalg.norm(direction), (count, 1))
    basis, _ = np.linalg.qr(rng.standard_normal((d, count + 1)))
    return bias * (np.sqrt(cosine) * basis[:, 0] + np.sqrt(1 - cosine) * basis[:, 1:].T)


def approval_mask(votes, k, rng):
    """Top k by integer approval count, with uniform random boundary ties.

    A unit-width random priority cannot overturn a one-vote score difference.
    Only candidates with at least one approval qualify; shortages raise an error.
    """
    if votes.ndim != 3 or votes.dtype != bool or votes.shape[-1] < 1:
        raise ValueError("votes must be a boolean (simulation, candidate, verifier) array")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= votes.shape[1]:
        raise ValueError("need integer 1 <= k <= candidate count")
    scores = votes.sum(axis=-1)
    counts = (scores > 0).sum(axis=1)
    insufficient = np.flatnonzero(counts < k)
    if insufficient.size:
        s = int(insufficient[0])
        raise ValueError(f"simulation {s}: only {counts[s]} candidates with at least one approval; "
                         f"need k={k}. Increase the shared candidate budget M or lower k.")
    priority = -scores + rng.random(scores.shape)
    priority[scores == 0] = np.inf
    selected = np.argpartition(priority, k - 1, axis=1)[:, :k]
    mask = np.zeros(scores.shape, dtype=bool)
    mask[np.arange(len(mask))[:, None], selected] = True
    return mask


def vote_diagnostics(votes, mask):
    """Per-trajectory diagnostics on the shared candidate pool and selected rows."""
    count = votes.sum(axis=-1)
    k = mask.sum(axis=1)
    result = {
        "selected_zero_approvals": ((count == 0) & mask).sum(axis=1),
        "selected_mean_approvals": (count * mask).sum(axis=1) / k,
    }
    for j in range(votes.shape[-1]):
        result[f"approval_rate_{j}"] = votes[:, :, j].mean(axis=1)
    pairs = [(i, j) for i in range(votes.shape[-1]) for j in range(i)]
    if pairs:
        result["pairwise_disagreement"] = np.mean([
            (votes[:, :, i] != votes[:, :, j]).mean(axis=1) for i, j in pairs], axis=0)
        result["pairwise_jaccard"] = np.mean([
            np.divide((votes[:, :, i] & votes[:, :, j]).sum(axis=1),
                      (votes[:, :, i] | votes[:, :, j]).sum(axis=1),
                      out=np.ones(len(votes)),
                      where=(votes[:, :, i] | votes[:, :, j]).sum(axis=1) > 0)
            for i, j in pairs], axis=0)
    return result
