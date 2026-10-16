"""Binary oracle filtering followed by uniform, fixed-size sampling."""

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
