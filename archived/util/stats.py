"""Summary statistics and simultaneous-test thresholds."""

from statistics import NormalDist

import numpy as np

def bonferroni_z(n_tests, alpha=0.05):
    """Two-sided critical z for a family of n_tests at family-wise level alpha.

    The per-generation z-scores share seeds (each trajectory is cumulative), so they
    are strongly correlated; Bonferroni is a valid, conservative bound regardless.
    """
    return NormalDist().inv_cdf(1 - alpha / (2 * n_tests))


def summarize(x: np.ndarray) -> dict[str, np.ndarray]:
    """Per-generation statistics over seeds. x: (n_gens, n_seeds)."""
    S = x.shape[1]
    return {
        "mean": x.mean(axis=1),
        "se": x.std(axis=1, ddof=1) / np.sqrt(S),
        "median": np.median(x, axis=1),
        "q25": np.quantile(x, 0.25, axis=1),
        "q75": np.quantile(x, 0.75, axis=1),
    }

