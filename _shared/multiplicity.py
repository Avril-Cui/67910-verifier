"""Synthetic-multiplicity dose-response: closed forms shared by the Gaussian and logistic simulations (A1).

Each generation fits N rows, a fraction f fresh and 1 - f synthetic, with trust a_n = 1 / (1 + lambda_n) in the batch.
The synthetic rows keep total weight 1 - f but carry M samples each (M = inf: exact expectation under the
predecessor). In units where generation 0 has risk 1 (V = N / m_eff):

    V_n = (1 - f a_n)^2 V_{n-1} + a_n^2 s,    s = f + (1 - f) / M.

No anchor (a = 1): plateau m_eff / N -> f (2 - f) / s.
Noise-aware optimal trust: a_n* = f / (s + n f^2), i.e. lambda_n* = (s + n f^2) / f - 1, and m_eff / N = 1 + n f^2 / s.
"""
import math

import numpy as np


def noise(f, multiplicity):
    return f + (1 - f) / multiplicity if math.isfinite(multiplicity) else f


def aware_strength(f, multiplicity, n):
    """lambda_n* = (s + n f^2) / f - 1 (s = 1 is the paper's growing schedule)."""
    return (noise(f, multiplicity) + n * f * f) / f - 1


def recursion(f, multiplicity, strengths):
    """m_eff / N for generations 0..len(strengths) under the exact-copy recursion with noise s."""
    s, V, out = noise(f, multiplicity), 1.0, [1.0]
    for lam in strengths:
        a = 1 / (1 + lam)
        V = (1 - f * a) ** 2 * V + a * a * s
        out.append(1 / V)
    return np.array(out)


def plateau(f, multiplicity):
    return f * (2 - f) / noise(f, multiplicity)


def efficiency_limit(f, multiplicity):
    return f / noise(f, multiplicity)


def meff(risk, sizes, curve):
    """Invert a calibration curve (expected risk of a plain fit on m real rows, decreasing in m); NaN outside."""
    risk = np.asarray(risk, float)
    inside = (risk <= curve.max()) & (risk >= curve.min())
    return np.where(inside, np.exp(np.interp(-np.log(np.maximum(risk, 1e-300)), -np.log(curve), np.log(sizes))),
                    np.nan)
