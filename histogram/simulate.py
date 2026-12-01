"""Absorption loss in a tractable model: a histogram lineage whose resolution is tied to one batch, or grows.

  python3 -m histogram.simulate [--generations 200] [--runs 300] [--fresh 0.2 0.5 0.8]

Target: a smooth density on [0, 1], discretized to K = 4096 cells. Learner: a histogram with k equal bins (k a power
of two), a nonparametric estimator whose resolution k has to be chosen. Setting of the paper: generation 0 fits N real
examples; generation n fits a batch of f N fresh real examples and (1 - f) N examples sampled from the previous model,
with no labels and no archive. The copy is exact, and the update is the weighted average of the paper's analysis with
growing trust:
  p_n = a_n * histogram_k(batch) + (1 - a_n) * p_{n-1},     a_n = f / (1 + n f^2).
Risk: R(p) = (1/2) sum_cells (p - P)^2 / P, the quadratic form of KL(P || p) (the expected KL of a histogram is
infinite, because a bin can be empty). The learning curve is that of the best histogram on m real examples,
R_real(m) = min_k {bias(k) + noise(k) / m}, known in closed form, and the effective sample size inverts it exactly.

Arms (they differ only in how k is chosen):
  batch  k fixed at the value that is best for one batch of N real examples. The systematic error B = bias(k) never
         changes, so the paper predicts R_n = B + V_0 / (1 + n f^2) and saturation at R_real^{-1}(B).
  grow   k_n is the value that is best for N (1 + n f^2) real examples, the evidence the theory says the lineage holds.
         Bins are only ever refined, so the previous model is represented exactly at the new resolution.
  fine   k fixed at 8 times the batch value from generation 0: too fine for one batch, so it starts far below N.

Writes histogram/results/summary.json (all curves, by fresh fraction).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
K, N, SEED = 4096, 4000, 20261201
X = (np.arange(K) + .5) / K
P = 1 + .5 * np.sin(2 * np.pi * X) + .3 * np.cos(6 * np.pi * X)
P /= P.sum()                                   # the target: mass per cell
KS = 2 ** np.arange(0, 13)                     # resolutions 1, 2, ..., 4096
ARMS = ('batch', 'grow', 'fine')


def project(p, k):
    """Average p over k equal bins: the best k-bin histogram of p."""
    width = K // k
    return np.repeat(p.reshape(*p.shape[:-1], k, width).mean(-1), width, axis=-1)


def histogram(counts, k):
    """The k-bin histogram of cell counts (last axis), as mass per cell."""
    width = K // k
    binned = counts.reshape(*counts.shape[:-1], k, width).sum(-1)
    return np.repeat(binned / counts.sum(-1, keepdims=True) / width, width, axis=-1)


def risk(p):
    return .5 * np.sum((p - P) ** 2 / P, axis=-1)


def noise_constant(k):
    """m times the expected noise risk of a k-bin histogram of m real examples (exact; about (k - 1) / 2)."""
    width = K // k
    mass = P.reshape(k, width).sum(1)
    return .5 * np.sum(mass * (1 - mass) * (1 / P).reshape(k, width).sum(1)) / width ** 2


BIAS = np.array([risk(project(P, k)) for k in KS])     # systematic error of resolution k
NOISE = np.array([noise_constant(k) for k in KS])


def learning_curve(m):
    return np.min(BIAS + NOISE / m)


def best_resolution(m):
    return int(KS[np.argmin(BIAS + NOISE / m)])


def effective_size(r):
    """The m at which the learning curve equals r: R_real(m) <= r iff m >= NOISE_k / (r - BIAS_k) for some k."""
    r = np.asarray(r, dtype=float)[..., None]
    with np.errstate(divide='ignore', invalid='ignore'):
        need = np.where(BIAS < r, NOISE / (r - BIAS), np.inf)
    return need.min(-1)


def schedule(arm, f):
    base = best_resolution(N)
    if arm == 'batch':
        return lambda n: base
    if arm == 'fine':
        return lambda n: 8 * base
    return lambda n: max(base, best_resolution(N * (1 + n * f * f)))


def lineage(resolution, f, generations, runs, rng):
    """Risk of every run at every generation, shape (generations + 1, runs)."""
    fresh = round(f * N)
    p = histogram(rng.multinomial(N, P, size=runs), resolution(0))
    risks = [risk(p)]
    for n in range(1, generations + 1):
        counts = rng.multinomial(fresh, P, size=runs) + rng.multinomial(N - fresh, p / p.sum(-1, keepdims=True))
        a = f / (1 + n * f * f)
        p = a * histogram(counts, resolution(n)) + (1 - a) * p
        risks.append(risk(p))
    return np.array(risks)


def run(fractions, generations, runs):
    n = np.arange(generations + 1)
    base = best_resolution(N)
    index = list(KS).index(base)
    summary = dict(
        setting=dict(K=K, N=N, generations=generations, runs=runs, seed=SEED, resolutions=[int(k) for k in KS],
                     batch_resolution=base, learning_curve_at_N=float(learning_curve(N)),
                     systematic_error=float(BIAS[index]), noise_at_N=float(NOISE[index] / N),
                     noise_share_at_N=float(NOISE[index] / N / learning_curve(N)),
                     local_exponent=float(-np.log(learning_curve(2 * N) / learning_curve(N / 2)) / np.log(4))),
        fractions={})
    for i, f in enumerate(fractions):
        theory = 1 + n * f * f
        predicted = effective_size(BIAS[index] + NOISE[index] / N / theory) / N
        entry = dict(theory=theory.tolist(), batch_prediction=predicted.tolist(),
                     batch_ceiling=float(effective_size(BIAS[index] * (1 + 1e-12)) / N), arms={})
        for j, arm in enumerate(ARMS):
            resolution = schedule(arm, f)
            risks = lineage(resolution, f, generations, runs, np.random.default_rng([SEED, i, j]))
            mean, error = risks.mean(1), risks.std(1, ddof=1) / np.sqrt(runs)
            size = effective_size(mean) / N
            entry['arms'][arm] = dict(
                resolution=[int(resolution(g)) for g in n], risk=mean.tolist(), risk_standard_error=error.tolist(),
                meff_over_N=size.tolist(), meff_low=(effective_size(mean + 2 * error) / N).tolist(),
                meff_high=(effective_size(mean - 2 * error) / N).tolist(), efficiency=(size / (1 + n * f)).tolist())
            print(f'f={f:.1f} {arm:5s} m_eff/N at generation {generations}: {size[-1]:6.2f}   efficiency '
                  f'{size[-1] / (1 + generations * f):.3f}   (theory {theory[-1]:.2f}, batch ceiling '
                  f'{entry["batch_ceiling"]:.2f})', flush=True)
        summary['fractions'][f'{f:g}'] = entry
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f'wrote {out / "summary.json"}')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--generations', type=int, default=200)
    parser.add_argument('--runs', type=int, default=300)
    parser.add_argument('--fresh', type=float, nargs='+', default=[0.2, 0.5, 0.8])
    args = parser.parse_args()
    run(args.fresh, args.generations, args.runs)
