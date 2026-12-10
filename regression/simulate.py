"""Absorption loss with a capacity dial: least-squares regression on the first k of many features.

  python3 -m regression.simulate [--generations 200] [--runs 300] [--fresh 0.2 0.5 0.8]

Target: y = <theta*, x> + noise, with x standard Gaussian in D = 4096 dimensions, noise variance 1 and coefficients
that decay as a power law, theta*_j = 0.205 / j. Learner: least squares on the first k features, and a Gaussian
predictive around it. The capacity k is the only thing to choose: a small k leaves most of theta* out (systematic
error), a large k fits more coefficients than one batch can pin down (noise), and a fit to m examples is best at a k
that grows as sqrt(m). Setting of the paper: generation 0 fits N real examples; generation n fits a batch of f N
fresh real examples and (1 - f) N examples sampled from the previous model, with no labels and no archive. The copy
is exact, and the update is the weighted average of the paper's analysis with growing trust:
  theta_n = a_n * least_squares_k(batch) + (1 - a_n) * theta_{n-1},     a_n = f / (1 + n f^2).
The model is linear in its coefficients, so averaging coefficients is averaging predictions.

Risk: the excess test error, R(theta) = |theta - theta*|^2 = B_k + |theta - theta*_{1:k}|^2, where B_k is the part of
theta* beyond the first k features. Everything the paper's recursion assumes holds exactly here:
  - a fit to m real examples is unbiased for theta*_{1:k}, with noise s_k^2 k / (m - k - 1) and s_k^2 = 1 + B_k
    (the features that are left out act as extra noise);
  - the model samples y with the same variance s_k^2, so a synthetic example is as noisy as a real one;
  - a fit to the model's own samples returns the model, plus that noise.
The learning curve is that of the best capacity on m real examples, R_real(m) = min_k {B_k + s_k^2 k / (m - k - 1)},
known in closed form, and the effective sample size inverts it exactly. Nothing is fitted.

Arms (they differ only in the capacity):
  k     fixed at 1/4, 1/2, 1, 2, 4 and 8 times the value that is best for one batch of N real examples. The
        systematic error B_k never changes, so the paper predicts R_n = B_k + V_0(k) / (1 + n f^2).
  grow  k_n is the value that is best for N (1 + n f^2) real examples, the evidence the theory says the lineage
        holds. A coefficient that joins starts at zero.
The prediction for any capacity schedule is two recursions, one for the mean of the lineage and the paper's for its
noise (`predict`).

Gram matrices are sampled directly (X^T X of m Gaussian rows is a Wishart matrix), which is the exact distribution
of a fit to m sampled rows and far cheaper (tests.py checks it against sampled rows).

Writes regression/results/summary.json (all curves, by fresh fraction).
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
D, N, SEED = 4096, 10_000, 20261209
THETA = .205 / np.arange(1, D + 1)                      # the target coefficients
KS = np.arange(1, D + 1)                               # capacities 1, 2, ..., D
BIAS = np.append(np.cumsum((THETA ** 2)[::-1])[::-1][1:], 0.)     # BIAS[k - 1] = B_k: systematic error of capacity k
RESIDUAL = 1 + BIAS                                    # RESIDUAL[k - 1] = s_k^2: noise variance of capacity k
MULTIPLES = (.25, .5, 1, 2, 4, 8)


def noise(k, m):
    """Expected noise risk of a capacity-k fit to m real examples (exact for Gaussian features)."""
    return RESIDUAL[k - 1] * k / (m - k - 1)


def learning_curve(m):
    ok = KS < m - 1
    return np.min(BIAS[ok] + RESIDUAL[ok] * KS[ok] / (m - KS[ok] - 1))


def best_capacity(m):
    ok = KS < m - 1
    return int(KS[ok][np.argmin(BIAS[ok] + RESIDUAL[ok] * KS[ok] / (m - KS[ok] - 1))])


def effective_size(r):
    """The m at which the learning curve equals r: capacity k reaches risk r at m = k + 1 + s_k^2 k / (r - B_k)."""
    r = np.asarray(r, dtype=float)[..., None]
    with np.errstate(divide='ignore', invalid='ignore'):
        need = np.where(BIAS < r, KS + 1 + RESIDUAL * KS / (r - BIAS), np.inf)
    return need.min(-1)


def schedule(arm, f):
    base = best_capacity(N)
    if arm == 'grow':
        return lambda n: max(base, best_capacity(N * (1 + n * f * f)))
    return lambda n: int(arm)


def arms():
    return [str(max(1, round(multiple * best_capacity(N)))) for multiple in MULTIPLES] + ['grow']


def wishart_factor(rng, runs, k, rows):
    """L with L L^T = X^T X for `rows` standard Gaussian rows of k features (Bartlett), one per run."""
    factor = np.tril(rng.standard_normal((runs, k, k)), -1)
    factor[:, np.arange(k), np.arange(k)] = np.sqrt(rng.chisquare(rows - np.arange(k), size=(runs, k)))
    return factor


def fit(rng, previous, k, fresh, synthetic, spread):
    """Least squares on the first k features of a batch: `fresh` rows of the target and `synthetic` rows sampled
    from the models `previous` (runs x k, zero where a coefficient is new), whose predictive variance is `spread`."""
    runs = len(previous)
    gap = (THETA[:k] - previous)[..., None]
    real = wishart_factor(rng, runs, k, fresh)
    target = real @ (real.transpose(0, 2, 1) @ gap + np.sqrt(RESIDUAL[k - 1]) * rng.standard_normal((runs, k, 1)))
    gram = real @ real.transpose(0, 2, 1)
    if synthetic:
        own = wishart_factor(rng, runs, k, synthetic)
        target += np.sqrt(spread) * (own @ rng.standard_normal((runs, k, 1)))
        gram += own @ own.transpose(0, 2, 1)
    return previous + np.linalg.solve(gram, target)[..., 0]      # X^T y = gram @ previous + target


def risk(theta):
    k = theta.shape[-1]
    return BIAS[k - 1] + np.sum((theta - THETA[:k]) ** 2, axis=-1)


def lineage(capacity, f, generations, runs, rng):
    """Risk of every run at every generation, shape (generations + 1, runs)."""
    fresh = round(f * N)
    k = capacity(0)
    theta = fit(rng, np.zeros((runs, k)), k, N, 0, 0.)
    risks = [risk(theta)]
    for n in range(1, generations + 1):
        spread, k = RESIDUAL[k - 1], capacity(n)                 # the previous model's variance; the new capacity
        theta = np.pad(theta, ((0, 0), (0, k - theta.shape[1])))
        a = f / (1 + n * f * f)
        theta = a * fit(rng, theta, k, fresh, N - fresh, spread) + (1 - a) * theta
        risks.append(risk(theta))
    return np.array(risks)


def predict(capacity, f, generations):
    """The paper's prediction for a capacity schedule, nothing fitted. The mean of the lineage: a coefficient in
    the model moves a share f a_n of the way to its target every generation, and one outside it is zero. Its noise:
    V_n = (1 - f a_n)^2 V_{n-1} + a_n^2 V_0(k_n). For a fixed capacity this is R_n = B_k + V_0(k) / (1 + n f^2)."""
    k = capacity(0)
    error = THETA.copy()                                         # distance of the mean from the target
    error[:k] = 0
    variance = noise(k, N)
    risks = [np.sum(error ** 2) + variance]
    for n in range(1, generations + 1):
        spread, k = RESIDUAL[k - 1], capacity(n)
        a = f / (1 + n * f * f)
        error[:k] *= 1 - f * a
        variance = (1 - f * a) ** 2 * variance + a * a * (f * RESIDUAL[k - 1] + (1 - f) * spread) * k / (N - k - 1)
        risks.append(np.sum(error ** 2) + variance)
    return np.array(risks)


def dial(f, generations, largest=400):
    """Predicted m_eff / N of every fixed capacity up to `largest` at a few generations: the dial in one picture."""
    shown = [g for g in (0, 10, 50, 200, 1000) if g <= generations]
    k = KS[:largest]
    risks = [BIAS[:largest] + RESIDUAL[:largest] * k / (N - k - 1) / (1 + g * f * f) for g in shown]
    return dict(generations=shown, capacities=k.tolist(), predicted=[(effective_size(r) / N).tolist() for r in risks])


def run(fractions, generations, runs):
    n = np.arange(generations + 1)
    base = best_capacity(N)
    summary = dict(
        setting=dict(D=D, N=N, generations=generations, runs=runs, seed=SEED, batch_capacity=base,
                     learning_curve_at_N=float(learning_curve(N)), systematic_error=float(BIAS[base - 1]),
                     noise_at_N=float(noise(base, N)), noise_share_at_N=float(noise(base, N) / learning_curve(N)),
                     local_exponent=float(-np.log(learning_curve(2 * N) / learning_curve(N / 2)) / np.log(4))),
        fractions={})
    for i, f in enumerate(fractions):
        theory = 1 + n * f * f
        entry = dict(theory=theory.tolist(), dial=dial(f, generations), arms={})
        for j, arm in enumerate(arms()):
            capacity = schedule(arm, f)
            risks = lineage(capacity, f, generations, runs, np.random.default_rng([SEED, i, j]))
            mean, error = risks.mean(1), risks.std(1, ddof=1) / np.sqrt(runs)
            size = effective_size(mean) / N
            predicted = effective_size(predict(capacity, f, generations)) / N
            ceiling = None if arm == 'grow' else float(effective_size(BIAS[int(arm) - 1] * (1 + 1e-12)) / N)
            entry['arms'][arm] = dict(
                capacity=[capacity(g) for g in n], risk=mean.tolist(), risk_standard_error=error.tolist(),
                meff_over_N=size.tolist(), meff_low=(effective_size(mean + 2 * error) / N).tolist(),
                meff_high=(effective_size(mean - 2 * error) / N).tolist(), predicted=predicted.tolist(),
                efficiency=(size / (1 + n * f)).tolist(), ceiling=ceiling)
            print(f'f={f:.1f} {arm:>5s} m_eff/N at generation {generations}: {size[-1]:7.2f}   predicted '
                  f'{predicted[-1]:7.2f}   largest gap {np.max(np.abs(size / predicted - 1)):.1%}   (theory '
                  f'{theory[-1]:.2f})', flush=True)
            out = ROOT / 'results'
            out.mkdir(exist_ok=True)
            summary['fractions'][f'{f:g}'] = entry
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
