"""Absorption loss sets the level: histogram lineages whose resolution grows at different rates.

  python3 -m histogram.levels [--generations 300] [--runs 300] [--fresh 0.8]

Same target, setting and update as histogram/simulate.py, with one change: the number of bins k can be any integer
(bins are as equal as K = 4096 cells allow), so the resolution can grow smoothly and the learning curve is close to a
power law. Arms differ only in the rate at which the resolution grows. Arm beta uses the resolution that is best for
N (1 + n f^2)^beta real examples (never decreasing):
  beta = 0     the resolution best for one batch: B fixed, the lineage saturates (Cor. levels (i));
  beta = 1     the resolution best for the evidence the theory says the lineage holds: no collapse;
  0 < beta < 1 the resolution grows, but more slowly than a fit on all the data would: B_n n^alpha -> infinity, so
               efficiency vanishes (Cor. levels (ii)); m_eff should grow roughly as n^beta.
The update is p_n = a_n hist_{k_n}(batch) + (1 - a_n) p_{n-1}, a_n = f / (1 + n f^2), with an exact copy.

Diagnostics (checks of the measurements the language-model section relies on), at m = N real examples:
  - the local exponent alpha of the learning curve against the exact noise share V / R (Lemma noise share);
  - the noise measured as the gain from averaging independent fits, as in the language model: V = k/(k-1) times the
    gap between one fit and the average of k fits, both with the quadratic risk and with the KL divergence;
  - in the beta = 0 arm, the gain per generation against f a_n V_{n-1} (Prop. systematic (ii)).
Writes histogram/results/levels.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
K, N, SEED = 4096, 4000, 20261202
X = (np.arange(K) + .5) / K
P = 1 + .5 * np.sin(2 * np.pi * X) + .3 * np.cos(6 * np.pi * X)
P /= P.sum()
KS = np.arange(1, 1025)
BETAS = (0.0, 0.25, 0.5, 0.75, 1.0)
_EDGES = {}


def _bit_reverse(i, bits):
    return int(format(i, f'0{bits}b')[::-1], 2) if bits else 0


def _dyadic_edges(k):
    """Nested partitions: k + 1 bins split one bin of the k-bin partition. Between 2^j and 2^(j+1) bins, the dyadic
    bins of level j are split in bit-reversed order, so that the finer bins spread evenly over [0, 1]. Nesting keeps
    an average of histograms of different resolutions inside the finest one (no smoothing by shifted bins)."""
    j = int(np.floor(np.log2(k)))
    splits = {_bit_reverse(i, j) for i in range(k - 2 ** j)}
    width = K // 2 ** j
    e = []
    for b in range(2 ** j):
        e.append(b * width)
        if b in splits:
            e.append(b * width + width // 2)
    e.append(K)
    return np.array(e)


def edges(k):
    if k not in _EDGES:
        _EDGES[k] = _dyadic_edges(k)
    return _EDGES[k]


def histogram(counts, k):
    """The k-bin histogram of cell counts (last axis), as mass per cell."""
    e = edges(k)
    width = np.diff(e)
    binned = np.add.reduceat(counts, e[:-1], axis=-1)
    return np.repeat(binned / counts.sum(-1, keepdims=True) / width, width, axis=-1)


def risk(p):
    return .5 * np.sum((p - P) ** 2 / P, axis=-1)


def kl(p):
    with np.errstate(divide='ignore'):
        return np.sum(P * (np.log(P) - np.log(p)), axis=-1)


def bias_noise(k):
    """Systematic error of k bins, and m times the expected noise risk of a k-bin fit to m real examples."""
    e = edges(k)
    width = np.diff(e)
    mass = np.add.reduceat(P, e[:-1])
    inv = np.add.reduceat(1 / P, e[:-1])
    proj = np.repeat(mass / width, width)
    return risk(proj), .5 * np.sum(mass * (1 - mass) * inv / width ** 2)


def tables():
    global BIAS, NOISE, K0
    BIAS, NOISE = map(np.array, zip(*[bias_noise(int(k)) for k in KS]))
    K0 = best_resolution(N)


BIAS = NOISE = K0 = None


def learning_curve(m):
    return np.min(BIAS + NOISE / m)


def best_resolution(m):
    return int(KS[np.argmin(BIAS + NOISE / m)])


def effective_size(r):
    r = np.asarray(r, dtype=float)[..., None]
    with np.errstate(divide='ignore', invalid='ignore'):
        need = np.where(BIAS < r, NOISE / (r - BIAS), np.inf)
    return need.min(-1)


def schedule(beta, f, generations):
    """k_n = k_0 (1 + n f^2)^(beta / 3): a histogram of a smooth density is best at k proportional to m^(1/3), so
    beta = 1 grows the resolution as a fit on N (1 + n f^2) real examples would, and beta < 1 more slowly."""
    out, k = [], 0
    for n in range(generations + 1):
        k = max(k, int(round(K0 * (1 + n * f * f) ** (beta / 3))))
        out.append(k)
    return out


def lineage(ks, f, runs, rng):
    fresh = round(f * N)
    p = histogram(rng.multinomial(N, P, size=runs), ks[0])
    risks = [risk(p)]
    for n in range(1, len(ks)):
        counts = rng.multinomial(fresh, P, size=runs) + rng.multinomial(N - fresh, p / p.sum(-1, keepdims=True))
        a = f / (1 + n * f * f)
        p = a * histogram(counts, ks[n]) + (1 - a) * p
        risks.append(risk(p))
    return np.array(risks)


def diagnostics(rng, trials=2000, members=3):
    k = best_resolution(N)
    i = k - 1
    lc = learning_curve(N)
    alpha = -np.log(learning_curve(1.1 * N) / learning_curve(N / 1.1)) / np.log(1.21)
    fits = histogram(rng.multinomial(N, P, size=(trials, members)), k)
    single_q, single_kl = risk(fits).mean(), kl(fits).mean()
    avg = fits.mean(1)
    ens_q, ens_kl = risk(avg).mean(), kl(avg).mean()
    scale = members / (members - 1)
    true_noise = NOISE[i] / N
    out = dict(resolution=k, risk=float(lc), systematic=float(BIAS[i]), noise=float(true_noise),
               noise_share=float(true_noise / lc), local_exponent=float(alpha),
               ensemble_noise_share_quadratic=float(scale * (single_q - ens_q) / single_q),
               ensemble_noise_share_kl=float(scale * (single_kl - ens_kl) / single_kl),
               kl_risk=float(single_kl), members=members, trials=trials)
    # exponents over a wide range, to see how close to a power law the curve is
    ms = N * 2.0 ** np.arange(-2, 7)
    # a power law fitted over the range the language model uses (0.25 N to 4 N), as the language model estimates alpha
    grid = N * np.geomspace(.25, 4, 9)
    out['fitted_exponent_quarter_to_4N'] = float(-np.polyfit(np.log(grid), np.log([learning_curve(m) for m in grid]),
                                                              1)[0])
    out['local_exponent_by_m'] = {f'{m / N:g}N': float(-np.log(learning_curve(1.1 * m) / learning_curve(m / 1.1))
                                                       / np.log(1.21)) for m in ms}
    out['noise_share_by_m'] = {f'{m / N:g}N': float(NOISE[best_resolution(m) - 1] / m / learning_curve(m)) for m in ms}
    return out


def run(fractions, generations, runs):
    n = np.arange(generations + 1)
    diag = diagnostics(np.random.default_rng([SEED, 99]))
    print(json.dumps({k: v for k, v in diag.items() if not isinstance(v, dict)}, indent=1))
    print('alpha by m', {k: round(v, 3) for k, v in diag['local_exponent_by_m'].items()})
    print('share by m', {k: round(v, 3) for k, v in diag['noise_share_by_m'].items()})
    summary = dict(setting=dict(K=K, N=N, generations=generations, runs=runs, seed=SEED, betas=BETAS,
                                max_resolution=int(KS[-1])), diagnostics=diag, fractions={})
    k0 = best_resolution(N)
    for i, f in enumerate(fractions):
        theory = 1 + n * f * f
        V0, B = NOISE[k0 - 1] / N, BIAS[k0 - 1]
        entry = dict(theory=theory.tolist(),
                     fixed_prediction=(effective_size(B + V0 / theory) / N).tolist(),
                     fixed_ceiling=float(effective_size(B * (1 + 1e-12)) / N), arms={})
        for j, beta in enumerate(BETAS):
            ks = schedule(beta, f, generations)
            risks = lineage(ks, f, runs, np.random.default_rng([SEED, i, j + 1]))
            mean, error = risks.mean(1), risks.std(1, ddof=1) / np.sqrt(runs)
            size = effective_size(mean) / N
            arm = dict(resolution=ks, risk=mean.tolist(), risk_standard_error=error.tolist(),
                       meff_over_N=size.tolist(), meff_low=(effective_size(mean + 2 * error) / N).tolist(),
                       meff_high=(effective_size(mean - 2 * error) / N).tolist(),
                       efficiency=(size / (1 + n * f)).tolist())
            if beta == 0:
                a = f / (1 + n[1:] * f * f)
                gain = mean[:-1] - mean[1:]
                arm['gain_ratio'] = (gain / (f * a * (mean[:-1] - B))).tolist()
            # growth exponent of m_eff over the second half
            h = generations // 2
            arm['growth_exponent_second_half'] = float(np.log(size[-1] / size[h]) / np.log(generations / h))
            entry['arms'][f'{beta:g}'] = arm
            print(f'f={f:g} beta={beta:4.2f}  k: {ks[0]}->{ks[-1]}  m_eff/N at 50,100,200: '
                  + ', '.join(f'{size[g]:6.2f}' for g in (50, 100, generations) if g <= generations)
                  + f'  eff {size[-1] / (1 + generations * f):.3f}  exponent(2nd half) '
                  f'{arm["growth_exponent_second_half"]:.2f}', flush=True)
        summary['fractions'][f'{f:g}'] = entry
    out = ROOT / 'results'
    out.mkdir(exist_ok=True)
    (out / 'levels.json').write_text(json.dumps(summary, indent=1))
    print('wrote', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--generations', type=int, default=300)
    parser.add_argument('--runs', type=int, default=300)
    parser.add_argument('--fresh', type=float, nargs='+', default=[0.8])
    args = parser.parse_args()
    tables()
    run(args.fresh, args.generations, args.runs)
