"""The rate at which the resolution grows sets the rate at which the lineage grows: nine histogram lineages.

  python3 -m histogram.rates [--generations 3000] [--runs 200] [--fresh 0.5 0.8] [--only 0.5]

The model, setting and update of histogram/levels.py (any integer number of bins, nested partitions, growing trust,
exact copy), with more rates and ten times the generations. Arm gamma uses k_n = k_0 (1 + n f^2)^(gamma / 3) bins:
the resolution that is best for N (1 + n f^2)^gamma real examples. gamma = 1 keeps pace with the evidence, gamma = 0
never refines.

What the paper predicts (Corollary levels and the rate below it). A k-bin histogram of a smooth density has
systematic error proportional to k^-2 and noise proportional to k / m, so a fit on m real examples is best at k
proportional to m^(1/3) and its risk falls as m^-alpha with alpha = 2/3. With E_n = 1 + n f^2 (the evidence, in units
of N) and gamma < 1, the systematic error of the lineage falls as E_n^(-2 gamma / 3) = E_n^(-alpha gamma) and
dominates its noise, so the risk has exponent beta = alpha gamma and
  m_eff grows as E_n^(beta / alpha) = E_n^gamma.
gamma = 1/2 is a square-root law, the form the language model follows.

Prediction with nothing fitted, for every generation (dotted in the figure). The partitions are nested, so the mean
of the lineage obeys an exact linear recursion, and its noise obeys the recursion of the paper's Lemma (spine) with
the noise of a k_n-bin fit to one batch:
  mean_n = f a_n proj_{k_n}(P) + (1 - f a_n) mean_{n-1},        V_n = (1 - f a_n)^2 V_{n-1} + a_n^2 noise(k_n) / N,
  predicted risk = risk(mean_n) + V_n.
risk(mean_n) is the systematic error: what k_n bins cannot represent, plus the detail of finer bins that entered late
and has not yet been averaged in.

Writes histogram/results/rates.json: per fresh fraction and rate, m_eff / N (measured and predicted) on a log-spaced
grid of generations, and the exponent of m_eff against E_n over the last part of the run.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import levels as L

ROOT = Path(__file__).resolve().parent
SEED = 20261207
RATES = tuple(i / 8 for i in range(9))
FIT_FROM = 30.0                                # exponents are fitted where the evidence E_n is at least this (units of N)


def predicted_risk(ks, f):
    """Systematic error and noise of the lineage at every generation, from the two recursions above."""
    projections = {}

    def projection(k):
        if k not in projections:
            projections[k] = L.histogram(L.P, k)
        return projections[k]

    mean, noise = projection(ks[0]), L.NOISE[ks[0] - 1] / L.N
    systematic, noises = [float(L.risk(mean))], [float(noise)]
    for n in range(1, len(ks)):
        a = f / (1 + n * f * f)
        mean = f * a * projection(ks[n]) + (1 - f * a) * mean
        noise = (1 - f * a) ** 2 * noise + a * a * L.NOISE[ks[n] - 1] / L.N
        systematic.append(float(L.risk(mean)))
        noises.append(float(noise))
    return np.array(systematic), np.array(noises)


def exponent(evidence, size):
    """Slope of log m_eff against log E_n where E_n >= FIT_FROM."""
    keep = evidence >= FIT_FROM
    return float(np.polyfit(np.log(evidence[keep]), np.log(size[keep]), 1)[0])


def run(fractions, generations, runs, only=None):
    n = np.arange(generations + 1)
    grid = np.unique(np.round(np.geomspace(1, generations, 240)).astype(int))
    grid = np.concatenate([[0], grid])
    out = ROOT / 'results' / 'rates.json'
    summary = json.loads(out.read_text()) if out.exists() and only is not None else dict(fractions={})
    summary['setting'] = dict(K=L.K, N=L.N, generations=generations, runs=runs, seed=SEED, rates=RATES,
                              base_resolution=int(L.K0), fit_from_evidence=FIT_FROM, grid=grid.tolist(),
                              learning_curve_exponent=float(-np.polyfit(
                                  np.log(np.geomspace(1, 2000, 60)),
                                  np.log([L.learning_curve(L.N * m) for m in np.geomspace(1, 2000, 60)]), 1)[0]))
    for i, f in enumerate(fractions):
        if only is not None and f not in only:
            continue
        evidence = 1 + n * f * f
        entry = dict(evidence=evidence[grid].tolist(), arms={})
        for j, rate in enumerate(RATES):
            ks = L.schedule(rate, f, generations)
            risks = L.lineage(ks, f, runs, np.random.default_rng([SEED, round(1000 * f), j]))
            mean, error = risks.mean(1), risks.std(1, ddof=1) / np.sqrt(runs)
            size = L.effective_size(mean) / L.N
            systematic, noise = predicted_risk(ks, f)
            predicted = L.effective_size(systematic + noise) / L.N
            gap = np.abs(size / predicted - 1)
            entry['arms'][f'{rate:g}'] = dict(
                resolution=[ks[g] for g in grid], meff_over_N=size[grid].tolist(),
                meff_low=(L.effective_size(mean + 2 * error) / L.N)[grid].tolist(),
                meff_high=(L.effective_size(mean - 2 * error) / L.N)[grid].tolist(),
                predicted_meff_over_N=predicted[grid].tolist(),
                predicted_systematic_share=(systematic / (systematic + noise))[grid].tolist(),
                exponent=exponent(evidence, size), predicted_exponent=exponent(evidence, predicted),
                largest_gap_to_prediction=float(gap.max()), gap_at_end=float(gap[-1]),
                efficiency_at_end=float(size[-1] / (1 + generations * f)))
            arm = entry['arms'][f'{rate:g}']
            print(f'f={f:g} rate={rate:5.3f}  bins {ks[0]}->{ks[-1]}  m_eff/N {size[-1]:8.2f} (predicted '
                  f'{predicted[-1]:8.2f})  exponent {arm["exponent"]:.3f} (predicted {arm["predicted_exponent"]:.3f}, '
                  f'law {rate:.3f})  largest gap {gap.max():.3f}', flush=True)
        summary['fractions'][f'{f:g}'] = entry
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print('wrote', out)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--generations', type=int, default=3000)
    parser.add_argument('--runs', type=int, default=200)
    parser.add_argument('--fresh', type=float, nargs='+', default=[0.5, 0.8])
    parser.add_argument('--only', type=float, nargs='+', default=None,
                        help='run only these fresh fractions and keep the others already in rates.json')
    args = parser.parse_args()
    L.tables()
    run(args.fresh, args.generations, args.runs, args.only)
