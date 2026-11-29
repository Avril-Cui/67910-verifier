"""A1, Gaussian: synthetic-multiplicity dose-response (see _shared/multiplicity.py for the closed forms).

  python3 -m gaussian.dose_response [--rounds 300] [--trajectories 200] [--workers 8]

Setting as in the paper's 300-generation study: 5-D Gaussian, full covariance, N = 200, f = 0.2. Each generation the
learner sees fN fresh rows and the synthetic rows at total weight 1 - f, drawn M times as many (each weight 1/M);
M = inf uses the predecessor's exact moments. Two arms: no anchor (lambda = 0) and the noise-aware optimal schedule
lambda_n* = (s + n f^2)/f - 1. The fit is the exact anchored moment match of gaussian.core.gaussian_fit, written in raw
moments so weighted rows are exact. m_eff inverts gaussian/results_eta/gauss_eta.npz (excess NLL of plain fits).
Writes gaussian/results_dose/summary.json.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _shared.multiplicity import aware_strength, efficiency_limit, meff, plateau, recursion
from .core import gaussian_fit, gaussian_kl, gaussian_truth

ROOT = Path(__file__).resolve().parent
N, FRESH, D, SEED = 200, 40, 5, 20261123
F = FRESH / N
MULTIPLICITIES = (1, 2, 4, 8, math.inf)
ARMS = ('none', 'aware')


def anchored(m1, m2, previous, strength):
    """Exact Gaussian fit to raw moments (m1, m2) plus lambda KL(previous || candidate); equals gaussian_fit."""
    if strength:
        a, b = strength / (1 + strength), 1 / (1 + strength)
        mean0, cov0 = previous
        m1, m2 = b * m1 + a * mean0, b * m2 + a * (cov0 + np.outer(mean0, mean0))
    cov = m2 - np.outer(m1, m1)
    return m1, (cov + cov.T) / 2


def trajectory(args):
    index, rounds = args
    truth_mean, truth_cov = gaussian_truth(D)
    L = np.linalg.cholesky(truth_cov)
    rng = np.random.default_rng([SEED, index])
    initial = gaussian_fit(truth_mean + rng.normal(size=(N, D)) @ L.T)
    out = {}
    for M in MULTIPLICITIES:
        for arm in ARMS:
            arm_rng = np.random.default_rng([SEED, index, MULTIPLICITIES.index(M), ARMS.index(arm)])
            state, risk = initial, [gaussian_kl(truth_mean, truth_cov, *initial)]
            for n in range(1, rounds + 1):
                real = truth_mean + arm_rng.normal(size=(FRESH, D)) @ L.T
                mu, cov = state
                if math.isinf(M):
                    syn1, syn2 = mu, cov + np.outer(mu, mu)
                else:
                    syn = mu + arm_rng.normal(size=(int(M) * (N - FRESH), D)) @ np.linalg.cholesky(cov).T
                    syn1, syn2 = syn.mean(0), syn.T @ syn / len(syn)
                m1 = F * real.mean(0) + (1 - F) * syn1
                m2 = F * (real.T @ real / FRESH) + (1 - F) * syn2
                strength = 0.0 if arm == 'none' else aware_strength(F, M, n)
                state = anchored(m1, m2, state, strength)
                risk.append(gaussian_kl(truth_mean, truth_cov, *state))
            out[(M, arm)] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds) for i in range(trajectories)], chunksize=4))
    calib = np.load(ROOT / 'results_eta' / 'gauss_eta.npz')
    summary = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, seed=SEED,
                                calibration='gaussian/results_eta/gauss_eta.npz'), arms={})
    checkpoints = [n for n in (1, 10, 50, 100, 200, 300) if n <= rounds]
    for M in MULTIPLICITIES:
        for arm in ARMS:
            risks = np.stack([p[(M, arm)] for p in parts])
            mean, se = risks.mean(0), risks.std(0, ddof=1) / math.sqrt(len(risks))
            measured = meff(mean, calib['sizes'], calib['curve']) / N
            lo = meff(mean + 1.96 * se, calib['sizes'], calib['curve']) / N
            hi = meff(np.maximum(mean - 1.96 * se, 1e-12), calib['sizes'], calib['curve']) / N
            strengths = [0.0 if arm == 'none' else aware_strength(F, M, n) for n in range(1, rounds + 1)]
            theory = recursion(F, M, strengths)
            key = f'M={M:g}/{arm}'
            summary['arms'][key] = dict(
                multiplicity=None if math.isinf(M) else M, arm=arm,
                closed_form=plateau(F, M) if arm == 'none' else None,
                efficiency_limit=efficiency_limit(F, M) if arm == 'aware' else None,
                at={str(n): dict(measured=float(measured[n]), lo=float(lo[n]), hi=float(hi[n]),
                                 theory=float(theory[n])) for n in checkpoints})
            last = checkpoints[-1]
            target = f'plateau {plateau(F, M):.2f}' if arm == 'none' else f'1+nf^2/s {theory[last]:.2f}'
            print(f'{key:12s} n={last}: m_eff/N {measured[last]:.2f} [{lo[last]:.2f}, {hi[last]:.2f}]  '
                  f'recursion {theory[last]:.2f}  ({target})', flush=True)
    out = ROOT / 'results_dose'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f'wrote {out / "summary.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--rounds', type=int, default=300)
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.rounds, args.trajectories, args.workers)
