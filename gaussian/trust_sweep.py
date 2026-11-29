"""G6, Gaussian: the trust (weighting) cause. Linear anchors lambda_n = c n against the optimal schedule.

  python3 -m gaussian.trust_sweep [--rounds 300] [--trajectories 200] [--workers 8]

Theory (paper App. A): lambda_n ~ c n gives eta_n -> c (2f - c) / f for 0 < c < 2f, maximal (= f) at c = f, and
vanishing efficiency for c >= 2f (the anchor grows too fast and the learner stops absorbing). Same setting as the
dose-response (5-D Gaussian, full covariance, N = 200, f = 0.2, M = 1). Writes gaussian/results_trust/summary.json.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _shared.multiplicity import aware_strength, meff, recursion
from .core import gaussian_fit, gaussian_kl, gaussian_truth
from .dose_response import anchored

ROOT = Path(__file__).resolve().parent
N, FRESH, D, SEED = 200, 40, 5, 20261129
F = FRESH / N
SLOPES = {'c=f/2': F / 2, 'c=f': F, 'c=3f/2': 1.5 * F, 'c=2f': 2 * F, 'c=3f': 3 * F}


def strength(arm, n):
    return aware_strength(F, 1, n) if arm == 'optimal' else SLOPES[arm] * n


ARMS = ('optimal',) + tuple(SLOPES)


def trajectory(args):
    index, rounds = args
    truth_mean, truth_cov = gaussian_truth(D)
    L = np.linalg.cholesky(truth_cov)
    rng = np.random.default_rng([SEED, index])
    initial = gaussian_fit(truth_mean + rng.normal(size=(N, D)) @ L.T)
    out = {}
    for k, arm in enumerate(ARMS):
        arm_rng = np.random.default_rng([SEED, index, k])
        state, risk = initial, [gaussian_kl(truth_mean, truth_cov, *initial)]
        for n in range(1, rounds + 1):
            real = truth_mean + arm_rng.normal(size=(FRESH, D)) @ L.T
            mu, cov = state
            syn = mu + arm_rng.normal(size=(N - FRESH, D)) @ np.linalg.cholesky(cov).T
            m1 = F * real.mean(0) + (1 - F) * syn.mean(0)
            m2 = F * (real.T @ real / FRESH) + (1 - F) * (syn.T @ syn / len(syn))
            state = anchored(m1, m2, state, strength(arm, n))
            risk.append(gaussian_kl(truth_mean, truth_cov, *state))
        out[arm] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds) for i in range(trajectories)], chunksize=4))
    calib = np.load(ROOT / 'results_eta' / 'gauss_eta.npz')
    summary = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, seed=SEED), arms={})
    checkpoints = [n for n in (10, 50, 100, 200, 300) if n <= rounds]
    for arm in ARMS:
        risks = np.stack([p[arm] for p in parts])
        mean = risks.mean(0)
        measured = meff(mean, calib['sizes'], calib['curve']) / N
        theory = recursion(F, 1, [strength(arm, n) for n in range(1, rounds + 1)])
        c = SLOPES.get(arm)
        limit = F if arm == 'optimal' else (c * (2 * F - c) / F if c < 2 * F else 0.0)
        summary['arms'][arm] = dict(
            slope=c, efficiency_limit=limit,
            at={str(n): dict(measured=float(measured[n]), theory=float(theory[n]),
                             eta_measured=float(measured[n] / (1 + n * F)), eta_theory=float(theory[n] / (1 + n * F)))
                for n in checkpoints})
        last = checkpoints[-1]
        print(f'{arm:8s} n={last}: m_eff/N {measured[last]:.2f} (recursion {theory[last]:.2f})  eta '
              f'{measured[last] / (1 + last * F):.3f} (recursion {theory[last] / (1 + last * F):.3f}, '
              f'limit {limit:.3f})', flush=True)
    out = ROOT / 'results_trust'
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
