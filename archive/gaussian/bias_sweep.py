"""Gaussian: the sampling-bias cause. A sampler that is systematically off, under the optimal growing anchor.

  python3 -m gaussian.bias_sweep [--rounds 300] [--trajectories 200] [--workers 8]

Two biased samplers, each a dose series (same setting as trust_sweep: 5-D Gaussian, N = 200, f = 0.2, M = 1):
  shift b   synthetic rows are drawn around mean + b * (one truth standard deviation along the first eigenvector)
  shrink T  synthetic rows are drawn with covariance T * cov (under-dispersed sampler: lost tails)
Theory: the bias does not average out, so the lineage converges to a biased fixed point whatever the anchor schedule.
  shift:  mean error -> (1 - f) b / f          risk floor = 0.5 * ((1 - f) b / f)^2   (in truth-sd units)
  shrink: covariance -> r * truth, r = f / (1 - (1 - f) T)      risk floor = d/2 * (1/r - 1 + ln r)
m_eff saturates where the real-data learning curve meets that floor. Writes gaussian/results_bias/summary.json.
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
N, FRESH, D, SEED = 200, 40, 5, 20261130
F = FRESH / N
ARMS = {'unbiased': ('shift', 0.0), 'shift 0.02': ('shift', 0.02), 'shift 0.035': ('shift', 0.035),
        'shift 0.05': ('shift', 0.05), 'shift 0.1': ('shift', 0.1),
        'shrink 0.99': ('shrink', 0.99), 'shrink 0.98': ('shrink', 0.98), 'shrink 0.95': ('shrink', 0.95)}


def floor(kind, dose):
    """Risk KL(truth || fixed point) of the biased lineage (0 for the unbiased sampler)."""
    if kind == 'shift':
        return 0.5 * ((1 - F) * dose / F) ** 2
    r = F / (1 - (1 - F) * dose)
    return D / 2 * (1 / r - 1 + math.log(r))


def trajectory(args):
    index, rounds = args
    truth_mean, truth_cov = gaussian_truth(D)
    L = np.linalg.cholesky(truth_cov)
    values, vectors = np.linalg.eigh(truth_cov)
    direction = math.sqrt(values[0]) * vectors[:, 0]      # one truth standard deviation along an eigenvector
    rng = np.random.default_rng([SEED, index])
    initial = gaussian_fit(truth_mean + rng.normal(size=(N, D)) @ L.T)
    out = {}
    for k, (arm, (kind, dose)) in enumerate(ARMS.items()):
        arm_rng = np.random.default_rng([SEED, index, k])
        state, risk = initial, [gaussian_kl(truth_mean, truth_cov, *initial)]
        for n in range(1, rounds + 1):
            real = truth_mean + arm_rng.normal(size=(FRESH, D)) @ L.T
            mu, cov = state
            centre = mu + dose * direction if kind == 'shift' else mu
            scale = dose if kind == 'shrink' else 1.0
            syn = centre + arm_rng.normal(size=(N - FRESH, D)) @ np.linalg.cholesky(scale * cov).T
            m1 = F * real.mean(0) + (1 - F) * syn.mean(0)
            m2 = F * (real.T @ real / FRESH) + (1 - F) * (syn.T @ syn / len(syn))
            state = anchored(m1, m2, state, aware_strength(F, 1, n))
            risk.append(gaussian_kl(truth_mean, truth_cov, *state))
        out[arm] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds) for i in range(trajectories)], chunksize=4))
    calib = np.load(ROOT / 'results_eta' / 'gauss_eta.npz')
    unbiased = recursion(F, 1, [aware_strength(F, 1, n) for n in range(1, rounds + 1)])
    summary = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, seed=SEED), arms={})
    checkpoints = [n for n in (10, 50, 100, 200, 300) if n <= rounds]
    for arm, (kind, dose) in ARMS.items():
        mean = np.stack([p[arm] for p in parts]).mean(0)
        measured = meff(mean, calib['sizes'], calib['curve']) / N
        bias = floor(kind, dose)
        plateau = float(meff(np.array([bias]), calib['sizes'], calib['curve'])[0] / N) if bias > 0 else None
        summary['arms'][arm] = dict(
            kind=kind, dose=dose, risk_floor=bias, plateau_predicted=plateau,
            at={str(n): dict(measured=float(measured[n]), unbiased_recursion=float(unbiased[n]), risk=float(mean[n]))
                for n in checkpoints})
        last = checkpoints[-1]
        text = 'none' if plateau is None else f'{plateau:.2f}'
        print(f'{arm:12s} m_eff/N at n=10/50/{last}: {measured[10]:.2f} / {measured[min(50, last)]:.2f} / '
              f'{measured[last]:.2f}   predicted plateau {text}   (unbiased recursion {unbiased[last]:.2f}); '
              f'risk {mean[last]:.5f} vs floor {bias:.5f}', flush=True)
    out = ROOT / 'results_bias'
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
