"""A1, logistic regression: synthetic-multiplicity dose-response (closed forms in _shared/multiplicity.py).

  python3 -m logistic_regression.dose_response [--rounds 300] [--trajectories 200] [--workers 8]

Setting of the paper's balanced 300-generation study: d = 5, N = 200, f = 0.2, ridge 1e-4, a fixed reference set of
256 inputs for the anchor. Inputs always come from the true input distribution; the predecessor supplies only the
labels of the (1 - f)N synthetic rows. Multiplicity M: each synthetic input carries the mean of M sampled labels
(a fractional success count at weight 1, so the synthetic rows keep total weight 1 - f); M = inf is the soft label
sigmoid(z' theta_{n-1}). Arms: no anchor, and the noise-aware optimal schedule lambda_n* = (s + n f^2)/f - 1.
m_eff inverts logistic_regression/results_growing/balanced/calibration.npz. Writes results_dose/summary.json.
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
from .core import augment
from .method2 import fit_regularized
from .metrics import metric_values
from .model import fit, prevalence_intercept, sigmoid

ROOT = Path(__file__).resolve().parent
N, FRESH, D, RIDGE, REFERENCE, TEST, SEED = 200, 40, 5, 1e-4, 256, 2048, 20261124
F = FRESH / N
MULTIPLICITIES = (1, 2, 4, 8, math.inf)
ARMS = ('none', 'aware')


def trajectory(args):
    index, rounds = args
    truth = np.r_[1.5, np.zeros(D - 1), prevalence_intercept(0.5, 1.5)]
    rng = np.random.default_rng([SEED, index])
    Z0 = augment(rng.normal(size=(N, D)))
    initial = fit(Z0, np.ones(N), (rng.random(N) < sigmoid(Z0 @ truth)).astype(float), RIDGE).theta
    reference = augment(rng.normal(size=(REFERENCE, D)))
    test = augment(rng.normal(size=(TEST, D)))
    blank = np.zeros(TEST)
    out = {}
    for M in MULTIPLICITIES:
        for arm in ARMS:
            arm_rng = np.random.default_rng([SEED, index, MULTIPLICITIES.index(M), ARMS.index(arm)])
            theta, risk = initial.copy(), [metric_values(initial, test, truth, blank)['excess_ce']]
            for n in range(1, rounds + 1):
                Z = augment(arm_rng.normal(size=(N, D)))
                real = (arm_rng.random(FRESH) < sigmoid(Z[:FRESH] @ truth)).astype(float)
                p = sigmoid(Z[FRESH:] @ theta)
                if math.isinf(M):
                    synthetic = p
                else:
                    synthetic = (arm_rng.random((int(M), N - FRESH)) < p).mean(0)
                labels = np.r_[real, synthetic]
                strength = 0.0 if arm == 'none' else aware_strength(F, M, n)
                if strength:
                    theta = fit_regularized(Z, np.ones(N), labels, reference, sigmoid(reference @ theta), strength,
                                            RIDGE, theta).theta
                else:
                    theta = fit(Z, np.ones(N), labels, RIDGE, theta).theta
                risk.append(metric_values(theta, test, truth, blank)['excess_ce'])
            out[(M, arm)] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds) for i in range(trajectories)], chunksize=2))
    calib = np.load(ROOT / 'results_growing' / 'balanced' / 'calibration.npz')
    summary = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, seed=SEED, ridge=RIDGE,
                                calibration='logistic_regression/results_growing/balanced/calibration.npz'), arms={})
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
