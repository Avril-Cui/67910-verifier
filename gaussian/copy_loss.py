"""Gaussian: the copy-loss cause. The new model inherits an imperfect copy of its predecessor, of known error.

  python3 -m gaussian.copy_loss [--rounds 300] [--trajectories 200] [--workers 4]

Same setting as the 300-generation study (5-D Gaussian, full covariance, N = 200, f = 0.2). The tractable models copy
their predecessor exactly, so copy loss is injected: at generation n the copy is the previous model with its mean
displaced by zeta_n ~ N(0, (2 tau_n^2 / d) Sigma*), so that (1/2) E ||zeta_n||^2 in the Sigma*^-1 norm is tau_n^2.
Everything the new model inherits comes from this copy: the anchor copies it and the synthetic rows are drawn from it.
Copy loss is given in units of the generation-0 risk V_0 (the calibration curve at m = N): kappa_n = tau_n^2 / V_0.

Arms:
  exact     kappa = 0, growing anchor lambda_n = (1 + n f^2)/f - 1 (the reference, no copy loss)
  growing   kappa = KAPPA at every generation, growing anchor
  best      kappa = KAPPA at every generation, the schedule that minimizes the recursion below at every generation
  fading    kappa_n = FADING / n^2, growing anchor
Theory (paper, Lemma 5.1 and Proposition 5.4), in units of V_0 with a_n = 1 / (1 + lambda_n):
  V_n = (1 - f a_n)^2 (V_{n-1} + kappa_n) + a_n^2,        m_eff / N = 1 / V_n;
  for a constant kappa, every schedule has limsup m_eff / N <= 1 / R*,
  R* = [-kappa + sqrt(kappa^2 + 4 kappa / f^2)] / 2.
m_eff inverts gaussian/results_eta/gauss_eta.npz (excess NLL of plain fits). Writes gaussian/results_copy/summary.json.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _shared.multiplicity import aware_strength, meff
from .core import gaussian_fit, gaussian_kl, gaussian_truth
from .dose_response import anchored

ROOT = Path(__file__).resolve().parent
N, FRESH, D, SEED = 200, 40, 5, 20261201
F = FRESH / N
KAPPA, FADING = 0.01, 1.0
ARMS = ('exact', 'growing', 'best', 'fading')


def copy_loss(arm, n):
    """kappa_n: the copy loss of generation n in units of V_0."""
    return {'exact': 0.0, 'growing': KAPPA, 'best': KAPPA, 'fading': FADING / n ** 2}[arm]


def ceiling(kappa, f=F):
    """1 / R*: the largest m_eff / N any schedule keeps under a constant copy loss kappa."""
    return 2 / (-kappa + np.sqrt(kappa ** 2 + 4 * kappa / f ** 2))


def schedule(arm, rounds):
    """Anchor strengths lambda_1..lambda_rounds. 'best' takes the minimizing step of the recursion at every n."""
    if arm != 'best':
        return [aware_strength(F, 1, n) for n in range(1, rounds + 1)]
    V, out = 1.0, []
    for n in range(1, rounds + 1):
        a = F * (V + KAPPA) / (1 + F * F * (V + KAPPA))
        V = (1 - F * a) ** 2 * (V + KAPPA) + a * a
        out.append(1 / a - 1)
    return out


def recursion(arm, strengths):
    """m_eff / N for generations 0..len(strengths) under the recursion with copy loss."""
    V, out = 1.0, [1.0]
    for n, strength in enumerate(strengths, 1):
        a = 1 / (1 + strength)
        V = (1 - F * a) ** 2 * (V + copy_loss(arm, n)) + a * a
        out.append(1 / V)
    return np.array(out)


def displacement(rng, L, tau2):
    """A copy error zeta with (1/2) E ||zeta||^2 = tau2 in the truth's Sigma^-1 norm."""
    return np.sqrt(2 * tau2 / D) * (L @ rng.normal(size=D))


def trajectory(args):
    index, rounds, v0 = args
    truth_mean, truth_cov = gaussian_truth(D)
    L = np.linalg.cholesky(truth_cov)
    # Streams [SEED, index, 0] and [SEED, index] are the same stream (trailing zeros are dropped), so arms start at 1.
    rng = np.random.default_rng([SEED, index, 0])
    initial = gaussian_fit(truth_mean + rng.normal(size=(N, D)) @ L.T)
    out = {}
    for k, arm in enumerate(ARMS, 1):
        arm_rng = np.random.default_rng([SEED, index, k])
        strengths = schedule(arm, rounds)
        state, risk = initial, [gaussian_kl(truth_mean, truth_cov, *initial)]
        for n in range(1, rounds + 1):
            real = truth_mean + arm_rng.normal(size=(FRESH, D)) @ L.T
            mu, cov = state
            copy = (mu + displacement(arm_rng, L, copy_loss(arm, n) * v0), cov)      # what the new model inherits
            syn = copy[0] + arm_rng.normal(size=(N - FRESH, D)) @ np.linalg.cholesky(cov).T
            m1 = F * real.mean(0) + (1 - F) * syn.mean(0)
            m2 = F * (real.T @ real / FRESH) + (1 - F) * (syn.T @ syn / len(syn))
            state = anchored(m1, m2, copy, strengths[n - 1])
            risk.append(gaussian_kl(truth_mean, truth_cov, *state))
        out[arm] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    calib = np.load(ROOT / 'results_eta' / 'gauss_eta.npz')
    v0 = float(np.exp(np.interp(np.log(N), np.log(calib['sizes']), np.log(calib['curve']))))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds, v0) for i in range(trajectories)], chunksize=4))
    n = np.arange(rounds + 1)
    summary = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, seed=SEED, V0=v0,
                                kappa=KAPPA, fading=FADING, ceiling=float(ceiling(KAPPA)),
                                calibration='gaussian/results_eta/gauss_eta.npz'), arms={})
    for arm in ARMS:
        risks = np.stack([p[arm] for p in parts])
        mean, error = risks.mean(0), risks.std(0, ddof=1) / np.sqrt(len(risks))
        measured = meff(mean, calib['sizes'], calib['curve']) / N
        strengths = schedule(arm, rounds)
        theory = recursion(arm, strengths)
        summary['arms'][arm] = dict(
            strength=[float(x) for x in strengths], copy_loss=[copy_loss(arm, g) for g in range(1, rounds + 1)],
            risk=mean.tolist(), meff_over_N=measured.tolist(), recursion=theory.tolist(),
            meff_low=(meff(mean + 1.96 * error, calib['sizes'], calib['curve']) / N).tolist(),
            meff_high=(meff(np.maximum(mean - 1.96 * error, 1e-12), calib['sizes'], calib['curve']) / N).tolist(),
            efficiency=(measured / (1 + n * F)).tolist())
        peak = int(np.nanargmax(measured))
        print(f'{arm:8s} m_eff/N at n=50, 100, 300: ' + ', '.join(
            f'{measured[g]:.2f} (recursion {theory[g]:.2f})' for g in (50, 100, rounds) if g <= rounds)
            + f'   peak {measured[peak]:.2f} at n={peak}', flush=True)
    print(f'ceiling for kappa = {KAPPA}: {ceiling(KAPPA):.2f} N')
    out = ROOT / 'results_copy'
    out.mkdir(exist_ok=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1))
    print(f'wrote {out / "summary.json"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rounds', type=int, default=300)
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.rounds, args.trajectories, args.workers)
