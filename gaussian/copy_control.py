"""Gaussian: does the copy-only control measure the copy loss? A check of the diagnostic used on the language model.

  python3 -m gaussian.copy_control [--rounds 300] [--trajectories 200] [--workers 4]

Same setting and injected copy error as gaussian/copy_loss.py. The copy-only control of the language model trains on
the anchor alone (no batch), so by the recursion with a_n = 0 its N / m_eff rises by tau_n^2 (in units of V_0) every
generation. Here tau_n^2 is known, so we can check the estimate, and then drive the recursion with the copy loss the
control measured (nothing else) and compare with the anchored learners of gaussian/results_copy/summary.json.

Arms: control with constant kappa = 0.01 and with fading kappa_n = 1 / n^2; exact control (kappa = 0).
Writes gaussian/results_copy/control.json.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from _shared.multiplicity import meff
from .copy_loss import D, N, F, SEED, KAPPA, FADING, displacement, recursion, schedule
from .core import gaussian_fit, gaussian_kl, gaussian_truth

ROOT = Path(__file__).resolve().parent
ARMS = {'exact': lambda n: 0.0, 'constant': lambda n: KAPPA, 'fading': lambda n: FADING / n ** 2}


def trajectory(args):
    index, rounds, v0 = args
    truth_mean, truth_cov = gaussian_truth(D)
    L = np.linalg.cholesky(truth_cov)
    rng = np.random.default_rng([SEED, index, 0])        # same generation 0 as gaussian/copy_loss.py
    initial = gaussian_fit(truth_mean + rng.normal(size=(N, D)) @ L.T)
    out = {}
    for k, (arm, kappa) in enumerate(ARMS.items(), 11):
        arm_rng = np.random.default_rng([SEED, index, k])
        mu, cov = initial
        risk = [gaussian_kl(truth_mean, truth_cov, mu, cov)]
        for n in range(1, rounds + 1):
            mu = mu + displacement(arm_rng, L, kappa(n) * v0)      # the anchor alone: the new model is the copy
            risk.append(gaussian_kl(truth_mean, truth_cov, mu, cov))
        out[arm] = np.array(risk)
    return out


def run(rounds, trajectories, workers):
    calib = np.load(ROOT / 'results_eta' / 'gauss_eta.npz')
    v0 = float(np.exp(np.interp(np.log(N), np.log(calib['sizes']), np.log(calib['curve']))))
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(trajectory, [(i, rounds, v0) for i in range(trajectories)], chunksize=4))
    learners = json.loads((ROOT / 'results_copy' / 'summary.json').read_text())['arms']
    out = dict(setting=dict(N=N, f=F, d=D, rounds=rounds, trajectories=trajectories, V0=v0), arms={})
    for arm, kappa in ARMS.items():
        mean = np.stack([p[arm] for p in parts]).mean(0)
        size = meff(mean, calib['sizes'], calib['curve']) / N
        measured = np.diff(1 / size)                      # the language-model estimate: rise of N / m_eff
        injected = np.array([kappa(n) for n in range(1, rounds + 1)])
        entry = dict(meff_over_N=size.tolist(), measured_copy_loss=measured.tolist(), injected=injected.tolist())
        print(f'{arm:9s} control m_eff/N at 1, 10, 100, {rounds}: '
              + ', '.join(f'{size[g]:.3f}' for g in (1, 10, 100, rounds)))
        if arm != 'exact':
            # first 20 generations: the copy loss is estimated from the start of the control, as on the language model
            # the constant arm leaves the range of the learning curve after about 150 generations, so its copy loss
            # is taken as the mean rise over generations 1-20, as the language model reads its control early
            drive = np.full(rounds, measured[:20].mean()) if arm == 'constant' else measured
            if arm == 'constant':
                entry['estimate_first20'] = float(measured[:20].mean())
                entry['estimate_first20_se'] = float(measured[:20].std(ddof=1) / np.sqrt(20))
                print(f'   estimate from generations 1-20: {measured[:20].mean():.4f} +- '
                      f'{entry["estimate_first20_se"]:.4f} (injected {KAPPA})')
            print(f'   injected kappa_1..3 {injected[:3].round(4)}, measured {measured[:3].round(4)}; '
                  f'mean ratio measured/injected over 1..20: {(measured[:20] / injected[:20]).mean():.3f}, '
                  f'over 1..100: {(measured[:100] / injected[:100]).mean():.3f}')
            for learner in (('growing', 'best') if arm == 'constant' else ('fading',)):
                strengths = learners[learner]['strength']
                V, pred = 1.0, [1.0]
                for n, s in enumerate(strengths, 1):
                    a = 1 / (1 + s)
                    V = (1 - F * a) ** 2 * (V + drive[n - 1]) + a * a
                    pred.append(1 / V)
                pred = np.array(pred)
                got = np.array(learners[learner]['meff_over_N'])
                dev = np.abs(pred / got - 1)
                entry[f'prediction_{learner}'] = pred.tolist()
                print(f'   {learner:8s}: recursion driven by the measured copy loss vs learner: max rel. dev '
                      f'{dev.max():.3f} (gens 1-50 {dev[1:51].max():.3f}); at 300 {pred[-1]:.2f} vs {got[-1]:.2f}')
            entry['ratio_first20'] = float((measured[:20] / injected[:20]).mean())
            entry['ratio_first100'] = float((measured[:100] / injected[:100]).mean())
        out['arms'][arm] = entry
    (ROOT / 'results_copy' / 'control.json').write_text(json.dumps(out, indent=1))
    print('wrote', ROOT / 'results_copy' / 'control.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rounds', type=int, default=300)
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run(args.rounds, args.trajectories, args.workers)
