"""Gaussian density fitting over 300 generations: the four learners of results_lambda_grid5/, extended.

  python3 -m gaussian.growing_simulate

Re-simulates the saved test trajectories of results_lambda_grid5/ (same seeds, same constant lambda) for ROUNDS
generations and writes scalar metrics for the four learners (fresh-only, unregularized, constant anchor, growing
anchor) to results_growing/trajectories.npz and run.json, in the layout figures/ reads.

The first 101 generations are compared with results_lambda_grid5/trajectories.npz; the mean curves must agree
within 0.1% (they agree exactly on the machine that produced the saved study).
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from _shared.config import Budget
from .core import METHODS, simulate_gaussian

ROOT = Path(__file__).resolve().parent
ROUNDS = 300
KEEP = ('excess_nll', 'reverse_kl', 'mean_squared_error', 'variance_ratio')


def compare(new, saved):
    """Largest per-trajectory gap, largest gap between mean curves, and that gap relative to the saved mean curve."""
    new = new[:, :saved.shape[1]]
    gap = np.abs(new.mean(axis=0) - saved.mean(axis=0))
    return float(np.abs(new - saved).max()), float(gap.max()), float((gap / saved.mean(axis=0)).max())


def chunk(args):
    config, strength, seed, start, count = args
    r = simulate_gaussian(Budget(**config), strength, seed, start, count)
    return start, {m: {k: r[m][k] for k in KEEP} for m in METHODS}


def run(workers=4, size=25):
    meta = json.loads((ROOT / 'results_lambda_grid5' / 'run.json').read_text())
    sig, strength = meta['signature'], meta['strength']
    config, total = {**sig['config'], 'rounds': ROUNDS}, sig['trajectories']
    jobs = [(config, strength, sig['test_seed'], s, min(size, total - s)) for s in range(0, total, size)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [p[1] for p in sorted(pool.map(chunk, jobs), key=lambda p: p[0])]
    data = {f'{m}__{k}': np.concatenate([p[m][k] for p in parts]) for m in METHODS for k in KEEP}
    with np.load(ROOT / 'results_lambda_grid5' / 'trajectories.npz') as saved:
        gap, mean_gap, relative = map(max, zip(*(compare(data[f'{m}__excess_nll'], saved[f'{m}__excess_nll']) for m in METHODS)))
    if relative > 1e-3:
        raise AssertionError(f'saved mean curves not reproduced (relative difference {relative:.1e})')
    out = ROOT / 'results_growing'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'trajectories.npz', **data)
    (out / 'run.json').write_text(json.dumps(dict(
        case='gaussian', strength=strength, growing_schedule='lambda_n = (1 + n f^2)/f - 1, f = fresh/batch',
        source='gaussian/results_lambda_grid5', config=config, trajectories=total, test_seed=sig['test_seed'],
        metrics=list(KEEP), saved_learners_excess_nll=dict(
            generations_compared=sig['config']['rounds'] + 1, max_trajectory_difference=gap,
            max_mean_curve_difference=mean_gap, max_relative_mean_curve_difference=relative)), indent=2) + '\n')
    print(f'saved mean curves reproduced within {mean_gap:.1e} (trajectories within {gap:.1e}); '
          f'excess NLL at generation {ROUNDS}: ' + ', '.join(
        f'{m} {data[f"{m}__excess_nll"][:, -1].mean():.5f} ± '
        f'{data[f"{m}__excess_nll"][:, -1].std(ddof=1) / np.sqrt(total):.5f}' for m in METHODS), flush=True)


if __name__ == '__main__':
    run()
