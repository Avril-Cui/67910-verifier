"""Grid KDE over 300 generations with the growing anchor, next to the three saved learners.

  python3 -m kde.growing_simulate

Re-simulates the saved test trajectories of results/ (same seeds, bandwidth and constant lambda) for ROUNDS
generations with a fourth learner whose anchor grows as lambda_n = (1 + n f^2)/f - 1, and writes scalar metrics
for all four learners to results_growing/trajectories.npz and run.json, in the layout figures/ reads.

The first 101 generations of the three saved learners are compared with results/trajectories.npz. On the machine that produced the saved study
they are reproduced exactly. On another machine, FFT rounding changes the far-tail cell masses, which
moves each grid KL in about its fifth decimal place and can move a synthetic draw to a neighbouring cell; the run
then requires the mean curves to agree within 0.1%.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from .core import GROWING, METHODS, Config, simulate

ROOT = Path(__file__).resolve().parent
ROUNDS = 300
KEEP = ('grid_kl', 'reverse_kl', 'tv', 'wasserstein_1', 'variance_ratio', 'mean_error_squared')
ALL = METHODS + (GROWING,)


def compare(new, saved):
    """Largest per-trajectory gap, largest gap between mean curves, and that gap relative to the saved mean curve."""
    new = new[:, :saved.shape[1]]
    gap = np.abs(new.mean(axis=0) - saved.mean(axis=0))
    return float(np.abs(new - saved).max()), float(gap.max()), float((gap / saved.mean(axis=0)).max())


def chunk(args):
    config, strength, seed, start, count = args
    r = simulate(Config(**config), strength, seed, start, count, methods=ALL)
    return start, {m: {k: r[m][k] for k in KEEP} for m in ALL}


def run(workers=4, size=25):
    meta = json.loads((ROOT / 'results' / 'run.json').read_text())
    config, total = {**meta['config'], 'rounds': ROUNDS}, meta['trajectories']
    jobs = [(config, meta['strength'], meta['test_seed'], s, min(size, total - s)) for s in range(0, total, size)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [p[1] for p in sorted(pool.map(chunk, jobs), key=lambda p: p[0])]
    data = {f'{m}__{k}': np.concatenate([p[m][k] for p in parts]) for m in ALL for k in KEEP}
    with np.load(ROOT / 'results' / 'trajectories.npz') as saved:
        gap, mean_gap, relative = map(max, zip(*(compare(data[f'{m}__grid_kl'], saved[f'{m}__grid_kl']) for m in METHODS)))
    if relative > 1e-3:
        raise AssertionError(f'saved mean curves not reproduced (relative difference {relative:.1e})')
    out = ROOT / 'results_growing'
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'trajectories.npz', **data)
    (out / 'run.json').write_text(json.dumps(dict(
        strength=meta['strength'], growing_schedule='lambda_n = (1 + n f^2)/f - 1, f = fresh/batch',
        source='kde/results', config=config, trajectories=total, test_seed=meta['test_seed'],
        metrics=list(KEEP), saved_learners_grid_kl=dict(
            generations_compared=meta['config']['rounds'] + 1, max_trajectory_difference=gap, max_mean_curve_difference=mean_gap, max_relative_mean_curve_difference=relative)),
        indent=2) + '\n')
    for k in ('grid_kl', 'variance_ratio'):
        print(f'saved mean curves reproduced within {mean_gap:.1e} (trajectories within {gap:.1e}); {k} at generation {ROUNDS}: '
              + ', '.join(
            f'{m} {data[f"{m}__{k}"][:, -1].mean():.5f} ± '
            f'{data[f"{m}__{k}"][:, -1].std(ddof=1) / np.sqrt(total):.5f}' for m in ALL), flush=True)


if __name__ == '__main__':
    run()
