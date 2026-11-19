"""Logistic regression with the growing anchor, next to the three saved learners.

  python3 -m logistic_regression.growing_simulate

Re-simulates the saved test trajectories of results/<case>/ (same seeds, same constant lambda) with a fourth learner
whose anchor grows as lambda_n = (1 + n f^2)/f - 1, and writes scalar metrics for all four learners to
results_growing/<case>/trajectories.npz and run.json, in the layout figures/ reads.

The three saved learners are compared with results/<case>/trajectories.npz. On the machine that produced the saved
study they are reproduced exactly. On another machine, floating-point rounding can flip a sampled label, so
individual trajectories may differ; the run then requires the mean curves to agree within 0.1%.
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from _shared.config import Budget
from .core import GROWING, METHODS, simulate_logistic

ROOT = Path(__file__).resolve().parent
KEEP = ('excess_ce', 'reverse_kl', 'tv', 'conditional_variance', 'update_value')
ALL = METHODS + (GROWING,)


def compare(new, saved):
    """Largest per-trajectory gap, largest gap between mean curves, and that gap relative to the saved mean curve."""
    gap = np.abs(new.mean(axis=0) - saved.mean(axis=0))
    return float(np.abs(new - saved).max()), float(gap.max()), float((gap / saved.mean(axis=0)).max())


def chunk(args):
    config, strength, prevalence, seed, start, count = args
    r = simulate_logistic(Budget(**config), strength, prevalence, seed, start, count, methods=ALL)
    return start, {m: {k: r[m][k] for k in KEEP} for m in ALL}


def run(case, workers=4, size=25):
    meta = json.loads((ROOT / 'results' / case / 'run.json').read_text())
    sig, strength = meta['signature'], meta['strength']
    total = sig['trajectories']
    jobs = [(sig['config'], strength, .5 if case == 'balanced' else .1, sig['test_seed'], s, min(size, total - s))
            for s in range(0, total, size)]
    with ProcessPoolExecutor(workers) as pool:
        parts = [p[1] for p in sorted(pool.map(chunk, jobs), key=lambda p: p[0])]
    data = {f'{m}__{k}': np.concatenate([p[m][k] for p in parts]) for m in ALL for k in KEEP}
    with np.load(ROOT / 'results' / case / 'trajectories.npz') as saved:
        gap, mean_gap, relative = map(max, zip(*(compare(data[f'{m}__excess_ce'], saved[f'{m}__excess_ce']) for m in METHODS)))
    if relative > 1e-3:
        raise AssertionError(f'{case}: saved mean curves not reproduced (relative difference {relative:.1e})')
    out = ROOT / 'results_growing' / case
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / 'trajectories.npz', **data)
    (out / 'run.json').write_text(json.dumps(dict(
        case=case, strength=strength, growing_schedule='lambda_n = (1 + n f^2)/f - 1, f = fresh/batch',
        source=f'logistic_regression/results/{case}', config=sig['config'], trajectories=total,
        test_seed=sig['test_seed'], metrics=list(KEEP), saved_learners_excess_ce=dict(
            max_trajectory_difference=gap, max_mean_curve_difference=mean_gap, max_relative_mean_curve_difference=relative)),
        indent=2) + '\n')
    final = {m: data[f'{m}__excess_ce'][:, -1] for m in ALL}
    print(f'{case}: saved mean curves reproduced within {mean_gap:.1e} (trajectories within {gap:.1e}); '
          'final excess CE ' + ', '.join(
        f'{m} {v.mean():.5f} ± {v.std(ddof=1) / np.sqrt(len(v)):.5f}' for m, v in final.items()), flush=True)


if __name__ == '__main__':
    import sys
    for case in (sys.argv[1:] or ('balanced', 'minority')):
        run(case)
