"""Logistic regression over 300 generations with the growing anchor, next to the three saved learners.

  python3 -m logistic_regression.growing_simulate              # the balanced case, then its calibration curve
  python3 -m logistic_regression.growing_simulate balanced     # one case, no calibration (the minority case
                                                               # needs archive/logistic_regression/results/minority)
  python3 -m logistic_regression.growing_simulate --calibrate  # the balanced calibration curve only

Re-simulates the saved test trajectories of results/<case>/ (same seeds, same constant lambda) for ROUNDS generations
with a fourth learner whose anchor grows as lambda_n = (1 + n f^2)/f - 1, and writes scalar metrics for all four
learners to results_growing/<case>/trajectories.npz and run.json, in the layout figures/ reads.

The first 101 generations of the three saved learners are compared with results/<case>/trajectories.npz. On the
machine that produced the saved study they are reproduced exactly. On another machine, floating-point rounding can
flip a sampled label, so individual trajectories may differ; the run then requires the mean curves to agree within 0.1%.

The calibration curve (results_growing/balanced/calibration.npz) is the expected excess CE of a plain fit on m real
examples, by Monte Carlo, for m from 60 to twice the real data received by generation ROUNDS. Inverting it converts
a learner's excess CE into its effective sample size (figures/final_eta.py).
"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from _shared.config import Budget
from .core import GROWING, METHODS, augment, simulate_logistic
from .metrics import metric_values
from .model import fit, prevalence_intercept, sigmoid

ROOT = Path(__file__).resolve().parent
ROUNDS = 300
KEEP = ('excess_ce', 'reverse_kl', 'tv', 'conditional_variance', 'update_value')
ALL = METHODS + (GROWING,)


def compare(new, saved):
    """Largest per-trajectory gap, largest gap between mean curves, and that gap relative to the saved mean curve."""
    new = new[:, :saved.shape[1]]
    gap = np.abs(new.mean(axis=0) - saved.mean(axis=0))
    return float(np.abs(new - saved).max()), float(gap.max()), float((gap / saved.mean(axis=0)).max())


def chunk(args):
    config, strength, prevalence, seed, start, count = args
    r = simulate_logistic(Budget(**config), strength, prevalence, seed, start, count, methods=ALL)
    return start, {m: {k: r[m][k] for k in KEEP} for m in ALL}


def run(case, workers=4, size=25):
    meta = json.loads((ROOT / 'results' / case / 'run.json').read_text())
    sig, strength = meta['signature'], meta['strength']
    config, total = {**sig['config'], 'rounds': ROUNDS}, sig['trajectories']
    jobs = [(config, strength, .5 if case == 'balanced' else .1, sig['test_seed'], s, min(size, total - s))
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
        source=f'logistic_regression/results/{case}', config=config, trajectories=total,
        test_seed=sig['test_seed'], metrics=list(KEEP), saved_learners_excess_ce=dict(
            generations_compared=sig['config']['rounds'] + 1, max_trajectory_difference=gap,
            max_mean_curve_difference=mean_gap, max_relative_mean_curve_difference=relative)),
        indent=2) + '\n')
    final = {m: data[f'{m}__excess_ce'][:, -1] for m in ALL}
    print(f'{case}: saved mean curves reproduced within {mean_gap:.1e} (trajectories within {gap:.1e}); '
          f'excess CE at generation {ROUNDS}: ' + ', '.join(
        f'{m} {v.mean():.5f} ± {v.std(ddof=1) / np.sqrt(len(v)):.5f}' for m, v in final.items()), flush=True)


def calibration_point(args):
    """Mean excess CE of a plain fit on m real examples, each evaluated on its own held-out inputs."""
    m, reps, config, prevalence = args
    c = Budget(**config)
    truth = np.r_[1.5, np.zeros(c.d - 1), prevalence_intercept(prevalence, 1.5)]
    rng = np.random.default_rng([7, m])
    values = np.empty(reps)
    for i in range(reps):
        Z = augment(rng.normal(size=(m, c.d)))
        y = (rng.random(m) < sigmoid(Z @ truth)).astype(float)
        theta = fit(Z, np.ones(m), y, c.ridge, truth).theta       # convex: the start does not change the optimum
        test = augment(rng.normal(size=(c.test_size, c.d)))
        values[i] = metric_values(theta, test, truth, np.zeros(c.test_size))['excess_ce']
    return m, float(values.mean()), float(values.std(ddof=1) / np.sqrt(reps))


def calibrate(case='balanced', reps=4000, workers=4):
    out = ROOT / 'results_growing' / case
    meta = json.loads((out / 'run.json').read_text())
    c = meta['config']
    real = c['batch'] + c['fresh'] * np.arange(c['rounds'] + 1)          # M_n, real examples received by generation n
    sizes = np.unique(np.geomspace(60, 2 * real[-1], 40).astype(int))
    jobs = [(int(m), reps, c, .5 if case == 'balanced' else .1) for m in sizes[::-1]]     # largest first
    with ProcessPoolExecutor(workers) as pool:
        points = sorted(pool.map(calibration_point, jobs))
    np.savez(out / 'calibration.npz', sizes=sizes, curve=np.array([p[1] for p in points]),
             se=np.array([p[2] for p in points]), M=real, reps=reps)
    print(f'{case}: calibrated {len(sizes)} sizes from {sizes[0]} to {sizes[-1]} with {reps} fits each; '
          f'excess CE at m={c["batch"]}: {np.interp(c["batch"], sizes, [p[1] for p in points]):.5f}', flush=True)


if __name__ == '__main__':
    arguments = [a for a in sys.argv[1:] if a != '--calibrate']
    if '--calibrate' not in sys.argv or arguments:
        for case in (arguments or ('balanced',)):
            run(case)
    if '--calibrate' in sys.argv or not arguments:
        calibrate()
