"""Gaussian density fitting: eta_n = m_eff / M_n for no anchor, constant lambda=10 and the growing anchor."""
import os, sys, time
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from concurrent.futures import ProcessPoolExecutor
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root, wherever it is checked out
sys.path.insert(0, REPO)
from _shared.config import Budget
from gaussian.core import simulate_gaussian, gaussian_truth, gaussian_fit, gaussian_kl
OUT = os.path.join(REPO, 'gaussian/results_eta')
TEST, TRAJ, LAM = 112025, 200, 10.
KEEP = ('fresh_only', 'mixed_unregularized', 'method2', 'method2_growing')

def chunk(args):
    rounds, start, count = args
    r = simulate_gaussian(Budget(rounds=rounds), LAM, TEST, start, count)
    return start, {m: r[m]['excess_nll'] for m in KEEP}

def run(rounds, workers=12):
    size = TRAJ // workers + 1
    jobs = [(rounds, s, min(size, TRAJ - s)) for s in range(0, TRAJ, size)]
    with ProcessPoolExecutor(workers) as ex: parts = sorted(ex.map(chunk, jobs), key=lambda p: p[0])
    return {m: np.concatenate([p[1][m] for p in parts]) for m in KEEP}

def calibrate(sizes, reps=4000, d=5):
    """Expected excess NLL KL(P*||MLE on m real vectors), Monte Carlo per m."""
    mu, cov = gaussian_truth(d); L = np.linalg.cholesky(cov); rng = np.random.default_rng(7)
    return np.array([np.mean([gaussian_kl(mu, cov, *gaussian_fit(mu + rng.normal(size=(m, d)) @ L.T))
                              for _ in range(reps)]) for m in sizes])

if __name__ == '__main__':
    t = time.time()
    # 1. Reproduce the saved 100-generation constant / unregularized curves (same seeds -> identical).
    import csv
    saved = {}
    for row in csv.DictReader(open(f'{REPO}/gaussian/results/curves.csv')):
        if row['metric'] == 'excess_nll': saved.setdefault(row['method'], {})[int(row['generation'])] = float(row['mean'])
    short = run(100)
    for m in ('mixed_unregularized', 'method2'):
        new = short[m].mean(0); old = np.array([saved[m][g] for g in range(101)])
        print(f'{m}: max |new - saved| over 101 generations = {np.abs(new - old).max():.2e}')
    # 2. Long run.
    R = 300; res = run(R); print(f'simulated {R} generations x {TRAJ} trajectories in {time.time() - t:.0f}s')
    f, N = 0.2, 200; M = N * (1 + f * np.arange(R + 1))
    sizes = np.unique(np.geomspace(60, 2 * M[-1], 40).astype(int))
    curve = calibrate(sizes); print(f'calibrated {len(sizes)} sizes in {time.time() - t:.0f}s')
    np.savez(f'{OUT}/gauss_eta.npz', sizes=sizes, curve=curve, M=M, **res)
