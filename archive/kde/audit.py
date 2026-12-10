"""Independent saved-state checks using dense kernels, not the FFT fit routine."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from .core import Config, METHODS, sample, truth, grid, simulate

ROOT = Path(__file__).resolve().parent


def audit(out=ROOT / 'results'):
    out = Path(out)
    meta = json.loads((out / 'run.json').read_text())
    c = Config(**meta['config'])
    centers, _, dx = grid(c)
    kernel = np.exp(-.5 * ((centers[:, None] - centers) / c.bandwidth) ** 2)
    kernel /= np.exp(-.5 * (np.arange(-int(np.ceil(8*c.bandwidth/dx)),
        int(np.ceil(8*c.bandwidth/dx))+1)*dx/c.bandwidth)**2).sum()
    kernel[np.abs(centers[:, None]-centers) > np.ceil(8*c.bandwidth/dx)*dx] = 0
    target = truth(c)
    maximum_error = 0.
    checked = 0
    # First eight IDs are declared before examining their saved values.
    count = min(8, meta['trajectories'])
    with np.load(out / 'trajectories.npz') as z:
        saved = {m: z[f'{m}__density_mass'][:count] for m in METHODS}
        boundary_mass = {m: float(z[f'{m}__boundary_mass'].max()) for m in METHODS}
        for m in METHODS:
            np.testing.assert_array_equal(z[f'{m}__training_count'], c.batch)
            if not np.isfinite(z[f'{m}__grid_kl']).all():
                raise AssertionError('nonfinite saved KL')
    state = {}
    r0 = [np.random.default_rng([meta['test_seed'], s, 0]) for s in range(count)]
    ra = [np.random.default_rng([meta['test_seed'], s, 1]) for s in range(count)]

    def direct_fit(batch):
        ids = np.floor((batch + c.half_width) / dx).astype(int)
        histogram = np.zeros((count, c.cells))
        np.add.at(histogram, (np.arange(count)[:, None], ids), 1/c.batch)
        p = np.maximum(histogram @ kernel.T, 1e-300)
        return p / p.sum(axis=-1, keepdims=True)

    initial = direct_fit(np.array([sample(target, r.random(c.batch), c) for r in r0]))
    for m in METHODS: state[m] = initial.copy()
    for n in range(c.rounds + 1):
        if n:
            real = np.array([sample(target, r.random(c.batch), c) for r in ra])
            u = np.array([r.random(c.batch-c.fresh) for r in ra])
            for m in METHODS:
                previous = state[m]
                if m == 'fresh_only': batch = real
                else:
                    synthetic = np.array([sample(p, v, c) for p, v in zip(previous, u)])
                    batch = np.column_stack((real[:, :c.fresh], synthetic))
                empirical = direct_fit(batch)
                # Independently derive the normalized objective coefficient.
                coefficients = empirical + (meta['strength']*previous if m == 'method2' else 0)
                state[m] = coefficients / coefficients.sum(axis=-1, keepdims=True)
        for m in METHODS:
            error = float(np.max(np.abs(state[m]-saved[m][:, n])))
            maximum_error = max(maximum_error, error)
            if error > 1e-7: raise AssertionError(f'independent density audit failed at {m}/{n}: {error}')
            checked += count
    # Same seeds, bandwidth, lambda and horizon: only discretization is changed.
    comparisons = {}
    base = simulate(c, meta['strength'], meta['test_seed'], 0, count, True)
    fine = simulate(replace(c, cells=2*c.cells), meta['strength'], meta['test_seed'], 0, count, True)
    for m in METHODS:
        comparisons[m] = dict(base_final_kl=float(base[m]['grid_kl'].mean()),
                             fine_final_kl=float(fine[m]['grid_kl'].mean()),
                             base_variance_ratio=float(base[m]['variance_ratio'].mean()),
                             fine_variance_ratio=float(fine[m]['variance_ratio'].mean()))
    report = dict(independent_saved_density_checks=checked,
        audited_trajectory_ids=list(range(count)), maximum_mass_error=maximum_error,
        method='Independent dense Gaussian kernels and coefficient normalization; no FFT fitting or regularize calls.',
        fine_grid_sensitivity=comparisons,
        all_training_count_entries_verified=True,
        maximum_saved_boundary_mass=boundary_mass)
    (out / 'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__': audit()
