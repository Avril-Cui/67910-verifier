"""Reconstruct every saved batch without calling the fitting routines."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
import numpy as np
from _shared.io import unpack
from .model import sigmoid, prevalence_intercept
from .core import augment
from .metrics import metric_values
from .method2 import objective_gradient_hessian

def audit(root):
    root = Path(root)
    report = {}
    for case in ('balanced', 'minority'):
        folder = root / case
        meta = json.loads((folder / 'run.json').read_text())
        sig = meta['signature']
        c = sig['config']
        lam = meta['strength']
        with np.load(folder / 'trajectories.npz') as z:
            data = unpack(z)
        checked = 0
        maximum = 0.0
        metric_error = 0.0
        N = c['batch']
        fresh = c['fresh']
        d = c['d']
        synthetic = N - fresh
        for s in range(sig['trajectories']):
            prevalence = 0.5 if case == 'balanced' else 0.1
            truth = np.r_[1.5, np.zeros(d - 1), prevalence_intercept(prevalence, 1.5)]
            r0, ra, rr, rt = [np.random.default_rng([sig['test_seed'], s, j]) for j in range(4)]
            Z0 = augment(r0.normal(size=(N, d)))
            y0 = (r0.random(N) < sigmoid(Z0 @ truth)).astype(float)
            R = augment(rr.normal(size=(c['reference_size'], d)))
            test = augment(rt.normal(size=(c['test_size'], d)))
            test_y = (rt.random(c['test_size']) < sigmoid(test @ truth)).astype(float)
            for n in range(c['rounds'] + 1):
                if not n:
                    Z = Z0
                    real_y = y0
                else:
                    Z = augment(ra.normal(size=(N, d)))
                    origin = np.zeros(N, dtype=bool)
                    origin[ra.permutation(N)[:fresh]] = True
                    real_y = (ra.random(N) < sigmoid(Z @ truth)).astype(float)
                    uniform = ra.random(N)
                for m, r in data.items():
                    theta = r['parameters'][s, n]
                    if not n or m == 'fresh_only':
                        y = real_y
                        strength = 0.0
                    else:
                        previous = r['parameters'][s, n - 1]
                        y = (uniform < sigmoid(Z @ previous)).astype(float)
                        y[origin] = real_y[origin]
                        strength = lam if m == 'method2' else 0.0
                    if strength:
                        _, grad, _ = objective_gradient_hessian(theta, Z, np.ones(N), y, R, sigmoid(R @ previous), strength, c['ridge'])
                    else:
                        grad = Z.T @ (sigmoid(Z @ theta) - y) / N + c['ridge'] * theta
                    norm = float(np.max(np.abs(grad)))
                    maximum = max(maximum, norm)
                    assert norm <= 1.1e-08
                    assert r['selected_count'][s, n] == N
                    checked += 1
                    if n == c['rounds']:
                        for k, v in metric_values(theta, test, truth, test_y).items():
                            np.testing.assert_allclose(v, r[k][s, n], atol=1e-13, equal_nan=True)
                            if np.isfinite(v):
                                metric_error = max(metric_error, abs(v - r[k][s, n]))
        report[case] = dict(fits_checked=checked, maximum_stationarity_or_moment_error=maximum, maximum_final_metric_error=metric_error, source_hash=sig['code_hash'])
        print(f'{case}: {report[case]}', flush=True)
    (root / 'audit.json').write_text(json.dumps(report, indent=2) + '\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'results')
    audit(p.parse_args().root)
