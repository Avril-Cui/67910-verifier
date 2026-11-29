"""Accounting analyses on finished recursion summaries (no training): the effective-step inversion and its checks.

E2  invert the recursion for the step each generation actually took, a~_n, against the scheduled a_n = 1/(1 + lambda_n).
B2  the same inversion for the from-scratch anchored learner, with the copy loss tau2_n of its copy-only control.
C3  sensitivity of the inversion to the noise level s (sigma^2 scaled by 0.5..1.5).
C4  yardstick check: invert in excess-loss units, V = (R_n / R_N) with R(m) = B m^-alpha fitted to the learning curve,
    instead of V = N / m_eff (which assumes risk ~ 1/m).
F   forecast test: fit sqrt(n), n^p and a saturating floor to m_eff on generations 1..12 and score them on 13..20.

    python -m language_model.tinystory_v2.accounting [--out reports/accounting.json]

Inputs are the report summaries in reports/ (tinystory_warmmatch{,2,3}_summary.json, tinystory_growing20_summary.json,
tinystory_control20_summary.json) and the 8N learning curve reports/tinystory_sweepx_curve.json (seed 3100).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from .common import effective_step

REPORTS = Path(__file__).resolve().parents[2] / 'reports'
F = 0.5
N = 10000


def scheduled_step(n, f=F):
    return f / (1 + n * f * f)  # a_n = 1 / (1 + lambda_n), lambda_n = (1 + n f^2) / f - 1


class Yardstick:
    """Test NLL <-> m: piecewise log-linear interpolation of the plain-fit learning curve, plus a power-law fit
    NLL(m) = L_inf + B m^-alpha for excess-loss units."""

    def __init__(self, path):
        c = json.loads(Path(path).read_text())
        self.sizes, self.nll = np.array(c['sizes'], float), np.array(c['test_nll'], float)
        (self.floor, self.scale, self.alpha), _ = curve_fit(lambda m, l, b, a: l + b * m ** -a, self.sizes, self.nll,
                                                            p0=(1.3, 30.0, 0.4), maxfev=20000)

    def size(self, nll):
        nll = np.asarray(nll, float)
        out = np.exp(np.interp(-nll, -self.nll, np.log(self.sizes), left=np.nan, right=np.nan))
        return out

    def excess(self, nll):
        return np.asarray(nll, float) - self.floor


def invert(V, noise=1.0, copy_loss=None, f=F):
    """Short and long roots of the step for every generation n >= 1 (V[0] is generation 0)."""
    out = []
    for n in range(1, len(V)):
        tau2 = 0.0 if copy_loss is None else copy_loss[n - 1]
        out.append(effective_step(f, V[n - 1], V[n], noise, tau2))
    return np.array(out)


def methods(name):
    return json.loads((REPORTS / name).read_text())['methods']


def pick(ms, key):
    return next(m for label, m in ms.items() if label.endswith(f'[{key}]'))


def summary(rows):
    return [None if not np.isfinite(x) else round(float(x), 4) for x in rows]


def forecast(meff, fit_to=12):
    """Fit three shapes to m_eff/N at n = 1..fit_to and score them (RMSE, in N) on n > fit_to."""
    n = np.arange(len(meff), dtype=float)
    train, test = (n >= 1) & (n <= fit_to), n > fit_to
    shapes = {
        'sqrt': (lambda x, c, b: c + b * np.sqrt(x), (1.0, 0.5)),
        'power': (lambda x, c, b, p: c + b * x ** p, (1.0, 0.5, 0.5)),
        'floor': (lambda x, c, b, k: c - b / (x + k), (4.0, 5.0, 1.0)),
    }
    out = {}
    for name, (fn, p0) in shapes.items():
        try:
            params, _ = curve_fit(fn, n[train], meff[train], p0=p0, maxfev=20000)
        except RuntimeError:
            continue
        pred = fn(n, *params)
        out[name] = dict(params=[float(p) for p in params],
                         rmse_holdout=float(np.sqrt(np.mean((pred[test] - meff[test]) ** 2))),
                         at_20=float(fn(20.0, *params)), at_40=float(fn(40.0, *params)))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=REPORTS / 'accounting.json')
    args = parser.parse_args()
    stick = Yardstick(REPORTS / 'tinystory_sweepx_curve.json')
    result = dict(yardstick=dict(floor=stick.floor, scale=stick.scale, alpha=stick.alpha))
    print(f'learning curve fit: NLL = {stick.floor:.3f} + {stick.scale:.2f} m^-{stick.alpha:.3f}')
    excess_N = float(stick.excess(np.interp(-np.log(N), -np.log(stick.sizes), stick.nll)))

    # E2 / C3 / C4 / F on the warm matched-mask learners.
    warm = {}
    for file, seed in (('tinystory_warmmatch_summary.json', 3100), ('tinystory_warmmatch2_summary.json', 3101),
                       ('tinystory_warmmatch3_summary.json', 3102)):
        ms = methods(file)
        for key in ('wm_grow', 'wm_cap'):
            try:
                warm[f'{key}_s{seed}'] = np.array(pick(ms, key)['test_nll'], float)
            except StopIteration:
                pass
    result['warm'] = {}
    for name, nll in warm.items():
        m = stick.size(nll) / N
        V = 1 / m
        n = np.arange(1, len(nll))
        a = scheduled_step(n)
        entry = dict(meff_over_N=summary(m), scheduled_a=summary(a))
        for scale in (0.5, 0.75, 1.0, 1.25, 1.5):
            short = invert(V, noise=scale)[:, 0]
            lam_eff = 1 / short - 1
            ok = np.isfinite(lam_eff) & (n >= 2)
            slope = float(np.polyfit(n[ok], lam_eff[ok], 1)[0]) if ok.sum() > 2 else math.nan
            entry[f'sigma2_{scale:g}'] = dict(step=summary(short), ratio=summary(short / a), lambda_eff_slope=slope)
        # C4: excess-loss units, generation-0-normalized risk R_n / R(N).
        Vx = stick.excess(nll) / excess_N
        short = invert(Vx)[:, 0]
        lam_eff = 1 / short - 1
        ok = np.isfinite(lam_eff) & (n >= 2)
        entry['excess_units'] = dict(step=summary(short), ratio=summary(short / a),
                                     lambda_eff_slope=float(np.polyfit(n[ok], lam_eff[ok], 1)[0]))
        entry['forecast'] = forecast(m)
        result['warm'][name] = entry
        base = entry['sigma2_1']
        print(f'\n{name}: m_eff/N at 2, 6, 12, 20 = ' + ', '.join(f'{m[k]:.3f}' for k in (2, 6, 12, 20)))
        print('  a~/a (sigma2 = 1)      ' + ' '.join(f'{x:.2f}' if x is not None else '  - ' for x in base['ratio']))
        print('  a~/a (excess units)    ' + ' '.join(f'{x:.2f}' if x is not None else '  - '
                                                   for x in entry['excess_units']['ratio']))
        print('  lambda_eff slope by sigma2 scale: ' + ', '.join(
            f'{s:g}: {entry[f"sigma2_{s:g}"]["lambda_eff_slope"]:.2f}' for s in (0.5, 0.75, 1.0, 1.25, 1.5))
              + f'; excess units: {entry["excess_units"]["lambda_eff_slope"]:.2f} (scheduled slope {F / 1:.2f})')
        print('  forecast fit g1-12, holdout RMSE g13-20 (N), value at 40: ' + '; '.join(
            f'{k} {v["rmse_holdout"]:.3f}, {v["at_40"]:.2f}' for k, v in entry['forecast'].items()))

    # B2: from-scratch anchored learner with the measured copy loss of its control.
    grow = pick(methods('tinystory_growing20_summary.json'), 'klgrowctx2ep2')
    ctrl = pick(methods('tinystory_control20_summary.json'), 'distillctx2ep2')
    nll, se = np.array(grow['test_nll'], float), np.array(grow['standard_error'], float)
    Vc = 1 / (stick.size(np.array(ctrl['test_nll'], float)) / N)
    tau2 = np.maximum(np.diff(Vc), 0)
    rows = []
    for n in range(1, 8):
        a = scheduled_step(n)
        roots = {}
        for label, shift in (('mid', 0.0), ('lo', -1.0), ('hi', 1.0)):  # +-1 standard error on this generation's NLL
            V = 1 / (stick.size(nll + shift * np.r_[np.zeros(n), se[n:n + 1], np.zeros(len(nll) - n - 1)]) / N)
            roots[label] = effective_step(F, V[n - 1], V[n], 1.0, tau2[n - 1])
        short = [roots[k][0] for k in ('lo', 'mid', 'hi')]
        rows.append(dict(n=n, scheduled=a, tau2=float(tau2[n - 1]), short_root=summary(short),
                         long_root=summary([roots[k][1] for k in ('lo', 'mid', 'hi')])))
        fin = [x for x in short if np.isfinite(x)]
        span = f'{min(fin) / a:.2f}-{max(fin) / a:.2f}' if fin else 'none (beats the optimum)'
        print(f'B2 n={n}: tau2={tau2[n - 1]:.3f}  a={a:.3f}  short root / a over +-1 SE: {span}')
    result['scratch_B2'] = rows
    args.out.write_text(json.dumps(result, indent=1))
    print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
