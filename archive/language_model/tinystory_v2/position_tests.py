"""Pre-registered tests of the effective-sample-size account (wave 1 forks; plan T1-T3). No training.

    python -m language_model.tinystory_v2.position_tests [--forks reports/ess_wave1] [--out reports/position_tests.json]

Fork results are fetched to FORKS/<dataset>/g<GG>_<name>.json (probe_fork result.json). V = N / m_eff throughout.

Update-only control (fork `upd_fresh`): one anchored update from theta_{g-1} on B fresh rows only, lambda = m_{g-1}/B.
Exact absorption follows V' = (1 - k a)^2 V + k^2 a^2 (N / B) with k = 1 (then m' = m + B). The measured k_g (the
short root) is the share of the theory step the learner actually takes from that state: its absorption.

T1 closure: plug k_g into the lineage recursion V_g = (1 - f k_g a_g)^2 V_{g-1} + k_g^2 a_g^2 s with s = 1, tau2 = 0,
    a_g = f / (1 + g f^2) (the schedule), no fitted parameters. Reported two ways: one-step (from the measured
    V_{g-1}) and rollout (from V_0, compounding). Pass: rollout within 0.1N of measured m_eff at every generation.
T2 sampling noise: forks multM at g7 (multiplicity M). Prediction: V_7(M) = (1 - f k_7 a_7)^2 V_6 + k_7^2 a_7^2 s(M),
    s(M) = f + (1 - f) / M; the M = 1 point is the repro fork. Pass: measured gain rises with M, each within the
    stated tolerance of the prediction (0.03N).
T3 noise vs bias (A3): ensembles of resampled children at g7 (epoch scale 0.25) against their single members.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REPORTS = Path(__file__).resolve().parents[2] / 'reports'
F, N = 0.5, 10000
PREREG = dict(
    T1=dict(recursion='V_g = (1 - f k_g a_g)^2 V_{g-1} + k_g^2 a_g^2 s', s=1.0, tau2=0.0, f=F,
            schedule='a_g = f / (1 + g f^2)', tolerance_N=0.1, k_source='upd_fresh fork at generation g'),
    T2=dict(noise='s(M) = f + (1 - f) / M', k_source='upd_fresh at g7', tolerance_N=0.03, multiplicities=[1, 2, 3, 6]),
    T3=dict(rule='ensemble of K children recovers the scheduled gain -> noise; stays near the single-child share -> bias'),
)


def absorption(V, V_after, a, B, n=N):
    """Short root k of (1 - k a)^2 V + k^2 a^2 n/B = V_after (fresh-only update)."""
    noise = n / B
    A, Bq, C = V + noise, -2 * V, V - V_after
    disc = Bq * Bq - 4 * A * C
    if disc < 0:
        return math.nan
    return (-Bq - math.sqrt(disc)) / (2 * A) / a


def step(V, k, a, s=1.0, f=F):
    return (1 - f * k * a) ** 2 * V + (k * a) ** 2 * s


def scheduled(g, f=F):
    return f / (1 + g * f * f)


def load(folder):
    out = {}
    for p in sorted(Path(folder).glob('g*_*.json')):
        g, name = p.stem.split('_', 1)
        out.setdefault(name, {})[int(g[1:])] = json.loads(p.read_text())
    return out


def lineage_meff(dataset):
    """Measured lineage m_eff / N by generation (generation 0 first), on the same curve the forks used."""
    path = REPORTS / 'ess_wave1' / dataset / 'lineage.json'
    return {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else None


def t1(forks, lineage):
    upd = forks.get('upd_fresh', {})
    rows, rollout = [], 1.0
    gens = sorted(upd)
    for g in gens:
        r = upd[g]
        V, Va = N / r['m_before'], N / r['m_after']
        k = absorption(V, Va, 1 / (1 + r['strength']), r['fresh_rows'])
        a = scheduled(g)
        measured_prev = lineage.get(g - 1) if lineage else None
        one = 1 / step(N / (measured_prev * N), k, a) if measured_prev else None
        rollout = 1 / step(1 / rollout, k, a) if not math.isnan(k) else math.nan
        rows.append(dict(generation=g, k=k, gain_per_fresh_row=r['gain_per_fresh_row'], m_before=r['m_before'] / N,
                         predicted_one_step=one, predicted_rollout=rollout,
                         measured=lineage.get(g) if lineage else None, theory_exact=1 + g * F * F))
    errs = [abs(x['predicted_rollout'] - x['measured']) for x in rows if x['measured'] is not None]
    return dict(rows=rows, max_rollout_error_N=max(errs) if errs else None,
                passed=bool(errs) and max(errs) <= PREREG['T1']['tolerance_N'])


def t2(forks, lineage):
    upd = forks.get('upd_fresh', {}).get(7)
    if upd is None or lineage is None:
        return None
    V6 = 1 / lineage[6]
    k = absorption(N / upd['m_before'], N / upd['m_after'], 1 / (1 + upd['strength']), upd['fresh_rows'])
    a = scheduled(7)
    rows = []
    for M in PREREG['T2']['multiplicities']:
        r = forks.get('repro_ess' if M == 1 else f'mult{M}', {}).get(7)
        pred = 1 / step(V6, k, a, s=F + (1 - F) / M)
        meas = None if r is None or 'm_after' not in r else r['m_after'] / N
        rows.append(dict(M=M, predicted=pred, measured=meas))
    errs = [abs(r['predicted'] - r['measured']) for r in rows if r['measured'] is not None]
    meas = [r['measured'] for r in rows if r['measured'] is not None]
    return dict(k7=k, rows=rows, max_error_N=max(errs) if errs else None,
                monotone=bool(meas) and all(b >= a - 0.005 for a, b in zip(meas, meas[1:])))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--forks', type=Path, default=REPORTS / 'ess_wave1')
    parser.add_argument('--out', type=Path, default=REPORTS / 'position_tests.json')
    args = parser.parse_args()
    out = dict(preregistered=PREREG)
    for dataset in ('tinystories', 'wikitext'):
        folder = args.forks / dataset
        if not folder.exists():
            continue
        forks, lineage = load(folder), lineage_meff(dataset)
        out[dataset] = dict(T1=t1(forks, lineage), T2=t2(forks, lineage) if dataset == 'tinystories' else None,
                            repro={g: (r['test_nll'], r['lineage_test_nll']) for g, r in forks.get('repro_ess', {}).items()})
    args.out.write_text(json.dumps(out, indent=2, default=float) + '\n')
    print(json.dumps(out, indent=2, default=float))


if __name__ == '__main__':
    main()
