"""Run independent tuning and held-out testing; preserve original Method 1 files."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from classification.dynamic.simulation import Config, POLICIES, simulate
from classification.dynamic.tests import audit
from classification.dynamic.storage import save

ROOT = Path(__file__).resolve().parent


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mean_se(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return (float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values)))
            if len(values) > 1 else 0.)


def case_run(payload):
    c, options = payload
    start = time.monotonic()
    label = f'{c.input_mode}_'+('balanced' if c.prevalence == .5 else 'minority_0.1')
    out = Path(options['out'])/label
    out.mkdir(parents=True, exist_ok=True)
    sweep = []
    tuning = replace(c, trajectories=options['validation_trajectories'], test_size=1024)
    for delta in options['deltas']:
        r = simulate(tuning, {p:delta for p in POLICIES}, seed=20000, controls=False, final_only=True)
        for p in POLICIES:
            m = r['filter_'+p]
            mean, se = mean_se(m['sampled_cross_entropy'][-1])
            sweep.append(dict(policy=p, delta=delta, tuning_ce=mean, tuning_se=se,
                              admission_rate=float(m['admission_rate'][1:].mean()),
                              promoted=float(m['promoted'][1:].mean())))
        print(f'{label}: tuned delta={delta:g} ({time.monotonic()-start:.0f}s)', flush=True)
    chosen = {p:min((row for row in sweep if row['policy'] == p), key=lambda row:row['tuning_ce'])['delta']
              for p in POLICIES}
    r = simulate(c, chosen, seed=0)
    checked = audit(r, chosen, c)
    save(out/'trajectories.npz', r)
    write_csv(out/'sweep.csv', sweep)
    summary, pairs, curves = [], [], []
    for name, metrics in r.items():
        if name == '_audit':
            continue
        mean, se = mean_se(metrics['excess_ce'][-1])
        row = dict(case=label, method=name, excess_ce=mean, se=se)
        for k in ('admission_rate', 'real_admission', 'synthetic_admission', 'promoted'):
            v = metrics[k][1:]
            row[k] = float(np.nanmean(v)) if np.isfinite(v).any() else ''
        row['delta'] = chosen[name.removeprefix('filter_')] if name.startswith('filter_') else ''
        summary.append(row)
        for k in ('excess_ce', 'admission_rate', 'reference_drift', 'initial_drift',
                  'promoted', 'predictive_entropy', 'brier', 'reference_excess_ce'):
            for g, values in enumerate(metrics[k]):
                if np.isfinite(values).any():
                    m, e = mean_se(values)
                    curves.append(dict(case=label, method=name, metric=k, generation=g+1, mean=m, se=e))
    for p in POLICIES:
        for baseline in ('unfiltered_split', 'unfiltered_full', 'filter_frozen', 'random_'+p, 'frozen_full'):
            if baseline == 'filter_'+p:
                continue
            difference = r['filter_'+p]['excess_ce'][-1]-r[baseline]['excess_ce'][-1]
            m, e = mean_se(difference)
            pairs.append(dict(case=label, method='filter_'+p, baseline=baseline,
                              difference=m, paired_se=e))
    write_csv(out/'summary.csv', summary)
    write_csv(out/'paired.csv', pairs)
    write_csv(out/'curves.csv', curves)
    digest = hashlib.sha256(b''.join((ROOT/n).read_bytes() for n in ('core.py', 'simulation.py', 'run.py'))).hexdigest()
    (out/'run.json').write_text(json.dumps(dict(config=asdict(c), chosen=chosen,
        tuning_trajectories=options['validation_trajectories'], tuning_seed=20000,
        test_seed=0, delta_grid=options['deltas'], code_hash=digest,
        accepted_updates_audited=checked, elapsed_seconds=time.monotonic()-start,
        gate='paired holdout improvement > 2.58 SE + 0.0001; heuristic under adaptive reuse',
        reference_update='probability EMA, eta=0.2; no source labels or mixture fraction'), indent=2)+'\n')
    print(f'{label}: saved; chosen={chosen}, audited={checked} ({time.monotonic()-start:.0f}s)', flush=True)
    return label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--validation-trajectories', type=int, default=30)
    parser.add_argument('--generations', type=int, default=50)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--deltas', nargs='+', type=float, default=[.001, .005, .02, .08])
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if not args.plot_only:
        options = dict(out=str(args.out), validation_trajectories=args.validation_trajectories, deltas=args.deltas)
        cases = [Config(input_mode=mode, prevalence=prevalence,
                        trajectories=args.trajectories, generations=args.generations)
                 for mode in ('fixed', 'fresh') for prevalence in (.5, .1)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(case_run, (c, options)) for c in cases]
            for job in as_completed(jobs):
                job.result()
    from classification.dynamic.plotting import plot_results
    plot_results(args.out)


if __name__ == '__main__':
    main()
