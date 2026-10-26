"""Run fixed fresh supply with growing synthetic arrivals; no hyperparameter tuning."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
import argparse
import hashlib
import json
import time
from pathlib import Path
from dataclasses import asdict, replace
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from classification.method2.annealing.core import Update
from classification.method2.growing.core import Config, Supply, simulate, audit
from classification.method2.run import write_csv, mean_se

ROOT = Path(__file__).resolve().parent


def code_hash():
    # Training source only: diagnostic plots can evolve without rerunning fits.
    files = [ROOT/'core.py', ROOT/'run.py', ROOT.parent/'annealing/core.py',
             ROOT.parent/'model.py', ROOT.parent.parent/'model.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()


def case_name(c):
    return 'fresh_balanced' if c.prevalence == .5 else 'fresh_minority_0.1'


def transferred_rules(c, source):
    folder = Path(source)/case_name(c)
    meta = json.loads((folder/'run.json').read_text())
    old = meta['signature']['config']
    expected = dict(d=c.d, batch_size=c.initial_size, prevalence=c.prevalence,
                    ridge=c.ridge, reference_size=c.reference_size, test_size=c.test_size, input_mode='fresh')
    if (any(old[key] != value for key, value in expected.items())
            or old['trajectories'] < c.trajectories or meta['signature']['test_seed'] != 0):
        raise ValueError('source study must have matching initialization, evaluation, and enough paired trajectories')
    return {'scheduled_kl': Update(**meta['chosen']['kl_scheduled']),
            'constant_kl': Update(**meta['chosen']['kl_constant'])}


def shard_task(payload):
    c, supply, start, count, options = payload
    rules = transferred_rules(c, options['source'])
    part = replace(c, trajectories=count)
    folder = Path(options['out'])/case_name(c)/'shards'/f'{start:04d}_{start+count:04d}'
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(config=asdict(part), supply=asdict(supply), trajectory_start=start,
                     seed=0, rules={name: asdict(rule) for name, rule in rules.items()},
                     training_source_hash=code_hash(), transferred_from=options['source'])
    if options['resume'] and (folder/'run.json').exists():
        old = json.loads((folder/'run.json').read_text())
        if old['signature'] != signature:
            raise ValueError('saved shard settings or training code changed')
        print(f'{case_name(c)} [{start}:{start+count}]: resumed', flush=True)
        return
    begun = time.monotonic()
    print(f'{case_name(c)} [{start}:{start+count}]: {c.rounds} rounds, fixed fresh count, growing synthetic arrivals', flush=True)
    result = simulate(part, supply, rules, seed=0, trajectory_start=start)
    checks = audit(result, part, supply, rules, seed=0, trajectory_start=start)
    np.savez_compressed(folder/'trajectories.npz', **{
        name+'__'+metric: a for name, metrics in result.items() for metric, a in metrics.items()})
    (folder/'run.json').write_text(json.dumps(dict(signature=signature, reconstructed_updates=checks,
                                                elapsed_seconds=time.monotonic()-begun), indent=2)+'\n')
    print(f'{case_name(c)} [{start}:{start+count}]: saved; {checks} verified fits ({time.monotonic()-begun:.0f}s)', flush=True)


def merge(c, supply, options):
    folder = Path(options['out'])/case_name(c)
    rules = transferred_rules(c, options['source'])
    parts = []; manifests = []
    for start in range(0, c.trajectories, options['shard_size']):
        count = min(options['shard_size'], c.trajectories-start)
        shard = folder/'shards'/f'{start:04d}_{start+count:04d}'
        manifests.append(json.loads((shard/'run.json').read_text()))
        with np.load(shard/'trajectories.npz') as saved:
            parts.append({key: saved[key] for key in saved.files})
    arrays = {key: np.concatenate([p[key] for p in parts], axis=1) for key in parts[0]}
    with np.load(Path(options['source'])/case_name(c)/'trajectories.npz') as source:
        for new_name, old_name in [('scheduled_kl', 'kl_scheduled'), ('constant_kl', 'kl_constant')]:
            np.testing.assert_array_equal(arrays[new_name+'__parameters'][:2],
                                          source[old_name+'__parameters'][:2, :c.trajectories])
        for key in source.files:
            if key.startswith('kl_scheduled__'):
                arrays[key.replace('kl_scheduled__', 'fixed_ratio_scheduled_kl__', 1)] = source[key][:, :c.trajectories]
    np.savez_compressed(folder/'trajectories.npz', **arrays)
    checkpoints = sorted({n for n in (0, 1, 10, 50, 100, 150, 199, c.rounds) if n <= c.rounds})
    names = sorted({key.split('__', 1)[0] for key in arrays})
    summaries = []; pairs = []; late = []
    for name in names:
        for n in checkpoints:
            if n >= len(arrays[name+'__excess_ce']):
                continue
            row = dict(case=case_name(c), method=name, round=n)
            for metric in ('excess_ce', 'cross_entropy', 'brier', 'minority_recall'):
                row[metric], row[metric+'_se'] = mean_se(arrays[name+'__'+metric][n])
            summaries.append(row)
        values = arrays[name+'__excess_ce']
        if len(values) == c.rounds+1 and c.rounds >= 100:
            difference, se = mean_se(values[-50:].mean(axis=0)-values[-100:-50].mean(axis=0))
            late.append(dict(case=case_name(c), method=name, difference=difference, paired_se=se))
    for baseline in ('constant_kl', 'unfiltered_arrivals', 'frozen_initial', 'oracle_real', 'fixed_ratio_scheduled_kl'):
        values = arrays[baseline+'__excess_ce']
        for n in checkpoints:
            if n >= len(values):
                continue
            difference, se = mean_se(arrays['scheduled_kl__excess_ce'][n]-values[n])
            pairs.append(dict(case=case_name(c), round=n, baseline=baseline,
                              difference=difference, paired_se=se))
    for filename, rows in [('summary.csv', summaries), ('paired.csv', pairs), ('late_trend.csv', late)]:
        if rows:
            write_csv(folder/filename, rows)
    signature = dict(config=asdict(c), supply=asdict(supply), test_seed=0,
                     training_source_hash=code_hash(), transferred_from=options['source'])
    (folder/'run.json').write_text(json.dumps(dict(signature=signature,
        rules={name: asdict(rule) for name, rule in rules.items()},
        reconstructed_updates=sum(m['reconstructed_updates'] for m in manifests),
        no_retuning=True, initial_and_first_arrival_parameters_match_source_exactly=True,
        indexing='round 0 = trusted initialization; subsequent rounds = new arrivals',
        primary_baseline='unregularized fit to the same current arrivals; not full-history training',
        earlier_reference='fixed-ratio scheduled KL through round 199; original generation 1 is round 0',
        scope='fresh independent Gaussian inputs; initial trusted real data carried forward through model parameters'), indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    parser.add_argument('--source', type=Path, default=ROOT.parent/'annealing/results')
    parser.add_argument('--rounds', type=int, default=200)
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--shard-size', type=int, default=50)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--real', type=int, default=40)
    parser.add_argument('--synthetic-first', type=int, default=160)
    parser.add_argument('--synthetic-increment', type=int, default=40)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if args.trajectories < 3 or args.rounds < 1 or args.shard_size < 1 or args.workers < 1:
        parser.error('invalid run size or worker count')
    supply = Supply(args.real, args.synthetic_first, args.synthetic_increment)
    supply.validate()
    configs = [Config(rounds=args.rounds, trajectories=args.trajectories, prevalence=p) for p in (.5, .1)]
    options = vars(args).copy()
    options['out'], options['source'] = str(args.out.resolve()), str(args.source.resolve())
    if not args.plot_only:
        jobs = [(c, supply, start, min(args.shard_size, c.trajectories-start), options)
                for c in configs for start in range(0, c.trajectories, args.shard_size)]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(shard_task, job) for job in jobs]
            for future in as_completed(futures):
                future.result()
        for c in configs:
            merge(c, supply, options)
    from classification.method2.growing.plotting import plot_results
    plot_results(args.out)


if __name__ == '__main__':
    main()
