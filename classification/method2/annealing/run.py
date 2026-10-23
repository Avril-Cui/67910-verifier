"""Independent schedule validation, paired replenishment tests, saved audits."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-method1-mpl')
import argparse
import hashlib
import json
import time
from dataclasses import asdict, replace
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from classification.method2.simulation import Config, simulate as original_simulate
from classification.method2.annealing.core import Update, simulate, audit
from classification.method2.run import mean_se, write_csv

ROOT = Path(__file__).resolve().parent
FAMILIES = ('kl_constant', 'kl_scheduled', 'gradient_constant', 'gradient_scheduled')


def grid():
    result = {}
    for family in FAMILIES:
        kind = family.split('_')[0]
        if family.endswith('constant'):
            values = (.1, 1., 3., 10., 30., 100.) if kind == 'kl' else (.01, .03, .1, .3, .6, 1.)
            settings = [Update(kind, value) for value in values]
        else:
            values = (1., 10., 100.) if kind == 'kl' else (.1, .3, 1.)
            settings = [Update(kind, value, power) for value in values for power in (.6, .8)]
        for i, rule in enumerate(settings):
            result[f'{family}__{i}'] = rule
    return result


def code_hash():
    files = [ROOT/'core.py', ROOT/'run.py', ROOT/'plotting.py', ROOT.parent/'model.py',
             ROOT.parent.parent/'model.py', ROOT.parent/'simulation.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()


def import_controls(c, case, source):
    folder = Path(source)/case/'replenish'
    meta = json.loads((folder/'run.json').read_text())
    previous = meta['signature']['config']
    if meta['signature']['test_seed'] != 0 or any(previous[k] != value for k, value in asdict(c).items()):
        raise ValueError('saved controls must match every configuration field and test seed')
    names = ('unfiltered_history', 'unfiltered_arrivals', 'online_gradient', 'frozen_initial', 'oracle_real')
    result = {}
    with np.load(folder/'trajectories.npz') as saved:
        for name in names:
            result[name] = {key.split('__', 1)[1]: saved[key]
                            for key in saved.files if key.startswith(name+'__')}
    return result


def save_outputs(folder, result, c, rules, case, seed, burnin, control_source):
    checks = audit(result, c, rules, seed, burnin)
    np.savez_compressed(folder/'trajectories.npz', **{
        name+'__'+metric: values for name, metrics in result.items() for metric, values in metrics.items()})
    checkpoints = sorted({g for g in (1, 50, 100, 150, c.generations) if g <= c.generations})
    rows, pairs, late = [], [], []
    for name, metrics in result.items():
        for g in checkpoints:
            row = dict(case=case, method=name, generation=g)
            for metric in ('excess_ce', 'brier', 'minority_recall', 'predictive_entropy'):
                row[metric], row[metric+'_se'] = mean_se(metrics[metric][g-1])
            rows.append(row)
        if name in rules or name.endswith('_average'):
            for baseline in ('unfiltered_history', 'online_gradient', 'kl_constant'):
                if baseline not in result:
                    continue
                for g in checkpoints:
                    difference, se = mean_se(metrics['excess_ce'][g-1]-result[baseline]['excess_ce'][g-1])
                    pairs.append(dict(case=case, method=name, baseline=baseline, generation=g,
                                      difference=difference, paired_se=se))
        if c.generations >= 100:
            values = metrics['excess_ce']
            difference, se = mean_se(values[-50:].mean(axis=0)-values[-100:-50].mean(axis=0))
            late.append(dict(case=case, method=name, difference=difference, paired_se=se))
    for filename, values in [('summary.csv', rows), ('paired.csv', pairs), ('late_trend.csv', late)]:
        if values:
            write_csv(folder/filename, values)
    return dict(independent_saved_update_checks=checks, controls=control_source)


def primary_task(payload):
    c, options = payload
    case = c.input_mode+('_balanced' if c.prevalence == .5 else '_minority_0.1')
    folder = Path(options['out'])/case
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(config=asdict(c), validation_trajectories=options['validation_trajectories'],
                     validation_seed=30000, test_seed=0, burnin=options['burnin'], code_hash=code_hash(),
                     grid={name: asdict(rule) for name, rule in grid().items()}, source=options['source'])
    if options['resume'] and (folder/'run.json').exists():
        meta = json.loads((folder/'run.json').read_text())
        if meta['signature'] != signature:
            raise ValueError('code or settings changed; use a new output folder')
        print(f'{case}: resumed completed primary experiment', flush=True)
        return
    started = time.monotonic()
    print(f'{case}: validating 6 candidates per family on {options["validation_trajectories"]} independent trajectories', flush=True)
    candidates = grid()
    tuning = replace(c, trajectories=options['validation_trajectories'], test_size=1024)
    validation = simulate(tuning, candidates, seed=30000, burnin=options['burnin'], final_only=True)
    sweep, chosen = [], {}
    for family in FAMILIES:
        selection = []
        for name, rule in candidates.items():
            if not name.startswith(family+'__'):
                continue
            mean, se = mean_se(validation[name]['sampled_cross_entropy'][-1])
            average, average_se = mean_se(validation[name+'_average']['sampled_cross_entropy'][-1])
            sweep.append(dict(case=case, family=family, candidate=name, **asdict(rule),
                              validation_sampled_ce=mean, validation_se=se,
                              average_validation_ce=average, average_validation_se=average_se))
            selection.append((mean, name))
        # Averaging is an ablation of the same chosen rule, never separately retuned.
        chosen[family] = candidates[min(selection)[1]]
    write_csv(folder/'validation.csv', sweep)
    del validation
    print(f'{case}: chosen { {name: asdict(rule) for name, rule in chosen.items()} }; running test', flush=True)
    result = simulate(c, chosen, seed=0, burnin=options['burnin'])
    controls = import_controls(c, case, options['source'])
    for metrics in controls.values():
        np.testing.assert_array_equal(metrics['parameters'][0], result['kl_constant']['parameters'][0])
    # If validation selects the original lambda, verify the entire recursion exactly.
    constant_prefix_error = None
    if chosen['kl_constant'].initial == 10.:
        with np.load(Path(options['source'])/case/'replenish/trajectories.npz') as old:
            difference = result['kl_constant']['parameters']-old['arrivals_previous__parameters']
            constant_prefix_error = float(np.abs(difference).max())
            np.testing.assert_allclose(difference, 0., atol=0., rtol=0.)
    result.update(controls)
    details = save_outputs(folder, result, c, chosen, case, 0, options['burnin'], options['source'])
    (folder/'run.json').write_text(json.dumps(dict(signature=signature,
        chosen={name: asdict(rule) for name, rule in chosen.items()}, **details,
        exact_original_constant_KL_parameter_error=constant_prefix_error,
        tuning='minimum final sampled CE on independent validation trajectories; 6 candidates per family; averages share selected base rule',
        averaging='arithmetic parameter average from generation 20; evaluation only, never used as generator',
        elapsed_seconds=time.monotonic()-started), indent=2)+'\n')
    print(f'{case}: saved and audited {details["independent_saved_update_checks"]} updates ({time.monotonic()-started:.0f}s)', flush=True)


def robustness_task(payload):
    c, options = payload
    source_case = c.input_mode+('_balanced' if c.prevalence == .5 else '_minority_0.1')
    parent = json.loads((Path(options['out'])/source_case/'run.json').read_text())
    rules = {name: Update(**rule) for name, rule in parent['chosen'].items()}
    case = source_case+f'_real_{c.real_fraction:g}'
    folder = Path(options['out'])/'robustness'/case
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(config=asdict(c), test_seed=40000, code_hash=code_hash(),
                     rules=parent['chosen'], burnin=options['burnin'])
    if options['resume'] and (folder/'run.json').exists():
        if json.loads((folder/'run.json').read_text())['signature'] != signature:
            raise ValueError('robustness settings changed')
        print(f'{case}: resumed completed transfer test', flush=True)
        return
    started = time.monotonic()
    print(f'{case}: transfer test; original 20%-real choices frozen; {c.trajectories} trajectories', flush=True)
    result = simulate(c, rules, seed=40000, burnin=options['burnin'])
    controls = original_simulate(c, 'replenish', {'arrivals_previous': 10.}, seed=40000)
    controls.pop('_audit')
    controls.pop('arrivals_previous')
    for metrics in controls.values():
        np.testing.assert_array_equal(metrics['parameters'][0], result['kl_constant']['parameters'][0])
    result.update(controls)
    details = save_outputs(folder, result, c, rules, case, 40000, options['burnin'], 'new paired baseline recursions')
    (folder/'run.json').write_text(json.dumps(dict(signature=signature, chosen=parent['chosen'], **details,
        tuning='none; settings transferred from independent primary validation at 20% real',
        elapsed_seconds=time.monotonic()-started), indent=2)+'\n')
    print(f'{case}: saved transfer results ({time.monotonic()-started:.0f}s)', flush=True)


def dispatch(function, jobs, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(function, job) for job in jobs]
        for future in as_completed(futures):
            future.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT/'results')
    parser.add_argument('--source', type=Path, default=ROOT.parent/'results_200')
    parser.add_argument('--validation-trajectories', type=int, default=30)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--burnin', type=int, default=20)
    parser.add_argument('--robust-trajectories', type=int, default=50)
    parser.add_argument('--fractions', type=float, nargs='*', default=[0., .05, .5])
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    if (args.validation_trajectories < 3 or args.robust_trajectories < 3
            or args.workers < 1 or not 1 <= args.burnin <= 200
            or any(not 0 <= f <= 1 for f in args.fractions)):
        parser.error('invalid trajectories, workers, averaging burn-in, or fractions')
    options = vars(args).copy()
    options['out'], options['source'] = str(args.out.resolve()), str(args.source.resolve())
    if not args.plot_only:
        configs = [Config(input_mode=inputs, prevalence=p, generations=200)
                   for inputs in ('fixed', 'fresh') for p in (.5, .1)]
        dispatch(primary_task, [(c, options) for c in configs], args.workers)
        # Fresh inputs are the main real-world framing. No transfer retuning.
        configs = [Config(input_mode='fresh', prevalence=p, real_fraction=f, generations=200,
                          trajectories=args.robust_trajectories, test_size=1024)
                   for p in (.5, .1) for f in args.fractions]
        if configs:
            dispatch(robustness_task, [(c, options) for c in configs], args.workers)
    from classification.method2.annealing.plotting import plot_results
    plot_results(args.out)


if __name__ == '__main__':
    main()
