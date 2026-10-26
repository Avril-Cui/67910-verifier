"""Independent validation, resumable trajectory shards, plots and reports."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR','/tmp/67910-method1-mpl')
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from week2.core import Config, METHODS, simulate, flatten, unpack

ROOT = Path(__file__).resolve().parent
CASES = {'balanced':.5, 'minority':.1}
VALIDATION_SEED = 62025
TEST_SEED = 72025


def code_hash():
    dependencies = [ROOT/'core.py',ROOT/'run.py',ROOT.parent/'classification/model.py',
        ROOT.parent/'classification/method2/model.py',
        ROOT.parent/'classification/method2/annealing/core.py']
    return hashlib.sha256(b''.join(p.read_bytes() for p in dependencies)).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')


def candidates():
    configs = {}
    for initial in (1.,10.,30.):
        for family,exponent in (('constant_kl',0.),('scheduled_kl',.6)):
            configs[f'{family}_{initial:g}'] = (family,dict(initial=initial,exponent=exponent))
    for initial in (.1,.5,1.):
        for exponent in (0.,.6):
            configs[f'gradient_{initial:g}_{exponent:g}'] = (
                'scheduled_gradient',dict(initial=initial,exponent=exponent))
    return configs


def validation_task(payload):
    c, candidate, family, rule, reps = payload
    settings = {family:rule}
    start = time.perf_counter()
    result = simulate(c,settings,VALIDATION_SEED,0,reps,methods=(family,),
                      final_only=True,save_indices=False)[family]
    values = result['sampled_ce'][:,-1]
    return dict(candidate=candidate,family=family,rule=rule,
        clean_validation_ce=float(values.mean()),
        se=float(values.std(ddof=1)/np.sqrt(reps)),
        elapsed_seconds=time.perf_counter()-start)


def shard_task(payload):
    c, settings, start, count, folder, signature = payload
    out = Path(folder); out.mkdir(parents=True,exist_ok=True)
    before = time.perf_counter()
    result = simulate(c,settings,TEST_SEED,start,count)
    np.savez_compressed(out/'trajectories.npz',**flatten(result))
    write_json(out/'run.json',dict(signature=signature,start=start,count=count,
        elapsed_seconds=time.perf_counter()-before,
        checks='Exact row budgets; independent subset and original-KL objective gradients checked at every fitted update.'))
    return str(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out',type=Path,default=ROOT/'results')
    p.add_argument('--rounds',type=int,default=100)
    p.add_argument('--trajectories',type=int,default=200)
    p.add_argument('--validation-trajectories',type=int,default=30)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--shard-size',type=int,default=25)
    p.add_argument('--plot-only',action='store_true')
    p.add_argument('--resume',action='store_true')
    args = p.parse_args()
    if min(args.trajectories,args.validation_trajectories,args.workers,args.shard_size) < 1:
        p.error('positive counts required')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.plot_only:
        from week2.plotting import plot_and_report
        plot_and_report(args.out)
        return
    configs = {case:replace(Config(),rounds=args.rounds,prevalence=prevalence)
               for case,prevalence in CASES.items()}
    settings = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        validation_jobs = {}
        for case,c in configs.items():
            folder = args.out/case; folder.mkdir(exist_ok=True)
            signature = dict(config=asdict(c),trajectories=args.validation_trajectories,
                             seed=VALIDATION_SEED,code_hash=code_hash())
            path = folder/'validation.json'
            if args.resume and path.exists():
                saved = json.loads(path.read_text())
                if saved['signature'] != signature:
                    raise ValueError(f'changed validation configuration at {path}; use a new --out')
                settings[case] = saved['selected']
                continue
            if path.exists():
                raise ValueError(f'{path} exists; use --resume or a new --out')
            for name,(family,rule) in candidates().items():
                future = pool.submit(validation_task,(c,name,family,rule,args.validation_trajectories))
                validation_jobs[future] = case
        validation = {case:[] for case in CASES}
        for future in as_completed(validation_jobs):
            case = validation_jobs[future]
            r = future.result(); validation[case].append(r)
            print(f'validation {case}: {r["candidate"]}, CE={r["clean_validation_ce"]:.6f}',flush=True)
        for case,c in configs.items():
            if case in settings:
                continue
            settings[case] = {}
            for family in ('constant_kl','scheduled_kl','scheduled_gradient'):
                best = min((r for r in validation[case] if r['family']==family),
                           key=lambda r:r['clean_validation_ce'])
                settings[case][family] = best['rule']
            write_json(args.out/case/'validation.json',dict(
                signature=dict(config=asdict(c),trajectories=args.validation_trajectories,
                               seed=VALIDATION_SEED,code_hash=code_hash()),
                selection='Minimum final clean sampled CE on independent validation trajectories; no test tuning.',
                selected=settings[case],candidates=sorted(validation[case],key=lambda r:r['candidate'])))
            print(f'selected {case}: {settings[case]}',flush=True)
        jobs = {}
        for case,c in configs.items():
            signature = dict(config=asdict(c),settings=settings[case],seed=TEST_SEED,
                             trajectories=args.trajectories,code_hash=code_hash())
            for start in range(0,args.trajectories,args.shard_size):
                count = min(args.shard_size,args.trajectories-start)
                folder = args.out/case/'shards'/f'{start:04d}_{start+count:04d}'
                if args.resume and (folder/'run.json').exists() and (folder/'trajectories.npz').exists():
                    saved = json.loads((folder/'run.json').read_text())
                    if saved['signature'] != signature:
                        raise ValueError('changed test signature; use new --out')
                    continue
                future = pool.submit(shard_task,(c,settings[case],start,count,str(folder),signature))
                jobs[future] = (case,start)
        for future in as_completed(jobs):
            folder = future.result()
            print(f'completed {folder}',flush=True)
    for case,c in configs.items():
        shards = []
        elapsed = 0.
        for start in range(0,args.trajectories,args.shard_size):
            count = min(args.shard_size,args.trajectories-start)
            folder = args.out/case/'shards'/f'{start:04d}_{start+count:04d}'
            with np.load(folder/'trajectories.npz') as z:
                shards.append({key:z[key] for key in z.files})
            elapsed += json.loads((folder/'run.json').read_text())['elapsed_seconds']
        combined = {key:np.concatenate([s[key] for s in shards],axis=0) for key in shards[0]}
        np.savez_compressed(args.out/case/'trajectories.npz',**combined)
        write_json(args.out/case/'run.json',dict(config=asdict(c),settings=settings[case],
            trajectories=args.trajectories,test_seed=TEST_SEED,code_hash=code_hash(),
            summed_worker_seconds=elapsed))
    from week2.plotting import plot_and_report
    plot_and_report(args.out)


if __name__ == '__main__':
    main()
