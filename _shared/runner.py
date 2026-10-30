"""Validation, sharded simulation and reproducible output for parametric studies."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/67910-mpl')
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .config import Budget
from .io import flatten

REPO = Path(__file__).resolve().parents[1]
VALIDATION, TEST = 102025, 112025
LAMBDAS = (1., 5., 10., 20., 30.)


def fingerprint(family):
    paths = [Path(__file__), REPO/'_shared/config.py', REPO/'_shared/io.py', REPO/family/'core.py']
    if family == 'logistic_regression':
        paths += [REPO/family/f'{name}.py' for name in ('model','method2','metrics','_schema')]
    return hashlib.sha256(b''.join(p.read_bytes() for p in paths)).hexdigest()


def simulate(family, case, config, strength, seed, start, count, final_only=False):
    module = importlib.import_module(f'{family}.core')
    if family == 'gaussian':
        return module.simulate_gaussian(config, strength, seed, start, count, final_only)
    return module.simulate_logistic(config, strength, .5 if case == 'balanced' else .1,
                                   seed, start, count, final_only)


def validation_task(payload):
    family, case, config, strength, count = payload
    result = simulate(family, case, config, strength, VALIDATION, 0, count, True)['method2']
    values = result['sampled_nll' if family == 'gaussian' else 'sampled_ce'][:, -1]
    return dict(strength=strength, validation_loss=float(values.mean()),
                se=float(values.std(ddof=1)/np.sqrt(count)))


def test_task(payload):
    family, case, config, strength, start, count = payload
    return start, simulate(family, case, config, strength, TEST, start, count)


def compatible(saved, expected, root):
    if saved == expected: return True
    # A recorded, replay-verified relocation can reuse the ORIGINAL training hash.
    # Any subsequent mathematical/source change invalidates this exception.
    migration = root/'migration.json'
    if not migration.exists(): return False
    record = json.loads(migration.read_text())
    old, new = dict(saved), dict(expected)
    old_hash, new_hash = old.pop('code_hash'), new.pop('code_hash')
    return (old == new and record.get('replay_verified') is True
        and old_hash in record['original_training_code_hashes']
        and new_hash == record['current_layout_code_hash'])


def main(family):
    parser = argparse.ArgumentParser(description=f'Fixed-budget {family}: two baselines and constant-KL Method 2.')
    default_root = REPO/family/'results'
    parser.add_argument('--out', type=Path, default=default_root)
    parser.add_argument('--rounds', type=int, default=100)
    parser.add_argument('--trajectories', type=int, default=200)
    parser.add_argument('--validation-trajectories', type=int, default=30)
    parser.add_argument('--batch', type=int, default=200)
    parser.add_argument('--fresh', type=int, default=40)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render = importlib.import_module(f'{family}.plotting').plot_and_report
    if args.plot_only:
        render(args.out); return
    c = Budget(batch=args.batch, fresh=args.fresh, rounds=args.rounds)
    c.validate()
    if min(args.trajectories, args.validation_trajectories) < 3 or args.workers < 1:
        parser.error('at least three independent trajectories and one worker required')
    cases = ('gaussian',) if family == 'gaussian' else ('balanced', 'minority')
    signature = dict(config=asdict(c), trajectories=args.trajectories,
        validation_trajectories=args.validation_trajectories, validation_seed=VALIDATION,
        test_seed=TEST, code_hash=fingerprint(family), lambdas=list(LAMBDAS))
    folders = {case: args.out if family == 'gaussian' else args.out/case for case in cases}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs, rows, settings = {}, {}, {}
        for case in cases:
            folder = folders[case]; folder.mkdir(exist_ok=True)
            valpath = folder/'validation.json'
            if args.resume and valpath.exists():
                saved = json.loads(valpath.read_text())
                if not compatible(saved['signature'], signature, args.out):
                    raise ValueError('changed settings/source: use a new --out')
                settings[case] = saved['selected_strength']; continue
            if valpath.exists(): raise ValueError('results exist: use --resume or a new --out')
            rows[case] = []
            for lam in LAMBDAS:
                jobs[pool.submit(validation_task, (family, case, c, lam, args.validation_trajectories))] = case
        for job in as_completed(jobs):
            case = jobs[job]; row = job.result(); rows[case].append(row)
            print(f'{case} validation: {row}', flush=True)
        for case, candidates in rows.items():
            settings[case] = min(candidates, key=lambda r:(r['validation_loss'], r['strength']))['strength']
            (folders[case]/'validation.json').write_text(json.dumps(dict(signature=signature,
                selected_strength=settings[case], candidates=sorted(candidates,key=lambda r:r['strength']),
                criterion='Minimum final sampled loss on independent clean validation data; no test tuning.'), indent=2)+'\n')
        jobs = {}; changed = set()
        for case in cases:
            print(f'{case}: constant lambda {settings[case]:g}', flush=True)
            for start in range(0, args.trajectories, 25):
                count = min(25, args.trajectories-start)
                shard = folders[case]/'shards'/f'{start:04d}_{start+count:04d}'
                if args.resume and (shard/'run.json').exists():
                    saved = json.loads((shard/'run.json').read_text())
                    if not compatible(saved['signature'], signature, args.out) or saved['strength'] != settings[case]:
                        raise ValueError('changed shard settings')
                    if not (shard/'trajectories.npz').exists(): raise ValueError('missing saved shard')
                    continue
                job = pool.submit(test_task, (family, case, c, settings[case], start, count))
                jobs[job] = (case, shard, count); changed.add(case)
        for job in as_completed(jobs):
            case, shard, count = jobs[job]; start, result = job.result()
            shard.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(shard/'trajectories.npz', **flatten(result))
            (shard/'run.json').write_text(json.dumps(dict(signature=signature,
                strength=settings[case], start=start, count=count),indent=2)+'\n')
            print(f'{case}: saved {start}:{start+count}', flush=True)
    for case in cases:
        if case not in changed and (folders[case]/'trajectories.npz').exists(): continue
        parts = []
        for start in range(0, args.trajectories, 25):
            count = min(25, args.trajectories-start)
            with np.load(folders[case]/'shards'/f'{start:04d}_{start+count:04d}'/'trajectories.npz') as z:
                parts.append({k:z[k] for k in z.files})
        combined = {k:np.concatenate([part[k] for part in parts]) for k in parts[0]}
        np.savez_compressed(folders[case]/'trajectories.npz', **combined)
        (folders[case]/'run.json').write_text(json.dumps(dict(signature=signature,
            strength=settings[case], case=case),indent=2)+'\n')
    render(args.out)
