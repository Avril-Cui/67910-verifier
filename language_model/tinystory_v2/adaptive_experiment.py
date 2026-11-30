"""Paired, one-generation evidence-adaptive anchor experiment (no remote actions unless submit is invoked).

Plan freezes source, starting checkpoints, data signature and the reference curve. A preparation GPU task per seed
samples a shared batch, fits out-of-fold pilots, and freezes gates. Separate GPU tasks train the final arms.
All final fits restart at the SAME original checkpoint; pilot parameters never initialize a final learner.
"""
import argparse
import fcntl
import gc
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .adaptive_anchor import (assign_contexts, cluster_contexts, control_weights, debiased_gate_statistics, gate_statistics,
                              score_evidence, story_folds, threeway_gate_statistics)
from .analysis import Curve, sweep_curve
from .common import DATA_KEYS, check_data, digest, file_hash, model_config, read, source_hash, write
from .model import atomic_save, evaluate, fit, load_model, sample, seed_all, story_statistics

ARMS = ('baseline', 'adaptive', 'uniform', 'shuffled', 'compute', 'copy')


def paired_gate(s):
    return s.get('gate_method', 'teacher') == 'debiased_paired'


def strength_sweep(s):
    return s.get('gate_method') == 'strength_sweep'


def threeway_gate(s):
    return s.get('gate_method') == 'threeway'


def evidence_gate(s):
    return paired_gate(s) or threeway_gate(s)


def validate(s):
    keys = {'sources', 'source_variant', 'source_generation', 'final_epochs', 'pilot_epochs', 'pilot_strength_factor',
            'anchor_factor', 'groups', 'cluster_tokens', 'cluster_iterations', 'min_stories_per_fold',
            'min_tokens_per_fold', 'confidence_z', 'gate_temperature', 'weight_floor', 'arms', 'copy_epochs',
            'optimizer', 'carry_optimizer'}
    if set(s) - {'gate_method', 'reference_factor', 'strength_factors', 'strong_pilot_strength_factor'} != keys:
        raise ValueError(f'Adaptive configuration keys differ: {set(s) ^ keys}')
    if s.get('gate_method', 'teacher') not in ('teacher', 'debiased_paired', 'strength_sweep', 'threeway'):
        raise ValueError('Unknown gate method.')
    if evidence_gate(s) and (not isinstance(s.get('reference_factor'), (int, float)) or
                          isinstance(s['reference_factor'], bool) or not np.isfinite(s['reference_factor']) or
                          s['reference_factor'] <= 0 or s['pilot_strength_factor'] >= 1 or
                          s['weight_floor'] != s['pilot_strength_factor']):
        raise ValueError('Paired gates need a positive reference factor and floor equal to the weak pilot factor < 1.')
    if threeway_gate(s):
        factor = s.get('strong_pilot_strength_factor')
        if isinstance(factor, bool) or not isinstance(factor, (int, float)) or not np.isfinite(factor) or factor <= 1:
            raise ValueError('Three-way gates need a finite strong pilot factor > 1.')
    elif 'strong_pilot_strength_factor' in s:
        raise ValueError('strong_pilot_strength_factor requires the threeway gate.')
    for k in ('source_generation', 'final_epochs', 'pilot_epochs', 'groups', 'cluster_tokens', 'cluster_iterations',
              'min_stories_per_fold', 'min_tokens_per_fold', 'copy_epochs'):
        if isinstance(s[k], bool) or not isinstance(s[k], int) or s[k] < (0 if k == 'source_generation' else 1):
            raise ValueError(f'{k} must be a valid integer.')
    if s['groups'] > 32767 or s['cluster_tokens'] < s['groups'] or s['min_stories_per_fold'] < 2:
        raise ValueError('Invalid cluster/support sizes.')
    for k in ('pilot_strength_factor', 'gate_temperature', 'weight_floor', 'anchor_factor', 'confidence_z'):
        if isinstance(s[k], bool) or not isinstance(s[k], (int, float)) or not np.isfinite(s[k]) or s[k] <= 0:
            raise ValueError(f'{k} must be positive and finite.')
    if s['pilot_strength_factor'] > 1 or s['weight_floor'] > 1:
        raise ValueError('Pilot factor and gate floor must be <= 1.')
    if not s['sources'] or len({x['seed'] for x in s['sources']}) != len(s['sources']):
        raise ValueError('Need distinct source seeds.')
    for x in s['sources']:
        if set(x) != {'run', 'seed'} or not isinstance(x['seed'], int) or x['seed'] < 0 \
                or Path(x['run']).name != x['run'] or x['run'] in ('.', '..'):
            raise ValueError('Each source needs a simple run name and a nonnegative integer seed.')
    if strength_sweep(s):
        factors = s.get('strength_factors', {})
        if not isinstance(factors, dict) or set(factors) != set(s['arms']) or factors.get('baseline') != 1:
            raise ValueError('Strength sweep needs exactly one factor per arm and baseline factor 1.')
        for name, factor in factors.items():
            if not name or any(x not in 'abcdefghijklmnopqrstuvwxyz0123456789_' for x in name) \
                    or (name != 'baseline' and not name.startswith('strong')) \
                    or isinstance(factor, bool) or not isinstance(factor, (int, float)) \
                    or not np.isfinite(factor) or factor < 1 or (name != 'baseline' and factor == 1):
                raise ValueError('Use baseline=1 and safe strong* arm names with finite factors > 1.')
        if len(factors) < 2 or len(set(factors.values())) != len(factors):
            raise ValueError('Need distinct strengths including a stronger-than-baseline arm.')
    elif 'strength_factors' in s:
        raise ValueError('strength_factors requires gate_method strength_sweep.')
    allowed = set(ARMS) | ({'fixed_weak', 'fixed_strong'} if threeway_gate(s) else set())
    if not s['arms'] or len(set(s['arms'])) != len(s['arms']) or \
            (not strength_sweep(s) and not set(s['arms']) <= allowed):
        raise ValueError('Invalid or duplicate arms.')
    optim = s['optimizer']
    if set(optim) != {'learning_rate', 'weight_decay', 'warmup_steps', 'lr_decay', 'matched_masks'} \
            or optim['matched_masks'] is not True or optim['weight_decay'] != 0 \
            or optim['lr_decay'] != 'cosine' or not np.isfinite(optim['learning_rate']) \
            or optim['learning_rate'] <= 0 or not isinstance(optim['warmup_steps'], int) or optim['warmup_steps'] < 1:
        raise ValueError('Use a matched-mask, zero-decay cosine optimizer for this controlled probe.')
    if not isinstance(s['carry_optimizer'], bool):
        raise ValueError('carry_optimizer must be boolean.')


def save_array(path, array):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        np.save(stream, array)
    temporary.replace(path)


def plan(settings, pool, data, sweep, root):
    validate(settings)
    root.mkdir(parents=True, exist_ok=True)
    sources, shared = [], None
    for spec in settings['sources']:
        src = pool / spec['run']
        c = read(src / 'config.json')
        if not 0 < c['fresh_fraction'] <= 1:
            raise ValueError('The adaptive probe needs a positive fresh fraction.')
        if round(c['stories']*c['fresh_fraction']) < 1:
            raise ValueError('The rounded fresh-story count must be positive.')
        if spec['seed'] not in c['seeds']:
            raise ValueError('Source seed is not part of that lineage.')
        v = next(v for v in c['variants'] if v['name'] == settings['source_variant'])
        if v.get('batch', 'mixed') != 'mixed' or not v['fresh'] or not v['ce'] or v.get('fresh_start') is not None:
            raise ValueError('This probe requires a standard mixed lineage with the usual fresh-data ordering.')
        folder = src / f'{settings["source_variant"]}_s{spec["seed"]}' / f'g{settings["source_generation"]:02d}'
        if settings['source_generation'] == 0:
            folder = src / f'initial_s{spec["seed"]}/g00'
        metrics = read(folder / 'metrics.json')
        if metrics['generation'] != settings['source_generation']:
            raise ValueError('Wrong source generation.')
        files = {name: file_hash(folder / name) for name in
                 ['model.pt', 'metrics.json'] + (['optimizer.pt'] if settings['carry_optimizer'] else [])}
        if metrics['checkpoint_hash'] != files['model.pt']:
            raise ValueError('Source checkpoint checksum differs from its metrics.')
        fields = DATA_KEYS + tuple(model_config(c)) + ('stories', 'fresh_fraction', 'microbatch', 'accumulation',
                                                     'eval_batch', 'eval_stories')
        comparable = {k: c[k] for k in fields}
        if shared is not None and comparable != shared:
            raise ValueError('Source lineages use different models, data, or batch settings.')
        shared = comparable
        needed = c['stories'] + (settings['source_generation'] + 1) * round(c['stories'] * c['fresh_fraction'])
        manifest = check_data(c, data, required=needed)
        source_plan = read(src / 'tasks.json')
        if source_plan['data_signature'] != digest(manifest):
            raise ValueError('Source lineage used a different prepared dataset.')
        sources.append(dict(**spec, folder=str(folder.resolve()), files=files, model_config=c))
    # Reuse the sweep's compatibility check; the probe changes training, but keeps the reference scale fixed.
    from .experiment import RECURSION_ONLY
    sweep_config = read(sweep / 'config.json')
    base = sources[0]['model_config']
    if {k: v for k, v in sweep_config.items() if k not in RECURSION_ONLY} != \
            {k: v for k, v in base.items() if k not in RECURSION_ONLY}:
        raise ValueError('Reference curve has different shared settings.')
    curve = sweep_curve(sweep)
    if len(curve['sizes']) < 2 or base['stories'] not in curve['sizes']:
        raise ValueError('The reference learning curve is incomplete.')
    tasks = [dict(seed=x['seed'], arm='prepare') for x in sources]
    tasks += [dict(seed=x['seed'], arm=arm) for x in sources for arm in settings['arms']]
    value = dict(settings=settings, sources=sources, data=str(data.resolve()), data_signature=digest(manifest),
                 source_hash=source_hash(), curve=curve, tasks=tasks)
    value['signature'] = digest(value)
    if (root / 'plan.json').exists():
        if read(root / 'plan.json') != value:
            raise ValueError('An existing plan differs. Resume its frozen code, or choose a NEW output directory.')
        print('Existing identical plan retained.')
        return
    check_data(base, data, verify=True, required=needed)
    for src in sources:
        target = root / f's{src["seed"]}/start'
        target.mkdir(parents=True, exist_ok=True)
        for name in src['files']:
            temporary = target / (name + '.tmp')
            shutil.copyfile(Path(src['folder']) / name, temporary)
            temporary.replace(target / name)
    code = root / 'code/language_model'
    code.mkdir(parents=True, exist_ok=True)
    (code / '__init__.py').write_text('')
    shutil.copytree(Path(__file__).parent, code / 'tinystory_v2', dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    write(root / 'plan.json', value)
    print(f'Frozen adaptive probe: {root}; {len(sources)} preparation tasks, {len(tasks)-len(sources)} final fits.')
    for i, task in enumerate(tasks):
        print(f'{i}: seed {task["seed"]}, {task["arm"]}')


def inputs(root):
    p = read(root / 'plan.json')
    if p.get('signature') != digest({k: v for k, v in p.items() if k != 'signature'}):
        raise ValueError('Frozen plan changed; use a new output directory for a new experiment.')
    validate(p['settings'])
    if p['source_hash'] != source_hash():
        raise ValueError('Use the frozen code in OUT/code; current training code differs from the plan.')
    if digest(read(Path(p['data']) / 'manifest.json')) != p['data_signature']:
        raise ValueError('Prepared data signature changed.')
    return p


def completed(root, task):
    return root / f's{task["seed"]}' / task['arm'] / ('done.json' if task['arm'] == 'prepare' else 'metrics.json')


def require_active_gate(root, seed):
    folder = root / f's{seed}/prepare'
    if not (folder / 'done.json').exists():
        raise ValueError('Preparation is not complete. Run the preparation stage first.')
    if read(folder / 'done.json')['gate_hash'] != file_hash(folder / 'gate.json'):
        raise ValueError('Gate settings changed.')
    gate = read(folder / 'gate.json')
    if gate.get('gate_method') == 'threeway':
        if all(abs(w - 1.) < .01 for w in gate['group_weights']):
            raise ValueError(f'Seed {seed}: all groups selected standard. Inspect evidence before new training.')
    elif min(gate['group_weights']) >= .99:
        raise ValueError(f'Seed {seed}: no group has at least 1% relaxation. Inspect gate evidence before new training.')


def submit(root, parallel, stage='auto'):
    if parallel < 1:
        raise ValueError('parallel must be positive.')
    p = inputs(root)
    if stage not in ('auto', 'prepare', 'final'):
        raise ValueError('Unknown submission stage.')
    if stage == 'auto':
        stage = ('final' if (root / 'final_stage.json').exists() else 'prepare') \
            if evidence_gate(p['settings']) else 'all'
    if stage == 'final':
        for src in p['sources']:
            if evidence_gate(p['settings']):
                require_active_gate(root, src['seed'])
            elif not completed(root, dict(seed=src['seed'], arm='prepare')).exists():
                raise ValueError('Preparation is not complete.')
    jobs = read(root / 'jobs.json') if (root / 'jobs.json').exists() else []
    for job in jobs:
        result = subprocess.run(['squeue', '-h', '-j', job['job'], '-o', '%i'], capture_output=True, text=True)
        if result.returncode and 'Invalid job id' not in result.stderr:
            raise RuntimeError(result.stderr)
        if result.stdout.strip():
            print(f'Job {job["job"]} is still active; no duplicate submitted.')
            return
    missing = [i for i, task in enumerate(p['tasks']) if not completed(root, task).exists()]
    prep = [i for i in missing if p['tasks'][i]['arm'] == 'prepare']
    rest = [i for i in missing if p['tasks'][i]['arm'] != 'prepare']
    if stage == 'prepare':
        rest = []
    elif stage == 'final':
        prep = []
        write(root / 'final_stage.json', dict(stage='final'))
    (root / 'logs').mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith('SBATCH_')}
    env['TS_OUT'] = str(root)
    dependency = None
    for indices in (prep, rest):
        if not indices:
            continue
        cmd = ['sbatch', '--parsable', '--account=mit_general', '--export=ALL', f'--chdir={root / "code"}',
               f'--array={",".join(map(str, indices))}%{parallel}', f'--output={root}/logs/adaptive-%A_%a.out']
        if dependency:
            cmd += [f'--dependency=afterok:{dependency}']
        cmd += [str(root / 'code/language_model/tinystory_v2/engaging/adaptive.sbatch')]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        dependency = result.stdout.strip().split(';')[0]
        if not dependency.isdigit():
            raise RuntimeError(f'Unexpected sbatch response: {result.stdout}')
        jobs.append(dict(job=dependency, indices=indices))
        write(root / 'jobs.json', jobs)
        print(f'Submitted {dependency}: indices {indices}')
    if not missing:
        print('All tasks are complete.')
    elif stage == 'prepare' and not prep:
        print('Preparation complete. Inspect summary.json; use submit --stage final to run the final fits.')


def load_pair(folder, prefix):
    return tuple(np.load(folder / f'{prefix}{suffix}.npy', mmap_mode='r') for suffix in ('', '_lengths'))


def paired_pilots(folder, start, teacher, rows, lengths, extra, folds, groups, centers, strength,
                  c, s, training_seed, device, stop):
    """Matched candidate updates; separately sampled reference corpus NEVER enters any fit."""
    reference = sample(teacher, max(2, round(s['reference_factor']*c['stories'])), c,
                       training_seed + 900000, folder, device, stop, prefix='gate_reference')
    if reference is None:
        return None
    reference_group_path = folder / 'gate_reference_groups.npy'
    if not reference_group_path.exists():
        assigned = assign_contexts(teacher, *reference, centers, c, device, stop)
        if assigned is None:
            return None
        save_array(reference_group_path, assigned)
    reference_groups = np.load(reference_group_path)
    names = ('weak', 'strong') if threeway_gate(s) else ('weak',)
    base_name = 'standard' if threeway_gate(s) else 'strong'  # v2's legacy name for the baseline pilot
    factors = [(base_name, 1.), ('weak', s['pilot_strength_factor'])]
    if threeway_gate(s):
        factors.append(('strong', s['strong_pilot_strength_factor']))
    sums = {name: np.zeros((len(rows), s['groups'])) for name in names}
    counts = np.zeros((len(rows), s['groups']), dtype=np.int64)
    reference_sums = {name: [] for name in names}
    reference_counts, pilot_tokens = [], 0
    for fold in (0, 1):
        train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
        pilots = {}
        for name, factor in factors:
            pilot_dir = folder / f'pilot{fold}_{name}'
            pilot_dir.mkdir(exist_ok=True)
            # Same initialization, Adam state, minibatch order, dropout RNG and schedule within each pair.
            seed_all(training_seed + 100 + fold)
            pilot = load_model(c, device, start / 'model.pt')
            if not (pilot_dir / 'done.json').exists():
                state = torch.load(start / 'optimizer.pt', map_location=device, weights_only=False) \
                    if s['carry_optimizer'] else None
                ok, history = fit(pilot, teacher, rows[train], lengths[train], strength*factor, c,
                                  training_seed + 100 + fold, pilot_dir / 'training.pt', device, stop,
                                  s['pilot_epochs'], lambda m: {}, anchor=extra, optim=s['optimizer'],
                                  optimizer_state=state)
                del state
                if not ok:
                    return None
                atomic_save(pilot_dir / 'model.pt', pilot.state_dict())
                tokens = int(lengths[train].sum(dtype=np.int64) + extra[1].sum(dtype=np.int64))*s['pilot_epochs']
                write(pilot_dir / 'done.json', dict(held_fold=fold, train_indices=train.tolist(),
                      held_indices=held.tolist(), epochs=s['pilot_epochs'], strength=strength*factor,
                      student_tokens=tokens, teacher_tokens=tokens, carry_optimizer=s['carry_optimizer'],
                      history=history))
                (pilot_dir / 'training.pt').unlink(missing_ok=True)
            else:
                pilot.load_state_dict(torch.load(pilot_dir / 'model.pt', map_location=device, weights_only=True))
            pilot_tokens += read(pilot_dir / 'done.json')['student_tokens']
            pilots[name] = pilot.eval().requires_grad_(False)
        scored_dir = folder / f'paired{fold}'
        scored_dir.mkdir(exist_ok=True)
        if not (scored_dir / 'done.json').exists():
            for candidate in names:
                prefix = candidate + '_' if threeway_gate(s) else ''
                for name, pair, labels in (('mixed', (rows[held], lengths[held]), groups[held]),
                                            ('reference', reference, reference_groups)):
                    scored = score_evidence(pilots[base_name], pilots[candidate], *pair, labels, s['groups'], c, device, stop)
                    if scored is None:
                        return None
                    for suffix, values in zip(('sums', 'counts'), scored):
                        save_array(scored_dir / f'{prefix}{name}_{suffix}.npy', values)
            write(scored_dir / 'done.json', dict(held_indices=held.tolist()))
        for candidate in names:
            prefix = candidate + '_' if threeway_gate(s) else ''
            sums[candidate][held] = np.load(scored_dir / f'{prefix}mixed_sums.npy')
            cm = np.load(scored_dir / f'{prefix}mixed_counts.npy')
            cq = np.load(scored_dir / f'{prefix}reference_counts.npy')
            reference_sums[candidate].append(np.load(scored_dir / f'{prefix}reference_sums.npy'))
            if candidate == 'weak':
                counts[held] = cm
                reference_counts.append(cq)
            elif not np.array_equal(counts[held], cm) or not np.array_equal(reference_counts[-1], cq):
                raise ValueError('Candidate evidence must use exactly the same contexts.')
        del pilot, pilots
        gc.collect()
    fraction = round(c['stories']*c['fresh_fraction'])/c['stories']
    if threeway_gate(s):
        weights, stats = threeway_gate_statistics(sums, counts, folds,
                             {name: np.stack(values) for name, values in reference_sums.items()},
                             np.stack(reference_counts), fraction, s)
    else:
        weights, stats = debiased_gate_statistics(sums['weak'], counts, folds, np.stack(reference_sums['weak']),
                                                 np.stack(reference_counts), fraction, s)
    return weights, stats, pilot_tokens


def prepare(root, p, src, device, stop):
    s, c, seed = p['settings'], src['model_config'], src['seed']
    folder = root / f's{seed}/prepare'
    folder.mkdir(parents=True, exist_ok=True)
    start = root / f's{seed}/start'
    generation = s['source_generation'] + 1
    training_seed = seed + generation * 10000
    teacher = load_model(c, device, start / 'model.pt').eval().requires_grad_(False)
    if not (folder / 'data_ready.json').exists():
        real_rows, real_lengths = load_pair(Path(p['data']), 'train')
        fresh = round(c['stories'] * c['fresh_fraction'])
        offset = c['stories'] + s['source_generation'] * fresh
        order = np.random.default_rng(seed).permutation(len(real_rows))
        indices = order[offset:offset + fresh]
        synthetic = sample(teacher, c['stories'] - fresh, c, training_seed, folder, device, stop)
        if synthetic is None:
            return False
        extra = sample(teacher, round(s['anchor_factor'] * c['stories']), c, training_seed + 500000,
                       folder, device, stop, prefix='anchor')
        if extra is None:
            return False
        # Pair every final arm on exactly these rows. No source flag is saved or passed to the gate/pilots.
        batch = np.concatenate([np.array(real_rows[indices]), np.asarray(synthetic[0])])
        lengths = np.concatenate([np.array(real_lengths[indices]), np.asarray(synthetic[1])])
        order = np.random.default_rng(training_seed).permutation(len(batch))
        save_array(folder / 'train.npy', batch[order])
        save_array(folder / 'train_lengths.npy', lengths[order])
        if not strength_sweep(s):
            save_array(folder / 'folds.npy', story_folds(len(batch), training_seed + 31))
        write(folder / 'data_ready.json', dict(fresh_start=offset, fresh_stories=fresh,
              fresh_indices_digest=digest(indices.tolist()), generation=generation,
              synthetic_statistics=story_statistics(*synthetic, c), reference_statistics=story_statistics(
                  np.array(real_rows[indices]), np.array(real_lengths[indices]), c)))
    rows, lengths = load_pair(folder, 'train')
    extra = load_pair(folder, 'anchor')
    if strength_sweep(s):
        # Direct full-batch strength comparison: no clustering, evidence scoring or pilot fits.
        strength = (1 + generation*c['fresh_fraction']**2)/c['fresh_fraction'] - 1
        tokens = int(lengths.sum(dtype=np.int64) + extra[1].sum(dtype=np.int64))
        gate = dict(gate_method='strength_sweep', strength=strength,
                    strengths={arm: strength*factor for arm, factor in s['strength_factors'].items()},
                    pilot_student_tokens=0, pilot_teacher_tokens=0, final_context_tokens_per_epoch=tokens)
        write(folder / 'gate.json', gate)
        write(folder / 'done.json', dict(files={file.name: file_hash(file) for file in folder.glob('*.npy')},
                                         gate_hash=file_hash(folder / 'gate.json')))
        print(f'Paired batch ready; strengths={gate["strengths"]}; no pilots needed.', flush=True)
        return True
    folds = np.load(folder / 'folds.npy')
    centers_path = folder / 'centers.npy'
    if not centers_path.exists():
        centers = cluster_contexts(teacher, rows, lengths, c, s, device, training_seed + 37, stop)
        if centers is None:
            return False
        save_array(centers_path, centers)
    centers = np.load(centers_path)
    for name, pair in (('train', (rows, lengths)), ('anchor', extra)):
        path = folder / f'{name}_groups.npy'
        if not path.exists():
            labels = assign_contexts(teacher, *pair, centers, c, device, stop)
            if labels is None:
                return False
            save_array(path, labels)
    groups = np.load(folder / 'train_groups.npy')
    strength = (1 + generation * c['fresh_fraction'] ** 2) / c['fresh_fraction'] - 1
    if evidence_gate(s):
        result = paired_pilots(folder, start, teacher, rows, lengths, extra, folds, groups, centers, strength,
                               c, s, training_seed, device, stop)
        if result is None:
            return False
        weights, stats, pilot_tokens = result
    else:
        for fold in (0, 1):
            pilot_dir = folder / f'pilot{fold}'
            pilot_dir.mkdir(exist_ok=True)
            train, held = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
            seed_all(training_seed + 100 + fold)
            pilot = load_model(c, device, start / 'model.pt')
            if not (pilot_dir / 'done.json').exists():
                # Fixed epochs; neither validation nor test data are used to train/select pilots or gates.
                ok, history = fit(pilot, teacher, rows[train], lengths[train], strength * s['pilot_strength_factor'],
                                  c, training_seed + 100 + fold, pilot_dir / 'training.pt', device, stop,
                                  s['pilot_epochs'], lambda m: {}, anchor=extra, optim=s['optimizer'])
                if not ok:
                    return False
                atomic_save(pilot_dir / 'model.pt', pilot.state_dict())
                context_tokens = int(lengths[train].sum(dtype=np.int64) + extra[1].sum(dtype=np.int64))
                write(pilot_dir / 'done.json', dict(held_fold=fold, train_indices=train.tolist(),
                      held_indices=held.tolist(), epochs=s['pilot_epochs'], strength=strength*s['pilot_strength_factor'],
                      student_tokens=context_tokens*s['pilot_epochs'], teacher_tokens=context_tokens*s['pilot_epochs'],
                      history=history))
                (pilot_dir / 'training.pt').unlink(missing_ok=True)
            else:
                pilot.load_state_dict(torch.load(pilot_dir / 'model.pt', map_location=device, weights_only=True))
            if not (pilot_dir / 'evidence.json').exists():
                scored = score_evidence(teacher, pilot, rows[held], lengths[held], groups[held], s['groups'], c, device, stop)
                if scored is None:
                    return False
                save_array(pilot_dir / 'sums.npy', scored[0])
                save_array(pilot_dir / 'counts.npy', scored[1])
                write(pilot_dir / 'evidence.json', dict(held_indices=held.tolist()))
            del pilot
            gc.collect()
        sums = np.zeros((len(rows), s['groups']))
        counts = np.zeros_like(sums, dtype=np.int64)
        for fold in (0, 1):
            held = np.flatnonzero(folds == fold)
            sums[held] = np.load(folder / f'pilot{fold}/sums.npy')
            counts[held] = np.load(folder / f'pilot{fold}/counts.npy')
        weights, stats = gate_statistics(sums, counts, folds, s)
        pilot_tokens = sum(read(folder / f'pilot{fold}/done.json')['student_tokens'] for fold in (0, 1))
    extra_groups = np.load(folder / 'anchor_groups.npy')
    variants, mean = control_weights(groups, extra_groups, weights, training_seed + 43)
    for arm, arrays in variants.items():
        for name, array in zip(('train', 'anchor'), arrays):
            save_array(folder / f'{arm}_{name}_weights.npy', array)
    context_tokens = int(lengths.sum(dtype=np.int64) + extra[1].sum(dtype=np.int64))
    compute_epochs = s['final_epochs'] + math.ceil(pilot_tokens / context_tokens)
    gate = dict(gate_method=s.get('gate_method', 'teacher'), group_weights=weights.tolist(), groups=stats,
                mean_weight=mean, strength=strength,
                weakened_groups=int((weights < 1 - 1e-6).sum()),
                weakened_token_fraction=float(sum(np.sum(w[g >= 0] < 1-1e-6) for w, g in
                    zip(variants['adaptive'], (groups, extra_groups))) / (groups.size - np.sum(groups < 0)
                                                                      + extra_groups.size - np.sum(extra_groups < 0))),
                pilot_student_tokens=pilot_tokens, pilot_teacher_tokens=pilot_tokens,
                final_context_tokens_per_epoch=context_tokens, compute_epochs=compute_epochs,
                note='Cross-fitted story-cluster bounds are heuristic, not simultaneous confidence guarantees.')
    if threeway_gate(s):
        gate['group_choices'] = [g['choice'] for g in stats]
        gate['choice_group_counts'] = {name: gate['group_choices'].count(name) for name in ('weak', 'standard', 'strong')}
        total = sum(int((g >= 0).sum()) for g in (groups, extra_groups))
        factors = dict(weak=s['pilot_strength_factor'], standard=1., strong=s['strong_pilot_strength_factor'])
        gate['choice_token_fractions'] = {name: float(sum(np.sum(w[g >= 0] == np.float32(factor))
            for w, g in zip(variants['adaptive'], (groups, extra_groups))))/total for name, factor in factors.items()}
        gate['changed_groups'] = int(np.sum(weights != 1.))
        gate['stronger_groups'] = int(np.sum(weights > 1.))
    write(folder / 'gate.json', gate)
    checksums = {file.name: file_hash(file) for file in folder.glob('*.npy')}
    write(folder / 'done.json', dict(files=checksums, gate_hash=file_hash(folder / 'gate.json')))
    if threeway_gate(s):
        print(f'Three-way choices: {gate["choice_group_counts"]}; token fractions: {gate["choice_token_fractions"]}', flush=True)
    print(f'Gate: mean weight={mean:.4f}, weakened groups={gate["weakened_groups"]}/{s["groups"]}; '
          f'compute control={compute_epochs} epochs', flush=True)
    return True


def train_arm(root, p, src, arm, device, stop):
    s, c, seed = p['settings'], src['model_config'], src['seed']
    prep, start = root / f's{seed}/prepare', root / f's{seed}/start'
    if evidence_gate(s):
        require_active_gate(root, seed)
    prepared = read(prep / 'done.json')
    for name, checksum in prepared['files'].items():
        if file_hash(prep / name) != checksum:
            raise ValueError(f'Prepared paired data/gates changed: {name}')
    if file_hash(prep / 'gate.json') != prepared['gate_hash']:
        raise ValueError('Gate settings changed.')
    gate = read(prep / 'gate.json')
    strength = gate['strength'] * (s['strength_factors'][arm] if strength_sweep(s) else 1.)
    if arm == 'fixed_weak':
        strength *= s['pilot_strength_factor']
    elif arm == 'fixed_strong':
        strength *= s['strong_pilot_strength_factor']
    folder = root / f's{seed}' / arm
    folder.mkdir(exist_ok=True)
    rows, lengths = load_pair(prep, 'train')
    extra = load_pair(prep, 'anchor')
    teacher = load_model(c, device, start / 'model.pt').eval().requires_grad_(False)
    training_seed = seed + (s['source_generation'] + 1) * 10000
    seed_all(training_seed)
    model = load_model(c, device, start / 'model.pt')
    weighted = arm if arm in ('adaptive', 'uniform', 'shuffled') else 'adaptive' if arm == 'copy' else None
    weights = None if weighted is None else tuple(np.load(prep / f'{weighted}_{name}_weights.npy', mmap_mode='r')
                                                 for name in ('train', 'anchor'))
    epochs = gate['compute_epochs'] if arm == 'compute' else s['copy_epochs'] if arm == 'copy' else s['final_epochs']
    state = torch.load(start / 'optimizer.pt', map_location=device, weights_only=False) \
        if s['carry_optimizer'] and arm != 'copy' else None
    validation = load_pair(Path(p['data']), 'validation')
    validation = tuple(x[:c['eval_stories']] for x in validation)
    monitor = lambda m: dict(validation_nll=evaluate(m, *validation, c, device))
    ok, history = fit(model, teacher, rows, lengths, strength, c, training_seed,
                       folder / 'training.pt', device, stop, epochs, monitor, anchor=extra,
                       ce_weight=0.0 if arm == 'copy' else 1.0, optim=s['optimizer'], optimizer_state=state,
                       kl_weights=weights)
    if not ok:
        return False
    atomic_save(folder / 'model.pt', model.state_dict())
    scores = {}
    for split in ('validation', 'test'):
        pair = tuple(x[:c['eval_stories']] for x in load_pair(Path(p['data']), split))
        scores[split + '_nll'], scores[split + '_kl_to_previous'] = evaluate(model, *pair, c, device, teacher)
    curve = Curve(p['curve']['sizes'], p['curve']['test_nll'])
    number = lambda x: float(x) if np.isfinite(x) else None
    initial = read(start / 'metrics.json')
    before = number(curve.size(initial['test_nll']) / c['stories'])
    after = number(curve.size(scores['test_nll']) / c['stories'])
    write(folder / 'metrics.json', dict(arm=arm, seed=seed, source_generation=s['source_generation'],
          **scores, initial_test_nll=initial['test_nll'], initial_validation_nll=initial['validation_nll'],
          initial_meff_over_N=before, meff_over_N=after,
          acquisition_per_fresh=None if before is None or after is None or arm == 'copy' else
              (after-before)/c['fresh_fraction'],
          train_nll=evaluate(model, rows[:2048], lengths[:2048], c, device),
          epochs=epochs, strength=strength, gate_mean=gate['mean_weight'] if weighted else 1.0,
          ce_weight=0 if arm == 'copy' else 1, carry_optimizer=state is not None,
          student_tokens=epochs*gate['final_context_tokens_per_epoch'],
          teacher_tokens=epochs*gate['final_context_tokens_per_epoch'],
          shared_pilot_student_tokens=gate['pilot_student_tokens'],
          shared_pilot_teacher_tokens=gate['pilot_teacher_tokens'], history=history,
          checkpoint_hash=file_hash(folder / 'model.pt')))
    (folder / 'training.pt').unlink(missing_ok=True)
    return True


def run_task(root, index, device, stop):
    p = inputs(root)
    task = p['tasks'][index]
    src = next(x for x in p['sources'] if x['seed'] == task['seed'])
    folder = root / f's{task["seed"]}' / task['arm']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if completed(root, task).exists():
            return True
        for name, checksum in src['files'].items():
            if file_hash(root / f's{task["seed"]}/start' / name) != checksum:
                raise ValueError('Frozen starting checkpoint/optimizer changed.')
        print(f'Adaptive probe: {task}', flush=True)
        return prepare(root, p, src, device, stop) if task['arm'] == 'prepare' else \
            train_arm(root, p, src, task['arm'], device, stop)


def report(root):
    p = read(root / 'plan.json')
    with (root / '.report.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        gates, records, pending = {}, [], []
        for task in p['tasks']:
            path = completed(root, task)
            if not path.exists():
                pending.append(task)
            elif task['arm'] == 'prepare':
                gates[str(task['seed'])] = read(path.parent / 'gate.json')
            else:
                records.append(read(path))
        summary = dict(settings=p['settings'], gates=gates, records=records, pending=pending,
                       selection_rule='Use validation for selection; test NLL is reporting only.')
        write(root / 'summary.json', summary)
        if strength_sweep(p['settings']):
            lines = strength_report(root, p, records, pending)
            (root / 'summary.md').write_text('\n'.join(lines) + '\n')
            print('\n'.join(lines), flush=True)
            return
        lines = ['Evidence-adaptive anchor: paired one-generation probe', '',
                 '| Seed | Arm | Validation NLL | Test NLL | m_eq/N | Gain / fresh | KL to teacher (validation) |',
                 '|---|---|---:|---:|---:|---:|---:|']
        fmt = lambda v: '—' if v is None else f'{v:.5f}'
        for r in records:
            lines.append(f'| {r["seed"]} | {r["arm"]} | {r["validation_nll"]:.5f} | {r["test_nll"]:.5f} | '
                         f'{fmt(r["meff_over_N"])} | {fmt(r["acquisition_per_fresh"])} | '
                         f'{r["validation_kl_to_previous"]:.6f} |')
        lines += ['', f'Pending tasks: {pending}', '', 'Gate diagnostics:']
        for seed, gate in gates.items():
            if threeway_gate(p['settings']):
                lines += [f'- Seed {seed}: group choices {gate["choice_group_counts"]}; '
                          f'token fractions {gate["choice_token_fractions"]}; mean multiplier {gate["mean_weight"]:.4f}.',
                          f'  Final-fit eligibility: {gate["changed_groups"] > 0}. '
                          'Choices are context-dependent and fixed during the final fit.', '',
                          'Each cell: estimated real gain in log-likelihood per token (lower bound), folds 0 / 1. '
                          'A choice needs a positive lower bound against both alternatives in both folds.', '',
                          '| Group | Choice | Multiplier | Weak vs standard | Strong vs standard | Weak vs strong |',
                          '|---|---|---:|---:|---:|---:|']
                for g in gate['groups']:
                    cell = lambda name: ' / '.join(f'{fmt(f["mean_gain"])} ({fmt(f["lower_bound"])})'
                                                   for f in g['comparisons'][name]['folds'])
                    lines += [f'| {g["group"]} | {g["choice"]} | {g["weight"]:g} | {cell("weak_vs_standard")} | '
                              f'{cell("strong_vs_standard")} | {cell("weak_vs_strong")} |']
                if gate['changed_groups'] == 0:
                    lines += ['All groups retained standard; no supported nonstandard choice was found.']
                elif len({g['choice'] for g in gate['groups']}) == 1:
                    lines += ['Every group selected the same strength: this is a global choice, not evidence of useful local routing.']
                continue
            lines += [f'- Seed {seed}: mean weight {gate["mean_weight"]:.4f}; '
                      f'{gate["weakened_groups"]} weakened groups; '
                      f'{gate["weakened_token_fraction"]:.1%} of anchor tokens relaxed.']
            if gate['weakened_groups'] == 0:
                lines += ['  Gate inactive: this run tests no selective relaxation. Do not interpret a tie as '
                          'evidence against the hypothesis.']
            if paired_gate(p['settings']):
                lines += [f'  Final-fit eligibility: {min(gate["group_weights"]) < .99} '
                          '(requires at least 1% relaxation in one group).', '',
                          '| Group | Weight | Mixed gain: folds 0 / 1 | Estimated real gain: folds 0 / 1 |',
                          '|---|---:|---:|---:|']
                for g in gate['groups']:
                    a, b = g['folds']
                    lines += [f'| {g["group"]} | {g["weight"]:.4f} | '
                              f'{fmt(a["mixed_mean_gain"])} / {fmt(b["mixed_mean_gain"])} | '
                              f'{fmt(a["mean_gain"])} / {fmt(b["mean_gain"])} |']
        lines += ['', 'The compute arm matches or slightly exceeds pilot + final student/teacher training-token '
                  'exposure, excluding extra reference sampling and gate feature extraction/scoring overhead. Copy resets Adam moments and '
                  'uses CE weight zero. Pilot overhead is shared physically; include it when comparing methods.']
        (root / 'summary.md').write_text('\n'.join(lines) + '\n')
        print('\n'.join(lines), flush=True)


def strength_report(root, p, records, pending):
    baseline = {r['seed']: r for r in records if r['arm'] == 'baseline'}
    fmt = lambda value: '—' if value is None else f'{value:.6f}'
    lines = ['Stronger anchor: paired generation-6 to generation-7 probe', '',
             'All arms use the same source weights, Adam state, data, epoch budget, and initial RNG seed.',
             'Select on validation NLL. Negative delta versus baseline means improvement; test is reporting only.', '',
             '| Seed | Arm | Lambda | Validation NLL | Delta val vs baseline | Test NLL | Delta test vs baseline | KL to teacher (val) |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in records:
        b = baseline.get(r['seed'])
        dv = r['validation_nll']-b['validation_nll'] if b else None
        dt = r['test_nll']-b['test_nll'] if b else None
        lines.append(f'| {r["seed"]} | {r["arm"]} | {r["strength"]:g} | {fmt(r["validation_nll"])} | '
                     f'{fmt(dv)} | {fmt(r["test_nll"])} | {fmt(dt)} | {fmt(r["validation_kl_to_previous"])} |')
    lines += ['', f'Pending tasks: {pending}', '']
    for src in p['sources']:
        start = read(root / f's{src["seed"]}/start/metrics.json')
        lines += [f'Seed {src["seed"]} unchanged teacher: validation NLL {start["validation_nll"]:.6f}; '
                  f'test NLL {start["test_nll"]:.6f}.']
    if not pending:
        for src in p['sources']:
            best = min((r for r in records if r['seed'] == src['seed']), key=lambda r: r['validation_nll'])
            lines += [f'Lowest validation NLL for seed {src["seed"]}: {best["arm"]} (lambda={best["strength"]:g}).']
    lines += ['', 'This is a single-update strength comparison. Smaller teacher KL alone is not evidence of '
              'better learning. Tiny NLL differences need replication; a one-seed minimum is not a proven optimum.']
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'submit', 'run', 'report'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--pool', type=Path)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--sweep', type=Path)
    parser.add_argument('--parallel', type=int, default=2)
    parser.add_argument('--stage', choices=('auto', 'prepare', 'final'), default='auto')
    parser.add_argument('--index', type=int)
    parser.add_argument('--max-seconds', type=int, default=19500)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    if args.command in ('plan', 'submit'):
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.plan.lock').open('w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.command == 'plan':
                if any(x is None for x in (args.config, args.pool, args.data, args.sweep)):
                    parser.error('plan needs --config, --pool, --data and --sweep')
                plan(read(args.config), args.pool.expanduser(), args.data.expanduser(), args.sweep.expanduser(), root)
            else:
                submit(root, args.parallel, args.stage)
    elif args.command == 'report':
        report(root)
    else:
        if args.index is None or args.index < 0:
            parser.error('run needs a nonnegative --index')
        if not torch.cuda.is_available() and not args.allow_cpu:
            raise RuntimeError('GPU allocation required; --allow-cpu is for smoke tests only.')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise RuntimeError('Use a bfloat16-capable GPU, e.g. L40S.')
        torch.set_num_threads(4)
        started, interrupted = time.monotonic(), [False]
        def handle(signum, frame):
            interrupted[0] = True
        for name in ('SIGUSR1', 'SIGTERM'):
            signal.signal(getattr(signal, name), handle)
        stop = lambda: interrupted[0] or time.monotonic() - started >= args.max_seconds
        ok = run_task(root, args.index, device, stop)
        if not ok:
            raise SystemExit(75)
        report(root)


if __name__ == '__main__':
    main()
