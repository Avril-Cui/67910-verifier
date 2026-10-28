"""Checks at three stages: preflight, generation-0 acceptance, and saved-run audit.

All validation lives here; only the initial-model gate controls recursive training.
"""
from dataclasses import replace
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image
import torch
from .data import images, partition, sample_batch, generation_schedule, prepare_continuation
from .model import make_model, make_scheduler
from .evaluate import evaluate_model, denoising_loss, grid_image
from .utils import (atomic_json, read_json, sha256, source_hash, seed_all,
                    autocast, log, source_compatible)


def require_initial_validation(c):
    root = Path(c.run_dir)
    path = root/'generation_0_validation.json'
    if not path.exists():
        raise ValueError('Generation 0 has no validation report; recursion is blocked.')
    report = read_json(path)
    required = {'smoke', 'finite_training', 'classifier', 'denoising', 'confidence', 'digit_coverage', 'visual'}
    if (not report.get('passed') or set(report.get('checks', {})) != required
            or not all(v is True for v in report['checks'].values())):
        raise ValueError('Generation 0 has not passed every required check; recursion is blocked.')
    expected = dict(config_hash=c.digest,
        checkpoint_hash=sha256(root/'generation_0'/'checkpoint.pt'), source_hash=source_hash(),
        validation_source_hash=source_hash(('evaluate.py', 'validation.py')),
        partition_hash=sha256(root/'partitions.json'), smoke_hash=sha256(root/'smoke.json'),
        evaluation_hash=sha256(root/'generation_0'/'evaluation'/'validation.json'),
        classifier_hash=sha256(root/'classifier.pt'),
        sample_grid_hash=sha256(root/'generation_0'/'evaluation'/'samples.png'))
    for key, value in expected.items():
        matches = (source_compatible(report.get(key), value, c)
                   if key == 'source_hash' else report.get(key) == value)
        if not matches:
            raise ValueError(f'Generation-0 validation is stale ({key}); recursion is blocked.')
    return report


def smoke(c, device):
    from .train import train_model
    root = Path(c.run_dir)/'smoke'
    root.mkdir(parents=True, exist_ok=True)
    seed_all(c.seed+17)
    x, _ = images(c, partition(c)['generations'][0][:64])
    model = make_model(c).to(device)
    scheduler = make_scheduler(c)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    clean = x[:8].to(device)
    noise = torch.randn_like(clean)
    times = torch.full((len(clean),), 300, device=device, dtype=torch.long)
    noisy = scheduler.add_noise(clean, noise, times)
    losses = []
    started = time.monotonic()
    for i in range(100):
        optimizer.zero_grad(set_to_none=True)
        with autocast(c, device):
            prediction = model(noisy, times).sample
        loss = (prediction.float()-noise).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        losses.append(float(loss.detach()))
    overfit_seconds = time.monotonic()-started
    model.eval()
    torch.save(model.state_dict(), root/'reload.pt')
    reloaded = make_model(c).to(device)
    reloaded.load_state_dict(torch.load(root/'reload.pt', map_location=device, weights_only=True))
    reloaded.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(noisy, times).sample, reloaded(noisy, times).sample, rtol=0, atol=0)
    # Recreate smoke outputs only, never experiment checkpoints.
    for name in ('continuous', 'resumed', 'zero_anchor'):
        if (root/name).exists():
            shutil.rmtree(root/name)
    local = replace(c, batch_size=16, checkpoint_every=2)
    train_model(local, root/'continuous', x, 4, 0, 'smoke', device, save_export=False)
    train_model(local, root/'resumed', x, 2, 0, 'smoke', device, save_export=False)
    train_model(local, root/'resumed', x, 4, 0, 'smoke', device, resume=True, save_export=False)
    a = torch.load(root/'continuous'/'checkpoint.pt', map_location='cpu', weights_only=False)
    b = torch.load(root/'resumed'/'checkpoint.pt', map_location='cpu', weights_only=False)
    max_difference = max(float((a['model'][k]-b['model'][k]).abs().max()) for k in a['model'])
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], b['model'][k], atol=1e-6, rtol=1e-5)
    # lambda=0 ignores the teacher without consuming additional training RNG.
    zero = replace(local, strength=0.)
    train_model(zero, root/'zero_anchor', x, 4, 0, 'smoke', device,
                teacher_path=root/'continuous'/'checkpoint.pt', reference=x[:16], save_export=False)
    z = torch.load(root/'zero_anchor'/'checkpoint.pt', map_location='cpu', weights_only=False)
    for k in a['model']:
        torch.testing.assert_close(a['model'][k], z['model'][k], atol=1e-6, rtol=1e-5)
    started = time.monotonic()
    pixels, excursions = sample_batch(c, reloaded, 8, c.seed+18, device)
    sampling_seconds = time.monotonic()-started
    grid_image(pixels.float()/127.5-1, root/'sampling_smoke.png', columns=8)
    passed = losses[-1] < .25*losses[0]
    result = dict(passed=passed, config_hash=c.digest, source_hash=source_hash(),
        small_batch=dict(initial_loss=losses[0], final_loss=losses[-1], updates=100,
                         elapsed_seconds=overfit_seconds),
        checkpoint_reload=True, resume_max_parameter_difference=max_difference,
        resume_tolerance=dict(atol=1e-6, rtol=1e-5), lambda_zero_equivalence=True,
        full_sampler=dict(images=8, steps=c.timesteps, elapsed_seconds=sampling_seconds, **excursions),
        training_seconds_per_update=a['elapsed_seconds']/4)
    atomic_json(Path(c.run_dir)/'smoke.json', result)
    log(f'Smoke checks: passed={passed}, fixed-batch loss {losses[0]:.4f} -> {losses[-1]:.4f}')
    if not passed:
        raise AssertionError('Small-batch overfit check failed')
    return result


def validate_initial(c, device, visual_pass=None, visual_notes=None):
    root = Path(c.run_dir)
    checkpoint = root/'generation_0'/'checkpoint.pt'
    smoke_path = root/'smoke.json'
    if not smoke_path.exists():
        raise ValueError('Run smoke checks before initial-model validation.')
    smoke = read_json(smoke_path)
    if not smoke['passed'] or not source_compatible(smoke['source_hash'], source_hash(), c) or smoke['config_hash'] != c.digest:
        raise ValueError('Smoke checks are failed or stale.')
    metrics = evaluate_model(c, checkpoint, root/'generation_0'/'evaluation', 0, device)
    partition_ids = partition(c)['validation'][:c.eval_samples]
    real, _ = images(c, partition_ids)
    seed_all(c.seed)
    initial = make_model(c).to(device).eval()
    untrained_loss = denoising_loss(c, initial, real, device)
    checks = dict(smoke=smoke['passed'], finite_training=metrics['training']['finite_training'],
        classifier=metrics['classifier_validation_accuracy'] >= .98,
        denoising=metrics['denoising_loss'] < untrained_loss,
        confidence=metrics['confidence_ge_09'] >= .8,
        digit_coverage=min(metrics['digit_frequencies']) >= .01)
    checkpoint_hash = sha256(checkpoint)
    report_path = root/'generation_0_validation.json'
    previous = read_json(report_path) if report_path.exists() else {}
    grid_hash = sha256(root/'generation_0'/'evaluation'/'samples.png')
    if (visual_pass is None and previous.get('checkpoint_hash') == checkpoint_hash
            and previous.get('config_hash') == c.digest and previous.get('sample_grid_hash') == grid_hash):
        visual_pass = previous.get('visual_pass')
        visual_notes = previous.get('visual_notes')
    if visual_pass and not visual_notes:
        raise ValueError('Visual acceptance requires a written assessment of the sample grid.')
    checks['visual'] = visual_pass is True
    report = dict(passed=all(checks.values()), checks=checks, config_hash=c.digest,
        checkpoint_hash=checkpoint_hash, source_hash=source_hash(),
        validation_source_hash=source_hash(('evaluate.py', 'validation.py')),
        partition_hash=sha256(root/'partitions.json'), smoke_hash=sha256(smoke_path),
        evaluation_hash=sha256(root/'generation_0'/'evaluation'/'validation.json'),
        classifier_hash=sha256(root/'classifier.pt'),
        sample_grid_hash=sha256(root/'generation_0'/'evaluation'/'samples.png'),
        visual_pass=visual_pass, visual_notes=visual_notes,
        untrained_denoising_loss=untrained_loss, denoising_loss=metrics['denoising_loss'],
        confidence_ge_09=metrics['confidence_ge_09'], digit_frequencies=metrics['digit_frequencies'],
        sample_grid=metrics['sample_grid'], steps=metrics['training']['step'])
    atomic_json(report_path, report)
    log(f'Generation-0 validation: {checks}; passed={report["passed"]}')
    return report


def audit_samples(folder, expected_count, parent_hash):
    folder = Path(folder)
    manifest = read_json(folder/'manifest.json')
    if manifest['count'] != expected_count or manifest['checkpoint_hash'] != parent_hash:
        raise AssertionError('Sampling count or parent model mismatch')
    complete = read_json(folder/'complete.json')
    if complete['signature'] != manifest:
        raise AssertionError('Incomplete or stale sampling result')
    expected_start = 0
    for shard in sorted(folder.glob('batch_*.pt')):
        saved = torch.load(shard, map_location='cpu', weights_only=False)
        if saved['signature'] != manifest or saved['start'] != expected_start:
            raise AssertionError('Sampling shard gap, duplicate, or wrong parent')
        for i, pixel in enumerate(saved['pixels']):
            actual = np.asarray(Image.open(folder/'images'/f'{expected_start+i:06d}.png'))
            np.testing.assert_array_equal(actual, pixel[0].numpy())
        expected_start += len(saved['pixels'])
    if expected_start != expected_count or len(list((folder/'images').glob('*.png'))) != expected_count:
        raise AssertionError('Incorrect sample count')
    return expected_start


def audit(c):
    root = Path(c.run_dir)
    p = partition(c)
    schedule = generation_schedule(c)
    if (root/'continuation.json').exists():
        prepare_continuation(c, schedule[-1]['generation'])
    for filename, expected in p['raw_hashes'].items():
        if sha256(Path(c.data_dir)/'MNIST'/'raw'/filename) != expected:
            raise AssertionError('MNIST raw data changed')
    rows = []
    initial = root/'generation_0'/'checkpoint.pt'
    seen_real = {method: set(p['generations'][0]) for method in
                 ('fresh_only', 'mixed_unregularized', 'method2')}
    for arrival in schedule:
        generation, methods = arrival['generation'], arrival['methods']
        initializations = set()
        for method in methods:
            folder = root/'generation_0' if generation == 0 else root/f'generation_{generation}'/method
            if not (folder/'complete.json').exists():
                continue
            done, data, training = [read_json(folder/f'{name}.json') for name in ('complete', 'dataset', 'training')]
            checkpoint_hash = sha256(folder/'checkpoint.pt')
            if done['checkpoint_hash'] != checkpoint_hash or done['config_hash'] != c.digest:
                raise AssertionError('Checkpoint hash or configuration mismatch')
            if data['real_count']+data['synthetic_count'] != 10000:
                raise AssertionError('Training budget changed')
            if data['partition_hash'] != sha256(root/'partitions.json'):
                raise AssertionError('Partition hash mismatch')
            if not training['finite_training'] or not training['fresh_optimizer_at_start']:
                raise AssertionError('Invalid training state')
            initializations.add(training['initial_parameter_hash'])
            expected_real = arrival['real_indices']
            checked = 0
            if method in ('mixed_unregularized', 'method2'):
                expected_real = expected_real[:2000]
                parent = initial if generation == 1 else root/f'generation_{generation-1}'/method/'checkpoint.pt'
                if data['real_count'] != 2000 or data['synthetic_count'] != 8000 or data['parent_hash'] != sha256(parent):
                    raise AssertionError('Invalid mixed dataset or recursive parent')
                checked += audit_samples(folder/'synthetic', 8000, sha256(parent))
                if method == 'method2' and training['signature']['parent_hash'] != sha256(parent):
                    raise AssertionError('Wrong anchor teacher')
            elif data['real_count'] != 10000 or data['synthetic_count'] != 0:
                raise AssertionError('Fresh-only or initial budget changed')
            if data['real_indices'] != expected_real:
                raise AssertionError('Unexpected real images used by learner')
            if generation:
                if seen_real[method].intersection(expected_real):
                    raise AssertionError('Real images were reused within a model lineage')
                seen_real[method].update(expected_real)
            if generation > c.generations and data.get('continuation_hash') != sha256(root/'continuation.json'):
                raise AssertionError('Continuation manifest mismatch')
            if (folder/'evaluation'/'samples'/'complete.json').exists():
                checked += audit_samples(folder/'evaluation'/'samples', 2000, checkpoint_hash)
            rows.append(dict(generation=generation, method=method, checkpoint_hash=checkpoint_hash,
                             checked_images=checked, steps=training['step']))
        if len(initializations) > 1:
            raise AssertionError('Students did not share a fresh initialization within the generation')
    later_exists = any(r['generation'] > 0 for r in rows)
    gate = require_initial_validation(c) if later_exists else None
    if gate and any(r['steps'] != gate['steps'] for r in rows):
        raise AssertionError('Unequal update budgets')
    expected_fits = sum(len(arrival['methods']) for arrival in schedule)
    result = dict(passed=True, complete=len(rows) == expected_fits, audited_models=rows,
                  expected_fits=expected_fits, generation_0_gate_passed=bool(gate),
                  partition_disjointness=True, real_data_unseen_within_lineage=True)
    atomic_json(root/'audit.json', result)
    print(f'Audit passed: {len(rows)}/{expected_fits} fits; {sum(r["checked_images"] for r in rows)} images checked.', flush=True)
    return result
