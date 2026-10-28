"""Train MNIST DDPMs and run the experiment from one command-line entry point."""
import argparse
from pathlib import Path
import time
import torch
from diffusers import DDPMPipeline
from .config import load_config
from .data import (BatchOrder, prepare, partition, images, sample_images,
                   prepare_continuation, generation_schedule)
from .model import make_model, make_scheduler, make_ema, anchor_weights, anchor_loss, load_ema
from .utils import (atomic_json, atomic_torch, read_json, sha256, source_hash,
                    state_hash, seed_all, rng_state, restore_rng, autocast, log,
                    setup_device, signatures_compatible, source_compatible)

METHODS = ('fresh_only', 'mixed_unregularized', 'method2')


def train_model(c, folder, data, steps, generation, method, device, resume=False,
                teacher_path=None, reference=None, data_manifest=None, save_export=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder/'checkpoint.pt'
    signature = dict(config_hash=c.digest, source_hash=source_hash(), generation=generation,
        method=method, dataset_hash=state_hash({'images': data}), dataset_size=len(data),
        parent_hash=sha256(teacher_path) if teacher_path else None,
        reference_hash=state_hash({'reference': reference}) if reference is not None else None)
    if checkpoint.exists() and not resume:
        raise ValueError(f'{checkpoint} exists: use --resume or a new run directory')
    seed_all(c.seed+10000*generation)
    model = make_model(c).to(device)
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=c.learning_rate,
        betas=(.9, .999), weight_decay=1e-6)
    ema = make_ema(model)
    ema.to(device)
    order = BatchOrder(len(data), c.seed+10000*generation+1)
    reference_order = BatchOrder(len(reference), c.seed+10000*generation+2) if reference is not None else None
    completed, elapsed, history = 0, 0., []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if not signatures_compatible(saved['signature'], signature, c):
            raise ValueError('Checkpoint configuration, source, dataset, or parent changed.')
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        ema.load_state_dict(saved['ema'])
        ema.to(device)
        order.load_state_dict(saved['batch_order'])
        if reference_order is not None:
            reference_order.load_state_dict(saved['reference_order'])
        completed, elapsed, history = saved['step'], saved['elapsed_seconds'], saved['history']
        initial_hash = saved['initial_parameter_hash']
        saved_rng = saved['rng']
    else:
        saved_rng = rng_state()
    teacher = None
    if teacher_path is not None and c.strength:
        teacher = load_ema(c, teacher_path, device)
        teacher_hash = state_hash(teacher.state_dict())
    restore_rng(saved_rng)  # Constructing the teacher must not change training RNG.
    data = data.to(device)
    reference = reference.to(device) if reference is not None else None
    scheduler = make_scheduler(c)
    raw_weights, normalized_weights = anchor_weights(scheduler, device)
    model.train()
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    log(f'Train {method} generation {generation}: {completed} -> {steps}, {len(data)} images')
    if completed > steps:
        raise ValueError('Requested steps are below the saved checkpoint.')

    def save(step):
        torch.cuda.synchronize(device)
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise FloatingPointError('Nonfinite model parameters')
        record = dict(signature=signature, step=step, model=model.state_dict(),
            ema=ema.state_dict(), optimizer=optimizer.state_dict(),
            lr_schedule=dict(step=step, warmup=c.warmup_steps, learning_rate=c.learning_rate),
            batch_order=order.state_dict(),
            reference_order=reference_order.state_dict() if reference_order else None,
            rng=rng_state(), elapsed_seconds=elapsed+time.monotonic()-started,
            history=history, initial_parameter_hash=initial_hash,
            finite_training=True, fresh_optimizer_at_start=True,
            peak_memory_bytes=torch.cuda.max_memory_allocated(device))
        atomic_torch(checkpoint, record)
        atomic_json(folder/'training.json', {k: record[k] for k in ('signature', 'step',
            'elapsed_seconds', 'history', 'initial_parameter_hash', 'finite_training',
            'fresh_optimizer_at_start', 'peak_memory_bytes')})

    for step in range(completed+1, steps+1):
        clean = data[order.next(c.batch_size).to(device)]
        noise = torch.randn_like(clean)
        times = torch.randint(c.timesteps, (len(clean),), device=device)
        noisy = scheduler.add_noise(clean, noise, times)
        lr = c.learning_rate*min(step/c.warmup_steps, 1.)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        with autocast(c, device):
            predicted = model(noisy, times).sample
        data_loss = (predicted.float()-noise).square().mean()
        regularizer = data_loss.new_zeros(())
        raw_kl = data_loss.new_zeros(())
        if teacher is not None:
            ref = reference[reference_order.next(c.batch_size).to(device)]
            rt = torch.randint(1, c.timesteps, (len(ref),), device=device)
            rx = scheduler.add_noise(ref, torch.randn_like(ref), rt)
            with torch.no_grad(), autocast(c, device):
                target = teacher(rx, rt).sample
            with autocast(c, device):
                prediction = model(rx, rt).sample
            regularizer, raw_kl = anchor_loss(prediction, target, rt, raw_weights, normalized_weights)
        loss = data_loss+c.strength*regularizer
        if not torch.isfinite(loss):
            raise FloatingPointError(f'Nonfinite loss at {step}')
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        ema.step(model.parameters())
        if step == 1 or step % 100 == 0 or step == steps:
            row = dict(step=step, data_loss=float(data_loss.detach()),
                anchor_loss=float(regularizer.detach()), transition_kl=float(raw_kl.detach()),
                gradient_norm=float(gradient), learning_rate=lr,
                elapsed_seconds=elapsed+time.monotonic()-started)
            history.append(row)
            log(f'{method} g{generation} step {step}/{steps}: mse={row["data_loss"]:.5f}, '
                f'anchor={row["anchor_loss"]:.5f}, elapsed={row["elapsed_seconds"]:.0f}s')
        if step % c.checkpoint_every == 0 or step == steps:
            save(step)
    if teacher is not None:
        if state_hash(teacher.state_dict()) != teacher_hash or any(p.grad is not None for p in teacher.parameters()):
            raise AssertionError('Frozen teacher changed or received gradients')
    if data_manifest is not None:
        atomic_json(folder/'dataset.json', data_manifest)
    if save_export:
        ema.store(model.parameters())
        ema.copy_to(model.parameters())
        DDPMPipeline(unet=model, scheduler=scheduler).save_pretrained(folder/'pipeline')
        ema.restore(model.parameters())
    atomic_json(folder/'complete.json', dict(checkpoint_hash=sha256(checkpoint),
        config_hash=c.digest, source_hash=source_hash(), steps=steps, generation=generation, method=method))
    return checkpoint


def initial(c, device, steps=None, resume=False):
    root = Path(c.run_dir)
    smoke_path = root/'smoke.json'
    if not smoke_path.exists():
        raise ValueError('Run check before training generation 0.')
    s = read_json(smoke_path)
    if not s['passed'] or s['config_hash'] != c.digest or not source_compatible(s['source_hash'], source_hash(), c):
        raise ValueError('Smoke checks failed or are stale.')
    steps = c.initial_steps if steps is None else steps
    if steps not in range(c.initial_steps, c.maximum_steps+1, c.initial_steps):
        raise ValueError('Initial steps must follow the configured increments and maximum.')
    saved_training = root/'generation_0'/'training.json'
    if saved_training.exists() and steps > read_json(saved_training)['step']:
        if not resume:
            raise ValueError('Use --resume to extend initial training.')
        # Preserve the inspected earlier result, but invalidate its gate before
        # changing weights. The new checkpoint must receive a new inspection.
        import shutil
        old_steps = read_json(saved_training)['step']
        archive = root/'generation_0'/f'archive_{old_steps:06d}'
        archive.mkdir(exist_ok=True)
        checkpoint = root/'generation_0'/'checkpoint.pt'
        if not (archive/'checkpoint.pt').exists():
            shutil.copy2(checkpoint, archive/'checkpoint.pt')
        for source in (root/'generation_0'/'evaluation', root/'generation_0_validation.json'):
            if source.exists():
                source.rename(archive/source.name)
    ids = partition(c)['generations'][0]
    x, _ = images(c, ids)
    return train_model(c, root/'generation_0', x, steps, 0, 'initial', device,
        resume=resume, data_manifest=dict(real_indices=ids, real_count=len(ids), synthetic_count=0,
                                        partition_hash=sha256(root/'partitions.json')))


def recursive(c, device, resume=False, through_generation=None):
    # This must precede creating directories, sampling, or loading any later data.
    from .validation import require_initial_validation
    gate = require_initial_validation(c)
    from .evaluate import evaluate_model, report
    import torch
    root = Path(c.run_dir)
    continuation_path = root/'continuation.json'
    if through_generation is not None or continuation_path.exists():
        if not resume:
            raise ValueError('Continuation requires --resume')
        target = through_generation if through_generation is not None else read_json(continuation_path)['through_generation']
        prepare_continuation(c, target)
    schedule = generation_schedule(c)
    for arrival in schedule[1:]:
        generation, real_ids = arrival['generation'], arrival['real_indices']
        real, _ = images(c, real_ids)
        for method in arrival['methods']:
            folder = root/f'generation_{generation}'/method
            parent = root/'generation_0'/'checkpoint.pt' if generation == 1 else root/f'generation_{generation-1}'/method/'checkpoint.pt'
            done = folder/'complete.json'
            if done.exists() and resume:
                complete = read_json(done)
                if complete['checkpoint_hash'] != sha256(folder/'checkpoint.pt') or complete['config_hash'] != c.digest or not source_compatible(complete['source_hash'], source_hash(), c):
                    raise ValueError('Completed recursive fit has changed')
                expected_ids = real_ids if method == 'fresh_only' else real_ids[:c.fresh_size]
                saved_data = read_json(folder/'dataset.json')
                if saved_data['real_indices'] != expected_ids:
                    raise ValueError('Completed recursive fit has different real data')
                if generation > c.generations and saved_data.get('continuation_hash') != sha256(continuation_path):
                    raise ValueError('Completed fit belongs to a different continuation')
                evaluate_model(c, folder/'checkpoint.pt', folder/'evaluation', generation, device)
                continue
            teacher_path, reference = None, None
            used_ids = real_ids if method == 'fresh_only' else real_ids[:c.fresh_size]
            metadata = dict(real_indices=used_ids, real_count=len(used_ids),
                synthetic_count=0 if method == 'fresh_only' else c.dataset_size-c.fresh_size,
                generation=generation, method=method,
                partition_hash=sha256(root/'partitions.json'),
                generation_0_validation_hash=sha256(root/'generation_0_validation.json'))
            if generation > c.generations:
                metadata['continuation_hash'] = sha256(continuation_path)
            if method == 'fresh_only':
                dataset = real
            else:
                # At g1 both mixed learners have the identical parent and paired
                # sampling seeds. Reuse those exact deterministic outputs rather
                # than running the same 1000-step sampler twice.
                if generation == 1 and method == 'method2' and not (folder/'synthetic').exists():
                    import os
                    import shutil
                    shared = root/'generation_1'/'mixed_unregularized'/'synthetic'
                    if (shared/'complete.json').exists():
                        shared_signature = read_json(shared/'manifest.json')
                        if shared_signature['checkpoint_hash'] != sha256(parent):
                            raise ValueError('Shared generation-1 sample cache has the wrong parent')
                        folder.mkdir(parents=True, exist_ok=True)
                        shutil.copytree(shared, folder/'synthetic', copy_function=os.link)
                synthetic = sample_images(c, parent, folder/'synthetic', c.dataset_size-c.fresh_size,
                    c.seed+2000000+10000*generation, device,
                    resume=resume or (generation == 1 and method == 'method2'))
                dataset = torch.cat([real[:c.fresh_size], synthetic])
                metadata.update(parent_checkpoint=str(parent), parent_hash=sha256(parent),
                    synthetic_manifest_hash=sha256(folder/'synthetic'/'manifest.json'))
                if method == 'method2':
                    teacher_path, reference = parent, synthetic[:c.reference_size]
            checkpoint = train_model(c, folder, dataset, gate['steps'], generation, method,
                device, resume=resume, teacher_path=teacher_path, reference=reference,
                data_manifest=metadata)
            evaluate_model(c, checkpoint, folder/'evaluation', generation, device)
        report(c)
    if continuation_path.exists():
        atomic_json(root/'continuation_complete.json', dict(generations=schedule[-1]['generation'],
            continuation_hash=sha256(continuation_path), config_hash=c.digest,
            gate_hash=sha256(root/'generation_0_validation.json')))
    else:
        atomic_json(root/'recursive_complete.json', dict(generations=c.generations,
            config_hash=c.digest, gate_hash=sha256(root/'generation_0_validation.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'check', 'train-initial', 'validate-initial', 'recursive', 'evaluate', 'audit'))
    parser.add_argument('--config', type=Path, default=Path('diffusion/config.json'))
    parser.add_argument('--run', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--steps', type=int)
    parser.add_argument('--through-generation', type=int,
                        help='Extend completed experiment with unseen-data mixed methods only')
    parser.add_argument('--split', choices=('validation', 'test'), default='validation')
    parser.add_argument('--visual', choices=('pass', 'fail'))
    parser.add_argument('--visual-notes')
    args = parser.parse_args()
    if args.through_generation is not None and args.command != 'recursive':
        parser.error('--through-generation is only valid for recursive')
    c = load_config(args.run/'config.json' if args.run else args.config)
    device = setup_device() if args.command not in ('prepare', 'audit') else None
    if args.command == 'prepare':
        prepare(c)
        log(f'MNIST prepared in {c.data_dir}; partitions saved to {c.run_dir}')
    elif args.command == 'check':
        from .validation import smoke
        smoke(c, device)
    elif args.command == 'train-initial':
        initial(c, device, args.steps, args.resume)
    elif args.command == 'validate-initial':
        from .validation import validate_initial
        report = validate_initial(c, device, None if args.visual is None else args.visual == 'pass', args.visual_notes)
        if not report['passed']:
            raise SystemExit('Generation 0 is not approved for recursion; inspect validation report and sample grid.')
    elif args.command == 'recursive':
        recursive(c, device, args.resume, args.through_generation)
    elif args.command == 'audit':
        from .validation import audit
        audit(c)
    else:
        from .evaluate import evaluate_model
        from .validation import require_initial_validation
        root = Path(c.run_dir)
        if args.split == 'test':
            require_initial_validation(c)
            if not (root/'recursive_complete.json').exists():
                raise ValueError('Finish the frozen recursive experiment before final test evaluation.')
            if (root/'continuation.json').exists():
                completed = root/'continuation_complete.json'
                if (not completed.exists() or read_json(completed).get('continuation_hash') != sha256(root/'continuation.json')):
                    raise ValueError('Finish the continuation before final test evaluation.')
        evaluate_model(c, root/'generation_0'/'checkpoint.pt', root/'generation_0'/'evaluation', 0, device, args.split)
        for arrival in generation_schedule(c)[1:]:
            generation = arrival['generation']
            for method in arrival['methods']:
                folder = root/f'generation_{generation}'/method
                if (folder/'complete.json').exists():
                    evaluate_model(c, folder/'checkpoint.pt', folder/'evaluation', generation, device, args.split)
        from .evaluate import report
        report(c)


if __name__ == '__main__':
    main()
