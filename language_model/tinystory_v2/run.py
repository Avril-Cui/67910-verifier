import argparse
import fcntl
import gc
import signal
import time
from pathlib import Path

import numpy as np
import torch

from .common import (DIAGNOSTIC_KEYS, FISHER_STORIES, check_data, check_recursion, config, digest, file_hash, fresh_count, fresh_rows, read,
                     reference_rows, rows_needed,
                     optimizer_settings, source_hash, tasks, variant, variant_epochs, variant_strength,
                     write)
from .model import atomic_save, diagonal_fisher, evaluate, fit, load_model, sample, seed_all, story_statistics


def load_split(data, split, count):
    return (np.load(data / f'{split}.npy', mmap_mode='r')[:count],
            np.load(data / f'{split}_lengths.npy', mmap_mode='r')[:count])


class Tempered(torch.nn.Module):
    """Wraps a model so that sampling draws at temperature T (logits / T); used only for synthetic stories.
    T = 0 is greedy decoding: every token but the most likely one gets logit -inf."""

    def __init__(self, model, temperature):
        super().__init__()
        self.model, self.temperature = model, temperature

    def scale(self, logits):
        if self.temperature == 0:
            return logits.masked_fill(logits < logits.max(-1, keepdim=True).values, float('-inf'))
        return logits / self.temperature

    def forward(self, ids, past=None, use_cache=False):
        out = self.model(ids, past=past, use_cache=use_cache)
        return (self.scale(out[0]), out[1]) if use_cache else self.scale(out)


def finish(model, metric, current, evaluation, c, device):
    scores = {f'{split}_nll': evaluate(model, *values, c, device) for split, values in evaluation.items()}
    metric.update(scores, test_perplexity=float(np.exp(scores['test_nll'])),
                  checkpoint_hash=file_hash(current / 'model.pt'))
    write(current / 'metrics.json', metric)
    print(f'  validation NLL={scores["validation_nll"]:.5f}; test NLL={scores["test_nll"]:.5f}', flush=True)
    (current / 'training.pt').unlink(missing_ok=True)
    return metric


def run_sweep(c, data, folder, task, device, stop, evaluation):
    """Cumulative-real reference: fit order[:m] from scratch, early-stopped on validation NLL."""
    current = folder / 'fit'
    current.mkdir(exist_ok=True)
    if (current / 'metrics.json').exists():
        return True
    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    indices = np.sort(order[:task['size']])
    batch, sizes = np.array(rows[indices]), np.array(lengths[indices])
    seed_all(task['seed'])
    model = load_model(c, device)
    print(f'{task["id"]}: {len(batch):,} reference stories, up to {c["max_epochs"]} epochs', flush=True)
    monitor = lambda m: dict(validation_nll=evaluate(m, *evaluation['validation'], c, device))
    complete, history = fit(model, None, batch, sizes, 0.0, c, task['seed'], current / 'training.pt', device, stop,
                            c['max_epochs'], monitor, early_stop=True)
    if not complete:
        return False
    best = next(r for r in history if r['selected'])
    atomic_save(current / 'model.pt', model.state_dict())
    finish(model, dict(size=task['size'], training_tokens=int(sizes.sum(dtype=np.int64)), best_epoch=best['epoch'],
                       best_step=best['step'], hit_max_epochs=best['epoch'] == c['max_epochs'], history=history),
           current, evaluation, c, device)
    (current / 'training.pt.best').unlink(missing_ok=True)
    return True


def run_recursion(c, data, root, folder, task, device, stop, evaluation):
    rows, lengths = load_split(data, 'train', None)
    order = np.random.default_rng(task['seed']).permutation(len(rows))
    v = variant(c, task['variant']) if task['method'] == 'kl' else None
    first, last = (0, 0) if task['method'] == 'initial' else (1, c['generations'])
    for generation in range(first, last + 1):
        current = folder / f'g{generation:02d}'
        current.mkdir(exist_ok=True)
        if (current / 'metrics.json').exists():
            continue
        seed = task['seed'] + 10000 * generation
        if generation == 1:
            previous = root / f'initial_s{task["seed"]}/g00/model.pt'
        else:
            previous = folder / f'g{generation - 1:02d}/model.pt'
        if generation and not previous.exists():
            raise ValueError(f'Missing previous model: {previous}')
        print(f'{task["id"]}: generation {generation}/{last}', flush=True)
        clock = time.monotonic()
        kind = v.get('batch', 'mixed') if v is not None and generation else 'mixed'
        indices = reference_rows(order, c, generation, task['method'])
        if kind == 'cumulative':   # archive oracle: every real story received so far (the sweep subset of size M_n)
            indices = order[:c['stories'] + generation * fresh_count(c)]
        if kind == 'fresh' and 'fresh_count' in v:   # a batch of its own size, from its own place in the data
            indices = fresh_rows(order, c, v, generation)
        if kind == 'mixed' and v is not None and generation and 'fresh_start' in v:
            indices = fresh_rows(order, c, v, generation)   # the usual fN fresh stories, from a later place in the data
        if v is not None and generation and not v['fresh']:
            indices = indices[:0]  # distillation-only control: no fresh data
        batch, sizes = np.array(rows[indices]), np.array(lengths[indices])
        fresh = np.ones(len(batch), dtype=bool)  # provenance: diagnostics only, never passed to fit
        teacher, extra, diagnostics = None, None, {}
        if generation and task['method'] in ('unregularized', 'kl') and kind != 'cumulative':
            teacher = load_model(c, device, previous).eval().requires_grad_(False)
            if len(batch):
                diagnostics['reference_stories'] = story_statistics(batch, sizes, c)
            if kind == 'mixed':    # batch 'fresh' keeps only the fresh rows: no synthetic training stories
                temperature = v.get('synthetic_temperature', 1.0) if v is not None else 1.0
                sampler = teacher if temperature == 1 else Tempered(teacher, temperature)
                synthetic = sample(sampler, c['stories'] - len(batch), c, seed, current, device, stop)
                if synthetic is None:
                    return False
                diagnostics['synthetic_stories'] = story_statistics(*synthetic, c)
                batch = np.concatenate([batch, np.asarray(synthetic[0])])
                sizes = np.concatenate([sizes, np.asarray(synthetic[1])])
                fresh = np.concatenate([fresh, np.zeros(len(synthetic[0]), dtype=bool)])
            if v is not None and v['anchor_factor'] > 0:
                # Extra contexts from the previous model, used only inside the KL term (the nu of Eq. 2).
                extra = sample(teacher, round(v['anchor_factor'] * c['stories']), c, seed + 500000, current,
                               device, stop, prefix='anchor')
                if extra is None:
                    return False
                extra = (np.asarray(extra[0]), np.asarray(extra[1]))
            if v is not None and v.get('anchor_previous_real'):
                # Diagnostic (keeps one generation of real data): the previous generation's real stories as KL contexts.
                old = reference_rows(order, c, generation - 1, task['method'])
                old = (np.array(rows[old]), np.array(lengths[old]))
                extra = old if extra is None else (np.concatenate([extra[0], old[0]]),
                                                   np.concatenate([extra[1], old[1]]))
        sample_seconds = time.monotonic() - clock  # wall time of this segment only (approximate across requeues)
        permutation = np.random.default_rng(seed).permutation(len(batch))
        batch, sizes, fresh = batch[permutation], sizes[permutation], fresh[permutation]
        strength = variant_strength(c, v, generation) if v is not None and generation else 0.0
        ce_weight = 1.0 if v is None or v['ce'] or not generation else 0.0
        epochs = variant_epochs(c, v) if v is not None and generation else c['epochs']
        space = v.get('anchor_space', 'kl') if v is not None and generation else 'kl'
        anchor = teacher if v is not None and strength > 0 and space == 'kl' else None
        weight_anchor = None
        if space != 'kl' and strength > 0:
            # Weight-space anchor (common.DIAGNOSTIC_KEYS): the previous weights and its diagonal Fisher per token on
            # the training and anchor contexts (saved, so a requeued fit uses the same estimate).
            fisher_path = current / 'fisher.pt'
            if fisher_path.exists():
                precision = torch.load(fisher_path, map_location=device, weights_only=True)
            else:
                pool_rows = batch if extra is None else np.concatenate([batch, extra[0]])
                pool_sizes = sizes if extra is None else np.concatenate([sizes, extra[1]])
                pick = np.sort(np.random.default_rng(seed + 31337).permutation(len(pool_rows))[:FISHER_STORIES])
                scorer = load_model(c, device, previous)
                precision = diagonal_fisher(scorer, pool_rows[pick], pool_sizes[pick], c, device, seed + 31337)
                del scorer
                atomic_save(fisher_path, precision)
            total = sum(float(w.sum()) for w in precision)
            count = sum(w.numel() for w in precision)
            diagnostics['fisher_mean'] = total / count
            if space == 'l2':
                precision = [torch.full_like(w, total / count) for w in precision]
            center = [p.detach().float().clone() for p in teacher.parameters()]
            weight_anchor = (center, precision)
            print(f'  weight-space anchor ({space}): mean Fisher per token {total / count:.3e}', flush=True)
        warm = bool(generation) and v is not None and v.get('init', 'scratch') == 'warm'
        optim = optimizer_settings(c, v if generation else None)
        early = bool(generation) and v is not None and v.get('early_stop', False)
        if early:      # the sweep's rule: up to max_epochs, keep the epoch with the best validation NLL
            epochs = c['max_epochs']
        seed_all(seed)
        model = load_model(c, device, previous if warm else None)  # random parameters unless warm-started
        if warm and 'shrink_perturb' in v:
            # weights <- s * previous + e * fresh random initialization (its own seed per generation, so the training
            # run's random stream is unchanged); the teacher keeps the previous model as it was.
            shrink, noise = v['shrink_perturb']
            with torch.random.fork_rng(devices=[torch.cuda.current_device()] if device.type == 'cuda' else []):
                seed_all(seed + 7919 * generation)
                init = load_model(c, device)
            with torch.no_grad():
                for p, q in zip(model.parameters(), init.parameters()):
                    p.mul_(shrink).add_(q, alpha=noise)
            del init
            print(f'  shrink and perturb: {shrink:g} x previous + {noise:g} x fresh initialization', flush=True)
        print(f'  {"warm start from previous model" if warm else "random initialization"}; stories={len(batch):,} ({int(fresh.sum()):,} reference); '
              f'anchor contexts={0 if extra is None else len(extra[0]):,}; lambda={strength:g}; '
              f'CE weight={ce_weight:g}; epochs={epochs}; lr={optim["learning_rate"]:g} ({optim["lr_decay"]}); '
              f'weight decay={optim["weight_decay"]:g}; '
              f'carry AdamW state={optim["carry_optimizer"]}; '
              f'teacher dropout masks={"matched" if optim.get("matched_masks") else "off (eval mode)"}; '
              f'anchor temperature={optim.get("anchor_temperature", 1):g}'
              + (f'; steps with loss below {optim["null_step_tolerance"]:g} per token skipped'
                 if 'null_step_tolerance' in optim else ''), flush=True)

        def monitor(m):
            if teacher is None:
                return dict(validation_nll=evaluate(m, *evaluation['validation'], c, device))
            nll, kl = evaluate(m, *evaluation['validation'], c, device, teacher)
            return dict(validation_nll=nll, validation_kl_to_previous=kl)

        clock = time.monotonic()
        carry = warm and optim['carry_optimizer']
        if carry and not (previous.parent / 'optimizer.pt').exists():
            raise ValueError(f'carry_optimizer: no saved AdamW state next to {previous}')
        state = torch.load(previous.parent / 'optimizer.pt', map_location=device, weights_only=False) if carry else None
        # Generation 0 always keeps its final AdamW state (so any later run can carry it); others only when carrying.
        save_optimizer = current / 'optimizer.pt' if generation == 0 or carry else None
        complete, history = fit(model, anchor, batch, sizes, strength, c, seed, current / 'training.pt', device,
                                stop, epochs, monitor, early_stop=early, anchor=extra if space == 'kl' else None,
                                ce_weight=ce_weight, optim=optim, optimizer_state=state, optimizer_out=save_optimizer,
                                weight_anchor=weight_anchor)
        if not complete:
            return False
        train_seconds = time.monotonic() - clock
        atomic_save(current / 'model.pt', model.state_dict())
        (current / 'fisher.pt').unlink(missing_ok=True)
        if early:
            diagnostics['best_epoch'] = next(r['epoch'] for r in history if r['selected'])
            epochs = len(history)        # epochs actually run, for the compute accounting below
            (current / 'training.pt.best').unlink(missing_ok=True)
        if generation and task['method'] in ('unregularized', 'kl'):
            # Training-set fit by origin (evaluation only).
            for name, keep in (('reference', fresh), ('recursive', ~fresh)):
                chosen = np.flatnonzero(keep)[:2048]
                if len(chosen):
                    diagnostics[f'train_nll_{name}_rows'] = evaluate(model, batch[chosen], sizes[chosen], c, device)
        exposure = dict(training_stories=len(batch), reference_stories=int(fresh.sum()),
                        recursive_stories=int((~fresh).sum()), training_tokens=int(sizes.sum(dtype=np.int64)),
                        reference_tokens=int(sizes[fresh].sum(dtype=np.int64)), strength=strength,
                        ce_weight=ce_weight, epochs=epochs, anchor_stories=0 if extra is None else len(extra[0]),
                        initialization='previous' if warm else 'random', optimizer=optim)
        if v is not None and generation and 'synthetic_temperature' in v:  # recorded only when set
            exposure['synthetic_temperature'] = v['synthetic_temperature']
        if v is not None and generation:                                   # diagnostic options, recorded only when set
            exposure.update({k: v[k] for k in DIAGNOSTIC_KEYS if k in v})
        # Compute accounting: every step runs the student, and the teacher if anchored, on all train + anchor
        # contexts, so tokens processed per fit = epochs x (train + anchor tokens).
        context_tokens = int(sizes.sum(dtype=np.int64)) + (0 if extra is None else int(extra[1].sum(dtype=np.int64)))
        synthetic_tokens = int(sizes[~fresh].sum(dtype=np.int64)) + (
            0 if extra is None else int(extra[1].sum(dtype=np.int64)))
        exposure.update(parameters=sum(p.numel() for p in model.parameters()),
                        student_tokens=epochs * context_tokens,
                        teacher_tokens=epochs * context_tokens if anchor is not None else 0,
                        sampled_stories=int((~fresh).sum()) + (0 if extra is None else len(extra[0])),
                        sampled_tokens=synthetic_tokens, sample_seconds=sample_seconds,
                        train_seconds=train_seconds)
        finish(model, dict(generation=generation, **exposure, diagnostics=diagnostics, history=history),
               current, evaluation, c, device)
        del model, teacher, anchor, extra, batch, sizes
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
        if stop() and generation < last:
            return False
    return True


def run(c, stage, data, root, task, max_seconds, allow_cpu=False):
    manifest = check_data(c, data, verify=True, required=rows_needed(c, stage))
    signature = digest(dict(config=c, stage=stage, data=manifest, task=task, code=source_hash()))
    folder = root / task['id']
    record = dict(signature=signature, stage=stage, task=task)
    if (folder / 'run.json').exists() and read(folder / 'run.json') != record:
        raise ValueError('Run inputs changed. Use a new output directory.')
    write(folder / 'run.json', record)
    if (folder / 'done.json').exists():
        print(f'Already complete: {task["id"]}', flush=True)
        return True
    if not torch.cuda.is_available() and not allow_cpu:
        raise RuntimeError('Training requires a GPU allocation. CPU is only for explicit smoke tests.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda' and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use a GPU supporting bfloat16, such as L40S.')
    torch.set_num_threads(4)
    started, interrupted = time.monotonic(), [False]

    def handle(signum, frame):
        interrupted[0] = True
    for name in ('SIGUSR1', 'SIGTERM'):
        signal.signal(getattr(signal, name), handle)

    def stop():
        return interrupted[0] or time.monotonic() - started >= max_seconds

    evaluation = {split: load_split(data, split, c['eval_stories']) for split in ('validation', 'test')}
    if stage == 'sweep':
        complete = run_sweep(c, data, folder, task, device, stop, evaluation)
    else:
        if task['method'] != 'initial' and not (root / f'initial_s{task["seed"]}/done.json').exists():
            raise ValueError('Generation 0 must finish first.')
        complete = run_recursion(c, data, root, folder, task, device, stop, evaluation)
    if complete:
        write(folder / 'done.json', dict(signature=signature, task=task))
        print(f'Complete: {task["id"]}', flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--index', required=True, type=int)
    parser.add_argument('--max-seconds', type=int, default=19500)
    parser.add_argument('--allow-cpu', action='store_true')
    args = parser.parse_args()
    root = args.out.expanduser().resolve()
    plan = read(root / 'tasks.json')
    c = config(root / 'config.json')
    if plan['stage'] == 'recursion':
        check_recursion(c)
    if plan['config_hash'] != digest(c) or plan['source_hash'] != source_hash() or plan['tasks'] != tasks(c, plan['stage']):
        raise ValueError('Task plan differs from the frozen configuration/source. Run from OUT/code.')
    data = Path(plan['data'])
    if plan['data_signature'] != digest(read(data / 'manifest.json')):
        raise ValueError('Task plan uses different prepared data.')
    task = plan['tasks'][args.index]
    folder = root / task['id']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = run(c, plan['stage'], data, root, task, args.max_seconds, args.allow_cpu)
    if not complete:
        print('Checkpoint saved; exit 75 requests a continuation allocation.', flush=True)
        raise SystemExit(75)


if __name__ == '__main__':
    main()
