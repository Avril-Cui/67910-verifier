import contextlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import BOS, EOS, PAD, model_config, read, write


# Small pre-norm GPT with tied embeddings, residual dropout and cached sampling.
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c['width']
        self.heads = c['heads']
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate='tanh'), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(c['dropout'])

    def forward(self, x, past=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(batch, length, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if past is not None:
            if length != 1:
                raise ValueError('Cached decoding expects one new token.')
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.drop(self.proj(attention.transpose(1, 2).contiguous().view(batch, length, width)))
        return x + self.drop(self.mlp(self.ln2(x))), (k, v)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.tokens = nn.Embedding(c['vocab_size'], c['width'])
        self.positions = nn.Embedding(c['length'], c['width'])
        self.drop = nn.Dropout(c['dropout'])
        self.blocks = nn.ModuleList([Block(c) for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(c['width'])
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids, past=None, use_cache=False, features_only=False):
        offset = 0 if past is None else past[0][0].size(2)
        x = self.drop(self.tokens(ids) + self.positions(torch.arange(offset, offset + ids.size(1), device=ids.device)))
        cache = []
        for index, block in enumerate(self.blocks):
            x, pair = block(x, None if past is None else past[index])
            cache.append(pair)
        x = self.norm(x)
        if features_only:
            if use_cache:
                raise ValueError('features_only does not return a decoding cache.')
            return x
        logits = F.linear(x, self.tokens.weight)
        logits[..., :2] = -1e9  # PAD and BOS are structural, never output targets.
        return (logits, cache) if use_cache else logits


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(c, device, path=None):
    model = GPT(model_config(c)).to(device)
    if path is not None:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def atomic_save(path, value):
    temporary = Path(str(path) + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


# CE treats all valid targets equally; optional frozen context weights affect only the KL anchor.
def token_losses(logits, targets, mask, teacher=None, temperature=1.0, kl_weights=None):
    """Summed cross-entropy and forward KL(previous || current) over the masked tokens, full vocabulary.

    `temperature` T applies to the KL term only: both sets of logits are divided by T before the softmax (T > 1
    softens the two distributions, T < 1 sharpens them) and the KL is multiplied by T^2, the usual distillation
    scaling, which keeps its curvature at an exact copy on the scale of T = 1. The KL is still zero with zero
    gradient at an exact copy, for every T. Optional detached `kl_weights` multiply token KLs only;
    the caller still normalizes by the original, unweighted token count."""
    logits, targets = logits[mask].float(), targets[mask]
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp, targets, reduction='sum')
    kl = ce.new_zeros(())
    if teacher is not None and temperature == 1:
        logq = F.log_softmax(teacher.detach()[mask].float(), -1)
        terms = logq.exp() * (logq - logp)
        kl = terms.sum() if kl_weights is None else (terms.sum(-1) * kl_weights[mask].detach().float()).sum()
    elif teacher is not None:
        logq = F.log_softmax(teacher.detach()[mask].float() / temperature, -1)
        terms = logq.exp() * (logq - F.log_softmax(logits / temperature, -1))
        kl = temperature ** 2 * (terms.sum() if kl_weights is None else
                                (terms.sum(-1) * kl_weights[mask].detach().float()).sum())
    return ce, kl


def tensors(rows, lengths, device):
    width = int(np.max(lengths))
    ids = torch.as_tensor(np.array(rows[:, :width + 1]), dtype=torch.long, device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(np.array(lengths), dtype=torch.long, device=device)[:, None]
    return ids, mask


@torch.no_grad()
def evaluate(model, rows, lengths, c, device, teacher=None):
    """Per-token NLL; with a teacher also per-token KL(teacher || model) on the same contexts."""
    was_training = model.training
    model.eval()
    nll, kl = 0.0, 0.0
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        with autocast(device):
            q = teacher(ids[:, :-1]) if teacher is not None else None
            ce, divergence = token_losses(model(ids[:, :-1]), ids[:, 1:], mask, q)
        nll += ce.item()
        kl += divergence.item()
    model.train(was_training)
    tokens = int(np.sum(lengths, dtype=np.int64))
    return (nll / tokens, kl / tokens) if teacher is not None else nll / tokens


def diagonal_fisher(model, rows, lengths, c, device, seed):
    """Per-token diagonal Fisher of `model` (eval mode) on these contexts, one tensor per parameter.

    At every position a label is drawn from the model given the context (teacher forcing on the stored tokens), so
    every position's score has mean zero and the positions are independent: the square of a microbatch's summed
    gradient is then an unbiased estimate of the sum of its per-token Fishers. Divided by the number of tokens, it
    is the curvature of the per-token KL(previous || current) at the previous model: KL ~ 1/2 d' F d."""
    model.eval()
    params = list(model.parameters())
    total = [torch.zeros_like(p, dtype=torch.float32) for p in params]
    generator = torch.Generator(device=device).manual_seed(seed)
    tokens = 0
    for start in range(0, len(rows), c['microbatch']):
        ids, mask = tensors(rows[start:start + c['microbatch']], lengths[start:start + c['microbatch']], device)
        model.zero_grad(set_to_none=True)
        with autocast(device):
            logits = model(ids[:, :-1])
        logp = F.log_softmax(logits[mask].float(), -1)
        labels = torch.multinomial(logp.detach().exp(), 1, generator=generator)
        logp.gather(1, labels).sum().backward()
        for t, p in zip(total, params):
            if p.grad is not None:
                t += p.grad.float() ** 2
        tokens += int(mask.sum())
    model.zero_grad(set_to_none=True)
    return [t / tokens for t in total]


def learning_rate(optim, step, total_steps):
    """Linear warmup to the peak, then constant, or cosine decay toward 0 (reached just after the last step)."""
    warmup = optim['warmup_steps']
    factor = min(1.0, (step + 1) / warmup)
    if optim['lr_decay'] == 'cosine' and step >= warmup:
        factor = 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
    return optim['learning_rate'] * factor


def fit(model, teacher, rows, lengths, strength, c, seed, checkpoint, device, stop,
        epochs, monitor, early_stop=False, anchor=None, ce_weight=1.0, optim=None, optimizer_state=None,
        optimizer_out=None, weight_anchor=None, kl_weights=None, relative_dropout=False):
    """Train for `epochs` passes (or stop early on the monitor's validation NLL).

    Linear warmup, then a constant learning rate (the default, and the only choice with early stopping,
    so a fit stopped at epoch E equals a fit trained for exactly E epochs) or cosine decay to 0.
    `optim` (learning_rate, weight_decay, warmup_steps, lr_decay) overrides the shared
    settings in `c`; the warm-start variants use it from generation 1 on.
    `monitor(model)` returns a dict with 'validation_nll'; it is only used for selection when
    early_stop is True (the sweep). Returns (complete, history).

    Loss per step: ce_weight * CE(train rows) / T_train + strength * KL(teacher || model) / T_kl,
    where the KL is averaged over the train rows plus, optionally, extra `anchor` rows (contexts
    sampled from the teacher, used only in the KL term). Without anchor rows T_kl = T_train,
    which is the original objective (CE + lambda KL) / T.

    `kl_weights` optionally supplies frozen (train, extra) arrays aligned to target positions, including
    padding. They multiply token KLs before summation; T_kl remains the unweighted token count.
    These are nonnegative penalty multipliers, not probabilities; values above one strengthen the anchor.

    With optim['matched_masks'] the teacher runs with the student's dropout masks (see common.OPTIMIZER_KEYS).
    With optim['anchor_temperature'] T the KL term compares the two models at temperature T (see token_losses);
    the reported train_kl is then that tempered KL, while the monitor's validation KL stays at temperature 1.

    `relative_dropout`: the CE term on the train rows is computed with dropout off (an extra eval-mode forward), so
    dropout regularizes only through the (matched-mask) KL to the teacher, i.e. relative to theta_{n-1} instead of
    pulling every generation toward the same dropout-regularized fixed point.

    `weight_anchor` (center, precision), lists of tensors like the parameters: a weight-space anchor
    strength * 1/2 sum_j precision_j (theta_j - center_j)^2 is added to every step's loss (in place of the KL, which
    needs teacher None); its value is reported as train_penalty.

    Warm start: `optimizer_state` (used only when no checkpoint exists, i.e. at the start of the fit) loads
    the AdamW state the previous fit ended with, keeping this fit's weight decay. `optimizer_out` saves the
    final AdamW state.

    With optim['null_step_tolerance'] t, a step whose loss per token is below t is not applied and leaves the AdamW
    state untouched (see common.OPTIMIZER_KEYS); each epoch's record then counts these steps as `null_steps`.
    """
    # Frozen (train, extra) arrays align with TARGET positions; denominator is never sum(weights).
    train_weights, extra_weights = (None, None) if kl_weights is None else kl_weights
    if kl_weights is not None:
        if teacher is None or weight_anchor is not None:
            raise ValueError('Token KL weights need a predictive teacher anchor.')
        for weights, source in ((train_weights, rows), (extra_weights, anchor[0] if anchor is not None else rows[:0])):
            if weights is None or weights.shape != (len(source), c['length']):
                raise ValueError('KL weights must have shape (stories, context length), including padding.')
            if not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError('KL weights must be finite and nonnegative.')
    model.train()
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    optim = dict(learning_rate=c['learning_rate'], weight_decay=c['weight_decay'], warmup_steps=c['warmup_steps'],
                 lr_decay='constant') | (optim or {})
    if early_stop and optim['lr_decay'] != 'constant':
        raise ValueError('Early stopping needs a constant learning rate (a stopped fit must equal a shorter one).')
    optimizer = torch.optim.AdamW(model.parameters(), lr=optim['learning_rate'], weight_decay=optim['weight_decay'])
    batch = c['microbatch'] * c['accumulation']
    steps_per_epoch = math.ceil(len(rows) / batch)
    total_steps = epochs * steps_per_epoch
    anchor_rows, anchor_lengths = anchor if anchor is not None else (rows[:0], lengths[:0])
    anchor_batch = math.ceil(len(anchor_rows) / steps_per_epoch)
    best_path = Path(str(checkpoint) + '.best')
    first, history, best = 0, [], dict(validation_nll=math.inf, epoch=0)
    null_tolerance, null_steps = optim.get('null_step_tolerance'), 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        first, history, best = saved['step'], saved['history'], saved['best']
        null_steps = saved.get('null_steps', 0)   # of the epoch in progress
        torch.set_rng_state(saved['rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
        if saved.get('finished'):
            first = total_steps
    elif optimizer_state is not None:  # warm start: continue from the previous fit's AdamW moments
        optimizer.load_state_dict(optimizer_state)
        for group in optimizer.param_groups:
            group['weight_decay'] = optim['weight_decay']
    order, anchor_order, epoch, finished = None, None, None, False
    matched = bool(optim.get('matched_masks')) and teacher is not None and strength > 0
    temperature = optim.get('anchor_temperature', 1.0)
    # A warm fit starts at the teacher: with matched masks its first KL must be ~0, else the masks are not shared
    # (e.g. a kernel that draws random numbers differently with and without gradients). Checked once, fail fast.
    check_masks = matched and first == 0 and all(torch.equal(a, b) for a, b in zip(model.state_dict().values(),
                                                                                teacher.state_dict().values()))
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] \
        if device.type == 'cuda' else []
    for step in range(first, total_steps):
        current = step // steps_per_epoch
        if current != epoch:
            order = np.random.default_rng(seed + current).permutation(len(rows))
            anchor_order = np.random.default_rng(seed + 7919 + current).permutation(len(anchor_rows))
            epoch = current
        offset = step % steps_per_epoch * batch
        selected = order[offset:offset + batch]
        anchor_offset = step % steps_per_epoch * anchor_batch
        anchor_selected = anchor_order[anchor_offset:anchor_offset + anchor_batch]
        denominator = int(np.sum(lengths[selected], dtype=np.int64))
        kl_denominator = denominator + int(np.sum(anchor_lengths[anchor_selected], dtype=np.int64))
        for group in optimizer.param_groups:
            group['lr'] = learning_rate(optim, step, total_steps)
        optimizer.zero_grad(set_to_none=True)
        ce_sum, kl_sum, step_loss = 0.0, 0.0, 0.0
        chunks = [(rows, lengths, selected[i:i + c['microbatch']], ce_weight, train_weights)
                  for i in range(0, len(selected), c['microbatch'])]
        chunks += [(anchor_rows, anchor_lengths, anchor_selected[i:i + c['microbatch']], 0.0, extra_weights)
                   for i in range(0, len(anchor_selected), c['microbatch'])]
        for source, source_lengths, indices, weight, source_weights in chunks:
            ids, mask = tensors(source[indices], source_lengths[indices], device)
            if matched:
                # Teacher in training mode on a forked random stream: the student's forward below then draws the same
                # dropout masks (identical architecture, identical order of draws).
                with torch.random.fork_rng(devices=rng_devices), autocast(device), torch.no_grad():
                    teacher.train()
                    q = teacher(ids[:, :-1])
                    teacher.eval()
            else:
                with autocast(device):
                    with torch.no_grad():
                        q = teacher(ids[:, :-1]) if teacher is not None else None
            with autocast(device):
                logits = model(ids[:, :-1])
                token_weights = None if source_weights is None else torch.as_tensor(
                    np.array(source_weights[indices, :mask.size(1)]), device=device)
                ce, kl = token_losses(logits, ids[:, 1:], mask, q, temperature) if token_weights is None else \
                    token_losses(logits, ids[:, 1:], mask, q, temperature, token_weights)
                if relative_dropout and weight:
                    model.eval()
                    ce, _ = token_losses(model(ids[:, :-1]), ids[:, 1:], mask)
                    model.train()
                loss = weight * ce / denominator + strength * kl / kl_denominator
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            step_loss += loss.item()
            ce_sum += ce.item() if weight else 0.0
            kl_sum += kl.item()
            if check_masks:
                # A small weight must not hide an incorrectly shared dropout mask.
                raw_kl = kl.detach() if token_weights is None else token_losses(
                    logits.detach(), ids[:, 1:], mask, q, temperature)[1]
                per_token = raw_kl.item() / max(int(mask.sum()), 1)
                print(f'  matched masks: KL per token at the warm start = {per_token:.2e}', flush=True)
                if per_token > 1e-4:
                    raise RuntimeError(f'Matched dropout masks are not shared (KL per token {per_token:.2e} at the '
                                       f'warm start; expected ~0). Stopping before training on a wrong objective.')
                check_masks = False
        penalty_value = None
        if weight_anchor is not None and strength > 0:
            center, precision = weight_anchor
            penalty = 0.5 * sum((w * (p.float() - c0) ** 2).sum()
                                for p, c0, w in zip(model.parameters(), center, precision))
            (strength * penalty).backward()
            penalty_value = penalty.item()
            step_loss += strength * penalty_value
        if null_tolerance is not None and step_loss < null_tolerance:
            # The loss is at rounding level, so its gradient is rounding noise. AdamW would rescale that noise to a
            # full-size step (and apply any carried momentum), moving a model that is already at the minimum.
            null_steps += 1
        else:
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        epoch_end = (step + 1) % steps_per_epoch == 0
        if epoch_end:
            record = dict(epoch=current + 1, step=step + 1, train_ce=ce_sum / denominator,
                          train_kl=kl_sum / kl_denominator, **monitor(model))
            if null_tolerance is not None:
                record['null_steps'], null_steps = null_steps, 0
            if penalty_value is not None:
                record['train_penalty'] = penalty_value
            history.append(record)
            print(f'  epoch {current + 1}/{epochs}: ' + ', '.join(
                f'{k}={v:.5f}' for k, v in record.items() if isinstance(v, float)), flush=True)
            if early_stop:
                if record['validation_nll'] < best['validation_nll']:
                    best = dict(validation_nll=record['validation_nll'], epoch=current + 1)
                    atomic_save(best_path, model.state_dict())
                finished = current + 1 - best['epoch'] >= c['patience']
        interrupted = stop()
        if (step + 1) % c['checkpoint_steps'] == 0 or epoch_end or interrupted or step + 1 == total_steps:
            atomic_save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                step=step + 1, history=history, best=best, finished=finished, rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [], null_steps=null_steps))
        if finished:
            break
        if interrupted:
            return False, history
    if null_tolerance is not None:
        print(f'  null steps (loss below {null_tolerance:g} per token, not applied): '
              f'{sum(r["null_steps"] for r in history):,} of {len(history) * steps_per_epoch:,}', flush=True)
    if early_stop:
        model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
        history = [dict(r, selected=r['epoch'] == best['epoch']) for r in history]
    if optimizer_out is not None:
        atomic_save(optimizer_out, optimizer.state_dict())
    return True, history


@torch.no_grad()
def sample(model, count, c, seed, folder, device, stop, prefix='synthetic'):
    """Temperature-1 ancestral sampling with no truncation; every story is kept."""
    folder.mkdir(exist_ok=True)
    progress = folder / f'{prefix}_sampling.json'
    done = read(progress)['done'] if progress.exists() else 0
    shape = (count, c['length'] + 1)
    paths = (folder / f'{prefix}.npy', folder / f'{prefix}_lengths.npy')
    if done and not all(path.exists() for path in paths):
        raise ValueError('Missing partial synthetic corpus.')
    rows = np.lib.format.open_memmap(paths[0], mode='r+' if paths[0].exists() else 'w+', dtype=np.uint16, shape=shape)
    lengths = np.lib.format.open_memmap(paths[1], mode='r+' if paths[1].exists() else 'w+', dtype=np.uint16, shape=(count,))
    model.eval()
    while done < count:
        seed_all(seed + done)
        size = min(c['generation_batch'], count - done)
        ids = torch.full((size, c['length'] + 1), PAD, dtype=torch.long, device=device)
        ids[:, 0] = BOS
        active = torch.ones(size, dtype=torch.bool, device=device)
        sizes = torch.zeros(size, dtype=torch.long, device=device)
        past, current = None, ids[:, :1]
        for position in range(c['length']):
            with autocast(device):
                logits, past = model(current, past=past, use_cache=True)
            next_token = torch.multinomial(logits[:, -1].float().softmax(-1), 1).squeeze(1)
            if position == c['length'] - 1:
                next_token = torch.full_like(next_token, EOS)
            next_token = torch.where(active, next_token, PAD)
            ids[:, position + 1] = next_token
            sizes += active
            active &= next_token != EOS
            if not active.any():
                break
            current = next_token[:, None]
        rows[done:done + size] = ids.cpu().numpy()
        lengths[done:done + size] = sizes.cpu().numpy()
        rows.flush()
        lengths.flush()
        done += size
        write(progress, dict(done=done, total=count))
        if done % (20 * c['generation_batch']) == 0 or done == count:
            print(f'  sampled {done:,}/{count:,} {prefix} stories', flush=True)
        if stop():
            return None
    return rows, lengths


def story_statistics(rows, lengths, c, limit=1000):
    """Length, truncation and distinct-4-gram ratio: a cheap degeneration check."""
    rows, lengths = np.asarray(rows[:limit]), np.asarray(lengths[:limit]).astype(np.int64)
    grams, total = set(), 0
    for row, size in zip(rows, lengths):
        tokens = row[1:size].tolist()  # drop BOS and EOS
        for i in range(len(tokens) - 3):
            grams.add(tuple(tokens[i:i + 4]))
            total += 1
    return dict(mean_tokens=float(lengths.mean()), truncated_fraction=float((lengths >= c['length']).mean()),
                distinct_4gram_ratio=len(grams) / max(1, total))
