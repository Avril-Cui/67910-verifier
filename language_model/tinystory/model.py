import contextlib
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import BOS, EOS, PAD, model_config, read, write


# Small pre-norm GPT with tied embeddings and cached autoregressive sampling.
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c['width']
        self.heads = c['heads']
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(approximate='tanh'), nn.Linear(4 * d, d))

    def forward(self, x, past=None):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(batch, length, 3, self.heads, width // self.heads).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if past is not None:
            if length != 1:
                raise ValueError('Cached decoding expects one new token.')
            k, v = torch.cat([past[0], k], 2), torch.cat([past[1], v], 2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
        x = x + self.proj(attention.transpose(1, 2).contiguous().view(batch, length, width))
        return x + self.mlp(self.ln2(x)), (k, v)


class GPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.tokens = nn.Embedding(c['vocab_size'], c['width'])
        self.positions = nn.Embedding(c['length'], c['width'])
        self.blocks = nn.ModuleList([Block(c) for _ in range(c['layers'])])
        self.norm = nn.LayerNorm(c['width'])
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=.02)
            if isinstance(module, nn.Linear):
                nn.init.zeros_(module.bias)

    def forward(self, ids, past=None, use_cache=False):
        offset = 0 if past is None else past[0][0].size(2)
        x = self.tokens(ids) + self.positions(torch.arange(offset, offset + ids.size(1), device=ids.device))
        cache = []
        for index, block in enumerate(self.blocks):
            x, pair = block(x, None if past is None else past[index])
            cache.append(pair)
        logits = F.linear(self.norm(x), self.tokens.weight)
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


# The trainer sees token rows and lengths only; all valid targets use the same loss.
def token_losses(logits, targets, mask, teacher=None):
    logits, targets = logits[mask].float(), targets[mask]
    logp = F.log_softmax(logits, -1)
    ce = F.nll_loss(logp, targets, reduction='sum')
    kl = ce.new_zeros(())
    if teacher is not None:
        logq = F.log_softmax(teacher.detach()[mask].float(), -1)
        kl = (logq.exp() * (logq - logp)).sum()
    return ce, kl


def tensors(rows, lengths, device):
    width = int(np.max(lengths))
    ids = torch.as_tensor(np.array(rows[:, :width + 1]), dtype=torch.long, device=device)
    mask = torch.arange(width, device=device)[None, :] < torch.tensor(np.array(lengths), dtype=torch.long, device=device)[:, None]
    return ids, mask


@torch.no_grad()
def evaluate(model, rows, lengths, c, device):
    model.eval()
    total = 0.0
    for start in range(0, len(rows), c['eval_batch']):
        ids, mask = tensors(rows[start:start + c['eval_batch']], lengths[start:start + c['eval_batch']], device)
        with autocast(device):
            ce, _ = token_losses(model(ids[:, :-1]), ids[:, 1:], mask)
        total += ce.item()
    return total / int(np.sum(lengths, dtype=np.int64))


def fit(model, teacher, rows, lengths, strength, c, seed, checkpoint, device, stop):
    model.train()
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'])
    batch = c['microbatch'] * c['accumulation']
    steps_per_epoch = math.ceil(len(rows) / batch)
    total_steps = c['epochs'] * steps_per_epoch
    first = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        first = saved['step']
        torch.set_rng_state(saved['rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in saved['cuda_rng']])
    order, epoch = None, None
    for step in range(first, total_steps):
        current = step // steps_per_epoch
        if current != epoch:
            order = np.random.default_rng(seed + current).permutation(len(rows))
            epoch = current
        offset = step % steps_per_epoch * batch
        selected = order[offset:offset + batch]
        denominator = int(np.sum(lengths[selected], dtype=np.int64))
        warmup = max(1, round(c['warmup_fraction'] * total_steps))
        factor = (step + 1) / warmup if step < warmup else .5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))
        for group in optimizer.param_groups:
            group['lr'] = c['learning_rate'] * factor
        optimizer.zero_grad(set_to_none=True)
        ce_sum, kl_sum = 0.0, 0.0
        for start in range(0, len(selected), c['microbatch']):
            indices = selected[start:start + c['microbatch']]
            ids, mask = tensors(rows[indices], lengths[indices], device)
            with autocast(device):
                with torch.no_grad():
                    q = teacher(ids[:, :-1]) if teacher is not None else None
                ce, kl = token_losses(model(ids[:, :-1]), ids[:, 1:], mask, q)
                loss = (ce + strength * kl) / denominator
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss.')
            loss.backward()
            ce_sum += ce.item()
            kl_sum += kl.item()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        interrupted = stop()
        if (step + 1) % c['checkpoint_steps'] == 0 or interrupted or step + 1 == total_steps:
            atomic_save(checkpoint, dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                step=step + 1, rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else []))
            print(f'  step {step + 1}/{total_steps}: CE={ce_sum / denominator:.5f}, '
                  f'KL={kl_sum / denominator:.5f}, lambda={strength:g}', flush=True)
        if interrupted:
            return False
    return True


@torch.no_grad()
def sample(model, count, c, seed, folder, device, stop):
    folder.mkdir(exist_ok=True)
    progress = folder / 'sampling.json'
    done = read(progress)['done'] if progress.exists() else 0
    shape = (count, c['length'] + 1)
    paths = (folder / 'synthetic.npy', folder / 'synthetic_lengths.npy')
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
            print(f'  sampled {done:,}/{count:,} stories', flush=True)
        if stop():
            return None
    return rows, lengths
