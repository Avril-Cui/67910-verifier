import contextlib
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_model(path, device):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path, local_files_only=True)
    cfg.dropout = cfg.attention_dropout = cfg.activation_dropout = cfg.layerdrop = 0.0
    model = AutoModelForCausalLM.from_pretrained(path, config=cfg, local_files_only=True,
                                               attn_implementation='eager')
    model.config.use_cache = False
    return model.to(device)


def autocast(device):
    return torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else contextlib.nullcontext()


# Forward KL uses the complete vocabulary on exactly the CE prediction positions.
def token_losses(student_logits, targets, teacher_logits=None):
    logp = F.log_softmax(student_logits.float(), dim=-1)
    ce = F.nll_loss(logp.reshape(-1, logp.size(-1)), targets.reshape(-1))
    kl = ce.new_zeros(())
    if teacher_logits is not None:
        logq = F.log_softmax(teacher_logits.detach().float(), dim=-1)
        kl = (logq.exp() * (logq - logp)).sum(-1).mean()
    return ce, kl


@torch.no_grad()
def evaluate(model, data, batch_size, device):
    model.eval()
    total, tokens = 0.0, 0
    for start in range(0, len(data), batch_size):
        ids = torch.as_tensor(np.array(data[start:start + batch_size]), dtype=torch.long, device=device)
        with autocast(device):
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits
        loss, _ = token_losses(logits, ids[:, 1:])
        size = ids[:, 1:].numel()
        total += loss.item() * size
        tokens += size
    return total / tokens


def save_training(path, model, optimizer, step):
    temporary = Path(str(path) + '.tmp')
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []), temporary)
    temporary.replace(path)


def fit(model, teacher, data, strength, c, seed, epochs, checkpoint, device, should_stop):
    model.train()
    if teacher is not None:
        teacher.eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=0.0)
    step = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']
        torch.set_rng_state(state['cpu_rng'].cpu())
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all([x.cpu() for x in state['cuda_rng']])
    batch = c['microbatch'] * c['accumulation']
    order = np.concatenate([np.random.default_rng(seed + e).permutation(len(data)) for e in range(epochs)])
    steps = math.ceil(len(order) / batch)
    for index in range(step, steps):
        selected = order[index * batch:(index + 1) * batch]
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for offset in range(0, len(selected), c['microbatch']):
            idx = selected[offset:offset + c['microbatch']]
            ids = torch.as_tensor(np.array(data[idx]), dtype=torch.long, device=device)
            with autocast(device):
                q = None
                if teacher is not None:
                    with torch.no_grad():
                        q = teacher(input_ids=ids[:, :-1], use_cache=False).logits
                logits = model(input_ids=ids[:, :-1], use_cache=False).logits
                ce, kl = token_losses(logits, ids[:, 1:], q)
                loss = (ce + strength * kl) * len(idx) / len(selected)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            loss_sum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        stop = should_stop()
        if (index + 1) % c['checkpoint_steps'] == 0 or stop or index + 1 == steps:
            save_training(checkpoint, model, optimizer, index + 1)
            print(f'  step {index + 1}/{steps}, loss={loss_sum:.5f}', flush=True)
        if stop:
            return False
    return True


# Fixed-length sampling starts at BOS, with no top-k/top-p filtering or early EOS stop.
@torch.no_grad()
def sample(model, count, c, seed, bos, folder, device, should_stop):
    from .common import read, write
    from transformers import GenerationConfig
    folder.mkdir(parents=True, exist_ok=True)
    path, progress = folder / 'synthetic.npy', folder / 'sampling.json'
    done = read(progress)['done'] if progress.exists() else 0
    if done and not path.exists():
        raise RuntimeError('Missing partial synthetic corpus')
    data = np.lib.format.open_memmap(path, mode='r+' if path.exists() else 'w+',
                                    dtype=np.int32, shape=(count, c['length'] + 1))
    model.eval()
    model.generation_config.eos_token_id = None
    rule = GenerationConfig(do_sample=True, temperature=1.0, top_k=0, top_p=1.0,
                            max_new_tokens=c['length'],
                            eos_token_id=None, pad_token_id=model.config.pad_token_id, bos_token_id=bos,
                            use_cache=True)
    while done < count:
        size = min(c['generation_batch'], count - done)
        torch.manual_seed(seed + done)
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(seed + done)
        inputs = torch.full((size, 1), bos, dtype=torch.long, device=device)
        with autocast(device):
            generated = model.generate(inputs, attention_mask=torch.ones_like(inputs), generation_config=rule)
        assert generated.shape == (size, c['length'] + 1)
        data[done:done + size] = generated.cpu().numpy()
        data.flush()
        done += size
        write(progress, {'done': done, 'total': count})
        if done % (20 * c['generation_batch']) == 0 or done == count:
            print(f'  sampled {done}/{count} sequences', flush=True)
        if should_stop():
            return None
    return np.array(data)
