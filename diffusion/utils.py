"""Atomic artifacts, signatures, reproducibility, and hardware setup."""
import ast
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch

UPSTREAM = {
    'repository': 'https://github.com/huggingface/diffusers',
    'revision': '3257c4bc4582ffe0849f4680b5884bfbefe538e7',
    'example': 'examples/unconditional_image_generation/train_unconditional.py',
    'license': 'Apache-2.0',
}


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    torch.save(value, temp)
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def source_hash(names=('config.py', 'data.py', 'model.py', 'train.py')):
    root = Path(__file__).parent
    h = hashlib.sha256()
    scopes = {
        'classifier': {'evaluate.py': ('Classifier', 'classify', 'train_classifier'),
                       'data.py': ('images',)},
        'evaluation': {'evaluate.py': ('evaluation_signature', 'evaluate_model',
                                      'denoising_loss', 'kernel_distance', 'precision_recall', 'classify')},
    }
    if isinstance(names, str):
        # Plot styling must not invalidate trained classifiers or scalar metrics.
        for filename, definitions in scopes[names].items():
            nodes = {n.name: n for n in ast.parse((root/filename).read_text()).body
                     if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
            for name in definitions:
                h.update(f'{filename}:{name}'.encode())
                h.update(ast.dump(nodes[name], include_attributes=False).encode())
        return h.hexdigest()
    for name in names:
        h.update(name.encode())
        h.update((root / name).read_bytes())
    return h.hexdigest()


def source_compatible(saved, expected, c):
    """Accept only an exact hash or an explicitly replay-verified layout migration."""
    if saved == expected:
        return True
    path = Path(c.run_dir)/'layout_migration.json'
    if not path.exists():
        return False
    record = read_json(path)
    return (record.get('verified') is True and record.get('config_hash') == c.digest
            and any(p['old'] == saved and p['new'] == expected for p in record.get('source_pairs', [])))


def signatures_compatible(saved, expected, c):
    if set(saved) != set(expected):
        return False
    for key, value in expected.items():
        if saved[key] == value:
            continue
        if key not in ('source_hash', 'evaluation_source_hash', 'validation_source_hash'):
            return False
        if not source_compatible(saved[key], value, c):
            return False
    return True


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def setup_device():
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required for the full experiment.')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    return torch.device('cuda')


def autocast(c, device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=c.precision == 'bf16' and device.type == 'cuda')


def environment():
    packages = {}
    for name in ('torch', 'torchvision', 'diffusers', 'accelerate', 'huggingface-hub', 'safetensors', 'numpy', 'Pillow', 'matplotlib'):
        packages[name] = importlib.metadata.version(name)
    return dict(packages=packages, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                upstream=UPSTREAM)


def log(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}', flush=True)
