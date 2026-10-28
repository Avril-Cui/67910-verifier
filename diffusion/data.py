"""Prepare real MNIST data and generate resumable synthetic datasets."""
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.datasets import MNIST
from .model import make_scheduler, load_ema
from .utils import (atomic_json, atomic_torch, read_json, sha256, source_hash,
                    environment, autocast, log, signatures_compatible)


def prepare(c):
    root = Path(c.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / 'config.json'
    if config_path.exists() and read_json(config_path) != c.dictionary():
        raise ValueError('Configuration changed; use a new run directory.')
    train = MNIST(c.data_dir, train=True, download=True)
    MNIST(c.data_dir, train=False, download=True)
    ids = np.random.default_rng(c.seed).permutation(len(train)).tolist()
    manifest = dict(seed=c.seed, generations=[ids[i*10000:(i+1)*10000] for i in range(4)],
                    classifier=ids[40000:50000], validation=ids[50000:60000])
    raw = Path(c.data_dir)/'MNIST'/'raw'
    manifest['raw_hashes'] = {p.name: sha256(p) for p in sorted(raw.glob('*-ubyte'))}
    if (root/'partitions.json').exists() and read_json(root/'partitions.json') != manifest:
        raise ValueError('Dataset partition or underlying data changed.')
    atomic_json(config_path, c.dictionary())
    atomic_json(root/'partitions.json', manifest)
    atomic_json(root/'environment.json', environment())
    return manifest


def partition(c):
    manifest = read_json(Path(c.run_dir)/'partitions.json')
    all_ids = sum(manifest['generations'], []) + manifest['classifier'] + manifest['validation']
    if len(all_ids) != 60000 or len(set(all_ids)) != 60000:
        raise ValueError('MNIST partitions must be disjoint and complete.')
    return manifest


def continuation_spec(c, through_generation):
    """Allocate fresh images relative to each mixed lineage, never held-out data.

    The original 40k generator partition stays immutable. Its unused mixed-method
    tails can support further 2k arrivals, even though fresh-only saw those tails.
    """
    p = partition(c)
    if not isinstance(through_generation, int) or through_generation <= c.generations:
        raise ValueError('Continuation must extend beyond the original generations')
    available = [i for block in p['generations'][1:] for i in block[c.fresh_size:]]
    required = (through_generation-c.generations)*c.fresh_size
    if required > len(available):
        raise ValueError(f'Not enough unseen mixed-lineage data: need {required}, have {len(available)}')
    return dict(version=1, config_hash=c.digest,
        partition_hash=sha256(Path(c.run_dir)/'partitions.json'),
        base_generations=c.generations, through_generation=through_generation,
        methods=['mixed_unregularized', 'method2'], fresh_only_last_generation=c.generations,
        freshness='unseen within each mixed lineage; may have been used by fresh_only',
        rounds=[dict(generation=g, real_indices=available[j*c.fresh_size:(j+1)*c.fresh_size])
                for j, g in enumerate(range(c.generations+1, through_generation+1))])


def prepare_continuation(c, through_generation):
    """Bind an immutable continuation plan to the completed base experiment."""
    root = Path(c.run_dir)
    expected = continuation_spec(c, through_generation)
    completion = root/'recursive_complete.json'
    if (not completion.exists() or read_json(completion).get('config_hash') != c.digest
            or read_json(completion).get('generations') != c.generations):
        raise ValueError('Finish the original recursive experiment before extending it')
    p = partition(c)
    parents = {}
    for g in range(c.generations+1):
        methods = ['initial'] if g == 0 else ['fresh_only', 'mixed_unregularized', 'method2']
        for method in methods:
            folder = root/'generation_0' if g == 0 else root/f'generation_{g}'/method
            if not (folder/'complete.json').exists():
                raise ValueError(f'Incomplete base fit: {folder}')
            done, dataset = read_json(folder/'complete.json'), read_json(folder/'dataset.json')
            digest = sha256(folder/'checkpoint.pt')
            expected_ids = p['generations'][g]
            if method in ('mixed_unregularized', 'method2'):
                expected_ids = expected_ids[:c.fresh_size]
            if (done['checkpoint_hash'] != digest or done['config_hash'] != c.digest
                    or dataset['real_indices'] != expected_ids):
                raise ValueError(f'Base checkpoint or data changed: {folder}')
            parents[str(folder.relative_to(root)/'checkpoint.pt')] = digest
    expected['base_checkpoints'] = parents
    path = root/'continuation.json'
    if path.exists():
        if read_json(path) != expected:
            raise ValueError('Continuation plan or base checkpoints changed; refusing to overwrite')
    else:
        atomic_json(path, expected)
    return expected


def generation_schedule(c):
    """Shared schedule for fitting, evaluation, plots, and audits."""
    p = partition(c)
    schedule = [dict(generation=g, real_indices=block,
                     methods=['initial'] if g == 0 else ['fresh_only', 'mixed_unregularized', 'method2'])
                for g, block in enumerate(p['generations'])]
    path = Path(c.run_dir)/'continuation.json'
    if path.exists():
        saved = read_json(path)
        expected = continuation_spec(c, saved['through_generation'])
        if {k: v for k, v in saved.items() if k != 'base_checkpoints'} != expected:
            raise ValueError('Continuation allocation changed')
        schedule.extend(dict(**row, methods=saved['methods']) for row in saved['rounds'])
    return schedule


def images(c, indices=None, test=False):
    ds = MNIST(c.data_dir, train=not test, download=False)
    ids = torch.arange(len(ds)) if indices is None else torch.tensor(indices)
    # Padding black before normalization maps the border to -1.
    x = F.pad(ds.data[ids, None].float()/255, (2, 2, 2, 2))*2-1
    return x, ds.targets[ids]


class BatchOrder:
    """Resumable shuffled epochs, including the remainder of each epoch."""
    def __init__(self, size, seed):
        self.size = size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.randperm(size, generator=self.generator)
        self.position = 0
        self.epoch = 0

    def next(self, count):
        parts = []
        while count:
            available = min(count, self.size-self.position)
            parts.append(self.order[self.position:self.position+available])
            self.position += available
            count -= available
            if self.position == self.size:
                self.order = torch.randperm(self.size, generator=self.generator)
                self.position = 0
                self.epoch += 1
        return torch.cat(parts)

    def state_dict(self):
        return dict(size=self.size, generator=self.generator.get_state(),
                    order=self.order, position=self.position, epoch=self.epoch)

    def load_state_dict(self, s):
        if s['size'] != self.size:
            raise ValueError('Changed training dataset size')
        self.generator.set_state(s['generator'])
        self.order, self.position, self.epoch = s['order'], s['position'], s['epoch']


@torch.no_grad()
def sample_batch(c, model, count, seed, device):
    rng = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(count, 1, 32, 32, generator=rng, device=device)
    scheduler = make_scheduler(c)
    scheduler.set_timesteps(c.timesteps, device=device)
    # Scheduler scalars remain on CPU to avoid host-device synchronization in its
    # scalar indexing. Model timesteps stay on device.
    for t in range(c.timesteps-1, -1, -1):
        times = torch.full((count,), t, device=device, dtype=torch.long)
        with autocast(c, device):
            prediction = model(x, times).sample
        x = scheduler.step(prediction.float(), t, x, generator=rng).prev_sample
    if not torch.isfinite(x).all():
        raise FloatingPointError('Sampling produced nonfinite pixels')
    excursions = dict(outside_pixels=int((x.abs()>1).sum()), total_pixels=x.numel(),
                      minimum=float(x.min()), maximum=float(x.max()))
    pixels = ((x.clamp(-1, 1)+1)*127.5).round().to(torch.uint8).cpu()
    return pixels, excursions


def sample_images(c, checkpoint, folder, count, seed, device, resume=True, stop_after_batches=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    signature = dict(checkpoint_hash=sha256(checkpoint), config_hash=c.digest,
        source_hash=source_hash(), count=count, seed=seed, batch_size=c.sample_batch_size,
        sampler='ancestral_ddpm', timesteps=c.timesteps)
    manifest = folder/'manifest.json'
    if manifest.exists() and not signatures_compatible(read_json(manifest), signature, c):
        raise ValueError(f'Sampling signature changed: {folder}')
    if manifest.exists() and not resume:
        raise ValueError('Sampling already started; use resume')
    if manifest.exists():
        signature = read_json(manifest)  # Preserve original provenance and shard hashes.
    else:
        atomic_json(manifest, signature)
    model = None
    all_pixels, rows = [], []
    newly_completed = 0
    for start in range(0, count, c.sample_batch_size):
        size = min(c.sample_batch_size, count-start)
        shard = folder/f'batch_{start:06d}.pt'
        if shard.exists():
            saved = torch.load(shard, map_location='cpu', weights_only=False)
            if saved['signature'] != signature or saved['start'] != start or len(saved['pixels']) != size:
                raise ValueError('Invalid sampling shard')
        else:
            if model is None:
                model = load_ema(c, checkpoint, device)
            started = time.monotonic()
            pixels, excursions = sample_batch(c, model, size, seed+start, device)
            saved = dict(signature=signature, start=start, pixels=pixels,
                         elapsed_seconds=time.monotonic()-started, **excursions)
            atomic_torch(shard, saved)
            newly_completed += 1
            log(f'Sampled {folder}: {start+size}/{count}, batch {saved["elapsed_seconds"]:.1f}s')
        # Recreate missing PNGs after an interruption between shard and PNG writes.
        png_dir = folder/'images'
        png_dir.mkdir(exist_ok=True)
        for i, pixel in enumerate(saved['pixels']):
            png = png_dir/f'{start+i:06d}.png'
            if not png.exists():
                temp = png.with_suffix('.tmp')
                Image.fromarray(pixel[0].numpy()).save(temp, format='PNG')
                temp.replace(png)
        all_pixels.append(saved['pixels'])
        rows.append({k: saved[k] for k in ('start', 'elapsed_seconds', 'outside_pixels', 'total_pixels', 'minimum', 'maximum')})
        if stop_after_batches is not None and newly_completed >= stop_after_batches:
            return None
    pixels = torch.cat(all_pixels)
    atomic_json(folder/'complete.json', dict(signature=signature, batches=rows,
        elapsed_seconds=sum(r['elapsed_seconds'] for r in rows),
        clipped_fraction=sum(r['outside_pixels'] for r in rows)/sum(r['total_pixels'] for r in rows)))
    return pixels.float()/127.5-1
