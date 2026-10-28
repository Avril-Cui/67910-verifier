"""Serializable configuration; changes invalidate checkpoints and validation."""
from dataclasses import asdict, dataclass, fields
from pathlib import Path
import hashlib
import json


@dataclass(frozen=True)
class Config:
    run_dir: str = 'diffusion/results/mnist'
    data_dir: str = 'diffusion/data'
    seed: int = 20261027
    dataset_size: int = 10000
    fresh_size: int = 2000
    generations: int = 3
    batch_size: int = 128
    sample_batch_size: int = 128
    initial_steps: int = 5000
    maximum_steps: int = 20000
    checkpoint_every: int = 1000
    eval_samples: int = 2000
    reference_size: int = 1024
    strength: float = 1.0
    learning_rate: float = 1e-4
    warmup_steps: int = 500
    timesteps: int = 1000
    channels: tuple = (64, 128, 128)
    precision: str = 'bf16'

    def validate(self):
        if self.dataset_size != 10000 or self.fresh_size != 2000 or self.generations != 3:
            raise ValueError('This protocol requires 10000 images, 2000 fresh, and 3 updates.')
        if self.timesteps != 1000 or self.eval_samples != 2000:
            raise ValueError('Use the full 1000-step sampler and 2000 evaluation samples.')
        if self.precision not in ('bf16', 'fp32') or self.batch_size < 1 or self.sample_batch_size < 1:
            raise ValueError('Invalid precision or batch size')
        if not 0 < self.initial_steps <= self.maximum_steps or self.checkpoint_every < 1:
            raise ValueError('Invalid training length')
        if not 0 < self.reference_size <= self.dataset_size-self.fresh_size or self.strength < 0:
            raise ValueError('Invalid anchor settings')
        if self.learning_rate <= 0 or self.warmup_steps < 1:
            raise ValueError('Invalid optimizer settings')

    def dictionary(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.dictionary(), sort_keys=True).encode()).hexdigest()


def load_config(path):
    d = json.loads(Path(path).read_text())
    unknown = set(d) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f'Unknown configuration keys: {unknown}')
    if 'channels' in d:
        d['channels'] = tuple(d['channels'])
    c = Config(**d)
    c.validate()
    return c
