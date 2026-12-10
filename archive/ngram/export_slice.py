"""Runs on Engaging (get_data.sh pipes it to python there). Writes a compact slice of the prepared TinyStories
tokens: the first TRAIN stories of the training split and the whole validation and test splits, each as one flat
array of target tokens (story after story, each ending in EOS, no BOS, no padding) plus the story lengths.
"""
from pathlib import Path

import numpy as np

TRAIN = 500_000
pool = Path.home() / 'orcd/pool/recursive-lm'
data, target = pool / 'tinystory-data-v1', pool / 'ngram-slice-v1.npz'
if target.exists():
    print('slice already written:', target)
    raise SystemExit
out = {}
for split, limit in (('train', TRAIN), ('validation', None), ('test', None)):
    rows = np.load(data / f'{split}.npy', mmap_mode='r')
    lengths = np.load(data / f'{split}_lengths.npy')
    count = len(lengths) if limit is None else min(limit, len(lengths))
    lengths = lengths[:count]
    pieces = []
    for start in range(0, count, 50_000):
        block = np.asarray(rows[start:start + 50_000, 1:])
        keep = np.arange(block.shape[1])[None, :] < lengths[start:start + 50_000, None]
        pieces.append(block[keep])
    out[split] = np.concatenate(pieces)
    out[f'{split}_lengths'] = lengths.astype(np.uint16)
    assert len(out[split]) == int(lengths.sum(dtype=np.int64))
    print(f'{split}: {count:,} stories, {len(out[split]):,} tokens', flush=True)
np.savez_compressed(target, **out)
print(f'wrote {target} ({target.stat().st_size / 1e6:.0f} MB)')
