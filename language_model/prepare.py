import argparse
import re
from pathlib import Path

import numpy as np

from .common import config, digest, file_hash, write


def articles(lines):
    current = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r'=\s+[^=\s].*?\s+=', line) and current:
            yield '\n'.join(current)
            current = []
        current.append(line)
    if current:
        yield '\n'.join(current)


def article_groups(count, c):
    order = np.random.default_rng(c['split_seed']).permutation(count)
    groups = np.full(count, -1, dtype=np.int16)
    calibration = order[:int(count * c['calibration_fraction'])]
    groups[calibration] = np.arange(len(calibration)) % c['folds']
    return groups


def blocks(text, tokenizer, length):
    tokens = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
    return [np.asarray([tokenizer.bos_token_id] + tokens[i:i + length], dtype=np.int32)
            for i in range(0, len(tokens) - length + 1, length)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='language_model/config.json')
    parser.add_argument('--data', required=True)
    args = parser.parse_args()
    c, out = config(args.config), Path(args.data)
    if (out / 'manifest.json').exists():
        raise SystemExit('Prepared data already exist. Use another directory for a new preparation.')
    out.mkdir(parents=True, exist_ok=True)
    from datasets import load_dataset
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer

    # Resolve immutable revisions and download one weight format.
    api = HfApi()
    model_info = api.model_info(c['model'])
    dataset_revision = api.dataset_info(c['dataset']).sha
    safe = any(s.rfilename.endswith('.safetensors') for s in model_info.siblings)
    snapshot_download(c['model'], revision=model_info.sha, local_dir=out / 'model',
                      allow_patterns=['*.json', '*.txt', '*.model',
                                      '*.safetensors' if safe else '*.bin'])
    tokenizer = AutoTokenizer.from_pretrained(out / 'model', local_files_only=True)
    dataset = load_dataset(c['dataset'], c['dataset_config'], revision=dataset_revision)
    documents = {s: list(articles(dataset[s]['text'])) for s in ('train', 'validation', 'test')}

    # Deduplicate articles across splits before assigning calibration folds.
    seen, counts = set(), {}
    for split in ('test', 'validation', 'train'):
        unique = []
        for text in documents[split]:
            key = digest(text)
            if key not in seen:
                seen.add(key)
                unique.append(text)
        counts[split] = {'original': len(documents[split]), 'unique': len(unique)}
        documents[split] = unique
    assignments = article_groups(len(documents['train']), c)
    rows, groups, ids = [], [], []
    for i, text in enumerate(documents['train']):
        chunks = blocks(text, tokenizer, c['length'])
        rows.extend(chunks)
        groups.extend([assignments[i]] * len(chunks))
        ids.extend([i] * len(chunks))
    np.save(out / 'train.npy', np.stack(rows))
    np.save(out / 'groups.npy', np.asarray(groups, dtype=np.int16))
    np.save(out / 'article_ids.npy', np.asarray(ids, dtype=np.int32))
    del rows
    for split in ('validation', 'test'):
        rows = [b for text in documents[split] for b in blocks(text, tokenizer, c['length'])]
        np.save(out / f'{split}.npy', np.stack(rows))
    manifest = dict(model=c['model'], model_revision=model_info.sha,
                    dataset=c['dataset'], dataset_revision=dataset_revision,
                    dataset_config=c['dataset_config'], length=c['length'], folds=c['folds'],
                    calibration_fraction=c['calibration_fraction'], split_seed=c['split_seed'],
                    bos=tokenizer.bos_token_id, eos=tokenizer.eos_token_id,
                    counts=counts, files={p.name: file_hash(p) for p in out.glob('*.npy')})
    write(out / 'manifest.json', manifest)
    print(f'Prepared {len(groups):,} training sequences in {out}', flush=True)


if __name__ == '__main__':
    main()
