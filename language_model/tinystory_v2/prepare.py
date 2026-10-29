"""Same preparation as language_model/tinystory: an existing prepared folder can be reused as is."""
import argparse
import fcntl
import hashlib
import re
import tempfile
from pathlib import Path

import numpy as np

from .common import BOS, DATA_KEYS, EOS, PAD, check_data, config, file_hash, write


def unique_texts(split, seen):
    for row in split:
        text = row['text'].strip()
        key = hashlib.sha256(re.sub(r'\s+', ' ', text).encode()).digest()
        if text and key not in seen:
            seen.add(key)
            yield text


def encode(texts, tokenizer, length):
    rows = np.full((len(texts), length + 1), PAD, dtype=np.uint16)
    sizes = np.zeros(len(texts), dtype=np.uint16)
    truncated = 0
    for index, encoded in enumerate(tokenizer.encode_batch(texts)):
        truncated += len(encoded.ids) > length - 1
        tokens = encoded.ids[:length - 1] + [EOS]
        rows[index, 0] = BOS
        rows[index, 1:len(tokens) + 1] = tokens
        sizes[index] = len(tokens)
    return rows, sizes, truncated


def save_split(folder, split, texts, capacity, tokenizer, length):
    raw_rows, raw_sizes = folder / f'{split}.raw', folder / f'{split}_lengths.raw'
    count, truncated, batch = 0, 0, []
    with raw_rows.open('wb') as rows_file, raw_sizes.open('wb') as sizes_file:
        for text in texts:
            batch.append(text)
            if len(batch) == 1024:
                rows, sizes, clipped = encode(batch, tokenizer, length)
                rows.tofile(rows_file)
                sizes.tofile(sizes_file)
                count += len(batch)
                truncated += clipped
                batch.clear()
                if count % 102400 == 0:
                    print(f'{split}: encoded {count:,} stories', flush=True)
        if batch:
            rows, sizes, clipped = encode(batch, tokenizer, length)
            rows.tofile(rows_file)
            sizes.tofile(sizes_file)
            count += len(batch)
            truncated += clipped
    if not 0 < count <= capacity:
        raise ValueError(f'Invalid story count for {split}: {count}')
    for raw, name, shape in ((raw_rows, f'{split}.npy', (count, length + 1)),
                             (raw_sizes, f'{split}_lengths.npy', (count,))):
        values = np.memmap(raw, dtype=np.uint16, mode='r', shape=shape)
        target = np.lib.format.open_memmap(folder / name, mode='w+', dtype=np.uint16, shape=shape)
        for start in range(0, count, 8192):
            target[start:start + 8192] = values[start:start + 8192]
        target.flush()
        del target, values
        raw.unlink()
    return dict(stories=count, truncated=truncated,
                target_tokens=int(np.load(folder / f'{split}_lengths.npy').sum(dtype=np.int64)))


def prepare(c, out):
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    if (out / 'manifest.json').exists():
        check_data(c, out, verify=True)
        print('Prepared data already valid; nothing downloaded or overwritten.')
        return
    if any(out.glob('*.npy')) or (out / 'tokenizer.json').exists():
        raise ValueError('Incomplete preparation already published files. Use a new data directory.')
    revision = HfApi().dataset_info(c['dataset']).sha
    dataset = load_dataset(c['dataset'], revision=revision)
    seen = set()
    heldout = list(unique_texts(dataset['validation'], seen))
    order = np.random.default_rng(c['split_seed']).permutation(len(heldout))
    middle = len(order) // 2
    evaluation = {'validation': [heldout[i] for i in order[:middle]],
                  'test': [heldout[i] for i in order[middle:]]}
    training = iter(unique_texts(dataset['train'], seen))
    calibration = [next(training) for _ in range(c['tokenizer_stories'])]
    tokenizer = Tokenizer(models.BPE(unk_token='<unk>'))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(calibration, trainers.BpeTrainer(
        vocab_size=c['vocab_size'], special_tokens=['<pad>', '<bos>', '<eos>', '<unk>'],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True))
    if tokenizer.get_vocab_size() != c['vocab_size']:
        raise ValueError('Calibration corpus did not produce the requested vocabulary.')
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=out) as temporary:
        folder = Path(temporary)
        tokenizer.save(str(folder / 'tokenizer.json'))
        counts = {}
        for split, texts in evaluation.items():
            counts[split] = save_split(folder, split, texts, len(texts), tokenizer, c['length'])
        counts['train'] = save_split(folder, 'train', training, len(dataset['train']), tokenizer, c['length'])
        manifest = dict(preparation={k: c[k] for k in DATA_KEYS}, dataset_revision=revision,
            split_rule='Official validation deduplicated, shuffled, split equally into validation/test; '
                       'training deduplicated against both; tokenizer-only stories excluded from model training.',
            tokenizer_stories=c['tokenizer_stories'], tokenizer_corpus_hash=hashlib.sha256(
                '\n'.join(calibration).encode()).hexdigest(), counts=counts,
            files={p.name: file_hash(p) for p in folder.iterdir()})
        for path in folder.iterdir():
            path.replace(out / path.name)
        write(out / 'manifest.json', manifest)
    check_data(c, out, verify=True)
    print(f'Prepared data: {out}', flush=True)
    print(counts, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='language_model/tinystory_v2/config.json')
    parser.add_argument('--data', required=True, type=Path)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    with (args.data / '.prepare.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(config(args.config), args.data)


if __name__ == '__main__':
    main()
