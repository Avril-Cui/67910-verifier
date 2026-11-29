"""Same preparation as language_model/tinystory: an existing prepared folder can be reused as is.

With "unit": "paragraph" (WikiText-103, "dataset": "Salesforce/wikitext", "dataset_config": "wikitext-103-raw-v1"), one
row is one paragraph instead of one story. Lines are grouped into articles at the top-level " = Title = " headings;
section headings are dropped, the @-@ / @,@ / @.@ escapes are undone, and paragraphs under MIN_WORDS words are dropped.
The official validation and test articles are too few for eval_stories per split, so the held-out pool is those
articles plus "heldout_articles" training articles chosen with split_seed; the pool is split in half by article (no
article contributes to two splits). Paragraphs are shuffled within every split; the tokenizer is trained on the first
tokenizer_stories training paragraphs, which are then excluded from model training, as with TinyStories.
"""
import argparse
import fcntl
import hashlib
import re
import tempfile
from pathlib import Path

import numpy as np

from .common import BOS, EOS, PAD, check_data, config, file_hash, preparation, write


def unique_texts(split, seen):
    for row in split:
        text = row['text'].strip()
        key = hashlib.sha256(re.sub(r'\s+', ' ', text).encode()).digest()
        if text and key not in seen:
            seen.add(key)
            yield text


ARTICLE = re.compile(r'^= [^=].* =$')
ESCAPES = ((' @-@ ', '-'), (' @,@ ', ','), (' @.@ ', '.'))
MIN_WORDS = 5


def articles(split):
    """WikiText lines -> list of articles, each a list of paragraphs."""
    out, current = [], None
    for row in split:
        line = row['text'].strip()
        if not line:
            continue
        if ARTICLE.match(line):
            current = []
            out.append(current)
        elif not line.startswith('=') and current is not None:
            for old, new in ESCAPES:
                line = line.replace(old, new)
            if len(line.split()) >= MIN_WORDS:
                current.append(line)
    return out


def paragraph_splits(c, dataset):
    rng = np.random.default_rng(c['split_seed'])
    train = articles(dataset['train'])
    pick = rng.permutation(len(train))
    held = articles(dataset['validation']) + articles(dataset['test']) + [train[i] for i in pick[:c['heldout_articles']]]
    train = [train[i] for i in np.sort(pick[c['heldout_articles']:])]
    held = [held[i] for i in rng.permutation(len(held))]
    middle = len(held) // 2
    seen = set()

    def flat(group):
        texts = list(unique_texts(({'text': t} for a in group for t in a), seen))
        return [texts[i] for i in rng.permutation(len(texts))]

    return dict(validation=flat(held[:middle]), test=flat(held[middle:])), flat(train), dict(
        heldout_articles=len(held), train_articles=len(train))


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
    dataset = load_dataset(c['dataset'], c.get('dataset_config'), revision=revision)
    extra = {}
    if c.get('unit', 'story') == 'paragraph':
        evaluation, paragraphs, extra = paragraph_splits(c, dataset)
        capacity = len(paragraphs)
        training = iter(paragraphs)
        split_rule = (f'WikiText paragraphs (>= {MIN_WORDS} words, headings dropped); held-out pool = official '
                      f'validation + test articles + {c["heldout_articles"]} training articles (split_seed), split in '
                      'half by article into validation/test; everything deduplicated; paragraphs shuffled per split; '
                      'tokenizer-only paragraphs excluded from model training.')
    else:
        seen = set()
        heldout = list(unique_texts(dataset['validation'], seen))
        order = np.random.default_rng(c['split_seed']).permutation(len(heldout))
        middle = len(order) // 2
        evaluation = {'validation': [heldout[i] for i in order[:middle]],
                      'test': [heldout[i] for i in order[middle:]]}
        training = iter(unique_texts(dataset['train'], seen))
        capacity = len(dataset['train'])
        split_rule = ('Official validation deduplicated, shuffled, split equally into validation/test; '
                      'training deduplicated against both; tokenizer-only stories excluded from model training.')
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
        counts['train'] = save_split(folder, 'train', training, capacity, tokenizer, c['length'])
        manifest = dict(preparation=preparation(c), dataset_revision=revision, split_rule=split_rule, **extra,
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
