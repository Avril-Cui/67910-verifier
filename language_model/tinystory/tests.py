import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .common import BOS, DATA_KEYS, EOS, check_data, config, digest, file_hash, read, reference_rows, source_hash, tasks, write
from .experiment import inputs, plan, plot, submit
from .model import GPT, fit, sample, seed_all, token_losses
from .prepare import encode, prepare, unique_texts
from .run import run


def tiny_config():
    c = config(Path(__file__).with_name('config.json'))
    c.update(stories=5, fresh_fraction=.4, generations=2, length=4,
             layers=1, width=8, heads=2, vocab_size=260, eval_stories=2,
             epochs=2, microbatch=1, accumulation=2, checkpoint_steps=1, generation_batch=2)
    return c


def fixture(root, c):
    root.mkdir()
    for split, count in [('train', c['stories'] * (c['generations'] + 1)), ('validation', 2), ('test', 2)]:
        rows = np.tile([BOS, 4, 5, EOS, 0], (count, 1)).astype(np.uint16)
        rows[:, 1] = np.arange(count) + 4
        np.save(root / f'{split}.npy', rows)
        np.save(root / f'{split}_lengths.npy', np.full(count, 3, dtype=np.uint16))
    manifest = dict(preparation={k: c[k] for k in DATA_KEYS}, fixture=True,
                    files={p.name: file_hash(p) for p in root.glob('*.npy')})
    write(root / 'manifest.json', manifest)
    return manifest


class TinyStoryTests(unittest.TestCase):
    def test_reference_stream_is_paired_unique_and_cumulative(self):
        c = tiny_config()
        order = np.arange(15)
        np.testing.assert_array_equal(reference_rows(order, c, 0, 'initial'), range(5))
        seen = set(range(5))
        for n in (1, 2):
            fresh = reference_rows(order, c, n, 'kl')
            self.assertEqual(len(fresh), 2)
            self.assertFalse(set(fresh) & seen)
            np.testing.assert_array_equal(fresh, reference_rows(order, c, n, 'real_continual'))
            self.assertTrue(set(fresh) <= set(reference_rows(order, c, n, 'fresh_reset')))
            seen.update(fresh)
            self.assertEqual(set(reference_rows(order, c, n, 'cumulative_real')), seen)

    def test_preparation_masks_padding_and_caps_both_domains_at_eos(self):
        class Tokenizer:
            def encode_batch(self, texts):
                return [SimpleNamespace(ids=list(range(4, 4 + n))) for n in (1, 8)]
        rows, lengths, truncated = encode(['short', 'long'], Tokenizer(), 4)
        np.testing.assert_array_equal(rows, [[BOS, 4, EOS, 0, 0], [BOS, 4, 5, 6, EOS]])
        np.testing.assert_array_equal(lengths, [2, 4])
        self.assertEqual(truncated, 1)
        seen = set()
        data = [{'text': 'a  b'}, {'text': 'a b'}, {'text': 'c'}]
        self.assertEqual(list(unique_texts(data, seen)), ['a  b', 'c'])
        self.assertEqual(list(unique_texts(data, seen)), [])

    def test_cached_gpt_matches_full_prefix_and_has_expected_size(self):
        c = tiny_config()
        torch.manual_seed(10)
        model = GPT(c).eval()
        ids = torch.tensor([[BOS, 4, 5, 6]])
        full = model(ids)
        past, chunks = None, []
        for position in range(ids.size(1)):
            logits, past = model(ids[:, position:position + 1], past=past, use_cache=True)
            chunks.append(logits)
        torch.testing.assert_close(full, torch.cat(chunks, 1), atol=1e-6, rtol=1e-5)
        self.assertTrue(torch.all(full[..., :2] < -1e8))
        real = GPT(config(Path(__file__).with_name('config.json')))
        self.assertTrue(8_000_000 < sum(p.numel() for p in real.parameters()) < 9_000_000)

    def test_preparation_publishes_valid_manifest_without_network(self):
        c = tiny_config()
        c.update(stories=2, generations=1, tokenizer_stories=2, fresh_fraction=.5)
        heldout = [{'text': f'heldout story {i}'} for i in range(8)]
        training = [{'text': f'training story {i}'} for i in range(12)] + heldout
        dataset = {'train': training, 'validation': heldout + [heldout[0]]}
        modules = {'datasets': SimpleNamespace(load_dataset=lambda *a, **kw: dataset),
                   'huggingface_hub': SimpleNamespace(HfApi=lambda: SimpleNamespace(
                       dataset_info=lambda *a: SimpleNamespace(sha='fixture-revision')))}
        with tempfile.TemporaryDirectory() as directory, patch.dict('sys.modules', modules), patch('builtins.print'):
            root = Path(directory)
            prepare(c, root)
            manifest = check_data(c, root, verify=True)
            self.assertEqual(manifest['dataset_revision'], 'fixture-revision')
            self.assertEqual(manifest['counts']['train']['stories'], 10)
            self.assertEqual(manifest['counts']['validation']['stories'], 4)
            self.assertEqual(manifest['counts']['test']['stories'], 4)
            self.assertTrue((root / 'tokenizer.json').exists())
            self.assertFalse(list(root.glob('*.raw')))

    def test_masked_kl_gradient_and_teacher_detachment(self):
        torch.manual_seed(12)
        logits = torch.randn(2, 3, 7, requires_grad=True)
        teacher = torch.randn_like(logits, requires_grad=True)
        targets = torch.tensor([[4, 2, 0], [5, 6, 2]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        ce, kl = token_losses(logits, targets, mask, teacher)
        soft = (F.one_hot(targets[mask], 7) + .5 * teacher.detach()[mask].softmax(-1)) / 1.5
        equivalent = -1.5 * (soft * logits[mask].log_softmax(-1)).sum()
        gradient = torch.autograd.grad(ce + .5 * kl, logits, retain_graph=True)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad(equivalent, logits)[0])
        self.assertEqual(gradient[0, 2].abs().sum(), 0)
        self.assertIsNone(torch.autograd.grad(ce + kl, teacher, allow_unused=True)[0])

    def test_fit_resumes_exactly_and_does_not_use_provenance_or_ratio(self):
        c = tiny_config()
        rows = np.array([[BOS, 4, 5, EOS, 0], [BOS, 7, EOS, 0, 0], [BOS, 6, 7, 8, EOS]], dtype=np.uint16)
        sizes = np.array([3, 2, 4], dtype=np.uint16)
        device = torch.device('cpu')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            seed_all(19)
            first = GPT(c)
            with patch('builtins.print'):
                self.assertTrue(fit(first, None, rows, sizes, 0, c, 11, root / 'full.pt', device, lambda: False))
                seed_all(19)
                resumed = GPT(c)
                self.assertFalse(fit(resumed, None, rows, sizes, 0, c, 11, root / 'part.pt', device, lambda: True))
                other = dict(c, fresh_fraction=.8)
                self.assertTrue(fit(resumed, None, rows, sizes, 0, other, 11, root / 'part.pt', device, lambda: False))
            for a, b in zip(first.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_sampling_eos_lengths_and_resume_without_resampling(self):
        class Model:
            calls = 0
            def eval(self):
                return self
            def __call__(self, ids, past=None, use_cache=False):
                self.calls += 1
                result = torch.full((*ids.shape, 8), -1e9)
                result[..., EOS] = 0
                return result, []
        with tempfile.TemporaryDirectory() as directory:
            c, model = tiny_config(), Model()
            folder = Path(directory)
            self.assertIsNone(sample(model, 3, c, 3, folder, torch.device('cpu'), lambda: True))
            rows, sizes = sample(model, 3, c, 3, folder, torch.device('cpu'), lambda: False)
            np.testing.assert_array_equal(rows[:, :2], np.tile([BOS, EOS], (3, 1)))
            np.testing.assert_array_equal(sizes, [1, 1, 1])
            self.assertEqual(model.calls, 2)
            sample(model, 3, c, 3, folder, torch.device('cpu'), lambda: False)
            self.assertEqual(model.calls, 2)

    def test_runner_uses_shared_initial_and_correct_oracle_information(self):
        c = tiny_config()
        class Model(nn.Module):
            def __init__(self, path=None):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(1))
                self.path = path
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            out.mkdir()
            calls = {}
            def capture(model, teacher, rows, lengths, strength, config, seed, checkpoint, device, stop):
                method = checkpoint.parent.parent.name
                calls.setdefault(method, []).append((model.path, teacher.path if teacher is not None else None,
                                                       len(rows), strength, rows.copy()))
                return True
            def synthetic(model, count, config, *args):
                return np.tile([BOS, 99, EOS, 0, 0], (count, 1)).astype(np.uint16), np.full(count, 2, dtype=np.uint16)
            with patch('language_model.tinystory.run.load_model', side_effect=lambda c, d, p=None: Model(p)), \
                 patch('language_model.tinystory.run.fit', side_effect=capture), \
                 patch('language_model.tinystory.run.sample', side_effect=synthetic), \
                 patch('language_model.tinystory.run.evaluate', return_value=2.0), \
                 patch('language_model.tinystory.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                for task in tasks(c):
                    self.assertTrue(run(c, data, out, task, 9999, allow_cpu=True))
            seed = c['seeds'][0]
            self.assertEqual(len(calls[f'initial_s{seed}']), 1)
            for method in ('unregularized', 'kl', 'fresh_reset', 'cumulative_real'):
                self.assertTrue(all(row[0] is None for row in calls[f'{method}_s{seed}']))
            for n, call in enumerate(calls[f'real_continual_s{seed}'], start=1):
                self.assertEqual(call[2], 2)
                self.assertIsNotNone(call[0])
            self.assertEqual([row[2] for row in calls[f'cumulative_real_s{seed}']], [7, 9])
            for call in calls[f'kl_s{seed}']:
                self.assertEqual(call[2:4], (5, .5))
                self.assertIsNotNone(call[1])
            for method in ('unregularized', 'fresh_reset', 'real_continual', 'cumulative_real'):
                self.assertTrue(all(row[1] is None for row in calls[f'{method}_s{seed}']))
            initial = read(out / f'initial_s{seed}/done.json')['history'][0]
            for task in tasks(c)[1:]:
                self.assertEqual(read(out / task['id'] / 'done.json')['history'][0], initial)

    def test_submission_dependencies_and_frozen_snapshot(self):
        c = tiny_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            out.mkdir()
            with patch('builtins.print'):
                plan(c, data, out)
                plan(c, data, out)
                def fake(command, **kwargs):
                    return SimpleNamespace(returncode=0, stdout=f'{100 + fake.count}\n', stderr='')
                fake.count = 0
                def submit_call(command, **kwargs):
                    fake.count += 1
                    return fake(command, **kwargs)
                with patch('language_model.tinystory.experiment.subprocess.run', side_effect=submit_call) as dispatch:
                    submit(out)
            self.assertIn('--array=0%2', dispatch.call_args_list[0].args[0])
            self.assertIn('--dependency=afterok:101', dispatch.call_args_list[1].args[0])
            self.assertIn('--array=1,2,3,4,5%2', dispatch.call_args_list[1].args[0])
            self.assertIn('--dependency=afterok:102', dispatch.call_args_list[2].args[0])
            self.assertTrue((out / 'code/language_model/tinystory/model.py').exists())
            self.assertEqual(inputs(out)[0], c)

    def test_end_to_end_fixture_trains_all_methods_and_plots_without_downloads(self):
        c = tiny_config()
        c.update(epochs=1, generations=1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            manifest = fixture(data, c)
            out.mkdir()
            with patch('language_model.tinystory.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, data, out)
                for task in tasks(c):
                    self.assertTrue(run(c, data, out, task, 9999, allow_cpu=True))
                plot(c, read(out / 'tasks.json'), manifest, out)
            self.assertTrue((out / 'comparison.png').is_file())
            summary = read(out / 'summary.json')
            self.assertEqual(set(summary['results']), {'unregularized', 'kl', 'fresh_reset',
                                                       'real_continual', 'cumulative_real'})
            for result in summary['results'].values():
                self.assertEqual(len(result['mean_test_nll']), 2)
                self.assertEqual(result['paired_change_from_initial'][0], 0)


if __name__ == '__main__':
    unittest.main()
