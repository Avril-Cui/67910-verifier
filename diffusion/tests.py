"""Independent mathematical and protocol tests; run before expensive training."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from .config import Config
from .data import BatchOrder
from .model import make_scheduler, anchor_weights, anchor_loss
from .validation import require_initial_validation
from .data import sample_images, continuation_spec, prepare_continuation, generation_schedule
from .utils import atomic_json, sha256, source_hash, source_compatible, signatures_compatible
from .evaluate import digit_grid, precision_recall, kernel_distance


class FeatureMetricTests(unittest.TestCase):
    def test_precision_recall_matches_independent_brute_force(self):
        rng = np.random.default_rng(53)
        real, generated = rng.normal(size=(17, 5)), rng.normal(size=(13, 5))+.4
        def covered(query, reference):
            radii = [sorted(np.linalg.norm(center-other) for j, other in enumerate(reference)
                            if j != i)[2] for i, center in enumerate(reference)]
            return np.mean([any(np.linalg.norm(point-center) <= radius
                                for center, radius in zip(reference, radii)) for point in query])
        for chunk in (1, 7, 100):
            result = precision_recall(torch.tensor(real), torch.tensor(generated), chunk_size=chunk)
            self.assertAlmostEqual(result['precision'], covered(generated, real))
            self.assertAlmostEqual(result['recall'], covered(real, generated))

    def test_missing_mode_reduces_recall_and_swapping_reverses_metrics(self):
        real = torch.tensor([[0.], [.1], [.2], [10.], [10.1], [10.2]], dtype=torch.float64)
        generated = torch.tensor([[0.], [.05], [.1]], dtype=torch.float64)
        a = precision_recall(real, generated, k=1)
        b = precision_recall(generated, real, k=1)
        self.assertEqual(a['precision'], 1.)
        self.assertAlmostEqual(a['recall'], 2/6)
        self.assertEqual((a['precision'], a['recall']), (b['recall'], b['precision']))

    def test_duplicates_identical_and_disjoint_support(self):
        points = torch.zeros(5, 2)
        self.assertEqual(precision_recall(points, points)['recall'], 1.)
        apart = precision_recall(points, points+10)
        self.assertEqual((apart['precision'], apart['recall']), (0., 0.))
        # Excluding only the sample itself gives radius one, inclusive boundaries.
        boundary = precision_recall(torch.tensor([[0.], [1.]]), torch.tensor([[2.], [3.]]), k=1)
        self.assertEqual((boundary['precision'], boundary['recall']), (.5, .5))

    def test_invalid_features_rejected(self):
        for a, b, k in [(torch.zeros(3, 2), torch.zeros(4, 2), 3),
                        (torch.zeros(4, 2), torch.zeros(4, 3), 3),
                        (torch.full((4, 2), float('nan')), torch.zeros(4, 2), 3)]:
            with self.assertRaises(ValueError):
                precision_recall(a, b, k=k)

    def test_unbiased_mmd_matches_pair_sum(self):
        rng = np.random.default_rng(41)
        real, generated = rng.normal(size=(4, 128)), rng.normal(size=(4, 128))
        kernel = lambda a, b: (np.dot(a, b)/128+1)**3
        within = sum(kernel(x[i], x[j]) for x in (real, generated)
                     for i in range(4) for j in range(4) if i != j)/12
        across = sum(kernel(a, b) for a in real for b in generated)/16
        result = kernel_distance(torch.tensor(real), torch.tensor(generated))
        self.assertAlmostEqual(result['mean'], within-2*across, places=12)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.c = replace(Config(), run_dir=str(self.root))
        self.blocks = [list(range(g*10000, (g+1)*10000)) for g in range(4)]
        atomic_json(self.root/'partitions.json', dict(generations=self.blocks,
            classifier=list(range(40000, 50000)), validation=list(range(50000, 60000))))
        atomic_json(self.root/'recursive_complete.json', dict(generations=3, config_hash=self.c.digest))
        for g in range(4):
            methods = ['initial'] if g == 0 else ['fresh_only', 'mixed_unregularized', 'method2']
            for method in methods:
                folder = self.root/'generation_0' if g == 0 else self.root/f'generation_{g}'/method
                folder.mkdir(parents=True)
                checkpoint = folder/'checkpoint.pt'
                checkpoint.write_text(f'{g}:{method}')
                atomic_json(folder/'complete.json', dict(checkpoint_hash=sha256(checkpoint),
                    config_hash=self.c.digest, source_hash=source_hash()))
                ids = self.blocks[g] if method in ('initial', 'fresh_only') else self.blocks[g][:2000]
                atomic_json(folder/'dataset.json', dict(real_indices=ids))

    def test_ten_generations_are_disjoint_within_mixed_lineages(self):
        plan = prepare_continuation(self.c, 10)
        prior = set(self.blocks[0] + sum([b[:2000] for b in self.blocks[1:]], []))
        for row in plan['rounds']:
            self.assertEqual(len(row['real_indices']), 2000)
            self.assertFalse(prior.intersection(row['real_indices']))
            self.assertTrue(set(row['real_indices']) <= set(range(40000)))
            prior.update(row['real_indices'])
        self.assertEqual(len(prior), 30000)
        schedule = generation_schedule(self.c)
        self.assertEqual(sum(len(r['methods']) for r in schedule), 24)
        self.assertTrue(all(r['methods'] == ['mixed_unregularized', 'method2'] for r in schedule[4:]))
        self.assertEqual(prepare_continuation(self.c, 10), plan)
        with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
            prepare_continuation(self.c, 11)

    def test_exhaustion_tampering_and_changed_parent_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Not enough unseen'):
            continuation_spec(self.c, 16)
        plan = prepare_continuation(self.c, 10)
        plan['rounds'][0]['real_indices'][0] = 40000
        atomic_json(self.root/'continuation.json', plan)
        with self.assertRaisesRegex(ValueError, 'allocation changed'):
            generation_schedule(self.c)
        (self.root/'generation_3/method2/checkpoint.pt').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint or data changed'):
            prepare_continuation(self.c, 10)

    def test_incomplete_base_rejected(self):
        (self.root/'generation_3/method2/complete.json').unlink()
        with self.assertRaisesRegex(ValueError, 'Incomplete base fit'):
            prepare_continuation(self.c, 10)

    def test_recursive_continuation_pairs_data_and_preserves_own_parents(self):
        from .train import recursive
        atomic_json(self.root/'generation_0_validation.json', dict(passed=True))
        def samples(c, checkpoint, folder, count, seed, device, **kwargs):
            atomic_json(folder/'manifest.json', dict(parent=str(checkpoint), seed=seed))
            return torch.ones(count, 1, 2, 2)
        def fit(c, folder, data, steps, generation, method, device, **kwargs):
            return folder/'checkpoint.pt'
        with patch('diffusion.validation.require_initial_validation', return_value={'steps': 5000}), \
             patch('diffusion.train.images', side_effect=lambda c, ids: (torch.zeros(len(ids), 1, 2, 2), None)), \
             patch('diffusion.train.sample_images', side_effect=samples) as sampler, \
             patch('diffusion.train.train_model', side_effect=fit) as trainer, \
             patch('diffusion.evaluate.evaluate_model'), patch('diffusion.evaluate.report'):
            recursive(self.c, torch.device('cpu'), resume=True, through_generation=4)
        self.assertEqual(trainer.call_count, 2)
        self.assertEqual(sampler.call_args_list[0].args[4], sampler.call_args_list[1].args[4])
        for call, method in zip(trainer.call_args_list, ('mixed_unregularized', 'method2')):
            data = call.args[2]
            self.assertEqual(len(data), 10000)
            self.assertEqual(float(data[:2000].sum()), 0.)
            self.assertEqual(float(data[2000:].sum()), 8000*4)
            metadata = call.kwargs['data_manifest']
            parent = self.root/f'generation_3/{method}/checkpoint.pt'
            self.assertEqual(metadata['parent_hash'], sha256(parent))
            self.assertEqual(metadata['real_indices'], list(range(12000, 14000)))
            self.assertEqual(metadata['continuation_hash'], sha256(self.root/'continuation.json'))
            self.assertEqual(call.kwargs['teacher_path'], parent if method == 'method2' else None)
            if method == 'method2':
                self.assertEqual(len(call.kwargs['reference']), 1024)


class MathematicalTests(unittest.TestCase):
    def test_transition_kl_matches_independent_normal_distributions(self):
        scheduler = make_scheduler(Config())
        raw, normalized = anchor_weights(scheduler, 'cpu')
        times = torch.tensor([1, 2, 10, 100, 500, 999])
        generator = torch.Generator().manual_seed(82)
        a = torch.randn(6, 1, 4, 4, generator=generator, requires_grad=True)
        b = torch.randn(6, 1, 4, 4, generator=generator, requires_grad=True)
        x = torch.randn(6, 1, 4, 4, generator=generator)
        alpha = scheduler.alphas[times, None, None, None]
        abar = scheduler.alphas_cumprod[times, None, None, None]
        old_abar = scheduler.alphas_cumprod[times-1, None, None, None]
        beta = scheduler.betas[times, None, None, None]
        variance = beta*(1-old_abar)/(1-abar)
        mu_a = (x-beta*a/(1-abar).sqrt())/alpha.sqrt()
        mu_b = (x-beta*b/(1-abar).sqrt())/alpha.sqrt()
        expected = torch.distributions.kl_divergence(
            torch.distributions.Normal(mu_b, variance.sqrt()),
            torch.distributions.Normal(mu_a, variance.sqrt())).flatten(1).sum(1).mean()
        loss, actual = anchor_loss(a, b, times, raw, normalized)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
        loss.backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNone(b.grad)
        self.assertAlmostEqual(float(normalized[1:].mean()), 1., places=6)
        self.assertEqual(float(raw[0]), 0.)

    def test_batch_order_resume_and_epoch_coverage(self):
        first = BatchOrder(101, 12)
        ids = torch.cat([first.next(20) for _ in range(5)] + [first.next(1)])
        self.assertEqual(len(set(ids.tolist())), 101)
        saved = first.state_dict()
        second = BatchOrder(101, 0)
        second.load_state_dict(saved)
        for _ in range(10):
            torch.testing.assert_close(first.next(32), second.next(32))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.c = replace(Config(), run_dir=str(self.root))

    def make_evidence(self):
        files = {
            'checkpoint_hash': 'generation_0/checkpoint.pt',
            'partition_hash': 'partitions.json', 'smoke_hash': 'smoke.json',
            'evaluation_hash': 'generation_0/evaluation/validation.json',
            'classifier_hash': 'classifier.pt', 'sample_grid_hash': 'generation_0/evaluation/samples.png'}
        report = dict(passed=True, checks={k: True for k in
            ('smoke', 'finite_training', 'classifier', 'denoising', 'confidence', 'digit_coverage', 'visual')},
            config_hash=self.c.digest, source_hash=source_hash(),
            validation_source_hash=source_hash(('evaluate.py', 'validation.py')))
        for key, filename in files.items():
            path = self.root/filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('test fixture')
            report[key] = sha256(path)
        atomic_json(self.root/'generation_0_validation.json', report)
        return report

    def test_missing_and_failed_gate_rejected(self):
        with self.assertRaisesRegex(ValueError, 'no validation report'):
            require_initial_validation(self.c)
        atomic_json(self.root/'generation_0_validation.json', dict(passed=False))
        with self.assertRaisesRegex(ValueError, 'not passed'):
            require_initial_validation(self.c)

    def test_exact_evidence_passes_and_changed_checkpoint_fails(self):
        self.make_evidence()
        require_initial_validation(self.c)
        (self.root/'generation_0'/'checkpoint.pt').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint_hash'):
            require_initial_validation(self.c)

    def test_changed_config_and_image_rejected(self):
        self.make_evidence()
        with self.assertRaisesRegex(ValueError, 'config_hash'):
            require_initial_validation(replace(self.c, seed=1))
        (self.root/'generation_0'/'evaluation'/'samples.png').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'sample_grid_hash'):
            require_initial_validation(self.c)

    def test_recursive_checks_gate_before_work(self):
        from .train import recursive
        with self.assertRaises(ValueError):
            recursive(self.c, torch.device('cpu'))
        self.assertFalse((self.root/'generation_1').exists())


class SamplingTests(unittest.TestCase):
    def test_interrupted_sampling_matches_uninterrupted(self):
        def fake_batch(c, model, count, seed, device):
            g = torch.Generator().manual_seed(seed)
            pixels = torch.randint(0, 256, (count, 1, 32, 32), generator=g, dtype=torch.uint8)
            return pixels, dict(outside_pixels=0, total_pixels=pixels.numel(), minimum=-1., maximum=1.)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            checkpoint = root/'checkpoint.pt'
            checkpoint.write_text('test fixture')
            c = replace(Config(), sample_batch_size=3)
            with patch('diffusion.data.load_ema', return_value=object()), patch('diffusion.data.sample_batch', side_effect=fake_batch):
                expected = sample_images(c, checkpoint, root/'full', 8, 17, torch.device('cpu'))
                result = sample_images(c, checkpoint, root/'partial', 8, 17, torch.device('cpu'), stop_after_batches=1)
                self.assertIsNone(result)
                (root/'partial'/'images'/'000000.png').unlink()
                actual = sample_images(c, checkpoint, root/'partial', 8, 17, torch.device('cpu'))
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(len(list((root/'partial'/'images').glob('*.png'))), 8)


class DisplayTests(unittest.TestCase):
    def test_rows_are_zero_through_nine_in_stable_order_with_empty_cells(self):
        predictions = torch.tensor([9, 0, 4, 1, 9, 0, 2, 3, 4, 5, 6, 7, 8, 0])
        images = torch.linspace(-1, 1, len(predictions))[:, None, None, None].expand(-1, 1, 32, 32)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'samples.png'
            layout = digit_grid(images, predictions, path, columns=2)
            canvas = np.asarray(Image.open(path))
            for digit, row in enumerate(layout['rows']):
                indices = torch.nonzero(predictions == digit, as_tuple=True)[0].tolist()
                self.assertEqual(row['digit'], digit)
                self.assertEqual(row['indices'], indices[:2])
                self.assertEqual(row['available'], len(indices))
                self.assertEqual(row['missing'], max(0, 2-len(indices)))
                for column, index in enumerate(row['indices']):
                    value = round(float((images[index, 0, 0, 0]+1)*127.5))
                    np.testing.assert_array_equal(canvas[24+digit*36+5, 30+column*36+5], [value]*3)
                if len(indices) < 2:
                    np.testing.assert_array_equal(canvas[24+digit*36+5, 30+36+5], [221]*3)
            self.assertTrue(path.with_suffix('.json').exists())

    def test_invalid_labels_rejected(self):
        with self.assertRaises(ValueError):
            digit_grid(torch.zeros(1, 1, 32, 32), torch.tensor([10]), '/unused.png')


class MigrationTests(unittest.TestCase):
    def test_only_verified_exact_source_pair_is_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            c = replace(Config(), run_dir=d)
            record = dict(verified=False, config_hash=c.digest,
                          source_pairs=[dict(old='before', new='after')])
            path = Path(d)/'layout_migration.json'
            atomic_json(path, record)
            self.assertFalse(source_compatible('before', 'after', c))
            record['verified'] = True
            atomic_json(path, record)
            self.assertTrue(source_compatible('before', 'after', c))
            self.assertFalse(source_compatible('before', 'changed-again', c))
            self.assertFalse(source_compatible('before', 'after', replace(c, seed=1)))
            self.assertFalse(signatures_compatible(
                dict(source_hash='before', dataset_hash='a'),
                dict(source_hash='after', dataset_hash='b'), c))


if __name__ == '__main__':
    unittest.main()
