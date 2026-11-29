"""CPU correctness and integration checks; no cluster access or downloaded dataset required."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from . import adaptive_experiment as experiment
from .adaptive_anchor import (assign_contexts, control_weights, gate_statistics, score_evidence, story_folds)
from .common import digest, file_hash, read, write
from .model import GPT, atomic_save, evaluate, fit, seed_all, token_losses
from .tests import fixture, tiny_config

CPU = torch.device('cpu')


def settings():
    s = read(Path(__file__).with_name('config_adaptive_probe.json'))
    s.update(sources=[dict(run='source', seed=3100)], source_variant='wmgrow', source_generation=6,
             final_epochs=2, pilot_epochs=1, groups=2, cluster_tokens=16, cluster_iterations=2,
             min_stories_per_fold=2, min_tokens_per_fold=2)
    s['optimizer'].update(warmup_steps=1)
    return s


def planned_fixture(root):
    """Exercise the real planner with a tiny source checkpoint and complete two-point curve."""
    c, s = tiny_config(), settings()
    c.update(stories=8, generations=6, sweep_sizes=[8, 16])
    data, pool, sweep, out = (root / name for name in ('data', 'pool', 'sweep', 'out'))
    manifest = fixture(data, c, count=48)
    source = pool / 'source'
    write(source / 'config.json', c)
    write(source / 'tasks.json', dict(data_signature=digest(manifest)))
    start = source / 'wmgrow_s3100/g06'
    start.mkdir(parents=True)
    seed_all(17)
    model = GPT(c)
    # Nonempty Adam moments test actual carry-over, not just an empty optimizer state.
    rows, lengths = experiment.load_pair(data, 'train')
    fit(model, None, rows[:8], lengths[:8], 0, c, 17, start / 'training.pt', CPU, lambda: False,
        1, lambda m: {}, optim=s['optimizer'], optimizer_out=start / 'optimizer.pt')
    atomic_save(start / 'model.pt', model.state_dict())
    pair = experiment.load_pair(data, 'test')
    nll = evaluate(model, *pair, c, CPU)
    write(start / 'metrics.json', dict(generation=6, checkpoint_hash=file_hash(start / 'model.pt'),
                                      test_nll=nll, validation_nll=nll))
    write(sweep / 'config.json', c)
    write(sweep / 'tasks.json', dict(tasks=[dict(id=f'm{m}', size=m) for m in c['sweep_sizes']]))
    for m, value in ((8, nll + 1), (16, nll - 1)):
        write(sweep / f'm{m}/fit/metrics.json', dict(test_nll=value, validation_nll=value,
                                                  best_epoch=1, hit_max_epochs=False))
    experiment.plan(s, pool, data, sweep, out)
    return c, s, out


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_weighted_kl_gradient_padding_and_denominator(self):
        seed_all(11)
        logits = torch.randn(2, 3, 7, requires_grad=True)
        teacher = torch.randn_like(logits, requires_grad=True)
        targets = torch.tensor([[1, 2, 3], [4, 5, 6]])
        mask = torch.tensor([[True, True, False], [True, False, False]])
        weights = torch.tensor([[.25, 1, 100], [.5, 100, 100]], requires_grad=True)
        for temperature in (1., 2.):
            ce, kl = token_losses(logits, targets, mask, teacher, temperature, weights)
            raw_ce, raw_kl = token_losses(logits, targets, mask, teacher, temperature)
            self.assertEqual(ce.item(), raw_ce.item())
            p = F.log_softmax(logits[mask] / temperature, -1)
            q = F.log_softmax(teacher.detach()[mask] / temperature, -1)
            manual = temperature**2 * ((q.exp() * (q-p)).sum(-1) * weights.detach()[mask]).sum()
            torch.testing.assert_close(kl, manual)
            expected = torch.autograd.grad(manual / mask.sum(), logits, retain_graph=True)[0]
            actual = torch.autograd.grad(kl / mask.sum(), logits, retain_graph=True)[0]
            torch.testing.assert_close(actual, expected)
            self.assertEqual(actual[~mask].abs().sum().item(), 0)
            uniform = torch.full(mask.shape, .25)
            self.assertAlmostEqual(token_losses(logits, targets, mask, teacher, temperature, uniform)[1].item(),
                                   .25 * raw_kl.item(), places=6)
            unused = torch.autograd.grad(kl, (teacher, weights), allow_unused=True, retain_graph=True)
            self.assertEqual(unused, (None, None))

    def test_weighted_exact_copy_is_stationary(self):
        seed_all(12)
        x = torch.randn(2, 3, 7, requires_grad=True)
        mask = torch.ones(2, 3, dtype=torch.bool)
        _, kl = token_losses(x, torch.zeros(2, 3, dtype=torch.long), mask, x.detach(),
                             kl_weights=torch.rand(2, 3))
        self.assertEqual(kl.item(), 0)
        self.assertLess(torch.autograd.grad(kl, x)[0].abs().max().item(), 1e-7)

    def test_features_and_groups_use_only_causal_prefix(self):
        c = tiny_config()
        seed_all(3)
        model = GPT(c).eval()
        ids = torch.tensor([[1, 4, 5, 2]])
        h = model(ids, features_only=True)
        torch.testing.assert_close(model(ids)[..., 2:], F.linear(h, model.tokens.weight)[..., 2:])
        changed = ids.clone()
        changed[:, 2:] = torch.tensor([9, 10])
        torch.testing.assert_close(h[:, :2], model(changed, features_only=True)[:, :2])
        rows = np.array([[1, 4, 5, 2, 0], [1, 4, 9, 10, 0]], dtype=np.uint16)
        lengths = np.array([3, 3])
        centers = F.normalize(h[0, :2].detach(), dim=-1).numpy()
        groups = assign_contexts(model, rows, lengths, centers, c, CPU, lambda: False)
        np.testing.assert_array_equal(groups[0, :2], groups[1, :2])
        self.assertTrue((groups[:, 3:] == -1).all())
        sums, counts = score_evidence(model, model, rows, lengths, groups, 2, c, CPU, lambda: False)
        self.assertEqual(sums.sum(), 0)
        np.testing.assert_array_equal(counts.sum(1), lengths)

    def test_gates_require_both_folds_support_and_reliable_gain(self):
        s = settings()
        folds = np.array([0]*4 + [1]*4)
        counts = np.full((8, 5), 10)
        sums = counts.astype(float) * .1
        sums[folds == 1, 1] = -1       # disagreement: do not relax
        counts[4:, 2] = 0             # no support in second fold
        sums[4:, 2] = 0
        sums[:, 3] = np.tile([-10, 11], 4)  # positive mean but high story-level noise
        sums[:, 4] = 0
        weights, table = gate_statistics(sums, counts, folds, s)
        self.assertGreaterEqual(weights[0], s['weight_floor'])
        self.assertLess(weights[0], .3)
        np.testing.assert_array_equal(weights[1:], np.ones(4))
        self.assertIsNone(table[2]['folds'][1]['lower_bound'])
        self.assertEqual(table[0]['folds'][0]['story_cluster_se'], 0)

    def test_controls_match_weight_histogram_and_ignore_padding(self):
        train = np.array([[0, 1, -1], [1, 2, 0]])
        extra = np.array([[2, 0, -1]])
        variants, mean = control_weights(train, extra, np.array([.25, .5, 1]), 8)
        all_values = []
        for i, groups in enumerate((train, extra)):
            mask = groups >= 0
            a, b = variants['adaptive'][i], variants['shuffled'][i]
            np.testing.assert_array_equal(np.sort(a[mask]), np.sort(b[mask]))
            np.testing.assert_allclose(variants['uniform'][i][mask], mean)
            for arm in variants.values():
                self.assertTrue((arm[i][~mask] == 0).all())
            all_values.extend(a[mask])
        self.assertAlmostEqual(mean, np.mean(all_values), places=7)
        folds = story_folds(19, 7)
        self.assertLessEqual(abs(np.sum(folds == 0) - np.sum(folds == 1)), 1)
        np.testing.assert_array_equal(folds, story_folds(19, 7))

    def test_weighted_fit_resume_matches_uninterrupted(self):
        c = tiny_config()
        rows = np.tile([1, 4, 5, 2, 0], (4, 1)).astype(np.uint16)
        lengths = np.full(4, 3)
        weights = (np.tile([.25, 1, .5, 0], (4, 1)), np.tile([.5, .25, 1, 0], (4, 1)))
        with tempfile.TemporaryDirectory() as tmp:
            seed_all(9)
            teacher = GPT(c).eval()
            states = []
            for name, interrupt in (('full', False), ('resume', True)):
                seed_all(23)
                student = copy.deepcopy(teacher).requires_grad_(True)
                path = Path(tmp) / (name + '.pt')
                args = (student, teacher, rows, lengths, 2., c, 5, path, CPU)
                kwargs = dict(epochs=2, monitor=lambda m: {}, anchor=(rows, lengths),
                              optim=settings()['optimizer'], kl_weights=weights)
                ok, _ = fit(*args, stop=lambda: interrupt, **kwargs)
                if interrupt:
                    self.assertFalse(ok)
                    torch.rand(100)  # resume must restore its own stream
                    ok, _ = fit(*args, stop=lambda: False, **kwargs)
                self.assertTrue(ok)
                states.append(copy.deepcopy(student.state_dict()))
            for key in states[0]:
                self.assertTrue(torch.equal(states[0][key], states[1][key]), key)

    def test_pipeline_plan_crossfit_all_arms_resume_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, s, out = planned_fixture(Path(tmp))
            p = experiment.inputs(out)
            self.assertTrue((out / 'code/language_model/tinystory_v2/adaptive_experiment.py').exists())
            # Gate preparation is forbidden from using the evaluation helper or validation/test labels.
            with patch.object(experiment, 'evaluate', side_effect=AssertionError('Evaluation leakage')):
                self.assertTrue(experiment.run_task(out, 0, CPU, lambda: False))
            prep = out / 's3100/prepare'
            self.assertEqual(read(prep / 'data_ready.json')['fresh_start'], 32)
            order = np.random.default_rng(3100).permutation(48)
            self.assertEqual(read(prep / 'data_ready.json')['fresh_indices_digest'], digest(order[32:36].tolist()))
            for fold in (0, 1):
                record = read(prep / f'pilot{fold}/done.json')
                self.assertFalse(set(record['train_indices']) & set(record['held_indices']))
                self.assertEqual(set(record['train_indices']) | set(record['held_indices']), set(range(8)))
            gate = read(prep / 'gate.json')
            self.assertEqual(gate['strength'], 4.5)
            self.assertGreaterEqual(gate['compute_epochs'] * gate['final_context_tokens_per_epoch'],
                                    s['final_epochs'] * gate['final_context_tokens_per_epoch'] + gate['pilot_student_tokens'])
            for i in range(1, len(p['tasks'])):
                self.assertTrue(experiment.run_task(out, i, CPU, lambda: False))
            # Completed tasks are idempotent and do not retrain.
            with patch.object(experiment, 'train_arm', side_effect=AssertionError('Retrained')):
                self.assertTrue(experiment.run_task(out, 1, CPU, lambda: False))
            experiment.report(out)
            summary = read(out / 'summary.json')
            self.assertEqual(summary['pending'], [])
            records = {r['arm']: r for r in summary['records']}
            self.assertTrue(records['baseline']['carry_optimizer'])
            self.assertFalse(records['copy']['carry_optimizer'])
            self.assertLess(abs(records['copy']['test_nll'] - records['copy']['initial_test_nll']), .001)
            self.assertLess(abs(records['copy']['test_kl_to_previous']), 1e-5)
            self.assertEqual(records['baseline']['student_tokens'], records['adaptive']['student_tokens'])
            # Reject accidental edits to frozen plans and gates instead of silently mixing experiments.
            changed = copy.deepcopy(p)
            changed['settings']['final_epochs'] += 1
            write(out / 'plan.json', changed)
            with self.assertRaisesRegex(ValueError, 'Frozen plan changed'):
                experiment.inputs(out)
            write(out / 'plan.json', p)
            with (prep / 'adaptive_train_weights.npy').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaisesRegex(ValueError, 'Prepared paired data/gates changed'):
                experiment.train_arm(out, p, p['sources'][0], 'adaptive', CPU, lambda: False)

    def test_submission_dependency_and_no_duplicate_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = planned_fixture(Path(tmp))
            with patch.object(experiment.subprocess, 'run', side_effect=[
                    SimpleNamespace(stdout='101\n'), SimpleNamespace(stdout='102\n')]) as command:
                experiment.submit(out, 2)
            calls = [call.args[0] for call in command.call_args_list]
            self.assertIn('--array=0%2', calls[0])
            self.assertIn('--dependency=afterok:101', calls[1])
            self.assertIn('--array=1,2,3,4,5,6%2', calls[1])
            with patch.object(experiment.subprocess, 'run', return_value=SimpleNamespace(
                    returncode=0, stdout='101_0\n', stderr='')) as command:
                experiment.submit(out, 2)
                self.assertEqual(command.call_count, 1)
            (out / 's3100/prepare').mkdir()
            write(out / 's3100/prepare/done.json', {})
            with patch.object(experiment.subprocess, 'run', side_effect=[
                    SimpleNamespace(returncode=0, stdout='', stderr=''),
                    SimpleNamespace(returncode=0, stdout='', stderr=''),
                    SimpleNamespace(stdout='103\n')]) as command:
                experiment.submit(out, 2)
            final_command = command.call_args_list[-1].args[0]
            self.assertFalse(any(x.startswith('--dependency') for x in final_command))


if __name__ == '__main__':
    unittest.main()
