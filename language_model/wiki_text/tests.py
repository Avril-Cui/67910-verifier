import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from .common import check_data, config, digest, generation_count, pool_indices, real_rows, required_rows, source_hash, write
from .experiment import completed, cv_tasks, final_tasks, select
from .model import sample, token_losses
from .prepare import article_groups, articles, blocks

CONFIG = Path(__file__).with_name('config.json')


class ProtocolTests(unittest.TestCase):
    def test_short_cv_selects_at_five_and_final_histories_require_ten(self):
        c = config(CONFIG.with_name('config_reset_cv5.json'))
        tasks = cv_tasks(c)
        self.assertEqual(len(tasks), 12)
        self.assertEqual({t['strength'] for t in tasks}, {0.5, 1, 3, 5})
        self.assertEqual(required_rows(c, 'cv'), 12000)
        self.assertEqual(required_rows(c, 'test'), 22000)
        self.assertEqual(generation_count(c, 'cv'), 5)
        self.assertEqual(generation_count(c, 'test'), 10)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def save(task, rounds):
                info = dict(config=c, task=task, data={'fixture': True})
                signature = digest(dict(**info, code=source_hash()))
                write(root / task['id'] / 'run.json', dict(**info, signature=signature))
                loss = 2 if task['strength'] == 3 else 3
                history = [dict(generation=n, nll=loss) for n in range(rounds + 1)]
                write(root / task['id'] / 'done.json', dict(task=task, signature=signature, history=history))
            for task in tasks:
                save(task, 5)
            result = select(c, tasks, root)
            self.assertEqual(result['strength'], 3)
            self.assertEqual(result['criterion'], 'Mean held-out NLL at generation 5')
            self.assertEqual(result['selection_generations'], 5)
            self.assertEqual(result['final_generations'], 10)
            task = final_tasks(c, result['strength'])[1]
            save(task, 5)
            with self.assertRaisesRegex(ValueError, 'Incomplete generations'):
                completed(c, task, root)
            save(task, 10)
            history, _ = completed(c, task, root)
            self.assertEqual(len(history), 11)

    def test_ten_generation_preflight_checks_every_fold_before_submission(self):
        c = config(CONFIG.with_name('config_reset_cv10.json'))
        c.update(sequences=4, fresh_sequences=2, length=3, eval_sequences=2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write(root / 'model/config.json', {})
            keys = ('model', 'dataset', 'dataset_config', 'length', 'folds',
                    'calibration_fraction', 'split_seed')
            write(root / 'manifest.json', {k: c[k] for k in keys})
            groups = np.r_[np.repeat(np.arange(3), 22), [-1] * 44]
            np.save(root / 'groups.npy', groups)
            np.save(root / 'train.npy', np.ones((len(groups), 4), dtype=np.int32))
            np.save(root / 'test.npy', np.ones((2, 4), dtype=np.int32))
            check_data(c, root)
            groups[0] = -1
            np.save(root / 'groups.npy', groups)
            with self.assertRaisesRegex(ValueError, 'CV fold 1 needs 44 real rows'):
                check_data(c, root)
            c['generations'] = 8
            check_data(c, root)

    def test_reset_runner_uses_pretrained_for_both_methods_and_previous_for_anchor(self):
        from .run import run
        c = config(Path(__file__).with_name('config_reset.json'))
        c.update(generations=2, cv_generations=1, sequences=4, fresh_sequences=2, length=3, eval_sequences=2)

        class Model:
            def __init__(self, path):
                self.path, self.frozen = Path(path), False
            def eval(self):
                return self
            def requires_grad_(self, enabled):
                self.frozen = not enabled
                return self
            def save_pretrained(self, path, **kwargs):
                path.mkdir()

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'data'
            data.mkdir()
            np.save(data / 'train.npy', np.ones((22, 4), dtype=np.int32))
            np.save(data / 'groups.npy', np.array([1] * 8 + [0] * 2 + [-1] * 12))
            np.save(data / 'test.npy', np.ones((2, 4), dtype=np.int32))
            keys = ('model', 'dataset', 'dataset_config', 'length', 'folds',
                    'calibration_fraction', 'split_seed')
            write(data / 'manifest.json', dict(**{k: c[k] for k in keys}, files={}, bos=2))
            for stage, rounds in (('cv', 1), ('test', 2)):
                for strength in (0.0, 1.0):
                    out = Path(directory) / f'{stage}_{strength}'
                    task = dict(id='pilot', stage=stage, fold=0, seed=1100, method='mixed', strength=strength)
                    with patch('language_model.run.load_model', side_effect=lambda p, d: Model(p)) as load, \
                         patch('language_model.run.fit', return_value=True) as fit, \
                         patch('language_model.run.evaluate', return_value=3.0), \
                         patch('language_model.run.sample', return_value=np.ones((2, 4), dtype=np.int32)) as generate, \
                         patch('language_model.run.importlib.metadata.version', return_value='test'), \
                         patch('language_model.run.signal.signal'), \
                         patch('builtins.print'), \
                         patch('torch.cuda.is_available', return_value=False):
                        self.assertTrue(run(c, data, out, task, 3600, allow_cpu=True))
                    expected_paths = [data / 'model']
                    for n in range(rounds):
                        expected_paths.extend([out / f'g{n:02d}/model', data / 'model'])
                    self.assertEqual([call.args[0] for call in load.call_args_list], expected_paths)
                    self.assertEqual(fit.call_count, rounds + 1)
                    for n, call in enumerate(fit.call_args_list):
                        self.assertEqual(call.args[0].path, data / 'model')
                        self.assertEqual(call.args[3], strength if n else 0)
                        self.assertEqual(call.args[6], 5)
                        if n and strength:
                            self.assertTrue(call.args[1].frozen)
                            self.assertEqual(call.args[1].path, out / f'g{n - 1:02d}/model')
                        else:
                            self.assertIsNone(call.args[1])
                    self.assertEqual(generate.call_count, rounds)

    def test_sampling_keeps_bos_visible_and_resumes_completed_corpus(self):
        class Model:
            config = SimpleNamespace(pad_token_id=1)
            generation_config = SimpleNamespace(eos_token_id=2)
            calls = 0
            def eval(self):
                return self
            def generate(self, inputs, attention_mask, generation_config):
                self.calls += 1
                torch.testing.assert_close(attention_mask, torch.ones_like(inputs))
                assert generation_config.pad_token_id == 1 and generation_config.bos_token_id == 2
                assert generation_config.eos_token_id is None
                assert generation_config.top_k == 0 and generation_config.top_p == 1
                return torch.cat([inputs, torch.ones((len(inputs), 3), dtype=torch.long)], dim=1)
        model = Model()
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict('sys.modules', {'transformers': SimpleNamespace(GenerationConfig=SimpleNamespace)}):
            c, device = dict(length=3, generation_batch=2), torch.device('cpu')
            rows = sample(model, 4, c, 1100, 2, Path(directory), device, lambda: False)
            self.assertEqual(model.calls, 2)
            np.testing.assert_array_equal(rows[:, 0], [2] * 4)
            np.testing.assert_array_equal(rows[:, 1:], np.ones((4, 3)))
            resumed = sample(model, 4, c, 1100, 2, Path(directory), device, lambda: False)
            self.assertEqual(model.calls, 2)
            np.testing.assert_array_equal(rows, resumed)

    def test_pilot_plan_has_only_two_tasks_and_cannot_select_or_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            command = [sys.executable, '-m', 'language_model.experiment', 'pilot',
                       '--config', str(CONFIG.with_name('config_reset.json')), '--out', directory]
            subprocess.run(command, check=True, capture_output=True)
            path = Path(directory) / 'cv_tasks.json'
            import json
            saved = json.loads(path.read_text())
            self.assertEqual(saved['scope'], 'pilot')
            self.assertEqual([(t['id'], t['strength'], t['fold']) for t in saved['tasks']],
                             [('cv_f0_l00', 0.0, 0), ('cv_f0_l01', 1.0, 0)])
            subprocess.run(command, check=True, capture_output=True)
            for action in ('select', 'plan'):
                other = command.copy()
                other[3] = action
                result = subprocess.run(other, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('two-run pilot' if action == 'select' else 'different task list', result.stderr)
            self.assertEqual(saved, json.loads(path.read_text()))

    def test_article_boundaries(self):
        docs = list(articles([' = First = ', 'one', ' = = Section = = ', 'two', ' = Second = ', 'three']))
        self.assertEqual(len(docs), 2)
        self.assertIn('Section', docs[0])
        self.assertNotIn('Second', docs[0])

    def test_full_blocks_and_targets(self):
        class Tokenizer:
            bos_token_id, eos_token_id = 9, 8
            def encode(self, text, add_special_tokens=False):
                return list(range(7))
        rows = blocks('text', Tokenizer(), 4)
        np.testing.assert_array_equal(rows, [[9, 0, 1, 2, 3], [9, 4, 5, 6, 8]])

    def test_article_folds_and_final_pool_are_disjoint(self):
        c = config(CONFIG)
        group = article_groups(100, c)
        with tempfile.TemporaryDirectory() as directory:
            np.save(Path(directory) / 'groups.npy', np.repeat(group, 3))
            final, _ = pool_indices(directory, 'test', None)
            for fold in range(c['folds']):
                train, validation = pool_indices(directory, 'cv', fold)
                self.assertFalse(set(train // 3) & set(validation // 3))
                self.assertFalse(set(final // 3) & set(train // 3))
                self.assertFalse(set(final // 3) & set(validation // 3))

    def test_paired_unique_arrivals(self):
        c = config(CONFIG)
        pool = np.arange(c['sequences'] * (c['generations'] + 1))
        seen = set()
        for n in range(c['generations'] + 1):
            real = real_rows(pool, c, 12, n, 'mixed')
            fresh = real_rows(pool, c, 12, n, 'fresh_only')
            self.assertTrue(set(real) <= set(fresh))
            self.assertFalse(set(fresh) & seen)
            seen.update(fresh)
            self.assertEqual(len(real), c['sequences'] if n == 0 else c['fresh_sequences'])

    def test_ce_kl_matches_soft_target_and_teacher_is_detached(self):
        torch.manual_seed(1)
        student = torch.randn(2, 3, 5, requires_grad=True)
        teacher = torch.randn(2, 3, 5, requires_grad=True)
        targets = torch.randint(0, 5, (2, 3))
        ce, kl = token_losses(student, targets, teacher)
        strength = 3.0
        gradient = torch.autograd.grad(ce + strength * kl, student, retain_graph=True)[0]
        soft = (F.one_hot(targets, 5) + strength * teacher.detach().softmax(-1)) / (1 + strength)
        other = -(soft * student.log_softmax(-1)).sum(-1).mean() * (1 + strength)
        torch.testing.assert_close(gradient, torch.autograd.grad(other, student)[0])
        self.assertIsNone(torch.autograd.grad(ce + kl, teacher, allow_unused=True)[0])
        self.assertAlmostEqual(token_losses(student, targets, student.detach())[1].item(), 0.0, places=6)

    def test_selection_requires_complete_folds_and_uses_validation_mean(self):
        c = config(CONFIG)
        c['generations'] = 10
        c['lambdas'] = [0.0, 1.0]
        tasks = cv_tasks(c)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                select(c, tasks, root)
            for task in tasks:
                loss = (3 if task['strength'] == 0 else 2) + task['fold'] * .1
                info = dict(config=c, task=task, data={})
                signature = digest(dict(**info, code=source_hash()))
                write(root / task['id'] / 'run.json', dict(**info, signature=signature))
                history = [dict(generation=n, nll=1 if task['strength'] == 0 else 5)
                           for n in range(c['generations'])]
                history.append(dict(generation=c['generations'], nll=loss))
                write(root / task['id'] / 'done.json', dict(signature=signature, task=task, history=history))
            result = select(c, tasks, root)
            self.assertEqual(result['strength'], 1.0)
            self.assertEqual(result['criterion'], 'Mean held-out NLL at generation 10')
            for incomplete in (tasks[:-1], tasks + [tasks[0]]):
                with self.assertRaisesRegex(ValueError, 'exactly once'):
                    select(c, incomplete, root)


if __name__ == '__main__':
    unittest.main()
