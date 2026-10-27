import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .common import config, digest, pool_indices, real_rows, source_hash, write
from .experiment import cv_tasks, select
from .model import token_losses
from .prepare import article_groups, articles, blocks

CONFIG = Path(__file__).with_name('config.json')


class ProtocolTests(unittest.TestCase):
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
                history = [dict(generation=n, nll=loss) for n in range(c['generations'] + 1)]
                write(root / task['id'] / 'done.json', dict(signature=signature, task=task, history=history))
            self.assertEqual(select(c, tasks, root)['strength'], 1.0)


if __name__ == '__main__':
    unittest.main()
