import argparse
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import workflow as w


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.base = w.config(w.PROJECT / 'language_model/config_reset_cv5.json')
        self.base.update(sequences=4, fresh_sequences=2, length=3, eval_sequences=2)
        self.base_out, self.data, self.out = (self.root / name for name in ('base', 'data', 'followup'))
        w.write(self.root / 'base.json', self.base)
        w.write(self.base_out / 'cv_tasks.json', dict(config_hash=w.digest(self.base),
                 source_hash=w.source_hash(), tasks=w.cv_tasks(self.base)))
        w.write(self.data / 'model/config.json', {})
        keys = ('model', 'dataset', 'dataset_config', 'length', 'folds', 'calibration_fraction', 'split_seed')
        w.write(self.data / 'manifest.json', {key: self.base[key] for key in keys})
        groups = np.r_[np.repeat(np.arange(3), 12), [-1] * 52]
        np.save(self.data / 'groups.npy', groups)
        np.save(self.data / 'train.npy', np.ones((len(groups), 4), dtype=np.int32))
        np.save(self.data / 'test.npy', np.ones((2, 4), dtype=np.int32))
        self.args = argparse.Namespace(base_config=str(self.root / 'base.json'),
                  base_out=str(self.base_out), data=str(self.data), out=str(self.out), after='27072799')
        self.alive, self.calls = {'27072799'}, []
        self.real_submit = w.submit
        def fake_submit(state, script, dependency=None, phase=None, indices=None):
            job = str(900000 + len(self.calls))
            self.calls.append(dict(job=job, script=script, dependency=dependency, phase=phase, indices=indices))
            self.alive.add(job)
            state['jobs'].append(dict(job=job, phase=phase or 'controller', indices=indices))
            return job
        for target, value in [('submit', fake_submit), ('active', lambda job: job in self.alive),
                              ('render', lambda *a, **kw: None), ('plot', lambda *a, **kw: None)]:
            hook = patch.object(w, target, side_effect=value)
            hook.start()
            self.addCleanup(hook.stop)
        self.before = w.source_hash()
        w.setup(self.args)
        self.state_path = self.out / 'workflow.json'

    def fill(self, name, skip=()):
        state = w.read(self.state_path)
        c, root, tasks = w.phase_inputs(state, name)
        for index, task in enumerate(tasks):
            if index in skip:
                continue
            info = dict(config=c, task=task, data={'fixture': True})
            signature = w.digest(dict(**info, code=w.source_hash()))
            loss = {0: 3.5, .5: 3.35, 1: 3.30, 3: 3.22, 5: 3.20, 10: 3.18, 15: 3.19}[task['strength']]
            history = [dict(generation=n, nll=loss + task.get('fold', 0) * .001)
                       for n in range(w.generation_count(c, task['stage']) + 1)]
            w.write(root / task['id'] / 'run.json', dict(**info, signature=signature))
            w.write(root / task['id'] / 'done.json', dict(signature=signature, task=task, history=history))

    def advance(self):
        state = w.read(self.state_path)
        self.alive.discard(state.get('active_array'))
        self.alive.discard(state.get('controller'))
        with patch.dict(os.environ, {'SLURM_JOB_ID': state['controller']}):
            w.advance(self.state_path)

    def test_chain_reuses_existing_cv_retries_only_missing_and_finishes_at_twelve(self):
        self.assertEqual(self.calls[0]['dependency'], '27072799')
        self.fill('base')
        self.advance()
        self.assertEqual(self.calls[-2]['phase'], 'extra')
        self.assertEqual(self.calls[-2]['indices'], list(range(6)))
        self.assertEqual(self.calls[-1]['dependency'], self.calls[-2]['job'])
        self.fill('extra', skip=(5,))
        self.advance()
        self.assertEqual(self.calls[-2]['phase'], 'extra')
        self.assertEqual(self.calls[-2]['indices'], [5])
        self.fill('extra')
        self.advance()
        state = w.read(self.state_path)
        selection = w.read(self.out / 'selection.json')
        self.assertEqual(selection['strength'], 10)
        self.assertEqual(len(selection['scores']), 6)
        self.assertEqual(selection['selection_generations'], 5)
        self.assertEqual(selection['final_generations'], 12)
        self.assertEqual(self.calls[-2]['phase'], 'final')
        c, _, tasks = w.phase_inputs(state, 'final')
        self.assertEqual(c['generations'], 12)
        self.assertEqual(len(tasks), 15)
        self.fill('final')
        self.advance()
        self.assertEqual(w.read(self.state_path)['status'], 'complete')
        self.assertEqual(w.read(self.out / 'FINISHED.json')['selected_lambda'], 10)
        self.assertEqual(w.source_hash(), self.before)

    def test_duplicate_setup_does_not_submit_duplicate_controller(self):
        count = len(self.calls)
        w.setup(self.args)
        self.assertEqual(len(self.calls), count)

    def test_incomplete_original_array_resumes_only_missing_old_index(self):
        self.fill('base', skip=(11,))
        self.advance()
        self.assertEqual(self.calls[-2]['phase'], 'base')
        self.assertEqual(self.calls[-2]['indices'], [11])
        self.assertFalse((self.out / 'selection.json').exists())

    def test_retry_cap_stops_failure_without_inventing_scores(self):
        for _ in range(3):
            self.advance()
        count = len(self.calls)
        with self.assertRaisesRegex(RuntimeError, 'after three allocations'):
            self.advance()
        self.assertEqual(len(self.calls), count)
        self.assertEqual(w.read(self.state_path)['status'], 'failed')
        self.assertFalse((self.out / 'selection.json').exists())

    def test_worker_submission_uses_frozen_code_and_phase_specific_inputs(self):
        state = w.read(self.state_path)
        with patch.object(w.subprocess, 'run', return_value=SimpleNamespace(
                returncode=0, stdout='999999;cluster\n', stderr='')) as call:
            self.real_submit(state, 'language_model/engaging/run.sbatch', phase='extra', indices=[0, 5])
        args, env = call.call_args.args[0], call.call_args.kwargs['env']
        self.assertIn('--array=0,5%2', args)
        self.assertIn('--account=mit_general', args)
        self.assertIn(f'--chdir={state["code"]}', args)
        self.assertEqual(env['LM_OUT'], str((self.out / 'extra_cv').resolve()))
        self.assertEqual(env['LM_CONFIG'], str((self.out / 'extra_cv/config.json').resolve()))
        self.assertEqual(env['LM_TASKS'], str((self.out / 'extra_cv/cv_tasks.json').resolve()))

    def test_selection_rejects_incompatible_cv_training_settings(self):
        self.fill('base')
        self.fill('extra')
        state = w.read(self.state_path)
        extra = w.config(state['phases']['extra']['config'])
        extra['epochs'] = 6
        w.write(state['phases']['extra']['config'], extra)
        w.write(self.out / 'extra_cv/cv_tasks.json', dict(config_hash=w.digest(extra),
                source_hash=w.source_hash(), tasks=w.cv_tasks(extra)))
        with self.assertRaisesRegex(ValueError, 'differ in training settings'):
            w.choose(state)
        self.assertFalse((self.out / 'final/test_tasks.json').exists())


if __name__ == '__main__':
    unittest.main()
