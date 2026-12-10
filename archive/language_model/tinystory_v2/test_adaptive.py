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
from .adaptive_anchor import (assign_contexts, control_weights, debiased_gate_statistics, gate_statistics,
                              score_evidence, story_folds, threeway_gate_statistics)
from .common import digest, file_hash, read, write
from .model import GPT, atomic_save, evaluate, fit, seed_all, token_losses
from .tests import fixture, tiny_config

CPU = torch.device('cpu')
THREEWAY = dict(gate_method='threeway', reference_factor=2, pilot_strength_factor=.5, weight_floor=.5,
                strong_pilot_strength_factor=2,
                arms=['baseline', 'fixed_weak', 'fixed_strong', 'adaptive', 'uniform', 'shuffled', 'compute', 'copy'])


def settings():
    s = read(Path(__file__).with_name('config_adaptive_probe.json'))
    s.update(sources=[dict(run='source', seed=3100)], source_variant='wmgrow', source_generation=6,
             final_epochs=2, pilot_epochs=1, groups=2, cluster_tokens=16, cluster_iterations=2,
             min_stories_per_fold=2, min_tokens_per_fold=2)
    s['optimizer'].update(warmup_steps=1)
    return s


def planned_fixture(root, overrides=None):
    """Exercise the real planner with a tiny source checkpoint and complete two-point curve."""
    c, s = tiny_config(), settings()
    s.update(overrides or {})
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

    def test_mixture_correction_recovers_gain_hidden_by_synthetic_targets(self):
        s = settings()
        folds = np.tile([0, 1], 100)
        counts = np.full((200, 1), 10)
        # Real gain +.04; synthetic gain -.06; equal lengths => mixed gain -.01.
        sums = counts * -.01
        qc = np.full((2, 200, 1), 10)
        qs = qc * -.06
        original, _ = gate_statistics(sums, counts, folds, s)
        weights, stats = debiased_gate_statistics(sums, counts, folds, qs, qc, .5, s)
        self.assertEqual(original[0], 1.)
        self.assertLess(weights[0], 1.)
        self.assertAlmostEqual(stats[0]['folds'][0]['mean_gain'], .04)
        # No useful real update => no forced relaxation.
        harmful, _ = debiased_gate_statistics(counts * -.04, counts, folds, qs, qc, .5, s)
        self.assertEqual(harmful[0], 1.)
        # Reference uncertainty must enter SE, even if mixed scores have no variance.
        noisy = qs + np.tile([-100., 100.], 100)[None, :, None]
        cautious, _ = debiased_gate_statistics(sums, counts, folds, noisy, qc, .5, s)
        self.assertEqual(cautious[0], 1.)

    def test_stronger_anchor_full_pipeline_without_pilots(self):
        factors = dict(baseline=1., strong1p5=1.5, strong2=2., strong4=4.)
        with tempfile.TemporaryDirectory() as tmp:
            c, s, out = planned_fixture(Path(tmp), dict(gate_method='strength_sweep',
                                                       arms=list(factors), strength_factors=factors))
            with patch.object(experiment, 'cluster_contexts', side_effect=AssertionError('Unexpected clusters')), \
                 patch.object(experiment, 'fit', side_effect=AssertionError('Unexpected pilot')):
                self.assertTrue(experiment.run_task(out, 0, CPU, lambda: False))
            prep = out / 's3100/prepare'
            self.assertFalse((prep / 'folds.npy').exists())
            self.assertEqual(read(prep / 'gate.json')['pilot_student_tokens'], 0)
            captured = []
            original = experiment.fit
            def recording(*args, **kwargs):
                captured.append(dict(strength=args[4], rng=torch.get_rng_state().clone(),
                                     rows=np.array(args[2]), lengths=np.array(args[3]),
                                     anchor=np.array(kwargs['anchor'][0]),
                                     model=copy.deepcopy(args[0].state_dict()),
                                     optim=copy.deepcopy(kwargs['optimizer_state'])))
                self.assertIsNone(kwargs['kl_weights'])
                return original(*args, **kwargs)
            with patch.object(experiment, 'fit', recording):
                for i in range(1, 5):
                    self.assertTrue(experiment.run_task(out, i, CPU, lambda: False))
            self.assertEqual([x['strength'] for x in captured], [4.5, 6.75, 9., 18.])
            a = captured[0]
            for b in captured[1:]:
                np.testing.assert_array_equal(a['rows'], b['rows'])
                np.testing.assert_array_equal(a['lengths'], b['lengths'])
                np.testing.assert_array_equal(a['anchor'], b['anchor'])
                self.assertTrue(torch.equal(a['rng'], b['rng']))
                for key in a['model']:
                    torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
                for key, state in a['optim']['state'].items():
                    for name in state:
                        torch.testing.assert_close(state[name], b['optim']['state'][key][name], rtol=0, atol=0)
            experiment.report(out)
            summary = read(out / 'summary.json')
            self.assertEqual(summary['pending'], [])
            self.assertEqual([r['strength'] for r in summary['records']], [4.5, 6.75, 9., 18.])
            self.assertEqual(len({r['student_tokens'] for r in summary['records']}), 1)
            self.assertTrue(all(r['shared_pilot_student_tokens'] == 0 for r in summary['records']))
            self.assertNotIn('Gate inactive', (out / 'summary.md').read_text())
            self.assertIn('Delta val vs baseline', (out / 'summary.md').read_text())

    def test_stronger_anchor_validation_and_submission(self):
        options = dict(gate_method='strength_sweep', arms=['baseline', 'strong2'],
                       strength_factors=dict(baseline=1, strong2=2))
        for factors in (dict(baseline=2, strong2=2), dict(baseline=1, strong2=float('nan')),
                        dict(baseline=1, strong2=.5), dict(baseline=1, strong2=True)):
            with self.assertRaises(ValueError):
                experiment.validate(settings() | options | dict(strength_factors=factors))
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = planned_fixture(Path(tmp), options)
            with patch.object(experiment.subprocess, 'run', side_effect=[
                    SimpleNamespace(stdout='121\n'), SimpleNamespace(stdout='122\n')]) as call:
                experiment.submit(out, 2)
            self.assertEqual(call.call_count, 2)
            self.assertIn('--array=0%2', call.call_args_list[0].args[0])
            self.assertIn('--array=1,2%2', call.call_args_list[1].args[0])
            self.assertIn('--dependency=afterok:121', call.call_args_list[1].args[0])

    def test_mixture_correction_uses_story_fraction_and_estimated_real_token_mass(self):
        s = settings()
        folds = np.tile([0, 1], 100)
        # Real stories have 20 group tokens, synthetic stories 10, each source is 50% of stories.
        # Real +.04 => sum .8; synthetic -.06 => sum -.6; mean mixed sum .1, count 15.
        counts = np.full((200, 1), 15)
        sums = np.full((200, 1), .1)
        qc = np.full((2, 200, 1), 10)
        qs = qc * -.06
        _, stats = debiased_gate_statistics(sums, counts, folds, qs, qc, .5, s)
        self.assertAlmostEqual(stats[0]['folds'][0]['mean_gain'], .04)
        # A group supported only by synthetic contexts has no identifiable real target mass.
        weights, stats = debiased_gate_statistics(sums, np.full_like(counts, 5), folds, qs, qc, .5, s)
        self.assertEqual(weights[0], 1.)
        self.assertIsNone(stats[0]['folds'][0]['lower_bound'])

    def test_paired_preparation_keeps_reference_out_of_fit_and_pairs_optimizer_rng(self):
        options = dict(gate_method='debiased_paired', reference_factor=2,
                       pilot_strength_factor=.5, weight_floor=.5)
        with tempfile.TemporaryDirectory() as tmp:
            c, s, out = planned_fixture(Path(tmp), options)
            captured = []
            original = experiment.fit
            def recording(*args, **kwargs):
                # Only half of the mixed CE rows and the original extra KL contexts are passed to fit.
                captured.append(dict(rng=torch.get_rng_state().clone(), rows=np.array(args[2]),
                                     anchor=np.array(kwargs['anchor'][0]),
                                     model=copy.deepcopy(args[0].state_dict()),
                                     optim=copy.deepcopy(kwargs['optimizer_state']), strength=args[4]))
                return original(*args, **kwargs)
            with patch.object(experiment, 'fit', recording), patch.object(experiment, 'evaluate',
                       side_effect=AssertionError('Evaluation leakage')):
                self.assertTrue(experiment.run_task(out, 0, CPU, lambda: False))
            prep = out / 's3100/prepare'
            for i in (0, 2):
                a, b = captured[i:i+2]
                self.assertTrue(torch.equal(a['rng'], b['rng']))
                np.testing.assert_array_equal(a['rows'], b['rows'])
                self.assertEqual(len(a['rows']), 4)
                np.testing.assert_array_equal(a['anchor'], np.load(prep / 'anchor.npy'))
                self.assertEqual(b['strength'], .5*a['strength'])
                for key in a['model']:
                    torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
                for key, state in a['optim']['state'].items():
                    for name in state:
                        torch.testing.assert_close(state[name], b['optim']['state'][key][name], rtol=0, atol=0)
            gate = read(prep / 'gate.json')
            self.assertEqual(gate['gate_method'], 'debiased_paired')
            self.assertEqual(gate['pilot_student_tokens'], sum(read(x)['student_tokens']
                             for x in prep.glob('pilot*_*/done.json')))
            self.assertEqual(len(list(prep.glob('pilot*_*/done.json'))), 4)
            self.assertFalse(np.array_equal(np.load(prep / 'gate_reference.npy'), np.load(prep / 'anchor.npy')))
            experiment.report(out)
            if min(gate['group_weights']) >= .99:
                with self.assertRaisesRegex(ValueError, 'no group'):
                    experiment.run_task(out, 1, CPU, lambda: False)
            else:
                self.assertTrue(experiment.run_task(out, 1, CPU, lambda: False))

    def test_v2_submission_stages_and_inactive_gate_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = planned_fixture(Path(tmp), dict(gate_method='debiased_paired', reference_factor=2,
                                                       pilot_strength_factor=.5, weight_floor=.5))
            with patch.object(experiment.subprocess, 'run', return_value=SimpleNamespace(stdout='111\n')) as call:
                experiment.submit(out, 2)
                self.assertEqual(call.call_count, 1)
                self.assertIn('--array=0%2', call.call_args.args[0])
            with self.assertRaisesRegex(ValueError, 'Preparation is not complete'):
                experiment.submit(out, 2, 'final')
            folder = out / 's3100/prepare'
            folder.mkdir()
            write(folder / 'gate.json', dict(group_weights=[1., 1.]))
            write(folder / 'done.json', dict(gate_hash=file_hash(folder / 'gate.json')))
            with self.assertRaisesRegex(ValueError, 'no group'):
                experiment.submit(out, 2, 'final')
            write(folder / 'gate.json', dict(group_weights=[.7, 1.]))
            write(folder / 'done.json', dict(gate_hash=file_hash(folder / 'gate.json')))
            with patch.object(experiment.subprocess, 'run', side_effect=[
                    SimpleNamespace(returncode=0, stdout='', stderr=''), SimpleNamespace(stdout='112\n')]) as call:
                experiment.submit(out, 2, 'final')
            self.assertIn('--array=1,2,3,4,5,6%2', call.call_args.args[0])
            self.assertTrue((out / 'final_stage.json').exists())

    def test_threeway_selects_weak_standard_or_strong_from_real_evidence(self):
        s = settings() | THREEWAY
        folds = np.tile([0, 1], 100)
        counts = np.full((200, 5), 10)
        qc = np.full((2, 200, 5), 10)
        # Gains per token relative to the standard pilot. On teacher samples the stronger anchor always looks
        # better (+.03) and the weaker one worse (-.06); only the corrected real gains may drive a choice.
        real = dict(weak=np.array([.04, -.04, -.01, -.001, .04]), strong=np.array([-.04, .04, -.01, -.001, .06]))
        synthetic = dict(weak=-.06, strong=.03)
        sums = {k: counts*(.5*real[k] + .5*synthetic[k]) for k in real}
        qs = {k: qc*synthetic[k] for k in real}
        weights, stats = threeway_gate_statistics(sums, counts, folds, qs, qc, .5, s)
        # Group 3: the strong pilot wins on mixed and on synthetic stories, yet loses on real ones: stay standard.
        self.assertGreater(sums['strong'][:, 3].sum(), 0)
        self.assertEqual([g['choice'] for g in stats], ['weak', 'strong', 'standard', 'standard', 'strong'])
        np.testing.assert_array_equal(weights, np.array([.5, 2., 1., 1., 2.], dtype=np.float32))
        self.assertEqual(weights.dtype, np.float32)
        for name, value in (('weak_vs_standard', .04), ('strong_vs_standard', -.04), ('weak_vs_strong', .08),
                            ('strong_vs_weak', -.08)):
            self.assertAlmostEqual(stats[0]['comparisons'][name]['folds'][0]['mean_gain'], value)
        # Both candidates beat standard, but neither clearly beats the other: no forced routing.
        rng = np.random.default_rng(0)
        tie = {k: counts[:, :1]*(.5*.04 + .5*synthetic[k]) for k in real}
        tie['weak'] = tie['weak'] + rng.normal(0, 3, tie['weak'].shape)
        _, stats = threeway_gate_statistics(tie, counts[:, :1], folds, {k: v[:, :, :1] for k, v in qs.items()},
                                            qc[:, :, :1], .5, s)
        self.assertEqual(stats[0]['choice'], 'standard')
        self.assertGreater(stats[0]['comparisons']['strong_vs_standard']['evidence'], 0)
        self.assertEqual(stats[0]['comparisons']['strong_vs_weak']['evidence'], 0)
        # Weak versus strong is judged on per-story differences: noise shared by both candidates cancels.
        shared = rng.normal(0, 3, (200, 1))
        paired = {k: counts[:, :1]*(.5*real[k][:1] + .5*synthetic[k]) + shared for k in real}
        _, stats = threeway_gate_statistics(paired, counts[:, :1], folds, {k: v[:, :, :1] for k, v in qs.items()},
                                            qc[:, :, :1], .5, s)
        self.assertGreater(stats[0]['comparisons']['weak_vs_strong']['evidence'], .07)
        self.assertEqual(stats[0]['comparisons']['weak_vs_standard']['evidence'], 0)
        self.assertEqual(stats[0]['choice'], 'standard')
        with self.assertRaises(ValueError):
            threeway_gate_statistics(dict(weak=sums['weak']), counts, folds, qs, qc, .5, s)

    def test_threeway_validation_and_shipped_config(self):
        shipped = read(Path(__file__).with_name('config_adaptive_threeway.json'))
        experiment.validate(shipped)
        self.assertEqual((shipped['pilot_strength_factor'], shipped['strong_pilot_strength_factor']), (.5, 2))
        self.assertEqual(set(shipped['arms']), set(THREEWAY['arms']))
        experiment.validate(settings() | THREEWAY)
        for bad in (1, .5, True, float('nan'), None):
            with self.assertRaises(ValueError):
                experiment.validate(settings() | THREEWAY | dict(strong_pilot_strength_factor=bad))
        missing = settings() | THREEWAY
        del missing['strong_pilot_strength_factor']
        with self.assertRaises(ValueError):
            experiment.validate(missing)
        # The strong pilot and the fixed-strength arms exist only for the three-way gate.
        paired = dict(gate_method='debiased_paired', reference_factor=2, pilot_strength_factor=.5, weight_floor=.5)
        with self.assertRaises(ValueError):
            experiment.validate(settings() | paired | dict(strong_pilot_strength_factor=2))
        with self.assertRaises(ValueError):
            experiment.validate(settings() | paired | dict(arms=['baseline', 'fixed_strong']))

    def test_threeway_preparation_pairs_three_pilots_per_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            c, s, out = planned_fixture(Path(tmp), THREEWAY)
            captured = []
            original = experiment.fit
            def recording(*args, **kwargs):
                captured.append(dict(rng=torch.get_rng_state().clone(), rows=np.array(args[2]),
                                     anchor=np.array(kwargs['anchor'][0]),
                                     model=copy.deepcopy(args[0].state_dict()),
                                     optim=copy.deepcopy(kwargs['optimizer_state']), strength=args[4]))
                return original(*args, **kwargs)
            with patch.object(experiment, 'fit', recording), patch.object(experiment, 'evaluate',
                       side_effect=AssertionError('Evaluation leakage')):
                self.assertTrue(experiment.run_task(out, 0, CPU, lambda: False))
            prep = out / 's3100/prepare'
            self.assertEqual(len(captured), 6)
            for i in (0, 3):
                a = captured[i]
                self.assertEqual([x['strength'] for x in captured[i:i+3]], [4.5, 2.25, 9.])
                self.assertEqual(len(a['rows']), 4)
                np.testing.assert_array_equal(a['anchor'], np.load(prep / 'anchor.npy'))
                for b in captured[i+1:i+3]:
                    self.assertTrue(torch.equal(a['rng'], b['rng']))
                    np.testing.assert_array_equal(a['rows'], b['rows'])
                    for key in a['model']:
                        torch.testing.assert_close(a['model'][key], b['model'][key], rtol=0, atol=0)
                    for key, state in a['optim']['state'].items():
                        for name in state:
                            torch.testing.assert_close(state[name], b['optim']['state'][key][name], rtol=0, atol=0)
            self.assertFalse(np.array_equal(captured[0]['rows'], captured[3]['rows']))
            self.assertEqual(sorted(x.parent.name for x in prep.glob('pilot*_*/done.json')),
                             [f'pilot{fold}_{name}' for fold in (0, 1) for name in ('standard', 'strong', 'weak')])
            for fold in (0, 1):
                for kind in ('mixed', 'reference'):
                    np.testing.assert_array_equal(np.load(prep / f'paired{fold}/weak_{kind}_counts.npy'),
                                                  np.load(prep / f'paired{fold}/strong_{kind}_counts.npy'))
            gate = read(prep / 'gate.json')
            self.assertEqual(gate['gate_method'], 'threeway')
            self.assertEqual(gate['pilot_student_tokens'], sum(read(x)['student_tokens']
                             for x in prep.glob('pilot*_*/done.json')))
            self.assertEqual(sum(gate['choice_group_counts'].values()), s['groups'])
            self.assertAlmostEqual(sum(gate['choice_token_fractions'].values()), 1.)
            self.assertTrue(set(gate['group_weights']) <= {.5, 1., 2.})
            self.assertEqual(gate['changed_groups'], sum(w != 1 for w in gate['group_weights']))
            self.assertEqual(set(gate['groups'][0]['comparisons']),
                             {'weak_vs_standard', 'strong_vs_standard', 'weak_vs_strong', 'strong_vs_weak'})
            self.assertFalse(np.array_equal(np.load(prep / 'gate_reference.npy'), np.load(prep / 'anchor.npy')))
            experiment.report(out)
            text = (out / 'summary.md').read_text()
            self.assertIn('Strong vs standard', text)
            if gate['changed_groups'] == 0:
                self.assertIn('All groups retained standard', text)
                with self.assertRaisesRegex(ValueError, 'all groups selected standard'):
                    experiment.run_task(out, 1, CPU, lambda: False)

    def test_threeway_final_arms_use_selected_strengths(self):
        chosen = np.array([.5, 2.], dtype=np.float32)
        def forced(sums, counts, folds, reference_sums, reference_counts, fraction, s):
            _, stats = threeway_gate_statistics(sums, counts, folds, reference_sums, reference_counts, fraction, s)
            for g, (choice, weight) in enumerate(zip(('weak', 'strong'), chosen)):
                stats[g].update(choice=choice, weight=float(weight))
            return chosen, stats
        with tempfile.TemporaryDirectory() as tmp:
            c, s, out = planned_fixture(Path(tmp), THREEWAY)
            p = experiment.inputs(out)
            self.assertEqual([t['arm'] for t in p['tasks']], ['prepare'] + THREEWAY['arms'])
            with patch.object(experiment, 'threeway_gate_statistics', forced):
                self.assertTrue(experiment.run_task(out, 0, CPU, lambda: False))
            prep = out / 's3100/prepare'
            gate = read(prep / 'gate.json')
            self.assertEqual(gate['group_choices'], ['weak', 'strong'])
            self.assertEqual((gate['changed_groups'], gate['stronger_groups'], gate['weakened_groups']), (2, 1, 1))
            groups = [np.load(prep / f'{name}_groups.npy') for name in ('train', 'anchor')]
            adaptive = [np.load(prep / f'adaptive_{name}_weights.npy') for name in ('train', 'anchor')]
            for g, w in zip(groups, adaptive):
                self.assertTrue(np.all(w[g < 0] == 0))
                np.testing.assert_array_equal(w[g >= 0], chosen[g[g >= 0]])
            valid = np.concatenate([w[g >= 0] for g, w in zip(groups, adaptive)])
            self.assertAlmostEqual(gate['mean_weight'], float(valid.mean(dtype=np.float64)), places=6)
            self.assertAlmostEqual(gate['choice_token_fractions']['strong'], float((valid == 2).mean()))
            self.assertEqual(gate['choice_token_fractions']['standard'], 0.)
            captured = {}
            original = experiment.fit
            def recording(*args, **kwargs):
                weights = kwargs['kl_weights']
                captured[len(captured)] = dict(strength=args[4], epochs=args[10], ce=kwargs['ce_weight'],
                                               weights=None if weights is None else [np.array(w) for w in weights])
                return original(*args, **kwargs)
            with patch.object(experiment, 'fit', recording):
                for i in range(1, len(p['tasks'])):
                    self.assertTrue(experiment.run_task(out, i, CPU, lambda: False))
            runs = dict(zip(THREEWAY['arms'], captured.values()))
            # Fixed arms change the global strength; every weighted arm keeps the standard lambda.
            self.assertEqual({arm: run['strength'] for arm, run in runs.items()},
                             dict(baseline=4.5, fixed_weak=2.25, fixed_strong=9., adaptive=4.5, uniform=4.5,
                                  shuffled=4.5, compute=4.5, copy=4.5))
            for arm in ('baseline', 'fixed_weak', 'fixed_strong', 'compute'):
                self.assertIsNone(runs[arm]['weights'])
            for a, b in zip(runs['adaptive']['weights'], adaptive):
                np.testing.assert_array_equal(a, b)
            for a, b, g in zip(runs['shuffled']['weights'], adaptive, groups):
                np.testing.assert_array_equal(np.sort(a[g >= 0]), np.sort(b[g >= 0]))
            for a, g in zip(runs['uniform']['weights'], groups):
                np.testing.assert_allclose(a[g >= 0], gate['mean_weight'], rtol=1e-6)
            self.assertEqual(runs['compute']['epochs'], gate['compute_epochs'])
            self.assertGreater(gate['compute_epochs'], s['final_epochs'])
            self.assertEqual((runs['copy']['ce'], runs['copy']['epochs']), (0., s['copy_epochs']))
            experiment.report(out)
            summary = read(out / 'summary.json')
            self.assertEqual(summary['pending'], [])
            records = {r['arm']: r for r in summary['records']}
            self.assertEqual(set(records), set(THREEWAY['arms']))
            self.assertEqual((records['fixed_weak']['strength'], records['fixed_strong']['strength']), (2.25, 9.))
            self.assertEqual(len({r['student_tokens'] for a, r in records.items() if a not in ('compute', 'copy')}), 1)
            self.assertLess(abs(records['copy']['test_kl_to_previous']), 1e-5)
            text = (out / 'summary.md').read_text()
            for expected in ('| 0 | weak | 0.5 |', '| 1 | strong | 2 |', 'fixed_strong', 'Final-fit eligibility: True',
                             'Weak vs standard', 'Strong vs standard', 'Weak vs strong', 'lower bound'):
                self.assertIn(expected, text)

    def test_threeway_submission_stages_and_all_standard_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, out = planned_fixture(Path(tmp), THREEWAY)
            with patch.object(experiment.subprocess, 'run', return_value=SimpleNamespace(stdout='131\n')) as call:
                experiment.submit(out, 2)
                self.assertEqual(call.call_count, 1)
                self.assertIn('--array=0%2', call.call_args.args[0])
            with self.assertRaisesRegex(ValueError, 'Preparation is not complete'):
                experiment.submit(out, 2, 'final')
            folder = out / 's3100/prepare'
            folder.mkdir()
            write(folder / 'gate.json', dict(gate_method='threeway', group_weights=[1., 1.]))
            write(folder / 'done.json', dict(gate_hash=file_hash(folder / 'gate.json')))
            with self.assertRaisesRegex(ValueError, 'all groups selected standard'):
                experiment.submit(out, 2, 'final')
            # A gate that only strengthens is active too.
            write(folder / 'gate.json', dict(gate_method='threeway', group_weights=[1., 2.]))
            write(folder / 'done.json', dict(gate_hash=file_hash(folder / 'gate.json')))
            with patch.object(experiment.subprocess, 'run', side_effect=[
                    SimpleNamespace(returncode=0, stdout='', stderr=''), SimpleNamespace(stdout='132\n')]) as call:
                experiment.submit(out, 2, 'final')
            self.assertIn('--array=1,2,3,4,5,6,7,8%2', call.call_args.args[0])
            self.assertTrue((out / 'final_stage.json').exists())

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

    def test_multiplier_above_one_equals_a_stronger_anchor(self):
        # The gate's "strong" choice multiplies token KLs by 2; applied to every token it must train exactly
        # like the fixed_strong arm, which doubles lambda instead.
        c = tiny_config()
        rows = np.tile([1, 4, 5, 2, 0], (4, 1)).astype(np.uint16)
        lengths = np.full(4, 3)
        doubled = tuple(np.where(np.arange(c['length']) < 3, 2., 0.)[None].repeat(4, 0).astype(np.float32)
                        for _ in range(2))
        with tempfile.TemporaryDirectory() as tmp:
            seed_all(9)
            teacher = GPT(c).eval()
            seed_all(10)
            start = GPT(c)
            states = []
            for name, strength, weights in (('weights', 2., doubled), ('lambda', 4., None), ('standard', 2., None)):
                seed_all(23)
                student = copy.deepcopy(start).requires_grad_(True)
                ok, _ = fit(student, teacher, rows, lengths, strength, c, 5, Path(tmp) / (name + '.pt'), CPU,
                            stop=lambda: False, epochs=2, monitor=lambda m: {}, anchor=(rows, lengths),
                            optim=settings()['optimizer'], kl_weights=weights)
                self.assertTrue(ok)
                states.append(copy.deepcopy(student.state_dict()))
            for key in states[0]:
                torch.testing.assert_close(states[0][key], states[1][key], rtol=1e-5, atol=1e-7)
            self.assertTrue(any(not torch.allclose(states[0][key], states[2][key], rtol=1e-5, atol=1e-7)
                                for key in states[0]))
            with self.assertRaisesRegex(ValueError, 'nonnegative'):
                fit(copy.deepcopy(start), teacher, rows, lengths, 2., c, 5, Path(tmp) / 'bad.pt', CPU,
                    stop=lambda: False, epochs=1, monitor=lambda m: {}, anchor=(rows, lengths),
                    optim=settings()['optimizer'], kl_weights=(-doubled[0], doubled[1]))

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
