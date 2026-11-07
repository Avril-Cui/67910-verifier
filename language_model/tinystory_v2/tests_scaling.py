"""Tests for the copy-loss scaling pilot: closed forms, estimators, the law fit and a CPU end-to-end probe run."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .common import check_recursion, copy_loss, lossy_meff, plateau_meff, read, tasks, theory_meff
from .experiment import inputs, plan, report
from .model import GPT
from .run import run
from .scaling import fit_law, floor_check, gate, main, parameters
from .tests import fixture, tiny_config


def control(name, K, E, steady, P=8_546_816, se=.005):
    return dict(name=name, K=K, E=E, P=P, epochs=21 * E, steady=steady, steady_se=se, first=0.0,
                per_generation=[0.0] + [steady] * 4, generations=5)


class ScalingTests(unittest.TestCase):
    def test_plateau_is_the_limit_of_the_lossy_recursion(self):
        for f, lam, tau2 in ((.5, 5, .088), (.5, 2, .2), (.2, 10, .05)):
            self.assertAlmostEqual(plateau_meff(f, lam, tau2), lossy_meff(f, lam, [tau2] * 3000)[-1], places=8)
            self.assertAlmostEqual(plateau_meff(f, lam, 0), theory_meff(f, lam, 10_000), places=8)
        self.assertGreater(plateau_meff(.5, 5, .02), plateau_meff(.5, 5, .088))

    def test_copy_loss_recovers_a_linear_rise(self):
        V = np.array([1.0, 0.95, 1.05, 1.15, 1.25, 1.35])  # generation 1 gains, then +0.1 per generation
        result = copy_loss(V[0] / V)
        np.testing.assert_allclose(result['per_generation'], np.diff(V), atol=1e-12)
        self.assertAlmostEqual(result['first'], -.05)
        self.assertAlmostEqual(result['steady'], .1)
        self.assertAlmostEqual(result['steady_se'], 0, places=10)

    def test_parameter_count_matches_the_model(self):
        c = tiny_config()
        self.assertEqual(parameters(c), sum(p.numel() for p in GPT(c).parameters()))
        self.assertEqual(parameters(dict(c, vocab_size=8192, length=512, layers=8, width=256)), 8_546_816)

    def test_law_recovers_known_exponents_and_predicts_holdout(self):
        truth = lambda K, E, P: .2 * K ** -.3 * E ** -.8 * (P / 1e7) ** -.5
        cells = [control(f'c{K}{E}{P}', K, E, truth(K, E, P), P=P)
                 for K in (1, 2, 4, 8) for E in (1, 2, 4) for P in (1e7, 3e7)]
        result = fit_law(cells, {'c241e7', 'c823e7'})
        self.assertAlmostEqual(result['alpha_K'], .3, places=6)
        self.assertAlmostEqual(result['beta_E'], .8, places=6)
        self.assertAlmostEqual(result['gamma_P'], .5, places=6)
        self.assertAlmostEqual(result['r2'], 1, places=9)
        self.assertLess(result['r2_compute_only'], 1)
        for p in result['predictions'].values():
            self.assertAlmostEqual(p['relative_error'], 0, places=6)

    def test_floor_check_finds_a_floor(self):
        cells = [control(f'k{K}', K, 2, .03 + .1 * K ** -.7) for K in (1, 2, 4, 8, 16)]
        found = floor_check(cells)[0]
        self.assertAlmostEqual(found['floor'], .03, delta=.005)
        self.assertLess(found['sse'], found['pure_power_sse'])

    def test_gate_uses_matching_controls_and_probes(self):
        chain = dict(name='kl5ctx2ep2', source='x', P=8_546_816, K=3, E=2, f=.5, schedule='constant', lam=5,
                     meff=lossy_meff(.5, 5, [.05] * 10))
        exact = dict(control('match', 3, 2, .05), first=.05, per_generation=[.05] * 3)
        other = control('other', 1, 2, .3)
        probe = dict(chain='kl5ctx2ep2', teacher_generation=5, tau2=.05)
        result = gate([chain], [exact, other], [probe], plateau_from=8)[0]
        self.assertEqual(len(result['predictions']), 2)  # 'other' has a different (K, E)
        for p in result['predictions']:
            self.assertAlmostEqual(p['max_abs_error'], 0, places=12)
            self.assertAlmostEqual(p['plateau_error'], 0, places=12)

    def test_teacher_probe_checks(self):
        c = dict(tiny_config(), epochs=3)
        with tempfile.NamedTemporaryFile(suffix='.pt') as model:
            good = dict(name='probe', **{'lambda': 1}, anchor_factor=1, epoch_factor=1, fresh=False, ce=False,
                        teacher=model.name)
            check_recursion(dict(c, variants=c['variants'] + [good]))
            for bad in (dict(good, fresh=True), dict(good, ce=True), dict(good, teacher='relative/model.pt'),
                        dict(good, teacher=model.name + '.missing'), dict(good, init='warm')):
                with self.assertRaises(ValueError):
                    check_recursion(dict(c, variants=c['variants'] + [bad]))

    def test_end_to_end_control_then_probe_on_cpu(self):
        c = tiny_config()
        c['variants'] = [dict(name='cp', **{'lambda': 1}, anchor_factor=1, epoch_factor=1, fresh=False, ce=False),
                         dict(name='kl5', **{'lambda': 5}, anchor_factor=1, epoch_factor=1, fresh=True, ce=True)]
        c['baselines'] = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, sweep, first, second = root / 'data', root / 'sweep', root / 'first', root / 'second'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'sweep', data, sweep)
                for task in tasks(c, 'sweep'):
                    self.assertTrue(run(c, 'sweep', data, sweep, task, 9999, allow_cpu=True))
                report(sweep)
                plan(c, 'recursion', data, first, sweep)
                resolved, value = inputs(first)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, first, task, 9999, allow_cpu=True))
                report(first)
                teacher = first / 'kl5_s3100/g02/model.pt'
                probe = dict(c, variants=[dict(c['variants'][0], name='probe', teacher=str(teacher))])
                plan(probe, 'recursion', data, second, sweep)
                resolved, value = inputs(second)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, second, task, 9999, allow_cpu=True))
                report(second)
                main(['--runs', str(first), str(second), '--out', str(root / 'scaling')])
            self.assertFalse((second / 'probe_s3100/g02').exists())  # a probe trains generation 1 only
            metrics = read(second / 'probe_s3100/g01/metrics.json')
            self.assertEqual(metrics['diagnostics']['teacher_path'], str(teacher))
            self.assertIn('teacher_test_nll', metrics['diagnostics'])
            self.assertEqual((metrics['reference_stories'], metrics['anchor_stories'], metrics['ce_weight']),
                             (0, 4, 0.0))
            control_metrics = read(first / 'cp_s3100/g01/metrics.json')
            # epochs x (train + anchor tokens); anchor tokens are the sampled tokens beyond the training rows.
            anchor_tokens = control_metrics['sampled_tokens'] - control_metrics['training_tokens']
            self.assertGreater(anchor_tokens, 0)
            self.assertEqual(control_metrics['student_tokens'],
                             resolved['epochs'] * (control_metrics['training_tokens'] + anchor_tokens))
            self.assertEqual(control_metrics['teacher_tokens'], control_metrics['student_tokens'])
            self.assertEqual(control_metrics['sampled_stories'], 8)
            self.assertEqual(control_metrics['parameters'], parameters(c))
            saved = read(root / 'scaling/scaling.json')
            self.assertEqual([x['name'] for x in saved['cells']], ['cp'])
            self.assertEqual(saved['probes'][0]['chain'], 'kl5')
            self.assertEqual(saved['probes'][0]['teacher_generation'], 2)
            self.assertTrue((root / 'scaling/scaling.png').is_file())


if __name__ == '__main__':
    unittest.main()
