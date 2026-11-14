import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from .analysis import Curve
from .common import (BOS, DATA_KEYS, EOS, check_recursion, config, file_hash, growing_meff, lossy_meff,
                     optimizer_settings, read, reference_rows, rows_needed, tasks, theory_meff, variant,
                     variant_strength, write)
from .experiment import inputs, plan, report, submit
from .model import GPT, fit, learning_rate, seed_all, token_losses
from .run import run


def tiny_config():
    c = config(Path(__file__).with_name('config_overnight.json'))
    c['variants'] = c['variants'] + [dict(name='kl2ctl', **{'lambda': 2}, anchor_factor=0, epoch_factor=1,
                                          fresh=True, ce=True, control='distill'),
                                     dict(name='klgrow', schedule='growing', anchor_factor=0, epoch_factor=1,
                                          fresh=True, ce=True, control='distill'),
                                     dict(name='wgrow', schedule='growing', anchor_factor=0, epoch_factor=1,
                                          fresh=True, ce=True, init='warm', learning_rate=1e-3, weight_decay=0,
                                          warmup_steps=1, lr_decay='cosine'),
                                     dict(name='wnone', **{'lambda': 0}, anchor_factor=0, epoch_factor=1,
                                          fresh=True, ce=True, init='warm'),
                                     dict(name='wcarry', schedule='growing', anchor_factor=0, epoch_factor=1,
                                          fresh=True, ce=True, init='warm', learning_rate=1e-3, weight_decay=0,
                                          warmup_steps=1, lr_decay='cosine', carry_optimizer=True),
                                     dict(name='wmcap', schedule='growing', lambda_max=1.7, anchor_factor=0,
                                          epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                                          weight_decay=0, warmup_steps=1, lr_decay='cosine', matched_masks=True,
                                          control='distill')]
    c.update(stories=4, fresh_fraction=.5, generations=2, length=4, layers=1, width=8, heads=2,
             vocab_size=260, eval_stories=2, microbatch=1, accumulation=2, checkpoint_steps=1,
             generation_batch=2, eval_batch=2, warmup_steps=2, sweep_sizes=[2, 3, 4, 6, 8, 12],
             max_epochs=3, patience=1, seeds=[3100])
    return c


def fixture(root, c, count=40):
    root.mkdir()
    for split, n in [('train', count), ('validation', 2), ('test', 2)]:
        rows = np.tile([BOS, 4, 5, EOS, 0], (n, 1)).astype(np.uint16)
        rows[:, 1] = np.arange(n) % 200 + 4
        np.save(root / f'{split}.npy', rows)
        np.save(root / f'{split}_lengths.npy', np.full(n, 3, dtype=np.uint16))
    manifest = dict(preparation={k: c[k] for k in DATA_KEYS}, fixture=True,
                    files={p.name: file_hash(p) for p in root.glob('*.npy')})
    write(root / 'manifest.json', manifest)
    return manifest


class TinyStoryV2Tests(unittest.TestCase):
    def test_theory_matches_proposition(self):
        self.assertAlmostEqual(theory_meff(.5, 5, 0), 1.0)
        self.assertAlmostEqual(theory_meff(.5, 5, 4), 1.707, places=3)
        self.assertAlmostEqual(theory_meff(.5, 0, 50), .5 * 1.5, places=4)
        self.assertAlmostEqual(theory_meff(.4, .5, 200), .4 * 2.6, places=4)

    def test_mixed_learners_see_exactly_the_sweep_prefix(self):
        c = tiny_config()
        order = np.random.default_rng(0).permutation(rows_needed(c, 'recursion'))
        seen = list(reference_rows(order, c, 0, 'initial'))
        for n in range(1, c['generations'] + 1):
            fresh = reference_rows(order, c, n, 'kl')
            self.assertEqual(len(fresh), 2)
            seen += list(fresh)
            m = c['stories'] + n * 2
            np.testing.assert_array_equal(seen, order[:m])  # = cumulative-real sweep subset of size M_n
            reset = reference_rows(order, c, n, 'fresh_reset')
            self.assertEqual(len(reset), c['stories'])
            self.assertFalse(set(reset) & set(order[:c['sweep_sizes'][-1]]))

    def test_task_lists(self):
        c = tiny_config()
        self.assertEqual([t['id'] for t in tasks(c, 'recursion')],
                         ['initial_s3100', 'unregularized_s3100', 'fresh_reset_s3100', 'kl5_s3100', 'kl2_s3100',
                          'kl5ctx2_s3100', 'kl5ep2_s3100', 'distill_s3100', 'distillctx2_s3100', 'kl2ctl_s3100',
                          'klgrow_s3100', 'wgrow_s3100', 'wnone_s3100', 'wcarry_s3100', 'wmcap_s3100'])
        self.assertEqual([t['id'] for t in tasks(dict(c, baselines=[]), 'recursion')][:2],
                         ['initial_s3100', 'kl5_s3100'])
        with self.assertRaises(ValueError):
            check_recursion(dict(c, epochs=3, variants=c['variants'] + [dict(c['variants'][-1], name='bad',
                                                                                 control='kl5')]))
        check_recursion(dict(c, epochs=3))
        np.testing.assert_allclose(lossy_meff(.5, 5, [0.0] * 4), [theory_meff(.5, 5, n) for n in range(5)])
        grow = variant(c, 'klgrow')
        self.assertEqual([variant_strength(c, grow, n) for n in (1, 2, 4)], [1.5, 2.0, 3.0])
        lambdas = [variant_strength(c, grow, n) for n in range(1, 5)]
        np.testing.assert_allclose(lossy_meff(.5, lambdas, [0.0] * 4), [growing_meff(.5, n) for n in range(5)])
        with self.assertRaises(ValueError):
            check_recursion(dict(c, epochs=3, variants=[dict(grow, name='nolam', schedule='constant')]))
        self.assertLess(lossy_meff(.5, 5, [.2] * 4)[-1], lossy_meff(.5, 5, [.1] * 4)[-1])
        many = dict(c, seeds=[3100, 3101])
        self.assertNotIn('distill_s3101', [t['id'] for t in tasks(many, 'recursion')])
        self.assertIn('kl5_s3101', [t['id'] for t in tasks(many, 'recursion')])
        self.assertEqual(len(tasks(c, 'sweep')), len(c['sweep_sizes']))

    def test_kl_gradient_is_soft_label_cross_entropy(self):
        torch.manual_seed(12)
        logits = torch.randn(2, 3, 7, requires_grad=True)
        teacher = torch.randn_like(logits, requires_grad=True)
        targets = torch.tensor([[4, 2, 0], [5, 6, 2]])
        mask = torch.tensor([[True, True, False], [True, True, True]])
        ce, kl = token_losses(logits, targets, mask, teacher)
        lam = 5.0
        soft = (F.one_hot(targets[mask], 7) + lam * teacher.detach()[mask].softmax(-1)) / (1 + lam)
        equivalent = -(1 + lam) * (soft * logits[mask].log_softmax(-1)).sum()
        gradient = torch.autograd.grad(ce + lam * kl, logits, retain_graph=True)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad(equivalent, logits)[0])
        self.assertIsNone(torch.autograd.grad(ce + kl, teacher, allow_unused=True)[0])

    def test_fit_resume_is_exact_and_early_stopping_restores_best(self):
        c = tiny_config()
        rows = np.array([[BOS, 4, 5, EOS, 0], [BOS, 7, EOS, 0, 0], [BOS, 6, 7, 8, EOS]], dtype=np.uint16)
        sizes = np.array([3, 2, 4], dtype=np.uint16)
        device = torch.device('cpu')
        monitor = lambda m: dict(validation_nll=float(sum(p.detach().sum() for p in m.parameters())))
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory)
            seed_all(19)
            first = GPT(c)
            ok, full = fit(first, None, rows, sizes, 0, c, 11, root / 'full.pt', device, lambda: False, 3, monitor)
            self.assertTrue(ok)
            seed_all(19)
            resumed = GPT(c)
            ok, _ = fit(resumed, None, rows, sizes, 0, c, 11, root / 'part.pt', device, lambda: True, 3, monitor)
            self.assertFalse(ok)
            ok, part = fit(resumed, None, rows, sizes, 0, c, 11, root / 'part.pt', device, lambda: False, 3, monitor)
            self.assertTrue(ok)
            self.assertEqual(full, part)
            for a, b in zip(first.parameters(), resumed.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            seed_all(19)
            stopped = GPT(c)
            ok, history = fit(stopped, None, rows, sizes, 0, c, 11, root / 'early.pt', device, lambda: False, 3,
                              monitor, early_stop=True)
            best = min(history, key=lambda r: r['validation_nll'])
            self.assertTrue(best['selected'])
            self.assertAlmostEqual(monitor(stopped)['validation_nll'], best['validation_nll'], places=4)

    def test_carried_optimizer_state_continues_moments(self):
        c = tiny_config()
        rows = np.array([[BOS, 4, 5, EOS, 0], [BOS, 7, EOS, 0, 0], [BOS, 6, 7, 8, EOS]], dtype=np.uint16)
        sizes = np.array([3, 2, 4], dtype=np.uint16)
        device = torch.device('cpu')
        monitor = lambda m: dict(validation_nll=0.0)
        optim = dict(learning_rate=1e-3, weight_decay=0.1, warmup_steps=1, lr_decay='cosine')
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory)
            seed_all(19)
            model = GPT(c)
            ok, _ = fit(model, None, rows, sizes, 0, c, 11, root / 'a.pt', device, lambda: False, 1, monitor,
                        optim=optim, optimizer_out=root / 'a_opt.pt')
            self.assertTrue(ok)
            state = torch.load(root / 'a_opt.pt', weights_only=False)
            steps = float(next(iter(state['state'].values()))['step'])
            self.assertGreater(steps, 0)
            # carrying: the next fit starts from those moments (step count continues) with its own weight decay
            seen = {}
            original = torch.optim.AdamW.step

            def spy(self, *args, **kwargs):
                if not seen:
                    first = next(iter(self.state.values()))
                    seen.update(step=float(first['step']), decay=self.param_groups[0]['weight_decay'])
                return original(self, *args, **kwargs)

            with patch.object(torch.optim.AdamW, 'step', spy):
                ok, _ = fit(model, None, rows, sizes, 0, c, 11, root / 'b.pt', device, lambda: False, 1, monitor,
                            optim=dict(optim, weight_decay=0.0), optimizer_state=state)
            self.assertTrue(ok)
            self.assertEqual(seen, dict(step=steps, decay=0.0))

    def test_recursion_without_sweep_needs_explicit_epochs(self):
        from .experiment import resolve_epochs
        c = tiny_config()
        with self.assertRaises(ValueError):
            resolve_epochs(dict(c, epochs=None), None)
        with patch('builtins.print'):
            resolved, sweep = resolve_epochs(dict(c, epochs=3), None)
        self.assertEqual((resolved['epochs'], sweep), (3, None))

    def test_learning_rate_schedules(self):
        constant = dict(learning_rate=1e-3, weight_decay=0, warmup_steps=4, lr_decay='constant')
        cosine = dict(constant, lr_decay='cosine')
        self.assertAlmostEqual(learning_rate(constant, 0, 20), 2.5e-4)
        self.assertAlmostEqual(learning_rate(constant, 19, 20), 1e-3)
        for step in range(4):  # identical warmup
            self.assertEqual(learning_rate(cosine, step, 20), learning_rate(constant, step, 20))
        rates = [learning_rate(cosine, step, 20) for step in range(4, 20)]
        self.assertAlmostEqual(rates[0], 1e-3)
        self.assertTrue(all(a > b for a, b in zip(rates, rates[1:])) and 0 < rates[-1] < 2e-5)

    def test_curve_interpolates_and_inverts(self):
        curve = Curve([1000, 2000, 4000], [3.0, 2.8, 2.6])
        self.assertAlmostEqual(float(curve.ce(2000)), 2.8)
        self.assertAlmostEqual(float(curve.size(2.7)), np.sqrt(2000 * 4000), places=3)
        self.assertTrue(np.isnan(curve.ce(500)))
        self.assertTrue(np.isnan(curve.size(3.5)))

    def test_end_to_end_sweep_then_recursion_on_cpu(self):
        c = tiny_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, sweep, out = root / 'data', root / 'sweep', root / 'recursion'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'sweep', data, sweep)
                for task in tasks(c, 'sweep'):
                    self.assertTrue(run(c, 'sweep', data, sweep, task, 9999, allow_cpu=True))
                report(sweep)
                self.assertTrue((sweep / 'learning_curve.png').is_file())
                with self.assertRaises(ValueError):
                    plan(dict(c, dropout=.2), 'recursion', data, out, sweep)
                plan(c, 'recursion', data, out, sweep)
                resolved, value = inputs(out)
                best = read(sweep / 'sweep_m4_s3100/fit/metrics.json')['best_epoch']
                self.assertEqual(resolved['epochs'], best)
                from . import run as run_module
                original, starts = run_module.fit, []

                def recording(model, *args, **kwargs):
                    starts.append({k: v.clone() for k, v in model.state_dict().items()})
                    return original(model, *args, **kwargs)

                with patch('language_model.tinystory_v2.run.fit', recording):
                    for task in value['tasks']:
                        before = len(starts)
                        self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
                        if task['id'] == 'wgrow_s3100':  # generation 1 starts from the initial model's weights
                            previous = torch.load(out / 'initial_s3100/g00/model.pt', weights_only=True)
                            for k, v in previous.items():
                                torch.testing.assert_close(starts[before][k], v, rtol=0, atol=0)
                report(out)
                with patch('sys.argv', ['analysis', '--out', str(out)]):  # redraw with current code, separate folder
                    from .analysis import main as redraw
                    redraw()
                self.assertTrue((out / 'current_report/comparison.png').is_file())
            summary = read(out / 'summary.json')
            self.assertIn('KL $\\lambda=5$ [kl5]', summary['methods'])
            controlled = summary['methods']['KL $\\lambda=2$ [kl2ctl]']
            if 'control' in controlled:  # tiny fixture curves can leave the sweep range
                self.assertEqual(controlled['control'], 'distill')
                self.assertLessEqual(len(controlled['lossy_meff_over_N']), c['generations'] + 1)
            kl = read(out / 'kl5_s3100/g01/metrics.json')
            self.assertEqual((kl['reference_stories'], kl['recursive_stories'], kl['strength']), (2, 2, 5))
            self.assertIn('validation_kl_to_previous', kl['history'][-1])
            grown = [read(out / f'klgrow_s3100/g0{n}/metrics.json')['strength'] for n in (1, 2)]
            self.assertEqual(grown, [1.5, 2.0])
            self.assertIn('KL growing', ' '.join(summary['methods']))
            reset = read(out / 'fresh_reset_s3100/g02/metrics.json')
            self.assertEqual((reset['reference_stories'], reset['recursive_stories']), (4, 0))
            self.assertEqual(len(kl['history']), resolved['epochs'])
            wide = read(out / 'kl5ctx2_s3100/g01/metrics.json')
            self.assertEqual((wide['anchor_stories'], wide['training_stories'], wide['ce_weight']), (8, 4, 1.0))
            longer = read(out / 'kl5ep2_s3100/g01/metrics.json')
            self.assertEqual(len(longer['history']), 2 * resolved['epochs'])
            distill = read(out / 'distillctx2_s3100/g02/metrics.json')
            self.assertEqual((distill['reference_stories'], distill['recursive_stories'], distill['ce_weight'],
                              distill['anchor_stories']), (0, 4, 0.0, 8))
            self.assertTrue((out / 'comparison.png').is_file() and (out / 'training_curves.png').is_file())
            warm = read(out / 'wgrow_s3100/g02/metrics.json')
            self.assertEqual((warm['initialization'], warm['strength'], warm['training_stories']), ('previous', 2.0, 4))
            self.assertEqual(warm['optimizer'], dict(learning_rate=1e-3, weight_decay=0, warmup_steps=1, lr_decay='cosine',
                                                     carry_optimizer=False))
            shared = dict(learning_rate=c['learning_rate'], weight_decay=c['weight_decay'],
                          warmup_steps=c['warmup_steps'], lr_decay='constant', carry_optimizer=False)
            carried = read(out / 'wcarry_s3100/g02/metrics.json')['optimizer']
            self.assertTrue(carried['carry_optimizer'])
            self.assertTrue((out / 'initial_s3100/g00/optimizer.pt').is_file())  # generation 0 always keeps it
            self.assertTrue((out / 'wcarry_s3100/g02/optimizer.pt').is_file())
            self.assertFalse((out / 'wgrow_s3100/g01/optimizer.pt').exists())  # not kept unless carrying
            self.assertEqual(kl['optimizer'], shared)
            self.assertEqual(read(out / 'initial_s3100/g00/metrics.json')['optimizer'], shared)
            self.assertEqual(kl['initialization'], 'random')
            none = read(out / 'wnone_s3100/g01/metrics.json')
            self.assertEqual((none['initialization'], none['strength'], none['recursive_stories']), ('previous', 0, 2))
            self.assertIn('KL growing $\\lambda_n=(1+nf^2)/f-1$ (warm start, lr 0.001 cosine, wd 0) [wgrow]',
                          summary['methods'])
            capped = [read(out / f'wmcap_s3100/g0{n}/metrics.json') for n in (1, 2)]
            self.assertEqual([m['strength'] for m in capped], [1.5, 1.7])  # grows, then held at lambda_max
            self.assertTrue(capped[1]['optimizer']['matched_masks'])
            entry = next(e for k, e in summary['methods'].items() if k.endswith('[wmcap]'))
            self.assertIn('capped at', next(k for k in summary['methods'] if k.endswith('[wmcap]')))
            self.assertAlmostEqual(entry['theory_meff_over_N'][2], lossy_meff(c['fresh_fraction'], [1.5, 1.7], [0, 0])[2])

    def test_warm_copy_without_dropout_stays_at_teacher(self):
        """With dropout 0 a warm-started copy-only fit starts at the minimizer of KL(teacher || student) and stays
        there; with dropout on, the trained network differs from the eval-mode teacher and drifts."""
        c = tiny_config()
        c['variants'] = [dict(name=f'cp{i}', **{'lambda': 1}, anchor_factor=0, epoch_factor=1, fresh=False, ce=False,
                              init='warm', learning_rate=1e-3, weight_decay=0, warmup_steps=1, lr_decay='cosine',
                              **({'dropout': 0.0} if i == 0 else {})) for i in (0, 1)]
        c.update(epochs=3, baselines=[], generations=2, dropout=.1)
        self.assertEqual(optimizer_settings(c, c['variants'][0])['dropout'], 0.0)
        self.assertNotIn('dropout', optimizer_settings(c, c['variants'][1]))
        with self.assertRaises(ValueError):
            check_recursion(dict(c, variants=[dict(c['variants'][0], dropout=1.0)]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            kl = {name: [read(out / f'{name}_s3100/g{g:02d}/metrics.json')['history'][-1]['validation_kl_to_previous']
                         for g in (1, 2)] for name in ('cp0', 'cp1')}
            print('validation KL to previous, dropout 0 vs 0.1:', kl)
            # Dropout 0 removes the systematic pull away from the eval-mode teacher, but not all motion: at the exact
            # copy the KL gradient is float rounding (~1e-7), which AdamW rescales to lr-sized steps, and the
            # minibatch noise around the optimum keeps moving the weights. So expect less drift, not zero.
            self.assertLess(np.mean(kl['cp0']), np.mean(kl['cp1']))
            self.assertEqual(read(out / 'cp0_s3100/g01/metrics.json')['optimizer']['dropout'], 0.0)
        lr = dict(config(Path(__file__).with_name('config_warm_nodrop.json')), epochs=21)
        check_recursion(lr)
        self.assertTrue(all(v['dropout'] == 0.0 and v['init'] == 'warm' for v in lr['variants']))
        self.assertEqual({v['name']: v.get('lr_generation_decay') for v in lr['variants']},
                         dict(wndcp=None, wnd_grow=None, wnlcp=0.2, wnl_grow=0.2))
        self.assertEqual(variant(lr, 'wnl_grow')['control'], 'wnlcp')

    def test_kl_term_without_dropout(self):
        """kl_without_dropout keeps the student's dropout for CE but computes the KL in eval mode: a warm copy-only
        fit then barely moves (like dropout 0), and a fit with both terms still trains."""
        c = tiny_config()
        base = dict(anchor_factor=0, epoch_factor=1, init='warm', learning_rate=1e-3, weight_decay=0, warmup_steps=1,
                    lr_decay='cosine')
        c['variants'] = [dict(name='cpk', **{'lambda': 1}, fresh=False, ce=False, kl_without_dropout=True, **base),
                         dict(name='cpd', **{'lambda': 1}, fresh=False, ce=False, **base),
                         dict(name='grk', schedule='growing', fresh=True, ce=True, kl_without_dropout=True, **base)]
        c.update(epochs=3, baselines=[], generations=2, dropout=.1)
        self.assertTrue(optimizer_settings(c, c['variants'][0])['kl_without_dropout'])
        self.assertNotIn('kl_without_dropout', optimizer_settings(c, c['variants'][1]))
        with self.assertRaises(ValueError):
            check_recursion(dict(c, variants=[dict(c['variants'][0], kl_without_dropout=1)]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            kl = {name: [read(out / f'{name}_s3100/g{g:02d}/metrics.json')['history'][-1]['validation_kl_to_previous']
                         for g in (1, 2)] for name in ('cpk', 'cpd', 'grk')}
            print('validation KL to previous, KL without dropout vs with:', kl)
            self.assertLess(np.mean(kl['cpk']), .5 * np.mean(kl['cpd']))
            history = read(out / 'grk_s3100/g02/metrics.json')['history']
            self.assertTrue(all(np.isfinite(h['train_ce']) and h['train_ce'] > 0 for h in history))
        k = dict(config(Path(__file__).with_name('config_warm_kldrop.json')), epochs=21)
        check_recursion(k)
        self.assertEqual(variant(k, 'wk_grow')['control'], 'wkcp')
        self.assertTrue(all(v['kl_without_dropout'] and 'dropout' not in v for v in k['variants']))

    def test_weight_space_anchor(self):
        """anchor "weights": no KL term; after the fine-tune the model is previous + a_n (fine-tuned - previous) with
        a_n = 1 / (1 + lambda_n), so it ends closer to the previous model than the fine-tuned one."""
        from .common import weight_step
        c = tiny_config()
        base = dict(schedule='growing', anchor='weights', anchor_factor=0, epoch_factor=1, fresh=True, ce=True,
                    init='warm', learning_rate=1e-3, weight_decay=0, warmup_steps=1, lr_decay='cosine')
        c['variants'] = [dict(name='wa', **base)]
        c.update(epochs=2, baselines=[], generations=2)
        f = c['fresh_fraction']
        self.assertAlmostEqual(weight_step(c, c['variants'][0], 2), f / (1 + 2 * f * f))
        self.assertIsNone(weight_step(c, dict(c['variants'][0], anchor='kl'), 2))
        for bad in (dict(init='scratch'), dict(anchor_factor=1), dict(ce=False), dict(anchor='fisher')):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[dict(c['variants'][0], **bad)]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            for g in (1, 2):
                m = read(out / f'wa_s3100/g{g:02d}/metrics.json')
                d = m['diagnostics']
                self.assertAlmostEqual(d['weight_step'], f / (1 + g * f * f))
                self.assertEqual(m['teacher_tokens'], 0)  # no KL term during the fit
                self.assertLess(d['averaged']['validation_kl_to_previous'], d['finetuned']['validation_kl_to_previous'])
            from .engaging import pilot_average
            with patch('sys.argv', ['pilot', '--out', str(out), '--data', str(data), '--learner', 'wa_s3100']), \
                    patch('builtins.print') as printed:
                pilot_average.main()
            self.assertTrue(any('plain average' in str(call) for call in printed.call_args_list))
        a = dict(config(Path(__file__).with_name('config_warm_avg.json')), epochs=21)
        check_recursion(a)
        self.assertTrue(all(v['anchor'] == 'weights' and v['schedule'] == 'growing' for v in a['variants']))

    def test_continue_a_finished_warm_run(self):
        """reuse_warm copies a finished run's generations into a longer run, which then trains only the new ones;
        a changed training file is refused unless --allow-code-change, which records it in reuse.json."""
        from .engaging import reuse_warm
        c = tiny_config()
        warm = dict(anchor_factor=0, epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                    weight_decay=0, warmup_steps=1, lr_decay='cosine', carry_optimizer=True)
        c['variants'] = [dict(name='wc', **{'lambda': 5}, **warm), dict(name='wu', **{'lambda': 0}, **warm)]
        c.update(epochs=2, baselines=[], generations=2)
        longer = dict(c, generations=4)
        self.assertEqual(variant(dict(config(Path(__file__).with_name('config_warm24.json')), epochs=21),
                                 'wf_const5')['lambda'], 5)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, src, out = root / 'data', root / 'src', root / 'out'
            fixture(data, longer)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, src)
                resolved, value = inputs(src)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, src, task, 9999, allow_cpu=True))
                plan(longer, 'recursion', data, out)
                frozen = src / 'code/language_model/tinystory_v2/model.py'
                frozen.write_text(frozen.read_text() + '\n# changed since\n')
                argv = ['reuse', str(src), str(out), '--variants', 'wc', 'wu']
                with patch('sys.argv', argv), self.assertRaises(SystemExit):
                    reuse_warm.main()
                with patch('sys.argv', argv + ['--allow-code-change']):
                    reuse_warm.main()
                self.assertEqual(list(read(out / 'reuse.json')['training_code_changed']), ['model.py'])
                resolved, value = inputs(out)
                trained = []
                original = fit
                with patch('language_model.tinystory_v2.run.fit',
                           lambda *a, **k: trained.append(1) or original(*a, **k)):
                    for task in value['tasks']:
                        self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            self.assertEqual(len(trained), 4)  # generations 3 and 4 of the two learners, nothing else
            for name in ('wc', 'wu'):
                for g in (1, 2):
                    self.assertEqual(read(out / f'{name}_s3100/g{g:02d}/metrics.json')['test_nll'],
                                     read(src / f'{name}_s3100/g{g:02d}/metrics.json')['test_nll'])
                self.assertTrue((out / f'{name}_s3100/g04/metrics.json').is_file())
                self.assertTrue((out / f'{name}_s3100/done.json').is_file())

    def test_matched_dropout_masks(self):
        """matched_masks: the teacher draws the student's dropout masks, so an exact copy has zero KL and zero gradient
        with dropout on; a warm copy-only fit then barely moves. lambda_max caps the growing schedule."""
        import copy
        from .common import schedule_strengths, variant_strength
        c = tiny_config()
        c.update(dropout=.5)
        torch.manual_seed(0)
        student = GPT(c)
        teacher = copy.deepcopy(student)
        ids = torch.randint(2, c['vocab_size'], (3, 5))
        mask = torch.ones(3, 4, dtype=torch.bool)
        student.train()
        with torch.random.fork_rng(), torch.no_grad():
            teacher.train()
            q = teacher(ids[:, :-1])
        _, kl = token_losses(student(ids[:, :-1]), ids[:, 1:], mask, q)
        kl.backward()
        self.assertLess(abs(kl.item()), 1e-6)
        self.assertLess(max(p.grad.abs().max().item() for p in student.parameters()), 1e-6)
        teacher.eval()
        with torch.no_grad():
            q = teacher(ids[:, :-1])
        _, unmatched = token_losses(student(ids[:, :-1]), ids[:, 1:], mask, q)
        self.assertGreater(unmatched.item(), 1e-3)  # eval-mode teacher against a dropout student: not a copy
        g = dict(name='g', schedule='growing', lambda_max=2.2, anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        self.assertEqual(schedule_strengths(c, g, 4), [1.5, 2.0, 2.2, 2.2])
        self.assertEqual(variant_strength(c, dict(g, lambda_max=99), 3), 2.5)
        for bad in (dict(schedule='constant', **{'lambda': 1}), dict(lambda_max=0), dict(lambda_max=True)):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[dict(g, **bad)]))
        with self.assertRaises(ValueError):
            check_recursion(dict(c, variants=[dict(g, matched_masks=True, kl_without_dropout=True)]))
        c = tiny_config()
        base = dict(anchor_factor=0, epoch_factor=1, init='warm', learning_rate=1e-3, weight_decay=0, warmup_steps=1,
                    lr_decay='cosine')
        c['variants'] = [dict(name='cpm', **{'lambda': 1}, fresh=False, ce=False, matched_masks=True, **base),
                         dict(name='cpd', **{'lambda': 1}, fresh=False, ce=False, **base)]
        c.update(epochs=3, baselines=[], generations=2, dropout=.1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            kl = {name: [read(out / f'{name}_s3100/g{g:02d}/metrics.json')['history'][-1]['validation_kl_to_previous']
                         for g in (1, 2)] for name in ('cpm', 'cpd')}
            print('validation KL to previous, matched masks vs eval-mode teacher:', kl)
            self.assertLess(np.mean(kl['cpm']), .5 * np.mean(kl['cpd']))
        m = dict(config(Path(__file__).with_name('config_warm_matched.json')), epochs=21)
        check_recursion(m)
        self.assertEqual(schedule_strengths(m, variant(m, 'wm_cap'), 8), [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4, 4])
        self.assertTrue(all(v['matched_masks'] for v in m['variants']))
        s2 = dict(config(Path(__file__).with_name('config_warm_matched_s2.json')), epochs=21)
        check_recursion(s2)
        self.assertEqual((s2['seeds'], s2['generations']), ([3101], 20))
        s3 = dict(config(Path(__file__).with_name('config_warm_matched_s3.json')), epochs=21)
        self.assertEqual(dict(s3, seeds=[3101]), s2)
        self.assertEqual({k: x for k, x in variant(s2, 'wm_grow').items()},
                         {k: x for k, x in variant(m, 'wm_grow').items() if k != 'control'})
        sc = dict(config(Path(__file__).with_name('config_scratch_matched.json')), epochs=21)
        check_recursion(sc)
        a, b = variant(sc, 'smcp'), variant(sc, 'sdcp')
        self.assertEqual(({k: x for k, x in a.items() if k not in ('name', 'matched_masks')}, a['matched_masks']),
                         ({k: x for k, x in b.items() if k != 'name'}, True))
        self.assertNotIn('init', a)  # from scratch
        ignore = {'generations', 'seeds', 'baselines', 'variants'}
        self.assertEqual({k: x for k, x in sc.items() if k not in ignore}, {k: x for k, x in m.items() if k not in ignore})

    def test_report_averages_over_seeds_that_finished(self):
        """A seed that is still running must not hide the generations another seed has finished."""
        from .analysis import stack_seeds
        scores = stack_seeds([[2.2, 2.1, 2.0, 1.9], [2.2, 2.3]])
        np.testing.assert_allclose(np.nanmean(scores, 0), [2.2, 2.2, 2.0, 1.9])
        self.assertEqual((~np.isnan(scores)).sum(0).tolist(), [2, 2, 1, 1])

    def test_generation_learning_rate_decay(self):
        """lr_generation_decay c: peak lr of generation n is lr / (1 + c (n - 1)); absent key keeps old settings."""
        c = tiny_config()
        v = dict(name='d', init='warm', learning_rate=1e-4, lr_generation_decay=0.2)
        rates = [optimizer_settings(c, v, n)['learning_rate'] for n in (1, 2, 6, 11)]
        np.testing.assert_allclose(rates, [1e-4, 1e-4 / 1.2, 1e-4 / 2, 1e-4 / 3])
        self.assertEqual(optimizer_settings(c, dict(name='e'), 5), optimizer_settings(c, dict(name='e')))
        self.assertNotIn('lr_generation_decay', optimizer_settings(c, dict(name='e'), 5))
        bad = dict(c, variants=[dict(c['variants'][0], lr_generation_decay=-1)])
        with self.assertRaises(ValueError):
            check_recursion(bad)
        lr = dict(config(Path(__file__).with_name('config_warm_lrdecay.json')), epochs=21)
        check_recursion(lr)
        self.assertEqual(variant(lr, 'wd_grow')['control'], 'wdcp')
        self.assertEqual({k: x for k, x in variant(lr, 'wdcp').items() if k not in ('name', 'lambda', 'fresh', 'ce')},
                         {k: x for k, x in variant(lr, 'wd_grow').items()
                          if k not in ('name', 'schedule', 'fresh', 'ce', 'control')})

    def test_warm_followup_configs(self):
        """The overnight warm-start follow-ups: 12-generation warm arms with a warm copy-only control, and the
        2x2 that separates the warm initialization from the optimizer change."""
        twelve = dict(config(Path(__file__).with_name('config_warm12.json')), epochs=21)
        factor = dict(config(Path(__file__).with_name('config_warm_factor.json')), epochs=21)
        for c in (twelve, factor):
            check_recursion(c)
        control = variant(twelve, 'wcp')
        self.assertEqual((control['fresh'], control['ce'], control['init'], control['carry_optimizer']),
                         (False, False, 'warm', True))
        self.assertEqual({variant(twelve, v)['control'] for v in ('wf_grow', 'wf_const5')}, {'wcp'})
        fig3 = config(Path(__file__).with_name('config_fig3_warm.json'))
        for name in ('wf_grow', 'wf_const5', 'wf_unreg'):  # same training as the run whose generations are reused
            strip = lambda v: {k: x for k, x in v.items() if k not in ('seeds', 'control')}
            self.assertEqual(strip(variant(twelve, name)), strip(variant(fig3, name)))
        inits = {v['name']: (v.get('init', 'scratch'), v.get('learning_rate', factor['learning_rate']))
                 for v in factor['variants']}
        self.assertEqual(inits, {'wo_unreg': ('warm', 3e-4), 'wo_grow': ('warm', 3e-4),
                                 'so_unreg': ('scratch', 1e-4), 'so_grow': ('scratch', 1e-4)})

    def test_warm_start_variant_checks(self):
        c = dict(tiny_config(), epochs=3)
        check_recursion(c)
        base = dict(name='bad', anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        for bad in (dict(base, init='cold', **{'lambda': 1}),
                    dict(base, fresh=False, ce=False, **{'lambda': 0}),
                    dict(base, lr_decay='linear', **{'lambda': 1}),
                    dict(base, learning_rate=0, **{'lambda': 1}),
                    dict(base, weight_decay=-0.1, **{'lambda': 1}),
                    dict(base, warmup_steps=0, **{'lambda': 1}),
                    dict(base, carry_optimizer=True, **{'lambda': 1}),  # carrying needs a warm start
                    dict(base, init='warm', carry_optimizer=1, **{'lambda': 1})):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[bad]))

    def test_submission_dependencies(self):
        c = tiny_config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'sweep'
            fixture(data, c)
            calls = []
            def fake(command, **kwargs):
                calls.append(command)
                return SimpleNamespace(returncode=0, stdout=f'{100 + len(calls)}\n', stderr='')
            with patch('builtins.print'), patch('language_model.tinystory_v2.experiment.subprocess.run',
                                                side_effect=fake):
                plan(c, 'sweep', data, out)
                submit(out, 3)
            self.assertIn('--array=0,1,2,3,4,5%3', calls[0])
            self.assertIn('--dependency=afterok:101', calls[1])
            self.assertTrue((out / 'code/language_model/tinystory_v2/model.py').exists())


if __name__ == '__main__':
    unittest.main()
