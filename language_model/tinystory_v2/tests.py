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
                     read, reference_rows, rows_needed, tasks, theory_meff, variant,
                     variant_strength, write)
from .diversity import precision_recall
from .engaging.reuse import reuse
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
                                     dict(name='wmgrow', schedule='growing', anchor_factor=0,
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
    def test_precision_recall_extremes(self):
        g = torch.Generator().manual_seed(0)
        real = torch.randn(200, 8, generator=g)
        same = precision_recall(real, real.clone())
        self.assertEqual((same['precision'], same['recall']), (1.0, 1.0))
        far = precision_recall(real, real + 100)
        self.assertEqual((far['precision'], far['recall']), (0.0, 0.0))
        # Every generated point next to one real point: plausible samples (precision) with no coverage (recall).
        collapsed = precision_recall(real, real[:1] + 1e-3 * torch.randn(200, 8, generator=g))
        self.assertGreater(collapsed['precision'], .9)
        self.assertLess(collapsed['recall'], .1)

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
                          'klgrow_s3100', 'wgrow_s3100', 'wnone_s3100', 'wcarry_s3100', 'wmgrow_s3100'])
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
            matched = [read(out / f'wmgrow_s3100/g0{n}/metrics.json') for n in (1, 2)]
            self.assertEqual([m['strength'] for m in matched], [1.5, 2.0])
            self.assertTrue(all(m['optimizer']['matched_masks'] for m in matched))
            self.assertNotIn('matched_masks', kl['optimizer'])  # recorded only when set
            self.assertIn('matched dropout masks', next(k for k in summary['methods'] if k.endswith('[wmgrow]')))

    def test_reuse_continues_an_earlier_run(self):
        """A longer run that reuses an earlier run's generations trains only the generations that run did not finish."""
        c = dict(tiny_config(), epochs=2, baselines=[])
        keep = {v['name']: {k: x for k, x in v.items() if k != 'control'} for v in c['variants']}
        c['variants'] = [keep['wcarry'], keep['klgrow']]
        longer = dict(c, generations=3)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, first, second = root / 'data', root / 'first', root / 'second'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'recursion', data, first)
                for task in tasks(c, 'recursion'):
                    self.assertTrue(run(c, 'recursion', data, first, task, 9999, allow_cpu=True))
                (first / 'klgrow_s3100/g02/model.pt').unlink()       # an unfinished generation is not reused
                plan(longer, 'recursion', data, second)
                self.assertEqual(reuse(first, second, ['wcarry', 'klgrow']), dict(wcarry_s3100=2, klgrow_s3100=1))
                self.assertEqual(reuse(first, second, ['wcarry', 'klgrow']), dict(wcarry_s3100=2, klgrow_s3100=1))
                from . import run as run_module
                original, fits = run_module.fit, []

                def counting(*args, **kwargs):
                    fits.append(1)
                    return original(*args, **kwargs)

                with patch('language_model.tinystory_v2.run.fit', counting):
                    for task in tasks(longer, 'recursion'):
                        self.assertTrue(run(longer, 'recursion', data, second, task, 9999, allow_cpu=True))
                self.assertEqual(len(fits), 3)                        # wcarry g03; klgrow g02 and g03
                # Refusals: changed training code (unless allowed and recorded), a variant that trains differently.
                model = first / 'code/language_model/tinystory_v2/model.py'
                model.write_text(model.read_text() + '# changed\n')
                third = root / 'third'
                plan(longer, 'recursion', data, third)
                with self.assertRaises(SystemExit):
                    reuse(first, third, ['wcarry'])
                self.assertEqual(reuse(first, third, ['wcarry'], allow_code_change=True), dict(wcarry_s3100=2))
                self.assertEqual(list(read(third / 'reuse.json')['training_code_changed']), ['model.py'])
                other = dict(longer, variants=[dict(keep['wcarry'], learning_rate=2e-3), keep['klgrow']])
                fourth = root / 'fourth'
                plan(other, 'recursion', data, fourth)
                with self.assertRaises(SystemExit):
                    reuse(first, fourth, ['wcarry'], allow_code_change=True)
                self.assertEqual(reuse(first, fourth, [], allow_code_change=True), {})   # generation 0 alone
                self.assertEqual(read(fourth / 'initial_s3100/g00/metrics.json'),
                                 read(first / 'initial_s3100/g00/metrics.json'))
                self.assertFalse((fourth / 'wcarry_s3100').exists())
            for g in (0, 1, 2):
                name = 'initial_s3100/g00' if g == 0 else f'wcarry_s3100/g0{g}'
                self.assertEqual(read(second / name / 'metrics.json'), read(first / name / 'metrics.json'))
            self.assertEqual(file_hash(second / 'wcarry_s3100/g02/optimizer.pt'), file_hash(first / 'wcarry_s3100/g02/optimizer.pt'))
            last = read(second / 'wcarry_s3100/g03/metrics.json')
            self.assertEqual((last['initialization'], last['strength']), ('previous', 2.5))
            self.assertTrue((second / 'klgrow_s3100/done.json').is_file())
            self.assertEqual(read(second / 'reuse.json')['reused_through_generation'], dict(wcarry_s3100=2, klgrow_s3100=1))

    def test_matched_dropout_masks(self):
        """matched_masks: the teacher draws the student's dropout masks, so an exact copy has zero KL and zero gradient
        with dropout on; a warm copy-only fit then barely moves."""
        import copy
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
        g = dict(name='g', schedule='growing', anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        with self.assertRaises(ValueError):
            check_recursion(dict(c, epochs=3, variants=[dict(g, matched_masks=1)]))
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
        self.assertEqual([v['name'] for v in m['variants']], ['wmcp', 'wm_grow'])
        self.assertTrue(all(v['matched_masks'] for v in m['variants']))
        self.assertEqual(variant(m, 'wm_grow')['control'], 'wmcp')
        s2 = dict(config(Path(__file__).with_name('config_warm_matched_s2.json')), epochs=21)
        check_recursion(s2)
        self.assertEqual((s2['seeds'], s2['generations']), ([3101], 20))
        s3 = dict(config(Path(__file__).with_name('config_warm_matched_s3.json')), epochs=21)
        self.assertEqual(dict(s3, seeds=[3101]), s2)
        self.assertEqual({k: x for k, x in variant(s2, 'wm_grow').items()},
                         {k: x for k, x in variant(m, 'wm_grow').items() if k != 'control'})
        full = dict(config(Path(__file__).with_name('config_scratch12.json')), epochs=21)
        check_recursion(full)
        old = {v['name']: v for name in ('config.json', 'config_overnight.json')
               for v in config(Path(__file__).with_name(name))['variants']}
        for v in full['variants']:  # the same learners as the 4- and 6-generation runs, now for 12 generations
            self.assertEqual({k: x for k, x in v.items() if k not in ('seeds', 'control')},
                             {k: x for k, x in old[v['name']].items() if k not in ('seeds', 'control')})
        self.assertEqual((full['generations'], full['baselines']), (12, ['unregularized', 'fresh_reset']))
        for k in (s2, s3):
            check_recursion(k)
            self.assertEqual(variant(k, 'wm_grow')['matched_masks'], True)

    def test_anchor_temperature(self):
        """anchor_temperature T: the KL compares the two models at temperature T, scaled by T^2. An exact copy still has
        zero KL and zero gradient, the curvature there is that of the tempered distribution, and T = 1 is unchanged."""
        from .common import optimizer_settings
        torch.manual_seed(0)
        teacher = torch.randn(2, 3, 11)
        targets = torch.randint(0, 11, (2, 3))
        mask = torch.ones(2, 3, dtype=torch.bool)
        logits = (teacher + .3 * torch.randn(2, 3, 11)).requires_grad_()
        _, plain = token_losses(logits, targets, mask, teacher)
        self.assertEqual(plain.item(), token_losses(logits, targets, mask, teacher, 1.0)[1].item())
        for T in (.5, 2., 4.):
            _, kl = token_losses(logits, targets, mask, teacher, T)
            direct = T * T * F.kl_div(F.log_softmax(logits / T, -1), F.softmax(teacher / T, -1), reduction='sum')
            self.assertAlmostEqual(kl.item(), direct.item(), places=4)
            copy = teacher.clone().requires_grad_()                      # an exact copy: zero KL, zero gradient
            _, zero = token_losses(copy, targets, mask, teacher, T)
            zero.backward()
            self.assertLess(abs(zero.item()), 1e-6)
            self.assertLess(copy.grad.abs().max().item(), 1e-6)
            delta = 1e-2 * torch.randn(11, dtype=torch.float64)          # curvature: Fisher of the tempered teacher
            base = teacher[0, 0].double()
            p = F.softmax(base / T, -1)
            quadratic = .5 * (p * delta * delta).sum() - .5 * (p * delta).sum() ** 2
            one = torch.ones(1, 1, dtype=torch.bool)
            _, near = token_losses((base + delta)[None, None], targets[:1, :1], one, base[None, None], T)
            self.assertAlmostEqual(near.item() / quadratic.item(), 1, delta=.05)
        g = dict(name='g', schedule='growing', anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        c = tiny_config()
        for bad in (0, -1, True, 'two', 101):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, epochs=3, variants=[dict(g, anchor_temperature=bad)]))
        self.assertEqual(optimizer_settings(c, dict(g, anchor_temperature=2))['anchor_temperature'], 2)
        self.assertNotIn('anchor_temperature', optimizer_settings(c, g))      # recorded only when set
        base = dict(schedule='growing', anchor_factor=0, epoch_factor=1, fresh=True, ce=True, init='warm',
                    learning_rate=1e-3, weight_decay=0, warmup_steps=1, lr_decay='cosine', matched_masks=True)
        c['variants'] = [dict(base, name='plain'), dict(base, name='soft', anchor_temperature=2)]
        c.update(epochs=2, baselines=[], generations=2, dropout=.1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            from . import model as model_module
            original, used = model_module.token_losses, {}

            def recording(*args):                    # training passes the temperature; evaluation does not
                if len(args) == 5:
                    used.setdefault(current[0], set()).add(args[4])
                return original(*args)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'), \
                    patch('language_model.tinystory_v2.model.token_losses', recording):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    current[0] = task['id']
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            self.assertEqual((used['soft_s3100'], used['plain_s3100'], used['initial_s3100']), ({2}, {1.0}, {1.0}))
            soft = [read(out / f'soft_s3100/g{g:02d}/metrics.json') for g in (1, 2)]
            plain = [read(out / f'plain_s3100/g{g:02d}/metrics.json') for g in (1, 2)]
            self.assertTrue(all(m['optimizer']['anchor_temperature'] == 2 for m in soft))
            self.assertTrue(all('anchor_temperature' not in m['optimizer'] for m in plain))
            self.assertTrue(all(np.isfinite(m['test_nll']) for m in soft))
        k = dict(config(Path(__file__).with_name('config_warm_kltemp.json')), epochs=21)
        check_recursion(k)
        reference = variant(dict(config(Path(__file__).with_name('config_warm_matched.json'))), 'wm_grow')
        self.assertEqual([v['anchor_temperature'] for v in k['variants']], [.5, 2, 4])
        for v in k['variants']:   # the matched-mask growing anchor of the report, with only the anchor temperature added
            self.assertEqual({key: x for key, x in v.items() if key not in ('name', 'anchor_temperature')},
                             {key: x for key, x in reference.items() if key not in ('name', 'control')})
        self.assertEqual((k['seeds'], k['generations']), ([3100], 6))

    def test_report_averages_over_seeds_that_finished(self):
        """A seed that is still running must not hide the generations another seed has finished."""
        from .analysis import stack_seeds
        scores = stack_seeds([[2.2, 2.1, 2.0, 1.9], [2.2, 2.3]])
        np.testing.assert_allclose(np.nanmean(scores, 0), [2.2, 2.2, 2.0, 1.9])
        self.assertEqual((~np.isnan(scores)).sum(0).tolist(), [2, 2, 1, 1])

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
                    dict(base, init='warm', carry_optimizer=1, **{'lambda': 1}),
                    dict(base, dropout=0.0, **{'lambda': 1}),  # options removed in the cleanup are rejected
                    dict(base, kl_without_dropout=True, **{'lambda': 1}),
                    dict(base, schedule='growing', lambda_max=4)):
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
