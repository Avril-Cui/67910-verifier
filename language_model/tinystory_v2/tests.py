import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from .analysis import Curve
from .common import (BOS, DATA_KEYS, EOS, check_recursion, config, effective_step, file_hash, fresh_rows, growing_meff,
                     lossy_meff, model_config, multiplicity_noise,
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
        # Synthetic multiplicity: M = 1 is the paper's recursion; the optimal schedule gives 1 + n f^2 / s.
        np.testing.assert_allclose(lossy_meff(.5, 5, [0.0] * 4, noise=multiplicity_noise(.5, 1)),
                                   lossy_meff(.5, 5, [0.0] * 4))
        s = multiplicity_noise(.5, 4)
        values, optimal = [1.0], []
        for n in range(1, 5):
            a = .5 * values[-1] / (s + .25 * values[-1])
            optimal.append(1 / a - 1)
            values.append(1 / lossy_meff(.5, optimal, [0.0] * n, noise=s)[-1])
        np.testing.assert_allclose(1 / np.array(values), [1 + n * .25 / s for n in range(5)])
        # effective_step inverts one step of lossy_meff (short root for an undershooting step).
        for a, tau2, noise in ((.1, 0., 1.), (.3, .05, 1.), (.05, 0., .625)):
            previous = 0.6
            current = (1 - .5 * a) ** 2 * (previous + tau2) + a * a * noise
            short, long = effective_step(.5, previous, current, noise, tau2)
            self.assertAlmostEqual(short if a <= .5 * (previous + tau2) / (noise + .25 * (previous + tau2)) else long, a)
        self.assertTrue(np.isnan(effective_step(.5, 1.0, 0.5)[0]))
        many = dict(c, seeds=[3100, 3101])
        self.assertNotIn('distill_s3101', [t['id'] for t in tasks(many, 'recursion')])
        self.assertIn('kl5_s3101', [t['id'] for t in tasks(many, 'recursion')])
        self.assertEqual(len(tasks(c, 'sweep')), len(c['sweep_sizes']))

    def test_larger_model_sweep(self):
        """config_big.json: the main configuration with a model about three times larger, for a learning curve only,
        on the stories the main sweep uses (the order of the stories depends on the seed alone)."""
        main, big = (config(Path(__file__).with_name(name)) for name in ('config.json', 'config_big.json'))
        changed = ('layers', 'width', 'heads', 'seeds', 'sweep_sizes', 'variants')
        self.assertEqual({k: x for k, x in big.items() if k not in changed},
                         {k: x for k, x in main.items() if k not in changed})
        self.assertEqual((big['layers'], big['width'], big['heads'], big['variants']), (12, 384, 6, []))
        self.assertEqual(big['width'] // big['heads'], main['width'] // main['heads'])
        self.assertEqual((big['seeds'], big['sweep_sizes']), ([3100], [10000, 20000, 40000, 80000]))
        self.assertIn(3100, main['seeds'])
        self.assertLessEqual(set(big['sweep_sizes'][:3]), set(main['sweep_sizes']))
        self.assertEqual([t['id'] for t in tasks(big, 'sweep')], [f'sweep_m{m}_s3100' for m in big['sweep_sizes']])
        self.assertEqual(rows_needed(big, 'sweep'), 80000)
        count = lambda c: sum(p.numel() for p in GPT(model_config(c)).parameters())
        self.assertEqual((count(main), count(big)), (8546816, 24636672))
        # The lineage with that model: the matched-mask learner and control of the main runs, read on the larger
        # model's own curve (the sweep must share everything but the recursion-only keys).
        lineage, warm = (config(Path(__file__).with_name(name))
                         for name in ('config_big_lineage.json', 'config_warm_matched.json'))
        self.assertEqual({k: x for k, x in lineage.items() if k not in ('variants', 'generations')},
                         {k: x for k, x in big.items() if k not in ('variants', 'generations')})
        self.assertEqual((lineage['variants'], lineage['generations'], lineage['epochs']),
                         (warm['variants'], warm['generations'], None))
        check_recursion(dict(lineage, epochs=12))
        self.assertEqual([t['id'] for t in tasks(lineage, 'recursion')],
                         ['initial_s3100', 'wmcp_s3100', 'wm_grow_s3100'])

    def test_model_size_lineages(self):
        """Lineages at model sizes below the main one (README: model sizes): the small model's configuration with
        another size and learning rate, for 15 generations. small15 continues the 8-generation run of the small model,
        so only its generation count differs."""
        small = config(Path(__file__).with_name('config_small.json'))
        count = lambda c: sum(p.numel() for p in GPT(model_config(c)).parameters())
        more = config(Path(__file__).with_name('config_small15.json'))
        self.assertEqual({k: x for k, x in more.items() if k != 'generations'},
                         {k: x for k, x in small.items() if k != 'generations'})
        self.assertEqual((small['generations'], more['generations'], count(small)), (8, 15, 657152))
        # The small model's control again with null steps skipped (README: model sizes): the control only, one seed.
        exact = config(Path(__file__).with_name('config_small15_exact.json'))
        self.assertEqual({k: x for k, x in exact.items() if k not in ('seeds', 'variants')},
                         {k: x for k, x in more.items() if k not in ('seeds', 'variants')})
        control = next(v for v in more['variants'] if v['name'] == 'wmcp')
        self.assertEqual((exact['seeds'], exact['variants']), ([3100], [dict(control, null_step_tolerance=1e-7)]))
        check_recursion(dict(exact, epochs=40))
        self.assertEqual([t['id'] for t in tasks(exact, 'recursion')], ['initial_s3100', 'wmcp_s3100'])
        for name, dims, shared, learner, parameters in (('config_size2m.json', (4, 128, 2), 1e-3, 3e-4, 1907456),
                                                        ('config_size4m.json', (6, 192, 3), 6e-4, 2e-4, 4340736)):
            c = config(Path(__file__).with_name(name))
            changed = ('layers', 'width', 'heads', 'learning_rate', 'generations', 'variants')
            self.assertEqual({k: x for k, x in c.items() if k not in changed},
                             {k: x for k, x in small.items() if k not in changed})
            self.assertEqual(((c['layers'], c['width'], c['heads']), c['learning_rate'], c['generations']),
                             (dims, shared, 15))
            self.assertEqual(c['width'] // c['heads'], 64)     # the head width of the main model
            self.assertEqual(c['variants'], [dict(v, learning_rate=learner) for v in small['variants']])
            self.assertAlmostEqual(learner, shared / 3, delta=shared / 20)   # the learner keeps a third of the shared rate
            check_recursion(dict(c, epochs=40))
            self.assertEqual(count(c), parameters)
            # The quick version: one seed (3100) of the learner and of its control.
            one = config(Path(__file__).with_name(name.replace('.json', '1.json')))
            self.assertEqual({k: x for k, x in one.items() if k not in ('seeds', 'variants')},
                             {k: x for k, x in c.items() if k not in ('seeds', 'variants')})
            self.assertEqual((one['seeds'], one['variants']), ([3100], [dict(v, seeds=[3100]) for v in c['variants']]))
            check_recursion(dict(one, epochs=40))
            self.assertEqual([t['id'] for t in tasks(one, 'recursion')], ['initial_s3100', 'wmcp_s3100', 'wm_grow_s3100'])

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
                # Generation 0 does not depend on the fresh fraction: it alone may be reused by a run with another f.
                fifth = root / 'fifth'
                plan(dict(longer, fresh_fraction=.25), 'recursion', data, fifth)
                with self.assertRaises(SystemExit):
                    reuse(first, fifth, ['wcarry'], allow_code_change=True)
                self.assertFalse((fifth / 'initial_s3100').exists())
                self.assertEqual(reuse(first, fifth, [], allow_code_change=True), {})
                self.assertEqual(read(fifth / 'initial_s3100/g00/metrics.json'),
                                 read(first / 'initial_s3100/g00/metrics.json'))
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
        # Past generation 20: each warm40 run continues its seed's matched-mask run, so everything reuse.py compares
        # (shared settings and the learner's training keys) must be equal, and only the horizon grows.
        for name, source in (('config_warm40.json', m), ('config_warm40_s2.json', s2), ('config_warm40_s3.json', s3)):
            longer = dict(config(Path(__file__).with_name(name)), epochs=21)
            check_recursion(longer)
            self.assertEqual((longer['generations'], longer['seeds']), (40, source['seeds']))
            self.assertEqual({k: x for k, x in longer.items() if k not in ('generations', 'seeds', 'baselines', 'variants')},
                             {k: x for k, x in source.items() if k not in ('generations', 'seeds', 'baselines', 'variants')})
            self.assertEqual([v['name'] for v in longer['variants']], ['wm_grow'])
            self.assertEqual(variant(longer, 'wm_grow'),
                             {k: x for k, x in variant(source, 'wm_grow').items() if k != 'control'})
            self.assertEqual([variant_strength(longer, variant(longer, 'wm_grow'), n) for n in (20, 21, 40)],
                             [11., 11.5, 21.])
            self.assertEqual(rows_needed(longer, 'recursion'), 610000)
        # Other fresh fractions: the same learner from the same generation 0 for 6 generations. Only f differs, and
        # with it the anchor schedule (1 + n f^2)/f - 1 and the number of training stories the run needs.
        for name, f, strengths, rows in (('config_warm_f20.json', .2, (4.2, 5.2), 100000),
                                         ('config_warm_f80.json', .8, (1.05, 5.05), 118000)):
            other = dict(config(Path(__file__).with_name(name)), epochs=21)
            check_recursion(other)
            self.assertEqual((other['fresh_fraction'], other['generations'], other['seeds']), (f, 6, [3100]))
            skip = ('generations', 'seeds', 'baselines', 'variants', 'fresh_fraction')
            self.assertEqual({k: x for k, x in other.items() if k not in skip}, {k: x for k, x in m.items() if k not in skip})
            self.assertEqual([v['name'] for v in other['variants']], ['wm_grow'])
            self.assertEqual(variant(other, 'wm_grow'), {k: x for k, x in variant(m, 'wm_grow').items() if k != 'control'})
            np.testing.assert_allclose([variant_strength(other, variant(other, 'wm_grow'), n) for n in (1, 6)], strengths)
            self.assertEqual(rows_needed(other, 'recursion'), rows)
        # Matched copy-only control: the from-scratch control's configuration, for one generation.
        step = config(Path(__file__).with_name('config_copystep.json'))
        control = config(Path(__file__).with_name('config_scratch_control20.json'))
        self.assertEqual((step['generations'], step['seeds']), (1, [3100]))
        self.assertEqual({k: x for k, x in step.items() if k != 'generations'},
                         {k: x for k, x in control.items() if k != 'generations'})
        check_recursion(dict(step, epochs=21))
        # The same step on the learner's own contexts: the batch keeps the fresh stories of the learner's next generation.
        learner, order = config(Path(__file__).with_name('config_growing20.json')), np.arange(200000)
        for k in (0, 1, 3, 5, 8, 11, 15, 19):
            mix = config(Path(__file__).with_name(f'config_copymix_g{k:02d}.json'))
            (only,) = mix['variants']
            self.assertEqual({key: x for key, x in mix.items() if key != 'variants'},
                             {key: x for key, x in step.items() if key != 'variants'})
            self.assertEqual(only, dict(step['variants'][0], name='copymixctx2ep2', fresh=True, fresh_start=10000 + 5000 * k))
            check_recursion(dict(mix, epochs=21))
            np.testing.assert_array_equal(fresh_rows(order, mix, only, 1), reference_rows(order, learner, k + 1, 'kl'))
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

    def test_null_step_tolerance(self):
        """null_step_tolerance: a step whose loss is at rounding level is not applied. A copy-only fit with matched
        masks then stays at its teacher bit for bit, where AdamW's carried momentum would otherwise move it, and a
        fit with a cross-entropy term is unchanged."""
        import copy
        from .common import optimizer_settings
        c = tiny_config()
        c.update(dropout=.5)
        rows = np.array([[BOS, 4, 5, EOS, 0], [BOS, 7, EOS, 0, 0], [BOS, 6, 7, 8, EOS]], dtype=np.uint16)
        sizes = np.array([3, 2, 4], dtype=np.uint16)
        device = torch.device('cpu')
        monitor = lambda m: dict(validation_nll=0.0)
        warm = dict(learning_rate=1e-2, weight_decay=0, warmup_steps=1, lr_decay='cosine', carry_optimizer=True,
                    matched_masks=True)
        same = lambda a, b: all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            root = Path(directory)
            seed_all(19)
            teacher = GPT(c)
            ok, _ = fit(teacher, None, rows, sizes, 0, c, 11, root / 'g0.pt', device, lambda: False, 2, monitor,
                        optimizer_out=root / 'g0_opt.pt')                 # a cross-entropy fit: leaves momentum behind
            self.assertTrue(ok)
            state = lambda: torch.load(root / 'g0_opt.pt', weights_only=False)

            def copy_only(name, optim):
                seed_all(23)
                student = copy.deepcopy(teacher).requires_grad_(True)   # fit freezes its teacher
                ok, history = fit(student, teacher, rows, sizes, 1.0, c, 11, root / f'{name}.pt', device,
                                  lambda: False, 2, monitor, ce_weight=0.0, optim=optim, optimizer_state=state(),
                                  optimizer_out=root / f'{name}_opt.pt')
                self.assertTrue(ok)
                return student, history

            moved, history = copy_only('plain', warm)
            self.assertFalse(same(moved, teacher))                       # the carried momentum moves an exact copy
            self.assertNotIn('null_steps', history[0])
            kept, history = copy_only('skip', dict(warm, null_step_tolerance=1e-7))
            self.assertTrue(same(kept, teacher))                         # every step skipped: still the teacher
            self.assertEqual([r['null_steps'] for r in history], [r['step'] // r['epoch'] for r in history])
            before, after = state()['state'], torch.load(root / 'skip_opt.pt', weights_only=False)['state']
            self.assertTrue(all(torch.equal(before[k]['exp_avg'], after[k]['exp_avg'])
                                and before[k]['step'] == after[k]['step'] for k in before))

            def learner(name, optim):                                     # with a cross-entropy term nothing is skipped
                seed_all(23)
                student = copy.deepcopy(teacher).requires_grad_(True)   # fit freezes its teacher
                ok, history = fit(student, teacher, rows, sizes, 1.0, c, 11, root / f'{name}.pt', device,
                                  lambda: False, 2, monitor, optim=optim, optimizer_state=state())
                self.assertTrue(ok)
                return student, history

            plain, _ = learner('learn', warm)
            skipping, history = learner('learn_skip', dict(warm, null_step_tolerance=1e-7))
            self.assertTrue(same(plain, skipping))
            self.assertEqual([r['null_steps'] for r in history], [0, 0])
        g = dict(name='g', schedule='growing', anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        c = tiny_config()
        for bad in (0, -1e-7, True, 'small', 1e-3):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, epochs=3, variants=[dict(g, null_step_tolerance=bad)]))
        check_recursion(dict(c, epochs=3, variants=[dict(g, null_step_tolerance=1e-7)]))
        self.assertEqual(optimizer_settings(c, dict(g, null_step_tolerance=1e-7))['null_step_tolerance'], 1e-7)
        self.assertNotIn('null_step_tolerance', optimizer_settings(c, g))     # recorded only when set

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

    def test_diagnostic_variants(self):
        """The oracle variants train on what they say: fresh rows only, all real data so far with early stopping, and
        the previous generation's real stories as extra KL contexts."""
        f = .5
        grow = dict(anchor_factor=1, epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                    weight_decay=0, warmup_steps=1, lr_decay='cosine', carry_optimizer=True, matched_masks=True)
        variants = [dict(grow, name='only', schedule='growing_fresh', batch='fresh'),
                    dict(name='archive', **{'lambda': 0}, anchor_factor=0, epoch_factor=1, fresh=True, ce=True,
                         init='warm', batch='cumulative', early_stop=True),
                    dict(grow, name='prev', schedule='growing', anchor_previous_real=True),
                    dict(grow, name='plain', schedule='growing')]
        c = dict(tiny_config(), epochs=2, baselines=[], generations=2, dropout=.1, variants=variants)
        check_recursion(c)
        self.assertEqual([variant_strength(c, variants[0], n) for n in (1, 2, 3)], [2.0, 3.0, 4.0])   # (1 + n f)/f - 1
        self.assertEqual(variant_strength(c, variants[3], 2), (1 + 2 * f * f) / f - 1)
        base = dict(name='bad', anchor_factor=0, epoch_factor=1, fresh=True, ce=True)
        for bad in (dict(base, batch='all', **{'lambda': 1}),
                    dict(base, batch='fresh', fresh=False, ce=False, **{'lambda': 1}),
                    dict(base, batch='fresh', synthetic_temperature=.5, **{'lambda': 1}),
                    dict(base, batch='cumulative', **{'lambda': 1}),               # the archive oracle has no anchor
                    dict(base, batch='cumulative', anchor_factor=1, **{'lambda': 0}),
                    dict(base, early_stop=True, lr_decay='cosine', **{'lambda': 1}),
                    dict(base, early_stop=1, **{'lambda': 1}),
                    dict(base, anchor_previous_real=True, **{'lambda': 0})):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[bad]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            from . import run as run_module
            original, calls = run_module.fit, {}

            def recording(model, teacher, rows, lengths, strength, c_, seed, checkpoint, device, stop, epochs, monitor,
                          **kw):
                anchor = kw.get('anchor')
                calls.setdefault(current[0], []).append(dict(
                    rows=len(rows), anchor=0 if anchor is None else len(anchor[0]), strength=strength, epochs=epochs,
                    early=kw.get('early_stop', False), teacher=teacher is not None))
                return original(model, teacher, rows, lengths, strength, c_, seed, checkpoint, device, stop, epochs,
                                monitor, **kw)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'), \
                    patch('language_model.tinystory_v2.run.fit', recording):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    current[0] = task['id']
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            n, fresh = c['stories'], 2                                    # N = 4 stories, fN = 2 fresh
            only, archive, prev, plain = (calls[f'{k}_s3100'] for k in ('only', 'archive', 'prev', 'plain'))
            self.assertEqual([(x['rows'], x['anchor'], x['strength']) for x in only], [(fresh, n, 2.0), (fresh, n, 3.0)])
            self.assertEqual([(x['rows'], x['anchor'], x['teacher'], x['early'], x['epochs']) for x in archive],
                             [(n + fresh, 0, False, True, c['max_epochs']), (n + 2 * fresh, 0, False, True, c['max_epochs'])])
            self.assertEqual([(x['rows'], x['anchor']) for x in prev], [(n, n + n), (n, n + fresh)])   # + N, then + fN
            self.assertEqual([(x['rows'], x['anchor'], x['early']) for x in plain], [(n, n, False)] * 2)
            read_metrics = lambda name, g: read(out / f'{name}_s3100/g{g:02d}/metrics.json')
            m = read_metrics('archive', 2)
            self.assertEqual((m['batch'], m['early_stop'], m['recursive_stories'], m['training_stories']),
                             ('cumulative', True, 0, n + 2 * fresh))
            self.assertIn(m['diagnostics']['best_epoch'], range(1, c['max_epochs'] + 1))
            self.assertEqual(sum(r['selected'] for r in m['history']), 1)
            self.assertFalse((out / 'archive_s3100/g02/training.pt.best').exists())
            self.assertNotIn('synthetic_stories', m['diagnostics'])
            m = read_metrics('only', 1)
            self.assertEqual((m['batch'], m['recursive_stories'], m['reference_stories']), ('fresh', 0, fresh))
            self.assertNotIn('synthetic_stories', m['diagnostics'])
            self.assertTrue(read_metrics('prev', 1)['anchor_previous_real'])
            self.assertNotIn('batch', read_metrics('plain', 1))                  # recorded only when set
            # The archive oracle's rows are the first M_n stories of the seeded order: the sweep subset of that size.
            rows = np.load(data / 'train.npy')
            order = np.random.default_rng(3100).permutation(len(rows))
            np.testing.assert_array_equal(np.sort(order[:n + fresh]),
                                          np.sort(np.concatenate([reference_rows(order, c, g, 'kl') for g in (0, 1)])))
        from .analysis import describe
        self.assertEqual(describe(c, dict(method='kl', variant='archive'))[1], 'archive')
        self.assertEqual(describe(c, dict(method='kl', variant='only'))[1], 'archive')
        self.assertEqual(describe(c, dict(method='kl', variant='prev'))[1], 'growing')

    def test_batch_size_from_a_later_generation(self):
        """A batch-'fresh' variant with fresh_count trains on that many unseen stories, and start_from.py makes a
        later generation of an earlier run the starting model of a new run."""
        from .common import rows_needed
        from .engaging.start_from import start_from
        grow = dict(anchor_factor=1, epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                    weight_decay=0, warmup_steps=1, lr_decay='cosine', carry_optimizer=True, matched_masks=True)
        first_c = dict(tiny_config(), epochs=2, baselines=[], generations=2, dropout=.1,
                       variants=[dict(grow, name='plain', schedule='growing')])
        sized = dict(grow, batch='fresh', fresh_start=8, **{'lambda': 2.5})        # N + 2 fN = 8 stories seen
        c = dict(first_c, generations=1, variants=[dict(sized, name='b3', fresh_count=3), dict(sized, name='b6', fresh_count=6)])
        check_recursion(c)
        self.assertEqual(rows_needed(c, 'recursion'), max(rows_needed(dict(c, variants=[]), 'recursion'), 8 + 6))
        for bad in (dict(sized, name='bad', fresh_count=3, batch='mixed'), dict(sized, name='bad', fresh_count=0),
                    dict(sized, name='bad', fresh_count=3, fresh_start=2), dict(sized, name='bad', fresh_count=2.5)):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[bad]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, sweep, first, out = root / 'data', root / 'sweep', root / 'first', root / 'out'
            fixture(data, c)
            from . import run as run_module
            original, calls = run_module.fit, {}

            def recording(model, teacher, rows, lengths, *args, **kw):
                calls[current[0]] = dict(rows=np.array(rows), start={k: v.clone() for k, v in model.state_dict().items()})
                return original(model, teacher, rows, lengths, *args, **kw)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(first_c, 'sweep', data, sweep)
                for task in tasks(first_c, 'sweep'):
                    self.assertTrue(run(first_c, 'sweep', data, sweep, task, 9999, allow_cpu=True))
                plan(first_c, 'recursion', data, first, sweep)
                for task in tasks(first_c, 'recursion'):
                    self.assertTrue(run(first_c, 'recursion', data, first, task, 9999, allow_cpu=True))
                plan(c, 'recursion', data, out, sweep)
                with self.assertRaises(SystemExit):
                    start_from(first, 'plain_s{seed}/g03', out)                       # no such generation
                with self.assertRaises(SystemExit):
                    start_from(sweep, 'sweep_m8_s{seed}/fit', out)                    # no AdamW state to carry
                start_from(first, 'plain_s{seed}/g02', out)
                start_from(first, 'plain_s{seed}/g02', out)                           # rerunning is safe
                with self.assertRaises(SystemExit):
                    start_from(first, 'plain_s{seed}/g01', out)                       # a different model is refused
                # A learning-curve model as the starting model: no AdamW state, so the learner does not carry one.
                fresh_adam = {k: x for k, x in sized.items() if k != 'carry_optimizer'}
                c2 = dict(c, variants=[dict(fresh_adam, name='r3', fresh_count=3)])
                plan(c2, 'recursion', data, root / 'out2', sweep)
                start_from(sweep, 'sweep_m8_s3100/fit', root / 'out2')              # one model for every seed
                resolved2, value2 = inputs(root / 'out2')
                for task in value2['tasks']:
                    self.assertTrue(run(resolved2, 'recursion', data, root / 'out2', task, 9999, allow_cpu=True))
                report(root / 'out2')
                resolved, value = inputs(out)
                with patch('language_model.tinystory_v2.run.fit', recording):
                    for task in value['tasks']:
                        current[0] = task['id']
                        self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
                report(out)
            self.assertNotIn('initial_s3100', calls)                                  # generation 0 is not retrained
            self.assertEqual(read(out / 'initial_s3100/g00/metrics.json'), read(first / 'plain_s3100/g02/metrics.json'))
            self.assertTrue((out / 'initial_s3100/g00/optimizer.pt').is_file())
            self.assertFalse(list((out / 'initial_s3100/g00').glob('*.npy')))
            rows = np.load(data / 'train.npy')
            order = np.random.default_rng(3100).permutation(len(rows))
            previous = torch.load(first / 'plain_s3100/g02/model.pt', weights_only=True)
            for name, count in (('b3', 3), ('b6', 6)):
                call = calls[f'{name}_s3100']
                expected = rows[order[8:8 + count]]
                np.testing.assert_array_equal(np.sort(call['rows'][:, 1]), np.sort(expected[:, 1]))
                for k, v in previous.items():                                         # starts from the copied model
                    torch.testing.assert_close(call['start'][k], v, rtol=0, atol=0)
                m = read(out / f'{name}_s3100/g01/metrics.json')
                self.assertEqual((m['fresh_count'], m['fresh_start'], m['reference_stories'], m['recursive_stories'],
                                  m['strength'], m['initialization']), (count, 8, count, 0, 2.5, 'previous'))
            seen = np.concatenate([reference_rows(order, first_c, g, 'kl') for g in (0, 1, 2)])
            self.assertFalse(set(order[8:14]) & set(seen))                            # none was seen by the start model
            self.assertEqual(read(out / 'start.json')['initial_s3100']['checkpoint_hash'],
                             read(first / 'plain_s3100/g02/metrics.json')['checkpoint_hash'])
            reference = read(sweep / 'sweep_m8_s3100/fit/metrics.json')
            m = read(root / 'out2/r3_s3100/g01/metrics.json')
            self.assertEqual((m['reference_stories'], m['initialization']), (3, 'previous'))
            self.assertFalse(m['optimizer']['carry_optimizer'])
            self.assertFalse((root / 'out2/initial_s3100/g00/optimizer.pt').exists())
            self.assertAlmostEqual(next(iter(read(root / 'out2/summary.json')['methods'].values()))['test_nll'][0],
                                   reference['test_nll'])
            summary = read(out / 'summary.json')                                      # generation 0 is the start model
            label = next(k for k in summary['methods'] if '3 fresh stories per generation' in k)
            self.assertAlmostEqual(summary['methods'][label]['test_nll'][0],
                                   read(first / 'plain_s3100/g02/metrics.json')['test_nll'])
            self.assertNotIn('theory_meff_over_N', summary['methods'][label])

    def test_copy_step_on_the_learners_contexts(self):
        """A mixed variant with fresh_start and no cross-entropy, started from generation K of a mixed learner, is
        anchored on that learner's batch of generation K+1: its own fN fresh stories plus synthetic ones."""
        from .engaging.start_from import start_from
        scratch = dict(anchor_factor=1, epoch_factor=1, fresh=True)
        first_c = dict(tiny_config(), epochs=2, baselines=[], generations=2,
                       variants=[dict(scratch, name='plain', schedule='growing', ce=True)])
        n, fresh = first_c['stories'], round(first_c['stories'] * first_c['fresh_fraction'])
        seen = n + 2 * fresh                                  # real stories that generation 2 of `plain` has received
        copy = dict(scratch, name='copymix', ce=False, fresh_start=seen, **{'lambda': 1})
        c = dict(first_c, generations=1, variants=[copy])
        check_recursion(c)
        self.assertEqual(rows_needed(c, 'recursion'), max(rows_needed(dict(c, variants=[]), 'recursion'), seen + fresh))
        for bad in (dict(copy, fresh=False), dict(copy, fresh_start=n - 1), dict(copy, fresh_start=float(seen))):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[bad]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, sweep, first, out = root / 'data', root / 'sweep', root / 'first', root / 'out'
            fixture(data, c)
            from . import run as run_module
            original, calls = run_module.fit, {}

            def recording(model, teacher, rows, lengths, strength, *args, **kw):
                calls[current[0]] = dict(rows=np.array(rows), teacher=teacher is not None, strength=strength,
                                         ce_weight=kw['ce_weight'], anchor=len(kw['anchor'][0]))
                return original(model, teacher, rows, lengths, strength, *args, **kw)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(first_c, 'sweep', data, sweep)
                for task in tasks(first_c, 'sweep'):
                    self.assertTrue(run(first_c, 'sweep', data, sweep, task, 9999, allow_cpu=True))
                plan(first_c, 'recursion', data, first, sweep)
                for task in tasks(first_c, 'recursion'):
                    self.assertTrue(run(first_c, 'recursion', data, first, task, 9999, allow_cpu=True))
                plan(c, 'recursion', data, out, sweep)
                start_from(first, 'plain_s{seed}/g02', out)
                resolved, value = inputs(out)
                with patch('language_model.tinystory_v2.run.fit', recording):
                    for task in value['tasks']:
                        current[0] = task['id']
                        self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
                report(out)
            self.assertNotIn('initial_s3100', calls)                                  # generation 0 is not retrained
            rows = np.load(data / 'train.npy')
            order = np.random.default_rng(3100).permutation(len(rows))
            call = calls['copymix_s3100']
            # The fresh rows come first in the batch: they are the stories `plain` would receive at generation 3.
            np.testing.assert_array_equal(call['rows'][:fresh], rows[order[seen:seen + fresh]])
            np.testing.assert_array_equal(order[seen:seen + fresh],
                                          reference_rows(order, dict(first_c, generations=3), 3, 'kl'))
            past = np.concatenate([reference_rows(order, first_c, g, 'kl') for g in (0, 1, 2)])
            self.assertFalse(set(order[seen:seen + fresh]) & set(past))               # none was seen by the start model
            self.assertEqual((len(call['rows']), call['teacher'], call['strength'], call['ce_weight'], call['anchor']),
                             (n, True, 1, 0.0, n))
            m = read(out / 'copymix_s3100/g01/metrics.json')
            self.assertEqual((m['fresh_start'], m['reference_stories'], m['recursive_stories'], m['ce_weight'],
                              m['strength'], m['anchor_stories'], m['initialization']),
                             (seen, fresh, n - fresh, 0.0, 1, n, 'random'))
            summary = read(out / 'summary.json')                                      # generation 0 is the start model
            self.assertAlmostEqual(next(iter(summary['methods'].values()))['test_nll'][0],
                                   read(first / 'plain_s3100/g02/metrics.json')['test_nll'])

    def test_shrink_perturb(self):
        """shrink_perturb starts each warm generation from s * previous + e * fresh init; the teacher is unchanged."""
        grow = dict(anchor_factor=1, epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                    weight_decay=0, warmup_steps=1, lr_decay='cosine', matched_masks=True, schedule='growing')
        variants = [dict(grow, name='half', shrink_perturb=[.5, 0]), dict(grow, name='noisy', shrink_perturb=[.9, .1]),
                    dict(grow, name='plain')]
        c = dict(tiny_config(), epochs=1, baselines=[], generations=2, dropout=.1, variants=variants)
        check_recursion(c)
        for bad in ([.5], [0, .1], [1.5, 0], [.5, -1], [True, 0], 0.5):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[dict(grow, name='bad', shrink_perturb=bad)]))
        with self.assertRaises(ValueError):
            check_recursion(dict(c, variants=[dict(grow, name='bad', init='scratch', shrink_perturb=[.5, 0])]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            from . import run as run_module
            original, calls = run_module.fit, {}

            def recording(model, teacher, *args, **kw):
                calls.setdefault(current[0], []).append(dict(
                    start={k: x.clone() for k, x in model.state_dict().items()},
                    teacher=None if teacher is None else {k: x.clone() for k, x in teacher.state_dict().items()}))
                return original(model, teacher, *args, **kw)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'), \
                    patch('language_model.tinystory_v2.run.fit', recording):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    current[0] = task['id']
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            load = lambda path: torch.load(path, weights_only=True)
            for g in (1, 2):
                previous = load(out / ('initial_s3100/g00/model.pt' if g == 1 else f'half_s3100/g01/model.pt'))
                call = calls['half_s3100'][g - 1]
                names = [n for n, _ in run_module.load_model(c, torch.device('cpu')).named_parameters()]
                for n in names:
                    torch.testing.assert_close(call['start'][n], .5 * previous[n])
                    torch.testing.assert_close(call['teacher'][n], previous[n])
            noisy, plain = calls['noisy_s3100'][0], calls['plain_s3100'][0]
            gen0 = load(out / 'initial_s3100/g00/model.pt')
            for n in names:
                torch.testing.assert_close(plain['start'][n], gen0[n])
            self.assertTrue(any(not torch.allclose(noisy['start'][n], .9 * gen0[n]) for n in names))
            self.assertEqual(read(out / 'noisy_s3100/g01/metrics.json')['shrink_perturb'], [.9, .1])
            self.assertNotIn('shrink_perturb', read(out / 'plain_s3100/g01/metrics.json'))

    def test_diagonal_fisher_is_the_kl_curvature(self):
        """diagonal_fisher estimates the per-token Fisher of the model's predictive (summed over labels)."""
        from .model import diagonal_fisher, load_model, tensors
        c = dict(tiny_config(), microbatch=2)
        torch.manual_seed(0)
        model = load_model(c, torch.device('cpu'))
        rng = np.random.default_rng(0)
        row = np.zeros((1, c['length'] + 1), dtype=np.uint16)
        row[0, :4] = rng.integers(4, c['vocab_size'], 4)
        size = np.array([3], dtype=np.uint16)
        # Exact: sum over positions and labels of p(y) grad log p(y) squared, per token.
        model.eval()
        ids, mask = tensors(row, size, torch.device('cpu'))
        exact = [torch.zeros_like(p) for p in model.parameters()]
        for position in range(3):
            logp = F.log_softmax(model(ids[:, :-1])[0, position].float(), -1)
            for y in range(c['vocab_size']):
                model.zero_grad()
                logp[y].backward(retain_graph=True)
                for e, p in zip(exact, model.parameters()):
                    e += logp[y].exp().item() * p.grad ** 2
        exact = [e / 3 for e in exact]
        many = np.repeat(row, 600, 0), np.repeat(size, 600)
        estimate = diagonal_fisher(model, *many, c, torch.device('cpu'), seed=1)
        total = lambda ws: sum(float(w.sum()) for w in ws)
        self.assertAlmostEqual(total(estimate) / total(exact), 1, delta=.1)
        big = max(range(len(exact)), key=lambda i: float(exact[i].sum()))
        self.assertAlmostEqual(float(estimate[big].sum() / exact[big].sum()), 1, delta=.15)

    def test_weight_space_anchor(self):
        """anchor_space ewc/l2: no KL in the fit, a penalty around the previous weights weighted by its Fisher."""
        grow = dict(anchor_factor=1, epoch_factor=1, fresh=True, ce=True, init='warm', learning_rate=1e-3,
                    weight_decay=0, warmup_steps=1, lr_decay='cosine', schedule='growing')
        variants = [dict(grow, name='ewc', anchor_space='ewc'), dict(grow, name='iso', anchor_space='l2'),
                    dict(grow, name='kl', matched_masks=True)]
        c = dict(tiny_config(), epochs=1, baselines=[], generations=1, dropout=.1, variants=variants)
        check_recursion(c)
        for bad in (dict(grow, name='b', anchor_space='fisher'), dict(grow, name='b', anchor_space='ewc', init='scratch'),
                    dict(grow, name='b', anchor_space='ewc', matched_masks=True),
                    dict(grow, name='b', anchor_space='l2', schedule='constant', **{'lambda': 0})):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, variants=[bad]))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / 'data', root / 'out'
            fixture(data, c)
            from . import run as run_module
            original, calls = run_module.fit, {}

            def recording(model, teacher, *args, **kw):
                calls[current[0]] = dict(teacher=teacher, anchor=kw.get('anchor'), weights=kw.get('weight_anchor'))
                return original(model, teacher, *args, **kw)

            current = [None]
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                    patch('torch.cuda.is_available', return_value=False), patch('builtins.print'), \
                    patch('language_model.tinystory_v2.run.fit', recording):
                plan(c, 'recursion', data, out)
                resolved, value = inputs(out)
                for task in value['tasks']:
                    current[0] = task['id']
                    self.assertTrue(run(resolved, 'recursion', data, out, task, 9999, allow_cpu=True))
            from .model import load_model
            gen0 = torch.load(out / 'initial_s3100/g00/model.pt', weights_only=True)
            names = [n for n, _ in load_model(c, torch.device('cpu')).named_parameters()]
            for name in ('ewc', 'iso'):
                call = calls[f'{name}_s3100']
                self.assertIsNone(call['teacher'])
                self.assertIsNone(call['anchor'])
                center, precision = call['weights']
                for n, c0, w in zip(names, center, precision):
                    torch.testing.assert_close(c0, gen0[n].float())
                    self.assertTrue(bool((w >= 0).all()))
                m = read(out / f'{name}_s3100/g01/metrics.json')
                self.assertEqual(m['anchor_space'], name if name == 'ewc' else 'l2')
                self.assertGreater(m['diagnostics']['fisher_mean'], 0)
                self.assertIn('train_penalty', m['history'][-1])
                self.assertFalse((out / f'{name}_s3100/g01/fisher.pt').exists())
            iso = calls['iso_s3100']['weights'][1]
            self.assertEqual(len({round(float(w.flatten()[0]), 12) for w in iso}), 1)          # one value everywhere
            ewc = calls['ewc_s3100']['weights'][1]
            self.assertAlmostEqual(sum(float(w.sum()) for w in iso), sum(float(w.sum()) for w in ewc), places=3)
            self.assertIsNotNone(calls['kl_s3100']['teacher'])
            self.assertIsNone(calls['kl_s3100']['weights'])

    def test_strength_factor(self):
        """strength_factor multiplies every generation's anchor strength; it is checked and shown in the label."""
        from .analysis import describe
        from .common import variant_strength
        c = dict(tiny_config(), fresh_fraction=.5, epochs=2)
        base = dict(name='a', anchor_factor=0, epoch_factor=1, fresh=True, ce=True, init='warm')
        for v in (dict(base, schedule='growing'), dict(base, schedule='growing_fresh'), dict(base, **{'lambda': 3})):
            for g in (1, 4):
                self.assertAlmostEqual(variant_strength(c, dict(v, strength_factor=4), g), 4 * variant_strength(c, v, g))
        for bad in (0, -1, True, '4'):
            with self.assertRaises(ValueError):
                check_recursion(dict(c, baselines=[], variants=[dict(base, schedule='growing', strength_factor=bad)]))
        good = dict(c, baselines=[], variants=[dict(base, schedule='growing', strength_factor=16)])
        check_recursion(good)
        self.assertIn('anchor strength x16', describe(good, dict(method='kl', variant='a'))[0])

    def test_ensemble_scores_averages(self):
        """ensemble.py: single-model NLLs match the saved ones, averaging a model with itself changes nothing, and
        the mixture of different models is never worse than their mean NLL (Jensen)."""
        from .ensemble import analyze
        c = dict(tiny_config(), baselines=[], seeds=[3100, 3101])
        c['variants'] = [{k: x for k, x in v.items() if k != 'control'} for v in c['variants'] if v['name'] == 'wmgrow']
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, pool = root / 'data', root / 'pool'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'sweep', data, pool / 'sweep')
                for task in tasks(c, 'sweep'):
                    self.assertTrue(run(c, 'sweep', data, pool / 'sweep', task, 9999, allow_cpu=True))
                plan(c, 'recursion', data, pool / 'run', pool / 'sweep')
                resolved, value = inputs(pool / 'run')
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, pool / 'run', task, 9999, allow_cpu=True))
                kw = dict(task='wmgrow', generations=(0, 2, 9), sweep='sweep')
                two = analyze(pool, data, root / 'a', torch.device('cpu'), [('run', 3100), ('run', 3101)], **kw)
                same = analyze(pool, data, root / 'b', torch.device('cpu'), [('run', 3100), ('run', 3100)], **kw)
            self.assertEqual(sorted(two['generations']), ['0', '2'])                   # generation 9 does not exist
            for g, folder in (('0', 'initial_s{}/g00'), ('2', 'wmgrow_s{}/g02')):
                row = two['generations'][g]
                saved = [read(pool / 'run' / folder.format(s) / 'metrics.json')['test_nll'] for s in (3100, 3101)]
                np.testing.assert_allclose(row['single_nll'], saved, atol=1e-5)
                self.assertLessEqual(row['mixture_nll'][0], np.mean(saved) + 1e-9)
                again = same['generations'][g]
                np.testing.assert_allclose(again['mixture_nll'], again['single_nll'][:1], atol=1e-9)
                np.testing.assert_allclose(again['product_nll'], again['single_nll'][:1], atol=1e-9)
            self.assertEqual(read(root / 'a/ensemble.json'), two)

    def test_memory_counts_and_tilts(self):
        """memory.py, the pieces: counts add over stories and total the tokens; the provenance-free correction
        recovers the real counts when the reference sample repeats the synthetic stories; a memory that agrees with
        the model, an empty group and a huge strength give no tilt; and the tilted NLL is the stated formula."""
        from .memory import corrected, count, expected, fit_centers, score, tilts
        c = dict(vocab_size=30, length=6, layers=1, width=8, heads=2, dropout=0.0, eval_batch=3)
        device, settings = torch.device('cpu'), dict(groups=[2, 3], cluster_tokens=1000, cluster_iterations=5)
        seed_all(0)
        frozen, model = GPT(c).eval(), GPT(c).eval()
        rng = np.random.default_rng(0)
        lengths = rng.integers(2, 7, size=20).astype(np.uint16)
        rows = np.zeros((20, 7), dtype=np.uint16)
        rows[:, 0] = BOS
        for row, size in zip(rows, lengths):
            row[1:size] = rng.integers(3, 30, size=size - 1)
            row[size] = EOS
        centers = fit_centers(frozen, rows, lengths, c, settings, device, 0)
        self.assertEqual({g: tuple(x.shape) for g, x in centers.items()}, {2: (2, 8), 3: (3, 8)})
        real, written = count(frozen, centers, rows[:8], lengths[:8], c, device), \
            count(frozen, centers, rows[8:], lengths[8:], c, device)
        batch = count(frozen, centers, rows, lengths, c, device)
        for g in centers:
            self.assertEqual(batch[g].sum().item(), int(lengths.sum()))
            self.assertEqual(batch[g].sum(0)[:2].sum().item(), 0)                    # PAD and BOS are never targets
            torch.testing.assert_close(batch[g], real[g] + written[g])
            torch.testing.assert_close(batch[2].sum(0), batch[g].sum(0))            # same tokens, other grouping
            # the reference sample is the synthetic stories three times over: the correction is exact
            reference = count(frozen, centers, np.tile(rows[8:], (3, 1)), np.tile(lengths[8:], 3), c, device)
            torch.testing.assert_close(corrected(batch[g], reference[g], 12, 36), real[g])
        side = expected(frozen, centers, model, rows, lengths, c, device)
        for g in centers:
            self.assertEqual(tuple(side[g].shape), (2, g, 30))
            # one unit per context; the sum of float32 probabilities is exact only to about 1e-6 per unit
            self.assertAlmostEqual(side[g][0].sum().item(), int(lengths[0::2].sum()), places=4)
            self.assertAlmostEqual(side[g][1].sum().item(), int(lengths[1::2].sum()), places=4)
        whole = side[3].sum(0)
        # zero up to rounding (a log-ratio of equal numbers can differ from 0 by one unit in the last place)
        self.assertLess(tilts(3 * whole, whole, [1, 50]).abs().max().item(), 1e-9)      # the memory agrees with the model
        self.assertLess(tilts(torch.zeros_like(whole), whole, [1]).abs().max().item(), 1e-9)   # no evidence
        self.assertLess(tilts(batch[3], whole, [1e12]).abs().max().item(), 1e-6)       # infinite shrinkage
        hand = tilts(torch.tensor([[30., 10.], [-5., 8.], [7., 7.]], dtype=torch.float64),
                     torch.tensor([[4., 4.], [1., 3.], [0., 0.]], dtype=torch.float64), [10.])
        np.testing.assert_allclose(hand[0, 0], np.log([40 / 30, 20 / 30]), rtol=1e-6)
        np.testing.assert_allclose(hand[0, 1], np.log([10 / 12, 18 / 16]), rtol=1e-6)   # the negative cell counts as 0
        np.testing.assert_allclose(hand[0, 2], [0, 0])                                 # no model-side contexts
        tilt = {g: torch.stack([tilts(batch[g], side[g].sum(0), [1., 5.]), torch.zeros(2, g, 30)]) for g in centers}
        plain, sums, tokens = score(model, frozen, centers, tilt, rows, lengths, c, device)
        self.assertEqual(tokens, int(lengths.sum()))
        ids = torch.as_tensor(rows.astype(np.int64))
        mask = torch.arange(6)[None, :] < torch.as_tensor(lengths.astype(np.int64))[:, None]
        with torch.no_grad():
            logp = F.log_softmax(model(ids[:, :-1])[mask], -1)
            group = (F.normalize(frozen(ids[:, :-1], features_only=True)[mask], dim=-1) @ centers[3].T).argmax(-1)
        targets = ids[:, 1:][mask]
        self.assertAlmostEqual(plain, -logp[torch.arange(len(targets)), targets].sum().item(), places=4)
        direct = F.log_softmax(logp + tilt[3][0, 1][group], -1)
        self.assertAlmostEqual(sums[3][0, 1].item(), -direct[torch.arange(len(targets)), targets].sum().item(), places=4)
        for g in centers:
            np.testing.assert_allclose(sums[g][1], plain, rtol=1e-6)                   # zero tilt is the model itself
            self.assertLess(sums[g][0, 0].item(), plain)   # counts of the scored stories themselves do help on them

    def test_memory_corrects_a_miscalibrated_model(self):
        """memory.py, the statistics: stories come from a peaked 'true' model while the LM is nearly uniform. A count
        memory repairs much of the gap; counts corrected without provenance over two batches do about as well as
        the real counts, better than one batch's, and their sum over tokens estimates the real token count."""
        from .memory import ARMS, corrected, count, evaluate, fit_centers
        from .model import sample
        c = dict(vocab_size=40, length=8, layers=1, width=8, heads=2, dropout=0.0, eval_batch=64, generation_batch=256)
        device = torch.device('cpu')
        settings = dict(groups=[4], cluster_tokens=5000, cluster_iterations=10, strengths=[1, 8, 64])
        seed_all(1)
        truth, lm = GPT(c).eval(), GPT(c).eval()
        with torch.no_grad():
            truth.tokens.weight.mul_(60)
        with tempfile.TemporaryDirectory() as directory, patch('builtins.print'):
            draw = lambda model, n, seed, name: sample(model, n, c, seed, Path(directory) / name, device, lambda: False)
            real = [draw(truth, 400, 10 + i, f'real{i}') for i in range(2)]
            synthetic = [draw(lm, 400, 20 + i, f'synthetic{i}') for i in range(2)]
            reference = [draw(lm, 1600, 30 + i, f'reference{i}') for i in range(2)]
            splits = dict(validation=draw(truth, 400, 40, 'validation'), test=draw(truth, 400, 41, 'test'))
            centers = fit_centers(lm, *real[0], c, settings, device, 0)
            tables = lambda stories: count(lm, centers, *stories, c, device)[4]
            oracle = [tables(x) for x in real]
            evidence = [corrected(oracle[i] + tables(synthetic[i]), tables(reference[i]), 400, 1600) for i in range(2)]
            memory = {4: dict(reset=evidence[1], cumulative=evidence[0] + evidence[1], oracle=oracle[0] + oracle[1])}
            row = evaluate(lm, lm, centers, memory, splits, c, settings, device)
        self.assertEqual(sorted(row['4']), sorted(ARMS))
        lm_nll, arm = row['lm']['test_nll'], row['4']
        self.assertGreater(lm_nll - arm['oracle']['selected_test_nll'], 0.2)
        self.assertGreater(lm_nll - arm['cumulative']['selected_test_nll'], 0.9 * (lm_nll - arm['oracle']['selected_test_nll']))
        self.assertLess(arm['cumulative']['selected_test_nll'], arm['reset']['selected_test_nll'])
        self.assertEqual(arm['oracle']['negative_share'], 0)
        self.assertGreater(arm['cumulative']['negative_share'], 0)
        self.assertAlmostEqual(arm['cumulative']['tokens'] / arm['oracle']['tokens'], 1, delta=0.1)
        for name in ARMS:
            self.assertIn(arm[name]['strength'], settings['strengths'])
            self.assertEqual(len(arm[name]['test_nll']), 3)
            self.assertIn(arm[name]['selected_test_nll'], arm[name]['test_nll'])

    def test_memory_beside_a_saved_lineage(self):
        """memory.py end to end on a saved run: the LM's NLL is the saved one, at generation 0 the three memories are
        the same table, the batch's own synthetic stories are reused and missing reference stories resampled, an
        unused memory reports the LM's NLL, and a rerun continues from the saved tables to the same numbers."""
        from .memory import ARMS, analyze
        c = dict(tiny_config(), baselines=[])
        c['variants'] = [{k: x for k, x in v.items() if k != 'control'} for v in c['variants'] if v['name'] == 'wmgrow']
        settings = dict(groups=[2, 3], cluster_tokens=100, cluster_iterations=3, reference_factor=2, strengths=[1, 8])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, pool = root / 'data', root / 'pool'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'sweep', data, pool / 'sweep')
                for task in tasks(c, 'sweep'):
                    self.assertTrue(run(c, 'sweep', data, pool / 'sweep', task, 9999, allow_cpu=True))
                plan(c, 'recursion', data, pool / 'run', pool / 'sweep')
                resolved, value = inputs(pool / 'run')
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, pool / 'run', task, 9999, allow_cpu=True))
                kw = dict(run='run', seed=3100, task='wmgrow', sweep='sweep', settings=settings)
                whole = analyze(pool, data, root / 'a', torch.device('cpu'), **kw)
                part = analyze(pool, data, root / 'b', torch.device('cpu'), last=0, **kw)
                self.assertEqual(sorted(part['generations']), ['0'])
                self.assertEqual(torch.load(root / 'b/state.pt', weights_only=True)['next'], 1)
                rest = analyze(pool, data, root / 'b', torch.device('cpu'), **kw)
                other = analyze(pool, data, root / 'b', torch.device('cpu'), **dict(kw, settings=dict(settings, strengths=[2])))
            self.assertEqual(sorted(whole['generations']), ['0', '1', '2'])
            self.assertEqual(read(root / 'a/memory.json'), whole)
            self.assertEqual(whole['header']['memory_numbers'], {'2': 520, '3': 780})
            self.assertEqual(sorted(other['generations']), ['0', '1', '2'])   # other settings: started again
            self.assertEqual(len(other['generations']['2']['3']['reset']['test_nll']), 1)
            for g, folder in (('0', 'initial_s3100/g00'), ('1', 'wmgrow_s3100/g01'), ('2', 'wmgrow_s3100/g02')):
                row, again = whole['generations'][g], rest['generations'][g]
                self.assertAlmostEqual(row['lm']['test_nll'], read(pool / 'run' / folder / 'metrics.json')['test_nll'], places=5)
                self.assertEqual(row['samples'], {} if g == '0' else dict(synthetic='run', reference='resampled'))
                for size in ('2', '3'):
                    for arm in ARMS:
                        entry = row[size][arm]
                        np.testing.assert_allclose(again[size][arm]['test_nll'], entry['test_nll'], atol=1e-9)
                        np.testing.assert_allclose(again[size][arm]['tokens'], entry['tokens'], atol=1e-9)
                        self.assertAlmostEqual(entry['gain'], row['lm']['test_nll'] - entry['selected_test_nll'])
                        if entry['strength'] is None:
                            self.assertEqual(entry['gain'], 0)
                        if g == '0':
                            self.assertEqual(entry, row[size]['oracle'])
                            self.assertEqual(entry['tokens'], 12)     # four stories of three tokens
                    self.assertAlmostEqual(row[size]['oracle']['tokens'], 12 + 6 * int(g))   # two real stories a generation
            self.assertTrue((root / 'a/samples/g01/anchor.npy').exists())
            self.assertFalse((root / 'a/samples/g01/synthetic.npy').exists())

    def test_diagnose_scores_saved_models(self):
        """diagnose.py: per-token sums reproduce each model's test NLL, groups partition the test tokens, a rerun
        rescores nothing, and runs that do not exist are skipped (or replaced by their fallback)."""
        from .diagnose import TEMPERATURES, analyze, frequency_buckets
        groups = frequency_buckets(np.array([50., 30, 10, 5, 5, 0]), 2)
        self.assertEqual([g.tolist() for g in groups], [[0], [1, 2, 3, 4]])
        c = dict(tiny_config(), baselines=[])
        c['variants'] = [{k: x for k, x in v.items() if k != 'control'} for v in c['variants'] if v['name'] == 'wmgrow']
        learners = [dict(key='matched', label='Matched', task='wmgrow', sources=[('absent', 3100)],
                         fallback=[('run', 3100)]),
                    dict(key='later', label='Not trained yet', task='wmgrow', sources=[('nothing', 3100)])]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, pool, out = root / 'data', root / 'pool', root / 'out'
            fixture(data, c)
            with patch('language_model.tinystory_v2.run.signal.signal'), \
                 patch('torch.cuda.is_available', return_value=False), patch('builtins.print'):
                plan(c, 'sweep', data, pool / 'sweep')
                for task in tasks(c, 'sweep'):
                    self.assertTrue(run(c, 'sweep', data, pool / 'sweep', task, 9999, allow_cpu=True))
                plan(c, 'recursion', data, pool / 'run', pool / 'sweep')
                resolved, value = inputs(pool / 'run')
                for task in value['tasks']:
                    self.assertTrue(run(resolved, 'recursion', data, pool / 'run', task, 9999, allow_cpu=True))
                result = analyze(pool, data, out, torch.device('cpu'), learners, 'sweep', forget_stories=2)
                with patch('language_model.tinystory_v2.diagnose.profile', side_effect=AssertionError('rescored')):
                    again = analyze(pool, data, out, torch.device('cpu'), learners, 'sweep', forget_stories=2)
            entries = result['entries']
            self.assertEqual(sorted(entries), sorted(
                [f'reference/m{m}/s3100' for m in c['sweep_sizes']] + [f'matched/s3100/g0{g}' for g in range(3)]))
            self.assertEqual(again['entries'], entries)
            share = np.array([b['share_of_test_tokens'] for b in result['buckets']])
            self.assertAlmostEqual(share.sum(), 1)
            for name, e in entries.items():
                folder = (pool / 'sweep' / f'sweep_m{e["size"]}_s3100/fit' if e['kind'] == 'reference' else
                          pool / 'run' / ('initial_s3100/g00' if e['generation'] == 0 else f'wmgrow_s3100/g0{e["generation"]}'))
                saved = read(folder / 'metrics.json')
                self.assertAlmostEqual(e['test_nll'], saved['test_nll'], places=5)
                self.assertAlmostEqual(e['validation_nll_by_temperature'][TEMPERATURES.index(1.)],
                                       saved['validation_nll'], places=5)
                self.assertAlmostEqual(float(share @ np.array(e['bucket_nll'])), e['test_nll'], places=5)
                self.assertAlmostEqual(e['position_nll'][0], e['test_nll'], places=5)   # stories shorter than one bin
                self.assertIn(e['best_temperature'], TEMPERATURES)
            self.assertEqual(len(entries['matched/s3100/g02']['bucket_meff']), len(result['buckets']))
            self.assertEqual(result['forgetting']['batch_generations'], [0, 1])
            self.assertEqual(np.shape(result['forgetting']['nll']), (3, 2))
            table = result['training']
            self.assertEqual(list(table), ['matched/s3100'])
            self.assertEqual([r['generation'] for r in table['matched/s3100']], [1, 2])
            self.assertIsNotNone(table['matched/s3100'][0]['train_nll_fresh_rows'])
            arrays = np.load(out / 'diagnose.npz')
            self.assertEqual(arrays['token_nll_sum'].shape, (len(entries), c['vocab_size']))
            np.testing.assert_allclose(arrays['token_nll_sum'].sum(1) / arrays['token_count'].sum(),
                                       [entries[n]['test_nll'] for n in arrays['names']], rtol=1e-5)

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


class WikiTextPrepareTests(unittest.TestCase):
    def test_articles_and_splits(self):
        from .prepare import articles, paragraph_splits

        def wiki(names, paragraphs=3):
            rows = []
            for n in names:
                rows += [{'text': f' = {n} = \n'}, {'text': ''}, {'text': ' = = Section = = \n'}]
                rows += [{'text': f' {n} paragraph {k} has one @-@ two words here . \n'} for k in range(paragraphs)]
                rows += [{'text': ' too short \n'}]
            return rows

        parsed = articles(wiki(['A', 'B']))
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0][0], 'A paragraph 0 has one-two words here .')
        self.assertEqual(len(parsed[0]), 3)
        data = dict(train=wiki([f't{i}' for i in range(40)]), validation=wiki(['v0', 'v1']), test=wiki(['x0', 'x1']))
        c = dict(split_seed=1, heldout_articles=6)
        evaluation, train, extra = paragraph_splits(c, data)
        self.assertEqual(extra, dict(heldout_articles=10, train_articles=34))
        self.assertEqual(len(train), 34 * 3)
        title = lambda t: t.split()[0]
        val, test = {title(t) for t in evaluation['validation']}, {title(t) for t in evaluation['test']}
        self.assertFalse(val & test or (val | test) & {title(t) for t in train})
        self.assertTrue({'v0', 'v1', 'x0', 'x1'} <= val | test)
        self.assertEqual(paragraph_splits(c, data), (evaluation, train, extra))

    def test_tinystories_manifest_keys_unchanged(self):
        from .common import preparation
        c = config(Path(__file__).with_name('config.json'))
        self.assertEqual(preparation(c), {k: c[k] for k in DATA_KEYS})
        w = config(Path(__file__).with_name('config_wikitext_warm.json'))
        self.assertEqual(preparation(w)['dataset_config'], 'wikitext-103-raw-v1')


class ProbeForkHelperTests(unittest.TestCase):
    def test_curve_size_inverts_the_learning_curve(self):
        from .engaging.probe_fork import curve_size
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'curve.json'
            sizes = [2500, 5000, 10000, 20000]
            path.write_text(__import__('json').dumps(dict(sizes=sizes, test_nll=[3.0, 2.5, 2.2, 1.95])))
            for m, nll in zip(sizes, [3.0, 2.5, 2.2, 1.95]):
                self.assertAlmostEqual(curve_size(path, nll), m, places=6)
            self.assertTrue(10000 < curve_size(path, 2.1) < 20000)
            with self.assertRaises(ValueError):
                curve_size(path, 1.5)

    def test_tile_keeps_relative_weight(self):
        from .engaging.probe_fork import tile
        rows, sizes = np.arange(6).reshape(3, 2), np.array([1, 2, 3])
        r, s = tile(rows, sizes, 3)
        self.assertEqual(r.shape, (9, 2))
        np.testing.assert_array_equal(s, [1, 2, 3] * 3)


if __name__ == '__main__':
    unittest.main()
