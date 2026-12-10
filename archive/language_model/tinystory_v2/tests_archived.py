"""Tests of memory.py and engaging/probe_fork.py, moved here with them. They were methods of TinyStoryV2Tests
and the class ProbeForkHelperTests in language_model/tinystory_v2/tests.py and use its imports and helpers:
put the modules and these tests back there to run them."""


class TinyStoryV2Tests:   # the three methods below belong to this class in tests.py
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
