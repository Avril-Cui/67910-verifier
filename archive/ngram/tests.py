import unittest
from collections import defaultdict

import numpy as np

from .model import BOS, EOS, Model, generate, layout


def corpus(rng, stories, vocab, longest):
    lengths = rng.integers(1, longest + 1, stories)
    tokens = rng.integers(3, vocab, int(lengths.sum())).astype(np.uint16)
    tokens[np.cumsum(lengths) - 1] = EOS
    return tokens, lengths


def stories_of(tokens, lengths):
    ends = np.cumsum(lengths)
    return [[BOS] + [int(t) for t in tokens[end - size:end]] for size, end in zip(lengths, ends)]


class Reference:
    """The same model from dictionaries of counts, one story and one token at a time."""

    def __init__(self, stories, weights, depth, vocab, kappa):
        self.depth, self.vocab, self.kappa = depth, vocab, kappa
        self.follow = defaultdict(lambda: defaultdict(float))
        for story, weight in zip(stories, weights):
            for t in range(1, len(story)):
                for length in range(min(t, depth - 1) + 1):
                    self.follow[tuple(story[t - length:t])][story[t]] += weight

    def distribution(self, history, order):
        p = np.full(self.vocab, 1.0 / (self.vocab - 2))
        p[:2] = 0
        for length in range(min(len(history), order - 1) + 1):
            seen = self.follow.get(tuple(history[len(history) - length:]))
            if not seen:
                break
            smooth = self.kappa * sum(min(c, 1.0) for c in seen.values())
            counts = np.zeros(self.vocab)
            for token, c in seen.items():
                counts[token] = c
            p = (counts + smooth * p) / (sum(seen.values()) + smooth)
        return p


class Tests(unittest.TestCase):
    def check(self, depth, weighted, kappa):
        rng = np.random.default_rng(depth * 10 + weighted)
        vocab = 9
        train, test = corpus(rng, 300, vocab, 14), corpus(rng, 60, vocab, 14)
        story_weight = rng.uniform(0.2, 1.5, 300) if weighted else np.ones(300)
        tok, dist = layout(*train)
        weight = np.repeat(story_weight, train[1] + 1) if weighted else None
        model = Model(tok, dist, depth, vocab, weight=weight, kappa=kappa)
        reference = Reference(stories_of(*train), story_weight, depth, vocab, kappa)
        orders = sorted({1, min(2, depth), depth // 2 + 1, depth})
        got = model.probabilities(*layout(*test), orders)
        for order in orders:
            want = [reference.distribution(story[:t], order)[story[t]]
                    for story in stories_of(*test) for t in range(1, len(story))]
            np.testing.assert_allclose(got[order], want, rtol=1e-6 if weighted else 1e-9)
        return model, reference

    def test_probabilities_match_the_count_tables(self):
        for depth in (1, 3, 4, 5, 9, 10):
            for weighted in (False, True):
                self.check(depth, weighted, kappa=1.0 if depth % 2 else 2.5)

    def test_distributions_sum_to_one(self):
        _, reference = self.check(5, True, 1.0)
        for history in ([BOS], [BOS, 4, 5], [BOS, 3, 3, 3, 3, 3, 3]):
            self.assertAlmostEqual(reference.distribution(history, 5).sum(), 1.0, places=12)

    def test_sampler_draws_from_the_model(self):
        for weighted in (False, True):
            model, reference = self.check(4, weighted, 1.0)
            rng = np.random.default_rng(5)
            for history in ([BOS], [BOS, 4], [BOS, 4, 5, 6], [BOS, 7, 7, 3, 4, 5]):
                keys = np.tile(np.array(history[::-1][:3]) + 1, (200_000, 1))
                draws = np.bincount(model.sample(keys, 4, rng), minlength=9) / 200_000
                np.testing.assert_allclose(draws, reference.distribution(history, 4), atol=0.005)

    def test_generated_stories_have_the_data_format(self):
        model, _ = self.check(3, False, 1.0)
        rng = np.random.default_rng(1)
        tokens, lengths = generate([model, model], [0.3, 0.7], 3, 500, rng, length=20)
        self.assertEqual(len(tokens), lengths.sum())
        self.assertTrue((tokens[np.cumsum(lengths) - 1] == EOS).all())
        self.assertEqual(int((tokens == EOS).sum()), 500)
        self.assertTrue(lengths.max() <= 20 and tokens.min() >= 2)

    def test_a_mixture_of_one_model_is_that_model(self):
        model, _ = self.check(3, False, 1.0)
        first = generate([model], [1.0], 3, 2000, np.random.default_rng(2), length=30)
        second = generate([model, model], [0.5, 0.5], 3, 2000, np.random.default_rng(3), length=30)
        self.assertAlmostEqual(first[1].mean(), second[1].mean(), delta=0.5)
        np.testing.assert_allclose(np.bincount(first[0], minlength=9) / len(first[0]),
                                   np.bincount(second[0], minlength=9) / len(second[0]), atol=0.01)


if __name__ == '__main__':
    unittest.main()
