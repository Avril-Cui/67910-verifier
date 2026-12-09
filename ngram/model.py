"""An interpolated Witten-Bell n-gram model over a weighted corpus.

The corpus is stored as one sorted array: every position, sorted by the tokens that end there read backwards
(the token itself, the one before it, ...). All occurrences of an n-gram are then one contiguous range, for every
order at once, so a count is a range lookup and "a random occurrence of this context" is a random index in a range.
Nothing is hashed or pruned: the model is the exact count table of every order up to `depth`.

Smoothing (Witten and Bell 1991, interpolated): with c(h, w) the weighted count of w after the history h, c(h) its
sum over w, and n1(h) the number of distinct tokens seen after h,

    p(w | h) = (c(h, w) + kappa * n1(h) * p(w | shorter h)) / (c(h) + kappa * n1(h)),

down to the unigram and then the uniform distribution over the vocabulary; kappa = 1 is the textbook rule, and
kappa may differ by the length of h. A history is never extended past the
start of its story. With weights, a follower of weight below 1 counts as that fraction of a distinct token:
n1(h) = sum over w of min(c(h, w), 1), which is the usual n1 for whole counts.
"""
import numpy as np

PAD, BOS, EOS = 0, 1, 2
GROUP = 4                      # 16-bit keys per uint64 word
U = np.uint64


def layout(tokens, lengths):
    """Flat target tokens (story after story, each ending in EOS) -> tokens with BOS before every story, and
    every position's index in its story (BOS is 0; capped at 255, which is more than any order used)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths + 1)[:-1]]).astype(np.int64)
    total = int(lengths.sum()) + len(lengths)
    first = np.zeros(total, dtype=bool)
    first[starts] = True
    tok = np.empty(total, dtype=np.uint16)
    tok[first] = BOS
    tok[~first] = tokens
    index = np.arange(total, dtype=np.int32) - np.repeat(starts.astype(np.int32), lengths + 1)
    return tok, np.minimum(index, 255).astype(np.uint8)


def pack(tok, dist, depth):
    """Key j of a position is the token j places before it, plus 1, or 0 if that is before the story's start.
    Keys are packed four to a uint64, key 0 highest, so comparing the words compares the keys in order."""
    words = []
    for g in range(0, depth, GROUP):
        word = np.zeros(len(tok), dtype=U)
        for j in range(g, g + GROUP):
            word <<= U(16)
            if j < depth:
                key = np.zeros(len(tok), dtype=U)
                key[j:] = tok[:len(tok) - j].astype(U) + U(1)
                key[dist < j] = 0
                word |= key
        words.append(word)
    return words


def pack_rows(keys):
    """The same packing for a matrix of keys, one row per query (used when sampling)."""
    depth = keys.shape[1]
    words = []
    for g in range(0, depth, GROUP):
        word = np.zeros(len(keys), dtype=U)
        for j in range(g, g + GROUP):
            word <<= U(16)
            if j < depth:
                word |= keys[:, j].astype(U)
        words.append(word)
    return words


def bounded(array, lo, hi, value, right):
    """For every query, np.searchsorted(array[lo:hi], value, side) + lo, with array sorted inside [lo, hi)."""
    lo, hi = lo.copy(), hi.copy()
    active = np.flatnonzero(lo < hi)
    while len(active):
        low, high = lo[active], hi[active]
        middle = (low + high) >> 1
        found = array[middle]
        go = found <= value[active] if right else found < value[active]
        lo[active] = np.where(go, middle + 1, low)
        hi[active] = np.where(go, high, middle)
        active = active[lo[active] < hi[active]]
    return lo


class Model:
    def __init__(self, tok, dist, depth, vocab, weight=None, kappa=1.0, sampling=True):
        """tok, dist: a corpus from layout(). weight: one weight per position (None: every position counts 1)."""
        self.depth, self.vocab, self.size = depth, vocab, len(tok)
        self.kappa = np.broadcast_to(np.asarray(kappa, dtype=np.float64), (depth,))   # one per history length
        self.words = pack(tok, dist, depth)
        order = np.lexsort(tuple(reversed(self.words))).astype(np.int32)
        for g in range(len(self.words)):
            self.words[g] = self.words[g][order]
        total = len(tok)
        shared = np.zeros(total, dtype=np.uint8)      # leading keys shared with the previous sorted position
        same = np.ones(total - 1, dtype=bool)
        for word in self.words:
            x = word[1:] ^ word[:-1]
            fields = ((x < U(1 << 48)).astype(np.uint8) + (x < U(1 << 32)) + (x < U(1 << 16)) + (x == 0))
            shared[1:] += np.where(same, fields, 0).astype(np.uint8)
            same &= x == 0
        np.minimum(shared, depth, out=shared)
        story_index = dist[order]
        sorted_weight = None if weight is None else weight[order].astype(np.float32)
        self.cumulative = None if weight is None else np.concatenate([[0.0], np.cumsum(sorted_weight, dtype=np.float64)])
        inverse = np.empty(total, dtype=np.int32)
        inverse[order] = np.arange(total, dtype=np.int32)
        self.n1 = [None] * depth                      # n1[L][start of the range of a history of length L]
        run_start = None
        for length in range(depth):
            boundary = shared < length + 1            # first position of its (length+1)-gram
            boundary[0] = True
            starts = np.flatnonzero(boundary).astype(np.int32)
            del boundary
            if weight is None:                        # min(c(h, w), 1) of every (length+1)-gram
                soft = np.ones(len(starts), dtype=np.float32)
            else:
                soft = np.add.reduceat(sorted_weight, starts)
                np.minimum(soft, 1.0, out=soft)
            soft[story_index[starts] < length] = 0    # grams that would run past their story's start do not count
            if length == 0:
                bos = tok[order[starts]] == BOS       # BOS is never predicted; it sorts first
                self.first_target = int(starts[1]) if bos[0] and len(starts) > 1 else 0
                self.n1[0] = float(soft[~bos].sum())
                self.total = float(self.count(starts, np.append(starts[1:], total))[~bos].sum())
            else:
                history = order[starts]               # the gram's history ends one position earlier
                history -= 1                          # (-1 only for a gram that does not count)
                history = run_start[inverse[history]]
                values = np.zeros(total, dtype=np.float32)
                np.add.at(values, history, soft)
                self.n1[length] = values if weight is not None else values.astype(np.uint16)
                del history, values
            run_start = np.zeros(total, dtype=np.int32)
            run_start[starts] = starts
            np.maximum.accumulate(run_start, out=run_start)
            del starts, soft
        self.order, self.tok = (order, tok) if sampling else (None, None)

    def count(self, lo, hi):
        return (hi - lo).astype(np.float64) if self.cumulative is None else self.cumulative[hi] - self.cumulative[lo]

    def ranges(self, query, depth):
        """lo[j], hi[j]: the sorted positions whose first j+1 keys equal the query's, for j < depth."""
        n = len(query[0])
        lo, hi = np.zeros((depth, n), dtype=np.int64), np.zeros((depth, n), dtype=np.int64)
        sort = np.argsort(query[0], kind='stable') if n > 50_000 else None   # sorted needles search much faster
        for j in range(depth):
            g, i = divmod(j, GROUP)
            shift = U(16 * (GROUP - 1 - i))
            low = (query[g] >> shift) << shift
            high = low | ((U(1) << shift) - U(1))
            if g == 0 and sort is not None:
                lo[j, sort] = np.searchsorted(self.words[0], low[sort], side='left')
                hi[j, sort] = np.searchsorted(self.words[0], high[sort], side='right')
            elif g == 0:
                lo[j] = np.searchsorted(self.words[0], low, side='left')
                hi[j] = np.searchsorted(self.words[0], high, side='right')
            else:
                lo[j] = bounded(self.words[g], lo[j - 1], hi[j - 1], low, right=False)
                hi[j] = bounded(self.words[g], lo[j], hi[j - 1], high, right=True)
        return lo, hi

    def statistics(self, tok, dist, depth):
        """What the smoothing rule needs at every position of the corpus tok, dist. Entry L is, for the positions
        `where` whose history of L tokens was seen: c(h, w), c(h) and n1(h). Entry 0 covers every position."""
        assert depth <= self.depth
        lo, hi = self.ranges(pack(tok, dist, depth), depth)
        levels = [(None, self.count(lo[0], hi[0]), self.total, self.n1[0])]
        for length in range(1, depth):
            seen = np.zeros(len(tok))
            seen[1:] = self.count(lo[length - 1, :-1], hi[length - 1, :-1])
            where = np.flatnonzero((dist >= length) & (seen > 0))
            levels.append((where, self.count(lo[length, where], hi[length, where]), seen[where],
                           self.n1[length][lo[length - 1, where - 1]].astype(np.float64)))
        return levels

    def combine(self, levels, target, orders, kappa=None):
        """{order: p(token | history) at the targets} from statistics(), for the model's kappa or another one."""
        kappa = self.kappa if kappa is None else np.broadcast_to(np.asarray(kappa, dtype=np.float64), (len(levels),))
        _, count, seen, n1 = levels[0]
        p = (count + kappa[0] * n1 / (self.vocab - 2)) / (seen + kappa[0] * n1)
        out = {1: p[target]} if 1 in orders else {}
        for length in range(1, max(orders)):
            where, count, seen, n1 = levels[length]
            p[where] = (count + kappa[length] * n1 * p[where]) / (seen + kappa[length] * n1)
            if length + 1 in orders:
                out[length + 1] = p[target]
        return out

    def probabilities(self, tok, dist, orders):
        """{order: p(token | history) for every target (non-BOS position) of the corpus tok, dist}."""
        return self.combine(self.statistics(tok, dist, max(orders)), dist > 0, orders)

    def pick(self, lo, hi, rng):
        """A random position of every range, in proportion to its weight."""
        u = rng.random(len(lo))
        if self.cumulative is None:
            return lo + (u * (hi - lo)).astype(np.int64)
        point = self.cumulative[lo] + u * (self.cumulative[hi] - self.cumulative[lo])
        return np.clip(np.searchsorted(self.cumulative, point, side='right') - 1, lo, hi - 1)

    def sample(self, keys, order, rng):
        """One next token per row of keys (the last tokens of each story, newest first, plus 1; 0 = none)."""
        n = len(keys)
        out = np.zeros(n, dtype=np.uint16)
        pending = np.ones(n, dtype=bool)
        depth = min(order - 1, keys.shape[1])
        if depth:
            lo, hi = self.ranges(pack_rows(keys[:, :depth]), depth)
        for length in range(depth, 0, -1):
            where = np.flatnonzero(pending & (keys[:, length - 1] > 0))
            seen = self.count(lo[length - 1, where], hi[length - 1, where])
            where, seen = where[seen > 0], seen[seen > 0]
            smooth = self.kappa[length] * self.n1[length][lo[length - 1, where]]
            where = where[rng.random(len(where)) * (seen + smooth) < seen]
            occurrence = self.pick(lo[length - 1, where], hi[length - 1, where], rng)
            out[where] = self.tok[self.order[occurrence] + 1]
            pending[where] = False
        where = np.flatnonzero(pending)
        smooth = self.kappa[0] * self.n1[0]
        stay = rng.random(len(where)) * (self.total + smooth) < self.total
        first = np.full(int(stay.sum()), self.first_target, dtype=np.int64)
        out[where[stay]] = self.tok[self.order[self.pick(first, np.full(len(first), self.size, dtype=np.int64), rng)]]
        out[where[~stay]] = rng.integers(2, self.vocab, int((~stay).sum()))
        return out


def generate(models, weights, order, stories, rng, length=512):
    """Stories from the model whose next-token distribution is sum_k weights[k] * models[k]'s (one model: itself).
    Returns flat target tokens and story lengths, in the format layout() takes; a story stops at EOS or `length`."""
    text = np.zeros((stories, length + 1), dtype=np.uint16)
    text[:, 0] = BOS
    sizes = np.full(stories, length, dtype=np.int64)
    active = np.arange(stories)
    weights = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    for t in range(1, length + 1):
        if t == length:
            text[active, t] = EOS
            break
        depth = min(t, order - 1)
        keys = text[active][:, t - 1::-1][:, :depth].astype(np.int64) + 1 if depth else np.zeros((len(active), 0), np.int64)
        which = rng.choice(len(models), size=len(active), p=weights) if len(models) > 1 else np.zeros(len(active), int)
        token = np.zeros(len(active), dtype=np.uint16)
        for k in np.unique(which):
            chosen = which == k
            token[chosen] = models[k].sample(keys[chosen], order, rng)
        text[active, t] = token
        sizes[active[token == EOS]] = t
        active = active[token != EOS]
        if not len(active):
            break
    keep = np.arange(1, length + 1)[None, :] <= sizes[:, None]
    return text[:, 1:][keep], sizes
