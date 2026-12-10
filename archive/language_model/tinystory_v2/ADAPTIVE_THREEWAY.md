# Three-way adaptive anchor: weaker, standard or stronger per context group

Adaptive v2 could only weaken the anchor, and no group asked for that. This run lets each of the 16 context
groups choose between three strengths, so the anchor can go down **or up** depending on what the batch supports.
It is a generation 6 → 7 probe on seed 3100, like the earlier adaptive runs.

## Run from your Mac

```bash
# 1. Preparation only: six pilots, the evidence, and the frozen choices.
bash language_model/tinystory_v2/engaging/from_mac.sh launch adaptive_threeway
bash language_model/tinystory_v2/engaging/from_mac.sh status adaptive_threeway
bash language_model/tinystory_v2/engaging/from_mac.sh fetch adaptive_threeway

# 2. After reading the choices in reports/tinystory_adaptive_threeway_summary.md: the eight final fits.
bash language_model/tinystory_v2/engaging/from_mac.sh train adaptive_threeway
```

`status` and `fetch` work at any time; `cancel` and `resume` work as for the other adaptive runs. Output on
Engaging: `$HOME/orcd/pool/recursive-lm/ts2-adaptive-threeway-g6-v1/`. Prerequisites are the same as v2
(the seed-3100 `wm_grow/g06` model and Adam state, the prepared data, the reference sweep). Settings are in
`config_adaptive_threeway.json`; change them only before the first launch.

`train` refuses to run if every group keeps the standard strength: the adaptive, uniform and shuffled arms would
then be the baseline again. The evidence table is still the result in that case.

## How a group's strength is chosen

1. Split the mixed batch into two folds by story. In each fold, train **three pilots** on the other fold for
   10 epochs: weak (0.5 × λ = 2.25), standard (λ = 4.5) and strong (2 × λ = 9). Within a fold the three share
   the starting weights, Adam state, data order and dropout seed, so only the strength differs.
2. Score weak − standard and strong − standard, in log-likelihood per token, on the held-out fold and on 20,000
   separate teacher-sampled stories that no pilot trained on.
3. Remove the synthetic stories' share (the v2 correction, [ADAPTIVE_V2.md](ADAPTIVE_V2.md)). This matters more
   here than in v2: on teacher samples a stronger anchor always scores better, so without the correction the
   strong pilot would win everywhere for the wrong reason.
4. A group moves to **weak** only if weak beats standard *and* strong, on estimated real tokens, in both folds,
   by more than 2 standard errors. **Strong** needs the same against standard and weak. Otherwise the group
   stays at **standard**, including when weak and strong both beat standard but neither clearly beats the other.
   Weak versus strong is compared on per-story differences, so noise common to both cancels.

The chosen multiplier (0.5, 1 or 2) scales the KL of every token whose context falls in that group, in the
training rows and in the extra anchor contexts. Choices are fixed before the final fit. No provenance labels and
no validation or test data are used to make them.

## Final arms

| Arm | Anchor | What it tells you |
|---|---|---|
| `baseline` | λ = 4.5 everywhere | The paired reference |
| `fixed_weak` | λ = 2.25 everywhere | Is weaker simply better for the full fit? |
| `fixed_strong` | λ = 9 everywhere | Is stronger simply better for the full fit? |
| `adaptive` | chosen multiplier per group | The proposal |
| `uniform` | the adaptive arm's mean multiplier on every token | Is the gain just a different overall strength? |
| `shuffled` | the same multipliers on random tokens | Does it matter *where* the anchor changes? |
| `compute` | baseline with extra epochs | Does the pilots' extra training explain a gain? |
| `copy` | adaptive weights, no labels, 1 epoch | Numerical stability |

Compare on validation NLL; test NLL is for reporting. Adaptive is supported only if it beats baseline, both
fixed arms, uniform and shuffled. If a fixed arm matches it, a global change of strength is the simpler
explanation. If every group picks the same strength, the report says so: that is a global choice, not routing.

## Limits

- One seed and one update. A win needs the other two lineages before it means anything for the 20-generation gap.
- The evidence comes from 10-epoch pilots on half the batch; the final fits run 42 epochs on all of it. The best
  strength may differ between the two.
- Sixteen groups are coarse. Teacher mistakes scattered inside a group average out and cannot move it.
- The 2-standard-error bounds are heuristics, not simultaneous guarantees (shared pilots, learned groups).
- Cost: preparation trains six pilots instead of v2's four, and the compute arm is lengthened to match them.

Tests: `python -m unittest language_model.tinystory_v2.test_adaptive -k threeway` covers the choice rule, the
config, the paired pilots, the eight arms and the staged submission on CPU.
