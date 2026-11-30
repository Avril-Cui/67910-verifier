# Curve-fitting toy: averaging removes noise, not what is not yet learned

A tractable check of the explanation for the gap between the anchor theory and the language model: an anchored
update is a weighted average of the teacher and the new batch, so it cancels estimation noise but cannot supply
structure that neither the teacher nor one batch contains.

```bash
python curve_fitting/average_only.py          # exact, a few seconds  -> results/average_only.json
python curve_fitting/plot.py                  # toy against the LM    -> results/toy_vs_lm.png
python figures/final_toy.py                   # the paper's version   -> writeup/final/fig_toy.pdf
python curve_fitting/discovered_patterns.py   # second toy, ~1 minute -> results/discovered_patterns.json
```

Needs only numpy and matplotlib. `plot.py` reads the language-model numbers from `reports/`
(`tinystory_diagnose.json`, `tinystory_batch0_summary.json`, `tinystory_batch6_summary.json`).

## The toy (`average_only.py`)

The true curve is a sum of terms of shrinking size. A learner with m stories keeps the first K terms the data can
support (K grows with m) and stores zero for the rest. Its error is noise in the kept terms plus the terms not yet
kept. The learning curve is a power law; its exponent, 0.40 (the fit to the language model's nine learning-curve
points), is the one number taken from the language model. Nothing else is fitted, and every quantity is an exact
expectation. The recursion is the report's corollary, m_eff/N = [(1 - alpha) + alpha/(1 + n f^2)]^(-1/alpha); the
script simulates discrete terms and agrees with this closed form to about 0.01.

Three learners use the same data and the same anchored update (weight b/(m+b) on a batch of b stories):

| Learner | Result |
|---|---|
| Every term already kept, so all error is noise (the Gaussian case) | matches the theory exactly |
| Keeps the archive and refits | matches the theory exactly |
| No archive: averages the kept terms; adds a term only if one batch alone supports it | the shortfall below |

## Average-only learner against the language model

| | Toy | Language model |
|---|---|---|
| First update from a model trained on real data, batch 0.125N (gain per fresh story) | 0.96 | 0.95 |
| Same, batches 0.125N, 0.25N, 0.5N, N, 2N | 0.96, 0.93, 0.86, 0.75, 0.76 | 0.95, 0.88, 0.80, 0.74, 0.72 |
| Effective size at generations 3, 6, 8 (theory 1.75, 2.50, 3.00) | 1.60, 1.99, 2.17 | 1.63, 2.05, 2.31 |
| Effective size at generation 20 (theory 6.00) | 2.76 | 3.44 |
| Fresh-only chain at generation 6 (theory 4.00) | 2.44 | 2.57 |
| Loss gain per generation ÷ (weight × noise) | 1.00 | 1.03 to 1.11 (generations 3 to 20) |
| Noise share of the error, model trained on N real stories | 0.40 | 0.32 |
| Noise share of the error, learner at generation 6 | 0.21 | 0.25 |
| One update from the generation-6 learner, batch 0.25N (gain per fresh story) | 0.37 | 0.50 |
| Best anchor strength for the next update | the theory's | the theory's (three-way probe) |

Language-model numbers: three-seed mean of the warm-start matched-mask learner; batch-size and level runs on seed
3100; noise from the three-seed ensemble (`reports/tinystory_ensemble.json`).

## Where it stops matching

- After about generation 8 the language model does better. The toy levels off at 3.59N; the language model is at
  3.44N by generation 20 and still rising, so it does learn some new structure without an archive, only slowly.
- The toy is more pessimistic about the generation-6 learner (0.37 against 0.50 per fresh story).

## Cautions

- The assumption is built into the average-only learner. The toy shows the assumption is enough to produce the
  pattern, not that the language model works this way. If the student is allowed to store weak, shrunken evidence
  for new terms, the slowdown disappears.
- `discovered_patterns.py` replaces the ordered terms by patterns that must be detected. The extremes agree (a
  learner that keeps everything matches the theory, one that keeps only confident detections levels off near 1.4N),
  but the first update is already inefficient there (0.5 per fresh story) and the outcome of the in-between learner
  depends on the spectrum. It supports the direction of the argument, not its numbers.
- Prediction still to be checked on the language model: in the toy, models trained on real data have the same noise
  share at every size (0.40), while the chain's share falls. The language-model check needs reference models at 2N
  on two more seeds and the ensemble evaluation.
