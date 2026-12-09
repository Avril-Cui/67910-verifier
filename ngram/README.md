# N-gram lineages: does a model that absorbs more follow the theory better?

A check of the third cause in the paper (`writeup/final`, absorption loss) on real text, with a model whose
capacity is one number. An n-gram model of higher order can keep more of what a batch of stories says. If
absorption loss is what holds the language model below the theory, a higher order should end closer to it, and an
update that keeps everything should not flatten at all.

```bash
bash ngram/get_data.sh                               # once: token slice from Engaging -> ngram/data/ (not in git)
python3 -m ngram.lineage tune                        # smoothing constants -> ngram/results/kappa.json
python3 -m ngram.lineage curve                       # real-data learning curves, about 11 minutes
python3 -m ngram.lineage run --order 5 --update counts --seed 0     # one lineage, 1 to 17 minutes
python3 -m ngram.lineage ensemble                    # diagnostic: averaging models of real data only
python3 -m ngram.lineage summary                     # -> ngram/results/summary.json
python3 figures/final_ngram.py                       # -> writeup/final/fig_ngram.pdf (and .png)
python3 -m unittest ngram.tests -v
```

Needs only numpy and matplotlib. The largest job (order 10, counts) needs about 6 GB of memory.

## Setup

- **Data.** TinyStories with the project's 8,192-token vocabulary: the first 500,000 training stories and the whole
  validation and test splits, exported by `export_slice.py`. A story is about 218 tokens.
- **Model.** An interpolated Witten-Bell n-gram model of order 1, 3, 5 or 10 (`model.py`). It is the exact count
  table of every order up to n; nothing is hashed or pruned. The smoothing constant of each history length is
  tuned once on the validation split with a model of N real stories (`results/kappa.json`).
- **Setting.** The paper's: N = 10,000 stories per generation, a fraction f = 0.5 fresh and the rest sampled from
  the previous model, no labels, no archive, 20 generations, three seeds. The copy is exact.
- **Update.** The paper's trust-weighted average with `a_n = f / (1 + n f^2)`, taken in two ways:

| Update | What is averaged |
|---|---|
| `counts` | The count tables. One model is smoothed from the averaged table, so the model is rebuilt from everything the lineage holds |
| `predictions` | The predictions. Every batch gets its own n-gram model and the models' predictions are averaged. This is what the KL anchor does to a network |

- **Effective sample size.** The number of real stories the same n-gram model needs to reach the same test loss,
  read from the learning curve of that order (11 sizes from 0.5 N to 16 N, mean of up to 8 disjoint draws).
  Nothing is fitted.
- **Diagnostics.** `counts_fresh` and `predictions_fresh` drop the synthetic stories from every batch and keep the
  same weights. They need to know which stories are fresh, so they are outside the paper's setting.

## Results

m_eff / N, mean of three seeds (the seeds differ by at most 3%):

| Generation | Theory 1 + n f² | `counts` 3 | `counts` 5 | `counts` 10 | `predictions` 3 | `predictions` 5 | `predictions` 10 |
|---|---|---|---|---|---|---|---|
| 5 | 2.25 | 2.39 | 2.64 | 2.75 | 2.18 | 2.51 | 2.62 |
| 10 | 3.50 | 3.45 | 3.99 | 4.28 | 2.73 | 3.33 | 3.50 |
| 15 | 4.75 | 4.42 | 5.26 | 5.72 | 3.08 | 3.87 | 4.09 |
| 20 | 6.00 | 5.34 | 6.46 | 7.11 | 3.35 | 4.29 | 4.55 |

Generation 20 without the synthetic stories (one seed; the lineage has received 11 N real stories):

| Order | `counts_fresh` | `predictions_fresh` |
|---|---|---|
| 3 | 10.58 | 5.53 |
| 5 | 11.15 | 6.07 |
| 10 | 11.51 | 6.20 |

- **A higher order ends higher, in both updates.** 5.3, 6.5 and 7.1 N for counts and 3.3, 4.3 and 4.6 N for
  predictions at generation 20. The step from order 5 to 10 is smaller than the step from 3 to 5.
- **Averaging predictions flattens the way the language model does.** It is above the theory for the first
  generations (through generation 4, 8 and 9 for orders 3, 5 and 10), then gains less each generation: 0.05 to
  0.09 N per generation over the last five, against 0.25 for the theory. It ends at 56%, 71% and 76% of the theory.
- **Averaging counts does not flatten.** It still gains 0.18 to 0.28 N per generation over the last five and ends
  at 89%, 108% and 118% of the theory.
- **With real data only, counts keep everything and predictions keep about half.** `counts_fresh` returns the 11 N
  real stories the lineage received. `predictions_fresh` returns 5.5 to 6.2 N. The same shows without any lineage
  (`results/ensemble.json`): the averaged predictions of 16 models, each fit to its own N real stories, are worth
  9.4 to 10.4 N, and one model fit to all of them is worth 16 N by definition. A model fit to one batch backs off
  where a model fit to everything would not, and averaging predictions does not undo that.
- **The synthetic stories cost both updates.** Adding them back takes counts from about 11 N to 5.3 to 7.1 N and
  predictions from about 6 N to 3.3 to 4.6 N, and the cost is smaller at a higher order.

## The smoothing matters (`results/kappa1/`)

```bash
python3 -m ngram.lineage curve --config ngram/kappa1.json --out ngram/results/kappa1
python3 -m ngram.lineage run --order 5 --update predictions --config ngram/kappa1.json --out ngram/results/kappa1
python3 -m ngram.lineage summary --out ngram/results/kappa1
```

The results above use smoothing constants tuned for a model of one batch (1, 1, 2, 4, 8, 16, 8, 16, 32, 16 for
histories of 0 to 9 tokens). The same lineages were run once (seed 0, orders 3, 5, 10) with the textbook constant,
1 for every history. That model is under-smoothed: fit to one batch it is worse (test loss 3.44, 3.55 and 3.74 for
orders 3, 5 and 10, against 3.41, 3.32 and 3.31).

m_eff / N at generation 20, each read on its own learning curve:

| Order | `counts`, tuned | `counts`, textbook | `predictions`, tuned | `predictions`, textbook |
|---|---|---|---|---|
| 3 | 5.3 | 7.7 | 3.3 | 6.2 |
| 5 | 6.5 | 11.0 | 4.3 | above 16 (from generation 17) |
| 10 | 7.1 | 11.1 | 4.6 | above 16 (from generation 6) |

- **An under-smoothed model gains far more than its evidence.** Averaging predictions adds smoothing, and so does
  counting stories sampled from a smoothed model. More real data in the same under-smoothed model does not. The
  lineage therefore repairs the model as well as feeding it, and its effective sample size passes 1 + n f² and even
  the real data received. This is why the tuned constants are the ones to read: at the best smoothing for one batch
  there is nothing to repair.
- **Under-smoothed batch models make the better lineage when predictions are averaged.** They start 0.03 to 0.43
  nats behind and by generation 20 the test loss is lower for orders 3 and 5 (3.16 against 3.22, 2.95 against 3.02)
  and equal for order 10 (2.98), and it is still falling faster. This is the `fine` arm of the histogram experiment
  (`histogram/README.md`): a model that is too sharp for one batch keeps evidence that the batch-tuned model smooths
  away, and the average supplies the smoothing. The flattening above belongs to models tuned for one batch.
- **Counts go the other way at orders 5 and 10.** There the model is rebuilt with the same constants each
  generation and stays under-smoothed, so its test loss stays above the tuned lineage (3.03 against 2.95, 3.30
  against 2.90).
- **What holds for both choices:** a higher order ends higher on its own curve. The level against 1 + n f² does not.

## What it says about the paper

With models tuned for one batch, the update that only averages predictions loses evidence in every model it
averages, and the loss shows as a flattening curve; the same lineage with an update that rebuilds the model from
all it holds grows in a straight line. In both, a model that can keep more of a batch ends closer to the theory.
This is the pattern of absorption loss in Section 5.4 and of the model-size trend on the transformer. The
smoothing check adds the histogram's lesson on real text: the flattening comes from tuning each model to its own
batch. It is not a quantitative test of 1 + n f², because the level moves with the smoothing.

## Cautions

- **1 + n f² is not a ceiling for this model.** The theory is for an estimator limited by noise, where a
  down-weighted example counts for less and a synthetic example adds as much noise as a real one. An n-gram model is
  limited mostly by which word sequences it has seen: `counts_fresh` gives every fresh story weight f and still
  returns all 11 N. So the count lineages of order 5 and 10 can sit above the theory. Their ceiling is the real
  data received, 1 + n f. Read the theory line as the reference of the paper, not as a prediction for n-grams.
- **Why a higher order loses less to the synthetic stories is not tested here.** A likely reason is that its
  samples are closer to real text.
- **The unigram has no effective sample size.** Its learning curve is flat: 16 times more real data lowers the test
  loss by 0.005 nats (5.9716 at N, 5.9670 at 16 N), and the curve is not monotone past 5.66 N. Both lineages fall
  from 5.9736 to 5.968, the level of the largest sizes. There is nothing left to absorb after one batch, so the
  order is left out of the figure.
- **The learning curve is shared by the seeds.** Its own noise (about 0.003 nats between draws near N, a single
  draw at 11.31 N and 16 N) moves all three seeds together and is not in the bands; it is about 2% in size.
- **The level against the theory depends on the smoothing** (next section). Only the ranking of the orders holds
  for both choices tried.
- An n-gram model has an explicit table and a network does not. The experiment shows that the flattening comes with
  the update that averages predictions and with a low order; it does not show how to rebuild a language model from
  all it holds.

## Files

| File | |
|---|---|
| `model.py` | The n-gram model over a weighted corpus, and the sampler |
| `lineage.py` | `tune`, `curve`, `run`, `ensemble`, `summary` |
| `tests.py` | The model against a brute-force dictionary count, the sampler against the model |
| `get_data.sh`, `export_slice.py` | Export the token slice from Engaging |
| `results/` | `summary.json` (the figure reads this), `curve.json`, `kappa.json`, `ensemble.json`, one `lineage_*.json` per run; `kappa1/` holds the textbook-smoothing check |
| `kappa1.json` | The configuration of that check |
