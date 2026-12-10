# Regression with a capacity dial: a second control for absorption loss

A tractable check of the third cause in the paper (`writeup/final`, Section 5.4), with a model whose capacity is one
number that can be set directly. An anchored update averages the previous model with the fit to the new batch.
Averaging cancels noise and leaves the systematic error, the part of the target that the model's capacity does not
hold. Here the capacity is turned from too small to too large, and the paper's prediction is checked at every
setting.

```bash
python3 -m regression.simulate         # about 25 minutes -> regression/results/summary.json
python3 figures/final_capacity.py      # -> writeup/final/fig_capacity.pdf (and .png)
python3 -m unittest regression.tests -v
```

Needs only numpy and matplotlib.

## Setup

- **Target.** `y = <theta*, x> + noise`, with x standard Gaussian in 4,096 dimensions, noise variance 1 and
  coefficients that decay as a power law, `theta*_j = 0.205 / j`.
- **Learner.** Least squares on the first k features. The capacity k has to be chosen: a small k leaves most of
  theta* out, a large k fits more coefficients than the data can pin down, and a fit to m examples is best at a k
  that grows as the square root of m.
- **Setting.** The paper's: N = 10,000 examples per generation, a fraction f fresh and the rest sampled from the
  previous model, no labels, no archive. The copy is exact.
- **Update.** `theta_n = a_n * least_squares_k(batch) + (1 - a_n) * theta_{n-1}` with growing trust
  `a_n = f / (1 + n f^2)`. The model is linear in its coefficients, so this also averages its predictions.
- **Risk.** The excess test error `|theta - theta*|^2`. For a model of capacity k it is the systematic error `B_k`
  (the part of theta* beyond the first k features) plus the error in the k coefficients it has.
- **Effective sample size.** The learning curve is that of the best capacity on m real examples,
  `min_k {B_k + s_k^2 k / (m - k - 1)}` with `s_k^2 = 1 + B_k`. It is known in closed form and inverted exactly;
  nothing is fitted. Its exponent is 0.50, and noise is 0.50 of the risk at N.

Why this model. Three things the paper's recursion assumes hold exactly here. The n-gram models in `ngram/` break
the second and the third:

| Assumption | Here |
|---|---|
| A fit is unbiased for the best model of its capacity | Exact for least squares with Gaussian features |
| A synthetic example is as noisy as a real one | The model samples y with variance `s_k^2`, the variance a real example has around the best capacity-k model |
| A fit to the model's own samples returns the model, plus noise | Exact: least squares has no smoothing to apply a second time |

The arms differ only in the capacity:

| Arm | Capacity |
|---|---|
| `5`, `10`, `20`, `40`, `80`, `160` | fixed, at 1/4 to 8 times the value that is best for one batch of N real examples (20) |
| `grow` | the value that is best for N(1 + n f²) real examples, the evidence the theory says the lineage holds; a coefficient that joins starts at zero |

## Results

Mean of 300 runs, 200 generations, f = 0.5. m_eff / N, measured and (in brackets) predicted:

| Generation | Theory 1 + n f² | k = 5 | k = 10 | k = 20 | k = 40 | k = 80 | k = 160 | `grow` |
|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 0.24 (0.24) | 0.65 (0.65) | 0.99 (1.00) | 0.63 (0.64) | 0.22 (0.22) | 0.06 (0.06) | 1.00 (1.00) |
| 10 | 3.5 | 0.27 (0.27) | 0.90 (0.90) | 2.42 (2.41) | 3.45 (3.48) | 2.07 (2.07) | 0.68 (0.68) | 3.53 (3.54) |
| 50 | 13.5 | 0.28 (0.28) | 0.99 (0.99) | 3.43 (3.44) | 9.34 (9.36) | 13.38 (13.33) | 7.61 (7.76) | 13.41 (13.53) |
| 200 | 51 | 0.28 (0.28) | 1.02 (1.02) | 3.81 (3.81) | 13.38 (13.41) | 36.31 (36.20) | 49.60 (49.69) | 50.67 (50.72) |
| Ceiling | | 0.28 | 1.03 | 3.96 | 15.5 | 61.5 | 245 | none |

- **The prediction holds at every capacity.** In all 21 lineages (seven arms, f = 0.2, 0.5 and 0.8) the predicted
  m_eff is within 3.4% of the measured one at every generation and within 1.0% at generation 200, which is the
  scatter of 300 runs. For a fixed capacity the prediction is the paper's `R_n = B_k + V_0(k) / (1 + n f^2)`: every
  update removes the noise the recursion says and none of the systematic error.
- **Capacity tied to one batch: saturation.** The capacity that is best for one batch (k = 20) reaches 3.81 N after
  200 generations, against 51 N for the theory, and its ceiling is 3.96 N. The paper's formula for the ceiling,
  `(1 - alpha)^(-1/alpha)`, gives 4 N for alpha = 0.5.
- **More capacity raises the ceiling and costs at first.** Each doubling of k starts lower, because one batch
  cannot pin down the extra coefficients, and ends higher: k = 40 passes k = 20 at generation 5, k = 80 at
  generation 12 and k = 160 at generation 29. At generation 200, k = 160 is at 49.6 N, 97% of the theory.
- **The best capacity moves with the evidence.** At generation n the best fixed capacity is the one that is best
  for N(1 + n f²) real examples: 20, 38, 74 and 144 at generations 0, 10, 50 and 200. A lineage at that capacity is
  worth what the theory says, up to 1.5%.
- **Capacity that grows with the evidence: no collapse.** The `grow` arm stays within 2.0% of 1 + n f² at every
  generation for f = 0.5 (2.4% for f = 0.2, 5.3% for f = 0.8). Its efficiency at generation 200 is 0.50 for
  f = 0.5 and 0.80 for f = 0.8, the theory's limit f.

So the absorption-loss claim holds here without exception: the gap between a lineage and 1 + n f² is the systematic
error of its capacity, and it closes when the capacity follows the evidence.

## Cautions

- The simulation samples the Gram matrix of a batch directly (a Wishart matrix), which is the exact distribution of
  a fit to sampled rows; `tests.py` checks it against rows sampled with all 4,096 features.
- The model's predictive variance is set to `s_k^2`, its true value for capacity k. A fit would estimate it to
  within about 1/N.
- The `grow` schedule is computed from the known target and uses f, as in the histogram experiment. A practical
  learner would have to choose its capacity from data.
- A lineage of batches of N is slightly noisier than one fit to all its evidence, because each batch fit loses k + 1
  degrees of freedom. This is in the prediction and is why the best fixed capacity is 1.5% under 1 + n f² at
  generation 200.
- Least squares is linear and has an explicit capacity. A neural network has neither. The experiment shows what
  absorption loss is and that the paper's formula for it is exact where its assumptions hold; it does not show how
  to remove it from a language model.

## Why not k-nearest neighbours

A smoother such as k-NN, a kernel estimate or a smoothed n-gram model also has a capacity dial, but it breaks the
third assumption: a fit to the model's own samples smooths a second time, so the synthetic share feeds a
systematic error back into every generation (measured for n-gram models in `ngram/README.md`). The lineage then
falls below the paper's prediction for a reason that is not absorption loss. Least squares on k features keeps the
dial and has no such effect.
