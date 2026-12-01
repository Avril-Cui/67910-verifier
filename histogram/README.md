# Histogram lineage: a control for absorption loss

A tractable check of the third cause in the paper (`writeup/final`, Section 5.4). An anchored update averages the
previous model with the fit to the new batch. Averaging cancels noise, but it leaves the systematic error, the part
of the target that the model's resolution does not capture. This experiment turns that cause on and off in a model
where the paper's assumption holds exactly.

```bash
python3 -m histogram.simulate          # about 3 minutes -> histogram/results/summary.json
python3 figures/final_histogram.py     # -> writeup/final/fig_histogram.pdf (and .png)
python3 -m unittest histogram.tests -v
```

Needs only numpy and matplotlib.

## Setup

- **Target.** A smooth density on [0, 1], discretized to 4,096 cells.
- **Learner.** A histogram with k equal bins (k a power of two). It is nonparametric: the resolution k has to be
  chosen, and a fit to m examples is best at a k that grows with m.
- **Setting.** The paper's: N = 4,000 examples per generation, a fraction f fresh and the rest sampled from the
  previous model, no labels, no archive. The copy is exact.
- **Update.** `p_n = a_n * histogram_k(batch) + (1 - a_n) * p_{n-1}` with growing trust `a_n = f / (1 + n f^2)`.
- **Risk.** `(1/2) sum (p - P)^2 / P`, the quadratic form of the KL divergence. The expected KL of a histogram is
  infinite (a bin can be empty), so the KL itself cannot be used.
- **Effective sample size.** The learning curve is that of the best histogram on m real examples,
  `min_k {bias(k) + noise(k) / m}`. It is known in closed form and inverted exactly; nothing is fitted.

The three arms differ only in how the resolution is chosen:

| Arm | Resolution |
|---|---|
| `batch` | fixed at the value that is best for one batch of N real examples (32 bins) |
| `grow` | the value that is best for N(1 + n f²) real examples, the evidence the theory says the lineage holds; bins are only refined, never merged |
| `fine` | fixed at 8 times the batch value (256 bins) from generation 0 |

## Results

Mean of 300 runs, 200 generations. m_eff / N:

| f | Generation | Theory 1 + n f² | `batch` | `grow` | `fine` |
|---|---|---|---|---|---|
| 0.5 | 10 | 3.5 | 3.51 | 3.39 | 0.38 |
| 0.5 | 50 | 13.5 | 7.47 | 13.63 | 2.86 |
| 0.5 | 100 | 26 | 8.63 | 26.25 | 7.98 |
| 0.5 | 200 | 51 | 9.39 | 51.67 | 20.28 |
| 0.2 | 200 | 9 | 6.66 | 8.96 | 1.54 |
| 0.8 | 200 | 129 | 9.94 | 128.47 | 80.66 |

- **Resolution tied to one batch: saturation.** The `batch` arm follows the paper's prediction
  `R_n = B + V_0 / (1 + n f^2)` within 2.1% at every generation and every f, and approaches the predicted ceiling of
  10.3 N. Its efficiency at generation 200 is 0.09 for f = 0.5.
- **Resolution that grows with the evidence: no collapse.** The `grow` arm stays within 3.1% of the exact-copy theory
  at every generation and every f. Its efficiency at generation 200 is 0.51 for f = 0.5 and 0.80 for f = 0.8, the
  theory's limit f.
- **A fixed finer resolution only moves the ceiling.** The `fine` arm starts at 0.05 N, because 256 bins are too many
  for one batch, overtakes the `batch` arm near generation 110 for f = 0.5, and is still rising at generation 200.
  Its own ceiling is the systematic error of 256 bins.

Why it works: a finer histogram of one batch is noisy, but it keeps the weak evidence about fine structure that a
batch-tuned fit smooths away. Averaging over generations then cancels the noise and keeps the evidence.

## Cautions

- The `grow` schedule is computed from the known target (the best resolution for a given number of real examples) and
  uses f. A practical learner would have to choose its resolution from data.
- A histogram is linear in the data, and the update averages densities exactly. A neural network has neither
  property, and no explicit resolution to set. The experiment shows that absorption loss is not forced by the
  setting; it does not show how to remove it from a language model.
- Bins are powers of two, so the learning curve is piecewise and its exponent is only roughly constant (about 0.70
  around N, with a noise share of 0.79). The ceiling is therefore taken from the exact inverse of the learning curve,
  not from the power-law formula `(1 - alpha)^(-1/alpha)`.
- For f = 0.2 the theory itself reaches only 9 N in 200 generations, below the `batch` ceiling, so the arms separate
  less there.
