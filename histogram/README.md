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

## How fast the resolution grows (`rates.py`)

Not used in the final report: `rates.py`, `results/rates.json`, their tests, `figures/final_rates.py` and `fig_rates`
are in `archive/` at the same paths. Put them back to run the commands below.

```bash
python3 -m histogram.rates             # about an hour on one core -> histogram/results/rates.json
python3 figures/final_rates.py         # -> writeup/final/fig_rates.pdf (and .png)
```

`levels.py` (the histogram panel of the paper's figure of Section 7) lets the number of bins be any integer and
grows it at five rates for 300 generations. `rates.py` uses the same model with nine rates and 3,000 generations:
arm gamma has `k_n = k_0 (1 + n f^2)^(gamma / 3)` bins, the resolution that is best for `N (1 + n f^2)^gamma` real
examples. gamma = 1 keeps pace with the evidence, gamma = 0 never refines.

What the paper predicts. A k-bin histogram of a smooth density has systematic error proportional to k^-2 and noise
proportional to k / m (measured here: exponents 2.01 and 1.00), so the learning curve has alpha = 2/3 (0.66). For
gamma < 1 the systematic error of the lineage falls as the evidence to the power -alpha gamma and dominates, so m_eff
should grow as the evidence to the power gamma. For every generation there is also a prediction with nothing fitted:
the mean of the lineage obeys an exact linear recursion (the partitions are nested), and its noise obeys the paper's
recursion with the noise of a k_n-bin fit to one batch.

Results (200 runs; m_eff / N and efficiency at generation 3,000, exponent of m_eff where the evidence is at least 30 N):

| gamma | m_eff/N, f = 0.5 | efficiency | exponent | m_eff/N, f = 0.8 | efficiency | exponent |
|---|---|---|---|---|---|---|
| 0 | 10.3 | 0.007 | 0.03 | 10.3 | 0.004 | 0.02 |
| 0.125 | 14.4 | 0.010 | 0.14 | 14.7 | 0.006 | 0.09 |
| 0.25 | 23.2 | 0.015 | 0.22 | 39.1 | 0.016 | 0.33 |
| 0.375 | 79.1 | 0.053 | 0.65 | 98.3 | 0.041 | 0.47 |
| 0.5 | 117.9 | 0.079 | 0.52 | 195.6 | 0.081 | 0.48 |
| 0.625 | 260.9 | 0.174 | 0.67 | 550.5 | 0.229 | 0.81 |
| 0.75 | 470.0 | 0.313 | 0.95 | 851.5 | 0.355 | 0.82 |
| 0.875 | 589.8 | 0.393 | 0.96 | 1619.2 | 0.674 | 0.93 |
| 1 | 746.7 | 0.497 | 1.00 | 1929.4 | 0.804 | 0.99 |

- **The prediction holds at every rate.** In all 18 lineages the predicted m_eff is within 4.5% of the measured one
  at every generation, and within 0.8% at generation 3,000. The level of a lineage is set by how fast its systematic
  error falls, and the recursions give that for any schedule of the resolution.
- **A faster resolution gives a faster lineage.** The efficiency at generation 3,000 rises with every step in gamma,
  from 0.007 to 0.50 for f = 0.5 (the limit is f).
- **The power law is only a trend here.** The exponent rises from 0.02 to 1.00 along gamma, but in steps, and it is
  not monotone at f = 0.5 (0.65 at gamma = 0.375, 0.52 at gamma = 0.5). Bins are whole numbers on nested partitions,
  so the systematic error falls in steps as bins are split, and over 3,000 generations a slow arm sees few of them.
  The recursions reproduce the steps: their exponents over the same generations agree with the measured ones to
  0.01. A clean exponent would need a model whose resolution is continuous.
- **gamma = 1/2 gives a square-root law** (exponents 0.52 and 0.48), the form the language model follows.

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
