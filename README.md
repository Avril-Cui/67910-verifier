# Recursive synthetic-data verification

Linear-Gaussian experiments for studying drift, variance collapse, and verification across recursive training generations.

## Structure

```text
run_baselines.py       # Baseline comparisons and acceptance-rate sweep
run_experiments.py     # Unfiltered recursion experiments and theory checks
linear/
  linreg_recursion.py   # Simulator and analytical theory curves
  labels.py            # Regime and verifier display labels
util/
  plotting.py          # Shared axes, legends, and distribution panels
  stats.py             # Summary statistics and Bonferroni thresholds
  csv_io.py            # CSV writers and summary rows
tests/                 # Explicit least-squares reference checks
docs/                  # Mathematical setup and outstanding work
results/               # Saved experiment figures and CSVs
  baselines/           # Baseline figures and CSVs
requirements.txt
```

See [the mathematical setup](docs/linear_model_set_up.md) and [dataset-size follow-up](docs/data_size.md).

## Run

From the repository root:

```bash
pip install -r requirements.txt
python -m tests.test_linreg_recursion
python run_experiments.py
python run_experiments.py --variant B --T 15 --gens 500 --seeds 5000
python run_experiments.py --weights 0.5 0.4 0.1
python run_baselines.py
python run_baselines.py --variant A --accept-rate 0.5 --no-sweep
```

Both runners accept `--out` to override their output directory. Defaults are `results/` and `results/baselines/`, respectively.

## Implementation notes

Notes:
- All three regimes use one update for the mixture $P_n = \alpha_n \widehat Y_n + \beta_n P_{n-1} + \gamma_n Y^{\text{real}}_n$: the fit of the mixture is the mixture of the per-batch fits (all batches share X). The tests check it against an explicit (weighted) least-squares fit on every stored batch.
- Replenishment adds a fresh real batch (true σ) each generation, drawn from a separate random stream so the other regimes' draws are unchanged. Default weights (0.4, 0.4, 0.2), the Section 4 example.
- $\hat\sigma_n^2$ = weighted RSS / $(T - d\sum_b \omega_b^2)$, with $\omega_b$ the weight of each stored batch. This reduces to RSS/(T−d) for replacement and RSS/(nT−d) for accumulation.
- All six cases share X, w*, and the standard-normal noise draws for a given `--seed` (common random numbers).
- Indexing: generation 1 is the fit on real data. `sigma2[n]` is $\hat\sigma^2$ from the generation-n fit, and it sets the noise scale of the generation-(n+1) labels in Variant B.
- Pass checks use Bonferroni-corrected z-tests, because the per-generation means share seeds and are correlated. Variant B checks mean $\hat\sigma^2=\sigma^2$ only for $n\leq 10$. After that the lognormal tail that carries the mean is undersampled.
- Baselines: random discard and the oracle keep exactly k = round(accept_rate · T) synthetic labels per generation (oracle: the k with smallest |y − xᵀw\*|, i.e. τ tuned per batch), so they are matched. Rejected labels are dropped (Option A). Batches then have different rows, so training is weighted least squares with per-row loss weight ω_b. Under replenishment this means discarding synthetic labels also shifts weight toward the real batch.
- k must exceed d, so with T = 20 (Variant B) the acceptance rate must be above 0.5.
- Multithreaded BLAS is turned off by default (about 6× faster for these tiny batched solves). Export `OPENBLAS_NUM_THREADS` to override.
