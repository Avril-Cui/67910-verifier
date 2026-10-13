# Week 1: Linear-regression recursion (Gerstgrasser setup)

Simulations for [`linear_model_set_up.md`](linear_model_set_up.md).

| File | Contents |
|---|---|
| `linreg_recursion.py` | Vectorized simulator (replace/accumulate/replenish × fixed/re-estimated σ) + theory curves |
| `run_experiments.py` | Section 6 protocol: runs both variants, plots, pass checks, CSV summaries |
| `run_baselines.py` | Section 6 baselines: no verification, random discard, oracle verifier, real-only fit, real-only pooling; acceptance-rate sweep |
| `test_linreg_recursion.py` | Checks the simulator against explicit stacked (weighted) `lstsq` references |
| `results/` | `variant_A.png`, `variant_B.png`, `variant_B_replace_runs.png`, and per-generation summary CSVs; `results/baselines/` for the baseline figures and CSVs |

```bash
pip install -r requirements.txt
python test_linreg_recursion.py
python run_experiments.py
python run_experiments.py --variant B --T 15 --gens 500 --seeds 5000
python run_experiments.py --weights 0.5 0.4 0.1   # replenishment (alpha, beta, gamma)
python run_baselines.py                            # ~1 min
python run_baselines.py --accept-rate 0.5 --no-sweep
```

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
