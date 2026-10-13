# Week 1: Linear-regression recursion (Gerstgrasser setup)

Simulations for [`linear_model_set_up.md`](linear_model_set_up.md).

| File | Contents |
|---|---|
| `linreg_recursion.py` | Vectorized simulator (replace/accumulate × fixed/re-estimated σ) + theory curves |
| `run_experiments.py` | Section 6 protocol: runs both variants, plots, pass checks, CSV summaries |
| `test_linreg_recursion.py` | Checks the simulator against an explicit stacked `lstsq` reference |
| `results/` | `variant_A.png`, `variant_B.png`, and per-generation summary CSVs |

```bash
pip install -r requirements.txt
python test_linreg_recursion.py
python run_experiments.py
python run_experiments.py --variant B --T 15 --gens 500 --seeds 5000
```

Notes:
- Each fit is exact OLS on the full training set, computed from sufficient statistics. It does not use the derived recursions, so the results independently check the theory.
- All four cases share X, w*, and the standard-normal noise draws for a given `--seed` (common random numbers).
- Indexing: generation 1 is the fit on real data. `sigma2[n]` is $\hat\sigma^2$ from the generation-n fit, and it sets the noise scale of the generation-(n+1) labels in Variant B.
- Pass checks use Bonferroni-corrected z-tests, because the per-generation means share seeds and are correlated. Variant B checks mean $\hat\sigma^2=\sigma^2$ only for $n\leq 10$. After that the lognormal tail that carries the mean is undersampled.
