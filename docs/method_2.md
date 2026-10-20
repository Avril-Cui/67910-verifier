# Method 2: KL-regularized linear regression

Implements Equation (3) of the project plan in the existing linear simulator.
The plan's G0 is the repository's generation-1 fit on real labels. Its parameters
w0 are copied once and frozen. A separate fixed set R of Gaussian input contexts
uses random stream `[seed, 4]`; it has no labels and is never used for training
rows or evaluation. Population test error is computed analytically, so no test
examples are reused for regularization.

## Objective and exact solution

Define p_w(y | x) = Normal(x^T w, v), with the same fixed positive predictive
variance v for both the initial and current models (`kl_variance`, default 1).
Then forward KL(initial || current), averaged on R, is

    KL_R = (w - w0)^T C_R (w - w0) / (2 v),
    C_R = X_R^T X_R / |R|.

For training row weights omega, W = sum omega, G = X^T diag(omega) X,
and b = X^T diag(omega) y, minimize

    L(w) = sum omega (y - x^T w)^2 / (2 W) + lambda KL_R.

The exact normal equations are

    (G + W lambda C_R / v) w = b + W lambda C_R w0 / v.

Normalizing the supervised loss makes lambda comparable across regimes and
training-set sizes. Lambda zero preserves the original simulator. Regularization
starts at generation 2 and accepts all candidates by default; it can also be
combined with existing filters through the simulator API. Real-only reference
modes reject positive lambda to preserve their baseline meanings.

The implementation maintains sufficient statistics rather than storing all data.
Under regularization the historical data residual gradient need not vanish; both
that gradient and its cross term in the residual sum of squares are retained.

## Variance and protocol choices

This is a fixed-predictive-variance specialization of the plan, regularizing mean
predictions only. The variance v is a user-specified hyperparameter, not an oracle
estimate and not the residual variance. Variant B still generates labels using
the previous residual noise estimate. It does **not** optimize a full Gaussian
KL over both mean and variance. The existing weighted-RSS / effective-dof noise
statistic is retained for comparisons; under KL regularization it is a diagnostic,
not an unbiased noise estimator. Thus this method does not directly prevent
variance collapse.

All existing fixed-input, data-retention, and replenishment protocols remain in
place. In particular this does not implement the plan's fresh synthetic inputs
or future language-model experiment. Replenishment uses normalized source masses.
The reference covariance can be rank-deficient when |R| < d; directions it does
not observe are not anchored. Large lambda need not improve test error because
it also preserves errors in the initial model.

## Reproducing the figures

```bash
# Redraw the saved results in the same layout as Method 1; no simulation.
python3 run_method2.py --plot-only

# Reproduce the original experiments, verify their controls, and draw the figures.
python3 run_method2.py
python3 -m tests.test_method2
```

Use `--variant A` or `--variant B` to draw only that variant, and `--out` to select
another output/source directory. `--max-generation 50` optionally limits the
shown horizon; it never extrapolates Variant A beyond its saved generation 10.

The saved experiment sizes remain:

| Variant | d | T=N0=M | Generations | Trajectories | Lambda |
| --- | --- | --- | --- | --- | --- |
| A | 10 | 50 | 10 | 5000 | 0.01 |
| B | 10 | 20 | 300 | 2000 | 0.01, 0.03 |

Both use sigma=1, seed=0, reference size=100, KL predictive variance=1, and
replenishment source masses (0.4, 0.4, 0.2). Every candidate is used. These are
replots of the original results, not experiments matched to Method 1's 50-generation,
200-trajectory configuration. Horizons and trajectory counts are explicit in the figures.
Baseline statistics are checked against the original `results/variant_A_summary.csv`
and `results/variant_B_summary.csv` when simulations are rerun.

Current figures in `results/method2/`:

- `overview.png`: the Method 1 layout, with A and B in rows and the three regimes
  in columns. Blue is unfiltered, green is Method 2 at lambda=0.01, orange is
  Method 2 at lambda=0.03 (available for B only). Lines show means with ±1 SE bands.
  Each variant uses its own error normalization c. Wide ranges use logarithmic axes.
- `method2_replace.png`, `method2_accumulate.png`, `method2_replenish.png`: a large
  A/B error panel (solid A, dashed B), plus B noise variance as mean ±SE and
  median/IQR. Noise panels retain logarithmic axes to expose collapse and tail effects.

The gray real-only comparator is an **expected error**, not an empirical trajectory.
It is 1 in units of c for replacement and accumulation, which have only the initial
real batch; it is 1/n for replenishment, which receives fresh real labels.
The plotted error is excess population prediction MSE, excluding irreducible sigma².

The three original CSVs remain unchanged:

- `method2_A.csv`
- `variant_B_kl_lambda_0.01.csv`
- `variant_B_kl_lambda_0.03.csv`

Rows contain full-precision means, standard errors, medians and quartiles in raw
units; divide by `plot_scale` to recover plotted values. Reference curves and
simulation settings are included. Shared B controls are deduplicated and checked
for consistency before plotting. The `alpha`, `beta`, and `gamma` metadata specify
replenishment source masses only. The superseded three PNG layouts are replaced
by the overview and per-regime figures above.

Variant B replacement remains tail-sensitive. These settings lower test error
and slow typical variance collapse over 300 generations, but do not demonstrate
long-term distributional stability. The residual variance update can feed
regularization-induced residuals back into generation noise.
