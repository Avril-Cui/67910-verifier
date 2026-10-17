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

## Reproducing the retained figures

```bash
python3 run_method2.py
python3 -m tests.test_method2
```

Use `--variant A` or `--variant B` to regenerate only that variant, and `--out`
to write to another directory. The runner writes three PNGs and three matching CSVs; no tuning
sweeps or intermediate results are retained.

| Variant | d | T=N0=M | Generations | Trajectories | Lambda |
| --- | --- | --- | --- | --- | --- |
| A | 10 | 50 | 10 | 5000 | 0.01 |
| B | 10 | 20 | 300 | 2000 | 0.01, 0.03 |

Both use sigma=1, seed=0, reference size=100, KL predictive variance=1, and
replenishment source masses (0.4, 0.4, 0.2). Every candidate is used. Baseline
statistics are checked against the original `results/variant_A_summary.csv`
and `results/variant_B_summary.csv` within their six-digit rounding precision.

Outputs:

- `results/method2/method2_A.png`: original Variant A two-panel layout. Blue,
  orange, and green retain their original regime meanings. Markers with standard
  errors and pale solid theory curves show unregularized training; dashed curves
  in matching colors show regularized mean error at lambda=0.01. Theory limits
  refer to the unregularized model.
- `results/method2/variant_B_overlay/variant_B_kl_lambda_0.01.png`
- `results/method2/variant_B_overlay/variant_B_kl_lambda_0.03.png`

Each figure has a CSV with the same stem in the same directory. Rows contain
both unregularized and regularized summaries for every generation and regime:
mean, standard error, median, and quartiles. Variant A includes test error;
Variant B includes test error and residual variance. Values are saved at full
precision in raw units; divide by `plot_scale` to recover the plotted values.
Reference curves and simulation settings are included. The `alpha`, `beta`,
and `gamma` metadata specify replenishment source masses only.

In the first three Variant B columns, gray denotes unregularized training and
color denotes KL training; solid curves are means, dashed curves medians, and
shading the interquartile range. The final column compares regime medians with
dotted baselines and solid KL curves.

Variant B replacement remains tail-sensitive. These settings lower test error
and slow typical variance collapse over 300 generations, but do not demonstrate
long-term distributional stability. The residual variance update can feed
regularization-induced residuals back into generation noise.
