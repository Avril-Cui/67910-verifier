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

This is a fixed-predictive-variance specialization of the plan: the penalty anchors
mean predictions only. The positive variance v in the KL is a fixed hyperparameter,
not an oracle noise estimate. It does not optimize a Gaussian KL over variance.
Variant A always generates noise with the true, fixed sigma.

The Method 2 runner now defaults to `variance_protocol="within_batch"` for both
the unregularized control and every regularized run. For each batch b, fit its own
**unregularized** least-squares mean and compute

    s_b² = ||y_b - X_b w_OLS,b||² / (N_b - d),
    v_n = sum_b omega_b N_b s_b² / sum_b omega_b N_b.

Variant B uses sqrt(v_n) to generate the next batch's noise. Each batch's residual
removes its own linear mean, so disagreement between batch means and anchoring
bias do not become noise. The implementation accumulates mass-weighted batch
variance estimates, not pooled RSS divided by a single global degrees of freedom.
This matters for unequal batch sizes. It uses observed labels and designs only.
Full-rank Gaussian designs and label-independent selection are required; the API
supports complete batches and random discard, and rejects label-dependent filters
with this protocol. Method 1 and all shared simulator defaults remain unchanged.

For equal-size complete batches, the updates are:

- Replacement: v_n = s_new².
- Accumulation: v_n = ((n-1) v_(n-1) + s_new²) / n.
- Replenishment: v_n = beta v_(n-1) + alpha s_syn² + gamma s_real².

Conditionally, the synthetic batch estimate has expectation v_(n-1), and the fresh
real estimate has expectation sigma². Thus replenishment's expected update is
(1-gamma) v_(n-1) + gamma sigma². Accumulation's noise process is a martingale,
not a consistent estimate of the true noise from synthetic data alone.
Replacement still has multiplicative chi-square noise and typical variance
collapse. This update removes confounding; it does not prevent every form of collapse.

With the same random draws and no filtering, these variance trajectories are
independent of lambda: per-batch OLS removes the generating linear mean exactly.
The B noise panels therefore show one shared curve, with this fact in their titles.
Prediction errors can and do differ across lambda.

The old `mixture_residual` protocol is still available. It uses weighted residuals
around the final fitted mean divided by an OLS effective degrees of freedom. It
includes between-batch mean disagreement and regularization bias, so it is not an
intrinsic-noise estimator in this recursion. It remains the shared simulator default
for compatibility with existing baselines and Method 1. Select it explicitly to
compare variance modeling choices; both controls must use the same protocol.

The fixed-input, data-retention and replenishment protocols remain in place.
This does not implement fresh synthetic inputs or the future language-model
experiment. Replenishment normalizes source masses. A rank-deficient reference
covariance leaves unobserved directions unanchored. Strong anchoring preserves
initial estimation error and can obstruct learning from fresh real data.

## Reproducing the figures

```bash
python3 run_method2.py --plot-only
python3 run_method2.py --gens 50 --seeds 2000 --lambdas .01 .1 1 10
python3 -m tests.test_method2

# Same experiment with the old total-mixture residual model:
python3 run_method2.py --variance-protocol mixture_residual --out results/method2_comparison
```

Use `--variant A` or `--variant B` for one variant, `--out` for another directory,
and `--max-generation` to truncate the displayed horizon without extrapolation.
The overview has A/B rows and regime columns, means with ±1 SE. The regime figures
add B noise means/SE and medians/IQR. Noise panels use log axes. Error is excess
population prediction MSE: irreducible sigma² is excluded.

Current settings: d=10, T=N0=M=50 for A and 20 for B, sigma=1, 50 generations,
2,000 trajectories, seed=0, reference size=100, KL predictive variance=1,
replenishment masses (0.4, 0.4, 0.2), all candidates used. The four predeclared
positive lambdas are 0.01, 0.1, 1, 10. These are a sensitivity sweep, not a
validation-selected winner. Trajectory seeds are shared across lambdas.

The previous A plot contained only lambda=0.01 and its zero-lambda control over
10 generations. It did not contain multiple positive-lambda curves. In an
approximately isotropic replacement design, the deviation from the initial mean
contracts by roughly 1/(1+lambda) per generation. At lambda=0.01 the characteristic
time is about 100 generations, explaining the small early difference.

Generation-50 mean excess prediction error / c for Variant A:

| Regime | lambda=0 | 0.01 | 0.1 | 1 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replace | 49.747 | 26.949 | 5.081 | 1.263 | 0.994 |
| Accumulate | 1.604 | 1.541 | 1.254 | 1.006 | 0.988 |
| Replenish | 0.561 | 0.530 | 0.454 | 0.688 | 0.935 |

Strong penalties stabilize replacement and accumulation near the initial fit;
this is preservation of existing information, not recovery of new information.
Replenishment benefits from a moderate penalty here, but large lambda retains
the initial fit's errors and prevents full use of incoming real labels. Values
slightly below 1 at large lambda reflect the empirical initial error (about
0.988c), not a demonstrated improvement beyond the expected real-only error.
Variant B replacement is tail-sensitive: finite-sample means and ±SE do not
reliably capture rare extreme paths, even with 2,000 trajectories.

The gray real-only comparator is a theoretical expected error: 1 in units of c
for replacement/accumulation and 1/n for replenishment. It is not an empirical fit.

Saved tables `variant_{A,B}_lambda_*.csv` include full-precision means, standard
errors, medians, quartiles, references, variance protocol, and simulation settings.
Divide by `plot_scale` to obtain plotted values. Controls repeated across files
are checked for consistency before plotting. Previous tables are preserved in
`previous_runs/` and are excluded from current figures. Running another sweep
archives the previous tables so protocols and experiment settings cannot mix.

Tests compare both variance protocols against explicit stored-batch weighted
least squares, including augmented-design regularization, random discard,
unequal batch sizes and zero source masses. They also check lambda-independent
batch-noise trajectories and unchanged Variant A predictions across protocols.
