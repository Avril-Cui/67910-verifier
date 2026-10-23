# Variance diagnostics

Computed from the existing 200-generation replenishment fits. No retraining,
retuning, or changes to the recursive simulation were made.

## Conditional label variance

$$V_{\mathrm{label},n}=\mathbb{E}_X[p_n(X)(1-p_n(X))].$$

This is the fitted Bernoulli noise variance, averaged over Gaussian inputs.
Logistic regression has no independently estimated noise-variance parameter.
Smaller values mean more confident predictions, which need not be more accurate.
The purple line is the true population conditional variance. Values are computed
by 100-point Gaussian quadrature; bands show ±1 SE across independent runs.

![Conditional label variance](conditional_variance.png)

## Variance across training runs

$$V_{\mathrm{fit},n}=\mathbb{E}_X[\mathrm{Var}_{s}(p_{n,s}(X))].$$

This measures variation in learned probabilities across independently generated
training trajectories. Each simulated teacher has a different random slope
direction, so we first rotate each teacher onto the same first coordinate axis.
Gaussian inputs are rotation invariant. This removes differences in the true
task from the variance estimate. Simulator truth is used only in this diagnostic,
and never by the learner. The variance uses the unbiased sample estimator across
runs. Bands show ±1 delete-one-run jackknife SE, conditional on the shared input
grid; they do not include numerical integration error over that grid.

![Training prediction variance](prediction_variance.png)

These quantities measure different things. Stable conditional label variance
does not imply stable estimation variance or low test loss. Neither variance
alone is a complete measure of model collapse.

The CSV files also include input-wise probability spread,
$\mathrm{Var}_X[p_n(X)]$, which obeys

$$\mathbb{E}_X[p_n(X)(1-p_n(X))]+\mathrm{Var}_X[p_n(X)]
=\mathbb{E}_X[p_n(X)](1-\mathbb{E}_X[p_n(X)]).$$

Reproduce with `python3 -m classification.method2.variance`.

## Observed results at generation 200

| Condition | Method 2 training variance | Full-history training variance | Reduction |
|---|---:|---:|---:|
| fixed_balanced | 0.001421 | 0.001761 | 19.3% |
| fresh_balanced | 0.001417 | 0.001740 | 18.6% |
| fixed_minority_0.1 | 0.000940 | 0.001151 | 18.3% |
| fresh_minority_0.1 | 0.000903 | 0.001035 | 12.8% |

Method 2 reduces variation across training runs relative to full-history training in all four conditions at this checkpoint. Its late trajectory is flatter, while the real-only oracle continues toward much lower variance. Conditional label variance stays near the true population level rather than collapsing toward zero. These finite-run diagnostics do not establish asymptotic convergence or separate all sources of test loss.
