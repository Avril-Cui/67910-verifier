# Gradient-directed Method 1: cross-fitted mixed arrivals

This separate replenishment experiment preserves the original and moving-reference
studies. It tests whether mixed arrivals themselves supply a useful selection
direction, with KL controlling the size of the resulting update. No clean
within-trajectory validation set, row origins, or mixture fraction is available
to either selector or to the full-arrival gradient baseline.

## Why a mixed batch can contain a direction signal

For unregularized logistic loss at the previous fitted model,

$$
g_i=(p_{n-1}(x_i)-y_i)z_i,
\qquad z_i=(x_i^\top,1)^\top.
$$

If synthetic labels are independently sampled from that same model, their
conditional expected gradient is zero. With origins independent of inputs and
the same input distribution for real and synthetic arrivals,

$$
\mathbb E_{\mathrm{syn}}[g_i]=0,
\qquad
\mathbb E_{\mathrm{mixed}}[g_i]
=\alpha_n\nabla R_{\mathrm{real}}(\theta_{n-1}).
$$

An unknown positive $\alpha_n$ scales this population direction. It is not needed
to estimate the mixed gradient, but small $\alpha_n$ makes it hard to distinguish
the signal from sampling noise. This identity does not apply unchanged to
argmax/truncated sampling, arbitrary external generators, different origin-wise
input distributions, or gradients computed far from the generating model. Ridge
has its own nonzero gradient and is treated separately in model fitting.

## Selection algorithm

Fit all 200 initial trusted examples; reserve none for feedback. Keep previously
accepted history $H_{n-1}$. Randomly split each 200-example arrival batch into two
100-example folds $A$ and $B$, independently of labels and origins.

To select from $A$, use the mean gradient $\bar g_B$ from $B$. Given the previous
history-fit Hessian $H$, rank rows of $A$ by decreasing

$$
a_i=g_i^\top H^{-1}\bar g_B.
$$

Consider the predeclared top-ranked fractions
$\{1,.75,.5,.25,.125,0\}$. Approximate the fit on history plus each subset by one
Newton step from the previous model. For its predicted displacement $\Delta$, use
the score

$$
J_B(\Delta)=\bar g_B^\top\Delta
+\frac12\Delta^\top H\Delta
+z\frac{s(\{g_j^\top\Delta:j\in B\})}{\sqrt{|B|}}.
$$

Choose the lowest negative score among proposals within the predictive KL bound;
zero admission has score zero. The curvature term penalizes large displacements.
The optional empirical SE penalty is a heuristic, not a confidence guarantee:
ranking already adapts to the guide fold. This is local approximate optimization,
not guaranteed clean-risk minimization or globally optimal subset selection.

Exactly refit the proposed half-subset on history, recompute its score and KL,
and reject it if either check fails. Swap folds to select from $B$ using $A$.
Exactly refit the union and verify

$$
\frac1{|R_X|}\sum_{x\in R_X}
D_{\mathrm{KL}}\!\left(
\operatorname{Bern}(p_{n-1}(x))\,\middle\|\,
\operatorname{Bern}(p_{\widehat\theta(H_{n-1}\cup S)}(x))
\right)\le\delta.
$$

Feasible halves do not imply a feasible union. If the union fails, try the
verified single-half subsets in score order; otherwise admit nothing and retain
the previous model. All history remains, rejected arrivals stay rejected, and all
reported fitted models use exactly the selected rows with equal weights. The
final union is checked for KL, not certified for clean-risk improvement. A moving
one-step KL bound does not guarantee small cumulative drift from the initial fit.

## Controls and evaluation

- **Unfiltered:** refit growing full history, with all 200 initial labels.
- **KL-only:** same arrivals-only/history protocol and a previous-model reference;
  maximize admissions approximately with no gradient-quality objective.
- **Matched random:** separately match each selector's admission count at every
  generation and trajectory, maintaining each control's own accepted history.
- **All-arrival gradient step:** an online Fisher-preconditioned update using every
  arriving row, with ridge and exact KL backtracking. This is a different training
  algorithm; it does not refit growing history. Its step size is tuned separately.
- **Frozen initial** and evaluation-only **pooled-real oracle**.

Every learner generates its own synthetic labels from its previous model, using
shared exogenous inputs, origin assignments, and sampling uniforms. The simulator
uses 20% real arrivals and 80% synthetic; this fraction is never passed to the
selection or gradient-step functions. Input designs are fixed or fresh Gaussian;
positive prevalence is 50% or 10%. There are five features, slope norm 1.5, and
ridge $10^{-4}$ including the intercept. There are 50 generations (49 updates),
200 arrivals per update, and 200 test trajectories in each of the four conditions.

Tune on 30 separate trajectories, seed 20000, using sampled clean evaluation
cross-entropy on 1,024 independent labeled contexts. These labels are for global
hyperparameter selection only and never guide a trajectory's subset decisions.
Selector grid: $\delta\in\{.001,.005,.02\}$ and $z\in\{0,.5,1\}$. KL-only chooses
its own $\delta$ on the same grid. The all-arrival step chooses
$\eta\in\{.025,.05,.1,.25\}$, with KL ceiling .02. Freeze choices before testing
on seed 0, with 4,096 independent evaluation contexts per trajectory.

Primary metric is true-population excess cross-entropy approximated over those
contexts; simulator truth is evaluation-only. Report paired loss differences,
admission rates (including hidden-origin diagnostics), KL, entropy, Brier score,
and recall. Logistic labels have no independent Gaussian noise-variance parameter.

## Reproduction and literature

```bash
OPENBLAS_NUM_THREADS=1 python3 -m classification.gradient.tests
OPENBLAS_NUM_THREADS=1 python3 -m classification.gradient.run --workers 4
python3 -m classification.gradient.run --plot-only
python3 -m classification.gradient.audit
```

See [results](RESULTS.md) for the completed study and figures. Each condition
saves its tuning sweep, chosen settings, code signature, trajectories and actual
admission masks, curves, means/SEs, and paired comparisons. No old results are
overwritten.

[GRAD-MATCH (Killamsetty et al., ICML 2021)](https://proceedings.mlr.press/v139/killamsetty21a.html)
is relevant literature on gradient-based subset selection. The mixed-arrival
cross-fitting and KL-protected procedure here is our experimental adaptation,
not that paper's algorithm or a consequence of its guarantees.
