# Recursive logistic regression: Methods 1 and 2

**Question:** Can KL-based selection or regularization prevent degradation under hidden
real/synthetic provenance while preserving learning from fresh real data?

**Scope:** The original study below implements Method 1 and its threshold variants.
A separate [Method 2 study](method2/README.md) now tests KL-regularized loss with
frozen and previous-model references. Method 3 remains outside this investigation.

## 1. Data and model

- Binary logistic model:

  $$
  x\sim\mathcal N(0,I_d),\qquad
  p^\star(x)=\sigma\!\left((w^\star)^\top x+b^\star\right),\qquad
  y\mid x\sim\operatorname{Bernoulli}\!\left(p^\star(x)\right),
  \qquad \sigma(z)=\frac{1}{1+e^{-z}}.
  $$

- Fit an initial model $p_0$ on trusted real training data. The original Method 1
  freezes it as the reference. Method 2 compares that anchor with the previous
  model; global tuning uses separate trusted validation trajectories.
- Sample synthetic labels from $\operatorname{Bernoulli}(p_{n-1}(x))$; do not use argmax
  labels. Each learner generates its own future data using shared exogenous draws.
- Use the same small, fixed $\ell_2$ penalty on fitted parameters, including the
  intercept, to keep separable-sample fits finite. Normalize loss by row count.
- Start with balanced classes; repeat with approximately 10% minority prevalence.

Bernoulli variance is $p(1-p)$, so there is no independent noise parameter.
Do not copy the Gaussian A/B variants or separate variance constraint.

## 2. Recursive protocols

| Regime | Available pool after initialization |
|---|---|
| Replace | Current synthetic batch |
| Accumulate | Initial data plus all synthetic arrivals |
| Replenish | Initial data plus mixed arrivals: 20% fresh real, 80% synthetic |

Use equal row weights. Hide later provenance from learners. Filter the whole
available pool, including initial and previously rejected rows. Never update the
reference using identified fresh-real rows.

First reuse a fixed Gaussian input design; then test independently drawn arrival
inputs. Neither setting captures generated language-model contexts.

## 3. Method 1 and its variants

For pool $\mathcal P_n$, fit a logistic model $p_S$ to each proposed subset
$S\subseteq\mathcal P_n$. On fixed, independent **unlabeled** reference inputs
$\mathcal R$, define

$$
D(S)=\frac{1}{|\mathcal R|}\sum_{x\in\mathcal R}
D_{\mathrm{KL}}\!\left(
\operatorname{Bernoulli}(p_0(x))\,\middle\|\,
\operatorname{Bernoulli}(p_S(x))
\right).
$$

The selection objective is

$$
\max_{S\subseteq\mathcal P_n}|S|
\quad\text{subject to}\quad D(S)\le\delta,
\qquad |S|\ge n_{\min}.
$$

Compare two threshold variants:

- **Fixed:** use a validation-chosen threshold $\delta_{\mathrm{base}}$.
- **Capped adaptive:** if the fixed search fails, choose the visited subset with
  smallest KL, breaking ties by larger size. Accept it only if
  $D(S)\le C\delta_{\mathrm{base}}$, with preset cap $C=2$, and record
  $\delta_{\mathrm{used}}=\max\{\delta_{\mathrm{base}},D(S)\}$.
  This rescue prioritizes the smallest relaxation over retained count;
  $C=1$ disables relaxation.

Use a budgeted greedy search with approximate deletion rankings and exact refits
for feasibility; it does not guarantee a globally largest subset. Check against
exact deletion refits on small pools. Predeclare $n_{\min}$ and the search budget.
If no subset qualifies, keep the previous model and report a skipped update.

Controls: unfiltered training, matched random discard, the frozen initial model,
and an evaluation-only pooled-real oracle. Random discard matches each variant's
selected counts and skips using its own pool.

## 4. Evaluation

- Primary: held-out cross-entropy and excess cross-entropy. For fitted model
  $\hat p$, the latter is

  $$
  \mathbb E_{x\sim\mathcal N(0,I_d)}\!\left[
  D_{\mathrm{KL}}\!\left(
  \operatorname{Bernoulli}(p^\star(x))\,\middle\|\,
  \operatorname{Bernoulli}(\hat p(x))
  \right)\right].
  $$

  Simulator truth is evaluation-only.
- Also track accuracy, Brier score, predicted class prevalence, predictive entropy,
  and minority recall; accuracy alone can conceal probability degradation.
- Report origin-specific retention, base/used KL violations, relaxation factors,
  skips, and gaps to the frozen model and pooled-real oracle.
- Select base thresholds on independent validation trajectories; fix caps before
  testing. Report test
  means with standard errors and medians for unstable settings.

## 5. Investigation order

1. **Baselines:** start with $d=5$, initial/arrival sizes $200$, 50 generations,
   50 validation and 200 test trajectories. Verify sampling, finite fits, and
   equivalence to unfiltered training when filtering is disabled.
2. **Method 1 comparison:** compare fixed and capped adaptive selection under
   matched controls. Test whether replenishment improves beyond unfiltered
   training, rather than merely preserving the initial model.
3. **Theory:** analyze population recursion and a local finite-sample approximation
   using logistic-loss curvature. Investigate bounded predictive KL without
   assuming the linear-regression formulas transfer exactly.
4. **Transfer:** extend a useful mechanism to small softmax models with rare
   classes before attempting language-model experiments.

**Success:** lower cross-entropy than updating controls, minority-probability
preservation, and improvement beyond the frozen model when real data arrive.

## Implementation

The logistic simulator, both Method 1 variants, genuinely matched random controls,
and plotting are implemented. See [run instructions and protocol](IMPLEMENTATION.md),
[saved results and interpretation](RESULTS.md), and
[theory assumptions and conditional bound](THEORY.md).

A separate [moving-reference replenishment experiment](dynamic/README.md) tests
arrivals-only selection with protected history, frozen/averaged/validation-gated
references, and controls that account for the trusted holdout budget. It does
not replace the original whole-pool study above.

The [cross-fitted gradient-directed experiment](gradient/README.md) uses mixed
arrivals to guide selection while keeping an exact KL guard. It needs no trusted
holdout, row origins, or mixture ratio, and compares selection with matched
random discard and an all-arrival gradient-step baseline.

The [Method 2 implementation](method2/README.md) minimizes mean cross-entropy plus
a predictive KL penalty, using every row in either the full available pool or the
current arrivals. See its [results and figures](method2/RESULTS.md) and
[population interpretation](method2/THEORY.md). Run it separately:

```bash
python3 -m classification.method2.tests
python3 -m classification.method2.run --workers 4
python3 -m classification.method2.run --plot-only
```

```bash
python3 -m classification.tests
python3 -m classification.run --workers 4
python3 -m classification.run --plot-only
```
