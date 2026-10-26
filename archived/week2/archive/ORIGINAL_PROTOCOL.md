# Week 2: fresh-data replenishment with a fixed training budget

This is a separate classification experiment. All earlier studies and results
are preserved. [Results and plots](results/RESULTS.md).

**Current presentation:** focus on constant KL with $\lambda\in\{1,10,30\}$.
The independently validation-selected value remains 10. Scheduled KL and selection
heuristics are excluded from the current figures; the original full comparison,
including negative results, is saved in
[the archive](results/archive/full_comparison/RESULTS.md). The competitive gradient
control is shown separately. [Proposed next methods](NEXT_METHODS.md).

```bash
python3 -m week2.kl_sweep --resume
python3 -m week2.run --plot-only
```

The protocol below documents the original experiment as well as the retained
baselines. Original simulation, validation and audit data are unchanged.

**Question:** Can origin-blind selection improve learning from fresh, contaminated
arrivals under a fixed supervised training-data budget, beyond simply preserving
the initial model or reducing update size?

## Data and observable information

Reuse the existing logistic model and exact convex solvers:

$$X\sim\mathcal N(0,I_5),\qquad
Y\mid X\sim\operatorname{Bernoulli}(p_\star(X)),\qquad
p_\star(x)=\sigma(1.5x_1+b_\star).$$

Calibrate $b_\star$ to positive prevalence 50% or 10%. The same teacher orientation
across independent runs permits direct estimation-variance comparisons.

Round zero trains on 200 trusted real observations. At each round $n=1,\dots,100$,
receive 400 new independent input vectors: exactly 80 have fresh real labels and
320 have labels sampled from that learner's previous model. Shuffle origins.
Thus the expected arrival law is

$$Q_n=0.2P_\star+0.8P_{\theta_{n-1}}.$$

Counts are fixed, so the full batch is stratified by unobserved origin, rather
than 400 independent mixture draws. Labels are stochastic Bernoulli samples,
never argmax labels. Every method generates from its own previous parameters;
exogenous inputs, assignments, and label uniforms are shared for paired comparisons.

Main methods train on exactly $N=200$ of the $B=400$ current arrivals. They retain
parameters, the trusted initial model, and 256 fixed independent unlabeled reference
inputs, but no historical training rows. Source masks, mixture fraction, truth,
and test information are not learner inputs. The fixed ridge is $10^{-4}$ on all
parameters, including intercept. Losses are normalized by supervised row count.

## Methods

| Method | Selection and update |
|---|---|
| Uniform random | Uniform 200-row subset, converged logistic fit |
| Frozen-reference KL selection | Fit size-200 candidates and choose low predictive KL to initial model |
| Previous-reference KL selection | Same search, referencing previous model |
| Confidence selection | Top 200 by initial classifier probability of each observed label |
| Constant KL loss | Same random 200 rows, forward predictive KL to previous model |
| Scheduled KL loss | Same random 200 rows, increasing previous-model KL weight |
| Gradient control | Same random 200 rows, one constant or decaying gradient step selected on validation |
| All arrivals | Fit all 400 rows; larger-budget reference |
| Frozen initial | No updates; preservation reference |
| Pooled-real oracle | Accumulate all real rows using hidden provenance; privileged reference |

The fixed-budget selectors adapt the old KL batch-selection principle:

$$\min_{S\subseteq\mathcal A_n,\ |S|=N}
\frac1{|\mathcal R|}\sum_{x\in\mathcal R}
D_{\mathrm{KL}}\!\left(
\operatorname{Bern}(p_{\mathrm{ref}}(x))\,\middle\|
\operatorname{Bern}(p_{\hat\theta(S)}(x))\right).$$

Search one eight-block greedy deletion path from the full batch to exactly 200
rows, ranking deletions by logistic influence scores. Compare the final exact
fit against one exact fit on a uniform 200-row candidate, selecting the lower KL.
This is a heuristic, not a globally optimal solution. This fixed-cardinality
objective replaces the old maximum-cardinality threshold problem **only here**;
cap relaxation and fallback are not used, and no threshold guarantee is claimed.

Confidence selection is an adaptation of the latent-space-filtering paper's
class-confidence principle. It uses raw logistic features and the original model,
not a diffusion embedding or an externally trained verifier. It may select easy
or majority examples and discard useful stochastic labels; evaluate that explicitly.

The KL-loss methods minimize

$$\frac1N\sum_{i\in S_n}\ell(\theta;x_i,y_i)
+\lambda_n\frac1{|\mathcal R|}\sum_{x\in\mathcal R}
D_{\mathrm{KL}}\!\left(p_{\theta_{n-1}}(\cdot\mid x)\|p_\theta(\cdot\mid x)\right)
+\frac{10^{-4}}2\|\theta\|^2.$$

Tune constant $\lambda\in\{1,10,30\}$ and scheduled
$\lambda_n=(1+\lambda_1)(1+(n-1)/20)^{0.6}-1$ with
$\lambda_1\in\{1,10,30\}$. Gradient step candidates start at 0.1, 0.5, or 1,
with exponent 0 or 0.6. Use 30 independent validation trajectories per class
condition and minimum final **sampled clean validation CE**. This requires offline
clean validation information; no clean label is used to select rows or update
within a test trajectory. Test seed 72025 is disjoint from validation seed 62025.

## Evaluation and compute

Run 200 independent test trajectories per condition and 100 recursive rounds.
Use 2,048 held-out inputs per trajectory for expected CE, both KL directions, TV,
squared Hellinger, JS, Brier, accuracy, positive precision/recall, prevalence,
and conditional label variance. Truth is evaluation-only. Save source-specific
retention only after selection. Undefined precision is NaN with finite-run counts.

Estimate prediction variance on 1,024 independent common inputs, with jackknife
SE; report bias squared and probability MSE as well. Variance reduction alone is
not evidence of improvement. FID and image generative precision/recall are not
meaningful in this conditional logistic setting.

Fixed $N$ is a **supervised training-row budget**, not equal wall-clock compute.
Selection scans all $B$ candidates and performs extra fits. Save fit counts and
worker times, and label larger-budget and privileged controls explicitly.

## Literature grounding and next studies

- [MAD, ICLR 2024](https://proceedings.iclr.cc/paper_files/paper/2024/hash/ebc042e767de551803ccfcc45e2454f5-Abstract-Conference.html):
  fresh real plus previous-model synthetic arrivals; quality/diversity diagnostics.
- [Collapse or Thrive, ICML 2025](https://proceedings.mlr.press/v267/kazdan25a.html):
  fixed-budget motivation. Their archive subsampling is a **different workflow**
  from the current-arrival protocol here; add it as a separate memory experiment.
- [Latent Space Filtering, AAAI 2026](https://ojs.aaai.org/index.php/AAAI/article/view/39067):
  initial-real reference confidence as an individual-sample scoring comparator.
- [Token editing, ICML 2025](https://proceedings.mlr.press/v267/zhu25d.html):
  motivates protecting difficult/rare patterns and deriving method-specific error
  dynamics. Its editing bound does not transfer to this selection protocol.

Next: declined fresh fractions, archive subsampling with matched memory, training
budget and runtime sensitivity, and linear known-variance theory separating
inherited error, selection bias and fitting noise. Preserve this first constant-
fraction study as the baseline; do not infer asymptotic guarantees from its horizon.

## Reproduction

From the repository root:

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest week2.tests -v
python3 -m week2.run --resume
python3 -m week2.run --plot-only
python3 -m week2.audit
```

Four workers produce resumable 25-trajectory shards. Configuration and source
hashes guard resumption. Use another `--out` directory for changed configurations.
The training code imports the existing classifier and KL solvers without editing
them. Raw results include model parameters and selected row indices.
