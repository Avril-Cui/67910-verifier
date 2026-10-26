# Next methods: literature-grounded priorities

These are **proposed experiments**, not implemented or established improvements.
Current results support constant KL as a baseline, not a claim that KL is uniquely
effective. The gradient control remains competitive on balanced labels. Keep the
fixed-row training budget and hidden later provenance for every proposal.

Results now live under [Method 1](method1/results/RESULTS.md) and
[Method 2](method2/results/RESULTS.md). The added previous-reference threshold
selection experiment mainly skips updates at its validation-selected thresholds;
it does not establish useful learning beyond freezing initialization. This is
separate from the earlier fixed-cardinality selector and from the parameter
trust-region proposal below.

## 1. Bounded mixed-data replay plus constant KL — first priority

**Motivation.** [Collapse or Thrive, ICML 2025](https://proceedings.mlr.press/v267/kazdan25a.html)
finds that data retention and fixed-size archive subsampling materially change
recursive outcomes. [Layerwise Proximal Replay, ICML 2024](https://proceedings.mlr.press/v235/yoo24a.html)
combines replay with restrictions on representational movement to stabilize online
learning. The latter studies continual learning, not synthetic recursion; our
predictive-KL adaptation is a hypothesis, not their published algorithm.

**Experiment.** Maintain a uniform reservoir of 400 historical observations,
without checking their origins or correctness. At each round train on exactly
200 rows, divided between current arrivals and the previous reservoir. Update
the reservoir only after training, from all incoming observations, so a current
row cannot simultaneously be a replay row. Keep memory fixed; no full archive.

$$\hat\theta_n=\arg\min_\theta\left\{
\frac1{200}\sum_{i\in S_n^{\rm new}\cup S_n^{\rm replay}}
\ell(\theta;x_i,y_i)
+\lambda\widehat D_{\rm KL}(p_{n-1}\|p_\theta)
+\frac\rho2\|\theta\|^2\right\}.$$

Keep $\lambda=10$ initially; independently validate replay fractions 1/4, 1/2,
and 3/4. Compare random replay without KL, KL with replay, and the current
arrival-only KL baseline. All methods using replay have the same memory budget.
The old arrival-only baseline has less memory and must be labeled accordingly.
No special real-only buffer or protection of identified later real rows is allowed.

**Hypothesis.** Actual historical labels may retain useful information that one
previous parameter vector compresses imperfectly. Replay may also retain old
errors and slow improvement, so benefit is not guaranteed. The key ablation is
whether any improvement comes from memory, KL, or their combination.

## 2. A predictive-KL trust region — second priority

**Motivation.** [Model Collapse Demystified, NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/53dbd7e34fab703a639964e2d3ee9e84-Abstract.html)
shows that synthetic training changes useful regularization choices.
[A Theoretical Perspective: How to Prevent Model Collapse in Self-consuming
Training Loops, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e92e6d20f7b5db5c2a1b23964d170fe2-Abstract-Conference.html)
analyzes recursive stability and the effect of real/synthetic proportions. These
papers motivate analyzing update stability; neither establishes the method below.

**Experiment.** Replace a fixed KL penalty with a constraint on the actual
distributional step of the trained predictor:

$$\min_\theta\ \frac1{200}\sum_{i\in S_n}\ell(\theta;x_i,y_i)
+\frac\rho2\|\theta\|^2
\quad\text{subject to}\quad
\widehat D_{\rm KL}(p_{n-1}\|p_\theta)\le\delta.$$

Choose three $\delta$ settings on independent validation, then freeze them for
testing. Search the nonnegative Lagrange multiplier each round until the
constraint is met, or use the unconstrained solution when it already qualifies.
The effective lambda responds to that observed batch, not the round number,
test performance, source masks or the unknown mixture fraction.

**Hypothesis.** Directly controlling movement may be more robust to curvature,
class imbalance and unusual batches than a fixed penalty. Compare constant and
declining-real-share supply with unchanged settings. Report optimization overhead.
This is a standard proximal/trust-region idea adapted to recursion, not inherently
a novel contribution. Small consecutive KL does not prevent cumulative drift or
prove convergence; the target is a bound incorporating correction, bias and noise.

## 3. Damped Fisher updates — essential optimization control

Constant KL behaves locally like a geometry-aware step-size restriction:

$$\widehat D_{\rm KL}(p_{\theta_{n-1}}\|p_{\theta_{n-1}+\Delta})
\approx\frac12\Delta^\top\hat F_{n-1}\Delta.$$

Use the same selected 200 rows and unlabeled reference inputs, but update by

$$\theta_n=\theta_{n-1}-\eta(\hat F_{n-1}+\kappa I)^{-1}\hat g_n.$$

Tune a small independent grid of step and damping values. This is a natural-
gradient control, not a verifier. It tests whether KL's benefit is explained by
optimization geometry and smoothing. LPR's geometry analysis is relevant
motivation; the displayed logistic derivation is ours. Also compare constant KL
against a tuned plain-gradient control, as in the supplementary figure. We should
not describe a KL-specific contribution if these simpler controls match it.

## What not to copy without changing assumptions

- [Self-Correcting Self-Consuming Loops, ICML 2024](https://proceedings.mlr.press/v235/gillman24a.html)
  uses expert correction, such as a physics simulator. That supplies information
  absent from our unknown-label-correctness setting.
- [Neon, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a9456f2962b306f99be4a0f99448df4b-Abstract-Conference.html)
  reverses self-training updates using systematic bias induced by generation
  samplers. Our logistic synthetic labels are unbiased samples from the current
  conditional. Ignoring ridge, their expected gradient at that generator is zero;
  simply reversing it is not a justified correction toward truth.
- [Token editing, ICML 2025](https://proceedings.mlr.press/v267/zhu25d.html)
  retains human-written source content. Label confidence is not a substitute for
  access to that source, particularly when real labels are genuinely stochastic.

## Evaluation and decision rules

1. Start with the existing constant 20%-fresh supply, then transfer settings to
   declining fresh fractions without tuning on those test outcomes.
2. Use new independent validation/test seed cohorts for future method selection.
   The existing lambda sensitivity is descriptive on an already inspected test
   cohort; it is not a fresh benchmark for repeated research decisions.
3. Keep row budgets, memory budgets and fit/gradient counts explicit. Compare each
   candidate with constant KL, random training, and the relevant optimizer/memory
   control. Retain negative results in an archive.
4. Measure excess CE, TV, probability estimation bias/variance, and minority
   behavior. Require improvement beyond freezing initialization, not variance
   suppression alone. Keep oracle labels outside training.
5. Analyze linear known-noise dynamics before claiming analogous logistic bounds;
   empirical performance does not establish asymptotic non-collapse.

**Recommended order:** replay with and without KL first; KL trust-region updates
second; include Fisher and plain-gradient controls when interpreting both. Do not
add more confidence-based rejection rules until they demonstrate preservation of
stochastic minority labels.
