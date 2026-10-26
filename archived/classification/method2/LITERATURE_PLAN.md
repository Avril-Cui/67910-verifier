# Literature-grounded replenishment experiments

## Research question

Can decreasing update sizes and averaging reduce recursive estimation noise,
while continuing to learn from fresh real observations whose origins are hidden?
Keep the trusted initial dataset, hidden later provenance, unknown mixture ratio,
and existing fixed/fresh-input and balanced/minority conditions. This document
describes the proposed protocol. Its implementation and results are now kept
separately in [annealing/README.md](annealing/README.md) and
[annealing/results/FINDINGS.md](annealing/results/FINDINGS.md).

## Relevant literature and its limits

1. **Perdomo et al. (ICML 2020), [Performative Prediction](https://proceedings.mlr.press/v119/perdomo20a.html).**
   Models influence subsequent training distributions. Their equilibrium and
   repeated-update framework motivates treating recursive training as a feedback
   process. A stable equilibrium need not minimize original-distribution risk.

2. **Drusvyatskiy and Xiao (Mathematics of Operations Research, 2023),
   [Stochastic Optimization with Decision-Dependent Distributions](https://pubsonline.informs.org/doi/10.1287/moor.2022.1287).**
   Analyze stochastic gradient and proximal methods for finding equilibria under
   distribution feedback. This supports testing conservative updates, subject to
   their convexity, sensitivity, and moment assumptions. Their results do not
   directly prove guarantees for our finite-reference predictive-KL optimizer.

3. **Cutler, Díaz, and Drusvyatskiy (JMLR 2024),
   [Stochastic Approximation with Decision-Dependent Distributions: Asymptotic Normality and Optimality](https://www.jmlr.org/papers/v25/22-0832.html).**
   The closest algorithmic match. Study projected stochastic updates with data
   sampled from the current iterate's distribution. Under specified assumptions,
   decreasing steps converge; averaged iterates with power-law steps of exponent
   between one-half and one are asymptotically normal and locally minimax optimal.
   These are equilibrium-estimation results, not automatic real-risk guarantees.

4. **Polyak and Juditsky (1992),
   [Acceleration of Stochastic Approximation by Averaging](https://epubs.siam.org/doi/10.1137/0330046).**
   Classical basis for arithmetic iterate averaging. The decision-dependent JMLR
   paper above is the more relevant extension for our recursive setting.

5. **He, Xu, and Cheng, [Golden Ratio Weighting Prevents Model Collapse](https://arxiv.org/html/2502.18049v3),
   related published article [Recursive learning without collapse: a weighting-based stabilization framework](https://doi.org/10.1093/jrsssb/qkag099).**
   Study fresh real data mixed with recursively generated samples, including
   generalized linear models and logistic experiments. Their weighted likelihood
   assigns different weights to identifiable real and synthetic datasets. This
   is a provenance-aware comparison, unavailable to our learner. Its golden-ratio
   prescription is not a universal KL coefficient or hidden-mixture solution.

6. **Kazdan et al. (ICML 2025),
   [Collapse or Thrive](https://proceedings.mlr.press/v267/kazdan25a.html).**
   Different data-memory protocols produce different recursive outcomes. This
   motivates retaining full-history training as a distinct baseline when testing
   arrival-only updates, rather than attributing all differences to KL.

## Connection specific to our logistic simulator

This derivation is ours, rather than a theorem quoted from the papers.
Let the arrival distribution induced by the current generating model be

$$
Q_\theta=\alpha P_\star+(1-\alpha)P_\theta,
\qquad z=(x^\top,1)^\top.
$$

Assume the same input distribution for both sources, fresh real labels sampled
from $p_\star(x)$, and synthetic labels sampled from $p_\theta(x)$. For unpenalized
logistic cross-entropy, the conditional mean of the arrival gradient at the
generating model is

$$
h(\theta)=\mathbb E_{Q_\theta}[(p_\theta(X)-Y)z]
=\alpha\mathbb E_X[(p_\theta(X)-p_\star(X))z]
=\alpha\nabla R_\star(\theta).
$$

Thus a fixed positive unknown $\alpha$ scales the corrective mean field without
changing its zeros. The learner need not know it to form an unbiased estimate
of $h$. Synthetic observations still add noise. Under correct specification
and identifiability, the zero is the true logistic parameter. At $\alpha=0$
there is no corrective mean signal. These claims change with hard pseudo-labels,
different synthetic input distributions, model misspecification, or older
generators. For fixed inputs the corresponding statement is conditional on the
fixed design, with expectations over its empirical input distribution.

The current fixed ridge changes the mean field to
$\alpha\nabla R_\star(\theta)+\rho\theta$; the resulting equilibrium generally
has bias. Do not claim exact convergence to the true parameter with fixed ridge.
Global theorem assumptions also require checking: Gaussian covariates are
unbounded and logistic curvature is not uniformly positive over all parameters.

## Proposed methods

**Closest reference algorithm:** arrival-only stochastic gradient with

$$
\theta_n=\theta_{n-1}-\eta_n\widehat h_n(\theta_{n-1}),\qquad
\eta_n=\eta_0\left(1+\frac{n-2}{\tau}\right)^{-\nu},\quad n\ge2,
$$

where $\nu\in\{0.6,0.8\}$ and $\widehat h_n$ is the mean gradient of all
current arrivals. This is a minibatch adaptation of decision-dependent stochastic
approximation. Projection onto a predeclared parameter ball can be tested as
a separate stability variant; do not silently add it to existing baselines.

**KL adaptation:** retain the implemented arrival-loss/previous-reference fit,

$$
\theta_n=\arg\min_\theta\left\{
\widehat L_{A_n}(\theta)+\lambda_n\widehat K_R(\theta_{n-1},\theta)
+\frac\rho2\|\theta\|^2\right\},
$$

$$
\widehat K_R(u,v)=\frac1{|R|}\sum_{x\in R}
D_{\rm KL}(\operatorname{Bern}(p_u(x))\|\operatorname{Bern}(p_v(x))).
$$

Choose

$$
\lambda_n=(1+\lambda_2)
\left(1+\frac{n-2}{\tau}\right)^\nu-1.
$$

For small updates, matching arrival/reference input distributions, and negligible
ridge, the update is approximately

$$
\theta_n-\theta_{n-1}\approx
-\frac1{1+\lambda_n}F(\theta_{n-1})^{-1}\widehat h_n(\theta_{n-1}),
$$

where $F$ is the logistic Fisher matrix. This supplies a local connection to
decreasing preconditioned steps. It is not an exact algorithm equivalence or
a direct application of the cited convergence theorems.

**Averaging:** average parameters after a predeclared fixed burn-in $b$,

$$\bar\theta_n=\frac1{n-b+1}\sum_{t=b}^n\theta_t.$$

Initially evaluate $\bar\theta_n$ while continuing to generate synthetic labels
from $\theta_n$. This changes the evaluated estimator without changing the
existing recursive data process. Using the average as the generator is a later,
separate feedback experiment. Arithmetic averaging is the reference choice;
an exponential moving average is a different method.

## Controlled experiment

Compare constant KL, constant KL plus averaging, scheduled KL, and scheduled KL
plus averaging. Also include constant/decreasing plain-gradient controls to
measure whether KL contributes beyond controlling the update size. Preserve
full-history, arrival-only, existing online-gradient, frozen-initial, and real-only
oracle comparisons; provenance-aware weighting may be an explicitly labeled
additional privileged-information benchmark, not a learner.

Start at 200 generations and extend to 1,000 if feasible. Hold batch sizes,
initial data, and paired simulator random streams fixed across methods. Every
method generates from its own designated model. Keep the current ridge for the
primary comparison; examine smaller/decaying ridge separately if late bias is
material.

Use independent validation trajectories for a small predeclared grid of schedule
scale, exponent, and burn-in; do not adapt to test loss within a trajectory.
Use the same validation budget for baselines. All tuning access is an offline
simulation protocol and must be disclosed. Test robustness to several positive
fresh-real fractions, hidden from the learner, plus the zero-fresh negative
control. For a transfer test, freeze settings before testing a held-out fraction.

Report paired excess cross-entropy, Brier score, minority recall, conditional
label variance, and teacher-aligned prediction variance across runs. Include
checkpoint and late-window comparisons with uncertainty across independent
trajectories. A lower variance alone is not evidence of lower real-distribution
risk, and 200-generation improvement is not an asymptotic guarantee.

Priority: evaluate arithmetic averaging on existing saved fits, then implement
the scheduled-KL and decreasing-gradient comparisons. Age-weighted replay is a
secondary heuristic; the cited sources do not directly establish its superiority
in our hidden-origin, stationary replenishment setting.
