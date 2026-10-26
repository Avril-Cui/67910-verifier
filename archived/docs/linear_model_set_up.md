# Linear-Regression Recursion: Replacement vs. Accumulation (Gerstgrasser et al. 2024, with a Shumailov-style variant)

## Implemented protocol and scope of the derivations

The simulator accepts N0 initial real labels and M synthetic candidates per round
(both fall back to T), with exactly k selected labels for random/oracle.
Sections 1–4 derive the unfiltered equal-size fixed-design case; their formulas
require those assumptions unless an extension is explicitly stated.
When N0 differs from M, the synthetic design is independently drawn once and reused;
new real batches use the original inputs with fresh independent label noise. Equal-design mixture theory
below should not be applied to unequal designs without a new derivation.

Oracle eligibility is |y - x^T w*| <= tau with a fixed tolerance (default 0.1).
Choose k uniformly from eligible candidates, without replacement. Stop if fewer
than k pass. Random discard samples k from all M. A and B use this identical
sampling protocol and differ only in generation-noise scale. This is a binary
verification analogue of Yi et al.; it does not reproduce their structured
covariate design or assume that their exact theorems transfer unchanged.

Accumulation is pooled OLS with equal per-row weights, including when N0 differs
from k. Replenishment normalizes each source and applies fixed mixture masses
to the selected synthetic batch, retained distribution, and a fresh real-label batch. Historical real and synthetic labels are retained unchanged.

## 1. Setup

**Data.** Fix a design matrix $X \in \mathbb{R}^{T \times d}$ whose rows are drawn once as $x \sim \mathcal N(0, I_d)$, with $T > d + 1$ so that $X^\top X$ is invertible. The true parameter is $w^\star \in \mathbb{R}^d$ and the noise level is $\sigma^2$.

**Real labels (generation 1).**
$$
Y_1 = X w^\star + E_1, \qquad E_1 \sim \mathcal N(0, \sigma^2 I_T).
$$

**Model.** Ordinary least squares (OLS). Define the OLS map
$$
A = (X^\top X)^{-1} X^\top \in \mathbb{R}^{d \times T}.
$$
For any labels of the form $Xw + E$:
$$
A(Xw + E) = w + AE, \qquad AE \sim \mathcal N\big(0,\ \sigma^2 (X^\top X)^{-1}\big).
$$

**Training mixture.** For the equal-size complete-design case, generation $n$ trains on a weighted mixture of the newest synthetic batch, the previous training set, and a fresh real-label batch:
$$
P_n = \alpha_n\,\widehat Y_n + \beta_n\,P_{n-1} + \gamma_n\,Y^{\text{real}}_n, \qquad \alpha_n+\beta_n+\gamma_n = 1,
$$
fitted by weighted OLS. Replenishment normalizes each source to unit mass before applying its coefficient. Accumulation instead gives all stored observations equal row weights.
 
| Regime | $\alpha_n$ | $\beta_n$ | $\gamma_n$ |
|---|---|---|---|
| Replacement (Section 2) | $1$ | $0$ | $0$ |
| Accumulation (Section 3) | $\frac1n$ | $\frac{n-1}{n}$ | $0$ |
| Replenishment (Section 4) | $\alpha$ | $\beta$ | $\gamma > 0$ |
 
**Test error.** For a fresh test point $y = x^\top w^\star + \varepsilon$, with $x \sim \mathcal N(0, I_d)$:
$$
\mathcal E_{\text{test}}(\hat w) = \mathbb E\big[(x^\top \hat w - y)^2\big] - \sigma^2 = \mathbb E\,\lVert \hat w - w^\star \rVert_2^2 .
$$
 
**Key fact (inverse Wishart).** If the rows of $X$ are i.i.d. $\mathcal N(0, I_d)$, then
$$
\mathbb E\big[(X^\top X)^{-1}\big] = \frac{1}{T - d - 1}\, I_d .
$$
 

---

## 2. Replacement

Each generation trains **only** on the newest labels:
$$
\hat w_1 = A Y_1, \qquad \hat w_n = A \widehat Y_n \quad (n \ge 2).
$$

**Derivation.** Since $\widehat Y_n = X\hat w_{n-1} + E_n$,
$$
\hat w_n = \hat w_{n-1} + A E_n
\quad\Longrightarrow\quad
\hat w_n = w^\star + \sum_{i=1}^{n} A E_i .
$$
The $E_i$ are independent, so
$$
\operatorname{Cov}(\hat w_n \mid X) = n\,\sigma^2 (X^\top X)^{-1}.
$$

**Test error.**
$$
\mathcal E_{\text{test}}^{\text{Replace}}(\hat w_n)
= \sigma^2\, n\, \mathbb E \operatorname{tr}\big[(X^\top X)^{-1}\big]
= \boxed{\frac{\sigma^2 d}{T - d - 1}\, n}
$$

The noise of every generation is carried forward with full weight, so the error grows **linearly** in $n$ and diverges.

---

## 3. Accumulation

Each generation trains on **all** data so far: the inputs are stacked $n$ times and the labels are concatenated.
$$
X_n = \begin{bmatrix} X \\ \vdots \\ X \end{bmatrix},\qquad
Y_n = \begin{bmatrix} Y_1 \\ \widehat Y_2 \\ \vdots \\ \widehat Y_n \end{bmatrix},\qquad
\hat w_n = (X_n^\top X_n)^{-1} X_n^\top Y_n .
$$

**Step 1: pooled OLS is an average.** Because $X_n^\top X_n = n\,X^\top X$ and $X_n^\top Y_n = X^\top \sum_i \widehat Y_i$ (with $\widehat Y_1 := Y_1$),
$$
\hat w_n = \frac{1}{n} \sum_{i=1}^{n} A \widehat Y_i .
$$
Every batch, real or synthetic, gets weight $1/n$.

**Step 2: recursion.** Write $n \hat w_n = (n-1)\hat w_{n-1} + A\widehat Y_n$ and substitute $A\widehat Y_n = \hat w_{n-1} + A E_n$:
$$
n \hat w_n = n \hat w_{n-1} + A E_n
\quad\Longrightarrow\quad
\hat w_n = \hat w_{n-1} + \frac{1}{n} A E_n .
$$

**Step 3: closed form.** Unrolling from $\hat w_1 = w^\star + A E_1$:
$$
\hat w_n = w^\star + \sum_{i=1}^{n} \frac{1}{i}\, A E_i,
\qquad
\operatorname{Cov}(\hat w_n \mid X) = \sigma^2 (X^\top X)^{-1} \sum_{i=1}^{n} \frac{1}{i^2}.
$$

**Test error.**
$$
\mathcal E_{\text{test}}^{\text{Accum}}(\hat w_n)
= \boxed{\frac{\sigma^2 d}{T - d - 1} \sum_{i=1}^{n} \frac{1}{i^2}}
\;\le\; \frac{\pi^2}{6}\cdot \frac{\sigma^2 d}{T - d - 1}.
$$

The noise injected at generation $i$ is diluted by the $i$ batches already in the pool, so its weight is $1/i$ and its variance contribution is $1/i^2$. The series converges, so the error stays **bounded** at no more than $\pi^2/6 \approx 1.64$ times the error of the real-data-only fit.


---
## 4. Replenishment

Each new real batch uses the original inputs and newly sampled independent noise.
All historical real and synthetic labels remain unchanged. Source losses are
normalized before applying alpha, beta, gamma; the derivation below assumes
equal complete designs and no filtering.
Replenishment keeps all three weights positive and constant: $\alpha, \beta, \gamma > 0$.
 
**Key identity: the fit of a mixture is the mixture of the fits.** Every batch uses the same $X$, so weighted OLS on $P_n$ equals the same weighted average of the separate fits. The fit of $P_{n-1}$ is $\hat w_{n-1}$ by definition, so
$$
\hat w_n = \alpha_n A\widehat Y_n + \beta_n \hat w_{n-1} + \gamma_n A Y^{\text{real}}_n .
$$
 
**General recursion (any weights).** Substitute $A\widehat Y_n = \hat w_{n-1} + AE_n$ and $AY^{\text{real}}_n = w^\star + AE'_n$, and write $e_n = \hat w_n - w^\star$:
$$
e_n = (1-\gamma_n)\,e_{n-1} + \alpha_n AE_n + \gamma_n AE'_n .
$$
The new noise is independent of $e_{n-1}$. Write $v_n = \mathbb E\lVert e_n\rVert^2 / c$, where $c = \frac{\sigma^2 d}{T-d-1}$ is the error of the real-data fit. Then
$$
\boxed{v_n = (1-\gamma_n)^2\, v_{n-1} + \alpha_n^2 + \gamma_n^2}, \qquad v_1 = 1 .
$$
This single recursion covers all three regimes, since
- **Replacement** $(1,0,0)$: $v_n = v_{n-1} + 1 = n$, matching Section 2.
- **Accumulation** $(\tfrac1n, \tfrac{n-1}{n}, 0)$: $v_n = v_{n-1} + \tfrac{1}{n^2}$, matching Section 3.

**Constant weights.** With $q = (1-\gamma)^2$,
$$
v_n = q^{\,n-1} + (\alpha^2+\gamma^2)\,\frac{1-q^{\,n-1}}{1-q}
\;\longrightarrow\;
v_\infty = \frac{\alpha^2+\gamma^2}{\gamma(2-\gamma)} .
$$
 
**What this shows.**
- **Any $\gamma > 0$ bounds the error.** Old errors shrink by $(1-\gamma)$ each generation.
- **Retention helps.** For fixed $\gamma$, moving weight from $\alpha$ to $\beta$ lowers $v_\infty$, because retained data average away synthetic noise.
- **Beating the real-data fit.** $v_\infty < 1$ exactly when $\alpha^2 < 2\gamma(1-\gamma)$. For example, $(\alpha,\beta,\gamma) = (0.4, 0.4, 0.2)$ gives $v_\infty = 0.56$, while $(0.5, 0.4, 0.1)$ gives $1.37$.
- **The gain comes from real data, not synthetic data.** After $n$ generations, the run has used $n$ real batches. **Real-only pooling** (OLS on all real batches, ignoring synthetic data) gets $v_n = 1/n$, which beats every replenishment setting. This is the fair baseline for any claimed improvement.
- **If $P_0$ is reused instead of fresh.** If the $\gamma$ term re-adds the original $Y_1$, the recursion becomes $e_n = (1-\gamma)e_{n-1} + \alpha AE_n + \gamma e_1$. The coefficient on $e_1$ stays $1$, so $v_\infty = 1 + \frac{\alpha^2}{\gamma(2-\gamma)} \ge 1$: the model can never beat the real-data fit. We use fresh real data, which is what "replenishment" means.
---
 

## 5. Re-estimated Noise (Shumailov's Mechanism)

**Why add a second variant.** In Sections 2–3 the synthetic noise is re-added at the **true** $\sigma$, so the only possible failure is **drift** in $\hat w_n$. Shumailov et al. re-estimate the spread as well as the centre, which adds a second failure, **variance collapse** (loss of tails and diversity). We get the same mechanism by re-estimating $\sigma$ from residuals and using that estimate to generate the next labels.

**Generation step.** After fitting $\hat w_n$, set
$$
\hat\sigma_n^2 = \frac{\text{RSS}_n}{\#\text{labels} - d}, \qquad
\widehat Y_{n+1} = X\hat w_n + \hat\sigma_n E_{n+1}, \quad E_{n+1}\sim\mathcal N(0, I_T),
$$
where $\text{RSS}_n$ is the residual sum of squares of the generation-$n$ fit on its own training set. That set is $T$ labels under replacement and $nT$ under accumulation.

**Under replenishment with equal complete designs.** We use
$$
\hat\sigma_n^2 = \frac{\sum_b \omega_b\,\lVert Y_b - X\hat w_n\rVert^2}{T - d\sum_b\omega_b^2},
$$
where $\omega_b$ is the weight of independently generated batch $b$ (the weights sum to 1). This reduces to the replacement and accumulation estimates and has an unbiased interpretation for independent homoskedastic errors sharing a common mean. Recursive dependence, selection, and differing batch means prevent a general unbiasedness claim for this estimator.

### 5.1 Replacement: derivation

Let $H = XA$ be the hat matrix. Since $(I-H)X = 0$, the residual of the generation-$n$ fit is pure noise:
$$
\widehat Y_n - X\hat w_n = (I-H)\,\hat\sigma_{n-1}E_n
\quad\Longrightarrow\quad
\hat\sigma_n^2 = \hat\sigma_{n-1}^2 \cdot \frac{\chi^2_{T-d}}{T-d}.
$$
So $\hat\sigma_n^2 = \hat\sigma_0^2 \prod_{i=1}^{n} \xi_i$, where the $\xi_i \sim \chi^2_{T-d}/(T-d)$ are i.i.d., with $\hat\sigma_0^2$ the estimate from the real fit.

- **In expectation, nothing changes.** $\mathbb E[\xi_i] = 1$, so $\mathbb E[\hat\sigma_n^2] = \sigma^2$ for all $n$. The parameter error is the same random walk as in Section 2, with step variance $\hat\sigma_{i-1}^2$, so
$$
\mathbb E\,\lVert \hat w_n - w^\star\rVert^2 = \frac{\sigma^2 d}{T-d-1}\, n,
$$
identical to fixed-$\sigma$ replacement.
- **Almost surely, the noise collapses.** By Jensen, $\mathbb E[\log \xi_i] < 0$, so $\log \hat\sigma_n^2$ is a random walk with negative drift and $\hat\sigma_n^2 \to 0$ almost surely. The collapse is faster when $T - d$ is small.
- **Typical error plateaus.** Once $\hat\sigma_n$ is near 0, new steps barely move $\hat w_n$. A typical run therefore freezes at a finite but wrong $\hat w_\infty$, while rare runs with large errors keep the *mean* growing.

This matches Shumailov's Gaussian result: the expected distance from the truth diverges while the fitted variance collapses to 0 almost surely.

---

## 6. Baselines

Two kinds of baseline answer different questions. **Recursion baselines** say which method is best *inside* the loop. **Reference levels** say whether running the loop helps *at all*. Claiming that a method *improves* the learner, rather than merely slowing its degradation, needs both.

Errors are shown divided by $c = \frac{\sigma^2 d}{T-d-1}$.

### 6.1 Reference levels (no recursion)

| Baseline | Error $/c$ | Purpose |
|---|---|---|
| **Real-only fit** ($\hat w_1$, never retrain) | $1$ | Separates *stabilizing* from *improving*: a method must beat this to claim improvement |
| **Real-only pooling** | $1/n$ | Fits the same fresh real observations supplied to replenishment |
| **Real + reference set** (OLS on real data plus the reference set $R$) | $\frac{T-d-1}{T+\lvert R\rvert-d-1}$ | For methods that use $R$ (KL selection, KL regularization): separates the method's gain from simply having more real data |

### 6.2 Recursion baselines (same regime and weights as the method)

`run_baselines.py` compares only random discard and oracle at matched M and k.
The unfiltered baseline below remains in the separate `run_experiments.py` reproduction.

| Baseline | Definition | Purpose |
|---|---|---|
| **No verification** | Unfiltered recursion (Sections 2–4), run separately with `run_experiments.py` | Theory reproduction |
| **Random discard** | Uniformly sample k of M candidates, matching the oracle's candidate and training counts | Control for the effect of selection at a fixed training count |
| **Oracle verifier** | Accept iff $\lvert \tilde y - x^\top w^\star\rvert \le \tau$, using the true $w^\star$ and fixed $\tau$; uniformly sample k passing candidates (no error ranking) | Privileged-information benchmark; not a universal optimum |
| **Single imperfect verifier** | Yi et al.: accept iff $\lvert \tilde y - x^\top\theta_c\rvert \le r\lVert x\rVert + \sigma_c$, with bias $\Delta = \lVert\theta_c - w^\star\rVert$ and selectivity $r$ | What complementary verifiers must beat (the best single verifier among those voting) |

**Built-in checks for KL-regularized training.**
- $\lambda = 0$ should reproduce the no-verification baseline.
- $\lambda \to \infty$ should reproduce the real-only fit.

### 6.3 Implementation scope

Implemented: unfiltered theory experiments, random/oracle comparisons, and frozen real-only fits. Real-only pooling is the matched reference for replenishment. Planned methods will additionally require real-plus-reference-set and single-imperfect-verifier baselines.

---

## 7. Summary

Test error is shown divided by $c = \frac{\sigma^2 d}{T-d-1}$.

| | Replacement | Accumulation |
|---|---|---|
| **A. Fixed $\sigma$ (Gerstgrasser)** | Error $= n$ (linear growth) | Error $= \sum_{i\le n} 1/i^2 \to \pi^2/6$ |
| **B. Re-estimated $\sigma$ (Shumailov mechanism)** | Mean error $= n$, but $\hat\sigma_n \to 0$ a.s. and typical error plateaus | $\hat\sigma_n$ plateaus below $\sigma$; error bounded (empirical) |

**What each variant tests.**
- Variant A has one failure mode, **drift**. It asks whether a method reduces error accumulation.
- Variant B adds **collapse**. It asks whether a method trades accuracy for diversity. For example, a verifier that rejects large residuals cuts off the tails and may speed up the shrinkage of $\hat\sigma_n$.

**Link to our mixture (Eq. 1 of the plan).** Replacement is $\alpha_i = 1$. Accumulation is $\gamma_i = 0$ with $N_i = iT$ stored and $m_i = T$ added, so $\alpha_i = \frac{1}{i+1}$ and $\beta_i = \frac{i}{i+1}$; every batch ends up with equal weight.

---

## 8. Simulation Protocol

1. **Parameters.**
   - **Variant A:** for example $d = 10$, $T = 50$, $\sigma = 1$, $N = 10$.
   - **Variant B:** use small $T - d$ and long horizons so collapse is visible, for example $d = 10$, $T = 20$, $N = 300$.
2. **For each seed:**
   - draw $X$ and $w^\star \sim \mathcal N(0, I_d)$;
   - run all four cases (A/B × replacement/accumulation);
   - at each $n$, record $\lVert \hat w_n - w^\star\rVert_2^2$ and, for Variant B, $\hat\sigma_n^2$.
3. **Plot.**
   - **Variant A:** mean $\pm$ standard error, overlaid with the formulas in Sections 2–3.
   - **Variant B:** **mean and median**. The distributions are heavy-tailed, so the mean alone is misleading.
4. **Pass criterion.**
   - **Variant A:** matches theory within sampling error.
   - **Variant B (replacement):** median $\hat\sigma_n^2 \to 0$ while mean $\hat\sigma_n^2$ stays near $\sigma^2$ until rare runs are no longer sampled.
