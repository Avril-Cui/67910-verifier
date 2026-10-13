# Linear-Regression Recursion: Replacement vs. Accumulation (Gerstgrasser et al. 2024, with a Shumailov-style variant)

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

**Synthetic labels (generation $n \ge 2$)** Sections 2 and 3 label the **same inputs** $X$, plus fresh noise at the true level. Section 4 re-estimates the noise.
$$
\widehat Y_n = X \hat w_{n-1} + E_n, \qquad E_n \sim \mathcal N(0, \sigma^2 I_T)\ \text{independent of everything before.}
$$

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

## 4. Re-estimated Noise (Shumailov's Mechanism)

**Why add a second variant.** In Sections 2–3 the synthetic noise is re-added at the **true** $\sigma$, so the only possible failure is **drift** in $\hat w_n$. Shumailov et al. re-estimate the spread as well as the centre, which adds a second failure, **variance collapse** (loss of tails and diversity). We get the same mechanism by re-estimating $\sigma$ from residuals and using that estimate to generate the next labels.

**Generation step.** After fitting $\hat w_n$, set
$$
\hat\sigma_n^2 = \frac{\text{RSS}_n}{\#\text{labels} - d}, \qquad
\widehat Y_{n+1} = X\hat w_n + \hat\sigma_n E_{n+1}, \quad E_{n+1}\sim\mathcal N(0, I_T),
$$
where $\text{RSS}_n$ is the residual sum of squares of the generation-$n$ fit on its own training set. That set is $T$ labels under replacement and $nT$ under accumulation.

### 4.1 Replacement: derivation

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

## 5. Summary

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

## 6. Simulation Protocol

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
