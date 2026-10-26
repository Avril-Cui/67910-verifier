# Theory notes: what the logistic experiment can establish

Write the augmented input as $z=(x^\top,1)^\top$ and parameters as
$\beta=(w^\top,b)^\top$, with $p_\beta(x)=\sigma(z^\top\beta)$.
The data-generating model is logistic; these calculations do not assume that
linear-regression recursion formulas transfer to logistic fits.

## Population recursion

For replacement with teacher parameter $\beta_{n-1}$, the population student solves

$$
\mathbb E_x\!\left[(p_{\beta_n}(x)-p_{\beta_{n-1}}(x))z\right]
+\lambda\beta_n=0.
$$

With $\lambda=0$, identical model families, identifiability, and exact population
optimization, the teacher is a fixed point. Thus recursive deterioration is not
inevitable in this idealization. Finite samples, selection, and approximation
change the update. With $\lambda>0$, even population fitting introduces bias toward
zero; our common numerical ridge is therefore an explicit modeling choice, not a
claim that all observed drift comes from sampling alone.

For accumulation/replenishment, replace the teacher probability in this equation
by the conditional mean of labels in the available pool. Its distribution depends
on retained historical batches and the data-generation policy. Finite-sample
conditional expectations of fitted parameters need not satisfy this population
equation exactly. Fresh arrival inputs also invalidate a fixed-design
sufficient-statistic recursion across unrelated input rows.

## Local fit noise and deletion influence

The common fitting objective on $N$ rows is

$$
F(\beta)=\frac1N\sum_i\left[\log(1+e^{z_i^\top\beta})-y_i z_i^\top\beta\right]
+\frac\lambda2\|\beta\|^2.
$$

At its minimizer, write $g_i=(p_\beta(x_i)-y_i)z_i$ and

$$
H=\frac1N\sum_i p_\beta(x_i)(1-p_\beta(x_i))z_i z_i^\top+\lambda I.
$$

Under a local Taylor approximation, score fluctuations produce parameter errors
approximately transformed by $H^{-1}$. This is a mechanism for amplification in
weak-curvature directions, not an exact multi-generation error theorem.

If row $i$'s weight is reduced from one to $1-t$, with the mean loss renormalized
by $N-t$, implicit differentiation at $t=0$ gives

$$
\left.\frac{d\hat\beta}{dt}\right|_{t=0}
=\frac1N H^{-1}(g_i+\lambda\hat\beta).
$$

For the empirical predictive KL $D(\beta)$ used by Method 1,

$$
\nabla D(\beta)=\frac1{|\mathcal R|}\sum_{x\in\mathcal R}
(p_\beta(x)-p_0(x))z.
$$

We rank deletions by the resulting first-order change
$\nabla D^\top H^{-1}g_i$; the other terms are common to all rows.
Deleting an entire row or a block is not infinitesimal, so the ranking is only an
approximation. Every visited subset is fully refitted and its actual KL checked.
The test suite checks the derivative by a fractional-weight perturbation and
compares rankings to exhaustive single-deletion refits on a small example.

## A conditional bound for accepted selections

Let $C_{\mathcal R}=|\mathcal R|^{-1}\sum_{\mathcal R}zz^\top$ have minimum eigenvalue
$\kappa>0$. Suppose reference and selected logits on these inputs have magnitude
at most $B$, and set $m_B=\sigma(B)(1-\sigma(B))$. Logistic log-partition curvature
then gives

$$
D(\beta)\ge\frac{m_B\kappa}{2}\|\beta-\beta_0\|^2.
$$

Consequently an accepted subset with $D(\beta)\le\delta_{\rm used}$ satisfies

$$
\|\beta-\beta_0\|\le
\sqrt{\frac{2\delta_{\rm used}}{m_B\kappa}}.
$$

For our Gaussian input population, $\mathbb E[zz^\top]=I$, and logistic curvature
is at most $1/4$. Therefore the population excess cross-entropy satisfies

$$
\mathbb E_x D_{\rm KL}(p^\star(x)\|p_\beta(x))
\le\frac18\|\beta-\beta^\star\|^2
\le\frac18\left(
\|\beta_0-\beta^\star\|+
\sqrt{\frac{2\delta_{\rm used}}{m_B\kappa}}
\right)^2.
$$

Here KL is between Bernoulli distributions. This is a conservative drift bound,
conditional on curvature and reference-design assumptions. It does not guarantee
learning beyond the initial fit, identify data origins, or establish convergence
to the pooled-real oracle. Near-extreme logits make $m_B$ small and the bound weak.
For a sequence including skips, a uniform statement needs uniform constants and
uses the preset bound $C\delta_{\rm base}$ for the capped policy.

Also, positive ridge itself bounds every fitted parameter:

$$
\frac\lambda2\|\hat\beta\|^2\le F(\hat\beta)\le F(0)=\log 2.
$$

Thus mere finite boundedness is not a discriminating success criterion in this
regularized experiment. The empirical questions are comparative risk, minority
probability preservation, useful learning, and how restrictive the KL cap must be.
These notes provide a local mechanism and conditional bound, not a complete
finite-sample recursive logistic-regression theorem or a language-model theorem.
