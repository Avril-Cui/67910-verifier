# Population interpretation of rolling-reference Method 2

These calculations explain the arrivals-only variant. They do not provide a
finite-sample recursive theorem, a convergence proof, or an RL guarantee.

Let real arrivals have probability $p_\star(x)$, synthetic arrivals be sampled
from the previous model $p_{n-1}(x)$, and origins be independent of inputs. Write
the real fraction as $\alpha$ for analysis only; the algorithm does not know it.
With a common input distribution, the observed arrival probability is

$$
m_n(x)=\alpha p_\star(x)+(1-\alpha)p_{n-1}(x).
$$

Replacing finite data/reference means by population expectations, the rolling
reference first-order condition is

$$
\mathbb E_x\left[
\left((1+\lambda)p_{\theta_n}(x)
-\alpha p_\star(x)-(1-\alpha+\lambda)p_{n-1}(x)\right)z
\right]+\rho\theta_n=0.
$$

In an unrestricted probability model with no ridge, pointwise minimization would
give

$$
p_n(x)=\frac{\alpha}{1+\lambda}p_\star(x)
+\left(1-\frac{\alpha}{1+\lambda}\right)p_{n-1}(x).
$$

This pointwise equality is **not** generally exact for logistic regression:
mixtures of logistic probabilities need not be logistic. Logistic fitting instead
satisfies the displayed moment condition, which is its convex soft-target
projection. The equation nevertheless illustrates why increasing $\lambda$
reduces update size and slows correction of the initial error.

At a population parameter fixed point, $\theta_n=\theta_{n-1}=\theta$, the rolling
KL gradient vanishes and the condition becomes

$$
\alpha\,\mathbb E_x[(p_\theta(x)-p_\star(x))z]+\rho\theta=0.
$$

If $\alpha>0$, $\rho=0$, the real model is logistic and identifiable, and the
relevant moments are finite, the true parameter satisfies this condition and is
the unique finite minimizer of the real population logistic risk. This identifies
a fixed point, **not** convergence to it. With the actual positive ridge, the
condition is equivalent to real-risk ridge $\rho/\alpha$; even rolling KL does not
eliminate regularization bias. Finite-sample constant-memory recursion can also
have a variance floor.

For comparison, a frozen reference $p_0$ has fixed-point condition

$$
\mathbb E_x\left[
\left((\alpha+\lambda)p_\theta(x)-\alpha p_\star(x)-\lambda p_0(x)\right)z
\right]+\rho\theta=0.
$$

The initial-model term persists, explaining why large frozen-reference strengths
can block learning from fresh real data. With no fresh real arrivals, the rolling
penalty supplies no new population information about the real distribution.
Small one-step KL changes can accumulate into substantial drift.

These arguments assume the current synthetic generator, independent origin
assignment, and a common input distribution. They need not apply to unknown
external generators, argmax/temperature-modified labels, origin-dependent input
shift, or arbitrary mixtures. The empirical experiment currently tests only the
20% real replenishment fraction, with the fraction hidden from the learner.
