# Exact training budget: fresh-data replenishment

This is the new requested setting. Previous week2 experiments are preserved.
[Results and figures](results/RESULTS.md).

## Protocol

Write $N=x$ for the training budget, $s=y_0$ for synthetic count and $r=z$ for
fresh real count. Default $N=200$, $s=160$, $r=40$, with $s+r=N$ at every update.

1. Fit generation 0 on $N$ trusted real observations.
2. After fitting generation $n$, draw $s$ synthetic samples from that learner's
   model $P_n$, and receive $r$ new real samples from $P_\star$.
3. Fit generation $n+1$ on their union, of size exactly $N$.

$$D_{n+1}=S_n\cup R_n,\qquad |S_n|=160,\quad |R_n|=40,\quad |D_{n+1}|=200.$$

There is no larger candidate pool, row selection, or training archive. Later
source identities and the mixture fraction are not passed to the fitting rules.
Each learner generates from its own previous parameters. Shared exogenous draws
support paired comparisons. Initial data and parameters are shared across learners.

Plot exactly three methods:

- **Fresh-only:** fit $N$ new real observations each round, without pooling old
  observations or adding a KL penalty.
- **Mixed unregularized:** ordinary likelihood fit on all $s+r=N$ mixed rows.
- **Mixed Method 2:** likelihood fit on all $N$ rows plus constant forward KL to
  the previous model. Validate $\lambda\in\{1,10,30\}$ independently per setting.

Fresh-only receives five times as many new real observations as the mixed
learners, but does not retain past information through a KL penalty. It is not
an accumulated-real oracle or a universal lower bound: a method retaining past
information can beat a fresh-only finite-batch MLE. Its expected error is
stationary, rather than automatically decreasing with generation number.

Use 100 recursive updates, 30 independent validation trajectories per setting
(seed 102025), and 200 independent test trajectories (seed 112025). Choose the
constant KL strength by final sampled loss on clean held-out validation data.
No test tuning. All three methods train on exactly 200 rows at every generation.

## Gaussian distribution fitting

Fit $P_n=\mathcal N(\mu_n,\Sigma_n)$ directly to 5D vector samples. True mean is
$\mu_\star=(-1,-0.5,0,0.5,1)$; covariance is a fixed rotated SPD matrix with
eigenvalues $(0.5,0.875,1.25,1.625,2)$ (saved and reconstructible from code).
Synthetic **vectors**, not only labels, are generated in this setting.

Method 2 minimizes

$$-\frac1N\sum_{v\in D_{n+1}}\log p_{\mu,\Sigma}(v)
+\lambda D_{\rm KL}\!\left(
\mathcal N(\mu_n,\Sigma_n)\,\middle\|\,\mathcal N(\mu,\Sigma)\right).$$

Let $\bar v$ and $C=N^{-1}\sum_i(v_i-\bar v)(v_i-\bar v)^\top$ be empirical
mean and **MLE** covariance. For $a=\lambda/(1+\lambda)$, $b=1/(1+\lambda)$,
the exact update is

$$\mu_{n+1}=b\bar v+a\mu_n,$$

$$\Sigma_{n+1}=bC+a\Sigma_n
+ab(\bar v-\mu_n)(\bar v-\mu_n)^\top.$$

The between-means term is required by the KL objective; simply averaging the
two covariances would optimize a different objective. No intrinsic-noise residual
estimator, source-specific weight or true covariance enters the learner.

Report exact population excess NLL ($D_{\rm KL}(P_\star\|P_n)$), reverse KL,
Wasserstein-2 distance, mean error, covariance trace ratio, whitened covariance
error and relative eigenvalue extrema. Covariance here is the modeled data
spread, distinct from uncertainty in estimated parameters across trajectories.
Do not call raw Gaussian Wasserstein distance image FID.

## Logistic comparison under the same exact N

Reuse $X\sim\mathcal N(0,I_5)$ and $Y\mid X\sim\operatorname{Bern}(\sigma(1.5X_1+b))$,
with 50%/10% positive prevalence. Only labels are synthetic; input law is fixed.
All 200 observations enter the fit, replacing the old 400-arrival/subsample step.
Use the existing fixed ridge $10^{-4}$ for all methods and 256 fixed independent
unlabeled reference inputs for Method 2. Synthetic labels are Bernoulli draws,
never argmax labels. Evaluation uses 2,048 held-out Gaussian inputs.

Logistic predictive variance and implied conditional label variance remain
separate diagnostics. In contrast, Gaussian fitting estimates a full data
covariance directly. KDE is not included in this first extension; Gaussian
fitting supplies the requested distribution-estimation alternative with exact
updates and exact distribution distances.

## Reproduction

```bash
python3 -m unittest week2.method2.fixed_budget.tests -v
python3 -m week2.method2.fixed_budget.run --resume
python3 -m week2.method2.fixed_budget.run --plot-only
python3 -m week2.method2.fixed_budget.audit
```

Raw parameters, covariance matrices, scalar trajectories, selected settings and
configuration hashes are saved under `results/{gaussian,logistic_balanced,logistic_minority}`.
The independent audit reconstructs every own-generator batch and verifies
Gaussian raw-moment equations and logistic gradients without rerunning the
fitting routines. Use another `--out` directory for a changed budget or fresh count.
