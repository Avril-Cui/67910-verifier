# Multivariate Gaussian density fitting

Generation 0 uses 200 trusted real observations. Each later mixed batch contains 160 samples from that learner’s previous model and 40 fresh real observations: exactly 200 training rows. There is no historical row archive or selection. Learners do not receive later provenance or the mixture ratio.

Compare a fresh-only fit on 200 new real observations each round, unregularized mixed fitting, and constant forward-KL Method 2. Each mixed learner generates its own future samples; shared exogenous draws support paired comparisons.

200 independent test trajectories; 100 updates after initialization. Entries are mean ±1 standard error.

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| gaussian | 0.052672 ± 0.001267 | 0.145348 ± 0.003402 | 0.012164 ± 0.000287 |

The reported risk is exact population excess NLL: $D_{\mathrm{KL}}(P_\star\|P_n)$.

Fit $P_n=\mathcal N(\mu_n,\Sigma_n)$ in five dimensions with full covariance. The true mean is $(-1,-0.5,0,0.5,1)$; covariance is a fixed rotation of eigenvalues $(0.5,0.875,1.25,1.625,2)$. Synthetic observations are complete vectors.

Method 2 minimizes $-N^{-1}\sum_i\log p(v_i)+\lambda D_{\mathrm{KL}}(P_{n-1}\|p)$. Its exact update preserves the between-means covariance term.

Variance ratio is $\operatorname{tr}(\Sigma_n)/\operatorname{tr}(\Sigma_\star)$. Also inspect whitened covariance error and directional eigenvalues; trace alone is insufficient. Wasserstein-2 is the exact Gaussian distance, not image FID.

![Gaussian results](../gaussian/results/gaussian.png)

![Covariance fidelity](../gaussian/results/gaussian_covariance.png)

## Interpretation and validation

Fresh-only fits a new finite batch without memory. It is not a universal lower bound: Method 2 retains historical information in its parameters. A fresh-only learner with the same regularization would be an additional fairness control.

Hyperparameters were selected on 30 separate validation trajectories (seed 102025); test seed 112025. No test tuning. Parametric studies compare constant λ in {1,10,30}; KDE first selects a shared bandwidth from fresh-only validation, then selects its KL strength.

[Experiment protocol](../gaussian/README.md) · [Numerical summary](../gaussian/results/summary.csv) · [Saved-data audit](../gaussian/results/audit.json)

```bash
python3 -m gaussian.run --plot-only
python3 -m gaussian.audit
python3 -m unittest gaussian.tests -v
```
