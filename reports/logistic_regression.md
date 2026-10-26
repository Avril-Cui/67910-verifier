# Logistic regression

Generation 0 uses 200 trusted real observations. Each later mixed batch contains 160 samples from that learner’s previous model and 40 fresh real observations: exactly 200 training rows. There is no historical row archive or selection. Learners do not receive later provenance or the mixture ratio.

Compare a fresh-only fit on 200 new real observations each round, unregularized mixed fitting, and constant forward-KL Method 2. Each mixed learner generates its own future samples; shared exogenous draws support paired comparisons.

200 independent test trajectories; 100 updates after initialization. Entries are mean ±1 standard error.

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| balanced | 0.016466 ± 0.000763 | 0.050734 ± 0.002207 | 0.003792 ± 0.000154 |
| minority | 0.018986 ± 0.001087 | 0.053499 ± 0.002935 | 0.003827 ± 0.000164 |

The risk is excess population cross-entropy, equal to conditional $D_{\mathrm{KL}}(P_\star\|P_n)$ estimated over 2,048 held-out inputs per trajectory.

$X\sim\mathcal N(0,I_5)$ and $Y\mid X\sim\operatorname{Bernoulli}(\sigma(1.5X_1+b_\star))$, with $b_\star$ calibrated to 50% or 10% positive prevalence. Only labels are synthesized.

Method 2 adds $\lambda\widehat D_{\mathrm{KL}}(p_{n-1}\|p_\theta)$ to mean label cross-entropy on 256 fixed independent unlabeled reference inputs. All fits use ridge 0.0001. Selected constant strengths: {'balanced': 10.0, 'minority': 10.0}.

Across-run prediction variance measures estimation uncertainty. Conditional label variance $\mathbb E[p_n(X)(1-p_n(X))]$ is a separate diagnostic.

![Classification risk and variance](../logistic_regression/results/classification.png)

![Conditional distribution diagnostics](../logistic_regression/results/classification_distribution.png)

## Interpretation and validation

Fresh-only fits a new finite batch without memory. It is not a universal lower bound: Method 2 retains historical information in its parameters. A fresh-only learner with the same regularization would be an additional fairness control.

Hyperparameters were selected on 30 separate validation trajectories (seed 102025); test seed 112025. No test tuning. Parametric studies compare constant λ in {1,10,30}; KDE first selects a shared bandwidth from fresh-only validation, then selects its KL strength.

[Experiment protocol](../logistic_regression/README.md) · [Numerical summary](../logistic_regression/results/summary.csv) · [Saved-data audit](../logistic_regression/results/audit.json)

```bash
python3 -m logistic_regression.run --plot-only
python3 -m logistic_regression.audit
python3 -m unittest logistic_regression.tests -v
```
