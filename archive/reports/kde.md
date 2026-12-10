# Kernel density estimation

Generation 0 uses 200 trusted real observations. Each later mixed batch contains 160 samples from that learner’s previous model and 40 fresh real observations: exactly 200 training rows. There is no historical row archive or selection. Learners do not receive later provenance or the mixture ratio.

Compare a fresh-only fit on 200 new real observations each round, unregularized mixed fitting, and constant forward-KL Method 2. Each mixed learner generates its own future samples; shared exogenous draws support paired comparisons.

200 independent test trajectories; 100 updates after initialization. Entries are mean ±1 standard error.

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| kde | 0.025716 ± 0.000753 | 0.118631 ± 0.002703 | 0.058067 ± 0.000444 |

One-dimensional grid Gaussian KDE; bandwidth 0.4, constant λ=30. The simulator is a piecewise-uniform grid approximation of a bimodal Gaussian mixture. Reported KL is a grid approximation, not an exact continuous-mixture KL.

KDE uses the explicitly kernel-smoothed loss $-\int\widehat q_{n,h}(v)\log p(v)\,dv+\lambda D_{\mathrm{KL}}(p_{n-1}\|p)$, giving $p_n=(\widehat q_{n,h}+\lambda p_{n-1})/(1+\lambda)$. This differs from the raw-observation likelihood objective in the parametric experiments.

**Result:** Method 2 has lower final KL than mixed unregularized KDE and higher final KL than fresh-only. Recursive kernel smoothing can accumulate bias; this run does not establish that KDE Method 2 prevents long-run degradation.

![KDE distribution and moment trends](../kde/results/kde.png)

## Interpretation and validation

Fresh-only fits a new finite batch without memory. It is not a universal lower bound: Method 2 retains historical information in its parameters. A fresh-only learner with the same regularization would be an additional fairness control.

Hyperparameters were selected on 30 separate validation trajectories (seed 122025); test seed 132025. No test tuning. Parametric studies compare constant λ in {1,10,30}; KDE first selects a shared bandwidth from fresh-only validation, then selects its KL strength.

[Experiment protocol](../kde/README.md) · [Numerical summary](../kde/results/summary.csv) · [Saved-data audit](../kde/results/audit.json)

```bash
python3 -m kde.run --plot-only
python3 -m kde.audit
python3 -m unittest kde.tests -v
```
