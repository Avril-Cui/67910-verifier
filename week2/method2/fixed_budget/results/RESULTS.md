# Exact-budget fresh-data replenishment

Each model trains on exactly N=200 observations per generation. Mixed batches contain 160 samples from that learner’s previous model plus 40 newly arriving real samples. There is no 400-row candidate pool, selection, subsampling, or historical training archive. Generation 0 fits 200 shared real observations. Round 1 uses synthetic samples produced by generation 0 plus the real arrivals after that fit.

The three curves are: (1) fit 200 new real observations each round; (2) unregularized fit of 160 synthetic + 40 real; (3) Method 2 on the same-size mixed batch, with constant forward KL to its own previous distribution. Each mixed learner generates its own recursive samples. Exogenous random draws are shared for paired comparisons.

200 independent test trajectories, 100 updates after initialization; means ±1 SE.

## Final population distribution mismatch

| Setting | Fresh-only | Mixed unregularized | Method 2 | Selected λ |
|---|---:|---:|---:|---:|
| gaussian | 0.052672 ± 0.001267 | 0.145348 ± 0.003402 | 0.012164 ± 0.000287 | 10 |
| logistic_balanced | 0.016466 ± 0.000763 | 0.050734 ± 0.002207 | 0.003792 ± 0.000154 | 10 |
| logistic_minority | 0.018986 ± 0.001087 | 0.053499 ± 0.002935 | 0.003827 ± 0.000164 | 10 |

Gaussian excess NLL and logistic excess CE both equal D_KL(P* || Pn), but measure different distributions. Gaussian values are exact analytic population quantities; logistic values use 2,048 independent held-out input vectors.

## Gaussian distribution fitting

Fit an unconstrained full-covariance Gaussian to entire vector observations. This models the data distribution itself, not a regression conditional. True mean is `[-1.0, -0.5, 0.0, 0.5, 1.0]`; true covariance is a fixed rotated SPD matrix with eigenvalues `[0.5, 0.875, 1.25, 1.625, 2.0]`. Neither is passed to the learner.

![Gaussian results](gaussian.png)

Variance ratio is tr(Σn)/tr(Σ*); the gold reference is 1. Mean error measures ||μn−μ*||², not the variance of estimates across trials. Wasserstein is exact W2 between the fitted and true Gaussians; it includes mean and covariance mismatch. Trace alone can conceal directional distortion, so also report whitened covariance error and minimum/maximum relative eigenvalues.

![Covariance fidelity](gaussian_covariance.png)

## Logistic regression under the same exact row budget

Inputs remain N(0,I5), with stochastic true logistic labels at 50% or 10% prevalence. Only labels are synthetic in this setting. All 200 rows are used: no selection or discard step remains. Mean CE plus fixed ridge 0.0001 is fitted in every learner; Method 2 adds previous-model predictive KL on 256 fixed unlabeled reference inputs.

![Classification](classification.png)

![Conditional distribution diagnostics](classification_distribution.png)

Prediction variance uses 1,024 common independent inputs and jackknife SE; conditional label variance E[p(1−p)] is a different diagnostic and is not an independent learned noise parameter.

## Interpretation of the fresh-only reference

Fresh-only uses 200 new real observations each round, compared with 40 for the mixed learners. It does not pool past real data or use KL. Its expected fitting error is approximately stationary because every fit uses the same finite amount of fresh data. It is not a mathematical lower bound or an accumulated-real oracle. Method 2 retains past information through its parameters; it can outperform this per-round MLE without creating new information from synthetic samples. A fresh-only learner with memory would be an additional, different comparison.

## Validation and verification

Constant λ ∈ {1,10,30} is selected separately per setting on 30 independent validation trajectories (seed 102025), using final loss on fresh held-out validation observations. Test trajectories use seed 112025. No test tuning. All candidates and raw metrics are retained in JSON/NPZ. These remain finite-horizon development experiments.

Gaussian updates have an exact moment solution to mean NLL + λ KL(previous || next). Covariance uses the Gaussian MLE divisor N, and includes the required between-means outer product. Independent saved-data audits check these moment equations and logistic objective gradients on reconstructed, own-generator training batches. See audit.json.

```bash
python3 -m week2.method2.fixed_budget.run --resume
python3 -m week2.method2.fixed_budget.run --plot-only
python3 -m week2.method2.fixed_budget.audit
python3 -m unittest week2.method2.fixed_budget.tests -v
```

[Protocol and Gaussian update formulas](../README.md)
