# Logistic regression with fixed training batches

$$X\sim\mathcal N(0,I_5),\qquad
Y\mid X\sim\operatorname{Bernoulli}(\sigma(1.5X_1+b_\star)).$$

Calibrate $b_\star$ to 50% positive prevalence (balanced) or 10% (minority).
Generation 0 fits 200 trusted real examples. Each subsequent mixed batch has
160 labels sampled from that learner's previous logistic model and 40 fresh
real labels, on newly drawn Gaussian inputs. Only labels are synthesized.
Later provenance and the 20% fraction are simulator-only, not learner inputs.

## Three learners

- **Fresh-only:** fit 200 new real examples each round, without historical memory.
- **Mixed unregularized:** fit all 200 current mixed examples without predictive KL.
- **Method 2:** fit the same-size mixed batch with constant previous-model KL.

For augmented input $z=(x^\top,1)^\top$, Method 2 minimizes

$$\frac1N\sum_i\left[\log(1+e^{\theta^\top z_i})-y_i\theta^\top z_i\right]
+\lambda\frac1{|R|}\sum_{x\in R}
D_{\mathrm{KL}}\!\left(\operatorname{Bern}(p_{n-1}(x))\|
\operatorname{Bern}(p_\theta(x))\right)
+\frac\rho2\|\theta\|^2.$$

All fits use $\rho=10^{-4}$, including the intercept. The 256 reference inputs
are independent, fixed and unlabeled. The KL reference is the learner's own
previous model; it is fixed during each optimization. `method2.py` expresses
the objective exactly using soft-target augmentation, with correctly rescaled
ridge and original-objective gradient tolerance $10^{-8}$. `model.py` supplies
the convex Newton solver; `core.py` contains only the three active learners.

There is no row archive or selection. A permutation of all 200 rows preserves
the saved study's summation order; it discards no observations. Shared exogenous
draws permit paired comparisons, while mixed learners generate their own future
labels. The fresh-only reference fits without KL or accumulated historical data.

## Evaluation and commands

Report excess CE, forward/reverse conditional KL, TV, JS, Hellinger, Brier,
precision/recall, prevalence and two distinct variance diagnostics: across-run
prediction variance and conditional label variance $\mathbb E[p(X)(1-p(X))]$.
Test CE uses 2,048 held-out Gaussian inputs; prediction variance uses 1,024
common independent probes. Truth and origins are evaluator-only.

Use 100 updates, 30 validation trajectories (seed 102025) and 200 independent
test trajectories (seed 112025). Select constant $\lambda\in\{1,10,30\}$ by
final sampled validation CE. Both saved cases select 10. No test tuning.

```bash
python3 -m logistic_regression.run --plot-only
python3 -m logistic_regression.run --resume
python3 -m logistic_regression.run --out /tmp/logistic-new
python3 -m logistic_regression.audit
python3 -m unittest logistic_regression.tests -v
```

## Growing anchor, 300 generations

`python3 -m logistic_regression.growing_simulate` re-simulates the saved test trajectories for 300
generations with a fourth learner whose anchor grows as $\lambda_n=(1+nf^2)/f-1$ (pass
`methods=METHODS + (GROWING,)` to `simulate_logistic`). It checks that the first 101 generations of the
three saved learners are reproduced and writes scalar metrics for all four to `results_growing/<case>/`.
It also writes a Monte Carlo calibration curve for the balanced case (expected excess CE of a plain fit
on $m$ real examples), which converts excess CE into effective sample size.

The growing anchor has lower excess CE than the constant anchor at every generation: $0.0030\pm0.0001$
against $0.0038$ at generation 100 and $0.0012$ against $0.0037$ at generation 300 (balanced). Its
effective sample size grows linearly to $12.7N$ at generation 300 against $13.0N$ predicted, while the
constant anchor levels off near $4.1N$ ($4.36N$ predicted).

Saved cases live in `results/balanced/` and `results/minority/`; shared figures
and CSVs live directly in `results/`. [Result report](../reports/logistic_regression.md).
