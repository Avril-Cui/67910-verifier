# Method 2: KL-regularized logistic regression

This experiment uses all supervised rows in the chosen training pool. There is no
batch filter, label verifier, known-origin weighting, or within-trajectory clean
validation feedback. Replenishment is the primary comparison; replacement and
accumulation are also evaluated. All earlier implementations and results remain.

## Objective and direction of KL

For augmented input $z=(x^\top,1)^\top$, let
$p_\theta(x)=\sigma(\theta^\top z)$. Fit

$$
\widehat\theta_n=\arg\min_\theta
\frac1{|D_n|}\sum_{(x,y)\in D_n}
\left[\log(1+e^{\theta^\top z})-y\theta^\top z\right]
+\lambda\frac1{|R_X|}\sum_{x\in R_X}
D_{\mathrm{KL}}\!\left(
\operatorname{Bern}(q_n(x))\,\middle\|\,
\operatorname{Bern}(p_\theta(x))\right)
+\frac\rho2\|\theta\|^2.
$$

Use forward KL, **reference to fitted model**, consistent with the earlier
predictive-KL formulation. It is not reverse KL. Unlike the Gaussian equal-
variance case, KL direction matters for Bernoulli models. No temperature is used.
Both terms are means, so $\lambda$ does not silently change units with pool size.
The small ridge $\rho=10^{-4}$ includes the intercept and remains the same across
strengths and baselines.

The reference is fixed throughout each optimization. Compare:

| Policy | Supervised data $D_n$ | Reference probabilities $q_n$ |
|---|---|---|
| `history_frozen` | Entire available pool | Initial model $p_0$ |
| `history_previous` | Entire available pool | Own previous model $p_{n-1}$ |
| `arrivals_frozen` | Current arrivals only | Initial model $p_0$ |
| `arrivals_previous` | Current arrivals only | Own previous model $p_{n-1}$ |

At generation 1, all policies fit the same 200 trusted real examples without KL.
The frozen-reference policies specialize the original Method 2 idea. The rolling
reference avoids forcing every generation toward an imperfect initial fit.
Arrival-only loss changes the data-memory protocol as well; it must be compared
with its own zero-KL arrival-only baseline, not only with full-history training.

For replacement the available pool already consists of arrivals, so the two data
scopes are identical and their curves coincide at a common strength/reference.
For accumulation and replenishment, arrival-only policies carry history forward
through the previous model (or frozen initial anchor), not by refitting all rows.

## Convex solver and numerical checks

Writing $a=\theta^\top z$, the KL term equals

$$
\log(1+e^a)-q_na+q_n\log q_n+(1-q_n)\log(1-q_n).
$$

Its gradient is $(p_\theta-q_n)z$ and Hessian is
$p_\theta(1-p_\theta)zz^\top$. The full objective is strictly convex because
$\rho>0$. Reference entropy is constant during the fit.

`model.py` expresses the objective exactly as weighted soft-label observations:
data weights sum to 1 and reference weights to $\lambda$. The shared Newton
solver normalizes by their total mass $1+\lambda$, so its internal ridge is
$\rho/(1+\lambda)$ and its tolerance is rescaled too. This preserves the stated
objective and original-gradient tolerance $10^{-8}$. At $\lambda=0$, it delegates
to the existing logistic solver exactly. There is no approximate one-step fit.

Tests verify finite-difference gradients and Hessians, original-objective
stationarity, invariance to duplicating supervised data, strong-reference and
extreme-probability behavior, lambda-zero controls, all-real/no-real endpoints,
and independence from test feedback. Small traced recursive runs reconstruct
the objective and gradients from the actual fitted sufficient statistics.

## Hidden-origin recursion and controls

The data-generating model is the existing logistic toy model: five Gaussian
features, slope norm 1.5, initial and incoming batches of 200, and intercepts
calibrated to 50% or 10% positive prevalence. Repeat fixed input locations and
fresh Gaussian arrival inputs. Fixed inputs receive newly sampled labels.

- **Replace:** only the current synthetic batch is available after initialization.
- **Accumulate:** initial data plus all synthetic arrivals are available.
- **Replenish:** initial data plus mixed arrivals are available; the simulator
  samples exactly 20% fresh real and 80% synthetic rows per incoming batch.

Only the simulator knows origins and mixture fraction. Synthetic labels are
Bernoulli samples from each learner's own previous model; real labels come from
the population logistic model. Share exogenous input, origin and sampling draws
across autonomous learners. Do not replace synthetic labels with argmax outputs.
All initial labels are used for fitting; there is no reserved trusted gate set.

Controls are unregularized full-pool and arrival-only fits, the predefined online
gradient baseline (step 0.1 and KL ceiling 0.02 from the previous study), the
frozen initial fit, and a pooled-real oracle. The oracle is evaluation-only.
Random-discard matching is unnecessary: Method 2 does not discard rows. With no
new real arrivals, the real oracle equals the frozen initial fit.

The replenishment unfiltered and online-gradient controls reproduce the preceding
gradient-selection study's trajectories under the same seeds and settings.

## Tuning, test evaluation, and reproduction

Run 50 generations, with initialization at generation 1 and 49 updates. Sweep
$\lambda\in\{0,.01,.1,1,10,100\}$ separately for every policy, regime, input
design and class balance. Select the lowest final **sampled** cross-entropy on
30 independent tuning trajectories (seed 20000), each with 1,024 independent
clean evaluation labels. These tuning labels are for global strength selection
only and never enter recursive training. Simulator population risk is saved as
a diagnostic, never used to choose $\lambda$.

Evaluate the selected strengths on 200 independent test trajectories, seed 0.
Primary excess cross-entropy integrates the true Bernoulli labels over 4,096
independent test contexts; it equals average KL from true probabilities to fitted
probabilities. Also report total CE, Brier score, predicted prevalence, recall,
entropy, parameter drift, actual penalty values, and paired final-loss differences.
Plot means with $\pm1$ SE. Logistic regression has no separately fitted Gaussian
noise-variance parameter.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m classification.method2.tests
OPENBLAS_NUM_THREADS=1 python3 -m classification.method2.run --workers 4
python3 -m classification.method2.run --plot-only
python3 -m classification.method2.audit

# Replenishment only, or resume completed tasks with identical code/settings:
python3 -m classification.method2.run --modes replenish --workers 4
python3 -m classification.method2.run --resume --workers 4

# Extend the best replenishment policy using the original chosen lambda:
python3 -m classification.method2.long_horizon --generations 200 --workers 4
python3 -m classification.method2.long_horizon --plot-only
```

See [results](RESULTS.md) for the completed study. Per-case/per-regime folders save
the full lambda sweep, selected settings, code signature, raw trajectories,
empirical objectives and stationarity, curves, means/SEs and paired comparisons.
Figures distinguish selected test curves from tuning-only lambda sensitivity.

The [longer-horizon experiment](LONG_HORIZON.md) separately extends the most useful
arrival/previous-reference policy to 200 generations with the same 200 test
trajectories and the original 50-generation lambda choice. It does not retune on
the longer horizon or overwrite the original results. Its runner verifies that
the first 50 generations reproduce the saved trajectories. Checkpoint tables
include generations 50, 100, 150, and 200; late-window comparisons average within
each trajectory before computing paired SEs across independent trajectories.

## Interpretation and literature

The [fixed-fresh growing-arrival study](growing/README.md) transfers the best
scheduled KL without averaging to 40 real arrivals per round and an increasing
synthetic count. It plots test risk, prediction variance, and conditional label
variance, with the earlier fixed-ratio environment shown separately.

The separate [scheduled-update and averaging study](annealing/README.md)
implements the [literature-grounded follow-up plan](LITERATURE_PLAN.md):
constant/scheduled previous-model KL and plain-gradient updates, each with an
evaluation-only parameter average. It preserves this original study and uses
separate results, independent schedule validation, and hidden-mixture transfer tests.

This is supervised KL regularization, not reinforcement learning: no reward or
policy-gradient estimator is introduced. The rolling penalty is analogous to a
proximal/trust-region update. [TRPO (Schulman et al., 2015)](https://proceedings.mlr.press/v37/schulman15.html)
is a relevant KL trust-region reference, but its policy-improvement guarantees do
not apply to this mixed-data logistic objective. A frozen predictive reference
also relates to soft-target [knowledge distillation (Hinton et al., 2015)](https://arxiv.org/abs/1503.02531),
without assuming that our initial teacher is more accurate than later learners.

Large frozen-reference penalties preserve initial errors. Large previous-model
penalties can make learning too slow over a finite horizon. A previous-model KL
penalty controls individual updates, not total displacement from the initial
model. No universal or asymptotic collapse-prevention guarantee is claimed.
