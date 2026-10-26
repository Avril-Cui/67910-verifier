# Replenishment: scheduled updates and averaging

Implements the experiments in [the literature plan](../LITERATURE_PLAN.md).
Original Method 2 code and results remain separate. The main comparison uses
200 generations and 200 test trajectories for each of four conditions:
fixed/fresh Gaussian inputs and 50%/10% positive prevalence. Arrivals contain
20% real labels, with all later origins and the mixture ratio hidden from learners.

## Update rules

The first generation fits the initial 200 real examples. Subsequent generations
use all 200 current arrivals. Each learner generates its own synthetic labels.

- **Constant KL:** mean arrival cross-entropy plus a constant predictive KL
  penalty to the previous model and the existing ridge penalty.
- **Scheduled KL:** the same objective, using

  $$\lambda_n=(1+\lambda_2)\left(1+\frac{n-2}{20}\right)^\nu-1.$$

- **Constant gradient:** one unpreconditioned mean arrival-gradient step with
  ridge included, at constant learning rate.
- **Decreasing gradient:** the same step, using

  $$\eta_n=\eta_2\left(1+\frac{n-2}{20}\right)^{-\nu}.$$

Schedule exponents are $\nu\in\{0.6,0.8\}$. No projection, origin detector,
adaptive mixture estimate, or within-trajectory clean validation is introduced.
The existing Fisher-preconditioned online-gradient baseline remains a distinct
comparison. Its update is not the plain gradient above.

Each rule also has an evaluation-only arithmetic parameter average:

$$\bar\theta_n=\frac1{n-19}\sum_{t=20}^n\theta_t,\qquad n\ge20.$$

Before generation 20, display the current model instead. Averages never enter
future generation or update references. They share the chosen underlying rule.

## Validation and controls

Each of the four families receives six candidates, with the same 30 independent
validation trajectories (seed 30000) and 1,024 independent labeled evaluation
examples per trajectory. Select by final **sampled** cross-entropy, never the
population test risk. Average-specific validation scores are recorded but are
not used to retune the underlying rule or burn-in. Constant-KL strengths are
$\{0.1,1,3,10,30,100\}$; scheduled-KL initial strengths are $\{1,10,100\}$
crossed with the two exponents. Constant-gradient rates are
$\{0.01,0.03,0.1,0.3,0.6,1\}$; scheduled-gradient initial rates are
$\{0.1,0.3,1\}$ crossed with the exponents. Different grids can affect selection
despite equal candidate counts.

Primary tests retain seed 0 and 4,096 evaluation examples. Existing full-history,
arrival-only, preconditioned online-gradient, frozen-initial, and real-only
oracle trajectories are imported from `../results_200` only after verifying the
entire configuration and initial parameters. Their earlier tuning is unchanged;
the new constant-KL family is independently retuned at the 200-generation horizon.

Transfer tests use fresh inputs, 50 trajectories per condition, and a separate
seed 40000 at hidden real fractions $0$, $0.05$, and $0.5$. Both class prevalences
are tested. All choices are frozen from 20%-real validation, with no retuning.
Control recursions are regenerated under the matching transfer condition.

## Reproduce

```bash
python3 -m unittest classification.method2.annealing.tests
python3 -m classification.method2.annealing.run --workers 4 --resume
python3 -m classification.method2.annealing.run --plot-only
python3 -m classification.method2.annealing.findings
```

Start with [the findings](results/FINDINGS.md) and the full
[results/RESULTS.md](results/RESULTS.md), with
validation sweeps, selected settings, parameters, paired comparisons, late-window
changes, risk plots, and variance diagnostics. Saved audits reconstruct every
update from its actual arrival batch and verify KL stationarity or the exact
gradient step, step KL, and arithmetic averages. Unit tests also check original
constant-KL equivalence, horizon prefixes, and absence of evaluation feedback.

The cited stochastic-approximation results motivate these experiments. Their
assumptions and algorithm details do not automatically hold here; fixed ridge,
unbounded Gaussian inputs, finite reference contexts, and nonlinear KL updates
need separate treatment before making a convergence claim.
