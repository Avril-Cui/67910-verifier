# Method 1: KL-guided batch selection

Implements Equation (2) of the project plan for the repository's linear-Gaussian
experiments. Unlike Method 2, this changes which synthetic rows train the next
model; the regression fit itself is unregularized.

## Reference distribution

The plan defines P_0 hat as a fit to the real data, so by default
(`reference="initial"`) the reference is a Gaussian fitted to the joint rows
z=(x,y) of the **initial real sample** (X_real, Y_1), i.e. the generation-1
training data. Consequences:

- No real labels beyond the baselines' are used, so comparisons with the
  baselines are fair.
- At generation 1 the mixture equals the reference, so the mixture KL is
  exactly 0; afterwards it measures drift away from the original real data.
- Because the inputs are fixed, the input part of the KL is zero unless rows
  are deleted, so deleting rows is itself penalized.
- The method can stabilize the loop but not improve beyond the real data: it
  anchors to what (X_real, Y_1) says and adds no new information.

`reference="independent"` reproduces the original design: a separate labeled
real set of `reference_size` rows on fresh inputs (stream `[seed, 5]`). It adds
real labels the baselines never see, and its input mismatch with the fixed
training inputs gives a large KL floor (see the saved results below).

Truth is used only to simulate real observations, never passed to the selector.
Evaluation is analytic population excess MSE, ||w-w_star||^2.

## Calibrating delta (per regime, per generation)

`delta` may be a scalar or an array with one threshold per generation.
`run_method1.py --delta-quantile q` calibrates each regime separately with
`linear.method1.calibrate_deltas`:

1. Run the regime with every synthetic batch replaced by fresh real labels on
   the candidate inputs (`null_labels=True`, true w_star and sigma, no selection).
2. Record the mixture KL to the reference at every generation.
3. Set delta_n to the q-quantile across null runs, separately for each n.

So a batch is rejected when the training mixture looks less real than it would
with a fresh real batch, q of the time. The null runs use a disjoint stream
(seed + 10000) and the true sigma, so the thresholds are the same for Variants
A and B. KL is invariant to the map (x, y) -> (x, (y - x^T w_star)/sigma), so
they depend only on d, N0, M, the regime and its weights.

For d=10, N0=M=50, q=0.9: replacement delta_n is about 0.54 at every n;
accumulation rises from 0.12 to 0.19 and replenishment from 0.13 to 0.26 over
10 generations, because those mixtures include Y_1 itself and average more data.
`null_reference_kl` is the replacement special case for a single batch.

**Caveat.** Synthetic labels descend from Y_1 through the fitted models, so early
on they resemble the reference *more* than fresh real labels do. In Variant A
accumulation the unfiltered mixture KL (0.04 to 0.09) stays below delta_n, so
the method correctly does nothing there: the drift is within the real-data
noise floor.

## Constraint

For a proposed selected subset S, fit a Gaussian to the *entire next training
mixture*, including retained data and the already sampled fresh-real batch when
applicable. Use weighted maximum-likelihood covariance (divide by total row
weight), adding the same fixed `ridge * I` to reference and mixture covariance.
This ridge makes singular/nearly collapsed fits evaluable; it is not a penalty
on regression parameters. The threshold depends on this numerical convention
and joint-feature scaling.

    KL(N(mu0,C0) || N(mu,C))
      = 0.5 [tr(C^-1 C0) + (mu-mu0)^T C^-1 (mu-mu0)
             - (d+1) + log det(C) - log det(C0)].

Start with all M candidates. If KL exceeds delta, evaluate every possible single
removal and remove the row whose resulting mixture has the lowest KL. Repeat
until feasible or n_min remains. This is a greedy approximation: it does not
prove maximal cardinality or global infeasibility, and KL need not decrease at
every deletion. Ties are resolved by original candidate order. If the full set
is feasible, nothing is removed. No candidates are regenerated.

## Training mixtures

- Replacement: only selected rows, uniformly weighted.
- Accumulation: retain every historical training row, uniformly weighted. As
  accepted counts change, source masses automatically become k/(N+k), N/(N+k).
- Replenishment: source masses (alpha,beta,gamma), default (.4,.4,.2). Each
  proposed selected set receives total mass alpha, irrespective of its size;
  history receives beta and the fresh real batch receives gamma. These same
  weights are used for KL evaluation and the subsequent regression fit.

Generation 1 fits all initial real rows without selection. Initial and candidate
sizes default to T. Inputs are fixed across generations; if N0=M, real and
synthetic inputs coincide. This preserves the repository's baseline protocol,
rather than implementing the plan's possible fresh-input extension. Variant A
uses fixed true noise; B uses the previous weighted residual variance. As with
existing filtering experiments, this statistic is not an unbiased noise estimate
after selection.

`linear/method1.py` handles per-trajectory variable batch sizes separately from
the existing fixed-k verifier simulator. Weighted QR summaries retain the data
needed for regression and residuals without storing every historical row.
Weighted joint moments track the mixture used for selection. With delta=infinity,
results match `linear.linreg_recursion.simulate` within floating-point tolerance.
Method 1 is not silently combined with Methods 2 or 3.

## Failure handling and diagnostics

Require d+2 <= n_min <= M, ensuring enough rows for fitting and residual degrees
of freedom. The default n_min is d+2. The default failure policy is `raise`, with
generation, trajectory, and achieved KL in the error. Explicit `keep_min` returns
the minimum-size set on the greedy path and marks `feasible=False`; it **does not**
claim the KL constraint was satisfied. Never interpret such runs as fully
constrained training. Generation 1 has no constraint and zero synthetic accepts;
selection diagnostics in runner outputs therefore start at generation 2.

The selector works with actual empirical joint distributions; arbitrary small
thresholds need not be attainable. In particular filtering cannot create missing
variance or coverage, and retained data may itself prevent feasibility.

## Usage

```bash
python3 -m tests.test_method1
python3 run_method1.py --delta-quantile 0.9 --on-infeasible keep_min        # initial reference, per-generation delta_n
python3 run_method1.py --reference independent --delta 0.5 --on-infeasible keep_min  # original design
```

The example explicitly explores infeasible rounds. Omit `--on-infeasible keep_min`
for strict enforcement. Both variants and all three regimes are run by default, with d=10 and 100
trajectories. Variant A defaults to T=50 and 10 generations; B defaults to T=20
and 300 generations, matching the original data sizes and horizons;
use `--variant A` or `--variant B` to narrow the run. `--N0`, `--M`, `--n-min`,
`--reference-size`, `--delta`, `--ridge`, and `--weights` configure the experiment.
The runner saves a PNG and corresponding CSV per variant plus resolved settings
in `run_A.json` and `run_B.json`.
CSVs contain raw error, residual variance, accepted counts, achieved mixture KL,
full-pool KL before selection, and bound-violation indicators, summarized across
seeds. The bound-violation diagnostic applies the same requested delta to both
methods; the unfiltered control is not forced to obey it. Actual fallback counts
for the selected method are also recorded in the run settings.
The unfiltered control uses delta=infinity on the same streams and candidate
budget. It does not match selected training counts. Method 1 additionally uses
reference labels, so the control is not an equal-total-supervision comparison;
account for those labels when designing final experiments. The reference set
size is part of the real-data budget.

Candidate-deletion scores are batched using moment downdates. Worst-case work
is O(M^2 (d+1)^3) per trajectory per generation, so begin with modest M and seed
counts before running the 300-generation Variant B setup. No language-model
pipeline is implemented here.

## Saved initial comparison (independent reference)

`results/method1/` contains the A/B figures, their CSVs, and per-variant JSON
settings from the **original independent-reference design**. Reproduce with:

```bash
python3 run_method1.py --reference independent --delta 0.5 --on-infeasible keep_min
```

This initial comparison uses the original A/B input sizes and generation counts,
but 100 trajectories rather than the original 5000/2000. Both variants use d=10,
reference_size=100, n_min=12, ridge=1e-6, and seed=0. The unfiltered error and
variance summaries were checked against the existing baseline simulator.

At this threshold, feasibility is poor: Variant A failed in 900/900 replacement,
838/900 accumulation, and 871/900 replenishment selection rounds. Variant B failed
in all 29900 rounds in each regime. Therefore these saved curves describe the
explicit minimum-size fallback, not successful enforcement of the KL bound.
Replacement in B is unstable (mean final error approximately 3.58e102).
Accumulation and replenishment have lower mean final error in this run, but that
cannot be reported as evidence that the requested bound was maintained.

Variant B uses logarithmic axes for error, variance, and KL so the explosive
replacement case remains visible alongside the baseline. Bound-violation plots
apply delta=0.5 to both methods; their values should not be confused with the
unfiltered control's unrestricted selection policy.

## Strict threshold search (independent reference)

`python3 run_method1_tuning.py` searches the threshold separately for each
variant and regime. It uses the same d, T, horizon, reference size, and n_min as
the saved initial comparison, but **never** uses the minimum-size fallback.
Any failed constraint disqualifies that validation configuration. The objective
is minimum final mean excess MSE among configurations completing every round.
The unfiltered delta=infinity control participates in selection.

The final search used 100 validation trajectories (seed 10000), broad logarithmic
grids, and six local geometric-refinement rounds near the best finite candidate
and first observed feasible boundary. There were 149 evaluated configurations
across the six cases, including unfiltered controls. Initial real-to-reference
KL medians were 1.62 for A and 7.09 for B, already much larger than 0.5.

An initial two-refinement pilot used evaluation seed 20000. Its selected A
replacement threshold failed on evaluation. Pilot settings and comparisons are
retained as `run_pilot.json` and `comparison_pilot.csv`. Refinement continued on
the **validation data only**; the final evaluation uses 200 new trajectories
with previously unused seed 30000. Final evaluation outcomes did not change the
chosen thresholds. This is an exploratory grid search, not a proof of optimality.

| Variant | Regime | Validation-selected delta | Final evaluation |
| --- | --- | --- | --- |
| A | Replacement | 4.7763915 | Constraint failed at generation 10, trajectory 42 |
| A | Accumulation | 2.0255028 | Constraint failed at generation 2, trajectory 51 |
| A | Replenishment | 1.8340081 | Constraint failed at generation 2, trajectory 51 |
| B | Replacement | infinity | Same as unfiltered |
| B | Accumulation | 36.09334 | Feasible, but no candidates removed; same as unfiltered |
| B | Replenishment | infinity | Same as unfiltered |

The A failures stop evaluation; no final error for those selected models is
reported and no fallback trajectory is substituted. B accumulation removed data
in only one of 29900 validation rounds and none of 59800 evaluation rounds.
Thus the search found **no useful held-out improvement under strict enforcement**.
Passing all finite validation trajectories does not guarantee future feasibility.

Artifacts in `results/method1/tuned/`:

- `threshold_search.png`, `validation_search.csv`: all tested thresholds, feasible
  final validation errors, and explicit failure reasons. Failed searches have no
  invented final-error score.
- `method1_A_tuned.png`, `method1_B_tuned.png`, and matching CSVs: fresh-evaluation
  curves. Missing selected curves are explicitly marked as constraint failures.
- `comparison.csv`, `run.json`: selected thresholds, final comparisons, settings,
  calibration quantiles, and evaluation failure details.
