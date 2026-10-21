# Running and interpreting the logistic experiment

The original regression implementations are unchanged. Everything for this
experiment is in `classification/`; only Method 1 is an intervention.

## Run

```bash
python3 -m classification.tests
python3 -m classification.run --workers 4
python3 -m classification.run --plot-only
# Reuse completed regimes after interruption, with identical code/settings:
python3 -m classification.run --workers 4 --resume
```

Use a Python environment with NumPy and Matplotlib. On this machine the runtime
is `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`. Set
`MPLCONFIGDIR=/tmp/67910-method1-mpl` if the default font cache is unwritable.
The runner defaults BLAS to one thread unless explicitly configured otherwise.
There is no SciPy dependency.

## Predeclared experiment

- Four conditions: fixed/fresh arrival inputs, each with balanced/10% positive
  population prevalence. Gaussian feature dimension 5; coefficient norm 1.5.
  A quadrature-calibrated intercept controls population class prevalence.
- Initial and arrival batches each have 200 rows; 50 generations; 50 independent
  validation trajectories and 200 independent test trajectories per condition.
- Every learner starts with the same initial real sample. Replacement receives
  only synthetic arrivals; accumulation keeps all raw synthetic batches;
  replenishment keeps mixed arrivals with exactly 40 fresh real and 160 synthetic
  rows per batch. No later source labels are passed to selection or fitting.
- All learner losses are mean cross-entropy plus a common ridge of 0.0001 on all
  parameters, including the intercept. This is a fitting stabilizer, not a
  reference-model KL training penalty. Its population bias is discussed in
  [THEORY.md](THEORY.md).
- The frozen initial model supplies probabilities on 256 independent, unlabeled
  reference inputs. The reference never incorporates identified fresh-real rows.
- Compare fixed thresholds with a cap-2 policy on the grid
  $\delta\in\{0.001,0.005,0.02,0.08\}$. A failed base search can accept the visited
  subset with smallest KL only within twice the base threshold. Ties retain more
  rows; every relaxation is recorded.
- Greedy search uses influence-ranked deletion blocks, up to 24 deletion blocks/refits
  after the full-pool fit, and at least 12 retained rows. Block size is chosen to
  reach that minimum within the budget. This approximates maximum-cardinality
  selection and can miss feasible subsets. Feasibility checks use the fully
  refitted model, not predicted influence values.
- If search fails, freeze the learner. Its own random control skips too.
  Otherwise that control samples exactly the selected count uniformly from its
  own full pool. Fixed and capped policies have separate matched controls.

## Validation and pairing

Choose each policy's base threshold separately for each condition/regime, using
final **sampled** cross-entropy on 1,024 independent, trusted clean validation
pairs per validation trajectory. This uses observable validation labels rather
than simulator probabilities. Test trajectories never choose hyperparameters.

Require at most 5% skipped validation updates and no accepted KL violations.
Among eligible settings, minimize validation loss; ties prefer the larger
threshold. If none qualifies, select the least-skipping setting and mark the case
exploratory. This gate is predeclared to avoid winning by almost never updating.

Test metrics use 4,096 independent held-out contexts per trajectory. Conditional
expected cross-entropy, accuracy, Brier score and recall integrate over true label
probabilities to reduce test-label noise. The sampled loss is also saved. Truth
and provenance are evaluation-only. Excess cross-entropy is predictive KL to the
true conditional distribution, in nats per example, not a classification error rate.

Each learner recursively generates its own future labels. Learners share inputs,
standard-uniform Bernoulli draws, hidden origin assignments, and fresh real labels,
not fitted parameters or generated labels. Per-trajectory RNG streams are
`[seed, trajectory, stream]`; validation uses seed+20000 and test uses seed.
Increasing trajectory count leaves existing trajectories unchanged.

## Saved artifacts

In `classification/results/`:

- `baselines_fixed.png`, `baselines_fresh.png`: unfiltered and both genuinely
  matched random controls, plus frozen initial and pooled-real oracle references.
- `overview_fixed.png`, `overview_fresh.png`: add both Method 1 variants.
- `summary.csv`: final metrics and SEs for every learner/condition/regime.
- `paired_comparisons.csv`: mean paired excess-loss differences and their SEs.
- `verification.json`: saved-result checks for matching, skipped updates, finite
  fits/risks, and exact accepted KL/cap compliance.

Each condition subfolder contains its exact configuration/choices in `run.json`,
all validation settings in `sweep.csv`/`.png`, three regime diagnostic figures, probability/entropy diagnostics,
per-generation `curves_<regime>.csv`, and raw `trajectories_<regime>.npz` arrays.
Completed regimes are checkpointed for safe resumption. For raw arrays, keys are
`<learner>__<metric>`; parameter arrays include the intercept in the last column.

Frozen and pooled-real references coincide when no new real data arrive. The
pooled-real oracle is privileged and is not a universal lower bound for all
estimators. Large skip rates, overlap with the frozen model, or improved accuracy
without probability preservation are not evidence of solving hidden contamination.
Read [THEORY.md](THEORY.md) before interpreting stability as a theorem.
