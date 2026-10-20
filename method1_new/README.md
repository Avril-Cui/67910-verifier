# Method 1 new: filtering a pool with hidden data provenance

This experiment is separate from `linear/method1.py`, `run_method1.py`, and
`results/method1/`. Those original files and results are preserved.

The question is whether an origin-blind filter can limit recursive degradation
while retaining information from fresh real examples in a contaminated pool.
A trusted initial real dataset supplies a **frozen** reference. Later real and
synthetic origin labels are hidden from the selector and used only for evaluation.

## Observable information and simulation

Each trajectory starts with T real observations, d=10 Gaussian input dimensions,
and true noise standard deviation 1. Generation 1 is OLS. Inputs use the same
fixed T-row Gaussian design every generation; hidden real/synthetic assignments
are shuffled across its rows. The experiment studies label contamination, not
new input coverage or language modeling.

At every later generation:

- **Replace:** the available pool is the current T synthetic examples. The trusted
  initial reference remains available, but previous training batches are replaced.
- **Accumulate:** the pool contains the initial batch and all synthetic arrivals.
- **Replenish:** the pool contains the initial batch and every subsequent mixed
  arrival. Each incoming batch has 20% fresh real examples and 80% synthetic ones.

All rows in a pool have **unit training weight**. Replenishment here is growing a
mixed pool, not the original method's separately normalized source mixture. No
real/synthetic source-specific weights are used. Both growing-pool regimes retain
all raw observations, including previously rejected rows, and reselect from that
entire archive every generation. Retention is a training decision, not deletion
from the available archive.

A synthetic label comes from that learner's previous fitted mean, with fixed
true noise in A or its previous fitted-pool residual spread in B. A fresh real
label comes from the true linear relationship. Each learner (filter, unfiltered,
and random) has its own autonomous recursive labels, with shared inputs, standard
normal draws, origin assignments and fresh real labels for paired comparisons.
Fresh real labels are not modified by the learner's noise estimate.

The real arrival fraction is simulator configuration, **not an input to the
selector**. The selector's interface receives only X, y, the trusted initial
reference, and fixed thresholds. It receives neither origin labels, truth,
arrival source, nor a pooled real reference. No trusted rows are exempt from
selection when they are in the available training pool.

## Filter, variance, and failure handling

Compute w0 and s0²=RSS0/(T-d) from the trusted initial data. Freeze them and the
initial input covariance C0=X0ᵀX0/T. For selected rows S, the constraints are

    D_mean(S) = (w_S-w0)ᵀ C0 (w_S-w0)/(2 s0²) <= delta_used,
    rho(S) = RSS_S / ((|S|-d) s0²).

A constrains only the mean. B also requires |log rho(S)| <= log(1.25), i.e. a
variance/reference ratio in [0.8,1.25]. Here w_S and RSS_S are computed on the
**entire selected pool**, not a selected synthetic batch plus protected real rows.

Start with the full pool and delete the row minimizing the maximum normalized
constraint violation, using exact leave-one-out updates. Stop at the first
feasible subset or at max(d+2,min(2d,floor(pool_size/2))) rows. This is a greedy
path, not a global maximum-cardinality solution. Rank-one updates make full-pool
search practical; independent refits verify the final reported feasibility.

For B, if the original search fails, choose the visited variance-valid subset
with lowest mean score, allowing the mean threshold to grow at most 2x. A does
not relax. If no subset qualifies, train on the best visited subset and flag the
round as failed, matching the original method's explicit fallback convention.
The method therefore does **not** guarantee the constraints on every round.

B feeds RSS_S/(|S|-d) directly into the next synthetic generator. This is an
observable fitted-pool residual spread, **not** a claim of unbiased intrinsic-noise
recovery. Adaptive selection and differing generating means affect it. We do not
use the Method 2 estimator that separates known real and synthetic source batches:
that separation would leak provenance in this experiment. All three learners use
the same observable residual update. The variance constraint is relative to a
noisy initial estimate, not to the unknown true noise. Both absolute variance and
variance/reference diagnostics are plotted.

A frozen reference limits movement, rather than identifying which rows are real.
Fresh real observations can legitimately move the mean away from the initial fit;
a tight constraint can reject that useful movement too. This is why both the
frozen-initial and pooled-real references are included, and why performance against
unfiltered training alone is insufficient to establish success in replenishment.

## Controls and oracle reference

- **Unfiltered:** OLS on the entire available pool.
- **Matched random discard:** a uniform subset of its own pool with exactly the
  filter's per-trajectory, per-generation selected row count.
- **Frozen initial:** never update the initial real-only OLS model.
- **Pooled-real oracle:** OLS on all real observations available through that
  generation, including rejected real rows. It knows hidden provenance and is
  an evaluation-only benchmark, not an input to selection or training controls.

For replace/accumulate there are no new real labels, so the oracle and frozen
initial error curves coincide. For replenish the oracle pools T initial rows
plus round(0.2 T) new real rows per generation. It is **not** a 1/n curve: the
incoming real batch is smaller than the initial batch. The plotted oracle is
empirical, accounting for its actual subset designs. It is a privileged reference,
not a universal mathematical lower bound for every possible estimator.

Errors are excess population prediction MSE ||w-w*||², excluding irreducible
noise, divided by c=d/(T-d-1). Means have ±1 standard error across independent
trajectories. Provenance-based retention statistics are computed **after** selection
for diagnosis; they never influence the per-trajectory learner.

## Validation and reproducibility

Defaults: 50 generations; 200 test trajectories; 100 independent validation
trajectories; A with T=50, B with T=20; q in {0.02,0.2,0.5,0.9}. Mean thresholds
are q-quantiles of chi-square(d)/(2T), estimated on independent calibration draws.
They are fixed tolerance settings tied to the initial T, rather than thresholds
that shrink as the archive grows. Shrinking them with pool size would increasingly
force the fit back to the initial model. q is not a calibrated rejection
probability for growing mixed pools or adaptively selected subsets.

For each variant/regime, choose the lowest final validation error. B first
requires <=5% failed validation rounds and a generation-wise median rho inside
the variance band. If no setting passes, choose the least-failing one (then lowest
error), and mark the case exploratory. Simulation truth is used to measure
validation/test error, not as a per-trajectory filter input. Hyperparameter
selection assumes independent clean validation information. Test trajectories
never choose thresholds; no test-based setting adjustments are made.

Seeds: test=0, validation=20000, calibration=10000. Each trajectory has separate
streams for synthetic data, fresh real labels, origin assignments, and random
discard, indexed by [seed, trajectory, stream]. Increasing the trajectory count
does not change any existing trajectory. Source fractions, seeds and chosen
thresholds are saved in JSON.

```bash
python3 -m method1_new.tests
python3 -m method1_new.run
python3 -m method1_new.run --plot-only

# Optional contamination sensitivity experiment, saved separately:
python3 -m method1_new.run --real-fraction .5 --out method1_new/results_real_50pct
```

Use a Python environment with NumPy and Matplotlib. The repository's available
runtime is `/Library/Frameworks/Python.framework/Versions/3.11/bin/python3`.
The runner defaults to one BLAS thread for these small matrix operations and
respects an explicitly set `OPENBLAS_NUM_THREADS`. If Matplotlib's default cache is unwritable, set `MPLCONFIGDIR=/tmp/67910-method1-mpl`.

Outputs in `method1_new/results/`:

- `overview.png`: A/B rows, regime columns; errors and all control/reference curves.
- `method1_new_<regime>.png`: error, retained fraction, constraint failures,
  evaluation-only origin retention, and B variance/reference diagnostics.
- `variance_B.png`: variance relative to true noise and initial estimated noise.
- `summary.csv`: chosen settings, final errors/SE, failures and retention rates.
- `sweep_<variant>.csv` and `.png`: every validation setting, its error/SE, and
  failed fidelity checks; selected thresholds are marked.
- `curves_<variant>.csv`: full-precision per-generation summaries in raw units,
  with `plot_scale` for error normalization.
- `trajectories_<variant>.npz`: all chosen per-trajectory outputs, including
  source-count diagnostics, constraints and reference noise estimates.
- `run_<variant>.json`: configuration, selection results, seeds and protocol.

Tests compare the optimized greedy path against the original selector's explicit
subset calculations (including long deletion paths), verify row-permutation
invariance, compare unfiltered recursion against independently stacked OLS fits,
check matched counts and full raw archive sizes, and verify that disabling the
filter recovers the unfiltered trajectories exactly.

## Interpreting the experiment

Replenishment is the main test of learning under hidden contamination. Success
requires an improvement over unfiltered and matched random training **and**
progress beyond the frozen initial model toward the pooled-real oracle. A low
error obtained by staying near the initial model is not sufficient evidence of
learning fresh information. Likewise, lower prediction error alone does not
establish variance fidelity in B.

The original method updated its reference using identified fresh real rows. That
information is deliberately unavailable here. The new results are therefore a
separate information-access experiment, not a numerical comparison under the
original data protocol (which also used different arrival counts/source weights).

## Saved results

50 generations, 200 test trajectories, 100 independent validation trajectories; replenishment arrivals are 20% real. Error is in units of each variant's c. Filter errors include ±1 SE.

| Variant | Regime | q | Method 1 new | Unfiltered | Matched random | Pooled-real oracle | Frozen initial | Failed rounds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | replace | 0.02 | 1.236 ± 0.041 | 47.078 | 62.091 | 0.973 | 0.973 | 0.62% |
| A | accumulate | 0.02 | 1.278 ± 0.043 | 1.619 | 1.621 | 0.973 | 0.973 | 0.00% |
| A | replenish | 0.9 | 0.486 ± 0.019 | 0.487 | 0.487 | 0.100 | 0.973 | 0.00% |
| B | replace | 0.9 | 2.760 ± 0.146 | 32.042 | 35.541 | 0.985 | 0.985 | 3.23% |
| B | accumulate | 0.02 | 1.304 ± 0.072 | 1.543 | 1.554 | 0.985 | 0.985 | 0.00% |
| B | replenish | 0.9 | 0.518 ± 0.029 | 0.466 | 0.468 | 0.090 | 0.985 | 0.00% |

All B choices pass the stated validation fidelity gate. Remaining test failures
are 0.62% for A replacement and 3.23% for B replacement; accumulation and
replenishment have no failed test rounds. This is not a guarantee for unseen runs.

Filtering lowers replacement and accumulation error compared with both updating
controls, but the frozen initial model still has lower mean error in those cases.
For replenishment, A is effectively unchanged from unfiltered training: at
generation 50 it retains essentially the entire pool. B is worse than unfiltered
training by 0.0522c (paired SE 0.0117c). Both are far from the pooled-real oracle.

In B replenishment, the final filter retains 97.2% of fresh real rows versus
99.0% of synthetic rows. This diagnostic is consistent with the frozen-reference
constraints rejecting useful new information; it is not proof of a unique causal
mechanism. Selection, the noisy reference variance, and recursive feedback all
contribute. The current rule does not reliably identify synthetic contamination.

The strictest B replacement setting (q=0.02) has validation final error about
7.15 million c and 80.3% failed rounds. It is excluded by the validation gate,
not silently omitted from the sweep. Lower error at other ineligible settings
does not establish distribution preservation.

