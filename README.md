# Recursive synthetic-data verification

This repository studies how filtering and KL regularization affect prediction
error across generations of linear and logistic regression models. Each generation
produces synthetic labels that are used to fit the next model.

Experiment runners:

- `python3 -m classification.method2.run`: logistic Method 2, with KL-regularized
  cross-entropy and frozen or previous-model references. Compares full-history and
  arrival-only loss under hidden provenance, emphasizing replenishment
  (see [protocol](classification/method2/README.md) and [results](classification/method2/RESULTS.md)).
- `python3 -m classification.run`: original logistic Method 1, KL-based pool
  selection with matched random controls (see [classification studies](classification/README.md)).

- `run_experiments.py`: unfiltered replacement, accumulation, and replenishment,
  with checks against fixed-design theory.
- `run_method3.py`: frozen imperfect verifiers and complementary approval voting
  (see [definition and comparisons](docs/method_3.md)).
- `run_method1.py`: Method 1, KL-guided batch selection. Variant A filters mean
  drift. Variant B also checks the next training mixture's variance and can relax
  its mean threshold by at most 2x after a failed search. The variance-ratio band
  stays fixed at [0.8, 1.25]. Runs both variants with validation-selected thresholds,
  matched controls and explicit failure diagnostics. Current results are in
  `results/method1/` (see [method, usage and results](docs/method_1.md)).
- `run_method2.py`: Method 2 KL regularization with a frozen initial model and
  fixed reference inputs. Its A/B overview and regime figures use Method 1's layout;
  `--plot-only` redraws saved results without simulation. Both variants use 50
  generations and a lambda sweep; B estimates noise within each batch separately
  (see [objective and usage](docs/method_2.md)).
- `run_baselines.py`: a privileged oracle verifier compared with uniform random
  selection, using the same candidate and selected-training counts.

## Quick start

Install dependencies and run the simulator checks from the repository root:

```bash
python3 -m pip install -r requirements.txt
python3 -m tests.test_linreg_recursion
```

Reproduce the saved verifier comparisons in `results/baselines/`:

```bash
python3 run_baselines.py \
  --N0 50 --M 1000 --d 10 --k 35 --sigma 1 \
  --oracle-threshold 0.1 --gens 10 \
  --seeds 1000 --sweep-seeds 1000 --seed 0 \
  --out results/baselines
```

This runs both noise variants and a selected-count sweep for Variant A. Use
`--no-sweep` to omit the sweep or `--variant A` / `--variant B` to select a variant.
Use a different `--out` directory to preserve the saved results.

Run the current capped Method 1 experiment (both variants, 50 generations, 200
validation and 200 test trajectories), or redraw its saved figures:

```bash
python3 run_method1.py
python3 run_method1.py --plot-only
```

See `results/method1/overview.png` for the A/B comparison and
`results/method1/summary.csv` for final errors, relaxation rates and failures.

Run the unfiltered theory experiments separately:

```bash
python3 run_experiments.py
```

Run either script with `--help` for its full set of options.

## Experiment setup

Real labels follow `y = x @ w_star + noise`, with Gaussian inputs in `d`
dimensions and Gaussian noise of standard deviation `sigma`. Generation 1 fits
ordinary least squares to all `N0` real observations. Each subsequent generation
produces `M` synthetic candidate labels.

| Parameter | Meaning | Saved baseline setting |
| --- | --- | --- |
| `--N0` | Initial real sample count; also fresh-real batch size | 50 |
| `--M` | Synthetic candidates generated per round | 1000 |
| `--k` | Synthetic samples selected for training | 35 |
| `--d` | Number of input features | 10 |
| `--oracle-threshold` | Maximum accepted absolute label error | 0.1 |
| `--gens` | Generations, including the initial real fit | 10 |
| `--seeds` | Independent simulated trajectories | 1000 |
| `--seed` | Random-stream initialization | 0 |

`--T` supplies a shared fallback for `N0` and `M` (default 50). If `--k` is omitted,
`--accept-rate` sets `k = round(accept_rate * M)`. The explicit command above uses
35 selected samples, independently of the candidate budget. Small candidate pools
may not supply enough passing labels for the default threshold.

### Selection methods

- **Random selection:** choose exactly `k` candidates uniformly without replacement.
- **Oracle verification:** accept candidates satisfying
  `abs(y - x @ w_star) <= threshold`, then choose exactly `k` passing candidates
  uniformly without replacement. The oracle has access to the true regression
  parameter and serves as a privileged-information benchmark.

If fewer than `k` candidates pass in any trajectory, the experiment stops with an
error. The candidate budget and threshold remain fixed. Setting
`--oracle-threshold inf` makes oracle selection identical to random selection.

### Training regimes and noise variants

| Regime | Training data |
| --- | --- |
| Replacement | The newly selected synthetic batch |
| Accumulation | Initial real data and all selected synthetic batches, with equal row weights |
| Replenishment | New synthetic data, retained data, and a fresh batch of real labels, with normalized source masses `(0.4, 0.4, 0.2)` |

**Variant A** generates synthetic noise at the fixed true standard deviation.
**Variant B** uses the previous model's estimated residual standard deviation.
Sizes, selection rules, and random streams are otherwise matched. Fresh real
labels use the true noise scale in both variants.

Inputs are drawn once and reused across generations. If `N0 == M`, real and
synthetic batches share the input matrix; otherwise, synthetic candidates have a
separate fixed input matrix. Fresh real labels use the initial real inputs with
new independent noise.

Replenishment normalizes each source before applying its mixture mass, so
source proportions remain fixed when batch sizes differ. Its fresh real labels also provide additional supervision.
These choices, and fixed inputs, define this baseline protocol; see
[protocol assumptions](docs/data_size.md) for their implications and differences
from the project plan.

## Reading the results

`results/baselines/` contains:

- `baselines_A.png` and `baselines_A_summary.csv`: parameter error across generations.
- `baselines_B.png` and `baselines_B_summary.csv`: parameter error and estimated noise variance.
- `baselines_A_sweep.png` and `baselines_A_sweep.csv`: generation-10 error as `k` varies, with `M` and the threshold fixed.
- `run_status.txt`: run configuration, validation, and source provenance.

The frozen **real-only fit** measures improvement over initialization.
**Real-only pooling**, shown for replenishment, fits all fresh real observations
available to that regime and measures the benefit of the same real-data access.

Error is `||w_hat - w_star||²`, equal to excess population prediction MSE for
isotropic inputs. Plots divide it by the initial expected error
`c = sigma² * d / (N0 - d - 1)`. Full noisy-label prediction MSE additionally
includes `sigma²`. Lower parameter error alone does not establish distribution
preservation: filtering can improve the mean while reducing noise variance.

Variant A plots means with standard errors; Variant B plots means and medians.
CSVs include configuration metadata and oracle eligibility counts before
subsampling. Eligibility counts are zero at generation 1, when no filtering occurs.
The selected-count sweep changes synthetic sample counts while replenishment
source proportions remain fixed.

## Repository layout

```text
run_baselines.py          Verifier comparisons and selected-count sweep
run_experiments.py        Unfiltered experiments and theory checks
linear/
  linreg_recursion.py     Simulator and analytical curves
  verifiers.py           Oracle, imperfect binary verifiers, and approval voting
  labels.py              Plot labels
util/                    Plotting, summary statistics, and CSV output
tests/                  Explicit least-squares and selection checks
docs/                   Mathematical setup and protocol assumptions
results/                Saved figures and numerical summaries
```

See [the mathematical setup](docs/linear_model_set_up.md) for derivations and the
assumptions under which each theory check applies. The implemented experiments
cover linear baselines, KL-guided batch selection, KL-regularized training, and
complementary imperfect verifiers; language-model experiments are future work.
