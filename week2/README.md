# Week 2: recursive learning

**Current requested protocol:** every model trains on exactly 200 observations.
Generation 0 uses 200 real observations; each next mixed batch contains 160
previous-model synthetic samples plus 40 newly arriving real samples, with no
selection or subsampling. Compare fresh-only fitting on 200 new real observations,
unregularized mixed fitting, and Method 2. This is now implemented for both
logistic regression and **Gaussian distribution fitting**:
[protocol](method2/fixed_budget/README.md) ·
[results and figures](method2/fixed_budget/results/RESULTS.md).

The earlier 400-arrival/200-row selection study below is preserved separately;
it is not the same protocol as this new exact-200 experiment.

Results are grouped by method:

| Folder | Approach | Results |
|---|---|---|
| [method1](method1/README.md) | KL-constrained batch selection relative to the previous predictor | [Threshold experiment](method1/results/RESULTS.md) |
| [method2](method2/README.md) | Constant previous-model KL regularization in the training loss | [λ = 1, 10, 30](method2/results/RESULTS.md) |
| [archive](archive/README.md) | Complete original experiments, negative results and raw shards | [Full original comparison](archive/full_comparison/RESULTS.md) |

## Earlier selection-study data setting

$$X\sim\mathcal N(0,I_5),\quad
Y\mid X\sim\operatorname{Bernoulli}(p_\star(X)),\quad
p_\star(x)=\sigma(1.5x_1+b_\star).$$

Calibrate $b_\star$ for balanced (50%) or minority (10%) positive prevalence.
Initialize on 200 trusted real observations. Each recursive round receives
**400 new observations: 80 fresh real labels and 320 labels sampled from that
learner's own previous model**. All inputs are newly drawn Gaussian vectors;
only labels are synthesized. Source masks and the 20% mixture fraction are hidden
from learners. Later labels are observed but their correctness is unknown.

The expected arrival law is

$$Q_n=0.2P_\star+0.8P_{\theta_{n-1}}.$$

Each learner generates its own future labels. Shared exogenous inputs, origin
assignments and uniform label draws support paired comparisons. No historical
rows enter active learners' training sets. Retain parameters and 256 fixed
independent unlabeled reference inputs. Use mean supervised loss and fixed ridge
$10^{-4}$, including the intercept.

- **Method 1:** select at most 200 arrivals satisfying a previous-model KL
  threshold, then fit without predictive-KL regularization. Strict and capped
  variants can retain fewer rows or skip updates. Include autonomous random
  controls matched in counts and skips.
- **Method 2:** train on exactly 200 uniformly selected arrivals, with a
  previous-model KL penalty. Constant $\lambda=10$ was independently selected;
  1 and 30 provide sensitivity. Gradient and larger-budget references are
  supplementary controls.

Both studies use 100 rounds and 200 test trajectories per condition. Method 1
uses new validation/test seeds (82025/92025) and reruns Method 2 on its cohort for
a paired comparison. Method 2's original seeds and results are preserved. Do not
pair individual trajectories across different seed cohorts.

## Evaluation

Excess CE equals true-to-model conditional KL. Also report reverse KL, TV,
Hellinger, JS, Brier, class precision/recall, retained count, and separate
estimation/conditional label variance. Truth and provenance are evaluation-only.
Clean labeled validation is offline, never an input to per-round updates.
The pooled-real oracle knows provenance and has larger memory; it is privileged.

The 200-row limit is a training-data budget, not equal computation. Subset search
uses extra fits and scans more candidates. Track skipped updates: a frozen model
is stable without necessarily learning.

## Commands and code

```bash
python3 -m week2.method1.run --resume
python3 -m week2.method1.run --plot-only
python3 -m week2.method1.audit
python3 -m week2.method2.run
python3 -m week2.method2.run --sweep
python3 -m unittest week2.tests week2.method1.tests -v
```

`method1/` owns the selector, runner, audit, tests and figures. `method2/` owns its
entry point, protocol and grouped results. `core.py`, `plotting.py`, `kl_sweep.py`
and `classification/` supply shared simulation, metric, solver and plotting code;
they are reused instead of copied mathematical implementations. The root `run.py`
is a compatibility launcher for Method 2 plots. Raw NPZ/JSON and CSV files live
under their method's `results/`; complete historical runs live under `archive/`.

[Literature-grounded next experiments](NEXT_METHODS.md).
