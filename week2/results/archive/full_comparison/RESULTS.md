# Week 2: fresh-arrival logistic replenishment

200 independent test trajectories per class condition; 100 recursive rounds after initialization. Means ±1 SE.

Each round has 400 independent Gaussian inputs with exactly 80 new real labels and 320 stochastic labels from that learner’s own previous model. The main learners train on exactly 200 current-arrival rows. Initial data size is 200, dimension 5, true slope norm 1.5, ridge 0.0001. No historical rows enter main learner training. The initial model and 256 fixed independent unlabeled reference inputs remain available. The same true task orientation across runs makes estimation variance identifiable.

The selectors never see provenance, the mixture ratio, simulator truth, or test labels. Source diagnostics are computed after selection. Later positive/negative labels are observed, potentially synthetic labels. Confidence selection uses the frozen initial logistic classifier; it is an adaptation of LSF’s scoring idea, not full diffusion LSF.

The all-arrival comparator trains on 400 rows and is explicitly a larger-budget reference. The pooled-real oracle knows provenance and accumulates all real rows; it is a privileged, larger-memory reference, not a feasible matched-budget method.

## Final excess cross-entropy

| Method | Balanced | Minority (10%) |
|---|---:|---:|
| Uniform random, N=200 | 0.048177 ± 0.002134 | 0.053678 ± 0.002957 |
| KL selection: initial reference | 0.043957 ± 0.001895 | 0.055265 ± 0.002870 |
| KL selection: previous reference | 0.294031 ± 0.032251 | 0.196583 ± 0.008826 |
| Initial-label confidence selection | 0.643364 ± 0.004012 | 0.157641 ± 0.002612 |
| Constant KL regularization | 0.003755 ± 0.000152 | 0.003688 ± 0.000155 |
| Scheduled KL regularization | 0.003756 ± 0.000149 | 0.003499 ± 0.000149 |
| Validation-selected gradient step | 0.003538 ± 0.000158 | 0.004953 ± 0.000356 |
| All arrivals, N=400 (larger budget) | 0.021548 ± 0.000945 | 0.021064 ± 0.000925 |
| Frozen initial model | 0.016540 ± 0.000739 | 0.017596 ± 0.000954 |
| Pooled real-only oracle (privileged) | 0.000367 ± 0.000015 | 0.000355 ± 0.000015 |

The gradient control has the lowest mean error among feasible methods in the balanced condition; scheduled KL has the lowest mean in the minority condition. Constant and scheduled KL are close: their paired final-error differences have approximate 95% confidence intervals containing zero in both conditions. These results do not establish that increasing lambda is better than constant lambda.

Both KL-loss methods improve substantially beyond random-budget training and the initial model. Frozen-reference selection does not clearly outperform random selection and remains worse than freezing the initial model. Previous-reference selection and confidence selection deteriorate strongly. These outcomes concern the specific fixed-budget heuristics here, not every possible KL filter.

Confidence selection becomes overconfident: its implied label variance drops substantially, and minority recall is poor despite high positive precision. Selection does not systematically enrich the training set with fresh-real rows. Lower step KL alone does not guarantee bounded cumulative drift or accurate probabilities.

![Test error](test_error.png)

![Larger-budget comparison](budget_comparison.png)

## Selected update settings

Each update family is selected independently for each class condition using final sampled cross-entropy on 30 independent validation trajectories (seed 62025). Test trajectories use seed 72025. All candidates use the same validation budget and horizon; no test tuning. This assumes offline clean validation information.

Constant KL candidates: λ in {1,10,30}. Scheduled KL candidates have λ₁ in {1,10,30}, λₙ=(1+λ₁)(1+(n−1)/20)^0.6−1. Gradient candidates have initial step in {0.1,0.5,1} and decay exponent in {0,0.6}. Gradient is one full selected-batch step, not a converged fit, and its compute cost is smaller.

- balanced: `{"constant_kl": {"exponent": 0.0, "initial": 10.0}, "scheduled_gradient": {"exponent": 0.6, "initial": 1.0}, "scheduled_kl": {"exponent": 0.6, "initial": 10.0}}`
- minority: `{"constant_kl": {"exponent": 0.0, "initial": 10.0}, "scheduled_gradient": {"exponent": 0.0, "initial": 1.0}, "scheduled_kl": {"exponent": 0.6, "initial": 10.0}}`

## Distribution and variance diagnostics

Excess CE equals held-out true-to-model conditional KL. Reverse KL, TV, squared Hellinger, JS, and excess Brier use the same independent held-out inputs. All logarithms are natural. These compare conditional label distributions under a shared input law, not generated input coverage. FID and generative precision/recall are not applicable.

![Distribution mismatch](distribution.png)

Prediction variance uses 1,024 common independent Gaussian evaluation inputs and a fixed true teacher, with delete-one-run jackknife SE. Conditional label variance is E[p(1−p)]; lower values are not inherently better. Bias squared and probability MSE are saved alongside variance. Their finite-ensemble decomposition is checked exactly.

![Variance](variance.png)

## Selection and class coverage

| Condition | Selector | Real share selected | Positive recall | Positive precision |
|---|---|---:|---:|---:|
| balanced | Uniform random, N=200 | 0.2002 | 0.7101 | 0.7153 |
| balanced | KL selection: initial reference | 0.2001 | 0.7230 | 0.7220 |
| balanced | KL selection: previous reference | 0.1902 | 0.6982 | 0.7153 |
| balanced | Initial-label confidence selection | 0.1738 | 0.7267 | 0.7258 |
| minority | Uniform random, N=200 | 0.2002 | 0.1947 | 0.4576 |
| minority | KL selection: initial reference | 0.1991 | 0.1880 | 0.4975 |
| minority | KL selection: previous reference | 0.1926 | 0.0751 | 0.4453 |
| minority | Initial-label confidence selection | 0.1960 | 0.0333 | 0.7545 |

Precision/recall above are expected binary classification metrics at probability threshold 0.5, not generative precision/recall. Precision is undefined when a model predicts no positives; CSVs record NaN and the finite-run count.

![Selection and class metrics](selection_and_classes.png)

## Interpretation and limitations

The fixed-budget KL selectors use an eight-block greedy deletion path plus one uniform size-200 candidate, and keep the candidate with lowest exactly refitted KL. They do not guarantee a global optimum. Unlike the old variable-retention threshold method, they always use the fixed budget and report the attained divergence without claiming threshold feasibility. There is no cap relaxation or fallback in this objective.

All methods generate their own future labels, sharing only exogenous arrival inputs, source assignments and uniform label draws. A selected real share above 20% does not by itself imply better learning: selection may favor easy or majority examples. Confidence can remain high for biased predictions. Frozen-reference KL can preserve initial error, while previous-reference KL can allow gradual drift.

N=200 fixes supervised row budget, not total computation: KL search performs additional fits and scans all 400 candidates. Fit counts and worker times are saved. This first study is current-arrivals only, with constant real fraction; it is not archive subsampling, a declining-fresh-fraction experiment, or a language-model experiment.

## Verification and reproduction

Every fitted selected batch and KL-regularized update is checked for original-objective stationarity. Exact row budgets are asserted during simulation. Tests verify same initialization, own-generator method-order independence, deterministic sharding, horizon/evaluation invariance, no-discard equivalence, confidence scoring, selection KL versus the uniform candidate, and metric identities.

Saved `trajectories.npz` files contain parameters, selected row indices, fit counts, source diagnostics, and all metric trajectories. JSON records seeds, settings, configuration and training code hashes. CSVs include paired final-error differences against random and frozen baselines with approximate 95% confidence intervals.

The independent saved-fit audit reconstructs each arrival and own-generator label without calling the simulator or solver; see `audit.json` for checked-update counts and numerical errors.

```bash
python3 -m unittest week2.tests -v
python3 -m week2.audit
python3 -m week2.run --resume
python3 -m week2.run --plot-only
```

[Protocol and literature](../../../README.md)
