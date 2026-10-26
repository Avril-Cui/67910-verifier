# Cross-fitted gradient-directed selection: results

**Selection beats count-matched random discard, but does not beat unfiltered full-history training. The all-arrival gradient-step baseline does improve final error in all four tested conditions.** This is evidence about two different interventions: selecting fitted training rows versus changing the training update.

50 generations, 200 test trajectories per condition, five Gaussian features, 200 initial real examples and 200 arrivals per update. All 200 initial labels are used for fitting. No per-trajectory clean validation labels, row origins, or mixture fraction are provided to the algorithms. Hyperparameters are selected on 30 separate tuning trajectories, never test trajectories. The simulator uses 20% real arrivals.

![Learning curves](results/overview.png)

## Final excess cross-entropy

Mean ±1 SE, nats per example. Lower is better. KL-only selection admits all arrivals at its chosen setting and exactly matches unfiltered trajectories.

| Inputs / positive prevalence | Unfiltered full history | Gradient selection | Matched random | All-arrival gradient step | Real oracle |
|---|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.00782 ± 0.00033 | 0.00791 ± 0.00030 | 0.01002 ± 0.00038 | 0.00542 ± 0.00021 | 0.00132 ± 0.00005 |
| Fresh / 50% | 0.00760 ± 0.00032 | 0.00810 ± 0.00033 | 0.01022 ± 0.00048 | 0.00554 ± 0.00020 | 0.00146 ± 0.00006 |
| Fixed / 10% | 0.00782 ± 0.00037 | 0.00792 ± 0.00032 | 0.01162 ± 0.00061 | 0.00576 ± 0.00022 | 0.00152 ± 0.00007 |
| Fresh / 10% | 0.00707 ± 0.00029 | 0.00711 ± 0.00029 | 0.01103 ± 0.00045 | 0.00577 ± 0.00023 | 0.00147 ± 0.00006 |

## Paired comparisons

Each difference below is method minus baseline on the same test trajectories. Negative is better.

| Condition | Selection − unfiltered | Selection − matched random | Gradient step − unfiltered | Gradient-step reduction |
|---|---:|---:|---:|---:|
| Fixed / 50% | +0.000085 ± 0.000405 | -0.002116 ± 0.000441 | -0.002399 ± 0.000271 | 30.7% |
| Fresh / 50% | +0.000507 ± 0.000394 | -0.002111 ± 0.000517 | -0.002053 ± 0.000268 | 27.0% |
| Fixed / 10% | +0.000104 ± 0.000345 | -0.003694 ± 0.000565 | -0.002064 ± 0.000328 | 26.4% |
| Fresh / 10% | +0.000039 ± 0.000329 | -0.003920 ± 0.000436 | -0.001299 ± 0.000261 | 18.4% |

## What the selector actually does

| Condition | Selected δ | SE penalty z | Arrivals admitted | Real admission | Synthetic admission | Mean final training rows |
|---|---:|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.02 | 0 | 48.70% | 49.36% | 48.54% | 4973 |
| Fresh / 50% | 0.02 | 1 | 47.33% | 47.86% | 47.19% | 4838 |
| Fixed / 10% | 0.02 | 0 | 48.88% | 49.11% | 48.82% | 4990 |
| Fresh / 10% | 0.005 | 0 | 47.14% | 47.48% | 47.05% | 4819 |

The unfiltered learner has 10,000 training rows at generation 50. Selection uses roughly half as many fitted rows, but it reads labels from **all** arrivals to construct the cross-fitted guides. This is not a reduction in acquired labels, and its candidate search does extra computation. No runtime-efficiency claim is established.

Unlike the earlier inactive filters, this procedure actively selects data and modestly enriches real-row retention relative to synthetic retention. Source-specific retention is evaluator-only information. Its final advantage over random discard does not imply that discarded rows were individually mislabeled.

## Transient error matters

The selector has a substantial early risk spike and is worse than unfiltered training for much of the trajectory. Final-generation tuning does not control cumulative or worst-generation risk.

| Condition | Initial excess CE | Peak mean excess CE | Peak generation |
|---|---:|---:|---:|
| Fixed / 50% | 0.01701 | 0.03253 | 4 |
| Fresh / 50% | 0.01701 | 0.03168 | 6 |
| Fixed / 10% | 0.01881 | 0.02721 | 4 |
| Fresh / 10% | 0.01881 | 0.02165 | 4 |

Cross-fitting prevents a row from directly supplying its own guide gradient, but the guide is noisy and the ranking adapts to it. The initial model may already be reasonably accurate, making the fresh-real correction signal weak relative to Bernoulli sampling noise. Selecting rows that agree with a noisy guide can amplify noise. The curves are consistent with this mechanism; the study does not establish it as the unique cause.

## Why the gradient-step baseline is a separate positive result

Every condition independently selects step size 0.1. The baseline updates the previous model using the current mixed arrivals, rather than refitting the entire growing history. Its lower final mean error is accompanied by negative paired differences of roughly 5–9 SEs in this study. It remains above the pooled-real oracle.

The 0.02 KL ceiling never triggers step backtracking in these selected test runs: every actual step fraction is 0.1. Therefore its measured gain cannot be attributed to an active KL constraint. The intervention changes the optimizer and how historical information is carried forward; we have not isolated preconditioning, step size, or recency as the sole cause.

This is a 50-generation result at one simulator mixture fraction and model family. A constant-step online method can have a long-run variance floor. These results do not prove universal superiority, robustness to arbitrary external synthetic generators, or asymptotic avoidance of collapse.

## Verification and artifacts

- Five new tests pass, including the population gradient identity, exact refitting of reported subsets, opposite-fold scoring, backtracked gradient steps, literal stacked-data recursive fits, independence from test feedback, and all-real/no-real endpoints.
- All eight original classification tests and five moving-reference tests also pass.
- Saved-data audits reconstruct 117,600 step KL values, check exact admission matching, monotone protected histories, and fitted stationarity. See [verification](results/verification.json).
- [Protocol, formulas, and reproduction](README.md).
- [Matched controls](results/matched_controls.png), [admission and drift diagnostics](results/diagnostics.png), [Brier and recall](results/probabilities.png).
- [Final means/SEs](results/summary.csv), [paired comparisons](results/paired_comparisons.csv). Each condition also saves its full tuning sweep, selected settings, curves, and trajectories.
