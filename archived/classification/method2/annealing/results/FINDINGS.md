# What improved in replenishment?

**Scheduled KL without averaging is the most consistently useful KL variant in these tests. Early arithmetic averaging made the 200-generation result worse.** This is a finding from the predeclared ablation, rather than a claim that the entire proposed combination succeeded.

## Primary test at generation 200

200 independent paired test trajectories per condition; entries are mean excess cross-entropy. Schedule parameters were selected using independent validation. The selected schedule starts at lambda 10, has exponent 0.6, and scale 20 in all four conditions. The retuned constant-KL comparison uses lambda 30 in all four conditions. The original study used lambda 10 selected at a shorter horizon.

| Condition | Full history | Original KL, λ=10 | Retuned constant KL, λ=30 | Scheduled KL | Scheduled KL + average | Reduction vs full history |
|---|---:|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.00457 | 0.00366 | 0.00262 | 0.00216 | 0.00377 | 52.7% |
| Fresh / 50% | 0.00447 | 0.00369 | 0.00229 | 0.00195 | 0.00351 | 56.4% |
| Fixed / 10% | 0.00459 | 0.00360 | 0.00284 | 0.00237 | 0.00411 | 48.3% |
| Fresh / 10% | 0.00418 | 0.00357 | 0.00245 | 0.00207 | 0.00363 | 50.6% |

## Is the schedule helping beyond retuning a constant?

Paired differences are scheduled KL minus retuned constant KL, mean ±1 paired SE. Negative favors scheduling. Both families received six validation candidates, though their grids differ.

| Condition | Paired difference | Relative reduction |
|---|---:|---:|
| Fixed / 50% | -0.000459 ± 0.000042 | 17.5% |
| Fresh / 50% | -0.000344 ± 0.000037 | 15.0% |
| Fixed / 10% | -0.000466 ± 0.000046 | 16.4% |
| Fresh / 10% | -0.000383 ± 0.000038 | 15.6% |

![KL methods](kl_comparison.png)

## What did not work?

Averaging parameters from generation 20 increases final loss for both constant and scheduled KL. The earlier, less accurate models remain in the average; these correlated trajectory errors do not disappear just because parameters are averaged. This interpretation should not be confused with a proof of a particular bias/variance decomposition. It also does not contradict asymptotic averaging results. A later predeclared burn-in or longer horizon is a future experiment, not something selected using these test outcomes.

Decreasing plain-gradient steps perform well in the balanced cases, but are weaker in the minority cases. The full comparison is shown below; KL is therefore not the sole way to improve the balanced setting.

![Gradient controls](gradient_comparison.png)

## Variance and late learning

![Prediction variance](prediction_variance.png)

The plotted variance is variation in learned probabilities across teacher-aligned independent runs. It is different from the conditional Bernoulli variance. Both diagnostics, checkpoint metrics, and late-window paired changes are included in [the full report](RESULTS.md).

## Does this require knowing the mixture fraction?

No mixture ratio enters any learner. Additional fresh-input tests transfer the 20%-real settings unchanged, using 50 independent trajectories per condition. The ratios below are simulator settings used only to construct and evaluate the experiment.

| Positive prevalence | Hidden real fraction | Scheduled KL | Retuned constant KL (transferred) | Full history | Real-only oracle |
|---|---:|---:|---:|---:|---:|
| 50% | 0% | 0.02507 | 0.02330 | 0.03137 | 0.01969 |
| 50% | 5% | 0.01253 | 0.01266 | 0.01926 | 0.00158 |
| 50% | 50% | 0.00045 | 0.00060 | 0.00055 | 0.00017 |
| 10% | 0% | 0.01973 | 0.01901 | 0.02372 | 0.01696 |
| 10% | 5% | 0.01024 | 0.01041 | 0.01451 | 0.00135 |
| 10% | 50% | 0.00041 | 0.00054 | 0.00053 | 0.00014 |

The zero-fresh case contains no new real-distribution information. Its real-only oracle is the frozen initial model. Any fluctuation or occasional improvement there can arise from sampling or regularization, and does not demonstrate learning from synthetic labels alone.

![Transfer tests](robustness_scheduled_kl.png)

## Scope

The original code and results remain intact. All new learners train on current arrivals only, carrying past information through parameters; the unfiltered full-history baseline stores all previous rows. The retuned constant-KL comparison is the control that isolates the schedule from this data-memory difference. No correct-label verifier, source detector, mixture-ratio estimate, or within-run test feedback is used. Fixed ridge and finite horizons remain limitations.

[Protocol and literature](../../LITERATURE_PLAN.md) · [Detailed results](RESULTS.md) · [Reproduction instructions](../README.md)
