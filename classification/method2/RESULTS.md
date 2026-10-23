# Logistic Method 2: saved results

**The most useful replenishment variant is current-arrival cross-entropy plus KL to the previous model.** At independently selected lambda 10, it reduces final excess cross-entropy by 16–26% relative to unregularized full-history refitting in these four settings. This is a useful result for KL regularization, although the preceding online-gradient baseline still has slightly lower final mean error.

Run: 50 generations, 200 test trajectories per condition, 30 independent tuning trajectories per lambda, five Gaussian features, 200 initial/arrival examples, 256 unlabeled KL contexts, and 4,096 test contexts per trajectory. The simulator uses 20% real replenishment arrivals; all origins and the mixture fraction are hidden from the optimizer. All initial real labels are fitted. No within-trajectory trusted holdout or label verifier is used.

![Rolling-reference replenishment comparison](results/replenishment_focused.png)

## Replenishment: final excess cross-entropy

Mean ±1 SE in nats per example; lower is better. Percent reductions refer to **excess** CE, not total CE including irreducible conditional entropy.

| Inputs / positive prevalence | Unregularized full history | Method 2: history + previous KL | Method 2: arrivals + previous KL | Online gradient baseline | Real-only oracle |
|---|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.00782 ± 0.00033 | 0.00765 ± 0.00033 | 0.00578 ± 0.00022 | 0.00542 ± 0.00021 | 0.00132 ± 0.00005 |
| Fresh / 50% | 0.00760 ± 0.00032 | 0.00737 ± 0.00031 | 0.00561 ± 0.00021 | 0.00554 ± 0.00020 | 0.00146 ± 0.00006 |
| Fixed / 10% | 0.00782 ± 0.00037 | 0.00773 ± 0.00035 | 0.00615 ± 0.00025 | 0.00576 ± 0.00022 | 0.00152 ± 0.00007 |
| Fresh / 10% | 0.00707 ± 0.00029 | 0.00705 ± 0.00029 | 0.00597 ± 0.00024 | 0.00577 ± 0.00023 | 0.00147 ± 0.00006 |

## Does the KL penalty itself help?

Training on arrivals without a penalty is substantially worse than full-history refitting. The rolling KL penalty reverses that degradation and improves on full-history training. Thus the improvement is not explained by simply discarding historical supervised rows. Method 2 discards no rows within its chosen data scope.

| Condition | Unregularized arrivals | Arrivals + previous KL | Reduction vs full history | Reduction vs unregularized arrivals |
|---|---:|---:|---:|---:|
| Fixed / 50% | 0.05231 | 0.00578 | 26.1% | 88.9% |
| Fresh / 50% | 0.04893 | 0.00561 | 26.1% | 88.5% |
| Fixed / 10% | 0.05458 | 0.00615 | 21.4% | 88.7% |
| Fresh / 10% | 0.05267 | 0.00597 | 15.6% | 88.7% |

The penalty is an active part of the optimized objective, not an inactive safety ceiling. It changes the fitted solution at every update; its large effect relative to the lambda-zero arrival baseline is visible in the saved sweep.

## Paired differences for the main variant

Method 2 arrivals/previous minus comparator, mean ± paired SE. Negative is better.

| Condition | Minus full-history baseline | Minus arrivals-only baseline | Minus online-gradient baseline |
|---|---:|---:|---:|
| Fixed / 50% | -0.002043 ± 0.000255 | -0.046529 ± 0.002354 | +0.000356 ± 0.000090 |
| Fresh / 50% | -0.001984 ± 0.000269 | -0.043313 ± 0.002140 | +0.000069 ± 0.000078 |
| Fixed / 10% | -0.001672 ± 0.000303 | -0.048431 ± 0.002953 | +0.000392 ± 0.000152 |
| Fresh / 10% | -0.001101 ± 0.000249 | -0.046702 ± 0.002260 | +0.000199 ± 0.000119 |

The gains against full-history refitting are approximately 4.4–8 paired SEs. The online-gradient method has lower mean loss in every condition; differences are clearer for fixed inputs and not clearly resolved for fresh inputs. We do not claim that exact KL regularization outperforms that earlier baseline.

## Why retaining P0 as the reference is limiting

| Condition | History + frozen KL | Arrivals + frozen KL | Frozen initial model |
|---|---:|---:|---:|
| Fixed / 50% | 0.00782 (λ=0) | 0.01644 (λ=10) | 0.01701 |
| Fresh / 50% | 0.00756 (λ=0.01) | 0.01551 (λ=1) | 0.01701 |
| Fixed / 10% | 0.00780 (λ=0.01) | 0.01808 (λ=10) | 0.01881 |
| Fresh / 10% | 0.00706 (λ=0.01) | 0.01818 (λ=10) | 0.01881 |

The history/frozen policy selects zero or a very small penalty and behaves close to unregularized history training. Frozen-reference arrival fitting mostly preserves initial errors. A previous-model reference permits cumulative correction instead of requiring every generation to remain close to the initial fit. Comparisons use independently tuned policies; the lambda sweep also shows behavior at common strengths.

## Selected strengths and sensitivity

All choices minimize final sampled cross-entropy on independent tuning trajectories. Population truth is used only for diagnostic plots and final evaluation.

| Condition | History/frozen | History/previous | Arrivals/frozen | Arrivals/previous |
|---|---:|---:|---:|---:|
| Fixed / 50% | 0 | 1 | 10 | 10 |
| Fresh / 50% | 0.01 | 1 | 1 | 10 |
| Fixed / 10% | 0.01 | 1 | 10 | 10 |
| Fresh / 10% | 0.01 | 0.1 | 10 | 10 |

![Lambda sensitivity](results/lambda_sweep_replenishment.png)

The sensitivity figure uses population excess CE on the tuning trajectories as a diagnostic; selection itself uses sampled labeled CE. Very large rolling penalties slow learning and move the 50-generation result back toward initial error. The six-point grid does not establish a globally optimal lambda, and lambda 10 should not be treated as universally best.

## Replacement and accumulation

Without fresh real arrivals, strong KL penalties mostly preserve the initial model rather than create new information. The frozen initial and real-only oracle curves coincide. In replacement the history and arrival scopes are identical, so corresponding curves overlap by construction, not because the optimizer ignored lambda.

| Condition | Regime | Unregularized available pool | History/frozen | History/previous | Frozen initial |
|---|---|---:|---:|---:|---:|
| Fixed / 50% | replace | 2.15227 | 0.01712 | 0.01707 | 0.01701 |
| Fixed / 50% | accumulate | 0.02929 | 0.01701 | 0.01718 | 0.01701 |
| Fresh / 50% | replace | 2.20990 | 0.01699 | 0.01704 | 0.01701 |
| Fresh / 50% | accumulate | 0.02750 | 0.01701 | 0.01704 | 0.01701 |
| Fixed / 10% | replace | 0.97766 | 0.01895 | 0.01879 | 0.01881 |
| Fixed / 10% | accumulate | 0.03074 | 0.01881 | 0.01883 | 0.01881 |
| Fresh / 10% | replace | 0.99285 | 0.01902 | 0.01868 | 0.01881 |
| Fresh / 10% | accumulate | 0.02759 | 0.01881 | 0.01860 | 0.01881 |

Several no-fresh-real policies choose the largest tested strength, 100. This is a boundary choice, not evidence that 100 is the optimal finite strength. The oracle/frozen baseline is essential when interpreting such preservation.

## Interpretation and limitations

The experiment separates data memory (full history versus current arrivals) and reference choice (initial versus previous). The largest replenishment benefit appears when rolling KL carries past predictive information forward while supervised fitting emphasizes new arrivals. The full-history rolling penalty produces smaller changes.

This resembles proximal/trust-region learning, but remains supervised logistic regression with no RL reward. See the [exact objective and protocol](README.md) and [population fixed-point interpretation](THEORY.md). The population calculation explains why a rolling reference need not retain P0 bias, but does not prove finite-sample recursive convergence.

The study tests one mixture fraction, well-specified logistic labels, two input designs, two class prevalences, and a 50-generation horizon. It does not establish robustness to arbitrary external generators, changing mixture fractions, input shift, or indefinite recursion. A rolling reference can drift and a constant-memory procedure can retain a variance floor. Finite tuning samples can also select a suboptimal strength.

## Artifacts and checks

- [All-reference replenishment comparison](results/replenishment.png), [fixed-input overview](results/overview_fixed.png), [fresh-input overview](results/overview_fresh.png), and [KL/entropy diagnostics](results/diagnostics_replenishment.png).
- [Final means and SEs](results/summary.csv), [paired differences](results/paired_comparisons.csv), [full independent lambda sweep](results/lambda_sweep.csv).
- Each case/regime folder saves selected strengths, code/configuration signatures, raw trajectories, supervised and KL objective components, fit stationarity, and plotted curves.
- Five new tests pass, covering finite-difference gradients/Hessians, exact objective normalization, lambda-zero equivalence, soft-target extremes, strong anchoring, recursive objective reconstruction, test independence, shared baselines, and endpoint protocols.
- Saved audits reconstruct 470,400 KL penalty values and check training-row counts, solver stationarity and zero-strength controls. These are soft penalties, not hard feasibility constraints. See [verification](results/verification.json).
- Existing Method 1, moving-reference and gradient-selection studies remain available.

## Longer-horizon follow-up

The [200-generation extension](LONG_HORIZON.md) keeps the original lambda choices
fixed. The main rolling-reference arrival-loss variant improves further, then
flattens around 0.0036–0.0037. It remains ahead of unregularized full-history
training at generation 200 and has lower mean loss than the online-gradient
baseline at that horizon, unlike the generation-50 ranking above. The original
first 50 generations reproduce exactly in all four cases.
