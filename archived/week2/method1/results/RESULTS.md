# Method 1: previous-model KL threshold selection

100 rounds; 200 independent test trajectories per condition; new test seed 92025. Means ±1 SE. All baselines below are rerun on this same cohort.

Each round receives 400 arrivals (80 fresh real / 320 own-model synthetic labels). Only observed X,y and a fixed unlabeled reference enter the selector. Its reference is its own previous fitted predictor. It may train on at most 200 selected rows. It uses converged logistic fits, without a predictive-KL loss penalty.

## Final test error

| Method | Balanced excess CE | Minority excess CE |
|---|---:|---:|
| Method 1: strict threshold | 0.016306 ± 0.000780 | 0.017738 ± 0.000830 |
| Method 1: capped 2× threshold | 0.016306 ± 0.000780 | 0.017751 ± 0.000834 |
| Random: strict count/skip matched | 0.016306 ± 0.000780 | 0.017653 ± 0.000809 |
| Random: capped count/skip matched | 0.016306 ± 0.000780 | 0.017807 ± 0.000852 |
| Method 2: constant KL λ=10, N=200 | 0.003894 ± 0.000157 | 0.003803 ± 0.000150 |
| Random subset, N=200 | 0.045355 ± 0.002043 | 0.059874 ± 0.003246 |
| Frozen initial model | 0.016306 ± 0.000780 | 0.017765 ± 0.000838 |
| Pooled real-only oracle (privileged) | 0.000362 ± 0.000015 | 0.000374 ± 0.000015 |

The validation-selected filters do not improve meaningfully beyond frozen initialization. In the balanced case both skip every update; in the minority case almost all updates are skipped. Their apparent stability is mainly a refusal to update, not successful learning from new real observations. Constant KL improves substantially on the same test cohort. A failed greedy search is not a proof that no feasible subset exists.

![Test error](test_error.png)

## Thresholds and feasibility

Independently validate δ ∈ {0.0001,0.001,0.01} using 30 new trajectories per condition (seed 82025), selecting minimum final sampled clean CE. Test seed 92025 is disjoint. Cap is fixed at 1 (strict) or 2 (capped), not selected using test data.

| Condition | Variant | Base δ | Skipped rounds | Relaxed rounds | Mean rows per round |
|---|---|---:|---:|---:|---:|
| balanced | strict | 0.001 | 100.000% | 0.000% | 0.00 |
| balanced | capped | 0.0001 | 100.000% | 0.000% | 0.00 |
| minority | strict | 0.0001 | 99.995% | 0.000% | 0.01 |
| minority | capped | 0.0001 | 99.925% | 0.045% | 0.08 |

All validation candidates are shown below to expose the tradeoff: the looser threshold enables more updates but has worse validation loss. These are sampled total cross-entropies on the independent validation cohort, not test excess CE.

| Condition | Base δ | Cap | Validation CE | Skipped rounds | Mean rows |
|---|---:|---:|---:|---:|---:|
| balanced | 0.0001 | 1 | 0.543045 | 100.00% | 0.00 |
| balanced | 0.001 | 1 | 0.543045 | 100.00% | 0.00 |
| balanced | 0.01 | 1 | 1.272905 | 29.37% | 136.33 |
| balanced | 0.0001 | 2 | 0.543045 | 100.00% | 0.00 |
| balanced | 0.001 | 2 | 0.543045 | 100.00% | 0.00 |
| balanced | 0.01 | 2 | 1.372079 | 2.80% | 190.01 |
| minority | 0.0001 | 1 | 0.264838 | 100.00% | 0.00 |
| minority | 0.001 | 1 | 0.264954 | 99.97% | 0.06 |
| minority | 0.01 | 1 | 0.333002 | 79.03% | 40.79 |
| minority | 0.0001 | 2 | 0.264838 | 100.00% | 0.00 |
| minority | 0.001 | 2 | 0.268413 | 97.83% | 1.77 |
| minority | 0.01 | 2 | 0.446100 | 45.80% | 105.33 |

![Selection](selection.png)

Search greedily deletes rows from the full 400-arrival pool, visits exactly 200 rows, then smaller subsets down to 12 rows. First threshold-feasible visited subset at or below 200 is accepted. This maximizes size only along the visited path, not globally. The capped variant may use the smallest visited divergence up to 2δ if the base threshold fails. Otherwise keep the previous model and report a skipped update. No infeasible subset is used for training.

Matched random controls generate their own synthetic labels and match the filter’s exact per-round counts and skipped updates. Constant KL and fixed random controls use 200 rows even when the selector uses fewer; they are matched in maximum budget, not actual retained count. Skipping may suppress error without learning, so compare with frozen initialization as well as matched random.

![Variance](variance.png)

![Distribution](distribution.png)

The independent saved-data audit checks every update for exact row counts, skips, original-objective gradients and KL feasibility; see audit.json. Numerical compliance does not prove the heuristic globally optimal or establish an asymptotic bound.

## Earlier fixed-cardinality experiment

The [legacy experiment](legacy_fixed_cardinality/README.md) minimized KL for exactly 200 rows without a threshold, relaxation, or skipped updates. It is a distinct objective; its failure is preserved rather than overwritten by this experiment.

[Method 1 protocol](../README.md) · [Method 2](../../method2/README.md)
