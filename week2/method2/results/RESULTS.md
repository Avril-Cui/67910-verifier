# Week 2: constant KL regularization

100 recursive rounds; 200 independent test trajectories per condition; bands and table errors are ±1 SE.

Each round receives 400 fresh Gaussian inputs: 80 labels from the true distribution and 320 sampled from the learner’s own previous model. Train on the same uniform 200-row subset for all lambda settings and the random baseline. Origins and mixture fraction are hidden. Initial real sample size 200; d=5; ridge 0.0001; independent unlabeled reference size 256. Each lambda generates its own future labels.

## Constant lambda sensitivity

The three values λ ∈ {1,10,30} were already the original validation grid. All three are shown as a sensitivity analysis, without choosing a winner on these test runs. **λ=10 remains the independently validation-selected setting for both conditions.** The existing λ=10 trajectories are reused exactly; λ=1 and 30 use the same seeds, initial data, arrival inputs, and subset indices.

| Method | Balanced excess CE | Minority excess CE |
|---|---:|---:|
| Random subset (N=200) | 0.048177 ± 0.002134 | 0.053678 ± 0.002957 |
| Constant KL, λ=1 | 0.020047 ± 0.000877 | 0.019589 ± 0.000888 |
| Constant KL, λ=10 (validation choice) | 0.003755 ± 0.000152 | 0.003688 ± 0.000155 |
| Constant KL, λ=30 | 0.005103 ± 0.000202 | 0.004915 ± 0.000222 |
| Frozen initial model | 0.016540 ± 0.000739 | 0.017596 ± 0.000954 |
| Pooled real-only oracle (privileged) | 0.000367 ± 0.000015 | 0.000355 ± 0.000015 |

![Test error](test_error.png)

At round 100, λ=10 has the lowest mean error among these three settings in both conditions, consistent with the prior validation choice. λ=1 does not improve beyond freezing initialization, while λ=10 and λ=30 do. These finite-horizon observations do not establish an optimal lambda or asymptotic convergence.

The main comparison emphasizes constant KL and matched row budgets. The frozen model distinguishes preservation from learning. The real-only oracle knows provenance and retains all past real data, so it is a privileged reference.

## Distribution and variance

Excess CE is true-to-model KL, not an independent second metric. Reverse KL and TV provide additional views. Hellinger, JS, Brier, prevalence and additional diagnostics remain in CSV/NPZ files. Logs are natural. FID and image generative precision/recall are not applicable to this conditional logistic setting.

![Distribution](distribution.png)

Prediction variance uses 1,024 common independent inputs and jackknife SE. Conditional label variance is E[p(1−p)]; its decrease is not inherently good. Its true population reference is computed by Gaussian quadrature. The finite-ensemble bias/variance identity is checked exactly.

![Variance](variance.png)

![Class metrics](selection_and_classes.png)

## Supplementary controls

The gradient control is retained separately because it is competitive with KL on balanced labels. It uses the original independent validation choice.

![Gradient control](optimizer_control.png)

The all-arrival fit uses 400 supervised rows and is a larger-budget reference.

![Budget reference](budget_comparison.png)

## Presentation cleanup and reproducibility

Scheduled KL and the three selection heuristics are omitted from current figures for readability. This is presentation simplification, not evidence of equivalence between scheduled and constant KL. The original comparison and negative results remain in [the full archive](../../archive/full_comparison/RESULTS.md); raw original trajectories, validation results and audit.json are unchanged.

Each lambda trajectory is independently reconstructed and checked for selected indices, row budget and original-objective stationarity. See each condition’s `constant_kl_sweep/run.json` for audit counts and source hashes. Original λ=10 reuse also passes an exact full-trajectory reproduction check.

```bash
python3 -m week2.method2.run --sweep
python3 -m week2.method2.run
python3 -m unittest week2.tests -v
```

[Next experiments and literature](../../NEXT_METHODS.md) · [Protocol](../README.md)
