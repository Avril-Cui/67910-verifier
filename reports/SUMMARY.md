# Fixed-budget recursive learning: results

At generation 0, fit 200 real observations. Every later mixed batch has 160 own-model synthetic observations plus 40 fresh real observations. Compare fresh-only fitting on 200 new real observations each round, mixed unregularized fitting, and constant-KL Method 2. No historical raw-data pool, selection, or source labels enter active learners.

All studies use 100 updates and 200 independent test trajectories, with independent validation for hyperparameters. Values below are final true-to-model KL, mean ±1 SE. KL is exact analytic Gaussian KL, held-out-input conditional logistic KL, or grid KDE KL respectively; their numerical magnitudes are not directly comparable across families.

## Logistic regression

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| balanced | 0.016466 ± 0.000763 | 0.050734 ± 0.002207 | 0.003792 ± 0.000154 |
| minority | 0.018986 ± 0.001087 | 0.053499 ± 0.002935 | 0.003827 ± 0.000164 |

[Detailed report](logistic_regression.md) · [Code and protocol](../logistic_regression/README.md)

## Multivariate Gaussian density fitting

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| gaussian | 0.052672 ± 0.001267 | 0.145348 ± 0.003402 | 0.012164 ± 0.000287 |

[Detailed report](gaussian.md) · [Code and protocol](../gaussian/README.md)

## Kernel density estimation

| Setting | Fresh-only | Mixed unregularized | Method 2 |
|---|---:|---:|---:|
| kde | 0.025716 ± 0.000753 | 0.118631 ± 0.002703 | 0.058067 ± 0.000444 |

[Detailed report](kde.md) · [Code and protocol](../kde/README.md)

## What the results support

Method 2 improves on unregularized mixed fitting in all three tested model families. It also beats the memoryless fresh-only baseline in the Gaussian and logistic runs. For KDE it remains worse than fresh-only, and its distribution mismatch grows with recursion. These are finite-horizon results, not a universal model-collapse prevention theorem.

Mean and variance agreement alone do not establish distribution fidelity; retain the KL, Wasserstein/TV and covariance diagnostics. Fresh-only with the same historical regularization and a simple gradient-update control remain useful additional comparisons.

[Method 3 status](../method3/README.md) · [Retired experiments](../archived/README.md)
