# Replenishment: scheduled updates and averaging

Literature and derivation: [LITERATURE_PLAN.md](../../LITERATURE_PLAN.md).

## Protocol

200 generations, 200 paired test trajectories per primary condition, 20% fresh real arrivals with hidden origins and unknown mixture fraction. Each family receives six candidates, selected on final sampled cross-entropy over 30 independent validation trajectories (seed 30000; 1,024 labeled evaluation examples each). Test seed is 0, with 4,096 evaluation examples. Averaging shares the selected base rule and starts at generation 20; before then the displayed average equals the current model. The unaveraged model always generates the next batch. No test feedback, origins, or mixture ratio enters the learner. Fixed ridge remains 0.0001. Full-history and other existing baseline trajectories are reused only after checking identical configuration and initial parameters. Their original settings are preserved.

Plain gradient here means an unpreconditioned arrival-batch gradient. The existing online-gradient baseline uses empirical Fisher preconditioning and a KL step cap; it is retained separately. There is no projection added to the new methods, so the reference papers are methodological motivation, not a verified theorem for this implementation.

## Selected settings

| Condition | Constant KL | Scheduled KL | Constant gradient | Decreasing gradient |
|---|---|---|---|---|
| Fixed / 50% | initial=30 | initial=10, exponent=0.6 | initial=0.3 | initial=1, exponent=0.8 |
| Fresh / 50% | initial=30 | initial=10, exponent=0.6 | initial=0.3 | initial=1, exponent=0.8 |
| Fixed / 10% | initial=30 | initial=10, exponent=0.6 | initial=0.6 | initial=1, exponent=0.6 |
| Fresh / 10% | initial=30 | initial=10, exponent=0.6 | initial=0.6 | initial=1, exponent=0.6 |

All scheduled rules use scale 20. KL increases as $\lambda_n=(1+\lambda_2)(1+(n-2)/20)^
u-1$; gradient step sizes decrease as $\eta_n=\eta_2(1+(n-2)/20)^{-
u}$.

## Final excess cross-entropy

Mean ±1 SE; lower is better.

| Method | Fixed / 50% | Fresh / 50% | Fixed / 10% | Fresh / 10% |
|---|---:|---:|---:|---:|
| constant KL | 0.00262 ± 0.00011 | 0.00229 ± 0.00009 | 0.00284 ± 0.00013 | 0.00245 ± 0.00009 |
| constant KL + averaging | 0.00513 ± 0.00022 | 0.00482 ± 0.00019 | 0.00563 ± 0.00027 | 0.00506 ± 0.00021 |
| scheduled KL | 0.00216 ± 0.00008 | 0.00195 ± 0.00008 | 0.00237 ± 0.00011 | 0.00207 ± 0.00008 |
| scheduled KL + averaging | 0.00377 ± 0.00016 | 0.00351 ± 0.00013 | 0.00411 ± 0.00020 | 0.00363 ± 0.00015 |
| constant gradient | 0.00267 ± 0.00012 | 0.00238 ± 0.00010 | 0.00414 ± 0.00032 | 0.00379 ± 0.00026 |
| constant gradient + averaging | 0.00410 ± 0.00022 | 0.00376 ± 0.00020 | 0.00632 ± 0.00048 | 0.00569 ± 0.00041 |
| decreasing gradient | 0.00219 ± 0.00010 | 0.00185 ± 0.00009 | 0.00505 ± 0.00042 | 0.00444 ± 0.00035 |
| decreasing gradient + averaging | 0.00335 ± 0.00017 | 0.00303 ± 0.00015 | 0.00730 ± 0.00053 | 0.00656 ± 0.00046 |
| unregularized: full history | 0.00457 ± 0.00019 | 0.00447 ± 0.00019 | 0.00459 ± 0.00021 | 0.00418 ± 0.00017 |
| existing online gradient | 0.00411 ± 0.00017 | 0.00412 ± 0.00015 | 0.00406 ± 0.00017 | 0.00420 ± 0.00016 |
| unregularized: arrivals | 0.04875 ± 0.00189 | 0.04736 ± 0.00187 | 0.05609 ± 0.00328 | 0.05274 ± 0.00265 |
| frozen initial | 0.01701 ± 0.00077 | 0.01701 ± 0.00077 | 0.01881 ± 0.00092 | 0.01881 ± 0.00092 |
| real-only oracle | 0.00040 ± 0.00002 | 0.00037 ± 0.00001 | 0.00040 ± 0.00002 | 0.00038 ± 0.00002 |

## Scheduled KL plus averaging: paired comparisons at generation 200

Differences are proposed method minus comparator; negative favors the proposal. SEs are computed across paired independent trajectories.

| Condition | Minus full history | Minus constant KL | Minus constant KL + averaging |
|---|---:|---:|---:|
| Fixed / 50% | -0.000800 ± 0.000130 | +0.001147 ± 0.000114 | -0.001361 ± 0.000084 |
| Fresh / 50% | -0.000957 ± 0.000130 | +0.001218 ± 0.000105 | -0.001310 ± 0.000088 |
| Fixed / 10% | -0.000474 ± 0.000152 | +0.001275 ± 0.000126 | -0.001514 ± 0.000104 |
| Fresh / 10% | -0.000550 ± 0.000111 | +0.001179 ± 0.000113 | -0.001437 ± 0.000090 |

![KL comparison](kl_comparison.png)

![Later generations](kl_after_generation_50.png)

![Plain gradient comparison](gradient_comparison.png)

## Variance diagnostics

Conditional label variance is $\mathbb{E}_X[p_n(X)(1-p_n(X))]$, computed by Gaussian quadrature. Lower is not necessarily better. Prediction variance is $\mathbb{E}_X[\operatorname{Var}_{s}(p_{n,s}(X))]$ after aligning true teacher directions, on 1,024 common independent Gaussian inputs. Its bands are ±1 delete-one-run jackknife SE. Alignment uses simulator truth only for evaluation.

![Prediction variance](prediction_variance.png)

![Conditional label variance](conditional_variance.png)

## Hidden-mixture transfer tests

Fresh inputs only; 50 independent test trajectories per condition; seed 40000. Rules are transferred unchanged from 20%-real validation. All control recursions are rerun with the matching mixture and seed. The zero-real case tests whether a method merely reduces variance or shrinkage bias without obtaining any new truth information.

| Condition | Scheduled KL + average | Constant KL + average | Full history | Real-only oracle |
|---|---:|---:|---:|---:|
| fresh_balanced_real_0 | 0.02339 ± 0.00210 | 0.02122 ± 0.00193 | 0.03137 ± 0.00382 | 0.01969 ± 0.00197 |
| fresh_balanced_real_0.05 | 0.01466 ± 0.00129 | 0.01473 ± 0.00129 | 0.01926 ± 0.00213 | 0.00158 ± 0.00012 |
| fresh_balanced_real_0.5 | 0.00068 ± 0.00007 | 0.00136 ± 0.00012 | 0.00055 ± 0.00005 | 0.00017 ± 0.00002 |
| fresh_minority_0.1_real_0 | 0.01842 ± 0.00137 | 0.01738 ± 0.00136 | 0.02372 ± 0.00147 | 0.01696 ± 0.00143 |
| fresh_minority_0.1_real_0.05 | 0.01176 ± 0.00091 | 0.01217 ± 0.00096 | 0.01451 ± 0.00105 | 0.00135 ± 0.00012 |
| fresh_minority_0.1_real_0.5 | 0.00063 ± 0.00006 | 0.00124 ± 0.00012 | 0.00053 ± 0.00005 | 0.00014 ± 0.00001 |

![Transfer tests](robustness.png)

## Verification and limits

636,800 primary saved updates were independently reconstructed from their arrival batches: exact gradient steps or original KL-objective stationarity checks, plus step KL and arithmetic-average checks. Unit tests verify exact agreement with the original constant-KL simulator, unchanged training under evaluation/averaging changes, and horizon prefixes.

These are finite-horizon results in a stationary, correctly specified logistic simulator. Fixed ridge can introduce bias. Scheduled rules may learn too slowly when the hidden fresh fraction is small. Averaging correlated models can retain early bias. Gains do not establish convergence or guarantees for language models. The constant and scheduled families have equal candidate counts, but different grids; tuning uncertainty is not included in test SEs. Averaging is not independently retuned. No empirical variance reduction alone proves better risk.
