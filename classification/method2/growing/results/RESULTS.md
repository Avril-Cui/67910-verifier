# Fixed fresh supply, growing synthetic arrivals

**200 recursive rounds after initialization; 200 independent trajectories per class condition. No hyperparameters were retuned.**

## Protocol

Fresh independent Gaussian inputs, dimension 5, 200 trusted initial real observations, and true slope norm 1.5. Class prevalence is 50% or 10%. Each current batch combines exactly 40 new real labels with $s_n=160+40(n-1)$ labels sampled from each learner’s own previous model. Thus $\alpha_n=1/(n+4)$ is the real fraction of arrivals. The first mixed batch contains 200 rows, as in the earlier fixed-ratio experiment. At round 200, the batch contains 40 real and 8,120 synthetic rows (0.49% real). Origins and mixture fractions are simulator-only information.

The transferred scheduled method uses $\lambda_n=11(1+(n-1)/20)^{0.6}-1$ for arrival round $n\ge1$. Constant KL retains lambda 30. Both settings come from the previous independent 20%-real validation, and both objectives use mean arrival cross-entropy plus forward predictive KL to the previous model and fixed ridge 0.0001. No parameter averaging is used.

**The unfiltered baseline here fits current arrivals only. It is not the full-history baseline in the previous study.** A growing full archive is not refitted in this experiment. The real-only oracle accumulates all initial and fresh real observations, solely as a privileged evaluation reference. The frozen model receives no updates.

The earlier fixed-20%-real scheduled-KL run is shown as a separate environment reference. Its original 200 generations cover initialization plus 199 arrival rounds, so that curve stops at round 199. The initial fit and first mixed-batch parameters match it exactly; all runs use the same initial teachers and independent test inputs. Different later batch sizes consume different training random draws. Within each new trajectory, every learner shares the same arrival inputs, origins, and label uniforms, while generating from its own preceding parameters.

![Arrival supply](arrival_supply.png)

## Final test outcomes

Excess cross-entropy is expected test cross-entropy minus the true conditional entropy, evaluated on 4,096 independent Gaussian inputs. Means ±1 SE are across independent training trajectories.

| Method | Balanced | Minority |
|---|---:|---:|
| scheduled KL, growing arrivals | 0.011452 ± 0.000509 | 0.010942 ± 0.000469 |
| constant KL (λ=30), growing arrivals | 0.013077 ± 0.000580 | 0.012957 ± 0.000564 |
| unregularized: current growing arrivals | 0.033899 ± 0.001274 | 0.034941 ± 0.001332 |
| frozen initial model | 0.017008 ± 0.000771 | 0.018814 ± 0.000915 |
| pooled real-only oracle | 0.000358 ± 0.000014 | 0.000370 ± 0.000015 |

### Interpretation

The transferred schedule improves on both unfiltered current-arrival training and retaining the initial model. It also improves on the transferred constant-KL setting. Its loss remains far above the real-only oracle, and above its own earlier fixed-ratio trajectory. Learning slows markedly as the fresh fraction falls; these observations do not establish an asymptotic plateau or long-term avoidance of collapse.

| Condition | Reduction vs unfiltered arrivals | Reduction vs constant KL | Reduction vs frozen initial |
|---|---:|---:|---:|
| fresh_balanced | 66.2% | 12.4% | 32.7% |
| fresh_minority_0.1 | 68.7% | 15.6% | 41.8% |

![Excess test cross-entropy](test_error.png)

![Logarithmic test-error view](test_error_log.png)

## Paired comparisons

Scheduled KL minus comparator at the final round; negative favors scheduled KL. Each difference is paired within a trajectory.

| Condition | Minus constant KL | Minus unfiltered arrivals | Minus frozen initial |
|---|---:|---:|---:|
| fresh_balanced | -0.001625 ± 0.000139 | -0.022447 ± 0.001397 | -0.005556 ± 0.000357 |
| fresh_minority_0.1 | -0.002016 ± 0.000143 | -0.024000 ± 0.001394 | -0.007873 ± 0.000545 |

At the common round 199, compare the changed environment with the earlier fixed-20%-real environment. These conditions have the same fresh real count per round but different synthetic counts and training batch sizes; this is not an isolation of mixture ratio at fixed compute.

| Condition | Growing synthetic supply | Earlier fixed-ratio supply |
|---|---:|---:|
| fresh_balanced | 0.011459 ± 0.000509 | 0.001950 ± 0.000077 |
| fresh_minority_0.1 | 0.010945 ± 0.000469 | 0.002065 ± 0.000080 |

## Variance

Prediction variance at the final round, mean ±1 jackknife SE:

| Condition | Scheduled KL | Constant KL | Unfiltered arrivals |
|---|---:|---:|---:|
| fresh_balanced | 0.004316 ± 0.000183 | 0.004902 ± 0.000205 | 0.012572 ± 0.000455 |
| fresh_minority_0.1 | 0.002703 ± 0.000117 | 0.003161 ± 0.000138 | 0.007600 ± 0.000351 |

Prediction variance is $\mathbb{E}_X[\operatorname{Var}_s(p_{n,s}(X))]$, computed on 1,024 shared Gaussian inputs after rotating each simulated teacher onto a common direction. This removes variation in the true task from the estimate. Bands are ±1 delete-one-trajectory jackknife SE. Simulator truth is used only in this evaluation diagnostic.

![Prediction variance](prediction_variance.png)

Conditional label variance is $\mathbb{E}_X[p_n(X)(1-p_n(X))]$, computed by 100-point Gaussian quadrature. Its bands are ±1 SE across trajectories. The horizontal gold reference is true conditional variance. Smaller values need not indicate better predictions.

![Conditional label variance](conditional_variance.png)

## Scope and verification

320,000 saved fits were independently checked by reconstructing their exact arrival batches, own-generator labels, KL objectives, fitted gradients, step divergences, and supervised counts. Unit tests verify that zero synthetic growth reproduces the prior scheduled-KL simulator exactly, that shards are identical to an unsplit run, and that changing evaluation size or horizon does not change training prefixes.

This is an inverse-real-share stress test motivated by ForTIFAI, not a calibrated forecast of the web. There is no tuning to this new environment. The existing cooling schedule can reduce correction too quickly as real-data share falls. Both the changing fraction and increasing batch size matter. The hypothetical archive fraction in the supply chart is a simulator diagnostic, not a trained archive baseline. Real-only performance and conditional label variance do not constitute an achievable learner guarantee.

[Experiment plan](../../FIXED_FRESH_PLAN.md) · [Implementation and reproduction](../README.md) · [KL and other distribution-to-truth diagnostics](distribution/RESULTS.md)
