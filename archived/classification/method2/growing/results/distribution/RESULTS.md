# Distribution differences from truth

Postprocessing of saved growing-arrival models; no fitting, tuning, or changes to the training trajectories. All diagnostics use the original 4,096 held-out inputs and the correct simulated teacher for each run.

Write $q(x)=p_\star(x)$ and $p(x)=p_n(x)$. We compare the joint laws $P_\star(X,Y)=P_X(X)\operatorname{Bern}(q(X))$ and $P_n(X,Y)=P_X(X)\operatorname{Bern}(p(X))$. Because their input law $P_X$ is shared, joint KL, TV, squared Hellinger, and JS reduce to averages of their conditional Bernoulli divergences over inputs. The plots estimate these expectations on the test design. They do not compare only marginal positive-label frequencies, nor the distribution of parameter estimates across training runs.

## KL in both directions

$$D_{\rm KL}(P_n\|P_\star)=\mathbb E_X\left[p\log\frac p q+(1-p)\log\frac{1-p}{1-q}\right].$$

$$D_{\rm KL}(P_\star\|P_n)=\mathbb E_X\left[q\log\frac q p+(1-q)\log\frac{1-q}{1-p}\right]=R_\star(p_n)-R_\star(p_\star).$$

The second direction is exactly the existing excess test cross-entropy. Its relabeled plot is not an independent finding. The first direction is an additional diagnostic. Both are asymmetric, unbounded in general, and measured in nats. Neither is the training regularizer, which compares consecutive fitted models on the unlabeled reference set.

![KL to truth](kl_to_truth.png)

## Complementary measures

| Measure | Formula in this experiment | Interpretation |
|---|---|---|
| Total variation | $\mathbb E_X|p-q|$ | Average absolute probability discrepancy; range 0–1. |
| Squared Hellinger | $\frac12\mathbb E_X[(\sqrt p-\sqrt q)^2+(\sqrt{1-p}-\sqrt{1-q})^2]$ | Symmetric discrepancy based on distribution overlap; range 0–1. |
| Jensen–Shannon | $\frac12 D_{\rm KL}(P_n\|M)+\frac12D_{\rm KL}(P_\star\|M)$, $M=(P_n+P_\star)/2$ | Symmetric, bounded by $\log 2$ nats. |
| Excess Brier | $\mathbb E_X[(p-q)^2]$ | Squared probability estimation error; equals Brier score minus true irreducible Brier loss. |

Hellinger distance itself is the square root of the reported squared joint Hellinger distance. The square root of JS is also a distance. The raw divergences are not all metrics in the strict mathematical sense.

![Other discrepancies](other_distances.png)

## Final-round values

| Condition | Method | Model→truth KL | Truth→model KL | TV | Squared Hellinger | JS | Excess Brier |
|---|---|---:|---:|---:|---:|---:|---:|
| fresh_balanced | scheduled_kl | 0.011176 | 0.011452 | 0.048398 | 0.002814 | 0.002800 | 0.004225 |
| fresh_balanced | constant_kl | 0.012676 | 0.013077 | 0.051622 | 0.003200 | 0.003182 | 0.004789 |
| fresh_balanced | unfiltered_arrivals | 0.033136 | 0.033899 | 0.084251 | 0.008274 | 0.008177 | 0.012678 |
| fresh_balanced | frozen_initial | 0.016205 | 0.017008 | 0.058397 | 0.004119 | 0.004089 | 0.006108 |
| fresh_balanced | oracle_real | 0.000358 | 0.000358 | 0.008686 | 0.000089 | 0.000089 | 0.000136 |
| fresh_minority_0.1 | scheduled_kl | 0.010847 | 0.010942 | 0.030691 | 0.002686 | 0.002651 | 0.002950 |
| fresh_minority_0.1 | constant_kl | 0.012627 | 0.012957 | 0.033182 | 0.003145 | 0.003098 | 0.003436 |
| fresh_minority_0.1 | unfiltered_arrivals | 0.043152 | 0.034941 | 0.062424 | 0.009375 | 0.009057 | 0.009774 |
| fresh_minority_0.1 | frozen_initial | 0.016994 | 0.018814 | 0.038411 | 0.004357 | 0.004255 | 0.004617 |
| fresh_minority_0.1 | oracle_real | 0.000371 | 0.000370 | 0.005711 | 0.000093 | 0.000093 | 0.000100 |

## Verification and scope

Maximum absolute discrepancy between reconstructed true→model KL and saved excess cross-entropy: 2.84e-16. Maximum discrepancy between probability MSE and excess Brier: 7.2e-17. The computation also checks Pinsker’s bound, Hellinger/TV ordering, and the JS bound. Means and SEs are across independent training trajectories; the fixed finite test design adds numerical integration error not separately shown by the bands. The earlier fixed-ratio reference stops at round 199.

All distances use simulator truth only for evaluation. Low discrepancy here is a conditional prediction-distribution result: the simulator does not learn or generate the Gaussian covariate distribution. It does not establish that generated language has matching topic or tail coverage.

References: [Lin (1991), Divergence measures based on the Shannon entropy](https://doi.org/10.1109/18.61115); [Sason and Verdú (2016), f-divergence inequalities](https://arxiv.org/abs/1508.00335).

[Growing-arrival experiment](../RESULTS.md) · [Implementation](../../README.md)
