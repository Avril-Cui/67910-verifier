# Sampling and mixture protocol

Draw M synthetic candidates per generation at fixed Gaussian inputs. The oracle
accepts absolute error at most tau from the true conditional mean, then selects
exactly k eligible labels uniformly without replacement. Random selection draws
k of the same M candidates. A shortage stops the experiment; there are no retries.

N0 is the initial real sample count. N0 and M independently fall back to T.
If N0 equals M, the candidate inputs reuse the initial inputs; otherwise a
separate candidate design is drawn once. Inputs remain fixed across generations
to support the fixed-design regression analysis. A and B share sizes, selection,
and standard-normal draws; only the synthetic generation-noise scale differs.

## Retention regimes

- Replacement trains on the newest selected synthetic batch.
- Accumulation pools all observations with equal row weights. Its new-data mass
  is k/(N_stored+k), with the remaining mass on retained observations.
- Replenishment applies normalized source masses alpha, beta, gamma to new
  synthetic observations, the retained training distribution, and a fresh
  real-label batch. Each new synthetic row has weight alpha/k, and each new
  real row receives weight gamma/N0. Retained weights are normalized to
  total beta. Each fresh real batch uses the initial inputs with newly sampled label noise.
  All historical real and synthetic labels remain unchanged.

The selected-count sweep holds replenishment source masses fixed. Random and
oracle match candidate count, selected count, and access to real data. Selection
can change feature coverage as well as label error, so the comparison measures
the full selection procedure.

## Noise estimates and references

Fresh batches contain independent label noise, even though their inputs are
shared. Retained batches keep their labels and only change weight. Residual
variance is not generally unbiased under recursive dependence or filtering.

The frozen real-only fit is a reference for every regime. Real-only pooling fits
all fresh real batches supplied to replenishment, providing a comparison with
matched real-data access. Fixed empirical P0 reuse is a different experiment;
the implemented real source is R_n, a newly observed real-label batch each round.

Parameter error and generated noise variance measure different properties. A
strict oracle can improve the conditional mean while suppressing true noise.
Equal-design unfiltered theory does not automatically apply after selection or
when N0 differs from M.
