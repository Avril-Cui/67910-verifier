# Fixed fresh supply, growing synthetic arrivals

Tests the previous best scheduled-KL method under the
[fixed-fresh experiment plan](../FIXED_FRESH_PLAN.md). All earlier studies remain
separate. Read [the results](results/RESULTS.md) for plots and paired comparisons.

## Protocol

Round $n=0$ fits 200 trusted real observations. For rounds $n=1,\ldots,200$,
generate fresh Gaussian input vectors and receive

$$r_n=40,\qquad s_n=160+40(n-1),\qquad
\alpha_n=\frac{r_n}{r_n+s_n}=\frac1{n+4}.$$

Here $r_n$ counts fresh real labels and $s_n$ counts synthetic labels sampled
from each learner's own previous model. Their origins and the true mixture
fraction are not passed to the learner. The initial 20% real fraction falls to
about 0.49% at round 200, while fresh real count stays exactly 40. The original
results count initialization as generation 1; this study uses round 0 instead.

Use 200 independent trajectories each for 50% and 10% positive prevalence,
dimension 5, fixed slope norm 1.5, ridge 0.0001, 256 independent unlabeled
reference inputs, and 4,096 independent test inputs per trajectory. Test seed 0
matches the earlier initialization and evaluation cohorts. Training draws are
shared across learners within a trajectory; they differ across environments as
different batch sizes consume different amounts of randomness.

## Learners

- **Transferred scheduled KL:** unchanged selection from the previous independent
  validation at fixed 20% real, without averaging:

  $$\lambda_n=11\left(1+\frac{n-1}{20}\right)^{0.6}-1.$$

- **Transferred constant KL:** unchanged lambda 30 from the same validation study.
- **Unfiltered arrivals:** ordinary ridge logistic regression on exactly the
  same current arrival batch; generates its own next synthetic labels.
- **Real-only oracle:** fits all initial and subsequently arriving real rows,
  using provenance solely for this evaluation reference.
- **Frozen initial:** retains the initial model without updates.

Both KL methods use mean arrival cross-entropy plus forward predictive KL to
their own previous model and the same fixed ridge. They call the existing
learner implementation, which receives no supply parameters or source masks.
There is no retuning to the new growing-mixture environment.

The prior fixed-ratio scheduled-KL curve is imported as an environment reference
through round 199, the endpoint of its saved 200-generation experiment. All
initial and first-arrival KL parameters match it exactly. A common-round-199
comparison is saved separately from the new final-round-200 results.

The unfiltered comparator is **arrival-only**, not the earlier full-history
baseline. A growing full archive is not fitted here; that is a different data
memory protocol with a much larger training set. Its theoretical real share is
shown only as a supply diagnostic. This study also does not hold processing
cost constant as batch size grows. A fixed-training-budget control and slower
dilution remain extensions described in the plan.

## Plots and verification

- Excess test cross-entropy, on linear and logarithmic scales, plus total CE.
- Prediction variance across training trajectories, after aligning random
  teacher directions; 1,024 common Gaussian inputs; ±1 jackknife SE.
- Conditional label variance $\mathbb E_X[p_n(X)(1-p_n(X))]$ by Gaussian
  quadrature, with the true conditional variance and ±1 SE across trajectories.
- Arrival sizes, arrival fractions, and the hypothetical archive fraction.

[Distribution-to-truth diagnostics](results/distribution/RESULTS.md) additionally
plot KL in both directions, total variation, squared Hellinger, Jensen–Shannon,
and excess Brier. They reconstruct the original held-out inputs from saved seeds
and use saved parameters only. True-to-model KL is exactly the existing excess
cross-entropy; model-to-true KL provides the other asymmetric direction. These
measure conditional prediction mismatch under the shared Gaussian input law.

Saved-fit audits regenerate every batch and each learner's own synthetic labels,
check original-objective stationarity, step KL, and row counts, and independently
check the real-only oracle. Unit tests verify counts, exact reduction to the old
simulator when synthetic growth is zero, deterministic shards, horizon prefixes,
and invariance to evaluation size.

```bash
python3 -m unittest classification.method2.growing.tests
python3 -m classification.method2.growing.run --workers 4 --resume
python3 -m classification.method2.growing.run --plot-only
python3 -m unittest classification.method2.growing.test_distribution
python3 -m classification.method2.growing.distribution
python3 -m classification.method2.growing.distribution --plot-only
```

The runner stores four resumable 50-trajectory shards per condition. Plotting
uses saved parameters and never retrains. Use a different `--out` directory for
a changed supply or experiment size; existing results are preserved.
