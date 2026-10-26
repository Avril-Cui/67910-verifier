# Logistic Method 1: saved results

Default study: 50 generations; 200 test and 50 independent validation trajectories; five Gaussian features; initial/arrival batch sizes 200. Replenishment arrivals are 20% fresh real and 80% synthetic. Thresholds are chosen on clean validation labels, never test data.

The primary metric below is population **excess cross-entropy**, estimated on 4,096 independent test contexts per trajectory, in nats per example. Lower is better. Filter entries show mean ±1 SE; all exact figures and paired comparisons are saved as CSV.

[Fixed-input overview](results/overview_fixed.png) · [Fresh-input overview](results/overview_fresh.png) · [Fixed-input baselines only](results/baselines_fixed.png) · [Fresh-input baselines only](results/baselines_fresh.png)

| Inputs / positive prevalence | Regime | Unfiltered | Random→fixed | Random→capped | Method 1 fixed | Method 1 capped | Frozen initial | Real oracle |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed / 50% | replace | 2.08919 | 2.38967 | 2.37882 | 0.04302 ± 0.00168 | 0.04383 ± 0.00167 | 0.01701 | 0.01701 |
| Fixed / 50% | accumulate | 0.02897 | 0.02790 | 0.02901 | 0.02286 ± 0.00106 | 0.02355 ± 0.00114 | 0.01701 | 0.01701 |
| Fixed / 50% | replenish | 0.00810 | 0.00810 | 0.00810 | 0.00811 ± 0.00037 | 0.00811 ± 0.00037 | 0.01701 | 0.00145 |
| Fixed / 10% | replace | 1.02857 | 1.19836 | 1.28533 | 0.10969 ± 0.00396 | 0.10983 ± 0.00397 | 0.01881 | 0.01881 |
| Fixed / 10% | accumulate | 0.02976 | 0.02972 | 0.02964 | 0.02900 ± 0.00136 | 0.02505 ± 0.00118 | 0.01881 | 0.01881 |
| Fixed / 10% | replenish | 0.00804 | 0.00804 | 0.00804 | 0.00804 ± 0.00035 | 0.00804 ± 0.00035 | 0.01881 | 0.00158 |
| Fresh / 50% | replace | 2.22774 | 2.51317 | 2.46346 | 0.04308 ± 0.00168 | 0.04364 ± 0.00173 | 0.01701 | 0.01701 |
| Fresh / 50% | accumulate | 0.02803 | 0.02777 | 0.02820 | 0.02281 ± 0.00109 | 0.02290 ± 0.00109 | 0.01701 | 0.01701 |
| Fresh / 50% | replenish | 0.00752 | 0.00752 | 0.00752 | 0.00766 ± 0.00034 | 0.00766 ± 0.00034 | 0.01701 | 0.00141 |
| Fresh / 10% | replace | 0.95305 | 1.12365 | 1.17286 | 0.10829 ± 0.00392 | 0.10830 ± 0.00392 | 0.01881 | 0.01881 |
| Fresh / 10% | accumulate | 0.02761 | 0.02764 | 0.02810 | 0.02733 ± 0.00122 | 0.02399 ± 0.00108 | 0.01881 | 0.01881 |
| Fresh / 10% | replenish | 0.00716 | 0.00716 | 0.00716 | 0.00716 ± 0.00029 | 0.00716 ± 0.00029 | 0.01881 | 0.00140 |

## Findings

1. **Replacement:** both filters substantially reduce degradation relative to unfiltered and count-matched random training. Keeping the initial model frozen still has lower mean loss: these gains demonstrate protection, not creation of new information.

2. **Accumulation:** improvements are smaller. Capped selection is more helpful than fixed selection in the minority-class cases, where it can use a tighter base threshold with fewer skipped updates. This does not establish universal superiority.

3. **Replenishment:** no demonstrated improvement beyond unfiltered training. The minority-class settings choose a loose threshold and produce identical filter/unfiltered trajectories. The balanced differences are small: for fresh inputs, filter-minus-unfiltered loss is 0.000138 nats with paired SE 0.000147. The filter does not close the gap to the pooled-real oracle.

4. **Probability quality:** balanced fixed-input replacement reduces unfiltered accuracy to 63.7% and predictive entropy to 0.126 nats; Method 1 fixed has 72.3% accuracy and entropy 0.444, compared with frozen accuracy 72.5% and entropy 0.513. Minority-class preservation is incomplete: the corresponding filter predicts a mean positive probability of about 6.5% against a 10% population target.

## Skips, caps, and verification

All chosen settings meet the **validation** skip criterion. It does not guarantee the same test rate: fixed-input balanced accumulation skips 7.06% of test updates despite a validation rate of 4.7%. Its capped variant skips 0.12%. Balanced fixed-input replacement skips 3.10% with fixed selection and 0.092% with capped selection. The matching random control skips exactly the same updates.

The saved-results audit verifies 233,271 accepted filter updates and 1,929 matched skipped updates across four conditions and three regimes. Every accepted fit satisfies its recorded empirical KL threshold and cap; skipped models remain unchanged. This checks compliance on the finite reference inputs, not an unconditional guarantee of true-distribution preservation.

Eight numerical/protocol tests pass, including literal stacked-data recursion, finite all-one-class fitting, fractional deletion influence, matched skips/counts, held-out-data independence, and all-real/no-fresh-real endpoints. On one small exact-deletion diagnostic, influence ranks have Spearman correlation 0.990; the best proposed row differs from the exact best and has a 0.00110-nat KL gap. The search is deliberately reported as approximate.

## Interpretation

The same frozen-reference limitation seen in the linear experiment persists: bounding movement from the initial model limits recursive damage, but does not identify which hidden-origin rows provide useful new real information. The current evidence does not meet the plan’s replenishment success criterion; softmax/language-model transfer remains a conditional next stage rather than a claimed completed validation of this mechanism.

See [implementation and reproduction](IMPLEMENTATION.md) and [theory notes](THEORY.md). The theory notes derive the influence formula and a conditional accepted-KL drift bound; they do not claim a complete finite-sample recursive theorem. The common small ridge also affects population updates and is documented explicitly.

The separate [moving-reference replenishment experiment](dynamic/RESULTS.md)
compares arrivals-only selection with frozen, averaged, and validation-gated
references, including the cost of reserving an initial trusted holdout. It does
not replace these original results.

The subsequent [gradient-directed selection study](gradient/RESULTS.md) finds
better final loss than matched random discard, but no improvement over
unfiltered training. A separate all-arrival gradient-step baseline improves
final excess cross-entropy by 18–31% in the tested replenishment conditions.

The [Method 2 study](method2/RESULTS.md) tests KL-regularized logistic loss rather
than filtering. Current-arrival loss with a previous-model KL reference lowers
final replenishment excess cross-entropy by 16–26% versus unregularized full-history
refitting in the tested settings, while remaining slightly worse in mean than the
earlier online-gradient baseline. The fixed-initial reference retains its bias.

In the [200-generation follow-up](method2/LONG_HORIZON.md), that Method 2 variant
improves further and then approaches a plateau. It has lower mean loss than both
full-history refitting and the online-gradient baseline at generation 200; the
lambda choices remain fixed from the original 50-generation validation.

