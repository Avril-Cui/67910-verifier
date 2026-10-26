# Moving-reference replenishment: results

**Outcome: no tested moving-reference policy improves on unfiltered training at its independently chosen threshold.** EMA reduces a small frozen-reference penalty in one condition, but is worse in the fresh-input minority condition. The gated policy mostly leaves selection unchanged. These results concern this logistic experiment, not a general impossibility result.

50 generations, 200 test trajectories per condition, 30 independent tuning trajectories per threshold. All selectors filter arrivals only and protect accepted history. Each starts from 160 fitted examples; the gated policy uses a reserved 40-example trusted holdout. The full-budget unfiltered control fits all 200 initial examples. The 20% real arrival fraction is hidden from the algorithms.

![Learning curves](results/overview.png)

## Final excess cross-entropy

Entries are mean ±1 SE, in nats per example. Lower is better.

| Inputs / prevalence | Unfiltered, 200 fit | Unfiltered, 160 fit | KL frozen | KL EMA | KL gated EMA | Real oracle |
|---|---:|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.00780 ± 0.00033 | 0.00887 ± 0.00035 | 0.00900 ± 0.00036 | 0.00887 ± 0.00035 | 0.00898 ± 0.00035 | 0.00132 ± 0.00005 |
| Fresh / 50% | 0.00758 ± 0.00032 | 0.00861 ± 0.00035 | 0.00861 ± 0.00035 | 0.00861 ± 0.00035 | 0.00861 ± 0.00035 | 0.00146 ± 0.00006 |
| Fixed / 10% | 0.00781 ± 0.00037 | 0.00894 ± 0.00038 | 0.00894 ± 0.00038 | 0.00894 ± 0.00038 | 0.00894 ± 0.00038 | 0.00152 ± 0.00007 |
| Fresh / 10% | 0.00705 ± 0.00029 | 0.00819 ± 0.00032 | 0.00819 ± 0.00032 | 0.00882 ± 0.00036 | 0.00819 ± 0.00032 | 0.00147 ± 0.00006 |

## What changed and what did not

- At the selected settings, each filter admits at least 99.89% of arrivals on average. In fresh balanced and fixed minority settings all three filters reproduce the split-data unfiltered trajectories exactly.
- In fixed balanced data, EMA reduces final loss relative to frozen-reference selection by 0.00013664 nats (paired SE 0.00005585), but differs from unfiltered by only +0.00000056 (paired SE 0.00000056). It mostly removes the penalty from filtering.
- In fresh minority data, EMA increases final loss relative to split-data unfiltered training by 0.00063495 nats (paired SE 0.00021924), and relative to matched random discard by 0.00065199 (paired SE 0.00021975). Its admission rate is 99.8926%; real admission is 99.8686%, versus 99.8985% synthetic admission. Small early selection differences can persist through recursive feedback.
- Gated reference updates occur on 0.286% of rounds in fixed balanced data and 0.796% in the other conditions. A reference update does not imply that the following batch will require filtering. The gated learner matches unfiltered training exactly in three conditions and is slightly worse in fixed balanced data (+0.00011534 nats; paired SE 0.00005110).
- Using all 200 initial labels for unfiltered fitting has lower final mean loss in every condition than reserving 40 labels for the tested gate. The holdout is not free information. This does not prove that every alternative holdout allocation or promotion rule would fail.
- The threshold sweeps are tuning results only. Tighter bounds activate more selection but do not win tuning here. We did not choose a new threshold after observing test results.

## Interpretation and limits

Moving the reference reduces the restriction to the initial model, but it does not by itself identify which incoming observations improve true risk. The probability EMA can track recursive bias as well as genuine corrections. The gate adds a quality signal, but the tested 40-label holdout and conservative paired check rarely promote a reference; they do not produce better admissions here. Repeated adaptive use of that holdout has no sequential generalization guarantee.

Growing protected history also makes any one arrival batch contribute a smaller fraction of the fitted objective. Consequently, a batch may pass the combined-model KL constraint even when its labels provide little useful new information. This mechanism deserves a separate batch-size/history-size sensitivity study; it is not established as the unique cause by these runs.

The experiment changes both selection scope and reference handling relative to the original whole-pool study. Frozen/EMA/gated comparisons within this experiment isolate the reference choice at the same split and history protocol; comparing directly against old whole-pool curves would conflate changes. Thresholds are tuned separately, so policy comparisons describe the selected procedures, not every common-threshold effect.

## Artifacts and verification

- [Protocol, formulas, limitations, and reproduction](README.md).
- [Matched random comparisons](results/matched_controls.png), [admissions and reference updates](results/diagnostics.png), [entropy and Brier score](results/probabilities.png).
- [Final means and SEs](results/summary.csv), [paired differences](results/paired_comparisons.csv).
- Per-condition folders contain the independent threshold sweep, configuration, curves, and trajectories. Use `classification.dynamic.storage.load(path)` to reconstruct losslessly stored reference events.
- Five new tests and all eight existing classification tests pass. Saved-data audits verify history preservation, count matching, empirical KL feasibility, and reconstruct promotion decisions from the actual reserved validation labels. No test feedback or row provenance enters either decision.
- [Saved verification report](results/verification.json). Run `python3 -m classification.dynamic.audit` to repeat it.
