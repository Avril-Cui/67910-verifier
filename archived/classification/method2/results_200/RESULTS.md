# Replenishment extended to 200 generations

The original 50-generation tuning choices are held fixed. Only the main arrival-loss/previous-model KL variant is extended, together with the unregularized full-history and arrival-only fits, the online-gradient baseline, frozen initial model, and real-only oracle. There are 200 test trajectories per condition, with the same seeds and evaluation inputs as the original run. All four conditions retain lambda 10; nothing is retuned using the longer-horizon test results.

![Full trajectory](overview.png)

## Method 2 checkpoints

Mean ±1 SE of excess cross-entropy, nats per example; lower is better.

| Condition | Generation 50 | Generation 100 | Generation 150 | Generation 200 |
|---|---:|---:|---:|---:|
| Fixed / 50% | 0.00578 ± 0.00022 | 0.00393 ± 0.00014 | 0.00363 ± 0.00015 | 0.00366 ± 0.00015 |
| Fresh / 50% | 0.00561 ± 0.00021 | 0.00390 ± 0.00016 | 0.00329 ± 0.00013 | 0.00369 ± 0.00014 |
| Fixed / 10% | 0.00615 ± 0.00025 | 0.00410 ± 0.00017 | 0.00370 ± 0.00017 | 0.00360 ± 0.00015 |
| Fresh / 10% | 0.00597 ± 0.00024 | 0.00375 ± 0.00015 | 0.00369 ± 0.00016 | 0.00357 ± 0.00014 |

## Comparisons at generation 200

| Condition | Method 2 | Full history | Online gradient | Real-only oracle | Reduction vs full history |
|---|---:|---:|---:|---:|---:|
| Fixed / 50% | 0.00366 | 0.00457 | 0.00411 | 0.00040 | 20.0% |
| Fresh / 50% | 0.00369 | 0.00447 | 0.00412 | 0.00037 | 17.4% |
| Fixed / 10% | 0.00360 | 0.00459 | 0.00406 | 0.00040 | 21.5% |
| Fresh / 10% | 0.00357 | 0.00418 | 0.00420 | 0.00038 | 14.4% |

Paired differences below are Method 2 minus comparator, mean ± paired SE. Negative is better.

| Condition | Minus full history | Minus online gradient |
|---|---:|---:|
| Fixed / 50% | -0.000912 ± 0.000232 | -0.000454 ± 0.000073 |
| Fresh / 50% | -0.000775 ± 0.000226 | -0.000432 ± 0.000069 |
| Fixed / 10% | -0.000988 ± 0.000258 | -0.000455 ± 0.000102 |
| Fresh / 10% | -0.000604 ± 0.000212 | -0.000624 ± 0.000112 |

## Is improvement slowing?

Compare each trajectory’s mean loss over the final 50 generations with its mean over the preceding 50, then compute the mean and SE of these paired differences across independent trajectories. Negative means continued improvement. This avoids treating adjacent generations as independent replicates.

| Condition | Method 2 late-window change | Full-history late-window change | Online-gradient late-window change |
|---|---:|---:|---:|
| Fixed / 50% | -0.000132 ± 0.000132 | -0.000687 ± 0.000035 | +0.000093 ± 0.000151 |
| Fresh / 50% | +0.000021 ± 0.000119 | -0.000688 ± 0.000037 | +0.000064 ± 0.000139 |
| Fixed / 10% | -0.000258 ± 0.000136 | -0.000706 ± 0.000042 | +0.000079 ± 0.000142 |
| Fresh / 10% | -0.000035 ± 0.000131 | -0.000625 ± 0.000033 | +0.000047 ± 0.000147 |

![After the original horizon](after_generation_50.png)

A flatter late curve is consistent with a constant-strength online method approaching a finite-sample variance floor; these finite runs do not prove an asymptotic plateau or rule out later changes in ranking. Full-history training can continue to benefit from its growing sample. More generations also supply more fresh real observations in replenishment; improvement is not evidence that synthetic recursion alone creates information.

## Reproducibility and checks

- Original 50-generation files are unchanged. Every extended fitted trajectory and evaluation loss is checked against its saved first 50 generations. Per-case manifests report maximum prefix differences.
- Lambda is imported from the saved validation choice. The online gradient step stays at 0.1; no method receives origins or the mixture ratio.
- Saved trajectories, checkpoint means/SEs, paired comparisons, and late-window changes accompany this report. Run the shared Method 2 audit with `--out` pointing to this directory to reconstruct KL penalties.
- [Checkpoint data](summary.csv), [paired comparisons](paired_comparisons.csv), [late-window changes](late_trend.csv), and [verification](verification.json).
