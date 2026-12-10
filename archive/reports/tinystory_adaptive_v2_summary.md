Evidence-adaptive anchor: paired one-generation probe

| Seed | Arm | Validation NLL | Test NLL | m_eq/N | Gain / fresh | KL to teacher (validation) |
|---|---|---:|---:|---:|---:|---:|

Pending tasks: [{'seed': 3100, 'arm': 'baseline'}, {'seed': 3100, 'arm': 'adaptive'}, {'seed': 3100, 'arm': 'uniform'}, {'seed': 3100, 'arm': 'shuffled'}, {'seed': 3100, 'arm': 'compute'}, {'seed': 3100, 'arm': 'copy'}]

Gate diagnostics:
- Seed 3100: mean weight 1.0000; 0 weakened groups; 0.0% of anchor tokens relaxed.
  Gate inactive: this run tests no selective relaxation. Do not interpret a tie as evidence against the hypothesis.
  Final-fit eligibility: False (requires at least 1% relaxation in one group).

| Group | Weight | Mixed gain: folds 0 / 1 | Estimated real gain: folds 0 / 1 |
|---|---:|---:|---:|
| 0 | 1.0000 | -0.00763 / -0.00859 | -0.00171 / -0.00388 |
| 1 | 1.0000 | -0.00388 / -0.00355 | -0.00107 / -0.00056 |
| 2 | 1.0000 | -0.00629 / -0.00619 | -0.00168 / -0.00183 |
| 3 | 1.0000 | -0.00383 / -0.00394 | -0.00065 / -0.00061 |
| 4 | 1.0000 | -0.00589 / -0.00548 | -0.00217 / -0.00148 |
| 5 | 1.0000 | -0.00429 / -0.00426 | -0.00160 / -0.00152 |
| 6 | 1.0000 | -0.00230 / -0.00218 | -0.00042 / -0.00045 |
| 7 | 1.0000 | -0.00543 / -0.00529 | -0.00134 / -0.00115 |
| 8 | 1.0000 | -0.00734 / -0.00728 | -0.00139 / -0.00128 |
| 9 | 1.0000 | -0.00393 / -0.00413 | 0.00009 / -0.00032 |
| 10 | 1.0000 | -0.00092 / -0.00108 | -0.00049 / -0.00090 |
| 11 | 1.0000 | -0.00353 / -0.00295 | -0.00145 / -0.00020 |
| 12 | 1.0000 | -0.00384 / -0.00317 | -0.00135 / 0.00004 |
| 13 | 1.0000 | -0.00251 / -0.00257 | -0.00053 / -0.00083 |
| 14 | 1.0000 | -0.00422 / -0.00391 | -0.00127 / -0.00075 |
| 15 | 1.0000 | -0.00593 / -0.00579 | -0.00182 / -0.00146 |

The compute arm matches or slightly exceeds pilot + final student/teacher training-token exposure, excluding extra reference sampling and gate feature extraction/scoring overhead. Copy resets Adam moments and uses CE weight zero. Pilot overhead is shared physically; include it when comparing methods.
