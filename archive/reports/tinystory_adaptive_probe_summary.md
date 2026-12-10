Evidence-adaptive anchor: paired one-generation probe

| Seed | Arm | Validation NLL | Test NLL | m_eq/N | Gain / fresh | KL to teacher (validation) |
|---|---|---:|---:|---:|---:|---:|
| 3100 | baseline | 1.93225 | 1.92475 | 2.19651 | 0.26867 | 0.015344 |
| 3100 | adaptive | 1.93223 | 1.92476 | 2.19645 | 0.26854 | 0.015339 |
| 3100 | uniform | 1.93224 | 1.92478 | 2.19633 | 0.26830 | 0.015342 |
| 3100 | shuffled | 1.93230 | 1.92482 | 2.19605 | 0.26775 | 0.015341 |
| 3100 | compute | 1.93262 | 1.92525 | 2.19286 | 0.26136 | 0.017436 |
| 3100 | copy | 1.95195 | 1.94341 | 2.06198 | — | 0.000237 |

Pending tasks: []

Gate diagnostics:
- Seed 3100: mean weight 1.0000; 0 weakened groups; 0.0% of anchor tokens relaxed.
  Gate inactive: this run tests no selective relaxation. Do not interpret a tie as evidence against the hypothesis.

The compute arm matches or slightly exceeds pilot + final student/teacher training-token exposure, excluding gate feature extraction/scoring overhead. Copy resets Adam moments and uses CE weight zero. Pilot overhead is shared physically; include it when comparing methods.
