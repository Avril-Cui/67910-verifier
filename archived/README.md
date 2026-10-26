# Retired experiments and original source

This directory preserves older work; it is not imported by active experiments.
The repository root now contains the independently runnable logistic, Gaussian
and KDE packages. [Current combined results](../reports/SUMMARY.md).

| Location | Preserved material |
|---|---|
| `week2/method1/` | Previous-model KL batch selection, strict/capped and fixed-cardinality attempts |
| `method1_new/` | Whole-pool provenance-blind linear Method 1 |
| `classification/results/` | Original logistic Method 1 results |
| `classification/dynamic/` | Moving-reference selection experiments |
| `classification/gradient/` | Cross-fitted selection and gradient controls under old settings |
| `classification/method2/` | Earlier KL settings, scheduled KL, growing pools and long-horizon runs |
| `week2/method2/results/` | 400-arrival/200-row subsampling study |
| `week2/archive/` | Previous archive, full comparisons and negative results |
| `linear/`, `util/`, `tests/`, root runners | Original linear simulator and its dependencies |
| `results/`, `docs/`, `README_original.md` | Original linear figures, protocols and repository guide |
| `results/method3/`, `run_method3.py` | Preserved Method 3 implementation and evidence |
| `week_1/` | Empty historical placeholder |

An experiment being archived does not imply that every method in it failed.
Some positive gradient/scheduled-KL results used protocols that are now superseded.

## Active-study relocation

`week2/method2/fixed_budget/` retains the original implementation and original
JSON metadata as a source snapshot. Its active numerical arrays and figures moved
to `../logistic_regression/results/`, `../gaussian/results/` and `../kde/results/`.
Original combined CSVs/reports remain here; current model-specific reports live
in `../reports/`. Consequently historical links to moved active arrays/figures
may no longer resolve inside this snapshot; use the current reports.

`MIGRATION.json` records original checksums for every active-study file before
relocation. Each active result folder has a migration record listing unchanged
raw-array hashes and the original training hash. The new layout was checked
against the original implementations without retuning or changing trajectories.

For historical commands, run from this directory to restore their original
module-search root, for example `cd archived` then `python3 run_method3.py --help`.
Historical snapshots are retained for reference and are not advertised as the
current experiment entry points. No archive content was deleted in this migration.
