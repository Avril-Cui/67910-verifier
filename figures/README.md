# Figures

Scripts that generate the figures in `writeup/`. Run from the repository root.
They read saved results only; nothing is refitted.

| Script | Output |
|---|---|
| `python3 figures/two_pager.py` | `writeup/two_pager/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf` |
| `python3 figures/warm_start.py` | `writeup/two_pager/fig_warm_eta.pdf` (and `.png`): Fig. 3 (b) with warm start |
| `python3 figures/full_tractable.py` | `writeup/full/baseline_fixed_budget.png`, `proposed_method_fixed_budget.png` |
| `python3 figures/full_tinystories.py` | `writeup/full/tinystories_results.pdf` |
| `python3 figures/alt/tractable.py` | `figures/alt/output/tractable_models.pdf` |
| `python3 figures/alt/lm.py` | `figures/alt/output/tinystories_diagnostics.pdf` |
| `python3 figures/alt/baselines.py` | `figures/alt/output/tinystories_baselines.pdf` |

Inputs: tractable-model trajectories under `logistic_regression/`, `gaussian/` and
`kde/`; TinyStories summaries in `figures/data/` (`summ.json`, `long_summary.json`,
`growing_summary.json`; `warm_fig3.json` for the warm-start run).

`alt/` holds alternative-style versions of the two-pager figures (sans-serif,
shared legends), sharing `alt/style.py`.
