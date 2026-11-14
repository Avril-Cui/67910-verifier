# Figures

Scripts that generate the figures in `writeup/`. Run from the repository root.
They read saved results only; nothing is refitted.

| Script | Output |
|---|---|
| `python3 figures/final_gaussian_eta.py` | `writeup/final/fig_gaussian_eta.pdf` (and `.png`): Gaussian m_eff/N and efficiency η_n over 300 generations, against the exact-copy theory |
| `python3 figures/final_lm_warm.py` | `writeup/final/fig_lm_warm.pdf` (and `.png`): TinyStories growing anchor with warm start and matched masks (3 seeds) against the eval-mode teacher, from scratch and theory; copy-only controls |
| `python3 figures/final_report.py` | `writeup/final/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf`: the two-pager figures with the final report's proposition and equation numbers |
| `python3 figures/two_pager.py` | `writeup/two_pager/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf` |
| `python3 figures/full_tractable.py` | `writeup/full/baseline_fixed_budget.png`, `proposed_method_fixed_budget.png` |
| `python3 figures/full_tinystories.py` | `writeup/full/tinystories_results.pdf` |

Inputs: tractable-model trajectories under `logistic_regression/`, `gaussian/` and
`kde/` (the Gaussian efficiency run in `gaussian/results_eta/`, written by
`gaussian/eta_simulate.py`); TinyStories summaries in `figures/data/` (`summ.json`,
`long_summary.json`, `growing_summary.json`) and `reports/`.
