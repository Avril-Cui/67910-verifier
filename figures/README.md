# Figures

Scripts that generate the figures in `writeup/`. Run from the repository root.
They read saved results only; nothing is refitted.

| Script | Output |
|---|---|
| `python3 figures/final_gaussian_eta.py` | `writeup/final/fig_gaussian_eta.pdf` (and `.png`): Gaussian m_eff/N and efficiency η_n over 300 generations, against the exact-copy theory |
| `python3 figures/final_report.py` | `writeup/final/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf`. The three TinyStories figures use the 12-generation from-scratch runs (`reports/tinystory_scratch12_summary.json`); add `--lm-only` to redraw only those, or `--tractable-only` for `fig_tractable.pdf` (growing anchor for logistic regression and KDE from `results_growing/`) |
| `python3 figures/final_lm_warm.py` | `writeup/final/fig_lm_warm.pdf` (and `.png`): warm-start runs with matched masks against the eval-mode teacher, no anchor and from scratch |
| `python3 figures/two_pager.py` | `writeup/two_pager/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf` |
| `python3 figures/full_tractable.py` | `writeup/full/baseline_fixed_budget.png`, `proposed_method_fixed_budget.png` |
| `python3 figures/full_tinystories.py` | `writeup/full/tinystories_results.pdf` |

Inputs: tractable-model trajectories under `logistic_regression/`, `gaussian/` and
`kde/` (the Gaussian efficiency run in `gaussian/results_eta/`, written by
`gaussian/eta_simulate.py`); TinyStories summaries in `figures/data/` (`summ.json`,
`long_summary.json`, `growing_summary.json`) and `reports/`.
