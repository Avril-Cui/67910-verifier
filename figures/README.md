# Figures

Scripts that generate the figures in `writeup/`. Run from the repository root.
They read saved results only; nothing is refitted.

| Script | Output |
|---|---|
| `python3 figures/final_eta.py` | `writeup/final/fig_eta.pdf` (and `.png`): m_eff/N and efficiency η_n over 300 generations for the Gaussian and logistic regression, against the exact-copy theory |
| `python3 figures/final_report.py` | `writeup/final/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf`. `fig_tractable.pdf` shows 300 generations with the growing anchor for logistic regression and the Gaussian, from each family's `results_growing/` (the final paper leaves KDE out); the three TinyStories figures use the 12-generation from-scratch runs (`reports/tinystory_scratch12_summary.json`). Add `--tractable-only` or `--lm-only` to redraw one group |
| `python3 figures/final_lm_warm.py` | `writeup/final/fig_lm_warm.pdf` (and `.png`): warm-start runs with matched masks against the eval-mode teacher, no anchor and from scratch |
| `python3 figures/final_lm_loss.py` | `writeup/final/fig_lm_loss.pdf` (and `.png`): test cross-entropy by generation for the learners and copy-only controls of `fig_lm_warm`; prints the values of the appendix table |
| `python3 figures/two_pager.py` | `writeup/two_pager/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf` |
| `python3 figures/full_tractable.py` | `writeup/full/baseline_fixed_budget.png`, `proposed_method_fixed_budget.png` |
| `python3 figures/full_tinystories.py` | `writeup/full/tinystories_results.pdf` |

Inputs: tractable-model trajectories under `logistic_regression/`, `gaussian/` and
`kde/` (the 300-generation runs in each family's `results_growing/`, written by its
`growing_simulate.py`, and the Gaussian efficiency run in `gaussian/results_eta/`, written by
`gaussian/eta_simulate.py`); TinyStories summaries in `figures/data/` (`summ.json`,
`long_summary.json`, `growing_summary.json`) and `reports/`.
