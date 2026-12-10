# Figures

Scripts that generate the figures in `writeup/`. Run from the repository root.
They read saved results only; nothing is refitted.

The final report includes `fig_causes`, `fig_lm_causes`, `fig_eta`, `fig_lm_40`, `fig_histogram`, `fig_capacity` and
`fig_lm_sizes`. `final_lm_warm.py` and `final_lm_loss.py` print its Tables 5 and 6. `final_report.py`, `two_pager.py` and
`data/` are kept because `writeup/presentation/export_data.py` imports them. Scripts for figures that are not in the
final report are in `archive/figures/`.

| Script | Output |
|---|---|
| `python3 figures/final_eta.py` | `writeup/final/fig_eta.pdf` (and `.png`): m_eff/N and efficiency η_n over 300 generations for the Gaussian and logistic regression, against the exact-copy theory |
| `python3 figures/final_report.py` | `writeup/final/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf`. `fig_tractable.pdf` shows 300 generations with the growing anchor for logistic regression and the Gaussian, from each family's `results_growing/` (the final paper leaves KDE out); the three TinyStories figures use the 12-generation from-scratch runs (`reports/tinystory_scratch12_summary.json`). Add `--tractable-only` or `--lm-only` to redraw one group |
| `python3 figures/final_lm_warm.py` | `writeup/final/fig_lm_warm.pdf` (and `.png`): warm-start runs with matched masks against the eval-mode teacher, no anchor and from scratch |
| `python3 figures/final_lm_40.py` | `writeup/final/fig_lm_40.pdf` (and `.png`): the matched-mask learner over 40 generations (`reports/tinystory_warm40_summary.json`, seed 3100): m_eff/N and efficiency against the exact-copy theory and the square-root law fitted on generations 0-20. Past 4N (generation 29 on) the loss is converted with the 8N curve in `reports/tinystory_sweepx_curve.json` |
| `python3 figures/final_lm_causes.py` | `writeup/final/fig_lm_causes.pdf` (and `.png`), the figure of Section 8: m_eff/N by generation on TinyStories. (a) Copy-only controls: from scratch, warm start with the standard teacher, warm start with matched masks. and one copy-only step from eight models of the from-scratch learner, on that learner's own batch with the cross-entropy off (the matched control, `reports/tinystory_copymixKK_summary.json`; the script also prints the same step on the teacher's samples only, `copystepKK`, for the appendix table). (b) The anchored learners over 20 generations, with the paper's recursion driven by the matched control's copy loss and its ceiling. (c) The matched-mask learner over 40 generations between 1 + n f² and the averaging-only learner, with sqrt(1 + 2 n f²). Reads `reports/tinystory_{scratch12,growing20,control20,evalmode20,warmmatch,warmmatch2,warmmatch3,warm40}_summary.json` and `reports/tinystory_sweepx_curve.json` |
| `python3 figures/final_lm_sizes.py` | `writeup/final/fig_lm_sizes.pdf` (and `.png`): the matched-mask learner and its copy-only control over 15 generations at four model sizes (0.66M, 4.34M, 8.55M, 24.6M parameters), each read on the learning curve of its own size and divided by its generation-0 value (`reports/tinystory_{small15,small15exact,size4m1,warmmatch,warmmatch2,warmmatch3,big}_summary.json`, `reports/tinystory_bigsweep_curve.json`) |
| `python3 figures/final_causes.py` | `writeup/final/fig_causes.pdf` (and `.png`), the figure of Section 7: each cause in isolation, m_eff/N by generation. (a) Trust: the Gaussian with no anchor, the constant anchor and the growing anchor (`gaussian/results_growing/`). (b) Copy loss: the same Gaussian with an injected copy error (`gaussian/results_copy/summary.json`, written by `python3 -m gaussian.copy_loss`). (c) Absorption loss: the histogram lineage (`histogram/results/summary.json`) |
| `python3 figures/final_histogram.py` | `writeup/final/fig_histogram.pdf` (and `.png`): absorption loss in a histogram lineage (`histogram/results/summary.json`, written by `python3 -m histogram.simulate`): m_eff/N and efficiency over 200 generations at f = 0.5 for a resolution fixed at the best value for one batch (with the paper's prediction and ceiling), a resolution that grows with the evidence, and a fixed finer resolution, against the exact-copy theory |
| `python3 figures/final_capacity.py` | `writeup/final/fig_capacity.pdf` (and `.png`): absorption loss with a capacity dial, least-squares regression on the first k features (`regression/results/summary.json`, written by `python3 -m regression.simulate`): m_eff/N over 200 generations for six fixed capacities and one that grows with the evidence, each with the paper's prediction (nothing fitted), and m_eff/N against the capacity at four generations |
| `python3 figures/final_lm_loss.py` | `writeup/final/fig_lm_loss.pdf` (and `.png`): test cross-entropy by generation for the learners and copy-only controls of `fig_lm_warm`; prints the values of the appendix table |
| `python3 figures/two_pager.py` | `writeup/two_pager/fig_tractable.pdf`, `fig_lm.pdf`, `fig_lm_baselines.pdf`, `fig_growing_measured.pdf` |

Inputs: tractable-model trajectories under `logistic_regression/`, `gaussian/` and
`kde/` (the 300-generation runs in each family's `results_growing/`, written by its
`growing_simulate.py`, and the Gaussian efficiency run in `gaussian/results_eta/`, written by
`gaussian/eta_simulate.py`); TinyStories summaries in `figures/data/` (`summ.json`,
`long_summary.json`, `growing_summary.json`) and `reports/`.
