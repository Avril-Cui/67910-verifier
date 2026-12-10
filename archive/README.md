# Archive

Code and results that the final report (`writeup/final/main.tex`) does not use. Nothing here is needed to reproduce a
figure, a table or a number of the report. Every item keeps the path it had at the repository root, so
`archive/kde/` was `kde/` and `archive/reports/SUMMARY.md` was `reports/SUMMARY.md`. To run something again, move it
back to that path; the last commit before the move is `d5c00f4`.

The README of every folder is here too, at the folder's path: `archive/histogram/README.md` describes `histogram/`,
`archive/language_model/tinystory_v2/README.md` the language-model runs, and so on. The repository root keeps one README.

| Folder | What it is |
|---|---|
| `kde/` | The kernel-density family of the first study; the final report leaves it out |
| `gaussian/`, `logistic_regression/` | The first 100-generation study (`results/`), the minority case, the dose-response and sampling-bias runs |
| `histogram/` | Lineages whose resolution grows at nine rates (`rates.py`), with their tests |
| `ngram/` | N-gram lineages on TinyStories |
| `absorption/`, `curve_fitting/` | A screening battery of regression learners and a curve-fitting toy for absorption loss |
| `language_model/` | The adaptive anchor, the count memory, the pre-registered ESS tests and probes, their tests, and configurations of runs that the report does not use or that longer runs replaced |
| `reports/` | Summaries of those runs, the automatic plots of every run, the write-ups of the first study, and internal notes |
| `figures/` | Scripts for figures that are not in the final report |
| `writeup/` | Earlier reports (`two_pager/`, `full/`), earlier drafts of the final report (`final_prev/`, `final_ess/`) and two figures that it does not include |

Some scripts that stay at the root still name archived runs: `language_model/tinystory_v2/engaging/from_mac.sh` and
`remote.sh` can launch them, and `language_model/tinystory_v2/README.md` describes them.
