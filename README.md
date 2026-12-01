# Fixed-budget recursive learning

Active experiments compare **fresh-only**, **mixed unregularized**, and
**Method 2: constant KL regularization to the previous model**.

Start with $N=200$ trusted real observations and fit generation 0. Each subsequent
mixed learner generates 160 observations from its own previous model and receives
40 fresh real observations, fitting exactly 200 rows. Later row origins and the
mixture ratio are hidden from learners. There is no historical training-data pool.
The fresh-only reference fits 200 new real observations every round without memory.

$$D_{n+1}=S_n\cup R_n,\qquad |S_n|+|R_n|=N.$$

## Layout

```text
logistic_regression/  Balanced and minority logistic experiments
gaussian/            Multivariate Gaussian density fitting, full covariance
kde/                 One-dimensional grid Gaussian KDE
  core.py            Baselines, simulator and Method 2 updates
  run.py             Independent validation and experiment entry point
  plotting.py        Figures and numerical summaries
  audit.py           Independent saved-data checks
  tests.py           Mathematical and protocol tests
  results/           Saved trajectories, metadata, CSVs and figures
histogram/           Histogram density lineage: a control for absorption loss (histogram/README.md)
language_model/      TinyStories GPT experiments (language_model/tinystory_v2/)
reports/             Markdown results (SUMMARY.md) and saved TinyStories summaries and figures
writeup/             final/ (final report, ICML 2026 template), two_pager/ (interim report), full/ (earlier full report)
figures/             Scripts that generate the figures in writeup/
_shared/             Configuration, serialization, runners and report helpers
```

Each experiment owns its code and results. Code and results not used by the report
(retired methods, the MNIST diffusion and WikiText experiments, exploratory warm-start
runs) were removed in the cleanup and are in the git tag `pre-cleanup`. [Read the combined results](reports/SUMMARY.md), then the
[logistic](reports/logistic_regression.md), [Gaussian](reports/gaussian.md), or
[KDE](reports/kde.md) report.

## Run

From the repository root, install `requirements.txt`. Redraw saved results without retraining:

```bash
python3 -m logistic_regression.run --plot-only
python3 -m gaussian.run --plot-only
python3 -m kde.run --plot-only
```

Run a new experiment into a new output directory, for example:

```bash
python3 -m logistic_regression.run --out /tmp/logistic-new
python3 -m gaussian.run --out /tmp/gaussian-new
python3 -m kde.run --out /tmp/kde-new
```

The parametric runners support `--resume` with configuration and source checks.
For migrated studies, the original training hash is retained and a separate
replay-verified migration record checks compatibility with the new layout.
KDE preserves existing results and requires a new output directory for retraining.
Default result reports go in `reports/`; custom runs write their own `reports/`
subdirectory under their output directory.

```bash
python3 -m unittest logistic_regression.tests gaussian.tests kde.tests -v
python3 -m logistic_regression.audit
python3 -m gaussian.audit
python3 -m kde.audit
python3 -m _shared.reporting
```

Saved studies use 100 recursive updates, 200 test trajectories and 30 separate
validation trajectories. Hyperparameters are selected without test feedback.
Gaussian and logistic fits use likelihood plus previous-model forward KL. KDE
uses an explicitly kernel-smoothed cross-entropy objective; its grid approximation
and different smoothing behavior are documented in [its protocol](kde/README.md).
Fresh-only is a memoryless finite-batch reference, not a universal lower bound.

## Language-model experiment

[TinyStories: ~9M-parameter GPT](language_model/tinystory_v2/README.md), N = 10,000 stories per generation, fresh
fraction 0.5, on MIT Engaging. From scratch, the KL anchor turns degradation into improvement and saturates at the
copy-loss ceiling of Prop. 3, predicted from a copy-only control. With a warm start and matched dropout masks the copy
step is exact, and the growing anchor reaches 3.44N effective samples at generation 20 (three seeds), still rising.
