# Fixed-budget recursive learning

Active experiments compare **fresh-only**, **mixed unregularized**, and
**Method 2: constant KL regularization to the previous model**.

The [MNIST diffusion experiment](diffusion/README.md) adds an unconditional DDPM
with a required generation-0 validation gate before recursive training.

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
reports/             Markdown results, including SUMMARY.md
writeup/             two_pager/ (interim report), full/ (full report), final/ (ICML 2026 template, empty)
figures/             Scripts that generate every figure in writeup/, plus alternative-style figures in alt/
method3/             Reserved; previous implementation preserved in archived/
_shared/             Configuration, serialization, runners and report helpers
archived/            Retired methods, old settings and original source snapshots
```

Each active experiment owns its code and results. Active code has no dependency
on archived modules. [Read the combined results](reports/SUMMARY.md), then the
[logistic](reports/logistic_regression.md), [Gaussian](reports/gaussian.md), or
[KDE](reports/kde.md) report.

## Run

From the repository root, install `requirements.txt` for all experiments,
including MNIST diffusion. Redraw saved results without retraining:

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

[Method 3 status](method3/README.md) · [Archive index](archived/README.md).

## Language-model experiment

[TinyStories: ~9M GPT from scratch](language_model/tinystory/README.md) is the
active pilot: 100,000 stories per generation, 40% fresh / 60% recursive arrivals,
eight updates, fixed KL coefficient 0.5, and one paired seed. References include
fresh-only reset, real-only continual, cumulative real, and frozen generation 0.
Preparation and training run on Engaging with resumable GPU jobs.

The previous [OPT-125M on WikiText-103](language_model/wiki_text/README.md)
implementation is preserved under `language_model/wiki_text/`. Its completed
12-update results are in `reports/language_model_12gen_final.png` and
`reports/language_model_overnight12_summary.json`.
