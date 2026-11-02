"""Plot saved tractable-model results in the reference figure's visual style.

Run from any directory::

    python3 writeup/commentary/alt_figures/fig_tractable.py [repository_root]

The main export, tractable_models, combines all three panels with one shared
legend below the row. Individual panels include one bottom legend each.
No panel letters are embedded; LaTeX can supply them. Bands remain mean +/-1 SE
across the saved trajectories, with the original per-model axis ranges.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from style import (
    STYLES,
    LINEWIDTHS,
    configure_style,
    new_figure,
    new_panel,
    add_shared_legend,
    save_panel,
)

HERE = Path(__file__).resolve().parent
REPOSITORY_ROOT = HERE.parents[2]
# These runs reproduce the supplied figure's selected strengths 10, 20, 30.
# The older gaussian/results run instead selects 10 and has no growing anchor.
CASES = (
    ("logistic_regression/results_lambda_grid5/balanced", "excess_ce", "tractable_logistic", "Logistic regression"),
    ("gaussian/results_lambda_grid5", "excess_nll", "tractable_gaussian", "Gaussian density (5D)"),
    ("kde/results", "grid_kl", "tractable_kde", "KDE (1D bimodal)"),
)
METHODS = (
    ("method2", "constant", "Constant KL"),
    ("mixed_unregularized", "unregularized", "Unregularized"),
    ("fresh_only", "fresh", "Fresh-only"),
    ("method2_growing", "growing", "Growing KL"),
)


def load_case(root: Path, case):
    """Load and summarize saved trajectories without smoothing or refitting."""
    relative_path, metric, stem, title = case
    source = root / relative_path
    run = json.loads((source / "run.json").read_text())
    series = []
    with np.load(source / "trajectories.npz") as trajectories:
        for method, style_key, label in METHODS:
            key = f"{method}__{metric}"
            if key not in trajectories:
                if method == "method2_growing" and metric != "excess_nll":
                    continue
                raise KeyError(f"Required trajectory {key} missing from {source}")
            values = trajectories[key]
            if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] != 101:
                raise ValueError(f"Expected >=2 trajectories over generations 0..100: {key}")
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite values in {source}: {key}")
            series.append({
                "style": style_key, "label": label, "count": values.shape[0],
                "mean": values.mean(axis=0),
                "se": values.std(axis=0, ddof=1) / np.sqrt(values.shape[0]),
            })
    return dict(case=case, strength=run["strength"], series=series)


def draw_case(ax, data, *, ylabel=True):
    """Draw one panel, retaining the original source's data-dependent range."""
    _, metric, _, title = data["case"]
    for item in data["series"]:
        mean, se, key = item["mean"], item["se"], item["style"]
        generations = np.arange(len(mean))
        ax.fill_between(generations, mean - se, mean + se,
                        color=STYLES[key]["color"], alpha=0.16, linewidth=0,
                        zorder=1)
        ax.plot(generations, mean, **STYLES[key], linewidth=LINEWIDTHS[key],
                label=item["label"], zorder=4 if key == "constant" else 3)
    ax.set(xlabel=r"Generation $n$", title=title, xlim=(0, 100),
           xticks=[0, 25, 50, 75, 100])
    if ylabel:
        ax.set_ylabel("KL divergence (nats)")
    # Exactly the original convention: upper bound autoscales to all data and
    # SE bands, while the lower bound is zero. No common y range is imposed.
    ax.set_ylim(bottom=0)
    ax.set_yticks([0.00, 0.02, 0.04] if metric == "excess_ce" else
                 ([0.00, 0.05, 0.10, 0.15] if metric == "excess_nll" else [0.00, 0.05, 0.10]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def legend_handles(cases):
    """List each method once, including growing KL when available."""
    available = {item["style"] for data in cases for item in data["series"]}
    return [Line2D([], [], **STYLES[key], linewidth=LINEWIDTHS[key], label=label)
            for _, key, label in METHODS if key in available]


def plot_panels(root: Path, output_dir: Path) -> None:
    """Export one complete multi-panel graph and self-contained single panels."""
    configure_style()
    cases = [load_case(root, case) for case in CASES]
    fig, axes = new_figure(3)
    for i, (ax, data) in enumerate(zip(axes, cases)):
        draw_case(ax, data, ylabel=(i == 0))
    add_shared_legend(fig, legend_handles(cases), ncol=4, fontsize=7.5,
                      full_width=True, horizontal_padding=0.10)
    save_panel(fig, output_dir, "tractable_models")

    for data in cases:
        fig, ax = new_panel()
        draw_case(ax, data)
        add_shared_legend(fig, legend_handles([data]), ncol=2, fontsize=8)
        relative_path, _, stem, _ = data["case"]
        save_panel(fig, output_dir, stem)
        counts = sorted({item["count"] for item in data["series"]})
        print(f"{stem}: {relative_path}; lambda={data['strength']:g}; "
              f"trajectories per method={counts}; mean +/- 1 SE")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=REPOSITORY_ROOT,
                        help="Repository root containing saved trajectories (default: this repository).")
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    plot_panels(args.root.resolve(), args.output_dir.resolve())


if __name__ == "__main__":
    main()
