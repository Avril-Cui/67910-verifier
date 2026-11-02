"""One-column TinyStories baseline comparison with one shared bottom legend.

The committed summaries contain four measured methods: unregularized recursion,
fresh-only reset (three seeds), and constant and growing KL anchoring with both
fixes (two seeds each). All methods are shown through generation 6.

Bands retain the original +/-1 standard error convention. Effective-sample-size
bands map the cross-entropy endpoints through the saved plotting calibration;
they do not include uncertainty in the real-data learning curve. Central values
use the original summaries' full-precision effective sample sizes.

Run from any directory:
    python /path/to/writeup/commentary/alt_figures/fig_baselines_kl.py
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from style import (
    COLORS,
    STYLES,
    configure_style,
    meff_from_nll,
    save_panel,
)


HERE = Path(__file__).resolve().parent
DATA = HERE.parent  # summary JSONs shared with the original figure scripts
GENERATIONS = 6
COLUMN_WIDTH = 3.25
COLUMN_HEIGHT = 1.75
PAPER_LINEWIDTHS = {"constant": 1.8, "growing": 1.8, "unregularized": 1.2, "fresh": 1.2}


def _series(key, label, entry, source):
    """Normalize summary fields without changing reported measurements."""
    ce = np.asarray(entry["test_nll"], dtype=float)[: GENERATIONS + 1]
    se = np.asarray(entry.get("standard_error", entry.get("se")), dtype=float)[: len(ce)]
    meff = np.asarray(entry.get("measured_meff_over_N", entry.get("meff")), dtype=float)[: len(ce)]
    if ce.ndim != 1 or len(ce) != GENERATIONS + 1 or not np.isfinite(ce).all():
        raise ValueError(f"{source}: expected finite means for generations 0 through 6")
    if se.shape != ce.shape or not np.isfinite(se).all() or np.any(se < 0):
        raise ValueError(f"{source}: standard errors must match test_nll and be nonnegative")
    if meff.shape != ce.shape or not np.isfinite(meff).all():
        raise ValueError(f"{source}: saved effective sample sizes must match test_nll")
    return dict(key=key, label=label, ce=ce, se=se, meff=meff, source=source)


def load_series():
    overnight = json.loads((DATA / "summ.json").read_text())["overnight"]
    long = json.loads((DATA / "long_summary.json").read_text())["methods"]
    matching = [value for name, value in long.items() if "[kl5ctx2ep2]" in name]
    if len(matching) != 1:
        raise ValueError("long_summary.json must contain exactly one kl5ctx2ep2 method")
    growing = json.loads((DATA / "growing_summary.json").read_text())["methods"]
    growing_matching = [value for name, value in growing.items() if "[klgrowctx2ep2]" in name]
    if len(growing_matching) != 1:
        raise ValueError("growing_summary.json must contain exactly one klgrowctx2ep2 method")
    return [
        _series("unregularized", "Unregularized recursion", overnight["Mixed unregularized"], "summ.json"),
        _series("fresh", "Fresh-only reset", overnight["Fresh-only reset"], "summ.json"),
        _series("constant", r"Constant KL anchor, $\lambda=5$", matching[0], "long_summary.json"),
        _series("growing", "Growing KL anchor", growing_matching[0], "growing_summary.json"),
    ]


def plot_metric(ax, series, metric):
    """Draw the original measurements and intervals with shared visual styling."""
    for item in series:
        ce, se = item["ce"], item["se"]
        x = np.arange(len(ce))
        style = STYLES[item["key"]]
        y = ce if metric == "loss" else item["meff"]
        lo, hi = (
            (ce - se, ce + se) if metric == "loss"
            else (meff_from_nll(ce + se), meff_from_nll(ce - se))
        )
        ax.fill_between(x, lo, hi, color=style["color"], alpha=.18, linewidth=0)
        ax.plot(x, y, **style, linewidth=PAPER_LINEWIDTHS[item["key"]],
                label=item["label"], zorder=4 if item["key"] in ("constant", "growing") else 3)
    baseline = series[0]["ce"][0] if metric == "loss" else 1.0
    ax.axhline(baseline, color=COLORS["theory"], linewidth=.8,
               linestyle=(0, (5, 3)), zorder=2)
    ax.set(xlabel=r"Generation $n$", xlim=(0, GENERATIONS + .2), xticks=[0, 2, 4, 6])
    if metric == "loss":
        ax.set(title="Test loss", ylabel="Test NLL",
               ylim=(2.04, 2.43), yticks=[2.1, 2.2, 2.3, 2.4])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    else:
        ax.set(title="Effective samples", ylabel=r"$m_{\mathrm{eff}}/N$",
               ylim=(.55, 1.6), yticks=[.6, 1.0, 1.4])
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))


def legend_handles(series):
    # Lead with the proposed method, as in the user's reference figure.
    ordered = sorted(series, key=lambda item: {"constant": 0, "growing": 1, "unregularized": 2, "fresh": 3}[item["key"]])
    labels = {"constant": "Constant KL", "growing": "Growing KL",
              "unregularized": "Unregularized", "fresh": "Fresh-only"}
    handles = [Line2D([], [], **STYLES[item["key"]],
                      linewidth=PAPER_LINEWIDTHS[item["key"]], label=labels[item["key"]])
               for item in ordered]
    return handles


def column_figure(ncols, series):
    """Lay out at the final print width, rather than shrinking a larger image."""
    fig = plt.figure(figsize=(COLUMN_WIDTH, COLUMN_HEIGHT))
    if ncols == 2:
        boxes = ((.37, .51, 1.22, 1.03), (1.98, .51, 1.22, 1.03))
    else:
        boxes = ((.40, .51, 2.80, 1.03),)
    axes = []
    for left, bottom, width, height in boxes:
        ax = fig.add_axes([left / COLUMN_WIDTH, bottom / COLUMN_HEIGHT,
                           width / COLUMN_WIDTH, height / COLUMN_HEIGHT])
        ax.grid(axis="both")
        ax.tick_params(width=.6, length=2.5, pad=1.5)
        axes.append(ax)
    # Keep the original 7.5 pt legend text. Compact handles and spacing allow
    # all four method names in one row across the full column width.
    # The constant strength and growing schedule are specified in the caption.
    fig.legend(handles=legend_handles(series), loc="lower left", ncol=4,
               bbox_to_anchor=(.01, .025 / COLUMN_HEIGHT, .98, 0),
               mode="expand", borderaxespad=0,
               frameon=True, facecolor="white", edgecolor="#CCCCCC", framealpha=1,
               fontsize=7.5, handlelength=.9, handletextpad=.2, columnspacing=.4,
               labelspacing=.35, borderpad=.25)
    return fig, axes


def make_figures(output_dir=HERE / "output"):
    configure_style()
    series = load_series()
    metrics = (("loss", "lm_test_loss"), ("meff", "lm_baselines_meff"))

    # This entire figure is designed for \columnwidth (about 3.25 inches),
    # including its legend. Text therefore remains readable in two-column papers.
    with matplotlib.rc_context({"font.size": 8, "axes.labelsize": 7,
                                "axes.labelpad": 1.5,
                                "axes.titlesize": 8.5, "axes.titlepad": 4,
                                "xtick.labelsize": 7, "ytick.labelsize": 7,
                                "axes.linewidth": .6, "grid.linewidth": .5}):
        fig, axes = column_figure(2, series)
        for ax, (metric, _) in zip(axes, metrics):
            plot_metric(ax, series, metric)
        save_panel(fig, output_dir, "tinystories_baselines")

        for metric, stem in metrics:
            fig, axes = column_figure(1, series)
            plot_metric(axes[0], series, metric)
            save_panel(fig, output_dir, stem)
    return series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    args = parser.parse_args()
    make_figures(args.output_dir)
    print(f"Saved the complete baseline figure and two self-contained panels to {args.output_dir.resolve()}")
    print("Rendered four measured methods through generation 6, including the growing KL anchor.")


if __name__ == "__main__":
    main()
