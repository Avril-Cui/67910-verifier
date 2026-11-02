"""TinyStories diagnostics in the shared visual style with original legend labels.

Exports title-free individual panels for LaTeX subcaptions. The effective-sample-
size panel uses short labels beside its curve endpoints; the other two retain
the original concise legend wording. Saved measurements and original ranges are kept.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np

from style import COLORS, configure_style, save_panel

HERE = Path(__file__).resolve().parent
DATA = HERE.parent  # summary JSONs shared with the original figure scripts
FRESH_FRACTION = 0.5
CONTROLS = (
    ("distill", "original", COLORS["unregularized"], "o"),
    ("distillctx2", r"$+2N$ contexts", COLORS["original"], "s"),
    ("distillep2", r"$2\times$ epochs", COLORS["growing"], "^"),
    ("distillctx2ep2", "both fixes", COLORS["constant"], "D"),
)


def theory(lam, n):
    r = 1 - FRESH_FRACTION / (1 + lam)
    floor = 1 / (FRESH_FRACTION * (2 * (1 + lam) - FRESH_FRACTION))
    n = np.asarray(n)
    return 1 / (r ** (2 * n) + (1 - r ** (2 * n)) * floor)


def lossy(lams, taus):
    variance, out = 1.0, [1.0]
    for lam, tau in zip(lams, taus):
        a = 1 / (1 + lam)
        variance = (1 - FRESH_FRACTION * a) ** 2 * (variance + tau) + a * a
        out.append(1 / variance)
    return np.asarray(out)


def copy_loss(meff):
    meff = np.asarray(meff, dtype=float)
    return np.diff(meff[0] / meff)


def read_data():
    summary = json.loads((DATA / "summ.json").read_text())
    long_summary = json.loads((DATA / "long_summary.json").read_text())
    long = next(value for key, value in long_summary["methods"].items()
                if "[kl5ctx2ep2]" in key)
    return summary["overnight"], summary["predict"], long


def format_axes(ax):
    # Share the new reference style while keeping the original label wording.
    ax.grid(False)
    ax.grid(axis="both", color="#D2D2D2", linewidth=.5, linestyle="--")
    ax.tick_params(width=.6, length=2.5, pad=2, labelsize=7.5)
    ax.xaxis.label.set_size(8.5)
    ax.yaxis.label.set_size(8.5)
    ax.xaxis.label.set_weight("bold")
    ax.yaxis.label.set_weight("bold")


def new_diagnostic_panel(width):
    fig, ax = plt.subplots(figsize=(width, 1.75))
    fig.subplots_adjust(left=0.43 / width, right=1 - 0.08 / width,
                        bottom=0.38 / 1.75, top=1 - 0.07 / 1.75)
    return fig, ax


def draw_effective_sample_size(ax, overnight, predict, long):
    measured = (
        (overnight["Mixed unregularized"]["meff"], "Unregularized", COLORS["unregularized"], "-", "o"),
        (overnight["Fresh-only reset"]["meff"], "Fresh-only reset", COLORS["fresh"], "--", "s"),
        (overnight["kl5"]["meff"], r"$\lambda=5$, original", "#A898D8", "-", "o"),
        (long["measured_meff_over_N"], r"$\lambda=5$, both fixes", COLORS["constant"], "-", "o"),
    )
    for values, label, color, linestyle, marker in measured:
        ax.plot(np.arange(len(values)), values, color=color, linestyle=linestyle,
                marker=marker, markersize=2.4, linewidth=1.6 if "both fixes" in label else 1.2,
                label=label, clip_on=False)
    generations = len(long["measured_meff_over_N"]) - 1
    n = np.arange(generations + 1)
    observed_tau = copy_loss(predict["distillctx2ep2"]["meff"])
    # Preserve the original constant-tail assumption after control generation 4.
    tau = np.pad(observed_tau, (0, generations - len(observed_tau)), mode="edge")
    floor = 0.5 * (-tau[-1] + np.sqrt(tau[-1] ** 2 + 4 * tau[-1] / FRESH_FRACTION ** 2))
    ax.plot(n, lossy([5] * generations, tau), color=COLORS["constant"],
            linestyle="-.", linewidth=1.0, label="Eq. (3), copy loss")
    ax.plot(n, theory(5, n), color="#8A939D", linestyle=":", linewidth=1.1,
            label="Prop. 1, exact anchor")
    ax.axhline(1 / floor, color="black", linestyle="--", linewidth=.8,
               label=rf"Prop. 3 ceiling ({1 / floor:.1f}$N$)")
    ax.axhline(1, color="#8A939D", linewidth=.6, zorder=0)
    ax.set(xlabel=r"Generation $n$", ylabel=r"$m_{\mathrm{eff}}/N$",
           xlim=(0, generations), ylim=(.55, 2.3),
           xticks=np.arange(0, generations + 1, 2), yticks=[1.0, 1.5, 2.0])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    format_axes(ax)
    # Short local labels identify each curve without a separate legend or a
    # column of long descriptions over the data. The three short-run methods
    # end at generation 6; their labels do not extend the measured lines.
    endpoint_labels = (
        (measured[0][0], "Unreg.", .67, "#BA4C3B"),
        (measured[1][0], "Reset", 1.105, "#287F79"),
        (measured[2][0], "Original", .885, "#76609F"),
    )
    for values, label, label_y, color in endpoint_labels:
        ax.annotate(label, xy=(len(values) - 1, values[-1]),
                    xytext=(6.35, label_y), color=color, fontsize=7.0,
                    ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=color, linewidth=.5,
                                    shrinkA=1, shrinkB=2))
    ax.text(11.8, 1.23, "Both fixes", color=COLORS["constant"], fontsize=7.0,
            ha="right", va="center")
    ax.text(11.8, 1.615, "Eq. (3)", color=COLORS["constant"], fontsize=7.0,
            ha="right", va="center")
    ax.text(11.8, 1 / floor + .12, "Ceiling", color="#333333", fontsize=7.0,
            ha="right", va="center")
    ax.text(5.45, 2.16, "Exact", color="#626C77", fontsize=7.0,
            ha="right", va="center")
    return ax.get_legend_handles_labels()[0]


def draw_copy_loss(ax, overnight, predict):
    for key, label, color, marker in CONTROLS:
        control = overnight.get(key) or predict[key]
        values = copy_loss(control["meff"])
        ax.plot(np.arange(1, len(values) + 1), values, label=label,
                color=color, marker=marker, markersize=3,
                linewidth=1.8 if key == "distillctx2ep2" else 1.3)
    ax.axhline(0, color="#8A939D", linewidth=.6, zorder=0)
    ax.set(xlabel=r"Generation $n$", ylabel=r"copy loss $\tau_n^2$",
           xticks=np.arange(1, 7), yticks=[0.0, 0.1, 0.2])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.legend(loc="lower right", frameon=False, fontsize=6.5,
              labelspacing=.2, handlelength=1.8, handletextpad=.5, borderaxespad=.2)
    format_axes(ax)


def draw_predictions(ax, overnight, predict):
    pairs = (
        ("kl5", 5, "distill", "o"), ("kl5ctx2", 5, "distillctx2", "s"),
        ("kl5ep2", 5, "distillep2", "^"), ("kl5ctx2ep2", 5, "distillctx2ep2", "D"),
        ("kl2", 2, "distill", "o"), ("kl2ep2", 2, "distillep2", "^"),
        ("kl2ctx2ep2", 2, "distillctx2ep2", "D"),
    )
    for key, lam, control_key, marker in pairs:
        data = overnight.get(key) or predict[key]
        control = overnight.get(control_key) or predict[control_key]
        measured = np.asarray(data["meff"])
        tau = copy_loss(control["meff"])[:len(measured) - 1]
        predicted = lossy([lam] * len(tau), tau)
        measured = measured[:len(predicted)]
        color = COLORS["constant"] if lam == 5 else COLORS["alternate"]
        ax.scatter(predicted[1:], measured[1:], marker=marker, s=14,
                   color=color, alpha=.85, linewidths=.6, zorder=3)
        ax.scatter(theory(lam, np.arange(1, len(measured))), measured[1:],
                   marker="x", s=10, color="#BBBBBB", linewidths=.7, zorder=2)
    ax.plot([.8, 2.4], [.8, 2.4], color="black", linewidth=.7, linestyle="--", zorder=1)
    ax.set(xlim=(.8, 2.4), ylim=(.8, 1.6),
           xlabel=r"predicted $m_{\mathrm{eff}}/N$", ylabel=r"measured $m_{\mathrm{eff}}/N$",
           xticks=[1.0, 1.5, 2.0], yticks=np.arange(.8, 1.601, .2))
    handles = [
        Line2D([], [], marker="o", linestyle="", color=COLORS["constant"], markersize=4,
               label=r"$\lambda=5$, Eq. (3)"),
        Line2D([], [], marker="o", linestyle="", color=COLORS["alternate"], markersize=4,
               label=r"$\lambda=2$, Eq. (3)"),
        Line2D([], [], marker="x", linestyle="", color="#BBBBBB", markersize=4,
               label="Prop. 1 (exact)"),
    ]
    # Keep all three original label strings on one line at readable size.
    # A small top-margin offset keeps this key clear of the high-valued points
    # while avoiding a separate legend band below the figure.
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 1.12),
              frameon=True, framealpha=.95, edgecolor="none", fontsize=6.5,
              labelspacing=0, handlelength=.8, handletextpad=.3,
              borderaxespad=0, borderpad=.1)
    format_axes(ax)


def make_figures(output_dir=HERE / "output"):
    configure_style()
    overnight, predict, long = read_data()

    # The plot row contains all identifiers; LaTeX owns panel letters and
    # descriptive subcaptions. No legend block adds height below this row.
    fig, axes = plt.subplots(1, 3, figsize=(6.75, 1.75),
                             gridspec_kw={"width_ratios": [1.35, 1, 1]})
    fig.subplots_adjust(left=.055, right=.985, top=.96, bottom=.22, wspace=.43)
    draw_effective_sample_size(axes[0], overnight, predict, long)
    draw_copy_loss(axes[1], overnight, predict)
    draw_predictions(axes[2], overnight, predict)
    save_panel(fig, output_dir, "tinystories_diagnostics")

    for stem in ("lm_effective_sample_size", "lm_effective_sample_size_axes"):
        fig, ax = new_diagnostic_panel(2.75)
        draw_effective_sample_size(ax, overnight, predict, long)
        save_panel(fig, output_dir, stem)

    for stem, drawer in (("lm_copy_loss", draw_copy_loss),
                         ("lm_predicted_vs_measured", draw_predictions)):
        fig, ax = new_diagnostic_panel(2.0)
        drawer(ax, overnight, predict)
        save_panel(fig, output_dir, stem)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "output")
    args = parser.parse_args(argv)
    make_figures(args.output_dir)
    print(f"Saved title-free TinyStories panels with shared-style diagnostic preview to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
