"""Shared, physical-size-aware styling for the commentary's paper figures.

Reference-matched paper figures: bold sans-serif labels, strong purple method
curves, pastel baselines, dashed grids, and shared legends for repeated methods.
Sizes and fonts are set at paper scale. Panel letters are left to LaTeX.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np


COLORS = {
    "unregularized": "#F47461",
    "fresh": "#70C7C0",
    "constant": "#5B4AB1",
    "growing": "#F4B47A",
    "original": "#A7CEDF",
    "theory": "#777777",
    "alternate": "#A7CEDF",
    "ink": "#202020",
}
STYLES = {
    "unregularized": dict(color=COLORS["unregularized"], linestyle="-", marker="None"),
    "fresh": dict(color=COLORS["fresh"], linestyle="-", marker="None"),
    "constant": dict(color=COLORS["constant"], linestyle="-", marker="None"),
    "growing": dict(color=COLORS["growing"], linestyle="-", marker="None"),
}
LINEWIDTHS = {"unregularized": 1.3, "fresh": 1.3, "constant": 1.8, "growing": 1.6}

# The full original sweep is external; retain the original plotting script's
# rounded calibration for the uncertainty-band transformation only. The plots
# use the saved, full-precision effective sample sizes as their central values.
SIZES = np.array([2500, 3750, 5000, 7500, 10000, 15000, 20000, 30000, 40000.])
SWEEP = np.array([3.0012, 2.7300, 2.5472, 2.3426, 2.2107, 2.0546, 1.9524, 1.8327, 1.7549])


def meff_from_nll(ce):
    """Invert the saved log-linear learning curve, in units of N=10,000."""
    ce = np.asarray(ce, dtype=float)
    if np.any(~np.isfinite(ce)) or np.any((ce < SWEEP[-1]) | (ce > SWEEP[0])):
        raise ValueError("Cross-entropy lies outside the saved learning-curve calibration.")
    return np.exp(np.interp(ce, SWEEP[::-1], np.log(SIZES[::-1]))) / 10000


def configure_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "mathtext.fontset": "dejavusans", "font.size": 9,
        "axes.labelsize": 8.5, "axes.labelweight": "bold",
        "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlepad": 6,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#202020", "text.color": COLORS["ink"],
        "axes.labelcolor": COLORS["ink"], "xtick.color": COLORS["ink"],
        "ytick.color": COLORS["ink"], "axes.axisbelow": True,
        "grid.color": "#D2D2D2", "grid.linewidth": 0.5, "grid.linestyle": "--",
        "lines.linewidth": 1.3, "lines.markersize": 3,
        "lines.markeredgewidth": 0.45, "savefig.facecolor": "white",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "commentary-publication", "savefig.dpi": 300,
    })


def new_panel(*, wide=False, width=None, height=1.95):
    """A paper-scale standalone panel, optionally wider for a dense legend."""
    fig, axes = new_figure(1, width=width, height=height)
    return fig, axes[0]


def new_figure(ncols, titles=None, *, width=None, height=1.95):
    """Paper-scale axes: three panels span a 6.75-inch text block."""
    width = 2.25 * ncols if width is None else width
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), squeeze=False)
    fig.subplots_adjust(left=0.45 / width, right=1 - 0.10 / width,
                        bottom=0.38 / height, top=1 - 0.23 / height, wspace=0.28)
    axes = axes.ravel()
    for i, ax in enumerate(axes):
        ax.grid(axis="both")
        ax.tick_params(width=0.6, length=2.5, pad=2)
        ax.set_xlabel(r"Generation $n$")
        if titles is not None:
            ax.set_title(titles[i])
    return fig, axes


def add_shared_legend(fig, handles, ncol=4, fontsize=None, *, full_width=False,
                      horizontal_padding=0):
    """Add one fitted legend below all axes, preserving their physical size.

    Optional horizontal padding is in inches and applies inside a full-width
    frame. Its separate frame leaves vertical spacing and default legends
    unchanged.
    """
    handles = list(handles)
    width, old_height = fig.get_size_inches()
    if horizontal_padding < 0 or 2 * horizontal_padding >= 0.99 * width:
        raise ValueError("Legend horizontal padding must fit inside the figure width.")
    padded_frame = full_width and horizontal_padding > 0
    inset = horizontal_padding / width if padded_frame else 0
    legend_left, legend_width = 0.005 + inset, 0.99 - 2 * inset
    ncol = min(ncol, len(handles))
    while True:
        legend = fig.legend(handles=handles,
                            loc="lower left" if full_width else "lower center", ncol=ncol,
                            bbox_to_anchor=(legend_left, 0, legend_width, 0) if full_width else (0.5, 0),
                            mode="expand" if full_width else None, borderaxespad=0,
                            frameon=not padded_frame, fancybox=True, edgecolor="#D0D0D0",
                            facecolor="white", framealpha=1, fontsize=fontsize,
                            handlelength=2.0, columnspacing=1.0,
                            handletextpad=0.5, labelspacing=0.35, borderpad=0.35)
        fig.canvas.draw()
        box = legend.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
        if full_width or box.width <= width - 0.08 or ncol == 1:
            break
        legend.remove()
        ncol -= 1
    positions = [ax.get_position().frozen() for ax in fig.axes]
    added_height = box.height + 0.12
    height = old_height + added_height
    fig.set_size_inches(width, height)
    for ax, pos in zip(fig.axes, positions):
        ax.set_position([pos.x0, (pos.y0 * old_height + added_height) / height,
                         pos.width, pos.height * old_height / height])
    legend.set_bbox_to_anchor((legend_left, 0.03 / height, legend_width, 0) if full_width
                              else (0.5, 0.03 / height))
    if padded_frame:
        # Keep the border full width while moving only the legend contents
        # inward. Express the patch in inches for consistent corner radii.
        frame = FancyBboxPatch(
            (0.005 * width, 0.03), 0.99 * width, box.height,
            boxstyle="round,pad=0,rounding_size=0.025",
            facecolor="white", edgecolor="#D0D0D0", linewidth=1,
            transform=fig.dpi_scale_trans, clip_on=False, zorder=legend.get_zorder() - 1,
        )
        fig.add_artist(frame)
    return legend


def save_panel(fig, output_dir, stem):
    """Crop unused margins so LaTeX, rather than the image, controls spacing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else None
        if ext == "svg":
            metadata = {"Date": None}
        fig.savefig(output_dir / f"{stem}.{ext}", dpi=300, metadata=metadata,
                    bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


