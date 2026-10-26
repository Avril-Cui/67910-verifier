"""Shared figure styling and distribution panels."""

# Keep method colors and markers consistent across verifier experiments.
VERIFIER_COLORS = {"random": "#eb6834", "oracle": "#1baf7a",
                   "single": "#3575b5", "voting": "#9457b0", "identical": "#6b6b6b"}
VERIFIER_MARKERS = {"random": "s", "oracle": "^", "single": "o",
                    "voting": "D", "identical": "v"}


def style_axis(ax, xlabel="generation $n$", ylabel=None, log=False):
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, which="major")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _plot_mode_panel(ax, n, st, scale, color, marker):
    """Mean (solid), median (dashed), IQR band for one regime."""
    ax.fill_between(n, st["q25"] / scale, st["q75"] / scale, color=color, alpha=0.15, lw=0,
                    label="IQR")
    ax.plot(n, st["mean"] / scale, "-", lw=2, color=color, label="mean")
    ax.plot(n, st["median"] / scale, "--", lw=2, color=color, label="median",
            marker=marker, markevery=max(1, len(n) // 8), ms=5)


def shared_legend(fig, handles, labels, ncol):
    """One legend under all panels (every panel shows the same methods)."""
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.0))

