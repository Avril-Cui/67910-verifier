"""Run the Section 6 simulation protocol of linear_model_set_up.md.

Three regimes (replacement, accumulation, replenishment) x two noise variants
(A: fixed sigma, B: re-estimated sigma).

Usage:
    python run_experiments.py # both variants, default params
    python run_experiments.py --variant A --seeds 5000
    python run_experiments.py --variant B --T 20 --gens 300
    python run_experiments.py --weights 0.5 0.4 0.1 # replenishment (alpha, beta, gamma)

Outputs (in --out, default ./results):
    variant_A.png, variant_A_summary.csv
    variant_B.png, variant_B_replace_runs.png, variant_B_summary.csv
"""

from __future__ import annotations

import os

# The batched solves are tiny (d x d), so multithreaded BLAS mostly adds overhead
# (about 6x slower here). Must be set before numpy is imported; override by exporting.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from linreg_recursion import (
    ACCUMULATE,
    DEFAULT_REPLENISH_WEIGHTS,
    MODES,
    REPLACE,
    REPLENISH,
    error_scale,
    mean_log_xi,
    replenish_v_inf,
    simulate,
    summarize,
    theory_err_mixture,
    theory_err_real_only,
    theory_sigma2_typical_replace,
)

# Categorical palette, fixed order (validated for CVD separation); markers give a
# second encoding so identity never depends on color alone.
COLORS = {REPLACE: "#2a78d6", ACCUMULATE: "#eb6834", REPLENISH: "#1baf7a"}
MARKERS = {REPLACE: "o", ACCUMULATE: "s", REPLENISH: "^"}
REF_COLOR = "#6b6b6b"  # theory / reference lines


def mode_label(mode, weights):
    if mode == REPLENISH:
        a, b, g = weights
        return f"replenish ({a:g}, {b:g}, {g:g})"
    return mode


def bonferroni_z(n_tests, alpha=0.05):
    """Two-sided critical z for a family of n_tests at family-wise level alpha.

    The per-generation z-scores share seeds (each trajectory is cumulative), so they
    are strongly correlated; Bonferroni is a valid, conservative bound regardless.
    """
    return NormalDist().inv_cdf(1 - alpha / (2 * n_tests))


def run_modes(d, T, sigma, n_gens, n_seeds, seed, reestimate, weights):
    """All three regimes on the same X, w*, and noise draws."""
    return {mode: simulate(d, T, sigma, n_gens, n_seeds, mode, reestimate, seed=seed, weights=weights)
            for mode in MODES}


def write_csv(path, n, columns):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", *columns.keys()])
        for i in range(len(n)):
            writer.writerow([int(n[i]), *(f"{v[i]:.6g}" for v in columns.values())])


def style_axis(ax, xlabel="generation $n$", ylabel=None, log=False):
    if log:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, which="major")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ---------------------------------------------------------------------------
# Variant A: fixed sigma
# ---------------------------------------------------------------------------

def variant_a(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.T, args.sigma, args.gens, args.seeds, args.weights
    print(f"\n=== Variant A (fixed sigma): d={d}, T={T}, sigma={sigma}, N={N}, seeds={S}, "
          f"replenish weights={W} ===")
    results = run_modes(d, T, sigma, N, S, args.seed, False, W)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)
    theory = {mode: theory_err_mixture(n, d, T, sigma, mode, W) for mode in MODES}
    v_inf = replenish_v_inf(W)

    fig, (ax_all, ax_zoom) = plt.subplots(1, 2, figsize=(13, 4.8))
    columns = {}
    z_crit = bonferroni_z(len(MODES) * N)
    all_pass = True
    for mode in MODES:
        st = summarize(results[mode].err)
        z = (st["mean"] - theory[mode]) / st["se"]
        all_pass &= bool(np.abs(z).max() <= z_crit)
        print(f"[{mode:>10}] mean err/c at n={N}: {st['mean'][-1] / c:.3f}  "
              f"(theory {theory[mode][-1] / c:.3f});  max_n |z| = {np.abs(z).max():.2f}")

        axes = (ax_all, ax_zoom) if mode != REPLACE else (ax_all,)
        for ax in axes:
            ax.plot(n, theory[mode] / c, "-", lw=2, color=COLORS[mode], alpha=0.45)
            ax.errorbar(n, st["mean"] / c, yerr=st["se"] / c, fmt=MARKERS[mode], ms=6,
                        capsize=3, color=COLORS[mode], label=mode_label(mode, W))
        for key in ("mean", "se", "median"):
            columns[f"{mode}_{key}"] = st[key]
        columns[f"{mode}_theory"] = theory[mode]
        columns[f"{mode}_z"] = z

    real_only = theory_err_real_only(n, d, T, sigma) / c
    columns["real_only_theory"] = real_only * c
    for ax in (ax_all, ax_zoom):
        ax.plot(n, real_only, "--", lw=1.5, color=REF_COLOR, label="real-only pooling: $1/n$")
        ax.axhline(1.0, ls=":", lw=1, color=REF_COLOR)
    ax_zoom.axhline(math.pi**2 / 6, ls=(0, (1, 3)), lw=1.5, color=COLORS[ACCUMULATE])
    ax_zoom.axhline(v_inf, ls=(0, (1, 3)), lw=1.5, color=COLORS[REPLENISH])
    ax_zoom.annotate(r"accumulate limit $\pi^2/6$", (N, math.pi**2 / 6), xytext=(0, 4),
                     textcoords="offset points", ha="right", va="bottom", fontsize=8)
    ax_zoom.annotate(rf"replenish limit $v_\infty$ = {v_inf:.3f}", (N, v_inf), xytext=(0, 4),
                     textcoords="offset points", ha="right", va="bottom", fontsize=8)
    ax_zoom.annotate("real-data fit", (N, 1.0), xytext=(0, 4), textcoords="offset points",
                     ha="right", va="bottom", fontsize=8, color=REF_COLOR)

    style_axis(ax_all, ylabel=r"test error $\|\hat w_n - w^\star\|^2 \,/\, c$", log=True)
    ax_all.set_title("All regimes (log scale)")
    style_axis(ax_zoom, ylabel=r"test error $/\, c$")
    ax_zoom.set_ylim(0, max(1.85, v_inf * 1.15))
    ax_zoom.set_title("Bounded regimes (linear scale)")
    ax_all.legend(fontsize=8, loc="upper left", title="markers: mean ± SE; lines: theory",
                  title_fontsize=8)
    ax_zoom.annotate("real-only pooling $1/n$", (N, real_only[-1]), xytext=(0, 5),
                     textcoords="offset points", ha="right", va="bottom", fontsize=8,
                     color=REF_COLOR)
    fig.suptitle(f"Variant A (fixed $\\sigma$): d={d}, T={T}, $\\sigma$={sigma}, {S} seeds"
                 f"   (c = $\\sigma^2 d/(T-d-1)$ = {c:.3f})")
    fig.tight_layout()
    fig.savefig(out / "variant_A.png", dpi=150)
    plt.close(fig)
    write_csv(out / "variant_A_summary.csv", n, columns)
    print(f"Pass criterion (all |z| <= {z_crit:.2f}, Bonferroni over {len(MODES) * N} tests, "
          f"alpha=0.05): {'PASS' if all_pass else 'FAIL'}")
    print(f"Saved {out / 'variant_A.png'}, {out / 'variant_A_summary.csv'}")


# ---------------------------------------------------------------------------
# Variant B: re-estimated sigma
# ---------------------------------------------------------------------------

def _plot_mode_panel(ax, n, st, scale, color, marker):
    """Mean (solid), median (dashed), IQR band for one regime."""
    ax.fill_between(n, st["q25"] / scale, st["q75"] / scale, color=color, alpha=0.15, lw=0,
                    label="IQR")
    ax.plot(n, st["mean"] / scale, "-", lw=2, color=color, label="mean")
    ax.plot(n, st["median"] / scale, "--", lw=2, color=color, label="median",
            marker=marker, markevery=max(1, len(n) // 8), ms=5)


def variant_b(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.T, args.sigma, args.gens, args.seeds, args.weights
    print(f"\n=== Variant B (re-estimated sigma): d={d}, T={T}, sigma={sigma}, N={N}, seeds={S}, "
          f"replenish weights={W} ===")
    print(f"E[log xi] = {mean_log_xi(T, d):.4f} per generation (k = T - d = {T - d})")
    results = run_modes(d, T, sigma, N, S, args.seed, True, W)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)
    typical = theory_sigma2_typical_replace(n, d, T, sigma) / sigma**2

    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    columns = {}
    stats = {}
    for col, mode in enumerate(MODES):
        r = results[mode]
        s_st, e_st = summarize(r.sigma2), summarize(r.err)
        stats[mode] = (s_st, e_st)
        ax_s, ax_e = axes[0, col], axes[1, col]

        _plot_mode_panel(ax_s, n, s_st, sigma**2, COLORS[mode], MARKERS[mode])
        ax_s.axhline(1.0, ls=":", lw=1.2, color=REF_COLOR, label=r"true $\sigma^2$")
        _plot_mode_panel(ax_e, n, e_st, c, COLORS[mode], MARKERS[mode])
        ax_e.plot(n, theory_err_mixture(n, d, T, sigma, mode, W) / c, ":", lw=1.5,
                  color=REF_COLOR, label=r"fixed-$\sigma$ theory (Variant A)")
        if mode == REPLACE:
            ax_s.plot(n, typical, ":", lw=2, color="k", label=r"typical $e^{n\,\mathbb{E}\log\xi}$")

        style_axis(ax_s, xlabel="", ylabel=r"$\hat\sigma_n^2 / \sigma^2$" if col == 0 else None, log=True)
        style_axis(ax_e, ylabel=r"test error $/\, c$" if col == 0 else None, log=True)
        ax_s.set_title(mode_label(mode, W), color=COLORS[mode], fontweight="bold")
        ax_s.legend(fontsize=7, loc="lower left")
        ax_e.legend(fontsize=7, loc="upper left")

        for key, st in (("sigma2", s_st), ("err", e_st)):
            for stat in ("mean", "se", "median", "q25", "q75"):
                columns[f"{mode}_{key}_{stat}"] = st[stat]

        print(f"[{mode:>10}] n={N}: sigma2 mean={s_st['mean'][-1]:.3g}, median={s_st['median'][-1]:.3g};  "
              f"err/c mean={e_st['mean'][-1] / c:.3g} ± {e_st['se'][-1] / c:.2g}, "
              f"median={e_st['median'][-1] / c:.3g}")

    # Comparison column: all regimes' medians (solid) and means (thin dashed).
    ax_s, ax_e = axes[0, 3], axes[1, 3]
    for mode in MODES:
        s_st, e_st = stats[mode]
        for ax, st, scale in ((ax_s, s_st, sigma**2), (ax_e, e_st, c)):
            ax.plot(n, st["median"] / scale, "-", lw=2, color=COLORS[mode], marker=MARKERS[mode],
                    markevery=max(1, N // 8), ms=5, label=f"{mode}: median")
            ax.plot(n, st["mean"] / scale, "--", lw=1, color=COLORS[mode], alpha=0.8,
                    label=f"{mode}: mean")
    ax_s.axhline(1.0, ls=":", lw=1.2, color=REF_COLOR)
    style_axis(ax_s, xlabel="", log=True)
    style_axis(ax_e, log=True)
    ax_s.set_title("All regimes compared", fontweight="bold")
    ax_s.legend(fontsize=7, loc="lower left", ncol=1)
    ax_e.legend(fontsize=7, loc="upper left", ncol=1)

    fig.suptitle(f"Variant B (re-estimated $\\sigma$): d={d}, T={T}, $\\sigma$={sigma}, {S} seeds.   "
                 r"Top: $\hat\sigma_n^2/\sigma^2$.   Bottom: test error / c."
                 f"   (c = {c:.3f}; each panel has its own y-range)")
    fig.tight_layout()
    fig.savefig(out / "variant_B.png", dpi=150)
    plt.close(fig)

    columns["replace_sigma2_typical_theory"] = typical * sigma**2
    for mode in MODES:
        columns[f"{mode}_err_fixed_sigma_theory"] = theory_err_mixture(n, d, T, sigma, mode, W)
    write_csv(out / "variant_B_summary.csv", n, columns)

    # Individual replacement trajectories: most collapse, rare ones stay large.
    r = results[REPLACE]
    order = np.argsort(r.sigma2[-1])
    pick = np.unique(np.concatenate([order[np.linspace(0, S - 1, 8).astype(int)], order[-3:]]))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s in pick:
        ax.plot(n, r.sigma2[:, s] / sigma**2, lw=0.9, alpha=0.6, color=COLORS[REPLACE])
    ax.plot(n, typical, "k:", lw=2, label=r"typical $e^{n\,\mathbb{E}\log\xi}$")
    style_axis(ax, ylabel=r"$\hat\sigma_n^2 / \sigma^2$", log=True)
    ax.set_title(f"Variant B, replacement: {len(pick)} individual runs (incl. 3 largest)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "variant_B_replace_runs.png", dpi=150)
    plt.close(fig)

    # Pass criterion: median sigma2 -> 0 under replacement; mean stays near sigma^2
    # until the rare runs that carry it are no longer sampled.
    # The sample mean is only trustworthy while the lognormal tail is still well
    # sampled, so check it on the first few generations only.
    s_rep = stats[REPLACE][0]
    med_collapsed = s_rep["median"][-1] < 1e-3 * sigma**2
    n_early = min(10, N)
    z_early = (s_rep["mean"][:n_early] - sigma**2) / s_rep["se"][:n_early]
    z_crit = bonferroni_z(n_early)
    mean_ok = np.abs(z_early).max() <= z_crit
    print(f"Replacement median sigma2 at n={N}: {s_rep['median'][-1]:.3g} "
          f"({'collapsed' if med_collapsed else 'NOT collapsed'}); "
          f"mean sigma2 vs sigma^2 over n<={n_early}: max |z| = {np.abs(z_early).max():.2f} (crit {z_crit:.2f})")
    below = np.nonzero(s_rep["mean"] < 0.5 * sigma**2)[0]
    if below.size:
        print(f"Sample mean sigma2 first drops below sigma^2/2 at n={below[0] + 1} "
              f"(rare runs no longer sampled with {S} seeds)")
    print(f"Pass criterion: {'PASS' if med_collapsed and mean_ok else 'FAIL'}")
    print(f"Saved {out / 'variant_B.png'}, {out / 'variant_B_replace_runs.png'}, "
          f"{out / 'variant_B_summary.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["A", "B", "all"], default="all")
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--T", type=int, default=None, help="default: 50 for A, 20 for B")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--gens", type=int, default=None, help="default: 10 for A, 300 for B")
    p.add_argument("--seeds", type=int, default=None, help="default: 5000 for A, 2000 for B")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weights", type=float, nargs=3, default=list(DEFAULT_REPLENISH_WEIGHTS),
                   metavar=("ALPHA", "BETA", "GAMMA"),
                   help="replenishment mixture weights, must sum to 1 (default: 0.4 0.4 0.2)")
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
    args.weights = tuple(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    defaults = {"A": dict(T=50, gens=10, seeds=5000), "B": dict(T=20, gens=300, seeds=2000)}
    for v in (["A", "B"] if args.variant == "all" else [args.variant]):
        a = argparse.Namespace(**vars(args))
        for k, val in defaults[v].items():
            if getattr(a, k) is None:
                setattr(a, k, val)
        (variant_a if v == "A" else variant_b)(a, args.out)


if __name__ == "__main__":
    main()
