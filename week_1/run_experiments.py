"""Run the Section 6 simulation protocol of gerstgrasser_setup.md.

Usage:
    python run_experiments.py # both variants, default params
    python run_experiments.py --variant A --seeds 5000
    python run_experiments.py --variant B --T 20 --gens 300

Outputs (in --out, default ./results):
    variant_A.png, variant_A_summary.csv
    variant_B.png, variant_B_summary.csv
"""

from __future__ import annotations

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
    MODES,
    REPLACE,
    error_scale,
    mean_log_xi,
    simulate,
    summarize,
    theory_err_accumulate,
    theory_err_replace,
    theory_sigma2_typical_replace,
)

COLORS = {REPLACE: "#d1495b", ACCUMULATE: "#00798c"}


def bonferroni_z(n_tests, alpha=0.05):
    """Two-sided critical z for a family of n_tests at family-wise level alpha.

    The per-generation z-scores share seeds (each trajectory is cumulative), so they
    are strongly correlated; Bonferroni is a valid, conservative bound regardless.
    """
    return NormalDist().inv_cdf(1 - alpha / (2 * n_tests))


def run_all_cases(d, T, sigma, n_gens, n_seeds, seed):
    """All four cases (A/B x replace/accumulate) on the same X, w*, and noise draws."""
    return {
        (mode, reest): simulate(d, T, sigma, n_gens, n_seeds, mode, reest, seed=seed)
        for mode in MODES
        for reest in (False, True)
    }


def write_csv(path, n, columns):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["n", *columns.keys()])
        for i in range(len(n)):
            writer.writerow([int(n[i]), *(f"{v[i]:.6g}" for v in columns.values())])


# ---------------------------------------------------------------------------
# Variant A: fixed sigma
# ---------------------------------------------------------------------------

def variant_a(args, out: Path):
    d, T, sigma, N, S = args.d, args.T, args.sigma, args.gens, args.seeds
    print(f"\n=== Variant A (fixed sigma): d={d}, T={T}, sigma={sigma}, N={N}, seeds={S} ===")
    results = run_all_cases(d, T, sigma, N, S, args.seed)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)
    theory = {REPLACE: theory_err_replace(n, d, T, sigma), ACCUMULATE: theory_err_accumulate(n, d, T, sigma)}

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    columns = {}
    z_crit = bonferroni_z(2 * N)
    all_pass = True
    for mode in MODES:
        st = summarize(results[(mode, False)].err)
        z = (st["mean"] - theory[mode]) / st["se"]
        all_pass &= bool(np.abs(z).max() <= z_crit)
        print(f"[{mode:>10}] mean err/c at n={N}: {st['mean'][-1] / c:.3f}  "
              f"(theory {theory[mode][-1] / c:.3f});  max_n |z| = {np.abs(z).max():.2f}")

        ax.errorbar(n, st["mean"] / c, yerr=st["se"] / c, fmt="o", ms=4, capsize=3,
                    color=COLORS[mode], label=f"{mode}: simulation (mean ± SE)")
        ax.plot(n, theory[mode] / c, "-", color=COLORS[mode], alpha=0.6,
                label=f"{mode}: theory")
        columns[f"{mode}_mean"] = st["mean"]
        columns[f"{mode}_se"] = st["se"]
        columns[f"{mode}_median"] = st["median"]
        columns[f"{mode}_theory"] = theory[mode]
        columns[f"{mode}_z"] = z

    ax.axhline(math.pi**2 / 6, ls=":", color="gray", label=r"$\pi^2/6$")
    ax.set_xlabel("generation $n$")
    ax.set_ylabel(r"test error $\|\hat w_n - w^\star\|^2 \,/\, c$")
    ax.set_title(f"Variant A (fixed $\\sigma$): d={d}, T={T}, $\\sigma$={sigma}, {S} seeds")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "variant_A.png", dpi=150)
    plt.close(fig)
    write_csv(out / "variant_A_summary.csv", n, columns)
    print(f"Pass criterion (all |z| <= {z_crit:.2f}, Bonferroni over {2 * N} tests, alpha=0.05): "
          f"{'PASS' if all_pass else 'FAIL'}")
    print(f"Saved {out / 'variant_A.png'}, {out / 'variant_A_summary.csv'}")


# ---------------------------------------------------------------------------
# Variant B: re-estimated sigma
# ---------------------------------------------------------------------------
def variant_b(args, out: Path):
    d, T, sigma, N, S = args.d, args.T, args.sigma, args.gens, args.seeds
    print(f"\n=== Variant B (re-estimated sigma): d={d}, T={T}, sigma={sigma}, N={N}, seeds={S} ===")
    print(f"E[log xi] = {mean_log_xi(T, d):.4f} per generation (k = T - d = {T - d})")
    results = {mode: simulate(d, T, sigma, N, S, mode, True, seed=args.seed) for mode in MODES}
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    ax_s, ax_e, ax_p = axes
    columns = {}

    for mode in MODES:
        r = results[mode]
        s_st, e_st = summarize(r.sigma2), summarize(r.err)
        col = COLORS[mode]

        ax_s.plot(n, s_st["mean"] / sigma**2, "-", color=col, label=f"{mode}: mean")
        ax_s.plot(n, s_st["median"] / sigma**2, "--", color=col, label=f"{mode}: median")
        ax_s.fill_between(n, s_st["q25"] / sigma**2, s_st["q75"] / sigma**2, color=col, alpha=0.15)

        ax_e.plot(n, e_st["mean"] / c, "-", color=col, label=f"{mode}: mean")
        ax_e.plot(n, e_st["median"] / c, "--", color=col, label=f"{mode}: median")
        ax_e.fill_between(n, e_st["q25"] / c, e_st["q75"] / c, color=col, alpha=0.15)

        for key, st in (("sigma2", s_st), ("err", e_st)):
            for stat in ("mean", "se", "median", "q25", "q75"):
                columns[f"{mode}_{key}_{stat}"] = st[stat]

        print(f"[{mode:>10}] n={N}: sigma2 mean={s_st['mean'][-1]:.3g}, median={s_st['median'][-1]:.3g};  "
              f"err/c mean={e_st['mean'][-1] / c:.3g} ± {e_st['se'][-1] / c:.2g}, "
              f"median={e_st['median'][-1] / c:.3g}")

    # Theory overlays
    ax_s.axhline(1.0, ls=":", color="gray", label=r"theory: $\mathbb{E}\hat\sigma_n^2=\sigma^2$ (replace)")
    ax_s.plot(n, theory_sigma2_typical_replace(n, d, T, sigma) / sigma**2, ":", color="k",
              label=r"theory: replace typical $e^{n\,\mathbb{E}\log\xi}$")
    ax_e.plot(n, theory_err_replace(n, d, T, sigma) / c, ":", color="k",
              label=r"theory: replace mean $= n$")
    columns["replace_sigma2_typical_theory"] = theory_sigma2_typical_replace(n, d, T, sigma)
    columns["replace_err_mean_theory"] = theory_err_replace(n, d, T, sigma)

    ax_s.set_yscale("log")
    ax_s.set_xlabel("generation $n$")
    ax_s.set_ylabel(r"$\hat\sigma_n^2 / \sigma^2$")
    ax_s.set_title(r"Re-estimated noise $\hat\sigma_n^2$ (band: IQR)")
    ax_e.set_yscale("log")
    ax_e.set_xlabel("generation $n$")
    ax_e.set_ylabel(r"$\|\hat w_n - w^\star\|^2 / c$")
    ax_e.set_title("Test error (band: IQR)")

    # A few individual replacement trajectories: most collapse, rare ones stay large.
    r = results[REPLACE]
    final = r.sigma2[-1]
    order = np.argsort(final)
    pick = np.unique(np.concatenate([order[np.linspace(0, S - 1, 8).astype(int)], order[-3:]]))
    for s in pick:
        ax_p.plot(n, r.sigma2[:, s] / sigma**2, lw=0.8, alpha=0.8)
    ax_p.plot(n, theory_sigma2_typical_replace(n, d, T, sigma) / sigma**2, "k:", lw=2,
              label=r"$e^{n\,\mathbb{E}\log\xi}$")
    ax_p.set_yscale("log")
    ax_p.set_xlabel("generation $n$")
    ax_p.set_ylabel(r"$\hat\sigma_n^2 / \sigma^2$")
    ax_p.set_title("Replacement: individual runs (incl. 3 largest)")

    for ax in axes:
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle(f"Variant B (re-estimated $\\sigma$): d={d}, T={T}, $\\sigma$={sigma}, {S} seeds")
    fig.tight_layout()
    fig.savefig(out / "variant_B.png", dpi=150)
    plt.close(fig)
    write_csv(out / "variant_B_summary.csv", n, columns)

    # Pass criterion: median sigma2 -> 0 under replacement; mean stays near sigma^2
    # until the rare runs that carry it are no longer sampled.
    # The sample mean is only trustworthy while the lognormal tail is still well
    # sampled, so check it on the first few generations only.
    s_rep = summarize(results[REPLACE].sigma2)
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
    print(f"Saved {out / 'variant_B.png'}, {out / 'variant_B_summary.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["A", "B", "all"], default="all")
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--T", type=int, default=None, help="default: 50 for A, 20 for B")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--gens", type=int, default=None, help="default: 10 for A, 300 for B")
    p.add_argument("--seeds", type=int, default=None, help="default: 5000 for A, 2000 for B")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = p.parse_args()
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
