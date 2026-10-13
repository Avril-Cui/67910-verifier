"""Baselines of Section 6 (linear_model_set_up.md), implementation step 1.

Recursion baselines (inside each regime): no verification, random discard, oracle
verifier. Random discard and the oracle keep the same number of synthetic labels
per generation (--accept-rate), so they differ only in *which* labels they keep.

Reference levels (no recursion): real-only fit (w_hat_1, never retrained) and
real-only pooling (OLS on every real batch used so far; the fair comparison for
replenishment, which sees the same real batches).

Usage:
    python run_baselines.py                      # both variants + acceptance sweep
    python run_baselines.py --variant A --accept-rate 0.5
    python run_baselines.py --no-sweep

Outputs (in --out, default ./results/baselines):
    baselines_A.png        Variant A: error vs generation, one panel per regime
    baselines_A_sweep.png  Variant A: final error vs acceptance rate
    baselines_B.png        Variant B: sigma_hat^2 and error vs generation (medians)
    baselines_{A,B}_summary.csv, baselines_A_sweep.csv (long format)
"""

from __future__ import annotations

import os

# The batched solves are tiny (d x d), so multithreaded BLAS mostly adds overhead
# (about 6x slower here). Must be set before numpy is imported; override by exporting.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from linreg_recursion import (
    DEFAULT_REPLENISH_WEIGHTS,
    MODES,
    NO_VERIFIER,
    ORACLE,
    RANDOM_DISCARD,
    REAL_FIT,
    REAL_POOL,
    REPLACE,
    REPLENISH,
    VERIFIERS,
    error_scale,
    n_accepted,
    simulate,
    summarize,
    theory_err_mixture,
    theory_err_real_only,
    theory_err_replace_discard,
)
from run_experiments import bonferroni_z, mode_label, style_axis

# Categorical palette, fixed order (validated for CVD separation); markers give a
# second encoding. Color = method; each regime gets its own panel.
COLORS = {NO_VERIFIER: "#2a78d6", RANDOM_DISCARD: "#eb6834", ORACLE: "#1baf7a"}
MARKERS = {NO_VERIFIER: "o", RANDOM_DISCARD: "s", ORACLE: "^"}
REF_COLOR = "#6b6b6b"
REF_STYLE = {REAL_FIT: ":", REAL_POOL: "--"}


def method_label(verifier, k=None, T=None):
    if verifier == NO_VERIFIER:
        return "no verification"
    name = "random discard" if verifier == RANDOM_DISCARD else "oracle verifier"
    return f"{name} (keep {k}/{T})" if k is not None else name


REF_LABEL = {REAL_FIT: r"real-only fit ($\hat w_1$)", REAL_POOL: "real-only pooling"}


def run_all(args, reestimate):
    d, T, sigma, N, S, W = args.d, args.T, args.sigma, args.gens, args.seeds, args.weights
    out = {}
    for mode in MODES:
        for v in VERIFIERS:
            out[(mode, v)] = simulate(d, T, sigma, N, S, mode, reestimate, seed=args.seed, weights=W,
                                      verifier=v, accept_rate=args.accept_rate)
    for ref in (REAL_FIT, REAL_POOL):
        out[ref] = simulate(d, T, sigma, N, S, ref, reestimate, seed=args.seed)
    return out


def shared_legend(fig, handles, labels, ncol):
    """One legend under all panels (every panel shows the same methods)."""
    fig.legend(handles, labels, loc="lower center", ncol=ncol, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, 0.0))


def write_long_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def summary_rows(variant, label_mode, label_method, n, x, metric):
    st = summarize(x)
    return [dict(variant=variant, regime=label_mode, method=label_method, metric=metric, n=int(n[i]),
                 **{k: float(st[k][i]) for k in ("mean", "se", "median", "q25", "q75")})
            for i in range(len(n))]


# ---------------------------------------------------------------------------
# Variant A: fixed sigma
# ---------------------------------------------------------------------------

def variant_a(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.T, args.sigma, args.gens, args.seeds, args.weights
    k = n_accepted(T, d, RANDOM_DISCARD, args.accept_rate)
    print(f"\n=== Baselines, Variant A (fixed sigma): d={d}, T={T}, N={N}, seeds={S}, "
          f"keep {k}/{T} synthetic labels, replenish weights={W} ===")
    res = run_all(args, False)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)

    # Sanity checks against theory (Bonferroni over generations 2..N).
    z_crit = bonferroni_z(3 * (N - 1))
    checks = [((m, NO_VERIFIER), theory_err_mixture(n, d, T, sigma, m, W)) for m in MODES]
    checks.append(((REPLACE, RANDOM_DISCARD), theory_err_replace_discard(n, d, T, k, sigma)))
    ok = True
    for key, th in checks[1:] + checks[:1]:
        st = summarize(res[key].err)
        z = np.abs((st["mean"][1:] - th[1:]) / st["se"][1:]).max()
        ok &= bool(z <= z_crit)
    pool = summarize(res[REAL_POOL].err)
    z_pool = np.abs((pool["mean"][1:] - theory_err_real_only(n, d, T, sigma)[1:]) / pool["se"][1:]).max()
    ok &= bool(z_pool <= z_crit)
    print(f"Theory checks (no verification x3, random-discard replacement, real-only pooling): "
          f"{'PASS' if ok else 'FAIL'} (crit |z| = {z_crit:.2f})")

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    for ax, mode in zip(axes, MODES):
        for ref in (REAL_FIT, REAL_POOL):
            if ref == REAL_POOL and mode != REPLENISH:
                continue  # pooling uses n real batches; only replenishment sees them
            st = summarize(res[ref].err)
            ax.plot(n, st["mean"] / c, REF_STYLE[ref], lw=1.6, color=REF_COLOR, label=REF_LABEL[ref])
        for v in VERIFIERS:
            st = summarize(res[(mode, v)].err)
            ax.fill_between(n, (st["mean"] - st["se"]) / c, (st["mean"] + st["se"]) / c,
                            color=COLORS[v], alpha=0.2, lw=0)
            ax.plot(n, st["mean"] / c, "-", lw=2, color=COLORS[v], marker=MARKERS[v], ms=6,
                    label=method_label(v, None if v == NO_VERIFIER else k, T))
            rows += summary_rows("A", mode, v, n, res[(mode, v)].err / c, "err_over_c")
        style_axis(ax, ylabel=r"test error $\|\hat w_n - w^\star\|^2 / c$" if mode == REPLACE else None,
                   log=True)
        ax.set_title(mode_label(mode, W), fontweight="bold")
    for ref in (REAL_FIT, REAL_POOL):
        rows += summary_rows("A", "reference", ref, n, res[ref].err / c, "err_over_c")
    handles, labels = axes[-1].get_legend_handles_labels()
    labels = [lab + " (replenish panel)" if lab == REF_LABEL[REAL_POOL] else lab for lab in labels]
    shared_legend(fig, handles[2:] + handles[:2], labels[2:] + labels[:2], ncol=5)
    fig.suptitle(f"Baselines, Variant A (fixed $\\sigma$): d={d}, T={T}, {S} seeds; "
                 f"verifiers keep {k}/{T} synthetic labels per generation. Mean ± SE; c = {c:.3f}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "baselines_A.png", dpi=150)
    plt.close(fig)
    write_long_csv(out / "baselines_A_summary.csv", rows)

    print(f"{'error / c at n=' + str(N):<28}" + "".join(f"{m:>14}" for m in MODES))
    for v in VERIFIERS:
        vals = [summarize(res[(m, v)].err)["mean"][-1] / c for m in MODES]
        print(f"  {method_label(v):<26}" + "".join(f"{x:>14.3f}" for x in vals))
    for ref in (REAL_FIT, REAL_POOL):
        print(f"  {REF_LABEL[ref].replace('$', '').replace(chr(92), ''):<26}"
              f"{summarize(res[ref].err)['mean'][-1] / c:>14.3f}")
    print(f"Saved {out / 'baselines_A.png'}, {out / 'baselines_A_summary.csv'}")


def sweep_a(args, out: Path):
    """Final-generation error vs acceptance rate: separates 'fewer' from 'better' labels."""
    d, T, sigma, N, W = args.d, args.T, args.sigma, args.gens, args.weights
    S = args.sweep_seeds
    c = error_scale(d, T, sigma)
    k_min = d + 2
    rates = np.array(sorted({min(1.0, max(k_min, round(r * T)) / T) for r in np.linspace(0.3, 1.0, 8)}))
    print(f"\n=== Acceptance sweep, Variant A: n={N}, seeds={S}, rates={np.round(rates, 2).tolist()} ===")

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    ref_vals = {ref: summarize(simulate(d, T, sigma, N, S, ref, False, seed=args.seed).err)
                for ref in (REAL_FIT, REAL_POOL)}
    for ax, mode in zip(axes, MODES):
        base = summarize(simulate(d, T, sigma, N, S, mode, False, seed=args.seed, weights=W).err)
        for v in (RANDOM_DISCARD, ORACLE):
            means, ses = [], []
            for r in rates:
                st = summarize(simulate(d, T, sigma, N, S, mode, False, seed=args.seed, weights=W,
                                        verifier=v, accept_rate=r).err)
                means.append(st["mean"][-1] / c)
                ses.append(st["se"][-1] / c)
                rows.append(dict(regime=mode, method=v, accept_rate=float(r),
                                 n_accept=n_accepted(T, d, v, r), mean=means[-1], se=ses[-1]))
            means, ses = np.array(means), np.array(ses)
            ax.fill_between(rates, means - ses, means + ses, color=COLORS[v], alpha=0.2, lw=0)
            ax.plot(rates, means, "-", lw=2, color=COLORS[v], marker=MARKERS[v], ms=6,
                    label=method_label(v))
        ax.plot([1.0], [base["mean"][-1] / c], MARKERS[NO_VERIFIER], ms=10, color=COLORS[NO_VERIFIER],
                label="no verification", zorder=5)
        ax.axhline(ref_vals[REAL_FIT]["mean"][-1] / c, ls=":", lw=1.6, color=REF_COLOR,
                   label=REF_LABEL[REAL_FIT])
        if mode == REPLENISH:
            ax.axhline(ref_vals[REAL_POOL]["mean"][-1] / c, ls="--", lw=1.6, color=REF_COLOR,
                       label=f"{REF_LABEL[REAL_POOL]} (n={N})")
        style_axis(ax, xlabel="acceptance rate (fraction of synthetic labels kept)",
                   ylabel=rf"test error at $n={N}$, $/\,c$" if mode == REPLACE else None, log=True)
        ax.set_title(mode_label(mode, W), fontweight="bold")
    handles, labels = axes[-1].get_legend_handles_labels()
    labels = [lab.replace(f"(n={N})", f"at n={N} (replenish panel)") for lab in labels]
    shared_legend(fig, handles, labels, ncol=5)
    fig.suptitle(f"Acceptance sweep, Variant A (fixed $\\sigma$): d={d}, T={T}, {S} seeds, error at n={N}. "
                 "Random discard and oracle keep the same number of labels at each rate; mean ± SE")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "baselines_A_sweep.png", dpi=150)
    plt.close(fig)
    write_long_csv(out / "baselines_A_sweep.csv", rows)
    print(f"Saved {out / 'baselines_A_sweep.png'}, {out / 'baselines_A_sweep.csv'}")


# ---------------------------------------------------------------------------
# Variant B: re-estimated sigma
# ---------------------------------------------------------------------------

def variant_b(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.T, args.sigma, args.gens, args.seeds, args.weights
    k = n_accepted(T, d, RANDOM_DISCARD, args.accept_rate)
    print(f"\n=== Baselines, Variant B (re-estimated sigma): d={d}, T={T}, N={N}, seeds={S}, "
          f"keep {k}/{T} synthetic labels, replenish weights={W} ===")
    res = run_all(args, True)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)
    mark_every = max(1, N // 8)

    rows = []
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for col, mode in enumerate(MODES):
        ax_s, ax_e = axes[0, col], axes[1, col]
        for ref in (REAL_FIT, REAL_POOL):
            if ref == REAL_POOL and mode != REPLENISH:
                continue
            ax_e.plot(n, summarize(res[ref].err)["median"] / c, REF_STYLE[ref], lw=1.6, color=REF_COLOR,
                      label=REF_LABEL[ref] + " (median)")
        ax_s.axhline(1.0, ls=":", lw=1.2, color=REF_COLOR, label=r"true $\sigma^2$")
        for v in VERIFIERS:
            r = res[(mode, v)]
            lab = method_label(v, None if v == NO_VERIFIER else k, T)
            for ax, x, scale in ((ax_s, r.sigma2, sigma**2), (ax_e, r.err, c)):
                st = summarize(x)
                ax.plot(n, st["median"] / scale, "-", lw=2, color=COLORS[v], marker=MARKERS[v],
                        markevery=mark_every, ms=6, label=lab + ": median")
                ax.plot(n, st["mean"] / scale, "--", lw=1, color=COLORS[v], alpha=0.8,
                        label=lab + ": mean")
            rows += summary_rows("B", mode, v, n, r.sigma2 / sigma**2, "sigma2_over_sigma2")
            rows += summary_rows("B", mode, v, n, r.err / c, "err_over_c")
        style_axis(ax_s, xlabel="", ylabel=r"$\hat\sigma_n^2 / \sigma^2$" if col == 0 else None, log=True)
        style_axis(ax_e, ylabel=r"test error $/\, c$" if col == 0 else None, log=True)
        ax_s.set_title(mode_label(mode, W), fontweight="bold")
    for ref in (REAL_FIT, REAL_POOL):
        rows += summary_rows("B", "reference", ref, n, res[ref].err / c, "err_over_c")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[v], marker=MARKERS[v], lw=2, ms=6) for v in VERIFIERS]
    labels = [method_label(v, None if v == NO_VERIFIER else k, T) for v in VERIFIERS]
    handles += [Line2D([], [], color="k", lw=2), Line2D([], [], color="k", lw=1, ls="--"),
                Line2D([], [], color=REF_COLOR, ls=":", lw=1.6),
                Line2D([], [], color=REF_COLOR, ls="--", lw=1.6)]
    labels += ["median", "mean", r"true $\sigma^2$ (top) / real-only fit, median (bottom)",
               "real-only pooling, median (replenish panel)"]
    shared_legend(fig, handles, labels, ncol=4)
    fig.suptitle(f"Baselines, Variant B (re-estimated $\\sigma$): d={d}, T={T}, {S} seeds; verifiers keep "
                 f"{k}/{T} labels. Solid: median, dashed: mean. Top: $\\hat\\sigma_n^2/\\sigma^2$, "
                 f"bottom: error / c (c = {c:.3f})")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "baselines_B.png", dpi=150)
    plt.close(fig)
    write_long_csv(out / "baselines_B_summary.csv", rows)

    print(f"{'median at n=' + str(N):<28}" + "".join(f"{m + ' err/c':>18}{m + ' s2':>16}" for m in MODES))
    for v in VERIFIERS:
        vals = []
        for m in MODES:
            vals += [summarize(res[(m, v)].err)["median"][-1] / c,
                     summarize(res[(m, v)].sigma2)["median"][-1] / sigma**2]
        print(f"  {method_label(v):<26}" + "".join(f"{x:>18.3g}" if i % 2 == 0 else f"{x:>16.3g}"
                                                   for i, x in enumerate(vals)))
    print(f"Saved {out / 'baselines_B.png'}, {out / 'baselines_B_summary.csv'}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=["A", "B", "all"], default="all")
    p.add_argument("--d", type=int, default=10)
    p.add_argument("--T", type=int, default=None, help="default: 50 for A, 20 for B")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--gens", type=int, default=None, help="default: 10 for A, 300 for B")
    p.add_argument("--seeds", type=int, default=None, help="default: 5000 for A, 2000 for B")
    p.add_argument("--sweep-seeds", type=int, default=2000)
    p.add_argument("--no-sweep", action="store_true", help="skip the Variant A acceptance sweep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--accept-rate", type=float, default=0.7,
                   help="fraction of synthetic labels the verifiers keep (default 0.7; must keep > d)")
    p.add_argument("--weights", type=float, nargs=3, default=list(DEFAULT_REPLENISH_WEIGHTS),
                   metavar=("ALPHA", "BETA", "GAMMA"))
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "baselines")
    args = p.parse_args()
    args.weights = tuple(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    defaults = {"A": dict(T=50, gens=10, seeds=5000), "B": dict(T=20, gens=300, seeds=2000)}
    for v in (["A", "B"] if args.variant == "all" else [args.variant]):
        a = argparse.Namespace(**vars(args))
        for key, val in defaults[v].items():
            if getattr(a, key) is None:
                setattr(a, key, val)
        if v == "A":
            variant_a(a, args.out)
            if not args.no_sweep:
                sweep_a(a, args.out)
        else:
            variant_b(a, args.out)


if __name__ == "__main__":
    main()
