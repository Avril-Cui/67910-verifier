"""Count-matched oracle and random-selection experiments for recursive regression.

Random discard and the oracle keep the same number of synthetic labels
per generation (--k, or --accept-rate times M). The oracle applies a fixed
absolute-error threshold, then samples uniformly among passing candidates.
It never ranks candidates by their error. Too few passing candidates is an error.

Reference levels (no recursion): real-only fit (w_hat_1, never retrained) and
real-only pooling (OLS on every real batch used so far; the fair comparison for
replenishment, which sees the same real batches).

Usage:
    python run_baselines.py --N0 50 --M 1000 --k 35 --oracle-threshold 0.1 --no-sweep
    python run_baselines.py --T 50 --oracle-threshold inf --no-sweep
    # Remove --no-sweep to compare selected counts up to the specified k.

Outputs (in --out, default ./results/baselines):
    baselines_A.png        Variant A: error vs generation, one panel per regime
    baselines_A_sweep.png  Variant A: final error vs selected count k
    baselines_B.png        Variant B: sigma_hat^2 and error vs generation (medians)
    baselines_{A,B}_summary.csv, baselines_A_sweep.csv (long format)
"""

from __future__ import annotations

import os

# The batched solves are tiny (d x d), so multithreaded BLAS mostly adds overhead
# Set these before importing numpy; explicitly exported values take precedence.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from util.stats import bonferroni_z, summarize
from util.csv_io import write_long_csv, summary_rows
from util.plotting import style_axis, shared_legend
from linear.labels import mode_label, method_label
from linear.verifiers import DEFAULT_ORACLE_THRESHOLD

from linear.linreg_recursion import (
    DEFAULT_REPLENISH_WEIGHTS,
    MODES,
    ORACLE,
    RANDOM_DISCARD,
    REAL_FIT,
    REAL_POOL,
    REPLACE,
    REPLENISH,
    error_scale,
    n_accepted,
    simulate,
    theory_err_real_only,
)

# Fixed categorical colors and distinct markers provide a
# second encoding. Color = method; each regime gets its own panel.
COMPARISON_VERIFIERS = (RANDOM_DISCARD, ORACLE)
COLORS = {RANDOM_DISCARD: "#eb6834", ORACLE: "#1baf7a"}
MARKERS = {RANDOM_DISCARD: "s", ORACLE: "^"}
REF_COLOR = "#6b6b6b"
REF_STYLE = {REAL_FIT: ":", REAL_POOL: "--"}


REF_LABEL = {REAL_FIT: r"real-only fit ($\hat w_1$)", REAL_POOL: "real-only pooling"}


def matched_k(args):
    return (args.k if args.k is not None else
            n_accepted(args.candidate_size, args.d, RANDOM_DISCARD, args.accept_rate))


def simulation_options(args, k=None):
    return dict(initial_size=args.initial_size, candidate_size=args.candidate_size,
                k=matched_k(args) if k is None else k, oracle_threshold=args.oracle_threshold)


def write_summary(path, rows, args):
    for row in rows:
        row.update(N0=args.initial_size, M=args.candidate_size, k=row.get("n_accept", matched_k(args)),
                   oracle_threshold=args.oracle_threshold, seed=args.seed,
                   d=args.d, sigma=args.sigma, generations=args.gens,
                   simulations=args.sweep_seeds if "n_accept" in row else args.seeds,
                   alpha=args.weights[0], beta=args.weights[1], gamma=args.weights[2],
                   replenishment_protocol="normalized_fresh_real", input_design="fixed")
    write_long_csv(path, rows)


def run_all(args, reestimate):
    d, T, sigma, N, S, W = args.d, args.initial_size, args.sigma, args.gens, args.seeds, args.weights
    out = {}
    for mode in MODES:
        for v in COMPARISON_VERIFIERS:
            out[(mode, v)] = simulate(d, T, sigma, N, S, mode, reestimate, seed=args.seed, weights=W,
                                      verifier=v, **simulation_options(args))
    for ref in (REAL_FIT, REAL_POOL):
        out[ref] = simulate(d, T, sigma, N, S, ref, reestimate, seed=args.seed, **simulation_options(args))
    return out


# ---------------------------------------------------------------------------
# Variant A: fixed sigma
# ---------------------------------------------------------------------------

def variant_a(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.initial_size, args.sigma, args.gens, args.seeds, args.weights
    k = matched_k(args)
    print(f"\n=== Baselines, Variant A (fixed sigma): d={d}, N={N}, seeds={S}, "
          f"N0={T}, M={args.candidate_size}, k={k}, oracle threshold={args.oracle_threshold:g}, weights={W} ===")
    res = run_all(args, False)
    c = error_scale(d, T, sigma)
    n = np.arange(1, N + 1)

    # Count-matched random replacement and real pooling have valid theory checks.
    # Unfiltered reproduction checks remain in run_experiments.py.
    checks = []
    if k > d + 1:
        checks.append(((REPLACE, RANDOM_DISCARD), c + (n - 1) * error_scale(d, k, sigma)))
    checks.append((REAL_POOL, theory_err_real_only(n, d, T, sigma)))
    if N > 1:
        z_crit = bonferroni_z(len(checks) * (N - 1))
        ok = True
        for key, th in checks:
            st = summarize(res[key].err)
            z = np.abs((st["mean"][1:] - th[1:]) / st["se"][1:]).max()
            ok &= bool(z <= z_crit)
            print(f"  theory {key}: max |z|={z:.2f}")
        print(f"Applicable theory checks: {'PASS' if ok else 'FAIL'} (crit |z| = {z_crit:.2f})")

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    for ax, mode in zip(axes, MODES):
        for ref in (REAL_FIT, REAL_POOL):
            if ref == REAL_POOL and mode != REPLENISH:
                continue  # pooling uses n real batches; only replenishment sees them
            st = summarize(res[ref].err)
            ax.plot(n, st["mean"] / c, REF_STYLE[ref], lw=1.6, color=REF_COLOR, label=REF_LABEL[ref])
        for v in COMPARISON_VERIFIERS:
            st = summarize(res[(mode, v)].err)
            ax.fill_between(n, (st["mean"] - st["se"]) / c, (st["mean"] + st["se"]) / c,
                            color=COLORS[v], alpha=0.2, lw=0)
            ax.plot(n, st["mean"] / c, "-", lw=2, color=COLORS[v], marker=MARKERS[v], ms=6,
                    label=method_label(v, k, args.candidate_size))
            rows += summary_rows("A", mode, v, n, res[(mode, v)].err / c, "err_over_c")
            if v == ORACLE:
                rows += summary_rows("A", mode, v, n, res[(mode, v)].eligible_counts, "eligible_count")
        style_axis(ax, ylabel=r"test error $\|\hat w_n - w^\star\|^2 / c$" if mode == REPLACE else None,
                   log=True)
        ax.set_title(mode_label(mode, W), fontweight="bold")
    for ref in (REAL_FIT, REAL_POOL):
        rows += summary_rows("A", "reference", ref, n, res[ref].err / c, "err_over_c")
    handles, labels = axes[-1].get_legend_handles_labels()
    labels = [lab + " (replenish panel)" if lab == REF_LABEL[REAL_POOL] else lab for lab in labels]
    shared_legend(fig, handles[2:] + handles[:2], labels[2:] + labels[:2], ncol=4)
    fig.suptitle(f"Baselines, Variant A (fixed $\\sigma$): d={d}, N0={T}, M={args.candidate_size}, {S} seeds; "
                 f"uniform k={k}; oracle threshold={args.oracle_threshold:g}. Mean ± SE; c = {c:.3f}")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "baselines_A.png", dpi=150)
    plt.close(fig)
    write_summary(out / "baselines_A_summary.csv", rows, args)

    print(f"{'error / c at n=' + str(N):<28}" + "".join(f"{m:>14}" for m in MODES))
    for v in COMPARISON_VERIFIERS:
        vals = [summarize(res[(m, v)].err)["mean"][-1] / c for m in MODES]
        print(f"  {method_label(v):<26}" + "".join(f"{x:>14.3f}" for x in vals))
    for ref in (REAL_FIT, REAL_POOL):
        print(f"  {REF_LABEL[ref].replace('$', '').replace(chr(92), ''):<26}"
              f"{summarize(res[ref].err)['mean'][-1] / c:>14.3f}")
    print(f"Saved {out / 'baselines_A.png'}, {out / 'baselines_A_summary.csv'}")


def sweep_a(args, out: Path):
    """Compare fixed selected counts k at a fixed candidate budget and tolerance."""
    d, T, sigma, N, W = args.d, args.initial_size, args.sigma, args.gens, args.weights
    S = args.sweep_seeds
    c = error_scale(d, T, sigma)
    # Sweep training counts up to the configured k, not larger fractions of M.
    counts = np.unique(np.rint(np.linspace(min(d + 2, matched_k(args)), matched_k(args), 8)).astype(int))
    rates = counts / args.candidate_size
    print(f"\n=== Selected-count sweep, Variant A: n={N}, seeds={S}, k={counts.tolist()} ===")

    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    ref_vals = {ref: summarize(simulate(d, T, sigma, N, S, ref, False, seed=args.seed, **simulation_options(args)).err)
                for ref in (REAL_FIT, REAL_POOL)}
    for ax, mode in zip(axes, MODES):
        for v in (RANDOM_DISCARD, ORACLE):
            means, ses = [], []
            for k_sweep, r in zip(counts, rates):
                st = summarize(simulate(d, T, sigma, N, S, mode, False, seed=args.seed, weights=W,
                                        verifier=v, **simulation_options(args, k=int(k_sweep))).err)
                means.append(st["mean"][-1] / c)
                ses.append(st["se"][-1] / c)
                rows.append(dict(regime=mode, method=v, accept_rate=float(r),
                                 n_accept=int(k_sweep), mean=means[-1], se=ses[-1]))
            means, ses = np.array(means), np.array(ses)
            ax.fill_between(counts, means - ses, means + ses, color=COLORS[v], alpha=0.2, lw=0)
            ax.plot(counts, means, "-", lw=2, color=COLORS[v], marker=MARKERS[v], ms=6,
                    label=method_label(v))
        ax.axhline(ref_vals[REAL_FIT]["mean"][-1] / c, ls=":", lw=1.6, color=REF_COLOR,
                   label=REF_LABEL[REAL_FIT])
        if mode == REPLENISH:
            ax.axhline(ref_vals[REAL_POOL]["mean"][-1] / c, ls="--", lw=1.6, color=REF_COLOR,
                       label=f"{REF_LABEL[REAL_POOL]} (n={N})")
        style_axis(ax, xlabel="selected training count k",
                   ylabel=rf"test error at $n={N}$, $/\,c$" if mode == REPLACE else None, log=True)
        ax.set_title(mode_label(mode, W), fontweight="bold")
    handles, labels = axes[-1].get_legend_handles_labels()
    labels = [lab.replace(f"(n={N})", f"at n={N} (replenish panel)") for lab in labels]
    shared_legend(fig, handles, labels, ncol=4)
    fig.suptitle(f"Selected-count sweep, Variant A (fixed $\\sigma$): d={d}, N0={T}, M={args.candidate_size}, {S} seeds, error at n={N}. "
                 f"Uniform k after filtering; oracle threshold={args.oracle_threshold:g}; mean ± SE")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out / "baselines_A_sweep.png", dpi=150)
    plt.close(fig)
    write_summary(out / "baselines_A_sweep.csv", rows, args)
    print(f"Saved {out / 'baselines_A_sweep.png'}, {out / 'baselines_A_sweep.csv'}")


# ---------------------------------------------------------------------------
# Variant B: re-estimated sigma
# ---------------------------------------------------------------------------

def variant_b(args, out: Path):
    d, T, sigma, N, S, W = args.d, args.initial_size, args.sigma, args.gens, args.seeds, args.weights
    k = matched_k(args)
    print(f"\n=== Baselines, Variant B (re-estimated sigma): d={d}, N={N}, seeds={S}, "
          f"N0={T}, M={args.candidate_size}, k={k}, oracle threshold={args.oracle_threshold:g}, weights={W} ===")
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
        for v in COMPARISON_VERIFIERS:
            r = res[(mode, v)]
            lab = method_label(v, k, args.candidate_size)
            for ax, x, scale in ((ax_s, r.sigma2, sigma**2), (ax_e, r.err, c)):
                st = summarize(x)
                ax.plot(n, st["median"] / scale, "-", lw=2, color=COLORS[v], marker=MARKERS[v],
                        markevery=mark_every, ms=6, label=lab + ": median")
                ax.plot(n, st["mean"] / scale, "--", lw=1, color=COLORS[v], alpha=0.8,
                        label=lab + ": mean")
            rows += summary_rows("B", mode, v, n, r.sigma2 / sigma**2, "sigma2_over_sigma2")
            rows += summary_rows("B", mode, v, n, r.err / c, "err_over_c")
            if v == ORACLE:
                rows += summary_rows("B", mode, v, n, r.eligible_counts, "eligible_count")
        style_axis(ax_s, xlabel="", ylabel=r"$\hat\sigma_n^2 / \sigma^2$" if col == 0 else None, log=True)
        style_axis(ax_e, ylabel=r"test error $/\, c$" if col == 0 else None, log=True)
        ax_s.set_title(mode_label(mode, W), fontweight="bold")
    for ref in (REAL_FIT, REAL_POOL):
        rows += summary_rows("B", "reference", ref, n, res[ref].err / c, "err_over_c")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[v], marker=MARKERS[v], lw=2, ms=6) for v in COMPARISON_VERIFIERS]
    labels = [method_label(v, k, args.candidate_size) for v in COMPARISON_VERIFIERS]
    handles += [Line2D([], [], color="k", lw=2), Line2D([], [], color="k", lw=1, ls="--"),
                Line2D([], [], color=REF_COLOR, ls=":", lw=1.6),
                Line2D([], [], color=REF_COLOR, ls="--", lw=1.6)]
    labels += ["median", "mean", r"true $\sigma^2$ (top) / real-only fit, median (bottom)",
               "real-only pooling, median (replenish panel)"]
    shared_legend(fig, handles, labels, ncol=4)
    fig.suptitle(f"Baselines, Variant B (re-estimated $\\sigma$): d={d}, N0={T}, M={args.candidate_size}, {S} seeds; verifiers keep "
                 f"k={k}; oracle threshold={args.oracle_threshold:g}. Solid: median, dashed: mean. Top: $\\hat\\sigma_n^2/\\sigma^2$, "
                 f"bottom: error / c (c = {c:.3f})")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "baselines_B.png", dpi=150)
    plt.close(fig)
    write_summary(out / "baselines_B_summary.csv", rows, args)

    print(f"{'median at n=' + str(N):<28}" + "".join(f"{m + ' err/c':>18}{m + ' s2':>16}" for m in MODES))
    for v in COMPARISON_VERIFIERS:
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
    p.add_argument("--T", type=int, default=50, help="fallback for N0 and M (default: 50, both variants)")
    p.add_argument("--N0", dest="initial_size", type=int, default=None,
                   help="initial and fresh-real batch size (defaults to --T)")
    p.add_argument("--M", dest="candidate_size", type=int, default=None,
                   help="synthetic candidates each generation (defaults to --T)")
    p.add_argument("--k", type=int, default=None,
                   help="exact uniform sample count for random/oracle; overrides --accept-rate")
    p.add_argument("--oracle-threshold", type=float, default=DEFAULT_ORACLE_THRESHOLD,
                   help="absolute error tolerance before uniform sampling (default: 0.1)")
    p.add_argument("--sigma", type=float, default=1.0)
    p.add_argument("--gens", type=int, default=10, help="generations including initial fit (default: 10, both variants)")
    p.add_argument("--seeds", type=int, default=5000, help="simulations (default: 5000, both variants)")
    p.add_argument("--sweep-seeds", type=int, default=2000)
    p.add_argument("--no-sweep", action="store_true", help="skip the Variant A acceptance sweep")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--accept-rate", type=float, default=0.7,
                   help="fallback k/M when --k is omitted (default 0.7; k must exceed d)")
    p.add_argument("--weights", type=float, nargs=3, default=list(DEFAULT_REPLENISH_WEIGHTS),
                   metavar=("ALPHA", "BETA", "GAMMA"))
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "results" / "baselines")
    args = p.parse_args()
    if np.isnan(args.oracle_threshold) or args.oracle_threshold < 0:
        p.error("--oracle-threshold must be nonnegative (or inf)")
    args.weights = tuple(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    for v in (["A", "B"] if args.variant == "all" else [args.variant]):
        a = argparse.Namespace(**vars(args))
        if a.initial_size is None:
            a.initial_size = a.T
        if a.candidate_size is None:
            a.candidate_size = a.T
        if not a.d < matched_k(a) <= a.candidate_size:
            p.error("need d < k <= M")
        if v == "A":
            variant_a(a, args.out)
            if not args.no_sweep:
                sweep_a(a, args.out)
        else:
            variant_b(a, args.out)


if __name__ == "__main__":
    main()
