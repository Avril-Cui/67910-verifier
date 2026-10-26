# Method 2: constant KL loss regularization

**New exact training-budget study:** 160 synthetic + 40 new real = 200 training
observations each generation, with no subsampling. Includes the requested
fresh-only baseline and both logistic and Gaussian distribution fitting:
[protocol](fixed_budget/README.md) · [results](fixed_budget/results/RESULTS.md).
Run with `python3 -m week2.method2.fixed_budget.run --resume`.

The rest of this page documents the earlier 400-arrival/subsample experiment.

[Results and figures](results/RESULTS.md). [Shared protocol](../README.md).

Train on the same uniform 200-row subset of 400 current arrivals each round.
Compare $\lambda\in\{1,10,30\}$; 10 remains the original independent validation
choice. The reference is the **previous model**, not the initial model:

$$\min_\theta\ \widehat L_n(\theta)
+\lambda\widehat D_{\rm KL}(p_{n-1}\|p_\theta)
+\frac{10^{-4}}2\|\theta\|^2.$$

The original test cohort uses seed 72025; these results are unchanged by grouping.
Method 1 uses a new cohort and reruns its own constant-KL comparator, so its
report provides the paired cross-method comparison. Do not subtract individual
trajectory errors across the two seed cohorts.

`results/{balanced,minority}/constant_kl_sweep` contains the three independently
recursive lambda trajectories and their original audits. The adjacent
`trajectories.npz` contains only the regularization and reference controls used
in this report. Original mixed-method files and shards are preserved in
`../archive/original_runs`. Scheduled KL and obsolete selection presentation
remain in the archived full comparison, not the active figures.

```bash
python3 -m week2.method2.run
python3 -m week2.method2.run --sweep
```

The first command renders saved results; the second resumes the original sweep
with configuration/hash checks. Shared simulation and convex solvers remain in
`week2/core.py` and `classification/` to avoid duplicating mathematical code.
