# Method 1: batch selection relative to the previous model

[Results and figures](results/RESULTS.md). [Shared data setting](../README.md).

At round $n$, fit candidate subsets $S$ of the 400 mixed arrivals, using only
observed inputs and labels. Use the learner's own previous predictor as reference:

$$\max_{S\subseteq\mathcal A_n}|S|\quad\text{subject to}\quad
\widehat D_{\rm KL}(p_{n-1}\|p_{\hat\theta(S)})\le\delta,
\qquad 12\le|S|\le200.$$

The fit on each selected subset minimizes ordinary mean logistic cross-entropy
plus fixed ridge $10^{-4}$. There is **no predictive-KL penalty in this loss**.
The reference is refreshed after every accepted update; no test label or source
mask is available to the selector.

Search a greedy deletion path from 400 rows down to 12, using influence scores
to rank rows and exact refits to verify KL. Always visit exactly 200 rows. Return
the first threshold-feasible subset with at most 200 rows. This is a heuristic,
not an exact solution of the subset optimization problem.

Compare:

- **Strict:** require the base threshold. If no visited subset qualifies, skip
  the update and keep the previous predictor.
- **Capped:** if the base search fails, choose the budget-valid visited subset
  with smallest KL, permitting at most $2\delta$. Record the actual used threshold.
  If none qualifies, skip. Never train on an infeasible subset.
- **Matched random:** separate autonomous recursive process matching each
  selector's per-round retained count and skipped updates exactly.
- **Method 2 constant KL, $\lambda=10$:** 200 random rows every round, with the
  same previous-model reference in the loss. Compare identical test trajectories.
- Fixed random 200 rows, frozen initialization, and a privileged pooled-real oracle.

Validate $\delta\in\{10^{-4},10^{-3},10^{-2}\}$ independently for each variant
and class condition, using minimum final sampled clean CE on 30 trajectories
(seed 82025). Use 200 test trajectories (seed 92025), 100 rounds, and the shared
80-real/320-synthetic supply. Unlike Method 2's exact 200-row budget, Method 1
has a maximum 200-row budget and may use fewer rows or skip. Retention and skip
rates must accompany test error: freezing every round is not successful learning.

The old fixed-cardinality minimum-KL experiment is separately preserved in
[legacy_fixed_cardinality](results/legacy_fixed_cardinality/README.md). It is not
the same threshold-based method tested here.

```bash
python3 -m unittest week2.method1.tests -v
python3 -m week2.method1.run --resume
python3 -m week2.method1.run --plot-only
python3 -m week2.method1.audit
```

JSON records all validation candidates and selected thresholds. NPZ files contain
parameters, selected row indices (padded by -1), skipped/relaxed flags, counts,
attained KL and evaluation metrics. Failed subset searches do not prove no feasible
subset exists. Purely selecting for agreement can suppress fresh-data correction
or introduce confidence bias; the experiment does not assume success.
