# Method 1: capped mean filtering with variance preservation

Method 1 selects synthetic rows before training. Variant A constrains mean drift
only; Variant B also checks the next training mixture's variance and permits
capped mean-threshold relaxation after an unsuccessful greedy search. This file
specifies the current implementation. Superseded combined-score experiments and
pilot outputs have been removed.

## Setup and reference

Inputs are fixed across generations: one Gaussian design $X\in\mathbb R^{T\times d}$
per trajectory, shared by real and synthetic batches ($N_0=M=T$). Real labels are
$Xw^\star+\sigma E$. Generation 1 is OLS on the initial real sample.

Each subsequent generation draws candidates
$\hat Y_n=X\hat w_{n-1}+s_{n-1}E_n$:

- **A:** $s_{n-1}=\sigma$, the fixed true noise standard deviation.
- **B:** $s_{n-1}=\hat\sigma_{n-1}$, the preceding training mixture's fitted residual
  standard deviation.

The verifier uses only available real observations, never $w^\star$:

$$\hat w_{\mathrm{ref},n}=\mathrm{OLS}(\text{all real rows seen}),\qquad
s_{0,n}^2=\frac{\mathrm{RSS}_{\mathrm{ref},n}}{N_{\mathrm{real},n}-d},\qquad
\Sigma_x=X^\top X/T.$$

Replacement and accumulation receive no new real observations, so their reference
stays fixed. Replenishment adds a fresh real batch to the pooled reference before
selection. Unfiltered and random controls have the same real-data access.

## Constraints

For the OLS coefficient $w_S$ of selected candidate rows, define

$$D_\mu(S)=\frac{(w_S-\hat w_{\mathrm{ref},n})^\top\Sigma_x
(w_S-\hat w_{\mathrm{ref},n})}{2s_{0,n}^2},\qquad
\rho_n(S)=\frac{\hat\sigma_{\mathrm{mix},n}^2(S)}{s_{0,n}^2}.$$

A requires only $D_\mu(S)\le\delta_\mu$. Its generator always uses the true variance;
selected training residuals do not set the next noise scale. The verifier still
normalizes mean drift by the real-reference estimate $s_0^2$.

B initially requires both

$$D_\mu(S)\le\delta_\mu,\qquad |\log\rho_n(S)|\le\varepsilon_v.$$

The default $\varepsilon_v=\log(1.25)$ gives a variance-ratio band $[0.8,1.25]$.
This is a specified fidelity tolerance, not a confidence interval. The variance
is that of the **whole next training mixture**, not merely the selected batch.
A lower prediction error alone does not establish variance preservation.

Calibrate the mean threshold as the $q$-quantile of $\chi_d^2/(2M)$ for full batches
sampled from the fitted reference model on the shared inputs. Lower $q$ is stricter.
The calibration does not describe the joint rejection rate of both constraints,
and does not retain its quantile interpretation after adaptive relaxation.

## Greedy selection and cap

Start with all $M$ candidates. For B, delete the row minimizing

$$V(S)=\max\left\{D_\mu(S)/\delta_\mu,
                         |\log\rho_n(S)|/\varepsilon_v\right\};$$

A uses just the mean part. Stop at the first subset passing the original checks,
or at $n_{\min}=\max(d+2,\min(2d,\lfloor M/2\rfloor))$. This is a search along one
greedy path, not a proof that a globally largest feasible subset was found.

If the original search fails in B:

1. Look back at visited subsets, including the full batch, satisfying the unchanged
   variance band.
2. Choose the one with the lowest mean score; ties keep the larger subset.
3. Accept it only if $D_\mu(S)\le C\delta_{\mu,\mathrm{base}}$, using
   $\delta_{\mu,\mathrm{used}}=\max(\delta_{\mu,\mathrm{base}},D_\mu(S))$.

**The default cap is $C=2$:** the mean threshold may at most double. It never
changes the variance band. $C=1$ disables adaptation. A never relaxes its mean
threshold. Infinite thresholds disable their constraints, while a zero base mean
threshold cannot be relaxed to a positive value by a finite multiplicative cap.

If no candidate qualifies, `--on-infeasible best` (default) trains on the visited
subset with the smallest original $V$, but flags the round infeasible. `keep_min`
uses the terminal subset; `raise` stops instead. An infeasible round can affect
future noise generation. A fixed variance band is enforced on accepted rounds;
the fallback policy does not guarantee preservation in every round.

## Training regimes and variance computation

- **Replace:** train on selected rows only, with unit weights.
- **Accumulate:** retain all previous training rows and add selected rows, all with
  unit weights. The selected batch's share follows from its retained row count.
- **Replenish:** selected rows, previous mixture, and fresh real rows have fixed
  masses $(\alpha,\beta,\gamma)=(0.4,0.4,0.2)$. Each source is normalized before
  applying its mass, so deleting rows does not change these source proportions.

Weighted least squares and residual variance are computed from incremental QR
roots. With row weights $\omega_i$, $G=\sum_i\omega_i x_ix_i^\top$ and
$K=\sum_i\omega_i^2x_ix_i^\top$,

$$\hat\sigma_{\mathrm{mix}}^2=
\frac{\mathrm{RSS}_{\mathrm{weighted}}}
     {\sum_i\omega_i-\operatorname{tr}(G^{-1}K)}.$$

Greedy single-row deletions use exact rank-one updates, including replenishment's
change in selected-row weights. Selection can bias residual variance estimates;
the denominator is not interpreted as a chi-square parameter for weighted or
adaptively selected data. The final diagnostics use the actual QR-fitted mixture
variance that feeds the generator.

## Validation, controls and diagnostics

The default run uses $d=10$, $\sigma=1$, 50 generations, 200 validation and 200 test
trajectories, A with $T=50$, B with $T=20$, and
$q\in\{0.9,0.7,0.5,0.3,0.2,0.1,0.05,0.02\}$. The cap and variance band are fixed
before the run; optional tolerance sweeps are supported.

For B, a setting is validation-eligible if at most 5% of filtered validation
rounds fail the **used** constraints and the median variance ratio lies in the
specified band at every filtered generation. Among eligible settings, choose the
lowest validation final error; ties prefer larger $q$, then tighter variance
bands. A chooses by validation error alone. Test seeds never select thresholds.
If no B setting qualifies, choose the least-failing validation setting and mark
it exploratory in JSON, the summary and figures.

Each variant/regime has an unfiltered control and a matched random-discard control
using exactly the filter's per-trajectory, per-generation selected counts. An
additional real-only reference shows the error from using the available real
observations alone. Error is excess population prediction MSE
$\|\hat w_n-w^\star\|^2$, in units of $c=\sigma^2d/(T-d-1)$.

Report original-threshold failures, accepted relaxation rates, mean/max relaxation
factors, remaining failures, variance failures, and median mixture/reference
variance. `base_feasible` checks the original thresholds; `feasible` checks the
used mean threshold and original variance band. `relaxed` and
`mean_threshold_used` make the compromise explicit. Generation 1 is initialization.
Predictive KL uses true $\sigma^2$ for A and fitted mixture variance for B.

## Running and saved outputs

```bash
# Canonical A/B experiment with the capped method.
python3 run_method1.py

# Redraw figures without rerunning simulations.
python3 run_method1.py --plot-only

# Optional fixed-threshold control; save separately when studying the cap.
python3 run_method1.py --mean-relaxation-cap 1 --out /tmp/method1_fixed

# Stop rather than training on a remaining failed selection.
python3 run_method1.py --variant B --on-infeasible raise --out /tmp/method1_strict
```

All current results live in `results/method1/`:

- `overview.png`: A/B test-error comparison across all three regimes.
- `method1_<regime>.png`: error plus row-count, threshold, failure and variance diagnostics.
- `variance_B.png`: candidate, selected-batch and mixture variance ratios, with the allowed band.
- `sweep_A.png`, `sweep_B.png`: threshold sweeps; figures use the chosen variance tolerance.
- `summary.csv`: the validation-chosen settings and test results for all six cases.
- `sweep_<variant>.csv`: every tested threshold setting, including unsuccessful ones.
- `curves_<variant>.csv`: per-generation means, SEs, medians and quartiles for chosen settings.
- `trajectories_<variant>.npz`: chosen filter/control trajectories and constraint diagnostics.
- `run_<variant>.json`: exact configuration, chosen settings and random streams.

Calibration uses seed + 10000, validation seed + 20000, test seed (default 0), fresh
real labels stream [seed,1], and random discard stream [seed,7]. The code uses fixed
shared inputs, a pooled real reference, a conditional mean score and separate
variance constraint: these are explicit adaptations of the project plan's original
fixed-reference, mixture-level forward-KL proposal.

## Current results

Default run: 50 generations, 200 validation and 200 test trajectories, seed 0,
$d=10$, A: $T=50$, B: $T=20$, cap 2 for B, variance band $[0.8,1.25]$.
All errors below are in units of each variant's $c$. Mean ± one standard error
across test trajectories; failures and relaxations are fractions of filtered
rounds across all generations and trajectories.

| Variant | Regime | Chosen q | Method 1 error/c | Unfiltered | Matched random | Failed rounds | Relaxed rounds | B median variance/reference | Validation eligible |
|---|---|---|---|---|---|---|---|---|---|
| A | replace | 0.02 | 1.358 ± 0.052 | 47.691 | 60.542 | 0.63% | 0.00% | not constrained | not required |
| A | accumulate | 0.02 | 1.059 ± 0.040 | 1.648 | 1.631 | 0.41% | 0.00% | not constrained | not required |
| A | replenish | 0.02 | 0.124 ± 0.004 | 0.528 | 0.605 | 0.39% | 0.00% | not constrained | not required |
| B | replace | 0.9 | 2.631 ± 0.131 | 40.790 | 41.327 | 3.18% | 27.52% | 0.997 | yes |
| B | accumulate | 0.9 | 1.454 ± 0.082 | 1.627 | 1.649 | 8.93% | 0.92% | 0.808 | **no** |
| B | replenish | 0.9 | 0.462 ± 0.020 | 0.624 | 0.657 | 2.87% | 1.20% | 0.902 | yes |

Mean test error is lower than unfiltered and matched random training in all six
validation-chosen cases. B accumulation remains **exploratory**: no swept setting
meets the validation fidelity requirement, and its chosen setting still has about
9% failed rounds. Its median variance ratio is near the band's lower edge.
Replacement and replenishment in B pass the validation eligibility rule, but their
remaining fallback rounds mean preservation is not guaranteed for every trajectory.

The strictest B settings can be highly unstable and are marked validation-ineligible
in the sweep figures. For example, replacement at $q=0.02$ has mean final error
around $1.79\times10^7c$ and approximately 80% failed rounds. This is why selecting
on prediction error alone or assuming all hyperparameters preserve distributions
would be misleading. The complete grid is retained in the current sweep CSVs.

Tests verify explicit OLS/weighted refits, null calibration, pooled references,
matching controls, exact variance feedback, and bounded relaxation. Cleanup was
also checked against the prior capped implementation in 18 configurations across
all regimes, both variants and caps 1, 2 and 4; the numerical outputs agree.
