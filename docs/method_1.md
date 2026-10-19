# Method 1: KL-guided batch selection — implementation plan

Method 1 filters each synthetic candidate batch before it enters training: it keeps the largest subset of candidate rows whose fitted distribution stays close to a reference distribution estimated from real data. In this method, only *which* synthetic rows train the next model changes.

**Current default (Section 11): Variant A uses the mean term only. Variant B uses
separate mean and next-mixture variance constraints.** Sections 2-10 describe the
earlier combined-score experiments, retained as ablations. Their saved results in
`results/method1/` do not describe the new default.

## 1. Setting

Fixed-design linear regression, as in the baselines:

- Inputs $X\in\mathbb R^{T\times d}$ with i.i.d. $\mathcal N(0, I)$ rows, fixed across
  generations and shared by real and synthetic rows ($N_0 = M = T$ by default);
  truth $w^\star\sim\mathcal N(0, I)$; $A = (X^\top X)^{-1}X^\top$.
- Generation 1 is OLS on the initial real sample $Y_1 = Xw^\star + \sigma E_1$.
- Generation $n\ge 2$ draws a candidate batch $B_n$ of $M$ rows (i.e., candidate synthetic data from the previous generation) with labels
  $\hat Y_n = X\hat w_{n-1} + s_{n-1}E_n$, where $s_{n-1} = \sigma$ (Variant A) or
  $\hat\sigma_{n-1}$, the previous weighted residual standard deviation (Variant B).
- Method 1 selects $S_n\subseteq B_n$. Each model is a weighted least-squares fit,
  $\hat w_n = \arg\min_w \sum_i \omega_i (y_i - x_i^\top w)^2$, and the regime decides
  which rows enter the sum and with what weights $\omega_i$. A source's *share* is
  its total weight divided by the total weight of all rows; the shares are the
  $\alpha_n, \beta_n, \gamma_n$ of $P_n = \alpha_n Q_n + \beta_n P_{n-1} + \gamma_n P_0$.
  - replacement: train on $S_n$ only, every row with weight $1$;
  - accumulation: keep every previous training row and add $S_n$, every row with
    weight $1$. With $N$ stored rows the shares follow from the row counts:
    $\alpha_n = |S_n|/(N+|S_n|)$ for the new batch and $\beta_n = N/(N+|S_n|)$ for the
    stored rows. So each new batch matters less over time (about $1/n$), and
    dropping rows lowers the synthetic share;
  - replenishment: shares fixed in advance, $(\alpha, \beta, \gamma) = (0.4, 0.4, 0.2)$
    by default, for the selected batch, the previous mixture, and a fresh real
    batch $Y^{\mathrm{real}}_n = Xw^\star + \sigma E'_n$. The batch's share is $\alpha$
    however many rows survive (each gets weight $\alpha/|S_n|$), so dropping rows
    spreads the same share over fewer rows.
- Error is the population excess risk $\|\hat w_n - w^\star\|^2$, reported in units of
  $c = \sigma^2 d/(T-d-1)$, the expected error of the real-only fit on $Y_1$.
- $w^\star$ is used only to simulate real observations, never by the selector.

## 2. Method

### 2.1 Reference: all real data seen so far

$$\hat w_{\mathrm{ref},n} = \arg\min_w \sum_{\text{real rows up to } n}\left(y - x^\top w\right)^2,
\qquad s_{0,n}^2 = \frac{\mathrm{RSS}_{\mathrm{ref},n}}{N_{\mathrm{real},n} - d},
\qquad \Sigma_x = \frac{X_{\mathrm{ref}}^\top X_{\mathrm{ref}}}{N_{\mathrm{ref}}}.$$

- Replacement and accumulation receive no new real data, so the reference is the
  fit to $(X, Y_1)$ at every generation.
- Replenishment adds each fresh real batch to the reference, including
  generation $n$'s (it is sampled before selection). With shared $X$ and $k$ real
  batches $Y^{(1)},\dots,Y^{(k)}$, $\hat w_{\mathrm{ref}} = A\,\frac1k\sum_{j=1}^k Y^{(j)}$,
  with error $\approx\sigma^2\,\mathrm{tr}\big((X^\top X)^{-1}\big)/k$.
- The reference uses only labels the unfiltered baseline also trains on, so
  comparisons with the baselines use the same real data.

### 2.2 Constraint on the candidate batch

$$\max_{S\subseteq B_n}|S|\quad\text{s.t.}\quad D\big(\widehat P_0^{(n)},\,\widehat Q(S)\big)\le\delta,\qquad |S|\ge n_{\min},$$

where $\widehat Q(S)$ is the conditional Gaussian fitted to the selected rows. The
constraint is on the batch, not on the whole next training mixture, so every
batch is checked with the same strength in every regime and generation.

### 2.3 Statistic

Fit OLS on $S$: $w_S$ and $s_S^2 = \mathrm{RSS}_S/(|S| - d)$. Let
$\Delta_S = (w_S - \hat w_{\mathrm{ref}})^\top\Sigma_x(w_S - \hat w_{\mathrm{ref}})$ and
$r_S = s_S^2/s_0^2$. Then

$$D(S) = \underbrace{\frac12\,\frac{\Delta_S}{s_0^2}}_{\text{slope error, reference noise units}}
\;+\; \underbrace{\frac14\left(r_S + \frac1{r_S} - 2\right)}_{\text{symmetric variance mismatch}}.$$

- The first term is the KL between the conditionals $\mathcal N(x^\top\hat w_{\mathrm{ref}}, s_0^2)$
  and $\mathcal N(x^\top w_S, s_0^2)$, averaged over the reference design. It divides by
  $s_0^2$, so extra noise in the batch cannot excuse a wrong slope.
- The second term is the Jeffreys divergence between $\mathcal N(0, s_0^2)$ and
  $\mathcal N(0, s_S^2)$. It takes the same value at $r$ and $1/r$, so it penalizes noise
  inflation and noise collapse equally.
- $D = 0$ iff $w_S = \hat w_{\mathrm{ref}}$ and $s_S^2 = s_0^2$; for fixed $\Delta_S$ it is
  minimized at $s_S^2 = s_0^2$.

### 2.4 Threshold

Null hypothesis: the batch was generated by the reference model, i.e. labels
$X\hat w_{\mathrm{ref}} + s_0\varepsilon$ on the candidate inputs. When candidate inputs
equal reference inputs ($N_0 = M$),

$$\frac{\Delta}{s_0^2}\sim\frac{\chi^2_d}{M},\qquad r\sim\frac{\chi^2_{M-d}}{M-d},\qquad\text{independent},$$

and $\delta(q)$ is the $q$-quantile of
$\dfrac{\chi^2_d}{2M} + \dfrac14\left(r + \dfrac1r - 2\right)$ for the full batch.

- It depends only on $d$ and $M$: one threshold for every regime, generation and
  both variants. Otherwise (candidate inputs differ from reference inputs) compute
  the same quantile by simulation.
- Lower $q$ is stricter; $1-q$ is the rate at which a batch drawn from the
  reference model itself gets trimmed.
- For $d = 10$, $M = 50$ (Monte Carlo, $10^6$ draws):

| $q$ | $0.9$ | $0.5$ | $0.3$ | $0.1$ | $0.05$ |
| --- | --- | --- | --- | --- | --- |
| $\delta$ | $0.178$ | $0.106$ | $0.084$ | $0.057$ | $0.047$ |

- $q$ is a hyperparameter chosen per regime on validation seeds (Section 4).

### 2.5 Selection algorithm

Greedy backward elimination:

1. Start with all $M$ candidates. If $D\le\delta$, keep them all.
2. Otherwise evaluate every single-row deletion with a rank-one OLS downdate and
   remove the row giving the smallest $D$ (ties: original order).
3. Repeat until $D\le\delta$ or $|S| = n_{\min}$.

Cost is $O(Md^3)$ per step. The minimum size is
$n_{\min} = \max\big(d+2,\ \min(2d,\ \lfloor M/2\rfloor)\big)$, so the selected fit
keeps about $d$ residual degrees of freedom. If no set on the path meets $\delta$,
`on_infeasible` decides: `best` (default) keeps the lowest-$D$ set on the path,
which is never worse than the full batch; `keep_min` keeps the $n_{\min}$-row set;
`raise` stops. Failed rounds are flagged and counted, never reported as satisfying
the constraint.

## 3. Why these choices

1. **Batch, not mixture.** Constraining the whole training mixture (the project
   plan's Eq. 2) dilutes the batch in accumulation: at generation $n$ the batch is at
   most $1/n$ of the mixture, and the mixture contains $Y_1$, which is the reference.
   Deleting rows then barely moves the statistic. Preliminary mixture-level runs
   kept $49.995$ of $50$ rows per generation in accumulation at $q = 0.9$.
2. **Reference pools all real data.** Anchoring replenishment to $Y_1$ alone pulls
   the model toward an estimator with error $\approx c$, although unfiltered
   replenishment already reaches $\approx 0.56c$ and the pooled real labels give
   $\approx c/10$ by generation $10$. Preliminary runs anchored to $Y_1$ got worse
   as filtering got stricter.
3. **Decoupled statistic, not forward KL.** For conditionals with
   $\Delta = (w - w_0)^\top\Sigma_x(w - w_0)$,

   $$\mathrm{KL}(\text{ref}\,\|\,\text{batch}) = \frac12\left[\frac{s_0^2}{s^2} - 1 + \ln\frac{s^2}{s_0^2} + \frac{\Delta}{s^2}\right]$$

   is minimized at $s^2 = s_0^2 + \Delta$, so a batch with the wrong slope scores
   better if it is also noisier. In Variant B the noise level feeds the next
   generation, so this inflates $\hat\sigma^2$ over time. The full-conditional
   Jeffreys divergence
   $J = \frac14\left[r + \frac1r - 2 + \Delta\left(\frac1{s^2} + \frac1{s_0^2}\right)\right]$
   is minimized at $s^2 = s_0^2\sqrt{1 + \Delta/s_0^2}$, which still inflates, by about half.
4. **Conditional, not joint $(x, y)$.** By the chain rule

   $$\mathrm{KL}(p_x\,p_{y|x}\,\|\,q_x\,q_{y|x}) = \mathrm{KL}(p_x\,\|\,q_x) + \mathbb E_{x\sim p_x}\,\mathrm{KL}(p_{y|x}\,\|\,q_{y|x}).$$

   With fixed, shared inputs the $x$ term only penalizes deleting rows, not bad labels.
5. **Reference-model null, not a fresh-real null.** The verifier cannot know
   $w^\star$, so it can only test consistency with the real data. Synthetic labels
   descend from $Y_1$ and resemble it more than fresh real labels do, so a
   threshold set by fresh real batches is looser than its $q$ suggests. The
   reference-model null also gives one threshold instead of one per regime and generation.

## 4. Evaluation

- **Unfiltered control:** $\delta = \infty$ on the same seeds and noise draws.
  Report final error and the paired per-trajectory difference with its standard error.
- **Real-only line:** $E_{\mathrm{real},n} = \|\hat w_{\mathrm{ref},n} - w^\star\|^2$ per
  trajectory ($\approx c$ for replacement and accumulation, decreasing for
  replenishment). Synthetic labels carry no new information in this model, so this
  is the most a verifier can be expected to reach. Draw it on every error plot.
- **Gap closed:**
  $G = \dfrac{E_{\mathrm{unf}} - E_{\mathrm{sel}}}{E_{\mathrm{unf}} - E_{\mathrm{real}}}$
  at the final generation, with paired standard errors. $G = 1$: as good as using
  the real data alone; $G < 0$: the filter hurts.
- **Matched random discard:** same seeds and the same per-trajectory,
  per-generation counts $|S|$, rows chosen uniformly at random (own stream). The
  difference from KL selection is the effect of *which* rows are kept, not *how
  many*. This matters most in accumulation, where fewer synthetic rows alone moves
  the fit toward the real-only fit.
- **Diagnostics:** infeasible fraction, rows kept, $D$ of the full batch and of the
  selected set, $\Delta_S/s_0^2$, $r_S$, median $\hat\sigma^2/\sigma^2$ (Variant B).
- **Streams:** calibration (if simulated) seed $+10000$, validation seed $+20000$,
  test seed. $q$ is chosen per regime by lowest validation final error (ties to the
  looser $q$); test results are reported for every $q$ and for the chosen one.

### Figures: one per regime, Variants A and B together

Make three figures, one each for replacement, accumulation and replenishment
(`method1_replace.png`, `method1_accumulate.png`, `method1_replenish.png`). Each
figure overlays Variant A and Variant B so the effect of re-estimating $\sigma$ is
visible within the regime.

- **Encoding:** color = method (unfiltered, Method 1, matched random discard);
  line style = variant (solid A, dashed B). The real-only line
  $E_{\mathrm{real},n}$ is drawn thin and gray, solid for A and dashed for B.
  Shaded bands are $\pm 1$ standard error across trajectories.
- **Common scale:** error in units of each variant's own
  $c = \sigma^2 d/(T-d-1)$ ($T=50$ for A, $T=20$ for B), so a value of $1$ means "as
  good as the real-only fit on $Y_1$" in both. Use a log $y$-axis when the curves
  span more than a decade (replacement in Variant B).
- **Common horizon:** both variants run for the same number of generations in
  these figures (default $50$), so the curves cover the same $x$-range.
- **Threshold:** each Method 1 curve uses the $q$ chosen on validation for that
  regime *and* variant; the legend shows it.
- **Panels:** a large main panel for error$/c$ versus generation, plus smaller
  panels (A and B overlaid in each) for rows kept $|S_n|$, infeasible fraction,
  $D$ of the full batch and of the selected set with the $\delta$ line, and
  $\hat\sigma^2/\sigma^2$ for Variant B only (A regenerates labels at the true
  $\sigma$, so it cannot show variance collapse).

Expected if the method works (to check, not assume): accumulation error falls
toward $c$ as $q$ decreases and beats random discard; replenishment moves toward
the real-only line without a U-shape; in Variant B, $\hat\sigma^2/\sigma^2$ stays
bounded at every $q$; batches from the reference model are trimmed at rate
$\approx 1-q$.

## 5. Implementation steps

1. **`linear/kl_selection.py`** (or a new `linear/conditional_selection.py`):
   - `OLSStats` holding $(X^\top X,\ X^\top y,\ y^\top y,\ n)$, with `from_rows`,
     `merge`, `remove_rows` (batched rank-one downdates) and `fit()` returning $(w, s^2)$.
   - `decoupled_divergence(ref, stats, sigma_x)` and `jeffreys_divergence(...)`.
   - `select_batch_conditional(candidates, ref, sigma_x, delta, n_min, statistic,
     on_infeasible)`: greedy elimination with the same return fields and
     `best` / `keep_min` / `raise` semantics as the existing `select_batch`.
2. **`linear/method1.py`**:
   - keyword arguments `reference` in {`real_pool`, `initial`, `independent`}
     (default `real_pool`), `level` in {`batch`, `mixture`} (default `batch`),
     `statistic` in {`decoupled`, `jeffreys`, `joint_kl`} (default `decoupled`;
     `joint_kl` only with `level="mixture"`, which is the existing code path);
   - `matched_counts=None`: an array of shape (`n_gens`, `n_seeds`); when given,
     keep that many random candidates (stream `[seed, 7]`) instead of selecting;
   - a real-pool `OLSStats` per trajectory; in replenishment merge the fresh real
     batch before selection;
   - record per generation: $D$ (full and selected), $\Delta_S/s_0^2$, $r_S$,
     $E_{\mathrm{real},n}$, accepted counts, feasibility, error, $\hat\sigma^2$.
3. **Calibration:** `null_batch_divergence(d, M, n_draws, statistic, seed)`
   (chi-square form when $N_0 = M$, simulation otherwise) and
   `delta_from_quantile(q, ...)`. Keep `null_mixture_kl` / `calibrate_deltas` only
   for `level="mixture"`.
4. **`run_method1.py`**: flags `--reference`, `--level`, `--statistic`,
   `--delta-quantile` (one value, or three for replace/accumulate/replenish) and
   `--random-control`. Print and save $G$, the paired difference versus unfiltered
   and versus random discard; CSV columns for the diagnostics.
5. **`run_method1_sweep.py`**: same flags; add `gap_closed` and
   `vs_random_paired_diff` to the summaries; keep the validation-chosen per-regime
   $q$ and the full save of that run to `<out>/best_<variant>/`.
6. **Plots.** `util/method1_plotting.py`: `plot_method1_regime(path, regime,
   results_by_variant)` draws one regime's figure with A and B overlaid, following
   "Figures" in Section 4. A new script `plot_method1_regimes.py` reads the saved
   per-generation CSVs of both variants (e.g. `best_A/method1_A.csv` and
   `best_B/method1_B.csv` from the sweep) and writes the three figures to
   `<out>/figures/`, so plotting never reruns simulations. Per-variant sweep plots
   (`sweep_A.png`, `sweep_B.png`) stay as they are.
7. **Tests (`tests/test_method1.py`)**:
   - $D = 0$ iff $w_S = \hat w_{\mathrm{ref}}$ and $s_S = s_0$; the variance term is
     equal at $r$ and $1/r$; $\arg\min_{s^2}$ is $s_0^2$ for $D$ and $s_0^2 + \Delta$
     for forward KL;
   - `remove_rows` matches refitting from scratch;
   - batches from the reference model are trimmed at rate $\approx 1-q$ (Monte
     Carlo tolerance);
   - `real_pool` equals `initial` for replacement and accumulation; in
     replenishment its $w$ equals OLS on all stacked real rows;
   - $\delta = \infty$ matches `linear.linreg_recursion.simulate` for every
     reference, level and statistic;
   - `matched_counts` keeps exactly the requested counts;
   - `level="mixture", statistic="joint_kl", reference="initial"` reproduces the
     existing implementation's outputs.
8. **Cleanup:**
   - `run_method1_tuning.py` and `results/method1/` use the independent-reference
     mixture setup: move to a `legacy/` location or delete;
   - `results/method1_initial/` and `results/method1_sweep/` come from the
     mixture-level setup: regenerate after implementation;
   - delete `results/_smoke/` (left over from a smoke test);
   - update the README's Method 1 lines and add a results section to this doc.

## 6. Experiments, in order

1. Unit tests.
2. **Variant A** ($T=50$, $10$ generations), default settings, $q$ sweep from $0.9$
   down to $0.02$ with the random control: final error, $G$, KL minus random,
   infeasible fraction, per regime.
3. **Ablation table, Variant A, at each regime's chosen $q$**, changing one axis at
   a time: reference (`real_pool` $\to$ `initial`; matters only for replenishment),
   level (`batch` $\to$ `mixture`), statistic (`decoupled` $\to$ `jeffreys` $\to$ `joint_kl`).
4. **Variant B** ($T=20$): $50$ generations, then $300$ if runtime allows; check
   that $\hat\sigma^2$ stays bounded.
5. **Per-regime figures:** with both variants at the common horizon and each at
   its chosen $q$, run `plot_method1_regimes.py` to produce the replacement,
   accumulation and replenishment figures.
6. Write the results into this doc and the README.

## 7. Open decisions

- Pool all real rows equally in the reference, or weight them like the mixture
  ($\gamma$)? Plan: equally. It is the best real-only estimate; the mixture weights
  are the regime's choice, not the verifier's.
- Calibrate $\delta$ for the full batch size $M$, or for the selected size $|S|$ (a
  stricter test for small sets)? Plan: full $M$, and report $|S|$.
- Common horizon for the per-regime figures: run Variant A to $50$ generations
  (cheap), or keep its default $10$ and let its curves stop early? Plan: $50$.
- The project plan's Eq. 2 constrains the whole mixture; update it to the batch
  constraint, or present the mixture form as the ablation.

## 8. Implementation notes

- `linear/method1.py`: `divergence` (decoupled or Jeffreys), `null_divergence` /
  `delta_for_quantile` (chi-square form, $N_0 = M$), `select_batch` (greedy elimination
  with exact leave-one-out updates) and `simulate_method1` (options `reference`
  ∈ {`real_pool`, `initial`}, `statistic` ∈ {`decoupled`, `jeffreys`}, `matched_counts`).
- `run_method1.py` runs the sweep, chooses $q$ on validation, runs the matched random
  control and draws all figures; `--plot-only` redraws them from the saved CSVs.
- Not implemented: the mixture-level joint-KL path (`level="mixture"`,
  `statistic="joint_kl"`), the `independent` reference, and $N_0 \ne M$. The old
  mixture-level code and its results were removed.

## 9. Results

`python3 run_method1.py` (defaults): 50 generations for both variants (A: $T=50$,
B: $T=20$), $d=10$, 200 test and 200 validation trajectories, decoupled statistic,
`real_pool` reference. Final error in units of $c$; $G$ = gap closed; outputs in
`results/method1/`.

| Variant | Regime | chosen $q$ | Method 1 | matched random | unfiltered | real-only | $G$ | rows kept |
|---|---|---|---|---|---|---|---|---|
| A | replace | 0.02 | 1.34 | 67.2 | 47.7 | 1.05 | 0.99 | 39.7/50 |
| A | accumulate | 0.02 | 1.07 | 1.63 | 1.65 | 1.05 | 0.97 ± 0.01 | 41.4/50 |
| A | replenish | 0.02 | 0.130 | 0.613 | 0.528 | 0.020 | 0.78 ± 0.01 | 41.8/50 |
| B | replace | 0.05 | 1.86 | 100 | 40.8 | 1.07 | 0.98 | 14.4/20 |
| B | accumulate | 0.02 | 1.13 | 1.62 | 1.63 | 1.07 | 0.89 ± 0.03 | 14.7/20 |
| B | replenish | 0.02 | 0.235 | 0.764 | 0.624 | 0.020 | 0.64 ± 0.02 | 15.0/20 |

- Method 1 beats the unfiltered control and matched random discard at every $q$, in
  every regime and both variants; random discard alone is no better (or worse) than
  no filtering, so the gain comes from *which* rows are kept.
- Error falls monotonically as $q$ decreases (no U-shape in replenishment), and $q$ is
  chosen at the strict end of the grid in five of six cases: try lower quantiles.
- Variance collapse is examined in Variant B only, since Variant A regenerates labels
  at the true $\sigma$. In B, $\hat\sigma^2$ stays bounded at every $q$ (median at
  generation 50 between 0.42 and 1.09 $\sigma^2$), but selection lowers it under
  accumulation (Method 1 0.42 vs unfiltered about 0.70): trimming trades some noise
  diversity for accuracy. Infeasible rounds are frequent in B at strict $q$ (up to 88%
  in replacement).

## 10. Fix: check the variance that feeds back

### 10.1 Problem

In Variant B the next batch is generated with noise $\hat\sigma_n^2$, the residual
variance of the **whole training mixture** $P_n$. Method 1 checks only the variance of
the **selected batch**, $r_S = s_S^2/s_0^2$, and $D(S)\le\delta$ allows $r_S$ as low as

$$r_{\min}(\delta) = 1 + 2\delta - \sqrt{(1+2\delta)^2 - 1}$$

(about $0.68$ at $\delta = 0.04$, $0.54$ at $\delta = 0.1$). To fix the slope, the greedy
step tends to delete large-residual rows, so accepted batches often sit near this floor.
What that does to $\hat\sigma_n^2$ depends on the regime:

- **Replacement:** $P_n$ is the selected batch, so $\hat\sigma_n^2 = s_S^2$. The quantity
  that feeds back is exactly the one checked against the real reference every
  generation, so it stays in the band (and Method 1 prevents the collapse that
  unfiltered replacement shows in B).
- **Accumulation:** $\hat\sigma_n^2$ pools $Y_1$ and every accepted batch. Trimmed batches
  are never removed and $Y_1$'s share shrinks like $1/n$, so $\hat\sigma_n^2$ drifts toward
  the trimmed level. The next batch is generated with that lower noise, arrives
  narrow, and deletion cannot add spread back (frequent infeasible rounds). Result:
  median $\hat\sigma^2_{50}/\sigma^2 \approx 0.42$ versus $0.70$ unfiltered.
- **Replenishment:** the same ratchet through the $\beta$ share, partly offset by fresh
  real rows at the true $\sigma$ (share $\gamma$) and a reference that improves as real
  data pools. It ends in between.

So the batch check holds variance where the batch *is* the mixture, and misses the
feedback path through stored history.

### 10.2 Confirm the mechanism first

Before implementing anything, check that the ratchet in 10.1 is what happens, using
outputs the simulator already records (`var_ratio` is $r_S$ of the selected batch,
`sigma2` is $\hat\sigma_n^2$). The only addition is recording $s_{0,n}^2$ per generation.

For Variant B, accumulation and replenishment, at each regime's chosen $q$, plot per
generation (median and quartiles over trajectories):

- $r$ of the full candidate batch (what the generator produced),
- $r_S$ of the selected batch (what the filter kept),
- $\hat\sigma_n^2/s_{0,n}^2$ of the training mixture (what feeds back),
- the floor $r_{\min}(\delta)$.

The mechanism is confirmed if (i) selected $r_S$ sits near $r_{\min}(\delta)$, below the
full-batch $r$; (ii) $\hat\sigma_n^2/s_{0,n}^2$ follows the selected $r_S$ down as $Y_1$'s share
shrinks; and (iii) the full-batch $r$ falls over generations too, because each batch
is generated at the lower $\hat\sigma_{n-1}$. In replacement the same plot should show
$\hat\sigma_n^2/s_{0,n}^2 = r_S$ staying in the band.

If it is *not* confirmed, look at the other candidates before changing the method:
the batch variance $s_S^2 = \mathrm{RSS}_S/(|S|-d)$ is biased low after selection
(the kept residuals are not a random sample), $s_0^2$ may be low by chance with only
$10$ degrees of freedom in B, or infeasible rounds may keep too-narrow fallback sets.

### 10.3 Fix: move the variance check to the mixture

Keep the slope check on the batch and move the variance term from the batch to the
next training mixture. With

$$\rho_n(S) = \frac{\hat\sigma_n^2(S)}{s_{0,n}^2},\qquad
\hat\sigma_n^2(S) = \frac{\mathrm{RSS}\big(P_n(S)\big)}{\nu_n(S)},$$

the constraint becomes

$$D'(S) = \underbrace{\frac12\,\frac{\Delta_S}{s_0^2}}_{\text{slope error of the batch}}
\;+\; \underbrace{\frac14\left(\rho_n(S) + \frac1{\rho_n(S)} - 2\right)}_{\text{variance mismatch of the next mixture}}\;\le\;\delta .$$

- $\mathrm{RSS}(P_n(S))$ is the weighted residual sum of squares of the least-squares fit
  to the full mixture (history, $S$, and in replenishment the fresh real batch, with
  the regime's weights), and $\nu_n(S)$ its effective residual degrees of freedom,
  computed exactly as the simulator computes `sigma2`
  ($\nu = \text{total mass} - \mathrm{tr}(G^{-1}K)$). So $\hat\sigma_n^2(S)$ is the noise level
  the next generation will actually use.
- **Still one statistic and one threshold**: $\delta(q)$ from Section 2.4, no new
  calibration and no second constraint.
- **Replacement:** $P_n(S) = S$, so $\rho_n = r_S$ and $D' = D$. Nothing changes.
- **Accumulation and replenishment:** the variance term now looks at the quantity
  that feeds back, so trimmed batches can no longer pull $\hat\sigma_n^2$ down unchecked.
  When $\rho_n$ gets low, the cheapest deletions are *small*-residual rows (they raise
  $\rho_n$), so the greedy step trims from both tails instead of only removing outliers.
- **Limit to watch:** $D'\le\delta$ allows $\rho_n$ down to $r_{\min}(\delta)$, about $0.54$ in
  Variant B at the chosen $q$, if the slope term is near zero. Where $\rho_n$ settles in
  practice is an empirical question (10.6); the fallback in 10.4 is only for the case
  where it settles too low.

The greedy algorithm is unchanged except that it scores deletions by $D'$ instead
of $D$. Leave-one-out $\rho_n(S\setminus\{i\})$ for all $i\in S$:

- write the mixture normal equations as $G = G_{\mathrm{rest}} + a(S)\,X_S^\top X_S$,
  $b = b_{\mathrm{rest}} + a(S)\,X_S^\top y_S$, $\;y^\top y$ likewise, where "rest" is
  history (and the fresh real batch) and $a(S)$ is the per-row weight of the batch;
- history terms come from the stored QR root: $R^\top R$ of $[X, y]$ gives $G$, $b$ and $y^\top y$;
- accumulation: $a = 1$, so removing row $i$ is a rank-one downdate;
- replenishment: $a(S) = \alpha/|S|$ changes when a row is removed, so use
  $G_{\mathrm{rest}} + \frac{\alpha}{|S|-1}\big(X_S^\top X_S - x_i x_i^\top\big)$, still one
  $d\times d$ solve per candidate;
- $\mathrm{RSS} = y^\top y - b^\top G^{-1}b$ and $\nu = \text{mass} - \mathrm{tr}(G^{-1}K)$ with
  $K = \sum a^2 x x^\top$, both downdated the same way.

Cost stays $O(M d^3)$ per step. Compute $\rho_n$ of the chosen set once more from the
QR fit (as the simulator already does for `sigma2`) and assert agreement, since the
subtraction form loses accuracy when residuals are tiny.

### 10.4 Fallback, only if $D'$ is not enough: a separate variance constraint

Use this only if 10.6 shows $\rho_n$ in Variant B accumulation or replenishment
settling well below the reference level (decision rule: median
$\hat\sigma^2_{50}/s_0^2 < 0.9$, or no better than unfiltered). Then keep $D\le\delta$ on
the batch and add

$$\big|\ln\rho_n(S)\big| \le \varepsilon_n,\qquad
\varepsilon_n = \text{the } q_v\text{-quantile of } \Big|\ln\frac{\chi^2_{\nu_n}}{\nu_n}\Big|,$$

with $\nu_n = \nu_n(B_n)$ (all candidates kept) and $q_v$ fixed at $0.95$, not tuned. The
null is "every row of the mixture comes from the reference model with noise $s_0$".
Unlike $D'$, this tolerance tightens as the mixture grows (Monte Carlo, $10^6$ draws):

| $\nu$ | $10$ | $40$ | $100$ | $190$ | $450$ | $1000$ |
| --- | --- | --- | --- | --- | --- | --- |
| $\varepsilon$ ($q_v = 0.95$) | $0.954$ | $0.447$ | $0.279$ | $0.202$ | $0.131$ | $0.088$ |
| band for $\rho$ | $[0.39, 2.60]$ | $[0.64, 1.56]$ | $[0.76, 1.32]$ | $[0.82, 1.22]$ | $[0.88, 1.14]$ | $[0.92, 1.09]$ |

In Variant B accumulation $\nu\approx 190$ by generation $10$ and $\approx 990$ by
generation $50$. Replacement ($\nu = 10$) is looser than $D$'s own variance term, so it
is unaffected. Greedy deletions are scored by
$V(S) = \max\big(D(S)/\delta,\ |\ln\rho_n(S)|/\varepsilon_n\big)$, stopping at $V\le 1$. The
chi-square form ignores that $Y_1$ is in both the mixture and the reference; if the
check fires noticeably more or less often than $1-q_v$ on null runs, simulate the
null regime instead.

$s_{0,n}^2$ is itself an estimate (only $T - d = 10$ degrees of freedom in B for
replacement and accumulation), so either version holds the generator near what the
real data says, not necessarily near the true $\sigma^2$. That is the intended target.

### 10.5 Implementation steps

1. **`linear/method1.py`**
   - Record `s0_sq` ($s_{0,n}^2$) per generation now; the diagnostic in 10.2 needs it
     and nothing else.
   - `_mixture_var_ratios(rest, X_S, y_S, weight_rule, s0_sq)`: $\rho_n$ for the full set
     and every single deletion, using the downdates in 10.3; `rest` holds
     $(G, b, y^\top y, \text{mass}, K)$ of history plus the fresh real batch.
   - `select_batch(..., mixture=None)`: when `mixture` is given, use $\rho_n$ instead of
     $r_S$ in the variance term (that is $D'$); return $D'$, $\rho_n$ and $r_S$.
   - `simulate_method1(..., variance_check='mixture')` with `variance_check` in
     {`batch`, `mixture`}: `batch` is the current $D$ and must reproduce the current
     outputs exactly; `mixture` is $D'$. Build `rest` from the stored root before
     selection; record per generation `mix_var_ratio` ($\rho_n$ of the selected mixture)
     alongside the existing `var_ratio` ($r_S$).
   - Only if 10.4 is triggered: add `variance_check='separate'` and
     `var_tolerance(nu, q_v)`.
2. **`run_method1.py`**: flag `--variance-check {batch,mixture}`; the results table gains
   median $\hat\sigma^2_{50}/\sigma^2$ and $\hat\sigma^2_{50}/s_0^2$.
3. **Plots (Variant B only, as in the current variance panels):** per regime, full-batch
   $r$, selected $r_S$ and mixture $\rho_n$ on the same axes with $r_{\min}(\delta)$; Method 1
   with `batch` and with `mixture`.
4. **Tests**
   - `variance_check='batch'` reproduces the current results;
   - in replacement, `mixture` gives exactly the same selections as `batch`;
   - leave-one-out $\rho_n$ equals refitting the full mixture from scratch, for all
     three regimes (including the replenishment weight rescaling), and equals
     `sigma2 / s0_sq` after the fit;
   - Variant B accumulation smoke run: $D'\le\delta$ holds in feasible rounds and
     $\rho_n\ge r_{\min}(\delta)$ there.

### 10.6 Experiments and what to expect

1. Run the diagnostic in 10.2 on the current results; continue only if the
   mechanism is confirmed.
2. Rerun Variant B (all regimes, $50$ generations, same seeds) with
   `variance_check='mixture'`, at each regime's chosen $q$ and over the $q$ grid.
3. Report, with `batch` and `mixture`: final error, $G$, median
   $\hat\sigma^2_{50}/\sigma^2$ and $\hat\sigma^2_{50}/s_0^2$, infeasible fraction, and the
   predictive KL
   $\tfrac12\big[\sigma^2/\hat\sigma_n^2 - 1 + \ln(\hat\sigma_n^2/\sigma^2) + \|\hat w_n - w^\star\|^2/\hat\sigma_n^2\big]$,
   which scores slope accuracy and noise fidelity together.
4. Apply the decision rule in 10.4. Only if it triggers, implement the separate
   constraint and compare all three.

Expected (to check, not assume):

- replacement: identical to now;
- accumulation and replenishment in B: median $\hat\sigma^2/s_0^2$ clearly above the
  current $0.42$ and $0.72$, at least back to the unfiltered level;
- error: some of the B gain may shrink, because part of it came from injecting less
  noise each generation. If so, that is the price of keeping the generator's noise
  faithful, and the predictive KL shows whether the trade is worth it;
- Variant A: little change, since its generator uses the true $\sigma$.

### 10.7 Open questions

- Is "back to the unfiltered level" enough, or should the target be the reference
  level ($\hat\sigma^2/s_0^2\approx 1$)? This sets the decision rule in 10.4.
- For the fallback: statistical tolerance or a fixed fidelity band such as
  $\rho_n\in[0.9, 1.1]$; and two-sided or floor only (the observed failure is collapse,
  not inflation).

### 10.8 Findings (implemented and tested; mechanism not confirmed)

`variance_check='mixture'` (D', 10.3) is implemented, with leave-one-out $\rho_n$ from
Sherman–Morrison downdates, tested against refitting the mixture from scratch.
`variance_check='batch'` reproduces the earlier results exactly and stays the default.
Variant B, 50 generations, 200 test trajectories, each regime at its chosen $q$:

| B | error/c, D | error/c, D' | median $\hat\sigma^2_{50}/\sigma^2$, D | D' | unfiltered | matched random (D) |
|---|---|---|---|---|---|---|
| accumulate | 1.133 | 1.071 | 0.42 | **0.31** | 0.60 | 0.63 |
| replenish | 0.235 | 0.180 | 0.71 | 0.70 | 1.04 | 1.07 |

Replacement is identical under both checks. The 10.4 decision rule triggers, but the
10.2 diagnostic (`results/method1/variance_check_B.png`) does **not** confirm the
mechanism in 10.1:

- (i) fails: selected $r_S$ sits *above* the full-batch $r$ (accumulation about 0.85
  vs 0.45), not at $r_{\min}(\delta)$; (ii) fails: $\rho_n$ tracks the full-batch $r$,
  not $r_S$; (iii) holds.
- Matched random discard (same $|S|$) leaves $\hat\sigma^2$ at the unfiltered level, so
  the cause is *which* rows are kept, not how many.
- Cause (the first alternative in 10.2): $s_S^2$ is biased by selection. Single-batch
  test ($d=10$, $M=20$, $q=0.02$): the batch check reports median $r_S = 1.06$ while the
  kept rows' actual noise is $0.62\,s_0^2$ (all candidates: $0.99$). The greedy step
  removes high-noise rows to fix the slope, and with about 5 residual degrees of
  freedom around the subset's own fit, $s_S^2$ cannot see it.
- D' does not help: the batch is a small share of the mixture, so its variance term
  barely changes between candidate deletions, and dropping the batch variance term
  lets the slope term trim the tails freely.

Per 10.6, step 1, the plan stops here. Candidate fixes, not implemented: measure the
kept rows' spread about a center they cannot move, e.g.
$\tilde s_S^2 = \sum_{i\in S}(y_i - x_i^\top w_B)^2 \big/ \big(|S|\,(M-d)/M\big)$ with
$w_B$ the full-batch fit (unbiased under random discard), in the batch variance term;
or the separate mixture constraint of 10.4, whose $\rho_n$ is measured about the
mixture fit and so is not fooled in the same way.

## 11. Current method: mean only for A, separate thresholds for B

The default is `variance_check='separate'`. Define

$$D_\mu(S)=\frac{(w_S-w_{\mathrm{ref}})^\top\Sigma_x(w_S-w_{\mathrm{ref}})}{2s_0^2},
\qquad \rho_n(S)=\frac{\hat\sigma_{\mathrm{mix},n}^2(S)}{s_{0,n}^2}.$$

- **Variant A:** require only $D_\mu(S)\le\delta_\mu$. Synthetic labels still use
  the true $\sigma$, regardless of the residual variance of selected training rows.
  The mean score retains the real-reference normalization $s_0^2$ used above; the
  true variance is not substituted into the verifier.
- **Variant B:** require both $D_\mu(S)\le\delta_\mu$ and
  $|\log\rho_n(S)|\le\varepsilon_v$. The second constraint uses exactly the weighted
  residual variance that feeds the next generator, with the regime's weights,
  history and fresh real data. It is not a check on the selected batch alone.

For both variants, calibrate the mean threshold as the $q$-quantile of
$\chi_d^2/(2M)$, using `statistic='mean'`. The old combined-score thresholds must not
be reused. This reference-model calibration applies to the full candidate batch's
mean score; it does not give the rejection rate of the joint two-constraint test.

The default $\varepsilon_v=\log(1.25)$ gives the fidelity band
$\rho\in[0.8,1.25]$. This is a configurable scientific tolerance, not a confidence
interval or a chi-square significance threshold. In particular, the proposed
chi-square calibration using weighted effective degrees of freedom in Section 10.4
is not used: an unequally weighted residual sum of squares is not generally
chi-square with that number of degrees of freedom.

### Selection and failure behavior

Start with all candidates and delete the row minimizing

$$V(S)=\max\left\{D_\mu(S)/\delta_\mu,
                         |\log\rho_n(S)|/\varepsilon_v\right\}.$$

The second term is disabled for A. Stop at the first feasible subset, $V\le1$, or
at `n_min`. This finds the largest feasible set along the greedy path, not a global
maximum over all subsets. Infinite thresholds disable their respective constraint.
Zero thresholds require exact equality. Replacement uses the batch's variance
because its selected batch is the entire mixture.

`best` keeps the lowest-$V$ subset on the path (ties prefer lower mean score and
then larger subsets). `keep_min` keeps the terminal set. Both train on an explicitly
flagged infeasible fallback if the path never satisfies both constraints.
`--on-infeasible raise` stops instead. A selection-only algorithm cannot guarantee
that a finite candidate pool contains a feasible subset; these fallbacks do not
establish variance preservation. They do not clip variance or change the generator.

The simulator records separate `mean_feasible`, `variance_feasible`, and joint
`feasible` flags, maximum normalized `constraint_violation`, and the actual
`mix_var_ratio` after the QR fit. Generation 1 is initialization, not a filtered
round. A random discard control uses the same counts but also records which of
the tested constraints it fails. An unfiltered B control explicitly disables
both constraints: `delta=np.inf, variance_tolerance=np.inf`.

### Validation and outputs

The runner sweeps $q$ and optionally a user-supplied list of variance tolerances.
A B setting is validation-eligible if:

1. at most `--max-validation-infeasible` (default 0.05) of validation rounds fail
   either constraint; and
2. the median mixture/reference variance ratio stays inside the specified band
   at every filtered generation on validation seeds.

Among eligible settings, choose the lowest validation final error; ties prefer
larger $q$, then tighter variance tolerance. For A, choose by validation error
alone. If no B setting qualifies, save the setting with the lowest validation
failure fraction (then smallest worst median log mismatch, then error) and mark
it **exploratory**, with a warning in the console, JSON and figures. Eligibility
does not imply every trajectory meets the constraints, and test seeds do not
participate in selection.

```bash
# Both variants, 50 generations, 200 validation and 200 test trajectories.
python3 run_method1.py

# Optional tolerance sweep: bands about [0.91,1.10], [0.80,1.25], [0.67,1.50].
python3 run_method1.py --variance-tolerances 0.09531 0.223144 0.405465

# Strict feasibility: stop at the first failed greedy search.
python3 run_method1.py --variant B --on-infeasible raise

# Explicit legacy ablation, preserving the previous combined-score protocol.
python3 run_method1.py --variance-check batch --statistic decoupled --out results/method1_legacy
```

New default outputs go to `results/method1_separate/`; historical results are
preserved. Sweep CSVs include the tolerance, separate failure fractions,
validation eligibility and predictive KL. Curve CSVs include the variance ratio
and constraint violation over generations. Main figures show the B mixture's
ratio to its real reference with the allowed band shaded; `variance_check_B.png`
shows full-batch, selected-batch and mixture ratios. With multiple tolerances,
sweep figures show the chosen tolerance's $q$ sweep; the CSV retains the full grid.
Predictive KL uses the generator's actual variance: true $\sigma^2$ for A and the
fitted mixture variance for B.

### Pilot results

Ran 50 generations with 50 validation and 50 test trajectories, seed 0, $d=10$,
$q\in\{0.9,0.3,0.05\}$ and $\varepsilon_v=\log(1.25)$:

```bash
python3 run_method1.py --seeds 50 --validation-seeds 50 \
  --quantiles 0.9 0.3 0.05 --gens 50 --out results/method1_separate_pilot
```

| Variant | Regime | Chosen q | Final error/c | Unfiltered error/c | Median final mixture/reference variance | Test infeasible rounds | Validation eligible |
|---|---|---|---|---|---|---|---|
| A | replace | 0.05 | 1.266 | 47.193 | not constrained | 0.24% | not required |
| A | accumulate | 0.05 | 1.032 | 1.828 | not constrained | 0.20% | not required |
| A | replenish | 0.05 | 0.149 | 0.554 | not constrained | 0.08% | not required |
| B | replace | 0.9 | 2.681 | 32.473 | 1.032 | 29.67% | no |
| B | accumulate | 0.9 | 1.305 | 1.416 | 0.809 | 9.63% | no |
| B | replenish | 0.9 | 0.457 | 0.641 | 0.897 | 4.04% | yes |

Only B replenishment meets the specified validation eligibility rule. Replacement
and accumulation choices are exploratory fallbacks, not successful constrained
solutions. Accumulation's median approaches the lower edge of the band, rather
than the reference value 1. Strict mean thresholds remain problematic: B
replacement at $q=0.05$ has 91% infeasible test rounds and mean final error around
$4642c$, so improvement does not hold across the full grid. Full sweeps and
per-generation diagnostics are saved in the pilot directory. These 50-trajectory
results are not directly paired with Section 9's 200-trajectory historical run.

## 12. Capped adaptive mean thresholds

Optional `mean_relaxation_cap=C`, with finite $C\ge1$, adds a second stage **only
after the original greedy search fails**. It applies to Variant B with separate
constraints; A and the legacy combined-score modes retain their existing behavior.
The default $C=1$ disables adaptation, preserving the fixed-threshold control.

During the original search, record the lowest-$D_\mu$ visited subset whose mixture
variance passes the original band, including the full batch. Ties retain the
larger subset. If the original search is infeasible, this candidate can be rescued
if

$$D_\mu(S)\le C\delta_{\mu,\mathrm{base}}.$$

Accept it with

$$\delta_{\mu,\mathrm{used}}=\max\{\delta_{\mu,\mathrm{base}},D_\mu(S)\}.$$

The search path and variance tolerance are unchanged. A batch that already passes
the original constraints is not reconsidered. If no visited subset passes the
variance check, or the minimum required mean relaxation exceeds the cap, the
existing failure policy still applies: flagged training under `best`/`keep_min`,
or a stop under `raise`. The cap is a multiplicative limit, not a new KL quantile;
if the base mean threshold is zero, no positive relaxation is permitted.

Diagnostics distinguish the claims:

- `base_feasible` and `mean_feasible`: checks against the original thresholds;
- `feasible`: the used mean threshold and the original variance threshold pass;
- `relaxed`: a failed original search accepted through mean relaxation;
- `mean_threshold_used`: the actual per-round mean threshold;
- `base_constraint_violation` and `constraint_violation`: normalized violation
  before and after threshold adjustment.

The main runner reports original failures, accepted relaxation rates, mean and
maximum relaxation factors, and remaining failures. Its validation eligibility
uses remaining failures, so a setting can qualify through adaptation; the original
failure and relaxation rates remain visible and must be reported alongside it.
Adjusted rounds do not retain the base threshold's reference-null quantile
interpretation.

```bash
# Single adaptive run, preserving the earlier fixed-threshold outputs.
python3 run_method1.py --variant B --mean-relaxation-cap 4 \
  --out results/method1_adaptive_cap4

# Paired pilot: caps 1, 2, 4; 50 validation/test trajectories; 50 generations.
python3 run_method1_adaptive.py
```

The comparison script holds seeds, $q$ grid and variance band fixed. It reports
paired test-error differences at each common $q$ and after choosing $q$ separately
for each cap on validation seeds. Caps are preset experiment conditions, not
selected using test error. It saves `sweep.csv`, `chosen.csv`, `trajectories.npz`
(test trajectories and constraint diagnostics), `run.json`, and `comparison.png`
under `results/method1_adaptive_pilot/`.

### Paired adaptive pilot results

Used exactly the Section 11 pilot's seed 0, 50 validation and 50 test trajectories,
50 generations, $d=10$, $T=20$, $q\in\{0.9,0.3,0.05\}$ and fixed variance band
$[0.8,1.25]$. The cap-1 control reproduces the previous pilot's errors, failure
rates and variance ratios. Validation selects $q=0.9$ for every regime and cap.

| Regime | Cap | Final error/c | Remaining failures | Relaxed rounds | Median final variance/reference | Validation eligible |
|---|---|---|---|---|---|---|
| replace | 1 | 2.681 | 29.67% | 0% | 1.032 | no |
| replace | 2 | 2.654 | 3.35% | 26.41% | 1.009 | yes |
| replace | 4 | 2.647 | 1.47% | 28.33% | 0.973 | yes |
| accumulate | 1 | 1.305 | 9.63% | 0% | 0.809 | no |
| accumulate | 2 | 1.304 | 8.65% | 1.02% | 0.807 | no |
| accumulate | 4 | 1.304 | 8.65% | 1.02% | 0.807 | no |
| replenish | 1 | 0.457 | 4.04% | 0% | 0.897 | yes |
| replenish | 2 | 0.449 | 2.73% | 1.39% | 0.893 | yes |
| replenish | 4 | 0.449 | 2.73% | 1.39% | 0.893 | yes |

Cap 2 minus cap 1 paired changes in final error/c (mean ± one standard error):
replacement $-0.0267\pm0.2677$, accumulation $-0.00110\pm0.00560$, replenishment
$-0.00815\pm0.00679$. This pilot does not show convincing prediction-error gains.
Its main benefit is fewer infeasible rounds, especially in replacement. These
are changes in operational feasibility under explicitly relaxed mean requirements,
not evidence that the original constraints were satisfied more often. Relaxation
can merely reclassify an otherwise identical selected subset as acceptable.

Accumulation's remaining failures at cap 2 all violate the unchanged variance
constraint, so increasing the mean cap alone does not fix them. It remains
validation-ineligible. Strict $q$ settings are still unsafe: replacement at
$q=0.05$, cap 4 has mean final error around $12889c$ and 33% failed rounds, worse
than cap 1's approximately $4642c$. Do not use the lower failure count alone as an
accuracy or stability claim. Adaptation remains opt-in (`--mean-relaxation-cap 2`);
the fixed-threshold default is preserved pending stronger evidence.
