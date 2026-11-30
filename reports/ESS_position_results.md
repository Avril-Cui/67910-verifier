# ESS account of recursive collapse: results against the new position (living document)

> **Corrections, 2026-11-29 (after the adversarial review in `reports/ess_review/review.md`).** This log is kept as
> the record of what was run. `reports/ESS_short_paper.md` is the current statement of the results. Read the log with
> these corrections:
> - **One-parameter κ (§1.1, §1.3).** A single κ does not describe the learner. The λ-sweep at g7 refutes it
>   (λ = 1: 2.00N measured against 2.29N predicted), and so does the pre-registered λ = 1.75 fork (2.130N against
>   2.248N). The two-factor learner fits: signal share about 0.5, noise about 2×. "κ ≤ ½ ⇒ vanishing efficiency" is
>   therefore undecided for the LM.
> - **g7 budget (§1.4, §1.7).** The exact-theory step already pays the synthetic noise at M = 1, so sampling noise is
>   not a row of the shortfall. The measured absorption term is 0.131N against the 0.108N shortfall (residual
>   −0.022N). Removing synthetic noise is a separate intervention worth +0.034N (exact learner: +0.091N).
> - **One-step closure (§1.1).** Naive predictors (repeat the last increment) do as well as the κ prediction. The
>   rollout over-attribution is 40% from g0 and 27% from g1 (WikiText 12–15%), not "about 25%" and "about 13%".
> - **"No synthetic data" (§1.2).** `wo_fresh` anchors on 2N contexts sampled from the previous model. The EWC
>   lineage (no model samples) absorbs 0.61–0.64, to be compared with `wo_fresh`'s 0.40, not `wm_grow`'s 0.50.
> - **§2, "Still queued".** Those forks have all run; their results are in §1.5–§1.7.


Started 2026-11-29. Plan: `~/.claude/plans/hashed-orbiting-fern-of-e3a3f116-5af5-4aa6-8c83-9f0f6d2f9739.md`.
Pre-registration: `reports/position_tests_prereg.json`, written before any fork result was read.

**Position.** Model collapse under fixed-budget recursion is an ESS accounting problem. Each generation's ESS loss
comes from named causes. Each cause has a closed form, an isolating control, and a characteristic level of collapse
(degrade, saturate, vanishing efficiency). The KL anchor is an instrument, not the contribution.

## 1. What is now established

### 1.1 The leftover gap is fully accounted for by one measured learner-side term (absorption)
The **update-only control** is the counterpart of the copy-only control. From θ_{g−1}, one anchored update is
trained on the generation's own fN fresh rows, with no synthetic rows and the theory-optimal λ = m/B. It measures
the gain per fresh row (exact absorption = 1). It runs on TinyStories `ts2-fixround1-f50/wm_grow_s3100`, and the
reproduction gate passes (1.92609 against the lineage's 1.92610).

| g | gain/B | κ_g | predicted m_eff/N (one step, no fit) | measured | exact theory |
|---|---|---|---|---|---|
| 2 | 0.628 | 0.454 | 1.435 | 1.464 | 1.50 |
| 3 | 0.561 | 0.393 | 1.609 | 1.632 | 1.75 |
| 4 | 0.516 | 0.353 | 1.762 | 1.785 | 2.00 |
| 5 | 0.487 | 0.328 | 1.903 | 1.921 | 2.25 |
| 6 | 0.502 | 0.336 | 2.038 | 2.054 | 2.50 |
| 7 | 0.495 | 0.328 | 2.166 | 2.188 | 2.75 |
| 8 | 0.472 | 0.309 | 2.292 | 2.316 | 3.00 |
| 9 | 0.457 | 0.297 | 2.413 (prediction) | (lineage g9 unfinished) | 3.25 |

- Plugging κ_g into V_g = (1 − fκ_g a_g)²V_{g−1} + κ_g²a_g² (s = 1, τ² = 0) predicts every generation within 0.03N,
  with a small systematic under-prediction (0.016–0.029N).
- The gap to theory is 0.04N at g2 and 0.68N at g8. **Essentially all of it is the absorption term**; the other
  terms (sampling noise at s = 1, copy loss of about 0) need no adjustment.
- From θ₀ the collaborator's `batch0` measured 0.88. The fall to 0.46 is gradual and compounding: absorption is a
  property of the lineage state, not of the batch, the anchor strength or the number of epochs.
- At g1 the one-step prediction is 1.204 against 1.268 measured. That generation includes a one-time gain from
  annealing generation 0's constant learning rate.
- **Pre-registered rollout (chained from g0): FAIL.** The error reaches 0.28N at g8, against a tolerance of 0.1N.
  Chained from the measured g1, it reaches 0.18N at g8, against a total gap of 0.68N.
- Chaining over-attributes the deficit by about 25%. The fresh-only probe under-estimates the mixed step's absorption
  by about 0.02–0.03N per generation, and that bias compounds.
- Honest reading:
  - The measured absorption term carries the sign, the growth and about three quarters of the size of the gap with
    no fitted parameter.
  - The one-step version is exact to 0.03N.
  - A small extra benefit of the mixed batch is unmodelled. The synthetic rows and anchor contexts help absorption
    slightly, which is consistent with `wo_fresh` (0.40) absorbing less than `wm_grow` (0.50).
- **WikiText-103 replicates** (`wt2-warmmatch-f50`; the reproduction gate is exact, 4.21038 against 4.210377).

  | g | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
  |---|---|---|---|---|---|---|---|---|---|
  | gain/B | 0.64 | 0.53 | 0.48 | 0.45 | 0.44 | 0.41 | 0.39 | 0.43 | 0.47 |
  | one-step predicted | 1.154 | 1.319 | 1.455 | 1.570 | 1.682 | 1.787 | 1.886 | 1.990 | 2.084 |
  | measured | 1.182 | 1.337 | 1.465 | 1.584 | 1.700 | 1.807 | 1.905 | 1.995 | 2.107 |

  Chained from g1, the error is 0.15N at g9, against a total gap of 1.14N (over-attribution about 13%).

**The absorption cap belongs to the state, not to the regularizer** (best-epoch analysis, from the forks'
validation paths):
- Stopping each update at its best validation epoch gives 0.49 at g7 with dropout 0.1, 0.47 with 0.05, 0.43 with 0,
  and 0.50 with relative dropout.
- From the lineage state no regularizer or stopping time takes one step above about 0.5. From scratch the gain is
  0.89.
- The overfitting-regime toy (GD, T = 1000, with ridge) has the same property. Its best one-step gain over all ridge
  levels is 0.14 from the lineage against 0.38 from scratch, because the lineage carries a compounded bias and one
  step of size a removes only the fraction a of it.

### 1.2 Absorption loss is a learner-side cause, not a synthetic-data cause
Collaborator diagnostics (`language_model/tinystory_v2/README.md` lines 209–410):
- **No synthetic data.** The real-only anchored lineage `wo_fresh` reaches 64% of its 4N ceiling at g6, and its
  update-only gain is 0.40.
- **History, not level.** Models fit from scratch at 2–3N, and the unanchored archive learner, absorb 0.9–1.0.
  Lineage models absorb 0.40–0.60.
- **Not specific to the KL.** The EWC lineage also shows it (0.60).

So absorption loss sits in the taxonomy's *update* step. It belongs to the sequential learner and would appear in any
streaming learner with a fixed per-step budget. The recursion inherits it.

### 1.3 Trust/weighting cause: the closed-form map from slope to level holds (Gaussian, 200 trajectories)
λ_n = cn at n = 300 (`gaussian/results_trust/summary.json`), measured against the recursion:

| Schedule | Measured | Recursion |
|---|---|---|
| Optimal | 12.89 | 13.00 |
| c = f/2 | 9.53 | 9.29 |
| c = f | 12.39 | 12.36 |
| c = 3f/2 | 11.64 | 11.42 |
| c = 2f | 9.66 | 9.43 |
| c = 3f | 6.43 | 6.49 |

- For c ≥ 2f the efficiency is falling (0.158 and 0.105 at n = 300), the vanishing-efficiency branch.
- Corollary: a learner that absorbs a fraction κ of each step is a learner on slope c = f/κ. So κ ≤ ½ is
  vanishing efficiency even with an exact copy (`reports/ess_theory_notes.md` §1).
- The LM's κ_g ≈ 0.30–0.45 lies *below* ½, which predicts vanishing efficiency. That agrees with the falling
  η_20 = 0.31 and the √n-like growth.

### 1.4 Sampling-noise cause, now measured in the LM at T = 1
Tractable dose-response matches the closed forms (handoff §2.3). In the LM, one generation at g7 runs with synthetic
multiplicity M. The fresh rows are tiled M times, with M independent teacher draws and epochs/M, so the weights and
the number of steps stay unchanged.

| M | 1 | 2 | 3 | 6 |
|---|---|---|---|---|
| measured m_eff/N | 2.188 | 2.206 | 2.211 | 2.216 |
| recursion with κ_7 = 0.33, s(M) | 2.166 | 2.170 | 2.171 | 2.173 |
| exact step (κ = 1), s(M) | 2.296 | 2.341 | — | — |

- **Monotone in M:** the sampling-noise cause is real in the LM.
- **The size misses the pre-registered tolerance** (0.043N against 0.03N). The effect is about 4× the κ-model's and
  about 0.4× the exact step's. Synthetic noise per *effective* step is larger than κ²a²s, which is consistent with the
  λ-sweep fit at g7 (noise about 1.7× per unit step).
- **Decomposition of the g7 step.** The exact theory gives +0.242N and the lineage +0.134N, a shortfall of 0.108N.
  Extrapolating linearly in s to M = ∞ gives +0.168N.
  - Synthetic sampling noise accounts for about 0.034N (31%).
  - Absorption accounts for about 0.074N (69%).
  - The two causes are measured separately and add up to the whole step.

### 1.5 Absorption loss is part bias and part variance: update-only ensemble at g7
**Setup.** Four update-only children start from θ₆ (m = 2.054N), each trained on an independent batch of 5,000 fresh
rows. Each gains 0.49–0.50 per row (test NLL 1.9110–1.9116), and the pairwise KL between children is 0.044.

| | K = 1 | K = 4 ensemble |
|---|---|---|
| measured m_eff/N | 2.301 | 2.432 (geometric) / 2.476 (mixture) |
| κ-model (shortened step, theory noise) | 2.301 | 2.334 |
| exact absorption (κ = 1) | 2.554 | 2.994 |

- Solving V_K = (1 − κ_s a)²V₀ + η²a²(N/B)/K exactly from the two points gives a signal share κ_s = 0.46–0.52 and a
  noise scale η² = 0.41–0.53.
- Noise per unit of effective step is η²/κ_s² ≈ 1.9–2.0× the theory's.
- The λ-sweep at the same generation (handoff §2.4) gave κ ≈ 0.58 and about 1.7×.
- **So from a lineage state each update uses about half of the signal in the batch, and injects about twice the noise
  per unit of progress.** The first part is shared across batches (bias-like); the second averages out.
- This is the same structure the sampling-noise result showed (§1.4: synthetic noise acts about 4× larger than the
  κ-model allows).

### 1.6 Synthetic-draw variance measured directly (A3 resampling at g7, epoch scale 0.25)
- One child scores 2.183N.
- Four children that differ only in their synthetic draws reach 2.201–2.204N. Extrapolating to K → ∞, the
  synthetic-draw variance is about 0.026N per generation.
- Redrawing fresh rows too gives 2.219–2.229N, about 0.055N. That includes genuine information from the new fresh
  rows, not only noise.
- **Two independent estimates of the sampling-noise cost per step agree:** resampling 0.026N, multiplicity 0.034N.

### 1.7 One-generation ESS budget at g7 (all terms measured, none fitted)
| Term | Size | How measured |
|---|---|---|
| exact theory step (κ = 1, s = 1) | 2.054 → 2.296 (+0.242N) | closed form |
| measured lineage step | → 2.188 (+0.134N) | lineage / repro fork |
| shortfall | 0.108N | |
| sampling noise of the synthetic rows | 0.026–0.034N (25–31%) | resampling ensemble; multiplicity extrapolation |
| copy loss | below 0.001N | copy-only control |
| absorption, at M = ∞ | about 0.074–0.082N (69–75%) | remainder; update-only control κ_7 |
| inside absorption: signal share about 0.5 (bias-like); noise per effective step about 2× (variance) | | update-only ensemble; λ-sweep |

## 2. Mechanism of the absorption loss: what the non-neural screen shows (`absorption/`)
The data are linear regression with d = 400 and a power-law spectrum. The LM signatures are S1 (real-only
shortfall), S2 (history over level), S3 (λ-insensitive) and S4 (compounding).

- **Exact MLE-type learners** (well-specified, exact solves) show none of the signatures. That is why the Gaussian
  and logistic models never showed the leftover.
- **Re-applied absolute regularization reproduces all four signatures.** The learner is warm-started finite GD with a
  ridge tuned for N, applied every generation.
  - Mixed: 2.52 against 6.0.
  - Real-only: 69% of its ceiling.
  - Update-only gain: 0.46 from the lineage against 0.70 from scratch.
  - λ×4 changes the result by 1%.
- **Causal test in the toy.** Re-centring the regularizer on θ_{n−1}, or annealing it to the target m, removes the
  leftover: 9.96 and 8.08 against 2.52 at f = 0.5. At f = 0.2, re-centring gives exactly the theory (2.65 against
  2.60), and the fixed ridge makes the lineage *degrade* (0.67), the predicted r/f scaling.
- **Overfitting regime (GD with T = 1000).** One-step removal of the regularizer *hurts*, from the lineage and from
  scratch alike, yet annealing it across generations helps (4.13 against 1.76). So the one-step dropout probe cannot
  discriminate this mechanism.

**LM test of the mechanism with dropout as the regularizer: negative.**
- Update-only control at g7: dropout 0.1 gives 0.495, dropout 0.05 gives 0.401, dropout 0 gives 0.034.
- The lineage-level test, dropout annealed as p/√(1+nf²) (`ts2-fixround3-f50/fx_drop`), stays 0.013–0.016 nats
  behind `wm_grow` at g6–g12. The toy predicts a large gain.
- Conclusion: the regularizer-compounding mechanism is *sufficient* in a non-neural model, but dropout is not the LM's
  instance of it. The candidate left is the network's implicit bias re-applied by every warm fine-tune. This is
  stated as open.
- More negative evidence for dropout: mixed g7 at dropout 0 / 0.05 / 0.1 gives 2.062 / 2.163 / 2.188; relative
  dropout (CE without dropout) gives 1.905 at g7, and 0.82N from g2's update-only control. Without dropout the CE
  overfits even with the matched KL in place.
- Still queued: relative dropout (CE without dropout, dropout only in the matched-mask KL); the update-only ensemble
  (is absorption loss variance or bias?); A3 resampling ensembles.

## 3. Status of the pre-registered tests
| Test | Status |
|---|---|
| T1 closure | One step: **pass** for g2–g8, within 0.03N (g1: 0.06N, an annealing artefact). Chained rollout: **fail** (0.18–0.28N at g8), over-attributing the deficit by about 25%. |
| T2 sampling noise in LM | Monotone in M: **pass** in direction. Size **outside** tolerance (0.043N against 0.03N); about 4× the κ-model's. |
| T3 noise vs bias | Update-only ensemble: **both**. The signal share is about 0.5 (bias-like) and the noise per effective step about 2× (variance); this agrees with the λ-sweep. A3: synthetic-draw variance is about 0.026N per step, which agrees with the multiplicity extrapolation (0.034N). |
| T4 tractable reproduction | **Pass** (gd_ridge, all four signatures). Mechanism not confirmed in LM (dropout negative). |
