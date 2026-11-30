# Adversarial review: "Where Does the Real Data Go? An Effective-Sample-Size Account of Model Collapse"

Draft: `reports/ESS_short_paper.md` (2026-11-29). Mode: methodology focus plus devil's advocate, one reviewer.
(The ARS panel workflow was reduced to one report, as requested. No reviewer cards were confirmed with the user.)
Everything below was checked against raw JSONs and scripts on disk. All analyses are local Python. The scripts are in
the scratchpad: `baselines.py`, `rollout.py`, `growth.py`, `twoparam.py`.

---

## 0. Summary verdict

The empirical core is real and well controlled. The evidence:
- an exact copy-only control;
- a reproduction gate that matches to 1e-5;
- a level-vs-history test that two seeds replicate;
- one-step accounting that replicates on two datasets.

The draft's *interpretive* layer goes beyond that evidence in three places, and the first two are serious:

1. **The one-parameter κ model, on which the corollary "κ ≤ ½ ⇒ vanishing efficiency" and the "self-inflicted trust
   error" framing rest, is falsified by the λ-sweep forks already on disk.** If absorption were a shortened step, a
   weaker anchor would compensate. At g7 the model predicts 2.29N for λ = 1, and the fork measures 2.00N.
2. **The one-generation budget (§8) does not add up, and its sampling-noise row is measured against the wrong
   benchmark.** The κ = 1 benchmark at M = 1 already pays 0.091N of synthetic noise. "Absorption" is a remainder
   (the living document says so), not a measurement. The update-only κ gives 0.131N, not 0.074–0.082N.
3. **The headline test ("each generation within 0.03N, no fitted parameter") is weak.**
   - Naive predictors do as well or better: last-step κ, a constant κ, a constant ratio to the update-only gain, and
     even "repeat the last increment".
   - +10% in κ moves the prediction by only 0.01N.
   - The test that was actually pre-registered (the rollout) failed.

**Verdict:** not publishable at a main ML venue in this form. It could reach a workshop as an analysis paper after
rescoping. The minimal changes are in §6. None needs new compute, but two cheap forks would make the paper much
stronger.

---

## 1. Number audit

### 1.1 Verified (match the raw data)
- Table 2 (TinyStories g2–g8): gain/B, κ_g, one-step prediction, measured and exact theory all match
  `reports/position_tests.json` and the fork JSONs.
- The rollout error is 0.275N at g8. The T2 maximum error is 0.043N.
- Lineage: 3.44N at g20 (seeds 3.398 / 3.448 / 3.470, spread 0.072 ≈ "within 0.07N"). WikiText g9 is 2.107 against
  3.25.
- The copy-only control stays at 2.2111 → 2.2105 over 20 generations.
- Multiplicity: 2.188 / 2.206 / 2.211 / 2.216. A fit linear in s extrapolates to M = ∞ at +0.0337N.
  - The fit leaving out M = 1 gives +0.032. The M = 1 point is the lineage itself; it runs through a different code
    path, but the two agree.
- Update-only dropout arms at g7 (0.495 / 0.401 / 0.034) and at g2 (0.628 / 0.503 / 0.075).
- Level test: ref2 0.96/0.89, ref3 0.95/0.90, arch 0.99/0.91, six 0.50/0.50, seed 3101 0.96/0.90 vs 0.51/0.51,
  level_fresh 0.39/0.40.
- Toy (`screen_gdridge_f50.json`): mixed 2.518; real-only 7.61/11 = 69%; level 0.464 vs 0.697; λ×4 1.3%.
  - At f = 0.2: relative 2.648 against 2.6; fixed 0.665.
- Trust sweep table: all 12 numbers match `gaussian/results_trust/summary.json`.
- The single update-only child at g7 is 2.301N. The fresh-redraw child `g07_upd_fresh_r1` is 2.303N.

### 1.2 Mismatches and misstatements

| # | Location | Draft says | Data say |
|---|---|---|---|
| N1 | Abstract, §7.2 | "Absorption falls from 0.63 to 0.46"; abstract defines absorption as the fraction κ | 0.63 → 0.46 is **gain/B**. κ falls 0.454 → 0.297. The two quantities are used interchangeably (abstract, §7.2 WikiText, §7.4) while §7.5 uses κ |
| N2 | Abstract | "A model trained from scratch … absorbs 0.89" | 0.89 is gain/B. In κ units (same inversion) it is **0.70** (level_ref2, b = 0.5N); the g0 model gives 0.62. A history-free model also has κ < 1 |
| N3 | Abstract, §7.2, §12 | "predicts each generation's m_eff within 0.03N on both datasets" | TinyStories **g1 misses by 0.064N**. Table 2 starts at g2, and the g1 row appears only in the living document, as an "annealing artefact". The text says "g2–g9", but TinyStories lineage g9 does not exist; only g2–g8 are scored |
| N4 | §7.2 | "chained from generation 0 … over-attributes the gap by about 25% (13% on WikiText)" | Chained from g0: **40%** (TinyStories g8: predicted gap 0.96 against 0.684 measured). Chained from g1: 27%. WikiText chained from g0: 14–15% (g8–g10); from g1: 12–14% |
| N5 | §2 vs §4 / Table 1 / §7.1 | §2: "η = dm_eff/(N dn) is f²" | §4, Table 1, the trust sweep (`efficiency_limit` = 0.2 = f) and main.tex use η = m_eff/M_n → f. "κ = 1 gives η∞ = f" contradicts §2. "η₂₀ = 0.31 against 0.55" is m/M_n (3.44/11 and 6/11) |
| N6 | §8 | "Every row is measured by its own experiment, and the rows add up" | The absorption row is **shortfall − noise** (the living document §1.7 says "remainder"). The update-only κ_7 itself gives exact(M=1) − κ-model(M=1) = 2.297 − 2.166 = **0.131N** (121% of the 0.108N shortfall), not 0.074–0.082N |
| N7 | §7.4 | "EWC lineage shows the same discount (0.60)" | level_ewc gives 0.64 / 0.61. Its matched comparator is the fresh-only KL lineage (level_fresh, **0.39 / 0.40**), not wm_grow (0.50). The README says the EWC anchor at the KL's λ is "far weaker … does not yet test self-distillation" |
| N8 | Abstract, §7.4 | `wo_fresh` = "no synthetic data at all" | `wo_fresh` has `anchor_factor: 2`: its KL anchor runs on 2N **contexts sampled from the previous model**. Only the EWC/L2 fresh lineages (`anchor_factor: 0`) have no synthetic data at all |
| N9 | §7.2 | WikiText absorption "falls from 0.64 (g1) to 0.39 (g7)" | It then rises to 0.43 / 0.47 / 0.44 (g8–g10); κ goes from 0.255 to 0.312. g7 is the minimum, not the end point |
| N10 | §7.4 | from scratch "0.89–0.96", archive "0.91–0.99" | The b = N arms (0.82, 0.83) are left out. This is minor, but the range is selective |
| N11 | §5, §7.3, §8 | the A3 ensemble (2.183, 2.201–2.204) and the update-only ensemble (2.432 / 2.476) | **No raw JSON on disk** (`reports/ess_wave1/` holds no ensemble results). These numbers cannot be verified, and they support C6 and C7 |
| N12 | §9 | the toy "shows all four" signatures | True at f = 0.5. At f = 0.2 S3 **fails** (λ×4 changes m by 55%, `passed_all: false`), and the draft does not say so |
| N13 | §2, §6 | "Prop. 3.1", "Prop. 5.3" | These do not match main.tex (prop:schedule, prop:inexact) |
| N14 | yardstick | lineage m_eff | `ess_wave1/*/lineage.json` uses the `sweepx` curve; the summaries use `sweep`. g6 is 2.054 against 2.062, so the yardstick moves m by about 0.008N. This is small, but disclose it |

---

## 2. Derivation audit

### 2.1 Recursion and κ inversion
- **Fresh-only recursion.** V' = (1 − κa)²V + κ²a²(N/B), with V = N/m, a = 1/(1+λ), λ = m/B and B = fN = 5000.
  - The units are consistent: a batch of B real rows has variance N/B in V units.
  - For κ = 1, a = V/(V + N/B) is the optimal step, so m' = m + B exactly. This part is correct.
- **Root choice.** V'(κ) is a parabola in x = κa, minimized at x = a (κ = 1). The two roots are κ and **2 − κ**.
  - The code takes the short root (undershoot). The long root (κ ≈ 1.67, overshoot) fits the measured gain equally
    well.
  - The draft never justifies the choice. The λ-sweep can (a stronger anchor does not help). Say so.
- **Transfer to the lineage recursion.** κ is then plugged into V_g = (1 − fκa_g)²V + κ²a_g² with s = 1. This needs
  κ to be a property of the state, independent of step size and batch composition.
  - Good news from data on disk: from the lineage state, κ inverted from batch6/level_six is 0.311 / 0.313 / 0.332
    at b = 0.125N / 0.25N / 0.5N. It is nearly invariant to step size.
  - The T1 test barely exercises this, however. The update-only a (0.196) and the lineage a_7 (0.182) are almost
    the same step. The real portability test is the λ-sweep, and the 1-parameter model fails it (§3.1).
- **B, fN and N** are consistent in `position_tests.py` (noise = N/B with B = fresh_rows = fN; the lineage noise
  s = 1 in N units).
- **Optimizer budget.** The update-only fork trains on 5000 rows for 42 epochs, which is half the optimizer steps of
  the 10,000-row lineage step. That is a design difference the draft does not mention. It may be part of the 0.02N
  "mixed-batch bonus".

### 2.2 Corollary η∞ = f(2κ−1)/κ²
- **Re-derivation.** Take a_n ≈ 1/(fn) and effective step κ/(fn), which is a 1/(cn) step with c = f/κ.
  - Substitute V ≈ A/n into V' = (1 − f b)²V + b²s: A(2f/c − 1) = s/c², so m/N ≈ n·c(2f−c)/s.
  - With η = m/M_n and s = 1: η∞ = c(2f−c)/f = f(2κ−1)/κ².
  - The algebra is correct, and it vanishes for κ ≤ ½. The asymptotic is m ∝ n^{2κ} when κ < ½.
- **Varying κ.** The c = f/κ_n map is fine adiabatically: κ_n changes slowly, about 0.33 → 0.30 over g5–g9.
- **The real problem is identification.** The corollary uses the same κ for signal and noise (the κ²a² term).
  - The draft itself measures that the noise is not κ²-scaled. §7.3 gives a signal share of about 0.5 and a noise
    factor of about 2. §5 finds the multiplicity effect 4× the κ-model.
  - In the two-parameter model V' = (1 − fκ_s a)²V + ν κ_s² a² s, the threshold is κ_s > ½.
  - κ_s is measured at 0.46–0.52 (ensemble) and 0.58 (λ-sweep). That is **at the threshold**, so the corollary
    cannot decide vanishing efficiency for the LM.
  - Worse, in either model a constant κ is *fully compensable by the schedule* (rescale λ so that κ·a is optimal).
    The corollary is therefore a statement about the unretuned theory schedule, not an intrinsic limit. The draft
    says "It needs no wrong schedule", but by its own algebra absorption is *equivalent to* a wrong schedule.

### 2.3 One-generation budget additivity (§8)
- **Benchmark.** The benchmark is exact theory at **M = 1**: 2.054 → 2.297. That benchmark already includes the
  synthetic noise a²·s(1).
  - Exact theory at M = ∞ is 2.387, so the benchmark pays **0.091N** of synthetic noise.
  - The LM gains only 0.034N from M → ∞.
- So relative to the stated benchmark, synthetic noise is *not* a cause of the shortfall: the LM pays less noise
  than the benchmark does. The 0.026–0.034N figure is an *intervention gain* (what M → ∞ recovers). It is not a
  term in a decomposition of the gap.
  - At M = ∞ the shortfall is 2.387 − 2.222 = **0.165N**, larger than at M = 1.
- **Absorption** is then defined as 0.108 − noise, a remainder. Measured independently through κ_7, it is 0.131N.
- **A consistent budget in the κ-model:**

  | Term | Size |
  |---|---|
  | absorption | +0.131 |
  | model residual (mixed-batch bonus) | −0.022 |
  | copy | 0.000 |
  | total shortfall | 0.108 |

  In this budget, synthetic noise is already inside the κ²a²s term. The κ-model under-predicts its M-dependence
  (0.008 against 0.034); that is a model failure, not a budget row.

---

## 3. Logical-gap audit (with severity and narrowing route)

### G1. The one-parameter κ model is falsified by the λ-sweep; the corollary and the "trust error" framing do not apply. FATAL for C5 and §4's corollary claim as applied to the LM; MAJOR for the paper.
**Evidence (analysis run on existing forks, g7, m read through the diagnose reference curve):**

| λ | measured | κ = 0.328 model | κ = 1 | 2-param κ_s = 0.5, ν = 2 | 2-param κ_s = 0.58, ν = 1.7 |
|---|---|---|---|---|---|
| 1 | **2.004** | **2.286** | 1.908 | 2.008 | 2.004 |
| 4.5 | 2.187 | 2.164 | 2.295 | 2.172 | 2.193 |
| 16 | 2.127 | 2.091 | 2.163 | 2.107 | 2.116 |
| 64 | 2.077 | 2.063 | 2.084 | 2.068 | 2.071 |

The 1-parameter model misses λ = 1 by 0.28N. The 2-parameter model (signal share about 0.5, noise about 2×) fits all
four λ within 0.02N. It also fits the multiplicity effect: predicted +0.026 to +0.033, measured +0.028 (M = 6 − M = 1).
The 1-parameter model predicts +0.007 there.

Caveat: the 2-parameter model with constant κ_s over-predicts g20 from g8 (3.60–3.66 against 3.44), so κ_s must also
drift.

**Narrowing:**
- (a) Done above. Report the 2-parameter model as the primary one.
- (c) Rescope C5 to: *"In the two-parameter fit the LM's signal share (κ_s ≈ 0.46–0.58) lies at the ½ threshold
  below which, under the theory schedule, efficiency vanishes; together with a falling κ this is consistent with,
  but does not establish, vanishing efficiency."*
- Drop "absorption is a trust error the learner commits on its own" or rephrase it as "acts on the signal like a
  trust error, but is not compensable by retuning λ (λ-sweep)". That rephrasing is actually a *stronger* and more
  interesting finding.

### G2. The §8 budget is not additive, and its noise row uses the wrong counterfactual. MAJOR (FATAL for the "every row measured, rows add up" sentence and the practical message in §12).
See §2.3. The practical claim that "fixing synthetic data addresses at most a third" is correct only as an
intervention statement against the M = 1 benchmark. Exact theory would gain 0.091N from the same intervention; the LM
gains 0.37× that.

**Narrowing:**
- (a) Replace Table §8 with the κ-model budget (absorption 0.131, residual −0.022, copy 0) plus a separate
  intervention row: "M → ∞ recovers +0.034N (exact theory: +0.091N; κ-model: +0.008N)".
- (c) Rewritten claim: *"At g7, the measured absorption term accounts for the whole 0.108N shortfall (it
  over-accounts by 0.02N); raising synthetic multiplicity recovers 0.034N, about a third of the gap but only 37% of
  what an exact learner would recover."*

### G3. The one-step test is weak, and the pre-registered test failed. MAJOR.
**Analysis (max |error| in N; TinyStories g2–g8, WikiText g1–g10 unless noted):**

| Predictor | TinyStories | WikiText | Uses |
|---|---|---|---|
| paper (κ_g, same generation) | 0.028 (all 7 negative, mean −0.022) | 0.028 (all negative) | upd fork at g |
| κ_{g−1} (genuinely out-of-sample) | **0.020** (g2–g8) | 0.031 (g2–g10) | upd fork at g−1 |
| constant κ = mean | 0.048 (g2); ≤0.023 from g4 | 0.077 (g1); ≤0.020 from g3 | — |
| repeat last increment (no theory, no forks) | 0.075 (g2); 0.027 (g3); ≤0.017 from g4 | 0.042 (g2); ≤0.023 after | lineage only |
| LOO constant ratio × update-only increment | 0.043 (g1); **≤0.015** g2+ | 0.033 | upd fork, no recursion |
| κ = 1 (exact) | 0.113 | 0.139 | — |
| κ = 0 (no learning) | 0.271 | 0.197 | — |

- **Sensitivity.** +10% in κ moves the prediction by +0.009 to +0.013N, so the ±0.03N window tolerates about ±25–30%
  error in κ.
- **Relative to the step.** The errors are 12–24% (TinyStories) and 6–21% (WikiText) of each generation's increment.
- **Per-step attribution.** The κ-model over-attributes the per-step deficit by 14–21% (TinyStories g3–g8) at
  *every* step, in the same direction. That bias is the source of the rollout failure.
- **Pre-registration.** T1's pre-registered pass criterion was the **rollout** within 0.1N, and it failed (0.275N).
  "One step within 0.03N" was not a pre-registered tolerance, and g1 (0.064N) was excluded after the fact.
- **Partial rescue (positive, on existing data).** With κ held at 0.33 (≈ κ_7), the recursion from the measured g8
  predicts g20 at 3.446 against 3.439 measured. The prediction is very sensitive to κ, though: 0.30 → 3.34, 0.40 →
  3.70.
- **Circularity.** κ is not a literal re-measurement of the lineage step: it is a separate run with a different
  batch. But it measures "the NLL gain of one anchored update from θ_{g−1}", which is close to the quantity being
  predicted. The constant-ratio baseline shows that the recursion structure adds little beyond "the mixed step is
  about 0.58× the fresh-only step from the same state". The recursion's implied ratio (0.52 → 0.44) is itself biased
  low against the actual ratio (0.68 → 0.54).

**Narrowing:**
- (a) Report the baseline table and the increment-relative error. Present T1 as *pre-registered: failed; post hoc
  one-step: within 0.03N (12–24% of each step)*.
- (b) A **portability test** that is not nearly guaranteed:
  - Use κ_g from the update-only control to predict a *different λ* (the λ = 1 / 16 / 64 forks at g7 and the λ = 4 /
    11 forks at g8 already exist), and a different lineage.
  - App. B1: update-only forks along `wo_fresh` at g2, g4, g6 and along `we_ewcfresh4` at g2, g4, g6
    (`--batch fresh --strength-rule meff --curve`). Predict those lineages' m_g with no fit.
  - Expected outcomes:
    - If κ is a state property, the error is ≤ 0.03N.
    - If it is specific to the mixed lineage's batch, the error is ≥ 0.05N.

  About 6 forks, each the cost of one generation.
- (c) Rewritten claim: *"The update-only control, measured at the lineage state, predicts each next generation to
  within 12–24% of the step (≤0.03N), comparable to simple extrapolation; chained, it over-attributes the gap by
  27–40% (TinyStories) and 12–15% (WikiText), and the pre-registered rollout test fails."*

### G4. "Learner-side, not synthetic data" is suggested, not established. MAJOR.
- **History vs level.** Two seeds, and the optimizer recipe is controlled (level_recipe 1.07 / 1.00). This is
  strong, and it is the paper's best result.
- **"No synthetic data".** The control used (`wo_fresh`) still self-distills on 2N model-sampled anchor contexts. The
  only lineages with no synthetic data (EWC / L2 fresh) absorb **0.61–0.64**, against 0.39–0.40 for the fresh-only
  KL lineage at a similar level.
  - That gap is as large as the wm_grow-vs-scratch gap is used to argue. It is *evidence that the self-distillation
    channel on synthetic contexts contributes*.
  - The EWC anchor was also much weaker (README), so the comparison is confounded both ways.
- **Copy loss.** "Zero copy loss" is measured only without a fresh-data pull. Absorption, as the update-only control
  measures it, also contains any forgetting under load. The README itself flags this, and `wr_prev` / anchor
  coverage show it is small (A4: KL off-ν about 1.2× on-ν), but the draft does not separate the two.

**Narrowing:**
- (a) Restate with the EWC numbers and say that `wo_fresh` has synthetic contexts.
  `reports/tinystory_diagnose.json` → `forgetting` (NLL on the g0/1/4/8/… fresh batches over generations) can bound
  forgetting under load. Report it.
- (b) **The cleanest cheap fork:** a level test from `we_ewcfresh4` at g6, the EWC lineage whose strength matches the
  KL's first-step gains.
  - If it gives about 0.4, anchoring per se causes absorption.
  - If it gives about 0.9, KL self-distillation on synthetic contexts does.

  Alternatively, rerun the `wo_fresh` update-only fork with anchor contexts drawn from held-out *real* stories
  (`anchor_previous_real`-style).
- (c) Rewritten claim: *"Absorption loss arises in anchored sequential updates without synthetic training rows and
  depends on training history rather than level; whether self-distillation on model-sampled anchor contexts
  contributes is not yet separated (an EWC lineage with no synthetic data absorbs 0.61 against 0.40)."*

### G5. "κ ≤ ½ ⇒ vanishing efficiency matches the LM" is not a test. MAJOR (the draft half-admits this in App. A).
- The exact theory's η = m/M_n also falls (from 1 toward f = 0.5), so "falling η = 0.31" does not diagnose
  vanishing efficiency.
- What does discriminate is the growth exponent. Fitting m = A + B n^p to the 3-seed mean (g3–g20) gives **p ≈ 0.58**.
  Increments fall from 0.13 to 0.076N, and the log-log slope over g10–20 is 0.43. That is *consistent* with
  m ∝ n^{2κ} (2κ ≈ 0.6–0.66).
- But 20 generations cannot separate n^{0.6} from a slowly decaying transient. main.tex itself says this is open.
- And by G1 the relevant κ_s is about 0.5.
- **Narrowing:** (a) Report the exponent fit as consistent evidence. (c) Rescope as in G1. (b) The only real test is
  long-horizon (g20 → g40 on one seed, about 20 generations of compute). Not cheap.

### G6. Is the taxonomy exhaustive? MAJOR (conceptual).
"Absorption loss" is operationally *whatever the update-only control loses relative to the plain-fit yardstick*. It
therefore bundles several things:
- genuine under-learning;
- forgetting under load;
- the halved optimizer budget of the fresh-only arm;
- curvature mismatch of the scalar KL metric (theory notes §3);
- implicit bias;
- yardstick mismatch (the yardstick is an early-stopped, wd = 0.1 from-scratch fit; level_recipe reaches gain 1.07
  > 1, so "exact absorption = 1" is not an upper bound).

The taxonomy is exhaustive by construction, because the last row is a residual category. The "regularization fit
bias" row overlaps absorption, and the LM instance of that row is ✗.

**Narrowing:**
- (c) Say explicitly that absorption is defined operationally by the control, and that the taxonomy is complete
  *relative to the controls* rather than mechanistically.
- Merge "regularization fit bias" into the absorption row as a candidate mechanism, not a separate cause.

### G7. Relevance of the toy (§9). MINOR–MAJOR (scope).
The toy proves that a mechanism *sufficient* for all four signatures exists. Every LM instance of it fails
(dropout, relative dropout, annealed dropout, weight decay, shrink-and-perturb), so it no longer explains anything in
the LM. S3 also fails at f = 0.2.

**Narrowing:** (c) Move it to an appendix titled "signatures are not unique to one mechanism; a non-neural learner
reproduces them". Remove "C8 strong".

### G8. Single seeds and missing raw data. MINOR (as caveats) to MAJOR (for C6/C7).
- The update-only series, multiplicity, ensembles and dropout forks are single-seed.
- Child-level noise is tiny: a fresh-batch redraw moves m by 0.002N, `upd_fresh` against `upd_fresh_r1`.
- But lineage-to-lineage spread is 0.07N at g20, and κ for seeds 3101 / 3102 is unknown.
- The ensemble numbers behind C6/C7 are not on disk.

**Narrowing:**
- (a) Commit the ensemble / A3 result JSONs.
- (b) Seed-3101 update-only forks at g2, g5, g8 (3 forks; App. B3). Expected: κ within ±0.02 if κ is a state
  property. The level test suggests this, since level2_six gives 0.51.

### G9. The "two independent estimates" of sampling noise. MINOR.
- An output ensemble of children (geometric 2.432 vs mixture 2.476 differ by 0.044N) is not the same counterfactual
  as training on M draws. Agreement within 0.008N between methods with this much aggregation-rule spread is partly
  luck.
- **Narrowing:** (c) Call it "consistent", not "independent agreement", and state the geometric/mixture choice.

---

## 4. What is solid (keep and foreground)

1. The copy-only control with matched masks (exact; a lemma plus 20 generations).
2. **History, not level:** gain 0.50 against 0.89–0.96 at matched NLL. It replicates on two seeds, and it controls
   for the optimizer recipe (level_recipe) and the AdamW state (batch6 against level_six).
3. The κ of the lineage state is invariant to step size: 0.31–0.33 across b = 0.125N to 0.5N (batch6 / level_six).
   This is new from existing data, and it supports the update-only control as a state measurement.
4. One-step accounting replicates on WikiText.
5. The λ-sweep plus multiplicity plus ensemble jointly identify a two-parameter absorption: signal about 0.5, noise
   about 2×, not compensable by λ. **This is a sharper and better-supported result than the draft's headline.**

---

## 5. Devil's-advocate strongest counter-argument

"Absorption loss" is a renamed residual. The update-only control is one anchored fine-tune from the same state as the
lineage step. That it predicts the next lineage step to within the step's own 12–24% says little: so does
extrapolating the previous increment, and so does a fitted constant ratio.

The one-parameter interpretation that carries all the theory (κ as a step fraction, its map to trust slope, the ½
threshold) is contradicted by the authors' own λ-sweep. The model it implies says a weaker anchor would recover the
theory; the fork says it loses 0.18N.

The budget assigns a third of the gap to synthetic noise, measured against a benchmark that already pays more
synthetic noise than the LM does. Its absorption row is a remainder.

The "learner-side" classification rests on a control (`wo_fresh`) that still self-distills on model samples. The one
control that is truly free of synthetic data (EWC) absorbs markedly better.

What remains is an interesting but narrower empirical fact: lineage models built by KL-anchored updates learn half as
much from a fresh batch as level-matched models trained on real data, and no anchor strength, dropout, weight decay
or shrink-and-perturb fixes it. That is a continual-learning finding presented as a collapse taxonomy.

---

## 6. Overall verdict and minimal changes

**Verdict:**
- Main ML venue: reject in current form. The claims outrun the evidence on the theory-to-LM link (G1, G5), the
  budget (G2) and the strength of the predictive test (G3).
- Workshop: a weak accept after rescoping. The controls, the history result and the honest pre-registration are
  genuine contributions.

**Minimal set of changes. None needs new compute; items 1–5 are writing plus the analyses above.**
1. Replace the 1-parameter κ with the 2-parameter (signal, noise) model as the primary description. Report the
   λ-sweep table from G1. Reframe the corollary as "the signal share sits at the ½ threshold; absorption is *not*
   compensable by λ" (G1, G5).
2. Rebuild §8 as a κ-model budget plus separate intervention rows. Delete "every row measured, rows add up" and the
   "at most a third" message, or restate it as an intervention gain against exact theory's 0.091N (G2).
3. Present T1 honestly:
   - the pre-registered rollout failed;
   - one-step is post hoc;
   - include g1 (0.064N);
   - add the naive-baseline table and increment-relative errors;
   - fix "25% / 13%" to 40% / 27% (TinyStories, from g0 / g1) and 14–15% / 12–14% (WikiText).
4. Fix the terminology: separate gain/B from κ everywhere (N1, N2, N9), and use one η definition (N5).
5. Correct the learner-side evidence: `wo_fresh` has synthetic anchor contexts; EWC absorbs 0.61 against 0.40.
   Rescope C4 as in G4. State that "absorption" is operational and that the taxonomy is complete relative to the
   controls (G6).
6. Move the toy to an appendix (G7). Commit the ensemble / A3 JSONs (N11).

**Cheap experiments that would most raise the paper (in order):**
- (i) A level test from `we_ewcfresh4` at g6 (1 fork, 2 batch sizes): it separates anchoring from self-distillation.
- (ii) Update-only forks along `wo_fresh` and `we_ewcfresh4` at g2, g4, g6, predicting those lineages with no fit
  (6 forks): a portability test that is not nearly guaranteed.
- (iii) Seed-3101 update-only forks at g2, g5, g8 (3 forks).
- (iv) A κ-compensated anchor arm at g7 (λ' = κ_s(1+λ) − 1 ≈ 1.75 with κ_s = 0.5):
  - the 2-parameter model predicts 2.13–2.15N (computed);
  - the 1-parameter model predicts 2.25N (computed);
  - the lineage at λ = 4.5 measures 2.19N.

  This is a direct, pre-registrable discriminating test that extends the existing λ = 1 point.
