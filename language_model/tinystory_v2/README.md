# TinyStories: KL anchoring in a ~9M-parameter GPT

The language-model experiments of the report. A GPT (8 layers, width 256, ~8.6M parameters) is trained on N = 10,000
TinyStories stories per generation, with fresh fraction f = 0.5: each generation sees fN new real stories and
(1 − f)N stories sampled from its own previous model, with no archive of earlier data and no provenance labels.

For the generation-6 evidence-adaptive anchor probe, controls, and Engaging launch/resume commands, see
[ADAPTIVE_EXPERIMENT.md](ADAPTIVE_EXPERIMENT.md).
The revised gate and staged Engaging run are documented in [ADAPTIVE_V2.md](ADAPTIVE_V2.md).
For a direct full-batch comparison of larger KL strengths, see [STRONG_ANCHOR.md](STRONG_ANCHOR.md).
For the gate that picks a weaker, standard or stronger anchor per context group, see
[ADAPTIVE_THREEWAY.md](ADAPTIVE_THREEWAY.md).

Two protocols:

* **From scratch** (`config_overnight.json`, `config.json`, `config_long.json`, `config_growing.json`,
  `config_baselines.json`): every generation starts from random parameters and inherits the previous model only
  through the KL anchor. Copying through the anchor is lossy, and the anchored learners saturate where Eq. (3) with
  the measured copy loss predicts.
* **Warm start with matched dropout masks** (`config_warm_matched*.json`): every generation starts from the previous
  weights, and the teacher runs with the student's dropout masks, so the copy step is exact. The growing anchor then
  keeps gaining effective samples for 20 generations (three seeds).

## Design

**Stage 1, sweep.** For each m in `sweep_sizes`, train from scratch on the first m stories of a seeded permutation. Early-stop on validation NLL (patience 4, max 60 epochs). This gives three things:

1. **The learning curve** CE_real(m).
2. **The cumulative-real reference.** Mixed learners receive `order[:N]` at generation 0, then the next fN stories each generation. So all the real data they have seen by generation n is exactly `order[:M_n]`, with M_n = N(1 + fn). That is the sweep subset of size M_n.
3. **E\***, the best epoch count at m = N, used for every recursion fit.

**Stage 2, recursion.** One shared generation 0 (N real stories, E\* epochs), then n = 1…G:

* `unregularized`: fN fresh + (1−f)N temperature-1 samples from its own previous model, cross-entropy only.
* `kl<λ>`: the same batch, plus λ · KL(previous ‖ current) over the full vocabulary on every token.
* `fresh_reset`: N new real stories from a disjoint region. It is memoryless, so its generation-to-generation wobble is the fit-to-fit noise level.

**Theory overlay.** Prop. 3.1 gives m_eff(n)/N = 1 / (ρ^{2n} + (1−ρ^{2n}) / (f[2(1+λ)−f])), with ρ = 1 − f/(1+λ). The predicted test NLL is CE_real(m_eff(n)·N), read off the sweep curve. The measured m_eff inverts the same curve.

For f = 0.5, λ = 5, the theory gives 1.15, 1.32, 1.51, 1.71 at n = 1…4. Unregularized gives 0.80, 0.76, 0.75, 0.75.

## Outputs

* `SWEEP_OUT/learning_curve.png` and `curve.json`: the curve, best epochs, CE(m) − CE(2m) and a suggested N.
* `CHECK_OUT/comparison.png`:
  * left: test NLL with theory predictions (dotted) and the cumulative-real reference;
  * right: measured effective sample size vs theory.
* `CHECK_OUT/training_curves.png`: per-epoch validation NLL of every fit.
* `CHECK_OUT/summary.json`, plus `metrics.json` for each generation, with per-epoch history and diagnostics.

## Overnight grid (v2.1)

The first check (N = 10k, f = 0.5, λ = 5, one seed) showed:
* unregularized follows Prop. 3.1, at 0.69N vs 0.75N predicted;
* KL improves at generation 1 (1.09N vs 1.15N), then drifts back to 0.95N by generation 4.

The grid below tests why: 3 seeds, 6 generations, all reset each generation. Each KL variant is a dict in `config_overnight.json["variants"]` (this run predates the launch scripts; it has no launch name).

| Variant | What it tests |
|---|---|
| `kl5` | Replicate the first check over 3 seeds |
| `kl2` | Weaker anchor: less reliance on an imperfect teacher, less variance reduction |
| `kl5ctx2` | KL also averaged over 2N extra stories sampled from the previous model (contexts only, never cross-entropy targets): a wider ν in Eq. 2 |
| `kl5ep2` | Twice the epochs for KL fits |
| `distill` (seed 3100) | **Control:** no fresh data, KL-only to the previous model. Theory: stays at generation 0. Any upward drift is the per-generation re-learning loss |
| `distillctx2` (seed 3100) | The same control with 2N extra KL contexts: does wider ν shrink that loss? |

**Loss with extra contexts:** CE(train rows)/T_train + λ · KL(train + extra rows)/T_kl. Without extra rows this is the original (CE + λ KL)/T. The distill controls use CE weight 0 and λ = 1.

**Reading it:**
* If `distill` drifts up by roughly the amount KL falls short of the theory, the shortfall is re-learning loss.
* `distillctx2`, `kl5ctx2` and `kl5ep2` then show which knob reduces it.
* `distill` only runs seed 3100, so compare its curve to that seed's generation 0, the first point of its own line.

## Predict-then-measure run (v2.2, `config.json`)

The overnight grid's config is saved as `config_overnight.json`.

**Finding.** The distillation controls show that re-learning the previous model from scratch loses τ²_n per generation, measured as the rise of N/m_eff: about 0.1 at generation 1 and about 0.2 afterwards. Prop. 3.1 with that loss added,

V_n = (1 − f a)² (V_{n−1} + τ²_n) + a²,  with V = N/m_eff and a = 1/(1+λ),

predicts the KL learners without fitting anything:
* λ = 5: within 0.03 at every generation.
* λ = 5 with extra contexts: within 0.05.
* λ = 2: over-predicted by up to 0.17.

**This run** (4 generations; `"baselines": []` because the overnight run already has unregularized and fresh reset):

| Variant | Seeds | Role |
|---|---|---|
| `distillep2` | 3100 | Control: copy loss with 2× epochs |
| `distillctx2ep2` | 3100 | Control: copy loss with 2× epochs and 2N extra KL contexts |
| `kl2ep2` | 3100–3102 | λ = 2, 2× epochs; predicted from `distillep2` |
| `kl2ctx2ep2` | 3100–3101 | λ = 2, 2× epochs, +2N contexts; predicted from `distillctx2ep2` |
| `kl5ctx2ep2` | 3100–3101 | λ = 5, same settings; predicted from `distillctx2ep2` |

A variant's `"control"` key names its distillation control. `plot` then draws a dash-dot line in the same colour: Prop. 3.1 plus that control's measured copy loss. That line uses no KL-learner data, so agreement with the solid line is an out-of-sample test. The printed table adds the column `+copy`.

## 12-generation from-scratch runs (`config_long.json`, `config_growing.json`, `config_baselines.json`)

`long` continues `kl5ctx2ep2` (λ = 5, +2N KL contexts, 2× epochs) to 12 generations, reusing generations 0–4 of the
predict run; `growing` runs the growing schedule λₙ = (1 + nf²)/f − 1 with the same settings; `baselines` runs the
unregularized and fresh-only learners to 12 generations from the same generation 0. The constant anchor levels off at
about 1.4N (1.42N at generation 4, 1.34N at 12) and the growing anchor peaks at 1.52N at generation 4 and then drifts
down to 1.39N at 12: the copy-loss ceiling of Prop. 3, with the growing schedule over-trusting a lossy copy late.

`scratch12` (`config_scratch12.json`) runs every other from-scratch learner of the report's Fig. 3 for 12 generations
in one run, with the current code: the two baselines, the four copy-only controls (original, +2N contexts, 2× epochs,
both; seed 3100) and the anchored learners `kl5`, `kl2`, `kl5ctx2`, `kl5ep2`, `kl2ep2`, `kl2ctx2ep2` (seeds 3100, 3101).
The earlier runs of these learners stopped at 4 (`predict`) or 6 (overnight) generations.

## Warm start with matched dropout masks (`config_warm_matched.json`, `_s2`, `_s3`)

From generation 1 on, each learner starts from the previous generation's weights (`"init": "warm"`) and fine-tunes:
lr 1e-4 with 50 warmup steps and cosine decay to 0, weight decay 0, AdamW state carried from the previous generation
(`"carry_optimizer": true`), 2× E\* epochs and +2N KL contexts, growing λₙ. Generation 0 and the sweep keep the shared
settings, so the learning curve still converts test NLL to m_eff. Each fit records its settings under `optimizer` in
`metrics.json`.

**Matched masks** (`"matched_masks": true`). Prop. 4.2's linear growth needs an idempotent copy step: training from
θₙ₋₁ on a loss with no new information must return θₙ₋₁. With the teacher in eval mode and the student under dropout it
does not: the student is pulled towards a network it is not, and even a warm copy drifts every generation. With matched
masks the teacher runs in training mode on a forked random stream, so it draws exactly the student's dropout masks: at
θ = θₙ₋₁ the KL and its gradient are zero under every mask, and both terms keep dropout. The first step of each warm fit
checks this (KL per token ≈ 0) and stops the run if the masks are not shared.

| Learner | Run | Seeds | Role |
|---|---|---|---|
| `wmcp` | `warmmatch` | 3100 | Copy-only control (no fresh data, KL only) |
| `wm_grow` | `warmmatch`, `warmmatch2`, `warmmatch3` | 3100, 3101, 3102 | Growing KL anchor |

Results (m_eff/N; summaries in `reports/tinystory_warmmatch{,2,3}_summary.json`):

| Generation | 1 | 3 | 6 | 12 | 20 |
|---|---|---|---|---|---|
| `wm_grow`, mean of 3 seeds | 1.26 | 1.63 | 2.05 | 2.76 | 3.44 |
| Eval-mode teacher, otherwise identical (`wf_grow`, 2 seeds) | 1.30 | 1.62 | 1.87 | 2.05 | 1.96 |
| Exact-copy theory 1 + nf² | 1.25 | 1.75 | 2.50 | 4.00 | 6.00 |

* `wmcp` stays at test NLL 2.211 for 20 generations: measured copy loss 0.000. With an eval-mode teacher the same
  control's copy loss rose to 0.11 per generation.
* The three seeds of `wm_grow` agree within 0.07N; test NLL at generation 20 is 1.795, 1.793, 1.799. All three still
  gain about 0.09N per generation over generations 10–20.
* Against theory: within 6% through generation 3, 58% of it at generation 20; efficiency η₂₀ = 0.31 (theory 0.55).
* The eval-mode-teacher comparison (`wf_grow`, `wcp`) is in `reports/tinystory_warm12_summary.json`, and the warm
  start without an explicit anchor (`wf_unreg`: λ = 0, 1× epochs, no extra KL contexts, seed 3100, 24 generations;
  1.90N at generation 12, 2.20N at 20) in `reports/tinystory_warm24_summary.json`. Their configurations and the other
  warm-start experiments that led here were removed in the cleanup; they are in the git tag `pre-cleanup`.
* Student dropout off with the standard teacher (`wndcp`, `wnd_grow`; seed 3100, 8 generations): the copy-only control
  stays at 1.00N but the anchored learner overfits and falls to 0.74N. Summary in
  `reports/tinystory_warmnodrop_summary.json` (`from_mac.sh fetch warmnodrop`; the appendix table of the report).
* The original `warmmatch` run also had a grow-then-cap learner (`wm_cap`, λ capped at 4), identical to `wm_grow` within
  0.001 in test NLL; it was removed from the configuration.

m_eff can be measured up to 4N, the largest sweep size.

## Optimizer pilot for the matched-mask learner (`warmtune`, `config_warm_tune.json`)

`wm_grow` gains about a third of what the exact-copy theory predicts late in the run, although its copy is exact. One
explanation is that the fine-tune (2x epochs, peak learning rate 1e-4 with cosine decay) stops short of the optimum of
the anchored objective, which keeps the model closer to its predecessor than the schedule intends. The pilot tests it
with four variants of `wm_grow` that differ only in the optimizer (seed 3100, 8 generations, matched masks):

| Variant | Peak learning rate | Epochs |
|---|---|---|
| `wm_grow` (existing run, the reference) | 1e-4 | 2x |
| `wt_lr2` | 2e-4 | 2x |
| `wt_lr3` | 3e-4 | 2x |
| `wt_ep4` | 1e-4 | 4x |
| `wt_lr2ep4` | 2e-4 | 4x |

Generation 0 is copied from the `warmmatch` run, so every variant starts from the model `wm_grow` (seed 3100) started
from. Reference values of `wm_grow`, m_eff/N at generations 1-8: 1.27, 1.47, 1.64, 1.79, 1.92, 2.06, 2.20, 2.32; theory
1.25 to 3.00. `status warmtune` prints validation NLL as well as test NLL: compare the settings on validation and report
test. A setting chosen here still needs its own copy-only control and more seeds before it replaces `wm_grow`.

## Temperature inside the KL anchor (`kltemp`, `config_warm_kltemp.json`)

The variant key `anchor_temperature` T compares the two models at temperature T inside the KL anchor: both sets of
logits are divided by T and the KL is multiplied by T² (the distillation scaling). An exact copy still has zero KL and
zero gradient for every T, so the matched-mask copy stays exact; what changes is which tokens the anchor weighs. Near a
copy the anchor's curvature is the Fisher information of the tempered distribution: T > 1 gives low-probability tokens
more weight, T < 1 less. Only the training loss changes: the synthetic stories, the anchor contexts and the reported
validation KL stay at temperature 1. (For a Gaussian mean this is only a change of anchor strength, λ → λT.)

`kltemp` runs the matched-mask growing anchor with T = 0.5, 2 and 4 (seed 3100, 6 generations), from the generation 0
that `wm_grow` started from. Reference, `wm_grow` at T = 1: m_eff/N = 1.27, 1.47, 1.64, 1.79, 1.92, 2.06 at
generations 1-6 (test NLL 2.118, 2.063, 2.024, 1.992, 1.966, 1.943). Compare the settings on validation NLL
(`status kltemp` prints it) and report test.

## More contexts in the KL anchor (`contexts`, `config_warm_contexts.json`)

The theory's anchor compares the two models on every input; ours compares them on the batch's N stories plus
`anchor_factor` × N stories sampled from the previous model (2N for `wm_grow`), redrawn each generation. If the model
keeps to the previous one on those contexts but drifts elsewhere, earlier information leaks although the copy-only
control is flat (the control has no fresh data pulling on it). `contexts` tests this with 0, 4N and 8N extra contexts
(`wc_k0`, `wc_k4`, `wc_k8`; seed 3100, 6 generations, the generation 0 of `wm_grow`). The KL term is an average over
its contexts, so the anchor strength per token is unchanged and only the coverage differs. Reference: `wm_grow`
(2N) has m_eff/N = 1.27, 1.47, 1.64, 1.79, 1.92, 2.06 at generations 1-6; the exact-copy theory 1.25 to 2.50. A fit
costs about (1 + factor)/3 of a `wm_grow` fit, so `wc_k8` is about three times slower.

## Fewer epochs per generation (`epochs`, `config_warm_epochs.json`)

E\* = 21 epochs is the early-stopping optimum for a fit from scratch on N real stories, and the anchored learners use
2 E\* because a from-scratch learner must also rebuild its predecessor. A warm-started learner starts as its
predecessor, yet `wm_grow` kept 2 E\*: its training cross-entropy on the fresh stories is about 1.65 against 2.0-2.1
on test, and in `warmtune` more optimization lowered the first and slightly raised the second. `epochs` tests the other
direction with 1x, 0.5x and 0.25x E\* (21, 10 and 5 epochs; `we_e1`, `we_e05`, `we_e025`; seed 3100, 6 generations,
the generation 0 of `wm_grow`). Reference: `wm_grow` (2x) has m_eff/N = 1.27, 1.47, 1.64, 1.79, 1.92, 2.06 at
generations 1-6. Compare on validation NLL (`status epochs` prints it).

`from_mac.sh cancel RUN` cancels a run's jobs and keeps what it has finished; `resume RUN` continues it with its own
frozen code, and `resume RUN after OTHER` does so once OTHER's jobs have ended.

## Diagnostics: where the matched-mask learner falls short (`oracles`, `diagnose`)

`wm_grow` gains about 0.13N per generation where the exact-copy theory gives 0.25N, and the copy, the anchor strength,
the amount of optimization and the number of anchor contexts do not explain it. Two more checks locate the loss.

**`oracles`** (`config_warm_oracles.json`; seed 3100, 6 generations, the generation 0 of `wm_grow`) trains four learners
that the fixed-budget setting does not allow. Compare each with `wm_grow` (m_eff/N = 1.27, 1.47, 1.64, 1.79, 1.92, 2.06
at generations 1-6) and with its own ceiling:

| Variant | What it trains on | Ceiling | What it tells |
|---|---|---|---|
| `wo_cumulative` | every real story received so far (`batch: cumulative`), warm start, the sweep's optimizer and early stopping, no anchor | 1 + nf (the sweep fit at M_n) | below the ceiling: warm-starting itself costs data |
| `wo_recipe` | the same data with `wm_grow`'s optimizer (1e-4 cosine, 2 E\* epochs) | 1 + nf | below `wo_cumulative`: the fixed recipe costs data even with an archive |
| `wo_fresh` | only the fN fresh stories (`batch: fresh`), anchored with λ_n = (1 + nf)/f − 1 (`schedule: growing_fresh`) | 1 + nf | far below the ceiling although no synthetic row is in the batch: the anchor does not stand in for the archive |
| `wr_prev` | `wm_grow` plus the previous generation's real stories as KL contexts (`anchor_previous_real`) | 1 + nf² | above `wm_grow`: sampled contexts do not protect what was learned last |

**`diagnose`** (`diagnose.py`) trains nothing. It scores every saved generation of the matched-mask (three seeds),
eval-mode, from-scratch and no-anchor learners, the `oracles` and `epochs` learners once they exist, and the nine
learning-curve models (seed 3100), on the held-out stories:

- test NLL by frequency of the target token (five groups of equal token mass), converted to m_eff on each group's own
  learning curve: even knowledge gives the same m_eff in every group;
- the same by position in the story;
- NLL with the logits rescaled by a temperature chosen on validation: what part of the shortfall is calibration;
- NLL of every generation of `wm_grow` on the fresh stories of generations 0, 1, 4, 8, 12, 16, 20: what is kept of a
  batch after it has been trained on;
- per generation, training NLL on fresh and synthetic rows and the KL to the previous model.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch oracles    # first: diagnose waits for its jobs
bash language_model/tinystory_v2/engaging/from_mac.sh launch diagnose   # one pass now, one when oracles and epochs end
bash language_model/tinystory_v2/engaging/from_mac.sh status oracles    # or: status diagnose (prints the tables)
bash language_model/tinystory_v2/engaging/from_mac.sh fetch oracles     # reports/tinystory_oracles_*
bash language_model/tinystory_v2/engaging/from_mac.sh fetch diagnose    # reports/tinystory_diagnose.json
```

## A smaller model (`smallsweep`, `small`, `config_small.json`)

Does the gain per generation move towards the theory's f²N when the model has fewer parameters per training token?
The main model has 8.55M parameters for about 2.1M tokens per generation (0.25 tokens per parameter). `config_small.json`
keeps the data, N, f and the learner and changes the model to 2 layers of width 64 (0.66M parameters, about 3 tokens
per parameter). Its shared learning rate is 1e-3 (3e-4 would not converge within the epoch limit for a model this
small) with up to 120 epochs for the early-stopped reference fits; the learner keeps one third of the shared rate
(3e-4, cosine), as in the main runs. One step is still 32 stories (one microbatch of 32).

- `smallsweep`: the learning curve of the small model (9 sizes, 3 seeds), needed to convert its loss to m_eff.
- `small`: the matched-mask growing anchor (`wm_grow`, seeds 3100 and 3101) and its copy-only control (`wmcp`, seed
  3100) for 8 generations. The exact-copy theory gives m_eff/N = 1 + nf² = 3.0 at generation 8; the main model has 2.32.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch smallsweep
bash language_model/tinystory_v2/engaging/from_mac.sh launch small after smallsweep   # planned when the sweep's jobs end
bash language_model/tinystory_v2/engaging/from_mac.sh status smallsweep               # the curve; check "hit max epochs"
bash language_model/tinystory_v2/engaging/from_mac.sh status small
bash language_model/tinystory_v2/engaging/from_mac.sh fetch small                     # reports/tinystory_small_*
```

Read the result with the curve in hand: if CE(N) − CE(4N) of the small model is only a few hundredths of a nat, m_eff
is poorly determined and the comparison says little.

## A larger model (`bigsweep`, `config_big.json`)

Would a lineage whose model grows with its data escape absorption loss, as the histogram whose resolution grows does?
Only if capacity limits the systematic error in the first place. A first check that runs no lineage: the learning
curve of a model about three times larger (12 layers, width 384, 6 heads: 24.6M parameters; everything else as in
`config.json`), fitted from scratch with early stopping at N, 2N, 4N and 8N, on the stories the main sweep uses
(seed 3100; the order of the stories depends on the seed alone).

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch bigsweep   # four fits, two at a time
bash language_model/tinystory_v2/engaging/from_mac.sh status bigsweep   # the curve so far; check "hit max epochs"
bash language_model/tinystory_v2/engaging/from_mac.sh fetch bigsweep    # reports/tinystory_bigsweep_curve.json
```

Compare with the test NLL of the main model at the same sizes (`reports/tinystory_sweepx_curve.json`):

| Model | N | 2N | 4N | 8N |
|---|---|---|---|---|
| main (8.55M parameters) | 2.211 | 1.953 | 1.756 | 1.610 |
| larger (24.6M parameters) | 2.199 | 1.943 | 1.739 | 1.567 |
| difference | 0.012 | 0.009 | 0.017 | 0.044 |

Reading. Fits of the main model at N on three seeds differ by about 0.006 nats (2.211, 2.206, 2.218), so a difference
of 0.01 to 0.02 says little. The larger model no better than that at every size: capacity does not limit the model at
these budgets, and a larger network would not shrink the systematic error. Better by a margin that widens with m:
capacity matters more as data accumulates, and a lineage whose model grows is the next experiment (new blocks whose
output is initialized to zero leave the function unchanged, so the copy stays exact).

**Result (seed 3100).** The larger model is better at every size, by 0.01 to 0.02 nats up to 4N and by 0.044 at 8N.
On the main model's curve that is worth 3% more stories at N and 2N, 7% at 4N and 29% at 8N. Its best epoch is 12, 12,
12 and 19, where the main model's rises from 21 at N to 39 at 4N and 59 at 8N. So capacity limits little in the range
the 40-generation learner covers (m_eff up to 4.7N) and starts to matter beyond it. Two cautions for the 8N column: one
seed, and the main model's 8N fit has its best epoch one short of the 60-epoch limit, so it may not have finished
improving and the difference is an upper bound. At generation 40 the learner (test NLL 1.72) is about 0.17 nats above a
fit of the main model on the N(1 + n f^2) = 11N stories that the theory credits it with; a model three times larger
closes 0.02 to 0.04 of a gap of that size in a direct fit. Capacity is not the main limit here.

### The lineage with the larger model (`big`, `config_big_lineage.json`)

One fit says little about a lineage, where gains and losses compound. `big` runs the matched-mask growing anchor
(`wm_grow`) and its copy-only control (`wmcp`) of the main runs with the larger model, for 20 generations (seed 3100),
and reads m_eff on the larger model's own curve (`ts2-big-sweep`; the fits train for 12 or 24 epochs, its best epoch
count at N). The model is large from generation 0 and does not grow: the architecture never changes, so the copy stays
exact, and any capacity a growing model would add later is there from the start. If capacity controls absorption loss,
this lineage keeps more of its data than the main one.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch big    # two chains of 20 fits, one GPU each
bash language_model/tinystory_v2/engaging/from_mac.sh status big    # finished generations so far
bash language_model/tinystory_v2/engaging/from_mac.sh fetch big     # reports/tinystory_big_*
```

Compare m_eff/N with the main model (seed 3100) at the same generation:

| Generation | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| exact-copy theory, 1 + n f^2 | 1.25 | 1.50 | 2.00 | 2.50 | 3.00 | 4.00 | 5.00 | 6.00 |
| main model `wm_grow` | 1.27 | 1.47 | 1.79 | 2.06 | 2.32 | 2.77 | 3.13 | 3.45 |

Reading. Near the main model's row: capacity does not control absorption loss, and a model that grows would not either.
Clearly above it and closer to the theory's row (by generation 8, 2.6 or more against 2.32): capacity matters over
generations although it barely matters in one fit, and a lineage whose model grows is worth building. The control
should stay at its generation-0 test NLL (an exact copy). The larger model's curve has four sizes from N to 8N, so
m_eff is blank where a model is below N (the control can be, by a hair) and is interpolated between sizes a factor of
two apart, which can misplace it by about 2%.

## Model sizes (`small15`, `size2m`, `size4m`)

Does the capacity of the model change how much a lineage keeps? The same matched-mask growing anchor (`wm_grow`, seeds
3100 and 3101) and copy-only control (`wmcp`, seed 3100) for 15 generations at three sizes below the main model, each
read on the learning curve of its own size. With the main model and the larger one (`big`) this gives five sizes over a
37-fold range of parameters.

| Launch name | Model | Parameters | Shared / learner rate | Learning curve |
|---|---|---|---|---|
| `small15` | 2 layers, width 64 | 0.66M | 1e-3 / 3e-4 | `smallsweep` (done) |
| `size2m` | 4 layers, width 128 | 1.91M | 1e-3 / 3e-4 | `size2msweep` |
| `size4m` | 6 layers, width 192 | 4.34M | 6e-4 / 2e-4 | `size4msweep` |
| main (`warmmatch`) | 8 layers, width 256 | 8.55M | 3e-4 / 1e-4 | `sweep` |
| `big` | 12 layers, width 384 | 24.6M | 3e-4 / 1e-4 | `bigsweep` |

`size2m1` and `size4m1` are the quick versions of `size2m` and `size4m`: one seed (3100) of the learner and of its
control, so two chains of 15 generations per size, and one generation 0 instead of three (an account limited to two
GPUs needs more than a day for the two-seed versions). `status sizes` and `fetch sizes` read the quick versions.

`small15` continues the 8-generation run `small` (it copies generations 0-8 and trains 9-15). The two new sizes use the
small model's configuration (one microbatch of 32 stories per step, up to 120 epochs for the early-stopped reference
fits) with a learning rate between the small model's and the main model's; these rates were not tuned.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch sizesweeps               # both learning curves (9 sizes, 3 seeds)
bash language_model/tinystory_v2/engaging/from_mac.sh launch size2m1 after size2msweep # planned when its sweep ends
bash language_model/tinystory_v2/engaging/from_mac.sh launch size4m1 after size4msweep # (or size2m, size4m: two seeds and a control)
bash language_model/tinystory_v2/engaging/from_mac.sh launch small15                  # starts now
bash language_model/tinystory_v2/engaging/from_mac.sh status sizesweeps               # the curves; check "hit max epochs"
bash language_model/tinystory_v2/engaging/from_mac.sh status sizes                    # the three lineages
bash language_model/tinystory_v2/engaging/from_mac.sh fetch sizesweeps                # reports/tinystory_size{2m,4m}sweep_curve.json
bash language_model/tinystory_v2/engaging/from_mac.sh fetch sizes                     # reports/tinystory_{small15,size2m1,size4m1}_*
```

### The small model's control is not flat (`small15exact`)

The copy-only control of `small15` loses 4% of its m_eff over 15 generations (test loss 2.7528 to 2.7596), where the
main model's and the larger models' controls stay within 0.4%. The copy itself is exact: with matched masks the
anchor's loss and gradient are zero at the previous model. What moves the control is AdamW. It applies the momentum it
carried from the previous fit, and once its second-moment estimate has forgotten the real gradients (it decays by a
factor e every thousand steps) it rescales rounding-level gradients to steps of the size of the learning rate, so the
weights wander. A CPU replica of the control (2 layers, width 64, single precision, 1,792 steps per generation) shows
the mechanism: the weights stay within 1e-5 of the teacher for six generations, then move by about 0.08 (L2) per
generation, and resetting the momentum does not prevent it. The cluster run's own logs were not inspected.
The small model's control has three times the main model's learning rate (3e-4 against 1e-4) and 2.7 times its steps
per generation (112 epochs against 42), and its flat learning curve turns 0.007 nats into 4% of m_eff.

`"null_step_tolerance": 1e-7` (see `common.OPTIMIZER_KEYS`) leaves out every step whose loss is below 1e-7 nats per
token. In the replica the control then stays at its teacher bit for bit. A fit with a cross-entropy term never has a
loss that small, so learners are unchanged and need no rerun. `small15exact` repeats the small model's control with
this option (seed 3100, 15 generations, generation 0 copied from `small15`):

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch small15exact
bash language_model/tinystory_v2/engaging/from_mac.sh status small15exact   # the log line "null steps ... N of N": every step skipped
bash language_model/tinystory_v2/engaging/from_mac.sh fetch small15exact    # reports/tinystory_small15exact_*
```

By the report's own accounting the drift is not what holds the small model back: the theory with the measured copy
loss gives 4.37N at generation 15 against 4.75N for an exact copy, and the learner is at 2.28N.

Reading. Compare m_eff/N at the same generation across sizes, each divided by its own generation-0 value (a
generation 0 is not exactly at N on its curve: 0.95 for the small model, 0.97 for the larger one). The main model has
2.32 at generation 8 and 3.05 at generation 15 (seed 3100); the exact-copy theory 3.00 and 4.75. Capacity matters
if the retained share rises steadily with size and by more than the measurement allows: a small model's learning curve
is flat, so 0.005 nats of seed noise moves its m_eff by about 6%, and two seeds of `small` differ by that much. Check
each sweep before reading its lineage: CE(N) - CE(4N) of a few hundredths of a nat makes m_eff meaningless.

## What a batch adds, by batch size (`batch0`, `batch6`, `batch`)

In `oracles`, the anchored learner with only fresh stories ties the archive learner at generation 1 and then adds
0.29N, 0.24N, ... 0.20N per batch of 0.5N where the archive learner adds about 0.5N. Is a batch worth less because it
is small relative to what the model still has to learn, or does every anchored update cost the same whatever it
brings? One anchored update from a fixed model, with fresh batches of b = 0.125N, 0.25N, 0.5N, N and 2N
(`batch: fresh`, `fresh_count`), separates the two. The anchor strength is λ = m/b for a starting model worth m
stories, so the exact-copy theory gives m + b: the gain per fresh story is 1 at every b.

- `batch0` starts from the generation 0 of `wm_grow` (m = N). Its b = 0.5N learner is `wo_fresh` at generation 1
  (1.40N), a check of the code path.
- `batch6` starts from generation 6 of `wm_grow` (seed 3100, m = 2.06N, 40,000 real stories seen;
  `engaging/start_from.py` copies it in as generation 0, and `fresh_start: 40000` gives it stories it has not seen).

Reading: gain/b flat in b and below 1, each story is used at a fixed discount; gain/b rising with b, small batches are
worth less per story (a gain below zero at the smallest b means a cost per update that does not depend on the batch).
Each fresh story is seen 2 E\* times at every b, so the number of optimizer steps grows with b.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch batch   # both runs; 5 one-generation fits each
bash language_model/tinystory_v2/engaging/from_mac.sh status batch
bash language_model/tinystory_v2/engaging/from_mac.sh fetch batch    # reports/tinystory_batch{0,6}_*
```

**Result (seed 3100).** Gain per fresh story, gain/b:

| Starting model | 0.125N | 0.25N | 0.5N | N | 2N |
|---|---|---|---|---|---|
| generation 0 (1.00N) | 0.95 | 0.88 | 0.80 | 0.74 | 0.72 |
| generation 6 of `wm_grow` (2.06N) | 0.51 | 0.50 | 0.50 | | |

A batch is not worth less for being small, and an update has no fixed cost: the discount belongs to the starting
model. 2N fresh stories in one update from generation 0 give 2.44N; in four updates of 0.5N (`wo_fresh`) 2.16N.

## Level or history (`level`)

Is a fresh story worth half to the generation-6 model because of its level (any model worth 2N absorbs half through
an anchor) or because of its history (a model built by anchored updates is a worse starting point than its test
loss says)? The same one-step update from models at that level that were trained on real stories only:

| Run | Starting model | Worth | Real stories seen | Batches |
|---|---|---|---|---|
| `level_ref2` | learning-curve model trained from scratch on 2N | 2.00N | 20,000 | 0.25N, 0.5N, N |
| `level_ref3` | the same at 3N | 3.00N | 30,000 | 0.25N, 0.5N |
| `level_arch` | archive learner `wo_cumulative` at generation 3 | 2.16N | 25,000 | 0.25N, 0.5N, N |
| `level_six` | generation 6 of `wm_grow`, as in `batch6` | 2.06N | 40,000 | 0.25N, 0.5N |

These models saved no AdamW state, so the learners start a new one (`carry_optimizer` off); `level_six` repeats
`batch6` that way and should again give 0.50. gain/b near 0.8 from the first three: history. Near 0.5: level.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch level   # four runs, ten one-generation fits
bash language_model/tinystory_v2/engaging/from_mac.sh status level
bash language_model/tinystory_v2/engaging/from_mac.sh fetch level    # reports/tinystory_level_*
```

**Result (seed 3100).** gain/b at 0.25N, 0.5N, N: `level_ref2` 0.96, 0.89, 0.82; `level_ref3` 0.95, 0.90;
`level_arch` 0.99, 0.91, 0.83; `level_six` 0.50, 0.50 (and `batch6`, AdamW carried, 0.50, 0.50, 0.51). History, not
level, and not the AdamW state: a model built by anchored generations learns half as much from the same update as a
model of the same test NLL trained on real stories, although both move as far (KL to the start 0.026-0.029 after
0.5N) and fit the fresh stories as well.

## Keeping the learner a good learner (`fixes`, `levelmore`)

The reference and archive models are trained with weight decay 0.1 and early stopping; `wm_grow` with weight decay 0,
a fixed 2 E\* epochs and a decaying 1e-4 rate. With all real data and `wm_grow`'s recipe (`wo_recipe`) the learner
reaches 2.49N at generation 6 against 3.64N and fits its stories to 1.10 against 1.33: the recipe memorizes. The
learning rate, the number of epochs and the AdamW state were tested and are not the cause; weight decay was not.

**`fixes`** (`config_fixes.json`; seed 3100, 6 generations, the generation 0 of `wm_grow`; compare with `wm_grow`,
2.06N at generation 6, theory 2.5N):

| Variant | Change from `wm_grow` |
|---|---|
| `wx_wd` | weight decay 0.1 |
| `wx_sp9` | shrink and perturb before each generation: weights = 0.9 x previous + 0.01 x fresh initialization (`shrink_perturb`) |
| `wx_sp7` | the same with 0.7 |
| `wo_recipewd` | `wo_recipe` (all real data, `wm_grow`'s recipe, no anchor) with weight decay 0.1; 3.64N would mean weight decay explains `wo_recipe`'s gap |

Shrink and perturb (Ash & Adams, 2020) restores the ability of a warm-started network to learn; the anchor's teacher
is the previous model unchanged, so it pulls back what the shrinking removes.

**`levelmore`**: `level2_six` and `level2_ref2` repeat `level_six` and `level_ref2` with seed 3101 (generation 6 of
`wm_grow` seed 3101; the seed-3100 learning-curve model, the only one the sweep kept, with seed 3101's data and
randomness). `level_fresh` starts from `wo_fresh` at generation 6 (2.57N, anchored updates on fresh stories only): 0.5
means the anchored updates cause it, 0.9 the synthetic rows.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch fixes
bash language_model/tinystory_v2/engaging/from_mac.sh launch levelmore
bash language_model/tinystory_v2/engaging/from_mac.sh status fixes       # or: status levelmore
bash language_model/tinystory_v2/engaging/from_mac.sh fetch fixes        # reports/tinystory_fixes_*
bash language_model/tinystory_v2/engaging/from_mac.sh fetch levelmore    # reports/tinystory_level2_*, tinystory_level_fresh_*
```

**Result.** Seed 3101 repeats the level test: `level2_ref2` 0.96, 0.90; `level2_six` 0.51, 0.51. `level_fresh`
(anchored updates on fresh stories only, no synthetic rows) 0.39, 0.40: the anchored updates, not the synthetic rows.
`fixes` at generation 6: `wx_wd` 2.07N, `wx_sp9` 2.06N, `wx_sp7` 1.84N (`wm_grow` 2.06N); `wo_recipewd` 3.22N
(`wo_recipe` 2.49N, `wo_cumulative` 3.64N). Neither weight decay nor shrink and perturb helps the anchored learner.

## Self-distillation or anchor strength? (`ewc`, `constlam`, `level_recipe`)

Every generation the KL anchor trains the model toward its own predictions on its own samples: repeated
self-distillation, which acts as a regularizer that grows with every round (Mobahi, Farajtabar and Bartlett, 2020).
The reference and archive models were never self-distilled and learn well; the fresh-only anchored learner was, and
learns worst.

- **`ewc`** replaces the KL anchor by its second-order expansion in weight space,
  lambda_n * 1/2 sum_j F_j (theta_j - theta_prev_j)^2 per token, with F the previous model's diagonal Fisher per
  token (`anchor_space: ewc`, `model.diagonal_fisher`; EWC, Kirkpatrick et al., 2017). For the Gaussian model of the
  theory this is the KL anchor exactly. Nothing is trained toward the model's own outputs through the anchor.
  `we_ewc`: the standard mixed batch and schedule (compare `wm_grow`, 2.06N at generation 6, theory 2.5N).
  `we_ewcfresh`: fresh stories only (no self-generated data at all; compare `wo_fresh`, 2.57N, theory 4.0N).
  `we_l2fresh`: the same with the mean Fisher on every weight. The schedules are those of the KL learners; the
  diagonal Fisher drops the off-diagonal curvature, so the effective strength differs from the KL's.
- **`constlam`**: the matched-mask learner with a constant lambda = 0, 0.5, 1, 2, 8 (6 generations), chosen on
  validation NLL like a regularization constant (`wm_grow` uses 1.5 to 4 over these generations).
- **`level_recipe`**: the level test from `wo_recipe` at generation 5 (2.13N; `wm_grow`'s optimizer, never
  self-distilled). Near 0.9: the optimizer recipe is not the cause.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch ewc
bash language_model/tinystory_v2/engaging/from_mac.sh launch level_recipe
bash language_model/tinystory_v2/engaging/from_mac.sh launch constlam
```

**Result (seed 3100).** `level_recipe`: gain/b 1.07, 1.00, so the recipe is not the cause; only models built by
KL-anchored updates learn poorly. `ewc` at generation 6: `we_ewc` 1.80N (`wm_grow` 2.06N), `we_ewcfresh` 2.22N,
`we_l2fresh` 2.16N (`wo_fresh` 2.57N); the diagonal-Fisher anchor at the KL's lambda is far weaker (KL to the previous
model 0.33 after generation 1 against 0.08), so this does not yet test self-distillation. `constlam` (stopped after
lambda = 0, 1.03N at generation 6, and lambda = 0.5, 1.23, 1.34, 1.40N at generations 1-3): weaker anchors do worse.

## EWC at the KL's strength (`ewc_strong`, `level_ewc`)

`ewc_strong`: `we_ewcfresh` with `strength_factor` 4 and 16 (fresh stories only, 6 generations; target: per-batch
gains near the KL learner's first one, 0.4N, instead of falling to 0.2N). `level_ewc`: the level test from
`we_ewcfresh` at generation 6 (2.22N); near 0.9 means the KL distillation, not anchoring as such, degrades the model.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch level_ewc
bash language_model/tinystory_v2/engaging/from_mac.sh launch ewc_strong
```

## Every learner of Fig. 4 at 20 generations (`fig4`)

The matched-mask learner and the warm start without an anchor ran for 20 generations; the other curves of the
report's Fig. 4 stopped earlier. Three runs continue them to 20. Each one copies the generations an earlier run
finished (`engaging/reuse.py`) and trains only the missing ones, so the existing points do not change.

| Launch name | Learners | Continues | Trains |
|---|---|---|---|
| `evalmode20` | `wf_grow` (warm start, eval-mode teacher; seeds 3100, 3101) and its copy-only control `wcp` (3100) | `ts2-warm12-f50` | generations 13–20 |
| `growing20` | `klgrowctx2ep2` (growing anchor from scratch, both copying fixes; seeds 3100, 3101) | `growing` | generations 13–20 |
| `control20` | `distillctx2ep2` (from-scratch copy-only control, both fixes; seed 3100) | `scratch12` | generations 13–20 |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch fig4   # all three; or one launch name
bash language_model/tinystory_v2/engaging/from_mac.sh status fig4
bash language_model/tinystory_v2/engaging/from_mac.sh fetch fig4    # reports/tinystory_{evalmode20,growing20,control20}_*
```

`reuse.py` refuses unless the copied generations are what the new run would have trained: equal shared settings,
equal training keys of each variant, and the strength, epochs, initialization and optimizer recorded by every copied
generation. `ts2-warm12-f50` and `growing` were trained before the matched-mask option and the cleanup. Those changes
do not touch the code path of these learners, so the two runs are reused with `--allow-code-change`; the files that
differ are listed at launch and recorded in `OUT/reuse.json`. `launch NAME noreuse` trains every generation in the new
run instead. The three runs are separate because each learner must continue from the generation 0 it started from, and
the three earlier runs have different ones.

Results at 20 generations (m_eff/N; `reports/tinystory_{evalmode20,growing20,control20}_summary.json`, drawn by
`figures/final_lm_warm.py`): the eval-mode learner peaks at 2.06N at generation 13 and declines to 1.96N, below the
warm start with no anchor (2.20N); its control falls to 0.37N. The from-scratch growing anchor falls from 1.39N at
generation 12 to 1.06N. The from-scratch control is at 0.27N at generation 17 and below 0.25N (the smallest
learning-curve size, so not measurable) afterwards.

## Past generation 20 (`warm40`, `config_warm40.json`, `_s2`, `_s3`)

Does the matched-mask learner's gain per generation level off or keep shrinking? At generation 20 it gains about
0.08N per generation (3.44N, three seeds). These runs continue `wm_grow` from generation 20 to 40 with nothing else
changed: each one copies generations 0-20 of its seed's `warmmatch` run (`engaging/reuse.py`) and trains 21-40. The
copy-only control is not continued (it was flat through generation 20).

| Launch name | Seed | Continues | Output on Engaging |
|---|---|---|---|
| `warm40` | 3100 | `ts2-warmmatch-f50` | `ts2-warmmatch-g40-f50` |
| `warm40s2` | 3101 | `ts2-warmmatch2-f50` | `ts2-warmmatch2-g40-f50` |
| `warm40s3` | 3102 | `ts2-warmmatch3-f50` | `ts2-warmmatch3-g40-f50` |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch warm40      # seed 3100; `warm40all` for all three seeds
bash language_model/tinystory_v2/engaging/from_mac.sh status warm40      # finished generations so far
bash language_model/tinystory_v2/engaging/from_mac.sh fetch warm40       # reports/tinystory_warm40_*
```

Each seed is one chain of 20 fits on one GPU. `status` and `fetch` work while it runs, so the trend can be read
before generation 40.

Reading the result. The learning curve on Engaging stops at 4N, which the learner passes near generation 27, so the
m_eff column is blank from there on; test cross-entropy is reported for every generation. Convert it with the 8N curve
in `reports/tinystory_sweepx_curve.json` (1.661 at 6N, 1.610 at 8N). What to compare at generation 40:

| If the learner... | m_eff at generation 40 | Gain per generation, 30-40 |
|---|---|---|
| keeps gaining 0.085N per generation (efficiency stays positive) | about 5.1N | 0.085N |
| follows m_eff^2 = 1 + 0.54 n, as it has for 20 generations (efficiency falls slowly to zero) | about 4.8N | 0.06N |
| saturates | levels off below about 4N | falls toward 0 |

## Matched copy-only control (`copystep`)

The paper predicts the from-scratch growing anchor (`growing20`) from the copy loss of the copy-only control
(`control20`). After the first generation the two no longer copy the same model: the control copies its own lineage,
which gets no fresh data and degrades, and its copy loss doubles. These runs measure the copy loss of the learner's
own predecessors instead. Each one trains ONE copy-only generation (the control's variant `distillctx2ep2`: anchor
only, from scratch, 2x epochs, +2N contexts, seed 3100) whose teacher is generation KK of `growing20`, copied in as
generation 0 by `engaging/start_from.py`.

| Launch name | Teacher | Measures the copy loss of generation | Output on Engaging |
|---|---|---|---|
| `copystep00` | generation 0 | 1 | `ts2-copystep-g00` |
| `copystep01`, `03`, `05`, `08`, `11`, `15`, `19` | generation 1, 3, 5, 8, 11, 15, 19 of `klgrowctx2ep2_s3100` | 2, 4, 6, 9, 12, 16, 20 | `ts2-copystep-gKK` |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch copystep   # the eight runs, one fit each
bash language_model/tinystory_v2/engaging/from_mac.sh status copystep
bash language_model/tinystory_v2/engaging/from_mac.sh fetch copystep    # reports/tinystory_copystepKK_summary.json
```

In each summary, generation 0 is the teacher (the learner's model) and generation 1 the copy. The copy loss of the
learner's generation KK+1 is the rise of N/m_eff from generation 0 to 1, in units of the generation-0 risk. The
paper's recursion now uses the `copymix` step of the next section; this one is its "teacher's samples only" row.

**Result (seed 3100).** Copy loss of the learner's generation n, in units of the generation-0 risk:

| Generation n | 1 | 2 | 4 | 6 | 9 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| Model copied, m_eff/N | 1.00 | 1.29 | 1.47 | 1.52 | 1.47 | 1.39 | 1.26 | 1.09 |
| Its copy, m_eff/N | 1.06 | 1.20 | 1.26 | 1.24 | 1.14 | 1.04 | 0.91 | 0.78 |
| Copy loss, this step | -0.06 | 0.06 | 0.11 | 0.15 | 0.19 | 0.24 | 0.30 | 0.36 |
| Copy loss, `control20` lineage | -0.05 | 0.08 | 0.11 | 0.12 | 0.18 | 0.19 | 0.29 | n/a |
| Copy loss implied by the learner | -0.04 | 0.09 | 0.10 | 0.14 | 0.11 | 0.08 | 0.09 | 0.10 |

This copy loss is as large as the control lineage's and keeps growing, so the control's growth is not an
artifact of its lineage degrading. The recursion with it is within 0.07N of the learner through generation 6 and
falls to 0.44N at generation 20 (learner: 1.06N). In later generations this step loses two to four times what the
learner's own trajectory implies; the next section shows that part of that comes from its contexts.

## Copy step on the learner's contexts (`copymix`)

`copystep` matches the learner in its teacher, its training and the number of stories the anchor sees (3N), but not
in which stories those are. The copy step is anchored on samples of its teacher only (N in the batch + 2N extra). The
learner's anchor also covers the fN fresh real stories of its batch, and both are scored on real stories. This matters
because the samples of the from-scratch learner drift away from real stories from about generation 6 on
(`reports/tinystory_diversity.json`: the share of samples that look like real stories falls from 0.82 to 0.71 by
generation 12, and stories get 20% longer), which is where the prediction from `copystep` starts to fall below the
learner. A copy of generation 0 gains 0.02 nats; a copy of generation 19, a teacher of nearly the same test loss,
loses 0.15.

`copymixKK` is the learner's own fit of generation KK+1 with the cross-entropy switched off: the batch is that
generation's fN fresh stories (the same rows the learner received) plus (1-f)N synthetic ones, with +2N anchor
contexts, and the anchor is the only loss. It differs from the learner in one thing, the cross-entropy term, and
from `copystepKK` in one thing, the fN real stories in place of synthetic ones.

| Launch name | Teacher | Fresh stories in the batch (`fresh_start`) | Output on Engaging |
|---|---|---|---|
| `copymix00` | generation 0 | those of generation 1 (10,000) | `ts2-copymix-g00` |
| `copymix01`, `03`, `05`, `08`, `11`, `15`, `19` | generation KK of `klgrowctx2ep2_s3100` | those of generation KK+1 (10,000 + 5,000 KK) | `ts2-copymix-gKK` |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch copymix   # the eight runs, one fit each
bash language_model/tinystory_v2/engaging/from_mac.sh status copymix
bash language_model/tinystory_v2/engaging/from_mac.sh fetch copymix    # reports/tinystory_copymixKK_summary.json
```

Read each summary as for `copystep`: generation 0 is the teacher, generation 1 the copy, and the copy loss of the
learner's generation KK+1 is the rise of N/m_eff between them.

**Result (seed 3100).** This is the matched control of the paper (Section 8.1, Figure 2, Table 6):

| Generation n | 1 | 2 | 4 | 6 | 9 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|---|---|
| Model copied, m_eff/N | 1.00 | 1.29 | 1.47 | 1.52 | 1.47 | 1.39 | 1.26 | 1.09 |
| Its copy, m_eff/N | 1.08 | 1.23 | 1.31 | 1.30 | 1.21 | 1.14 | 1.00 | 0.88 |
| Copy loss, `copymix` (the learner's batch) | -0.08 | 0.04 | 0.09 | 0.11 | 0.14 | 0.16 | 0.21 | 0.22 |
| Copy loss, `copystep` (teacher's samples only) | -0.06 | 0.06 | 0.11 | 0.15 | 0.19 | 0.24 | 0.30 | 0.36 |
| Copy loss implied by the learner | -0.04 | 0.09 | 0.10 | 0.14 | 0.11 | 0.08 | 0.09 | 0.10 |
| Learner, measured m_eff/N | 1.29 | 1.40 | 1.52 | 1.46 | 1.43 | 1.39 | 1.24 | 1.06 |
| Recursion from generation 0, `copymix` | 1.33 | 1.52 | 1.68 | 1.62 | 1.38 | 1.14 | 0.84 | 0.64 |
| Recursion from generation 0, `copystep` | 1.31 | 1.46 | 1.55 | 1.43 | 1.14 | 0.88 | 0.61 | 0.44 |

With the learner's own contexts the copy loss is lower at every generation, by a quarter early and two fifths late,
so the contexts account for about half of the gap between `copystep` and what the learner's trajectory implies. The
rest is the cross-entropy term, the only thing in which `copymix` differs from the learner: the learner copies
slightly worse than this control while its anchor is weak (generations 2 to 6) and better once it is strong. The
recursion with the `copymix` loss has the learner's shape, with the peak at generation 4, but it is too high there
(1.68N against 1.52N) and too low later (0.64N against 1.06N at generation 20); the ceiling for its early level
(0.06) is 2.1N. `figures/final_lm_causes.py` draws these steps and this prediction.

`fresh_start` on a mixed variant (new with these runs) moves the batch's fN fresh stories to
`order[fresh_start + (n-1) fN : fresh_start + n fN]`, so a run started from generation K of a mixed learner
(`engaging/start_from.py`) gets the stories of that learner's generation K+1 with `fresh_start = N + K fN`.

## Other fresh fractions (`f20`, `f80`, `fractions`)

Every language-model run so far uses f = 0.5. These two runs repeat the matched-mask growing anchor (`wm_grow`, seed
3100, 6 generations) with f = 0.2 (80% synthetic) and f = 0.8 (20% synthetic). Nothing else changes: both start from
the generation 0 of `ts2-warmmatch-f50` (generation 0 is a fit on N real stories and does not depend on f, so
`engaging/reuse.py` copies it), and the anchor schedule lambda_n = (1 + n f^2)/f - 1 uses each run's own f.

| Launch name | f | Batch per generation | lambda at generations 1, 6 | Output on Engaging |
|---|---|---|---|---|
| `f20` | 0.2 | 2,000 real + 8,000 synthetic | 4.2, 5.2 | `ts2-warmmatch-f20` |
| `f80` | 0.8 | 8,000 real + 2,000 synthetic | 1.05, 5.05 | `ts2-warmmatch-f80` |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch fractions   # both runs, one GPU each; or: launch f80
bash language_model/tinystory_v2/engaging/from_mac.sh status fractions   # finished generations, m_eff against theory
bash language_model/tinystory_v2/engaging/from_mac.sh fetch fractions    # reports/tinystory_f20_*, tinystory_f80_*
```

What to compare (m_eff/N). "Square root" is the form sqrt(1 + 2 n f^2) that describes the f = 0.5 learner within 5%
for 40 generations; whether its dependence on f is right is what these runs test.

| Generation | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| f = 0.8, theory 1 + n f^2 | 1.64 | 2.28 | 2.92 | 3.56 | 4.20 | 4.84 |
| f = 0.8, square root | 1.51 | 1.89 | 2.20 | 2.47 | 2.72 | 2.95 |
| f = 0.2, theory 1 + n f^2 | 1.04 | 1.08 | 1.12 | 1.16 | 1.20 | 1.24 |
| f = 0.2, square root | 1.04 | 1.08 | 1.11 | 1.15 | 1.18 | 1.22 |
| f = 0.5, measured (`wm_grow`) | 1.27 | 1.47 | 1.64 | 1.79 | 1.92 | 2.06 |

`f80` separates the two within a few generations. `f20` cannot within 6 generations: the two predictions differ by
0.02N at generation 6, about the spread between seeds, so it only checks that the learner improves at roughly the
predicted small rate; telling them apart at f = 0.2 takes about 40 generations. The exact-copy theory passes 4N, the
end of the learning curve, at generation 5 for f = 0.8, so its predicted loss is blank from there.

## A count memory beside the learner (`memory`, `memory.py`)

Can evidence the model has not absorbed be kept beside it, without stories and without provenance? `memory` trains no
LM and changes no run. It scores the saved seed-3100 `wm_grow` lineage (generations 0-20 of `ts2-warmmatch-f50`) with
and without a small table of counts.

- **Fixed map.** Every context goes to one of G groups: the nearest of G centers in the final-layer features of the
  generation-0 model, fitted once on the generation-0 stories. The map never changes, so old counts stay valid.
- **Memory.** A G x V table: how often each next token followed each group in real stories. G = 1024 is 8.4M numbers
  (one model's worth; the LM has 8.55M parameters), G = 4096 is four models' worth.
- **No provenance.** counts(real) = counts(batch) - counts(synthetic); the second term is estimated from the run's
  independent sample of the previous model (its 2N extra KL contexts), scaled to (1-f)N stories. Unbiased, with
  about twice the variance of counting the real stories alone, sometimes negative; stored unclipped.
- **Predictor.** p(y | c) is proportional to p_LM(y | c) (O + k) / (E + k) for the context's group: O the memory's
  count, E the count the LM expects (the group's total times the LM's average prediction in that group, measured on
  the validation contexts). The strength k is chosen on validation by two-fold cross-fitting; a memory that does not
  beat the LM on validation is not used.

| Arm | What is carried forward |
|---|---|
| LM | the saved model |
| `reset` | LM + the corrected counts of the current batch only |
| `cumulative` | LM + the corrected counts of every batch so far |
| `oracle` | LM + the counts of every real story so far (true provenance; a ceiling, diagnostic only) |

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch memory   # one GPU job, about 1-2 hours
bash language_model/tinystory_v2/engaging/from_mac.sh status memory   # one line per finished generation
bash language_model/tinystory_v2/engaging/from_mac.sh fetch memory    # reports/tinystory_memory.json
```

Each status line gives the LM's test NLL and, per memory size and arm, the test gain over the LM in millinats
(0 = not used). For scale: near generation 20 one more N of real data is worth about 80 millinats, and the learner is
about 185 millinats above the 8N reference.

Reading the result:

| Outcome | Meaning |
|---|---|
| `cumulative` gain grows with the generation and pulls away from `reset` | retained evidence helps; worth feeding the combined predictor back into generation |
| `cumulative` close to `reset`, both small, `oracle` small too | group-by-token counts in this map hold little that the LM lacks: the missing structure is finer than the map |
| `oracle` clearly above `cumulative` | the provenance-free correction is the limit, not the map |
| G = 4096 clearly above G = 1024 | memory size is the limit |

Caveats. The LM's average prediction per group comes from 4,096 validation stories, so its noise does not shrink as
the memory grows; the JSON keeps the full grid over k on validation (cross-fitted, half the stories on the model
side) and on test (all of them) to see whether that binds. `cumulative` holds more data than `reset` by design, so
the comparison shows the value of keeping evidence, and `oracle` shows how much of it the correction loses. If the
run's `synthetic.npy` / `anchor.npy` files are gone, the job resamples them from the saved models with the run's
seeds (`samples` in the JSON says which; allow about an hour more). A rerun continues after the last finished
generation (`state.pt`).

## Precision and recall of the generated stories (`diversity.py`)

A read-only check of quality and diversity over generations; nothing is retrained. For every saved
generation of the fresh-only, unregularized, from-scratch growing-anchor and warm-start matched-mask
learners, 4,096 stories sampled from that generation's model are compared with 4,096 held-out real
stories in the embedding space of the seed-3100 generation-0 model (mean final hidden state per story):

- **precision**: share of generated stories that fall inside the real stories' neighbourhoods (quality);
- **recall**: share of real stories that fall inside the generated stories' neighbourhoods (diversity).

Both are the $k$-nearest-neighbour estimates of Kynkäänniemi et al. (2019) with $k=3$. The stories each
generation produced for its successor are reused; only models that were never sampled are sampled.
The dashed "real stories" line compares two disjoint sets of real stories and is the score of a
perfect model at this sample size.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch diversity   # one GPU job
bash language_model/tinystory_v2/engaging/from_mac.sh status diversity
bash language_model/tinystory_v2/engaging/from_mac.sh fetch diversity    # reports/tinystory_diversity.{json,png}
```

## Running on Engaging

From the repository root on your Mac (one password + Duo per 15 minutes):

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch RUN   # sync code, run tests, plan and submit
bash language_model/tinystory_v2/engaging/from_mac.sh status RUN   # progress, tables, figures redrawn on Engaging
bash language_model/tinystory_v2/engaging/from_mac.sh fetch RUN    # comparison.png, training_curves.png, summary.json -> reports/
```

RUN is one of `sweep`, `predict`, `long`, `growing`, `baselines`, `scratch12`, `warmmatch`, `warmmatch2`, `warmmatch3`,
`evalmode20`, `growing20`, `control20`, `fig4` for those three, `warmtune`, `kltemp`, `contexts`, `epochs`, `oracles`,
`smallsweep`, `small`, `batch0`, `batch6`, `batch` for those two, `level`, `fixes`, `levelmore`, `ewc`, `constlam`, `level_recipe`, `ewc_strong` or `level_ewc` (see
`engaging/remote.sh` for the configuration and output folder of each). Run `sweep` first: every recursion run reads its
learning curve. `python -m language_model.tinystory_v2.analysis --out OUT` redraws a run with the current code into
`OUT/current_report/`.

Data preparation (once, on Engaging): `python -m language_model.tinystory_v2.prepare --data "$HOME/orcd/pool/recursive-lm/tinystory-data-v1"`.

### Rules for valid runs

* Change only `stories` (it must be one of `sweep_sizes`) between the two stages. The recursion plan refuses a sweep with different model, optimizer or data settings.
* `epochs` stays `null`; the plan fills it in from the sweep.
* Each plan freezes the code and config in `OUT/code`. After changing code, use a new output directory.
* To resubmit after a failure: `cd "$OUT/code"` and run `submit` again.
