# TinyStories v2: learning-curve sweep + recursion check

This version tests KL anchoring in the setting our theory assumes:

* each fit **reaches its optimum**, not a fixed 3-pass budget;
* the model is **limited by data**, so averaging information across generations can help.

It reuses the prepared data from `language_model/tinystory` (same dataset, split, tokenizer and length). The old package and its runs are untouched.

## What changed from `tinystory`

| | `tinystory` (v1) | `tinystory_v2` |
|---|---|---|
| Training length | 3 passes over 100k stories (compute-limited: fresh-only reset stayed flat) | Fixed **E\*** epochs, the early-stopping optimum for N real stories in the sweep |
| N per generation | 100,000 | Chosen from the sweep (default 10,000) |
| Fresh fraction f | 0.4 | 0.5 |
| λ | 0.5 (theory: at most stays level with generation 0) | 5 (theory: 1.71N effective samples at n = 4) |
| Schedule | Warmup + cosine | Warmup + constant LR, so stopping at epoch E equals training exactly E epochs |
| Regularization | No dropout, weight decay 0.01 | Dropout 0.1, weight decay 0.1 (small-data regime) |
| Effective batch | 128 stories | 32 stories |
| References | Fresh reset, real continual (warm start), cumulative real | Fresh reset; cumulative real = the **sweep itself** (warm-start oracle dropped) |
| Analysis | Test NLL only | Test NLL, theory prediction, measured effective sample size |

Every learner except the frozen generation 0 starts from **random parameters** every generation (standard reset protocol). The trainer sees only tokens. Origin labels are used only for logged diagnostics.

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

## Reading the results

At generation 4:

* **Works and matches the theory:** KL is below generation 0 and falling, by more than the fresh-reset wobble. Unregularized is near CE(0.75N). KL is near CE(1.71N); the right panel shows measured m_eff near the dotted theory line.
* **Goes down, but less than predicted:** check `training_curves.png`. If validation NLL is still falling at the last epoch for KL fits, they are under-trained at E\*.
* **Flat or rising:** check the logged diagnostics before changing λ:
  * `train_nll_reference_rows` vs `train_nll_recursive_rows`;
  * synthetic story length and distinct-4-gram ratio vs reference stories;
  * whether generation 0 matches the sweep's CE(N).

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

The grid below tests why: 3 seeds, 6 generations, all reset each generation. Each KL variant is a dict in `config.json["variants"]`.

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

## Warm start (`config_warmstart.json`, `config_fig3_warm.json`)

This is the language-model version of `gaussian/results_eta/gauss_eta.png`. The objective is the canonical one (CE on all N rows + λ KL to the previous model). Generation n is a fine-tune of generation n−1 instead of a re-fit, set by these optional variant keys (all apply from generation 1 on, so generation 0 and the sweep keep the shared settings and the learning curve still converts CE to m_eff):

* `"init": "warm"`: start from the previous generation's final weights instead of random parameters. The default `scratch` reproduces every earlier run. λ = 0 is allowed for variants that train on fresh data, which gives a warm no-anchor arm.
* `learning_rate`, `weight_decay`, `warmup_steps`, `lr_decay` (`constant` | `cosine`): optimizer overrides.
* `"carry_optimizer": true` (warm only): start from the AdamW state the previous generation ended with. Generation 0 always saves `optimizer.pt`, so any run can carry it.

Each fit records the settings it used under `optimizer` in `metrics.json`.

**Fig. 3 settings with warm start (`config_fig3_warm.json`, ORCD run `ts2-fig3-warm-f50`).** Same as the two-pager Fig. 3 (N = 10,000, f = 0.5, 6 generations, 21 epochs = E\*). The anchored arms use +2N KL contexts and 2× E\*, and the unregularized arm 1× E\*, as in Fig. 3. Two things change: the warm start (each generation starts from the previous weights and carries the AdamW state) and the optimizer (lr 1e-4 with 50 warmup steps and cosine decay to 0, weight decay 0, instead of lr 3e-4 constant and weight decay 0.1). The table does not separate the two.

| Arm | Seeds | Warm m_eff/N at n = 6 | Fig. 3 scratch |
|---|---|---|---|
| `wf_grow` (λₙ = (1+nf²)/f − 1) | 3100–3101 | 1.88 | 1.46 |
| `wf_const5` (λ = 5) | 3100–3101 | 1.71 | 1.40 |
| `wf_unreg` (λ = 0) | 3100–3102 | 1.63 | 0.66 |
| `fresh_reset` | 3100–3102 | 1.01 | 1.01 |

Warm start lifts every arm and keeps the order growing > constant > unregularized, but stays below exact-copy theory. With no anchor, the warm start itself acts as an implicit anchor (fitted λ_eff ≈ 0.9), and the explicit constant anchor adds little on top (1.71N vs 1.63N, with twice the training). The growing arm's gain per generation shrinks (+0.30, 0.18, 0.14, 0.11, 0.08, 0.07 N) where exact-copy theory gives a constant +0.25N, so some loss is still added every generation; six generations cannot tell continued growth from a higher plateau. Paper figure: `python3 figures/warm_start.py` → `writeup/two_pager/fig_warm_eta.pdf`. Per-run η plot:

```bash
python -m language_model.tinystory_v2.eta_plot --out "$POOL/ts2-fig3-warm-f50" --sweep "$POOL/ts2-sweep" \
  --arms wf_grow wf_const5 wf_unreg
```

`config_fig3_warm.json` matches the original sweep `ts2-sweep` exactly (3 seeds, sizes up to 40k), which converted the
two-pager numbers. `ts2-sweep-f20` (2 seeds, sizes up to 30k; used by `figures/warm_start.py`) gives the same m_eff/N to
within 0.01 for every arm here, so either works; use one curve for all arms in a figure. Values outside the sweep's range are
reported as undefined, not clamped.
On Engaging: `from_mac.sh launch|status|fetch fig3warm` (status also redraws `eta_warm.png`).

**Interpretation.** Compared with Fig. 3, these arms change more than the initialization: lr 1e-4 (vs 3e-4), weight decay 0
(vs 0.1), cosine decay and carried AdamW state, and the no-anchor arm trains 1× E\* while the anchored arms train 2× E\* with
+2N KL contexts. The dotted lines assume each fit reaches the penalized optimum from scratch; a finite warm fine-tune stops
short of it, which acts as an extra anchor, so they are a reference, not a prediction.

**`config_warmstart.json`** is the original f = 0.2 design (6 generations, 2× E\*, seeds 3100–3101, shared optimizer). Locally, without Slurm: `bash language_model/tinystory_v2/local_warmstart.sh 3`. It reuses the finished sweep `ts2-sweep-f20`, runs the recursion with `experiment local --parallel 3`, and draws `eta_warm.png` with `eta_plot`. Rerun it to resume.

## Warm-start follow-ups (`config_warm12.json`, `config_warm_factor.json`)

Three questions the 6-generation warm run leaves open. Both runs use the Fig. 3 settings (N = 10,000, f = 0.5, E\* = 21,
seeds 3100–3101) and reuse finished generations of `ts2-fig3-warm-f50` through `engaging/reuse_warm.py`, which refuses
unless settings, training code and each copied generation's recorded strength, epochs, initialization and optimizer
match what the new run would train.

| Run (`remote.sh` name) | Variant | Question |
|---|---|---|
| `warm12` (12 gens, 3 GPUs) | `wf_grow`, `wf_const5`, `wf_unreg` | 1. Does η keep falling toward 0 for the growing anchor, or level off? Generations 0–6 are reused, 7–12 trained. |
| | `wcp` (seed 3100) | 2. Warm copy-only control: no fresh data, KL only, warm start, same optimizer as the warm arms. Its per-generation rise of N/m_eff is the copy loss τ²ₙ left under warm start. Shrinking (Prop. 3: O(n⁻²) suffices) → no scaling collapse predicted; levelling off → a higher plateau. It is the `control` of `wf_grow` and `wf_const5`, so `comparison.png` adds the Eq. (3) prediction from it. |
| `warmfactor` (6 gens, 2 GPUs) | `wo_unreg`, `wo_grow` | 3. Warm start with the **original** optimizer (lr 3e-4 constant, weight decay 0.1, fresh AdamW). |
| | `so_unreg`, `so_grow` | 3. From scratch with the **warm-run** optimizer (lr 1e-4, 50 warmup steps, cosine, weight decay 0). |

With the existing runs this makes a 2×2 for each arm (initialization × optimizer): scratch + original optimizer is
two-pager Fig. 3, warm + new optimizer is `ts2-fig3-warm-f50`. Growing cells use seed 3100 only (seed spread there is
0.01–0.02N); no-anchor cells use both seeds.

Launch from the Mac (`noreuse` as a third argument trains every generation instead of reusing):

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch warm12
bash language_model/tinystory_v2/engaging/from_mac.sh launch warmfactor
bash language_model/tinystory_v2/engaging/from_mac.sh status warm12     # also redraws eta_warm.png
bash language_model/tinystory_v2/engaging/from_mac.sh fetch warm12      # comparison, training curves, summary, eta plot
```

### Per-generation learning-rate decay (`config_warm_lrdecay.json`, `remote.sh` name `warmlr`)

The 12-generation warm runs level off near 2N, and the warm copy-only control `wcp` shows a copy loss that grows
(0.02 → 0.10 per generation) instead of shrinking. With warm start, how far a generation moves from its predecessor is
set by the learning rate × steps, and every generation used the same peak rate, so each added about the same error.
The variant key `lr_generation_decay` c lowers the peak rate across generations, lr_n = lr / (1 + c (n−1)), the
optimizer analogue of the anchor weight a_n ∝ 1/n (Robbins–Monro). c = 0.2 = f²/(1+f²) makes lr_n / lr_1 equal
a_n / a_1 of Prop. 2 at f = 0.5. Variants (seed 3100, 12 generations, otherwise the `warm12` settings):
`wd_grow` (growing anchor) and its copy-only control `wdcp`. Prop. 3 predicts no saturation if wdcp's τ²ₙ now
shrinks (O(n⁻²) suffices); `wd_grow` should then keep gaining instead of levelling off at ≈2N.

### Student dropout off (`config_warm_nodrop.json`, `remote.sh` name `warmnodrop`)

Why a warm copy is not a copy. The student trains with dropout 0.1 while the teacher (its own starting point) runs in
eval mode, so at the start of a warm generation the copy objective KL(teacher ‖ student) is not at its minimum: the
dropout-noised network is pulled away from its eval-mode self every generation, and `wcp`'s copy loss accumulates.
The variant key `dropout` sets the student's dropout from generation 1 on. With dropout 0 the warm start is exactly the
minimizer of the copy objective, but some motion remains: the KL gradient there is float rounding (~1e-7), which AdamW
rescales to lr-sized steps, and the minibatch noise around the optimum keeps the weights moving at a rate set by the
lr. So dropout 0 removes the systematic drift; the per-generation lr decay targets the noise. Variants (seed 3100,
12 generations, otherwise the `warm12` settings, all with dropout 0): `wndcp`/`wnd_grow` (constant peak lr) and
`wnlcp`/`wnl_grow` (lr_generation_decay 0.2). With `warm12` (dropout 0.1, constant) and `warmlr` (dropout 0.1, decay)
this gives a 2×2 of dropout × lr schedule, each cell with its copy-only control.

### Dropout on the data term only (`config_warm_kldrop.json`, `remote.sh` name `warmkl`)

`warmnodrop` settled the cause and showed the cost. With dropout 0 the warm copy-only control `wndcp` is flat (test NLL
2.2116 → 2.2102 over 8 generations, KL to previous 0.0002, copy loss ≈ 0), so the drift of `wcp` was the dropout
mismatch. But `wnd_grow` overfits without dropout (train NLL on reference rows 1.33 vs test 2.23 at generation 1;
m_eff/N falls to 0.74): dropout was regularizing the data fit. The variant key `kl_without_dropout` keeps the student's
dropout for the CE term and turns it off only for the KL term, so the anchor is an exact-copy objective (zero gradient at
the copy) while the data fit stays regularized. Variants (seed 3100, 12 generations, otherwise the `warm12` settings):
`wk_grow` (growing anchor) and its copy-only control `wkcp`. Extra cost: one more student pass on the train rows.

### Weight-space anchor (`config_warm_avg.json`, `remote.sh` name `warmavg`)

`warmkl` made the copy exact (`wkcp` flat for 12 generations) but `wk_grow` peaked at 1.49N and declined, so every
route that passes the previous model through an optimizer stayed lossy. The variant key `anchor: "weights"` applies
the anchor without one: the generation fine-tunes from the previous weights on its batch with no KL term (the `wf_unreg`
recipe), and the new model is θₙ = θₙ₋₁ + aₙ(θ̃ₙ − θₙ₋₁) with aₙ = 1/(1+λₙ) (= f/(1+nf²) for the growing schedule).
This is the closed-form minimizer of the anchored objective when both terms are quadratic, exact in the Gaussian
model; for the language model it is a first-order equivalent (distance in weights, not in predictions). Variants
(seed 3100, 12 generations, 1× epochs, no KL contexts): `wa_grow` (lr 1e-4, so it differs from `wf_unreg` only by the
averaging) and `wa_grow_lr3` (lr 3e-4: the fine-tune moves closer to the batch optimum the formula assumes).
Pilot without training: `from_mac.sh pilot warm12` averages the saved `wf_unreg_s3100` checkpoints and prints test NLL.

### Generations 13–24 of the warm runs (`config_warm24.json`, `remote.sh` name `warm24`)

At generation 12 of `warm12` (seed 3100) the growing anchor has stopped improving (test NLL 1.952, 1.951, 1.951 over
generations 10–12), while the constant anchor λ = 5 (1.961, 1.953, 1.946) and the no-anchor warm run (1.986, 1.978,
1.971) still gain about 0.008 per generation. `warm24` continues `wf_const5` and `wf_unreg` to generation 24 from
`ts2-warm12-f50`'s checkpoints (`reuse_warm.py --allow-code-change`: the training code gained options since then that
these variants do not set; the differing files are recorded in `reuse.json`). Question: does a levelled-off anchor
keep improving where the growing one saturates, or do all schedules flatten near 2N?

### Matched dropout masks and a grow-then-cap schedule (`config_warm_matched.json`, `remote.sh` name `warmmatch`)

Prop. 4.2's linear growth needs an idempotent copy step: training from θₙ₋₁ on a loss with no new information must
return θₙ₋₁. With the teacher in eval mode and the student under dropout it does not (the student is pulled towards a
network it is not), which is the copy loss of `wcp` (0.02 → 0.11); through generation 7 the "+copy" prediction tracks
`wf_grow` within 0.07N. Turning dropout off fixed the copy but overfit (`wnd_grow`); turning it off only in the KL term
fixed the copy but set the two terms against each other (`wk_grow`). The variant key `matched_masks` runs the teacher in
training mode on a forked random stream, so it draws the student's dropout masks: at θ = θₙ₋₁ the KL and its gradient are
zero under every mask, and both terms keep dropout. The first step of each warm fit checks this (KL per token ~0) and
stops the run if the masks are not shared.

`lambda_max` caps the growing schedule: λₙ = min((1+nf²)/f − 1, λ_max). Warm fine-tuning adds an implicit anchor (a short,
low-lr run from θₙ₋₁), so the explicit growing schedule over-anchors late; the growing run stalled once λₙ ≥ 6 while
λ = 5 kept improving to generation 24. Variants (seed 3100, 20 generations, otherwise `wf_grow`'s settings, all with
matched masks): `wmcp` (copy-only control), `wm_grow` (growing), `wm_cap` (growing, capped at λ = 4 from generation 6).
The theory line for `wm_cap` is the exact-copy recursion with that schedule. m_eff can be measured up to 4N (the sweep's
largest size).

Result (seed 3100): `wmcp` stays at 2.211 for 20 generations (copy loss 0.000), and `wm_grow` reaches m_eff = 3.45N
at generation 20, still rising (2.77N at generation 12, against 2.01N for `wf_grow`); `wm_cap` is identical to
`wm_grow` within 0.001 in test NLL. Follow-ups: `warmmatch2` (second seed of `wm_grow`; generation 0 of seed 3101 reused
from `ts2-warm12-f50`) and `scratchmatch` (from-scratch copy-only controls with and without matched masks, K = 3, E = 2,
6 generations: how much of the from-scratch copy loss τ² = 0.083 is the dropout mismatch), and `warmmatch3` (third
seed, 3102).

Follow-up results: from scratch the two copy-only controls are within 0.03N for 6 generations (`smcp` 0.75N, `sdcp`
0.72N at generation 6), so the from-scratch copy loss is not the dropout mismatch; it is the cost of relearning from
random weights. Seed 3101 of `wm_grow` matches seed 3100 within 0.003 in test NLL over generations 1-3.

## τ² scaling pilot (`config_pilot_tau.json`, `config_gate_tau.json`, `config_pilot_30m.json`)

Question: does copy loss follow a power law in KL contexts K, epochs E and model size P? And does the measured τ² predict anchored plateaus with no fitting? K counts *total* KL contexts in units of N: the N training rows plus `anchor_factor`·N extra, so K = 1 + `anchor_factor`. E is `epoch_factor` (× E\*). All cells are copy-only controls (`fresh: false, ce: false, lambda: 1`).

**Already measured** (8M, seed 3100, overnight + predict runs): steady τ² (slope of N/m_eff over n ≥ 1) is 0.203 (K=1, E=1), 0.152 (K=3, E=1), 0.121 (K=1, E=2) and 0.083 (K=3, E=2). The fit is τ² ∝ K^−0.30·E^−0.81 with R² 0.995, against 0.79 for a compute-only fit (K·E). That is 3 parameters on 4 cells, so it is a hint only.

| Run (`remote.sh` name) | Config | What it adds |
|---|---|---|
| `taupilot` | `config_pilot_tau.json` | 8M, 5 generations: `cpK2E2`, `cpK4E2`, `cpK8E2`, `cpK1E4`, `cpK4E1`, and `cpK2E4` (**held out** of the fit) |
| `taugate` | `config_gate_tau.json` | 8M: `cpK3E2` to 12 generations, plus teacher-state probes `probeL6`, `probeL12`, `probeG12` |
| `tau30msweep`, then `tau30m` | `config_pilot_30m.json` | 30M (8 layers × 512): its own learning curve, then `cpK1E1`, `cpK1E2`, `cpK4E2`. Run only if the 8M law holds |

**Teacher-state probe.** A variant with `"teacher": "/abs/path/model.pt"` copies that checkpoint once (generation 1 only). It records `teacher_test_nll`, so τ² = V(student) − V(teacher). The probes copy the 12-generation λ=5 and growing chains' own checkpoints. Their teachers improve over generations, while a control's teacher degrades. If probe τ² differs from control τ², the copy-only control is the wrong instrument for long chains.

**Why the gate.** With the 4-generation τ² held constant, the plateau over generations 8–12 is over-predicted by +0.16N (λ=5) and +0.20N (growing). The error grows steadily from generation 5 onward.

**Compute accounting.** Every metrics.json now records `parameters`, `student_tokens` (= epochs × (train + anchor) tokens), `teacher_tokens`, `sampled_stories`/`sampled_tokens`, `sample_seconds` and `train_seconds`. Check the rate after the first generation before launching more.

**Analysis**, after `fetch` (or directly on Engaging with the run directories):

```bash
python -m language_model.tinystory_v2.scaling \
  --runs "$POOL/ts2-taupilot-g5" "$POOL/ts2-taugate-g12" \
  --summaries reports/tinystory_overnight_summary.json reports/tinystory_predict_summary.json \
  --chains reports/tinystory_long_summary.json reports/tinystory_growing_summary.json \
  --holdout cpK2E4 --out "$POOL/ts2-tau-scaling"
```

It prints the per-cell τ² table, the log-linear law, residuals against per-cell noise, the held-out prediction, a floor check along K, and the gate predictions. It writes `scaling.json`, `scaling.png` and `gate.png`.

**Success criteria** (fixed before running):
* **Monotone:** τ² falls with K at each E, and with E at each K.
* **Law:** R² ≥ 0.9 on the fitted cells, with residuals within about 2× per-cell noise. The held-out `cpK2E4` is predicted within 25%. If τ² flattens from K=4 to K=8, report "power law with floor".
* **Gate:** with the 12-generation control's τ²ₙ, or the probe τ², the λ=5 chain's mean m_eff/N over generations 8–12 is predicted within 0.08N.
* **Outcomes:** all pass → gated grid (30M + 100M, anchored chains on a subset of cells, fit on 8M+30M and predict 100M). Law passes but gate fails → τ² depends on teacher state; redesign before scaling. Law fails → stop.

## Running on Engaging

See the commands in the chat reply, or the summary below.

```bash
# Mac: upload
rsync -av --exclude='__pycache__/' --exclude='data/' --exclude='results/' \
  language_model/ avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/

# Engaging
cd ~/67910-verifier && module load miniforge && source activate recursive-lm
export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
export SWEEP_OUT="$HOME/orcd/pool/recursive-lm/ts2-sweep"
export CHECK_OUT="$HOME/orcd/pool/recursive-lm/ts2-check-N10000-f50-l5"
export TOKENIZERS_PARALLELISM=false
python -m unittest language_model.tinystory_v2.tests -v

python -m language_model.tinystory_v2.experiment plan --stage sweep \
  --config language_model/tinystory_v2/config.json --data "$TS_DATA" --out "$SWEEP_OUT"
python -m language_model.tinystory_v2.experiment submit --out "$SWEEP_OUT" --parallel 3
python -m language_model.tinystory_v2.experiment status --out "$SWEEP_OUT"
python -m language_model.tinystory_v2.experiment plot --out "$SWEEP_OUT"   # table + suggested N

# set "stories" in config.json to the chosen sweep size, then:
python -m language_model.tinystory_v2.experiment plan --stage recursion \
  --config language_model/tinystory_v2/config.json --data "$TS_DATA" --sweep "$SWEEP_OUT" --out "$CHECK_OUT"
python -m language_model.tinystory_v2.experiment submit --out "$CHECK_OUT" --parallel 3
python -m language_model.tinystory_v2.experiment plot --out "$CHECK_OUT"   # works on partial results too
```

### Rules for valid runs

* Change only `stories` (it must be one of `sweep_sizes`) between the two stages. The recursion plan refuses a sweep with different model, optimizer or data settings.
* `epochs` stays `null`; the plan fills it in from the sweep.
* Each plan freezes the code and config in `OUT/code`. After changing code, use a new output directory.
* To resubmit after a failure: `cd "$OUT/code"` and run `submit` again.
