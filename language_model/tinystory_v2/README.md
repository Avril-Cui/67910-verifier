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

## Warm start (`config_warmstart.json`)

This is the language-model version of `gaussian/results_eta/gauss_eta.png`. The objective is the canonical one (CE on all N rows + λ KL to the previous model). The one change is the optional variant key `"init": "warm"`: from generation 1 on, the learner starts from the previous model's weights (fresh AdamW + warmup) instead of random parameters. Without the key, `init` defaults to `scratch`, which reproduces every earlier run. λ = 0 is also allowed now for variants that train on fresh data, which gives a warm no-anchor arm.

N = 10,000, f = 0.2, 6 generations, 2× E\* epochs, seeds 3100–3101:

| Arm | Setting | Exact-copy theory η₆ = m_eff/M₆ |
|---|---|---|
| `w_grow` | warm, λₙ = (1+nf²)/f − 1 | 0.56 |
| `w_const` | warm, λ = 10 | 0.54 |
| `w_none` | warm, λ = 0 | 0.17 |
| `fresh_reset` | N new real stories each generation, from scratch | 0.45 |

Locally, without Slurm: `bash language_model/tinystory_v2/local_warmstart.sh 3`. It reuses the finished sweep `ts2-sweep-f20`, runs the recursion with `experiment local --parallel 3`, and draws `eta_warm.png` with `python -m language_model.tinystory_v2.eta_plot`. Rerun it to resume.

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
