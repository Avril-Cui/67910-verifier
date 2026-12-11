#!/bin/bash
# Runs on Engaging (called by from_mac.sh through ssh; also usable directly after logging in):
#   bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch|status|cancel|resume [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc|diversity|diagnose|ensemble|memory] [noreuse]
#   cancel RUN: cancel that run's queued and running jobs (finished generations and checkpoints are kept).
#   resume RUN [after OTHER]: continue RUN from what it has saved, now or once OTHER's jobs have ended.
#   launch RUN after OTHER: plan and submit RUN once OTHER's jobs have ended (a recursion run after its sweep).
set -eo pipefail
cd ~/67910-verifier
GROUP=""
case "${2:-}" in
  fig4)  GROUP="evalmode20 growing20 control20" ;;  # every learner of the report's Fig. 4 at 20 generations
  batch) GROUP="batch0 batch6" ;;                   # the batch-size test from both starting models
  level) GROUP="level_ref2 level_ref3 level_arch level_six" ;;   # the same update from models trained on real data only
  levelmore) GROUP="level2_ref2 level2_six level_fresh" ;;          # second seed of the level test, and wo_fresh
  warm40all) GROUP="warm40 warm40s2 warm40s3" ;;                    # the matched-mask learner to 40 generations, three seeds
  fractions) GROUP="f20 f80" ;;                                    # the matched-mask learner at fresh fractions 0.2 and 0.8
  copystep) GROUP="copystep00 copystep01 copystep03 copystep05 copystep08 copystep11 copystep15 copystep19" ;;   # matched copy-only control
  copymix) GROUP="copymix00 copymix01 copymix03 copymix05 copymix08 copymix11 copymix15 copymix19" ;;   # the same, on the learner's own contexts
  sizesweeps) GROUP="size2msweep size4msweep" ;;                   # learning curves of the two intermediate model sizes
  sizes) GROUP="small15 size2m1 size4m1" ;;                        # the matched-mask lineage at three smaller model sizes, 15 generations
esac
if [ -n "$GROUP" ]; then
  failed=""
  for run in $GROUP; do
    echo
    echo "================ $run ================"
    bash -l "$0" "${1:-}" "$run" "${3:-}" || failed="$failed $run"
    export TS_TESTS_DONE=1   # the unit tests ran with the first run; the code is the same for the next ones
  done
  if [ -n "$failed" ]; then
    echo
    echo "FAILED:$failed (see the messages above); the other runs were handled." >&2
    exit 1
  fi
  exit 0
fi
module load miniforge
source activate recursive-lm
if [ "${2:-}" = adaptive_probe ] || [ "${2:-}" = adaptive_replicates ] || [ "${2:-}" = adaptive_v2 ] || [ "${2:-}" = strong_anchor ] || [ "${2:-}" = adaptive_threeway ]; then
  if [ -n "${3:-}" ]; then echo "Adaptive runs do not use noreuse/after; resume their frozen plan instead." >&2; exit 2; fi
  bash language_model/tinystory_v2/engaging/adaptive_remote.sh "${1:-}" "$2"
  exit 0
fi
if [ "${2:-}" = ensemble ]; then
  # Does averaging predictions pool data (ensemble.py)? One short GPU job that scores saved models, no training.
  export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
  export TS_OUT="$HOME/orcd/pool/recursive-lm/ts2-ensemble"
  mkdir -p logs "$TS_OUT"
  case "${1:-}" in
    launch)
      if squeue -h -u "$USER" -n story2-ensemble | grep -q .; then
        echo "An ensemble job is already queued or running:"
      else
        sbatch --export=ALL language_model/tinystory_v2/engaging/ensemble.sbatch
      fi
      squeue -u "$USER"
      ;;
    status)
      squeue -u "$USER"
      LOG="$(ls -t logs/ensemble-*.out 2>/dev/null | head -1 || true)"
      if [ -n "$LOG" ]; then echo ">>> $LOG"; tail -n 40 "$LOG"; else echo "(no ensemble log yet)"; fi
      ;;
    *) echo "usage: remote.sh launch|status ensemble" >&2; exit 2 ;;
  esac
  exit 0
fi
if [ "${2:-}" = memory ]; then
  # Does remembering counts help (memory.py)? One GPU job beside the saved seed-3100 lineage, no LM training.
  export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
  export TS_OUT="$HOME/orcd/pool/recursive-lm/ts2-memory"
  mkdir -p logs "$TS_OUT"
  case "${1:-}" in
    launch)
      if squeue -h -u "$USER" -n story2-memory | grep -q .; then
        echo "A memory job is already queued or running:"
      else
        sbatch --export=ALL language_model/tinystory_v2/engaging/memory.sbatch
      fi
      squeue -u "$USER"
      ;;
    status)
      squeue -u "$USER"
      LOG="$(ls -t logs/memory-*.out 2>/dev/null | head -1 || true)"
      if [ -n "$LOG" ]; then echo ">>> $LOG"; grep -v 'sampled' "$LOG" | tail -n 40; else echo "(no memory log yet)"; fi
      ;;
    cancel) scancel -u "$USER" -n story2-memory; squeue -u "$USER" ;;
    *) echo "usage: remote.sh launch|status|cancel memory" >&2; exit 2 ;;
  esac
  exit 0
fi
if [ "${2:-}" = diagnose ]; then
  # Where the learners fall short of the reference models (diagnose.py); GPU jobs that score saved models, no training.
  export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
  export TS_OUT="$HOME/orcd/pool/recursive-lm/ts2-diagnose"
  mkdir -p logs "$TS_OUT"
  case "${1:-}" in
    launch)
      if squeue -h -u "$USER" -n story2-diagnose | grep -q .; then
        echo "A diagnose job is already queued or running:"
      else
        sbatch --export=ALL language_model/tinystory_v2/engaging/diagnose.sbatch
        # A second pass once the training runs that are still going have ended; it scores only their new models.
        LIVE="$(squeue -h -u "$USER" -o '%F' | sort -u)"
        WAIT=""
        for run in oracles epochs; do
          for id in $(bash -l "$0" jobs "$run" | sed -n 's/^JOBS://p' | tr ':' ' '); do
            if echo "$LIVE" | grep -qx "$id"; then WAIT="${WAIT:+$WAIT:}$id"; fi
          done
        done
        if [ -n "$WAIT" ]; then
          echo ">>> Second pass after the training jobs $WAIT have ended"
          sbatch --export=ALL --dependency="afterany:$WAIT" language_model/tinystory_v2/engaging/diagnose.sbatch
        fi
      fi
      squeue -u "$USER"
      ;;
    status)
      squeue -u "$USER"
      LOG="$(ls -t logs/diagnose-*.out 2>/dev/null | head -1 || true)"
      if [ -n "$LOG" ]; then
        echo ">>> $LOG ($(grep -c ': test NLL ' "$LOG" || true) models scored in this job)"
        grep -v ': test NLL \|^forgetting g' "$LOG" | tail -n 150
      else
        echo "(no diagnose log yet)"
      fi
      ls -la "$TS_OUT" | grep -E 'diagnose\.(json|npz)' || echo "(no results yet)"
      ;;
    *) echo "usage: remote.sh launch|status diagnose" >&2; exit 2 ;;
  esac
  exit 0
fi
if [ "${2:-}" = diversity ]; then
  # Precision/recall of the saved generations of finished runs (diversity.py); one GPU job, no training.
  export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
  export TS_OUT="$HOME/orcd/pool/recursive-lm/ts2-diversity"
  mkdir -p logs "$TS_OUT"
  case "${1:-}" in
    launch)
      if squeue -h -u "$USER" -n story2-diversity | grep -q .; then
        echo "A diversity job is already queued or running:"
      else
        sbatch --export=ALL language_model/tinystory_v2/engaging/diversity.sbatch
      fi
      squeue -u "$USER"
      ;;
    status)
      squeue -u "$USER"
      LOG="$(ls -t logs/diversity-*.out 2>/dev/null | head -1 || true)"
      if [ -n "$LOG" ]; then
        echo ">>> $LOG ($(grep -c ': precision ' "$LOG" || true) models scored in this job)"
        grep -v 'sampled .* stories' "$LOG" | tail -n 25
      else
        echo "(no diversity log yet)"
      fi
      ls -la "$TS_OUT" | grep -E 'diversity\.(json|png)' || echo "(no results yet)"
      ;;
    *) echo "usage: remote.sh launch|status diversity" >&2; exit 2 ;;
  esac
  exit 0
fi
case "${2:-predict}" in
  # Learning-curve sweep (converts test NLL to m_eff for every recursion run); run it first.
  sweep)   CONFIG=language_model/tinystory_v2/config.json; RUN=ts2-sweep; STAGE=sweep ;;
  predict) CONFIG=language_model/tinystory_v2/config.json; RUN=ts2-predict-N10000-f50 ;;
  long)    CONFIG=language_model/tinystory_v2/config_long.json; RUN=ts2-long-kl5ctx2ep2-g12 ;;
  growing) CONFIG=language_model/tinystory_v2/config_growing.json; RUN=ts2-growing-ctx2ep2-g12 ;;
  baselines) CONFIG=language_model/tinystory_v2/config_baselines.json; RUN=ts2-baselines-g12 ;;
  # Every from-scratch learner of the report's Fig. 3 for 12 generations in one run: baselines, the four copy-only
  # controls, and the anchored learners in all four training forms (the lambda = 5 both-fixes learner is `long`).
  scratch12) CONFIG=language_model/tinystory_v2/config_scratch12.json; RUN=ts2-scratch12-f50 ;;
  # Warm start with matched dropout masks (README: warm start with matched masks): seeds 3100, 3101, 3102.
  warmmatch)  CONFIG=language_model/tinystory_v2/config_warm_matched.json; RUN=ts2-warmmatch-f50 ;;
  temperature) CONFIG=language_model/tinystory_v2/config_temperature.json; RUN=ts2-temperature-f50 ;;
  warmmatch2) CONFIG=language_model/tinystory_v2/config_warm_matched_s2.json; RUN=ts2-warmmatch2-f50 ;;
  warmmatch3) CONFIG=language_model/tinystory_v2/config_warm_matched_s3.json; RUN=ts2-warmmatch3-f50 ;;
  # The matched-mask growing anchor continued from generation 20 to 40 (README: past generation 20). Each run copies
  # generations 0-20 of its seed's warmmatch run and trains 21-40. The learning curve on Engaging stops at 4N, so
  # m_eff is blank once the learner passes it; test cross-entropy is reported for every generation.
  warm40)   CONFIG=language_model/tinystory_v2/config_warm40.json; RUN=ts2-warmmatch-g40-f50; PARALLEL=1
            REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS='wm_grow'; REUSE_FLAGS='--allow-code-change' ;;
  warm40s2) CONFIG=language_model/tinystory_v2/config_warm40_s2.json; RUN=ts2-warmmatch2-g40-f50; PARALLEL=1
            REUSE_FROM=ts2-warmmatch2-f50; REUSE_VARIANTS='wm_grow'; REUSE_FLAGS='--allow-code-change' ;;
  warm40s3) CONFIG=language_model/tinystory_v2/config_warm40_s3.json; RUN=ts2-warmmatch3-g40-f50; PARALLEL=1
            REUSE_FROM=ts2-warmmatch3-f50; REUSE_VARIANTS='wm_grow'; REUSE_FLAGS='--allow-code-change' ;;
  # Fig. 4 of the report with every learner at 20 generations (`fig4` handles all three). Each run continues an
  # earlier run from its saved generations (engaging/reuse.py) and trains only the missing ones:
  #   evalmode20  warm start with an eval-mode teacher (wf_grow, seeds 3100 and 3101) and its copy-only control (wcp)
  #   growing20   growing anchor from scratch with both copying fixes (klgrowctx2ep2, seeds 3100 and 3101)
  #   control20   the from-scratch copy-only control with both copying fixes (distillctx2ep2, seed 3100)
  # --allow-code-change: those two earlier runs predate the matched-mask option and the cleanup, which do not change
  # the code path of these learners; reuse.py lists the files that differ and records them in OUT/reuse.json.
  evalmode20) CONFIG=language_model/tinystory_v2/config_warm_eval20.json; RUN=ts2-warmeval-g20-f50; PARALLEL=3
              REUSE_FROM=ts2-warm12-f50; REUSE_VARIANTS='wcp wf_grow'; REUSE_FLAGS='--allow-code-change' ;;
  growing20)  CONFIG=language_model/tinystory_v2/config_growing20.json; RUN=ts2-growing-ctx2ep2-g20
              REUSE_FROM=ts2-growing-ctx2ep2-g12; REUSE_VARIANTS='klgrowctx2ep2'; REUSE_FLAGS='--allow-code-change' ;;
  control20)  CONFIG=language_model/tinystory_v2/config_scratch_control20.json; RUN=ts2-scratchcontrol-g20
              REUSE_FROM=ts2-scratch12-f50; REUSE_VARIANTS='distillctx2ep2' ;;
  # The from-scratch learner with no anchor at 20 generations (the red line of the report's Fig. 3b). It continues the
  # unregularized baseline of scratch12 (seeds 3100 and 3101) from its generation 12 and trains 13-20.
  # --allow-code-change: run.py and model.py have gained options since scratch12 that this learner does not set.
  # If reuse.py refuses, `launch noanchor20 noreuse` trains all 20 generations here.
  noanchor20) CONFIG=language_model/tinystory_v2/config_noanchor20.json; RUN=ts2-noanchor-g20; PARALLEL=2
              REUSE_FROM=ts2-scratch12-f50; REUSE_VARIANTS=''; REUSE_BASELINES='unregularized'
              REUSE_FLAGS='--allow-code-change' ;;
  # The learning curve below 2,500 stories: 1,250 and 1,875, and 2,500 again as a check against the main sweep, with
  # the main sweep's settings and three seeds. The from-scratch copy-only control of Fig. 3a falls below 0.25 N after
  # generation 17, where the main curve ends. Launch, then `status sweeplow` (writes curve.json), then fetch.
  sweeplow)   CONFIG=language_model/tinystory_v2/config_sweep_low.json; RUN=ts2-sweep-low; STAGE=sweep ;;
  # Matched copy-only control (README: matched copy-only control). control20 copies its own lineage, which gets no
  # fresh data and degrades, so after the first generations its copy loss is not that of the anchored learner.
  # copystepKK runs ONE copy-only generation (the same variant, from scratch) whose teacher is generation KK of
  # the from-scratch growing anchor (growing20, seed 3100), copied in as generation 0 by engaging/start_from.py:
  # the rise of N/m_eff from generation 0 to 1 is the copy loss of the learner's own generation KK+1.
  # `copystep` handles the eight runs (KK = 00 01 03 05 08 11 15 19).
  copystep[0-9][0-9]) K="${2#copystep}"; CONFIG=language_model/tinystory_v2/config_copystep.json
              RUN="ts2-copystep-g$K"; PARALLEL=1
              if [ "$K" = 00 ]; then START_FROM='ts2-growing-ctx2ep2-g20 initial_s{seed}/g00'
              else START_FROM="ts2-growing-ctx2ep2-g20 klgrowctx2ep2_s{seed}/g$K"; fi ;;
  # The copy step on the learner's own contexts (README: copy step on the learner's contexts). copystepKK is anchored on
  # samples of its teacher only; the learner's anchor also covers the fN fresh real stories of its batch. copymixKK
  # is the learner's fit of generation KK+1 with the cross-entropy switched off: the batch is that generation's own
  # fN fresh stories (fresh_start = N + KK fN in config_copymix_gKK.json) plus (1-f)N synthetic ones, with +2N anchor
  # contexts; the anchor is the only loss. `copymix` handles the eight runs (KK = 00 01 03 05 08 11 15 19).
  copymix[0-9][0-9]) K="${2#copymix}"; CONFIG="language_model/tinystory_v2/config_copymix_g$K.json"
              RUN="ts2-copymix-g$K"; PARALLEL=1
              if [ "$K" = 00 ]; then START_FROM='ts2-growing-ctx2ep2-g20 initial_s{seed}/g00'
              else START_FROM="ts2-growing-ctx2ep2-g20 klgrowctx2ep2_s{seed}/g$K"; fi ;;
  # Optimizer pilot for the matched-mask growing anchor (README: optimizer pilot): peak learning rate 2e-4 or 3e-4, and
  # 4x epochs, against wm_grow's 1e-4 and 2x (seed 3100, 8 generations). Generation 0 is copied from the warmmatch run, so
  # each variant is compared with wm_grow from the same starting model (its training path is unchanged since then).
  warmtune)   CONFIG=language_model/tinystory_v2/config_warm_tune.json; RUN=ts2-warmtune-f50; PARALLEL=4
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Temperature inside the KL anchor (README: anchor temperature): the matched-mask growing anchor with the KL compared at
  # temperature 0.5, 2 and 4, against wm_grow's 1 (seed 3100, 6 generations). Generation 0 is copied from the warmmatch
  # run, so each variant starts from the model wm_grow started from.
  kltemp)     CONFIG=language_model/tinystory_v2/config_warm_kltemp.json; RUN=ts2-kltemp-f50; PARALLEL=3
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Other fresh fractions (README: other fresh fractions): the matched-mask growing anchor with f = 0.2 (80% synthetic)
  # and f = 0.8 (20% synthetic), seed 3100, 6 generations, from the generation 0 that wm_grow started from. The anchor
  # schedule lambda_n = (1 + n f^2)/f - 1 and the theory 1 + n f^2 use each run's own f.
  f20)        CONFIG=language_model/tinystory_v2/config_warm_f20.json; RUN=ts2-warmmatch-f20; PARALLEL=1
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  f80)        CONFIG=language_model/tinystory_v2/config_warm_f80.json; RUN=ts2-warmmatch-f80; PARALLEL=1
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # More contexts in the KL anchor (README: anchor contexts): the matched-mask growing anchor with 0, 4N and 8N extra
  # KL contexts, against wm_grow's 2N (seed 3100, 6 generations), from the generation 0 that wm_grow started from.
  contexts)   CONFIG=language_model/tinystory_v2/config_warm_contexts.json; RUN=ts2-contexts-f50; PARALLEL=3
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Less training per generation (README: fewer epochs): the matched-mask growing anchor with 1x, 0.5x and 0.25x E*
  # epochs (21, 10 and 5), against wm_grow's 2x (seed 3100, 6 generations), from the generation 0 of wm_grow.
  epochs)     CONFIG=language_model/tinystory_v2/config_warm_epochs.json; RUN=ts2-epochs-f50; PARALLEL=3
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Oracle learners that locate where the matched-mask learner loses information (README: diagnostics), from the
  # generation 0 of wm_grow (seed 3100, 6 generations): fresh rows only (wo_fresh), all real data so far from warm
  # weights with the sweep's recipe (wo_cumulative) or the learner's (wo_recipe), and the previous generation's real
  # stories added to the KL contexts (wr_prev).
  oracles)    CONFIG=language_model/tinystory_v2/config_warm_oracles.json; RUN=ts2-oracles-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # A model 13 times smaller (2 layers, width 64: 0.66M parameters, about 3 training tokens per parameter at N against
  # 0.25 for the main model), README: smaller model. `smallsweep` is its learning curve; `small` runs the matched-mask
  # growing anchor and its copy-only control for 8 generations and reads that curve, so launch it with
  # `launch small after smallsweep`.
  smallsweep) CONFIG=language_model/tinystory_v2/config_small.json; RUN=ts2-small-sweep; STAGE=sweep ;;
  small)      CONFIG=language_model/tinystory_v2/config_small.json; RUN=ts2-small-f50; SWEEP=ts2-small-sweep ;;
  # A model about three times larger (12 layers, width 384, 6 heads: 24.6M parameters), README: larger model. Its
  # learning curve at N, 2N, 4N and 8N (seed 3100, the same stories as the main sweep): does more capacity lower the
  # test loss at a fixed amount of real data?
  bigsweep)   CONFIG=language_model/tinystory_v2/config_big.json; RUN=ts2-big-sweep; STAGE=sweep ;;
  # The matched-mask growing anchor and its copy-only control with that larger model for 20 generations (seed 3100),
  # read on the larger model's own curve: does more capacity keep the lineage's efficiency from falling?
  big)        CONFIG=language_model/tinystory_v2/config_big_lineage.json; RUN=ts2-big-f50; SWEEP=ts2-big-sweep ;;
  # Does capacity change how much a lineage keeps (README: model sizes)? The matched-mask growing anchor and its
  # copy-only control for 15 generations at three sizes below the main model, each read on its own learning curve.
  # small15 continues the 8-generation run of the 0.66M model; the 1.91M and 4.34M models need their sweep first
  # (launch size2m after size2msweep).
  small15)     CONFIG=language_model/tinystory_v2/config_small15.json; RUN=ts2-small-g15-f50; SWEEP=ts2-small-sweep
               REUSE_FROM=ts2-small-f50; REUSE_VARIANTS='wmcp wm_grow'; REUSE_FLAGS='--allow-code-change' ;;
  # The 0.66M model's copy-only control again with null steps skipped (README: model sizes, null_step_tolerance): AdamW
  # then cannot move an exact copy, so the control shows what copying costs and not what the optimizer does to a zero
  # gradient. Seed 3100, 15 generations; generation 0 is copied from small15, so it starts from the same model.
  small15exact) CONFIG=language_model/tinystory_v2/config_small15_exact.json; RUN=ts2-small-exact-f50; SWEEP=ts2-small-sweep
               REUSE_FROM=ts2-small-g15-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  size2msweep) CONFIG=language_model/tinystory_v2/config_size2m.json; RUN=ts2-size2m-sweep; STAGE=sweep ;;
  size2m)      CONFIG=language_model/tinystory_v2/config_size2m.json; RUN=ts2-size2m-f50; SWEEP=ts2-size2m-sweep ;;
  size4msweep) CONFIG=language_model/tinystory_v2/config_size4m.json; RUN=ts2-size4m-sweep; STAGE=sweep ;;
  size4m)      CONFIG=language_model/tinystory_v2/config_size4m.json; RUN=ts2-size4m-f50; SWEEP=ts2-size4m-sweep ;;
  # The quick versions: one seed (3100) of the learner and of its control, two chains of 15 generations per size.
  size2m1)     CONFIG=language_model/tinystory_v2/config_size2m1.json; RUN=ts2-size2m-one-f50; SWEEP=ts2-size2m-sweep ;;
  size4m1)     CONFIG=language_model/tinystory_v2/config_size4m1.json; RUN=ts2-size4m-one-f50; SWEEP=ts2-size4m-sweep ;;
  # What does a fresh batch of 0.125N, 0.25N, 0.5N, N or 2N add to a fixed model in one anchored update (README:
  # batch size)? Fresh stories only, anchor at lambda = m/b for a model worth m stories, so the exact-copy theory gives
  # m + b. batch0 starts from the generation 0 of wm_grow (m = N); batch6 from its generation 6 (m = 2.06N, 40,000 real
  # stories seen), copied in by engaging/start_from.py. `batch` handles both.
  batch0)     CONFIG=language_model/tinystory_v2/config_batch0.json; RUN=ts2-batch0-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  batch6)     CONFIG=language_model/tinystory_v2/config_batch6.json; RUN=ts2-batch6-f50; PARALLEL=2
              START_FROM='ts2-warmmatch-f50 wm_grow_s{seed}/g06' ;;
  # Level or history (README)? batch6 found that a fresh story adds half its ideal value to wm_grow's generation-6
  # model (worth 2.06N) and 0.8 to the generation-0 model. The same one-step update from models of generation 6's
  # level that were trained on real data only: the learning-curve models at 2N and 3N (level_ref2, level_ref3) and the
  # archive learner at generation 3 (level_arch, 2.16N). These saved no AdamW state, so the learners start a new one;
  # level_six repeats batch6 that way as the control. `level` handles all four.
  level_ref2) CONFIG=language_model/tinystory_v2/config_level_ref2.json; RUN=ts2-level-ref2; PARALLEL=2
              START_FROM='ts2-sweep sweep_m20000_s{seed}/fit' ;;
  level_ref3) CONFIG=language_model/tinystory_v2/config_level_ref3.json; RUN=ts2-level-ref3; PARALLEL=2
              START_FROM='ts2-sweep sweep_m30000_s{seed}/fit' ;;
  level_arch) CONFIG=language_model/tinystory_v2/config_level_arch.json; RUN=ts2-level-arch; PARALLEL=2
              START_FROM='ts2-oracles-f50 wo_cumulative_s{seed}/g03' ;;
  level_six)  CONFIG=language_model/tinystory_v2/config_level_six.json; RUN=ts2-level-six; PARALLEL=2
              START_FROM='ts2-warmmatch-f50 wm_grow_s{seed}/g06' ;;
  # Can the anchored learner be kept a good learner (README: fixes)? wm_grow with weight decay 0.1 (wx_wd), with shrink
  # and perturb before each generation (wx_sp9, wx_sp7), and the archive learner with the learner's recipe plus
  # weight decay (wo_recipewd); seed 3100, 6 generations, the generation 0 of wm_grow.
  fixes)      CONFIG=language_model/tinystory_v2/config_fixes.json; RUN=ts2-fixes-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # The level test with seed 3101 (level2_*), and from the fresh-rows-only anchored learner at generation 6
  # (level_fresh: anchored updates without synthetic rows). `levelmore` handles all three.
  # level2_ref2 starts from the seed-3100 learning-curve model (the only seed whose models the sweep kept).
  level2_ref2) CONFIG=language_model/tinystory_v2/config_level2_ref2.json; RUN=ts2-level2-ref2; PARALLEL=2
              START_FROM='ts2-sweep sweep_m20000_s3100/fit' ;;
  level2_six) CONFIG=language_model/tinystory_v2/config_level2_six.json; RUN=ts2-level2-six; PARALLEL=2
              START_FROM='ts2-warmmatch2-f50 wm_grow_s{seed}/g06' ;;
  level_fresh) CONFIG=language_model/tinystory_v2/config_level_fresh.json; RUN=ts2-level-fresh; PARALLEL=2
              START_FROM='ts2-oracles-f50 wo_fresh_s{seed}/g06' ;;
  # Weight-space anchor (EWC, README): the KL anchor replaced by its second-order expansion around the previous weights,
  # so the model is never trained toward its own outputs through the anchor. we_ewc: the standard mixed batch;
  # we_ewcfresh / we_l2fresh: fresh stories only (no self-generated data at all), diagonal or mean Fisher.
  ewc)        CONFIG=language_model/tinystory_v2/config_ewc.json; RUN=ts2-ewc-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Constant anchor strengths, chosen like a regularization constant (README): lambda = 0, 0.5, 1, 2, 8.
  constlam)   CONFIG=language_model/tinystory_v2/config_constlam.json; RUN=ts2-constlam-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # The level test from the archive learner trained with wm_grow's recipe (wo_recipe, generation 5: no anchor, never
  # trained toward its own outputs, the learner's optimizer): is the recipe or the anchored history the cause?
  level_recipe) CONFIG=language_model/tinystory_v2/config_level_recipe.json; RUN=ts2-level-recipe; PARALLEL=2
              START_FROM='ts2-oracles-f50 wo_recipe_s{seed}/g05' ;;
  # The fresh-only EWC learner with 4x and 16x the anchor strength: in `ewc` it moved about four times as far per
  # generation as the KL learner (KL to the previous model 0.33 against 0.08 after generation 1).
  ewc_strong) CONFIG=language_model/tinystory_v2/config_ewc_strong.json; RUN=ts2-ewc-strong-f50; PARALLEL=2
              REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # The level test from the fresh-only EWC learner at generation 6 (2.22N): anchored updates without self-distillation.
  level_ewc)  CONFIG=language_model/tinystory_v2/config_level_ewc.json; RUN=ts2-level-ewc; PARALLEL=2
              START_FROM='ts2-ewc-f50 we_ewcfresh_s{seed}/g06' ;;
  # WikiText-103 paragraphs (prepare.py, unit "paragraph"; data in wikitext103-data-v1): its own sweep, then the
  # warm start with matched masks (wm_grow and its copy-only control wmcp), seed 3100, 10 generations.
  wikisweep) CONFIG=language_model/tinystory_v2/config_wikitext_sweep.json; RUN=wt2-sweep; STAGE=sweep
             DATA_DIR=wikitext103-data-v1 ;;
  wikiwarm)  CONFIG=language_model/tinystory_v2/config_wikitext_warm.json; RUN=wt2-warmmatch-f50
             DATA_DIR=wikitext103-data-v1; SWEEP=wt2-sweep ;;
  *) echo "run must be one of: sweep, predict, long, growing, baselines, scratch12, warmmatch, warmmatch2, warmmatch3, warm40, warm40s2, warm40s3, f20, f80, evalmode20, growing20, control20, fig4, noanchor20, sweeplow, warmtune, temperature, kltemp, contexts, epochs, oracles, smallsweep, small, bigsweep, big, small15, small15exact, size2msweep, size2m, size4msweep, size4m, size2m1, size4m1, batch0, batch6, batch, level_ref2, level_ref3, level_arch, level_six, level, fixes, level2_ref2, level2_six, level_fresh, levelmore, ewc, constlam, level_recipe, ewc_strong, level_ewc, wikisweep, wikiwarm" >&2; exit 2 ;;
esac
STAGE="${STAGE:-recursion}"
export TS_DATA="$HOME/orcd/pool/recursive-lm/${DATA_DIR:-tinystory-data-v1}"
export SWEEP_OUT="$HOME/orcd/pool/recursive-lm/${SWEEP:-ts2-sweep}"
export OUT="$HOME/orcd/pool/recursive-lm/$RUN"
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
job_ids() {  # job ids this run has submitted (OUT/jobs.json), separated by $2; with a third argument, training jobs only
  python - "$1/jobs.json" "$2" "${3:-}" <<'PY'
import json, os, sys
jobs = json.load(open(sys.argv[1])) if os.path.exists(sys.argv[1]) else []
print(sys.argv[2].join(j['job'] for j in jobs if j['indices'] or not sys.argv[3]))
PY
}
case "${1:-}" in
  jobs)   # used by `resume RUN after OTHER`: the training jobs (the plot job never starts if training fails)
    echo "JOBS:$(job_ids "$OUT" : training)"
    ;;
  cancel)
    IDS="$(job_ids "$OUT" ' ')"
    if [ -z "$IDS" ]; then
      echo "$RUN has no submitted jobs."
    else
      echo ">>> Cancelling the jobs of $RUN: $IDS"
      scancel $IDS 2>&1 | grep -v 'Invalid job id' || true
      echo "Finished generations and checkpoints are kept. Continue later with: resume ${2:-}"
    fi
    squeue -u "$USER"
    ;;
  resume)
    # Continue a cancelled or timed-out run with its own frozen code: finished generations are skipped and an
    # interrupted fit restarts from its last checkpoint.
    if [ ! -f "$OUT/tasks.json" ]; then echo "$RUN has not been launched yet; use launch." >&2; exit 1; fi
    if [ "${3:-}" = after ]; then
      WAIT="$(bash -l "$0" jobs "${4:?resume RUN after OTHER}" | sed -n 's/^JOBS://p')"
      if [ -z "$WAIT" ]; then echo "${4} has no submitted jobs to wait for." >&2; exit 1; fi
      CHAIN=$(sbatch --parsable --account=mit_general --partition=mit_normal --cpus-per-task=1 --mem=2G --time=00:15:00 \
        --job-name=story2-chain --dependency="afterany:$WAIT" --output="$HOME/67910-verifier/logs/chain-%j.out" \
        --wrap "bash -l $0 resume ${2}")
      echo "Submitted $CHAIN: resumes ${2} when the jobs of ${4} ($WAIT) have ended."
      echo "If ${2} has not restarted by then, run: resume ${2}"
    else
      cd "$OUT/code"
      python -m language_model.tinystory_v2.experiment submit --out "$OUT" --parallel "${PARALLEL:-2}"
    fi
    squeue -u "$USER"
    ;;
  launch)
    if [ -z "${TS_TESTS_DONE:-}" ]; then
      echo ">>> Unit tests"
      python -m unittest language_model.tinystory_v2.tests
    fi
    if [ "${3:-}" = after ]; then
      # Plan and submit this run once OTHER's training jobs have ended (a recursion run needs its finished sweep).
      WAIT="$(bash -l "$0" jobs "${4:?launch RUN after OTHER}" | sed -n 's/^JOBS://p')"
      if [ -z "$WAIT" ]; then echo "${4} has no submitted jobs to wait for; use: launch ${2}" >&2; exit 1; fi
      CHAIN=$(sbatch --parsable --account=mit_general --partition=mit_normal --cpus-per-task=2 --mem=8G --time=00:30:00 \
        --job-name=story2-chain --dependency="afterany:$WAIT" --output="$HOME/67910-verifier/logs/chain-%j.out" \
        --wrap "export TS_TESTS_DONE=1; bash -l $0 launch ${2}")
      echo "Submitted $CHAIN: launches ${2} when the jobs of ${4} ($WAIT) have ended."
      echo "If ${2} has not started by then (see logs/chain-$CHAIN.out on Engaging), run: launch ${2}"
      squeue -u "$USER"
      exit 0
    fi
    echo ">>> Plan ($CONFIG -> $OUT)"
    if [ "$STAGE" = sweep ]; then
      python -m language_model.tinystory_v2.experiment plan --stage sweep \
        --config "$CONFIG" --data "$TS_DATA" --out "$OUT"
    else
      python -m language_model.tinystory_v2.experiment plan --stage recursion \
        --config "$CONFIG" --data "$TS_DATA" --sweep "$SWEEP_OUT" --out "$OUT"
    fi
    if [ "${2:-predict}" = long ]; then
      echo ">>> Reusing generations 0-4 of kl5ctx2ep2 from the predict run (identical settings)"
      python - "$HOME/orcd/pool/recursive-lm/ts2-predict-N10000-f50" "$OUT" <<'PY'
import json, shutil, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
a, b = json.loads((src / 'config.json').read_text()), json.loads((out / 'config.json').read_text())
behaviour = ('lambda', 'anchor_factor', 'epoch_factor', 'fresh', 'ce')
va = next(v for v in a['variants'] if v['name'] == 'kl5ctx2ep2')
vb = next(v for v in b['variants'] if v['name'] == 'kl5ctx2ep2')
ignore = {'generations', 'seeds', 'baselines', 'variants'}
if {k: v for k, v in a.items() if k not in ignore} != {k: v for k, v in b.items() if k not in ignore} \
        or {k: va[k] for k in behaviour} != {k: vb[k] for k in behaviour}:
    sys.exit('Settings differ from the predict run; refusing to reuse its generations.')
if json.loads((src / 'tasks.json').read_text())['source_hash'] != json.loads((out / 'tasks.json').read_text())['source_hash']:
    sys.exit('Training code differs from the predict run; refusing to reuse its generations.')
for seed in b['seeds']:
    for task, last in ((f'initial_s{seed}', 0), (f'kl5ctx2ep2_s{seed}', 4)):
        for g in range(0 if last == 0 else 1, last + 1):
            source, target = src / task / f'g{g:02d}', out / task / f'g{g:02d}'
            if not (source / 'metrics.json').exists():
                sys.exit(f'Missing finished generation: {source}')
            if not target.exists():
                shutil.copytree(source, target, ignore=shutil.ignore_patterns('training.pt*'))
                print(f'  copied {task}/g{g:02d}')
PY
    fi
    if [ "${2:-predict}" = growing ] || [ "${2:-predict}" = baselines ]; then
      echo ">>> Reusing generation 0 from the predict run (same start as the lambda=5 long run)"
      python - "$HOME/orcd/pool/recursive-lm/ts2-predict-N10000-f50" "$OUT" <<'PY'
import json, shutil, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
a, b = json.loads((src / 'config.json').read_text()), json.loads((out / 'config.json').read_text())
ignore = {'generations', 'seeds', 'baselines', 'variants'}
if {k: v for k, v in a.items() if k not in ignore} != {k: v for k, v in b.items() if k not in ignore}:
    sys.exit('Generation-0 settings differ from the predict run; refusing to reuse it.')
model = 'code/language_model/tinystory_v2/model.py'
if (src / model).read_bytes() != (out / model).read_bytes():
    sys.exit('Model/training code differs from the predict run; refusing to reuse generation 0.')
for seed in b['seeds']:
    source, target = src / f'initial_s{seed}/g00', out / f'initial_s{seed}/g00'
    if not (source / 'metrics.json').exists():
        sys.exit(f'Missing finished generation 0: {source}')
    if not target.exists():
        shutil.copytree(source, target, ignore=shutil.ignore_patterns('training.pt*'))
        print(f'  copied initial_s{seed}/g00')
PY
    fi
    if [ -n "${REUSE_FROM:-}" ]; then
      if [ "${3:-}" = noreuse ]; then
        echo ">>> noreuse: every generation of this run will be trained here"
      elif [ -f "$HOME/orcd/pool/recursive-lm/$REUSE_FROM/config.json" ]; then
        echo ">>> Reusing the finished generations of $REUSE_FROM"
        python language_model/tinystory_v2/engaging/reuse.py "$HOME/orcd/pool/recursive-lm/$REUSE_FROM" "$OUT" \
          --variants $REUSE_VARIANTS ${REUSE_BASELINES:+--baselines $REUSE_BASELINES} ${REUSE_FLAGS:-}
      else
        echo "The run $REUSE_FROM is not in ~/orcd/pool/recursive-lm, so its generations cannot be continued." >&2
        echo "Nothing was submitted. To train every generation here instead: launch $2 noreuse" >&2
        exit 1
      fi
    fi
    if [ -n "${START_FROM:-}" ]; then
      read -r FROM_RUN FROM_FOLDER <<< "$START_FROM"
      echo ">>> Starting from $FROM_FOLDER of $FROM_RUN"
      python language_model/tinystory_v2/engaging/start_from.py "$HOME/orcd/pool/recursive-lm/$FROM_RUN" \
        "$FROM_FOLDER" "$OUT"
    fi
    echo ">>> Submit"
    python -m language_model.tinystory_v2.experiment submit --out "$OUT" --parallel "${PARALLEL:-2}"
    squeue -u "$USER"
    ;;
  status)
    squeue -u "$USER"
    if [ ! -f "$OUT/tasks.json" ]; then
      echo "$RUN has not been planned yet (a run launched with 'after' is planned when the run it waits for ends)."
      LOG="$(ls -t logs/chain-*.out 2>/dev/null | head -1 || true)"
      if [ -n "$LOG" ]; then echo ">>> $LOG"; tail -n 20 "$LOG"; fi
      exit 0
    fi
    cd "$OUT/code"  # each run reports with its own frozen copy of the code
    python -m language_model.tinystory_v2.experiment status --out "$OUT"
    python -m language_model.tinystory_v2.experiment plot --out "$OUT" \
      || echo "(plot needs generation 0 to finish first)"
    # Also redraw with the current code (plotting fixes made after this run was planned); separate folder.
    (cd "$HOME/67910-verifier" && python -m language_model.tinystory_v2.analysis --out "$OUT" > /dev/null) \
      && echo ">>> Redrawn with the current code: $OUT/current_report/" || echo "(current-code redraw skipped)"
    echo
    echo ">>> Test NLL per learner and seed (generation 1 onward; generation 0 is the initial_s* row)"
    python - "$OUT" <<'PY'
import glob, json, os, sys
for folder in sorted(glob.glob(os.path.join(sys.argv[1], '*_s*'))):
    rows = sorted(glob.glob(os.path.join(folder, 'g*', 'metrics.json')))
    if rows:
        values = '  '.join(f"{json.load(open(r))['test_nll']:.3f}" for r in rows)
        print(f'{os.path.basename(folder):24s} {values}')
print()
print('>>> Validation NLL, same layout (compare settings on this split; the test split is for reporting)')
for folder in sorted(glob.glob(os.path.join(sys.argv[1], '*_s*'))):
    rows = sorted(glob.glob(os.path.join(folder, 'g*', 'metrics.json')))
    if rows:
        values = '  '.join(f"{json.load(open(r))['validation_nll']:.3f}" for r in rows)
        print(f'{os.path.basename(folder):24s} {values}')
PY
    ;;
  *)
    echo "usage: remote.sh launch|status|cancel|resume [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc] [noreuse | after OTHER]" >&2
    exit 2
    ;;
esac
