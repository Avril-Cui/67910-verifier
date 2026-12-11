#!/bin/bash
# Run on your Mac from anywhere:
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc]  # sync code, plan + submit
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" status [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc]  # progress + redraw figures
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" fetch  [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc]  # figures + summary -> reports/
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch diversity  # precision/recall of the saved generations
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch diagnose   # where the learners fall short (saved models, no training)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch memory     # a count memory beside the saved lineage (no LM training)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch adaptive_probe       # paired g6 probe, seed 3100
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch adaptive_replicates  # unchanged replication, seeds 3101/3102
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch adaptive_v2  # preparation only; inspect evidence
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" train adaptive_v2  # final fits if the frozen gate is active
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch strong_anchor  # direct 1x/1.5x/2x/4x strength comparison
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch adaptive_threeway  # select weak/standard/strong per context group
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" train adaptive_threeway  # final controlled fits after inspecting choices
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch fig4       # evalmode20 + growing20 + control20 together
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch warm40     # matched-mask learner, generations 21-40 (seed 3100)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch warm40all  # warm40 + warm40s2 + warm40s3 (seeds 3100, 3101, 3102)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch fractions  # f20 + f80: fresh fractions 0.2 and 0.8, 6 generations
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch copystep   # matched copy-only control: one copy step from generations 0, 1, 3, 5, 8, 11, 15, 19 of growing20
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch copymix    # the same copy steps on the learner's own contexts (its fresh stories stay in the batch)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch batch      # batch0 + batch6 together (the batch-size test)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch level      # level_ref2 + level_ref3 + level_arch + level_six together
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch levelmore  # level2_ref2 + level2_six + level_fresh together
# A third argument `noreuse` (launch only, runs that continue an earlier run) trains every generation in the new run.
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch RUN after OTHER    # plan and submit RUN once OTHER's jobs have ended (small after smallsweep)
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" cancel RUN                # cancel RUN's jobs; what it has finished is kept
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" resume RUN [after OTHER]  # continue RUN now, or once OTHER's jobs have ended
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" fetch warmnodrop               # results of an earlier run (fetch only)
# The second argument picks the run (default: predict).
# One SSH connection is opened first, so you type your password and approve Duo once;
# the following rsync/ssh/scp steps reuse it for 15 minutes.
set -euo pipefail
ACTION="${1:-}"
WHICH="${2:-predict}"
HOST="avrilcui@orcd-login.mit.edu"
case "$WHICH" in
  sweep)   RUN="ts2-sweep" ;;
  predict) RUN="ts2-predict-N10000-f50" ;;
  long)    RUN="ts2-long-kl5ctx2ep2-g12" ;;
  growing) RUN="ts2-growing-ctx2ep2-g12" ;;
  baselines) RUN="ts2-baselines-g12" ;;
  scratch12) RUN="ts2-scratch12-f50" ;;
  warmmatch) RUN="ts2-warmmatch-f50" ;;
  temperature) RUN="ts2-temperature-f50" ;;
  warmmatch2) RUN="ts2-warmmatch2-f50" ;;
  warmmatch3) RUN="ts2-warmmatch3-f50" ;;
  warm40) RUN="ts2-warmmatch-g40-f50" ;;
  warm40s2) RUN="ts2-warmmatch2-g40-f50" ;;
  warm40s3) RUN="ts2-warmmatch3-g40-f50" ;;
  warm40all) RUN="" ;;  # the three runs above, handled together
  f20) RUN="ts2-warmmatch-f20" ;;
  f80) RUN="ts2-warmmatch-f80" ;;
  fractions) RUN="" ;;  # the two runs above, handled together
  copystep[0-9][0-9]) RUN="ts2-copystep-g${WHICH#copystep}" ;;
  copystep) RUN="" ;;   # the eight runs above (00 01 03 05 08 11 15 19), handled together
  copymix[0-9][0-9]) RUN="ts2-copymix-g${WHICH#copymix}" ;;
  copymix) RUN="" ;;    # the eight runs above (00 01 03 05 08 11 15 19), handled together
  evalmode20) RUN="ts2-warmeval-g20-f50" ;;
  growing20) RUN="ts2-growing-ctx2ep2-g20" ;;
  control20) RUN="ts2-scratchcontrol-g20" ;;
  noanchor20) RUN="ts2-noanchor-g20" ;;
  sweeplow) RUN="ts2-sweep-low" ;;
  fig4) RUN="" ;;   # the three runs above, handled together
  warmtune) RUN="ts2-warmtune-f50" ;;
  kltemp) RUN="ts2-kltemp-f50" ;;
  contexts) RUN="ts2-contexts-f50" ;;
  epochs) RUN="ts2-epochs-f50" ;;
  oracles) RUN="ts2-oracles-f50" ;;
  smallsweep) RUN="ts2-small-sweep" ;;
  small) RUN="ts2-small-f50" ;;
  bigsweep) RUN="ts2-big-sweep" ;;
  big) RUN="ts2-big-f50" ;;
  small15) RUN="ts2-small-g15-f50" ;;
  small15exact) RUN="ts2-small-exact-f50" ;;
  size2msweep) RUN="ts2-size2m-sweep" ;;
  size2m) RUN="ts2-size2m-f50" ;;
  size4msweep) RUN="ts2-size4m-sweep" ;;
  size4m) RUN="ts2-size4m-f50" ;;
  size2m1) RUN="ts2-size2m-one-f50" ;;
  size4m1) RUN="ts2-size4m-one-f50" ;;
  sizesweeps) RUN="" ;;  # the two sweeps above, handled together
  sizes) RUN="" ;;       # the three lineages above, handled together
  batch0) RUN="ts2-batch0-f50" ;;
  batch6) RUN="ts2-batch6-f50" ;;
  batch) RUN="" ;;  # the two runs above, handled together
  level_ref2) RUN="ts2-level-ref2" ;;
  level_ref3) RUN="ts2-level-ref3" ;;
  level_arch) RUN="ts2-level-arch" ;;
  level_six) RUN="ts2-level-six" ;;
  level) RUN="" ;;  # the four runs above, handled together
  fixes) RUN="ts2-fixes-f50" ;;
  level2_ref2) RUN="ts2-level2-ref2" ;;
  level2_six) RUN="ts2-level2-six" ;;
  level_fresh) RUN="ts2-level-fresh" ;;
  levelmore) RUN="" ;;  # the three runs above, handled together
  ewc) RUN="ts2-ewc-f50" ;;
  constlam) RUN="ts2-constlam-f50" ;;
  level_recipe) RUN="ts2-level-recipe" ;;
  ewc_strong) RUN="ts2-ewc-strong-f50" ;;
  level_ewc) RUN="ts2-level-ewc" ;;
  diagnose) RUN="ts2-diagnose" ;;
  ensemble) RUN="ts2-ensemble" ;;
  memory) RUN="ts2-memory" ;;
  adaptive_probe) RUN="ts2-adaptive-probe-g6-v1" ;;
  adaptive_replicates) RUN="ts2-adaptive-replicates-g6-v1" ;;
  adaptive_v2) RUN="ts2-adaptive-paired-g6-v2" ;;
  strong_anchor) RUN="ts2-strong-anchor-g6-v1" ;;
  adaptive_threeway) RUN="ts2-adaptive-threeway-g6-v1" ;;
  # Fetch only: the warm start with student dropout off (seed 3100), run before the cleanup. Its configuration is
  # config_warm_nodrop.json in the git tag pre-cleanup; the run folder is still in the pool.
  warmnodrop) RUN="ts2-warmnodrop-f50" ;;
  diversity) RUN="ts2-diversity" ;;
  *) echo "run must be one of: sweep, predict, long, growing, baselines, scratch12, warmmatch, warmmatch2, warmmatch3, warm40, warm40s2, warm40s3, f20, f80, evalmode20, growing20, control20, fig4, noanchor20, sweeplow, warmtune, kltemp, contexts, epochs, oracles, smallsweep, small, bigsweep, big, small15, small15exact, size2msweep, size2m, size4msweep, size4m, size2m1, size4m1, sizesweeps, sizes, batch0, batch6, batch, level_ref2, level_ref3, level_arch, level_six, level, fixes, level2_ref2, level2_six, level_fresh, levelmore, ewc, constlam, level_recipe, ewc_strong, level_ewc, diversity, diagnose, ensemble, memory, temperature" >&2; exit 2 ;;
esac
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
mkdir -p "$HOME/.ssh"
OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=15m)
connect() {
  if ! ssh "${OPTS[@]}" -O check "$HOST" 2>/dev/null; then
    echo ">>> Opening one SSH connection to Engaging (password + Duo once)"
    ssh "${OPTS[@]}" -fN "$HOST"
  fi
}
case "$ACTION" in
  launch)
    connect
    echo ">>> Syncing language_model/ to Engaging"
    rsync -a --exclude='__pycache__/' --exclude='data/' --exclude='results/' \
      -e "ssh ${OPTS[*]}" "$REPO/language_model/" "$HOST:~/67910-verifier/language_model/"
    echo ">>> Planning and submitting on Engaging"
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch $WHICH ${3:-} ${4:-}"
    ;;
  status)
    connect
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh status $WHICH"
    ;;
  cancel|resume|train)
    if [ "$ACTION" = train ] && [ "$WHICH" != adaptive_v2 ] && [ "$WHICH" != adaptive_threeway ]; then echo "train is for adaptive_v2/threeway only." >&2; exit 2; fi
    connect
    echo ">>> Syncing language_model/ to Engaging"   # so that Engaging has this version of remote.sh
    rsync -a --exclude='__pycache__/' --exclude='data/' --exclude='results/' \
      -e "ssh ${OPTS[*]}" "$REPO/language_model/" "$HOST:~/67910-verifier/language_model/"
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh $ACTION $WHICH ${3:-} ${4:-}"
    ;;
  fetch)
    connect
    mkdir -p "$REPO/reports"
    if [ "$WHICH" = adaptive_probe ] || [ "$WHICH" = adaptive_replicates ] || [ "$WHICH" = adaptive_v2 ] || [ "$WHICH" = strong_anchor ] || [ "$WHICH" = adaptive_threeway ]; then
      for file in summary.json summary.md; do
        scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_${WHICH}_$file"
        echo "saved reports/tinystory_${WHICH}_$file"
      done
      exit 0
    fi
    if [ "$WHICH" = diversity ]; then
      for file in diversity.json diversity.png; do
        scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_$file" \
          && echo "saved reports/tinystory_$file"
      done
      exit 0
    fi
    if [ "$WHICH" = ensemble ]; then
      scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/ensemble.json" "$REPO/reports/tinystory_ensemble.json" \
        && echo "saved reports/tinystory_ensemble.json"
      exit 0
    fi
    if [ "$WHICH" = memory ]; then
      scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/memory.json" "$REPO/reports/tinystory_memory.json" \
        && echo "saved reports/tinystory_memory.json"
      exit 0
    fi
    if [ "$WHICH" = diagnose ]; then
      # diagnose.npz (summed NLL by token id, for other groupings) stays on Engaging in ~/orcd/pool/recursive-lm/ts2-diagnose
      scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/diagnose.json" "$REPO/reports/tinystory_diagnose.json" \
        && echo "saved reports/tinystory_diagnose.json"
      exit 0
    fi
    if [ "$WHICH" = sizesweeps ]; then   # both learning curves
      for pair in "size2msweep ts2-size2m-sweep" "size4msweep ts2-size4m-sweep"; do
        read -r NAME FOLDER <<< "$pair"
        for file in learning_curve.png curve.json; do
          scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$FOLDER/$file" "$REPO/reports/tinystory_${NAME}_$file" \
            && echo "saved reports/tinystory_${NAME}_$file"
        done
      done
      exit 0
    fi
    if [ "$WHICH" = sweeplow ] || [ "$WHICH" = smallsweep ] || [ "$WHICH" = bigsweep ] || [ "$WHICH" = size2msweep ] || [ "$WHICH" = size4msweep ]; then   # a learning curve (status draws it)
      for file in learning_curve.png curve.json; do
        scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_${WHICH}_$file" \
          && echo "saved reports/tinystory_${WHICH}_$file"
      done
      exit 0
    fi
    if [ "$WHICH" = fig4 ]; then
      PAIRS=("evalmode20 ts2-warmeval-g20-f50" "growing20 ts2-growing-ctx2ep2-g20" "control20 ts2-scratchcontrol-g20")
    elif [ "$WHICH" = batch ]; then
      PAIRS=("batch0 ts2-batch0-f50" "batch6 ts2-batch6-f50")
    elif [ "$WHICH" = warm40all ]; then
      PAIRS=("warm40 ts2-warmmatch-g40-f50" "warm40s2 ts2-warmmatch2-g40-f50" "warm40s3 ts2-warmmatch3-g40-f50")
    elif [ "$WHICH" = fractions ]; then
      PAIRS=("f20 ts2-warmmatch-f20" "f80 ts2-warmmatch-f80")
    elif [ "$WHICH" = copystep ]; then
      PAIRS=("copystep00 ts2-copystep-g00" "copystep01 ts2-copystep-g01" "copystep03 ts2-copystep-g03" "copystep05 ts2-copystep-g05" "copystep08 ts2-copystep-g08" "copystep11 ts2-copystep-g11" "copystep15 ts2-copystep-g15" "copystep19 ts2-copystep-g19")
    elif [ "$WHICH" = copymix ]; then
      PAIRS=("copymix00 ts2-copymix-g00" "copymix01 ts2-copymix-g01" "copymix03 ts2-copymix-g03" "copymix05 ts2-copymix-g05" "copymix08 ts2-copymix-g08" "copymix11 ts2-copymix-g11" "copymix15 ts2-copymix-g15" "copymix19 ts2-copymix-g19")
    elif [ "$WHICH" = sizes ]; then
      PAIRS=("small15 ts2-small-g15-f50" "size2m1 ts2-size2m-one-f50" "size4m1 ts2-size4m-one-f50")
    elif [ "$WHICH" = level ]; then
      PAIRS=("level_ref2 ts2-level-ref2" "level_ref3 ts2-level-ref3" "level_arch ts2-level-arch" "level_six ts2-level-six")
    elif [ "$WHICH" = levelmore ]; then
      PAIRS=("level2_ref2 ts2-level2-ref2" "level2_six ts2-level2-six" "level_fresh ts2-level-fresh")
    else
      PAIRS=("$WHICH $RUN")
    fi
    for pair in "${PAIRS[@]}"; do
      read -r NAME FOLDER <<< "$pair"
      for file in comparison.png training_curves.png summary.json; do
        # Prefer the redraw made with the current code (status writes it to current_report/), else the run's own.
        if scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$FOLDER/current_report/$file" \
            "$REPO/reports/tinystory_${NAME}_$file" 2>/dev/null; then
          echo "saved reports/tinystory_${NAME}_$file (current code)"
        elif scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$FOLDER/$file" "$REPO/reports/tinystory_${NAME}_$file"; then
          echo "saved reports/tinystory_${NAME}_$file"
        fi
      done
    done
    ;;
  *)
    echo "usage: bash from_mac.sh launch|status|fetch|cancel|resume [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|warm40|warm40s2|warm40s3|warm40all|f20|f80|fractions|evalmode20|growing20|control20|fig4|noanchor20|sweeplow|warmtune|kltemp|contexts|epochs|oracles|smallsweep|small|bigsweep|big|small15|small15exact|size2msweep|size2m|size4msweep|size4m|size2m1|size4m1|sizesweeps|sizes|batch0|batch6|batch|level|fixes|levelmore|ewc|constlam|level_recipe|ewc_strong|level_ewc]" >&2
    exit 2
    ;;
esac
