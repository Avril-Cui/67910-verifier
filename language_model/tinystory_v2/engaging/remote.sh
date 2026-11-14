#!/bin/bash
# Runs on Engaging (called by from_mac.sh through ssh; also usable directly after logging in):
#   bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch|status [predict|long|growing|baselines]
set -eo pipefail
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
case "${2:-predict}" in
  predict) CONFIG=language_model/tinystory_v2/config.json; RUN=ts2-predict-N10000-f50 ;;
  long)    CONFIG=language_model/tinystory_v2/config_long.json; RUN=ts2-long-kl5ctx2ep2-g12 ;;
  growing) CONFIG=language_model/tinystory_v2/config_growing.json; RUN=ts2-growing-ctx2ep2-g12 ;;
  baselines) CONFIG=language_model/tinystory_v2/config_baselines.json; RUN=ts2-baselines-g12 ;;
  # Copy-loss scaling pilot (README: tau^2 scaling pilot). tau30m needs tau30msweep to finish first.
  taupilot) CONFIG=language_model/tinystory_v2/config_pilot_tau.json; RUN=ts2-taupilot-g5 ;;
  taugate)  CONFIG=language_model/tinystory_v2/config_gate_tau.json; RUN=ts2-taugate-g12 ;;
  tau30msweep) CONFIG=language_model/tinystory_v2/config_pilot_30m.json; RUN=ts2-sweep-30m; STAGE=sweep ;;
  tau30m)   CONFIG=language_model/tinystory_v2/config_pilot_30m.json; RUN=ts2-tau30m-g5; SWEEP=ts2-sweep-30m ;;
  # Fig. 3 with warm start. Generation 0 is trained here (not copied): carry_optimizer needs its saved AdamW state.
  fig3warm) CONFIG=language_model/tinystory_v2/config_fig3_warm.json; RUN=ts2-fig3-warm-f50 ;;
  # Warm-start follow-ups (README: warm start). Both reuse finished generations of ts2-fig3-warm-f50;
  # pass a third argument 'noreuse' to train every generation here instead.
  warm12)   CONFIG=language_model/tinystory_v2/config_warm12.json; RUN=ts2-warm12-f50; PARALLEL=3
            REUSE_FROM=ts2-fig3-warm-f50; REUSE_VARIANTS='wf_grow wf_const5 wf_unreg' ;;
  warmfactor) CONFIG=language_model/tinystory_v2/config_warm_factor.json; RUN=ts2-warmfactor-f50
            REUSE_FROM=ts2-fig3-warm-f50; REUSE_VARIANTS='' ;;
  # Warm start with the peak learning rate decaying across generations (README: per-generation decay).
  warmlr)   CONFIG=language_model/tinystory_v2/config_warm_lrdecay.json; RUN=ts2-warmlr-f50 ;;
  # Warm start with the student's dropout off (constant and per-generation-decayed lr; README: dropout drift).
  warmnodrop) CONFIG=language_model/tinystory_v2/config_warm_nodrop.json; RUN=ts2-warmnodrop-f50 ;;
  # Warm start, dropout kept for the CE term and turned off for the KL term (README: dropout on the data term only).
  warmkl)   CONFIG=language_model/tinystory_v2/config_warm_kldrop.json; RUN=ts2-warmkl-f50 ;;
  # Warm start with the anchor applied in weight space (README: weight-space anchor).
  # Generations 13-24 of the constant-anchor and no-anchor warm runs, continued from ts2-warm12-f50's checkpoints.
  # The training code has changed since that run was planned (new options these variants do not set), so the reuse
  # is allowed explicitly and recorded in OUT/reuse.json.
  warm24)   CONFIG=language_model/tinystory_v2/config_warm24.json; RUN=ts2-warm24-f50
            REUSE_FROM=ts2-warm12-f50; REUSE_VARIANTS='wf_const5 wf_unreg'; REUSE_FLAGS='--allow-code-change' ;;
  # Warm start, teacher with the student's dropout masks; growing and grow-then-cap schedules (README: matched masks).
  warmmatch) CONFIG=language_model/tinystory_v2/config_warm_matched.json; RUN=ts2-warmmatch-f50 ;;
  # Second seed of wm_grow (generation 0 of seed 3101 reused from ts2-warm12-f50: its training path is unchanged).
  warmmatch2) CONFIG=language_model/tinystory_v2/config_warm_matched_s2.json; RUN=ts2-warmmatch2-f50
            REUSE_FROM=ts2-warm12-f50; REUSE_VARIANTS=''; REUSE_FLAGS='--allow-code-change' ;;
  # Third seed of wm_grow (no earlier run has generation 0 of seed 3102 in your pool, so it is trained here).
  warmmatch3) CONFIG=language_model/tinystory_v2/config_warm_matched_s3.json; RUN=ts2-warmmatch3-f50 ;;
  # From-scratch copy-only controls with and without matched masks (generation 0 reused from ts2-warmmatch-f50).
  scratchmatch) CONFIG=language_model/tinystory_v2/config_scratch_matched.json; RUN=ts2-scratchmatch-f50
            REUSE_FROM=ts2-warmmatch-f50; REUSE_VARIANTS='' ;;
  warmavg)  CONFIG=language_model/tinystory_v2/config_warm_avg.json; RUN=ts2-warmavg-f50 ;;
  *) echo "run must be predict, long, growing, baselines, taupilot, taugate, tau30msweep, tau30m, fig3warm, warm12, warmfactor, warmlr, warmnodrop, warmkl, warmavg, warm24, warmmatch, warmmatch2, warmmatch3 or scratchmatch" >&2; exit 2 ;;
esac
STAGE="${STAGE:-recursion}"
export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
export SWEEP_OUT="$HOME/orcd/pool/recursive-lm/${SWEEP:-ts2-sweep}"
export OUT="$HOME/orcd/pool/recursive-lm/$RUN"
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
case "${1:-}" in
  launch)
    echo ">>> Unit tests"
    python -m unittest language_model.tinystory_v2.tests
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
    if [ -n "${REUSE_FROM:-}" ] && [ "${3:-}" != noreuse ]; then
      if [ -f "$HOME/orcd/pool/recursive-lm/$REUSE_FROM/config.json" ]; then
        echo ">>> Reusing finished generations of $REUSE_FROM (identical settings and training code)"
        python language_model/tinystory_v2/engaging/reuse_warm.py "$HOME/orcd/pool/recursive-lm/$REUSE_FROM" "$OUT" \
          --variants $REUSE_VARIANTS ${REUSE_FLAGS:-}
      else
        echo ">>> No $REUSE_FROM run in your pool: every generation will be trained here (no reuse)."
      fi
    fi
    echo ">>> Submit"
    python -m language_model.tinystory_v2.experiment submit --out "$OUT" --parallel "${PARALLEL:-2}"
    squeue -u "$USER"
    ;;
  pilot)
    # Weight-averaging pilot on a finished run's checkpoints (no training): one short GPU job, output shown here.
    srun --account=mit_general --partition=mit_normal_gpu --gpus=l40s:1 --cpus-per-task=4 --mem=32G --time=00:20:00 \
      python -u -m language_model.tinystory_v2.engaging.pilot_average --out "$OUT" --data "$TS_DATA" \
      --learner "${3:-wf_unreg_s3100}"
    ;;
  status)
    squeue -u "$USER"
    cd "$OUT/code"  # each run reports with its own frozen copy of the code
    python -m language_model.tinystory_v2.experiment status --out "$OUT"
    python -m language_model.tinystory_v2.experiment plot --out "$OUT" \
      || echo "(plot needs generation 0 to finish first)"
    # Also redraw with the current code (plotting fixes made after this run was planned); separate folder.
    (cd "$HOME/67910-verifier" && python -m language_model.tinystory_v2.analysis --out "$OUT" > /dev/null) \
      && echo ">>> Redrawn with the current code: $OUT/current_report/" || echo "(current-code redraw skipped)"
    if [ "${2:-predict}" = fig3warm ] || [ "${2:-predict}" = warm12 ]; then
      python -m language_model.tinystory_v2.eta_plot --out "$OUT" --sweep "$SWEEP_OUT" \
        --arms wf_grow wf_const5 wf_unreg || echo "(eta plot needs finished generations)"
    fi
    echo
    echo ">>> Test NLL per learner and seed (generation 1 onward; generation 0 is the initial_s* row)"
    python - "$OUT" <<'PY'
import glob, json, os, sys
for folder in sorted(glob.glob(os.path.join(sys.argv[1], '*_s*'))):
    rows = sorted(glob.glob(os.path.join(folder, 'g*', 'metrics.json')))
    if rows:
        values = '  '.join(f"{json.load(open(r))['test_nll']:.3f}" for r in rows)
        print(f'{os.path.basename(folder):24s} {values}')
PY
    ;;
  *)
    echo "usage: remote.sh launch|status|pilot [predict|long|growing|baselines|taupilot|taugate|tau30msweep|tau30m|fig3warm|warm12|warmfactor|warmlr|warmnodrop|warmkl|warmavg|warm24|warmmatch|warmmatch2|warmmatch3|scratchmatch] [noreuse]" >&2
    exit 2
    ;;
esac
