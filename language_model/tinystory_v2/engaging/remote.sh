#!/bin/bash
# Runs on Engaging (called by from_mac.sh through ssh; also usable directly after logging in):
#   bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch|status [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3|diversity]
set -eo pipefail
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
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
  warmmatch2) CONFIG=language_model/tinystory_v2/config_warm_matched_s2.json; RUN=ts2-warmmatch2-f50 ;;
  warmmatch3) CONFIG=language_model/tinystory_v2/config_warm_matched_s3.json; RUN=ts2-warmmatch3-f50 ;;
  *) echo "run must be one of: sweep, predict, long, growing, baselines, scratch12, warmmatch, warmmatch2, warmmatch3" >&2; exit 2 ;;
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
    echo ">>> Submit"
    python -m language_model.tinystory_v2.experiment submit --out "$OUT" --parallel 2
    squeue -u "$USER"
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
    echo "usage: remote.sh launch|status [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3]" >&2
    exit 2
    ;;
esac
