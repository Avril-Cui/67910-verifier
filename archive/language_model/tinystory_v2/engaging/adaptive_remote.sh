#!/bin/bash
# Invoked by remote.sh after activating recursive-lm. Uses a separate frozen experiment plan.
set -euo pipefail
cd ~/67910-verifier
ACTION="${1:?action required}"
WHICH="${2:?run required}"
case "$WHICH" in
  adaptive_probe) CONFIG=language_model/tinystory_v2/config_adaptive_probe.json; RUN=ts2-adaptive-probe-g6-v1 ;;
  adaptive_replicates) CONFIG=language_model/tinystory_v2/config_adaptive_replicates.json; RUN=ts2-adaptive-replicates-g6-v1 ;;
  adaptive_v2) CONFIG=language_model/tinystory_v2/config_adaptive_v2.json; RUN=ts2-adaptive-paired-g6-v2 ;;
  adaptive_threeway) CONFIG=language_model/tinystory_v2/config_adaptive_threeway.json; RUN=ts2-adaptive-threeway-g6-v1 ;;
  strong_anchor) CONFIG=language_model/tinystory_v2/config_strong_anchor.json; RUN=ts2-strong-anchor-g6-v1 ;;
  *) echo "Unknown adaptive run: $WHICH" >&2; exit 2 ;;
esac
POOL="$HOME/orcd/pool/recursive-lm"
OUT="$POOL/$RUN"
case "$ACTION" in
  launch)
    python -m unittest language_model.tinystory_v2.tests language_model.tinystory_v2.test_adaptive
    python -m language_model.tinystory_v2.adaptive_experiment plan --config "$CONFIG" \
      --pool "$POOL" --data "$POOL/tinystory-data-v1" --sweep "$POOL/ts2-sweep" --out "$OUT"
    cd "$OUT/code"
    python -m language_model.tinystory_v2.adaptive_experiment submit --out "$OUT" --parallel 2
    squeue -u "$USER"
    ;;
  resume)
    if [ ! -f "$OUT/plan.json" ]; then echo "Use launch first." >&2; exit 1; fi
    cd "$OUT/code"
    python -m language_model.tinystory_v2.adaptive_experiment submit --out "$OUT" --parallel 2
    squeue -u "$USER"
    ;;
  train)
    if [ "$WHICH" != adaptive_v2 ] && [ "$WHICH" != adaptive_threeway ]; then echo "train is for adaptive_v2/threeway; use resume for other runs." >&2; exit 2; fi
    if [ ! -f "$OUT/plan.json" ]; then echo "Use launch first." >&2; exit 1; fi
    cd "$OUT/code"
    python -m language_model.tinystory_v2.adaptive_experiment submit --out "$OUT" --parallel 2 --stage final
    squeue -u "$USER"
    ;;
  status)
    squeue -u "$USER"
    if [ ! -f "$OUT/plan.json" ]; then echo "$RUN has not been planned."; exit 0; fi
    cd "$OUT/code"
    python -m language_model.tinystory_v2.adaptive_experiment report --out "$OUT"
    echo "Logs: $OUT/logs/adaptive-*.out"
    ;;
  cancel)
    IDS="$(python - "$OUT/jobs.json" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
print(' '.join(x['job'] for x in json.loads(p.read_text())) if p.exists() else '')
PY
)"
    if [ -n "$IDS" ]; then scancel $IDS; fi
    echo "Checkpoints retained. Continue with: resume $WHICH"
    ;;
  *) echo "Use launch|status|resume|cancel|train $WHICH" >&2; exit 2 ;;
esac
