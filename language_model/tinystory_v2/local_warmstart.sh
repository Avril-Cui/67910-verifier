#!/bin/bash
# Warm-start run (canonical objective) on a single local GPU (no Slurm): sweep, then recursion, then figures.
#   bash language_model/tinystory_v2/local_warmstart.sh [PARALLEL]
# Paths can be overridden with TS_DATA, SWEEP_OUT and CHECK_OUT. Rerunning resumes unfinished tasks.
set -euo pipefail
cd "$(dirname "$0")/../.."
PARALLEL="${1:-3}"
BASE="${BASE:-/lambda/nfs/joy/synthetic}"  # set BASE (or TS_DATA, SWEEP_OUT, CHECK_OUT) on other machines
TS_DATA="${TS_DATA:-$BASE/tinystory-data-v1}"
SWEEP_OUT="${SWEEP_OUT:-$BASE/runs/ts2-sweep-f20}"
CHECK_OUT="${CHECK_OUT:-$BASE/runs/ts2-warm-mixed-N10000-f20-g6}"
CONFIG=language_model/tinystory_v2/config_warmstart.json
export TOKENIZERS_PARALLELISM=false

python -m unittest language_model.tinystory_v2.tests
if [ ! -f "$SWEEP_OUT/curve.json" ]; then  # reuse a finished sweep (ts2-sweep-f20 is already done)
  python -m language_model.tinystory_v2.experiment plan --stage sweep --config "$CONFIG" --data "$TS_DATA" --out "$SWEEP_OUT"
  (cd "$SWEEP_OUT/code" && python -m language_model.tinystory_v2.experiment local --out "$SWEEP_OUT" --parallel "$PARALLEL")
fi
python -m language_model.tinystory_v2.experiment plan --stage recursion --config "$CONFIG" --data "$TS_DATA" \
  --sweep "$SWEEP_OUT" --out "$CHECK_OUT"
(cd "$CHECK_OUT/code" && python -m language_model.tinystory_v2.experiment local --out "$CHECK_OUT" --parallel "$PARALLEL")
python -m language_model.tinystory_v2.eta_plot --out "$CHECK_OUT" --sweep "$SWEEP_OUT"
