#!/bin/bash
# Runs on Engaging (called by from_mac.sh through ssh; also usable directly after logging in):
#   bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch|status
set -eo pipefail
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
export TS_DATA="$HOME/orcd/pool/recursive-lm/tinystory-data-v1"
export SWEEP_OUT="$HOME/orcd/pool/recursive-lm/ts2-sweep"
export PRED_OUT="$HOME/orcd/pool/recursive-lm/ts2-predict-N10000-f50"
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
case "${1:-}" in
  launch)
    echo ">>> Unit tests"
    python -m unittest language_model.tinystory_v2.tests
    echo ">>> Plan"
    python -m language_model.tinystory_v2.experiment plan --stage recursion \
      --config language_model/tinystory_v2/config.json --data "$TS_DATA" \
      --sweep "$SWEEP_OUT" --out "$PRED_OUT"
    echo ">>> Submit"
    python -m language_model.tinystory_v2.experiment submit --out "$PRED_OUT" --parallel 4
    squeue -u "$USER"
    ;;
  status)
    squeue -u "$USER"
    python -m language_model.tinystory_v2.experiment status --out "$PRED_OUT"
    python -m language_model.tinystory_v2.experiment plot --out "$PRED_OUT" \
      || echo "(plot needs generation 0 to finish first)"
    ;;
  *)
    echo "usage: remote.sh launch|status" >&2
    exit 2
    ;;
esac
