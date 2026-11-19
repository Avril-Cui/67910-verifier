#!/bin/bash
# Run on your Mac from anywhere:
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3]  # sync code, plan + submit
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" status [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3]  # progress + redraw figures
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" fetch  [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3]  # figures + summary -> reports/
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch|status|fetch diversity  # precision/recall of the saved generations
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
  warmmatch2) RUN="ts2-warmmatch2-f50" ;;
  warmmatch3) RUN="ts2-warmmatch3-f50" ;;
  diversity) RUN="ts2-diversity" ;;
  *) echo "run must be one of: sweep, predict, long, growing, baselines, scratch12, warmmatch, warmmatch2, warmmatch3, diversity" >&2; exit 2 ;;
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
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch $WHICH"
    ;;
  status)
    connect
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh status $WHICH"
    ;;
  fetch)
    connect
    mkdir -p "$REPO/reports"
    if [ "$WHICH" = diversity ]; then
      for file in diversity.json diversity.png; do
        scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_$file" \
          && echo "saved reports/tinystory_$file"
      done
      exit 0
    fi
    for file in comparison.png training_curves.png summary.json; do
      # Prefer the redraw made with the current code (status writes it to current_report/), else the run's own.
      if scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/current_report/$file" \
          "$REPO/reports/tinystory_${WHICH}_$file" 2>/dev/null; then
        echo "saved reports/tinystory_${WHICH}_$file (current code)"
      elif scp "${OPTS[@]}" -q "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_${WHICH}_$file"; then
        echo "saved reports/tinystory_${WHICH}_$file"
      fi
    done
    ;;
  *)
    echo "usage: bash from_mac.sh launch|status|fetch [sweep|predict|long|growing|baselines|scratch12|warmmatch|warmmatch2|warmmatch3]" >&2
    exit 2
    ;;
esac
