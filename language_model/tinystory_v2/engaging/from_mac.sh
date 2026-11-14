#!/bin/bash
# Run on your Mac from anywhere:
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch [predict|long|growing|baselines]  # sync code, plan + submit
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" status [predict|long|growing|baselines]  # progress + redraw figures
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" fetch  [predict|long|growing|baselines]  # figures + summary -> reports/
# The second argument picks the run (default: predict).
# One SSH connection is opened first, so you type your password and approve Duo once;
# the following rsync/ssh/scp steps reuse it for 15 minutes.
set -euo pipefail
ACTION="${1:-}"
WHICH="${2:-predict}"
HOST="avrilcui@orcd-login.mit.edu"
case "$WHICH" in
  predict) RUN="ts2-predict-N10000-f50" ;;
  long)    RUN="ts2-long-kl5ctx2ep2-g12" ;;
  growing) RUN="ts2-growing-ctx2ep2-g12" ;;
  baselines) RUN="ts2-baselines-g12" ;;
  taupilot) RUN="ts2-taupilot-g5" ;;
  taugate) RUN="ts2-taugate-g12" ;;
  tau30msweep) RUN="ts2-sweep-30m" ;;
  tau30m) RUN="ts2-tau30m-g5" ;;
  fig3warm) RUN="ts2-fig3-warm-f50" ;;
  warm12) RUN="ts2-warm12-f50" ;;
  warmfactor) RUN="ts2-warmfactor-f50" ;;
  warmlr) RUN="ts2-warmlr-f50" ;;
  warmnodrop) RUN="ts2-warmnodrop-f50" ;;
  warmkl) RUN="ts2-warmkl-f50" ;;
  warm24) RUN="ts2-warm24-f50" ;;
  warmmatch) RUN="ts2-warmmatch-f50" ;;
  warmmatch2) RUN="ts2-warmmatch2-f50" ;;
  warmmatch3) RUN="ts2-warmmatch3-f50" ;;
  scratchmatch) RUN="ts2-scratchmatch-f50" ;;
  warmavg) RUN="ts2-warmavg-f50" ;;
  *) echo "run must be predict, long, growing, baselines, taupilot, taugate, tau30msweep, tau30m, fig3warm, warm12, warmfactor, warmlr, warmnodrop, warmkl, warmavg, warm24, warmmatch, warmmatch2, warmmatch3 or scratchmatch" >&2; exit 2 ;;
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
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch $WHICH ${3:-}"
    ;;
  pilot)
    connect
    rsync -a --exclude='__pycache__/' --exclude='data/' --exclude='results/' \
      -e "ssh ${OPTS[*]}" "$REPO/language_model/" "$HOST:~/67910-verifier/language_model/"
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh pilot $WHICH ${3:-}"
    ;;
  status)
    connect
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh status $WHICH"
    ;;
  fetch)
    connect
    mkdir -p "$REPO/reports"
    for file in comparison.png training_curves.png summary.json eta_warm.png; do  # eta_warm.png: fig3warm, warm12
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
    echo "usage: bash from_mac.sh launch|status|fetch|pilot [predict|long|growing|baselines|taupilot|taugate|tau30msweep|tau30m|fig3warm|warm12|warmfactor|warmlr|warmnodrop|warmkl|warmavg|warm24|warmmatch|warmmatch2|warmmatch3|scratchmatch] [noreuse]" >&2
    exit 2
    ;;
esac
