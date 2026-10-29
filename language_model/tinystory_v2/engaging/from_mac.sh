#!/bin/bash
# Run on your Mac from anywhere:
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" launch   # sync code, plan + submit the run
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" status   # progress table + redraw figures
#   bash "<repo>/language_model/tinystory_v2/engaging/from_mac.sh" fetch    # copy figures + summary into reports/
# One SSH connection is opened first, so you type your password and approve Duo once;
# the following rsync/ssh/scp steps reuse it for 15 minutes.
set -euo pipefail
ACTION="${1:-}"
HOST="avrilcui@orcd-login.mit.edu"
RUN="ts2-predict-N10000-f50"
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
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh launch"
    ;;
  status)
    connect
    ssh "${OPTS[@]}" -t "$HOST" "bash -l ~/67910-verifier/language_model/tinystory_v2/engaging/remote.sh status"
    ;;
  fetch)
    connect
    mkdir -p "$REPO/reports"
    for file in comparison.png training_curves.png summary.json; do
      scp "${OPTS[@]}" "$HOST:orcd/pool/recursive-lm/$RUN/$file" "$REPO/reports/tinystory_predict_$file" \
        && echo "saved reports/tinystory_predict_$file"
    done
    ;;
  *)
    echo "usage: bash from_mac.sh launch|status|fetch" >&2
    exit 2
    ;;
esac
