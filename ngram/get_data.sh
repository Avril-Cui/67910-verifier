#!/bin/bash
# Run on your Mac:   bash "<repo>/ngram/get_data.sh"
# Copies a slice of the prepared TinyStories tokens (500,000 training stories, validation, test; about 200 MB)
# from Engaging into ngram/data/. One SSH connection: you type your password and approve Duo once.
set -euo pipefail
HOST="avrilcui@orcd-login.mit.edu"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$HOME/.ssh" "$REPO/ngram/data"
OPTS=(-o ControlMaster=auto -o "ControlPath=$HOME/.ssh/cm-%r@%h:%p" -o ControlPersist=15m)
if ! ssh "${OPTS[@]}" -O check "$HOST" 2>/dev/null; then
  echo ">>> Opening one SSH connection to Engaging (password + Duo once)"
  ssh "${OPTS[@]}" -fN "$HOST"
fi
echo ">>> Writing the slice on Engaging (about a minute)"
ssh "${OPTS[@]}" "$HOST" 'bash -l -c "module load miniforge && source activate recursive-lm && python -"' < "$REPO/ngram/export_slice.py"
echo ">>> Copying it to $REPO/ngram/data/"
rsync --partial --progress -e "ssh ${OPTS[*]}" "$HOST:orcd/pool/recursive-lm/ngram-slice-v1.npz" "$REPO/ngram/data/tinystories_tokens.npz"
ls -lh "$REPO/ngram/data/tinystories_tokens.npz"
