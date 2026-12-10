#!/bin/bash
# Fetch the ESS waves' fork results and ensemble files from Engaging.
#   wave 1 (main lineages): reports/ess_wave1/<tinystories|wikitext>/g<GG>_<name>.json, ensembles as g<GG>_ensemble_<label>.json
#   wave 2 (other lineages and seeds): reports/ess_wave2/<run>__<task>/g<GG>_<name>.json
# Checks the ORCD ControlMaster socket first and makes one connection (no retries).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../../.." && pwd)"
ssh -O check orcd 2>/dev/null || { echo "ORCD socket is down: run 'ssh orcd' yourself first." >&2; exit 1; }
TMP="$(mktemp -d)"
ssh orcd 'cd ~/orcd/pool/recursive-lm && tar cf - $(ls -d */*/g*/fork_*/result.json */*/g*/ensemble_*.json 2>/dev/null)' \
  | (cd "$TMP" && tar xf -)
cd "$TMP"
for f in $(find . -name result.json -o -name 'ensemble_*.json'); do
  run=$(echo "$f" | cut -d/ -f2); task=$(echo "$f" | cut -d/ -f3); gen=$(echo "$f" | cut -d/ -f4)
  case "$f" in
    */result.json) name=$(echo "$f" | sed -E 's#.*/fork_([^/]+)/result.json#\1#') ;;
    *) name=$(basename "$f" .json) ;;
  esac
  case "$run/$task" in
    ts2-fixround1-f50/wm_grow_s3100) dir="$REPO/reports/ess_wave1/tinystories" ;;
    wt2-warmmatch-f50/wm_grow_s3100) dir="$REPO/reports/ess_wave1/wikitext" ;;
    *) dir="$REPO/reports/ess_wave2/${run}__${task}" ;;
  esac
  mkdir -p "$dir"; cp "$f" "$dir/${gen}_${name}.json"
done
ls "$REPO"/reports/ess_wave*/*
