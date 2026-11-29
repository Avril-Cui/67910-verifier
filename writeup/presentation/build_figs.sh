#!/usr/bin/env bash
# Convert the paper's PDF figures to high-res PNGs for the deck.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
src="$here/../final"
mkdir -p "$here/figs"
for f in fig_eta fig_lm fig_lm_warm fig_tractable fig_lm_loss; do
  pdftocairo -png -r 300 -singlefile "$src/$f.pdf" "$here/figs/$f"
done
ls -la "$here/figs"
