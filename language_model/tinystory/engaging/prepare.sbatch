#!/bin/bash
#SBATCH --job-name=story-data
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/story-prepare-%j.out
set -euo pipefail
module load miniforge
source activate recursive-lm
: "${TS_DATA:?Set TS_DATA before submitting}"
export TOKENIZERS_PARALLELISM=true
export RAYON_NUM_THREADS=4
python -u -m language_model.tinystory.prepare \
  --config "${TS_CONFIG:-language_model/tinystory/config.json}" --data "$TS_DATA"
