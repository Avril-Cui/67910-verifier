#!/bin/bash
#SBATCH --job-name=opt-data
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/prepare-%j.out
set -euo pipefail
module load miniforge
source activate recursive-lm
: "${LM_DATA:?Set LM_DATA before submitting}"
python -m language_model.prepare --config "${LM_CONFIG:-language_model/wiki_text/config.json}" --data "$LM_DATA"
