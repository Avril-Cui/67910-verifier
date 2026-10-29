#!/bin/bash
#SBATCH --job-name=story2-plot
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
module load miniforge
source activate recursive-lm
python -u -m language_model.tinystory_v2.experiment plot --out "${TS_OUT:?Set TS_OUT}"
