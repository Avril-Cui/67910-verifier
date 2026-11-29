#!/bin/bash
#SBATCH --job-name=story2-ensemble
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/ensemble-%j.out
# Does averaging predictions pool data (ensemble.py)? Evaluation of saved models, no training.
set -euo pipefail
module load miniforge
source activate recursive-lm
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
srun python -u -m language_model.tinystory_v2.ensemble \
  --pool "$HOME/orcd/pool/recursive-lm" --data "${TS_DATA:?Set TS_DATA}" --out "${TS_OUT:?Set TS_OUT}"
