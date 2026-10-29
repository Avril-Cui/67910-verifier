#!/bin/bash
#SBATCH --job-name=opt-recursive
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=USR1@180
#SBATCH --output=logs/lm-%A_%a.out
set -euo pipefail
module load miniforge
source activate recursive-lm
: "${LM_DATA:?Set LM_DATA before submitting}"
: "${LM_OUT:?Set LM_OUT before submitting}"
: "${LM_TASKS:?Set LM_TASKS before submitting}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
srun python -m language_model.run \
  --config "${LM_CONFIG:-language_model/wiki_text/config.json}" \
  --data "$LM_DATA" --out "$LM_OUT" --tasks "$LM_TASKS" \
  --index "${SLURM_ARRAY_TASK_ID:-0}"
