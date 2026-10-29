#!/bin/bash
#SBATCH --job-name=story-recursive
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --signal=USR1@180
#SBATCH --requeue
#SBATCH --open-mode=append
set -euo pipefail
module load miniforge
source activate recursive-lm
: "${TS_DATA:?Set TS_DATA}"
: "${TS_OUT:?Set TS_OUT}"
: "${TS_CONFIG:?Set TS_CONFIG}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
set +e
srun python -u -m language_model.tinystory.run \
  --config "$TS_CONFIG" --data "$TS_DATA" --out "$TS_OUT" \
  --index "${SLURM_ARRAY_TASK_ID:?Array index required}"
result=$?
set -e
if [[ "$result" -eq 75 && "${SLURM_RESTART_COUNT:-0}" -lt 3 ]]; then
  echo "Checkpoint saved; requesting another allocation for this array task."
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
else
  exit "$result"
fi
