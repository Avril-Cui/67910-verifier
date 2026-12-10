#!/bin/bash
#SBATCH --job-name=story2-adaptive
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
: "${TS_OUT:?Set TS_OUT}"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
set +e
srun python -u -m language_model.tinystory_v2.adaptive_experiment run \
  --out "$TS_OUT" --index "${SLURM_ARRAY_TASK_ID:?Array index required}"
result=$?
set -e
if [[ "$result" -eq 75 && "${SLURM_RESTART_COUNT:-0}" -lt 8 ]]; then
  echo "Checkpoint saved; requesting another allocation for this adaptive-probe task."
  scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
else
  exit "$result"
fi
