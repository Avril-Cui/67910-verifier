#!/bin/bash
# One probe_fork call per array index, read from the task file $TASKS (line i+1 for index i):
#   RUN_DIR TASK GENERATION [probe_fork run options...]
# Submit with --array=0-K%2 to stay within the 2-GPU cap. Code is taken from $CODE (default ~/67910-verifier-ess).
#SBATCH --job-name=ess-probe
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/home/joyzhuo/logs/ess_probe_%A_%a.log
set -euo pipefail
module load miniforge
source activate recursive-lm
cd "${CODE:-$HOME/67910-verifier-ess}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
: "${TASKS:?Set TASKS}"
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASKS")
read -r RUN_DIR TASK GEN ARGS <<< "$LINE"
echo "task $SLURM_ARRAY_TASK_ID: $LINE"
python -u -m language_model.tinystory_v2.engaging.probe_fork run --out "${RUN_DIR/#\~/$HOME}" --task "$TASK" \
  --generation "$GEN" $ARGS
