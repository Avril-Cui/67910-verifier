#!/bin/bash
# probe_fork ensemble on one GPU: RUN_DIR TASK GENERATION LABEL NAMES... passed as arguments.
#SBATCH --job-name=ess-ens
#SBATCH --account=mit_general
#SBATCH --partition=mit_normal_gpu
#SBATCH --gpus=l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/home/joyzhuo/logs/ess_ens_%j.log
set -euo pipefail
module load miniforge
source activate recursive-lm
cd "${CODE:-$HOME/67910-verifier-ess}"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4
RUN_DIR=$1 TASK=$2 GEN=$3 LABEL=$4; shift 4
python -u -m language_model.tinystory_v2.engaging.probe_fork ensemble --out "$RUN_DIR" --task "$TASK" \
  --generation "$GEN" --label "$LABEL" --names "$@"
