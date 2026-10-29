#!/bin/bash
#SBATCH --job-name=lm-followup
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
set -euo pipefail
module load miniforge
source activate recursive-lm
cd "${LM_FOLLOWUP_CODE:?Missing frozen code directory}"
python language_model/engaging/overnight/workflow.py advance \
  --state "${LM_FOLLOWUP_STATE:?Missing workflow state}"
