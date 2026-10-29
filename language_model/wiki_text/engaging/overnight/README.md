# Follow-up: extend lambda CV, then evaluate through generation 12

Leave the current array **27072799** running. Upload only this nested `overnight/`
folder, not the full `language_model/` directory. These tools do not modify the
top-level Python files included in the running experiment's source hash.

The setup queues a small CPU controller behind the existing array. It takes a
frozen snapshot of the exact training code and uses it for subsequent jobs:

1. Wait for the current 12 CV trajectories (lambda 0.5, 1, 3, 5) to finish.
2. Run only the six additional CV trajectories: lambda 10 and 15 × three folds,
   through generation 5. Existing CV results are reused, not retrained.
3. Compare all six strengths by mean generation-5 validation NLL across the
   matching folds, validating each source against its original config/signature.
4. Freeze the winner and run baseline, selected KL, and fresh-only through
   generation 12, using five new seeds: 15 final trajectories.
5. Save the CV comparison, final test figure, selection, and score summaries.

The final stage has 13 plotted points, generation 0 through 12. Training still
resets to pretrained OPT at every generation, with five passes and an 80/20 mixed
batch. Selection remains at generation 5. Larger strengths are not guaranteed to
win; the winner is best among the six tested values, not a global optimum.

All GPU work uses `mit_normal_gpu`, account `mit_general`, and at most two GPU
tasks simultaneously. The controller waits for a whole array to end before
advancing. Incomplete trajectories are resumed from checkpoints, with at most
three follow-up allocations per phase. Persistent failures stop the chain and
record an error instead of proceeding with missing results.

This continues without an open terminal, but no completion time is guaranteed.
The six extra CV runs and fifteen final runs may extend beyond one night.

## Before sleeping

In a **Mac terminal**, upload only the new tools:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av --exclude='__pycache__/' language_model/wiki_text/engaging/overnight/ avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/wiki_text/engaging/overnight/
```

In your existing **Engaging SSH terminal**:

```bash
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
export HF_HOME="$HOME/orcd/scratch/huggingface"
export TOKENIZERS_PARALLELISM=false
export LM_NIGHT="$HOME/orcd/pool/recursive-lm/overnight-cv5-final12"

python language_model/wiki_text/engaging/overnight/tests.py -v
```

These six tests use synthetic fixtures and mocked Slurm submissions. They do
not train models or submit jobs. Continue only if they pass. Then run setup once:

```bash
python language_model/wiki_text/engaging/overnight/workflow.py setup \
  --base-config language_model/wiki_text/config_reset_cv5.json \
  --base-out "$HOME/orcd/pool/recursive-lm/reset-pretrained-5epochs-cv5-final10" \
  --data "$HOME/orcd/pool/recursive-lm/data" \
  --out "$LM_NIGHT" \
  --after 27072799
```

Setup checks the existing plan/source signatures and enough prepared data for
12 final updates (26,000 reserved real candidate rows per final trajectory).
It then prints `Submitted controller job ...` and `Workflow ready: ...`.
The controller should initially show `PD (Dependency)` while array 27072799 runs:

```bash
squeue -u "$USER"
python "$LM_NIGHT/code/language_model/wiki_text/engaging/overnight/workflow.py" status --state "$LM_NIGHT/workflow.json"
```

When you see the submitted controller in the queue and a ready workflow, you can
disconnect. Do not cancel array 27072799, submit the new CV/final arrays manually,
overwrite running source files, or edit the frozen snapshot. Repeating setup
does not duplicate a queued/running controller. Existing checkpoints stay where
they are; new results are isolated under `LM_NIGHT`.

## Check after reconnecting

After reconnecting, activate the same environment and set:

```bash
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
export LM_NIGHT="$HOME/orcd/pool/recursive-lm/overnight-cv5-final12"
squeue -u "$USER"
python "$LM_NIGHT/code/language_model/wiki_text/engaging/overnight/workflow.py" status --state "$LM_NIGHT/workflow.json"
```

Status reports completed counts for the original CV (12), extra CV (6), and final
evaluation (15). `selection.json` appears after all 18 CV runs finish. Files are:

- `$LM_NIGHT/selection.json`: all six candidates' fold scores and selected lambda.
- `$LM_NIGHT/cv_comparison.png`: five-update CV curves for all six candidates.
- `$LM_NIGHT/final/comparison.png`: twelve-update final test comparison, ±1 SE.
- `$LM_NIGHT/final/summary.json`: final scores and paired differences.
- `$LM_NIGHT/FINISHED.json`: written only after final evaluation and plotting succeed.
- `$LM_NIGHT/logs/`: controller and follow-up GPU logs.
- `$LM_NIGHT/workflow.json`: submitted job IDs, retry counts, status, and any error.

If status is `failed`, inspect the error and logs before restarting anything.
It does not silently select from incomplete folds or treat a paused trajectory
as complete. Infrastructure failures may still require manual attention.

## Download the PNG when complete

From your **Mac terminal**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports writeup/language_model_overnight12
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/overnight-cv5-final12/final/comparison.png reports/language_model_overnight12.png
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/overnight-cv5-final12/final/summary.json writeup/language_model_overnight12/summary.json
open reports/language_model_overnight12.png
```

The five-update selection is exploratory tuning; the twelve-update test scores
evaluate the fixed choice on reserved training articles and new seeds. No test
score selects lambda. If 15 wins, report it as the best tested value at the edge
of the grid rather than automatically expanding the search during the night.
