# OPT-125M: fixed KL anchoring on WikiText-103

This folder preserves the previous WikiText experiment. The completed run used
five-update CV over six lambda candidates, selected lambda 15, and evaluated
**12 updates with five paired seeds**. Its final figure is
`reports/language_model_12gen_final.png`; its summaries are in
`reports/language_model_overnight12_summary.json`. The active experiment is now
[TinyStories from scratch](../tinystory/README.md).

The recipes below document earlier WikiText pilot/CV configurations. They are
retained for reproducibility and should not be followed to start TinyStories.
Historical direct Python source files remain byte-identical to the completed run.

## Historical experiment: five-update CV, ten-update final evaluation

Follow **[CV5_FINAL10.md](CV5_FINAL10.md)** for the current experiment:
lambda 0.5, 1, 3, and 5, evaluated over five updates and three folds (12 CV tasks).
Then use ten updates and five new seeds to compare baseline, selected KL, and fresh-only.
Each fit resets to the original pretrained OPT weights and uses five passes.
It reuses prepared data and writes to `reset-pretrained-5epochs-cv5-final10`.
CV plots show generations 0–5; final plots show generations 0–10.

The longer six-lambda CV plan in **[CV10.md](CV10.md)** has been superseded.
Cancel its array `27071546` before uploading new code; do not resume that task list.

The earlier two-run, eight-update reset experiment is documented in
**[RESET_PILOT.md](RESET_PILOT.md)**. Keep those results separately.

## Earlier experiment: eight-update warm-start workflow

The warm-start pilots completed as array `27051461`. For the new experiment,
use the CV5_FINAL10 guide above.

The rest of this README documents the original warm-start configuration
`config.json` and its full CV workflow. Keep its completed outputs as the earlier
experiment. Code changes invalidate old task-list hashes; do not submit or resume
the old task list using updated code. The standalone pilot plotter can still read
and plot those completed outputs.

All submission examples use your verified Slurm account `mit_general`.
`sbatch` accepting a job means it was submitted, not completed successfully.

## Protocol

- Model: pretrained `facebook/opt-125m`, full-parameter continued training.
- Dataset: `Salesforce/wikitext`, `wikitext-103-raw-v1`.
- Each dataset has 2,000 sequences, each with 512 predicted tokens (1,024,000 tokens).
- Generation 0 uses 2,000 real sequences. Each mixed update uses 400 new real
  sequences plus 1,600 samples from that method's own previous model.
- Sampling starts at BOS, uses temperature 1 and the full vocabulary, and generates
  exactly 512 tokens. EOS is an ordinary sampled token within these fixed windows.
- Real sequences are nonoverlapping chunks within articles. Incomplete article
  tails are dropped. Each chunk has its own BOS; chunks never cross articles.
- The learner sees no provenance or real fraction. Only the simulator allocates rows.
- Mixed learners warm-start from their previous checkpoint. The teacher is frozen.
  Dropout and weight decay are disabled for all methods. AdamW state resets each
  generation. Initial fitting uses 2 passes; subsequent fitting uses 1 pass.
- **Fresh-only is the memoryless reference used in the earlier experiments:** it
  starts from the same original pretrained OPT checkpoint at every round and fits
  2,000 new real sequences. It is not fresh-only continual learning and receives
  more real data than mixed methods. Its pretrained knowledge is shared with the
  other methods; there is no claim of training from scratch.
- The frozen-initialization curve reuses the generation-0 evaluation, without training.

The objective is mean token cross-entropy plus `lambda * KL(teacher || student)`.
KL uses the full vocabulary on the same prefixes and prediction positions as CE.
No clean-label verifier, selection filter, or test-based tuning is used.
Reported token budgets count unique current data; repeated passes and the teacher
forward pass are extra computation, not additional independent observations.

## Cross-validation

Thirty percent of training articles form a calibration pool, partitioned into
three article-level folds. Each candidate trains on two folds and is evaluated
on the third. The remaining 70% of training articles are reserved for final runs.
Article assignment is stable; duplicate article texts across official splits are
removed before folding. Final training never uses calibration articles.

The default fixed-lambda grid is:

```
0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100
```

These are 30 CV trajectories (10 candidates × 3 folds). Every trajectory includes
initial fitting and all 8 recursive updates. Candidates share initialization,
fresh rows, and seeds within a fold, but generate their own future synthetic text.
The selected value minimizes mean held-out fold cross-entropy at generation 8.
The fold score uses 512 fixed held-out sequences per fold for all candidates.
This chooses the best tested value, not an optimum over all positive real numbers.
If 100 wins, widen the grid before final evaluation. If 0 wins, anchoring has not
improved CV performance; this outcome is retained rather than hidden.

Final evaluation uses 5 new trajectory seeds, the reserved training pool, and
512 fixed sequences from the official test split: 15 jobs for unregularized,
selected fixed KL, and fresh-only. The official validation split is prepared but
unused; it remains available for a separate future protocol. Paired final NLL
comparisons are reported across seeds. The pretrained checkpoint may already have
seen overlapping web text; this is an evaluation conditional on pretraining.

Edit `config.json` before preparing the task list. Changing the data split or
sequence length requires a new preparation directory. Changing code or training
settings requires a new run directory and task list. Do not retune on test results.

## 1. Connect to Engaging

Activate your account at https://orcd-ood.mit.edu using MIT Kerberos/Duo, then:

```bash
ssh avrilcui@orcd-login.mit.edu
mkdir -p ~/67910-verifier/language_model
exit
```

On your Mac, open a terminal and run:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av language_model/ avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/
```

Wait for the upload to finish successfully. Then connect:

```bash
ssh avrilcui@orcd-login.mit.edu
cd ~/67910-verifier
ls language_model/requirements.txt
```

The quoted `/Users/xiaokeai/.../67910-verifier` path is your local project on your
Mac. `~/67910-verifier` is the separate copy on Engaging. After `ssh`, the `cd`
command and all setup and job-submission commands below run on Engaging, until
the final download step. These instructions use your MIT username `avrilcui`.
If the upload fails or the requirements file is missing, fix the upload before
installing dependencies. A command run from the cluster home directory `~` will
not find the project: first run `cd ~/67910-verifier`.

No passwords or tokens belong in the code. Standard MIT-wide partitions are used;
access to a research group's private partition is not assumed.

## 2. Create the environment

First-time installation only, on the Engaging login node from `~/67910-verifier`:

```bash
module load miniforge
mamba create -n recursive-lm python=3.11 -y
source activate recursive-lm
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r language_model/requirements.txt
python -m unittest language_model.tests -v
mkdir -p logs
```

These tests check article separation, pairing, KL gradients and validation
selection. They do not train a model or download data. Do not run `conda init`.
The CUDA wheel is for Engaging Linux GPU nodes, not your Mac. `torch.cuda.is_available()`
may be false on a login node; check it inside a GPU allocation.

On later logins, skip environment creation and package installation. Run
`cd ~/67910-verifier`, `module load miniforge`, and
`source activate recursive-lm` instead.

Set these paths in **each Engaging shell** from which you submit jobs. You can
paste this block unchanged; `$HOME` refers to your cluster home, not your Mac:

```bash
export LM_DATA="$HOME/orcd/pool/recursive-lm/data"
export LM_OUT="$HOME/orcd/pool/recursive-lm/fixed-kl-8gen"
export HF_HOME="$HOME/orcd/scratch/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LM_DATA" "$LM_OUT" "$HF_HOME" logs
```

Use pool storage for datasets/results and scratch for disposable downloads.
Save your final results outside scratch. Keep enough space for approximately
250 GB of model checkpoints, temporary optimizer states, and downloaded data.
Actual usage depends on how many completed trajectories you retain.

## 3. Prepare the dataset and pretrained checkpoint

This step must finish successfully **before any GPU training jobs are submitted**.
If a preparation job is already pending or running, monitor it rather than
submitting another preparation to the same directory.

```bash
sbatch --account=mit_general language_model/wiki_text/engaging/prepare.sbatch
squeue -u "$USER"
```

The submission prints a job ID. Replace `PREP_JOB_ID` below with that number:

```bash
tail -n 60 logs/prepare-PREP_JOB_ID.out
sacct -j PREP_JOB_ID --format=JobID,State,ExitCode,Elapsed
```

The log may not exist until the job starts. Check again after it starts. Wait for
the preparation job to show `COMPLETED` with exit code `0:0` and the log to end
with `Prepared ... training sequences in ...`. If it shows `FAILED` or a Python
traceback, resolve that error before moving on. An empty `squeue` does **not**
mean success: finished and failed jobs both disappear from the queue.

This CPU job downloads OPT and WikiText, resolves
and records immutable revisions, tokenizes articles and saves the splits. No
training happens. OPT and WikiText do not require a gated-model approval.
If compute-node downloads are unavailable, ask ORCD about approved network access;
do not run full tokenization on the login node.

A successful preparation is immutable: rerunning preparation on that directory
refuses to overwrite it. A failed preparation without a manifest can be rerun.

Before continuing, validate the manifest in the exact directory training will use:

```bash
echo "$LM_DATA"
python -m json.tool "$LM_DATA/manifest.json" > /dev/null && echo "Prepared-data manifest found and valid"
ls "$LM_DATA/model/config.json" "$LM_DATA/train.npy" "$LM_DATA/groups.npy" "$LM_DATA/test.npy"
```

Continue only if the validation prints its success message and `ls` finds all
four files. A missing manifest means preparation has not completed at this path.
Do not create a manifest manually or resubmit GPU jobs to fix missing data.

## 4. Create and submit the CV jobs

### 4A. Run and verify two pilots

If `cv_tasks.json` was already created with the current code/configuration, keep
it. Otherwise create it once:

```bash
python -m language_model.experiment plan --out "$LM_OUT"
```

Then submit the pilots. The `test` checks prevent submission if preparation or
the task list is missing:

```bash
export LM_TASKS="$LM_OUT/cv_tasks.json"
test -s "$LM_DATA/manifest.json" && test -s "$LM_TASKS" && sbatch --account=mit_general --array=0,15%2 language_model/wiki_text/engaging/run.sbatch
```

If nothing is printed, one of those files is missing: return to Step 3 or create
the task list. If submitted, note the new array job ID. Replace `PILOT_JOB_ID`
below with that number; do not keep using the old failed array's ID:

```bash
squeue -u "$USER"
tail -n 60 logs/lm-PILOT_JOB_ID_0.out
tail -n 60 logs/lm-PILOT_JOB_ID_15.out
sacct -j PILOT_JOB_ID --format=JobID,State,ExitCode,Elapsed
```

`PD` means waiting; `R` means running. The logs may not exist while pending.
`FAILED` or `NonZeroExitCode` requires reading the log, not submitting more jobs.
Exit code `75` means the trajectory needs another allocation (see below).

These two pilots are complete eight-update CV trajectories: index 0 is lambda 0,
fold 0; index 15 is lambda 1, fold 0. They are not short smoke tests.
Wait for both to finish successfully. Their logs should end with `Complete: ...`,
and these files must exist:

```bash
ls "$LM_OUT/cv_f0_l00/done.json" "$LM_OUT/cv_f0_l05/done.json"
```

### Plot the completed pilots (optional)

This standalone plotter lives under `engaging/`, outside the Python files hashed
as training inputs. Uploading it does not invalidate the existing task list or
run signatures. To add it to an existing cluster checkout, run on your **Mac**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av language_model/wiki_text/engaging/plot_pilots.py avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/wiki_text/engaging/
```

Then run in your activated **Engaging terminal**, from `~/67910-verifier`:

```bash
python language_model/wiki_text/engaging/plot_pilots.py --out "$LM_OUT"
```

The default comparison is fold 0, lambda 0 versus lambda 1. It writes
`$LM_OUT/pilot_fold0_lambda1.png` with validation cross-entropy and perplexity.
These are single-fold pilot scores, not final test scores, and have no error bars.
The final selected lambda may differ after the other CV tasks finish.

With the default `LM_OUT`, download the PNG from your **Mac terminal**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/fixed-kl-8gen/pilot_fold0_lambda1.png reports/language_model_pilots.png
```

If you changed `LM_OUT`, use its actual remote path in the `scp` command.

### 4B. Submit the remaining 28 CV trajectories

Only after both pilots have finished and no CV jobs are still running, submit:

```bash
export LM_TASKS="$LM_OUT/cv_tasks.json"
test -s "$LM_DATA/manifest.json" && test -s "$LM_OUT/cv_f0_l00/done.json" && test -s "$LM_OUT/cv_f0_l05/done.json" && sbatch --account=mit_general --array=1-14,16-29%2 language_model/wiki_text/engaging/run.sbatch
```

This excludes the two completed pilots. The earlier `--array=0-29%2` command
would submit all 30 indices, including the pilots; completed trajectories are
skipped by the runner, but the remaining-only command makes this stage clearer.
`%2` limits the array to two concurrent single-GPU jobs; adjust if your allocation
requires a lower limit. These index ranges assume the default, unchanged config.
The scripts request one L40S, four CPU cores, 32 GB CPU memory, and six hours.
A second frozen OPT copy is held on the GPU for KL; only the student has gradients.

Use `squeue -u "$USER"` to monitor jobs and `tail -f logs/lm-JOBID_TASKID.out`
to read progress. Runtime has not been benchmarked; eight generations may require
multiple allocations. Do not launch a duplicate of a currently running task.

### Resume after a time limit or interruption

Each run saves partial sampling progress and a training checkpoint every 20
optimizer steps. It also stops deliberately before six hours, saves progress,
and exits with code **75**. This is resumable, not a completed experiment.

After the previous job has ended, resubmit its array index:

```bash
sbatch --account=mit_general --array=7 language_model/wiki_text/engaging/run.sbatch
```

Before resubmitting, ensure `LM_TASKS` still points to the correct CV or final
task list. Index 7 is only an example: use the index that needs resuming.
Resubmitting the whole array also works after all previous array jobs have ended:
completed tasks exit immediately.
Do not edit code/configuration between resumptions. The run signature rejects
changed inputs. Generation checkpoints are saved before evaluation and marked
complete only after the held-out score has been written.

## 5. Select lambda, then run the final comparison

After all 30 CV trajectories have `done.json` files (a job ending is not enough):

```bash
python -m language_model.experiment select --out "$LM_OUT"
cat "$LM_OUT/selection.json"
export LM_TASKS="$LM_OUT/test_tasks.json"
```

Continue only if selection succeeds and creates `test_tasks.json`. Then:

```bash
test -s "$LM_DATA/manifest.json" && test -s "$LM_TASKS" && sbatch --account=mit_general --array=0-14%2 language_model/wiki_text/engaging/run.sbatch
```

Selection refuses incomplete folds. It writes the complete CV scores and creates
15 final tasks. Final runs evaluate the official test set but never use its scores
to update parameters or select lambda. Resume incomplete final tasks as above.

After all final jobs finish:

```bash
python -m language_model.experiment plot --out "$LM_OUT"
```

Outputs are `comparison.png` and `summary.json` in `$LM_OUT`, alongside the CV
selection, individual curves and checkpoint metadata. Curves show mean ±1 SE
across independent final trajectories; the JSON includes the paired proposed-minus-
unregularized final-loss difference. The top-level reports folder can hold the
finished figure after you download it.

On Engaging, run `echo "$LM_OUT"` to obtain the full remote results path. Then,
in a terminal on your Mac, substitute that path below:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports
scp avrilcui@orcd-login.mit.edu:/FULL/REMOTE/RESULT/PATH/comparison.png reports/language_model_fixed_kl.png
scp avrilcui@orcd-login.mit.edu:/FULL/REMOTE/RESULT/PATH/summary.json reports/language_model_fixed_kl.json
```

## Files

- `prepare.py`: download, article splits, tokenization.
- `model.py`: KL loss, training, evaluation, sampling.
- `run.py`: one resumable recursive trajectory.
- `experiment.py`: CV task list, lambda selection, final plots.
- `common.py`: configuration and data allocation.
- `engaging/*.sbatch`: CPU preparation and GPU array jobs.

## References

- https://orcd-docs.mit.edu/getting-started/
- https://orcd-docs.mit.edu/software/python/
- https://orcd-docs.mit.edu/running-jobs/requesting-resources/
- https://orcd-docs.mit.edu/running-jobs/overview/
- https://huggingface.co/facebook/opt-125m
- https://huggingface.co/datasets/Salesforce/wikitext
