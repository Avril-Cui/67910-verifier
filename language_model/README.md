# OPT-125M: fixed KL anchoring on WikiText-103

This experiment tests fixed anchoring over **8 recursive updates after generation 0**.
It does not test growing anchoring or claim asymptotic scaling guarantees.
Nothing downloads or trains until you run the commands below.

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
ssh YOUR_KERBEROS@orcd-login.mit.edu
mkdir -p ~/67910-verifier/language_model
exit
```

On your Mac, open a terminal and run:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av language_model/ YOUR_KERBEROS@orcd-login.mit.edu:~/67910-verifier/language_model/
ssh YOUR_KERBEROS@orcd-login.mit.edu
cd ~/67910-verifier
```

The quoted `/Users/xiaokeai/.../67910-verifier` path is your local project on your
Mac. `~/67910-verifier` is the separate copy on Engaging. After `ssh`, the `cd`
command and all setup and job-submission commands below run on Engaging, until
the final download step. Replace `YOUR_KERBEROS` with your MIT username.

No passwords or tokens belong in the code. Standard MIT-wide partitions are used;
access to a research group's private partition is not assumed.

## 2. Create the environment

Run on the Engaging login node:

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

Set these paths in each shell from which you submit jobs:

```bash
export LM_DATA="$HOME/orcd/pool/recursive-lm/data"
export LM_OUT="$HOME/orcd/pool/recursive-lm/fixed-kl-8gen"
export HF_HOME="$HOME/orcd/scratch/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LM_OUT" "$HF_HOME" logs
```

Use pool storage for datasets/results and scratch for disposable downloads.
Save your final results outside scratch. Keep enough space for approximately
250 GB of model checkpoints, temporary optimizer states, and downloaded data.
Actual usage depends on how many completed trajectories you retain.

## 3. Prepare the dataset and pretrained checkpoint

```bash
sbatch language_model/engaging/prepare.sbatch
squeue -u "$USER"
```

Wait for `logs/prepare-JOBID.out` to report completion and for
`$LM_DATA/manifest.json` to exist. This CPU job downloads OPT and WikiText, resolves
and records immutable revisions, tokenizes articles and saves the splits. No
training happens. OPT and WikiText do not require a gated-model approval.
If compute-node downloads are unavailable, ask ORCD about approved network access;
do not run full tokenization on the login node.

A successful preparation is immutable: rerunning preparation on that directory
refuses to overwrite it. A failed preparation without a manifest can be rerun.

## 4. Create and submit the CV jobs

```bash
python -m language_model.experiment plan --out "$LM_OUT"
export LM_TASKS="$LM_OUT/cv_tasks.json"
sbatch --array=0,15%2 language_model/engaging/run.sbatch
```

This first allocation runs two calibration trajectories (lambda 0 and lambda 1,
fold 0). Inspect their logs and GPU memory before submitting the remaining jobs:

```bash
sbatch --array=0-29%2 language_model/engaging/run.sbatch
```

Completed tasks are skipped, and unfinished tasks resume. `%2` limits the array
to two concurrent single-GPU jobs; adjust if your allocation requires a lower limit.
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
sbatch --array=7 language_model/engaging/run.sbatch
```

Resubmitting the whole array also works: completed tasks exit immediately.
Do not edit code/configuration between resumptions. The run signature rejects
changed inputs. Generation checkpoints are saved before evaluation and marked
complete only after the held-out score has been written.

## 5. Select lambda, then run the final comparison

After all 30 CV tasks have finished:

```bash
python -m language_model.experiment select --out "$LM_OUT"
cat "$LM_OUT/selection.json"
export LM_TASKS="$LM_OUT/test_tasks.json"
sbatch --array=0-14%2 language_model/engaging/run.sbatch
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
scp YOUR_KERBEROS@orcd-login.mit.edu:/FULL/REMOTE/RESULT/PATH/comparison.png reports/language_model_fixed_kl.png
scp YOUR_KERBEROS@orcd-login.mit.edu:/FULL/REMOTE/RESULT/PATH/summary.json reports/language_model_fixed_kl.json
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
