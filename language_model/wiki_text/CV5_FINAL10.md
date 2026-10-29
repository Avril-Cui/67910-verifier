# Five-update CV, ten-update final evaluation

The current experiment selects among lambda **0.5, 1, 3, and 5**. Each candidate
has three article-level folds and five recursive updates after generation 0:
**12 CV trajectories**, each with six evaluated generations (0–5).

Choose the lowest mean validation NLL at generation 5. Freeze that lambda, then
evaluate it over ten updates on five new trajectory seeds, alongside baseline
and fresh-only (15 final trajectories). Final figures show generations 0–10.
The five-update winner is not guaranteed to be the ten-update winner; report
the selection horizon explicitly and do not retune using final test results.

Everything else stays fixed: reset to Meta's original pretrained OPT-125M weights
each generation, 2,000 sequences per fit, 80% synthetic / 20% fresh rows in mixed
updates, five training passes, learning rate 2e-5, temperature-1 sampling. This is
not random initialization. The grid has no lambda 0 candidate; baseline is run
separately in final evaluation. Selection is best among the four tested strengths.

## 1. Cancel the old array on Engaging

In your existing **Engaging terminal**:

```bash
scancel 27071546
squeue -u "$USER"
```

The old running tasks may show `CG` while cleaning up. Wait until that array is
gone before uploading code. Existing checkpoints and results are retained, but
this revised experiment uses its own directory and does not resume those tasks.

## 2. Upload from your Mac

In a **Mac terminal**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av language_model/ avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/
```

## 3. Configure your Engaging session

Back in the **Engaging terminal**:

```bash
cd ~/67910-verifier
module load miniforge
source activate recursive-lm

export LM_DATA="$HOME/orcd/pool/recursive-lm/data"
export LM_OUT="$HOME/orcd/pool/recursive-lm/reset-pretrained-5epochs-cv5-final10"
export LM_CONFIG="language_model/wiki_text/config_reset_cv5.json"
export LM_TASKS="$LM_OUT/cv_tasks.json"
export HF_HOME="$HOME/orcd/scratch/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LM_OUT" "$HF_HOME" logs

python -m unittest language_model.tests -v
```

Continue only if tests pass. There is no environment reinstall or dataset
preparation. Repeat the exports after reconnecting; the new config and output
paths are essential for preserving the old results and using the shorter CV.

## 4. Validate data, plan, and submit the 12 CV tasks

```bash
python -m language_model.experiment plan --config "$LM_CONFIG" --data "$LM_DATA" --out "$LM_OUT"
```

This checks five-update CV pools (12,000 real candidate rows per training fold)
and the ten-update final pool (22,000 rows). Continue only if it succeeds and prints
`12 CV tasks: array indices 0-11`. Then submit once:

```bash
sbatch --account=mit_general --array=0-11%2 language_model/wiki_text/engaging/run.sbatch
```

| Array indices | Lambda | Folds |
|---|---|---|
| 0–2 | 0.5 | 0, 1, 2 |
| 3–5 | 1 | 0, 1, 2 |
| 6–8 | 3 | 0, 1, 2 |
| 9–11 | 5 | 0, 1, 2 |

In this CV array, index 0 is lambda 0.5, not the baseline. Two tasks may run
simultaneously on the normal GPU partition. The prior plan had 198 total model
fits (18 × 11); this plan has 72 (12 × 6), with the same passes per fit. Runtime
also depends on sampling, GPU scheduling, and checkpoint overhead.

## 5. Monitor and resume if needed

```bash
squeue -u "$USER"
python -m language_model.experiment status --config "$LM_CONFIG" --out "$LM_OUT"
```

CV logs now count `generation 0/5` through `generation 5/5`. The completed-run
validator requires six CV scores and eleven final test scores, so a short CV
trajectory cannot be mistaken for a completed final trajectory.

To inspect an individual log, replace `JOB_ID` with the new submission number:

```bash
tail -n 40 logs/lm-JOB_ID_0.out
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
```

`PD` means pending; `R` means running. A task is complete only when its `done.json`
exists and validates. Exit code 75 is a resumable pause. For any other failure,
inspect the log before resubmitting. After the old job ends, resubmit the unfinished
index with the same exported variables and code, for example:

```bash
export LM_TASKS="$LM_OUT/cv_tasks.json"
sbatch --account=mit_general --array=7 language_model/wiki_text/engaging/run.sbatch
```

Do not submit duplicate tasks, reuse the canceled task list, or edit code during runs.

## 6. Select lambda and plot the four CV candidates

After status reports `12/12 trajectories complete`:

```bash
python -m language_model.experiment select --config "$LM_CONFIG" --out "$LM_OUT"
cat "$LM_OUT/selection.json"
python -m language_model.experiment plot-cv --config "$LM_CONFIG" --out "$LM_OUT"
```

Selection requires all 12 compatible runs. `selection.json` records generation 5
as the criterion and generation 10 as the final horizon. `test_tasks.json` lists
the 15 final trajectories. `cv_comparison.png` shows all four mean validation
curves through generation 5, with the winner highlighted. The overlapping CV
folds are not independent replications, so this plot has no uncertainty bands.

To download the CV diagnostic, in a **Mac terminal**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/reset-pretrained-5epochs-cv5-final10/cv_comparison.png reports/language_model_cv5_validation.png
open reports/language_model_cv5_validation.png
```

## 7. Run the ten-update final comparison on Engaging

After reviewing selection:

```bash
export LM_TASKS="$LM_OUT/test_tasks.json"
sbatch --account=mit_general --array=0-14%2 language_model/wiki_text/engaging/run.sbatch
```

These runs reset and fit from generation 0, use reserved training articles and
five new seeds, and evaluate on the official test set. Each goes to generation 10.
They compare the chosen lambda, unregularized baseline (lambda 0), and fresh-only.
The selected lambda remains fixed; test scores do not select it.

```bash
python -m language_model.experiment status --stage test --config "$LM_CONFIG" --out "$LM_OUT"
```

After all 15 trajectories complete:

```bash
python -m language_model.experiment plot --config "$LM_CONFIG" --out "$LM_OUT"
```

The final PNG shows test cross-entropy and perplexity for baseline, selected KL,
fresh-only, and frozen generation 0, with ±1 SE across five trajectory seeds.
`summary.json` records both the five-update selection and ten-update evaluation.

## 8. Download the final PNG to your Mac

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports writeup/language_model_cv5_final10
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/reset-pretrained-5epochs-cv5-final10/comparison.png reports/language_model_cv5_final10_best.png
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/reset-pretrained-5epochs-cv5-final10/summary.json writeup/language_model_cv5_final10/summary.json
open reports/language_model_cv5_final10_best.png
```

Old PNGs remain available for comparison. Planning, status, selection, and plotting
do not train models. Training starts only when you submit the corresponding jobs.
