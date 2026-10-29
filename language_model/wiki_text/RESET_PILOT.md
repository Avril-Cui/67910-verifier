# Reset-to-pretrained pilot: baseline versus constant KL

Every generation starts fitting from the downloaded `facebook/opt-125m` weights,
not the previous generation's weights or the fitted generation-0 checkpoint.
The previous generation still generates the synthetic rows. With lambda 1, its
frozen snapshot also defines the KL anchor. This is one recursively trained lineage.

Both runs use generation 0 plus eight recursive updates, 2,000 sequences per fit,
400 fresh plus 1,600 synthetic sequences per update, and five training passes at
every generation. The learning rate remains 2e-5. Generation 0 uses real data only
and no KL. All other data and evaluation settings match the earlier pilot.
Five passes are a finite training budget, not a convergence guarantee. Because
both initialization and pass count change, this comparison against the old pilot
does not isolate initialization alone. Compare baseline and KL within this pilot.

## 1. Upload updated code from your Mac

First ensure the earlier jobs have ended (`squeue -u "$USER"` on Engaging).
Then, in a **Mac terminal**:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
rsync -av language_model/ avrilcui@orcd-login.mit.edu:~/67910-verifier/language_model/
```

This uploads code only. Existing datasets, checkpoints, and reports remain in
their separate storage directories. The old completed pilot can still be plotted,
but its original task list cannot be resumed with the changed source code.

## 2. Set up your existing Engaging session

Run in your **Engaging SSH terminal**:

```bash
cd ~/67910-verifier
module load miniforge
source activate recursive-lm

export LM_DATA="$HOME/orcd/pool/recursive-lm/data"
export LM_OUT="$HOME/orcd/pool/recursive-lm/reset-pretrained-5epochs-pilot"
export LM_CONFIG="language_model/wiki_text/config_reset.json"
export LM_TASKS="$LM_OUT/cv_tasks.json"
export HF_HOME="$HOME/orcd/scratch/huggingface"
export TOKENIZERS_PARALLELISM=false
mkdir -p "$LM_OUT" "$HF_HOME" logs

ls -lh "$LM_DATA/manifest.json" "$LM_DATA/model/config.json"
python -m unittest language_model.tests -v
```

Continue only if the files exist and all tests pass. Reuse the existing data:
no environment reinstall, dataset preparation, or model download is needed.
Repeat this environment-variable block after reconnecting before submitting or
resuming jobs. `LM_CONFIG` is essential: the default config is the old warm start.

## 3. Create exactly two tasks and submit once

On **Engaging**:

```bash
python -m language_model.experiment pilot --config "$LM_CONFIG" --out "$LM_OUT"
```

Expected mapping:

| Array index | Run directory | Method |
|---|---|---|
| 0 | `cv_f0_l00` | Unregularized baseline, lambda 0 |
| 1 | `cv_f0_l01` | Previous-generation KL anchoring, lambda 1 |

These are paired fold-0 validation runs, not cross-validation or final test runs.
The pilot command marks the plan as pilot-only; lambda selection refuses it.
Now submit:

```bash
sbatch --account=mit_general --array=0-1%2 language_model/wiki_text/engaging/run.sbatch
```

Record the printed array job ID. Do not use the earlier `0,15` or `0-29` ranges.
If this output directory already has a different task list, the plan command
refuses to replace it; use a new output directory for changed settings.

## 4. Monitor and confirm completion

Replace `JOB_ID` with the new array job ID:

```bash
squeue -u "$USER"
tail -n 30 logs/lm-JOB_ID_0.out
tail -n 30 logs/lm-JOB_ID_1.out
sacct -j JOB_ID --format=JobID,State,ExitCode,Elapsed
```

The logs now show each initialization checkpoint, training-step losses, sampling
progress, and validation scores. During a new fit, initialization must point to
`$LM_DATA/model` at every generation. On resumption it restores partial progress
from that generation instead of resetting the interrupted fit again.

`PD` is pending; `R` is running. Wait for `COMPLETED` and `0:0` for both tasks,
`Complete: ...` in their logs, and these files:

```bash
ls "$LM_OUT/cv_f0_l00/done.json" "$LM_OUT/cv_f0_l01/done.json"
```

For a failure, inspect the log before resubmitting. Exit code 75 means a checkpoint
was saved and the task needs another allocation. After the old job has ended,
resubmit only that index with the same exported settings, for example:

```bash
sbatch --account=mit_general --array=1 language_model/wiki_text/engaging/run.sbatch
```

The six-hour allocation is unchanged. Runtime for five-pass reset fitting has
not been benchmarked. Do not edit the code/config between resumptions or launch
duplicate jobs for the same trajectory.

## 5. Plot on Engaging, then download from your Mac

After both trajectories complete, on **Engaging**:

```bash
python language_model/wiki_text/engaging/plot_pilots.py --out "$LM_OUT"
```

The plot includes baseline, KL, and the frozen generation-0 score. It reports
validation cross-entropy and perplexity; lower is better. This is one paired seed,
so there are no uncertainty bands. Training objectives include the KL penalty;
use held-out scores, not printed training losses, to compare methods.

In a **Mac terminal**, download and open the PNG:

```bash
cd "/Users/xiaokeai/Desktop/Class Work/6.7910/Final Project/67910-verifier"
mkdir -p reports
scp avrilcui@orcd-login.mit.edu:orcd/pool/recursive-lm/reset-pretrained-5epochs-pilot/pilot_fold0_lambda1.png reports/language_model_reset_pilots.png
open reports/language_model_reset_pilots.png
```

Keep the previous `reports/language_model_pilots.png` for comparison. Decide on
replication and lambda CV after inspecting the new pilot; no full sweep is submitted
by any command in this guide.
