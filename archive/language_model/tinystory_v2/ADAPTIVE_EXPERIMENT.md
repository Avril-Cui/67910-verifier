# Evidence-adaptive anchor: Engaging experiment

For the revised paired-pilot gate after the inactive v1 result, use [ADAPTIVE_V2.md](ADAPTIVE_V2.md).
The instructions below describe the original v1 experiment.

This is a paired **generation 6 → 7 probe**, starting from the saved `wm_grow` model. It tests whether
relaxing the teacher constraint where independent training evidence favors an update improves held-out NLL.
It does not yet establish a better recursive trajectory or resolve the theory gap.

## Run from your Mac

Open a terminal in this repository and run:

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch adaptive_probe
```

The script connects to `avrilcui@orcd-login.mit.edu` (password/Duo as usual), syncs `language_model/`, runs the
CPU tests, verifies prerequisites, freezes the experiment, and submits the jobs. You do not need to separately
copy files, edit Slurm scripts, or manually wait between preparation and training.

```bash
# See queue state, completed results, gate activity, and pending arms.
bash language_model/tinystory_v2/engaging/from_mac.sh status adaptive_probe

# After status/completion, copy summaries into this repository's reports/.
bash language_model/tinystory_v2/engaging/from_mac.sh fetch adaptive_probe
```

Local results:

- `reports/tinystory_adaptive_probe_summary.md`: comparison table and gate diagnostics.
- `reports/tinystory_adaptive_probe_summary.json`: metrics, epoch histories, and per-group evidence statistics.

The first run uses seed **3100**. After checking its execution and gate activity, replicate the same settings
on the two other existing lineages:

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch adaptive_replicates
bash language_model/tinystory_v2/engaging/from_mac.sh status adaptive_replicates
bash language_model/tinystory_v2/engaging/from_mac.sh fetch adaptive_replicates
```

Replication uses seeds **3101 and 3102**, with corresponding `tinystory_adaptive_replicates_summary.*` outputs.
Keep these settings unchanged if treating those seeds as confirmation. If the first run motivates a new gate,
declare it a new exploratory configuration and use a new output directory.

## What must already exist on Engaging

The existing `recursive-lm` conda environment and pool at `$HOME/orcd/pool/recursive-lm` are reused:

| Input | Location relative to the pool |
|---|---|
| Prepared data and manifest | `tinystory-data-v1/` |
| Reference learning curve | `ts2-sweep/`, including config, tasks, and completed sweep metrics |
| Seed 3100 starting checkpoint | `ts2-warmmatch-f50/wm_grow_s3100/g06/` |
| Seed 3101 starting checkpoint | `ts2-warmmatch2-f50/wm_grow_s3101/g06/` |
| Seed 3102 starting checkpoint | `ts2-warmmatch3-f50/wm_grow_s3102/g06/` |

Each source needs `model.pt`, `optimizer.pt`, `metrics.json`, and its parent run's `config.json` and `tasks.json`.
The planner checks model, data, and reference compatibility and fails before submission if inputs are missing
or inconsistent. The seed-3100 launch only requires its own source lineage; replication requires the other two.

Outputs are separate from all existing runs:

- First probe: `$HOME/orcd/pool/recursive-lm/ts2-adaptive-probe-g6-v1/`
- Replications: `$HOME/orcd/pool/recursive-lm/ts2-adaptive-replicates-g6-v1/`

Each seed has one preparation task, followed by six final fits. The submission uses two job arrays with an
`afterok` dependency, at most two simultaneous tasks per array. Each task requests one L40S, four CPU cores,
32 GB RAM, and six hours, using the existing `mit_general` / `mit_normal_gpu` setup. Training checkpoints
before its allocation ends and requests up to eight requeues. No GPU training runs on the login node.

## Method and fixed defaults

All final arms share the same starting weights, carried Adam state (except the copy control), fresh stories,
synthetic stories, extra anchor contexts, minibatch ordering, and initial random seed. No pilot weights are
used to initialize a final fit.

- N = 10,000, fresh fraction = 0.5. The new real examples are `order[40000:45000]` in the original seed's
  permutation, disjoint from the real examples previously used by this lineage.
- There are 5,000 teacher-sampled training stories and 20,000 additional teacher-sampled anchor stories.
- Generation-7 growing strength is λ = 4.5. Main fits run 42 epochs at learning rate 1e-4, with cosine decay,
  50-step warmup, zero weight decay, and matched student/teacher dropout masks.

Preparation:

1. Divide the mixed training batch into two balanced folds **by story**, so related token positions cannot
   cross the split. No real/synthetic provenance labels are passed to pilots or gates.
2. Fit two pilots from the original teacher, each on the other fold's CE labels, for 10 fixed epochs with
   λ_pilot = 0.25λ and fresh Adam state. Both may use the shared extra teacher-generated contexts for KL.
3. Cluster a uniform sample of 32,768 causal teacher prefix representations into 16 groups using spherical
   k-means. A position's group depends on its prefix, not its target token. Clustering uses training contexts
   only; it uses neither pilot performance nor evaluation labels.
4. Score each story with the pilot that did **not** train on its labels. For each token, record
   `log p_pilot(y | prefix) − log p_teacher(y | prefix)`, with dropout off.
5. Within each group and held-out fold, compute a token-weighted mean gain μ and a story-clustered standard
   error. Require at least 64 contributing stories and 512 tokens **in each fold**. Use the smaller of the
   two `μ − 2 SE` values, clipped below at zero, as evidence e. Unsupported groups have e = 0.
6. Freeze the group's anchor multiplier: **w = 0.25 + 0.75 exp(−e / 0.02)**. Thus w stays in [0.25, 1].
   Apply these same context-group weights to training contexts and extra anchor contexts.

The weighted objective per optimizer step is

\[
\frac{\sum_{\mathrm{train}}-\log p_\theta(y\mid c)}{T_{\mathrm{train}}}
+\frac{\lambda}{T_{\mathrm{train}}+T_{\mathrm{extra}}}
\sum_{\mathrm{train+extra}}w(c)\,D_{\mathrm{KL}}(p_{\mathrm{teacher}}(\cdot\mid c)\Vert p_\theta(\cdot\mid c)).
\]

The KL sums over the **full vocabulary**. Its denominator remains the **unweighted** valid-token count;
normalizing by the sum of weights would undo much of the intended relaxation. Padding has no effect.
Weights are detached and remain fixed for the entire final fit.

The bounds are conservative evidence heuristics, **not formal simultaneous confidence guarantees**. Tokens
within a story are dependent; the code therefore uses stories as clusters. The cross-fitted pilots also share
data across folds. A pilot's improvement on this mixed batch is evidence of a useful update, not proof that
the teacher is wrong under the unknown real distribution. Held-out real NLL decides whether the idea works.

## Arms and interpretation

| Arm | Change | What the comparison tests |
|---|---|---|
| `baseline` | Original growing λ, all weights 1 | Paired baseline from exactly the same teacher and batch |
| `adaptive` | Context-group evidence weights | Proposed selective relaxation |
| `uniform` | Every valid token gets the adaptive arm's combined mean weight | Whether simply reducing overall λ is enough |
| `shuffled` | Permute adaptive weights over valid positions within each context pool | Whether evidence placement matters; preserves each pool's exact weight histogram |
| `compute` | Original λ, additional epochs | Whether extra pilot training compute explains gains |
| `copy` | Adaptive KL only, zero CE, fresh Adam, one epoch | Numerical copy stability without stale optimizer momentum |

The compute arm gets `42 + ceil(two pilots' training-context tokens / final-context tokens per epoch)` epochs.
This matches or slightly exceeds pilot-plus-final **student/teacher training-token exposure**, not full wall
time or FLOPs: feature extraction, evidence scoring, and differing padding/batch shapes are not included.
Pilot cost is shared physically across controls; include it when describing the proposed method's cost.

Use **validation NLL as the primary selection metric**, with test NLL for final reporting. Epoch counts are
fixed, with no validation-based early stopping. Gate preparation never uses validation or test labels.
The report also includes train NLL, unweighted evaluation KL to the teacher, and NLL-equivalent sample size
from the frozen reference curve. Values outside the curve are left unavailable; there is no extrapolation.

Interpret the results as follows:

- Adaptive beats baseline, uniform, and shuffled consistently across seeds: evidence supports selective
  relaxation. The compute comparison indicates whether that gain survives a larger training budget.
- Adaptive and uniform improve similarly: a weaker global anchor is a simpler explanation and intervention.
- Adaptive only improves train NLL: it has not solved the generalization problem.
- No groups relax: the gate found no sufficiently reliable cross-fitted evidence at these settings. A tie
  then does not test the benefit of selective relaxation; inspect group means, support, and uncertainty.
- Copy shows material drift: inspect numerical stability before drawing conclusions about the adaptive arm.
  Fresh moments and matched masks make the copy objective stationary mathematically; floating-point gradients
  and Adam can still produce tiny movement. This arm deliberately does not test carried-momentum drift.

Do not claim that a one-generation win closes the theory gap. A successful probe motivates a subsequent
multi-generation experiment that recomputes evidence at every generation, with the same controls.

## Resume, inspect, or change settings

```bash
# Cancel only this experiment's recorded jobs; keep all saved work.
bash language_model/tinystory_v2/engaging/from_mac.sh cancel adaptive_probe

# Continue incomplete tasks using the original frozen code and plan.
bash language_model/tinystory_v2/engaging/from_mac.sh resume adaptive_probe
```

The same commands accept `adaptive_replicates`. Submission refuses to duplicate a still-active job. If a
preparation job fails and the final array remains pending with `DependencyNeverSatisfied`, cancel the run's
remaining jobs and resume after addressing the failure. Resume skips completed fits and restores interrupted
pilots/final fits from their saved model, optimizer, RNG, and step. Interrupted feature extraction or scoring
restarts that phase deterministically.

On Engaging, logs are `OUT/logs/adaptive-*.out`. Useful detailed files:

- `OUT/plan.json`: frozen configuration, source checkpoint hashes, data signature, reference curve, task list.
- `OUT/code/`: frozen code used by every submitted and resumed task.
- `OUT/s3100/prepare/gate.json`: weights, fold-level evidence, support, and compute accounting.
- `OUT/s3100/prepare/pilot{0,1}/done.json`: training/held-out story indices and pilot histories.
- `OUT/s3100/ARM/metrics.json`: final NLLs, teacher KLs, learning curves, and exposure counts.

To change settings, edit `config_adaptive_probe.json` **before its first launch**. After a plan exists, keep
it immutable. For a different experiment, copy the config and use a different `--out` through the Python CLI
(or add a new run name to the two shell dispatchers). Running `launch` after changing Python code/settings
will refuse to overwrite a different frozen plan; `resume` intentionally uses the original frozen version.

Manual equivalent after syncing and logging into Engaging:

```bash
cd ~/67910-verifier
module load miniforge
source activate recursive-lm
ADAPTIVE_POOL="$HOME/orcd/pool/recursive-lm"
ADAPTIVE_OUT="$ADAPTIVE_POOL/ts2-adaptive-probe-g6-v1"
python -m unittest language_model.tinystory_v2.tests language_model.tinystory_v2.test_adaptive
python -m language_model.tinystory_v2.adaptive_experiment plan \
  --config language_model/tinystory_v2/config_adaptive_probe.json \
  --pool "$ADAPTIVE_POOL" --data "$ADAPTIVE_POOL/tinystory-data-v1" \
  --sweep "$ADAPTIVE_POOL/ts2-sweep" --out "$ADAPTIVE_OUT"
cd "$ADAPTIVE_OUT/code"
python -m language_model.tinystory_v2.adaptive_experiment submit --out "$ADAPTIVE_OUT" --parallel 2
```

Local verification uses the two unittest modules above. The new tests cover the weighted KL gradient and
denominator, causal context features, evidence thresholds, histogram controls, exact training resume, source
freezing/integrity, a tiny full preparation-plus-six-arms run, and mocked Slurm dependency/resume behavior.
Full-size CUDA execution and scientific performance must be checked on Engaging.
