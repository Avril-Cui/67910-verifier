# Stronger anchor: direct paired strength sweep

The weak pilots in adaptive v2 did not beat the standard pilots. That compares λ = 2.25 with λ = 4.5;
it does not establish whether strengths above 4.5 help. This experiment directly tests stronger anchors on
the full next-generation batch, without training pilots or using an adaptive gate.

## Launch from your Mac

From this repository:

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch strong_anchor
```

The command uploads code, runs CPU tests, checks inputs, freezes a new experiment, and submits one data
preparation job followed automatically by four full training jobs. No separate `train` command is needed.
Final fits run at most two at a time, each on one L40S. The existing six-hour allocations, checkpoints, and
automatic requeue mechanism are reused. Queue time is separate; there is no measured runtime estimate yet.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh status strong_anchor
bash language_model/tinystory_v2/engaging/from_mac.sh fetch strong_anchor
```

Results are saved locally as `reports/tinystory_strong_anchor_summary.md` and `.json`.
The remote output is `$HOME/orcd/pool/recursive-lm/ts2-strong-anchor-g6-v1/`.
Existing adaptive v1/v2 runs are untouched; this run neither depends on their gate nor reads their pilot weights.

## Fixed comparison

| Arm | Multiplier | Actual λ at generation 7 |
|---|---:|---:|
| baseline | 1× | 4.5 |
| strong1p5 | 1.5× | 6.75 |
| strong2 | 2× | 9 |
| strong4 | 4× | 18 |

All arms use seed 3100's `ts2-warmmatch-f50/wm_grow_s3100/g06` teacher, its carried Adam state,
5,000 next fresh stories (`order[40000:45000]`), 5,000 teacher-generated training stories, and 20,000
additional teacher-generated KL-context stories. The shared data are generated once for this run. Each arm
restarts from the same teacher and uses the same initial RNG seed, minibatch order, and data arrays.
Floating-point kernels may still produce small run-to-run differences.

Each fit runs 42 epochs with learning rate 1e-4, 50-step warmup, cosine decay, zero weight decay,
and matched teacher/student dropout masks. Full-vocabulary forward KL and the unweighted token-count
denominator are unchanged. Only λ differs. There is no early stopping or provenance-dependent weighting.

Prerequisites are the existing prepared data, `ts2-sweep` reference results, and the generation-6 teacher's
`model.pt`, `optimizer.pt`, and `metrics.json`, with source config/data signatures. This is the same input
set used by the seed-3100 adaptive experiment; generation-7 outputs from previous runs are not required.

## Interpretation

Use final **validation NLL** to compare strengths. The report includes the unchanged teacher's NLL and
each arm's difference from the paired λ = 4.5 baseline. Negative NLL differences mean improvement.
Test NLL is reported for confirmation, not used to select the strength. JSON also retains epoch histories,
training NLL, unweighted KL to the teacher, NLL-equivalent sample size, and token-exposure counts.

- A stronger arm beats the baseline and improves over the starting teacher: stronger anchoring helped this
  particular update. Replicate the comparison before treating a small difference as a reliable gain.
- Stronger arms have smaller teacher KL but worse NLL: they preserve predictions while restricting useful
  learning. Lower KL alone is not success.
- An intermediate strength wins: the tested range suggests a tradeoff; the largest λ need not be best.
- The largest tested strength wins: the optimum has not been located; it lies at a boundary of this grid.

This compares fixed-budget training recipes, not exactly converged objective minima. Stronger λ may change
optimization behavior even at identical learning rate and epoch count. A one-generation win does not prove
that stronger anchoring improves a 20-generation trajectory or explains the theory gap.

## Resume or change settings

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh cancel strong_anchor
bash language_model/tinystory_v2/engaging/from_mac.sh resume strong_anchor
```

Resume uses the frozen code and plan, skips completed fits, and restores interrupted fits. If preparation
fails and its dependent array remains queued, cancel the remaining jobs and resume after addressing the
failure. Logs are `OUT/logs/adaptive-*.out`; the inherited filename does not mean a gate is being trained.

The configuration is `config_strong_anchor.json`. Fields for pilot/group settings are inherited from the
shared experiment schema but ignored in `gate_method: strength_sweep`. Only `strength_factors` determines
the per-arm strength. Modify settings before the first launch; subsequent changes require a new output
directory. Do not overwrite a frozen comparison after seeing results.

CPU tests exercise the full four-arm pipeline, assert that preparation trains no pilots, verify the actual
strength passed to the loss, compare starting weights/Adam/RNG/data across arms, and check dependent Slurm
submission. Full-size CUDA performance remains to be measured on Engaging.
