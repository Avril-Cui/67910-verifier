# MNIST diffusion with a required generation-0 gate

This experiment trains an unconditional DDPM on 10,000 MNIST images, validates
generation 0, then fits three recursive generations from random initialization.
Fresh-only receives 10,000 new real images per generation. Each mixed learner
receives 2,000 new real images and 8,000 samples from its own previous EMA model.
Method 2 additionally matches the previous model's Gaussian reverse transitions.

The implementation adapts the Apache-2.0 Hugging Face Diffusers unconditional
training example at revision `3257c4bc4582ffe0849f4680b5884bfbefe538e7` (v0.35.2):
<https://github.com/huggingface/diffusers/blob/v0.35.2/examples/unconditional_image_generation/train_unconditional.py>.
It uses upstream `UNet2DModel`, `DDPMScheduler`, `EMAModel`, and `DDPMPipeline`.

## Code layout

- `data.py`: real-image partitions, resumable batch ordering, and synthetic-image generation.
- `train.py`: optimization, initial/recursive training, and the command-line interface.
- `evaluate.py`: evaluator classifier, numerical metrics, sample grids, and reports.
- `validation.py`: preflight checks, the generation-0 acceptance gate, and saved-artifact audits.
- `model.py`, `config.py`, and `utils.py`: model definitions, settings, and shared persistence helpers.

Run every workflow through `python -m diffusion.train`. The validation checks have
three different roles: `check` verifies implementation before training,
`validate-initial` accepts or rejects generation 0, and `audit` verifies saved
artifacts after training.

## Environment and commands

Use Python 3.11 and a compatible CUDA PyTorch installation. The checked environment
uses PyTorch 2.7.0+cu128 and torchvision 0.22.0+cu128 on an RTX A6000. Install the
other dependencies in an isolated environment. The repository's root
[`requirements.txt`](../requirements.txt) declares dependencies for all experiments.
`diffusion/requirements-lock.txt` records the exact verified Python 3.11 Linux
environment, including CUDA wheels from the PyTorch cu128 index.

```bash
python -m venv --system-site-packages .venv-diffusion
.venv-diffusion/bin/python -m pip install -r requirements.txt
.venv-diffusion/bin/python -m unittest diffusion.tests -v
.venv-diffusion/bin/python -m diffusion.train prepare --config diffusion/config.json
.venv-diffusion/bin/python -m diffusion.train check --config diffusion/config.json
.venv-diffusion/bin/python -m diffusion.train train-initial --config diffusion/config.json
.venv-diffusion/bin/python -m diffusion.train validate-initial --run diffusion/results/mnist
```

The first validation generates 2,000 samples and leaves visual inspection pending.
Inspect `generation_0/evaluation/samples.png`, `random_samples.png`, and the
nearest-training pairs. `samples.png` has ten rows labeled 0–9, using the first
ten occurrences of each **predicted** digit from all 2,000 generated images.
There is no confidence filtering; missing examples remain empty. `samples.json`
records the selected indices and available counts. `random_samples.png` keeps
the original first 100 samples, and metrics use all 2,000 samples. Only
after actually inspecting the grid, record a visual pass or failure:

```bash
.venv-diffusion/bin/python -m diffusion.train validate-initial --run diffusion/results/mnist \
  --visual pass --visual-notes 'Describe the inspected digits, variation, and defects.'
.venv-diffusion/bin/python -m diffusion.train recursive --config diffusion/config.json --resume
.venv-diffusion/bin/python -m diffusion.train evaluate --run diffusion/results/mnist --split test
.venv-diffusion/bin/python -m diffusion.train audit --run diffusion/results/mnist
```

Recursion refuses a missing, failed, or stale gate. The report binds the exact
checkpoint, configuration, implementation, partitions, classifier, numerical
evaluation, smoke checks, and inspected grid. A training extension requires a new
validation. Use `train-initial --resume --steps 10000` (then 15000, 20000) if needed.
Never infer visual quality from loss alone. A failed generation 0 stops recursion.

## Running across SSH disconnections

Launch long jobs in a detached `tmux` session from the repository root:

```bash
tmux new-session -d -s mnist-diffusion \
  '.venv-diffusion/bin/python -u -m diffusion.train recursive --config diffusion/config.json --resume >> /tmp/mnist-recursive.log 2>&1 && .venv-diffusion/bin/python -u -m diffusion.train evaluate --run diffusion/results/mnist --split test > /tmp/mnist-test-evaluation.log 2>&1 && .venv-diffusion/bin/python -u -m diffusion.train audit --run diffusion/results/mnist > /tmp/mnist-audit.log 2>&1'
tmux list-sessions
tail -f /tmp/mnist-recursive.log
```

The session continues after SSH disconnects. `Ctrl-C` exits `tail` without stopping
training. Check for an existing session before launching; do not run two writers
against the same experiment directory. The session exits when its command finishes
or fails, so consult the logs and completion markers to distinguish those cases.
`tmux` does not survive a machine reboot. After a reboot or process failure,
launch again with `--resume` to reuse completed fits, checkpoints, and sample shards.

## Training and model

### Continuing the two mixed methods beyond generation 3

The original fresh-only baseline uses all 40,000 generator-training images by
generation 3. Each mixed lineage has used only 16,000, leaving 24,000 available
for later 2,000-image arrivals. Continue both mixed methods through generation 10:

```bash
.venv-diffusion/bin/python -m diffusion.train recursive \
  --config diffusion/config.json --through-generation 10 --resume
```

`continuation.json` records the exact new real-image indices and the hashes of all
base checkpoints. It leaves the original configuration and partition intact.
Later real arrivals are disjoint within each mixed lineage and shared between
the two methods. They may previously have been used by the separate fresh-only
baseline. Classifier, validation, and official test images are never used for
generator training. Fresh-only stops at generation 3; each mixed model still
uses its own previous EMA parent, fresh student initialization, 8,000 synthetic
images, and the validated 5,000-update budget. The existing allocation supports
at most generation 15 without reuse within a mixed lineage.

Resuming without `--through-generation` follows the saved continuation plan.
A conflicting target, modified allocation, or changed base checkpoint is rejected.
`continuation_complete.json` is written only after the full extension finishes.
Final test evaluation waits for this marker. Reports and audits follow the same
schedule, expect 24 total fits through generation 10, and keep fresh-only curves
ending at generation 3. Validation plots update after each completed generation;
test plots update after final evaluation.

Images are padded to 32×32 and normalized to [-1,1]. Labels are never passed to
the generator. The 60,000 training images are partitioned into four disjoint
10,000-image real arrivals, 10,000 classifier images, and 10,000 validation images.
The official test split is reserved until the recursive experiment is frozen.

The 6.47M-parameter U-Net has widths (64,128,128), two residual layers per block,
and attention at the middle resolution. The noise-prediction DDPM uses 1,000
linear-beta steps, fixed-small reverse variance, and no intermediate clipping.
Only final samples are clamped and rounded to lossless 8-bit PNG, matching the
real-image precision. Clipping excursions are recorded.

AdamW uses learning rate 1e-4, 500-step warmup, batch 128, gradient clipping 1,
BF16 autocast, and FP32 losses. The EMA uses warmup with maximum decay .9999.
Generation 0 starts at 5,000 updates; all subsequent fits use the accepted length.
Each new student has fresh weights, optimizer, and EMA state. Its previous model
is only a source of synthetic data and (for Method 2) a frozen teacher.

## Anchor and evaluation

For t≥1, the exact fixed-variance transition KL per pixel equals
`beta_t² / (2 * posterior_variance_t * alpha_t * (1-alpha_bar_t))`
times the squared teacher/student epsilon difference. Normalize these timestep
weights to mean one and use λ=1. Reference images are the first 1,024 samples in
that generation's 8,000-image synthetic dataset, with fresh noise and uniformly
sampled nonzero timesteps. The teacher receives no gradients. This is a local
transition KL, not the marginal image-distribution KL.

Evaluation uses separate generated images, fixed-noise denoising loss, digit
frequencies/confidence, nearest real-training examples, and unbiased polynomial
MMD² in a separately trained classifier's 128-dimensional features. Negative
finite-sample MMD² estimates are retained. Subset variability is not uncertainty
across training seeds. This pilot has one seed and cannot establish significance.

The main trajectory plot shows classifier-feature MMD², generative precision,
and generative recall. Precision/recall use the k-nearest-neighbor support-ball
definition of [Kynkaanniemi et al. (2019)](https://arxiv.org/abs/1904.06991),
with k=3 and Euclidean distances in the frozen classifier's unnormalized
128-dimensional hidden features. Each point defines a ball reaching its third
other neighbor; precision counts generated points inside any real ball, and
recall counts real points inside any generated ball. Both use all 2,000 samples
per set, no confidence filtering, and no radius pruning. These measure generated
sample fidelity and coverage, not classification precision/recall over digit labels.
All methods use the same held-out reference images within a split. The unbiased
MMD² estimate averages 20 subsets of 1,000 with kernel `(aᵀb/128 + 1)³`.

`evaluate` writes both metrics into each split's JSON and regenerates
`summary.csv`, `trajectories.png`, `trajectories.pdf`, and
`reports/diffusion_mnist.md`. Existing samples are reused; generator retraining is
not required. Changes to metric implementation invalidate evaluation caches and
require `validate-initial` again before final test evaluation. The saved visual
assessment is retained only when its checkpoint, configuration, and grid match.

Each training checkpoint includes the optimizer, EMA, random states, and shuffled
data position. Sampling batches have deterministic independent seeds and atomic
shards; restarting reconstructs missing PNGs without resampling completed shards.
Completed fits and sample sets have atomic completion markers and hash-checked
lineage. Large data and model artifacts are ignored by Git.

Generation 1 has the same parent and paired sampling seeds for both mixed methods.
Its synthetic cache is therefore shared through immutable hard links. Later
generations sample each distinct parent separately. This saves duplicate sampling
without changing the generated datasets or either learner's provenance.

Existing runs retain their original checkpoint and sample hashes. A run-specific
`layout_migration.json` permits only the exact old/new source fingerprints verified
by model, sampler, and resumed-training replay. It does not waive configuration,
dataset, checkpoint, or visual-inspection checks.
