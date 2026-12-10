# Adaptive gate v2: paired pilots with synthetic-contribution correction

The first probe produced all-one weights: every group's mixed-data pilot gain was negative. This revision
changes the comparison and the evidence estimator. It does not force a positive gate or claim a measured
performance gain before the new experiment runs.

## Launch from your Mac

From this repository:

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh launch adaptive_v2
```

This syncs the code and submits **preparation only** for seed 3100. It trains four small pilots, scores their
held-out stories, and freezes the gate. It does not submit the six expensive final fits yet.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh status adaptive_v2
bash language_model/tinystory_v2/engaging/from_mac.sh fetch adaptive_v2
```

Inspect `reports/tinystory_adaptive_v2_summary.md` and `.json`. The table includes mixed and estimated-real
gains for both folds, plus each group's weight. `Final-fit eligibility: True` means at least one group has
weight below 0.99. This is a practical activation check, not a claim of statistical or performance significance.

When preparation is complete and eligible, run:

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh train adaptive_v2
```

This submits the same six final arms as v1: baseline, adaptive, uniform mean-weight, shuffled weights,
longer-training compute control, and copy-only. All start from the original generation-6 teacher.
Use `status` and `fetch` again after they complete. No new real examples beyond the original next-generation
batch are consumed, and validation/test data never enter gate preparation.

If the gate remains inactive, `train` refuses to spend GPU time on essentially identical arms. Inspect the
estimated real gains and their uncertainty instead of lowering thresholds just to get activation.

The new run is `$HOME/orcd/pool/recursive-lm/ts2-adaptive-paired-g6-v2`. The old run and fetched results are
unchanged. Prerequisites are the same as v1: seed-3100 `wm_grow/g06` weights, Adam state, original dataset,
and reference sweep. Detailed paths are in [ADAPTIVE_EXPERIMENT.md](ADAPTIVE_EXPERIMENT.md).

## What changes

1. **Compare weak versus standard anchoring.** In each of two story folds, train a standard-anchor pilot
   (λ = 4.5) and a weak-anchor pilot (λ = 2.25) on the other fold. Both use identical starting weights,
   carried Adam state, data order, initial dropout RNG, optimizer settings, and 10-epoch schedule. Four
   pilots total. This isolates anchor strength within the pilot pair; neither pilot sees its scoring fold's labels.
2. **Remove the estimated synthetic contribution.** Score log-probability gain of weak over standard on
   held-out mixed stories and on a separate 20,000-story teacher-generated reference corpus. The reference
   corpus enters neither pilot's CE nor its KL training, nor context-cluster fitting. It is separate from
   the 20,000 extra anchor stories. It uses the same sampling procedure as the mixed synthetic stories,
   including the maximum-length EOS rule.
3. **Normalize using estimated real token mass.** The mixture fraction is a fraction of stories. Simply
   subtracting average token NLLs would be wrong when the sources have different lengths or context frequencies.
4. **Keep uncertainty and abstention.** Require positive corrected evidence in both folds. Include uncertainty
   from both mixed stories and synthetic-reference stories. Unsupported groups retain weight 1.

## Estimator

Write the story distribution as M = f R + (1−f) Q, where Q is the known teacher sampling process and f is the
known real-story fraction. For a context group g and a story x, define

\[
S_g(x)=\sum_{t:\,g(c_t)=g}\log\frac{p_{\mathrm{weak}}(y_t\mid c_t)}{p_{\mathrm{standard}}(y_t\mid c_t)},
\qquad C_g(x)=\sum_t\mathbf{1}\{g(c_t)=g\}.
\]

Include zero-contribution stories in the averages. For fixed pilots and grouping, the population identity is

\[
\mu_{R,g}=
\frac{\mathbb E_M S_g-(1-f)\mathbb E_Q S_g}
     {\mathbb E_M C_g-(1-f)\mathbb E_Q C_g}
=\frac{\mathbb E_R S_g}{\mathbb E_R C_g}.
\]

The code estimates this ratio separately in each held-out fold. It uses the known overall story fraction,
not individual provenance labels. Random fold composition contributes sampling noise. The finite-sample
ratio is not an exactly unbiased estimator, and subtraction can amplify uncertainty.

For each fold let d be the estimated denominator, and r = S − μ̂C the per-story residual. The approximate SE is

\[
\widehat{\mathrm{SE}}(\hat\mu)=
\frac{\sqrt{\widehat{\mathrm{Var}}_M(r)/n_M+
             (1-f)^2\widehat{\mathrm{Var}}_Q(r)/n_Q}}{d}.
\]

Require at least 64 contributing mixed stories and 512 estimated real tokens per group per fold. Also require
positive estimated real-context mass exceeding twice its estimated SE, avoiding unstable ratios near zero.
These are heuristics: fitted pilots, learned clusters, cross-fold dependence and reuse of the reference set
prevent interpreting the bounds as formal simultaneous confidence guarantees.

Evidence is `e = max(0, min(corrected_mean − 2 SE across folds))`. The frozen multiplier is

\[
w_g=0.5+0.5\exp(-e_g/0.005).
\]

Weights stay between 0.5 and 1, so the final local penalty never drops below the weak pilot's tested strength.
Both pilot comparison and correction can reject relaxation. A negative mixed gain can yield positive real
evidence after correction, but only if the synthetic-reference contribution supports that conclusion.

This estimates the benefit of weakening the anchor relative to a standard update. It does not certify that
either pilot beats the original teacher, or that the pilot comparison transfers to a full-batch 42-epoch fit.
Validation NLL on the final controlled fits remains the primary performance criterion.

## Costs, artifacts, and resume

Preparation has four 10-epoch pilots instead of two, plus generation/scoring of 20,000 independent reference
stories. The compute arm accounts for all four pilots' training-token exposure. As before, it does not match
reference generation, feature extraction, scoring, padding overhead, or exact wall time. It may require more
epochs than v1; `gate.json` records the actual count.

Key new artifacts under `OUT/s3100/prepare/`:

- `pilot0_strong/`, `pilot0_weak/`, `pilot1_strong/`, `pilot1_weak/`: checkpoints, memberships, and histories.
- `gate_reference*.npy`: independent synthetic evidence corpus and context groups.
- `paired0/`, `paired1/`: per-story group sums/counts on mixed and reference corpora.
- `gate.json`: corrected evidence, its components, estimated real support, uncertainty, and frozen weights.

```bash
bash language_model/tinystory_v2/engaging/from_mac.sh cancel adaptive_v2
bash language_model/tinystory_v2/engaging/from_mac.sh resume adaptive_v2
```

Resume continues preparation until final training has explicitly been requested; afterward it resumes final
fits. Frozen plans and code remain immutable. Changes to settings after launch require a new output directory.
CLI equivalents are `submit --stage prepare` and `submit --stage final` from `OUT/code`, using the same
`--out` and `--parallel 2` arguments as v1.

CPU tests check recovery of positive real gain hidden by negative mixed gain, unequal story lengths,
reference uncertainty, unsupported real-context mass, identical paired initialization/Adam/RNG, exclusion
of the reference corpus from fitting, and staged submission/abstention. Scientific effectiveness still needs
the Engaging run and subsequent replication.
