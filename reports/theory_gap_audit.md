**Theory–experiment gap audit — 29 November 2026**

The strongest conclusion is that exact copying removes one failure mode, but does not make the neural learner an efficient, unbiased estimator whose information is summarized by one effective sample size. The controls give substantial evidence of history-dependent generalization under anchored updates. They do not yet identify a unique microscopic cause such as feature-rank collapse or excessive KL strength. There is also a concrete mismatch between the synthetic-data training objective and the Gaussian derivation: generation uses the deterministic network, while cross-entropy training uses dropout.

I read `writeup/final/main.tex`, the current TinyStories implementation/configurations, the saved reports, and relevant pre-cleanup implementations. I recalculated comparisons from JSON rather than relying on README interpretations. Numerical results are collected in `reports/theory_gap_audit.json`. No model was retrained, no remote job was submitted, and the paper and training implementation were not changed. The existing 25 TinyStories tests passed. Local weights and prepared training data were not present, so the numerical gradient check below uses a small random model, not a trained checkpoint.

**1. What the controls actually establish**

The main result is real: matched masks improve average effective sample size to about 3.44N at generation 20, versus the Gaussian prediction 6N. The three seed endpoints are 3.448N, 3.470N and 3.398N. The corresponding test NLLs are 1.7951, 1.7933 and 1.7990. Copy-only NLL stays essentially unchanged. This is a reproducible shortfall, not an unlucky seed.

The most revealing experiments are the one-generation acquisition probes. Define acquisition efficiency as `(m_eff_after - m_eff_before) / b`, where b is the number of fresh stories in that update. All entries below use a fresh-only update with a matched-mask KL anchor, with strength chosen from the starting model's effective sample size.

| Starting checkpoint | Starting m_eff/N | Efficiency with 0.25N fresh | Efficiency with 0.5N fresh |
|---|---:|---:|---:|
| Reference fit on 2N, seed-3100 probe | 2.000 | 0.961 | 0.887 |
| Reference fit on 3N | 3.000 | 0.951 | 0.897 |
| Archive learner at generation 3 | 2.160 | 0.985 | 0.910 |
| Archive with the recursive learner's recipe, generation 5 | 2.134 | 1.069 | 1.001 |
| Matched-mask mixed lineage, generation 6 | 2.062 | 0.502 | 0.500 |
| Matched-mask mixed lineage, seed 3101, generation 6 | 2.068 | 0.509 | 0.510 |
| Fresh-only KL lineage, generation 6 | 2.573 | 0.395 | 0.397 |
| Fresh-only EWC lineage, generation 6 | 2.216 | 0.635 | 0.610 |

Sources: `tinystory_level_{ref2,ref3,arch,recipe,six,fresh,ewc}_summary.json` and `tinystory_level2_six_summary.json`. The seed-3101 probe from the seed-3100 reference checkpoint gives 0.962 and 0.900; it is a replication of update randomness/data, not an independent reference initialization.

Interpretation: test-loss-equivalent models do not have equivalent future learning behavior. The loss discount is associated with anchored training history, not simply with reaching a particular NLL, using a small fresh batch, or using the low-learning-rate recipe. The archive-recipe checkpoint is particularly useful: its immediate NLL is relatively poor, but it still learns effectively in the next anchored update.

These are not perfectly paired causal experiments. The configurations use different fresh offsets: for example, `level_ref2` starts at 20,000 and `level_six` at 40,000. They use the same update protocol but not literally the same new stories. Also, a checkpoint trained with seed 3100 and updated using seed 3101 can see some previously encountered story IDs because the permutations differ. A final paired probe should draw a common batch explicitly disjoint from the union of all source checkpoints' historical IDs. The replicated large differences make history dependence persuasive, but they do not prove a specific representation mechanism.

Other controls narrow the explanation:

| Control | Saved result | What it supports |
|---|---|---|
| Fresh-only KL recursion | 2.573N at generation 6 versus its ideal 4N | Synthetic hard targets are not required for the shortfall. This arm still uses synthetic KL contexts. |
| Archive, warm start, early stopping | 3.637N at generation 6 versus 4N reference | Warm start alone is not the dominant explanation. |
| Archive with recursive recipe | 2.485N; weight decay improves it to 3.221N | The optimizer/regularization recipe matters for archive fitting, but does not explain the full anchored deficit. |
| Weight decay on main anchored learner | 2.073N versus 2.062N | No meaningful recovery from this change. |
| Shrink/perturb | 2.063N for shrink 0.9; 1.837N for shrink 0.7 | No demonstrated restoration of learning efficiency. |
| 21 rather than 42 epochs | 2.027N versus 2.062N at generation 6 | Useful compute saving, not a performance fix. Shorter runs lose more. |
| Additional previous-real KL contexts | 2.067N versus 2.062N | This particular context addition does not fix the gap. A README prediction that it would be better should not be presented as an observed result. |
| Stronger fresh-only EWC | Factors 4 and 16 give 2.068N and 1.714N | Merely increasing diagonal-Fisher strength does not recover scaling. |
| Calibrate both learner and reference curve | At generation 20, matched seed 3100: 3.448N becomes 3.308N | Miscalibration does not explain the deficit. |
| Batch size from the generation-6 checkpoint | Gain/b approximately 0.50–0.52 for b from 0.125N to 2N | Small batches alone are not the cause; larger one-step batches do not remove the discount. |

The constant-lambda sweep is incomplete: only lambda 0 finished six generations; lambda 0.5 finished three, lambda 1 one, and lambda 2/8 have generation 0 only. Do not cite it as a completed comparison across strengths. The cap-at-4 run is complete and does closely track the growing run; the archived code did implement the cap correctly. This is evidence against that particular late over-anchoring explanation, not a proof that all possible anchor schedules are irrelevant.

**2. Exact copying and exact statistical inheritance are different properties**

The matched-mask lemma establishes that the anchor J has value and gradient zero at the previous weights. A pure-copy experiment tests that fixed point. The actual learner optimizes `L_data + lambda J`. Once fresh-data gradients move the model away from the fixed point, what matters is the entire shape of J, its context coverage, the data loss, and how the update generalizes.

The missing implication is:

\[
J(\theta_{n-1})=0,\quad \nabla J(\theta_{n-1})=0
\quad\not\Rightarrow\quad
J \text{ represents all information in the historical real data.}
\]

For a Gaussian mean, the inherited mean is a sufficient statistic, and historical negative log likelihood is, up to a constant, a quadratic centered at that mean. The KL penalty has precisely the right geometry. A neural network's predictions do not generally retain the old likelihood, its uncertainty by direction/context, or the label residuals that would drive further feature learning with an archive.

A local expression makes the missing assumptions explicit. For fresh-data gradient g, data Hessian H and anchor curvature F, an ideal local update is approximately

\[
\Delta\theta=-(H+\lambda F)^{-1}g.
\]

The Gaussian scalar factor `1/(1+lambda)` requires compatible curvature. Neural H and F need not agree, and both can depend on the training history. Even matching the scalar KL displacement does not make two updates equally useful: they can move in different directions.

A simple exact counterexample is a two-dimensional quadratic data loss with Hessian I and a zero-copy anchor with curvature `diag(1,4)`. With lambda 1 and noiseless new data, the old error is multiplied by `diag(1/2,4/5)`. Starting errors `(1,0)` and `(0,1)` have identical initial risk, but their next squared errors are 0.25 and 0.64. Copying is exact and optimization is exact in both cases. The scalar risk is still insufficient to predict the next risk. This is an illustration of the missing assumption, not a fitted model of the TinyStories result.

A more appropriate local neural description is `e_n = A_n e_(n-1) + b_n + epsilon_n`, tracking both the error mean and its covariance. In a locally quadratic evaluation metric, risk depends on both `mean_error' I mean_error` and `trace(I covariance)`. Zero copy drift constrains what happens without data; it does not establish `b_n=0`, `A_n=rho_n I`, independent isotropic noise, or an efficient covariance proportional to `1/m_eff`.

The Fisher/Gauss–Newton distinction is standard; see [Martens (2020)](https://jmlr.csail.mit.edu/papers/v21/17-678.html). However, neither that result nor the present controls establish which directions are responsible in these checkpoints. Likewise, [Mobahi et al. (2020)](https://proceedings.neurips.cc/paper_files/paper/2020/file/2288f691b58edecadcc9a8691762b4fd-Paper.pdf) proves accumulating regularization in a particular Hilbert-space self-distillation model. It motivates a hypothesis, not a causal diagnosis of this warm-start GPT. The EWC and fresh-only results argue for the broader limitation of an anchored model as a substitute for an archive.

**3. Inverting a learning curve does not transfer the Gaussian risk recursion**

The code in `analysis.Curve` legitimately assigns a loss-equivalent sample size by inverting an empirical learning curve. But the Gaussian derivation uses the additional equality `R_real(m) = d/(2m)`. Only with that equality is `N/m_eff` proportional to risk.

I fitted the reference NLL curve saved in `tinystory_diagnose.json` using x=m/N:

| Range | Fit | RMSE, nats/token |
|---|---|---:|
| 0.25N–4N | 1.1368 + 1.0750 x^(-0.3976) | 0.00292 |
| 0.25N–4N | H + C/x, best least-squares fit | 0.08486 |
| N–4N | 1.0644 + 1.1466 x^(-0.3656) | 0.00119 |
| N–4N | H + C/x, best least-squares fit | 0.02055 |

These are descriptive finite-range fits. The fitted offsets are not measurements of target entropy or a proven model-capacity floor; the exponents are not established asymptotic scaling exponents. Nevertheless, the observed reference curve is not behaving like the Gaussian inverse-sample-size law in the range used for this comparison.

Consequently, `V=N/m_eff` is a useful plotting coordinate but not an identified neural risk or error variance. `tau^2=Delta V` in a copy control is an operational degradation measure, and using it in the Gaussian recursion is a phenomenological prediction. Its early predictive success is valuable; it is not a derivation of that recursion for a transformer.

For example, forcing the main seed-3100 trajectory into the paper's inexact recursion implies apparent copy losses 0.0296 at generation 6 and 0.0118 at generation 20, even though its copy-only control is flat. These residuals are evidence of missing dynamics, not evidence of hidden copying loss. Replacing the Gaussian formula with a power-law fit alone would also not fix this: one would still need assumptions about how biases and covariances combine through updates.

The ensemble experiment reinforces the limitation of additive information. At generation 0, two independent-seed models combined by probability averaging are worth 1.574N; three are worth 1.856N. Averaged-logit products give 1.574N and 1.822N. Pooling trained predictors does not recover the 2N/3N reference performance, even before recursive history. However, this does not quantitatively identify shared bias: the data subsets are not guaranteed disjoint, probability averaging is not Gaussian mean estimation, and the ensemble is outside the single-model family. It is supporting evidence against casually equating prediction pooling with data pooling.

**4. A specific remaining mismatch: the synthetic CE term is not a sampled copy of the matched-mask anchor**

`model.sample` puts the generator in eval mode. `model.fit` puts the student in training mode. Thus, conditional on a prefix c, a synthetic target is sampled from the deterministic teacher q, but its cross-entropy is computed against a dropout student p_(theta,m). Averaging over synthetic target labels gives

\[
\mathbb E_{y\sim q(\cdot\mid c),m}[-\log p_{\theta,m}(y\mid c)]
=\mathbb E_m D_{KL}(q\Vert p_{\theta,m})+H(q).
\]

At `theta=theta_previous`, q is generally different from the dropout network. This loss can therefore have a nonzero expected gradient at an exact weight copy. In contrast, the explicit matched-mask anchor is `E_m KL(p_previous,m || p_theta,m)`, whose gradient vanishes there.

This is an objective-level mismatch with the paper's statement that synthetic rows supply a noisy version of the same anchor. Matching dropout masks fixes the explicit KL term but does not change the hard synthetic targets. A KL-only control has CE weight zero and cannot measure this effect.

A small CPU probe using this repository's GPT and `token_losses`, with identical teacher/student weights and 256 masks, found:

| Quantity | Gradient norm |
|---|---:|
| Matched-mask KL at the copy | 1.87e-8 |
| Mean gradient of eval-teacher soft synthetic CE against dropout student | 5.22e-3 |
| Eval-to-eval KL at the copy | 3.36e-8 |

This verifies that the mechanism exists in the implementation. It does not measure its size or its alignment with useful learning in the trained checkpoints. Since the fresh-only KL lineage also has a substantial gap, it cannot be the complete explanation.

Two other structural mismatches remain. First, the matched-mask anchor preserves dropout subnetworks, not only the deployed eval-mode predictor; its local Fisher is an average over masked networks. Second, the context measure is mostly generated prefixes, whereas evaluation uses real prefixes. More contexts from the same generator reduce sampling error without necessarily fixing that distribution/curvature mismatch. With equal lengths, the main run's KL contexts are about 1/6 fresh and 5/6 generated, while the CE batch is half fresh. The actual weights are token-count weights, not exactly story-count weights.

These facts do not license blaming dropout wholesale. The archived `pre-cleanup` README records that `warmkl`, with dropout on CE and deterministic KL, already peaked around 1.49N and declined. Turning all dropout off also failed. Those options should not be recommended as untried fixes. The local archive documents the former result, but its raw summary is not in the current reports directory.

**5. What can improve performance now, and what still needs an experiment**

There are two demonstrated accuracy improvements, each with a changed premise or cost:

* Lower synthetic sampling temperature: at generation 12, the saved T=0.5 run reaches 3.582N and NLL 1.7857; T=0.25 reaches 3.653N and 1.7804, versus the main seed-3100 matched run at 2.766N and 1.8567. The temperature run has a slightly different generation-0 checkpoint, and these are one-seed results. This changes q to q_T, so it is a different generator from the theorem's temperature-1 predecessor sampling. It reduces sampling randomness but also introduces bias. Check diversity and precision/recall before adopting it. T=0 generates the same greedy sequence repeatedly within a generation and cannot count as diversity-preserving success.
* Prediction ensembling: at generation 20, the three-model probability ensemble scores NLL 1.7065, and the averaged-logit product scores 1.7044, versus 1.7958 mean individual NLL. These scores lie beyond the 4N reference curve, so report NLL, not an extrapolated measured m_eff. This costs three models at inference and uses three lineages' data/compute. It is a deployment option, not a repair of the single-lineage theorem comparison.

The most valuable next work is a short diagnostic rather than another broad optimizer sweep:

1. **Measure the synthetic score bias on actual checkpoints.** On generated contexts from generations 0, 6 and 20, compare the average gradient of `KL(q_eval || p_dropout)` with the actual fresh-data gradient, and verify `KL(q_same_mask || p_same_mask)` remains stationary. Average gradient vectors across masks before taking norms. Record norm ratios and directional alignment; a nonzero norm alone does not tell whether this bias helps or hurts.
2. **Measure whether the anchor blocks useful real-data directions.** As a diagnostic oracle, take the actual update direction or a gradient from a disjoint fresh probe batch. Evaluate historical-real CE and teacher KL along a short line through the old checkpoint. Compare reference and recursive checkpoints with similar NLL. Look for directions that improve fresh/held-out and historical-real losses while the anchor strongly penalizes them. That would distinguish an inaccurate historical surrogate from merely insufficient optimization. Historical examples are diagnostic only; adding them to the learner would relax the setting.
3. **Use a genuinely paired update probe.** Feed common, previously unseen story IDs to the reference and recursive starting models, reset optimizer state for both, and compare held-out gain, training gain, KL displacement, and the diagnostics above. Select any hyperparameters on validation. This is a cleaner version of the existing level experiment.

If step 1 finds a large harmful score bias, a targeted untested arm is **deterministic CE with a matched-dropout KL anchor**:

\[
L(\theta)=CE_{eval}(D_n;\theta)+\lambda_n\mathbb E_m KL(p_{previous,m}\Vert p_{\theta,m}).
\]

This differs from both previous dropout controls. It removes the eval-generation/dropout-CE mismatch while retaining dropout in the anchoring term. It requires a separate student forward for CE and changes regularization, so it could overfit; it is a hypothesis, not a promised improvement. Compare a one-generation pilot first, with regularization/early stopping selected on validation and an exact-copy control. Even success would not resolve the remaining curvature/context or information-sufficiency assumptions.

If step 2 identifies the historical-surrogate problem, the substantive direction is to retain more information than a predecessor predictor: for example, a bounded replay buffer if the setting can change, or a fixed-budget approximation to historical likelihood curvature/score information if raw data cannot be stored. A new method should distinguish accumulated historical information from the current implementation's freshly recomputed diagonal teacher Fisher. Current EWC results do not validate this direction, and a richer surrogate may need additional memory/compute. Repeating the same diagonal-EWC strength sweep is not supported by the results.

**6. Changes warranted in the writeup**

The final warm-start paragraph is too categorical when it says the copy, optimization, and strength are not the cause. A more defensible claim is that the tested copy-only failure mode was removed and the tested optimizer/schedule changes did not close the gap. Neither optimization convergence nor all forms of information loss during updates were established.

Suggested replacement/addition:

> Matched masks make the pure-copy objective stationary and remove its observed drift, but this condition alone does not imply the Gaussian information-accumulation law for a neural learner. In one-generation probes, models with similar test loss but different training histories acquire different loss-equivalent sample sizes from new data: the recursively anchored models gain approximately 0.50 effective examples per fresh example, compared with 0.89–0.91 for reference and archive-trained models at comparable loss. The deficit persists with fresh-only training and with weight-space anchoring. These observations support a limitation of scalar effective sample size as a description of neural inheritance and acquisition. The controls do not yet distinguish the contributions of historical-likelihood approximation, update bias, and optimization geometry.

For the first-order extension of the Gaussian analysis, state the required local, regular, correctly specified/efficient regime and compatible data/anchor Fisher metrics. Do not suggest that convergence to an optimum and zero copying loss alone imply the result for any regular conditional model with arbitrary context distribution. Label the LM recursion an empirically tested approximation.

The matched-mask lemma also needs one precise correction. Zero gradient does not freeze AdamW with nonzero carried first moments, even when weight decay is zero. The code intentionally carries optimizer state. A scalar AdamW counterexample with exactly zero current gradient moves by 0.067 after a previous update. The stationarity of the objective is correct; the optimizer fixed-point conclusion needs zero momentum/compatible optimizer state and no decay. The observed approximately flat control remains empirical evidence and is not invalidated by this correction.

Two small audit findings affect interpretation, not the main loss curves:

* `fit` resets `ce_sum` and `kl_sum` at every step and records them at epoch end, so history fields `train_ce` and `train_kl` are last-step statistics, not full-epoch averages. The separately evaluated `train_nll_reference_rows` is a genuine fixed-subset score. Do not compare last-minibatch dropout KL directly with full-validation eval-mode KL as a coverage test.
* The scalar `m_eff` curves stop at 4N. Generation-20 theory at 6N is a theoretical prediction, not an observed reference fit. A 6N/11N reference sweep would improve the endpoint comparison, but it would not resolve the acquisition gap already present within the existing curve.

The paper can be finalized without making an unsupported causal claim or forcing agreement with 6N. Its strongest additional finding is that **faithful pure copying does not guarantee efficient acquisition of new information in a neural lineage**. The saved controls support that statement substantially better than they support any single proposed microscopic explanation.
