# Where Does the Real Data Go? Effective Sample Size as a Measure of Model Collapse and Its Causes

*Short-form draft, 2026-11-29. Section 10 lists the follow-up experiments and their status. Appendix C gives the files
behind each number.*

---

## Summary

When a model is retrained, generation after generation, on a mix of new real data and its own samples, its quality
can suffer. This is called model collapse. We make two contributions.

**1. A metric and a scale.** We measure a lineage by its **effective sample size** (ESS): the number of real examples
a model trained from scratch would need to reach the same test loss. Tracking the ESS over generations places every
lineage on one of four levels:

| Level | What the ESS does |
|---|---|
| **Degrade** | ends below where it started |
| **Saturate** | stops growing although real data keep arriving |
| **Vanishing efficiency** | keeps growing, but uses an ever smaller share of the real data |
| **No collapse** | grows in proportion to the real data received |

**2. Four causes, each identified with the ESS.** Each cause has its own experiment that isolates it and shows which
level it produces.

| Cause | What goes wrong | How we demonstrate it |
|---|---|---|
| **Sampling noise** | synthetic samples are random draws, so each generation re-injects noise | the trust experiment: varying how strongly the learner anchors to its predecessor moves the lineage through all four levels, exactly as the noise account predicts; drawing more synthetic samples gives the predicted gain |
| **Sampling bias** | synthetic samples are systematically off, not just noisy | a biased sampler puts a floor under the error that no trust schedule removes |
| **Copy loss** | the new model fails to reproduce the old one | a learner given no new data should stand still; how far it drifts measures the loss and predicts the plateau |
| **Absorption loss** | the network takes up only part of what a new real batch offers | one update on real data only: a lineage model gains about half of what a from-scratch model of equal quality gains |

**These four account for the collapse we observe.**
- In exactly solvable models, sampling noise alone explains the ESS.
- In a language model trained from scratch, adding the measured copy loss predicts where it stalls.
- In a warm-started language model with copy loss removed, the measured absorption loss covers the remaining
  shortfall of each generation.

**What is not settled:**
- why networks absorb poorly;
- how absorption loss evolves over many generations: predicting one generation at a time works, but chaining the
  predictions over-predicts the gap;
- sampling bias is demonstrated only in the solvable model, not in the language model.

---

## 1. The setting

Every generation n trains on a fixed budget of N examples:
- **fN fresh real examples** that no earlier generation has seen;
- **(1 − f)N synthetic examples** sampled from the previous model.

The training set is then discarded. Only the model carries information forward. By generation n, M_n = N(1 + fn)
real examples have arrived in total.

Our learners also keep the new model close to the previous one with a KL-divergence penalty of strength λ, which we
call the **anchor**. The anchor is a second way to inherit the previous model, and unlike sampling it adds no noise.
λ sets how much the learner *trusts* its predecessor. We use the anchor as an experimental instrument: it lets us
vary trust and inheritance separately from the synthetic data.

**Models:**
- exactly solvable ones: Gaussian estimation and logistic regression;
- an 8.6M-parameter GPT on TinyStories, with N = 10,000 stories and f = 0.5;
- a replication on WikiText-103.

All synthetic text is sampled at temperature 1.

---

## 2. The metric: effective sample size, and four levels of collapse

**Effective sample size.** We train the same model on real datasets of several sizes and record test loss against
size. The ESS of a lineage at generation n, m_eff(n), is the size on that curve with the same test loss. A lineage at
m_eff = 2N is as good as a model trained on 2N real examples. The **efficiency** η_n = m_eff(n)/M_n is the share of
all real data received that the lineage has kept.

**Why this metric.** Loss values are hard to compare across models and datasets, and "is it getting worse?" misses
half the problem. A lineage that holds its level while real data keep arriving is also failing: it is wasting data.
The ESS expresses every outcome in the same unit, real examples, so losses from different causes can be added and
compared.

**The four levels.**
1. **Degrade:** the lineage ends worse than its first generation (m_eff falls below N).
2. **Saturate:** m_eff stops growing however much real data arrives.
3. **Vanishing efficiency:** m_eff keeps growing, but η_n → 0.
4. **No collapse:** η_n stays bounded away from zero; quality scales with the real data received.

Each collapse level implies the next, so a healthy lineage must avoid all three.

**The reference line.** A learner that copies its predecessor exactly and trusts it optimally reaches

    m_eff(n) = N (1 + n f²),

with efficiency tending to f. This is exact for a Gaussian mean. With f = 0.5 it gains N/4 per generation. We measure
every cause as a shortfall from this line.

---

## 3. One equation, four causes

Write V = N/m_eff, a normalised error (smaller is better). In the solvable model one generation does this:

    V_new = (1 − f · step)² · (V_old + copy loss)   +   step² · noise   (+ bias)

- **step** = 1/(1 + λ) is how far the learner moves toward the new batch. More trust in the predecessor means a
  smaller step.
- **noise** is the randomness of one batch. With M synthetic samples per real example,
  noise = f + (1 − f)/M, which equals 1 at the usual M = 1.

Each cause is one term:

| Cause | Term | Level it produces |
|---|---|---|
| Sampling noise | step² · noise, re-injected every generation | depends on trust: degrade (no trust), saturate (constant trust), vanishing efficiency (trust growing too fast), or no collapse (trust growing at the right rate) |
| Sampling bias | a constant offset each generation | saturate, or degrade when the bias is large, under every trust schedule |
| Copy loss | added to the inherited error | saturate, at about f/√(copy loss) in units of N, under every trust schedule |
| Absorption loss | the network realises only part of the step, with extra noise | slower growth; possibly vanishing efficiency |

---

## 4. Cause 1: sampling noise

**The cause.** Every synthetic example is a random draw from the previous model, so each generation adds fresh noise
on top of what it inherits. Whether that noise accumulates depends on how the learner weighs its predecessor against
the new batch. That gives a clean experiment: vary the trust and watch which level the lineage lands on.

**The trust experiment.** The noise account predicts each outcome:
- **No anchor (no trust):** the noise of each batch passes through in full, and the lineage **degrades**.
- **Constant anchor:** the noise is damped by a fixed amount, and the lineage **saturates** at
  m_eff/N = f(2 − f·step)/(step·noise).
- **Growing anchor, λ_n = (1 + n f²)/f − 1:** the predecessor accumulates evidence, so trust in it should grow. Then
  the noise no longer accumulates and there is **no collapse**: m_eff = N(1 + nf²).
- **Anchor growing too fast** (λ_n = c·n with c ≥ 2f): the learner stops listening to new data, and the lineage has
  **vanishing efficiency**.

For a linear schedule λ_n = c·n, the long-run efficiency is

    η = [ c(2f − c) / f² ] × [ f / noise ].

The trust schedule decides which level the noise produces; the amount of noise decides how costly it is.

**Evidence in solvable models.**
- *Constant against growing anchor* (logistic regression and a 5-D Gaussian). The constant anchor reverses degradation
  but saturates, and the equation predicts its risk to within about 10%. The growing anchor tracks the linear
  prediction for 300 generations, with efficiency 0.215 and 0.208 against a predicted 0.213.
- *Schedule sweep* (5-D Gaussian, 200 runs, 300 generations, f = 0.2):

  | Anchor schedule | optimal | c = f/2 | c = f | c = 1.5f | c = 2f | c = 3f |
  |---|---|---|---|---|---|---|
  | simulated m_eff/N | 12.89 | 9.53 | 12.39 | 11.64 | 9.66 | 6.43 |
  | equation | 13.00 | 9.29 | 12.36 | 11.42 | 9.43 | 6.49 |

  At c ≥ 2f the efficiency is still falling at generation 300.
- *Changing the noise directly.* Drawing M synthetic samples per real example changes the ESS as noise = f + (1 − f)/M
  predicts.

**Evidence in the language model.**
- Without an anchor, the from-scratch GPT degrades to 0.68N. With a faithful anchor it improves to 1.42N.
- With the growing anchor (warm start, matched dropout masks), it improves through all 20 generations on three
  seeds, to 3.44N.
- Drawing more synthetic samples at generation 7 (M = 1, 2, 3, 6) raises the ESS monotonically: 2.188, 2.206, 2.211,
  2.216N. Removing the synthetic noise entirely would recover about 0.03N per generation.

---

## 5. Cause 2: sampling bias

**The cause.** If the sampler is systematically off, the error it introduces does not average out. Truncating the
tails and shifting toward typical outputs are examples. Each generation inherits the bias and is corrected only by
its fresh fraction. The lineage therefore converges to a biased fixed point, and no trust schedule removes it.

**Prediction.**
- For a sampler whose mean is shifted by b, the lineage's error converges to (1 − f)b/f.
- For a sampler whose spread is shrunk by a factor T, its covariance converges to f/(1 − (1 − f)T) times the truth.
- Either way the ESS saturates where the real-data learning curve meets that error floor.

**Experiment.** 5-D Gaussian, optimal growing anchor, 200 runs, 300 generations, f = 0.2. An unbiased sampler reaches
12.5N.

| Sampler | m_eff/N at generation 10 / 50 / 300 | predicted plateau | final risk vs predicted floor |
|---|---|---|---|
| unbiased | 1.13 / 2.69 / 12.53 | none | — |
| mean shifted by 0.035 sd | 1.39 / 2.52 / 4.09 | 5.17 | 0.0124 vs 0.0098 |
| mean shifted by 0.05 sd | 1.34 / 2.02 / 2.46 | 2.56 | 0.0208 vs 0.0200 |
| mean shifted by 0.1 sd | 1.19 / 1.04 / 0.80 | 0.68 | 0.0676 vs 0.0800 |
| spread shrunk to 0.98 | 1.35 / 2.43 / 4.94 | 6.63 | 0.0103 vs 0.0076 |
| spread shrunk to 0.95 | 1.17 / 1.25 / 1.19 | 1.18 | 0.0437 vs 0.0442 |

A bias of a twentieth of a standard deviation is enough to turn "no collapse" into saturation at 2.5N. A tenth makes
the lineage degrade. This happens under the schedule that is optimal for noise, so sampling bias is a separate cause
from sampling noise. At the smaller doses the lineage is still descending toward its plateau at generation 300.

**In the language model** we sample at temperature 1, so the sampler is unbiased by construction. This cause is
therefore switched off in the language-model experiments, not measured there.

---

## 6. Cause 3: copy loss

**The cause.** Inheriting the previous model is itself a learning problem, and a network never copies exactly. Any
error made while copying is added to the inherited error every generation. It accumulates, and it caps the ESS at
about f/√(copy loss) (in units of N) under every trust schedule. Trust cannot compensate for an unfaithful copy.

**The copy-only control.** Give the learner no fresh data and let it minimise only the anchor. With an exact copy it
stays where it started; its drift per generation is the copy loss.

**Evidence** (TinyStories):
- **From scratch.** Re-learning the predecessor loses about 0.09 per generation even after doubling the training time
  and adding anchor contexts. Putting this measured loss into the equation predicts the learner's ESS to within 0.10N
  through generation 6, with no fitted parameter. The learner saturates as predicted.
- **Warm start with an ordinary teacher.** Dropout makes the anchor pull the student away from an exact copy. The
  control drifts by 0.11N per generation, and the learner stalls at 2.0N.
- **Warm start with matched dropout masks.** The control's test loss stays flat for 20 generations
  (2.2111 → 2.2105): copy loss is zero. The same learner then grows past the plateau, to 3.44N.

---

## 7. Cause 4: absorption loss

**The cause.** With sampling bias off, copy loss at zero, and the optimal trust schedule, the equation says the
lineage should reach 6.0N at generation 20. It reaches **3.44N** (three seeds, within 0.07N of each other). The gap
compounds from 6% at generation 3. WikiText-103 shows the same: 2.11N against 3.25N at generation 9.

What remains is how well the network *absorbs* a new batch of real data.

**The update-only control.** From the generation g − 1 model, train one update on that generation's fresh real
stories only, with no synthetic data, at the anchor strength the theory says is optimal. An ideal learner gains one
effective example per real example.

| Generation | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| gain per real story | 0.80 | 0.63 | 0.56 | 0.52 | 0.49 | 0.50 | 0.49 | 0.47 |

On WikiText-103 the gain falls from 0.64 to a low of 0.39 at generation 7, then recovers slightly to 0.43–0.47.

**It depends on history, not on quality.** The same update from a model *trained from scratch* to the same test loss
gains 0.89–0.96 per story. From the generation-6 lineage model it gains 0.50. A second seed gives 0.96 against 0.51.
Both models move equally far and fit the new stories equally well; the lineage model learns less of what transfers.

**What it is made of.** Three experiments at generation 7 agree that a lineage update uses about half the signal in
its batch and carries about twice the theory's noise:
- averaging four updates trained on different fresh batches;
- sweeping the anchor strength;
- varying the number of synthetic samples.

A simpler model, "the network just takes a shorter step", fails: it predicts 2.29N for a weak anchor (λ = 1), where
the measurement is 2.00N. So retuning the trust cannot repair absorption loss. In the fitted model the best possible
anchor gains at most 0.013N.

We tested this with a prediction recorded in advance. Generation 7 was repeated with the anchor set to λ = 1.75, the
value that would exactly compensate a network using half the signal. The shorter-step model predicted 2.248N, an
improvement on the lineage. The two-part model predicted 2.135–2.165N, slightly worse than the lineage. The
measurement is **2.130N**, against 2.188N for the lineage: the weaker anchor made it worse.

**What it is not.** The deficit survives changes to:
- the optimizer state;
- the batch size;
- weight decay;
- partial re-initialisation of the weights;
- the dropout level or the stopping point.

**Which level it produces.** Absorption loss slows growth and compounds. At generation 20 the efficiency is 0.31,
against 0.55 for the reference line. Whether it ends in vanishing efficiency is open: the equation puts the threshold
at a signal share of one half, and the measured share (0.46–0.58) sits right on it.

---

## 8. Do the four causes account for the collapse?

We check this at three stages. At each stage one more cause is active, and the ESS measures what it costs.

| Stage | Causes active | Result |
|---|---|---|
| Solvable models | sampling noise only | the equation predicts the ESS under every trust schedule (Section 4) |
| Solvable model, biased sampler | noise + bias | the lineage saturates at the predicted floor (Section 5) |
| Language model from scratch | noise + copy loss | the measured copy loss predicts the ESS within 0.10N through generation 6 (Section 6) |
| Language model, warm start, matched masks | noise + absorption (copy loss = 0, bias off) | the measured absorption covers each generation's shortfall (below) |

**The last stage, one generation in detail** (TinyStories, generation 6 → 7, in units of N):

| | |
|---|---|
| reference step | +0.242 |
| actual step | +0.134 |
| **shortfall** | **0.108** |
| predicted from the measured absorption | 0.131 |
| left over (the mixed batch absorbs slightly better than the real-only control) | −0.022 |
| copy loss | 0.000 |

The reference step already pays for the synthetic sampling noise.

**Across generations.** The same calculation predicts each generation's ESS to within 0.03N from generation 2 on,
on both datasets, with no fitted parameter.

---

## 9. How strong is the evidence?

**Strong:**
- the noise account and the trust experiment in solvable models;
- the bias floor in the solvable model;
- zero copy loss with matched masks, and the plateau predicted from measured copy loss;
- absorption depending on history, not quality (two seeds).
- absorption not being repairable by trust: a prediction recorded in advance and confirmed (Section 10.1).

**Weaker than it first looks:**
- **Per-generation prediction of absorption.** Each step is small, and a naive rule (repeat last generation's gain)
  predicts about as well. The per-generation match shows consistency; it does not rule out alternatives.
- **The long-run test failed.** We pre-registered a harder test: chain the measured absorption from generation 0
  and predict the whole trajectory. It over-predicts the gap by 27–40% on TinyStories (12–15% on WikiText).
  Absorption keeps declining over generations, and we cannot yet predict that decline.
- **Absorption may not be fully separate from synthetic data.** The real-data-only lineage still anchors on stories
  sampled from the previous model. A lineage with no model-sampled data anywhere (a weight-space penalty, EWC)
  absorbs better: 0.61–0.64 against 0.40 per story. Part of absorption loss may come from distilling on the model's
  own samples.
- **Sampling bias** is shown only in the solvable model.
- **"Central" is supported, "only" is not.** Absorption is defined by its control, so it could bundle more than one
  mechanism.

**Why networks absorb poorly is open.** A toy model reproduces the symptoms and has a known cause: linear regression
with a warm start, where a fixed penalty is re-applied every generation. The network's analogous regularisers
(dropout, weight decay) are ruled out, though. Two candidates remain:
- distillation on the model's own samples;
- the implicit preferences of warm-started gradient descent, related to loss of plasticity in continual learning.

---

## 10. Follow-up experiments

Five experiments address the gaps listed in Section 9. One has finished; three wait on checkpoints. For each, the
prediction was written down before running (`reports/position_tests_prereg_wave5.json`).

### 10.1 Can a better trust setting repair absorption loss? (done: no)

- **Question.** Section 7 claims that absorption loss has two parts: the network uses about half the signal of a
  batch, and it adds about twice the noise. If only the first were true, the network would simply be taking steps
  that are too short, and a weaker anchor (a longer step) would repair it.
- **What we ran.** Generation 7 of the main TinyStories lineage, with everything identical except the anchor
  strength, set to λ = 1.75 instead of 4.5.
- **Predictions, recorded in advance.** Shorter step: 2.248N. Two-part: 2.135–2.165N.
- **Result.** 2.130N, within the 0.03N tolerance of the two-part prediction and 0.118N away from the shorter-step
  one. The lineage's own anchor gives 2.188N, so the weaker anchor made things worse. No trust setting repairs
  absorption loss.

### 10.2 Is absorption loss caused by training against the model's own samples? (blocked)

- **Question.** Every lineage with low absorption so far used the KL anchor, and the KL anchor is evaluated on
  stories *sampled from the previous model*. So low absorption might come from repeatedly distilling on the model's
  own samples. That would make it partly a synthetic-data effect rather than a pure learner effect.
- **What we run.** We take a lineage that never saw a model-sampled story: fresh real data only, held to its
  predecessor by a penalty on the weights (EWC) at the same strength as the KL anchor. From its generation-6 model we
  run the same absorption test as in Section 7: one anchored update on unseen real stories, at two batch sizes
  (0.25N and 0.5N).
- **How to read the result.**
  - About 0.40 per story (like the KL lineage on real data only): absorption loss comes from anchored warm-started
    updates as such. It is a learner-side cause.
  - About 0.9 per story (like a from-scratch model): it comes from the model's own samples.
  - In between: both, and the position between the two ends gives the split.
- **Needs.** The generation-6 model of the EWC lineage (collaborator's run `ts2-ewc-strong-f50`, learner
  `we_ewcfresh4`).

### 10.3 Is absorption a property of how good the model is, or of how it was built? (blocked)

- **Question.** In the main lineage, absorption falls as the ESS rises. This is either because better models absorb
  less, or because each additional anchored generation damages absorption. The two readings predict different things
  for a lineage that reaches the same ESS by a different route.
- **What we run.** The absorption test at generations 2, 4 and 6 of two other lineages: the KL lineage trained on
  real data only, and the EWC lineage of 10.2.
- **How to read the result.**
  - If absorption at a given ESS matches the main lineage (within 0.05 per story), it depends on quality alone, and
    one curve predicts every lineage.
  - If the lineages differ by more than 0.1 at the same ESS, it depends on history. The size of the offset tells us
    how much each kind of update costs.
  - Either way, we then use each lineage's measured absorption to predict that lineage's own next generation. This
    is a stricter test than Section 8, because these lineages were not used to build the account.
- **Needs.** Generations 1–6 of the real-data-only KL lineage (`ts2-oracles-f50`, learner `wo_fresh`), and the
  generation-2, 4 and 6 models of the EWC lineage.

### 10.4 Does the absorption curve hold on a second seed? (blocked)

- **Question.** The per-generation absorption values in Section 7 come from one seed.
- **What we run.** The absorption test at generations 2, 5 and 8 of the same learner trained with a different seed.
- **How to read the result.** Within 0.05 per story of the first seed (0.63, 0.49, 0.47): the curve is a property of
  the learner, not of one run.
- **Needs.** Generations 1–8 of the second-seed lineage (`ts2-warmmatch2-f50`, learner `wm_grow`, seed 3101).

### 10.5 Sampling bias in the language model (not planned)

- **Question.** Section 5 shows the bias floor only in the solvable model.
- **What it would take.** A lineage whose synthetic stories come from a biased sampler (for example nucleus or
  low-temperature sampling). The copy-only and update-only controls would run alongside it, so the bias floor can be
  separated from copy and absorption loss.
- **Status.** This needs a decision on scope, because the current setting fixes sampling at temperature 1.

### Checkpoints needed from the collaborator's pool

All are under `~/orcd/pool/recursive-lm/` in the collaborator's account, which our account cannot read.

| Run | Learner | Files | Used by |
|---|---|---|---|
| `ts2-ewc-strong-f50` | `we_ewcfresh4_s3100` | `g02/model.pt`, `g04/model.pt`, `g06/model.pt`; `metrics.json` of g01–g06 | 10.2, 10.3 |
| `ts2-oracles-f50` | `wo_fresh_s3100` | `config.json`, `tasks.json`; g01, g03, g05: `model.pt`, `optimizer.pt`; g02, g04, g06: `anchor.npy`, `anchor_lengths.npy`, `metrics.json` | 10.3 |
| `ts2-warmmatch2-f50` | `wm_grow_s3101` | `config.json`, `tasks.json`; g01, g04, g07: `model.pt`, `optimizer.pt`; g02, g05, g08: `anchor.npy`, `anchor_lengths.npy`, `metrics.json` | 10.4 |

The simplest request is the whole g01–g06 folders of the first two learners and g01–g08 of the third, plus each
run's `config.json` and `tasks.json`.

---

## 11. Related work

- **Collapse.** Shumailov et al. (2024) separate statistical, expressivity and approximation errors. We turn this
  into measured quantities: the statistical part is sampling noise and sampling bias, and the approximation part
  splits into copying and absorbing.
- **Effective sample size.** Alemohammad et al. (2024) define one at the end point of a self-consuming loop;
  Kanabar & Gastpar give explicit versions for discrete estimation; Dohmatob et al. (2024) measure collapse through
  learning curves. We track the ESS per generation and attribute its losses to causes.
- **Real data in the loop:** Gerstgrasser et al. (2024); Bertrand et al. (2024); He et al.; Schaeffer et al.
- **Sequential learning:** Ash & Adams (2020); Dohare et al. (2024); Woodworth et al. (2020); Kirkpatrick et al.
  (2017).

---

## 12. Limitations

1. **Scale.** One small model (8.6M parameters) on two datasets (TinyStories, itself synthetic, and WikiText-103), for
   9–20 generations.
2. **Seeds.** Most single-generation language-model experiments use one seed. The lineages and the
   history-versus-quality test use two or three.
3. **Absorption is explained one generation at a time,** not as a trajectory.
4. **Absorption is defined operationally.** It may include forgetting during the update. The real-only update also
   takes half as many optimizer steps as a full generation.
5. **Sampling bias is not tested in the language model.**
6. **The reference schedule uses the true f.**
7. **The ESS depends on the learning curve used.** Two curves differ by about 0.008N.

---

## Appendix A. Glossary

| Term | Meaning |
|---|---|
| N, f | examples per generation; fraction of them that are fresh real data |
| m_eff (ESS) | effective sample size: the number of real examples a from-scratch model needs to match the test loss |
| efficiency η | m_eff divided by all real examples received so far |
| anchor, λ | a KL penalty toward the previous model, and its strength (the trust); step = 1/(1 + λ) |
| M | number of synthetic samples per real example |
| copy-only control | training with the anchor and no new data; measures copy loss |
| update-only control | one anchored update on fresh real data only; measures absorption |

## Appendix B. Absorption, per generation (TinyStories, seed 3100)

| Generation | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| gain per real story | 0.800 | 0.628 | 0.561 | 0.516 | 0.487 | 0.502 | 0.495 | 0.472 |
| predicted m_eff/N (one step) | 1.204 | 1.435 | 1.609 | 1.762 | 1.903 | 2.038 | 2.166 | 2.292 |
| measured m_eff/N | 1.268 | 1.464 | 1.632 | 1.785 | 1.921 | 2.054 | 2.188 | 2.316 |
| reference line | 1.25 | 1.50 | 1.75 | 2.00 | 2.25 | 2.50 | 2.75 | 3.00 |

Anchor sweep at generation 7 (m_eff/N):

| λ | 1 | 1.75 (predicted in advance) | 4.5 (lineage) | 16 | 64 |
|---|---|---|---|---|---|
| measured | 2.00 | 2.13 | 2.19 | 2.13 | 2.08 |
| "shorter step" model | 2.29 | 2.25 | 2.16 | 2.09 | 2.06 |
| half the signal, twice the noise | 2.00–2.01 | 2.14–2.17 | 2.17–2.19 | 2.11–2.12 | 2.07 |

## Appendix C. Where the numbers come from

- Results log: `reports/ESS_position_results.md`. Derivations: `reports/ess_theory_notes.md`.
- Sampling noise and trust: `gaussian/trust_sweep.py`, and the existing report (`writeup/final/main.tex`,
  tractable-model section).
- Sampling bias: `gaussian/bias_sweep.py` → `gaussian/results_bias/summary.json`.
- Copy loss: `writeup/final/main.tex` (language-model sections); `language_model/tinystory_v2/README.md`.
- Absorption: `language_model/tinystory_v2/engaging/probe_fork.py`; scores in `reports/position_tests.json`;
  pre-registrations in `reports/position_tests_prereg.json` and `reports/position_tests_prereg_wave5.json`.
- Naive baselines, the chained prediction and the two-part fit: `reports/ess_review/` (scripts and the review).
- Toy regression: `absorption/`.
