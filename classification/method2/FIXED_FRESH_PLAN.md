# Fixed fresh-data supply with growing synthetic arrivals

Status: the main growing-arrival transfer experiment is implemented separately
in [growing/README.md](growing/README.md), with results in
[growing/results/RESULTS.md](growing/results/RESULTS.md). Other proposed controls
below remain follow-up experiments. Earlier completed studies are preserved.

## Motivation and evidence

The current study already adds a fixed 40 real observations per recursive round.
Its fraction stays constant because it also generates a fixed 160 synthetic rows.
The new ingredient must be growing synthetic supply, not merely fixed real supply.

There is evidence of changing AI-content prevalence, but the sources examined do
not establish a universal law mapping calendar time to the synthetic fraction in
an actual training corpus:

- [Dolezal et al. (2026), The Impact of AI-Generated Text on the Internet](https://arxiv.org/abs/2604.26965)
  classify roughly 35% of newly published websites as AI-generated or AI-assisted
  by mid-2025. This is detector-based prevalence, including assisted content,
  rather than a count of purely synthetic training tokens.
- [Graphite (May 2026)](https://graphite.io/five-percent/research/ai-now-writes-as-many-online-articles-as-humans-do)
  finds a recent plateau near 50% for primarily AI-generated articles in its
  selected Common Crawl sample. This differs in sampling and definitions from
  the previous study and argues against treating perpetual exponential growth
  as an established empirical fact.
- [ForTIFAI (npj Artificial Intelligence, 2026)](https://www.nature.com/articles/s44387-026-00127-w)
  provides a close experimental precedent: regenerate the previous stage's
  dataset, append a fixed-size fresh human-written block, and retrain. Training
  size grows while the fresh-real share decreases roughly inversely with stage.
  Its Section “Model collapse evaluation framework” and Algorithm 1 motivate
  the proposed recursion below. This is an adaptation of its experimental
  design, not an empirical prediction of web growth or an adoption of its losses.

Keep publication prevalence, accumulated content stock, and the learner's sampled
training distribution distinct. AI-assisted human writing also does not map
exactly onto our binary real/synthetic label mechanism.

## Primary protocol

Here $n=0$ denotes initialization on 200 trusted real observations. The first
mixed arrival batch is $n=1$; this corresponds to generation 2 in the existing
saved results, which number initialization as generation 1.

At each recursive round receive exactly $r=40$ new real observations and
generate

$$s_n=160+40(n-1),\qquad n\ge1.$$

The first arrival batch therefore matches the existing 40-real/160-synthetic
condition. After that, the number of synthetic rows equals the previous arrival
batch's total size, reproducing the regenerate-and-add size recurrence:

$$B_n=r+s_n=200+40(n-1),\qquad B_{n+1}=B_n+r.$$

With real distribution $P_\star$ and synthetic labels sampled stochastically from
the learner's own previous model, the arrival distribution is

$$
Q_n=\alpha_nP_\star+(1-\alpha_n)P_{\theta_{n-1}},
\qquad \alpha_n=\frac{r}{B_n}=\frac1{n+4}.
$$

| Recursive round $n$ | Fresh real rows | Synthetic rows | Real share | Synthetic share |
|---:|---:|---:|---:|---:|
| 1 | 40 | 160 | 20.00% | 80.00% |
| 10 | 40 | 520 | 7.14% | 92.86% |
| 50 | 40 | 2,120 | 1.85% | 98.15% |
| 100 | 40 | 4,120 | 0.96% | 99.04% |
| 200 | 40 | 8,120 | 0.49% | 99.51% |

This deliberately tests severe dilution. Index $n$ counts equal arrival periods,
not a calibrated number of months or years. Give all methods the same trusted
initial sample and paired arrival inputs, origin assignments, label uniforms,
and any subsampling indices. Each learner produces its own synthetic labels.
Origins and $\alpha_n$ remain unavailable to the update function. No oracle
label verifier or source detector is introduced.

Start with fresh Gaussian inputs and balanced/minority prevalences. Keep the
true relationship stationary to isolate dilution; covariate or concept drift
would be separate extensions. Reuse 200 paired test trajectories if feasible;
a growing full-history baseline will require substantially more computation.

## Growing archive versus current arrivals

Arrival-only methods receive the current $B_n$ rows; the initial dataset is not
reinserted into their supervised loss. A separate full-history baseline stores
all original observations and all subsequent arrival batches. Its real share is

$$
\alpha_{\mathrm{archive},n}
=\frac{200+nr}{200+nr+\sum_{j=1}^n s_j}.
$$

This is different from $\alpha_n=r/(r+s_n)$. Reuse of a past real observation does
not count as newly received real data. All older synthetic batches retain their
historical generators rather than being relabeled by the current model in the
archive baseline. The regenerate-and-add analogy describes the new-arrival size
and generation process, not the full-history baseline's memory rule.

## Comparisons that separate dilution from scale

1. **Fixed-size control:** the original 40-real/160-synthetic arrival protocol.
2. **Growing arrivals, fixed real supply:** the primary recurrence above. Every
   compared learner sees the same number of observations in a given round.
3. **Slower dilution:** $s_n=160+4(n-1)$. Real share falls from 20% to about 4%
   over 200 recursive rounds. This is a sensitivity setting, not a measured law.
4. **Fixed training budget, growing available arrivals:** uniformly sample 200
   rows from each primary arrival batch, without using origins. Available fresh
   supply is still 40, but expected fresh rows actually read are $200\alpha_n$.
   Do not force 40 real rows into that sample: doing so would require provenance.

The fourth arm distinguishes population dilution from allowing increasingly
large training batches. Plot results against generation, cumulative newly
available real observations, and processed training rows. Do not interpret
sample counts as equal wall-clock compute for Newton and gradient algorithms.

## Methods and schedules

Compare unfiltered arrivals, full-history training where feasible, constant
previous-model KL, the existing power-law KL schedule without averaging,
plain-gradient controls, frozen initial, and a real-only oracle. The oracle
accumulates the initial real sample and all 40 new real rows per round solely
for evaluation; provenance is never exposed to the other methods.

Do not assume the previously successful power schedule remains best. Under the
same simulator assumptions as the previous literature plan, the unpenalized
arrival gradient at its generating model satisfies

$$\mathbb E[\widehat g_n\mid\theta_{n-1}]
=\alpha_n\nabla R_\star(\theta_{n-1}).$$

This is our derivation. With $\alpha_n\asymp n^{-1}$, a decreasing step
$\eta_n\asymp n^{-\nu}$ has a finite cumulative corrective scale

$$\sum_n\eta_n\alpha_n<\infty\qquad(\nu>0).$$

Thus cooling an update and simultaneously diluting the signal can preserve
initial error. This calculation motivates a slower schedule; it is not a
convergence proof for predictive-KL fits or for the ridge-penalized objective.

An additional predeclared candidate is logarithmic cooling,

$$
\eta_n=\eta_1[1+\log n]^{-a},\qquad
\lambda_n=(1+\lambda_1)[1+\log n]^a-1,
\qquad a\in\{0.6,0.8\}.
$$

In an idealized gradient model with $B_n\asymp n$, gradient-noise variance of
order $1/B_n$, and bounded relevant curvature, these exponents balance
$\sum_n\eta_n\alpha_n=\infty$ with
$\sum_n\eta_n^2/B_n<\infty$. The finite-reference KL and actual fitted process
need their own analysis. The schedule uses round index, not hidden origins or
mixture ratio. Retain fixed ridge initially and measure its bias separately.

Use two clearly labeled evaluations: transfer the old selected settings
unchanged, then allow equal-budget independent validation under each new
environment. Never select hyperparameters using within-trajectory test loss.
Do not include early arithmetic averaging as the main method given its observed
200-generation failure; a later burn-in would be a separate predeclared ablation.

## Outputs

Report paired excess cross-entropy, Brier score, minority recall, teacher-aligned
prediction variance, and conditional Bernoulli variance with uncertainty across
independent trajectories. Include arrival and archive mixture fractions as
simulator diagnostics, observation counts, and late-window changes. Preserve
all fixed-ratio results and label this as a distinct diminishing-real-share
experiment, not as a verified forecast of future web composition.
