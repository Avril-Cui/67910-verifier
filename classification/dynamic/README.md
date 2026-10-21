# Moving-reference Method 1: replenishment experiment

This separate experiment preserves the original whole-pool implementations and
results. It tests arrivals-only selection with protected history and three KL
references: frozen, an unconditional exponential moving average (EMA), and an EMA
updated only after an empirical validation-improvement check. None receives row
origins or the real/synthetic mixture fraction. The simulator uses a 20% real
arrival fraction; the algorithm does not know it.

## Information and data budget

Each trajectory starts with 200 trusted real examples. Reserve the last 40 as a
fixed labeled validation set $V$; fit the initial model on the first 160. The same
split is used for all three selectors, their random controls, and the split-data
unfiltered baseline. Only the gated reference uses the 40 validation labels.
Also show unfiltered training and a frozen model fitted on all 200 examples:
these use the same total initial label budget, but devote all of it to fitting.
The real-only oracle is evaluation-only and uses all 200 initial examples plus
all genuinely real arrivals.

Use the existing logistic model: five Gaussian features, slope norm 1.5, an
intercept calibrated to 50% or 10% positive prevalence, and ridge $10^{-4}$
including the intercept. There are 50 generations, 200 arrivals per update, and
200 test trajectories per condition. Repeat both fixed and fresh arrival input
designs. Generation 1 is the initial fit, followed by 49 updates. In the fixed
design, new labels reuse all 200 initial input locations, including validation
input locations; validation labels themselves never enter selected training.

## Selection and reference update

Let $H_{n-1}$ contain initial training data plus accepted past arrivals. Only
current arrivals $A_n$ may be deleted. Rejected rows are never reconsidered.

$$
\max_{S\subseteq A_n}|S|
\quad\text{subject to}\quad
\frac1{|R_X|}\sum_{x\in R_X}
D_{\mathrm{KL}}\!\left(
\operatorname{Bern}(r_{n-1}(x))\,\middle\|\,
\operatorname{Bern}(p_{\widehat\theta(H_{n-1}\cup S)}(x))
\right)\le\delta.
$$

Here $R_X$ has 256 independent unlabeled Gaussian contexts. The selector follows
one influence-ranked deletion path with at most 24 deletion blocks and exact
refits at every visited subset. This is approximate count maximization. Empty
admission is allowed; all history remains. If the path finds no feasible subset,
admit nothing and preserve the previous fitted model. No threshold relaxation
is used, to isolate the reference policy.

For a fitted candidate $p_n$, compare three policies:

- **Frozen:** $r_n=r_0$.
- **EMA:** $r_n=(1-\eta)r_{n-1}+\eta p_n$ after every nonempty feasible admission.
- **Gated EMA:** perform the same update only when validation improvement passes
  the following paired check; otherwise keep $r_n=r_{n-1}$.

$$
d_i=\ell(p_n(x_i),y_i)-\ell(r_{n-1}(x_i),y_i),
\qquad
-\overline d>2.58\,\frac{s_d}{\sqrt{|V|}}+10^{-4},
\qquad \eta=0.2.
$$

The EMA averages predictive probabilities, not logistic coefficients, so its
reference need not itself be a logistic model. The fitted learner remains an
ordinary logistic model trained only on selected data. A failed promotion gate
holds the reference fixed; it does not veto an otherwise feasible training
update. No true risk, true labels for synthetic rows, or test feedback is used.

The paired gate is a heuristic: repeated adaptive reuse of the same 40 labels
means its nominal SE multiplier is **not** a sequential confidence guarantee.
Forty labels also provide little feedback for a 10% minority class. Holdout
overfitting and noisy gate decisions must be assessed on independent test data.

## Evaluation and controls

Tune each policy's fixed threshold separately over $\{.001,.005,.02,.08\}$ on 30
independent trajectories (seed 20000), minimizing final sampled cross-entropy on
1,024 independent clean evaluation examples. These tuning labels are unavailable
to the within-trajectory gate. Fix $\eta$ and gate parameters before tuning.
Test trajectories use seed 0 and 4,096 independent contexts; primary test excess
cross-entropy integrates labels using simulator truth, for evaluation only.

Each selector has an autonomous matched random learner. Match arrival admissions
exactly at every generation and trajectory, keep that random learner's own
accepted history, and generate its synthetic labels from its own previous fit.
All learners share exogenous inputs, origin assignments, and sampling uniforms.
Report paired final-loss differences, admission rates by hidden origin (audit
only), reference promotions, reference drift, Brier score, and predictive entropy.
There is no independent Gaussian variance parameter in this logistic experiment.

## Reproduce

From the repository root, using a Python environment with NumPy and Matplotlib:

```bash
OPENBLAS_NUM_THREADS=1 python3 -m classification.dynamic.tests
OPENBLAS_NUM_THREADS=1 python3 -m classification.dynamic.run --workers 4
python3 -m classification.dynamic.run --plot-only
python3 -m classification.dynamic.audit
```

Saved outputs include each case's threshold sweep, configuration/code signature,
full trajectories, test curves, final means/SEs and paired comparisons, plus
combined figures. Predictive references are stored losslessly as promotion events;
use `classification.dynamic.storage.load(path)` to reconstruct full arrays.
See [results](RESULTS.md).

## Related mechanisms, not guarantees for this experiment

- [TRPO (Schulman et al., 2015)](https://proceedings.mlr.press/v37/schulman15.html)
  uses a moving KL trust region in reinforcement learning, with an explicit
  reward-based objective. Its policy-improvement results do not transfer here.
- [Mean Teacher (Tarvainen and Valpola, 2017)](https://proceedings.neurips.cc/paper_files/paper/2017/hash/68053af2923e00204c3ca7c6a3150cf7-Abstract.html)
  motivates averaging an evolving teacher, but averages model weights and studies
  semi-supervised learning, not recursive mixed-data batch selection.
- [The Ladder (Blum and Hardt, 2015)](https://proceedings.mlr.press/v37/blum15.html)
  studies adaptive holdout feedback. We have not implemented its algorithm or
  claimed its guarantees for the heuristic promotion gate.
