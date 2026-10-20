# Method 3: complementary frozen verifiers

Method 3 in the project plan gives every candidate to every frozen binary
verifier. Candidates are ranked by total approvals; exactly k are selected,
with uniform random tie breaking. This is approval voting, not a majority cutoff
or ranking by continuous label error. Candidates must receive at least one
approval to qualify. If fewer than k qualify in any trajectory, the run fails;
zero-approval candidates are never selected.

## Imperfect verifier definition

Section 2 of [Yi et al. (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/file/29806b2e4dcb35e42abed21d43e2b7d8-Paper-Conference.pdf)
models knowledge as a ball centered at w_j with radius r_j. Its frozen decision is

    v_j(x,y) = 1{ |y - x @ w_j| <= r_j * ||x|| + slack_j }.

The paper assumes the ball contains the true parameter: ||w_j-w_star|| <= r_j.
The center's distance from truth measures bias. The radius and noise tolerance
(slack) are separate quantities; a small parameter bias does not imply a fixed
absolute label-error threshold for every input.

In this controlled simulation, w_j = w_star + delta_j, with fixed offsets shared
across trajectories and generations. Ground truth constructs the centers; the
selection function sees only inputs, generated labels, and those frozen centers.
This is a simulated imperfect verifier, not a verifier learned from independent
training data. The default bias norm is 0.1, radius 0.1, and slack 0.1. For
isotropic Gaussian inputs, a bias norm of 0.1 means RMS prediction displacement
of 0.1. It does not mean every prediction differs by at most 0.1.

Offsets have equal norms and configurable pairwise cosine. Cosine 0 gives
orthogonal offsets; cosine 1 gives identical offsets. Intermediate values mix
one shared direction with orthogonal private directions, requiring d >= J+1.
This controls parameter geometry, not binary mistake correlation. Candidate
approval rates, pairwise disagreement, and Jaccard overlap are recorded.
Changing bias above radius is allowed as a misspecification experiment, but
`run.json` records that the paper's truth-containing-ball assumption fails.

## Comparisons and reproduction

```bash
python3 -m tests.test_method3
python3 run_method3.py --N0 50 --M 1000 --d 10 --k 35 \
  --verifiers 3 --bias 0.1 --radius 0.1 --slack 0.1 --cosine 0 \
  --gens 10 --seeds 500 --validation-seeds 200 --seed 0 \
  --out results/method3
```

The saved Variant B results extend this configuration to 50 generations using
`--variant B --gens 50`. Its run metadata is saved in `run_B.json`;
`run.json` describes the original 10-generation run, including Variant A.

Both A and B run replacement, accumulation, and normalized replenishment, with
fixed inputs and retained historical labels, exactly as the baseline protocol.
No KL penalty is applied. All methods have the same candidate and training
budgets, initial data, and simulation random streams. Comparisons include:

- Uniform random selection of k candidates.
- The existing privileged oracle: threshold 0.1, then uniform k passing rows.
- Each constituent imperfect verifier: uniform k passing rows.
- Method 3: top k by approvals from all J verifiers.
- An identical-verifier control: J copies of the first constituent.

Single verifiers and the oracle fail explicitly if fewer than k candidates pass;
voting fails if fewer than k candidates receive at least one approval. Identical
voting matches the first single verifier, including its shortage behavior.
M=1000 was sufficient for the saved configuration, but does not guarantee
sufficient approvals for other thresholds, biases, seeds, or generations. Ensemble inference uses J decisions per candidate,
so equal candidate budgets do not imply equal verifier compute or information.

A separate validation stream (seed + 10000) chooses the best single verifier by
final mean parameter error for each variant and regime. Test outcomes of every
single verifier are exported; the plots highlight the validation-selected one.
The saved CSVs contain mean, standard error, median, and quartiles of error,
estimated variance, eligibility, and voting diagnostics. Generation 1 has no
verification; voting diagnostics begin at generation 2. For voting, eligibility
means at least one approval. Variant A plots excess test error only, with means and one-standard-error bands.
Variant B plots estimated noise variance above excess test error, with solid
medians, dashed means, and mean ± one-standard-error bands. Error is normalized by initial expected error and
variance by the true noise variance.
`run.json` records parameters, exact offsets, and validation choices.

Diverse parameter biases need not yield complementary decisions or beat the
best single verifier. The ensemble is the plan's proposed experiment, not a
consequence proved by Yi et al. Their block-structured design and accepted-count
assumptions do not establish a bound for this fixed Gaussian candidate pool or
this approval-voting ensemble. Inspect error and residual variance together:
low parameter error alone does not establish preservation of label noise.

## Saved default run

The saved results use 500 test trajectories and 200 independent validation
trajectories, with 10 generations for A and 50 for B.
Final mean squared parameter errors are:

| Variant | Regime | Validation-selected single | Voting |
| --- | --- | ---: | ---: |
| A | Replacement | 0.03443 | 0.01886 |
| A | Accumulation | 0.01360 | 0.00810 |
| A | Replenishment | 0.01850 | 0.01388 |
| B | Replacement | 0.04615 | 0.02578 |
| B | Accumulation | 0.01057 | 0.00421 |
| B | Replenishment | 0.01769 | 0.01402 |

Voting improved final mean parameter error over every constituent in this run.
Identical voting matched single_0, and no selected row had zero approvals.
Voting also reduced residual variance relative to the individual verifiers;
these results do not establish distribution preservation or a universal benefit
from ensembles. See the CSV standard errors and quantiles for sampling variation.
