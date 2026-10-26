# Method 2: extending replenishment to 200 generations

The rolling-reference, arrival-loss variant continues improving beyond generation
50, then becomes close to flat around generations 100–150. At generation 200 its
mean excess cross-entropy is about 0.0036–0.0037 across all four conditions. It is
14–22% below unregularized full-history training and now also below the earlier
online-gradient baseline in each condition. This updates the ranking observed
at generation 50; it does not establish permanent superiority.

See the [complete checkpoint tables and paired SEs](results_200/RESULTS.md),
[full 200-generation figure](results_200/overview.png), and
[view after generation 50](results_200/after_generation_50.png).

## Controlled extension

- Extend only the main `arrivals_previous` Method 2 policy and its baselines.
  The other Method 2 variants remain in the original 50-generation study.
- Keep lambda 10, imported from the original independent validation choices;
  perform no new tuning. Keep the online-gradient baseline's step at 0.1.
- Keep 200 test trajectories, original seeds and test contexts, five features,
  200 initial/arrival examples, and 256 unlabeled KL contexts. Generation 1 is
  initialization, followed by 199 updates.
- Evaluate balanced/minority prevalence and fixed/fresh input designs. The
  simulator still supplies 20% real replenishment arrivals, hidden from learners.
- Preserve every original 50-generation output. Check the first 50 extended
  generations against the saved parameters and evaluation losses. The maximum
  absolute prefix difference is **zero in all four cases**.

## Interpretation

Most additional Method 2 improvement occurs before approximately generation 150.
Its changes between the final two 50-generation windows are small relative to
their paired SEs. Individual endpoints fluctuate; for example, the fresh balanced
mean is lower at generation 150 than at 200, but its window-average change is
0.000021 with paired SE 0.000119. This does not establish sustained deterioration.

The flattening is consistent with a fixed-strength online method approaching a
variance floor. Full-history training continues improving more clearly in the
late windows and could eventually change the ranking. The finite run does not
prove convergence, a nonzero asymptotic floor, or avoidance of collapse forever.
The real-only oracle continues to improve and remains substantially better.

Additional generations also bring additional fresh real observations in this
replenishment protocol; improvement does not imply that self-generated labels
alone create information about the true distribution.

## Reproduce

Variance diagnostics are available in [results_200/VARIANCE.md](results_200/VARIANCE.md):
the implied conditional Bernoulli variance and prediction variance across
independent training runs. They are computed from saved parameters, with no
retraining or retuning. Reproduce them with
`python3 -m classification.method2.variance`.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m classification.method2.long_horizon --workers 4
python3 -m classification.method2.long_horizon --plot-only
python3 -m classification.method2.audit --out classification/method2/results_200
```

The separate `results_200` directory stores trajectories, generations
50/100/150/200, paired comparisons, and late-window changes. The window analysis
averages within each trajectory first, then computes SEs across independent
trajectories; adjacent generations are not treated as independent observations.
Saved audits reconstruct 159,200 empirical KL penalties. Six Method 2 tests pass,
including the new horizon-prefix check; the eight original classification tests
also pass. A zero-weight-row optimization makes arrival-only fitting independent
of archive size without changing its objective; actual saved prefixes verify
that it leaves the original trajectories unchanged.
