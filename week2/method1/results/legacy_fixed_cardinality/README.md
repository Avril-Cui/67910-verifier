# Earlier previous-model selection: fixed cardinality

This is the original week2 experiment, preserved separately. It minimizes KL to
the previous model over heuristic candidates of **exactly 200 rows**, without a
threshold, cap, or skipped update. It is not the new threshold-based Method 1.

At round 100, the original mean excess CE was 0.294031 (balanced) and 0.196583
(10%-positive condition), versus 0.003755 and 0.003688 for constant-KL loss on the
same seed-72025 cohort. Those failures are retained for research traceability.

Each case folder contains the original parameters, metrics and selected indices
for the previous-model selector and its reference controls. Original complete
mixed-method runs are in `week2/archive/original_runs`;
see [the full historical report](../../../archive/full_comparison/RESULTS.md).
