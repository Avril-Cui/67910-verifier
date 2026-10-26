# Method 3: retained for future work

The fixed-budget logistic, KDE and Gaussian extensions of Method 3 are not
implemented. No new Method 3 experiment was run during this reorganization.

The existing linear-regression implementation of complementary frozen verifiers
and approval voting is preserved with its dependencies and historical settings:

- [Original mathematical definition and results](../archived/docs/method_3.md)
- [Original runner](../archived/run_method3.py)
- [Saved results](../archived/results/method3/)
- [Original tests](../archived/tests/test_method3.py)

To use the historical runner, run it from the archive directory so its original
imports and relative result paths resolve:

```bash
cd archived
python3 run_method3.py --help
python3 -m tests.test_method3
```

Porting its verifier assumptions to the current distributions and fixed-budget
protocol is future work. The old linear results are not current-protocol evidence.
