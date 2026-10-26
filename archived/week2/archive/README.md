# Historical experiments

- [Full original report](full_comparison/RESULTS.md): scheduled KL, selection
  heuristics, controls and negative results before presentation cleanup.
- `original_runs/{balanced,minority}`: complete original mixed-method NPZ files,
  validation settings, original JSON metadata and resumable raw shards.
- `MIGRATION.json`: SHA-256 hashes of the complete trajectory files retained
  byte-for-byte when results were grouped by method.
- `ORIGINAL_PROTOCOL.md`: historical protocol snapshot; its links use the old
  layout. The current [week2 index](../README.md) supersedes those paths.
- `plotting_full.py`: historical full-comparison renderer and shared CSV helpers.
- `run_original.py`: historical training-source snapshot. Current entry points
  are `week2.method1.run` and `week2.method2.run`.

The active Method 2 files contain only its lambda sweep and relevant controls.
Method 1 separately retains the original fixed-cardinality previous-reference
selector alongside the new threshold-based experiment. Removing a curve from
the main presentation has not deleted its underlying research record.
