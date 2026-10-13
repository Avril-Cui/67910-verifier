## To-do: Dataset size under verification

**Current (Option A):** One synthetic label per input; the verifier keeps or discards it. The training-set size varies and is not controlled.

**Later (Option B):** Once the other parts are done, regenerate rejected labels (up to a maximum number of tries) so every method trains on the same number of points.
- [ ] Implement regenerate-until-accepted for each input
- [ ] Baseline: random acceptance with the same number of tries
- [ ] Compare A vs. B to check whether the shrinking dataset affects the results