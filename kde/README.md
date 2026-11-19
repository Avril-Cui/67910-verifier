# Fixed-budget Gaussian KDE experiment

Use the same 200-row protocol: generation 0 has 200 real observations;
every later mixed batch has 160 own-model synthetic observations and 40 fresh
real observations. Compare fresh-only fitting on 200 new real observations,
unregularized mixed KDE, and constant previous-density KL regularization.
There is no row selection, raw-data archive, provenance input, or mixture-ratio
input to the estimators. The density grid is fixed-size model state.

## KDE-specific objective

Ordinary KDE is a kernel-smoothed empirical distribution, not a raw-data
maximum-likelihood fit. We therefore explicitly use the **smoothed** data loss:

$$\widehat q_{n,h}(v)=\frac1N\sum_{i=1}^N K_h(v-v_i),$$

$$p_{n+1}=\arg\min_p\left\{-\int\widehat q_{n,h}(v)\log p(v)\,dv
+\lambda D_{\mathrm{KL}}(p_n\|p)\right\}
=\frac{\widehat q_{n,h}+\lambda p_n}{1+\lambda}.$$

The last equality is exact over unrestricted densities; the implementation
solves its discretized probability-simplex counterpart exactly. With lambda
zero it reduces to ordinary KDE. This is a kernel-smoothed extension of Method
2, not a claim that averaging KDEs minimizes the raw likelihood objective used
for logistic and Gaussian fitting. Fixed-bandwidth smoothing can accumulate
through synthetic recursion; KL need not remove that bias.

## Numerical representation and evaluation

Start with the bimodal distribution $0.65\mathcal N(-2,0.7^2)+0.35\mathcal N(2,1)$
to exercise non-Gaussian density fitting. The actual simulator law is its cell
mass approximation on 512 uniform bins in $[-16,16]$, normalized on this domain
and uniform inside each bin. Cell masses use eight-point Gaussian quadrature.
Its mean and variance are approximately $-0.6$ and $4.3085$.
The estimator bins observations, applies a Gaussian kernel by zero-padded FFT,
and normalizes on the same support. Negative FFT roundoff is floored at
$10^{-300}$. Synthetic draws come from each learner's represented density.
Boundary mass is recorded; wider/finer-grid checks distinguish artifacts from
behavior. This is a one-dimensional KDE extension; Gaussian fitting elsewhere
is multivariate. High-dimensional KDE is not implemented.

All three curves share a bandwidth selected on independent fresh-only validation
loss. The saved study chose $h=0.4$ from $\{0.15,0.25,0.4\}$; the grid is now
$\{0.15,0.25,0.4,0.5,0.6,0.8,1\}$, and `python3 -m kde.run --bandwidth-validation` reruns only this
selection and writes `results/bandwidth_validation.json` ($h=0.4$ is still the minimizer). Then select Method 2's constant
$\lambda\in\{1,10,30\}$ on mixed validation loss. Use 30 validation trajectories
(seed 122025), 200 independent test trajectories (seed 132025), and 100 updates.
Do not tune from test curves. Validation evaluates unsmoothed held-out observations.
Fresh-only is a per-round estimator, not a real-data learner with memory.

Report grid KL, reverse KL, TV, JS, Hellinger, exact Wasserstein-1 between the
represented piecewise-uniform laws, mean error and full represented variance.
Grid KL approximates continuous Gaussian-mixture-to-model KL; it is not labeled
an analytic continuous-distribution result. Image FID and classifier precision/
recall are not applicable density metrics here. Raw mass arrays are saved in
float32; scalar metrics are computed from float64 training state.

```bash
python3 -m unittest kde.tests -v
python3 -m kde.run --out /tmp/kde-new
python3 -m kde.run --plot-only
python3 -m kde.audit
```

`python3 -m kde.growing_simulate` re-simulates the saved test trajectories for 300 generations with a
fourth learner whose anchor grows as $\lambda_n=(1+nf^2)/f-1$ (pass `methods=METHODS + (GROWING,)` to
`simulate`) and writes scalar metrics for all four learners to `results_growing/`. Here the growing
anchor does worse than the constant one at every generation (grid KL $0.084$ against $0.058$ at
generation 100, $0.091$ against $0.088$ at generation 300): its strength stays below 30 for the first
130 generations, so it approaches the smoothing-bias fixed point sooner, and both end near it.

Outputs: `results/kde.png`, `results/summary.csv`, `results/run.json` (both
validation sweeps, settings, seeds, source hash), and `results/trajectories.npz`.
The saved-data audit independently checks all generations of eight declared
trajectories with direct dense Gaussian kernels (2,424 density checks), verifies
every saved training count, and repeats those eight runs on twice as many bins.

[Result report](../reports/kde.md) · [Combined results](../reports/SUMMARY.md).
