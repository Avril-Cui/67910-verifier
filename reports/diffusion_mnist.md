# MNIST diffusion pilot

Unconditional 32×32 DDPM; 10,000 images per fit; 2,000 fresh + 8,000 own-model images for mixed fits. Students restart from random weights. Method 2 uses normalized transition KL with λ=1.

Planned horizon: generation 10. Fresh-only ends at generation 3; any later generations continue the two mixed lineages using previously unseen real images within each lineage. These images may have appeared in the separate fresh-only baseline. Classifier, validation, and test data remain reserved. The original fit configuration is unchanged; `continuation.json` records the extended data allocation.

Generation-0 validation passed: **True**. Visual assessment: Inspected the new grid: ten rows labeled 0 through 9, ten first-occurrence samples per predicted class, with varied digit shapes. Most examples are recognizable; some are malformed or ambiguously classified. Also inspected the original ungrouped first 100 samples and nearest-training pairs. Grouping changes presentation only, with no confidence filtering and no change to the 2000-image numerical evaluation.

The feature distance uses a separately trained MNIST classifier, not Inception features. Transition KL is not image-distribution KL. One seed provides no across-run uncertainty.

MMD² uses the unbiased polynomial-kernel estimator with kernel `(aᵀb/128 + 1)³`, averaged over 20 subsets of 1,000 samples. Negative estimates are retained. Precision and recall use [Kynkaanniemi et al. (2019)](https://arxiv.org/abs/1904.06991) with k=3, Euclidean distances in the same unnormalized 128-dimensional classifier features, and all 2,000 real / 2,000 generated examples. Precision is the generated fraction inside the union of real-neighbor balls; recall is the real fraction inside generated-neighbor balls. These are generative support metrics, not digit-label classification precision/recall. The real reference set is fixed across methods and generations within each split; all curves share generation 0. Higher precision/recall and lower MMD² are preferred. No error bars imply uncertainty across training seeds; only one seed was run.

The displayed grid has rows 0–9 according to the frozen classifier, with the first ten examples per predicted digit and no confidence filtering. Metrics use all 2,000 samples; `random_samples.png` retains the original first 100 images.

## Validation results

| Generation | Method | Classifier-feature MMD² | Precision | Recall | Confidence ≥0.9 | Class entropy | Denoising loss |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | initial | -49.06557 | 0.8165 | 0.8990 | 0.928 | 2.2981 | 0.01816 |
| 1 | fresh_only | 285.12895 | 0.8145 | 0.8965 | 0.925 | 2.2931 | 0.01817 |
| 1 | mixed_unregularized | 472.20042 | 0.7855 | 0.8945 | 0.909 | 2.2924 | 0.01867 |
| 1 | method2 | 389.06539 | 0.8060 | 0.8895 | 0.910 | 2.2920 | 0.01898 |
| 2 | fresh_only | 172.73105 | 0.8205 | 0.9030 | 0.916 | 2.2976 | 0.01809 |
| 2 | mixed_unregularized | 1042.20470 | 0.7520 | 0.8900 | 0.886 | 2.2876 | 0.01894 |
| 2 | method2 | 894.09396 | 0.7780 | 0.8820 | 0.887 | 2.2936 | 0.01936 |
| 3 | fresh_only | 447.60305 | 0.8150 | 0.9085 | 0.923 | 2.2943 | 0.01809 |
| 3 | mixed_unregularized | 1219.22087 | 0.7335 | 0.8580 | 0.880 | 2.2844 | 0.01914 |
| 3 | method2 | 1292.67061 | 0.7640 | 0.8680 | 0.883 | 2.2832 | 0.01962 |
| 4 | mixed_unregularized | 1709.44663 | 0.7070 | 0.8675 | 0.859 | 2.2865 | 0.01936 |
| 4 | method2 | 2218.01943 | 0.7450 | 0.8630 | 0.872 | 2.2794 | 0.01985 |
| 5 | mixed_unregularized | 1336.96151 | 0.6955 | 0.8840 | 0.857 | 2.2850 | 0.01953 |
| 5 | method2 | 1971.73595 | 0.7345 | 0.8685 | 0.869 | 2.2756 | 0.02001 |
| 6 | mixed_unregularized | 2265.95763 | 0.6730 | 0.8555 | 0.845 | 2.2746 | 0.01959 |
| 6 | method2 | 2751.01167 | 0.7125 | 0.8460 | 0.869 | 2.2716 | 0.02017 |
| 7 | mixed_unregularized | 2389.27787 | 0.6660 | 0.8560 | 0.836 | 2.2716 | 0.01968 |
| 7 | method2 | 3415.53608 | 0.7205 | 0.8335 | 0.859 | 2.2640 | 0.02036 |
| 8 | mixed_unregularized | 2479.62741 | 0.6825 | 0.8475 | 0.825 | 2.2703 | 0.01967 |
| 8 | method2 | 3399.18211 | 0.7190 | 0.8605 | 0.855 | 2.2573 | 0.02044 |
| 9 | mixed_unregularized | 2826.03707 | 0.6635 | 0.8705 | 0.821 | 2.2689 | 0.01977 |
| 9 | method2 | 4029.90701 | 0.7010 | 0.8450 | 0.837 | 2.2589 | 0.02055 |

![Trajectories](../diffusion/results/mnist/trajectories.png)

![Initial samples](../diffusion/results/mnist/generation_0/evaluation/samples.png)

Full configurations, checkpoint lineage, images, timings, audits, and per-digit frequencies are saved in `diffusion/results/mnist/`.
