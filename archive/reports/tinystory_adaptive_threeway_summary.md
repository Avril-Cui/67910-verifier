Evidence-adaptive anchor: paired one-generation probe

| Seed | Arm | Validation NLL | Test NLL | m_eq/N | Gain / fresh | KL to teacher (validation) |
|---|---|---:|---:|---:|---:|---:|

Pending tasks: [{'seed': 3100, 'arm': 'baseline'}, {'seed': 3100, 'arm': 'fixed_weak'}, {'seed': 3100, 'arm': 'fixed_strong'}, {'seed': 3100, 'arm': 'adaptive'}, {'seed': 3100, 'arm': 'uniform'}, {'seed': 3100, 'arm': 'shuffled'}, {'seed': 3100, 'arm': 'compute'}, {'seed': 3100, 'arm': 'copy'}]

Gate diagnostics:
- Seed 3100: group choices {'weak': 0, 'standard': 16, 'strong': 0}; token fractions {'weak': 0.0, 'standard': 1.0, 'strong': 0.0}; mean multiplier 1.0000.
  Final-fit eligibility: False. Choices are context-dependent and fixed during the final fit.

Each cell: estimated real gain in log-likelihood per token (lower bound), folds 0 / 1. A choice needs a positive lower bound against both alternatives in both folds.

| Group | Choice | Multiplier | Weak vs standard | Strong vs standard | Weak vs strong |
|---|---|---:|---:|---:|---:|
| 0 | standard | 1 | -0.00141 (-0.00345) / -0.00381 (-0.00595) | -0.00298 (-0.00471) / -0.00113 (-0.00292) | 0.00157 (-0.00203) / -0.00268 (-0.00644) |
| 1 | standard | 1 | -0.00111 (-0.00198) / -0.00066 (-0.00156) | -0.00168 (-0.00243) / -0.00156 (-0.00230) | 0.00057 (-0.00094) / 0.00090 (-0.00064) |
| 2 | standard | 1 | -0.00138 (-0.00304) / -0.00158 (-0.00319) | -0.00207 (-0.00346) / -0.00186 (-0.00321) | 0.00069 (-0.00219) / 0.00028 (-0.00253) |
| 3 | standard | 1 | -0.00049 (-0.00145) / -0.00068 (-0.00169) | -0.00161 (-0.00243) / -0.00196 (-0.00282) | 0.00112 (-0.00054) / 0.00127 (-0.00048) |
| 4 | standard | 1 | -0.00252 (-0.00375) / -0.00141 (-0.00264) | -0.00126 (-0.00228) / -0.00212 (-0.00317) | -0.00126 (-0.00338) / 0.00071 (-0.00146) |
| 5 | standard | 1 | -0.00156 (-0.00250) / -0.00183 (-0.00276) | -0.00119 (-0.00198) / -0.00102 (-0.00180) | -0.00036 (-0.00198) / -0.00081 (-0.00243) |
| 6 | standard | 1 | -0.00060 (-0.00146) / 0.00006 (-0.00079) | -0.00111 (-0.00186) / -0.00118 (-0.00190) | 0.00052 (-0.00096) / 0.00124 (-0.00019) |
| 7 | standard | 1 | -0.00098 (-0.00231) / -0.00128 (-0.00262) | -0.00182 (-0.00294) / -0.00197 (-0.00310) | 0.00084 (-0.00147) / 0.00068 (-0.00164) |
| 8 | standard | 1 | -0.00150 (-0.00319) / -0.00144 (-0.00317) | -0.00273 (-0.00411) / -0.00326 (-0.00468) | 0.00123 (-0.00172) / 0.00182 (-0.00122) |
| 9 | standard | 1 | 0.00000 (-0.00092) / -0.00005 (-0.00099) | -0.00226 (-0.00302) / -0.00245 (-0.00325) | 0.00226 (0.00068) / 0.00241 (0.00075) |
| 10 | standard | 1 | -0.00052 (-0.00130) / -0.00065 (-0.00137) | -0.00025 (-0.00090) / -0.00031 (-0.00088) | -0.00027 (-0.00159) / -0.00034 (-0.00153) |
| 11 | standard | 1 | -0.00136 (-0.00219) / -0.00037 (-0.00120) | -0.00081 (-0.00149) / -0.00187 (-0.00256) | -0.00055 (-0.00196) / 0.00150 (0.00007) |
| 12 | standard | 1 | -0.00102 (-0.00233) / 0.00002 (-0.00133) | -0.00078 (-0.00188) / -0.00203 (-0.00316) | -0.00024 (-0.00252) / 0.00205 (-0.00028) |
| 13 | standard | 1 | -0.00072 (-0.00143) / -0.00077 (-0.00149) | -0.00098 (-0.00157) / -0.00124 (-0.00186) | 0.00026 (-0.00092) / 0.00047 (-0.00073) |
| 14 | standard | 1 | -0.00103 (-0.00192) / -0.00096 (-0.00186) | -0.00097 (-0.00175) / -0.00174 (-0.00251) | -0.00006 (-0.00164) / 0.00078 (-0.00079) |
| 15 | standard | 1 | -0.00195 (-0.00323) / -0.00139 (-0.00264) | -0.00161 (-0.00269) / -0.00170 (-0.00277) | -0.00034 (-0.00255) / 0.00031 (-0.00188) |
All groups retained standard; no supported nonstandard choice was found.

The compute arm matches or slightly exceeds pilot + final student/teacher training-token exposure, excluding extra reference sampling and gate feature extraction/scoring overhead. Copy resets Adam moments and uses CE weight zero. Pilot overhead is shared physically; include it when comparing methods.
