# Fine-tuning report: `results_pilot`

48 runs. All held-out numbers use the same fixed hold-out seeds (paired). CIs: percentile bootstrap, 10000 resamples. **Bonf.** = the Bonferroni-adjusted CI (1 − 0.05/m, m = comparisons in that block) excludes 0; it describes the networks obtained, not the variation between repetitions. **Test / p / Sig.** = exact two-sided rank test across repetitions (Wilcoxon if paired by repetition or against the fixed M0, Mann–Whitney otherwise), significant if p < 0.05/m. 'n too small' = that threshold is unreachable with this number of repetitions. With one repetition per method these are pilot numbers, not results.

## 1. Time

Measured on this PC. *Full run* extrapolates M1/M2 linearly to 200,000 tuning episodes (the validation cost scales with it; the hold-out does not). M3 and M4 have no budget, so their full run equals the measured one.

| Task | Run | Rep | Tuning eps | Threads | Episodes/s | Measured | Full run | × 5 reps |
|---|---|---|---|---|---|---|---|---|
| Racing car | M1 cmaes | 0 | 50100 | 16 | 163 | 6.6 min | 26.1 min | 2.17 h |
| Racing car | M1 slres | 0 | 50100 | 16 | 168 | 6.5 min | 25.3 min | 2.11 h |
| Racing car | M1 slres_paired | 0 | 50090 | 16 | 178 | 5.7 min | 22.3 min | 1.86 h |
| Racing car | M2 cmawm [odin] | 0 | 50100 | 16 | 179 | 6.3 min | 24.4 min | 2.03 h |
| Racing car | M2 cmawm [spinnaker2] | 0 | 50100 | 16 | 181 | 6.3 min | 24.7 min | 2.06 h |
| Racing car | M2 oneplus [odin] | 0 | 50200 | 16 | 171 | 5.9 min | 22.8 min | 1.90 h |
| Racing car | M2 oneplus [spinnaker2] | 0 | 50310 | 16 | 180 | 5.8 min | 22.6 min | 1.88 h |
| Racing car | M3 (src cmaes) [odin] | 0 |  | 16 |  | 21 s | 21 s | 1.8 min |
| Racing car | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 22 s | 22 s | 1.8 min |
| Racing car | M3 (src slres) [odin] | 0 |  | 16 |  | 24 s | 24 s | 2.0 min |
| Racing car | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 26 s | 26 s | 2.2 min |
| Racing car | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 22 s | 22 s | 1.8 min |
| Racing car | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 21 s | 21 s | 1.7 min |
| Racing car | M4 wann | 0 |  | 16 | 227 | 1.7 min | 1.7 min | 8.5 min |
| Racing car | M4-HW [odin] | 0 |  | 16 | 178 | 2.9 min | 2.9 min | 14.3 min |
| Racing car | M4-HW [spinnaker2] | 0 |  | 16 | 187 | 11.8 min | 11.8 min | 59.2 min |
| Mountain Car | M1 cmaes | 0 | 200160 | 16 | 4042 | 1.1 min | 1.1 min | 5.3 min |
| Mountain Car | M1 slres | 0 | 200160 | 16 | 4182 | 58 s | 58 s | 4.8 min |
| Mountain Car | M1 slres_paired | 0 | 200120 | 16 | 4152 | 56 s | 56 s | 4.7 min |
| Mountain Car | M2 cmawm [odin] | 0 | 200160 | 16 | 4268 | 1.0 min | 1.0 min | 5.1 min |
| Mountain Car | M2 cmawm [spinnaker2] | 0 | 200160 | 16 | 4176 | 1.0 min | 1.0 min | 5.2 min |
| Mountain Car | M2 oneplus [odin] | 0 | 200120 | 16 | 4204 | 56 s | 56 s | 4.7 min |
| Mountain Car | M2 oneplus [spinnaker2] | 0 | 200050 | 16 | 4184 | 57 s | 57 s | 4.7 min |
| Mountain Car | M3 (src cmaes) [odin] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Mountain Car | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 10 s |
| Mountain Car | M3 (src slres) [odin] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Mountain Car | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 10 s |
| Mountain Car | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Mountain Car | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Mountain Car | M4 wann | 0 |  | 16 | 3363 | 7 s | 7 s | 36 s |
| Mountain Car | M4-HW [odin] | 0 |  | 16 | 2837 | 11 s | 11 s | 55 s |
| Mountain Car | M4-HW [spinnaker2] | 0 |  | 16 | 2748 | 49 s | 49 s | 4.1 min |
| Acrobot | M1 cmaes | 0 | 200160 | 16 | 2009 | 2.0 min | 2.0 min | 9.9 min |
| Acrobot | M1 slres | 0 | 200160 | 16 | 2002 | 1.9 min | 1.9 min | 9.7 min |
| Acrobot | M1 slres_paired | 0 | 200120 | 16 | 1876 | 2.0 min | 2.0 min | 9.9 min |
| Acrobot | M2 cmawm [odin] | 0 | 200160 | 16 | 1995 | 2.0 min | 2.0 min | 10.1 min |
| Acrobot | M2 cmawm [spinnaker2] | 0 | 200160 | 16 | 1965 | 2.1 min | 2.1 min | 10.3 min |
| Acrobot | M2 oneplus [odin] | 0 | 200010 | 16 | 2110 | 1.7 min | 1.7 min | 8.7 min |
| Acrobot | M2 oneplus [spinnaker2] | 0 | 200420 | 16 | 2086 | 1.8 min | 1.8 min | 8.9 min |
| Acrobot | M3 (src cmaes) [odin] | 0 |  | 16 |  | 8 s | 8 s | 39 s |
| Acrobot | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 4 s | 4 s | 21 s |
| Acrobot | M3 (src slres) [odin] | 0 |  | 16 |  | 6 s | 6 s | 30 s |
| Acrobot | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 6 s | 6 s | 30 s |
| Acrobot | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 3 s | 3 s | 17 s |
| Acrobot | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 4 s | 4 s | 20 s |
| Acrobot | M4 wann | 0 |  | 16 | 2138 | 11 s | 11 s | 55 s |
| Acrobot | M4-HW [odin] | 0 |  | 16 | 2121 | 15 s | 15 s | 1.2 min |
| Acrobot | M4-HW [spinnaker2] | 0 |  | 16 | 2134 | 1.0 min | 1.0 min | 5.2 min |

- Machine time of this suite: **1.42 h**.
- Estimated machine time of the full protocol (48 configurations × 5 reps, same settings, runs one after another): **17.54 h**.
  - by method: M1 6.88 h, M2 8.83 h, M3 14.8 min, M4 1.58 h
  - by task: Acrobot 1.29 h, Racing car 15.57 h, Mountain Car 40.9 min

![timing](fig_timing.png)

## 2. Held-out return of every method

Δ = method − M0 on the same episodes. Rows in *italics* are secondary checkpoints (not counted in m).

### Racing car

M0 (the original network, shared weight 1.0): mean 1179.53, SD 505.59.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | 1179.53 | 505.6 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 cmaes (best-val) | 1237.07 | 498.3 | +57.54 | [+26.22, +89.99] | yes | 0.79 / 0.21 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres (best-val) | 1233.24 | 466.9 | +53.71 | [+25.83, +83.87] | yes | 0.59 / 0.41 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres_paired (best-val) | 1220.71 | 508.9 | +41.18 | [+7.02, +76.39] | no | 0.78 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4 k=2 (wann grid) | 1213.96 | 457.4 | +34.42 | [+10.76, +59.95] | yes | 0.28 / 0.72 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 cmaes (final)* | 1212.44 | 505.0 | +32.91 | [-0.22, +67.45] | no | 0.76 / 0.24 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres (final)* | 1194.77 | 526.2 | +15.23 | [-10.55, +41.17] | no | 0.74 / 0.20 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres_paired (final)* | 1209.07 | 521.4 | +29.54 | [-5.53, +65.41] | no | 0.77 / 0.23 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | 1181.72 | 525.9 | +2.19 | [-18.36, +22.35] | no | 0.71 / 0.16 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | 1222.65 | 425.9 | +43.12 | [+14.45, +73.74] | yes | 0.25 / 0.75 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | 1227.48 | 472.0 | +47.95 | [+19.58, +77.80] | yes | 0.61 / 0.39 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | 1222.65 | 425.9 | +43.12 | [+14.45, +73.74] | yes | 0.25 / 0.75 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | 1222.65 | 425.9 | +43.12 | [+14.45, +73.74] | yes | 0.25 / 0.75 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | 1227.48 | 472.0 | +47.95 | [+19.58, +77.80] | yes | 0.61 / 0.39 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | 1230.66 | 500.7 | +51.12 | [+18.89, +84.73] | yes | 0.79 / 0.21 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | 1257.76 | 456.0 | +78.22 | [+52.36, +106.25] | yes | 0.61 / 0.39 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | 1241.14 | 455.3 | +61.61 | [+36.20, +89.10] | yes | 0.50 / 0.50 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | 1227.37 | 477.2 | +47.84 | [+23.78, +73.29] | yes | 0.65 / 0.35 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -55.38 | 56.2 | -1234.91 | [-1277.21, -1189.69] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | 1235.46 | 471.8 | +55.93 | [+26.44, +86.73] | yes | 0.66 / 0.34 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -55.38 | 56.2 | -1234.91 | [-1277.21, -1189.69] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | 1226.16 | 489.2 | +46.63 | [+14.55, +80.00] | yes | 0.76 / 0.24 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | 1241.14 | 455.3 | +61.61 | [+36.20, +89.10] | yes | 0.50 / 0.50 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | 1181.72 | 525.9 | +2.19 | [-18.36, +22.35] | no | 0.71 / 0.16 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | 1237.07 | 498.3 | +57.54 | [+26.22, +89.99] | yes | 0.79 / 0.21 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | 1233.24 | 466.9 | +53.71 | [+25.83, +83.87] | yes | 0.59 / 0.41 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | 1237.33 | 495.5 | +57.80 | [+26.86, +90.28] | yes | 0.78 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | 1237.07 | 498.3 | +57.54 | [+26.22, +89.99] | yes | 0.79 / 0.21 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | 1233.24 | 466.9 | +53.71 | [+25.83, +83.87] | yes | 0.59 / 0.41 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | 1237.33 | 495.5 | +57.80 | [+26.86, +90.28] | yes | 0.78 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | 1260.29 | 455.5 | +80.75 | [+55.40, +108.47] | yes | 0.66 / 0.34 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | 1213.96 | 457.4 | +34.42 | [+10.76, +59.95] | yes | 0.28 / 0.72 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | 1236.39 | 467.5 | +56.86 | [+33.76, +81.56] | yes | 0.62 / 0.38 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -55.38 | 56.2 | -1234.91 | [-1277.21, -1189.69] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | 1238.49 | 468.7 | +58.95 | [+29.90, +89.16] | yes | 0.62 / 0.38 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -55.38 | 56.2 | -1234.91 | [-1277.21, -1189.69] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | 1235.90 | 472.1 | +56.37 | [+28.72, +86.49] | yes | 0.69 / 0.31 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | 1213.96 | 457.4 | +34.42 | [+10.76, +59.95] | yes | 0.28 / 0.72 | 1 | Wilcoxon | – | needs ≥ 2 reps |

![holdout car](fig_holdout_car.png)

![convergence car](fig_convergence_car.png)

### Mountain Car

M0 (the original network, shared weight 8.0): mean -98.83, SD 7.54.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 cmaes (best-val) | -98.42 | 7.4 | +0.41 | [+0.33, +0.49] | yes | 0.33 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres_paired (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4 k=2 (wann grid) | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 cmaes (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres_paired (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -112.10 | 4.9 | -13.27 | [-14.33, -12.18] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -116.98 | 12.2 | -18.16 | [-19.75, -16.63] | yes | 0.00 / 1.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | -98.42 | 7.4 | +0.41 | [+0.33, +0.49] | yes | 0.33 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | -98.42 | 7.4 | +0.41 | [+0.33, +0.49] | yes | 0.33 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | -98.83 | 7.5 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | -98.82 | 7.8 | +0.00 | [-0.12, +0.11] | no | 0.26 / 0.08 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | -98.46 | 7.4 | +0.37 | [+0.31, +0.43] | yes | 0.33 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | -98.48 | 7.4 | +0.35 | [+0.30, +0.40] | yes | 0.32 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |

![holdout disc_mc](fig_holdout_disc_mc.png)

![convergence disc_mc](fig_convergence_disc_mc.png)

### Acrobot

M0 (the original network, shared weight 2.5): mean -78.28, SD 18.92.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | -78.28 | 18.9 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 cmaes (best-val) | -78.47 | 20.7 | -0.19 | [-1.60, +1.13] | no | 0.16 / 0.12 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres (best-val) | -78.50 | 20.7 | -0.22 | [-1.59, +1.06] | no | 0.12 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M1 slres_paired (best-val) | -78.30 | 18.3 | -0.02 | [-0.74, +0.74] | no | 0.04 / 0.04 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4 k=2 (wann grid) | -79.23 | 18.9 | -0.94 | [-2.26, +0.37] | no | 0.10 / 0.10 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 cmaes (final)* | -78.88 | 21.8 | -0.59 | [-2.41, +1.16] | no | 0.15 / 0.13 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres (final)* | -78.60 | 21.1 | -0.31 | [-1.68, +0.96] | no | 0.11 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M1 slres_paired (final)* | -79.52 | 24.0 | -1.23 | [-3.17, +0.65] | no | 0.27 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | -78.28 | 18.9 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | -78.60 | 19.8 | -0.31 | [-1.53, +0.84] | no | 0.12 / 0.11 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | -79.38 | 22.7 | -1.10 | [-2.77, +0.44] | no | 0.14 / 0.18 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | -78.29 | 18.3 | -0.01 | [-0.73, +0.75] | no | 0.04 / 0.04 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | -78.27 | 19.2 | +0.02 | [-1.39, +1.36] | no | 0.14 / 0.11 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | -78.50 | 20.8 | -0.22 | [-1.58, +1.05] | no | 0.11 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | -78.29 | 18.3 | -0.01 | [-0.73, +0.75] | no | 0.04 / 0.04 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | -78.37 | 19.9 | -0.08 | [-1.34, +1.07] | no | 0.08 / 0.06 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | -78.73 | 19.6 | -0.44 | [-1.68, +0.77] | no | 0.11 / 0.09 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | -78.60 | 20.0 | -0.31 | [-1.48, +0.67] | no | 0.07 / 0.05 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -80.23 | 21.5 | -1.95 | [-3.80, -0.07] | no | 0.16 / 0.28 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | -81.34 | 28.8 | -3.05 | [-5.39, -0.95] | yes | 0.15 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -78.09 | 19.2 | +0.19 | [-0.85, +1.20] | no | 0.05 / 0.05 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | -79.35 | 20.5 | -1.07 | [-2.52, +0.36] | no | 0.16 / 0.17 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | -78.36 | 17.9 | -0.08 | [-1.52, +1.40] | no | 0.13 / 0.13 | 1 | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|---|---|
| Best uniform level | -78.28 | 18.9 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 cmaes | -78.66 | 20.5 | -0.38 | [-1.70, +0.85] | no | 0.13 / 0.10 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres | -78.46 | 20.7 | -0.18 | [-1.55, +1.09] | no | 0.12 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| RTN of M1 slres_paired | -77.86 | 18.2 | +0.43 | [-0.45, +1.34] | no | 0.07 / 0.05 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 cmaes | -78.65 | 20.5 | -0.37 | [-1.70, +0.85] | no | 0.14 / 0.10 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres | -78.46 | 20.7 | -0.18 | [-1.55, +1.09] | no | 0.12 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M3 of M1 slres_paired | -77.86 | 18.2 | +0.43 | [-0.45, +1.34] | no | 0.07 / 0.05 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 cmawm (best-val) | -78.81 | 20.7 | -0.53 | [-1.94, +0.81] | no | 0.10 / 0.09 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M2 oneplus (best-val) | -78.58 | 20.5 | -0.30 | [-1.65, +0.91] | no | 0.07 / 0.07 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| M4-HW k=2 | -78.60 | 20.0 | -0.31 | [-1.48, +0.67] | no | 0.07 / 0.05 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 cmaes* | -78.69 | 20.3 | -0.40 | [-1.92, +1.05] | no | 0.19 / 0.15 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres* | -78.58 | 20.7 | -0.29 | [-1.68, +0.99] | no | 0.12 / 0.15 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *RTN (max scale) of M1 slres_paired* | -78.78 | 22.8 | -0.50 | [-2.11, +0.87] | no | 0.08 / 0.14 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 cmawm (final)* | -82.01 | 21.1 | -3.72 | [-5.58, -1.86] | yes | 0.16 / 0.22 | 1 | Wilcoxon | – | needs ≥ 2 reps |
| *M2 oneplus (final)* | -78.03 | 18.0 | +0.25 | [-1.03, +1.61] | no | 0.17 / 0.12 | 1 | Wilcoxon | – | needs ≥ 2 reps |

![holdout acrobot](fig_holdout_acrobot.png)

![convergence acrobot](fig_convergence_acrobot.png)

## 3. Planned comparisons (proposal, Evaluación de la solución)

Δ = A − B, paired per episode. 1–4 are the stage-B comparisons numbered as in the proposal.

### Racing car

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | +23.12 | [-2.62, +48.52] | no | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | +19.28 | [-3.01, +40.99] | no | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | +6.76 | [-20.60, +33.43] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | -3.84 | [-29.15, +21.53] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | -16.36 | [-42.40, +9.13] | no | Mann-Whitney | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +8.01 | [-19.40, +34.42] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +35.11 | [+14.53, +54.58] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +30.27 | [+10.24, +51.20] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +27.10 | [+6.42, +48.47] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | -16.61 | [-32.36, -1.47] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -30.39 | [-50.42, -11.78] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | -14.43 | [-39.98, +12.84] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | -5.75 | [-21.85, +9.98] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +9.94 | [-16.74, +36.78] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +13.41 | [-3.93, +29.95] | no | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +23.21 | [+3.38, +43.61] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +27.05 | [+8.19, +46.72] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +22.96 | [+4.57, +43.19] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | -46.33 | [-65.48, -27.94] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -23.90 | [-43.12, -5.56] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +16.61 | [-7.22, +40.71] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +22.43 | [+8.36, +36.44] | yes | Wilcoxon | – | needs ≥ 2 reps |

### Mountain Car

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | +0.41 | [+0.33, +0.49] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | +0.35 | [+0.30, +0.40] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | +0.35 | [+0.30, +0.40] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | -0.06 | [-0.14, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | -0.06 | [-0.14, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -0.35 | [-0.40, -0.30] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | -0.06 | [-0.14, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | -0.06 | [-0.14, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.00 | [+0.00, +0.00] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -0.35 | [-0.40, -0.30] | yes | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |

### Acrobot

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | +0.75 | [-1.11, +2.57] | no | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | +0.73 | [-0.79, +2.19] | no | Mann-Whitney | – | needs ≥ 2 reps |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | +0.93 | [-0.18, +2.03] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | -0.03 | [-1.79, +1.73] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | +0.17 | [-1.32, +1.77] | no | Mann-Whitney | – | needs ≥ 2 reps |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.33 | [-0.31, +1.03] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.88 | [+0.13, +1.87] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | -0.10 | [-1.33, +1.19] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +0.13 | [-1.15, +1.41] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | -0.08 | [-1.19, +0.88] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | -0.36 | [-1.62, +0.93] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -0.23 | [-1.75, +1.28] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.21 | [-0.28, +0.81] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [-0.11, +0.14] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.01 | [-0.07, +0.09] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.63 | [-1.00, +2.17] | no | Wilcoxon | – | needs ≥ 2 reps |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |
|---|---|---|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.01 | [+0.00, +0.02] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no | Wilcoxon | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | -0.16 | [-1.71, +1.40] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | -0.35 | [-1.80, +1.08] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | -0.95 | [-2.12, +0.01] | no | Mann-Whitney | – | needs ≥ 2 reps |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.23 | [-0.42, +1.02] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | +0.21 | [-1.41, +1.82] | no | Mann-Whitney | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | -0.18 | [-0.62, +0.24] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.04 | [-0.08, +0.19] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.44 | [-0.07, +1.01] | no | Wilcoxon | – | needs ≥ 2 reps |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.63 | [-1.00, +2.17] | no | Wilcoxon | – | needs ≥ 2 reps |

## 4. Secondary metrics

**M3 behaviour on the validation recording** (fraction of steps with a different action; for car use the L1 columns, its actions are continuous).

| Task | Target | Source | RTN mismatch | M3 mismatch | RTN count L1/step | M3 count L1/step | levels changed vs RTN | Δ (w0/Δ) |
|---|---|---|---|---|---|---|---|---|
| Acrobot | odin | M1 cmaes | 0.001 | 0.000 | 0.19 | 0.14 | 8 | 4.92 |
| Acrobot | odin | M1 slres | 0.001 | 0.000 | 0.04 | 0.04 | 4 | 4.12 |
| Acrobot | odin | M1 slres_paired | 0.000 | 0.000 | 0.08 | 0.08 | 2 | 7.00 |
| Acrobot | spinnaker2 | M1 cmaes | 0.000 | 0.000 | 0.13 | 0.12 | 2 | 12.92 |
| Acrobot | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.03 | 0.02 | 4 | 9.00 |
| Acrobot | spinnaker2 | M1 slres_paired | 0.000 | 0.000 | 0.04 | 0.04 | 2 | 10.00 |
| Racing car | odin | M1 cmaes | 0.838 | 0.838 | 0.25 | 0.25 | 0 | 4.58 |
| Racing car | odin | M1 slres | 0.104 | 0.104 | 0.00 | 0.00 | 0 | 3.56 |
| Racing car | odin | M1 slres_paired | 1.000 | 0.990 | 0.23 | 0.00 | 1 | 5.21 |
| Racing car | spinnaker2 | M1 cmaes | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 6.13 |
| Racing car | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 4.63 |
| Racing car | spinnaker2 | M1 slres_paired | 0.989 | 0.989 | 0.00 | 0.00 | 0 | 7.69 |
| Mountain Car | odin | M1 cmaes | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 4.33 |
| Mountain Car | odin | M1 slres | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 5.91 |
| Mountain Car | odin | M1 slres_paired | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 7.00 |
| Mountain Car | spinnaker2 | M1 cmaes | 0.000 | 0.000 | 0.00 | 0.00 | 1 | 9.00 |
| Mountain Car | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.00 | 0.00 | 1 | 12.77 |
| Mountain Car | spinnaker2 | M1 slres_paired | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 5.89 |

**M2 final networks**

| Task | Target | Engine | synapses changed vs M0 | at level 0 (off) | n_conn | best uniform level |
|---|---|---|---|---|---|---|
| Acrobot | odin | cmawm | 66 | 16 | 77 | 4 |
| Acrobot | odin | oneplus | 17 | 0 | 77 | 4 |
| Acrobot | spinnaker2 | cmawm | 73 | 9 | 77 | 8 |
| Acrobot | spinnaker2 | oneplus | 17 | 1 | 77 | 8 |
| Racing car | odin | cmawm | 34 | 3 | 35 | 5 |
| Racing car | odin | oneplus | 4 | 1 | 35 | 5 |
| Racing car | spinnaker2 | cmawm | 34 | 6 | 35 | 10 |
| Racing car | spinnaker2 | oneplus | 2 | 0 | 35 | 10 |
| Mountain Car | odin | cmawm | 54 | 1 | 79 | 4 |
| Mountain Car | odin | oneplus | 2 | 0 | 79 | 4 |
| Mountain Car | spinnaker2 | cmawm | 55 | 0 | 79 | 8 |
| Mountain Car | spinnaker2 | oneplus | 3 | 0 | 79 | 8 |

**M4 selections**

| Task | Grid | Selected | Tuple | Levels | Candidates |
|---|---|---|---|---|---|
| Acrobot | wann  | grouping 1 | [3.0, 1.5] |  | 96 |
| Acrobot | hw odin | diagonal (no grouping gain) | [3.125, 3.125] | [5, 5] | 133 |
| Acrobot | hw spinnaker2 | diagonal (no grouping gain) | [3.125, 3.125] | [10, 10] | 645 |
| Racing car | wann  | grouping 0 | [0.5, 1.0] |  | 96 |
| Racing car | hw odin | grouping 0 | [0.75, 1.5] | [3, 6] | 133 |
| Racing car | hw spinnaker2 | grouping 0 | [0.5, 1.25] | [4, 10] | 645 |
| Mountain Car | wann  | diagonal (no grouping gain) | [8.0, 8.0] |  | 96 |
| Mountain Car | hw odin | diagonal (no grouping gain) | [8.0, 8.0] | [4, 4] | 133 |
| Mountain Car | hw spinnaker2 | diagonal (no grouping gain) | [8.0, 8.0] | [8, 8] | 645 |

![sigma](fig_sigma.png)
