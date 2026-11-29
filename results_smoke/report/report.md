# Fine-tuning report: `results_smoke`

48 runs. All held-out numbers use the same fixed hold-out seeds (paired). CIs: percentile bootstrap, 10000 resamples. **Bonf.** = the Bonferroni-adjusted CI (1 − 0.05/m, m = comparisons in that block) excludes 0. With one repetition per method these are pilot numbers, not results.

## 1. Time

Measured on this PC. *Full run* extrapolates M1/M2 linearly to 200,000 tuning episodes (the validation cost scales with it; the hold-out does not). M3 and M4 have no budget, so their full run equals the measured one.

| Task | Run | Rep | Tuning eps | Threads | Episodes/s | Measured | Full run | × 5 reps |
|---|---|---|---|---|---|---|---|---|
| Racing car | M1 cmaes | 0 | 600 | 16 | 159 | 4 s | 22.3 min | 1.86 h |
| Racing car | M1 slres | 0 | 600 | 16 | 156 | 4 s | 22.2 min | 1.85 h |
| Racing car | M1 slres_paired | 0 | 810 | 16 | 167 | 5 s | 20.7 min | 1.73 h |
| Racing car | M2 cmawm [odin] | 0 | 600 | 16 | 135 | 6 s | 27.6 min | 2.30 h |
| Racing car | M2 cmawm [spinnaker2] | 0 | 600 | 16 | 155 | 5 s | 25.6 min | 2.13 h |
| Racing car | M2 oneplus [odin] | 0 | 705 | 16 | 163 | 5 s | 22.4 min | 1.87 h |
| Racing car | M2 oneplus [spinnaker2] | 0 | 695 | 16 | 164 | 5 s | 23.2 min | 1.94 h |
| Racing car | M3 (src cmaes) [odin] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Racing car | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 9 s |
| Racing car | M3 (src slres) [odin] | 0 |  | 16 |  | 2 s | 2 s | 10 s |
| Racing car | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 12 s |
| Racing car | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 2 s | 2 s | 8 s |
| Racing car | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 2 s | 2 s | 9 s |
| Racing car | M4 wann | 0 |  | 16 | 166 | 2 s | 2 s | 12 s |
| Racing car | M4-HW [odin] | 0 |  | 16 | 142 | 4 s | 4 s | 18 s |
| Racing car | M4-HW [spinnaker2] | 0 |  | 16 | 160 | 13 s | 13 s | 1.1 min |
| Mountain Car | M1 cmaes | 0 | 720 | 16 | 2907 | 0 s | 2.1 min | 10.3 min |
| Mountain Car | M1 slres | 0 | 720 | 16 | 3138 | 0 s | 1.5 min | 7.3 min |
| Mountain Car | M1 slres_paired | 0 | 700 | 16 | 3205 | 0 s | 1.4 min | 6.9 min |
| Mountain Car | M2 cmawm [odin] | 0 | 720 | 16 | 3533 | 0 s | 1.6 min | 7.9 min |
| Mountain Car | M2 cmawm [spinnaker2] | 0 | 720 | 16 | 3006 | 0 s | 1.8 min | 9.2 min |
| Mountain Car | M2 oneplus [odin] | 0 | 690 | 16 | 3988 | 0 s | 1.2 min | 6.1 min |
| Mountain Car | M2 oneplus [spinnaker2] | 0 | 695 | 16 | 3371 | 0 s | 1.5 min | 7.4 min |
| Mountain Car | M3 (src cmaes) [odin] | 0 |  | 16 |  | 0 s | 0 s | 1 s |
| Mountain Car | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 0 s | 0 s | 1 s |
| Mountain Car | M3 (src slres) [odin] | 0 |  | 16 |  | 0 s | 0 s | 1 s |
| Mountain Car | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 0 s | 0 s | 1 s |
| Mountain Car | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 0 s | 0 s | 1 s |
| Mountain Car | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 0 s | 0 s | 2 s |
| Mountain Car | M4 wann | 0 |  | 16 | 3138 | 0 s | 0 s | 1 s |
| Mountain Car | M4-HW [odin] | 0 |  | 16 | 2695 | 0 s | 0 s | 1 s |
| Mountain Car | M4-HW [spinnaker2] | 0 |  | 16 | 2537 | 1 s | 1 s | 5 s |
| Acrobot | M1 cmaes | 0 | 720 | 16 | 1887 | 1 s | 2.4 min | 11.8 min |
| Acrobot | M1 slres | 0 | 720 | 16 | 2003 | 0 s | 2.0 min | 10.1 min |
| Acrobot | M1 slres_paired | 0 | 700 | 16 | 1789 | 1 s | 2.2 min | 11.2 min |
| Acrobot | M2 cmawm [odin] | 0 | 720 | 16 | 1992 | 1 s | 2.3 min | 11.6 min |
| Acrobot | M2 cmawm [spinnaker2] | 0 | 720 | 16 | 1780 | 1 s | 2.7 min | 13.3 min |
| Acrobot | M2 oneplus [odin] | 0 | 705 | 16 | 1644 | 1 s | 2.6 min | 12.9 min |
| Acrobot | M2 oneplus [spinnaker2] | 0 | 695 | 16 | 1678 | 1 s | 2.7 min | 13.3 min |
| Acrobot | M3 (src cmaes) [odin] | 0 |  | 16 |  | 1 s | 1 s | 3 s |
| Acrobot | M3 (src cmaes) [spinnaker2] | 0 |  | 16 |  | 1 s | 1 s | 3 s |
| Acrobot | M3 (src slres) [odin] | 0 |  | 16 |  | 0 s | 0 s | 2 s |
| Acrobot | M3 (src slres) [spinnaker2] | 0 |  | 16 |  | 1 s | 1 s | 3 s |
| Acrobot | M3 (src slres_paired) [odin] | 0 |  | 16 |  | 1 s | 1 s | 3 s |
| Acrobot | M3 (src slres_paired) [spinnaker2] | 0 |  | 16 |  | 1 s | 1 s | 3 s |
| Acrobot | M4 wann | 0 |  | 16 | 1684 | 0 s | 0 s | 2 s |
| Acrobot | M4-HW [odin] | 0 |  | 16 | 1878 | 0 s | 0 s | 2 s |
| Acrobot | M4-HW [spinnaker2] | 0 |  | 16 | 1833 | 1 s | 1 s | 6 s |

- Machine time of this suite: **1.3 min**.
- Estimated machine time of the full protocol (48 configurations × 5 reps, same settings, runs one after another): **16.05 h**.
  - by method: M1 6.40 h, M2 9.60 h, M3 1.4 min, M4 1.8 min
  - by task: Acrobot 1.41 h, Racing car 13.72 h, Mountain Car 55.4 min

![timing](fig_timing.png)

## 2. Held-out return of every method

Δ = method − M0 on the same episodes. Rows in *italics* are secondary checkpoints (not counted in m).

### Racing car

M0 (the original network, shared weight 1.0): mean 1355.63, SD 320.38.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M1 cmaes (best-val) | 1321.61 | 398.5 | -34.02 | [-154.01, +47.01] | no | 0.85 / 0.10 | 1 |
| M1 slres (best-val) | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| M1 slres_paired (best-val) | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| M4 k=2 (wann grid) | 1275.56 | 459.4 | -80.06 | [-238.04, +34.12] | no | 0.65 / 0.35 | 1 |
| *M1 cmaes (final)* | 1364.19 | 323.7 | +8.56 | [-1.92, +17.99] | no | 0.75 / 0.20 | 1 |
| *M1 slres (final)* | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| *M1 slres_paired (final)* | 1424.95 | 114.5 | +69.33 | [+6.12, +179.79] | yes | 0.70 / 0.30 | 1 |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| RTN of M1 cmaes | 1321.61 | 398.5 | -34.02 | [-154.01, +47.01] | no | 0.85 / 0.10 | 1 |
| RTN of M1 slres | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| RTN of M1 slres_paired | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| M3 of M1 cmaes | 1321.61 | 398.5 | -34.02 | [-154.01, +47.01] | no | 0.85 / 0.10 | 1 |
| M3 of M1 slres | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| M3 of M1 slres_paired | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| M2 cmawm (best-val) | 1417.54 | 111.2 | +61.92 | [+0.95, +171.69] | no | 0.70 / 0.30 | 1 |
| M2 oneplus (best-val) | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | 1227.69 | 418.1 | -127.94 | [-344.25, +94.29] | no | 0.60 / 0.40 | 1 |
| *RTN (max scale) of M1 cmaes* | 1387.02 | 333.1 | +31.39 | [+9.89, +49.20] | no | 0.85 / 0.10 | 1 |
| *RTN (max scale) of M1 slres* | 1357.12 | 316.5 | +1.49 | [-175.72, +178.72] | no | 0.85 / 0.15 | 1 |
| *RTN (max scale) of M1 slres_paired* | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| *M2 cmawm (final)* | 1417.54 | 111.2 | +61.92 | [+0.95, +171.69] | no | 0.70 / 0.30 | 1 |
| *M2 oneplus (final)* | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| RTN of M1 cmaes | 1321.61 | 398.5 | -34.02 | [-154.01, +47.01] | no | 0.85 / 0.10 | 1 |
| RTN of M1 slres | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| RTN of M1 slres_paired | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| M3 of M1 cmaes | 1321.61 | 398.5 | -34.02 | [-154.01, +47.01] | no | 0.85 / 0.10 | 1 |
| M3 of M1 slres | 1399.26 | 263.2 | +43.63 | [-122.57, +219.50] | no | 0.90 / 0.10 | 1 |
| M3 of M1 slres_paired | 1381.48 | 185.8 | +25.86 | [-93.05, +181.76] | no | 0.55 / 0.45 | 1 |
| M2 cmawm (best-val) | 1344.65 | 64.8 | -10.97 | [-90.36, +125.50] | no | 0.05 / 0.95 | 1 |
| M2 oneplus (best-val) | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | 1182.46 | 492.9 | -173.16 | [-351.41, -17.72] | no | 0.60 / 0.40 | 1 |
| *RTN (max scale) of M1 cmaes* | 1417.54 | 111.2 | +61.92 | [+0.95, +171.69] | no | 0.70 / 0.30 | 1 |
| *RTN (max scale) of M1 slres* | 1424.55 | 89.9 | +68.92 | [-5.54, +199.32] | no | 0.65 / 0.35 | 1 |
| *RTN (max scale) of M1 slres_paired* | 1403.64 | 76.8 | +48.02 | [-23.95, +180.32] | no | 0.30 / 0.70 | 1 |
| *M2 cmawm (final)* | 1344.62 | 61.5 | -11.00 | [-91.86, +130.21] | no | 0.10 / 0.90 | 1 |
| *M2 oneplus (final)* | 1355.63 | 320.4 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

![holdout car](fig_holdout_car.png)

![convergence car](fig_convergence_car.png)

### Mountain Car

M0 (the original network, shared weight 8.0): mean -98.75, SD 7.85.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M1 cmaes (best-val) | -106.20 | 3.5 | -7.45 | [-11.30, -3.95] | yes | 0.05 / 0.85 | 1 |
| M1 slres (best-val) | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| M1 slres_paired (best-val) | -109.65 | 3.6 | -10.90 | [-13.75, -8.35] | yes | 0.00 / 1.00 | 1 |
| M4 k=2 (wann grid) | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| *M1 cmaes (final)* | -109.90 | 4.0 | -11.15 | [-14.00, -8.65] | yes | 0.00 / 1.00 | 1 |
| *M1 slres (final)* | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| *M1 slres_paired (final)* | -109.90 | 4.0 | -11.15 | [-14.00, -8.65] | yes | 0.00 / 1.00 | 1 |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| RTN of M1 cmaes | -106.20 | 3.5 | -7.45 | [-11.30, -3.95] | yes | 0.05 / 0.85 | 1 |
| RTN of M1 slres | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| RTN of M1 slres_paired | -109.90 | 4.0 | -11.15 | [-14.00, -8.65] | yes | 0.00 / 1.00 | 1 |
| M3 of M1 cmaes | -106.20 | 3.5 | -7.45 | [-11.30, -3.95] | yes | 0.05 / 0.85 | 1 |
| M3 of M1 slres | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| M3 of M1 slres_paired | -109.90 | 4.0 | -11.15 | [-14.00, -8.65] | yes | 0.00 / 1.00 | 1 |
| M2 cmawm (best-val) | -98.55 | 7.7 | +0.20 | [+0.05, +0.40] | no | 0.20 / 0.00 | 1 |
| M2 oneplus (best-val) | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| *RTN (max scale) of M1 cmaes* | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| *RTN (max scale) of M1 slres* | -110.15 | 3.2 | -11.40 | [-14.35, -8.80] | yes | 0.00 / 1.00 | 1 |
| *RTN (max scale) of M1 slres_paired* | -140.15 | 31.6 | -41.40 | [-51.60, -30.45] | yes | 0.00 / 0.95 | 1 |
| *M2 cmawm (final)* | -98.55 | 7.7 | +0.20 | [+0.05, +0.40] | no | 0.20 / 0.00 | 1 |
| *M2 oneplus (final)* | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| RTN of M1 cmaes | -106.75 | 3.4 | -8.00 | [-11.95, -4.45] | yes | 0.00 / 0.90 | 1 |
| RTN of M1 slres | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| RTN of M1 slres_paired | -109.65 | 3.6 | -10.90 | [-13.75, -8.35] | yes | 0.00 / 1.00 | 1 |
| M3 of M1 cmaes | -106.20 | 3.5 | -7.45 | [-11.30, -3.95] | yes | 0.05 / 0.85 | 1 |
| M3 of M1 slres | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| M3 of M1 slres_paired | -109.65 | 3.6 | -10.90 | [-13.75, -8.35] | yes | 0.00 / 1.00 | 1 |
| M2 cmawm (best-val) | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M2 oneplus (best-val) | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| *RTN (max scale) of M1 cmaes* | -114.90 | 3.9 | -16.15 | [-21.05, -11.85] | yes | 0.00 / 1.00 | 1 |
| *RTN (max scale) of M1 slres* | -99.60 | 8.6 | -0.85 | [-1.45, -0.30] | yes | 0.00 / 0.40 | 1 |
| *RTN (max scale) of M1 slres_paired* | -109.50 | 4.2 | -10.75 | [-13.75, -8.05] | yes | 0.00 / 1.00 | 1 |
| *M2 cmawm (final)* | -99.25 | 8.3 | -0.50 | [-1.05, +0.00] | no | 0.00 / 0.15 | 1 |
| *M2 oneplus (final)* | -98.75 | 7.8 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

![holdout disc_mc](fig_holdout_disc_mc.png)

![convergence disc_mc](fig_convergence_disc_mc.png)

### Acrobot

M0 (the original network, shared weight 2.5): mean -77.00, SD 12.13.

**Stage A (full precision)** (m = 5)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best shared weight (wann grid) | -77.05 | 12.2 | -0.05 | [-1.20, +1.05] | no | 0.05 / 0.05 | 1 |
| M1 cmaes (best-val) | -77.45 | 13.1 | -0.45 | [-2.10, +1.00] | no | 0.10 / 0.10 | 1 |
| M1 slres (best-val) | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| M1 slres_paired (best-val) | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| M4 k=2 (wann grid) | -79.40 | 15.2 | -2.40 | [-10.35, +5.30] | no | 0.55 / 0.35 | 1 |
| *M1 cmaes (final)* | -77.45 | 13.1 | -0.45 | [-2.10, +1.00] | no | 0.10 / 0.10 | 1 |
| *M1 slres (final)* | -76.60 | 12.4 | +0.40 | [+0.00, +1.20] | no | 0.05 / 0.00 | 1 |
| *M1 slres_paired (final)* | -76.55 | 12.3 | +0.45 | [+0.00, +1.30] | no | 0.10 / 0.00 | 1 |

**Stage B: ODIN (levels 0..7)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | -75.95 | 11.7 | +1.05 | [+0.10, +2.30] | no | 0.20 / 0.00 | 1 |
| RTN of M1 cmaes | -77.80 | 12.8 | -0.80 | [-2.60, +0.90] | no | 0.15 / 0.15 | 1 |
| RTN of M1 slres | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| RTN of M1 slres_paired | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| M3 of M1 cmaes | -77.80 | 12.8 | -0.80 | [-2.60, +0.90] | no | 0.15 / 0.15 | 1 |
| M3 of M1 slres | -77.35 | 11.8 | -0.35 | [-1.20, +0.15] | no | 0.05 / 0.05 | 1 |
| M3 of M1 slres_paired | -77.35 | 11.8 | -0.35 | [-1.20, +0.15] | no | 0.05 / 0.05 | 1 |
| M2 cmawm (best-val) | -77.45 | 13.1 | -0.45 | [-2.20, +1.05] | no | 0.15 / 0.10 | 1 |
| M2 oneplus (best-val) | -77.00 | 12.1 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | -86.70 | 26.3 | -9.70 | [-22.60, +0.55] | no | 0.35 / 0.45 | 1 |
| *RTN (max scale) of M1 cmaes* | -77.75 | 12.9 | -0.75 | [-2.55, +0.90] | no | 0.15 / 0.15 | 1 |
| *RTN (max scale) of M1 slres* | -77.05 | 12.6 | -0.05 | [-1.65, +1.30] | no | 0.15 / 0.05 | 1 |
| *RTN (max scale) of M1 slres_paired* | -77.05 | 12.6 | -0.05 | [-1.65, +1.30] | no | 0.15 / 0.05 | 1 |
| *M2 cmawm (final)* | -77.05 | 12.0 | -0.05 | [-1.40, +1.30] | no | 0.20 / 0.10 | 1 |
| *M2 oneplus (final)* | -77.00 | 12.1 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 10)

| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps |
|---|---|---|---|---|---|---|---|
| Best uniform level | -75.95 | 11.7 | +1.05 | [+0.10, +2.30] | no | 0.20 / 0.00 | 1 |
| RTN of M1 cmaes | -77.05 | 13.3 | -0.05 | [-1.65, +1.30] | no | 0.15 / 0.05 | 1 |
| RTN of M1 slres | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| RTN of M1 slres_paired | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| M3 of M1 cmaes | -77.05 | 13.3 | -0.05 | [-1.65, +1.30] | no | 0.15 / 0.05 | 1 |
| M3 of M1 slres | -77.60 | 13.1 | -0.60 | [-1.80, +0.00] | no | 0.00 / 0.05 | 1 |
| M3 of M1 slres_paired | -77.60 | 13.1 | -0.60 | [-1.80, +0.00] | no | 0.00 / 0.05 | 1 |
| M2 cmawm (best-val) | -77.00 | 12.1 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M2 oneplus (best-val) | -77.00 | 12.1 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |
| M4-HW k=2 | -86.70 | 26.3 | -9.70 | [-22.60, +0.55] | no | 0.35 / 0.45 | 1 |
| *RTN (max scale) of M1 cmaes* | -80.60 | 23.1 | -3.60 | [-11.55, +0.95] | no | 0.10 / 0.10 | 1 |
| *RTN (max scale) of M1 slres* | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| *RTN (max scale) of M1 slres_paired* | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| *M2 cmawm (final)* | -76.95 | 12.1 | +0.05 | [+0.00, +0.15] | no | 0.05 / 0.00 | 1 |
| *M2 oneplus (final)* | -77.00 | 12.1 | +0.00 | [+0.00, +0.00] | no | 0.00 / 0.00 | 1 |

![holdout acrobot](fig_holdout_acrobot.png)

![convergence acrobot](fig_convergence_acrobot.png)

## 3. Planned comparisons (proposal, Evaluación de la solución)

Δ = A − B, paired per episode. 1–4 are the stage-B comparisons numbered as in the proposal.

### Racing car

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | +46.05 | [-0.61, +114.29] | no |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | +123.69 | [-67.98, +340.18] | no |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | +105.92 | [-68.34, +314.41] | no |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | +77.65 | [-113.21, +277.49] | no |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | +59.87 | [-101.43, +250.83] | no |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +95.93 | [-32.74, +253.43] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +18.29 | [-50.22, +132.48] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +36.06 | [-19.88, +110.69] | no |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | -61.92 | [-171.69, -0.95] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -189.85 | [-367.94, -34.54] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | -47.87 | [-208.58, +138.24] | no |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +23.04 | [-115.14, +196.47] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | -54.60 | [-127.95, +70.30] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | -36.83 | [-97.34, +48.92] | no |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +10.97 | [-125.50, +90.36] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -162.19 | [-374.37, +23.15] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | -93.10 | [-209.90, -2.16] | no |

### Mountain Car

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | -7.45 | [-11.30, -3.95] | yes |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | -10.75 | [-13.75, -8.05] | yes |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | -10.90 | [-13.75, -8.35] | yes |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | -3.30 | [-4.85, -1.90] | yes |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | -3.45 | [-5.25, -1.75] | yes |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +7.65 | [+4.15, +11.45] | yes |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +10.95 | [+8.25, +13.95] | yes |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +11.35 | [+8.80, +14.15] | yes |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | -0.20 | [-0.40, -0.05] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -0.20 | [-0.40, -0.05] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | -0.25 | [-0.60, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.00 | [+0.00, +0.00] | no |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.55 | [+0.35, +0.75] | yes |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | +0.00 | [+0.00, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +7.45 | [+3.95, +11.30] | yes |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +10.75 | [+8.05, +13.75] | yes |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +10.90 | [+8.35, +13.75] | yes |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.00 | [+0.00, +0.00] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | +0.00 | [+0.00, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | +0.00 | [+0.00, +0.00] | no |

### Acrobot

**Stage A (full precision)** (m = 5)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| Per-connection vs few shared weights | M1 cmaes (best-val) | M4 k=2 (wann grid) | +1.95 | [-6.25, +10.80] | no |
| Per-connection vs few shared weights | M1 slres (best-val) | M4 k=2 (wann grid) | +2.45 | [-5.25, +10.40] | no |
| Per-connection vs few shared weights | M1 slres_paired (best-val) | M4 k=2 (wann grid) | +2.45 | [-5.25, +10.40] | no |
| M1 engine | M1 slres (best-val) | M1 cmaes (best-val) | +0.50 | [-0.95, +2.15] | no |
| M1 engine | M1 slres_paired (best-val) | M1 cmaes (best-val) | +0.50 | [-0.95, +2.15] | no |

**Stage B: ODIN (levels 0..7)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | -0.40 | [-1.20, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | -0.40 | [-1.20, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +0.35 | [+0.00, +1.05] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | -0.10 | [-2.00, +1.70] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | -0.10 | [-2.00, +1.70] | no |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.45 | [-1.05, +2.20] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -9.25 | [-22.15, +1.15] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | -0.35 | [-1.20, +0.15] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | -0.40 | [-1.20, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | -0.40 | [-1.20, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | -7.30 | [-21.50, +5.05] | no |

**Stage B: SpiNNaker 2 (levels 0..15)** (m = 12)

| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. |
|---|---|---|---|---|---|
| 1 Quantization | M3 of M1 cmaes | RTN of M1 cmaes | +0.00 | [+0.00, +0.00] | no |
| 1 Quantization | M3 of M1 slres | RTN of M1 slres | -0.65 | [-1.90, +0.00] | no |
| 1 Quantization | M3 of M1 slres_paired | RTN of M1 slres_paired | -0.65 | [-1.90, +0.00] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 cmaes | +0.05 | [-1.30, +1.65] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres | +0.60 | [+0.00, +1.80] | no |
| 2 When to quantize | M2 cmawm (best-val) | M3 of M1 slres_paired | +0.60 | [+0.00, +1.80] | no |
| M2 engine | M2 oneplus (best-val) | M2 cmawm (best-val) | +0.00 | [+0.00, +0.00] | no |
| 3 Parameters under HW | M4-HW k=2 | M2 cmawm (best-val) | -9.70 | [-22.60, +0.55] | no |
| 4 Cost of the hardware | M3 of M1 cmaes | M1 cmaes (best-val) | +0.40 | [+0.00, +1.15] | no |
| 4 Cost of the hardware | M3 of M1 slres | M1 slres (best-val) | -0.65 | [-1.90, +0.00] | no |
| 4 Cost of the hardware | M3 of M1 slres_paired | M1 slres_paired (best-val) | -0.65 | [-1.90, +0.00] | no |
| 4 Cost of the hardware | M4-HW k=2 | M4 k=2 (wann grid) | -7.30 | [-21.50, +5.05] | no |

## 4. Secondary metrics

**M3 behaviour on the validation recording** (fraction of steps with a different action; for car use the L1 columns, its actions are continuous).

| Task | Target | Source | RTN mismatch | M3 mismatch | RTN count L1/step | M3 count L1/step | levels changed vs RTN | Δ (w0/Δ) |
|---|---|---|---|---|---|---|---|---|
| Acrobot | odin | M1 cmaes | 0.005 | 0.005 | 0.33 | 0.31 | 4 | 4.85 |
| Acrobot | odin | M1 slres | 0.000 | 0.005 | 0.11 | 0.14 | 2 | 4.59 |
| Acrobot | odin | M1 slres_paired | 0.000 | 0.005 | 0.11 | 0.14 | 2 | 4.59 |
| Acrobot | spinnaker2 | M1 cmaes | 0.000 | 0.000 | 0.28 | 0.29 | 4 | 11.00 |
| Acrobot | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.13 | 0.12 | 3 | 8.00 |
| Acrobot | spinnaker2 | M1 slres_paired | 0.000 | 0.000 | 0.13 | 0.12 | 3 | 8.00 |
| Racing car | odin | M1 cmaes | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 5.00 |
| Racing car | odin | M1 slres | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 4.59 |
| Racing car | odin | M1 slres_paired | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 5.76 |
| Racing car | spinnaker2 | M1 cmaes | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 10.00 |
| Racing car | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 11.85 |
| Racing car | spinnaker2 | M1 slres_paired | 0.000 | 0.000 | 0.00 | 0.00 | 0 | 12.34 |
| Mountain Car | odin | M1 cmaes | 0.000 | 0.000 | 0.08 | 0.07 | 1 | 6.50 |
| Mountain Car | odin | M1 slres | 0.000 | 0.000 | 0.05 | 0.05 | 0 | 5.45 |
| Mountain Car | odin | M1 slres_paired | 0.003 | 0.003 | 0.15 | 0.10 | 1 | 6.46 |
| Mountain Car | spinnaker2 | M1 cmaes | 0.006 | 0.000 | 0.01 | 0.00 | 1 | 13.76 |
| Mountain Car | spinnaker2 | M1 slres | 0.000 | 0.000 | 0.07 | 0.07 | 0 | 10.00 |
| Mountain Car | spinnaker2 | M1 slres_paired | 0.000 | 0.000 | 0.06 | 0.03 | 2 | 13.39 |

**M2 final networks**

| Task | Target | Engine | synapses changed vs M0 | at level 0 (off) | n_conn | best uniform level |
|---|---|---|---|---|---|---|
| Acrobot | odin | cmawm | 42 | 0 | 77 | 5 |
| Acrobot | odin | oneplus | 0 | 0 | 77 | 5 |
| Acrobot | spinnaker2 | cmawm | 61 | 0 | 77 | 10 |
| Acrobot | spinnaker2 | oneplus | 0 | 0 | 77 | 10 |
| Racing car | odin | cmawm | 20 | 0 | 35 | 4 |
| Racing car | odin | oneplus | 0 | 0 | 35 | 4 |
| Racing car | spinnaker2 | cmawm | 24 | 0 | 35 | 8 |
| Racing car | spinnaker2 | oneplus | 0 | 0 | 35 | 8 |
| Mountain Car | odin | cmawm | 3 | 0 | 79 | 4 |
| Mountain Car | odin | oneplus | 0 | 0 | 79 | 4 |
| Mountain Car | spinnaker2 | cmawm | 24 | 0 | 79 | 8 |
| Mountain Car | spinnaker2 | oneplus | 0 | 0 | 79 | 8 |

**M4 selections**

| Task | Grid | Selected | Tuple | Levels | Candidates |
|---|---|---|---|---|---|
| Acrobot | wann  | grouping 2 | [3.0, 0.5] |  | 96 |
| Acrobot | hw odin | grouping 0 | [4.375, 3.75] | [7, 6] | 133 |
| Acrobot | hw spinnaker2 | grouping 0 | [4.375, 3.75] | [14, 12] | 645 |
| Racing car | wann  | grouping 0 | [1.0, 2.0] |  | 96 |
| Racing car | hw odin | grouping 1 | [1.5, 0.5] | [6, 2] | 133 |
| Racing car | hw spinnaker2 | grouping 0 | [1.875, 1.5] | [15, 12] | 645 |
| Mountain Car | wann  | diagonal (no grouping gain) | [8.0, 8.0] |  | 96 |
| Mountain Car | hw odin | diagonal (no grouping gain) | [8.0, 8.0] | [4, 4] | 133 |
| Mountain Car | hw spinnaker2 | diagonal (no grouping gain) | [8.0, 8.0] | [8, 8] | 645 |

![sigma](fig_sigma.png)
