# Power analysis: number of repetitions (`results_pilot`)

Test: two-sided exact Mann–Whitney between the rep outcomes (held-out mean return) of two methods, Bonferroni over a family of m comparisons, target power 0.80. Rep outcomes modelled as normal with SD σ_rep; effect d = Δ/σ_rep. 4000 simulations per (n, d).

## 1. The floor: the smallest n that can be significant at all

With n reps per method, the smallest two-sided p Mann–Whitney can return is 2/C(2n, n), whatever the effect.

| n | min p | significant possible at m = 4 | m = 12 | m = 30 |
|---|---|---|---|---|
| 3 | 0.10000 | **no** | **no** | **no** |
| 4 | 0.02857 | **no** | **no** | **no** |
| 5 | 0.00794 | yes | **no** | **no** |
| 6 | 0.00216 | yes | yes | **no** |
| 7 | 0.00058 | yes | yes | yes |
| 8 | 0.00016 | yes | yes | yes |
| 9 | 0.00004 | yes | yes | yes |
| 10 | 0.00001 | yes | yes | yes |

Minimum n per family size: m = 4: **5**, m = 12: **6**, m = 30: **7**.

## 2. σ_rep from the pilot

| Task | M0 | direct (≥2 reps) | P1 engine spread | P2 checkpoint | P3 validation | low / central / high |
|---|---|---|---|---|---|---|
| Racing car | 1179.5 | nan | 8.56 | 16.51 | 19.27 | 8.56 / 16.51 / 19.27 |
| Mountain Car | -98.8 | nan | 0.03 | 0.02 | 0.01 | 0.01 / 0.02 / 0.03 |
| Acrobot | -78.3 | nan | 0.11 | 0.97 | 0.98 | 0.11 / 0.97 / 0.98 |

## 3. Required n per method (power 0.80)

Δ = smallest effect worth detecting, as a fraction of |M0|. Cells: n for σ_rep low / central / high; '>30' = not reached by n = 30.

**Bonferroni family m = 4** (α = 0.0125)

| Task | Δ = 1 % of M0 | Δ = 2.5 % of M0 | Δ = 5 % of M0 |
|---|---|---|---|
| Racing car | 11.80: 14 / >30 / >30 | 29.49: 5 / 10 / 13 | 58.98: 5 / 5 / 6 |
| Mountain Car | 0.99: 5 / 5 / 5 | 2.47: 5 / 5 / 5 | 4.94: 5 / 5 / 5 |
| Acrobot | 0.78: 5 / >30 / >30 | 1.96: 5 / 8 / 8 | 3.91: 5 / 5 / 5 |

**Bonferroni family m = 12** (α = 0.0042)

| Task | Δ = 1 % of M0 | Δ = 2.5 % of M0 | Δ = 5 % of M0 |
|---|---|---|---|
| Racing car | 11.80: 18 / >30 / >30 | 29.49: 6 / 12 / 16 | 58.98: 6 / 6 / 7 |
| Mountain Car | 0.99: 6 / 6 / 6 | 2.47: 6 / 6 / 6 | 4.94: 6 / 6 / 6 |
| Acrobot | 0.78: 6 / >30 / >30 | 1.96: 6 / 10 / 10 | 3.91: 6 / 6 / 6 |

**Bonferroni family m = 30** (α = 0.0017)

| Task | Δ = 1 % of M0 | Δ = 2.5 % of M0 | Δ = 5 % of M0 |
|---|---|---|---|
| Racing car | 11.80: 20 / >30 / >30 | 29.49: 7 / 14 / 18 | 58.98: 7 / 7 / 7 |
| Mountain Car | 0.99: 7 / 7 / 7 | 2.47: 7 / 7 / 7 | 4.94: 7 / 7 / 7 |
| Acrobot | 0.78: 7 / >30 / >30 | 1.96: 7 / 12 / 12 | 3.91: 7 / 7 / 7 |

## 4. Cost per repetition (from the pilot timing; full 200k budget, all configurations)

| Task | hours per rep | n = 5 | n = 8 | n = 10 | n = 15 | n = 20 |
|---|---|---|---|---|---|---|
| Racing car | 3.11 | 15.6 h | 24.9 h | 31.1 h | 46.7 h | 62.3 h |
| Mountain Car | 0.14 | 0.7 h | 1.1 h | 1.4 h | 2.0 h | 2.7 h |
| Acrobot | 0.26 | 1.3 h | 2.1 h | 2.6 h | 3.9 h | 5.2 h |

![power](fig_power.png)
