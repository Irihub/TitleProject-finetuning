# finetuning/ — fine-tuning methods (M0–M4) for the WANN-SNN controllers

All new code for the title project lives here. `../og-wann-cpp` and `../snn-simulator` are **not modified**: their sources are compiled into this build tree, and their task code (`Snn<Task>Task::evalEpisodes`, `evalEpisodesPerSynapse`) is reused unchanged. The method design is in `../FINE_TUNING_PLAN.md`.

## Layout

| Path | What |
|---|---|
| `CMakeLists.txt` | Builds `ft_eval_server_{car,disc_mc,acrobot}` against `../og-wann-cpp` and `../snn-simulator/build_cmake` |
| `cpp/eval_server.cpp` | Persistent batch evaluator. It loads one network plus its config and answers `PS` (per-synapse magnitudes) and `SW` (shared weight) requests on stdin/stdout. For M3 it also answers `REC` (record a reference network's behaviour) and `BM` (behaviour mismatch of candidates). Candidates × episodes run in parallel with OpenMP. The full protocol is in the file header. |
| `cpp/records.hpp`, `cpp/record_<task>.inc` | M3 behaviour recording and replay. Each `record_<task>.inc` is a **copy** of that task's `runEpisode()` with record hooks; every `REC` request checks it against the original (see below). |
| `configs/networks.json` | The three chosen networks (paths relative to `og-wann-cpp/`) |
| `python/ftlib/evaluator.py` | `EvalServer` Python client |
| `python/ftlib/engines.py` | Ask/tell ES: `cmaes` (CMA-ES, via the `cmaes` package), `slres` (SLR-ES, implemented from the paper's Algorithm 1 and Table 1), `rmes` and `r1es` (ported from PyPop7, Apache-2.0) |
| `python/run_batch.py` | Runs many M1 runs (tasks × engines × reps), P at a time with T threads each; resumable |
| `python/ftlib/seeds.py` | Disjoint episode-seed ranges: tune, validation, hold-out, pilot |
| `python/m1_tune.py` | **M1**: per-synapse continuous tuning in log-weight space |
| `python/m2_tune.py` | **M2**: per-synapse search directly on hardware levels: CMA-ES with Margin (`cmawm`), the categorical search CatCMAwM (`cat`, added 2026-12-14), or the (1+λ) port of `wann_car_odin_finetune` (`oneplus`) |
| `python/ftlib/ttest.py` | One-sided paired t-test, ported from `main_car_odin_finetune.cpp` (no scipy) |
| `python/m3_quantize.py` | **M3**: behaviour-matching quantization of an M1 result, compared against round-to-nearest (RTN) |
| `python/m4_grid.py` | **M4 / M4-HW**: post-hoc multi-weight WANN (k weight groups, exhaustive tuple grid) |
| `python/m4_catcma.py` | **M4-CatCMA** (hardware stage only): grouping and k level values searched together by CatCMA; k tuned by Optuna |
| `python/ftlib/quant.py` | Emulated hardware grids (b-bit levels × Δ, RTN, floor/ceil); shared with M2 / M4-HW |
| `python/ftlib/stats.py` | Statistics without scipy: exact Wilcoxon (two- and one-sided), Friedman (permutation p), Holm, hierarchical bootstrap, TOST equivalence |
| `python/report.py` | Tables, figures and the network-level statistics of the proposal for one results root |
| `python/tools/power_analysis.py` | Simulated power of the per-network Wilcoxon test: repetitions per network needed |
| `python/tools/final_runs.py` | Definitive runs (200k) with the best Optuna parameters of every study, in one stoppable pool; `--dry-run` prints the plan and an estimate |
| `python/tools/optuna_dashboard.py` | HTML dashboard of the Optuna studies: history, slice plots, importance, per-network heatmap, trials table |
| `python/tools/results_dashboard.py` | HTML dashboard of the definitive results (reads report.py's CSVs and the runs' traces): gain matrix, forest plots, per-network heatmaps, convergence, run health |
| `python/tools/train_new_seeds.py` | Trains extra WANN seeds (default 11–29) of each task's selected rank exactly as Torres's phase 3 did (same config, binary and seed formula; acrobot with its original weight list); `--repro-test` first checks that the current build reproduces the original training; `--dry-run` prints plan, estimate and commands. TRAINING: only the user launches it |
| `python/tools/plateau_probe.py` | Measures how often perturbed networks give bit-identical episodes (used to choose σ0) |
| `results/` | Run outputs (`results/m1/<task>/<engine>_rep<r>/`, `results/m3/<task>/<source>_<bits>b_rep<r>/`) |

## Build (WSL / Linux)

```bash
cd finetuning
cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j$(nproc)
python3 -m pip install --user cmaes      # numpy is also required
```

**How it builds without touching og-wann-cpp.** `eval_server.cpp` `#include`s the task's `.cpp` (a unity build) instead of compiling it separately, so the M3 recorders can reuse its file-local helpers (`makeEncoder`, `decodeActions`, env types). The task *header* is included with `private` mapped to `public`, so the recorders read the task's own config fields (`windowMs_`, `encoder_`, …) and call its own `buildNetwork()`, instead of re-deriving them.

Regression check: `SW` with `baseSeed = s*10000 + wi*100` reproduces `og-wann-cpp/eval_results/<run_key>/*_best_episodes.csv` exactly. `PS` with every magnitude equal to w0 gives identical results. Both were checked for car r00 s06 at seed 0: 781.1629, 1393.068, 47.45415, …

## Run M1

```bash
python3 python/m1_tune.py --task car --engine cmaes --rep 0 --sigma0 0.35 \
    --eps 10 --budget 200000 --gens 10000 --hold-eps 500 --threads 16
```

Each generation evaluates λ offspring plus the current mean on the same K fresh seeds. Every `--val-every` generations, the mean and M0 are evaluated on a fixed validation set, which is used only to pick a checkpoint. At the end, M0, the final mean and the best-validation mean are compared on held-out seeds (paired, with a bootstrap CI).

The default reward is `original`; `--reward shaped` uses the training reward for Mountain Car and Acrobot. `--pilot` switches to the pilot seed range.

### What controls threads, episodes and runs

| Quantity | Controlled by |
|---|---|
| Threads of one run | `--threads T` → `OMP_NUM_THREADS` of that run's C++ server. Default: `$FT_THREADS`, else 8. Never OpenMP's own default, which is all 576 hardware threads on mullo. The Python side is single-threaded; BLAS is pinned to 1 thread. |
| Runs at the same time | `run_batch.py --parallel P`; total ≈ P × T hardware threads |
| Number of runs | `run_batch.py --tasks … --engines … --reps …`; runs = tasks × engines × reps |
| Tuning episodes per generation | (λ + 1) × K. Set λ with `--popsize` (default 4 + ⌊3 ln n⌋: 14 for car, 17 for Mountain Car and Acrobot). Set K with `--eps` (default 10). The +1 is the mean ("center"). |
| Length of a run | `--gens G` and/or `--budget B` (tuning episodes), whichever comes first |
| Validation episodes | 2 × `--val-eps` every `--val-every` generations (M0 and the center) |
| Hold-out episodes | 3 × `--hold-eps` (M0, final, best-validation), once at the end |
| Which seeds | No count to set. Generation g of rep r uses K fresh seeds `tune_seed(r, g)` (`ftlib/seeds.py`). Validation and hold-out seeds are fixed and shared by all methods and reps, so comparisons are paired. **Since 2026-11-25 there are two hold-out ranges:** runs with `--pilot` (M1–M4; `run_suite.py` always passes it) use the pilot range, and runs without it use the definitive range, which nothing has evaluated yet. Pass `--pilot` in every test, smoke run or pilot. `--rep` also seeds the optimizer's random numbers. |

## Hardware targets (stage B)

There are two targets, and each fixes the weight grid. The sign is always the connection's own, so it costs no level.

| Target | Magnitude levels | L0 (level = trained w) | Flags | Source |
|---|---|---|---|---|
| ODIN | 0..7 (3 bits) | 4 | `--bits 3 --l0 4` | HARDWARE_PORTING §1 |
| SpiNNaker 2 (`izhikevich` synapse word) | 0..15 (4 bits; chip integers −15..15) | 8 | `--bits 4 --l0 8` | HARDWARE_PORTING §3c item 4b |

`run_batch.py --target odin|spinnaker2` sets these flags for M2, M3 and M4. The bits appear in the output folder names, so results for the two targets don't collide.

M4-HW on SpiNNaker 2 uses a **coarse grid**: only the even levels {2, 4, …, 14} (`--level-step 2`, folder suffix `s2`, e.g. `hw4bs2_k3_source_rep0`). With k = 3 that is 7³ = 343 tuples, the same as ODIN, instead of 15³ = 3,375. The trained weight (L0 = 8) stays on the grid. `run_batch.py --target spinnaker2` and `optuna_tune.py` apply it automatically; `--m4-level-step 1` restores the full grid.

This emulates the **weight grid only**. The other differences between each chip and our simulator are not modelled yet: synapse dynamics, neuron numerics, and reset (HARDWARE_PORTING §3c G-S2.1–G-S2.4).

## Run M2 (stage B: search directly on hardware levels)

```bash
python3 python/m2_tune.py --task car --engine cmawm --sigma0 1.0 --rep 0 --budget 200000 --gens 100000 --hold-eps 500
python3 python/m2_tune.py --task car --engine oneplus --confirm-eps 100 --rep 0 --budget 200000 --gens 100000 --hold-eps 500
python3 python/run_batch.py --method m2 --tasks car,disc_mc,acrobot --engines cmawm,cat,oneplus --reps 0-4 \
    --parallel 4 --threads 16 --sigma0 car=1.0,disc_mc=0.3,acrobot=1.0 -- --budget 200000 --gens 100000
```

- **Search space:** one level 0..2^b−1 per synapse (ODIN 0..7; 0 = off), magnitude = level·Δ with Δ = w0/`--l0` (default 4). The start, every synapse at level 4, is exactly M0.
- **`cmawm` engine:** CMA-ES with Margin (`cmaes.CMAwM`), with λ = 4+⌊3 ln n⌋ and margin = 1/(nλ). `--sigma0` is in levels. Each generation evaluates λ offspring plus the rounded mean on K common fresh seeds.
- **`cat` engine (2026-12-14):** CatCMA with Margin (`cmaes.CatCMAwM`, Hamano et al. GECCO 2025; `cmaes` ≥ 0.12) with categorical variables only: each synapse is one categorical variable whose categories are the hardware levels, so the search assumes **no order** between levels, unlike `cmawm`. Same search space, loop, budget and checkpoints as `cmawm`.
  - Start = M0: each synapse puts 1 − `--p-change` on level L0 and spreads `--p-change` evenly over the other levels (level 0 included). `--p-change` plays σ0's role (default 0.1; Optuna 0.01–0.5, log scale).
  - λ = 4+⌊3 ln n⌋ × `--popsize-mult`; the categorical margin is the library's fixed formula. The center is each synapse's most probable level. The trace's `sigma` column holds the spread (mean probability of sampling another level than the most probable one).
  - Why: it is the proposal's hardware-stage counterpart of `cmawm` on exactly the same space, so the pair tests whether using the order of the levels helps (spiking thresholds can make neighbouring levels behave very differently).
- **`oneplus` engine:** the (1+λ) of `wann_car_odin_finetune` with the same defaults.
  - λ = 16 and 1–3 mutations per child.
  - The top-2 screened children are confirmed with a one-sided paired t-test at p < α/k, plus a minimum effect.
  - Confirmation episodes count toward `--budget`.
- **Reporting, as in M1:** a validation checkpoint every `--val-every` generations. The best uniform level is picked on validation at the start. The hold-out pairs M0, best_uniform, M2_final and M2_bestval.

## Run M3 (stage B: quantize an M1 result)

```bash
python3 python/m3_quantize.py --task disc_mc --rep 0 --bits 3 \
    --source results/m1/disc_mc/cmaes_rep0/weights_bestval.json
# all reps, paired with M1 (rep r of M3 quantizes rep r of M1):
python3 python/run_batch.py --method m3 --tasks car,disc_mc,acrobot --engines cmaes --reps 0-4 \
    --parallel 4 --threads 8 -- --calib-eps 20 --hold-eps 500
```

Steps:
1. **Record.** The source network's behaviour is recorded on `--calib-eps` calibration episodes (one seed block per rep), plus a fixed validation recording.
   - A recording keeps, for every env step, the exact network input (spike trains or currents), the output spikes and the action.
   - All three configs reset the network between env steps, and synapses are stateless. So each step can be replayed alone, open-loop on the same state. Replaying the source weights gives exactly zero mismatch.
2. **Grid.** The grid is b-bit levels {0..2^b−1}·Δ (ODIN: b = 3).
   - `--scale auto` (the default) runs RTN at about 35 candidate Δ values: the w0/L0 rule for each L0, max-clipping at several quantiles, and a geometric grid. It keeps the Δ whose behaviour is closest to the source.
   - Alternatives: `--scale max` (Δ = max|w|/7), `--scale l0:K` (Δ = w0/K), or a number.
3. **RTN** at that Δ is the baseline.
4. **M3.** Greedy best-improvement search over per-synapse rounding, starting from RTN.
   - Move sets: `--moves adaround` (floor/ceil, the AdaRound space) or `pm1` (±1 level).
   - The objective is lexicographic: (steps with a different action, for Mountain Car/Acrobot; or Σ|Δaction|, for car), then the output spike distance (|count| + |first-spike time|), which breaks ties.
5. **Report.**
   - Behaviour on the calibration and validation recordings.
   - Paired held-out returns on the same hold-out seeds as M1, for: source, RTN_max (textbook Δ = max|w|/7), RTN, M3 and M0.

Recorder check: each `record_<task>.inc` is a copy of that task's `runEpisode()`, so it could drift if og-wann-cpp changes. To catch this, every `REC` request also runs `evalEpisodesPerSynapse()` on the same seeds. The Python client raises if the rewards are not bit-identical. All three tasks passed on 2026-11-23.

## Run M4 (multi-weight grid; stage A with `--grid wann`, stage B with `--grid hw`)

```bash
python3 python/m4_grid.py --task car --grid hw --bits 3 --l0 4 --k 3 --rep 0 \
    --budget 200000 --confirm-eps 100 --hold-eps 500
python3 python/run_batch.py --method m4 --tasks car,disc_mc,acrobot --m4-grids wann,hw --m4-k 3 \
    --reps 0-4 --parallel 4 --threads 8 -- --budget 200000 --confirm-eps 100 --hold-eps 500
```

**Budget of M1, M2 and M4-CatCMA (2026-12-08).** A generation costs (λ+1)·K episodes (+ the re-evaluated elites for paired SLR-ES). When the budget left cannot pay a full generation, the last one uses K' = ⌊left / networks⌋ episodes per network (`ftlib/budget.py`), so a run uses its budget to within one episode per network instead of overshooting it by up to a whole generation (6–7 % at λ×2, K = 20). λ is unchanged, so the libraries' update is valid; only the last ranking is noisier. The last generation is always validated. `summary.json` records `last_gen_eps`. M2's `oneplus` engine (not in the Optuna studies) uses a hard cap instead.

**Budget (2026-12-08, user decision).** M4 gets the same episode budget as M1/M2 (`--budget`, 200k in the definitive runs, 10k in Optuna). Screening + confirmation must fit in it: the confirmation takes (2 + `--top` + 1) × `--confirm-eps`, and the screening episodes per candidate are what is left divided by the number of candidates (rounded down). What the rounding leaves over is split evenly among the confirmed networks (since 2026-12-08; `--confirm-eps` is then a minimum), so a run uses its budget to within a few episodes instead of leaving up to 18 % of a 10k budget unused. `--screen-eps` is only used without `--budget` (pilots). With a fixed budget, more groupings (`--samples`) or a larger `--top` mean fewer screening episodes per candidate, so Optuna tunes those two (and `--include-zero` for hw), not the screening episodes.

The topology stays frozen. The connections are split into k groups, and synapse e gets u_{g(e)}, so there is still one weight per synapse. Every k-tuple of U^k is evaluated.

**Grids:**
- `wann`: U = `WEIGHT_VALS`.
- `hw`: U = levels {1..7}·Δ, with Δ = w0/`--l0`, so level `l0` is the trained weight. `--include-zero` adds level 0, which switches a group off.
- `custom`: U = `--values`, e.g. values above Mountain Car's 8.0.

**Grouping:**
- `source` (default): each presynaptic neuron is hashed into a group. This suits ODIN, where the sign is per source.
- `edge`: Gadikar's per-connection hash.
- `--samples` groupings are drawn per rep.

**Selection:**
1. Screen every candidate on the same common episodes (from `--budget`, or `--screen-eps`). Diagonal tuples are the plain shared-weight nets and are evaluated once.
2. Re-evaluate `--top` off-diagonal candidates, the 2 best diagonals and M0 on fresh seeds.
3. M4 = the best confirmed candidate (it may be a diagonal, which would mean grouping did not help); best_diag = the best re-selected shared weight.
4. Paired hold-out of M0, M4 and best_diag.

**Cost:**
- Candidates = |U| + samples × (|U|^k − |U|). For k = 3 (the proposal, since 2026-11-30) that is 6 + samples × 210 (wann), 7 + samples × 336 (ODIN hw) or 15 + samples × 3360 (SpiNNaker2 hw); k = 2 gave 96 (wann) or 133 (ODIN hw) with 3 samples.
- For k = 3 with the hw grid: 1,015 candidates. On car with a 200-episode screen that is ≈ 203k episodes, ≈ 30 min.

## Run M4-CatCMA (second M4 engine: learned grouping, hardware stage only; added 2026-12-08)

`python/m4_catcma.py`. Same network model as `m4_grid.py` (k shared values, one weight per synapse, signs fixed, source grouping), but the grouping is **searched** instead of drawn at random: one CatCMA run (Hamano et al., GECCO 2024; class `cmaes.CatCMA`, which keeps a minimum probability on every group) optimises the group of every source neuron (categorical, k options each) together with the k values.

**Hardware stage only, k not fixed (user decision 2026-12-08).** M1 already covers full precision, so M4-CatCMA runs only on the hardware levels. No k is fixed in advance: the Optuna study `m4:catcma_hw` tunes k from 2 up to the number of levels (8 on ODIN, 16 on SpiNNaker 2), per task and target, and the definitive runs use that k (`run_batch.py --catcma-k car=…,disc_mc=…`). M4-grid stays at k = 3. `--grid wann` still works but is not part of the proposal.

```bash
python3 python/m4_catcma.py --task car --grid hw --bits 3 --l0 4 --k 5 --rep 0 --budget 200000 --gens 10000
python3 python/run_batch.py --method m4 --tasks car --m4-grids catcma_hw --target odin --catcma-k car=5 \
    --net-seeds all --reps 0-9 --parallel 8 --threads 8 -- --budget 200000 --gens 10000 --eps 10
```

- **Values.** `--grid wann`: continuous, in log-weight space with M1's bounds; `--sigma0` in log units (default 0.35). `--grid hw`: levels 0..2^b−1 (level 0 = group off, as M2), searched as bounded continuous level coordinates and rounded (as CMAwM does); `--sigma0` in levels (default 1.0). SpiNNaker 2 uses the **full** 4-bit grid (no coarse grid: nothing is enumerated).
- **Why CatCMA and not CatCMAwM (2026-12-08):** without integer variables the two classes use the same updates; they differ only in how they keep values in bounds. CatCMAwM's integer variables have no bound: on a toy problem the mean drifted past the top level without limit (step size → 1e32), and bounding them made it crash. With rounded bounded values, CatCMA solved 5/10 toy seeds, CatCMAwM 3/10, neither crashed.
- **Start = M0:** the k values start at the trained weight (level L0) and the group probabilities at 1/k, so the first center is the original network.
- **Loop, budget, checkpoints, hold-out:** as M1/M2. Each generation evaluates λ candidates + the center on K common episodes, and the budget counts (λ+1)·K. λ = 4 + ⌊3 ln(k + #source neurons)⌋ × `--popsize-mult`. Validation is outside the budget. The best uniform network (WANN values or levels) is chosen on validation. Hold-out rows are `M0`, `best_uniform`, `M4_final` and `M4_bestval`.
- **Outputs:** `results/m4/<task>/netSS/catcmahw<b>b_k<k>_source_rep<r>/`. `weights_*.json` holds the k values, the group of every source neuron and every connection's group and magnitude. `trace.csv` logs the center's values, the group sizes, the mean max group probability (convergence of the grouping) and the effective step size σ·√mean(diag C).
- **Optuna:** study `m4:catcma_hw` (per target), 40 trials (σ0, K, λ multiplier, k ∈ 2..2^bits). There is no stage-A CatCMA study.
- **Sizes of the selected networks** (source neurons = categorical variables): car 13–41, Mountain Car 8–34, acrobot 39–103.

**M0** needs no code of its own. It is the `M0_shared` row of every hold-out table, i.e. the network with its shared weight, evaluated on the same seeds. An optional "M0+" (re-tuning the single scalar continuously) is a 1-D sweep over `SW`.

## Many networks per task + Optuna (2026-11-29)

**Networks.** Fine-tuning runs on *all* the WANN seeds of one rank (one hyper-parameter configuration of Torres's phase 3), not on one network. The rank is the one whose seeds perform best *on average*:

```bash
python3 python/tools/select_networks.py --write            # all tasks; evaluation only (~5 min, 16 threads)
python3 python/tools/select_networks.py --tasks disc_mc --run-key <new_run_key> --write   # a new network family
python3 python/tools/select_networks.py --tasks acrobot --run-key acrobot_small_first_spike_w8 --write   # the acrobot family in use (see below)
```

**30 networks per task (teacher, 2026-12-18).** Phase 3 left 11 seeds per rank, so seeds 11–29 of the selected rank are trained with `tools/train_new_seeds.py` (`--repro-test` first), then registered without re-choosing the rank:

```bash
python3 python/tools/select_networks.py --keep-rank --write  # evaluates only the new seeds, appends them to configs/selection/<task>.csv
```

**Families in use (Cristóbal; acrobot changed 2026-12-18):** `car_ttfs_first_spike_discrete`, `disc_mc_small_rate_argmax_discrete` and, for acrobot, `acrobot_small_first_spike_w8` (rank 1 selected, same result as the 2026-12-02 selection). The `_w8` nets were evolved with the current compiled acrobot list {0.5, 1, 2, 3, 5, 8}, so the registry entry has no `"weight_vals"`. The registry `"weight_vals"` mechanism (`EvalServer` adds `alg_weight_vals` to a copy of the override, `configs/overrides/<run_key>/`) remains for families evolved with another list, such as `acrobot_small_rate_argmax_discrete` ({0.5, 1, 1.5, 2, 2.5, 3}), used from 2026-12-08 to 2026-12-18; its selection and the registry before the switch are kept in `configs/selection/superseded/`.

- Every (rank, seed) network is evaluated at its own `.wi` shared weight (M0) on 200 fresh episodes. These come from the SELECT seed range, which is disjoint from every other range.
- Outputs: `configs/selection/<task>.{csv,json}`. With `--write` it also stores `run_key`, `rank` and `seeds` in `configs/networks.json`. The old `net`/`override`/`wi` keys stay as the single default network.
- Every method script takes `--net-seed S`, and its default output becomes `results/<m>/<task>/netSS/...`.
- `run_batch.py --net-seeds all` runs tasks × engines × networks × reps.
- `report.py` and `tools/power_analysis.py` read both layouts (`<run>/` and `netSS/<run>/`), and with `--optuna` the best trial of every Optuna study.

**Seed sets.** Every method script takes `--seed-set final|pilot|optuna`; `--pilot` is the same as `--seed-set pilot`. Optuna trials use their own tuning and objective ranges (`ftlib/seeds.py`), so the definitive tuning and hold-out seeds stay untouched.

**Optuna** (`python/optuna_tune.py`; install with `pip install --user optuna`).
- A study is one method variant on one task (and one target for stage B).
- A trial is one hyper-parameter set, run on every network of the selected rank × 10 repetitions with small budgets: 10k tuning episodes per run for M1, M2 and M4 by default, or `--budget B`. A study folder keeps the setup it was started with: the driver stops if a study's `best.json` shows other fixed arguments (e.g. another budget). Use a new `--results` folder for another budget.
- The objective is mean(method − M0) over those runs, on 100 objective episodes per candidate.
- λ multiplier ∈ {0.5, 1, 1.5, 2} (× the library default) for M1, M2 and M4-CatCMA (widened 2026-12-08). The guard also compares the search space stored in best.json, so a study made with another space (or before 2026-12-08) stops the driver.
- Only each method's knobs are searched; see the file header. What defines the method in the proposal stays fixed (M4-grid: k = 3, source grouping; M3: floor/ceil; M4-CatCMA tunes k).

```bash
python3 python/optuna_tune.py --estimate                                    # hours per study for P x T threads
python3 python/optuna_tune.py --studies all --tasks disc_mc,acrobot,car --parallel 8 --threads 8
python3 python/optuna_tune.py --best                                        # best parameters per study
```

- **Threads:** P × T (default 8 × 8 = 64), plus P mostly idle Python processes.
- **Stop now:** `kill $(cat results_optuna/driver.pid)`, `touch results_optuna/STOP_NOW` or Ctrl+C. Every running run is killed immediately.
- **Stop after the current trial:** `touch results_optuna/STOP`.
- **Resume:** run the same command again. The interrupted trial is re-queued, and finished runs are cached per parameter set. Both were tested on 2026-11-29.
- M1/M2 now also validate their last generation when the budget runs out, so a short run always has a final checkpoint candidate.

## Run everything once: pilot suite + report (2026-11-24)

`python/run_suite.py` runs every method once, in dependency order:
1. M1 (cmaes, slres, slres_paired) and M4 wann.
2. For each target (ODIN, SpiNNaker 2): M3 of each M1 result, then M2 (cmawm, oneplus), then M4-HW.
3. `python/report.py`.

It writes to `results_pilot/`, not `results/`, so the real runs never skip a configuration because a pilot already produced it. The pilot settings are listed in the script's header (car budget 50k, others 200k; 500 hold-out episodes).

```bash
python3 python/run_suite.py --smoke      # tiny budgets into results_smoke/, checks the pipeline (~5 min)
python3 python/run_suite.py              # the pilot suite (~2-2.5 h on the user PC, 16 threads)
python3 python/report.py --results results_pilot                     # rebuild the report
python3 python/report.py --results results --full-nets 11 --full-reps 10
python3 python/report.py --results results_optuna --optuna --out results_optuna/report   # best Optuna trials
python3 python/tools/power_analysis.py --results results_optuna --optuna  # repetitions per network
```

Definitive runs with the best Optuna parameters, for exactly the studies of the Optuna root (M3 starts after M1):
```bash
python3 python/tools/final_runs.py --optuna results_optuna_10k --dry-run              # plan + estimate
nohup python3 python/tools/final_runs.py --optuna results_optuna_10k --reps 0-5 --parallel 55 --threads 6 > final_runs.log 2>&1 &
python3 python/tools/power_analysis.py --results results                             # re-estimate r after 6 reps
python3 python/report.py --results results && python3 python/tools/results_dashboard.py --results results   # tables + charts
```

`report.py` writes `<results>/report/` (or `--out`):
- `report.md`
- `conclusions.csv`, `holdout.csv`, `pairwise.csv`, `per_network.csv`, `timing.csv`
- PNG + PDF figures:
  - a forest plot of every method vs M0 per task (hierarchical CIs, one dot per network);
  - validation-gain curves (every run plus the median);
  - M1 σ traces;
  - the estimated cost of the full protocol (networks × repetitions).

**Statistics (proposal, Evaluación de la solución; 2026-12-03).** Every method script saves `holdout_returns.npz`, the per-episode hold-out returns on the shared hold-out seeds. The unit of analysis is the network: a method's value on a network is the mean of its repetitions, and all comparisons are paired by network. A block is one task × stage/hardware. Its treatments are the baselines (M0; on hardware also the best uniform level) and the primary methods. For each block the report runs:
1. A Friedman test with networks as blocks. The p-value comes from permutation, so it stays valid with few networks.
2. If Friedman p < 0.05: every pair is compared with the exact two-sided Wilcoxon signed-rank test on the per-network differences, with Holm correction within the block.
3. A 95 % CI for every difference, by hierarchical bootstrap (networks, then repetitions; 10,000 replicates).
4. For pairs that do not differ: TOST equivalence with a margin of ±2.5 % of |M0|.
5. A conclusion row:
   - best method;
   - "beats every baseline" (hypothesis, part 1);
   - "methods differ" (part 2);
   - recommended method: the cheapest in episodes to converge among the methods equivalent to the best.

Secondary checkpoints (final instead of best-validation, RTN with max scale, best shared weight of the M4 grid) are shown but not tested. With a single network only descriptions are given. `tools/power_analysis.py` simulates the same Wilcoxon test with 11 networks at α/m (m = 6 in stage A, 15 in stage B). The model is in its header. It reports the power per pair for r = 1..20 repetitions per network and the ceiling for r → ∞, which is limited by the heterogeneity between networks. It also reports the r beyond which more repetitions barely help, and the minimum detectable effect.

`run_batch.py --results <root>` picks the results root. Every batch appends one row per finished run to `<root>/batch_timing.csv`.

## Measured costs (user PC, WSL, 16 threads, 2026-11-23)

| Task | n_conn | episodes/s (16 thr) | 200k-episode run |
|---|---|---|---|
| Car | 35 | ≈ 145 | ≈ 23 min |
| Mountain Car | 79 | ≈ 2000–3700 (shorter episodes are faster) | ≈ 1–2 min |
| Acrobot | 77 | ≈ 1600 | ≈ 2 min |

## Findings so far (pilots, not results)

- **Plateaus** (`plateau_probe.py`, 32 perturbations × 10 episodes). Small weight changes often leave every spike time on the 1 ms grid unchanged, so episodes are bit-identical:
  - Car: 100 % identical at σ ≤ 0.01; 41 % at σ = 0.1.
  - Acrobot: 82 % identical at σ = 0.1.
  - Mountain Car is the opposite. It is extremely sensitive: σ = 0.003 already costs about 10 steps on average.
- **σ0 must be set per task.** On Mountain Car, CMA-ES with σ0 = 0.35 drove the mean from −99 to −117; σ0 = 0.05–0.1 is safe. On car, random perturbations at σ = 0.1–0.35 improve M0 on average, so 0.35 is reasonable there.
- **Rm-ES and R1-ES collapse** (σ → 0 within 10–20 generations) on both Mountain Car and car, with or without `--random-ties`. The success rule targets q* = 0.3: a plateau or a sharp optimum gives almost no "successes", so σ shrinks geometrically. CMA-ES (cumulative step-size adaptation) kept σ stable. This matters for SLR-ES if it uses the same success rule.
- **SLR-ES is validated on noiseless functions.**
  - It beats CMA-ES on sphere and on the separable ellipsoid at n = 40.
  - On the rotated ellipsoid it needs 21,669 evaluations per dimension; the paper's Fig. 7b shows ≈ 2×10⁴.
  - **It still collapses on our tasks:** σ → 0 by generation ≈ 15 on Mountain Car and ≈ 40 on car. Its "≤" rule cancels exact ties, so the cause is noise. The success rule compares the top-μ of consecutive generations, which were evaluated on *different* seeds. Seed luck dominates that comparison, so E[q] ≈ 0 < q* = 0.3, and σ shrinks every generation.
  - The paper lists "RL tasks with noise handling" as future work.
- **`--engine slres_paired`, our noise fix, implemented 2026-11-23.** It is `SLRESEngine(paired=True)`: the previous top-μ solutions are re-evaluated on the current generation's seeds before the success rule compares them. That costs +μ evaluations per generation, about +50 %. Everything else is unchanged.
  - **Noiseless sphere:** bit-identical to `slres`, as it must be.
  - **Noisy sphere** (generation-level noise, like changing episode seeds): `slres`'s σ collapses to 1e-50 and stalls at f = 38. `slres_paired` keeps σ alive and reaches f = 4.3; CMA-ES reaches 6.2.
  - **Car:** σ stays alive (0.53 → 0.68 at gen 79; `slres` collapsed by ≈ 40). Best-validation +40 vs M0, CI [−1, +81] (pilot, 300 hold-out episodes).
  - **Mountain Car: still shrinks**, for a different reason. Mountain Car's M0 sits on a sharp optimum, so offspring genuinely lose to the previous elites, and shrinking is the correct reaction. Once σ is small, episodes become bit-identical, ties cancel, q = 0 < q* = 0.3, and σ keeps shrinking: a *plateau* collapse, which the paired fix does not address. The outcome equals CMA-ES's (+0.3).
- **M3 smoke tests** (SLR-ES pilot sources, and a synthetic Acrobot source; not results):
  - **Cost: M3 is cheap.** About 1 s for Mountain Car, 7 s for Acrobot and 5–15 s for car. One car candidate replays 8,000 steps in about 0.06 s on 16 threads.
  - **The scale search already does most of the work.** With `--scale auto`, RTN matched the source's behaviour almost exactly: Mountain Car 0 % of actions changed; car Σ|Δaction| = 7.3 over 8,118 steps. No single floor/ceil or ±1 move improved on it, so M3 = RTN there.
  - **With a poor Δ the search does real work.** With car at Δ = w0/4 (10 synapses clipped at level 7), M3 cut the action error 5.6× in 4 moves.
  - **Matching behaviour ≠ maximizing reward.** In that run, RTN's distortion happened to *raise* car's reward (+53, CI excludes 0), and M3 moved the reward back toward the source's.
  - **Mismatch fraction is not meaningful for car.** Car's actions are continuous, so any 1 ms first-spike shift counts as a mismatch; use the L1 values for car.
  - **These sources were too close to M0** (SLR-ES collapsed), so they cannot tell whether M3 beats RTN. That needs real M1 results.
- **M2 pilots** (3-bit, Δ = w0/4, 30k tuning episodes, pilot seeds, one repetition, not results):
  - **Mountain Car:**
    - `cmawm` with σ0 = 1 level degraded the network: −8.8 vs M0, CI [−12, −6]. One level is ±25 % of w0, and the run moved 15–70 synapses at once.
    - With σ0 = 0.3 the result was +0.3 [+0.2, +0.4]. `oneplus` also gave +0.3, accepting 1 change of 2 synapses.
    - Each run took about 15–20 s.
  - **Car:**
    - `cmawm` with σ0 = 1: final **+32 vs M0, CI [+1, +64]**, with 8 synapses switched off. Best-validation was +7.5, not significant. It took 3.5 min (≈ 145 episodes/s).
    - `oneplus` with the prototype's defaults: final **−41, CI [−68, −14]**. Ten confirmation episodes cannot tell real gains from noise when the episode SD is ≈ 500, so it accepted harmful changes. Use `--confirm-eps 100` or more for car.
    - The best uniform level picked on 30 validation episodes (6) was worse than M0 on the hold-out. **For car, use `--val-eps 200` or more.**
  - **M2 vs M1:** σ0 must be set per task (Mountain Car ≈ 0.3 levels), the same finding as for M1.
- **M4 pilots (k = 2, source grouping, rep 0; one repetition, not results):**
  - **Mountain Car: no gain.** The shared weight 8.0 stays best on `wann`, and also on a custom grid {6, 7, 8, 9, 10, 12}. Mountain Car's optimum is sharp (cf. the plateau probe), and a 2-group grid at these spacings cannot follow it.
  - **Car at 20 screening episodes: screening is noise.** The screening standard error is ≈ 110, so winners at 1289 fell to ≈ 1070 on confirmation; the confirmation step caught it. Use ≥ 200 screening episodes for car.
  - **Car, `--grid hw`, 200 screening / 300 confirmation / 500 hold-out episodes:** M4-HW picked levels (3, 6) at Δ = 0.25, i.e. 0.75 and 1.5. It scored **+47.8 vs M0, 95 % CI [+23.8, +73.3]**. The best re-selected shared weight stayed M0's 1.0, so the gain comes from the grouping. It took 295 s on 16 threads (≈ 100 episodes/s).
- **Car is very noisy** (SD ≈ 500 per episode). A 9k-episode CMA-ES pilot showed no significant change; use the full budget and at least 500 hold-out episodes for car.
