# Tuning log (plan Phase 8.6)

Each entry: the change, the rows it targets, and the measured effect. Timings are wall-clock
seconds of the estimation command inside `stata-mp` (`timer` around `quietly fixreg ...`,
data in memory, `set processors T` and `threads(T)`), on the machine of `ENVIRONMENT.md`
(Ryzen 9 9950X, 16 cores). Ranges are the spread over 5–9 repetitions after one warm-up run.
Data: `bench/data/fx_simple_<n>.dta` (fixest "simple" DGP; `y x1` unless noted).

## 2026-10-11

### 1. Plugin-side sample (`861b13f`)

`prepare` reads the model variables (depvar, regressors, endogenous, instruments) together
with the factors in its one-pass scan and drops observations with a missing value itself; the
ados no longer run `marksample` over the varlist or `markout`. The estimation command takes the
variables from prepare's cache instead of reading them from Stata again.

| Row (T=1) | Before (gate median) | After |
|---|---|---|
| 1e6, absorb(indiv_id year) | 0.056 | 0.042–0.047 |
| 1e6, absorb(indiv_id year firm_id) | 0.092 | 0.079–0.089 |
| 1e5, absorb(indiv_id year firm_id) | 0.011 | 0.011–0.013 |

With one column per cached variable, the estimation-time gather (11 random reads per row)
made 1e7 T=16 with 10 regressors slower than before (0.52–0.55 vs 0.50–0.52), which led to
entries 2 and 3.

### 2. Row-major model cache (`861b13f`)

The cache holds one contiguous row per observation (the C scan writes block variables with a
stride), so the gather reads one row per solver row.

| Phase, 1e7 T=16, 10 regressors | Column cache | Row-major |
|---|---|---|
| prepare read | 0.182 | 0.135 |
| estimation-time gather | 0.089 | 0.078 |
| whole command | 0.52–0.55 | 0.455–0.471 |

### 3. Cache used as is (`861b13f`)

When every estimation variable is cached in prepare's order, nothing was dropped after the
read and the solver rows are unpermuted (panels sorted by the largest FE, e.g. after `xtset`),
prepare's block is the solver block: no gather (0.078 → 0.002 s at 1e7 × 11).

| Row, 1e7 | Old ado path | Entries 1–3 |
|---|---|---|
| T=16, 2 FEs, k=1 | 0.198–0.219 | 0.159–0.169 |
| T=16, 3 FEs, k=1 | 0.350–0.359 | 0.294–0.306 |
| T=16, 2 FEs, k=10 | 0.496–0.522 | 0.385–0.402 |
| T=1, 2 FEs, k=1 | 0.468–0.477 | 0.350–0.358 |
| T=1, 3 FEs, k=1 | 0.938–0.951 | 0.805–0.810 |
| T=1, 2 FEs, k=10 | 1.338–1.360 | 1.049–1.071 |

### 4. `sample=all` (`b59f1f6`)

Without `if`, `in`, weights or ado markouts, touse is 1 everywhere; the ado says so and the scan
skips the touse read (one of the 5–6 SPI reads per observation).

| Row (T=1) | Before | After |
|---|---|---|
| 1e5, 3 FEs (mean of 20) | 0.0115 | 0.0106 |
| 1e6, 2 FEs | 0.040–0.043 | 0.037–0.039 |
| 1e6, 3 FEs | 0.077–0.080 | 0.074–0.077 |
| 1e7, 2 FEs, k=1 | 0.350–0.358 | 0.328–0.339 |
| 1e7, 3 FEs, k=1 | 0.805–0.810 | 0.774–0.789 |
| 1e7, 2 FEs, k=10 | 1.049–1.071 | 1.002–1.020 |

### Rejected

Target: 1e5, 3 FEs, T=1 (gate: fixreg 0.011 s vs fixest 0.011 s). Profile of the 10.6 ms:
SPI read 2.4, session 1.9 (factorize 0.5, structure 0.7, weights 0.5), estimate 5.5, of which
the dense small-block preconditioner 4.3 (assembly 3.6 + LDLᵀ of the 444×444 Schur complement
0.65); the rest is ado code. Times below are `bench_solve --n 1e5 --fe 3` residualize phases.

- **Row-wise small assembly** (each row of S accumulated in L1 from its levels' cells and the
  per-segment level sums): assembly 3.6 → 5.5 ms at T=1 and 1.5 → 2.5 ms at T=16. The rows
  read the 2.4 MB of segment sums at random (L3), which costs more than the current
  L2-resident packed-triangle scatter.
- **Firm as a large block** (Jacobi on the 434 firm levels instead of the dense factor):
  simple R=2: 5.7 → 2.9 ms (10 PCG iterations), but R=11: 7.0 → 20.5 ms and difficult R=2:
  3.5 → 7.2 ms (escalation). Any such rule has to depend on the number of columns, which is
  only known at solve time.

## 2026-10-12

### 5. Small assembly: bitmap read-back instead of a per-segment sort

The touched small coordinates of a segment are marked in a bitmap and read back in ascending
order (clearing it), which replaces the stamp array and the sort of the touched list. Same
summation order, so the results are bit-identical.

| `bench_solve --n 1e5 --fe 3`, assembly (warm runs) | Before | After |
|---|---|---|
| simple, T=1 | 3.5–3.8 ms | 2.9–3.3 ms |
| simple, T=16 | 1.2–1.7 ms | 1.1–1.5 ms |
| difficult, T=1 | 2.3–2.9 ms | 1.9–2.8 ms |

In Stata (1e5, 3 FEs, T=1, `verbose(2)`): preconditioner 4.3 → 3.3 ms, estimate 5.5 → 4.6 ms.

### Rejected

- **Runs of consecutive coordinates as contiguous updates** (the year prefix of every row):
  all runs: simple T=1 3.1 → 3.5 ms, difficult 2.6 → 2.3 ms; runs of ≥ 4 only: simple 3.6 ms,
  difficult 3.0 ms. With random firm codes most runs have length 1, and the run bookkeeping
  per row costs more than it saves.
- **Row blocks sized for L2** (the packed triangle split into 4 row blocks of ≤ 32K entries):
  simple T=1 assembly 3.1 → about 10 ms; every row block rescans all segments.
- **Dense panel for the first small block's columns** (the 10 year columns of every row in a
  35 KB array, the rest packed): simple T=1 3.1–3.3 ms (no gain); with contiguous panel updates
  and unchecked indexing of the rest, also no gain; with the diagonal taken from the level
  weights instead of per-cell writes, 2.9–3.1 ms (≤ 0.2 ms). Gating parts of the loop off
  showed where the 3.3 ms goes: row updates 0.95, per-cell cross counts 1.1, scan, bitmap,
  combine and mirror 1.25.

### The 1e5, 3 FEs, T=1 row

The gate times each run with 1 ms resolution (Stata `timer`, R `system.time`) and compares
medians of 3 runs: both read 0.011 s, which is a FAIL (the rule needs strictly below). At finer
resolution:

| Tool | Measurement | Time |
|---|---|---|
| fixreg | mean of 50 consecutive runs (one timer around the loop) | 10.5–10.7 ms |
| fixest | 50 runs, `Sys.time()` per run | median 11.6 ms, mean 12.9 ms, min 10.3 ms |

With a timer around the `plugin call` in a throwaway copy of `_rf_load` (50 commands), the two
plugin calls took 8.2 of the 10.5 ms, so 2.3 ms is ado code, spread over the sections (post
results 1.0, of which `ereturn post` 0.4, scalars 0.2, r(table) 0.3; sample 0.4; absorb parsing
0.3). Timed directly (500 runs), the ~30 scalar posts through `PostScalar` cost 64 µs per
command (22 µs from Mata), and the per-command plugin version check 4 µs.

### 6. Deferred dense small block (small R, every block small)

When every block is small and assembling + factoring the dense small block is estimated to
cost more than 8 Jacobi PCG iterations, the solve starts with Jacobi on every coordinate. At
the PCG probes (k = 6, 12) the dense factor is built, and PCG restarts from the current
iterate, when the projected remaining iterations cost more than it. Once a probe has had to
build it, later solves of the same solver (the next IRLS weights) build it up front. The
decisions use only the structure, R and PCG values, so results stay identical at any thread
count. Cost model (`solve.rs`): a PCG iteration costs 6e-10 s per cell and (block + column)
when the cells fit in 32 MiB (else `C_CELL` = 2.8e-9) plus `C_COORD` per coordinate and
column; the assembly 8e-10 s per unit of Σ_s d_s², the LDLT `C_FLOP`·m³/3.

| `bench_solve --n 1e5 --fe 3`, residualize (best of 5, 2 interleaved rounds) | Before | After | Path after |
|---|---|---|---|
| simple, R=2, T=1 | 4.0–5.0 ms | 2.7–2.8 ms | Jacobi, 10 iterations |
| simple, R=2, T=16 | 3.1–3.2 ms | 1.4–1.5 ms | Jacobi, 10 iterations |
| difficult, R=2, T=1 | 3.8 ms | 5.3 ms | factor built at k=6, 7 iterations |
| difficult, R=2, T=16 | 1.7 ms | 2.4 ms | factor built at k=6, 7 iterations |
| R=11 | | | not deferred |

The difficult rows pay the bounded cost of the policy (6 Jacobi iterations and a restart).
Gate rows that changed (1 ms resolution, medians of 3; full fixreg grid re-run):

| 1e5, 3 FEs | T | Before | After |
|---|---|---|---|
| `fixreg y x1`, simple | 1 | 11 | 10 (fixest 11: the former FAIL) |
| `fixreg y x1`, simple | 16 | 9 | 8 |
| `fixreg y x1`, difficult | 1 / 16 | 11 / 8 | 12 / 9 |
| `fixppml negbin_y x1`, simple | 1 / 16 | 100 / 52 | 77 / 42 |
| `fixlogit binary_y x1`, simple | 1 / 16 | 83 / 41 | 66 / 32 |

Without the up-front rule every IRLS solve deferred again: difficult `x1` logit 87 → 134 ms,
Poisson 95 → 142 ms (T=1). With it (Stata, T=1, difficult 1e5, interleaved means of 20 runs):
`fixppml x1` 82.4–83.2 → 81.7–83.0 ms; with `x1`–`x5`, where only the R=5 collinearity solve
is deferred, `fixppml` 102.2–104.0 → 104.4–106.1 ms and `fixlogit` 89.8–92.5 → 91.8–95.1 ms.

In Stata, 1e5, 3 FEs, T=1, `y x1` (mean of 200 runs, three interleaved sessions each):
10.3–10.8 ms before, 9.6–9.7 ms after. Single-run `timer` readings (100 runs): ≤ 9 ms 45%,
10 ms 45%, 11 ms 9%, 12 ms 1% (before: ≤ 9 ms 4%, 10 ms 54%, 11 ms 32%, ≥ 12 ms 10%). Checked
against `reghdfe ... tol(1e-12)` (`rf_compare_e`, b 1e-7, V 1e-6) on the simple and difficult
1e5 data with 1 and 2 regressors, with bitwise-identical b at 1 and 16 threads. Gate: 273 PASS,
0 FAIL.

## 2026-10-12: Python and R packages (`fixreg_py`, `fixreg_r`)

Gate run: `uv run python run.py --grid gate --tools fixreg_py,fixreg_r --missing` (504 jobs, all
`ok`). It ran while other agents were compiling (load average 7–12). The 41 FAIL or < 1.2× rows
were then re-run on a quiet machine with `--thin 1.2`. G5/G6 were re-run in full after the
packages were rebuilt at `98abc75` (core-glm merge; the OLS/IV/slopes paths are unchanged since
`5cf856d`).

Under load the first pass showed spurious T=16 FAILs. The quiet re-run cleared them:

| row | T | first pass | quiet re-run |
|---|---:|---:|---:|
| R `akm_sorting_1` | 16 | 0.656 | 0.134 |
| R `akm_scale_1` | 16 | 0.049 | 0.010 |
| R 1e7 3 FEs | 16 | 1.578 | 1.101 |
| R G5 1e5 k=5 | 16 | 0.101 | 0.022 |
| Python `akm_sorting_3` | 1 | 1.117 | 0.482 |

Result: `fixreg_py` 265 PASS / 8 FAIL; `fixreg_r` 268 PASS / 5 FAIL. Each remaining FAIL has one of
the two causes below. Neither is a solver problem. Coefficient gaps:
- versus the Stata `fixreg`, the largest relative gap is 9.4e-9 (Python) and 3.0e-8 (R);
- versus fixest the median gap is about 1e-13 and the largest is 5.6e-5. All 20 rows above 1e-6
  are difficult 3-FE or Poisson rows, where fixest itself sits 5.6e-5 from the Stata `fixreg`
  (fixest's looser `fixef.tol`).

Profiling scripts timed the package call end to end and the `_core.fit` / `fixreg_fit` Rust call
separately, as medians of 3–5 runs after a warm-up. Overrides of the `_core.fit` arguments
isolated each cause.

### P1. R: fixest FE normalization at every estimation (all 5 R FAILs)

The R binding always estimates with `keep_fixef = TRUE` and `FixefNorm::Fixest`. In the core,
`fit/fixef.rs::get_fe_gnl` is fully serial:
- a CSR row list per term;
- a per-row `BinaryHeap` with lazy deletion for the "most determined row" buckets, which is
  O(N log N);
- a serial per-row FE-sum pass.

fixest's `feols` computes no FE values; `fixef()` recovers them on demand. Python passes the same
core with `fixef_norm` overridden. Rust call in seconds:

| row | T | Python (minnorm) | Python, `keep_fixef=False` | Python, `fixef_norm=fixest` | R | fixest (gate) |
|---|---:|---:|---:|---:|---:|---:|
| 1e5 3 FEs `y~x1` | 1 | 0.0068 | 0.0057 | 0.0098 | 0.011 | 0.011 |
| 1e6 3 FEs `y~x1` | 1 | 0.0744 | 0.0605 | 0.1207 | 0.124 | 0.087 |
| 1e7 3 FEs `y~x1` | 16 | 0.362 | 0.230 | 1.074 | 1.105 | 1.268 |
| `akm_mobility_1` 1e6 | 1 | 0.1215 | 0.1059 | 0.1710 | 0.177 | 0.146 |
| `akm_mobility_1` 1e6 | 16 | 0.0552 | 0.0422 | 0.1070 | 0.108 | 0.106 |
| G7 1e6 `firm_id[x2]` | 1 | 0.1118 | 0.0988 | 0.1602 | 0.162 | 0.166 |

With `fixef_norm=fixest` Python reproduces R's time on every row. Without FE values, every one of
these rows passes.

Proposals (R package and core owners):
1. **Lazy FE values.** Estimate with `keep_fixef = FALSE`. Compute the values in
   `fixef()`, in `predict(newdata=)` and in `ssc(K.exact = TRUE)` (the references) from the
   retained `FitState`, as fixest does. Expected effect:
   - R time drops to the `keep_fixef=False` column: 1e7 3 FEs 1.10 → about 0.23 s, and
     1e6 3 FEs T=1 0.124 → about 0.061 s (fixest 0.087);
   - this clears all 5 R FAILs.

   pyfixest's `fixef()` is lazy too. Doing the same in Python saves its minnorm cost: 10–25%,
   e.g. 0.362 → 0.230 s at 1e7 3 FEs and 0.074 → 0.061 s at 1e6.
2. **A faster `get_fe_gnl`**, which is still needed when `fixef()` is called:
   - replace each `BinaryHeap` bucket with a two-level bitset (one u64 summary word per 64
     words), which gives O(1) insert, delete and find-min for "lowest row with r determined
     terms";
   - build the per-term CSR lists with the parallel counting sort already used by `structure.rs`;
   - compute the per-row FE sum in parallel.

### P2. R: copies of N-length outputs (about 15–20 ms at 1e7)

`output()` copies `resid` and `fitted` into new R vectors (plus `eta` and `irls_weights` for GLMs).
Each copy is serial and page-faults on first write. Python moves each `Vec` into numpy with no
copy. Evidence at 1e7 `y~x1|indiv_id+year`, T=16:
- R: 0.218 s full vs 0.199 s `lean = TRUE`;
- Python: full and lean are equal (0.230 vs 0.230 at 3 FEs).

Proposals (pick one):
- allocate the R vectors on the main thread (`Doubles::new(n)`) and fill them inside the pool
  with a parallel chunked copy (worker threads only write raw memory);
- let the core write residuals into a caller-provided buffer;
- return only `resid` and derive `fitted = y − resid` lazily in R.

### P3. Python logit (all 8 Python FAILs): pyfixest's sample, not speed

All 8 rows are G6 at T=1, where `fixreg_py` is 1.0–1.8× fixest. At T=16 every G6 row passes.
`fixreg_py` reproduces pyfixest's `fe` separation check, which drops all-zero FE groups but keeps
all-one groups. On those groups η diverges, and IRLS iterates until their deviance change falls
under `glm_tol`. fixest, `fixreg_r` and the Stata `fixreg` drop the groups.

Evidence on `fx_simple_1000000 binary_y~x1|indiv_id+year`, T=1 (Rust call):

| run | N | IRLS iterations | time (s) | per iteration (s) |
|---|---:|---:|---:|---:|
| pyfixest flavor (`fixreg_py`, matches pyfixest) | 972,820 | 14 | 0.719 | 0.051 |
| fixest flavor (`fixreg_r`, matches fixest) | 964,110 | 5 | 0.343 | 0.069 |

At 1e5 the counts are 15 vs 5 iterations, 0.078 vs 0.036 s. The two flavors' β differ by 1.4e-9
relative. Against pyfixest itself (MAP 1.5 s, LSMR 6.2 s on this row) `fixreg_py` is 2–9× faster.

Proposal (Python package and core owners): under the pyfixest flavor, exclude all-one (and
all-zero) FE groups from the IRLS iterations, as fixest does. Their linear predictor diverges, so
in the limit they contribute nothing to the score of β. pyfixest's reported N, df and statistics
stay, and β moves by about 1e-9 relative to pyfixest. Expected effect: G6 T=1 back to the fixest
flavor's time (about 0.34 s here vs fixest 0.396), which clears all 8 rows.

This changes numbers at the 1e-9 level. If parity with pyfixest must stay bitwise-close, keep the
current behaviour and record these rows as convention-bound.

### The R-vs-Python Rust call: 0.222 vs 0.161 s (1e7, `y~x1|indiv_id+year`, T=16)

Reproduced: R 0.218 s, Python 0.162 s. Breakdown:

| step | Rust call (s) |
|---|---:|
| Python default (pyfixest flavor, minnorm FE values, zero-copy outputs) | 0.162 |
| Python with `fixef_norm=fixest` (R's FE normalization, P1) | 0.2065 |
| R `lean = TRUE` (no resid/fitted copies; FE values still computed) | 0.199 |
| R full (adds the resid/fitted copies, P2) | 0.218 |

So the gap is about 45 ms of fixest FE normalization plus about 15–20 ms of output copies.

Excluded:
- **Build profile and flags.**
  - Both crates build with opt-level 3, fat LTO, 1 codegen unit, and the same dependency versions
    (faer 0.24.4, rayon 1.12.0, pulp 0.22.3, approx-chol 0.6.0).
  - The in-place `R CMD INSTALL r/fixreg` build uses the repository `.cargo/config.toml`
    (x86-64-v2): 182 SSE4.x/POPCNT instructions in `fixreg.so`, 177 in the Python `_core`.
  - A tarball install (`R CMD build` + `R CMD INSTALL`, i.e. CRAN or r-universe) builds outside the
    repository for baseline x86-64: 0 such instructions. It times the same: 0.218 vs 0.218 s
    (2 FEs, 1e7), 1.064 vs 1.079 s (3 FEs, 1e7), 0.040 vs 0.039 s (2 FEs, 1e6, T=1).
- **Factor column type.** int32, double and factor columns give 1.116 / 1.113 / 1.120 s at 1e7 with
  3 FEs.
- **Threads.** Both runners pass T explicitly.
- **Data conversion on input.** Inputs are zero-copy in both bindings: R `as_real_slice` /
  `as_integer_slice`, numpy borrowed slices.

### After stage D (`888d8ec`): lazy FE values, parallel output fill, pyfixest-flavor logit

Stage D (`c583aa9`, `c55608f`, `de7a893`, `888d8ec`) implements P1–P3:
- FE values are computed on demand from the fit state (R `fixef()`/`predict(newdata)`, Python
  `FitState.fixef`);
- reference propagation is faster (parallel CSR, bitset min-sets);
- R fills `resid`/`fitted`/`eta`/weights in parallel;
- the pyfixest-flavor logit runs IRLS without its diverging all-0/all-1 levels.

Both packages were rebuilt at `888d8ec` (0.2.1). All 546 `fixreg_py`/`fixreg_r` gate jobs were
re-run (all `ok`), then the five rows with ratio > 1/1.2 were re-run with `--thin 1.2` on a quiet
machine. No competitor or Stata row changed.

Result: `fixreg_py` 273 PASS / 0 FAIL, `fixreg_r` 273 PASS / 0 FAIL. No new FAILs.

The 13 former FAIL rows (T = threads; ratio = candidate / fastest finished competitor):

| tool | row | T | before s | before ratio | after s | after ratio |
|---|---|---:|---:|---:|---:|---:|
| py | G6 difficult 1e5 `binary_y~x1` FE2 | 1 | 0.083 | 1.72 | 0.039 | 0.81 |
| py | G6 difficult 1e5 `binary_y~x1..x5` FE2 | 1 | 0.106 | 1.04 | 0.054 | 0.53 |
| py | G6 difficult 1e6 `binary_y~x1` FE2 | 1 | 0.729 | 1.81 | 0.362 | 0.90 |
| py | G6 difficult 1e6 `binary_y~x1..x5` FE2 | 1 | 0.996 | 1.02 | 0.510 | 0.52 |
| py | G6 simple 1e5 `binary_y~x1` FE2 | 1 | 0.081 | 1.61 | 0.039 | 0.77 |
| py | G6 simple 1e5 `binary_y~x1` FE3 | 1 | 0.113 | 1.33 | 0.063 | 0.74 |
| py | G6 simple 1e6 `binary_y~x1` FE2 | 1 | 0.715 | 1.81 | 0.360 | 0.91 |
| py | G6 simple 1e6 `binary_y~x1` FE3 | 1 | 1.111 | 1.37 | 0.633 | 0.78 |
| R | G2 `akm_mobility_1` 1e6 | 1 | 0.176 | 1.21 | 0.110 | 0.75 |
| R | G2 `akm_mobility_1` 1e6 | 16 | 0.111 | 1.05 | 0.045 | 0.42 |
| R | G1 simple 1e5 `y~x1` FE3 | 1 | 0.013 | 1.18 | 0.008 | 0.73 |
| R | G1 simple 1e6 `y~x1` FE3 | 1 | 0.125 | 1.44 | 0.066 | 0.76 |
| R | G7 simple 1e6 `firm_id[x2]` | 1 | 0.170 | 1.02 | 0.105 | 0.63 |

Python logit now keeps pyfixest's sample (N = 972,820 on simple 1e6 FE2) and reaches the fixest
flavor's β (1.2158325747) in the same time as R. Its gap to pyfixest is 1.4e-9 relative.

The 1e7 rows (`y~x1`, T=16, Rust call medians) moved as follows:

| model | Python before (s) | Python after (s) | R before (s) | R after (s) |
|---|---:|---:|---:|---:|
| 3 FEs | 0.362 | 0.241 | 1.105 | 0.248 |

The R-vs-Python gap is gone.

Rows still within 1.2×, all T=1 and all PASS:
- G6 1e6 `binary_y~x1` FE2 vs fixest: Python 0.90–0.91, R 0.87–0.88. Both run 5 IRLS iterations,
  on par with the Stata `fixreg` on the same row (0.359 s).
- Python `akm_scale_1` 1e4: 0.88 (10.9 ms vs pyfixest LSMR 12.4 ms; mostly fixed per-call overhead).

Coefficient gaps are unchanged:
- versus fixest: median 5.7e-14, max 5.6e-5 (fixest's tolerance on difficult 3-FE/Poisson rows);
- versus the Stata `fixreg`: max 3.0e-8.

## 2026-10-13: GLM loop, scatter accumulators, cluster variances, elimination choice

Measured with `crates/fixreg-core/examples/bench_csv.rs` (one model on a `bench/data` CSV:
median of `--reps` fits, the first coefficient and its SE, and an FNV hash of the bits of the
coefficients and the variance matrix; `--verbose` adds one fit with phase timings). Ryzen 9
9950X, otherwise idle. Each row: minimum over 2 alternating rounds of the median.

| Row | Before (`6a51f1d`) | After | Ratio |
|---|---|---|---|
| OLS simple 1e7, 3 FEs, T=16 | 0.236 s | 0.220 s | 0.93 |
| OLS difficult 1e7, T=16 | 0.328 s | 0.311 s | 0.95 |
| OLS 5 regressors, cluster, 1e7, T=16 | 0.457 s | 0.371 s | 0.81 |
| AKM scale 1e7, T=16 | 0.838 s | 0.784 s | 0.94 |
| IV 1e7, hetero, T=16 | 0.402 s | 0.337 s | 0.84 |
| Poisson 1e7, hetero, T=16 | 2.530 s | 2.066 s | 0.82 |
| logit 1e7, T=16 | 1.980 s | 1.644 s | 0.83 |
| AKM δ = 1 / 0.1 / 0.001, 1e6, T=16 | 0.037 / 0.131 / 0.027 s | 0.034 / 0.133 / 0.027 s | 0.93 / 1.02 / 0.98 |
| OLS simple / difficult 1e6, T=1 | 0.062 / 0.106 s | 0.059 / 0.105 s | 0.95 / 0.99 |
| AKM δ = 0.1, 1e6, T=1 | 0.223 s | 0.231 s | 1.03 |
| IV / Poisson / logit 1e6, T=1 | 0.113 / 0.628 / 0.610 s | 0.109 / 0.584 / 0.588 s | 0.96 / 0.93 / 0.96 |
| Slopes 1e6, T=1 | 0.102 s | 0.102 s | 1.00 |
| Taxi OLS, route + how + day, two-way cluster, T=16 | 0.404 s | 0.343 s | 0.85 |
| Taxi OLS, 4 FEs (`m2` of the article) | 1.211 s | 0.843 s | 0.70 |
| Taxi Poisson, 4 FEs | 8.802 s | 4.185 s | 0.48 |
| Taxi logit, 4 FEs | 10.602 s | 6.259 s | 0.59 |

The AKM δ = 0.1 rows spend most of their time in the joint sparse factorization, which did not
change; the cell-code check of item 10 adds about 1 ms at T=1. Results stay bit-identical across
thread counts (checked at T = 1, 4, 7, 16 on seven of the rows); against the old version they
differ in the last bits where the scatter task count or the PCG path changed (items 8 and 9) or
the variance sums are added in another order (item 11).

### 7. IRLS loop without per-iteration copies

`Absorber::set_weights` borrows the weights and copies them into the previous buffer when the
length matches (`par::copy_into`), with a parallel positivity check (`par::all_positive`); the
solver's weight gather is parallel; cell weights are not stored when every cell holds one row.
Without the mu separation check, eta, the previous eta, mu and the deviance terms are computed
in one pass, with the per-row arithmetic and chunk sums of `update_mu_deviance`. Bit-identical:
Poisson 1e7 T=16 2.53 → 2.37 s, logit 1e7 1.97 → 1.83 s; taxi GLMs within 0.5%.

### 8. Scatter accumulators within a byte budget

`Structure::tasks` grouped the parts so that tasks × accumulator length ≤ 2^22 values: on the
taxi panel (2.6M cells, m·r = 195k) 53 tasks, 83 MB of accumulators beyond the 64 MiB of L3, 7.1 ms
per matvec. `acc_tasks` now takes 16 to 64 tasks within 8 MiB in total and 1/8 of the cell data:
13 tasks, 3.7 ms with the same iterations. The ordered combine zeroes the entries it reads
instead of a separate reset pass: 3.4 ms. Over two suites 8 MiB was 1–3% faster than 16 MiB on
six of the seven 1e7 T=16 rows (1.5% slower with 5 clustered regressors); 4 MiB was no faster.
Rejected: no accumulators (every block through the M × r buffer): 27.6 ms per matvec.

### 9. Refreshing stale block factors by cost

Between IRLS iterations the exact sparse factors of escalated large blocks were kept as
preconditioners for the new weights. They are now refactored before a solve when the modelled
rebuild cost (assembly work and nonzeros, factor flops and entries) is at most 30% of the last
solve's modelled PCG cost (`stale_refresh_pays`); approximate factors keep the iteration-count
rule. The inputs are structural, so the path does not depend on the thread count. Taxi Poisson:
654 → 361 PCG iterations, 6.15 → 4.95 s.

### 10. Unchecked gather and scatter kernels

`gather_cells`, `scatter_cell` and `scatter_cells` index the reduced vectors with
`get_unchecked`. They are `unsafe fn` with the precondition `Structure::codes_within`, asserted
once per task. It reads only private data, the cell codes (now behind `cell_codes()`) and their
level bounds, and `build` checks every cell code against its bound, so no change to the public
fields can break it. Unchecked vs checked, bit-identical: OLS difficult 1e6 T=1 0.108 → 0.105 s,
Poisson 1e6 T=1 0.611 → 0.575 s, Poisson 1e7 T=16 2.38 → 2.35 s; taxi within noise. The
asserts and the check cost 1–2%, within run-to-run noise.

### 11. Cluster variances

`group_rows` sorted rows by cluster with atomic cursors (contended at small G: 0.08–0.14 s per
dimension on the taxi panel) and then sorted each cluster. It now uses the stable counting sort
of the structure (`scatter_by_code`), which gives the same permutation. The score sums of every
subset whose sums fit (16 tasks of at most 2 MB) come from one pass over the rows in row order
(`stream_sums`: fixed row ranges, added in task order); larger subsets, such as clusters by
worker, keep the grouped path. Taxi, two-way clustering (129, 249 and 11.3k clusters): variance
phase OLS 0.204 → 0.050 s, Poisson 0.586 → 0.115 s (the GLM block is in kept order, so the
grouped pass read its rows at random). The `log_dist` SE of `m2` is 0.16102386185708500 against
0.16102386185708464 from the old code (relative 2e-15).

### 12. Elimination choice in linear time

With several candidates, E was computed from a comparison sort of the 6.7M level pairs of every
pair of terms (0.124 s on the taxi panel). Now the rows are counting-sorted by each candidate and
one pass counts the distinct levels of the other terms per level with stamp arrays; the counts
are exact, so the choice is the same, and the sort of the chosen term is reused as the FE1 sort
of the structure. Taxi `m2`: structure 0.185 → 0.137 s, fit 0.872 → 0.833 s, bit-identical.

### 13. fixest / pyfixest collinearity in the first IRLS iteration

The R and Python GLMs ran ppmlhdfe's `remove_collinears` before IRLS under the fixest
convention: one solve of X at the fixed-effects tolerance (taxi Poisson: 63 PCG iterations,
about 0.45 s), with a rule that can drop other near-collinear columns than fixest's. They now
apply fixest's `cpp_cholesky` rule where fixest does (`GlmCollinear`): to X residualized in
the first IRLS iteration, weighted by its IRLS weights (pyfixest: unweighted). The pass stays
for Stata and before pyfixest's ReLU separation check. The first FE solve keeps its loose
tolerance, which bounds the error of each residualized column by tol_in times its W-norm (the
CG stopping rule). `chol_collin_certain` accepts the outcome when 100 times that bound,
propagated through each column's coefficients on the earlier columns, plus the rounding of the
factorization, cannot move a pivot across `tol`. Otherwise the block is residualized again at
the final tolerance; the loose error lies in the FE space, so the second solve completes the
first. Solving the first iteration at the final tolerance every time was up to 9% slower
(Poisson 1e7) than the old pass.

| Row | Before | Tight first solve | Certified |
|---|---|---|---|
| Poisson 1e7, hetero, T=16 | 2.077 s | 2.270 s | 2.024 s |
| logit 1e7, T=16 | 1.647 s | 1.606 s | 1.590 s |
| Poisson / logit 1e6, T=1 | 0.584 / 0.591 s | 0.633 / 0.558 s | 0.559 / 0.554 s |
| Taxi Poisson, 4 FEs | 4.173 s | 4.164 s | 3.790 s |
| Taxi logit, 4 FEs | 6.280 s | 6.127 s | 6.065 s |

Minimum over 3 rounds. The first coefficient and its SE keep all 16 printed digits except on
taxi Poisson (relative 4e-15 and 4e-13). Against fixest 0.14.2 and pyfixest 0.60.0, 12 Poisson
and logit models with duplicated, FE-absorbed, near-collinear and combined regressors drop the
same columns (R: coefficients within 1e-14).

### Not done

- Gathering the row block (taxi: 0.09 s) makes two passes over 427 MB; its page faults already
  use 2 MB pages (THP `always`).
- The candidate passes of item 12 gather three codes per row at random (about 0.08 s on the
  taxi panel); an interleaved code matrix would cut the cache misses.

## 2026-11-19: worker placement, level lists, degrees of freedom, GLM row math

Measured as on 2026-10-13 (`bench_csv`, minimum over 2 alternating rounds of the median) on a
Ryzen 9 9950X3D (2 × 8 cores). Results of the least-squares rows are bit-identical; the GLM rows
differ in the last places (item 17).

| Row | Before (`ef32ba3`) | After | Ratio |
|---|---|---|---|
| OLS simple 1e7, 2 FEs, T=16 | 0.099 s | 0.096 s | 0.98 |
| OLS simple 1e7, 3 FEs, T=16 | 0.165 s | 0.138 s | 0.84 |
| OLS 10 regressors, 1e7, T=16 | 0.403 s | 0.363 s | 0.90 |
| OLS 5 regressors, cluster, 1e7, T=16 | 0.301 s | 0.268 s | 0.89 |
| OLS difficult 1e7, T=16 | 0.237 s | 0.226 s | 0.95 |
| AKM scale 1e7, T=16 | 0.233 s | 0.200 s | 0.86 |
| IV 1e7, hetero, T=16 | 0.266 s | 0.238 s | 0.90 |
| Poisson simple / difficult 1e7, hetero, T=16 | 1.530 / 1.695 s | 1.349 / 1.665 s | 0.88 / 0.98 |
| logit 1e7, T=16 | 1.150 s | 1.055 s | 0.92 |
| AKM δ = 1 / 0.1 / 0.001, 1e6, T=16 | 0.027 / 0.102 / 0.021 s | 0.028 / 0.100 / 0.021 s | 1.02 / 0.98 / 1.01 |
| OLS simple 1e6, T=16 | 0.0132 s | 0.0119 s | 0.90 |
| OLS simple / difficult 1e6, T=1 | 0.059 / 0.098 s | 0.056 / 0.098 s | 0.94 / 1.00 |
| AKM δ = 0.1, 1e6, T=1 | 0.188 s | 0.181 s | 0.96 |
| IV / slopes 1e6, T=1 | 0.105 / 0.095 s | 0.098 / 0.093 s | 0.93 / 0.98 |
| Poisson / logit 1e6, T=1 | 0.517 / 0.483 s | 0.464 / 0.367 s | 0.90 / 0.76 |

Stata, `fixreg y x1, absorb(indiv_id year firm_id) threads(16)` at 1e7 (the phase table of the
article), median of 5 calls: 0.221 → 0.175 s (structure 0.021 → 0.010 s, weights and degrees of
freedom 0.035 → 0.007 s, PCG 0.040 → 0.034 s).

### 14. One worker per physical core (Linux)

With 16 workers on 16 cores the scheduler wakes a worker on an idle hardware thread of a busy
core of the waker's CCD before an idle core of the other CCD, and every kernel with one fixed
task per worker waits for the slowest one: a matvec task took 2.2–2.4 ms alone on its core and
3.5–3.7 ms next to another worker. A pool with as many workers as the calling thread may use
physical cores now binds worker i to the hardware threads of core i (`cores.rs`; other pool
sizes, the calling thread and other platforms are untouched; `FIXREG_PIN=0` turns it off).

| Row | T=32 | T=16 | T=16 bound | T=32 bound (rejected) |
|---|---|---|---|---|
| OLS simple 1e7 | 0.172 s | 0.168 s | 0.150 s | 0.183 s |
| OLS difficult 1e7 | 0.254 s | 0.245 s | 0.233 s | 0.256 s |
| AKM scale 1e7 | 0.253 s | 0.242 s | 0.225 s | 0.255 s |
| Poisson 1e7 | 1.653 s | 1.613 s | 1.410 s | 1.714 s |
| OLS simple 1e6 | 0.0152 s | 0.0147 s | 0.0129 s | 0.0149 s |
| AKM δ = 0.1, 1e6 | 0.056 s | 0.043 s | 0.040 s | 0.051 s |

### 15. Level-sorted cell lists at first use

`Structure::build` sorted the cells of every large block by level (0.011 of the 0.021 s of the
structure phase at 1e7), for the level pulls of reduced spaces beyond the accumulator budget and
for the block and joint assemblies. The usual solve reads none of them: each block now builds
its lists at the first call of `Structure::level_cells` (`OnceLock`).

### 16. Degrees of freedom in parallel

`estimate_dof` ran serial passes over the rows: nesting of each term in each cluster variable and
the union-find of the first two terms (0.033 s at 1e7, as much as the PCG). The nesting check
now runs over fixed chunks with the first cluster seen per level in an atomic, and the mobility
groups use the lock-free union-find of the fixed-effect references (larger root under the
smaller, so the groups and their numbering do not depend on the threads): 0.007 s.

### 17. GLM row math without library calls

The mu and deviance pass called the C library's `exp` (Poisson) or `exp` twice and `log1p`
(logit) per row. `glm::family` now has `exp` and ln(1 + x) on [0, 1] in plain arithmetic without
branches or tables (fdlibm's algorithms, errors below 1 ulp; within 1 ulp of glibc on 4e7
arguments each), the logit shares one exponential between mu and the deviance, and the pass
runs over blocks of 256 rows in a loop that vectorizes (AVX2 when the CPU has it; a row gets
the same bits either way). Per row: logit 14.1 → 7.0 ns with 128-bit vectors and 3.7 ns with
AVX2, Poisson 5.0 → 2.3 → 1.3 ns. The logit working response takes one division and no branch
on y (same bits). At T=16 and 1e7 the IRLS row passes move about 100 bytes per row at the
memory bandwidth, so only the rows that are bound by computation gain (T=1 above).

### Fixes

- The IRLS iteration log read the separation flags of every row, which do not exist without the
  mu separation check (panic since `ef32ba3`; `test_ppml.do`). Its minimum of eta is now a
  parallel pass instead of a serial scan per iteration.
- `SparseChol::analyze_last` with every coordinate kept in place (natural order) panicked in
  faer, whose identity ordering reads the upper triangle; the order is passed as a permutation.
- R on Windows: Rust 1.100's std needs `-lsynchronization` (`Makevars.win.in`).

### Not done

- The large buffers of a fit are mapped and unmapped at every call. glibc with
  `MALLOC_MMAP_THRESHOLD_` / `MALLOC_TRIM_THRESHOLD_` raised, or jemalloc, saves 4–6% (OLS 1e7
  0.178 → 0.166 s, Poisson 1.68 → 1.61 s); both change the allocator of the host process.
- Thin LTO with 16 codegen units builds 5× faster and is within 2% either way; the release
  profile is unchanged.

## 2026-11-29: bootstrap, wild bootstrap and CRV3

Measured with `bench_csv` (new modes: `--vcov boot:B[:cluster:a]`, `--vcov crv3:a`,
`--wildboot B` for H0: first coefficient = 0 with Rademacher weights), T=16, fixest "simple"
panels, `y x1 | indiv_id + year` unless noted. The machine was shared (other jobs, load 3–12):
the ratios below are far beyond that noise, and the small effects (items 24–25) were measured as
interleaved A/B runs. Every row keeps its bits except the closed forms of item 22 (relative
differences ≤ 1e-13 against the refits).

| Row | Before | After | Ratio |
|---|---|---|---|
| Wild cluster bootstrap OLS 1e6, cluster `indiv_id` (G = 100k), B = 9999 | 26.60 s | 1.95 s | 13.7× |
| Wild cluster bootstrap OLS 1e6, cluster `firm_id` (G = 4348), B = 9999 | 0.785 s | 0.067 s | 11.7× |
| same, `x1`–`x5`, 3 FEs | 1.034 s | 0.110 s | 9.4× |
| WRE (IV) 1e6, cluster `firm_id`, B = 999 | 1.491 s | 0.146 s | 10.2× |
| Wild score bootstrap Poisson 1e6, cluster `firm_id`, B = 999 | 1.226 s | 0.551 s | 2.2× |
| Heteroskedastic wild bootstrap 1e5, B = 999 | 0.303 s | 0.191 s | 1.6× |
| Heteroskedastic wild bootstrap 1e4, `x1 x2`, B = 9999 | 1.454 s | 0.112 s | 13× |
| Cluster bootstrap OLS 1e6, cluster `indiv_id`, B = 999 | 8.03 s | 0.169 s | 47× |
| Cluster bootstrap OLS 1e5, cluster `firm_id` (refits), B = 199 | 0.123 s | 0.058 s | 2.1× |
| Pairs bootstrap OLS 1e5, 3 FEs (refits), B = 199 | 0.206 s | 0.102 s | 2.0× |
| Cluster bootstrap Poisson 1e5, cluster `indiv_id` (refits), B = 199 | 0.523 s | 0.286 s | 1.8× |
| Pairs bootstrap OLS 1e6, no FE, `x1`–`x3`, B = 999 | 0.572 s | 0.579 s | 1.0 |
| CRV3 OLS 1e5, cluster `indiv_id` (10k clusters) | 2.60 s | 0.0093 s | 280× |
| CRV3 OLS 1e6, cluster `indiv_id` (100k clusters) | (100k refits) | 0.047 s | |
| CRV3 OLS 1e5, cluster `firm_id` (refits) | 0.118 s | 0.089 s | 1.3× |

The estimation rows of the 2026-11-19 table give identical bits and times within noise
(item 25: OLS 1e7 3 FEs 0.174 → 0.170 s interleaved).

### 18. Wild bootstrap draws in parallel

The draw loops of the wild cluster (WCR/WCU, MNW 13/31/33), score and WRE bootstraps split the
draws into tasks of `par::CHUNK` = 16384 draws, a row chunk size: with B ≤ 16384 the whole loop
was one task on one thread (78% of the 26.6 s above). They now take about four tasks per worker
(`weights::draw_chunk`). Each draw is computed on its own, so the results do not depend on the
split.

### 19. Clustered weights generated per draw

`cluster_matrix` stored the B × G weight matrix (8 GB at G = 100k, B = 9999). The weights of
draw b come from `SplitMix64::stream(seed, b)` alone, so `ClusterDraws` keeps the matrix only up
to 64 MiB (it is read again by every CI evaluation of the score and WRE bootstraps) and otherwise
regenerates each draw's row in the task that uses it. Rademacher signs take one branch-free
expression per weight (same values).

### 20. Heteroskedastic wild bootstrap: concurrent batches

The batches of draws ran one after another, each parallel over its 16384-row chunks only: 7 tasks
at 1e5 rows, one at 1e4. Batches are independent (streams per draw and row chunk), so as many run
at once as the row chunks leave workers idle, within the accumulator budget of one accumulator
per worker.

### 21. Pools sized for replications

`fit::fit`, `fit::wildboot` and the Stata OLS/IV/GLM estimators sized their pool with
`threads_for(threads, n)`, one worker per 16384 rows: a bootstrap, wild bootstrap or CRV3 at
1e5 rows had 7 workers, at ≤ 16384 rows one. `threads_for_reps` also counts the replications
(bootstrap draws, wild bootstrap draws, one jackknife refit per cluster).

### 22. Closed forms with FE terms not nested in the cluster

The CRV3 and cluster-bootstrap closed forms (per-cluster Grams of the block residualized once)
required every FE term to be nested in the cluster; `absorb(id year)` with `cluster(id)` fell
back to one full refit per cluster or draw. `crv3::partial_nest` absorbs the nested terms and
turns the others, when they are plain intercept terms with at most 64 levels in all, into dummy
columns (one per level present, the first dropped once the constant is spanned) placed before the
regressors; by Frisch–Waugh–Lovell the coefficients equal those with every term absorbed.
`Lay::solve` drops collinear dummies silently (a level absent from a draw or left-out cluster)
and reports only the other columns; `gather::Col::Indicator` builds the dummies without
materializing them. The bootstrap uses the dummies only when the unit Grams fit their memory
budget (item 23); otherwise it refits. Tests: crossed terms alone and with a nested term, OLS and
IV, weighted, against the refits (CRV3 within 1e-14, bootstrap draws within 1e-9).

### 23. Cluster bootstrap: precomputed unit Grams

The clustered closed form streamed the rows in every draw when units averaged fewer rows than
columns (`mean_unit_rows < r`). A draw reads each unit's packed Gram once, never more work than
its rows, so the rows are streamed only when the unit Grams exceed 256 MB (draws differ from the
streamed ones in the last bits).

### 24. Refits: coefficients only, one pool per worker

Bootstrap and CRV3 refits ran `fit::fit` in full. `fit::fit_coefs_in` returns a linear model
without instruments once its coefficients are known (no y statistics, residual pass, R² or
variance matrix) and runs in the caller's pool: each refit worker starts one pool for its loop
instead of one per refit, and a single worker uses the outer pool. Pairs bootstrap 1e6 3 FEs
B = 199: 2.03 → 1.80 s; 1e4, B = 999: 0.059 → 0.052 s; CRV3 by `firm_id`: 0.118 → 0.089 s.

### 25. OLS outputs

The OLS output phase wrote the fitted values (80 MB at 1e7) to compute sq.cor even when they are
not returned, and copied the kept-row index. The fitted values are now written only when kept
(sq.cor from the same chunk sums) and the index is moved.

### Not done

- Wild cluster bootstrap with large G: each draw streams the per-cluster data (6 MB at
  G = 100k); blocking several draws per cluster pass (as matrix products) would reuse it from
  cache.
- Bootstrap refits of GLMs start IRLS from scratch; a warm start from the full-sample fit would
  save iterations but moves the draws at the tolerance level.
- Pairs bootstrap without FEs draws n bounded integers and increments a count per draw at random
  (4 MB per task); bucketing the draws would make the counts cache-friendly with the same values.

## 2026-11-30: blocked wild bootstrap draws

Measured as on 2026-11-29 (`bench_csv`, T=16). "Before" is the end of that round re-run on an
idle machine; every row keeps its bits.

| Row | Before | After | Ratio |
|---|---|---|---|
| Wild cluster bootstrap OLS 1e6, cluster `indiv_id` (G = 100k), B = 9999 | 1.907 s | 0.315 s | 6.1× |
| Wild cluster bootstrap OLS 1e6, cluster `firm_id` (G = 4348), B = 9999 | 0.071 s | 0.024 s | 2.9× |
| same, `x1`–`x5`, 3 FEs | 0.094 s | 0.050 s | 1.9× |
| WRE (IV) 1e6, cluster `firm_id`, B = 999 | 0.138 s | 0.057 s | 2.4× |
| Wild score bootstrap Poisson 1e6, cluster `firm_id`, B = 999 | 0.546 s | 0.519 s | 1.05× |
| Heteroskedastic wild bootstrap 1e5, B = 999 | 0.201 s | 0.037 s | 5.4× |
| Heteroskedastic wild bootstrap 1e4, `x1 x2`, B = 9999 | 0.112 s | 0.025 s | 4.5× |
| Cluster bootstrap OLS 1e6, cluster `indiv_id`, B = 999 | 0.171 s | 0.105 s | 1.6× |
| Pairs bootstrap OLS 1e6, no FE, `x1`–`x3`, B = 999 | 0.582 s | 0.360 s | 1.6× |

### 26. Clustered wild bootstrap draws in blocks

The draw loops of the WCR/WCU `11` OLS and score bootstraps (one-way, error clusters = bootstrap
clusters) read every cluster's numerator, coefficient-shift and FE-shift rows once per draw, in
generic loops over the dimensions: about 25 ns per cluster and draw. `wildboot::blocked::Draws11`
evaluates eight draws at a time, the draw index innermost. Pass 1 (sums over the clusters) keeps
four accumulators of eight lanes in registers across a tile of 256 clusters; pass 2 builds the
scores of several clusters at once (their dot products are independent) and adds their outer
products to the variance cluster by cluster. Each tile's weights come from the draws' streams
(Rademacher signs straight from the stream words into the lanes). Every draw adds its terms in
cluster order with the same expressions, so the draws are bit-identical; a test compares 67
configurations (4 weight types, FE none/nested/crossed, weights, q = 1 and 2, enumeration,
Poisson score) bit for bit with the per-draw loop.

The lanes are 64-byte aligned and copied as whole values: `target-cpu=x86-64-v2` tunes for Sandy
Bridge, which splits unaligned 32-byte loads and stores in two even inside `avx2` functions.

### 27. WRE draws in blocks

The same blocking for the clustered WRE (IV) bootstrap: pass 1 sums the instrument-space rows,
each lane's 2SLS solve runs on its own, pass 2 builds the cell scores. The WRE confidence interval
re-runs the bootstrap at every trial value (about 15 times here).

### 28. Heteroskedastic wild bootstrap in lanes

One weight per row and draw: the loops called `fill_from_rng` with a one-element slice for each
(25% of the time) and kept each draw's sums in memory. `weights::draw_one` gives the same value
inline, and `blocked::HeteroLanes` runs eight draws per row in lanes (each with its own stream per
row chunk) when there are no frequency weights and no dense FE projection.

### 29. Variance of the cell scores at q = 1 and 2

`Cells::variance_from_cell_q` with one subset (one-way clustering) runs fixed-width loops for q = 1
and 2 (same operations in the same order). The per-draw loops of WRE outside the blocked case, MNW
and multiway clustering call it once per draw.

### 30. GLM score bootstrap: parallel elementwise setup

Each restricted GLM refit (15 for the confidence interval here) built its offset,
eta = link(mu), copies and working residuals serially: 7 ms of a 30 ms refit at 1e6 rows. They
now run in parallel row chunks.

### 31. Bootstrap Gram sums

Pairs bootstrap without FEs: each draw's count-weighted Gram was accumulated into a runtime-width
matrix in memory; it is now specialized by width (`dispatch_width!`, sums in registers).
Clustered closed form: the unit Grams are added packed (one contiguous multiply-add per unit) and
unpacked once.

### Not done

- AVX-512: Zen 5 runs 512-bit vectors at full rate, which would double the arithmetic rate of the
  blocked loops, but the target feature needs Rust 1.89 (MSRV 1.85).
- `-C target-feature=-slow-unaligned-mem-32` keeps whole the unaligned 32-byte accesses of all
  AVX2 kernels (about 10,000 split accesses across 369 functions): 1–2.5% on the 1e7 rows at
  T=16, nothing at T=1, and rustc warns that the flag will become an error.
- The GLM score bootstrap's confidence interval refits the restricted GLM 14 times (0.30 s of
  0.52 s). The point estimate is evaluated once per side; extrapolated warm starts would move the
  results at the tolerance level.
- MNW 13/31/33 and multiway clustering keep the per-draw loops.
- Pairs bootstrap counts: random increments into a 4 MB array (17% of the time); `u8` counts with
  an overflow fallback would fit in L2.

## Earlier tuning (commit log)

- `0a25c0f`, `738d70f`: one-pass (parallel) sample scan, uninitialized read buffers.
- `31045b3`: prepare phases at T=1 (factorize, singletons, compact, structure) 2.5–3× faster.
- `ab52a25`, `469e6d0`: const-width register-resident kernels; small dense block fused into the
  weight pass; sparse small assembly through a stamped scratch and packed lower triangle.
- `12609d4`: sparse triangular solves run concurrently per (block, column group).
- `fc249b1`: IV per-row combinations as register dot products (passes 4–10× faster).
- `6e76ba5`: GLM IRLS fused mu/deviance pass, buffers reused across iterations.
- `2ff3823`, `d8e55c1`: SlopeSolver row kernels, slot tables, sort-free small-segment grouping.
- `8ca0e4d`, `1116a51`: small-n task and pool sizing; no display work under `quietly`.
