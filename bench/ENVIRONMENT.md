# Benchmark environment

Recorded 2026-10-11 (plan Phase 0.3). Every version below was read from the installed software.

## Machine

- AMD Ryzen 9 9950X: 16 cores / 32 threads, AVX-512.
- 186 GB RAM.
- Arch Linux, kernel 7.2.9-arch1-1.
- The machine is shared with compile jobs. Timings made while other agents were compiling are marked as such in `BASELINE.md`.

## Incumbents

| Tool | Version | Where / how installed |
|---|---|---|
| Stata | 19.5 MP (`c(processors_max)` = 32) | `~/.local/bin/stata-mp` |
| reghdfe | 6.13.1 (10Jan2026) | `~/ado/plus/r` |
| ftools | 2.50.0 (09jan2026) | `~/ado/plus/f` |
| ivreghdfe | 1.1.4 (29nov2025) | `~/ado/plus/i`; uses ivreg2 4.1.12 and ranktest 2.0.04 |
| ppmlhdfe | 2.3.3 (02nov2025) | `~/ado/plus/p` |
| xhdfe | 2.28.1 (29sep2026), CPU-only net-install plugin | `net install xhdfe, from("https://raw.githubusercontent.com/reisportela/xhdfe-xfe/gh-pages/stata") replace` |
| fereg, feppml (Johannes Schmieder) | 0.6.8 (22nov2026), only in `run_compare.py` | `net install fereg, from("https://raw.githubusercontent.com/johannes-schmieder/fereg/v0.6.8/")` into a folder of its own |
| R | 4.6.1 | system |
| fixest | 0.14.2 | CRAN, installed to user library `~/R/library` (`R_LIBS_USER` set in `~/.Renviron`) |
| data.table | 1.18.6.1 | CRAN, same library |
| Python | 3.14.3 (uv-managed) | `bench/.venv` via `uv sync` |
| pyfixest | 0.60.0 | `bench/pyproject.toml` / `uv.lock` |
| numpy / pandas / pyarrow | 2.5.4 / 3.0.6 / 26.0.0 | same |

## fixreg packages (candidates of the Python and R gates)

Recorded 2026-10-12, both built from repository commit `888d8ec` (version 0.2.1; it ships as 0.3.0).

| Tool | Version | Where / how installed |
|---|---|---|
| `fixreg_py`: Python package `fixreg` | 0.2.1 | `bench/pyproject.toml` path dependency on `../python` (`[tool.uv.sources]`), built by maturin with the workspace `release` profile (fat LTO, 1 codegen unit) and the repository `.cargo/config.toml` (`target-cpu=x86-64-v2`). Rebuild after source changes: `uv sync --reinstall-package fixreg`. |
| `fixreg_r`: R package `fixreg` | 0.2.1 | `sh scripts/sync-core.sh && R CMD INSTALL r/fixreg` into `~/R/library`. The in-place build also picks up the repository `.cargo/config.toml` (x86-64-v2); a tarball install does not (see `TUNING.md`, 2026-10-12 packages). |

## How each tool is run

| Tool | Thread control | Notes |
|---|---|---|
| Stata (all commands) | `set processors T` | `stata-mp -b do job.do`. `timer` wraps `quietly <cmd>`, so display time is included. Data come from `use <vars> using <name>.dta`. |
| reghdfe, ppmlhdfe, ivreghdfe | Stata MP only | Defaults: tol 1e-8; reghdfe `iterate()` default; ppmlhdfe `vce(robust)`; ivreghdfe `robust`. |
| xhdfe | `numthreads(T)` plus `OMP_NUM_THREADS=T` | Checked: `e(threads_used)` = 16 for `numthreads(16)`. |
| fixreg / fixppml / fixlogit | `threads(T)` | Commands are built by `run.py`. They are installed later by `scripts/install_local.sh`; until then they fail with r(199). |
| fereg / feppml | `threads(T)`, `set processors T` | Only in `run_compare.py`. |
| fixest | `setFixest_nthreads(T)`, `nthreads = T`, `setDTthreads(T)` | Data loaded with `data.table::fread`. Timed with `system.time()[["elapsed"]]`, which has 1 ms resolution. |
| pyfixest MAP | `RAYON_NUM_THREADS=T`, set before import | `demeaner=pf.MapDemeaner()`: fixef_tol 1e-6, fixef_maxiter 10000, Rust backend. |
| pyfixest LSMR | same | `demeaner=pf.LsmrDemeaner()`: `within` backend (CPU, float64), additive-Schwarz preconditioner, atol = btol = 1e-8, fixef_maxiter 1000. |
| fixreg_py | `RAYON_NUM_THREADS=T` before import, `nthreads=T` | `run_fixreg_py.py`: `fixreg.feols/fepois/feglm(family="logit")` on the parquet data with pyfixest's arguments; package defaults (fixef_tol 1e-8, fixef_maxiter 16000; 10000 in G2/G3 as for pyfixest). |
| fixreg_r | `nthreads = T`, `options(fixreg.nthreads = T)`, `setDTthreads(T)` | `run_fixreg.R`: `fixreg::feols/fepois/feglm(family = "logit")` on `fread` data with fixest's arguments; package defaults (fixef.tol 1e-8, fixef.iter 16000; 10000 in G2/G3 as for fixest). Timed with `system.time()`, 1 ms resolution. |

- `run.py` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `RAYON_NUM_THREADS` and `NUMBA_NUM_THREADS` to T for every subprocess.
- In the AKM groups G2/G3, fixest (`fixef.iter`) and pyfixest (`fixef_maxiter`) get 10000. This matches upstream `benchmark_akm_sweep.py`, which uses `build_standard_feols_benchmarkers(fixef_maxiter=10000)`.
- Every other solver setting is the tool's default.

## The comparison in the README (`run_compare.py`)

`run.py` made the large grid in `RESULTS.md` in October 2026, on 16 threads and on 1. `run_compare.py` makes the
table in the README: all packages on the same data, processors and number of threads, fixreg 0.6.4 as released.

- Recorded 2027-01-01 with the versions listed above, on an AMD Ryzen 9 9950X3D2 (16 cores).
- Four threads, every program kept on the same four cores (`--cpus 8-11`), because the computer was in use.
- One untimed fit, then 5 timed ones (1 if the untimed fit took more than 10 s). The best time counts.
- The Stata packages come from separate copies (`--fixreg`, `--fereg`, `--plus`), so no other version is on the ado path.
- All packages agree on the coefficients to 1e-8 or better, except in the two models with difficult data: there fixest
  and pyfixest MAP, which stop earlier by default (tolerance 1e-6), differ by up to 4e-6. pyfixest MAP does not converge in
  the difficult Poisson model. Standard errors were recorded for the Stata packages only: they agree to 1e-7, and those of
  ppmlhdfe in the difficult Poisson model to 1e-5. In logit, pyfixest and the Python package also
  count the 8,710 observations of individuals whose outcome is always 1; they do not affect the coefficients.
- Results: `results/compare.csv`. Its rows with 1 thread and with 10 million observations are fixreg against fereg
  only, from 2026-12-30.

## xhdfe options (from `help xhdfe`, 2.28.1)

**Threads**
- `numthreads(#)` sets the OpenMP threads used by the absorber. 0 = auto.
- A positive request is authoritative. It bypasses the auto heuristics and is clamped only to the logical CPUs and the OpenMP limit.
- Related options: `defaultthreads()`, `maxthreads()`, `minparallelrows()`, `targetrowsperthread()`.
- Diagnostics are stored in `e(threads_used)`, `e(threads_requested)` and `e(thread_capacity)`.

**IV/2SLS**
- Syntax: `xhdfe depvar [exogvars] endogvars, absorb() endogenous(endogvars) instruments(instvars)`.
- The endogenous variables must also appear in the varlist.
- Used in G4 with `vce(robust)`.

**Slopes**
- `absorb(fe#c.x)` and `absorb(fe##c.x)` are supported, so xhdfe is used in G7.

**Not available**
- No Poisson or logit, so xhdfe is not in G5/G6.

**Other**
- Defaults: `tolerance(1e-8)`, `tolerancemode(reghdfe-comparable)`.
- The GPU backends are not part of the net-install, so every run is CPU.

## Capability gaps (shown as `unsupported` in RESULTS.md)

- pyfixest 0.60.0 has no varying slopes. `y ~ x1 | indiv_id + year + firm_id[x2]` raises `FactorEvaluationError`, so pyfixest is not run in G7. Both fixreg packages accept the fixest syntax `firm_id[x2]` and run in every group.
- Logit (G6) has no Stata competitor. The competitors are fixest `feglm(family = "logit")` and pyfixest `feglm(family="logit")`.

## Data

**Generators**
- `dgp.py` and the vendored pyfixest v0.60.0 generators under `vendor/pyfixest_bench/` (MIT).
- `uv run python verify_dgp.py` checks the following and printed `VERIFY OK` on 2026-10-11:
  - the vendored files are SHA-256-identical to upstream;
  - `fixest_dgp` reproduces upstream `base_dgp(k=10)` bit-for-bit at n = 1e3, 1e4 and 1e5 for both types;
  - all 35 AKM configs equal upstream `dgps.py`;
  - AKM panels are bit-identical to upstream `simulate_akm_panel`.

**Formats**
- `gen_data.py` writes parquet (read by pyfixest), CSV (pyarrow writer, round-trip exact doubles, read by fixest) and Stata `.dta` version 118.
- In the `.dta`, ids are `long` or `byte` and values are `double`.
- Datasets are cached in `bench/data/` (gitignored) and generated lazily per grid row.
