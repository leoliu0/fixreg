# fixreg

Fast regressions with many fixed effects for Stata, Python and R. All three use the same Rust core.

| | Commands | Syntax and results follow |
|---|---|---|
| Stata 16+ | `fixreg`, `fixppml`, `fixlogit` | `reghdfe`, `ivreghdfe`, `ppmlhdfe`, `logit` with dummies |
| Python 3.10+ | `feols`, `fepois`, `feglm` | `pyfixest` |
| R 4.2+ | `feols`, `fepois`, `feglm` | `fixest` |

- **Models:** OLS, IV, Poisson and logit, with any number of fixed effects, interacted fixed effects,
  varying slopes and weights
- **Standard errors:** robust (HC1; HC2 and HC3 except for IV), clustered (CRV1, CRV3), Newey–West,
  Driscoll–Kraay, Conley, bootstrap and wild bootstrap
- **Logit:** bias corrections and average partial effects, as in `alpaca` and `logitfe`

Estimates match those of the packages above to numerical precision. The few deliberate differences
are listed in the help files and the package READMEs.

## Speed

Seconds per estimation with 1 million observations on four processor cores. In brackets: how many times as
fast fixreg is.

| | fixreg | fereg | xhdfe | reghdfe | fixest | pyfixest |
|---|---:|---:|---:|---:|---:|---:|
| OLS, 2 FEs | **0.005** | 0.052 (10×) | 0.162 (32×) | 1.16 (230×) | 0.045 (9.0×) | 0.153 (31×) |
| OLS, 3 FEs | **0.012** | 0.070 (5.8×) | 0.142 (12×) | 2.70 (230×) | 0.063 (5.2×) | 0.181 (15×) |
| OLS, 3 FEs, 10 regressors | **0.026** | 0.164 (6.3×) | 0.591 (23×) | 4.38 (170×) | 0.197 (7.6×) | 0.337 (13×) |
| OLS, 3 FEs, difficult | **0.040** | 0.273 (6.8×) | 1.57 (39×) | 19 (470×) | 1.33 (33×) | 0.356 (8.9×) |
| OLS, 2 FEs, slopes by firm | **0.043** | 0.258 (6.0×) | 0.241 (5.6×) | 3.15 (73×) | 0.097 (2.3×) | — |
| IV, 3 FEs | **0.030** | — | 0.284 (9.5×) | 3.62 (120×) | 0.204 (6.8×) | 0.458 (15×) |
| Poisson, 3 FEs | **0.032** | 3.03 (95×) | — | 10 (330×) | 0.952 (30×) | 2.71 (85×) |
| Poisson, 3 FEs, difficult | **0.033** | 7.01 (210×) | — | 151 (4,600×) | 38 (1,100×) | 6.02 (180×) |
| Logit, 3 FEs | **0.086** | — | — | — | 0.479 (5.6×) | 1.81 (21×) |

fixreg is more than twice as fast as the next package in all twelve models timed (nine are shown). The
coefficients agree across packages, and the standard errors across the Stata packages.

- **fixreg** is the Stata command here. The Python package takes 0.01 to 0.2 seconds on these
  models. The R package was not timed here.
- **reghdfe** includes `ivreghdfe` (IV) and `ppmlhdfe` (Poisson). For pyfixest, the faster of its two
  solvers counts. — means that the package has no such model.
- **Difficult** data have fixed effects that iterative solvers need many steps for.

[All timings](bench/results/compare.csv), [versions and method](bench/ENVIRONMENT.md), and a
[larger grid](bench/RESULTS.md) with up to 10 million observations on 16 threads (October 2026).

## Stata

```stata
net install fixreg, from("https://leoliu0.github.io/fixreg/stata") replace

fixreg y x1 x2, absorb(firm year) cluster(firm)
fixreg y x1 (x2 = z), absorb(firm year) vce(robust)
fixppml trade dist, absorb(exporter#year importer#year) cluster(pair)
fixlogit default x1, absorb(firm year)
```

Works on Linux (x86-64), macOS (Apple Silicon and Intel) and Windows (x86-64). All options:
`help fixreg`, `help fixppml` and `help fixlogit`.

## Python

```sh
pip install fixreg
```

```python
import fixreg

m = fixreg.feols("y ~ x1 + x2 | firm + year", data=df, vcov={"CRV1": "firm"})
iv = fixreg.feols("y ~ x1 | firm + year | x2 ~ z", data=df)
p = fixreg.fepois("count ~ x1 | firm + year", data=df, vcov="hetero")
fixreg.etable([m, iv, p], type="md")
```

Data can be pandas or polars. There are wheels for the same systems and for Linux on ARM; others need Rust.
More: [Python README](python/README.md).

## R

```r
# needs Rust (cargo and rustc 1.89 or newer)
install.packages("https://github.com/leoliu0/fixreg/releases/download/v0.6.4/fixreg_0.6.4.tar.gz",
                 repos = NULL, type = "source")
```

Without Rust, on macOS or Windows with R 4.6: download the binary from the
[release page](https://github.com/leoliu0/fixreg/releases/tag/v0.6.4) and run
`install.packages("<path to file>", repos = NULL, type = "binary")`.

```r
library(fixreg)

m  <- feols(y ~ x1 + x2 | firm + year, df, cluster = ~firm)
iv <- feols(y ~ x1 | firm + year | x2 ~ z, df)
p  <- fepois(count ~ x1 | firm + year, df, vcov = "hetero")
etable(m, iv, p)
```

More: [R README](r/fixreg/README.md).

## The old name

Up to version 0.5.1 this project was called `fereg`. In older Python and R scripts it is enough to
replace `fereg` with `fixreg`. The Stata package
[`fereg`](https://github.com/johannes-schmieder/fereg) by Johannes Schmieder is a different project.

## Build from source

Needs Rust (stable) and a C compiler.

```sh
cargo test --workspace --exclude fixreg-py --release   # test the Rust core and the Stata plugin
scripts/test-paths.sh                                  # the same on each processor path (Linux)
scripts/build_plugin.sh                                # build the Stata plugin
scripts/install_local.sh                               # install it in your PERSONAL ado folder
cd python && maturin develop --release                 # the Python package
sh scripts/sync-core.sh && R CMD INSTALL r/fixreg      # the R package
```

Release steps: [`PUBLISHING.md`](PUBLISHING.md).

## License

MIT
