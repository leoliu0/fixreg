# fixreg

Fast high-dimensional fixed-effects regressions for Stata, Python and R, on one Rust core.

| Front end | Commands | Reproduces |
|---|---|---|
| Stata 16+ | `fixreg`, `fixppml`, `fixlogit` | `reghdfe` 6.13.1 / `ivreghdfe` 1.1.4, `ppmlhdfe` 2.3.3, `logit` with FE dummies |
| Python 3.10+ | `fixreg.feols`, `fepois`, `feglm` | `pyfixest` 0.60.0 |
| R 4.2+ | `fixreg::feols`, `fepois`, `feglm` | `fixest` 0.14.2 |

Each front end follows the syntax, defaults, small-sample corrections and output of the package
it mirrors, so results match that package's to numerical precision. All three cover OLS, IV/2SLS,
Poisson and logit with any number of fixed effects, interactions of fixed effects, varying slopes,
weights, and iid, heteroskedasticity-robust (HC1; HC2/HC3 except for IV), multiway clustered
(CRV1, CRV3), Newey–West, Driscoll–Kraay and Conley standard errors, wild bootstrap inference,
plus residuals, `predict` and fixed-effect values.

For fixed-effects logit, all three also correct the incidental-parameter bias (Fernández-Val and
Weidner 2016; for trade networks, Hinz, Stammann and Wanner 2020), analytically or with
split-panel and delete-one jackknives, and estimate average partial effects (APEs) with their
standard errors. R and Python follow `alpaca` 0.3.5 (`biasCorr()`, `getAPEs()`), Stata follows
`logitfe` 3.0.3 (`fixlogit, analytical`, `jackknife`, `ape`). Where these packages depart from the
published formulas (for example `logitfe` with `lags()` above 1 or its single-bias jackknives), fixreg
uses the formulas, and the help lists every difference.

The solver eliminates the largest fixed effect exactly and solves the remaining system with a
preconditioned conjugate-gradient method on cell-compressed sufficient statistics.

## Performance

Seconds per estimation call at 10 million observations and 16 threads, data in memory: the
median of 3 timed runs after a warm-up (1 run when the warm-up takes over 60 s); `>900` = the
job did not finish within its 900 s limit; `—` = the tool has no such estimator.
The data are the fixest/pyfixest benchmark DGPs: panels of individuals × 10 years with firms
assigned at random ("simple") or cyclically by row ("difficult", a fixed-effect graph that is
hard for iterative solvers).

| Model | fixreg Stata | fixreg Python | fixreg R | Stata incumbent | xhdfe | pyfixest | fixest |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLS `y ~ x1`, 2 FEs | 0.15 | 0.14 | 0.15 | 11.7 | 0.87 | 1.82 | 0.51 |
| OLS `y ~ x1`, 3 FEs | 0.29 | 0.24 | 0.25 | 31.4 | 1.93 | 2.61 | 1.27 |
| OLS 10 regressors, 3 FEs | 0.90 | 0.85 | 0.86 | 60.5 | 6.68 | 6.52 | 5.45 |
| OLS `y ~ x1`, 3 FEs, difficult | 0.38 | 0.32 | 0.34 | >900 | 73.5 | 5.93 | 35.8 |
| IV/2SLS, 3 FEs, robust | 0.48 | 0.42 | 0.42 | 41.5 | 4.10 | 7.00 | 2.67 |
| Poisson PML, 3 FEs, robust | 3.15 | 2.68 | 2.60 | 235.6 | — | 202.8 | 43.1 |
| Logit, 3 FEs | 2.27 | 2.25 | 2.04 | — | — | 26.7 | 8.84 |

Stata incumbents: `reghdfe` (OLS), `ivreghdfe` (IV), `ppmlhdfe` (Poisson). pyfixest is the
faster of its MAP and LSMR solvers. The Stata times include Stata's value-by-value transfer of
the data to the plugin.

The full grid covers OLS (iid and clustered), IV, Poisson, logit, varying slopes and AKM
worker–firm designs, n = 10⁴–10⁷, at 16 threads and, up to 10⁶, 1 thread: 273 rows. In every
row the Stata commands are faster than every competitor that finished (reghdfe family, xhdfe,
fixest, pyfixest), and the Python and R packages are faster than pyfixest and fixest.
Machine: Ryzen 9 9950X (16 cores), Stata 19.5 MP, reghdfe 6.13.1, ivreghdfe 1.1.4,
ppmlhdfe 2.3.3, xhdfe 2.28.1, fixest 0.14.2, pyfixest 0.60.0. Full tables:
[`bench/RESULTS.md`](bench/RESULTS.md); method: [`bench/ENVIRONMENT.md`](bench/ENVIRONMENT.md);
rerun with `cd bench && uv run python run.py --grid gate`.

### Compared with `fereg`

[`fereg`](https://github.com/johannes-schmieder/fereg) by Johannes Schmieder is another Stata package
with a Rust plugin, for linear (`fereg`) and Poisson (`feppml`) models. Seconds per call on the same
data, both packages with their default settings on the same processors:

| Model | 1M, 1 thread | | 1M, 4 threads | | 10M, 4 threads | |
|---|---:|---:|---:|---:|---:|---:|
| | fixreg | fereg | fixreg | fereg | fixreg | fereg |
| OLS, 1 regressor, 2 FEs | 0.014 | 0.093 | 0.005 | 0.053 | 0.063 | 0.691 |
| OLS, 1 regressor, 3 FEs | 0.025 | 0.123 | 0.013 | 0.068 | 0.118 | 0.907 |
| OLS, 10 regressors, 3 FEs | 0.071 | 0.335 | 0.027 | 0.196 | 0.333 | 2.36 |
| OLS, 5 regressors, 3 FEs, clustered | 0.050 | 0.237 | 0.017 | 0.131 | 0.231 | 1.86 |
| OLS, 1 regressor, 3 FEs, difficult | 0.135 | 0.444 | 0.041 | 0.278 | 0.132 | 8.35 |
| OLS, 2 FEs and slopes by firm | 0.108 | 0.611 | 0.044 | 0.251 | 1.07 | 6.77 |
| Poisson, 1 regressor, 2 FEs, robust | 0.140 | 1.23 | 0.067 | 0.755 | 0.989 | 11.1 |
| Poisson, 1 regressor, 3 FEs, robust | 0.091 | 8.23 | 0.033 | 3.08 | 0.725 | 71.7 |
| Poisson, 5 regressors, 3 FEs, robust | 0.200 | 14.1 | 0.067 | 4.10 | — | — |
| Poisson, 1 regressor, 3 FEs, difficult, robust | 0.096 | 16.8 | 0.033 | 7.00 | — | — |

fixreg is 3 to 63 times as fast in the linear models and 9 to 212 times in the Poisson models. Both
use the same observations and agree to 3e-13 (coefficients) and 1e-7 (standard errors).

M = million observations; — = not measured. Best of 5 timed runs after a warm-up, fixreg 0.6.4 and
fereg 0.6.8, 30 December 2026, on four cores of a Ryzen 9 9950X3D2. Data and "difficult" as above. All
runs: [`bench/results/fereg.csv`](bench/results/fereg.csv); rerun with `bench/run_fereg.py`.

## Stata

```stata
net install fixreg, from("https://leoliu0.github.io/fixreg/stata") replace

fixreg y x1 x2, absorb(firm year) cluster(firm)
fixreg y x1 x2, absorb(firm year) cluster(firm year) wildboot(x1 = 0, bootcluster(firm) reps(999))
fixreg y x1 (x2 = z), absorb(firm year) vce(robust)
fixppml trade dist, absorb(exporter#year importer#year) cluster(pair)
fixlogit default x1, absorb(firm year)

xtset firm year
fixlogit default x1, absorb(firm year) analytical lags(1)
fixlogit default x1, absorb(firm year) jackknife ss2
```

Binaries are provided for Linux (x86-64), macOS (Apple Silicon and Intel) and Windows (x86-64).
Variances follow reghdfe and ivreghdfe: `vce(unadjusted)`, `vce(robust)`, `vce(cluster ...)`
(multiway), reghdfe's Driscoll–Kraay `vce(dkraay #)`, and ivreghdfe's HAC options `bw(#|auto)`,
`kernel()`, `kiefer`, `dkraay()`, `psd0`/`psda` (Newey–West and the other kernels, within panels on
`xtset` data). fixreg extensions: `vce(hc2)`/`vce(hc3)` (Stata `regress` formulas, exact leverage
with absorbed fixed effects), `vce(crv3 clustvars)` and `vce(conley latvar lonvar, cutoff(#))`.
`wildboot()` adds wild bootstrap tests, p-values and confidence intervals for `fixreg`, `fixppml`
and `fixlogit` (WCR/WCU with MacKinnon–Nielsen–Webb `11`/`13`/`31`/`33`, heteroskedastic `HC1`/`HC2`/`HC3`,
Davidson–MacKinnon WRE for IV and score bootstrap for GLMs/IV), and `vce(bootstrap, ...)`
adds nonparametric pairs, cluster, and stratified bootstrap with normal, percentile, and
bias-corrected intervals (`estat bootstrap`). See `help fixreg`, `help fixppml` and `help fixlogit`.
`fixlogit` adds logitfe's bias corrections and APEs: `analytical`, `jackknife` (`ss1`, `ss2`, `js`,
`sj`, `jj`, `double`, `multiple()`), `ape`, `lags()`, `ibias()`, `tbias()`, `population()` and
`network`.

## Python

```sh
pip install fixreg
```

Up to version 0.5.1 this package was called `fereg`. Its functions have kept their names, so in older
scripts it is enough to replace `import fereg` with `import fixreg`. The same goes for `library(fereg)`
in R. The Stata package `fereg` by Johannes Schmieder is a different project.

Wheels are provided for CPython 3.10–3.14 on Linux (x86-64, aarch64), macOS (Apple Silicon,
Intel) and Windows (x86-64). Other platforms build from the source distribution, which needs
Rust.

```python
import fixreg

m = fixreg.feols("y ~ x1 + x2 | firm + year", data=df, vcov={"CRV1": "firm"})
iv = fixreg.feols("y ~ x1 | firm + year | x2 ~ z", data=df)
p = fixreg.fepois("count ~ x1 | firm + year", data=df, vcov="hetero")
m.summary()
m.wildboottest("x1", reps=999).summary()
fixreg.etable([m, iv, p], type="md")
m.fixef()

lg = fixreg.feglm("default ~ x1 | firm + year", data=df, family="logit")
bc = lg.bias_corr(L=1)          # or method="jackknife", jackknife="ss2"
bc.get_apes().summary()
```

Data can be pandas or polars. The result classes (`Feols`, `Feiv`, `Fepois`, `Felogit`,
`FixestMulti`) have pyfixest's methods: `summary`, `tidy`, `coef`, `se`, `tstat`, `pvalue`,
`confint`, `vcov` (post hoc), `predict`, `resid` and `fixef`; `fixreg.etable` and
`fixreg.summary` take lists of models. Variances as in pyfixest: `"iid"`, `"hetero"`/`"HC1"`,
`"HC2"`, `"HC3"`, `{"CRV1": "a+b"}`, `{"CRV3": "a+b"}` (up to four ways), `"NW"` and `"DK"`
with `vcov_kwargs={"time_id": ..., "panel_id": ..., "lag": ...}`, at estimation or post hoc.
fixreg extensions: HC2/HC3 with fixed effects, CRV3 for IV and logit, Newey–West /
Driscoll–Kraay for IV, and fixest's Conley estimator (`vcov="conley"`,
`vcov_kwargs={"lat": ..., "lon": ..., "cutoff": "100km"}`), and nonparametric pairs, cluster, and
stratified bootstrap (`vcov="bootstrap"` or `{"bootstrap": "firm"}`, with
`confint(ci_type=...)` and `bootstrap_summary()`). `wildboottest()` / `m.wildboottest()`
provides wild bootstrap inference across OLS, IV and GLMs (MNW `11`/`13`/`31`/`33`, WRE, score,
CI inversion). Not implemented: probit; `nid` variances (`NotImplementedError`); `ccv`, `decompose`, `ritest`,
plotting and DiD helpers. `Felogit.bias_corr()` and `Felogit.get_apes()` follow alpaca's
`biasCorr()` and `getAPEs()` (pyfixest has no bias correction).

## R

```r
# Linux, or any R >= 4.2 with Rust (cargo, rustc >= 1.89) installed:
install.packages("https://github.com/leoliu0/fixreg/releases/download/v0.6.4/fixreg_0.6.4.tar.gz",
                 repos = NULL, type = "source")
```

Binaries for R 4.6 on macOS (`fixreg_0.6.4_R4.6_macos-arm64.tgz`,
`fixreg_0.6.4_R4.6_macos-x86_64.tgz`) and Windows (`fixreg_0.6.4.zip`) are on the
[release page](https://github.com/leoliu0/fixreg/releases/tag/v0.6.4); download one and run
`install.packages("<path to file>", repos = NULL, type = "binary")`.

```r
library(fixreg)

m  <- feols(y ~ x1 + x2 | firm + year, df, cluster = ~firm)
iv <- feols(y ~ x1 | firm + year | x2 ~ z, df)
p  <- fepois(count ~ x1 | firm + year, df, vcov = "hetero")
summary(m)
summary(boottest(m, param = "x1", B = 999))
etable(m, iv, p)
fixef(m)

lg <- feglm(default ~ x1 | firm + year, df, family = "logit")
bc <- biasCorr(lg, L = 1)        # or method = "jackknife", jackknife = "ss2"
summary(getAPEs(bc))
```

The formula grammar is fixest's (`fe1^fe2`, `fe[x]`, `fe[[x]]`, `i()`, `factor()`, `c(y1, y2)`,
`sw()`/`csw()`), and so are the methods: `summary`, `coef`, `vcov`, `se`, `tstat`, `pvalue`,
`coeftable`, `confint`, `predict`, `resid`, `fitted`, `fixef`, `fitstat`, `r2`, `etable`,
`tidy`/`glance`. Variances follow fixest's syntax, labels and `ssc()`, at estimation and post
hoc: `"iid"`, `"hetero"`, `"hc2"`/`"hc3"` (exact leverage with fixed effects; not for IV),
clustering (`~firm`, `~firm + year`, `"twoway"`), Newey–West (`NW(2) ~ firm + year`,
`NW ~ year` for a time series, or `"NW"` with `panel.id = ~firm + year`), Driscoll–Kraay
(`DK(2) ~ year`), Conley (`conley(100) ~ lat + lon`, `conley("60mi")`) and fixest's request
objects (`NW()`, `vcov_NW()`, `vcov_conley()`, `vcov_hetero(type = "hc3")`, ...). CRV3
(`vcov = crv3 ~ firm`, `vcov_crv3()`) is a fixreg extension with fixest's cluster correction,
nonparametric pairs/cluster/stratified bootstrap (`vcov = "bootstrap"`, `bootstrap(...) ~ firm`,
`vcov_bootstrap()`, `confint(type = ...)`, `bootstrap_summary()`) is available across OLS, IV,
Poisson, and logit, and `boottest()` provides wild bootstrap tests and confidence intervals across OLS, IV and GLMs.
Not implemented: `fixef.rm = "infinite_coef"`, panel operators `l()`/`f()`/`d()`, `mvsw()`, the
`.[]`/`..ctrl` formula macros, and variances given as functions or matrices. `fixef.tol` and
`fixef.iter` are the settings of fixreg's solver (defaults 1e-8 and 16000), which stops on a
different criterion than fixest's (defaults 1e-6 and 10000).
`biasCorr()` and `getAPEs()` take alpaca's arguments and give its numbers; the jackknife options
(`method = "jackknife"`, `jackknife`, `bias`, `multiple`, `split`) are fixreg extensions defined as
in Stata's logitfe.

## Build from source

Requires Rust (stable) and a C compiler.

```sh
cargo test --workspace --exclude fixreg-py --release   # the Rust core and the Stata plugin crate
scripts/test-paths.sh                                  # the same on each processor path: plain, AVX2, AVX-512 (Linux)
scripts/build_plugin.sh        # builds the Stata plugin and copies it to stata/
scripts/install_local.sh       # installs the ado files and plugin into your PERSONAL ado directory
cd python && maturin develop --release                # the Python package (needs maturin)
sh scripts/sync-core.sh && R CMD INSTALL r/fixreg      # the R package
```

Release steps: [`PUBLISHING.md`](PUBLISHING.md).

## License

MIT
