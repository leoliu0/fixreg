# Tests on real data

Random and made-up models did not catch two bugs that real data showed at once. These scripts turn any folder
of Stata datasets into thousands of models and judge every answer of `fixppml`, `fixreg` and `fixlogit`.

| Layer | What it does | Script |
|---|---|---|
| Harvest | draws models from the datasets' own outcomes, regressors, identifiers, slopes and weights | `catalog.py`, `harvest.py` |
| Harder versions | small random subsamples (many singletons and separated zeros); the excess over the median (many zeros) | `harvest.py` |
| Consistency | shuffled rows, regressors rescaled by powers of two, the three processor paths | `harvest.py` |
| Referee | works out the exact sample, the coefficients and the standard errors itself, with numpy and scipy | `referee.py` |
| References | the same models with `ppmlhdfe`, `reghdfe`, `ivreghdfe` and `logit` | `harvest.py`, `compare.py` |

The referee uses none of fixreg's code. It finds the separated observations by linear programming, so a sample
that both `fixppml` and `ppmlhdfe` get wrong still shows. A model it cannot settle is counted as UNJUDGED and listed.

## Use

```sh
cd <a folder on disk, not in git>
python3 $REPO/tests/realdata/catalog.py catalog.jsonl <folders with .dta files>
python3 $REPO/tests/realdata/harvest.py plan catalog.jsonl run1 --seed 1
python3 $REPO/tests/realdata/harvest.py fit run1 fix --ado $REPO/stata     # then ref; fix0 and fix1: see below
python3 $REPO/tests/realdata/referee.py run1 > run1/report.txt             # exit code 1 if anything is wrong
python3 $REPO/tests/realdata/compare.py run1
```

The arms `fix0` and `fix1` run the plain and the AVX2 code on a computer with AVX-512. They need a plugin with the
test-only switch, in a folder of its own with the ado files of `stata/`:

```sh
cargo build --release -p fixreg-stata --features test-isa     # target/release/libfixreg_stata.so -> <folder>/fixreg.plugin
```

A plugin without the switch ignores the choice, and both arms then repeat `fix`.

`plan ... --slopes 0.6` gives that share of the models with fixed effects slopes of a variable as well (`firm##c.x`),
or slopes only. `--ado` needs the full path: Stata searches a relative one from the folder it works in.

Two verdicts are not faults of fixreg by themselves: SEPKEPT for a logit whose separated observations stay in the
sample (as with `logit, asis`), and STOP for a model that ends with r(430) because its outcomes are separated or too
uneven for double precision. Look at each one before accepting it. `reghdfe` and `ppmlhdfe` omit variables whose mean is
above about 30,000 times their variation within the fixed effects, and fixreg does not (up to 5 million times).

A new `--seed` draws new models from the same datasets: use one for every release. The datasets are only read.
Results name variables and files, so they stay on the computer that holds the data.
