"""One comparison of all packages: same data, same processors, same number of threads (the table in README.md).

    uv run python run_compare.py --fixreg DIR --fereg DIR --plus DIR --fixreg-py DIR [--cpus 8-11]   # updates results/compare.csv
    uv run python run_compare.py --report                                                     # the table, from results/compare.csv

--fixreg and --fereg hold an installed copy of each Stata package (ado files and plugin); --plus is a Stata PLUS folder
with xhdfe, reghdfe, ivreghdfe and ppmlhdfe; --fixreg-py holds the Python package. A folder is needed only if `--tools` has its package. Nothing else is on Stata's ado path.
fixest comes from R's library (R_LIBS), pyfixest from this environment. Every command runs with its default settings,
in a process of its own. A run is one untimed fit and then `--reps` timed ones (one if the untimed fit takes more than
`--slow` seconds), on data in memory. The best time counts: it is the one least affected by other programs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import tempfile
from pathlib import Path

import gen_data
from run import FE2, FE3, STATA_TOOLS, Config, _parse, _run_proc, _stata_vce, _xs, method, r_formula, stata_command, stata_vars, supported, thread_env

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "compare.csv"
TOOLS = ["fixreg", "fixreg_py", "fereg", "xhdfe", "reghdfe", "ivreghdfe", "ppmlhdfe", "fixest", "pyfixest_map", "pyfixest_lsmr"]
COLUMNS = {  # column of the table: the tools behind it; the fastest one counts
    "fixreg": ["fixreg"], "fereg": ["fereg"], "xhdfe": ["xhdfe"], "reghdfe family": ["reghdfe", "ivreghdfe", "ppmlhdfe"],
    "fixest": ["fixest"], "pyfixest": ["pyfixest_map", "pyfixest_lsmr"]}
FIELDS = ["model", "config", "n", "threads", "tool", "status", "best_s", "times_s", "n_obs", "coefs", "ses", "error"]

MODELS = [  # title, dataset, model, outcome, regressors, fixed effects, variance, slope
    ("OLS, 1 regressor, 2 FEs", "simple", "ols", "y", 1, FE2, "iid", None),
    ("OLS, 1 regressor, 3 FEs", "simple", "ols", "y", 1, FE3, "iid", None),
    ("OLS, 10 regressors, 3 FEs", "simple", "ols", "y", 10, FE3, "iid", None),
    ("OLS, 5 regressors, 3 FEs, clustered", "simple", "ols", "y", 5, FE3, "cluster:indiv_id", None),
    ("OLS, 1 regressor, 3 FEs, difficult", "difficult", "ols", "y", 1, FE3, "iid", None),
    ("OLS, 2 FEs and slopes by firm", "simple", "ols", "y", 1, FE2, "iid", ("firm_id", "x2")),
    ("IV, 3 FEs, robust", "simple", "iv", "y_iv", 1, FE3, "hetero", None),
    ("Poisson, 1 regressor, 2 FEs, robust", "simple", "ppml", "negbin_y", 1, FE2, "hetero", None),
    ("Poisson, 1 regressor, 3 FEs, robust", "simple", "ppml", "negbin_y", 1, FE3, "hetero", None),
    ("Poisson, 5 regressors, 3 FEs, robust", "simple", "ppml", "negbin_y", 5, FE3, "hetero", None),
    ("Poisson, 1 regressor, 3 FEs, difficult, robust", "difficult", "ppml", "negbin_y", 1, FE3, "hetero", None),
    ("Logit, 1 regressor, 3 FEs", "simple", "logit", "binary_y", 1, FE3, "iid", None),
]


def config(kind: str, n: int, model: str, y: str, k: int, fes: tuple, vce: str, slope) -> Config:
    iv = {"endog": ("xe",), "inst": ("z1", "z2")} if model == "iv" else {}
    return Config("", gen_data.dataset_name_fx(kind, n), model, y, _xs(k), fes, vce, slope=slope, **iv)


def command(tool: str, c: Config, threads: int) -> str | None:
    if tool != "fereg":
        return stata_command(tool, c, threads)
    if c.model not in ("ols", "ppml"):  # fereg has no IV and no logit
        return None
    absorb = " ".join(c.fes + ((f"{c.slope[0]}##c.{c.slope[1]}",) if c.slope else ()))
    return f"{'fereg' if c.model == 'ols' else 'feppml'} {c.depvar} {' '.join(c.xvars)}, absorb({absorb}) {_stata_vce(tool, c.vcov)} threads({threads})"


def job(tool: str, c: Config, threads: int, a, d: str) -> tuple[list[str], dict] | None:
    """The program to run in folder d and its environment; None if the tool lacks the model."""
    env = thread_env(threads)
    if tool in ("fixest", "fixreg_py") or tool.startswith("pyfixest"):
        if not supported(tool, c):
            return None
        fmt = "csv" if tool == "fixest" else "parquet"
        argv = ["Rscript", str(HERE / "run_fixest.R")] if tool == "fixest" else [sys.executable, str(HERE / ("run_fixreg_py.py" if tool == "fixreg_py" else "run_pyfixest.py"))]
        argv += [f"data={gen_data.ensure(c.dataset, (fmt,))[fmt]}", f"fml={r_formula(c)}", f"method={method(c)}", f"vcov={c.vcov}", f"threads={threads}",
                 f"reps={a.reps}", f"slow={a.slow:g}"]
        if tool == "fixreg_py":
            env["PYTHONPATH"] = str(a.fixreg_py.resolve())
        return argv + ([f"demeaner={tool.split('_')[1]}"] if tool.startswith("pyfixest") else []), env
    cmd = command(tool, c, threads)
    if cmd is None:
        return None
    own = {"fixreg": a.fixreg, "fereg": a.fereg}.get(tool)
    path = [f'sysdir set PLUS "{d if own else a.plus.resolve()}/"', f'sysdir set PERSONAL "{d}/"', *([f'adopath ++ "{own.resolve()}"'] if own else [])]
    Path(d, "job.do").write_text("\n".join([
        *path, f'global RF_DATA "{gen_data.ensure(c.dataset, ("dta",))["dta"]}"', f'global RF_VARS "{" ".join(stata_vars(c))}"',
        f'global RF_CMD `"{cmd}"\'', f"global RF_T {threads}", f"global RF_REPS {a.reps}", f"global RF_SLOW {a.slow:g}",
        f'global RF_OUT "{d}/out.txt"', f'do "{HERE}/run_stata.do"']) + "\n")
    return [os.environ.get("STATA", "stata-mp"), "-b", "do", "job.do"], env


def fit(tool: str, c: Config, threads: int, a) -> dict | None:
    with tempfile.TemporaryDirectory(prefix="compare_") as d:
        j = job(tool, c, threads, a, d)
        if j is None:
            return None
        argv, env = j
        text, late = _run_proc((["taskset", "-c", a.cpus] if a.cpus else []) + argv, Path(d), env, a.timeout, Path(d, "stdout.txt"))
        out, log = Path(d, "out.txt"), Path(d, "job.log")
        recs = _parse(out.read_text(errors="replace") if out.exists() else text)
        said = [s for s in (log.read_text(errors="replace") if log.exists() else text).splitlines() if s.strip()][-3:]
    times = [r["time"] for r in recs if r.get("ok") and r["run"] == "timed"]
    last = next((r for r in reversed(recs) if r.get("ok")), {})
    failed = f"over {a.timeout:.0f} s" if late else " ".join([str(r.get("error")) for r in recs if not r.get("ok")] or said)
    return {"threads": threads, "tool": tool, "status": "ok" if times else "timeout" if late else "error",
            "best_s": min(times) if times else "", "times_s": ";".join(f"{t:.4g}" for t in times),
            "n_obs": last.get("n_obs", ""), "coefs": json.dumps(last.get("coefs", {})), "ses": json.dumps(last.get("ses", {})),
            "error": "" if times else failed[:200]}


def seconds(t: float) -> str:
    return f"{t:.3f}" if t < 1 else f"{t:.2f}" if t < 10 else f"{t:.1f}"


def report() -> None:
    rows: dict = {}
    for r in csv.DictReader(open(OUT)):
        rows.setdefault((int(r["n"]), int(r["threads"])), {}).setdefault(r["model"], {})[r["tool"]] = r
    for (n, threads), models in sorted(rows.items()):
        cols = [c for c, tools in COLUMNS.items() if any(t in m for t in tools for m in models.values())]
        print(f"\n{n / 1e6:g} million observations, {threads} thread{'s' * (threads > 1)}\n\n| Model | " + " | ".join(cols) + " |\n|---|" + "---:|" * len(cols))
        speedup: dict = {}
        gap: dict = {}
        for model in (m[0] for m in MODELS if m[0] in models):
            r, cells = models[model], []
            for col in cols:
                got = [r[t] for t in COLUMNS[col] if t in r]
                ok = min((x for x in got if x["status"] == "ok"), key=lambda x: float(x["best_s"]), default=None)
                cells.append(seconds(float(ok["best_s"])) if ok else got[0]["status"] if got else "—")
                if ok and col != "fixreg":
                    speedup.setdefault(col, []).append((float(ok["best_s"]) / float(r["fixreg"]["best_s"]), model))
            print(f"| {model} | " + " | ".join(cells) + " |")
            for tool, x in r.items():  # do all packages use the same observations and give the same estimates?
                if tool == "fixreg" or x["status"] != "ok":
                    continue
                g = gap.setdefault(tool, {"obs": 0, "coefs": None, "ses": None})
                g["obs"] = max(g["obs"], abs(int(float(x["n_obs"])) - int(float(r["fixreg"]["n_obs"]))))
                for k in ("coefs", "ses"):
                    one, two = json.loads(r["fixreg"][k]), json.loads(x[k] or "{}")
                    both = one.keys() & two.keys()
                    assert both or k == "ses", (model, tool, one, two)
                    g[k] = max([g[k] or 0.0, *(abs(two[v] / one[v] - 1) for v in both)]) if both else g[k]
        print()
        for col, v in speedup.items():
            print(f"{col}: takes {min(v)[0]:.1f} ({min(v)[1]}) to {max(v)[0]:.1f} times ({max(v)[1]}) as long as fixreg")
        for tool, g in gap.items():
            print(f"{tool} against fixreg: observations differ by at most {g['obs']}, coefficients by {g['coefs']:.1e}, "
                  + ("standard errors not recorded" if g["ses"] is None else f"standard errors by {g['ses']:.1e}") + " (relative)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for o in ("--fixreg", "--fereg", "--plus", "--fixreg-py"):
        ap.add_argument(o, type=Path)
    ap.add_argument("--tools", default=",".join(TOOLS))
    ap.add_argument("--sizes", default="1000000:4", help="observations:threads, comma-separated")
    ap.add_argument("--only", default="", help="models whose title matches this regular expression")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--slow", type=float, default=10)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--cpus", default="", help="keep every program on these processors (taskset)")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    for tool in [] if a.report else a.tools.split(","):
        folder = {"fixreg": "fixreg", "fereg": "fereg", "fixreg_py": "fixreg_py"}.get(tool, "plus" if tool in STATA_TOOLS else "")
        if folder and not getattr(a, folder):
            ap.error(f"{tool} needs --{folder.replace('_', '-')}")
    if not a.report:
        rows = {(r["config"], r["threads"], r["tool"]): r for r in csv.DictReader(open(OUT))} if OUT.exists() else {}
        for size in a.sizes.split(","):
            n, threads = map(int, size.split(":"))
            for title, kind, *spec in MODELS:
                if not re.search(a.only, title):
                    continue
                c = config(kind, n, *spec)
                for tool in a.tools.split(","):
                    got = fit(tool, c, threads, a)
                    if got is None:
                        continue
                    rows[c.key, str(threads), tool] = {"model": title, "config": c.key, "n": n, **got}
                    print(tool, threads, got["status"], got["best_s"], got["times_s"], title, n, got["error"], flush=True)
                    with open(OUT, "w", newline="") as f:
                        w = csv.DictWriter(f, FIELDS)
                        w.writeheader()
                        w.writerows(rows.values())
    report()


if __name__ == "__main__":
    main()
