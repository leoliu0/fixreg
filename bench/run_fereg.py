"""fixreg against fereg / feppml (Johannes Schmieder's Stata package, https://github.com/johannes-schmieder/fereg).

    uv run python run_fereg.py --fixreg DIR --fereg DIR [--cpus 0-3]     # updates results/fereg.csv
    uv run python run_fereg.py --report                                  # the table, from results/fereg.csv

DIR holds an installed copy of each package (ado files and plugin); nothing else is on Stata's ado path. Both
commands run with their default settings and the same number of threads, in Stata processes of their own that take
turns. A run is one untimed fit and then `--reps` timed ones, on data in memory.
The best time counts: it is the one least affected by other programs.
fereg has no IV and no logit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import tempfile
from pathlib import Path

import gen_data
from run import FE2, FE3, Config, _parse, _run_proc, _stata_vce, _xs, stata_vars, thread_env

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "fereg.csv"
COMMAND = {("fixreg", "ols"): "fixreg", ("fixreg", "ppml"): "fixppml", ("fereg", "ols"): "fereg", ("fereg", "ppml"): "feppml"}
FIELDS = ["model", "config", "n", "threads", "tool", "status", "best_s", "times_s", "n_obs", "coefs", "ses", "error"]

MODELS = [  # title, dataset, model, outcome, regressors, fixed effects, variance, slope
    ("OLS, 1 regressor, 2 FEs", "simple", "ols", "y", 1, FE2, "iid", None),
    ("OLS, 1 regressor, 3 FEs", "simple", "ols", "y", 1, FE3, "iid", None),
    ("OLS, 10 regressors, 3 FEs", "simple", "ols", "y", 10, FE3, "iid", None),
    ("OLS, 5 regressors, 3 FEs, clustered", "simple", "ols", "y", 5, FE3, "cluster:indiv_id", None),
    ("OLS, 1 regressor, 3 FEs, difficult", "difficult", "ols", "y", 1, FE3, "iid", None),
    ("OLS, 2 FEs and slopes by firm", "simple", "ols", "y", 1, FE2, "iid", ("firm_id", "x2")),
    ("Poisson, 1 regressor, 2 FEs, robust", "simple", "ppml", "negbin_y", 1, FE2, "hetero", None),
    ("Poisson, 1 regressor, 3 FEs, robust", "simple", "ppml", "negbin_y", 1, FE3, "hetero", None),
    ("Poisson, 5 regressors, 3 FEs, robust", "simple", "ppml", "negbin_y", 5, FE3, "hetero", None),
    ("Poisson, 1 regressor, 3 FEs, difficult, robust", "difficult", "ppml", "negbin_y", 1, FE3, "hetero", None),
]


def fit(tool: str, folder: Path, c: Config, threads: int, a) -> dict:
    absorb = " ".join(c.fes + ((f"{c.slope[0]}##c.{c.slope[1]}",) if c.slope else ()))
    cmd = f"{COMMAND[tool, c.model]} {c.depvar} {' '.join(c.xvars)}, absorb({absorb}) {_stata_vce(tool, c.vcov)} threads({threads})"
    with tempfile.TemporaryDirectory(prefix="fereg_") as d:
        job = Path(d, "job.do")
        job.write_text("\n".join([
            f'sysdir set PLUS "{d}/"', f'sysdir set PERSONAL "{d}/"', f'adopath ++ "{folder}"',
            f'global RF_DATA "{gen_data.ensure(c.dataset, ("dta",))["dta"]}"', f'global RF_VARS "{" ".join(stata_vars(c))}"',
            f'global RF_CMD `"{cmd}"\'', f"global RF_T {threads}", f"global RF_REPS {a.reps}", "global RF_SLOW 1e9",
            f'global RF_OUT "{d}/out.txt"', f'do "{HERE}/run_stata.do"']) + "\n")
        argv = [os.environ.get("STATA", "stata-mp"), "-b", "do", "job.do"]
        if a.cpus:
            argv = ["taskset", "-c", a.cpus, *argv]
        _, late = _run_proc(argv, Path(d), thread_env(threads), a.timeout, Path(d, "stdout.txt"))
        out = Path(d, "out.txt")
        recs = _parse(out.read_text(errors="replace")) if out.exists() else []
        log = Path(d, "job.log").read_text(errors="replace") if Path(d, "job.log").exists() else ""
    times = [r["time"] for r in recs if r.get("ok") and r["run"] == "timed"]
    last = next((r for r in reversed(recs) if r.get("ok")), {})
    said = [s for s in log.splitlines() if s.startswith((COMMAND[tool, c.model] + ":", tool + ":"))]
    failed = f"over {a.timeout:.0f} s" if late else " ".join([r["error"] for r in recs if not r.get("ok")] + said[-1:])
    return {"threads": threads, "tool": tool, "status": "ok" if times else "timeout" if late else "error",
            "best_s": min(times) if times else "", "times_s": ";".join(f"{t:g}" for t in times),
            "n_obs": last.get("n_obs", ""), "coefs": json.dumps(last.get("coefs", {})), "ses": json.dumps(last.get("ses", {})),
            "error": "" if times else failed[:200]}


def seconds(t: float) -> str:
    return f"{t:.3f}" if t < 1 else f"{t:.2f}" if t < 10 else f"{t:.1f}"


def report() -> None:
    rows: dict = {}
    for r in csv.DictReader(open(OUT)):
        rows.setdefault(r["model"], {})[int(r["n"]), int(r["threads"]), r["tool"]] = r
    sizes = sorted({k[:2] for m in rows.values() for k in m})
    print("| Model |" + "".join(f" {n / 1e6:g}M, {t} thread{'s' * (t > 1)} | |" for n, t in sizes))
    print("|---|" + "---:|---:|" * len(sizes) + "\n| |" + " fixreg | fereg |" * len(sizes))
    ratios, gap = [], {"coefs": 0.0, "ses": 0.0}
    for model, r in rows.items():
        cells = []
        for size in sizes:
            pair = [r.get((*size, tool)) for tool in ("fixreg", "fereg")]
            cells += ["—" if x is None else seconds(float(x["best_s"])) if x["status"] == "ok" else x["status"] for x in pair]
            if any(x is None or x["status"] != "ok" for x in pair):
                continue
            a, b = pair
            ratios.append((float(b["best_s"]) / float(a["best_s"]), model, size))
            assert a["n_obs"] == b["n_obs"], (model, size)
            for k in gap:
                x, y = json.loads(a[k]), json.loads(b[k])
                assert x and x.keys() == y.keys(), (model, size, k)
                gap[k] = max(gap[k], *(abs(x[v] / y[v] - 1) for v in x))
        print(f"| {model} | " + " | ".join(cells) + " |")
    for kind in ("OLS", "Poisson"):
        print(kind, "fereg / fixreg:", *(f"{v[0]:.1f} ({v[1]}, {v[2]})" for v in (f([x for x in ratios if x[1].startswith(kind)]) for f in (min, max))))
    print(f"Same number of observations in every pair; largest relative difference: coefficients {gap['coefs']:.1e}, standard errors {gap['ses']:.1e}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fixreg", type=Path)
    ap.add_argument("--fereg", type=Path)
    ap.add_argument("--sizes", default="1000000:1,1000000:4,10000000:4", help="observations:threads, comma-separated")
    ap.add_argument("--only", default="", help="models whose title matches this regular expression")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--cpus", default="", help="keep both commands on these processors (taskset)")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if not a.report:
        rows = {(r["config"], r["threads"], r["tool"]): r for r in csv.DictReader(open(OUT))} if OUT.exists() else {}
        for size in a.sizes.split(","):
            n, threads = map(int, size.split(":"))
            for title, kind, model, y, k, fes, vce, slope in MODELS:
                if not re.search(a.only, title):
                    continue
                c = Config("", gen_data.dataset_name_fx(kind, n), model, y, _xs(k), fes, vce, slope=slope)
                for tool, folder in (("fixreg", a.fixreg), ("fereg", a.fereg)):
                    r = {"model": title, "config": c.key, "n": n, **fit(tool, folder.resolve(), c, threads, a)}
                    rows[c.key, str(threads), tool] = r
                    print(tool, threads, r["status"], r["best_s"], r["times_s"], title, n, r["error"], flush=True)
                    with open(OUT, "w", newline="") as f:
                        w = csv.DictWriter(f, FIELDS)
                        w.writeheader()
                        w.writerows(rows.values())
    report()


if __name__ == "__main__":
    main()
