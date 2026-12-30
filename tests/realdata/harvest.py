#!/usr/bin/env python3
"""Models from real datasets: fit them with fixreg in Stata, and let referee.py judge every answer.

    python3 harvest.py plan CATALOG.jsonl WORK [--per-source 60 --per-layout 3 --seed 1]
    python3 harvest.py fit WORK ARM --ado DIR [--jobs 10 --timeout 300]      ARM: fix fix0 fix1 ref

`plan` draws models from each dataset of catalog.py: outcomes, regressors, fixed effects, weights and clusters are
the dataset's own variables, chosen by their type and number of values. Besides the data as they are, some models
use a random subsample (`sub`: many small groups) or the outcome's excess over its median (`exc`: many zeros).
`fit` runs one Stata per dataset. Arm `fix` also refits each model on shuffled rows (`shuf`) and with rescaled
regressors (`scal`); fix0 and fix1 use the plain and AVX2 code paths with a plugin built for it (README); `ref`
runs ppmlhdfe, reghdfe, ivreghdfe and logit. The data are only read; copies of the variables used go to WORK.
"""

import argparse
import collections
import hashlib
import json
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ID = re.compile(r"(^|_)(id|code|year|yr|month|day|date|quarter|qtr|week|fips|sic|naics|zip|cusip|gvkey|no|num|index|serial)\d*($|_)|id$|code$|year$|^_", re.I)
FIT = {"ppml": "fixppml", "ols": "fixreg", "iv": "fixreg", "logit": "fixlogit"}
REF = {"ppml": "ppmlhdfe", "ols": "reghdfe", "iv": "ivreghdfe", "logit": "logit"}


def source(path):
    p = path.split("/")
    return "/".join(p[p.index("pkgs") + 1 : p.index("pkgs") + 2]) if "pkgs" in p else "/".join(p[-3:-1])


def draw(r, seed, slopes=0.0):
    """The models of one dataset, a share `slopes` of those with fixed effects with slopes of a variable, or of
    powers of it."""
    rng = random.Random(hashlib.md5(f"{seed} {Path(r['path']).name} {r['rows']}".encode()).hexdigest())
    n = r["rows"]
    num = [v for v in r["vars"] if v["t"] == "num" and v["n"] >= max(100, 0.3 * n) and v["d"] >= 2 and abs(v["max"]) < 1e30]
    idlike = lambda v: bool(ID.search(v["v"])) or (v["int"] and v["d"] > 50 and (v["d"] > 0.8 * v["n"] or v["d"] == v["max"] - v["min"] + 1))
    fes = [v for v in r["vars"] if v["n"] >= max(100, 0.5 * n) and 3 <= v["d"] <= v["n"] / 2 and (v["t"] == "str" or v["int"])]
    fes = [v for v in fes if v["t"] == "str" or idlike(v) or v["d"] <= 60 or v["d"] > 200]
    xs = [v for v in num if not idlike(v)]
    counts = [v for v in xs if v["min"] >= 0 and v["d"] >= 3]
    zeros = [v for v in counts if v["zero"] > 0.01]
    binary = [v for v in xs if v["d"] == 2 and v["min"] == 0 and v["max"] == 1 and 0.02 < v["zero"] < 0.98]
    cont = [v for v in xs if v["d"] >= 10]
    weights = [v for v in xs if v["min"] > 0 and v["d"] > 5 and v["max"] / v["min"] < 1e6]
    if len(xs) < 2:
        return []
    models = []
    more = random.Random(f"slopes {seed} {r['path']}")
    steep = [v for v in num if v["d"] >= 5]

    def absorb():
        if not fes or rng.random() < 0.05:
            return []
        pick = rng.sample(fes, min(len(fes), rng.choice([1, 2, 2, 2, 3, 3])))
        terms = [v["v"] for v in pick]
        if len(terms) >= 2 and rng.random() < 0.35:
            terms = [f"{terms[0]}#{terms[1]}"] + terms[2:]
        return terms

    def add(kind, y, how):
        pool = [v for v in xs if v["v"] != y["v"]]
        # half of the regressors from continuous variables, half from any
        k = min(len(pool), rng.choice([1, 2, 3, 4, 6]))
        x = [v["v"] for v in rng.sample(pool, k)]
        m = {"kind": kind, "how": how, "y": y["v"], "x": x, "fe": absorb()}
        if kind == "iv":
            if len(x) < 2:
                return
            cut = rng.randint(1, len(x) - 1)
            m["endog"], m["inst"], m["x"] = x[:1], x[1 : cut + 1], x[cut + 1 :]
        if kind != "logit" and weights and rng.random() < 0.15:
            w = rng.choice(weights)["v"]
            if w != y["v"]:
                m["w"] = w
        if fes and kind != "logit" and rng.random() < 0.4:
            m["cl"] = rng.choice(fes)["v"]
        elif kind in ("ols", "iv") and rng.random() < 0.5:
            m["rob"] = 1
        if m["fe"] and more.random() < slopes:
            q = more.randrange(len(m["fe"]))
            v = [v["v"] for v in more.sample(steep, min(len(steep), more.choice([1, 1, 2]))) if v["v"] not in re.split("[ #]", " ".join(m["fe"]))]
            if v and more.random() < 0.3:  # of one variable, its square and perhaps its cube, in any order
                v = v[:1] + [f"_p{len(models)}_{p}" for p in (2, 3)[: more.choice([1, 2])]]
                m["base"] = v[0]
                more.shuffle(v)
            if v:
                m["slope"] = [q, v, more.random() < 0.8]
        models.append(m)

    for how in ("asis", "asis", "asis", "sub", "sub", "exc"):
        if counts:
            add("ppml", rng.choice(zeros if zeros and how != "exc" and rng.random() < 0.8 else counts), how)
    for how in ("asis", "sub"):
        if cont:
            add("ols", rng.choice(cont), how)
    if cont:
        add("iv", rng.choice(cont), "asis")
    if binary:
        add("logit", rng.choice(binary), rng.choice(["asis", "sub"]))
    return models


def plan(a):
    rows = [json.loads(l) for l in open(a.catalog)]
    rows = sorted((r for r in rows if r["rows"] >= 150), key=lambda r: hashlib.md5(r["path"].encode()).hexdigest())
    layouts, sources, out = collections.Counter(), collections.Counter(), []
    for r in rows:
        s = source(r["path"])
        key = (s, tuple(sorted(v["v"] for v in r["vars"])))
        if layouts[key] >= a.per_layout or sources[s] >= a.per_source:
            continue
        models = draw(r, a.seed, a.slopes)
        if models:
            layouts[key] += 1
            sources[s] += 1
            out.append({"id": len(out), "path": r["path"], "source": s, "rows": r["rows"], "models": models})
    Path(a.work).mkdir(parents=True, exist_ok=True)
    with open(Path(a.work, "plan.jsonl"), "w") as f:
        f.writelines(json.dumps(d) + "\n" for d in out)
    c = collections.Counter((m["kind"], m["how"]) for d in out for m in d["models"])
    print(f"{len(out)} datasets from {len(sources)} sources, {sum(c.values())} models:", dict(sorted(c.items())))


PROGRAMS = r"""
capture program drop put
program put
	args j arm rc
	local n = .
	local s = .
	local c = .
	local d = .
	if !`rc' {
		local n = e(N)
		capture local s = e(num_separated)
		capture local c = e(separation_complete)
		local d = cond(missing(e(df_r)), ., e(df_r))
	}
	file write R "R `j' `arm' `rc' `n' `s' `c' `d'" _n
	if `rc' exit
	tempname b V
	matrix `b' = e(b)
	matrix `V' = e(V)
	local names : colnames `b'
	forvalues i = 1/`=colsof(`b')' {
		file write R "B `j' `arm' `: word `i' of `names'' " %24.16e (`b'[1,`i']) " " %24.16e (sqrt(`V'[`i',`i'])) _n
	}
end
"""


def command(m, j, name, ren={}, ref=False):
    y = f"_y{j}"
    x = [ren.get(v, v) for v in m["x"]]
    rhs = " ".join(x)
    if m["kind"] == "iv":
        rhs += f" ({' '.join(ren.get(v, v) for v in m['endog'])} = {' '.join(ren.get(v, v) for v in m['inst'])})"
    w = f" [{'pw' if m['kind'] == 'ppml' else 'aw'}={m['w']}]" if m.get("w") else ""
    if m["kind"] == "logit" and ref:
        fe = " ".join(f"i.{t}" if "#" not in t else "i._g" + str(j) + "_" + str(i) for i, t in enumerate(m["fe"]))
        return f"logit {y} {rhs} {fe} if _k{j}, nolog iterate(100)"
    fe = list(m["fe"])
    if m.get("slope"):
        q, v, full = m["slope"]
        fe[q] += f"{'##' if full else '#'}c.({' '.join(v)})"
    opts = f"absorb({' '.join(fe)})" if fe else "noabsorb"
    if m.get("cl"):
        opts += f" cluster({m['cl']})"
    elif m.get("rob"):
        opts += " robust" if m["kind"] == "iv" and ref else " vce(robust)"
    if m["kind"] in ("ppml", "logit"):
        opts += " nolog"
    if not ref:
        opts += " threads(2)"
    return f"{name} {y} {rhs} if _k{j}{w}, {opts}"


def dofile(d, arm, ado):
    used = []
    for m in d["models"]:
        for v in [m["y"], *m["x"], *m.get("endog", []), *m.get("inst", []), *re.split("[ #]", " ".join(m["fe"])), m.get("w"), m.get("cl"), m.get("base"), *[v for v in m.get("slope", [0, []])[1] if not v.startswith("_p")]]:
            if v and v not in used:
                used.append(v)
    ref = arm == "ref"
    t = ["clear all", "set more off", "set processors 1", "set varabbrev off", "set linesize 250", "set matsize 11000" if ref else ""]
    t += [] if ref else [f'adopath ++ "{ado}"']
    t += [PROGRAMS, f'use {" ".join(used)} using "{d["path"]}" in 1/{d["rows"]}, clear', "gen double _u = mod(_n * 2654435761, 4294967296) / 4294967296",
          "gen long _row = _n", f'file open R using "{arm}.txt", write text replace']
    for j, m in enumerate(d["models"]):
        t += [f"gen double {v} = {m['base']}^{v[-1]}" for v in m.get("slope", [0, []])[1] if v.startswith("_p")]
        share = 0.12 if d["rows"] > 5000 else 0.3
        t.append(f"gen byte _k{j} = " + (f"mod(_u * 97 + {j} * 0.37, 1) < {share}" if m["how"] == "sub" else "1"))
        if m["how"] == "exc":
            t += [f"quietly summarize {m['y']}, detail", f"gen double _y{j} = max({m['y']} - r(p50), 0) if !missing({m['y']})"]
        else:
            t.append(f"clonevar _y{j} = {m['y']}")
    for j, m in enumerate(d["models"]):
        name = (REF if ref else FIT)[m["kind"]]
        t += [f'display "@@ {j}"', f"capture noisily {command(m, j, name, ref=ref)}", f"put {j} {'ref' if ref else 'main'} `=_rc'"]
        if arm == "fix":
            t.append(f"gen byte _s{j} = 0")
            t.append(f"capture replace _s{j} = e(sample) if inlist(`\"`e(cmd)'\"', \"{name}\") & e(N) < .")
            t.append("ereturn clear")
            t += ["sort _u", f"capture {command(m, j, name)}", f"put {j} shuf `=_rc'", "sort _row"]
            allx = [*m["x"], *m.get("endog", []), *m.get("inst", [])]
            ren = {v: f"S_{i}_{v[:26]}" for i, v in enumerate(allx)}
            t += [f"quietly gen double {ren[v]} = {v} * {s}" for v, s in zip(allx, [1024, 1 / 4096, 16, 1 / 64, 2, 1 / 8])]
            t += [f"capture {command(m, j, name, ren=ren)}", f"put {j} scal `=_rc'"]
            t.append("capture drop S_*")
    t += ["file close R", "drop _u"] + (['quietly save "used.dta", replace'] if arm == "fix" else []) + ['display "@@ done"']
    return "\n".join(t) + "\n"


def fit(a):
    plans = [json.loads(l) for l in open(Path(a.work, "plan.jsonl"))]
    if a.only:
        plans = [p for p in plans if str(p["id"]) in a.only.split(",")]

    def one(d):
        folder = Path(a.work, f"d{d['id']:04d}").resolve()
        folder.mkdir(exist_ok=True)
        (folder / f"{a.arm}.do").write_text(dofile(d, a.arm, a.ado))
        env = dict(os.environ, **({"FIXREG_TEST_ISA": {"fix0": "plain", "fix1": "avx2"}[a.arm]} if a.arm in ("fix0", "fix1") else {}))
        try:
            subprocess.run(["nice", "stata-mp", "-q", "-b", "do", f"{a.arm}.do"], cwd=folder, env=env, timeout=a.timeout, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return "timeout"
        log = folder / f"{a.arm}.log"
        return "done" if log.is_file() and "\n@@ done" in log.read_text(errors="replace") else "stopped"

    with ThreadPoolExecutor(a.jobs) as ex:
        states = list(ex.map(one, plans))
    Path(a.work, f"{a.arm}{'.only' if a.only else ''}.state").write_text("\n".join(f"{d['id']} {s}" for d, s in zip(plans, states)) + "\n")
    print(a.arm, dict(collections.Counter(states)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("catalog")
    p.add_argument("work")
    p.add_argument("--per-source", type=int, default=60)
    p.add_argument("--per-layout", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--slopes", type=float, default=0, help="share of the models with fixed effects that also absorb slopes")
    p = sub.add_parser("fit")
    p.add_argument("work")
    p.add_argument("arm")
    p.add_argument("--ado", default="")
    p.add_argument("--jobs", type=int, default=10)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--only", default="", help="dataset numbers, separated by commas")
    a = ap.parse_args()
    if a.cmd == "fit" and a.ado:
        # Stata would skip a folder that is not there and run the installed version.
        a.ado = Path(a.ado).resolve()
        if not (a.ado / "fixreg.ado").is_file():
            ap.error(f"no fixreg.ado in {a.ado}")
    plan(a) if a.cmd == "plan" else fit(a)
