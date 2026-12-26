#!/usr/bin/env python3
"""Compare fixreg with ppmlhdfe, reghdfe, ivreghdfe and logit on the models of harvest.py.

    python3 compare.py WORK

Where the two differ, the verdict of referee.py (judged.jsonl) on fixreg's answer is printed next to the difference.
"""

import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from referee import read

work = Path(sys.argv[1])
verdict = {}
for i, j, m, state, text, _ in map(json.loads, open(work / "judged.jsonl")):
    if state != "VARIANT":
        verdict[i, j] = (state, text)
count, lines = collections.Counter(), []
for p in map(json.loads, open(work / "plan.jsonl")):
    fix, ref = (read(work / f"d{p['id']:04d}" / f"{a}.txt") for a in ("fix", "ref"))
    for j, m in enumerate(p["models"]):
        a, b = fix.get((j, "main")), ref.get((j, "ref"))
        if a is None or b is None:
            state, text = "no result", ""
        elif a[0] and b[0]:
            state, text = "both stop", ""
        elif a[0] or b[0]:
            state, text = ("only fixreg stops", f"r({a[0]})") if a[0] else ("only the reference stops", f"r({b[0]})")
        elif a[1] != b[1]:
            state, text = "other sample", f"N {a[1]}, reference {b[1]}"
        else:
            plain = lambda e: {re.sub(r"^\d*[bo]*\.", "", v): (x, s) for v, x, s in e}
            x, y = plain(a[5]), plain(b[5])
            db = ds = 0.0
            for v in [v for v in x if v in y and v != "_cons"]:
                least = 1e-9
                db = max(db, abs(x[v][0] - y[v][0]) / max(abs(y[v][0]), y[v][1], least))
                ds = max(ds, abs(x[v][1] - y[v][1]) / max(y[v][1], least))
            state = "same to 1e-6" if db <= 1e-6 and ds <= 1e-5 else "same to 1e-4" if max(db, ds) <= 1e-4 else "differs"
            text = f"db {db:.1e} dse {ds:.1e}"
        count[m["kind"], state] += 1
        if state in ("other sample", "differs", "only fixreg stops"):
            lines.append(f"d{p['id']:04d} m{j} {m['kind']:5} {m['how']:4} {state:18} {text}; referee: {' '.join(verdict.get((p['id'], j), ('none', '')))}")
states = ["same to 1e-6", "same to 1e-4", "differs", "other sample", "both stop", "only the reference stops", "only fixreg stops", "no result"]
print(f"{'':6}" + "".join(f"{s:>26}" for s in states))
for kind in ("ppml", "logit", "ols", "iv"):
    print(f"{kind:6}" + "".join(f"{count[kind, s]:>26}" for s in states))
print("\n".join(lines))
