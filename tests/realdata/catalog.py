#!/usr/bin/env python3
"""Profile every Stata dataset under the given folders (read only) for harvest.py.

    python3 catalog.py OUT.jsonl FOLDER... [--jobs 10] [--max-gb 1.5]

One line per distinct file (by content): path, rows and, for each variable, its type, the number of nonmissing
and distinct values, range, share of zeros and whether all values are integers. The first ROWS rows are read.
"""

import argparse
import hashlib
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROWS = 300_000


def digest(path):
    h = hashlib.md5(str(path.stat().st_size).encode())
    with open(path, "rb") as f:
        h.update(f.read(1 << 22))
        f.seek(max(0, path.stat().st_size - (1 << 22)))
        h.update(f.read())
    return h.hexdigest()


def profile(path):
    warnings.simplefilter("ignore")
    with pd.read_stata(path, convert_categoricals=False, convert_dates=False, convert_missing=False, iterator=True) as r:
        d = r.read(ROWS)
    out = []
    for name in d.columns:
        s = d[name]
        if s.dtype == object:
            s = s[s.notna() & (s != "")]
            out.append({"v": name, "t": "str", "n": int(len(s)), "d": int(s.nunique())})
            continue
        v = s.to_numpy(float)
        v = v[np.isfinite(v)]
        if not len(v):
            continue
        out.append({"v": name, "t": "num", "n": int(len(v)), "d": int(len(np.unique(v))), "min": float(v.min()), "max": float(v.max()),
                    "zero": float((v == 0).mean()), "int": bool((v == np.round(v)).all())})
    return {"path": str(path), "rows": int(len(d)), "vars": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--max-gb", type=float, default=1.5)
    a = ap.parse_args()
    seen, files, skipped = set(), [], 0
    for folder in a.folders:
        for root, dirs, names in os.walk(folder):
            dirs[:] = sorted(x for x in dirs if x not in ("_fxrepl_plus", ".git"))
            for n in sorted(names):
                p = Path(root, n)
                if p.suffix.lower() != ".dta" or p.is_symlink() or not 4000 < p.stat().st_size:
                    continue
                if p.stat().st_size > a.max_gb * 1e9:
                    skipped += 1
                    continue
                h = digest(p)
                if h not in seen:
                    seen.add(h)
                    files.append(p)
    files.sort(key=lambda p: -p.stat().st_size)
    bad = {}
    with ProcessPoolExecutor(a.jobs) as ex, open(a.out, "w") as f:
        todo = {ex.submit(profile, p): p for p in files}
        for t in as_completed(todo):
            try:
                f.write(json.dumps(t.result()) + "\n")
            except Exception as e:  # an unreadable file is counted, not hidden
                bad[str(todo[t])] = f"{type(e).__name__}: {e}"[:120]
    print(f"{len(files)} distinct files, {len(files) - len(bad)} profiled, {len(bad)} unreadable, {skipped} over {a.max_gb} GB")
    for p, e in list(bad.items())[:20]:
        print("  unreadable:", p, e)


if __name__ == "__main__":
    sys.exit(main())
