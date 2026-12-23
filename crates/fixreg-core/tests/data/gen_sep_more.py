"""Exact separated samples of random Poisson models that `gen_sep_random.py` does not cover:
S  slopes, f1##c.z + f2        M  more than 32 regressors + f1 + f2
N  no fixed effects            Z  neither fixed effects nor a constant

    python3 gen_sep_more.py                      # writes sep_random_more.csv (the test data)
    python3 gen_sep_more.py 601 40 40 other.csv  # seed, models per kind, M models (SEP_FILE=other.csv)

Format: see `tests/separation_exact.rs`.
"""
import sys

import numpy as np

from gen_sep_random import prune, separated


def model(rng, kind):
    """One model as (line fields, rows separated beyond the fe rule), or None."""
    if kind == "M":
        n, k = int(rng.integers(100, 160)), int(rng.integers(33, 37))
    elif kind == "S":
        n, k = int(rng.integers(30, 90)), int(rng.integers(0, 4))
    else:
        n, k = int(rng.integers(12, 60)), int(rng.integers(1, 5))
    x = np.round(rng.normal(size=(n, k)), 1 if kind == "M" else 3)
    for j in range(min(k, 6)):
        if rng.random() < 0.4:
            x[:, j] = (rng.random(n) < rng.uniform(0.05, 0.5)).astype(float)
    f1 = rng.integers(0, max(3, n // rng.integers(8, 16)), n)
    f2 = rng.integers(0, rng.integers(3, 7), n)
    z = np.round(rng.normal(size=n), 2)
    if rng.random() < 0.4:
        z = np.abs(z)
    eta = np.full(n, rng.normal() * 0.5)
    if k:
        eta += x[:, :4] @ rng.normal(size=min(k, 4)) * 0.6
    y = rng.poisson(np.exp(np.clip(eta - rng.uniform(-0.5, 2.6), -8, 4))).astype(float)
    codes = [f1, f2] if kind in "SM" else []
    alive, beyond = np.ones(n, bool), 0
    while True:
        if codes:
            alive = prune(y, codes, alive)
        if alive.sum() < 8 or not (y[alive] > 0).any():
            return None
        extra, absorbed = x, codes
        if kind == "S":
            extra = np.hstack([x] + [((f1 == g) * z)[:, None] for g in np.unique(f1[alive])])
        if kind == "N":
            absorbed = [np.zeros(n, int)]
        s = separated(y, extra, absorbed, alive)
        if s is None:
            return None
        if not s.any():
            break
        beyond += int(s.sum())
        alive &= ~s
    if kind == "M" and alive.sum() < k + 25:
        return None
    nums = lambda v: " ".join(f"{a:g}" for a in v)
    cols = [nums(c) for c in codes] + [nums(x[:, j]) for j in range(k)] + [nums(y), "".join("01"[int(a)] for a in alive)]
    return [str(len(codes)), str(k), str(beyond)] + cols + [kind, nums(z) if kind == "S" else ""], beyond


def main(seed=20261223, count=25, count_m=8, path="sep_random_more.csv"):
    rng = np.random.default_rng(seed)
    first = uid = seed * 1000 if seed < 10**6 else 1000
    n_sep = 0
    with open(path, "w") as out:
        for kind, want in [("S", count), ("M", count_m), ("N", count), ("Z", count)]:
            got = 0
            while got < want:
                m = model(rng, kind)
                # Half of the models without separation are skipped.
                if m is None or (m[1] == 0 and rng.random() < 0.5):
                    continue
                got, uid, n_sep = got + 1, uid + 1, n_sep + (m[1] > 0)
                out.write(";".join([str(uid)] + m[0]) + "\n")
    print(f"{path}: {uid - first} models, {n_sep} with separation beyond the fe rule")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*[int(v) for v in a[:3]], *a[3:])
