"""More ground truth for crates/fixreg-core/tests/separation_exact.rs, in the format of
gen_sep_random.py: regressors with very uneven values (single huge values, polynomials, powers of ten,
log-normal), nearly collinear columns, and slopes of the first fixed effect. Such columns leave
directions that are almost 0 where y > 0, which a check in floating point can take for a separation. The
directions that are exactly 0 there are therefore worked out in rational arithmetic (the numbers in the
file are exact binary fractions); the linear programme then only has to find the signs.

    python3 gen_sep_uneven.py 100 1 uneven.csv      # models, seed, file; run with SEP_FILE=uneven.csv
"""

import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

from gen_sep_random import prune


def null_space(rows, p):
    """A basis of the g with rows * g = 0 (lists of fractions)."""
    echelon, pivots = [], []
    for r in rows:
        r = list(r)
        for m, c in zip(echelon, pivots):
            if r[c]:
                f = r[c]
                r = [a - f * b if b else a for a, b in zip(r, m)]
        c = next((j for j in range(p) if r[j]), None)
        if c is None:
            continue
        f = r[c]
        r = [a / f if a else a for a in r]
        for q, m in enumerate(echelon):
            if m[c]:
                f = m[c]
                echelon[q] = [a - f * b if b else a for a, b in zip(m, r)]
        echelon.append(r)
        pivots.append(c)
        if len(echelon) == p:
            return []
    basis = []
    for free in set(range(p)) - set(pivots):
        v = [Fraction(0)] * p
        v[free] = Fraction(1)
        for m, c in zip(echelon, pivots):
            v[c] = -m[free]
        basis.append(v)
    return basis


def separated(y, codes, x, slope, constant, alive):
    """The separated observations of the sample `alive`, or None if the programme is not clear-cut."""
    rows = np.flatnonzero(alive)
    out = np.zeros(len(y), bool)
    cols = [[Fraction(float(v)) for v in c[rows]] for c in x]
    if not codes and constant:
        cols.append([Fraction(1)] * len(rows))
    for q, c in enumerate(codes):
        for g in np.unique(c[rows]):
            cols.append([Fraction(int(v == g)) for v in c[rows]])
            if q == 0 and slope is not None:
                cols.append([Fraction(float(s)) if v == g else Fraction(0) for v, s in zip(c[rows], slope[rows])])
    a = list(zip(*cols))
    zero = [i for i, r in enumerate(rows) if y[r] == 0]
    images = []
    for b in null_space([a[i] for i, r in enumerate(rows) if y[r] > 0], len(cols)):
        v = [sum(p * q for p, q in zip(a[i], b) if p and q) for i in zero]
        top = max((abs(t) for t in v), default=0)
        if top:
            images.append([float(t / top) for t in v])
    if not images:
        return out
    u, s, _ = np.linalg.svd(np.array(images).T, full_matrices=False)
    if s[-1] < 1e-9 * s[0]:
        return None
    nz, d = u.shape
    r = linprog(np.r_[np.zeros(d), -np.ones(nz)], A_ub=np.hstack([-u, np.eye(nz)]), b_ub=np.zeros(nz), bounds=[(None, None)] * d + [(0, 1)] * nz, method="highs")
    if r.status != 0 or ((r.x[d:] > 1e-7) & (r.x[d:] < 0.99)).any():
        return None
    out[rows[zero][r.x[d:] > 0.5]] = True
    return out


def column(rng, n, y0):
    """One regressor (or a block of them); `y0` marks the rows that are to have y = 0."""
    kind = rng.integers(0, 7)
    base = np.round(rng.normal(size=n), 3)
    if kind == 0:
        return [base]
    if kind == 1:  # single huge values
        x = np.round(rng.uniform(0, 10, n), 3)
        x[rng.choice(n, int(rng.integers(1, 3)), replace=False)] = 10.0 ** rng.integers(3, 9)
        return [x]
    if kind == 2:  # polynomial with a leverage point
        t = np.round(rng.uniform(0, 10, n), 2)
        t[rng.integers(n)] = float(rng.choice([40, 100, 300]))
        return [t**p for p in range(1, int(rng.integers(3, 5)))]
    if kind == 3:  # different powers of ten
        return [np.round(base * 10.0 ** rng.integers(-4, 5, n), 6)]
    if kind == 4:
        return [np.round(np.exp(float(rng.integers(2, 5)) * rng.normal(size=n)), 3)]
    if kind == 5:  # nonzero on few rows where y > 0
        x = np.where(y0 & (rng.random(n) < 0.5), 1.0, 0.0)
        x[rng.random(n) < rng.choice([0.0, 0.01, 0.03])] = 1.0
        return [x * 10.0 ** rng.integers(-3, 4)]
    # nearly collinear pair
    noise = np.where(y0 & (rng.random(n) < 0.3), 1.0, 0.0) if rng.random() < 0.5 else rng.normal(size=n)
    return [base, np.round(base + noise * 10.0 ** -rng.integers(3, 7), 9)]


def model(rng):
    n, nfe = int(rng.integers(40, 130)), int(rng.integers(0, 3))
    codes = [rng.integers(0, int(rng.integers(3, max(4, n // 8))), n) for _ in range(nfe)]
    codes = [np.unique(c, return_inverse=True)[1] for c in codes]
    y0 = rng.random(n) < rng.uniform(0.1, 0.6)
    x = [c for _ in range(int(rng.integers(1, 3))) for c in column(rng, n, y0)]
    small = sum(np.clip(c / (np.median(np.abs(c)) + 1e-9), -2, 2) * rng.normal() * 0.3 for c in x)
    y = np.where(y0, 0.0, rng.poisson(np.exp(0.5 + small)).astype(float))
    slope = np.round(rng.normal(size=n) * 10.0 ** rng.integers(-2, 3, n), 4) if nfe and rng.random() < 0.3 else None
    alive, nsep = np.ones(n, bool), 0
    while True:
        alive = prune(y, codes, alive) if codes else alive
        if alive.sum() < 20 or (y[alive] > 0).sum() < len(x) + 8:
            return None
        s = separated(y, codes, x, slope, True, alive)
        if s is None:
            return None
        if not s.any():
            return codes, x, y, alive, nsep, slope
        nsep += int(s.sum())
        alive = alive & ~s


def main(count=100, seed=1, path="sep_uneven.csv"):
    rng, made = np.random.default_rng(int(seed)), 0
    show = lambda v: " ".join(f"{float(a)!r}".removesuffix(".0") for a in v)
    with open(path, "w") as f:
        while made < int(count):
            m = model(rng)
            # Every second model is to have separated observations.
            if m is None or (made % 2 == 1 and m[4] == 0):
                continue
            codes, x, y, alive, nsep, slope = m
            made += 1
            fields = [str(1_000_000 + 10_000 * int(seed) + made), str(len(codes)), str(len(x)), str(nsep)]
            fields += [show(c) for c in codes + x + [y]] + ["".join("1" if a else "0" for a in alive)]
            fields += ["S", show(slope)] if slope is not None else [] if codes else ["N", ""]
            f.write(";".join(fields) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
