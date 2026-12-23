"""Ground truth for crates/fixreg-core/tests/separation_exact.rs: small Poisson samples with their
exact separated observations, found by linear programming (needs numpy and scipy). Run from here:

    python3 gen_sep_random.py                      # writes sep_random.csv
    python3 gen_sep_random.py 400 200 7 other.csv  # other sizes and seed (SEP_FILE=other.csv)

A y = 0 observation is separated if some z = Xg + (fixed effects) is 0 wherever y > 0, >= 0 wherever
y = 0 and > 0 on that observation; the programme max sum(min(z, 1)) finds all of them at once.

One line per problem: `id;FEs;k;separated beyond the fe rule;codes...;x...;y;kept`. `kept` marks the
sample left once singletons, all-zero groups and separated observations are dropped to a fixed point.
"""

import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def prune(y, codes, alive):
    """Drops singletons and all-zero groups until none is left."""
    while True:
        bad = np.zeros(len(y), bool)
        for c in codes:
            count = np.bincount(c[alive], minlength=c.max() + 1)
            positive = np.bincount(c[alive], weights=y[alive] > 0, minlength=c.max() + 1)
            bad |= alive & ((count[c] == 1) | (positive[c] == 0))
        if not bad.any():
            return alive
        alive = alive & ~bad


def separated(y, x, codes, alive):
    """The separated observations of the sample `alive`, or None if the programme is not clear-cut."""
    rows = np.flatnonzero(alive)
    zero = y[rows] == 0
    out = np.zeros(len(y), bool)
    if not zero.any():
        return out
    cols = [sp.csr_matrix(x[rows])] if x.shape[1] else []
    for c in codes:
        _, cc = np.unique(c[rows], return_inverse=True)
        cols.append(sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), cc))))
    a = sp.hstack(cols, format="csr")
    p, nz, npos = a.shape[1], int(zero.sum()), int((~zero).sum())
    r = linprog(
        np.r_[np.zeros(p), -np.ones(nz)],
        A_ub=sp.hstack([-a[zero], sp.eye(nz)], format="csr"),
        b_ub=np.zeros(nz),
        A_eq=sp.hstack([a[~zero], sp.csr_matrix((npos, nz))], format="csr"),
        b_eq=np.zeros(npos),
        bounds=[(None, None)] * p + [(0, 1)] * nz,
        method="highs",
    )
    s = r.x[p:] if r.status == 0 else np.array([0.5])
    if not ((s < 1e-6) | (s > 1 - 1e-6)).all():
        return None
    out[rows[zero][s > 0.5]] = True
    return out


def scattered(rng):
    """Random groups; often a regressor that is nonzero, or large, only where y = 0."""
    n = int(rng.integers(40, 200))
    codes = [rng.integers(0, int(rng.integers(3, max(4, n // 5))), n) for _ in range(int(rng.integers(1, 4)))]
    codes = [np.unique(c, return_inverse=True)[1] for c in codes]
    x = np.empty((n, int(rng.integers(0, 4))))
    for j in range(x.shape[1]):
        kind = rng.integers(0, 4)
        if kind == 0:
            x[:, j] = np.round(rng.normal(size=n), 4)
        elif kind == 1:
            x[:, j] = rng.random(n) < rng.uniform(0.03, 0.5)
        elif kind == 2:
            x[:, j] = rng.integers(0, 5, n)
        else:
            x[:, j] = np.round(np.maximum(rng.normal(size=n) - 1, 0), 4)
    eta = sum(rng.normal(scale=rng.uniform(0.2, 2.5), size=c.max() + 1)[c] for c in codes) + rng.uniform(-2, 1)
    y = rng.poisson(np.exp(np.clip(eta, -20, 6))).astype(float)
    if x.shape[1] and rng.random() < 0.5:
        y[x[:, 0] > np.quantile(x[:, 0], rng.uniform(0.6, 0.97))] = 0
    if rng.random() < 0.3:
        y[rng.random(n) < 0.3] = 0
    if rng.random() < 0.3:
        y = np.where(y > 0, np.round(y * rng.lognormal(0, 1.5, n), 4) + 1e-4, 0)
    return y, x, codes


def panel(rng):
    """Firm x country x year x product panels with interacted, often nearly saturated, effects."""
    dims = [int(rng.integers(a, b)) for a, b in ((4, 10), (4, 9), (3, 7), (2, 5))]
    f, c, t, k = (v.ravel() for v in np.meshgrid(*map(np.arange, dims), indexing="ij"))
    keep = rng.random(len(f)) < rng.uniform(0.4, 0.95)
    f, c, t, k = f[keep], c[keep], t[keep], k[keep]
    pairs = [(f, t), (f, c), (f, k), (c, t), (f, c, t), (f, c, k), (f, k, t), (c, k, t)]
    pick = rng.choice(len(pairs), int(rng.integers(2, 5)), replace=False)
    codes = [np.unique(np.stack(pairs[j]), axis=1, return_inverse=True)[1].ravel() for j in pick]
    x = np.empty((len(f), int(rng.integers(0, 4))))
    for j in range(x.shape[1]):
        kind = rng.integers(0, 4)
        if kind == 0:
            x[:, j] = np.round(rng.normal(size=len(f)), 4)
        elif kind == 1:
            x[:, j] = rng.random(len(f)) < 0.15
        elif kind == 2:
            x[:, j] = np.round(rng.normal(size=dims[:2]), 3)[f, c] * (t >= rng.integers(1, dims[2]))
        else:
            x[:, j] = (k == 0) * (t >= dims[2] // 2) * (c < dims[1] // 2)
    eta = rng.normal(scale=rng.uniform(0.3, 2), size=dims[:2])[f, c] + rng.normal(size=(dims[0], dims[2]))[f, t]
    eta = eta + rng.normal(scale=0.7, size=(dims[1], dims[3]))[c, k] + rng.uniform(-2.5, 0.5)
    return rng.poisson(np.exp(np.clip(eta, -20, 5))).astype(float), x, codes


def draw(rng, make, count, min_kept):
    """`count` problems of one kind, most of those without separation skipped."""
    out = []
    while len(out) < count:
        y, x, codes = make(rng)
        alive = prune(y, codes, np.ones(len(y), bool))
        found = 0
        while alive.any():
            s = separated(y, x, codes, alive)
            if s is None or not s.any():
                break
            found += int(s.sum())
            alive = prune(y, codes, alive & ~s)
        groups = sum(len(np.unique(c[alive])) for c in codes)
        if s is None or alive.sum() < min_kept(groups) or (found == 0 and rng.random() < 0.7):
            continue
        out.append((found, codes, x, y, alive))
    return out


def text(v):
    return " ".join(str(int(a)) if a % 1 == 0 else repr(float(a)) for a in v)


def main(n_scattered=150, n_panel=50, seed=20261222, path="sep_random.csv"):
    rng = np.random.default_rng(seed)
    all_ = draw(rng, scattered, n_scattered, lambda g: 15 + g) + draw(rng, panel, n_panel, lambda g: 40)
    with open(path, "w") as fh:
        for i, (found, codes, x, y, alive) in enumerate(all_):
            head = [str(i), str(len(codes)), str(x.shape[1]), str(found)]
            kept = "".join("1" if a else "0" for a in alive)
            fh.write(";".join(head + [text(c) for c in codes] + [text(c) for c in x.T] + [text(y), kept]) + "\n")
    print(f"{path}: {len(all_)} problems, {sum(p[0] > 0 for p in all_)} with separation beyond the fe rule")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*[int(v) for v in a[:3]], *a[3:])
