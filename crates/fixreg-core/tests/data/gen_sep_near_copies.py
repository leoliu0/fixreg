"""Poisson samples with near-copies of regressors for crates/fixreg-core/tests/separation_exact.rs, and their separated
observations in exact rational arithmetic. Needs the standard library only.

    python3 gen_sep_near_copies.py SEED COUNT OUT    # models SEED * 1000 + 1, + 2, ...

The second regressor equals the first one, or the sum of the first and the third, but for small differences, mostly on
rows with y = 0. Further regressors may be tiny everywhere except on a few rows with y = 0: an error in their coefficient
that nobody would notice elsewhere then looks like a difference on these rows.

`sep_near_copies.csv` has the models of seeds 3001 to 3006 on which earlier versions dropped observations that are not
separated, kept a regressor that they omit without the check, or found no fit, after five of other origin (ids above 1000000 and below 3000000). For its format see
`gen_sep_random.py`.
"""

import math
import random
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 60


def null_space(rows, m):
    """A basis of the vectors v of length `m` with rows * v = 0."""
    a, pivots = [r[:] for r in rows], []
    for c in range(m):
        r = len(pivots)
        p = next((i for i in range(r, len(a)) if a[i][c] != 0), None)
        if p is None:
            continue
        a[r], a[p] = a[p], a[r]
        q = a[r][c]
        a[r] = [v / q for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c] != 0:
                f = a[i][c]
                a[i] = [u - f * v for u, v in zip(a[i], a[r])]
        pivots.append(c)
    basis = []
    for free in (c for c in range(m) if c not in pivots):
        v = [Fraction(0)] * m
        v[free] = Fraction(1)
        for i, c in enumerate(pivots):
            v[c] = -a[i][free]
        basis.append(v)
    return basis


def largest(a, c):
    """The t with 0 <= a * t <= 1 for which c * t is largest: the simplex method with Bland's rule, t = u - v."""
    n, m = len(c), 2 * len(a)
    rows = [[-x for x in r] + r for r in a] + [r + [-x for x in r] for r in a]
    bounds = [Fraction(0)] * len(a) + [Fraction(1)] * len(a)
    table = [rows[i] + [Fraction(int(i == j)) for j in range(m)] + [bounds[i]] for i in range(m)]
    goal, basis = [-x for x in c] + list(c) + [Fraction(0)] * (m + 1), [2 * n + i for i in range(m)]
    while (e := next((j for j in range(2 * n + m) if goal[j] < 0), None)) is not None:
        _, _, i = min((table[i][-1] / table[i][e], basis[i], i) for i in range(m) if table[i][e] > 0)
        p = table[i][e]
        table[i] = [v / p for v in table[i]]
        for k in range(m):
            if k != i and table[k][e] != 0:
                f = table[k][e]
                table[k] = [u - f * v for u, v in zip(table[k], table[i])]
        f = goal[e]
        goal = [u - f * v for u, v in zip(goal, table[i])]
        basis[i] = e
    t = [Fraction(0)] * (2 * n + m)
    for i, v in enumerate(basis):
        t[v] = table[i][-1]
    return [t[j] - t[n + j] for j in range(n)]


def kept_rows(y, x, codes, slope):
    """The sample without singletons, groups in which y = 0 and separated observations, and the number of these."""
    n, total = len(y), 0
    alive = [True] * n
    while True:
        before = None
        while before != alive:
            before = alive[:]
            for c in codes:
                for g in sorted(set(c)):
                    rows = [i for i in range(n) if alive[i] and c[i] == g]
                    if len(rows) == 1 or all(y[i] == 0 for i in rows):
                        for i in rows:
                            alive[i] = False
        if sum(alive) < 6 or not any(y[i] > 0 for i in range(n) if alive[i]):
            return None
        cols = [[Fraction(v) for v in c] for c in x]
        cols += [[Fraction(int(ci == g)) for ci in c] for c in codes or [[0] * n] for g in sorted(set(c))]
        if slope:
            cols += [[Fraction(s) if ci == g else Fraction(0) for s, ci in zip(slope, codes[0])] for g in sorted(set(codes[0]))]
        basis = null_space([[c[i] for c in cols] for i in range(n) if alive[i] and y[i] > 0], len(cols))
        zero = [i for i in range(n) if alive[i] and y[i] == 0]
        a = [[sum(c[i] * v for c, v in zip(cols, b) if v != 0) for b in basis] for i in zero]
        a = [[r[j] for r in a] for j in range(len(basis)) if any(r[j] != 0 for r in a)]
        if not a:
            return alive, total
        a = [list(r) for r in zip(*([v / max(map(abs, c)) for v in c] for c in a))]
        separated = set()
        while True:
            left = [q for q in range(len(zero)) if q not in separated]
            t = largest(a, [sum(a[q][j] for q in left) for j in range(len(a[0]))])
            new = [q for q in left if sum(p * v for p, v in zip(a[q], t)) > 0]
            if not new:
                break
            separated.update(new)
        if not separated:
            return alive, total
        total += len(separated)
        for q in separated:
            alive[zero[q]] = False


def draw(r):
    """A sample, or None if it has too few rows of a kind."""
    n, nfe, k = r.randint(18, 60), r.randint(0, 2), r.randint(2, 4)
    codes = [[r.randrange(max(2, n // r.randint(8, 14))) for _ in range(n)] for _ in range(nfe)]
    x = [[Decimal("%.3f" % r.gauss(0, 1)) for _ in range(n)] for _ in range(k)]
    y = [float(max(0, round(math.exp(0.5 * float(x[0][i]) + r.gauss(-0.3, 0.9)) - r.random()))) for i in range(n)]
    zero = [i for i in range(n) if y[i] == 0]
    if len(zero) < 4 or len(zero) > n - 6:
        return None
    for j in range(2, k):
        if r.random() < 0.7:
            small, few = 10.0 ** r.uniform(-7, -1), r.sample(zero, min(len(zero), r.randint(1, 6)))
            signs = r.random() < 0.5
            x[j] = [Decimal("%.4g" % (small * r.gauss(0, 1))) for _ in range(n)]
            for i in few:
                x[j][i] = Decimal("%.4g" % (10.0 ** r.uniform(-1, 2) * (r.choice([-1, 1]) if signs else 1)))
    delta, kind = 10.0 ** -r.randint(2, 6), r.random()
    base = x[0] if k < 3 or r.random() < 0.8 else [a + b for a, b in zip(x[0], x[2])]
    where = r.sample(zero, r.randint(1, max(1, len(zero) // 2)))
    if kind < 0.25:
        where = where + r.sample([i for i in range(n) if y[i] > 0], 1)
    x[1] = list(base)
    for i in where:
        size = delta * (r.choice([-1, 1]) if kind > 0.8 else 1) * (1 if r.random() < 0.7 else 10.0 ** -r.uniform(0, 3))
        x[1][i] = base[i] + Decimal("%.4g" % size)
    slope = [Decimal("%.2f" % r.gauss(0, 1)) for _ in range(n)] if nfe and r.random() < 0.25 else None
    return y, x, codes, slope


def main():
    seed, count, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    r, uid = random.Random(seed), seed * 1000
    with open(out, "w") as f:
        while uid < seed * 1000 + count:
            sample = draw(r)
            found = sample and kept_rows(*sample)
            if not found:
                continue
            uid += 1
            (y, x, codes, slope), (alive, total) = sample, found
            fields = [str(uid), str(len(codes)), str(len(x)), str(total)]
            fields += [" ".join(map(str, c)) for c in codes + x] + [" ".join(map(repr, y)), "".join(str(int(a)) for a in alive)]
            f.write(";".join(fields + (["S", " ".join(map(str, slope))] if slope else [])) + "\n")


if __name__ == "__main__":
    main()
