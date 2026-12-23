"""Poisson coefficients in 60-digit arithmetic (1,000 digits where fitted means of 1e-100 need them) for the
models of gen_sep_random.py, gen_sep_more.py and gen_sep_uneven.py, on the exact sample that the file marks.
An independent reference for the estimates of crates/fixreg-core/tests/separation_exact.rs, which are
otherwise only compared with each other.

    python3 exact_fits.py sep_random.csv           # one line per model: EXACT id iterations last-step b...
    python3 exact_fits.py sep_random.csv spread    # with y, weights and offset as `spread()` in the test
    python3 exact_fits.py sep_random.csv se        # the robust standard errors after the coefficients

0: a regressor that is collinear with the fixed effects or those before it. `sep_low_means.csv` has nine
of the models with these coefficients and standard errors.
"""

import sys
from decimal import Decimal, InvalidOperation, Overflow, getcontext

import numpy as np

ctx = getcontext()
ctx.Emin, ctx.Emax = -999999999, 999999999
ctx.traps[Overflow] = ctx.traps[InvalidOperation] = False  # a step too far: infinite, then halved
ZERO = Decimal(0)


def spread(pid, y):
    """y, weights and offset spread over many orders of magnitude (`spread()` in the test)."""
    state = pid ^ 0x9E3779B97F4A7C15

    def unit():
        nonlocal state
        state = (state * 6364136223846793005 + 1442695040888963407) % 2**64
        return ((state >> 33) + 0.5) / 2**31

    def normal():
        a, b = unit(), unit()
        return np.sqrt(-2 * np.log(a)) * np.cos(2 * np.pi * b)

    y = np.array([v * np.exp(3 * normal()) for v in y])
    w = np.array([np.exp(2 * normal()) for _ in y])
    return y, w, np.array([2 * normal() for _ in y]) if pid % 2 == 0 else np.zeros(len(y))


def solve(a, b):
    """Gaussian elimination with pivots relative to the diagonal."""
    m = len(b)
    a, size = [r + [v] for r, v in zip(a, b)], [a[i][i] for i in range(m)]
    for i in range(m):
        p = max(range(i, m), key=lambda r: abs(a[r][i]) / (abs(size[r]) or 1))
        a[i], a[p], size[i], size[p] = a[p], a[i], size[p], size[i]
        for r in range(i + 1, m):
            if t := a[r][i] / a[i][i]:
                for c in range(i, m + 1):
                    a[r][c] -= t * a[i][c]
    x = [ZERO] * m
    for i in reversed(range(m)):
        x[i] = (a[i][m] - sum((a[i][c] * x[c] for c in range(i + 1, m)), ZERO)) / a[i][i]
    return x


def fit(line, spread_out, with_se, digits, longest):
    """The line to print, and whether the fit has converged."""
    ctx.prec = digits
    f = line.rstrip("\n").split(";")
    pid, q, k = int(f[0]), int(f[1]), int(f[2])
    codes = [np.array(c.split(), float) for c in f[4 : 4 + q]]
    y, kept, extra = np.array(f[4 + q + k].split(), float), np.array(list(f[5 + q + k])) == "1", f[6 + q + k :]
    x = [np.array(c.split(), float) for c in f[4 + q : 4 + q + k]]
    y, w, off = spread(pid, y) if spread_out else (y, np.ones(len(y)), np.zeros(len(y)))
    y, w, off, codes, x = y[kept], w[kept], off[kept], [c[kept] for c in codes], [c[kept] for c in x]
    cols = [(c == g) * 1.0 for c in codes for g in np.unique(c)]
    if not codes and extra[:1] != ["Z"]:
        cols = [np.ones(len(y))]
    if extra[:1] == ["S"]:
        cols += [(codes[0] == g) * np.array(extra[1].split(), float)[kept] for g in np.unique(codes[0])]
    first, basis, keep, place = len(cols), np.zeros((len(y), 0)), [], {}
    for j, z in enumerate(cols + x):  # the independent columns, the fixed effects first
        r = z - basis @ (basis.T @ z)
        r -= basis @ (basis.T @ r)
        if np.linalg.norm(r) > 1e-9 * np.linalg.norm(z):
            basis = np.c_[basis, r / np.linalg.norm(r)]
            place[j - first] = len(keep)
            keep.append(z)
    m, n = len(keep), len(y)
    rows = [[(j, Decimal(float(keep[j][i]))) for j in range(m) if keep[j][i] != 0] for i in range(n)]
    y, w, off = ([Decimal(float(v)) for v in u] for u in (y, w, off))
    # Newton steps from a point of the model, at most `longest` and halved until the deviance falls: they
    # get to the minimum of a convex function from anywhere.
    level = ZERO if extra[:1] == ["Z"] else (sum(a * b for a, b in zip(y, w)) / sum(b * o.exp() for b, o in zip(w, off))).ln()
    eta = [o + level for o in off]

    def deviance(e):
        return 2 * sum(w[i] * (e[i].exp() - y[i] * e[i]) for i in range(n))

    for it in range(1, 301):
        mu = [e.exp() for e in eta]
        a, b = [[ZERO] * m for _ in range(m)], [ZERO] * m
        for i in range(n):
            z = eta[i] - off[i] + (y[i] - mu[i]) / mu[i]
            for r, vr in rows[i]:
                t = w[i] * mu[i] * vr
                b[r] += t * z
                for c, vc in rows[i]:
                    a[r][c] += t * vc
        beta = solve(a, b)
        new, now, halved = [off[i] + sum(v * beta[j] for j, v in rows[i]) for i in range(n)], deviance(eta), 0
        most, size = now + abs(now) * Decimal(10) ** -(digits - 10), max(abs(a - b) for a, b in zip(new, eta))
        if size > longest:
            new, halved = [b + (a - b) * longest / size for a, b in zip(new, eta)], 1
        while halved < 60 and not deviance(new) <= most:
            new, halved = [(a + b) / 2 for a, b in zip(new, eta)], halved + 1
        step, eta = max(abs(a - b) for a, b in zip(new, eta)), new
        if step < Decimal("1e-25") and not halved:
            break
    text = " ".join(f"{beta[place[j]]:.15g}" if j in place else "0" for j in range(k))
    if with_se:
        mu = [e.exp() for e in eta]
        a = [[ZERO] * m for _ in range(m)]
        for i in range(n):
            for r, vr in rows[i]:
                for c, vc in rows[i]:
                    a[r][c] += w[i] * mu[i] * vr * vc
        for j in range(k):
            se = ZERO
            if j in place:
                row = solve([r[:] for r in a], [Decimal(c == place[j]) for c in range(m)])
                se = sum((w[i] * (y[i] - mu[i]) * sum(v * row[c] for c, v in rows[i])) ** 2 for i in range(n))
            text += f" {(se * n / (n - 1)).sqrt():.10g}"
    return f"EXACT {pid} {it} {step:.2e} {text}", it < 300


for line in open(sys.argv[1]):
    for digits, longest in (60, Decimal("1e9")), (60, 1000), (1000, 1000):
        try:
            text, converged = fit(line, "spread" in sys.argv[2:], "se" in sys.argv[2:], digits, longest)
        except ArithmeticError as e:
            text, converged = f"FAILED {line.split(';', 1)[0]} {e!r:.80}", False
        if converged:
            break
    print(text, flush=True)
