#!/usr/bin/env python3
"""Judge the fits of harvest.py with an independent solver (numpy and scipy only, none of fixreg's code).

    python3 referee.py WORK [--jobs 10 --seconds 60] > report

For each model the referee works out the sample itself (missing values, singletons and, by linear programming, the
largest set of separated observations), fits the model by Newton steps on residualized data and computes the
standard errors from their formulas. It then compares fixreg's sample, coefficients and standard errors:

  OK       same sample; coefficients within 1e-6 of max(|b|, se), standard errors within 1e-5
  SAMPLE   the samples differ              COEF / SE   the sample agrees, an estimate does not
  OMIT     another choice of omitted regressors than the data support
  STOP     fixreg stopped although the referee has an answer (r(430): not converged)
  SEPKEPT  logit only: right, but N counts observations that regressors separate (fixlogit's default checks the
           groups of the fixed effects only; such observations do not change the estimates)
  EMPTY    both find nothing to estimate   UNJUDGED    the referee has no answer it trusts, with the reason
  VARIANT  shuffled rows, rescaled regressors or another code path give another answer than the main fit
"""

import argparse
import collections
import json
import os
import signal
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.optimize import linprog


class Unjudged(Exception):
    pass


class Unidentified(Exception):
    pass


def codes(d, term):
    """Group numbers of an absorbed term (a or a#b), and where it is not missing."""
    ok, key = np.ones(len(d), bool), []
    for v in term.split("#"):
        s = d[v]
        ok &= (s.notna() & (s != "")).to_numpy() if s.dtype == object else np.isfinite(s.to_numpy(float))
        key.append(pd.factorize(s)[0].astype(np.int64))
    k = key[0]
    for other in key[1:]:
        k = k * (other.max() + 2) + other
    return np.unique(k, return_inverse=True)[1], ok


def columns(g, slope):
    """The columns of a term with groups g and slopes (intercept, variables), or None, as an n x groups * b matrix,
    group by group: in each group the slopes net of the intercept and of the slopes before them, at most 1."""
    n, size = len(g), g.max() + 1
    full, xs = slope or (True, [])
    out = [np.ones(n)] if full else []
    for x in xs:
        z, all2 = x.copy(), np.bincount(g, x * x, size)
        for _ in range(3):
            for b in out:
                s = np.bincount(g, b * b, size)
                z = z - (np.bincount(g, b * z, size) / np.where(s > 0, s, 1))[g] * b
        z = np.where((np.bincount(g, z * z, size) <= 1e-26 * all2)[g], 0, z)
        top = np.zeros(size)
        np.maximum.at(top, g, np.abs(z))
        out.append(z / np.where(top > 0, top, 1)[g])
    b = len(out)
    return sp.csr_matrix((np.concatenate(out), (np.tile(np.arange(n), b), np.concatenate([g * b + k for k in range(b)]))), (n, size * b))


class Effects:
    """Weighted projection on the fixed effects: the largest one is eliminated, the rest solved for, repeatedly
    until the group means of the residuals vanish."""

    def __init__(self, groups, n, slopes=None):
        groups = [np.unique(g, return_inverse=True)[1] for g in groups] or [np.zeros(n, int)]
        terms = sorted(zip(groups, slopes or [None] * len(groups)), key=lambda t: -t[0].max())
        self.D = [columns(g, s) for g, s in terms]
        self.size, self.b = terms[0][0].max() + 1, self.D[0].shape[1] // (terms[0][0].max() + 1)
        self.rest = sp.hstack(self.D[1:]).tocsr() if len(groups) > 1 else None
        if self.rest is not None and self.rest.shape[1] > 6000:
            raise Unjudged("too many levels in the smaller fixed effects")

    def weights(self, w):
        self.w = w
        G = (self.D[0].T @ self.D[0].multiply(w[:, None]).tocsr()).tobsr((self.b, self.b))
        blocks = np.zeros((self.size, self.b, self.b))
        blocks[np.repeat(np.arange(self.size), np.diff(G.indptr))] = G.data
        unit = np.sqrt(np.einsum("kii->ki", blocks))
        unit = np.where(unit > 0, 1 / np.where(unit > 0, unit, 1), 0)
        blocks = np.linalg.pinv(blocks * unit[:, :, None] * unit[:, None, :], rcond=1e-13, hermitian=True) * unit[:, :, None] * unit[:, None, :]
        self.inv = sp.bsr_matrix((blocks, np.arange(self.size), np.arange(self.size + 1)), (self.D[0].shape[1],) * 2).tocsr()
        if self.rest is None:
            return
        WR = self.rest.multiply(w[:, None]).tocsr()
        C = (self.D[0].T @ WR).tocsr()
        gram = (self.rest.T @ WR).toarray()
        S = gram - (C.T @ (self.inv @ C)).toarray()
        self.diag = np.sqrt(np.where(np.diag(gram) > 0, np.diag(gram), 1))
        S = S / self.diag / self.diag[:, None]
        self.C, self.chol = C, sl.cho_factor(S + 1e-10 * np.eye(len(S)), check_finite=False)

    def once(self, V):
        WV = V * self.w[:, None]
        b1 = self.D[0].T @ WV
        if self.rest is None:
            return V - self.D[0] @ (self.inv @ b1)
        br = self.rest.T @ WV - self.C.T @ (self.inv @ b1)
        a = sl.cho_solve(self.chol, br / self.diag[:, None], check_finite=False) / self.diag[:, None]
        return V - self.D[0] @ (self.inv @ (b1 - self.C @ a)) - self.rest @ a

    def residual(self, V):
        size = np.sqrt((self.w[:, None] * V**2).sum(0)) + 1e-300
        for _ in range(60):
            new = self.once(V)
            step = np.sqrt((self.w[:, None] * (new - V) ** 2).sum(0)) / size
            V = new
            if step.max() < 1e-15:
                break
        else:
            if step.max() > 1e-12:
                raise Unjudged("the fixed effects are too weakly connected for the referee")
        return V


def drop_singletons(keep, groups):
    while True:
        n = keep.sum()
        for g in groups:
            keep = keep & (np.bincount(g[keep], minlength=g.max() + 1)[g] > 1)
        if keep.sum() == n:
            return keep


def separated(groups, slopes, X, sign, limit):
    """The largest set of rows with sign * z > 0 for a combination z of the columns that has sign * z >= 0
    everywhere; sign 0: z = 0 (an outcome inside its range)."""
    n = len(sign)
    if (sign != 0).sum() == 0:
        return np.zeros(n, bool)
    cols = [columns(g, s) for g, s in zip(groups, slopes)] or [sp.csr_matrix(np.ones((n, 1)))]
    Z = X - X.mean(0) if X.shape[1] and (not groups or any(s is None or s[0] for s in slopes)) else X
    scale = np.abs(Z).max(0) if Z.shape[1] else np.ones(0)
    if Z.shape[1]:
        cols.append(sp.csr_matrix(Z / np.where(scale > 0, scale, 1)))
    A = sp.hstack(cols).tocsr()
    A = A[:, np.asarray(np.abs(A).sum(0)).ravel() > 0]
    inside, edge = np.flatnonzero(sign == 0), np.flatnonzero(sign != 0)
    m, e = A.shape[1], len(edge)
    # maximize sum(s), 0 <= s <= 1, s <= sign * z
    Aub = sp.hstack([-sp.diags(sign[edge].astype(float)) @ A[edge], sp.eye(e)]).tocsr()
    Aeq = sp.hstack([A[inside], sp.csr_matrix((len(inside), e))]).tocsr()
    r = linprog(np.r_[np.zeros(m), -np.ones(e)], Aub, np.zeros(e), Aeq if len(inside) else None, np.zeros(len(inside)) if len(inside) else None,
                [(None, None)] * m + [(0, 1)] * e, method="highs", options={"time_limit": limit, "primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
    if r.status != 0:
        raise Unjudged(f"linear program: status {r.status}")
    s = r.x[m:]
    if ((s > 1e-6) & (s < 1 - 1e-6)).any():
        raise Unjudged("linear program: not settled in double precision")
    out = np.zeros(n, bool)
    out[edge] = s > 0.5
    return out


def pinned(groups, slopes, X, sign):
    """The rows whose z is 0 in exact arithmetic for every combination z of the columns that is 0 on the rows with sign 0.
    The linear program cannot tell a small z from none."""
    first, places = 0, []
    for g, s in zip(groups, slopes):
        full, xs = s or (True, [])
        places.append((g, first, ([np.ones(len(g))] if full else []) + xs))
        first += (g.max() + 1) * len(places[-1][2])
    if not places:
        places, first = [(np.zeros(len(sign), int), 0, [np.ones(len(sign))])], 1

    def left(i):
        """Row i net of the pivot rows, as {column: value}."""
        row = {f + int(g[i]) * len(xs) + k: Fraction(float(x[i])) for g, f, xs in places for k, x in enumerate(xs) if x[i]}
        row.update({first + k: Fraction(float(v)) for k, v in enumerate(X[i]) if v})
        while (c := min(row.keys() & pivots.keys(), default=None)) is not None:
            size = row[c]
            for k, v in pivots[c].items():
                row[k] = row.get(k, 0) - size * v
                if not row[k]:
                    del row[k]
        return row

    pivots = {}
    for i in np.flatnonzero(sign == 0):
        if row := left(i):
            c = min(row)
            pivots[c] = {k: v / row[c] for k, v in row.items()}
    return np.array([s == 0 or not left(i) for i, s in enumerate(sign)])


def solve(R, X, z, w):
    """Weighted least squares of z on X given the fixed effects: b, residuals, residualized X, inverse of X'WX."""
    V = R.residual(np.c_[z, X])
    zt, Xt = V[:, 0], V[:, 1:]
    if not Xt.shape[1]:
        return np.zeros(0), zt, Xt, np.zeros((0, 0))
    s = np.sqrt((w[:, None] * Xt**2).sum(0))
    q, r = np.linalg.qr(np.sqrt(w)[:, None] * Xt / s)
    if np.abs(np.diag(r)).min() < 1e-7:
        raise Unjudged("regressors too close to collinear for the referee")
    b = sl.solve_triangular(r, q.T @ (np.sqrt(w) * zt))
    ri = sl.solve_triangular(r, np.eye(len(r)))
    return b / s, zt - Xt / s @ b, Xt, ri @ ri.T / s / s[:, None]


def newton(kind, y, X, w, R):
    ybar = np.average(y, weights=w)
    mu = (y + ybar) / 2
    eta = np.log(mu) if kind == "ppml" else np.log(mu / (1 - mu))

    def parts(eta):
        if kind == "ppml":
            mu = np.exp(eta)
            return mu, mu, 2 * np.sum(w * (mu - y * eta))
        mu = 1 / (1 + np.exp(-eta))
        return mu, mu * (1 - mu), 2 * np.sum(w * (np.logaddexp(0, eta) - y * eta))

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        mu, v, dev = parts(eta)
        for it in range(200):
            if v.min() < 1e-250 or not np.isfinite(dev):
                raise Unjudged("fitted means below double precision")
            R.weights(w * v)
            b, e, Xt, inv = solve(R, X, eta + (y - mu) / v, w * v)
            step = (y - mu) / v - e
            f = min(1.0, 20 / np.abs(step).max()) if np.abs(step).max() > 0 else 1.0
            for _ in range(60):
                new = eta + f * step
                mu2, v2, dev2 = parts(new)
                if it == 0 or dev2 <= dev + 1e-9 * abs(dev):  # the start is not a point of the model
                    break
                f /= 2
            size, eta, mu, v, dev = np.abs(step).max(), new, mu2, v2, dev2
            if size < 1e-9:
                R.weights(w * v)
                b, e, Xt, inv = solve(R, X, eta + (y - mu) / v, w * v)
                return b, Xt * (w * (y - mu))[:, None], inv, np.abs(y - mu).max() < 1e-9 * y.max(), Xt
    raise Unjudged(f"the referee's own fit has not converged (last step {size:.1e})")


def hopeless(kind, y):
    """Whether there is no model for the outcome y."""
    return not len(y) or (not y.any() if kind == "ppml" else (y == y[0]).all())


def sizes(X, w, constant):
    """What the variation left by the fixed effects is compared with: that around the mean if the model has a constant,
    but no less than 0.01 of the values themselves. fixreg's cutoffs are 3e-5 of the former and 2e-7 of the values."""
    rw = np.sqrt(w)[:, None]
    raw = np.linalg.norm(X * rw, axis=0)
    return np.maximum(np.linalg.norm((X - np.average(X, axis=0, weights=w)) * rw, axis=0), 0.01 * raw) if constant and len(X) else raw


def independent(V, raw):
    """Orthonormal basis of the columns of V that are not combinations of the ones before; `raw`: their [`sizes`]
    before the fixed effects. The programs' cutoff is a share of 1e-9 of the variance."""
    q = np.zeros((len(V), 0))
    for v, size in zip(V.T, raw):
        rest = v - q @ (q.T @ v)
        rest -= q @ (q.T @ rest)
        share = min(np.linalg.norm(v) / size, np.linalg.norm(rest) / max(np.linalg.norm(v), 1e-300)) if size else 0.0
        if 3e-6 < share < 3e-4:
            raise Unjudged("instruments at the cutoff for collinearity")
        if share > 3e-5:
            q = np.c_[q, rest / np.linalg.norm(rest)]
    return q


def exact(yt, H, y, w):
    """Whether the regressors H explain the outcome y, net of the fixed effects yt: all others have coefficients of 0."""
    s = np.linalg.norm(H, axis=0)
    e = yt - H / s @ np.linalg.lstsq(H / s, yt, rcond=None)[0] if H.shape[1] else yt
    return np.linalg.norm(e) <= 1e-7 * np.linalg.norm((y - np.average(y, weights=w)) * np.sqrt(w)) + 1e-13 * np.linalg.norm(y * np.sqrt(w))


def still(q, yt, H):
    """Whether the outcome yt, net of the regressors H, is 0 wherever the regressor q is not: its coefficient is 0,
    and so is its robust standard error, which looks like an omitted regressor."""
    e = yt - H @ np.linalg.lstsq(H, yt, rcond=None)[0] if H.shape[1] else yt
    return np.linalg.norm(q * e) < 1e-9 * np.linalg.norm(q) * np.linalg.norm(e)


def judge(d, m, j, res, seconds):
    kind = m["kind"]
    allx = m["x"] + m.get("endog", []) + m.get("inst", [])
    y = d[f"_y{j}"].to_numpy(float)
    X = np.column_stack([d[v].to_numpy(float) for v in allx]) if allx else np.zeros((len(d), 0))
    keep = (d[f"_k{j}"].to_numpy() == 1) & np.isfinite(y) & np.isfinite(X).all(1)
    groups, slopes = [], [None] * len(m["fe"])
    for t in m["fe"]:
        g, ok = codes(d, t)
        groups.append(g)
        keep &= ok
    if m.get("slope"):
        q, v, full = m["slope"]
        slopes[q] = (full, [d[v].to_numpy(float) for v in v])
        keep &= np.isfinite(slopes[q][1]).all(0)
    at = lambda i: [s and (s[0], [x[i] for x in s[1]]) for s in slopes]
    w = np.ones(len(d))
    if m.get("w"):
        w = d[m["w"]].to_numpy(float)
        keep &= np.isfinite(w) & (w > 0)
    cl = None
    if m.get("cl"):
        cl, ok = codes(d, m["cl"])
        keep &= ok
    if kind == "logit":
        y = np.where(np.isfinite(y), (y != 0) * 1.0, y)
    if groups:
        keep = drop_singletons(keep, groups)
    rc, n, sep, complete, dfr, est = res
    empty = hopeless(kind, y[keep])
    note, state, more = "", "OK", None
    if kind in ("ppml", "logit") and not empty:
        lo, hi = 0.0, 1.0 if kind == "logit" else np.inf
        found, more = 0, np.zeros(len(d), bool)
        # Dropping singletons can take the last positive outcome of a group away: until nothing changes.
        while not hopeless(kind, y[keep]):
            idx, more_before = np.flatnonzero(keep), more.any()
            sign = np.where(y[idx] == lo, -1, np.where(y[idx] == hi, 1, 0))
            # a group without variation in the outcome first: this shrinks the program
            drop = np.zeros(len(idx), bool)
            while groups:
                before = drop.sum()
                for g, s in zip(groups, slopes):
                    if s and not s[0]:
                        continue
                    gi = np.unique(g[idx], return_inverse=True)[1]
                    for s in (-1, 1):
                        full = np.bincount(gi[~drop], sign[~drop] != s, gi.max() + 1) == 0
                        drop |= full[gi]
                if drop.sum() == before:
                    break
            rest = idx[~drop]
            if more_before:  # gone because of the rows separated by regressors
                more[idx[drop]] = True
            if not hopeless(kind, y[rest]):
                sub = [np.unique(g[rest], return_inverse=True)[1] for g in groups]
                sep = separated(sub, at(rest), X[rest], sign[~drop], seconds)
                if sep.any() and not rc and (sep & (d[f"_s{j}"].to_numpy()[rest] == 1)).any():
                    sep &= ~pinned(sub, at(rest), X[rest], sign[~drop])
                found += int(sep.sum())
                more[rest[sep]] = True
                rest = rest[~sep]
            keep = np.zeros(len(d), bool)
            keep[rest] = True
            if groups:
                keep = drop_singletons(keep, groups)
                if more.any():  # singletons once the separated rows are gone
                    more[rest] |= ~keep[rest]
            if keep.sum() == len(idx):
                break
        note = f"{found} separated by regressors" if found else ""
        empty = hopeless(kind, y[keep])
    nref = int(keep.sum())
    if rc:
        if empty or nref < 3 or rc in (481,):
            return "EMPTY", f"r({rc})", {}
        if rc in (2000, 2001) and nref < 3 + X.shape[1]:
            return "EMPTY", f"r({rc})", {}
    if empty and kind in ("ols", "iv") and n == nref > 0:  # a constant outcome: nothing to explain
        return ("COEF" if any(b for v, (b, _) in (est.items() if kind == "iv" else zip(allx, est))) else "OK"), f"N {n} constant outcome", {}
    if empty:
        return "SAMPLE", f"fixreg has {n} observations, the referee none", {}
    if not rc:
        mine = d[f"_s{j}"].to_numpy() == 1
        extra, lost = int((mine & ~keep).sum()), int((keep & ~mine).sum())
        if kind == "logit" and extra and not lost and more is not None and (more[mine & ~keep]).all():
            state = "SEPKEPT"
        elif extra or lost:
            return "SAMPLE", f"N {n}, referee {nref}: {extra} kept in error, {lost} dropped in error; {note} complete={complete}", {}
        omitted = [v for v, (b, s) in zip(allx, est) if b == 0 and s == 0] if kind != "iv" else [v for v in allx if v in est and est[v] == (0, 0)]
    else:
        omitted = []
    y, X, w, cl = y[keep], X[keep], w[keep], None if cl is None else np.unique(cl[keep], return_inverse=True)[1]
    R = Effects([g[keep] for g in groups], len(y), at(keep))
    size = sizes(X, w, not groups or any(s is None or s[0] for s in slopes))
    if rc:  # the regressors that the data support, in order
        R.weights(w)
        Q = R.residual(X) * np.sqrt(w)[:, None]
        have = []
        for i, v in enumerate(allx):
            q = Q[:, i] - (Q[:, have] @ np.linalg.lstsq(Q[:, have], Q[:, i], rcond=None)[0] if have else 0)
            if np.linalg.norm(q) > 3e-5 * size[i]:
                have.append(i)
        omitted = [v for i, v in enumerate(allx) if i not in have]
    use = [i for i, v in enumerate(allx) if v not in omitted]
    if kind == "iv":
        ex, en, zz = ([i for i in use if allx[i] in m.get(k, [])] for k in ("x", "endog", "inst"))
        zz = [i for i, v in enumerate(allx) if v in m["inst"]]
        R.weights(w)
        V = R.residual(np.c_[y, X[:, ex + en + zz]]) * np.sqrt(w)[:, None]
        yt, E, D, Z = V[:, 0], V[:, 1 : 1 + len(ex)], V[:, 1 + len(ex) : 1 + len(ex) + len(en)], V[:, 1 + len(ex) + len(en) :]
        q = independent(np.c_[E, Z], size[ex + zz])
        if D.shape[1] and (np.linalg.norm(q.T @ D, axis=0) < 1e-12 * np.linalg.norm(D, axis=0)).any():
            raise Unidentified("the instruments have no correlation with the endogenous regressor")
        H = np.c_[D, E]
        for v in omitted:  # an omitted regressor must be a combination of the others, or without instruments
            i = allx.index(v)
            o = R.residual(X[:, [i]])[:, 0] * np.sqrt(w)
            if v in m["endog"]:
                o = q @ (q.T @ o)
            if H.shape[1]:
                o = o - H / np.linalg.norm(H, axis=0) @ np.linalg.lstsq(H / np.linalg.norm(H, axis=0), o, rcond=None)[0]
            left = np.linalg.norm(o) / max(size[i], 1e-300)
            if left > 1e-4 and not exact(yt, H, y, w):
                return "OMIT", f"{v} is omitted, but {left:.1e} of it is not explained by the others", {}
        if not H.shape[1]:
            return state, "no regressor left", {}
        s = np.linalg.norm(H, axis=0)
        P = q @ (q.T @ (H / s))
        r = np.linalg.qr(P, mode="r")
        if np.abs(np.diag(r)).min() < 1e-6:
            raise Unjudged("weak or collinear instruments")
        inv = np.linalg.inv(r.T @ r)
        b = inv @ (P.T @ yt) / s
        e = yt - H @ b
        order, score, inv = en + ex, P * s * e[:, None], inv / s / s[:, None]
        homo = np.sum(e**2) * inv
        perfect, Xt = np.linalg.norm(e) < 1e-7 * np.linalg.norm(y * np.sqrt(w)), H
    else:
        R.weights(w)
        if omitted and not (kind == "ols" and np.std(R.residual(y[:, None])) < 3e-5 * np.std(y)):  # an omitted regressor must be a combination of the others
            V = R.residual(X) * np.sqrt(w)[:, None]
            for v in omitted:
                i = allx.index(v)
                if np.std(X[:, i]) < np.finfo(float).eps:  # reghdfe's rule: nothing but rounding, 1e-17 for a 0
                    continue
                q = V[:, i]
                if use:
                    U = V[:, use] / np.linalg.norm(V[:, use], axis=0)
                    q = V[:, i] - U @ np.linalg.lstsq(U, V[:, i], rcond=None)[0]
                share = np.linalg.norm(q) / max(size[i], 1e-300)
                z = np.log(y) if kind == "ppml" and y.min() > 0 else y
                if (kind == "ols" or z is not y) and still(q, R.residual(z[:, None])[:, 0] * np.sqrt(w), V[:, use]):
                    continue
                if share > 1e-4 and not exact(R.residual(z[:, None])[:, 0] * np.sqrt(w), V[:, use], z, w):
                    return "OMIT", f"{v} is omitted, but {share:.1e} of it is not explained by the others", {}
        order = use
        if kind == "ols" and np.std(R.residual(y[:, None])) < 3e-5 * np.std(y):
            zero = max((abs(b) for b, _ in est), default=0) == 0 or not omitted
            return ("OK" if zero else "COEF"), "the fixed effects explain the outcome", {}
        if kind == "ols":
            b, e, Xt, inv = solve(R, X[:, use], y, w)
            score, homo = Xt * (w * e)[:, None], np.sum(w * e**2) * inv
            perfect = np.linalg.norm(e) < 1e-7 * np.linalg.norm(y)
        else:
            b, score, inv, perfect, Xt = newton(kind, y, X[:, use], w, R)
            homo = inv
    if rc:
        return "STOP", f"r({rc}), but the referee has N {nref}, b {' '.join(f'{v:.6g}' for v in b)}; {note}", {}
    N = len(y)
    if not len(b):
        return state, note, {"n": N, "db": 0.0, "ds": 0.0}
    if kind == "ppml" or cl is not None or m.get("rob"):
        S = score if cl is None else np.array([np.bincount(cl, score[:, i]) for i in range(score.shape[1])]).T
        V = inv @ (S.T @ S) @ inv
        G = len(S)
        V = V * (G / (G - 1) if G > 1 else 1)
    else:
        V = homo
    se = np.sqrt(np.maximum(np.diag(V), 0))
    get = (lambda i: est[allx[i]]) if kind == "iv" else (lambda i: est[i])
    bf, sf = np.array([get(i)[0] for i in order]), np.array([get(i)[1] for i in order])
    if cl is not None and G <= len(b) + 1:  # hardly more clusters than regressors: a singular variance
        se = np.where(sf > 0, se, 0)
    # The smallest coefficient that matters: 1e-6 of the outcome's (linear predictor's) scale. An exact fit has
    # coefficients and standard errors of 0 up to rounding.
    unit = 1e-6 * (np.std(y) if kind in ("ols", "iv") else 1.0) / np.sqrt((X[:, order] ** 2).mean(0))
    if perfect:
        unit = 1e-6 * (np.std(y) if kind in ("ols", "iv") else 1.0) / np.maximum(np.sqrt((Xt**2).mean(0)), 1e-300)
    big = se > unit * 1e-3
    if kind != "ppml" and big.any():  # small-sample factors differ by convention; they are the same for every regressor
        se = se * np.median(sf[big] / se[big])
    db = float((np.abs(b - bf) / np.maximum(np.maximum(np.abs(b), se), unit)).max())
    ds = float((np.abs(se - sf) / np.maximum(se, unit)).max())
    info = {"n": N, "db": db, "ds": ds, "unit": list(unit), "order": [allx[i] for i in order]}
    text = f"N {N} db {db:.1e} dse {ds:.1e} {note}" + ("" if complete != "0" else " complete=0")
    return ("COEF" if db > 1e-6 else "SE" if ds > 1e-5 else state), text, info


def read(path):
    out = {}
    if not path.is_file():
        return out
    for line in path.read_text().split("\n")[:-1]:  # the last line is empty, or cut off when Stata was stopped
        f = line.split()
        key = (int(f[1]), f[2])
        if f[0] == "R":
            out[key] = [int(f[3]), f[4], f[5], f[6], f[7], []]
        else:
            value = [float(v) if re.match(r"[-+]?[0-9]", v) else np.nan for v in (line.split(None, 4)[4].split() + [".", "."])[:2]]
            out[key][5].append((f[3], *value))
    if out and "\n@@ done" not in path.with_suffix(".log").read_text(errors="replace"):
        out.popitem()  # perhaps without some of its coefficients
    return out


class Late(Exception):
    pass


def late(*_):
    raise Late


def dataset(args):
    plan, work, seconds = args
    warnings.simplefilter("ignore")
    signal.signal(signal.SIGALRM, late)
    folder = Path(work, f"d{plan['id']:04d}")
    fits, rows = read(folder / "fix.txt"), []
    other = {a: read(folder / f"{a}.txt") for a in ("fix0", "fix1")}
    try:
        d = pd.read_stata(folder / "used.dta", convert_categoricals=False, convert_dates=False)
    except Exception as e:
        return [(plan["id"], j, m, "UNJUDGED", f"no data: {type(e).__name__}", {}) for j, m in enumerate(plan["models"])]
    for j, m in enumerate(plan["models"]):
        f = fits.get((j, "main"))
        if f is None:
            rows.append((plan["id"], j, m, "UNJUDGED", "Stata did not get to this model", {}))
            continue
        named = [e for e in f[5] if e[0] != "_cons"]
        if m["kind"] == "iv":
            est = {re.sub(r"^\d*[bo]*\.", "", v): (b, s) for v, b, s in named}
        else:
            est = [(b, s) for _, b, s in named]
        try:
            signal.alarm(4 * seconds)
            state, text, info = judge(d, m, j, (f[0], f[1], f[2], f[3], f[4], est), seconds)
        except Unidentified as e:  # rounding errors make the estimates: nothing to compare
            rows.append((plan["id"], j, m, "UNJUDGED", f"r({f[0]}) {e}", {}))
            continue
        except Unjudged as e:
            state, text, info = "UNJUDGED", f"r({f[0]}) {e}", {}
        except Late:
            state, text, info = "UNJUDGED", f"r({f[0]}) out of time", {}
        except (np.linalg.LinAlgError, sl.LinAlgError, MemoryError, ValueError, KeyError, IndexError) as e:
            state, text, info = "UNJUDGED", f"r({f[0]}) {type(e).__name__}: {e}"[:160], {}
        finally:
            signal.alarm(0)
        rows.append((plan["id"], j, m, state, text, info))
        unit = dict(zip(info.pop("order", []), info.pop("unit", [])))
        factor = dict(zip([*m["x"], *m.get("endog", []), *m.get("inst", [])], [1024, 1 / 4096, 16, 1 / 64, 2, 1 / 8]))
        size = 1.0 if m["kind"] in ("ppml", "logit") else float(np.nanmax(np.abs(d[f"_y{j}"].to_numpy(float)), initial=0)) or 1.0
        for name, g in [(k, fits.get((j, k))) for k in ("shuf", "scal")] + [(a, other[a].get((j, "main"))) for a in other]:
            if g is None:
                continue
            if g[0] != f[0]:
                rows.append((plan["id"], j, m, "VARIANT", f"{name}: r({g[0]}), main r({f[0]})", {}))
            elif not f[0]:
                worst = 0.0
                if g[1] != f[1]:
                    rows.append((plan["id"], j, m, "VARIANT", f"{name}: N {g[1]}, main {f[1]}", {}))
                    continue
                for i, ((_, b, s), (_, bg, sg)) in enumerate(zip(f[5], g[5])):
                    v = re.sub(r"^\d*[bo]*\.", "", f[5][i][0])
                    if name == "scal" and v in factor:
                        bg, sg = bg * factor[v], sg * factor[v]
                    least = max(unit.get(v, 1e-6 * size), 1e-4 * abs(b) if max(s, sg) < 1e-9 * abs(b) else 0)  # an exact fit
                    worst = max(worst, abs(b - bg) / max(abs(b), s, least) / 1e-6, abs(s - sg) / max(s, sg, least) / 1e-5)
                if worst > 2:
                    rows.append((plan["id"], j, m, "VARIANT", f"{name}: {worst:.1f} times the stated accuracy from the main fit", {}))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--seconds", type=int, default=60)
    ap.add_argument("--only", type=int, nargs="*")
    a = ap.parse_args()
    plans = [json.loads(l) for l in open(Path(a.work, "plan.jsonl"))]
    plans = [p for p in plans if not a.only or p["id"] in a.only]
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex, open(Path(a.work, "judged.jsonl"), "w") as f:
        for part in as_completed([ex.submit(dataset, (p, a.work, a.seconds)) for p in plans]):
            rows += part.result()
            f.writelines(json.dumps(r) + "\n" for r in part.result())
            f.flush()
    rows.sort(key=lambda r: r[:2])
    states = collections.Counter((r[2]["kind"], r[3]) for r in rows)
    names = ["OK", "SEPKEPT", "EMPTY", "SAMPLE", "OMIT", "COEF", "SE", "STOP", "VARIANT", "UNJUDGED"]
    print(f"{'':8}" + "".join(f"{s:>10}" for s in names))
    for kind in ("ppml", "logit", "ols", "iv"):
        print(f"{kind:8}" + "".join(f"{states[kind, s]:>10}" for s in names))
    ok = [r[5] for r in rows if r[3] in ("OK", "SEPKEPT") and r[5]]
    if ok:
        print(f"largest among OK: coefficients {max(o['db'] for o in ok):.1e}, standard errors {max(o['ds'] for o in ok):.1e}; {sum(o['n'] for o in ok):,} observations in all")
    for r in rows:
        if r[3] not in ("OK", "EMPTY", "SEPKEPT"):
            print(f"d{r[0]:04d} m{r[1]} {r[2]['kind']:5} {r[2]['how']:4} {r[3]:9} {r[4]}")
    return 1 if any(s in ("SAMPLE", "OMIT", "COEF", "SE", "VARIANT") for _, s in states) else 0


if __name__ == "__main__":
    sys.exit(main())
