//! Final check of a GLM fit, whatever solver produced it: that it is at the maximum of the
//! likelihood, and that the coefficients reported are those of that point.
//!
//! The log-likelihood is concave, so a point is the maximum when the first-order conditions hold:
//! the fitted means add up to the outcomes in every group of every fixed effect, and with every
//! regressor and slope as weights ([`total_gap`]). For the coefficients that is not enough: a
//! regressor that hardly varies within the fixed effects satisfies its condition to many digits
//! wherever its coefficient is. [`coef_gap`] therefore works out how far the coefficients are from
//! the maximum, and from those behind the linear predictor; and what the bound on low fitted means
//! ([`family::MU_MIN`]) does to their standard errors. An observation with a mean of next to 0 should tell
//! next to nothing about the coefficients, but at the bound it can with a regressor of 10 million.

use rayon::prelude::*;

use super::{GlmData, family};
use super::irls::{IrlsOut, TIGHTEST_INNER_TOL};
use crate::par::{self, CHUNK, Pool};
use crate::session::Term;
use crate::vcov::{self, INVSYM_TOL};

/// Largest relative difference between an actual and a fitted total ([`total_gap`]). Fits at the
/// maximum have gaps of at most 1e-7, mostly of 1e-15; a fit that had stopped too early, and was
/// wrong in the fourth digit, one of 8e-5.
pub(crate) const TOTAL_GAP: f64 = 1e-6;

/// Error allowed in a coefficient ([`coef_gap`]), relative to the larger of the coefficient and its
/// robust standard error, ...
pub(crate) const COEF_REL: f64 = 1e-6;
/// ... or by its effect on the linear predictor (per standard deviation of the regressor): what the
/// tolerances of the solvers leave of it.
const COEF_ETA: f64 = 1e-8;
/// Error allowed in a standard error, relative.
pub(crate) const SE_REL: f64 = 1e-5;
/// Rounds of level means taken off the fixed effects in [`coef_gap`].
const SWEEPS: usize = 20;
/// Rounding error of the fitted means, relative to them. Where a regressor matters only for observations
/// with next to no weight, that of the others is all that is left of its first-order condition.
const COEF_NOISE: f64 = 8.0 * f64::EPSILON;
/// Up to this many times the error allowed in a coefficient or a standard error, which nearly collinear
/// regressors can leave whatever the tolerance, a fit is reported with a warning: 1e-4 for both.
pub(crate) const COEF_WARN: f64 = 100.0;
pub(crate) const SE_WARN: f64 = 10.0;
/// How often a fit that has not passed the check goes on, at most and without getting closer.
pub(crate) const ROUNDS: usize = 20;
pub(crate) const STUCK: usize = 3;
/// The way left to the maximum, in Newton steps of the size of the next one: where fitted means go to 0,
/// each step is 1/e of the one before, and all of them together 1.6 times the first.
pub(crate) const COEF_LEFT: f64 = 2.0;

/// (actual total, fitted total, size); NaN counts as a gap.
fn gap([a, m, size]: [f64; 3]) -> f64 {
    if size == 0.0 { 0.0 } else { (a - m).abs() / size }
}

/// The larger of two gaps, NaN before all others.
pub(crate) fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

/// Sums of `f` over the rows of each of the `g` levels (`codes` by kept index, `order` the kept
/// index of each row).
fn level_sums<const C: usize>(order: &[u32], codes: &[u32], g: usize, f: impl Fn(usize) -> [f64; C] + Sync, pool: &Pool) -> Vec<[f64; C]> {
    let add = |s: &mut [[f64; C]], rows: std::ops::Range<usize>| {
        for i in rows {
            let v = f(i);
            let s = &mut s[codes[order[i] as usize] as usize];
            for (s, v) in s.iter_mut().zip(v) {
                *s += v;
            }
        }
    };
    let n = order.len();
    let parts = pool.threads().min(n / g.max(CHUNK)).min(16);
    let mut sums = vec![[0.0; C]; g];
    if parts <= 1 {
        add(&mut sums, 0..n);
        return sums;
    }
    let all: Vec<Vec<[f64; C]>> = pool.install(|| {
        (0..parts)
            .into_par_iter()
            .map(|p| {
                let mut s = vec![[0.0; C]; g];
                add(&mut s, p * n / parts..(p + 1) * n / parts);
                s
            })
            .collect()
    });
    for part in all {
        for (s, p) in sums.iter_mut().zip(part) {
            for (s, p) in s.iter_mut().zip(p) {
                *s += p;
            }
        }
    }
    sums
}

/// The largest relative difference between the actual and the fitted total (weighted sums of y and
/// of the means `mu`, or of the true ones at `eta` where those are at a bound): of the levels of the
/// fixed effects, or the sample where a constant takes their place, and of the regressors and slopes
/// (sums of y times and mu times them, relative to those of the absolute values). Levels in which
/// every outcome is 0, or every one 1 in a logit, have no maximum and do not count, nor do the `excluded`
/// regressors, which are not in the model.
#[allow(clippy::too_many_arguments)]
pub(crate) fn total_gap(d: &GlmData, mu: &[f64], eta: &[f64], excluded: &[bool], terms: &[Term], order: &[u32], constant: bool, pool: &Pool) -> f64 {
    let (n, k) = (d.n, d.k);
    let logit = d.family == super::Family::Logit;
    let w = |i: usize| d.tw.as_deref().map_or(1.0, |t| t[i]);
    // [actual, fitted, what the actual lacks to its largest possible total]
    let total = |s: &[f64; 3]| if s[0] > 0.0 && s[2] > 0.0 { gap([s[0], s[1], s[0] + s[1]]) } else { 0.0 };
    let sums = |i: usize| {
        let a = w(i) * d.y[i];
        [a, a - w(i) * family::residual(d.family, d.y[i], mu[i], eta[i]), if logit { w(i) - a } else { 1.0 }]
    };
    let parts = par::map_chunks(pool, n, CHUNK, |_, range| {
        let (mut s, mut all) = (vec![[0.0f64; 3]; k], [0.0f64; 3]);
        for i in range {
            let v = sums(i);
            for (s, &x) in s.iter_mut().zip(&d.x[i * k..(i + 1) * k]) {
                *s = [s[0] + v[0] * x, s[1] + v[1] * x, s[2] + (v[0] + v[1]) * x.abs()];
            }
            all = std::array::from_fn(|c| all[c] + v[c]);
        }
        s.push(all);
        s
    });
    let sum = |j: usize| parts.iter().fold([0.0; 3], |t: [f64; 3], p| std::array::from_fn(|c| t[c] + p[j][c]));
    let mut top = (0..k).filter(|&j| excluded.get(j) != Some(&true)).map(|j| gap(sum(j))).fold(0.0, worst);
    if constant && terms.is_empty() {
        top = worst(top, total(&sum(k)));
    }
    for t in terms {
        if t.intercept {
            top = level_sums(order, &t.codes, t.g, sums, pool).iter().map(total).fold(top, worst);
        }
        for x in &t.slopes {
            let f = |i: usize| {
                let ([a, m, _], x) = (sums(i), x[order[i] as usize]);
                [a * x, m * x, (a + m) * x.abs(), a * x.abs()]
            };
            top = level_sums(order, &t.codes, t.g, f, pool).iter().filter(|s| s[3] != 0.0).map(|s| gap([s[0], s[1], s[2]])).fold(top, worst);
        }
    }
    top
}

/// The robust variance of coefficient `a`: row a of `inv` times `meat` times that row.
fn robust_var(inv: &[f64], q: usize, a: usize, meat: impl Fn(usize, usize) -> f64) -> f64 {
    let row = &inv[a * q..(a + 1) * q];
    let v: f64 = row.iter().enumerate().map(|(b, u)| u * row.iter().enumerate().map(|(c, v)| v * meat(b, c)).sum::<f64>()).sum();
    v.max(0.0)
}

/// Relative errors of the robust standard errors for those of X~ in single rows ([`vcov::rows_error`]).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RowsError {
    /// Rounding of the values that X~ is left of, once.
    rounding: f64,
    /// The tolerance of the solver.
    tol: f64,
}

/// What the solver adds to the rounding of a row, in units of that one.
const SOLVER_ROUNDING: f64 = 64.0;

impl RowsError {
    /// `inv` is that of the cross products `g` at weights scaled by `scale`, `sumw` the sum of these weights and
    /// `scores` that of the squared scores at them; `tol` is the tolerance of X~, and `x` the regressors.
    #[allow(clippy::too_many_arguments)]
    fn new(inv: &[f64], g: impl Fn(usize) -> f64, sumw: f64, scores: f64, tol: f64, ends: &[[f64; 2]], ses: impl Fn(usize) -> f64) -> Self {
        let k = ends.len();
        let largest = |l: usize| ends[l][0].abs().max(ends[l][1].abs());
        RowsError {
            rounding: vcov::rows_error(inv, k, scores, |l| f64::EPSILON * largest(l), &ses),
            tol: vcov::rows_error(inv, k, scores, |l| tol * (g(l) / sumw).max(0.0).sqrt(), &ses),
        }
    }

    /// For the working residuals `e` of a fit with its rows.
    pub(crate) fn of(d: &GlmData, out: &IrlsOut, e: &[f64], g: &[f64], inv: &[f64], scale: f64, tol: f64, pool: &Pool) -> Self {
        let (n, k) = (d.n, d.k);
        if k == 0 || out.w.len() != n {
            return RowsError::default();
        }
        let q = k + 1;
        let meat = vcov::robust_meat(n, q, pool, |i, a| {
            a[..k].copy_from_slice(&out.block[i * q + 1..(i + 1) * q]);
            a[k] = 1.0;
            (e[i] * out.w[i] * scale).powi(2)
        });
        let sumw = scale * par::sum_chunks(pool, n, CHUNK, 1, |range, acc| acc[0] += out.w[range].iter().sum::<f64>())[0];
        let ses = |a: usize| robust_var(inv, k, a, |b, c| meat[b * q + c]).sqrt();
        Self::new(inv, |l| g[l * k + l], sumw, meat[k * q + k], tol, &vcov::ends(&d.x, k, pool), ses)
    }

    /// The tolerance to take the fixed effects out of X~ once more, if its errors may matter. `tol` is the one it has
    /// (0: it is exact but for rounding).
    pub(crate) fn again(self, tol: f64) -> Option<f64> {
        let wanted = || if self.tol > 0.0 { (0.1 * SE_REL / self.tol).min(1.0) * tol } else { 1e-12 };
        (SOLVER_ROUNDING * self.rounding + self.tol > SE_REL).then(|| wanted().max(TIGHTEST_INNER_TOL))
    }

    /// What is left after that.
    pub(crate) fn left(self) -> f64 {
        self.rounding + self.tol
    }
}

/// Whether [`coef_gap`] needs X~ itself, not only its cross products: to tell a true `drift` from that of
/// an inexact X~, or for the true means of the `floored` observations, whose fitted ones are at the bound
/// `MU_MIN`. They change X~'(y - mu) by X~'v with v up to `MU_MIN`, and the coefficients by at most
/// `(inv v'W^-1 v)^1/2`; and with values x~ in X~ the cross products by up to `MU_MIN` x~'x~ each. `inv` is
/// that of the cross products `g` at weights scaled by `scale`, which then add up to `sumw`; `meat` and the sum of the
/// squared `scores` are unscaled; `x` are the regressors. Errors of X~, to the tolerance `tol`, that may show in the
/// standard errors ([`RowsError`]) call for the rows, too.
#[allow(clippy::too_many_arguments)]
pub(crate) fn needs_rows(g: &[f64], inv: &[f64], meat: &[f64], scores: f64, drift: &[f64], floored: usize, beta: &[f64], scale: f64, sumw: f64, tol: f64, x: &[f64], pool: &Pool) -> bool {
    let k = beta.len();
    let var = |a: usize| scale * scale * robust_var(inv, k, a, |b, c| meat[b * k + c]);
    let far = (0..k).any(|a| {
        let moved = scale * inv[a * k..(a + 1) * k].iter().zip(drift).map(|(v, d)| v * d).sum::<f64>().abs();
        let raised = (scale * inv[a * k + a] * floored as f64 * family::MU_MIN).sqrt();
        moved.max(raised) > COEF_REL * beta[a].abs().max(var(a).sqrt())
    });
    if far {
        return true;
    }
    let ends = vcov::ends(x, k, pool);
    let error = RowsError::new(inv, |l| g[l * k + l], sumw, scale * scale * scores, tol, &ends, |a| var(a).sqrt());
    if error.again(tol).is_some() {
        return true;
    }
    if floored == 0 {
        return false;
    }
    // Net of the fixed effects a regressor varies hardly more than over the whole sample. With D the part
    // of the cross products G that the bound adds, and t = tr(G^-1 D), variances change by the shares
    // t and (t^2 G^-1[a,a] tr(G^-1 M) / V[a,a])^1/2 at most.
    let range: Vec<f64> = ends.iter().map(|[low, high]| high - low).collect();
    let pairs = |f: &dyn Fn(usize, usize) -> f64| (0..k * k).map(|p| f(p / k, p % k)).sum::<f64>();
    let share = floored as f64 * family::MU_MIN * pairs(&|a, b| (scale * inv[a * k + b]).abs() * range[a] * range[b]);
    let spread = pairs(&|a, b| scale * inv[a * k + b] * meat[a * k + b]).max(0.0);
    !(0..k).all(|a| share * (1.0 + (scale * inv[a * k + a] * spread / var(a)).sqrt()) <= SE_REL)
}

/// Result of [`coef_gap`]: how far the coefficients may be ...
pub(crate) struct CoefGap {
    /// ... from the maximum of the likelihood, from those behind the linear predictor, and from the best that
    /// rounding errors allow, each in units of the error allowed: at most 1 for a good fit.
    pub(crate) coef: [f64; 3],
    /// Largest relative error of a standard error for the bound on low fitted means and, with `ahead`, for
    /// the way left to the maximum.
    pub(crate) se: f64,
    /// The error allowed in each coefficient (without its standard error, if the fit is good without; but
    /// not for one whose observations still move, see [`moved`]), and those standard errors.
    pub(crate) allowed: Vec<f64>,
    pub(crate) ses: Vec<f64>,
    /// Which regressors of the fit are combinations of earlier ones at the weights of the last iteration.
    /// Nothing else is known if there is one: it has no coefficient, and those of the others are not
    /// the ones they have without it.
    pub(crate) collinear: Vec<bool>,
}

/// How far the coefficients of `out` and their standard errors may be from the true ones, at the linear
/// predictor `eta` and the fitted means `mu`. `robust`: they are not the classical ones. `ahead`: compares
/// the standard errors with those after the next Newton step (for regressors net at the current weights),
/// not only with those without the bound.
///
/// With X~ the regressors net of the fixed effects at the weights W of the last iteration, the next
/// Newton step would change the coefficients by `(X~'WX~)^-1 X~'(y - mu)`, at the true means `mu`; and
/// `(X~'WX~)^-1 X~'W(eta - offset - X beta)`, which is 0 for the coefficients behind `eta`, is their
/// difference from `beta`. Relative errors e of the means change X~'(y - mu) by up to about
/// e (X~'WX~ sum W)^1/2.
#[allow(clippy::too_many_arguments)]
pub(crate) fn coef_gap(d: &GlmData, out: &IrlsOut, mu: &[f64], eta: &[f64], terms: &[Term], order: &[u32], robust: bool, ahead: bool, pool: &Pool) -> CoefGap {
    let (n, k) = (d.n, d.k);
    if k == 0 {
        return CoefGap { coef: [0.0; 3], se: 0.0, allowed: Vec::new(), ses: Vec::new(), collinear: Vec::new() };
    }
    // The linear predictor besides the regressors: the fixed effects.
    let besides = |i: usize| {
        let xb: f64 = d.x[i * k..(i + 1) * k].iter().zip(&out.beta).map(|(x, b)| x * b).sum();
        eta[i] - d.off.as_deref().map_or(0.0, |o| o[i]) - xb
    };
    // What is left of the outcome of row i, with its weight; and its regressors net of the fixed effects.
    let left = |i: usize| d.tw.as_deref().map_or(1.0, |t| t[i]) * family::residual(d.family, d.y[i], mu[i], eta[i]);
    let net = |i: usize| &out.block[i * (1 + k) + 1..(i + 1) * (1 + k)];
    // The cross products of X~, the two vectors, the sum of the weights and the number of rows at a bound.
    let (mut g, mut score, mut drift, sumw, floored): (Vec<f64>, _, Vec<f64>, f64, bool) = if let Some(rs) = &out.robust_stats {
        let cw = n as f64 / rs.sumw;
        (rs.gxx.iter().map(|g| g / cw).collect(), rs.score.clone(), rs.drift.clone(), rs.sumw, false)
    } else if out.w.len() == n && out.block.len() == n * (1 + k) {
        let s = par::sum_chunks(pool, n, CHUNK, k * k + 2 * k + 2, |range, acc| {
            let (g, acc) = acc.split_at_mut(k * k);
            let (score, acc) = acc.split_at_mut(k);
            let (drift, sumw) = acc.split_at_mut(k);
            for i in range {
                let (xr, w) = (net(i), out.w[i]);
                vcov::add_outer_upper(g, xr, w, k);
                let (left, rest) = (left(i), w * besides(i));
                for (j, x) in xr.iter().enumerate() {
                    score[j] += left * x;
                    drift[j] += rest * x;
                }
                sumw[0] += w;
                sumw[1] += f64::from(u8::from(family::at_bound(d.family, mu[i])));
            }
        });
        let (g, v) = s.split_at(k * k);
        let mut g = g.to_vec();
        vcov::mirror_upper(&mut g, k);
        (g, v[..k].to_vec(), v[k..2 * k].to_vec(), v[2 * k], v[2 * k + 1] > 0.0)
    } else {
        return CoefGap { coef: [f64::NAN; 3], se: f64::NAN, allowed: vec![0.0; k], ses: vec![f64::NAN; k], collinear: vec![false; k] };
    };
    for j in (0..k).filter(|&j| out.excluded.get(j).copied().unwrap_or(false)) {
        for l in 0..k {
            (g[j * k + l], g[l * k + j]) = (0.0, 0.0);
        }
    }
    let (mut inv, dropped) = vcov::invsym(&g, k, INVSYM_TOL);
    let collinear: Vec<bool> = (0..k).map(|j| dropped[j] && !out.excluded.get(j).copied().unwrap_or(false)).collect();
    if collinear.contains(&true) {
        return CoefGap { coef: [f64::INFINITY; 3], se: f64::INFINITY, allowed: vec![0.0; k], ses: vec![f64::NAN; k], collinear };
    }
    let mut size: Vec<f64> = (0..k).map(|a| inv[a * k + a]).collect();
    // Nearly collinear regressors: all that follows is about the coefficients of an orthonormal basis,
    // except that the rows of `inv`, `size` (the diagonal of the inverse) and the results are those of the
    // regressors.
    let inflated = out.robust_stats.is_none() && vcov::inflation(&g, &inv, k, &[], 0.0) > vcov::INFLATED;
    let fill = |i: usize, a: &mut [f64]| {
        a.copy_from_slice(net(i));
        out.w[i]
    };
    let basis = if inflated { vcov::Basis::new(&g, k, &dropped, n, fill, pool) } else { None };
    if let Some(b) = &basis {
        g.clone_from(&b.cross);
        inv = b.rows(&b.inner);
        size = b.diagonal(&inv);
    }
    let row = |i: usize, a: &mut [f64]| {
        a.copy_from_slice(net(i));
        if let Some(b) = &basis {
            b.turn(a);
        }
    };
    let sums = |f: &(dyn Fn(usize) -> f64 + Sync)| {
        par::sum_chunks(pool, n, CHUNK, k, |range, acc| {
            let mut x = vec![0.0; k];
            for i in range {
                row(i, &mut x);
                let f = f(i);
                acc.iter_mut().zip(&x).for_each(|(a, x)| *a += f * x);
            }
        })
    };
    if basis.is_some() {
        (score, drift) = (sums(&left), sums(&|i| out.w[i] * besides(i)));
    }
    let solve = |a: usize, v: &[f64]| inv[a * k..(a + 1) * k].iter().zip(v).map(|(i, v)| i * v).sum::<f64>().abs();
    // An error of 0 is none, whatever is allowed.
    let part = |error: f64, allowed: f64| if error == 0.0 { 0.0 } else { error / allowed };
    let gaps = |drift: &[f64], allowed: &dyn Fn(usize) -> f64| {
        let mut top = [0.0f64; 3];
        for a in (0..k).filter(|&a| !dropped[a]) {
            let most = COEF_REL * out.beta[a].abs() + allowed(a);
            let errors = [solve(a, &score), solve(a, drift), COEF_NOISE * (size[a] * sumw).sqrt()];
            top = std::array::from_fn(|e| worst(top[e], part(errors[e], most)));
        }
        top
    };
    // Most fits are good to that many digits of the coefficients; what else is allowed takes a pass.
    let top = gaps(&drift, &|_| 0.0);
    if top.into_iter().fold(0.0, worst) <= 1.0 && out.unsettled == 0.0 && !floored && !ahead {
        return CoefGap { coef: top, se: 0.0, allowed: out.beta.iter().map(|b| COEF_REL * b.abs()).collect(), ses: Vec::new(), collinear };
    }
    // Not the classical standard errors: a regressor that matters only where the means are tiny has huge
    // ones, but small robust ones, and those are what is reported.
    let meat: Vec<f64> = if let Some(rs) = &out.robust_stats {
        rs.meat_net.clone()
    } else {
        vcov::robust_meat(n, k, pool, |i, a| {
            row(i, a);
            (out.w[i] * out.resid[i]).powi(2)
        })
    };
    let var = |a: usize| robust_var(&inv, k, a, |b, c| meat[b * k + c]);
    // The standard errors again, with the true weights and residuals of the rows at a bound (`ahead`: of all
    // rows, after the next step).
    let se = if floored || ahead {
        let inner = basis.as_ref().map_or(&inv, |b| &b.inner);
        let step: Vec<f64> = (0..k).map(|a| inner[a * k..(a + 1) * k].iter().zip(&score).map(|(i, s)| i * s).sum()).collect();
        let more = |f: &(dyn Fn(f64, usize) -> f64 + Sync)| {
            vcov::robust_meat(n, k, pool, |i, a| {
                if !ahead && !family::at_bound(d.family, mu[i]) {
                    return 0.0;
                }
                row(i, a);
                f(eta[i] + if ahead { a.iter().zip(&step).map(|(x, s)| x * s).sum() } else { 0.0 }, i)
            })
        };
        let weight = |i: usize| d.tw.as_deref().map_or(1.0, |t| t[i]);
        let more_g = more(&|eta, i| weight(i) * family::true_weight(d.family, eta) - out.w[i]);
        let more_m = more(&|eta, i| {
            let left = weight(i) * family::residual(d.family, d.y[i], family::mean(d.family, eta), eta);
            left.powi(2) - (out.w[i] * out.resid[i]).powi(2)
        });
        let g: Vec<f64> = g.iter().zip(&more_g).map(|(g, m)| g + m).collect();
        let (mut inv_true, lost) = vcov::invsym(&g, k, INVSYM_TOL);
        let mut size_true: Vec<f64> = (0..k).map(|a| inv_true[a * k + a]).collect();
        if let Some(b) = &basis {
            inv_true = b.rows(&inv_true);
            size_true = b.diagonal(&inv_true);
        }
        let ratio = |a: f64, b: f64| if a == b { 0.0 } else { ((a / b).sqrt() - 1.0).abs() };
        let change = |a: usize| {
            let var_true = robust_var(&inv_true, k, a, |b, c| meat[b * k + c] + more_m[b * k + c]);
            let classical = if robust { 0.0 } else { ratio(size[a], size_true[a]) };
            worst(ratio(var(a), var_true), classical)
        };
        if lost == dropped { (0..k).filter(|&a| !dropped[a]).map(change).fold(0.0, worst) } else { f64::INFINITY }
    } else {
        0.0
    };
    // Not the variation within the fixed effects, which can be next to nothing.
    let moments = |center: &[f64]| {
        par::sum_chunks(pool, n, CHUNK, 2 * k, |range, acc| {
            for i in range {
                for (j, (x, c)) in d.x[i * k..(i + 1) * k].iter().zip(center).enumerate() {
                    acc[j] += x - c;
                    acc[k + j] += (x - c) * (x - c);
                }
            }
        })
    };
    let mean: Vec<f64> = moments(&vec![0.0; k])[..k].iter().map(|s| s / n as f64).collect();
    let square = &moments(&mean)[k..];
    let allowed = |a: usize| {
        // A regressor that is a constant matters by its level.
        let (sd, level) = ((square[a] / n as f64).sqrt(), mean[a].abs());
        COEF_REL * (var(a).sqrt() - out.beta[a].abs()).max(0.0) + COEF_ETA / if sd > 1e-9 * level { sd } else { level }
    };
    let (mut errors, mut ses) = (vec![f64::INFINITY; k], vec![0.0; k]);
    for a in (0..k).filter(|&a| !dropped[a]) {
        (errors[a], ses[a]) = (COEF_REL * out.beta[a].abs() + allowed(a), var(a).sqrt());
    }
    let mut top = gaps(&drift, &allowed);
    if top[1] <= 1.0 || out.robust_stats.is_some() {
        return CoefGap { coef: top, se, allowed: errors, ses, collinear };
    }
    // X~ is net of the fixed effects only up to the solver's tolerance, and that times the size of the
    // fixed effects shows as drift. Without the means of the levels, which take nothing else away, there
    // is less and less of it.
    let mut rest: Vec<f64> = (0..n).map(besides).collect();
    for _ in 0..SWEEPS {
        for t in terms.iter().filter(|t| t.intercept) {
            let sums = level_sums(order, &t.codes, t.g, |i| [out.w[i] * rest[i], out.w[i]], pool);
            for (i, r) in rest.iter_mut().enumerate() {
                let [sum, w] = sums[t.codes[order[i] as usize] as usize];
                *r -= sum / w;
            }
        }
        drift = sums(&|i| out.w[i] * rest[i]);
        top = gaps(&drift, &allowed);
        if top[1] <= 1.0 {
            break;
        }
    }
    CoefGap { coef: top, se, allowed: errors, ses, collinear }
}

/// The largest change of a coefficient in units of the error `allowed`.
pub(crate) fn moved(new: &[f64], old: &[f64], allowed: &[f64]) -> f64 {
    new.iter().zip(old).zip(allowed).map(|((n, o), a)| if n == o { 0.0 } else { (n - o).abs() / a }).fold(0.0, worst)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::Family;
    use super::super::irls::RobustStats;
    use super::*;

    const N: usize = 600;

    /// A Poisson fit with two regressors, one with a mean of 1000, and one fixed effect, at the maximum.
    struct Fit {
        d: GlmData,
        term: Term,
        order: Vec<u32>,
        out: IrlsOut,
        eta: Vec<f64>,
    }

    fn fit() -> Fit {
        let mut state = 5u64;
        let mut unit = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) as f64 + 0.5) / (1u64 << 31) as f64
        };
        let codes: Vec<u32> = (0..N).map(|i| (i % 7) as u32).collect();
        let x: Vec<f64> = (0..N).flat_map(|_| [unit() - 0.5, 1000.0 + 3.0 * unit()]).collect();
        let y: Vec<f64> = (0..N).map(|i| (6.0 * unit() * (0.4 * (x[2 * i] + f64::from(codes[i]))).exp()).floor()).collect();
        let mut eta: Vec<f64> = y.iter().map(|y| (y + 1.0).ln()).collect();
        let net = |v: &mut dyn FnMut(usize) -> f64, w: &[f64]| -> Vec<f64> {
            let v: Vec<f64> = (0..N).map(v).collect();
            let mut s = [[0.0; 2]; 7];
            (0..N).for_each(|i| s[i % 7] = [s[i % 7][0] + w[i] * v[i], s[i % 7][1] + w[i]]);
            (0..N).map(|i| v[i] - s[i % 7][0] / s[i % 7][1]).collect()
        };
        let mut last = None;
        for _ in 0..30 {
            let w: Vec<f64> = eta.iter().map(|e| e.exp()).collect();
            let z: Vec<f64> = (0..N).map(|i| eta[i] + (y[i] - w[i]) / w[i]).collect();
            let (a, b, zn) = (net(&mut |i| x[2 * i], &w), net(&mut |i| x[2 * i + 1], &w), net(&mut |i| z[i], &w));
            let dot = |u: &[f64], v: &[f64]| (0..N).map(|i| w[i] * u[i] * v[i]).sum::<f64>();
            let (aa, ab, bb, az, bz) = (dot(&a, &a), dot(&a, &b), dot(&b, &b), dot(&a, &zn), dot(&b, &zn));
            let det = aa * bb - ab * ab;
            let beta = vec![(bb * az - ab * bz) / det, (aa * bz - ab * az) / det];
            let resid: Vec<f64> = (0..N).map(|i| zn[i] - a[i] * beta[0] - b[i] * beta[1]).collect();
            eta = (0..N).map(|i| z[i] - resid[i]).collect();
            let block: Vec<f64> = (0..N).flat_map(|i| [zn[i], a[i], b[i]]).collect();
            last = Some((block, w, beta, resid));
        }
        let (block, w, beta, resid) = last.unwrap();
        let out = IrlsOut {
            iter: 30,
            subiter: 30,
            deviance: 1.0,
            dev_trace: Vec::new(),
            block,
            w,
            beta,
            resid,
            coefs: None,
            robust_stats: None,
            separated: Vec::new(),
            n_sep: 0,
            tol_in: 1e-9,
            x_tol: 1e-9,
            converged: true,
            excluded: vec![false; 2],
            sep_candidates: Vec::new(),
            sep_verdict: None,
            sep_certified: true,
            fell: false,
            unsettled: 0.0,
            eps: 0.0,
        };
        let d = GlmData { family: Family::Poisson, n: N, y, k: 2, x, cols: vec![0, 1], sd_x: vec![1.0; 2], center: vec![0.0; 2], off: None, tw: None, pre_const_lny: None, raw: None };
        let term = Term { factors: vec![0], codes: Arc::new(codes), g: 7, intercept: true, slopes: Vec::new(), slope_vars: Vec::new(), save: false };
        Fit { d, term, order: (0..N as u32).collect(), out, eta }
    }

    impl Fit {
        fn gap(&self, pool: &Pool) -> [f64; 3] {
            let mu: Vec<f64> = self.eta.iter().map(|e| e.exp()).collect();
            coef_gap(&self.d, &self.out, &mu, &self.eta, std::slice::from_ref(&self.term), &self.order, true, false, pool).coef
        }

        /// The same fit as the lean path of the Newton solver returns it: sums, some of them scaled.
        fn lean(mut self) -> Fit {
            let (mut gxx, mut meat, mut score, mut drift) = (vec![0.0; 4], vec![0.0; 4], vec![0.0; 2], vec![0.0; 2]);
            let sumw: f64 = self.out.w.iter().sum();
            for i in 0..N {
                let (x, w) = (&self.out.block[3 * i + 1..3 * i + 3], self.out.w[i]);
                let rest = self.eta[i] - (0..2).map(|j| self.d.x[2 * i + j] * self.out.beta[j]).sum::<f64>();
                for a in 0..2 {
                    for b in 0..2 {
                        gxx[2 * a + b] += w * x[a] * x[b] * N as f64 / sumw;
                        meat[2 * a + b] += (w * self.out.resid[i]).powi(2) * x[a] * x[b];
                    }
                    score[a] += (self.d.y[i] - self.eta[i].exp()) * x[a];
                    drift[a] += w * rest * x[a];
                }
            }
            // `meat` with the constant is not what the check may use.
            let stats = RobustStats { sumw, xbar: vec![0.0, 1000.0], lin_mean: 0.0, ll0mu: 0.0, gxx, meat: vec![1e9; 9], rss: 0.0, ll: 0.0, ll_0: 0.0, meat_net: meat, score, drift };
            self.out.robust_stats = Some(stats);
            (self.out.block, self.out.w) = (Vec::new(), Vec::new());
            self
        }

        /// The robust standard error of coefficient `j` at the weights `w`, from its definition.
        fn se(&self, j: usize, w: &[f64]) -> f64 {
            let x = |i: usize, a: usize| self.out.block[3 * i + 1 + a];
            let sum = |f: &dyn Fn(usize) -> f64| (0..N).map(f).sum::<f64>();
            let (aa, ab, bb) = (sum(&|i| w[i] * x(i, 0) * x(i, 0)), sum(&|i| w[i] * x(i, 0) * x(i, 1)), sum(&|i| w[i] * x(i, 1) * x(i, 1)));
            let det = aa * bb - ab * ab;
            let row = if j == 0 { [bb / det, -ab / det] } else { [-ab / det, aa / det] };
            sum(&|i| (w[i] * self.out.resid[i] * (row[0] * x(i, 0) + row[1] * x(i, 1))).powi(2)).sqrt()
        }

        /// The error allowed in coefficient `j`, from its definition.
        fn allowed(&self, j: usize) -> f64 {
            let sum = |f: &dyn Fn(usize) -> f64| (0..N).map(f).sum::<f64>();
            let se = self.se(j, &self.out.w);
            let mean = sum(&|i| self.d.x[2 * i + j]) / N as f64;
            let sd = (sum(&|i| (self.d.x[2 * i + j] - mean).powi(2)) / N as f64).sqrt();
            1e-6 * se.max(self.out.beta[j].abs()) + 1e-8 / sd
        }
    }

    #[test]
    fn coefficient_gap_is_the_distance_from_the_maximum() {
        let pool = Pool::serial();
        for lean in [false, true] {
            let end = |f: Fit| if lean { f.lean() } else { f };
            assert!(end(fit()).gap(&pool).iter().all(|&g| g < 1e-2), "lean {lean}: {:?}", end(fit()).gap(&pool));
            for j in 0..2 {
                // The coefficients are not those behind the linear predictor.
                let mut f = fit();
                let most = f.allowed(j);
                f.out.beta[j] += 50.0 * most;
                let g = end(f).gap(&pool);
                assert!((g[1] - 50.0).abs() < 1.0 && g[0] < 1e-2, "lean {lean}, x{j}: {g:?}");
                // They are, but not at the maximum.
                let mut f = fit();
                f.out.beta[j] += 50.0 * most;
                for i in 0..N {
                    f.eta[i] += 50.0 * most * f.out.block[3 * i + 1 + j];
                }
                let g = end(f).gap(&pool);
                assert!((g[0] - 50.0).abs() < 1.0 && g[1] < 1e-2, "lean {lean}, x{j}: {g:?}");
            }
        }
    }

    /// A row whose fitted mean is raised to the bound, and whose first regressor is `x` there.
    fn floored(x: f64) -> (Fit, usize) {
        let mut f = fit();
        let i = (0..N).find(|&i| f.d.y[i] == 0.0).unwrap();
        (f.eta[i], f.out.w[i], f.out.resid[i]) = (-60.0, family::MU_MIN, -1.0);
        (f.out.block[3 * i + 1], f.d.x[2 * i]) = (x, x);
        (f, i)
    }

    #[test]
    fn standard_errors_that_depend_on_the_bound_are_found() {
        let pool = Pool::serial();
        for (x, off) in [(1.0, false), (1e6, true)] {
            let (mut f, i) = floored(x);
            let mu: Vec<f64> = f.eta.iter().map(|&e| family::mean(Family::Poisson, e)).collect();
            assert_eq!(mu[i], family::MU_MIN);
            let se = |f: &Fit| coef_gap(&f.d, &f.out, &mu, &f.eta, std::slice::from_ref(&f.term), &f.order, true, false, &pool).se;
            let mut w = f.out.w.clone();
            w[i] = f.eta[i].exp();
            let want = (0..2).map(|j| (f.se(j, &f.out.w) / f.se(j, &w) - 1.0).abs()).fold(0.0, f64::max);
            assert!((se(&f) - want).abs() < 1e-6 * want + 1e-14, "{} {want}", se(&f));
            assert_eq!(want > SE_REL, off, "{want}");
            // The lean path has to hand such a fit over, and only such a one.
            let lean = Fit { out: IrlsOut { block: f.out.block.clone(), w: f.out.w.clone(), beta: f.out.beta.clone(), resid: f.out.resid.clone(), ..fit().out }, ..fit() }.lean();
            let rs = lean.out.robust_stats.unwrap();
            let (inv, _) = vcov::invsym(&rs.gxx, 2, INVSYM_TOL);
            let scores = f.out.w.iter().zip(&f.out.resid).map(|(w, e)| (w * e).powi(2)).sum();
            let needs = |floored: usize| needs_rows(&rs.gxx, &inv, &rs.meat_net, scores, &[0.0; 2], floored, &f.out.beta, N as f64 / rs.sumw, N as f64, 1e-9, &f.d.x, &pool);
            assert!(!needs(0) && needs(1) == off, "x {x}");
            // At its true weight nothing depends on the bound.
            f.out.w[i] = w[i];
            assert!(se(&f) < 1e-12, "{}", se(&f));
        }
    }

    #[test]
    fn standard_errors_away_from_the_maximum_are_compared_with_those_there() {
        let pool = Pool::serial();
        let se = |f: &Fit| {
            let mu: Vec<f64> = f.eta.iter().map(|e| e.exp()).collect();
            coef_gap(&f.d, &f.out, &mu, &f.eta, std::slice::from_ref(&f.term), &f.order, true, true, &pool).se
        };
        let best = fit();
        assert!(se(&best) < 1e-9, "{}", se(&best));
        for j in 0..2 {
            let (mut f, by) = (fit(), 0.03 * best.se(j, &best.out.w));
            f.out.beta[j] += by;
            for i in 0..N {
                f.eta[i] += by * f.out.block[3 * i + 1 + j];
                f.out.w[i] = f.eta[i].exp();
                f.out.resid[i] = f.d.y[i] / f.out.w[i] - 1.0;
            }
            let want = (0..2).map(|a| (f.se(a, &f.out.w) / best.se(a, &best.out.w) - 1.0).abs()).fold(0.0, f64::max);
            assert!(want > SE_REL && (se(&f) / want - 1.0).abs() < 1e-2, "x{j}: {} {want}", se(&f));
        }
    }

    /// Regressors that are net of the fixed effects only up to a tolerance are not taken for drift.
    #[test]
    fn inexact_regressors_do_not_show_as_drift() {
        let pool = Pool::serial();
        let mut f = fit();
        for i in 0..N {
            f.out.block[3 * i + 1] += 1e-6 * f64::from(f.term.codes[i]);
        }
        let g = f.gap(&pool);
        assert!(g[1] < 1e-2, "{g:?}");
        f.out.beta[0] += 50.0 * f.allowed(0);
        assert!((f.gap(&pool)[1] - 50.0).abs() < 1.0);
        let g = f.lean().gap(&pool);
        assert!(g[1] > 60.0 || g[1] < 40.0, "the test has no inexact regressor: {g:?}");
    }

    #[test]
    fn total_gap_finds_the_level_that_is_off() {
        let pool = Pool::serial();
        let mut f = fit();
        let gap = |f: &Fit| {
            let mu: Vec<f64> = f.eta.iter().map(|e| e.exp()).collect();
            total_gap(&f.d, &mu, &f.eta, &[], std::slice::from_ref(&f.term), &f.order, true, &pool)
        };
        assert!(gap(&f) < 1e-12);
        for i in (3..N).step_by(7) {
            f.eta[i] += 1e-5;
        }
        // Half of the relative change: the gap is relative to the sum of both totals.
        assert!((gap(&f) - 5e-6).abs() < 1e-8, "{}", gap(&f));
    }
}
