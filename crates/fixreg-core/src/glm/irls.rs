//! IRLS loop shared by Poisson and logit (ppmlhdfe 2.3.3 `GLM::inner_irls`, ppmlhdfe.mata
//! l.559-853): inner-tolerance schedule, eps-history prediction, stopping rule, the `mu`
//! separation rule, warm starts through [`FeCoefs`] and (logit only) step halving.
//!
//! Deviations from the source, all confined to solver bookkeeping:
//! - ppmlhdfe accumulates the partialled-out working variable across iterations
//!   (`data[.,1] + z - z_last`); here a fresh copy of [z, X] is residualized every iteration with
//!   the previous FE coefficients as warm start. Both are the same projection.
//! - ppmlhdfe compares the realized accuracy of its MAP solver (`HDFE.accuracy`) with the target
//!   inner tolerance; the absorber does not report one, so the requested inner tolerance (an upper
//!   bound of the accuracy) is used instead. Convergence can only be declared later, never earlier.

use rayon::prelude::*;

use super::GlmData;
use super::family::{self, EPS1, MU_MIN};
use super::wls;
use crate::absorber::{Absorber, FeCoefs, SolveOpts};
use crate::api::{Ctx, Family, GlmCollinear};
use crate::error::RfError;
use crate::par::{self, CHUNK, Pool};
use crate::stats;
use crate::explained::only_rounding;
use crate::vcov::{chol_collin, chol_collin_certain};

/// ppmlhdfe `start_inner_tol`.
pub(crate) const START_INNER_TOL: f64 = 1e-4;
/// ppmlhdfe `mu_tol`.
pub(crate) const MU_TOL: f64 = 1e-6;
/// Logit step halving: at most this many halvings per iteration.
const MAX_HALVINGS: usize = 25;
/// Least fitted mean (in standard deviations of y) with [`IrlsCfg::low_means`]. Lower ones are nothing to
/// the coefficients, but trouble for the solver.
const LOW_MEAN: f64 = 1e-20;
/// Safety factor on the error of a residualized column, tol_in * its W-norm (see `cg`), when
/// the first iteration certifies the fixest / pyfixest collinearity outcome: the CG stopping
/// estimate is a lower bound (the error drop over its window; within 10x for a contraction of
/// up to 0.99 over the window), and the certificate uses the coefficients of the loose columns.
const COLLIN_MARGIN: f64 = 100.0;

#[derive(Clone)]
pub(crate) struct IrlsCfg {
    /// IRLS deviance tolerance.
    pub tol: f64,
    pub maxiter: usize,
    /// ppmlhdfe `highest_inner_tol` = max(1e-12, min(target_inner_tol, 0.1*tol)).
    pub highest: f64,
    /// Inner tolerance of the first iteration (ppmlhdfe `HDFE.tolerance` persists across the
    /// re-run of IRLS after `mu` separation: max(start_inner_tol, tol) first, then the last value).
    pub start_tol: f64,
    /// FE solver iteration cap.
    pub inner_maxiter: usize,
    /// ppmlhdfe's partial-out is exact, so IRLS may converge before the inner tolerance reaches
    /// `highest` (ppmlhdfe.mata l.744: `HDFE.G == 1`, or a realized MAP accuracy at machine
    /// precision; see `glm::map_exact`).
    pub exact: bool,
    pub log: bool,
    /// Scale of y (deviance is reported as deviance*sd_y).
    pub sd_y: f64,
    /// Run the `mu` separation rule.
    pub check_sep: bool,
    /// fixest stopping rule and cap ([`crate::api::GlmConvention::Fixest`]).
    pub fixest: bool,
    /// Largest last step of a converged fit ([`super::separation::LAST_STEP`]).
    /// `None`: no such rule, for fixest Poisson fits of samples that were not checked for separation
    /// and may therefore have rows that fall forever.
    pub last_step: Option<f64>,
    /// fixest / pyfixest collinearity rule, applied in the first iteration (`Ppmlhdfe`: the
    /// columns were checked before IRLS).
    pub collinear: GlmCollinear,
    /// Partial out constant/fixed effects via the absorber (`false` only for `noabsorb` + `noconstant`).
    pub partial_out: bool,
    /// Stata `ml` convergence mode (`Some(ltol)`): skips mu censoring, disables fast normal
    /// equations, and stops on `|ll_k - ll_{k-1}| / (|ll_k| + 1) <= ltol` with tiny deviance step.
    pub ml_ltol: Option<f64>,
    /// Additive constant to turn `-0.5 * dev_raw` into Stata's log-likelihood (`0` for logit).
    pub ml_ll_const: f64,
    /// Record `dev0` at the initial `mu` before iteration 1 (used by Stata `logit`).
    pub init_mean: bool,
    pub has_const: bool,
    pub want_coefs: bool,
    pub lean_poisson_robust: bool,
    /// Newton solver: look for separated observations in the steps ([`super::separation::scan_step`])
    /// once the steps of the other rows are below this level, and at convergence. The run then
    /// ends either certified free of separation ([`IrlsOut::sep_certified`]) or with candidates
    /// ([`IrlsOut::sep_candidates`]) for the caller to verify. `None`: no check.
    pub step_sep: Option<f64>,
    /// Newton solver: continue from the `mu`/`eta` passed in (a former run's, possibly on fewer rows).
    pub resume: Option<Resume>,
    /// IRLS: start from the `eta` passed in (a former run's) rather than from `mu`, whose smallest
    /// values are censored.
    pub from_eta: bool,
    /// IRLS: let Poisson means get as low as [`LOW_MEAN`]. Where the coefficients depend on observations
    /// with means not far above [`MU_MIN`], that bound moves them. Only for samples without separated
    /// observations, whose means would fall all the way.
    pub low_means: bool,
}

/// State of an interrupted Newton run that a new run continues from.
#[derive(Clone, Debug)]
pub(crate) struct Resume {
    /// Coefficients behind `eta`; `None` when they are unknown or the FE coefficients are also
    /// wanted (the first iteration then solves for the whole linear predictor).
    pub beta: Option<Vec<f64>>,
    pub eps: f64,
    pub tol_in: f64,
}

/// Fused post-convergence statistics for `Poisson + Robust + ResultOnly` without materializing
/// `block`, `resid`, or `w` buffers.
pub(crate) struct RobustStats {
    pub sumw: f64,
    pub xbar: Vec<f64>,
    pub lin_mean: f64,
    pub ll0mu: f64,
    pub gxx: Vec<f64>,
    pub meat: Vec<f64>,
    pub rss: f64,
    pub ll: f64,
    pub ll_0: f64,
    /// For [`super::check::coef_gap`]: the cross products of the scores X~(y - mu) (`meat` has them for
    /// X~ plus the means of X, and scaled), and see [`crate::operator::PoissonRobustRaw`].
    pub meat_net: Vec<f64>,
    pub score: Vec<f64>,
    pub drift: Vec<f64>,
}

pub(crate) struct IrlsOut {
    pub iter: usize,
    pub subiter: usize,
    /// Deviance on the standardized scale.
    pub deviance: f64,
    /// Original-scale deviance trace across iterations (`dev * sd_y`; starts at `dev0 * sd_y` when `init_mean`).
    pub dev_trace: Vec<f64>,
    /// Residualized [z, X] block of the final iteration (row-major, R = 1 + k).
    pub block: Vec<f64>,
    /// IRLS weights of the final iteration (true weight * mu or true weight * mu(1 - mu)).
    pub w: Vec<f64>,
    pub beta: Vec<f64>,
    /// Working residuals z~ - X~beta of the final iteration.
    pub resid: Vec<f64>,
    /// FE coefficients of the final residualization (columns [z, X]).
    pub coefs: Option<FeCoefs>,
    /// Precomputed robust summary when `lean_poisson_robust` succeeded (skips `block`/`w`/`resid` passes).
    pub robust_stats: Option<RobustStats>,
    /// Observations flagged by the `mu` rule (row order).
    pub separated: Vec<bool>,
    pub n_sep: usize,
    /// Inner tolerance after the last iteration's update (the next run's `start_tol`).
    pub tol_in: f64,
    /// The stopping rule was met; without that, ppmlhdfe conventions make `maxiter` an error instead.
    pub converged: bool,
    /// Columns of X excluded by the fixest / pyfixest collinearity rule (coefficient 0).
    pub excluded: Vec<bool>,
    /// Rows still moving towards mu = 0 when the run stopped (`step_sep`; row order, else empty):
    /// minus their last step in eta, 0 for the other rows.
    pub sep_candidates: Vec<f64>,
    /// The verdict on the candidates, when the run could already give it.
    pub sep_verdict: Option<super::separation::Certified>,
    /// The last step proves that no observation of the sample is separated (`step_sep`).
    pub sep_certified: bool,
    /// Observations with y = 0 fell on the way: one of them may only seem to be at rest, once its weight
    /// is lost in rounding (Newton solver).
    pub fell: bool,
    /// The last step, where it was too large for [`IrlsCfg::last_step`]; else 0.
    pub unsettled: f64,
    /// Relative deviance change of the last iteration.
    pub eps: f64,
}

/// Mata `x :<= lb ... ub` with missing (NaN) bounds treated as +inf (ftools `inrange`).
pub(crate) fn inrange(x: f64, lb: f64, ub: f64) -> bool {
    !lb.is_nan() && lb <= x && (ub.is_nan() || x <= ub)
}

/// ppmlhdfe `predict_eps`: stores ln(eps) in the history (size 3) and, once it is full,
/// extrapolates the next value with the cubic through (i, ln eps_i), i = 1..3 (no constant).
pub(crate) fn predict_eps(hist: &mut [f64; 3], eps: f64) -> f64 {
    let size = hist.len();
    let pos = hist.iter().filter(|v| !v.is_nan()).count();
    let abort = pos + 1 < size;
    let le = if eps > 0.0 { eps.ln() } else { f64::NAN };
    if pos < size {
        hist[pos] = le;
    } else {
        hist.rotate_left(1);
        hist[size - 1] = le;
    }
    if abort || hist.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    // Solve [i, i^2, i^3]*c = h for i = 1..3, then forecast at i = 4.
    let mut a = [[1.0, 1.0, 1.0, hist[0]], [2.0, 4.0, 8.0, hist[1]], [3.0, 9.0, 27.0, hist[2]]];
    for p in 0..3 {
        let pivot = a[p];
        for row in a.iter_mut().skip(p + 1) {
            let f = row[p] / pivot[p];
            for (v, pv) in row.iter_mut().zip(pivot).skip(p) {
                *v -= f * pv;
            }
        }
    }
    let mut c = [0.0; 3];
    for p in (0..3).rev() {
        let mut s = a[p][3];
        for j in p + 1..3 {
            s -= a[p][j] * c[j];
        }
        c[p] = s / a[p][p];
    }
    (4.0 * c[0] + 16.0 * c[1] + 64.0 * c[2]).exp()
}

/// Mata `_edittozerotol(A, tol)`: |a| <= tol -> 0.
/// Scans each chunk read-only first so cache lines without tiny non-zero entries are never dirtied.
pub(crate) fn edit_to_zero(v: &mut [f64], tol: f64, pool: &Pool) {
    let clean = |c: &mut [f64]| {
        if c.iter().any(|&x| x != 0.0 && x.abs() <= tol) {
            for x in c {
                if x.abs() <= tol {
                    *x = 0.0;
                }
            }
        }
    };
    if v.len() <= CHUNK || pool.threads() <= 1 {
        for c in v.chunks_mut(CHUNK) {
            clean(c);
        }
        return;
    }
    pool.install(|| v.par_chunks_mut(CHUNK).for_each(clean));
}

/// fixest `cpp_cholesky` input: the cross-product of the residualized X (columns 1.. of the
/// [z, X] block) on its original scale (x*sd_x; the Poisson IRLS weights scale by sd_y),
/// weighted by `w` (fixest) or not (pyfixest), and 0 for columns of which the fixed effects leave no
/// more than rounding of their `size` ([`sizes`]). Also returns the raw Gram `g` so weighted callers
/// can reuse it for the iteration's normal-equations WLS solve.
fn collin_gram(block: &[f64], r: usize, w: Option<&[f64]>, d: &GlmData, size: &[f64], sd_y: f64, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
    let k = r - 1;
    let g = stats::gram(block, r, w, pool).0;
    let wscale = if w.is_some() { sd_y } else { 1.0 };
    let scale: Vec<f64> = (0..k).map(|j| if only_rounding(g[(1 + j) * (r + 1)], size[j]) { 0.0 } else { d.sd_x[j] }).collect();
    let scaled = (0..k * k).map(|ab| g[(1 + ab / k) * r + 1 + ab % k] * scale[ab / k] * scale[ab % k] * wscale).collect();
    (scaled, g)
}

/// Sums of squares, weighted by `w`, of the regressors as they were before [`GlmData::center`] was taken out.
fn sizes(d: &GlmData, w: Option<&[f64]>, pool: &Pool) -> Vec<f64> {
    let k = d.k;
    par::sum_chunks(pool, d.n, CHUNK, k, |range, acc| {
        for i in range {
            let wi = w.map_or(1.0, |w| w[i]);
            for (j, s) in acc.iter_mut().enumerate() {
                *s += wi * (d.x[i * k + j] + d.center[j]).powi(2);
            }
        }
    })
}

/// sqrt(max w / min w) over the rows (+inf when some weight is 0).
fn weight_spread(w: &[f64], pool: &Pool) -> f64 {
    let parts = par::map_chunks(pool, w.len(), CHUNK, |_, range| {
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        for &v in &w[range] {
            lo = lo.min(v);
            hi = hi.max(v);
        }
        (lo, hi)
    });
    let (lo, hi) = parts.into_iter().fold((f64::INFINITY, 0.0f64), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    (hi / lo).sqrt()
}

/// Stata-like `%.{prec}e` (two-digit exponent); missing prints as `.`.
pub(crate) fn fmt_e(x: f64, prec: usize) -> String {
    if !x.is_finite() {
        return ".".into();
    }
    let s = format!("{x:.prec$e}");
    let (m, e) = s.split_once('e').unwrap_or((&s, "0"));
    let e: i32 = e.parse().unwrap_or(0);
    format!("{m}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs())
}

/// ppmlhdfe `censor_mu`: mu <- max(mu, 0.05*y, 1e-3).
pub(crate) fn censor_mu(mu: &mut [f64], y: &[f64]) {
    for (m, &yi) in mu.iter_mut().zip(y) {
        let c = (0.05 * yi).max(1e-3);
        if *m < c {
            *m = c;
        }
    }
}

/// ppmlhdfe's clean-up of a raw deviance sum (values within macheps of 0) and scaling by 2.
pub(crate) fn finish_deviance(raw: f64, n: usize) -> f64 {
    let mut dev = raw;
    if 2.0 * dev / (n as f64) < EPS1 {
        dev = 0.0;
    }
    if dev.abs() <= EPS1 {
        dev = 0.0;
    }
    dev *= 2.0;
    if dev < 0.0 { 0.0 } else { dev }
}

/// Iteration from which a change in the deviance is compared with [`deviance_noise`].
pub(crate) const NOISE_ITER: usize = 8;

/// How far rounding can move the deviance of a Poisson fit. Its terms w (y ln(y / mu) - y + mu) are what is
/// left of far larger ones, which matters where the fit is all but exact: the deviance then never settles
/// to a share of itself. 0 for a logit, whose terms are no larger than what they add up to.
pub(crate) fn deviance_noise(d: &GlmData, pool: &Pool) -> f64 {
    if d.family == Family::Logit {
        return 0.0;
    }
    let size = par::sum_chunks(pool, d.n, CHUNK, 1, |range, acc| {
        for i in range.filter(|&i| d.y[i] > 0.0) {
            acc[0] += d.tw.as_deref().map_or(1.0, |t| t[i]) * d.y[i] * (1.0 + d.y[i].ln().abs());
        }
    });
    128.0 * f64::EPSILON * size[0]
}

/// ln y for y > 0 (0 otherwise), the per-observation constant of the Poisson deviance.
pub(crate) fn ln_y(fam: Family, y: &[f64], pool: &Pool) -> Result<Vec<f64>, RfError> {
    if fam == Family::Logit {
        return Ok(Vec::new());
    }
    let n = y.len();
    let mut out = par::take_f64_uninit(n)?;
    if n <= CHUNK || pool.threads() <= 1 {
        for (l, &yi) in out.iter_mut().zip(y) {
            l.write(if yi > 0.0 { yi.ln() } else { 0.0 });
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(CHUNK).zip(y.par_chunks(CHUNK)).for_each(|(oc, yc)| {
                for (l, &yi) in oc.iter_mut().zip(yc) {
                    l.write(if yi > 0.0 { yi.ln() } else { 0.0 });
                }
            })
        });
    }
    // SAFETY: every slot of `0..n` was written above.
    Ok(unsafe { par::assume_init(out) })
}

/// Rows per call of [`mu_dev_rows`]: their deviance terms go through a buffer on the stack.
const ROW_BLOCK: usize = 256;

/// mu of a row from its eta and the row's deviance term (standardized scale); `lny` is read for
/// Poisson only.
#[inline(always)]
fn mu_dev(fam: Family, eta: f64, y: f64, w: f64, lny: f64) -> (f64, f64) {
    match fam {
        Family::Logit => {
            let (p, softplus) = family::invlogit_softplus(eta);
            (p.clamp(MU_MIN, 1.0 - MU_MIN), -w * (y * eta - softplus))
        }
        _ => {
            let m = family::mean(fam, eta);
            (m, poisson_dev(m, eta, y, w, lny))
        }
    }
}

#[inline(always)]
fn poisson_dev(mu: f64, eta: f64, y: f64, w: f64, lny: f64) -> f64 {
    w * (mu - y) + if y > 0.0 { w * y * (lny - eta) } else { 0.0 }
}

/// [`mu_dev`] of a block of rows (`w = None`: unit weights), one plain loop per case so that it
/// vectorizes; the values of a row do not depend on the instruction set.
#[inline(always)]
fn mu_dev_rows(fam: Family, eta: &[f64], y: &[f64], w: Option<&[f64]>, lny: &[f64], mu: &mut [f64], dev: &mut [f64]) {
    let n = eta.len();
    let (y, mu, dev) = (&y[..n], &mut mu[..n], &mut dev[..n]);
    match (fam, w) {
        (Family::Logit, Some(w)) => {
            let w = &w[..n];
            for j in 0..n {
                (mu[j], dev[j]) = mu_dev(Family::Logit, eta[j], y[j], w[j], 0.0);
            }
        }
        (Family::Logit, None) => {
            for j in 0..n {
                (mu[j], dev[j]) = mu_dev(Family::Logit, eta[j], y[j], 1.0, 0.0);
            }
        }
        (_, Some(w)) => {
            let w = &w[..n];
            if lny.is_empty() {
                for j in 0..n {
                    let m = family::mean(Family::Poisson, eta[j]);
                    let yj = y[j];
                    mu[j] = m;
                    dev[j] = w[j] * ((m - yj) - if yj > 0.0 { yj * eta[j] } else { 0.0 });
                }
            } else {
                let lny = &lny[..n];
                for j in 0..n {
                    (mu[j], dev[j]) = mu_dev(Family::Poisson, eta[j], y[j], w[j], lny[j]);
                }
            }
        }
        (_, None) => {
            if lny.is_empty() {
                for j in 0..n {
                    let m = family::mean(Family::Poisson, eta[j]);
                    let yj = y[j];
                    mu[j] = m;
                    dev[j] = (m - yj) - if yj > 0.0 { yj * eta[j] } else { 0.0 };
                }
            } else {
                let lny = &lny[..n];
                for j in 0..n {
                    (mu[j], dev[j]) = mu_dev(Family::Poisson, eta[j], y[j], 1.0, lny[j]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mu_dev_rows_avx2(fam: Family, eta: &[f64], y: &[f64], w: Option<&[f64]>, lny: &[f64], mu: &mut [f64], dev: &mut [f64]) {
    if fam == Family::Logit {
        mu_dev_rows(fam, eta, y, w, lny, mu, dev);
        return;
    }
    use std::arch::x86_64::*;
    let n = eta.len();
    let no_lny = lny.is_empty();
    let mu_min = _mm256_set1_pd(MU_MIN);
    let zero = _mm256_setzero_pd();
    let mut j = 0usize;
    match (w, no_lny) {
        (Some(w), false) => {
            while j + 4 <= n {
                // SAFETY: `j + 4 <= n` for `eta`, `y`, `w`, `lny`, `mu`, `dev`.
                unsafe {
                    let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
                    let ee = super::family::exp_pd_avx2(ev);
                    let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
                    crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
                    let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
                    let wv = crate::par::loadu_pd256(w.as_ptr().add(j));
                    let lv = crate::par::loadu_pd256(lny.as_ptr().add(j));
                    let d1 = _mm256_mul_pd(wv, _mm256_sub_pd(m, yv));
                    let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
                    let wy = _mm256_mul_pd(wv, yv);
                    let d2 = _mm256_and_pd(pos, _mm256_mul_pd(wy, _mm256_sub_pd(lv, ev)));
                    crate::par::storeu_pd256(dev.as_mut_ptr().add(j), _mm256_add_pd(d1, d2));
                }
                j += 4;
            }
        }
        (Some(w), true) => {
            while j + 4 <= n {
                // SAFETY: `j + 4 <= n` for `eta`, `y`, `w`, `mu`, `dev`.
                unsafe {
                    let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
                    let ee = super::family::exp_pd_avx2(ev);
                    let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
                    crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
                    let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
                    let wv = crate::par::loadu_pd256(w.as_ptr().add(j));
                    let d1 = _mm256_sub_pd(m, yv);
                    let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
                    let masked_ev = _mm256_and_pd(pos, ev);
                    let dv = _mm256_mul_pd(wv, _mm256_fnmadd_pd(yv, masked_ev, d1));
                    crate::par::storeu_pd256(dev.as_mut_ptr().add(j), dv);
                }
                j += 4;
            }
        }
        (None, false) => {
            while j + 4 <= n {
                // SAFETY: `j + 4 <= n` for `eta`, `y`, `lny`, `mu`, `dev`.
                unsafe {
                    let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
                    let ee = super::family::exp_pd_avx2(ev);
                    let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
                    crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
                    let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
                    let d1 = _mm256_sub_pd(m, yv);
                    let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
                    let dv = if _mm256_movemask_pd(pos) != 0 {
                        let lv = crate::par::loadu_pd256(lny.as_ptr().add(j));
                        let d2 = _mm256_and_pd(pos, _mm256_mul_pd(yv, _mm256_sub_pd(lv, ev)));
                        _mm256_add_pd(d1, d2)
                    } else {
                        d1
                    };
                    crate::par::storeu_pd256(dev.as_mut_ptr().add(j), dv);
                }
                j += 4;
            }
        }
        (None, true) => {
            while j + 4 <= n {
                // SAFETY: `j + 4 <= n` for `eta`, `y`, `mu`, `dev`.
                unsafe {
                    let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
                    let ee = super::family::exp_pd_avx2(ev);
                    let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
                    crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
                    let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
                    let d1 = _mm256_sub_pd(m, yv);
                    let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
                    let masked_ev = _mm256_and_pd(pos, ev);
                    let dv = _mm256_fnmadd_pd(yv, masked_ev, d1);
                    crate::par::storeu_pd256(dev.as_mut_ptr().add(j), dv);
                }
                j += 4;
            }
        }
    }
    for i in j..n {
        let wi = w.map_or(1.0, |wc| wc[i]);
        if no_lny {
            let m = family::mean(Family::Poisson, eta[i]);
            let yi = y[i];
            mu[i] = m;
            dev[i] = wi * ((m - yi) - if yi > 0.0 { yi * eta[i] } else { 0.0 });
        } else {
            (mu[i], dev[i]) = mu_dev(Family::Poisson, eta[i], y[i], wi, lny[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mu_dev_poisson_unweighted_avx2<const NO_LNY: bool>(eta: &[f64], y: &[f64], lny: &[f64], mu: &mut [f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = eta.len();
    let mu_min = _mm256_set1_pd(MU_MIN);
    let zero = _mm256_setzero_pd();
    let mut v_acc = zero;
    let mut j = 0usize;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n` for `eta`, `y`, `mu` (and `lny` when `!NO_LNY`).
        unsafe {
            let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
            let ee = super::family::exp_pd_avx2(ev);
            let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
            crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
            let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
            let d1 = _mm256_sub_pd(m, yv);
            let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
            let dv = if NO_LNY {
                let masked_ev = _mm256_and_pd(pos, ev);
                _mm256_fnmadd_pd(yv, masked_ev, d1)
            } else if _mm256_movemask_pd(pos) != 0 {
                let lv = crate::par::loadu_pd256(lny.as_ptr().add(j));
                let d2 = _mm256_and_pd(pos, _mm256_mul_pd(yv, _mm256_sub_pd(lv, ev)));
                _mm256_add_pd(d1, d2)
            } else {
                d1
            };
            v_acc = _mm256_add_pd(v_acc, dv);
        }
        j += 4;
    }
    let mut tmp = crate::par::Align32([0.0f64; 4]);
    // SAFETY: `tmp` holds 4 aligned `f64` elements.
    unsafe { _mm256_store_pd(tmp.0.as_mut_ptr(), v_acc) };
    let mut acc = (tmp.0[0] + tmp.0[1]) + (tmp.0[2] + tmp.0[3]);
    for i in j..n {
        if NO_LNY {
            let ev = eta[i];
            let yi = y[i];
            let mi = family::mean(Family::Poisson, ev);
            mu[i] = mi;
            acc += (mi - yi) - if yi > 0.0 { yi * ev } else { 0.0 };
        } else {
            let (mi, di) = mu_dev(Family::Poisson, eta[i], y[i], 1.0, lny[i]);
            mu[i] = mi;
            acc += di;
        }
    }
    acc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
unsafe fn mu_dev_poisson_unweighted_avx512<const NO_LNY: bool>(eta: &[f64], y: &[f64], lny: &[f64], mu: &mut [f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = eta.len();
    let mu_min = _mm512_set1_pd(MU_MIN);
    let zero = _mm512_setzero_pd();
    let mut v_acc = zero;
    let mut j = 0usize;
    macro_rules! dev8 {
        ($off:expr, $ev:expr, $ee:expr, $yv:expr) => {{
            let ge_min = _mm512_cmp_pd_mask::<_CMP_GE_OQ>($ee, mu_min);
            let m = _mm512_mask_mov_pd(mu_min, ge_min, $ee);
            _mm512_storeu_pd(mu.as_mut_ptr().add($off), m);
            let d1 = _mm512_sub_pd(m, $yv);
            let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>($yv, zero);
            if NO_LNY {
                let masked_ev = _mm512_maskz_mov_pd(pos, $ev);
                _mm512_fnmadd_pd($yv, masked_ev, d1)
            } else if pos != 0 {
                let lv = _mm512_loadu_pd(lny.as_ptr().add($off));
                let d2 = _mm512_mul_pd($yv, _mm512_maskz_sub_pd(pos, lv, $ev));
                _mm512_mask_add_pd(d1, pos, d1, d2)
            } else {
                d1
            }
        }};
    }
    while j + 16 <= n {
        // SAFETY: `j + 16 <= n` for `eta`, `y`, `mu` (and `lny` when `!NO_LNY`).
        unsafe {
            let ev0 = _mm512_loadu_pd(eta.as_ptr().add(j));
            let ev1 = _mm512_loadu_pd(eta.as_ptr().add(j + 8));
            let ee0 = super::family::exp_pd_avx512(ev0);
            let ee1 = super::family::exp_pd_avx512(ev1);
            let yv0 = _mm512_loadu_pd(y.as_ptr().add(j));
            let yv1 = _mm512_loadu_pd(y.as_ptr().add(j + 8));
            let dv0 = dev8!(j, ev0, ee0, yv0);
            let dv1 = dev8!(j + 8, ev1, ee1, yv1);
            v_acc = _mm512_add_pd(_mm512_add_pd(v_acc, dv0), dv1);
        }
        j += 16;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` for `eta`, `y`, `mu` (and `lny` when `!NO_LNY`).
        unsafe {
            let ev = _mm512_loadu_pd(eta.as_ptr().add(j));
            let ee = super::family::exp_pd_avx512(ev);
            let yv = _mm512_loadu_pd(y.as_ptr().add(j));
            let dv = dev8!(j, ev, ee, yv);
            v_acc = _mm512_add_pd(v_acc, dv);
        }
        j += 8;
    }
    if j + 4 <= n {
        const K4: __mmask8 = 0x0F;
        // SAFETY: `j + 4 <= n` and `K4 = 0x0F` restricts memory access to lanes `0..4`.
        unsafe {
            let ev = _mm512_maskz_loadu_pd(K4, eta.as_ptr().add(j));
            let ee = super::family::exp_pd_avx512(ev);
            let yv = _mm512_maskz_loadu_pd(K4, y.as_ptr().add(j));
            let ge_min = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(ee, mu_min);
            let m = _mm512_mask_mov_pd(mu_min, ge_min, ee);
            _mm512_mask_storeu_pd(mu.as_mut_ptr().add(j), K4, m);
            let d1 = _mm512_sub_pd(m, yv);
            let pos = _mm512_mask_cmp_pd_mask::<_CMP_GT_OQ>(K4, yv, zero);
            let dv = if NO_LNY {
                let masked_ev = _mm512_maskz_mov_pd(pos, ev);
                _mm512_fnmadd_pd(yv, masked_ev, d1)
            } else if pos != 0 {
                let lv = _mm512_maskz_loadu_pd(K4, lny.as_ptr().add(j));
                let d2 = _mm512_mul_pd(yv, _mm512_maskz_sub_pd(pos, lv, ev));
                _mm512_mask_add_pd(d1, pos, d1, d2)
            } else {
                d1
            };
            v_acc = _mm512_mask_add_pd(v_acc, K4, v_acc, dv);
        }
        j += 4;
    }
    let mut tmp = crate::par::Align64([0.0f64; 8]);
    // SAFETY: `tmp` holds 8 aligned `f64` elements.
    unsafe { _mm512_store_pd(tmp.0.as_mut_ptr(), v_acc) };
    let mut acc = ((tmp.0[0] + tmp.0[1]) + (tmp.0[2] + tmp.0[3])) + ((tmp.0[4] + tmp.0[5]) + (tmp.0[6] + tmp.0[7]));
    for i in j..n {
        if NO_LNY {
            let ev = eta[i];
            let yi = y[i];
            let mi = family::mean(Family::Poisson, ev);
            mu[i] = mi;
            acc += (mi - yi) - if yi > 0.0 { yi * ev } else { 0.0 };
        } else {
            let (mi, di) = mu_dev(Family::Poisson, eta[i], y[i], 1.0, lny[i]);
            mu[i] = mi;
            acc += di;
        }
    }
    acc
}

/// Result of [`mu_dev_poisson_unweighted_stats_drift`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct MuDevDriftStats {
    pub dev: f64,
    pub min_pos: f64,
    pub min_zero: f64,
    pub min_all: f64,
    pub all_finite: bool,
    pub w_ok: bool,
    pub lo: f64,
    pub hi: f64,
    pub l1: f64,
    pub ws_prev: f64,
    pub wsq: f64,
}

/// Fused unweighted Poisson `mu`, deviance sum, `(min_pos, min_zero, min_all)` over `eta`,
/// `all_finite`, optional weight-drift metrics (`lo`, `hi`, `l1`, `ws_prev`), and `wsq = sum (y - mu)^2 / mu`.
#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct MuDevAvx2Acc {
    fin_acc: [f64; 4],
    w_ok_acc: [f64; 4],
    vmin_pos: [f64; 4],
    vmin_zero: [f64; 4],
    vmin_all: [f64; 4],
    vlo: [f64; 4],
    vhi: [f64; 4],
    v_acc: [f64; 4],
    v_l1: [f64; 4],
    v_ws_prev: [f64; 4],
    v_wsq: [f64; 4],
}

/// Sub-loop A for [`mu_dev_poisson_unweighted_stats_drift_avx2_inner`]: paired 2x4 `exp` + clamp
/// into L1-resident `mu[0..len]` with zero stats accumulators live (eliminates all YMM spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn mu_dev_exp_blk_avx2<const WITH_PREV: bool>(
    eta_p: *const f64,
    y_p: *const f64,
    prev_p: *const f64,
    mu_p: *mut f64,
    len: usize,
    vmin_all_out: &mut [f64; 4],
) -> bool {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `len` is a multiple of 8 and valid pointers over `0..len`.
    unsafe {
        let mu_min = _mm256_set1_pd(MU_MIN);
        let mut vmin_all = _mm256_load_pd(vmin_all_out.as_ptr());
        let mut pf0 = 0usize;
        let pf_init_end = 64usize.min(len);
        while pf0 < pf_init_end {
            _mm_prefetch::<_MM_HINT_T0>(y_p.add(pf0).cast::<i8>());
            if WITH_PREV {
                _mm_prefetch::<_MM_HINT_T0>(prev_p.add(pf0).cast::<i8>());
            }
            pf0 += 8;
        }
        // Pass 1: accumulate `vmin_all` and verify all lanes finite with `|eta| < 700.0` so Pass 2
        // runs branchless 64-entry-table degree-5 `exp` with zero range-check registers live.
        let sign_bit = _mm256_set1_pd(-0.0);
        let lim = _mm256_set1_pd(700.0);
        let mut all_ok = _mm256_set1_epi64x(-1);
        let mut a = 0usize;
        while a < len {
            let ev0 = crate::par::loadu_pd256(eta_p.add(a));
            let ev1 = crate::par::loadu_pd256(eta_p.add(a + 4));
            // Operand order `min(min(ev0, ev1), vmin_all)` preserves `vmin_all` if `min(ev0, ev1)` is NaN.
            vmin_all = _mm256_min_pd(_mm256_min_pd(ev0, ev1), vmin_all);
            let ok0 = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, ev0), lim);
            let ok1 = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, ev1), lim);
            all_ok = _mm256_and_si256(all_ok, _mm256_castpd_si256(_mm256_and_pd(ok0, ok1)));
            a += 8;
        }
        _mm256_store_pd(vmin_all_out.as_mut_ptr(), vmin_all);
        if _mm256_movemask_pd(_mm256_castsi256_pd(all_ok)) == 0xF {
            a = 0;
            while a < len {
                if a + 64 < len {
                    _mm_prefetch::<_MM_HINT_T0>(y_p.add(a + 64).cast::<i8>());
                    if WITH_PREV {
                        _mm_prefetch::<_MM_HINT_T0>(prev_p.add(a + 64).cast::<i8>());
                    }
                }
                let ev0 = crate::par::loadu_pd256(eta_p.add(a));
                let ev1 = crate::par::loadu_pd256(eta_p.add(a + 4));
                let (ee0, ee1) = super::family::exp_tbl64_x2_unchecked_avx2(ev0, ev1);
                crate::par::storeu_pd256(mu_p.add(a), _mm256_max_pd(ee0, mu_min));
                crate::par::storeu_pd256(mu_p.add(a + 4), _mm256_max_pd(ee1, mu_min));
                a += 8;
            }
            return true;
        }
        a = 0;
        while a < len {
            if a + 64 < len {
                _mm_prefetch::<_MM_HINT_T0>(y_p.add(a + 64).cast::<i8>());
                if WITH_PREV {
                    _mm_prefetch::<_MM_HINT_T0>(prev_p.add(a + 64).cast::<i8>());
                }
            }
            let ev0 = crate::par::loadu_pd256(eta_p.add(a));
            let ev1 = crate::par::loadu_pd256(eta_p.add(a + 4));
            let (ee0, ee1, normal) = super::family::exp_pd_avx2_x2_fast(ev0, ev1);
            let (m0, m1) = if normal {
                (_mm256_max_pd(ee0, mu_min), _mm256_max_pd(ee1, mu_min))
            } else {
                (
                    _mm256_blendv_pd(mu_min, ee0, _mm256_cmp_pd::<_CMP_GE_OQ>(ee0, mu_min)),
                    _mm256_blendv_pd(mu_min, ee1, _mm256_cmp_pd::<_CMP_GE_OQ>(ee1, mu_min)),
                )
            };
            crate::par::storeu_pd256(mu_p.add(a), m0);
            crate::par::storeu_pd256(mu_p.add(a + 4), m1);
            a += 8;
        }
        false
    }
}

/// Sub-loop B for [`mu_dev_poisson_unweighted_stats_drift_avx2_inner`]: deviance + stats + drift
/// from L1-hot `eta`, `mu`, `y`, `prev_w` with zero exp constants live and exact IEEE `vdivpd`
/// running in parallel on Zen 3's divider unit (zero YMM spills).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn mu_dev_stats_blk_avx2<
    const WITH_PREV: bool,
    const WANT_RATIO: bool,
    const WANT_L1: bool,
    const WANT_WSQ: bool,
    const NO_LNY: bool,
    const CHECK_FIN: bool,
>(
    eta_p: *const f64,
    y_p: *const f64,
    lny_p: *const f64,
    prev_p: *const f64,
    mu_p: *const f64,
    len: usize,
    acc: &mut MuDevAvx2Acc,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `len` is a multiple of 8 and valid pointers over `0..len`.
    unsafe {
        let zero = _mm256_setzero_pd();
        let vinf = _mm256_set1_pd(f64::INFINITY);
        let sign_bit = _mm256_set1_pd(-0.0);
        let mut fin_acc = if CHECK_FIN { _mm256_load_pd(acc.fin_acc.as_ptr()) } else { zero };
        let mut w_ok_acc = if CHECK_FIN { _mm256_load_pd(acc.w_ok_acc.as_ptr()) } else { zero };
        let mut vmin_all = if CHECK_FIN { _mm256_load_pd(acc.vmin_all.as_ptr()) } else { zero };
        let mut vmin_pos = _mm256_load_pd(acc.vmin_pos.as_ptr());
        let mut vmin_zero = _mm256_load_pd(acc.vmin_zero.as_ptr());
        let mut vlo = if WANT_RATIO { _mm256_load_pd(acc.vlo.as_ptr()) } else { zero };
        let mut vhi = if WANT_RATIO { _mm256_load_pd(acc.vhi.as_ptr()) } else { zero };
        let mut b_acc = _mm256_load_pd(acc.v_acc.as_ptr());
        let mut v_l1 = if WITH_PREV && WANT_L1 { _mm256_load_pd(acc.v_l1.as_ptr()) } else { zero };
        let mut v_ws_prev = if WITH_PREV && WANT_L1 { _mm256_load_pd(acc.v_ws_prev.as_ptr()) } else { zero };
        let mut b_wsq = if WANT_WSQ { _mm256_load_pd(acc.v_wsq.as_ptr()) } else { zero };

        macro_rules! stats4 {
            ($off:expr) => {{
                let ev = crate::par::loadu_pd256(eta_p.add($off));
                if CHECK_FIN {
                    let abs_ev = _mm256_andnot_pd(sign_bit, ev);
                    fin_acc = _mm256_and_pd(fin_acc, _mm256_cmp_pd::<_CMP_LT_OQ>(abs_ev, vinf));
                    vmin_all = _mm256_min_pd(ev, vmin_all);
                }

                let yv = crate::par::loadu_pd256(y_p.add($off));
                let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
                let is_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(yv, zero);
                vmin_pos = _mm256_min_pd(_mm256_blendv_pd(vinf, ev, pos), vmin_pos);
                vmin_zero = _mm256_min_pd(_mm256_blendv_pd(vinf, ev, is_zero), vmin_zero);

                let m = crate::par::loadu_pd256(mu_p.add($off));
                if CHECK_FIN {
                    let m_ok = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(m, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(m, vinf));
                    w_ok_acc = _mm256_and_pd(w_ok_acc, m_ok);
                }

                let d1 = _mm256_sub_pd(m, yv);
                let dv = if NO_LNY {
                    _mm256_fnmadd_pd(yv, _mm256_and_pd(pos, ev), d1)
                } else if _mm256_movemask_pd(pos) != 0 {
                    let lv = crate::par::loadu_pd256(lny_p.add($off));
                    _mm256_add_pd(d1, _mm256_and_pd(pos, _mm256_mul_pd(yv, _mm256_sub_pd(lv, ev))))
                } else {
                    d1
                };
                b_acc = _mm256_add_pd(b_acc, dv);

                if WANT_WSQ {
                    b_wsq = _mm256_fmadd_pd(_mm256_div_pd(d1, m), d1, b_wsq);
                }
                if WITH_PREV {
                    let ov = crate::par::loadu_pd256(prev_p.add($off));
                    if WANT_RATIO {
                        let q = _mm256_div_pd(m, ov);
                        vlo = _mm256_min_pd(q, vlo);
                        vhi = _mm256_max_pd(q, vhi);
                    }
                    if WANT_L1 {
                        v_l1 = _mm256_add_pd(v_l1, _mm256_andnot_pd(sign_bit, _mm256_sub_pd(m, ov)));
                        v_ws_prev = _mm256_add_pd(v_ws_prev, ov);
                    }
                } else if WANT_RATIO {
                    vlo = _mm256_min_pd(m, vlo);
                    vhi = _mm256_max_pd(m, vhi);
                }
            }};
        }

        let mut b = 0usize;
        while b < len {
            stats4!(b);
            stats4!(b + 4);
            b += 8;
        }
        if CHECK_FIN {
            _mm256_store_pd(acc.fin_acc.as_mut_ptr(), fin_acc);
            _mm256_store_pd(acc.w_ok_acc.as_mut_ptr(), w_ok_acc);
            _mm256_store_pd(acc.vmin_all.as_mut_ptr(), vmin_all);
        }
        _mm256_store_pd(acc.vmin_pos.as_mut_ptr(), vmin_pos);
        _mm256_store_pd(acc.vmin_zero.as_mut_ptr(), vmin_zero);
        if WANT_RATIO {
            _mm256_store_pd(acc.vlo.as_mut_ptr(), vlo);
            _mm256_store_pd(acc.vhi.as_mut_ptr(), vhi);
        }
        _mm256_store_pd(acc.v_acc.as_mut_ptr(), b_acc);
        if WITH_PREV && WANT_L1 {
            _mm256_store_pd(acc.v_l1.as_mut_ptr(), v_l1);
            _mm256_store_pd(acc.v_ws_prev.as_mut_ptr(), v_ws_prev);
        }
        if WANT_WSQ {
            _mm256_store_pd(acc.v_wsq.as_mut_ptr(), b_wsq);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn mu_dev_poisson_unweighted_stats_drift_avx2_inner<
    const WITH_PREV: bool,
    const WANT_RATIO: bool,
    const WANT_L1: bool,
    const WANT_WSQ: bool,
    const NO_LNY: bool,
>(
    eta: &[f64],
    y: &[f64],
    lny: &[f64],
    prev_w: Option<&[f64]>,
    mu: &mut [f64],
) -> MuDevDriftStats {
    use std::arch::x86_64::*;
    let n = eta.len();
    let prev_ptr = prev_w.map_or(std::ptr::null(), |p| p.as_ptr());
    let lny_ptr = if NO_LNY { std::ptr::null() } else { lny.as_ptr() };
    let all_ones = f64::from_bits(!0u64);
    let mut st = MuDevAvx2Acc {
        fin_acc: [all_ones; 4],
        w_ok_acc: [all_ones; 4],
        vmin_pos: [f64::INFINITY; 4],
        vmin_zero: [f64::INFINITY; 4],
        vmin_all: [f64::INFINITY; 4],
        vlo: [f64::INFINITY; 4],
        vhi: [0.0; 4],
        v_acc: [0.0; 4],
        v_l1: [0.0; 4],
        v_ws_prev: [0.0; 4],
        v_wsq: [0.0; 4],
    };
    let mut j = 0usize;
    const BLK_AVX2: usize = 320;
    let n_blk = n & !7;
    while j < n_blk {
        let blk_end = (j + BLK_AVX2).min(n_blk);
        let blk_len = blk_end - j;
        // SAFETY: `blk_end <= n` for `eta`, `y`, `mu`, (when `!NO_LNY`) `lny`, and (when `WITH_PREV`) `prev_w`.
        unsafe {
            let eta_p = eta.as_ptr().add(j);
            let y_p = y.as_ptr().add(j);
            let prev_p = if WITH_PREV { prev_ptr.add(j) } else { std::ptr::null() };
            let lny_p = if NO_LNY { std::ptr::null() } else { lny_ptr.add(j) };
            let mu_p = mu.as_mut_ptr().add(j);
            let blk_all_normal = mu_dev_exp_blk_avx2::<WITH_PREV>(eta_p, y_p, prev_p, mu_p, blk_len, &mut st.vmin_all);
            if blk_all_normal {
                mu_dev_stats_blk_avx2::<WITH_PREV, WANT_RATIO, WANT_L1, WANT_WSQ, NO_LNY, false>(
                    eta_p, y_p, lny_p, prev_p, mu_p, blk_len, &mut st,
                );
            } else {
                mu_dev_stats_blk_avx2::<WITH_PREV, WANT_RATIO, WANT_L1, WANT_WSQ, NO_LNY, true>(
                    eta_p, y_p, lny_p, prev_p, mu_p, blk_len, &mut st,
                );
            }
        }
        j = blk_end;
    }
    let mu_min = _mm256_set1_pd(MU_MIN);
    let zero = _mm256_setzero_pd();
    let vinf = _mm256_set1_pd(f64::INFINITY);
    let sign_bit = _mm256_set1_pd(-0.0);
    // SAFETY: `st` is 32B aligned.
    let (
        mut fin_acc,
        mut w_ok_acc,
        mut vmin_pos,
        mut vmin_zero,
        mut vmin_all,
        mut vlo,
        mut vhi,
        mut v_acc,
        mut v_l1,
        mut v_ws_prev,
        mut v_wsq,
    ) = unsafe {
        (
            _mm256_load_pd(st.fin_acc.as_ptr()),
            _mm256_load_pd(st.w_ok_acc.as_ptr()),
            _mm256_load_pd(st.vmin_pos.as_ptr()),
            _mm256_load_pd(st.vmin_zero.as_ptr()),
            _mm256_load_pd(st.vmin_all.as_ptr()),
            _mm256_load_pd(st.vlo.as_ptr()),
            _mm256_load_pd(st.vhi.as_ptr()),
            _mm256_load_pd(st.v_acc.as_ptr()),
            _mm256_load_pd(st.v_l1.as_ptr()),
            _mm256_load_pd(st.v_ws_prev.as_ptr()),
            _mm256_load_pd(st.v_wsq.as_ptr()),
        )
    };
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n` for `eta`, `y`, `mu`, (when `!NO_LNY`) `lny`, and (when `WITH_PREV`) `prev_w`.
        unsafe {
            let ev = crate::par::loadu_pd256(eta.as_ptr().add(j));
            let abs_ev = _mm256_andnot_pd(sign_bit, ev);
            let is_fin = _mm256_cmp_pd::<_CMP_LT_OQ>(abs_ev, vinf);
            fin_acc = _mm256_and_pd(fin_acc, is_fin);
            vmin_all = _mm256_min_pd(ev, vmin_all);

            let yv = crate::par::loadu_pd256(y.as_ptr().add(j));
            let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
            let is_zero = _mm256_cmp_pd::<_CMP_EQ_OQ>(yv, zero);
            vmin_pos = _mm256_min_pd(_mm256_blendv_pd(vinf, ev, pos), vmin_pos);
            vmin_zero = _mm256_min_pd(_mm256_blendv_pd(vinf, ev, is_zero), vmin_zero);

            let ee = super::family::exp_pd_avx2(ev);
            let m = _mm256_blendv_pd(mu_min, ee, _mm256_cmp_pd::<_CMP_GE_OQ>(ee, mu_min));
            let m_ok = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(m, zero), _mm256_cmp_pd::<_CMP_LT_OQ>(m, vinf));
            w_ok_acc = _mm256_and_pd(w_ok_acc, m_ok);
            crate::par::storeu_pd256(mu.as_mut_ptr().add(j), m);
            let d1 = _mm256_sub_pd(m, yv);
            let dv = if NO_LNY {
                let masked_ev = _mm256_and_pd(pos, ev);
                _mm256_fnmadd_pd(yv, masked_ev, d1)
            } else if _mm256_movemask_pd(pos) != 0 {
                let lv = crate::par::loadu_pd256(lny.as_ptr().add(j));
                let d2 = _mm256_and_pd(pos, _mm256_mul_pd(yv, _mm256_sub_pd(lv, ev)));
                _mm256_add_pd(d1, d2)
            } else {
                d1
            };
            v_acc = _mm256_add_pd(v_acc, dv);
            if WANT_WSQ {
                let rw = _mm256_sub_pd(yv, m);
                let sq = _mm256_mul_pd(_mm256_div_pd(rw, m), rw);
                v_wsq = _mm256_add_pd(v_wsq, sq);
            }
            if WITH_PREV {
                let ov = crate::par::loadu_pd256(prev_ptr.add(j));
                if WANT_RATIO {
                    let q = _mm256_div_pd(m, ov);
                    vlo = _mm256_min_pd(q, vlo);
                    vhi = _mm256_max_pd(q, vhi);
                }
                if WANT_L1 {
                    let diff = _mm256_andnot_pd(sign_bit, _mm256_sub_pd(m, ov));
                    v_l1 = _mm256_add_pd(v_l1, diff);
                    v_ws_prev = _mm256_add_pd(v_ws_prev, ov);
                }
            } else if WANT_RATIO {
                vlo = _mm256_min_pd(m, vlo);
                vhi = _mm256_max_pd(m, vhi);
            }
        }
        j += 4;
    }
    let all_finite = _mm256_movemask_pd(fin_acc) == 0xF;
    let mut w_ok = _mm256_movemask_pd(w_ok_acc) == 0xF;
    let mut t4 = crate::par::Align32([0.0f64; 4]);
    // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
    unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), v_acc) };
    let mut acc = (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3]);
    let mut acc_wsq = if WANT_WSQ {
        // SAFETY: `t4` holds 4 aligned `f64` elements.
        unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), v_wsq) };
        (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3])
    } else {
        0.0
    };
    let (mut acc_l1, mut acc_ws_prev) = if WITH_PREV && WANT_L1 {
        // SAFETY: `t4` holds 4 aligned `f64` elements.
        unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), v_l1) };
        let l1 = (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3]);
        // SAFETY: `t4` holds 4 aligned `f64` elements.
        unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), v_ws_prev) };
        let wsp = (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3]);
        (l1, wsp)
    } else {
        (0.0, 0.0)
    };
    // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
    unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), vmin_pos) };
    let mut min_pos = f64::INFINITY;
    for v in t4.0 {
        min_pos = min_pos.min(v);
    }
    // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
    unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), vmin_zero) };
    let mut min_zero = f64::INFINITY;
    for v in t4.0 {
        min_zero = min_zero.min(v);
    }
    // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
    unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), vmin_all) };
    let mut min_all = f64::INFINITY;
    for v in t4.0 {
        min_all = min_all.min(v);
    }
    let mut lo = f64::INFINITY;
    let mut hi = 0.0f64;
    if WANT_RATIO {
        // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
        unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), vlo) };
        for v in t4.0 {
            lo = lo.min(v);
        }
        // SAFETY: `t4` holds 4 aligned `f64` elements for 256-bit stores.
        unsafe { _mm256_store_pd(t4.0.as_mut_ptr(), vhi) };
        for v in t4.0 {
            hi = hi.max(v);
        }
    }
    let mut all_finite = all_finite;
    for i in j..n {
        let ev = eta[i];
        let yi = y[i];
        all_finite &= ev.is_finite();
        min_all = min_all.min(ev);
        if yi > 0.0 {
            min_pos = min_pos.min(ev);
        } else if yi == 0.0 {
            min_zero = min_zero.min(ev);
        }
        let (mi, di) = if NO_LNY {
            let mi = family::mean(Family::Poisson, ev);
            let di = (mi - yi) - if yi > 0.0 { yi * ev } else { 0.0 };
            (mi, di)
        } else {
            mu_dev(Family::Poisson, ev, yi, 1.0, lny[i])
        };
        mu[i] = mi;
        w_ok &= mi.is_finite() && mi > 0.0;
        acc += di;
        if WANT_WSQ {
            let rw = yi - mi;
            acc_wsq += (rw / mi) * rw;
        }
        if WITH_PREV {
            if let Some(pv) = prev_w {
                let ov = pv[i];
                if WANT_RATIO {
                    let q = mi / ov;
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
                if WANT_L1 {
                    acc_l1 += (mi - ov).abs();
                    acc_ws_prev += ov;
                }
            }
        } else if WANT_RATIO {
            lo = lo.min(mi);
            hi = hi.max(mi);
        }
    }
    MuDevDriftStats {
        dev: acc,
        min_pos,
        min_zero,
        min_all,
        all_finite,
        w_ok,
        lo,
        hi,
        l1: acc_l1,
        ws_prev: acc_ws_prev,
        wsq: acc_wsq,
    }
}

/// Dispatches unweighted Poisson stats + weight-drift accumulation on AVX2/FMA CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mu_dev_poisson_unweighted_stats_drift_avx2(
    eta: &[f64],
    y: &[f64],
    lny: &[f64],
    prev_w: Option<&[f64]>,
    want_ratio: bool,
    want_l1: bool,
    want_wsq: bool,
    mu: &mut [f64],
) -> MuDevDriftStats {
    let no_lny = lny.is_empty();
    macro_rules! go_wsq {
        ($wp:expr, $wr:expr, $wl:expr, $pw:expr) => {
            match (want_wsq, no_lny) {
                (true, true) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx2_inner::<$wp, $wr, $wl, true, true>(eta, y, lny, $pw, mu) },
                (true, false) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx2_inner::<$wp, $wr, $wl, true, false>(eta, y, lny, $pw, mu) },
                (false, true) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx2_inner::<$wp, $wr, $wl, false, true>(eta, y, lny, $pw, mu) },
                (false, false) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx2_inner::<$wp, $wr, $wl, false, false>(eta, y, lny, $pw, mu) },
            }
        };
    }
    match (prev_w, want_ratio, want_l1) {
        (_, false, false) | (None, false, _) => go_wsq!(false, false, false, None),
        (None, true, _) => go_wsq!(false, true, false, None),
        (Some(pv), true, false) => go_wsq!(true, true, false, Some(pv)),
        (Some(pv), false, true) => go_wsq!(true, false, true, Some(pv)),
        (Some(pv), true, true) => go_wsq!(true, true, true, Some(pv)),
    }
}

/// AVX-512 unweighted Poisson `mu`, deviance, `(min_pos, min_zero, min_all)`, `all_finite`,
/// optional weight-drift stats, and optional `wsq = sum (y - mu)^2 / mu` matching
/// `mu_dev_poisson_unweighted_avx512` bit-for-bit on deviance and `mu`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn mu_dev_poisson_unweighted_stats_drift_avx512_inner<
    const WITH_PREV: bool,
    const WANT_RATIO: bool,
    const WANT_L1: bool,
    const WANT_WSQ: bool,
    const NO_LNY: bool,
>(
    eta: &[f64],
    y: &[f64],
    lny: &[f64],
    prev_w: Option<&[f64]>,
    mu: &mut [f64],
) -> MuDevDriftStats {
    use std::arch::x86_64::*;
    let n = eta.len();
    let mu_min = _mm512_set1_pd(MU_MIN);
    let zero = _mm512_setzero_pd();
    let vinf = _mm512_set1_pd(f64::INFINITY);

    let mut v_acc = zero;
    let mut v_wsq = zero;
    let mut v_l1 = zero;
    let mut v_ws_prev = zero;
    let mut vmin_pos = vinf;
    let mut vmin_zero = vinf;
    let mut vmin_all = vinf;
    let mut vlo = vinf;
    let mut vhi = zero;
    let mut nonfin_mask: __mmask8 = 0;
    let mut w_bad_mask: __mmask8 = 0;

    let pv = if WITH_PREV { prev_w } else { None };
    let mut j = 0usize;
    macro_rules! finish8_m {
        ($off:expr, $ev:expr, $m:expr, $yv:expr) => {{
            // 0x99 = QNaN (0x01) | +Inf (0x08) | -Inf (0x10) | SNaN (0x80).
            nonfin_mask |= _mm512_fpclass_pd_mask::<0x99>($ev);
            vmin_all = _mm512_min_pd($ev, vmin_all);
            let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>($yv, zero);
            let is_zero = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>($yv, zero);
            vmin_pos = _mm512_mask_min_pd(vmin_pos, pos, $ev, vmin_pos);
            vmin_zero = _mm512_mask_min_pd(vmin_zero, is_zero, $ev, vmin_zero);

            // 0xDF = QNaN | +0 | -0 | +Inf | -Inf | FiniteNegative (normal+denormal) | SNaN.
            w_bad_mask |= _mm512_fpclass_pd_mask::<0xDF>($m);

            let d1 = _mm512_sub_pd($m, $yv);
            let dv = if NO_LNY {
                let masked_ev = _mm512_maskz_mov_pd(pos, $ev);
                _mm512_fnmadd_pd($yv, masked_ev, d1)
            } else if pos != 0 {
                let lv = _mm512_loadu_pd(lny.as_ptr().add($off));
                let d2 = _mm512_mul_pd($yv, _mm512_maskz_sub_pd(pos, lv, $ev));
                _mm512_mask_add_pd(d1, pos, d1, d2)
            } else {
                d1
            };

            if WANT_WSQ {
                let rw = _mm512_sub_pd($yv, $m);
                v_wsq = _mm512_fmadd_pd(_mm512_div_pd(rw, $m), rw, v_wsq);
            }
            if WITH_PREV {
                if let Some(p_slice) = pv {
                    let ov = _mm512_loadu_pd(p_slice.as_ptr().add($off));
                    if WANT_RATIO {
                        let q = _mm512_div_pd($m, ov);
                        vlo = _mm512_min_pd(q, vlo);
                        vhi = _mm512_max_pd(q, vhi);
                    }
                    if WANT_L1 {
                        // Exact |m - ov| for all finite/infinite f64s; swapping operand order in min catches NaNs in either input.
                        let diff = _mm512_sub_pd(_mm512_max_pd($m, ov), _mm512_min_pd(ov, $m));
                        v_l1 = _mm512_add_pd(v_l1, diff);
                        v_ws_prev = _mm512_add_pd(v_ws_prev, ov);
                    }
                }
            } else if WANT_RATIO {
                vlo = _mm512_min_pd($m, vlo);
                vhi = _mm512_max_pd($m, vhi);
            }
            dv
        }};
    }
    const BLK_AVX512: usize = 320;
    let n_blk = n & !15;
    while j < n_blk {
        let blk_end = (j + BLK_AVX512).min(n_blk);
        // SAFETY: `blk_end <= n` for `eta`, `y`, `mu` (and `lny`/`prev_w` when enabled).
        unsafe {
            let mut pf0 = j;
            let pf_init_end = (j + 64).min(blk_end);
            while pf0 < pf_init_end {
                _mm_prefetch::<_MM_HINT_T0>(y.as_ptr().add(pf0).cast::<i8>());
                if WITH_PREV {
                    if let Some(p_slice) = pv {
                        _mm_prefetch::<_MM_HINT_T0>(p_slice.as_ptr().add(pf0).cast::<i8>());
                    }
                }
                pf0 += 8;
            }
            // Sub-loop A: 2x8 exp + clamp into L1-resident `mu[j..blk_end]` with zero stats registers live,
            // overlapping `y` / `prev_w` prefetches with `exp_pd_avx512`.
            let mut a = j;
            while a < blk_end {
                if a + 72 < blk_end {
                    _mm_prefetch::<_MM_HINT_T0>(y.as_ptr().add(a + 64).cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(y.as_ptr().add(a + 72).cast::<i8>());
                    if WITH_PREV {
                        if let Some(p_slice) = pv {
                            _mm_prefetch::<_MM_HINT_T0>(p_slice.as_ptr().add(a + 64).cast::<i8>());
                            _mm_prefetch::<_MM_HINT_T0>(p_slice.as_ptr().add(a + 72).cast::<i8>());
                        }
                    }
                }
                let ev0 = _mm512_loadu_pd(eta.as_ptr().add(a));
                let ev1 = _mm512_loadu_pd(eta.as_ptr().add(a + 8));
                let ee0 = super::family::exp_pd_avx512(ev0);
                let ee1 = super::family::exp_pd_avx512(ev1);
                let m0 = _mm512_mask_mov_pd(mu_min, _mm512_cmp_pd_mask::<_CMP_GE_OQ>(ee0, mu_min), ee0);
                let m1 = _mm512_mask_mov_pd(mu_min, _mm512_cmp_pd_mask::<_CMP_GE_OQ>(ee1, mu_min), ee1);
                _mm512_storeu_pd(mu.as_mut_ptr().add(a), m0);
                _mm512_storeu_pd(mu.as_mut_ptr().add(a + 8), m1);
                a += 16;
            }
            // Sub-loop B: deviance + stats + drift from L1-hot `eta`, `mu`, `y`, `prev_w` with zero exp constants live.
            let mut b = j;
            while b < blk_end {
                let ev0 = _mm512_loadu_pd(eta.as_ptr().add(b));
                let m0 = _mm512_loadu_pd(mu.as_ptr().add(b));
                let yv0 = _mm512_loadu_pd(y.as_ptr().add(b));
                let dv0 = finish8_m!(b, ev0, m0, yv0);
                v_acc = _mm512_add_pd(v_acc, dv0);
                let ev1 = _mm512_loadu_pd(eta.as_ptr().add(b + 8));
                let m1 = _mm512_loadu_pd(mu.as_ptr().add(b + 8));
                let yv1 = _mm512_loadu_pd(y.as_ptr().add(b + 8));
                let dv1 = finish8_m!(b + 8, ev1, m1, yv1);
                v_acc = _mm512_add_pd(v_acc, dv1);
                b += 16;
            }
        }
        j = blk_end;
    }
    while j + 8 <= n {
        // SAFETY: `j + 8 <= n` for `eta`, `y`, `mu` (and `lny`/`prev_w` when enabled).
        unsafe {
            let ev = _mm512_loadu_pd(eta.as_ptr().add(j));
            let ee = super::family::exp_pd_avx512(ev);
            let m = _mm512_mask_mov_pd(mu_min, _mm512_cmp_pd_mask::<_CMP_GE_OQ>(ee, mu_min), ee);
            _mm512_storeu_pd(mu.as_mut_ptr().add(j), m);
            let yv = _mm512_loadu_pd(y.as_ptr().add(j));
            let dv = finish8_m!(j, ev, m, yv);
            v_acc = _mm512_add_pd(v_acc, dv);
        }
        j += 8;
    }
    if j + 4 <= n {
        const K4: __mmask8 = 0x0F;
        // SAFETY: `j + 4 <= n` and `K4 = 0x0F` restricts memory access to lanes `0..4`.
        unsafe {
            let ev = _mm512_maskz_loadu_pd(K4, eta.as_ptr().add(j));
            let ee = super::family::exp_pd_avx512(ev);
            let yv = _mm512_maskz_loadu_pd(K4, y.as_ptr().add(j));
            nonfin_mask |= _mm512_mask_fpclass_pd_mask::<0x99>(K4, ev);
            vmin_all = _mm512_mask_min_pd(vmin_all, K4, ev, vmin_all);
            let pos = _mm512_mask_cmp_pd_mask::<_CMP_GT_OQ>(K4, yv, zero);
            let is_zero = _mm512_mask_cmp_pd_mask::<_CMP_EQ_OQ>(K4, yv, zero);
            vmin_pos = _mm512_mask_min_pd(vmin_pos, pos, ev, vmin_pos);
            vmin_zero = _mm512_mask_min_pd(vmin_zero, is_zero, ev, vmin_zero);

            let ge_min = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(ee, mu_min);
            let m = _mm512_mask_mov_pd(mu_min, ge_min, ee);
            _mm512_mask_storeu_pd(mu.as_mut_ptr().add(j), K4, m);
            w_bad_mask |= _mm512_mask_fpclass_pd_mask::<0xDF>(K4, m);

            let d1 = _mm512_sub_pd(m, yv);
            let dv = if NO_LNY {
                let masked_ev = _mm512_maskz_mov_pd(pos, ev);
                _mm512_fnmadd_pd(yv, masked_ev, d1)
            } else if pos != 0 {
                let lv = _mm512_maskz_loadu_pd(K4, lny.as_ptr().add(j));
                let d2 = _mm512_mul_pd(yv, _mm512_maskz_sub_pd(pos, lv, ev));
                _mm512_mask_add_pd(d1, pos, d1, d2)
            } else {
                d1
            };
            v_acc = _mm512_mask_add_pd(v_acc, K4, v_acc, dv);

            if WANT_WSQ {
                let rw = _mm512_sub_pd(yv, m);
                v_wsq = _mm512_mask3_fmadd_pd(_mm512_div_pd(rw, m), rw, v_wsq, K4);
            }
            if WITH_PREV {
                if let Some(p_slice) = pv {
                    let ov = _mm512_mask_loadu_pd(_mm512_set1_pd(1.0), K4, p_slice.as_ptr().add(j));
                    if WANT_RATIO {
                        let q = _mm512_div_pd(m, ov);
                        vlo = _mm512_mask_min_pd(vlo, K4, q, vlo);
                        vhi = _mm512_mask_max_pd(vhi, K4, q, vhi);
                    }
                    if WANT_L1 {
                        let diff = _mm512_sub_pd(_mm512_max_pd(m, ov), _mm512_min_pd(ov, m));
                        v_l1 = _mm512_mask_add_pd(v_l1, K4, v_l1, diff);
                        v_ws_prev = _mm512_mask_add_pd(v_ws_prev, K4, v_ws_prev, ov);
                    }
                }
            } else if WANT_RATIO {
                vlo = _mm512_mask_min_pd(vlo, K4, m, vlo);
                vhi = _mm512_mask_max_pd(vhi, K4, m, vhi);
            }
        }
        j += 4;
    }
    let mut all_finite = nonfin_mask == 0;
    let mut w_ok = w_bad_mask == 0;
    let mut t8 = crate::par::Align64([0.0f64; 8]);
    let sum8 = |v: __m512d, buf: &mut crate::par::Align64<8>| -> f64 {
        // SAFETY: `buf` holds 8 aligned `f64` elements.
        unsafe { _mm512_store_pd(buf.0.as_mut_ptr(), v) };
        ((buf.0[0] + buf.0[1]) + (buf.0[2] + buf.0[3])) + ((buf.0[4] + buf.0[5]) + (buf.0[6] + buf.0[7]))
    };
    let mut acc = sum8(v_acc, &mut t8);
    let mut acc_wsq = if WANT_WSQ { sum8(v_wsq, &mut t8) } else { 0.0 };
    let (mut acc_l1, mut acc_ws_prev) = if WITH_PREV && WANT_L1 {
        (sum8(v_l1, &mut t8), sum8(v_ws_prev, &mut t8))
    } else {
        (0.0, 0.0)
    };
    // SAFETY: `t8` holds 8 aligned `f64` elements.
    unsafe { _mm512_store_pd(t8.0.as_mut_ptr(), vmin_pos) };
    let mut min_pos = f64::INFINITY;
    for v in t8.0 {
        min_pos = min_pos.min(v);
    }
    // SAFETY: `t8` holds 8 aligned `f64` elements.
    unsafe { _mm512_store_pd(t8.0.as_mut_ptr(), vmin_zero) };
    let mut min_zero = f64::INFINITY;
    for v in t8.0 {
        min_zero = min_zero.min(v);
    }
    // SAFETY: `t8` holds 8 aligned `f64` elements.
    unsafe { _mm512_store_pd(t8.0.as_mut_ptr(), vmin_all) };
    let mut min_all = f64::INFINITY;
    for v in t8.0 {
        min_all = min_all.min(v);
    }
    let mut lo = f64::INFINITY;
    let mut hi = 0.0f64;
    if WANT_RATIO {
        // SAFETY: `t8` holds 8 aligned `f64` elements.
        unsafe { _mm512_store_pd(t8.0.as_mut_ptr(), vlo) };
        for v in t8.0 {
            lo = lo.min(v);
        }
        // SAFETY: `t8` holds 8 aligned `f64` elements.
        unsafe { _mm512_store_pd(t8.0.as_mut_ptr(), vhi) };
        for v in t8.0 {
            hi = hi.max(v);
        }
    }
    for i in j..n {
        let ev = eta[i];
        let yi = y[i];
        all_finite &= ev.is_finite();
        min_all = min_all.min(ev);
        if yi > 0.0 {
            min_pos = min_pos.min(ev);
        } else if yi == 0.0 {
            min_zero = min_zero.min(ev);
        }
        let (mi, di) = if NO_LNY {
            let mi = family::mean(Family::Poisson, ev);
            let di = (mi - yi) - if yi > 0.0 { yi * ev } else { 0.0 };
            (mi, di)
        } else {
            mu_dev(Family::Poisson, ev, yi, 1.0, lny[i])
        };
        mu[i] = mi;
        w_ok &= mi.is_finite() && mi > 0.0;
        acc += di;
        if WANT_WSQ {
            let rw = yi - mi;
            acc_wsq += (rw / mi) * rw;
        }
        if WITH_PREV {
            if let Some(pv) = prev_w {
                let ov = pv[i];
                if WANT_RATIO {
                    let q = mi / ov;
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
                if WANT_L1 {
                    acc_l1 += (mi - ov).abs();
                    acc_ws_prev += ov;
                }
            }
        } else if WANT_RATIO {
            lo = lo.min(mi);
            hi = hi.max(mi);
        }
    }
    MuDevDriftStats {
        dev: acc,
        min_pos,
        min_zero,
        min_all,
        all_finite,
        w_ok,
        lo,
        hi,
        l1: acc_l1,
        ws_prev: acc_ws_prev,
        wsq: acc_wsq,
    }
}

/// Dispatches unweighted Poisson stats + weight-drift accumulation on AVX-512F+DQ+VL CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[allow(clippy::too_many_arguments)]
unsafe fn mu_dev_poisson_unweighted_stats_drift_avx512(
    eta: &[f64],
    y: &[f64],
    lny: &[f64],
    prev_w: Option<&[f64]>,
    want_ratio: bool,
    want_l1: bool,
    want_wsq: bool,
    mu: &mut [f64],
) -> MuDevDriftStats {
    let no_lny = lny.is_empty();
    macro_rules! go_wsq {
        ($wp:expr, $wr:expr, $wl:expr, $pw:expr) => {
            match (want_wsq, no_lny) {
                (true, true) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx512_inner::<$wp, $wr, $wl, true, true>(eta, y, lny, $pw, mu) },
                (true, false) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx512_inner::<$wp, $wr, $wl, true, false>(eta, y, lny, $pw, mu) },
                (false, true) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx512_inner::<$wp, $wr, $wl, false, true>(eta, y, lny, $pw, mu) },
                (false, false) => unsafe { mu_dev_poisson_unweighted_stats_drift_avx512_inner::<$wp, $wr, $wl, false, false>(eta, y, lny, $pw, mu) },
            }
        };
    }
    match (prev_w, want_ratio, want_l1) {
        (_, false, false) | (None, false, _) => go_wsq!(false, false, false, None),
        (None, true, _) => go_wsq!(false, true, false, None),
        (Some(pv), true, false) => go_wsq!(true, true, false, Some(pv)),
        (Some(pv), false, true) => go_wsq!(true, false, true, Some(pv)),
        (Some(pv), true, true) => go_wsq!(true, true, true, Some(pv)),
    }
}

/// Fused unweighted Poisson `mu`, deviance sum, `(min_pos, min_zero, min_all)`, `all_finite`,
/// optional weight-drift statistics, and optional `wsq = sum (y - mu)^2 / mu` for unseparated
/// unweighted rows with zero offset.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mu_dev_poisson_unweighted_stats_drift(
    eta: &[f64],
    y: &[f64],
    lny: &[f64],
    prev_w: Option<&[f64]>,
    want_ratio: bool,
    want_l1: bool,
    want_wsq: bool,
    mu: &mut [f64],
) -> MuDevDriftStats {
    let n = eta.len();
    assert!(
        y.len() >= n && (lny.is_empty() || lny.len() >= n) && mu.len() >= n && prev_w.is_none_or(|p| p.len() >= n),
        "mu_dev_poisson_unweighted_stats_drift: slice length mismatch"
    );
    #[cfg(target_arch = "x86_64")]
    if par::has_avx512() {
        // SAFETY: CPU has AVX-512F+DQ+VL and slice lengths `>= eta.len()` (or empty `lny`) are asserted above.
        return unsafe { mu_dev_poisson_unweighted_stats_drift_avx512(eta, y, lny, prev_w, want_ratio, want_l1, want_wsq, mu) };
    }
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: CPU has AVX2/FMA and slice lengths `>= eta.len()` (or empty `lny`) are asserted above.
        return unsafe { mu_dev_poisson_unweighted_stats_drift_avx2(eta, y, lny, prev_w, want_ratio, want_l1, want_wsq, mu) };
    }
    let no_lny = lny.is_empty();
    let mut acc = 0.0f64;
    let mut min_pos = f64::INFINITY;
    let mut min_zero = f64::INFINITY;
    let mut min_all = f64::INFINITY;
    let mut all_finite = true;
    let mut w_ok = true;
    let mut lo = f64::INFINITY;
    let mut hi = 0.0f64;
    let mut l1 = 0.0f64;
    let mut ws_prev = 0.0f64;
    let mut wsq = 0.0f64;
    for i in 0..n {
        let ev = eta[i];
        let yi = y[i];
        all_finite &= ev.is_finite();
        min_all = min_all.min(ev);
        if yi > 0.0 {
            min_pos = min_pos.min(ev);
        } else if yi == 0.0 {
            min_zero = min_zero.min(ev);
        }
        let (mi, di) = if no_lny {
            let mi = family::mean(Family::Poisson, ev);
            let di = (mi - yi) - if yi > 0.0 { yi * ev } else { 0.0 };
            (mi, di)
        } else {
            mu_dev(Family::Poisson, ev, yi, 1.0, lny[i])
        };
        mu[i] = mi;
        w_ok &= mi.is_finite() && mi > 0.0;
        acc += di;
        if want_wsq {
            let rw = yi - mi;
            wsq += (rw / mi) * rw;
        }
        match prev_w {
            Some(pv) => {
                let ov = pv[i];
                if want_ratio {
                    let q = mi / ov;
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
                if want_l1 {
                    l1 += (mi - ov).abs();
                    ws_prev += ov;
                }
            }
            None => {
                if want_ratio {
                    lo = lo.min(mi);
                    hi = hi.max(mi);
                }
            }
        }
    }
    MuDevDriftStats {
        dev: acc,
        min_pos,
        min_zero,
        min_all,
        all_finite,
        w_ok,
        lo,
        hi,
        l1,
        ws_prev,
        wsq,
    }
}

/// [`mu_dev_rows`] with the widest vectors of the CPU.
#[inline]
fn mu_dev_block(fam: Family, eta: &[f64], y: &[f64], w: Option<&[f64]>, lny: &[f64], mu: &mut [f64], dev: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if par::has_avx2_fma() {
            // SAFETY: the CPU has AVX2 and FMA.
            return unsafe { mu_dev_rows_avx2(fam, eta, y, w, lny, mu, dev) };
        }
    }
    mu_dev_rows(fam, eta, y, w, lny, mu, dev)
}

/// mu of the rows `base..base + eta.len()` from their eta (separated rows pinned to the boundary)
/// and the sum of the rows' deviance terms, added in row order. Shared by [`update_mu_deviance`]
/// and the fused pass of [`irls`], so both compute identical values.
pub(crate) fn mu_dev_chunk(fam: Family, d: &GlmData, base: usize, eta: &[f64], sep: Option<&[bool]>, lny: &[f64], mu: &mut [f64]) -> f64 {
    mu_dev_slices(fam, &d.y, d.tw.as_deref(), base, eta, sep, lny, mu)
}

/// Computes `mu` and deviance for rows `base..base + eta.len()`.
/// `y`, `tw`, and `lny` are full-sample slices; `eta`, `mu`, and `sep` cover only `[base..]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mu_dev_slices(
    fam: Family,
    y: &[f64],
    tw: Option<&[f64]>,
    base: usize,
    eta: &[f64],
    sep: Option<&[bool]>,
    lny: &[f64],
    mu: &mut [f64],
) -> f64 {
    let no_lny = lny.is_empty();
    #[cfg(target_arch = "x86_64")]
    if fam == Family::Poisson && tw.is_none() && par::has_avx512() && !sep.is_some_and(|s| s.iter().any(|&b| b)) {
        let n = eta.len();
        if no_lny {
            // SAFETY: CPU has AVX-512F+DQ+VL and slices cover `0..n` / `base..base + n`.
            return unsafe { mu_dev_poisson_unweighted_avx512::<true>(eta, &y[base..base + n], &[][..], mu) };
        }
        // SAFETY: CPU has AVX-512F+DQ+VL and slices cover `0..n` / `base..base + n`.
        return unsafe { mu_dev_poisson_unweighted_avx512::<false>(eta, &y[base..base + n], &lny[base..base + n], mu) };
    }
    #[cfg(target_arch = "x86_64")]
    if fam == Family::Poisson && tw.is_none() && par::has_avx2_fma() && !sep.is_some_and(|s| s.iter().any(|&b| b)) {
        let n = eta.len();
        if no_lny {
            // SAFETY: CPU has AVX2/FMA and slices cover `0..n` / `base..base + n`.
            return unsafe { mu_dev_poisson_unweighted_avx2::<true>(eta, &y[base..base + n], &[][..], mu) };
        }
        // SAFETY: CPU has AVX2/FMA and slices cover `0..n` / `base..base + n`.
        return unsafe { mu_dev_poisson_unweighted_avx2::<false>(eta, &y[base..base + n], &lny[base..base + n], mu) };
    }
    let logit = fam == Family::Logit;
    let mut dev = [0.0; ROW_BLOCK];
    let mut acc = 0.0;
    for (b, (ec, mc)) in eta.chunks(ROW_BLOCK).zip(mu.chunks_mut(ROW_BLOCK)).enumerate() {
        let rows = base + b * ROW_BLOCK..base + b * ROW_BLOCK + ec.len();
        let (yc, wc) = (&y[rows.clone()], tw.map(|t| &t[rows.clone()]));
        let lc = if logit || no_lny { &[][..] } else { &lny[rows.clone()] };
        mu_dev_block(fam, ec, yc, wc, lc, mc, &mut dev);
        if let Some(sep) = sep {
            for j in (0..ec.len()).filter(|&j| sep[b * ROW_BLOCK + j]) {
                mc[j] = if logit && yc[j] > 0.0 { 1.0 - MU_MIN } else { MU_MIN };
                if !logit {
                    let wi = wc.map_or(1.0, |w| w[j]);
                    dev[j] = if no_lny {
                        wi * ((mc[j] - yc[j]) - if yc[j] > 0.0 { yc[j] * ec[j] } else { 0.0 })
                    } else {
                        poisson_dev(mc[j], ec[j], yc[j], wi, lc[j])
                    };
                }
            }
        }
        for v in &dev[..ec.len()] {
            acc += v;
        }
    }
    acc
}

/// mu from eta with the separated observations pinned to the boundary, and the deviance of the new
/// mu (standardized scale) in the same pass. Each fixed chunk sums its rows in order and the chunk
/// sums are added in chunk order, so the result does not depend on the thread count.
pub(crate) fn update_mu_deviance(fam: Family, d: &GlmData, eta: &[f64], sep: Option<&[bool]>, lny: &[f64], mu: &mut [f64], pool: &Pool) -> f64 {
    let chunk = |(c, mc): (usize, &mut [f64])| {
        let base = c * CHUNK;
        mu_dev_chunk(fam, d, base, &eta[base..base + mc.len()], sep.map(|s| &s[base..base + mc.len()]), lny, mc)
    };
    let total = if d.n <= CHUNK || pool.threads() <= 1 {
        mu.chunks_mut(CHUNK).enumerate().map(chunk).fold(0.0, |a, p| a + p)
    } else {
        let parts: Vec<f64> = pool.install(|| mu.par_chunks_mut(CHUNK).enumerate().map(chunk).collect());
        parts.iter().fold(0.0, |a, p| a + p)
    };
    finish_deviance(total, d.n)
}

/// Largest step of an iteration in the linear predictor, over all rows but those whose fitted mean goes to
/// an outcome of 0 (logit: or 1) by more than 1/2 (separated ones).
fn max_step(d: &GlmData, old: &[f64], new: &[f64], pool: &Pool) -> f64 {
    par::map_chunks(pool, d.n, CHUNK, |_, range| {
        let mut top = 0.0f64;
        for i in range {
            let (y, step) = (d.y[i], new[i] - old[i]);
            let leaves = y == 0.0 && step < -0.5 || d.family == Family::Logit && y > 0.0 && step > 0.5;
            if !leaves {
                top = top.max(step.abs());
            }
        }
        top
    })
    .into_iter()
    .fold(0.0, f64::max)
}

/// Tightest inner tolerance that IRLS falls back on when its last step does not settle.
const TIGHTEST_INNER_TOL: f64 = 1e-14;

/// Runs IRLS from `mu` (updated in place, as are `eta`) until convergence.
pub(crate) fn irls(
    abs: &mut dyn Absorber,
    d: &GlmData,
    mu: &mut [f64],
    eta: &mut [f64],
    c: &IrlsCfg,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<IrlsOut, RfError> {
    let fam = d.family;
    let n = d.n;
    let k = d.k;
    let r = 1 + k;
    let do_censor = fam == Family::Poisson && !c.fixest && c.ml_ltol.is_none();
    if c.from_eta {
        // `mu` follows below.
    } else if n <= CHUNK || pool.threads() <= 1 {
        if do_censor {
            censor_mu(mu, &d.y);
        }
        for (e, &m) in eta.iter_mut().zip(mu.iter()) {
            *e = family::link(fam, m);
        }
    } else {
        pool.install(|| {
            mu.par_chunks_mut(CHUNK).zip(eta.par_chunks_mut(CHUNK)).zip(d.y.par_chunks(CHUNK)).for_each(|((mc, ec), yc)| {
                if do_censor {
                    censor_mu(mc, yc);
                }
                for (e, &m) in ec.iter_mut().zip(mc.iter()) {
                    *e = family::link(fam, m);
                }
            })
        });
    }
    let log_septol = MU_TOL.ln();
    let mut xcols: Vec<usize> = (1..r).collect();
    let mut excluded = vec![false; k];
    let rule = match c.collinear {
        GlmCollinear::Ppmlhdfe => None,
        GlmCollinear::Fixest { tol } => Some((tol, true)),
        GlmCollinear::Pyfixest { tol } => Some((tol, false)),
    };
    let mut tol_in = c.start_tol;
    // Final inner tolerance: tightened when the last step does not settle for its noise.
    let mut highest = c.highest;
    let mut alt_tol = f64::NAN;
    let mut hist = [f64::NAN; 3];
    let mut eps = f64::NAN;
    let mut dev = f64::NAN;
    let mut ok = 0usize;
    let mut sep = if c.check_sep { vec![false; n] } else { Vec::new() };
    let mut n_sep = 0usize;
    let mut subiter = 0usize;
    let (mut unsettled, mut waited) = (0.0f64, 0usize);
    let mut warm: Option<FeCoefs> = None;
    let mut old_eta = par::alloc_par(n, 0.0, pool)?;
    let mut z = par::alloc_par(n, 0.0, pool)?;
    let mut w = par::alloc_par(n, 0.0, pool)?;
    let mut block = par::alloc_par(n * r, 0.0, pool)?;
    let mut resid = par::alloc_par(n, 0.0, pool)?;
    let lny = ln_y(fam, &d.y, pool)?;
    let ztol = c.tol.min(1e-12);
    let x_has_tiny = if d.x.len() <= CHUNK || pool.threads() <= 1 {
        d.x.iter().any(|&v| v != 0.0 && v.abs() <= ztol)
    } else {
        pool.install(|| d.x.par_chunks(CHUNK).any(|ch| ch.iter().any(|&v| v != 0.0 && v.abs() <= ztol)))
    };
    // fixest: the deviance before the first iteration is that of eta = 1e-5 without the offset,
    // and the first step halves toward fitted values 1e-5 (plus the offset); on the
    // standardized scale eta shifts by -ln sd_y.
    let shift0 = if c.fixest { 1e-5 - c.sd_y.ln() } else { 0.0 };
    if c.from_eta {
        update_mu_deviance(fam, d, eta, None, &lny, mu, pool);
    }
    let dev0 = if c.fixest {
        let parts = par::map_chunks(pool, n, CHUNK, |_, range| {
            let mut acc = 0.0;
            for i in range {
                acc += mu_dev(fam, shift0, d.y[i], d.tw.as_deref().map_or(1.0, |t| t[i]), lny.get(i).copied().unwrap_or(0.0)).1;
            }
            acc
        });
        finish_deviance(parts.iter().fold(0.0, |a, p| a + p), d.n)
    } else if c.init_mean {
        update_mu_deviance(fam, d, eta, None, &lny, mu, pool)
    } else {
        f64::NAN
    };
    let mut dev_trace = if c.init_mean { vec![dev0 * c.sd_y] } else { Vec::new() };
    let noise = std::cell::OnceCell::new();
    let noise = || *noise.get_or_init(|| deviance_noise(d, pool));
    let mut iter = 0usize;
    loop {
        iter += 1;
        if iter > c.maxiter {
            return Err(RfError::Code(430, format!("Failed to converge in {} iterations (eps={})", c.maxiter, fmt_e(eps, 6))));
        }
        ctx.check()?;
        let mut t_phase = std::time::Instant::now();
        let predicted = predict_eps(&mut hist, eps);
        // ppmlhdfe `iter_fast_solver` (normal equations while far from convergence).
        // (Mata: a missing prediction compares as +inf, so it allows the fast solver.)
        // Never stay on the fast solver once `eps < c.tol` (including `eps == 0.0`, where
        // `predict_eps` yields `NaN` and would otherwise trap `tol_in > c.tol * 11.0` forever).
        let fast = k > 0
            && c.ml_ltol.is_none()
            && tol_in > c.tol * 11.0
            && (eps.is_nan() || eps >= c.tol)
            && (predicted.is_nan() || predicted > c.tol);

        if c.low_means && fam == Family::Poisson {
            pool.install(|| {
                mu.par_iter_mut().zip(eta.par_iter()).filter(|(m, _)| **m <= MU_MIN).for_each(|(m, e)| *m = family::exp(*e).max(LOW_MEAN));
            });
        }

        // (a) weights, (b) working variable, written with X into the [z, X] block (values within
        // ztol of 0 edited to 0, Mata `_edittozerotol`). Fixed chunks of plain loops.
        let tw = d.tw.as_deref();
        let off = d.off.as_deref();
        let fill_chunk = |base: usize, bc: &mut [f64], wc: &mut [f64], zc: &mut [f64]| {
            if k == 1 {
                for (j, ((row, wi), zi)) in bc.chunks_exact_mut(2).zip(wc.iter_mut()).zip(zc.iter_mut()).enumerate() {
                    let i = base + j;
                    *wi = tw.map_or(1.0, |t| t[i]) * family::irls_weight(fam, mu[i]);
                    let e = eta[i] - off.map_or(0.0, |o| o[i]);
                    let zval = family::working(fam, e, d.y[i], mu[i]);
                    *zi = zval;
                    row[0] = if zval.abs() <= ztol { 0.0 } else { zval };
                    let xv = d.x[i];
                    row[1] = if x_has_tiny && xv.abs() <= ztol { 0.0 } else { xv };
                }
                return;
            }
            for (j, ((row, wi), zi)) in bc.chunks_exact_mut(r).zip(wc.iter_mut()).zip(zc.iter_mut()).enumerate() {
                let i = base + j;
                *wi = tw.map_or(1.0, |t| t[i]) * family::irls_weight(fam, mu[i]);
                let e = eta[i] - off.map_or(0.0, |o| o[i]);
                let zval = family::working(fam, e, d.y[i], mu[i]);
                *zi = zval;
                row[0] = if zval.abs() <= ztol { 0.0 } else { zval };
                row[1..].copy_from_slice(&d.x[i * k..(i + 1) * k]);
                if x_has_tiny {
                    for v in &mut row[1..] {
                        if v.abs() <= ztol {
                            *v = 0.0;
                        }
                    }
                }
            }
        };
        if n <= CHUNK || pool.threads() <= 1 {
            fill_chunk(0, &mut block, &mut w, &mut z);
        } else {
            pool.install(|| {
                block.par_chunks_mut(CHUNK * r).zip(w.par_chunks_mut(CHUNK).zip(z.par_chunks_mut(CHUNK))).enumerate().for_each(
                    |(ci, (bc, (wc, zc)))| fill_chunk(ci * CHUNK, bc, wc, zc),
                )
            });
        }
        crate::solve::log_phase(ctx, &mut t_phase, "irls: weights, working var");
        let (info_exact, info_iters, info_coefs) = if c.partial_out {
            abs.set_weights(Some(&w), pool, ctx)?;
            crate::solve::log_phase(ctx, &mut t_phase, "irls: set weights");

            // (c)-(d) residualize [z, X].
            let opts = SolveOpts { tol: tol_in, maxiter: c.inner_maxiter, want_coefs: true };
            let info = abs.residualize(&mut block, r, &opts, warm.as_ref(), pool, ctx)?;
            edit_to_zero(&mut block, ztol, pool);
            crate::solve::log_phase(ctx, &mut t_phase, "irls: residualize");
            subiter += info.iterations;
            (info.exact, info.iterations, info.coefs)
        } else {
            (true, 0, None)
        };
        warm = info_coefs;
        let mut cached_wgram: Option<Vec<f64>> = None;
        // The first iteration decides the fixest / pyfixest collinearity. The outcome on the
        // residualized X stands unless the solve error could change it; then the block is
        // residualized again at the final tolerance (its error lies in the FE space, so this
        // yields the exactly residualized block to that tolerance).
        if let Some((ctol, weighted)) = rule.filter(|_| iter == 1 && k > 0) {
            let ctol = ctol.max(f64::MIN_POSITIVE);
            let wr = weighted.then_some(w.as_slice());
            let size = sizes(d, wr, pool);
            let (raw, g0) = collin_gram(&block, r, wr, d, &size, c.sd_y, pool);
            let certain = if info_exact {
                Some(chol_collin(&raw, k, ctol).0)
            } else {
                // Errors in the metric of `raw`; the unweighted norm of a W-norm error is at most
                // sqrt(max w / min w) times larger relative to the column.
                let spread = if weighted { 1.0 } else { weight_spread(&w, pool) };
                let err: Vec<f64> = (0..k).map(|j| COLLIN_MARGIN * tol_in * spread * raw[j * k + j].sqrt()).collect();
                chol_collin_certain(&raw, k, ctol, &err)
            };
            excluded = match certain {
                Some(e) => {
                    if weighted {
                        cached_wgram = Some(g0);
                    }
                    e
                }
                None => {
                    let opts = SolveOpts { tol: tol_in.min(c.highest), maxiter: c.inner_maxiter, want_coefs: false };
                    subiter += abs.residualize(&mut block, r, &opts, None, pool, ctx)?.iterations;
                    edit_to_zero(&mut block, ztol, pool);
                    let (raw2, g2) = collin_gram(&block, r, wr, d, &size, c.sd_y, pool);
                    if weighted {
                        cached_wgram = Some(g2);
                    }
                    chol_collin(&raw2, k, ctol).0
                }
            };
            xcols = (1..r).filter(|&j| !excluded[j - 1]).collect();
        }

        let mut beta = if k == 0 {
            Vec::new()
        } else if xcols.len() < k {
            // Excluded columns: coefficient 0, the kept ones as below.
            let kept = if fast {
                let g = cached_wgram.unwrap_or_else(|| stats::gram(&block, r, Some(&w), pool).0);
                let cols: Vec<usize> = std::iter::once(0).chain(xcols.iter().copied()).collect();
                let sub: Vec<f64> = cols.iter().flat_map(|&a| cols.iter().map(|&b| g[a * r + b]).collect::<Vec<_>>()).collect();
                wls::normal_coefs(&sub, cols.len())
            } else {
                wls::qr_coefs(&block, r, 0, &xcols, Some(&w), pool)
            };
            let mut b = vec![0.0; k];
            for (&j, v) in xcols.iter().zip(kept) {
                b[j - 1] = v;
            }
            b
        } else if fast {
            let g = cached_wgram.unwrap_or_else(|| stats::gram(&block, r, Some(&w), pool).0);
            wls::normal_coefs(&g, r)
        } else {
            wls::qr_coefs(&block, r, 0, &xcols, Some(&w), pool)
        };
        crate::solve::log_phase(ctx, &mut t_phase, "irls: coefficients");

        // (e) working residuals and eta = z - resid (+ offset), keeping the previous eta; without
        // the mu separation check (which needs the new eta bounds first), (f) mu and the deviance terms
        // in the same pass (same per-row arithmetic and chunk sums as update_mu_deviance). When checking
        // separation, accumulate `(min_pos, max_zero)` bounds in this pass too.
        let fused = !c.check_sep;
        let anchor_iter1 = c.fixest && iter == 1;
        let y = &d.y;
        let step_chunk = |base: usize, rc: &mut [f64], ec: &mut [f64], mut oc: Option<&mut [f64]>, mc: &mut [f64]| -> (f64, f64, f64) {
            let (mut mp, mut mz) = (f64::INFINITY, f64::NEG_INFINITY);
            if k == 1 {
                let b0 = beta[0];
                for (j, (e, et)) in rc.iter_mut().zip(ec.iter_mut()).enumerate() {
                    let i = base + j;
                    let idx = i * 2;
                    let prod = 0.0 + b0 * block[idx + 1];
                    *e = block[idx] - prod;
                    let off_i = off.map_or(0.0, |o| o[i]);
                    if let Some(oc) = oc.as_deref_mut() {
                        oc[j] = if anchor_iter1 { shift0 + off_i } else { *et };
                    }
                    let new_eta = z[i] - *e + off_i;
                    *et = new_eta;
                    if c.check_sep {
                        if y[i] > 0.0 {
                            mp = mp.min(new_eta);
                        } else if y[i] == 0.0 {
                            mz = mz.max(new_eta);
                        }
                    }
                }
            } else {
                for (j, (e, et)) in rc.iter_mut().zip(ec.iter_mut()).enumerate() {
                    let i = base + j;
                    let row = &block[i * r..(i + 1) * r];
                    *e = row[0] - beta.iter().zip(&row[1..]).map(|(b, x)| b * x).sum::<f64>();
                    let off_i = off.map_or(0.0, |o| o[i]);
                    if let Some(oc) = oc.as_deref_mut() {
                        oc[j] = if anchor_iter1 { shift0 + off_i } else { *et };
                    }
                    let new_eta = z[i] - *e + off_i;
                    *et = new_eta;
                    if c.check_sep {
                        if y[i] > 0.0 {
                            mp = mp.min(new_eta);
                        } else if y[i] == 0.0 {
                            mz = mz.max(new_eta);
                        }
                    }
                }
            }
            let dev_part = if fused { mu_dev_chunk(fam, d, base, ec, None, &lny, mc) } else { 0.0 };
            (dev_part, mp, mz)
        };
        let (fused_sum, min_pos, max_zero) = if n <= CHUNK || pool.threads() <= 1 {
            let (mut total, mut mp, mut mz) = (0.0, f64::INFINITY, f64::NEG_INFINITY);
            for (ci, (((rc, ec), oc), mc)) in resid
                .chunks_mut(CHUNK)
                .zip(eta.chunks_mut(CHUNK))
                .zip(old_eta.chunks_mut(CHUNK))
                .zip(mu.chunks_mut(CHUNK))
                .enumerate()
            {
                let (s, lmp, lmz) = step_chunk(ci * CHUNK, rc, ec, Some(oc), mc);
                total += s;
                mp = mp.min(lmp);
                mz = mz.max(lmz);
            }
            (total, mp, mz)
        } else {
            let parts: Vec<(f64, f64, f64)> = pool.install(|| {
                resid
                    .par_chunks_mut(CHUNK)
                    .zip(eta.par_chunks_mut(CHUNK))
                    .zip(old_eta.par_chunks_mut(CHUNK))
                    .zip(mu.par_chunks_mut(CHUNK))
                    .enumerate()
                    .map(|(ci, (((rc, ec), oc), mc))| step_chunk(ci * CHUNK, rc, ec, Some(oc), mc))
                    .collect()
            });
            parts.into_iter().fold((0.0, f64::INFINITY, f64::NEG_INFINITY), |a, p| (a.0 + p.0, a.1.min(p.1), a.2.max(p.2)))
        };
        let sep_dev_sum = if c.check_sep {
            // ppmlhdfe: tolerance in terms of mu, made more conservative when eta is low for y > 0.
            let adj0 = log_septol + (min_pos + 5.0).min(0.0);
            // Logit: the mirror rule for y = 1 (mu within mu_tol of 1).
            let adj1 = log_septol + (-max_zero + 5.0).min(0.0);
            let sep_chunk = |ci: usize, sc: &mut [bool], mc: &mut [f64]| -> (usize, f64) {
                let base = ci * CHUNK;
                let mut cnt = 0usize;
                for (j, s) in sc.iter_mut().enumerate() {
                    let i = base + j;
                    let at_zero = y[i] == 0.0 && eta[i] <= adj0;
                    let at_one = fam == Family::Logit && y[i] > 0.0 && -eta[i] <= adj1;
                    if at_zero || at_one {
                        *s = true;
                    }
                    if *s {
                        cnt += 1;
                    }
                }
                let dev_part = mu_dev_chunk(fam, d, base, &eta[base..base + sc.len()], Some(sc), &lny, mc);
                (cnt, dev_part)
            };
            let (cnt, dev_raw) = if n <= CHUNK || pool.threads() <= 1 {
                let (mut cnt, mut dev_raw) = (0usize, 0.0);
                for (ci, (sc, mc)) in sep.chunks_mut(CHUNK).zip(mu.chunks_mut(CHUNK)).enumerate() {
                    let (c1, d1) = sep_chunk(ci, sc, mc);
                    cnt += c1;
                    dev_raw += d1;
                }
                (cnt, dev_raw)
            } else {
                let parts: Vec<(usize, f64)> = pool.install(|| {
                    sep.par_chunks_mut(CHUNK)
                        .zip(mu.par_chunks_mut(CHUNK))
                        .enumerate()
                        .map(|(ci, (sc, mc))| sep_chunk(ci, sc, mc))
                        .collect()
                });
                parts.into_iter().fold((0usize, 0.0), |a, p| (a.0 + p.0, a.1 + p.1))
            };
            n_sep = cnt;
            dev_raw
        } else {
            fused_sum
        };
        crate::solve::log_phase(ctx, &mut t_phase, "irls: eta, separation");
        // (f) mu, deviance.
        let sep_ref = c.check_sep.then_some(sep.as_slice());
        let old_dev = if (c.fixest || c.init_mean) && iter == 1 { dev0 } else { dev };
        dev = finish_deviance(sep_dev_sum, d.n);
        let mut halved = false;
        if c.fixest {
            // fixest step halving (both families): unless the deviance change is already below
            // glm.tol, a non-finite or higher deviance halves the step toward the previous eta
            // until it is finite and not higher; in the first iteration at most twice when finite,
            // otherwise at most glm.iter times.
            let evol = |dev: f64| (dev - old_dev) * c.sd_y;
            let small = |dev: f64| dev.is_finite() && (evol(dev).abs() < c.tol || evol(dev).abs() / (0.1 + (dev * c.sd_y).abs()) < c.tol);
            if !small(dev) && (!dev.is_finite() || evol(dev) > 0.0) && !(iter > 1 && dev <= old_dev + noise()) {
                let mut h = 0;
                while (!dev.is_finite() || evol(dev) > 0.0) && !(iter == 1 && dev.is_finite() && h >= 2) && h < c.maxiter {
                    pool.install(|| eta.par_iter_mut().zip(old_eta.par_iter()).for_each(|(e, o)| *e = 0.5 * (*e + o)));
                    dev = update_mu_deviance(fam, d, eta, sep_ref, &lny, mu, pool);
                    h += 1;
                }
                halved = true;
            }
        } else if c.ml_ltol.is_some() && (c.init_mean || iter > 1) {
            if dev.is_finite() && old_dev.is_finite() && dev <= old_dev {
                let d_eta: Vec<f64> = eta.iter().zip(&old_eta).map(|(e, o)| e - o).collect();
                let mut cand_eta = vec![0.0; n];
                let mut cand_mu = vec![0.0; n];
                let mut inc = 0.125f64;
                loop {
                    for i in 0..n {
                        cand_eta[i] = eta[i] + inc * d_eta[i];
                    }
                    let cdev = update_mu_deviance(fam, d, &cand_eta, None, &lny, &mut cand_mu, pool);
                    if cdev.is_finite() && cdev < dev {
                        eta.copy_from_slice(&cand_eta);
                        mu.copy_from_slice(&cand_mu);
                        dev = cdev;
                        inc *= 2.0;
                    } else {
                        break;
                    }
                }
            } else {
                let mut h = 0;
                while h < MAX_HALVINGS && (!dev.is_finite() || dev > old_dev) {
                    for i in 0..n {
                        eta[i] = 0.5 * (eta[i] + old_eta[i]);
                    }
                    dev = update_mu_deviance(fam, d, eta, None, &lny, mu, pool);
                    h += 1;
                    halved = true;
                }
            }
        } else if iter > 1 || fam == Family::Poisson {
            // Poisson steps are only pulled back when they overshoot badly (ppmlhdfe never does),
            // which a few of them can do on their way when y, the weights or the offset are very
            // uneven. The first step starts from the initial guess, whose deviance is of the order
            // of the sum of the weights: it is worked out only where the step may have gone wrong.
            let old_dev = if iter > 1 {
                old_dev
            } else if dev.is_finite() && dev <= 100.0 * d.tw.as_deref().map_or(n as f64, |t| t.iter().sum()) {
                dev
            } else {
                update_mu_deviance(fam, d, &old_eta, sep_ref, &lny, &mut vec![0.0; n], pool)
            };
            let mut h = 0;
            let allowed = if fam == Family::Logit { 1e-9 * old_dev.abs().max(1.0) } else { old_dev.abs().max(1.0) };
            let worse = |dev: f64| !dev.is_finite() || dev > old_dev + allowed;
            while h < MAX_HALVINGS && worse(dev) {
                pool.install(|| eta.par_iter_mut().zip(old_eta.par_iter()).for_each(|(e, o)| *e = 0.5 * (*e + o)));
                dev = update_mu_deviance(fam, d, eta, sep_ref, &lny, mu, pool);
                h += 1;
                halved = true;
            }
        }
        if !dev.is_finite() {
            return Err(RfError::Code(430, format!("Failed to converge: the deviance is not finite after iteration {iter}")));
        }
        dev_trace.push(dev * c.sd_y);
        crate::solve::log_phase(ctx, &mut t_phase, "irls: mu, deviance");
        let mut delta = old_dev - dev;
        if !delta.is_nan() && dev < 0.1 * delta {
            delta = dev;
        }
        if let Some(ltol) = c.ml_ltol {
            if iter > 1 {
                let denom = dev.min(old_dev).max(0.1);
                eps = delta.abs() / denom;
            }
            if (c.init_mean || iter > 1) && !halved && dev.is_finite() && old_dev.is_finite() {
                let ll_cur = c.ml_ll_const - 0.5 * dev * c.sd_y;
                let ll_prev = c.ml_ll_const - 0.5 * old_dev * c.sd_y;
                let vdiff = (ll_cur - ll_prev).abs() / (ll_cur.abs() + 1.0);
                if vdiff <= ltol {
                    let mut w_new = vec![0.0; n];
                    let mut z_score = vec![0.0; n];
                    let mut b_check = vec![0.0; n * r];
                    let mut wsum_new = 0.0;
                    let mut wz_sum = 0.0;
                    for i in 0..n {
                        let iw = family::irls_weight(fam, mu[i]);
                        let wn = tw.map_or(1.0, |t| t[i]) * iw;
                        let zs = (d.y[i] - mu[i]) / iw;
                        w_new[i] = wn;
                        z_score[i] = zs;
                        wsum_new += wn;
                        wz_sum += wn * zs;
                        b_check[i * r] = zs;
                        b_check[i * r + 1..(i + 1) * r].copy_from_slice(&d.x[i * k..(i + 1) * k]);
                    }
                    let d0 = if c.partial_out {
                        abs.set_weights(Some(&w_new), pool, ctx)?;
                        let sopts = SolveOpts { tol: c.highest, maxiter: c.inner_maxiter, want_coefs: false };
                        abs.residualize(&mut b_check, r, &sopts, None, pool, ctx)?;
                        edit_to_zero(&mut b_check, ztol, pool);
                        wz_sum / wsum_new
                    } else {
                        0.0
                    };
                    let db = if k == 0 {
                        Vec::new()
                    } else {
                        wls::qr_coefs(&b_check, r, 0, &xcols, Some(&w_new), pool)
                    };
                    let mut x_db_sq = 0.0;
                    for i in 0..n {
                        let row = &b_check[i * r..];
                        let fit: f64 = db.iter().zip(&row[1..]).map(|(b, x)| b * x).sum();
                        x_db_sq += w_new[i] * fit * fit;
                    }
                    let nr = c.sd_y * (if c.partial_out { wsum_new * d0 * d0 } else { 0.0 } + x_db_sq);
                    if nr < 1e-5 {
                        let off_ref = d.off.as_deref();
                        let emean = if c.partial_out {
                            let s: f64 = (0..n).map(|i| w_new[i] * (eta[i] - off_ref.map_or(0.0, |o| o[i]))).sum();
                            s / wsum_new
                        } else {
                            0.0
                        };
                        for i in 0..n {
                            b_check[i * r] = (eta[i] - off_ref.map_or(0.0, |o| o[i])) - emean;
                        }
                        if k > 0 {
                            beta = wls::qr_coefs(&b_check, r, 0, &xcols, Some(&w_new), pool);
                        }
                        w = w_new;
                        block = b_check;
                        resid = z_score;
                        ok += 1;
                    }
                }
            }
        } else if iter > 1 || c.fixest {
            if iter > 1 {
                let denom = dev.min(old_dev).max(0.1);
                eps = delta.abs() / denom;
                if iter >= NOISE_ITER && eps >= c.tol && (old_dev - dev).abs() <= noise() {
                    eps = 0.0;
                }
            }
            let mut settles = || {
                let Some(limit) = c.last_step else { return true };
                let step = max_step(d, &old_eta, eta, pool);
                if step <= limit {
                    unsettled = 0.0;
                    return true;
                }
                unsettled = step;
                highest = (0.1 * highest).max(TIGHTEST_INNER_TOL);
                waited += 1;
                // A run whose rows are yet to be judged may have some that fall forever.
                c.step_sep.is_some() || waited > super::separation::LAST_STEP_WAIT
            };
            let converged = if c.fixest {
                // fixest: |dev - dev_old| / (0.1 + |dev|) on the original deviance scale; an
                // iteration with step halving never converges (fixest sets dev_evol = Inf). The
                // iteration's FE solve must have been exact or at the final inner tolerance, so
                // the reported beta is as accurate as a fixest fit at fixef.tol = itol.
                let crit = if halved { f64::INFINITY } else if eps == 0.0 { 0.0 } else { ((old_dev - dev) * c.sd_y).abs() / (0.1 + (dev * c.sd_y).abs()) };
                // On samples free of separation the steps must have settled too, unlike in fixest: its
                // rule alone leaves errors up to 1e-4 in the coefficients of nearly separated ones.
                crit < c.tol && (info_exact || c.exact || tol_in <= 1.1 * c.highest) && settles()
            } else {
                // Exact inner solves (SolveInfo::exact) must not shortcut this: the iterations
                // ppmlhdfe spends tightening tol_in to `highest` also refine beta beyond eps < tol
                // (stopping at eps < tol moves beta by ~2e-6 relative on fixture p_problem1).
                eps < c.tol
                    && !fast
                    && !halved
                    && (tol_in <= 1.1 * c.highest || c.exact)
                    && settles()
            };
            if converged {
                ok += 1;
            }
        }

        if c.log {
            // `sep` is empty without the mu separation check (no row is then separated).
            let min_eta = par::map_chunks(pool, n, CHUNK, |_, range| match sep_ref {
                Some(s) => range.filter(|&i| !s[i]).map(|i| eta[i]).fold(f64::INFINITY, f64::min),
                None => eta[range].iter().copied().fold(f64::INFINITY, f64::min),
            })
            .into_iter()
            .fold(f64::INFINITY, f64::min);
            let flags = format!(
                "{}{}{}{}",
                if iter > 1 { ' ' } else { 'P' },
                if fast { ' ' } else { 'S' },
                if halved { 'H' } else { ' ' },
                if ok > 0 { 'O' } else { ' ' }
            );
            let mut line = format!(
                "{{txt}}Iteration {iter}:{{col 16}}deviance = {{res}}{:<11}{{col 39}}{{txt}}eps = {{res}}{:<9}{{txt}}{{col 55}}iters = {{res}}{}{{col 68}}{{txt}}tol ={{res}}{:>8}{{col 82}}{{txt}} min(eta) = {{res}}{:>6.2}  {{txt}}{flags}",
                fmt_e(dev * c.sd_y, 4),
                fmt_e(eps, 2),
                info_iters,
                fmt_e(tol_in, 1),
                min_eta
            );
            if n_sep > 0 {
                line.push_str(&format!("{{col 108}}{{txt}} sep.obs. = {{res}}{n_sep}"));
            }
            ctx.log(&line);
        }

        if ok >= 1 || (c.fixest && iter == c.maxiter) {
            return Ok(IrlsOut {
                iter,
                subiter,
                deviance: dev,
                dev_trace,
                block,
                w,
                beta,
                resid,
                coefs: warm,
                robust_stats: None,
                separated: sep,
                n_sep,
                tol_in,
                converged: ok >= 1,
                excluded,
                sep_candidates: Vec::new(),
                sep_verdict: None,
                sep_certified: false,
                fell: false,
                unsettled,
                eps,
            });
        }

        if highest < c.highest {
            tol_in = highest;
        }
        if c.fixest {
            // Inexact Newton: Delta dev proportional to ||Delta beta||^2, so eps^{1/2} measures the relative step and the next
            // FE solve is asked for eps^{3/2}, a cube of the step. Measured on the bench DGPs
            // (fx_simple/fx_difficult, n = 1e5 and 1e6, 2-3 FEs, glm.tol = 1e-8): 6-8 IRLS
            // iterations, as many as fixest; ppmlhdfe's schedule needs 1-2 more for the same beta.
            if iter > 1 {
                tol_in = (eps * eps.sqrt()).min(tol_in).max(highest);
            }
        } else {
            // Tighten the inner tolerance as IRLS converges (use_heuristic_tol = 1).
            if eps < tol_in {
                tol_in = (0.1 * tol_in).min(alt_tol).max(highest);
                alt_tol = 10f64.powf(-(1.0 / (0.1 * eps).max(EPS1)).log10().ceil());
            }
            if inrange(c.tol, predicted, eps) && inrange(tol_in / c.highest, 1.1, 10.1) {
                tol_in *= 0.1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict_eps_follows_ppmlhdfe_history() {
        let mut h = [f64::NAN; 3];
        assert!(predict_eps(&mut h, f64::NAN).is_nan());
        assert!(predict_eps(&mut h, f64::NAN).is_nan());
        assert!(predict_eps(&mut h, 1e-2).is_nan());
        assert!(predict_eps(&mut h, 1e-4).is_nan());
        // ln eps linear in i (slope ln 1e-2): the cubic through the origin is not exact, but
        // the forecast must be finite and below the last value.
        let p = predict_eps(&mut h, 1e-6);
        assert!(p.is_finite() && p < 1e-6, "{p}");
        assert_eq!(fmt_e(2.4064e1, 4), "2.4064e+01");
        assert_eq!(fmt_e(1e-4, 1), "1.0e-04");
        assert!(inrange(1e-8, 1e-9, f64::NAN));
        assert!(!inrange(1e-8, f64::NAN, 1.0));
    }

    #[test]
    fn mu_dev_slices_poisson_some_sep_all_false_matches_fallback() {
        let base = 7usize;
        let len = 37usize;
        let n_tot = base + len + 5;
        let y: Vec<f64> = (0..n_tot).map(|i| if i % 4 == 0 { 0.0 } else { ((i % 7) + 1) as f64 * 0.7 }).collect();
        let lny: Vec<f64> = y.iter().map(|&yi| if yi > 0.0 { yi.ln() } else { 0.0 }).collect();
        let eta: Vec<f64> = (0..len).map(|i| -12.0 + (i as f64) * 0.45).collect();
        let all_false = vec![false; len];
        let mut mixed = vec![false; len];
        mixed[5] = true;
        mixed[34] = true;

        let mut mu_none = vec![0.0; len];
        let mut mu_all_false = vec![0.0; len];
        let d_none = mu_dev_slices(Family::Poisson, &y, None, base, &eta, None, &lny, &mut mu_none);
        let d_all_false = mu_dev_slices(Family::Poisson, &y, None, base, &eta, Some(&all_false), &lny, &mut mu_all_false);
        assert_eq!(d_none.to_bits(), d_all_false.to_bits());
        assert!(mu_none.iter().zip(&mu_all_false).all(|(a, b)| a.to_bits() == b.to_bits()));

        let mut mu_mixed = vec![0.0; len];
        let d_mixed = mu_dev_slices(Family::Poisson, &y, None, base, &eta, Some(&mixed), &lny, &mut mu_mixed);
        let mut d_ref = 0.0f64;
        for i in 0..len {
            let (m_sc, di_sc) = if mixed[i] {
                let ms = MU_MIN;
                (ms, poisson_dev(ms, eta[i], y[base + i], 1.0, lny[base + i]))
            } else {
                mu_dev(Family::Poisson, eta[i], y[base + i], 1.0, lny[base + i])
            };
            assert!((mu_mixed[i] - m_sc).abs() < 1e-12 * m_sc.max(1.0), "mu[{i}]");
            d_ref += di_sc;
        }
        assert!((d_mixed - d_ref).abs() < 1e-11 * d_ref.max(1.0), "dev mixed {d_mixed} vs {d_ref}");
    }

    #[test]
    fn mu_dev_poisson_unweighted_stats_matches_scalar_and_edge_cases() {
        for n in [0usize, 1, 3, 4, 7, 15, 257] {
            let y: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { (i % 5 + 1) as f64 * 0.8 }).collect();
            let lny: Vec<f64> = y.iter().map(|&yi| if yi > 0.0 { yi.ln() } else { 0.0 }).collect();
            let eta: Vec<f64> = (0..n).map(|i| -10.0 + ((i * 7) % 19) as f64 * 0.65).collect();
            let prev_w: Vec<f64> = (0..n).map(|i| 0.25 + ((i * 11) % 13) as f64 * 0.31).collect();

            let mut mu_ref = vec![0.0; n];
            let dev_ref = if n > 0 {
                mu_dev_slices(Family::Poisson, &y, None, 0, &eta, None, &lny, &mut mu_ref)
            } else {
                0.0
            };

            let combos = [
                (false, false, false),
                (false, true, false),
                (true, true, false),
                (true, false, true),
                (true, true, true),
            ];
            for &(use_prev, want_ratio, want_l1) in &combos {
                for want_wsq in [false, true] {
                    let mut mu_got = vec![0.0; n];
                    let pw = use_prev.then_some(prev_w.as_slice());
                    let ds = mu_dev_poisson_unweighted_stats_drift(&eta, &y, &lny, pw, want_ratio, want_l1, want_wsq, &mut mu_got);

                    let mut mp_ref = f64::INFINITY;
                    let mut mz_ref = f64::INFINITY;
                    let mut ma_ref = f64::INFINITY;
                    let mut lo_ref = f64::INFINITY;
                    let mut hi_ref = 0.0f64;
                    let mut l1_ref = 0.0f64;
                    let mut wsp_ref = 0.0f64;
                    let mut wsq_ref = 0.0f64;
                    for i in 0..n {
                        ma_ref = ma_ref.min(eta[i]);
                        if y[i] > 0.0 {
                            mp_ref = mp_ref.min(eta[i]);
                        } else if y[i] == 0.0 {
                            mz_ref = mz_ref.min(eta[i]);
                        }
                        let mi = mu_ref[i];
                        match pw {
                            Some(pv) => {
                                let ov = pv[i];
                                if want_ratio {
                                    let q = mi / ov;
                                    lo_ref = lo_ref.min(q);
                                    hi_ref = hi_ref.max(q);
                                }
                                if want_l1 {
                                    l1_ref += (mi - ov).abs();
                                    wsp_ref += ov;
                                }
                            }
                            None => {
                                if want_ratio {
                                    lo_ref = lo_ref.min(mi);
                                    hi_ref = hi_ref.max(mi);
                                }
                            }
                        }
                        if want_wsq {
                            let rw = y[i] - mi;
                            wsq_ref += (rw / mi) * rw;
                        }
                    }
                    assert!(ds.all_finite);
                    assert_eq!(ds.dev.to_bits(), dev_ref.to_bits(), "dev n={n} {use_prev}/{want_ratio}/{want_l1}/{want_wsq}");
                    assert_eq!(ds.min_pos.to_bits(), mp_ref.to_bits());
                    assert_eq!(ds.min_zero.to_bits(), mz_ref.to_bits());
                    assert_eq!(ds.min_all.to_bits(), ma_ref.to_bits());
                    assert_eq!(ds.lo.to_bits(), lo_ref.to_bits(), "lo n={n} {use_prev}/{want_ratio}/{want_l1}/{want_wsq}");
                    assert_eq!(ds.hi.to_bits(), hi_ref.to_bits(), "hi n={n} {use_prev}/{want_ratio}/{want_l1}/{want_wsq}");
                    if !want_l1 || !use_prev {
                        assert_eq!(ds.l1.to_bits(), 0.0f64.to_bits(), "l1 zero n={n}");
                        assert_eq!(ds.ws_prev.to_bits(), 0.0f64.to_bits(), "wsp zero n={n}");
                    } else {
                        assert!((ds.l1 - l1_ref).abs() <= 1e-13 * l1_ref.max(1.0), "l1 n={n} got={} ref={}", ds.l1, l1_ref);
                        assert!((ds.ws_prev - wsp_ref).abs() <= 1e-13 * wsp_ref.max(1.0), "wsp n={n} got={} ref={}", ds.ws_prev, wsp_ref);
                    }
                    if !want_wsq {
                        assert_eq!(ds.wsq.to_bits(), 0.0f64.to_bits(), "wsq zero n={n}");
                    } else {
                        assert!((ds.wsq - wsq_ref).abs() <= 1e-13 * wsq_ref.max(1.0), "wsq n={n} got={} ref={}", ds.wsq, wsq_ref);
                    }
                    assert!(mu_got.iter().zip(&mu_ref).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }

        // Mixed finite, +Inf, -Inf, and NaN cases (covering vector + tail), with and without drift.
        let y_edge: Vec<f64> = vec![1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 1.0];
        let lny_edge: Vec<f64> = y_edge.iter().map(|&yi| if yi > 0.0 { yi.ln() } else { 0.0 }).collect();
        let pw_edge: Vec<f64> = vec![0.5, 1.2, 0.7, 2.0, 1.1, 0.9, 1.5];
        for bad in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            for pos in [1usize, 5] {
                let mut eta = vec![-2.0, 0.5, -1.5, -3.0, 1.0, -4.0, 0.0];
                eta[pos] = bad;
                let mut mu = vec![0.0; eta.len()];
                let ds0 = mu_dev_poisson_unweighted_stats_drift(&eta, &y_edge, &lny_edge, None, false, false, false, &mut mu);
                assert!(!ds0.all_finite, "bad={bad} pos={pos}");
                let exp_w_ok0 = mu.iter().all(|&wi| wi.is_finite() && wi > 0.0);
                assert_eq!(ds0.w_ok, exp_w_ok0, "bad={bad} pos={pos}");
                let ds = mu_dev_poisson_unweighted_stats_drift(&eta, &y_edge, &lny_edge, Some(&pw_edge), true, true, true, &mut mu);
                assert!(!ds.all_finite, "drift bad={bad} pos={pos}");
                let exp_w_ok = mu.iter().all(|&wi| wi.is_finite() && wi > 0.0);
                assert_eq!(ds.w_ok, exp_w_ok, "drift bad={bad} pos={pos}");
                let mut mp_r = f64::INFINITY;
                let mut mz_r = f64::INFINITY;
                let mut ma_r = f64::INFINITY;
                for i in 0..eta.len() {
                    ma_r = ma_r.min(eta[i]);
                    if y_edge[i] > 0.0 {
                        mp_r = mp_r.min(eta[i]);
                    } else if y_edge[i] == 0.0 {
                        mz_r = mz_r.min(eta[i]);
                    }
                }
                assert_eq!(ds0.min_pos.to_bits(), mp_r.to_bits());
                assert_eq!(ds0.min_zero.to_bits(), mz_r.to_bits());
                assert_eq!(ds0.min_all.to_bits(), ma_r.to_bits());
                assert_eq!(ds.min_pos.to_bits(), mp_r.to_bits());
                assert_eq!(ds.min_zero.to_bits(), mz_r.to_bits());
                assert_eq!(ds.min_all.to_bits(), ma_r.to_bits());
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mu_dev_poisson_unweighted_stats_avx512_matches_avx2() {
        if !par::has_avx512() || !par::has_avx2_fma() {
            return;
        }
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 257] {
            let y: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { (i % 5 + 1) as f64 * 0.8 }).collect();
            let lny: Vec<f64> = y.iter().map(|&yi| if yi > 0.0 { yi.ln() } else { 0.0 }).collect();
            let eta: Vec<f64> = (0..n).map(|i| -10.0 + ((i * 7) % 19) as f64 * 0.65).collect();
            let prev_w: Vec<f64> = (0..n).map(|i| 0.25 + ((i * 11) % 13) as f64 * 0.31).collect();
            let combos = [
                (false, false, false),
                (false, true, false),
                (true, true, false),
                (true, false, true),
                (true, true, true),
            ];
            for &(use_prev, want_ratio, want_l1) in &combos {
                for want_wsq in [false, true] {
                    for use_lny in [false, true] {
                        let lny_s = if use_lny { lny.as_slice() } else { &[] };
                        let pw = use_prev.then_some(prev_w.as_slice());
                        let mut mu512 = vec![0.0; n];
                        let mut mu2 = vec![0.0; n];
                        let d512 = unsafe { mu_dev_poisson_unweighted_stats_drift_avx512(&eta, &y, lny_s, pw, want_ratio, want_l1, want_wsq, &mut mu512) };
                        let d2 = unsafe { mu_dev_poisson_unweighted_stats_drift_avx2(&eta, &y, lny_s, pw, want_ratio, want_l1, want_wsq, &mut mu2) };
                        // The AVX2 kernel uses `exp_tbl64` (Phase 161b) and the AVX-512 kernel its own exp, so mu
                        // (and the mu-derived ratio bounds lo/hi) agree to a few ulps, not bitwise; the eta minima do.
                        let rel = |a: f64, b: f64| if a == b { 0.0 } else { (a - b).abs() / a.abs().max(b.abs()) };
                        let mu_rel = mu512.iter().zip(&mu2).map(|(&a, &b)| rel(a, b)).fold(0.0f64, f64::max);
                        assert!(mu_rel <= 4.0 * f64::EPSILON, "n={n} mu max rel diff {mu_rel:e}");
                        assert_eq!(d512.all_finite, d2.all_finite);
                        assert_eq!(d512.w_ok, d2.w_ok);
                        assert_eq!(d512.min_pos.to_bits(), d2.min_pos.to_bits());
                        assert_eq!(d512.min_zero.to_bits(), d2.min_zero.to_bits());
                        assert_eq!(d512.min_all.to_bits(), d2.min_all.to_bits());
                        assert!(rel(d512.lo, d2.lo) <= 4.0 * f64::EPSILON, "lo {} vs {}", d512.lo, d2.lo);
                        assert!(rel(d512.hi, d2.hi) <= 4.0 * f64::EPSILON, "hi {} vs {}", d512.hi, d2.hi);
                        assert!((d512.dev - d2.dev).abs() <= 1e-13 * d2.dev.abs().max(1.0));
                        assert!((d512.wsq - d2.wsq).abs() <= 1e-13 * d2.wsq.abs().max(1.0));
                        assert!((d512.l1 - d2.l1).abs() <= 1e-13 * d2.l1.abs().max(1.0));
                        assert!((d512.ws_prev - d2.ws_prev).abs() <= 1e-13 * d2.ws_prev.abs().max(1.0));
                        if !use_prev && !want_ratio && !want_l1 && !want_wsq {
                            let mut mu_s = vec![0.0; n];
                            let dev_u = unsafe {
                                if use_lny {
                                    mu_dev_poisson_unweighted_avx512::<false>(&eta, &y, &lny, &mut mu_s)
                                } else {
                                    mu_dev_poisson_unweighted_avx512::<true>(&eta, &y, &[], &mut mu_s)
                                }
                            };
                            assert!(mu_s.iter().zip(&mu512).all(|(a, b)| a.to_bits() == b.to_bits()));
                            assert_eq!(dev_u.to_bits(), d512.dev.to_bits());
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn mu_dev_poisson_avx2_fast_rcp_and_large_eta_fallback_match_scalar() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        // Exercises both the `|eta| < 80` fast NR reciprocal path (first 320 elems) and `eta >= 80` fallback (next 320 elems).
        let n = 648;
        let mut eta = vec![0.0f64; n];
        let mut y = vec![0.0f64; n];
        for i in 0..n {
            eta[i] = if i < 320 {
                -35.0 + 70.0 * (i as f64) / 319.0
            } else if i == 350 {
                95.0
            } else {
                -5.0 + 10.0 * ((i % 37) as f64) / 36.0
            };
            y[i] = if i % 4 == 0 { 0.0 } else { (i % 9) as f64 };
        }
        let mut mu_avx2 = vec![0.0; n];
        let d2 = unsafe { mu_dev_poisson_unweighted_stats_drift_avx2(&eta, &y, &[], None, false, false, true, &mut mu_avx2) };
        let mut dev_ref = 0.0f64;
        let mut wsq_ref = 0.0f64;
        for (&ei, &yi) in eta.iter().zip(&y) {
            let mi = ei.exp().max(family::MU_MIN);
            let rw = yi - mi;
            wsq_ref += (rw / mi) * rw;
            dev_ref += (mi - yi) - if yi > 0.0 { yi * ei } else { 0.0 };
        }
        assert!((d2.wsq - wsq_ref).abs() <= 1e-13 * wsq_ref.max(1.0), "wsq got={} ref={}", d2.wsq, wsq_ref);
        assert!((d2.dev - dev_ref).abs() <= 1e-12 * dev_ref.abs().max(1.0), "dev got={} ref={}", d2.dev, dev_ref);
    }
}
