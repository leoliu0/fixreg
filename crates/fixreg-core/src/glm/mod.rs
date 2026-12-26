//! GLM estimation by IRLS: Poisson PML with ppmlhdfe 2.3.3 conventions and logit MLE with
//! absorbed fixed effects (plan Phase 6).
//!
//! Flow (ppmlhdfe `init_variables`, `init_separation`, `solve`):
//! 1. y (Poisson, when the absorbed space holds the constant) and X are divided by their
//!    unweighted sample sd (reghdfe `reghdfe_standardize`, floored at 1e-3); results are scaled
//!    back at the end.
//! 2. Regressors collinear with the fixed effects (sum x~^2 / sum x^2 <= min(1e-6, itol/10)) or with each
//!    other (sweep of X~'WX~ with the true weights) are dropped (ppmlhdfe `remove_collinears`).
//! 3. Poisson `relu` separation (`simplex` is an alias). No observation is dropped here without a
//!    proof. Before the fit ([`Session::glm_separate`]): the `fe` rule when prepare did not apply
//!    it, and an attempt to prove that nothing else is separated. If that fails, the fit starts on
//!    the whole sample and its steps tell ([`separation::StepScan`]): either they prove that no
//!    observation is separated, or the rows that keep falling are candidates. Those with a
//!    certificate ([`levels::certify_by_levels`], [`separation::certify_candidates`]) are dropped;
//!    singletons (and the `fe` rule when prepare applied it, [`Session::drop_obs`]) and step 2 are
//!    re-run, and the fit goes on from where it was. The Newton solver ([`newton::solve_poisson`])
//!    judges its own steps, any other fit is judged by one more step ([`separation::judge_fit`]).
//!    Where the main fit follows other rules (fixest or `ml` conventions), a fit of its own
//!    settles the question first ([`Session::glm_separate_by_fit`]). When a near-separation cannot
//!    be told from a separation, the observations stay and the fit reports
//!    `separation_complete` = 0 with a note.
//! 4. IRLS ([`irls::irls`]); with the `mu` rule, separated observations are dropped as in 3 and
//!    IRLS is re-run from the current mu. That rule is a rule of thumb: next to `relu`, which has
//!    dropped every separated observation, it could only drop others, so it is not used then.
//! 5. Final VCE on the last IRLS weights (reghdfe5 `reghdfe_solve_ols(..., "vce_asymptotic")`):
//!    w_v = w*N/sum w; robust multiplier (e*w_v)^2 (/ fw with fweights) and factor N/(N-1);
//!    cluster scores e*w_v and factor G/(G-1); multiway PSD fix on the whole matrix. Logit `oim`
//!    is the inverse Hessian. `_cons` is the regression-through-the-means constant.

pub(crate) mod check;
pub mod family;
pub mod irls;
pub(crate) mod levels;
pub(crate) mod newton;
pub mod separation;
pub(crate) mod wls;

use std::cell::{Cell, RefCell};

use rayon::prelude::*;

use crate::absorber::{Absorber, SolveOpts};
use crate::api::{
    Ctx, EstResult, Family, GlmCollinear, GlmConvention, GlmOptions, GlmParts, Guess, Layout, NamedMat, Psd, SeparationCheck, Spec, Vce, WeightKind,
};
use crate::bootstrap::{BootProblem, BootstrapOptions, BootstrapSummary};
use crate::crv3::{JkModel, JkProblem};
use crate::leverage::FeCols;
use crate::ols::stata_vce;
use crate::dof;
use crate::error::RfError;
use crate::explained::Sizes;
use crate::fe_recovery;
use crate::ols::{self, STATUS_ABSORBED, STATUS_COLLINEAR, STATUS_OK, missing_if_nonfinite, sub_block};
use crate::par::{self, CHUNK, Pool};
use crate::sample::{self, SepRule, TermCodes};
use crate::session::{DropReport, Session, Term};
use crate::stats;
use crate::vcov::{self, COLLINEAR_TOL, ClusterCodes, INVSYM_TOL};

use irls::{IrlsCfg, IrlsOut, fmt_e};
use separation::unless_stuck;

/// Working data of a GLM fit, in the absorber's row order.
pub(crate) struct GlmData {
    pub family: Family,
    pub n: usize,
    /// Depvar (Poisson: divided by sd_y; logit: 0/1).
    pub y: Vec<f64>,
    /// Number of regressors still in the model.
    pub k: usize,
    /// n x k row-major, each column divided by its sd.
    pub x: Vec<f64>,
    /// Original regressor index (0-based) of each column of `x`.
    pub cols: Vec<usize>,
    pub sd_x: Vec<f64>,
    /// What was taken out of each column of `x`, on its scale: 0 but for columns very far from 0.
    pub center: Vec<f64>,
    pub off: Option<Vec<f64>>,
    /// True (user) weights.
    pub tw: Option<Vec<f64>>,
    /// Optional precomputed `sum(y * ln(y))` over scaled `y` (invalidated if rows are dropped).
    pub pre_const_lny: Option<f64>,
    /// The regressors before any was omitted and the fixed effects were taken out, while observations may still be
    /// dropped. A smaller sample starts from these: a regressor that is collinear in the larger one, or that has its
    /// large values in the observations dropped, may be neither there.
    pub raw: Option<RawX>,
}

/// `x`, `k`, `cols`, `sd_x` and `center` of [`GlmData`] as they were.
pub(crate) struct RawX {
    x: Vec<f64>,
    k: usize,
    cols: Vec<usize>,
    sd_x: Vec<f64>,
    center: Vec<f64>,
}

impl GlmData {
    /// Keeps the regressors as they are for the samples left after a drop ([`GlmData::raw`]), unless some are kept.
    fn keep_raw(&mut self, pool: &Pool) -> Result<(), RfError> {
        if self.raw.is_none() {
            let mut x = par::alloc_uninit(self.x.len())?;
            par::par_copy_uninit(&mut x, &self.x, pool);
            // SAFETY: all of it has just been written.
            let x = unsafe { par::assume_init(x) };
            self.raw = Some(RawX { x, k: self.k, cols: self.cols.clone(), sd_x: self.sd_x.clone(), center: self.center.clone() });
        }
        Ok(())
    }

    /// Whether something was taken out of a column ([`GlmData::center`]).
    fn is_centered(&self) -> bool {
        self.center.iter().any(|c| *c != 0.0)
    }
}

/// Fewest iterations allowed to a fit that only serves the separation check: it goes on until its
/// steps vanish ([`separation::LAST_STEP`]), which the caller's limit may not have in mind.
const SEP_MAXITER: usize = 200;

/// Largest residual of a row with the linear predictor `eta` that is only rounding, if those of all rows are. ppmlhdfe
/// takes values within 1e-12 for 0.
fn rounding(eta: f64) -> f64 {
    (64.0 * f64::EPSILON * (1.0 + eta.abs())).max(1e-12)
}

/// Whether the weighted sum of squared residuals `rss` (weights with the sum `n`) is one of rounding errors only.
pub(crate) fn fits_perfectly(rss: f64, n: f64, eta: &[f64]) -> bool {
    let limit = |eta: f64| n * rounding(eta).powi(2);
    rss <= limit(1e3) && rss <= limit(eta.iter().fold(0.0, |m, e| e.abs().max(m)))
}

/// Linear predictor of a logit beyond which an outcome is next to certain.
const CERTAIN: f64 = 15.0;

/// Fits the model from `mu` (or `eta`, see [`IrlsCfg::from_eta`]): with the coupled Newton solver if
/// `newton` is set, and with IRLS if it is not or Newton gives up, which clears it for good.
#[allow(clippy::too_many_arguments)]
fn solve(
    abs: &mut dyn Absorber,
    newton: &Cell<bool>,
    d: &GlmData,
    mu: &mut Vec<f64>,
    eta: &mut Vec<f64>,
    cfg: &IrlsCfg,
    init_simple: Option<f64>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<IrlsOut, RfError> {
    if newton.get() {
        if let Some(fe) = abs.as_fe_solver_mut() {
            if let Some(out) = newton::solve_poisson(fe, d, mu, eta, cfg, init_simple, pool, ctx)? {
                return Ok(out);
            }
        }
        newton.set(false);
    }
    if cfg.from_eta {
        mu.resize(d.n, 0.0);
    }
    let mut out = irls::irls(abs, d, mu, eta, cfg, pool, ctx)?;
    // As in a Newton run, the iteration that `cfg.resume` comes from counts as the first.
    out.iter += usize::from(cfg.resume.is_some());
    Ok(out)
}

/// Outcome of [`Session::glm_check`].
struct Checked {
    out: IrlsOut,
    /// How accurate the coefficients or their standard errors are, if less than usual.
    caveats: Vec<String>,
    /// Iterations that it took to get there.
    iter: usize,
    subiter: usize,
    /// Regressors to refit without, as they are combinations of the others at the final weights
    /// ([`check::CoefGap::collinear`]). Nothing is checked if there is one.
    collinear: Vec<bool>,
}

/// Outcome of [`Session::glm_separate`].
struct SepRounds {
    /// Separated observations: kept position at entry and the value of their certificate (1 for
    /// the `fe` rule).
    tagged: Vec<(u32, f64)>,
    /// Nothing was left undecided.
    complete: bool,
    /// Iterations of the check over all rounds.
    iterations: usize,
    /// `fit_first`: the check could not rule separation out and left the question to the fit.
    undecided: bool,
    /// Kept position at entry of each current row, once rows were dropped.
    origin: Option<Vec<f64>>,
    /// What [`separation::Certified::Doubtful`] left for the final fit to decide.
    near: Vec<Vec<f64>>,
    /// A regressor to omit has stayed, as separation may depend on it. It goes once the check has ended.
    spared: bool,
}

/// Engine extra outputs returned alongside `EstResult` by [`Session::glm_for_engine`].
pub(crate) struct GlmEngineExtra {
    pub bread: Vec<f64>,
    pub eta: Vec<f64>,
    pub mu: Vec<f64>,
    pub w_irls: Vec<f64>,
    pub resid: Vec<f64>,
    pub deviance: f64,
    pub dev_trace: Vec<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub msize: usize,
}

/// What outputs a GLM call materializes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OutMode {
    ResultOnly,
    Both,
    /// `fit::glm` internal fast path: skips Stata VCE / DoF / scalars and `GlmParts::fe_sum`.
    FitPartsOnly,
    /// Native engine path returning `EstResult` + `GlmEngineExtra`.
    Engine,
}

#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
// SAFETY: callers write disjoint indices (`order` is a bijection `0..n -> 0..n`).
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline(always)]
    unsafe fn write(self, idx: usize, val: T) {
        unsafe { self.0.add(idx).write(val) };
    }
}

/// reghdfe `reghdfe_standardize` (fast formula), floored at 1e-3.
#[inline]
fn sd_from_sums(n: f64, s: f64, ss: f64) -> f64 {
    ((ss - s * s / n) / (n - 1.0)).sqrt().max(1e-3)
}

fn wmean(v: &[f64], w: Option<&[f64]>, pool: &Pool) -> f64 {
    let acc = par::sum_chunks(pool, v.len(), CHUNK, 2, |range, acc| {
        for i in range {
            let wi = w.map_or(1.0, |w| w[i]);
            acc[0] += wi * v[i];
            acc[1] += wi;
        }
    });
    acc[0] / acc[1]
}

/// Checks whether all `k` columns are well-conditioned and safely far from absorption/collinearity
/// based on a loose-tolerance residualized Gram matrix.
fn certain_full_rank(ss_res: &[f64], sumsq: &[f64], gram: &[f64], k: usize, margin: f64) -> bool {
    for j in 0..k {
        if !(sumsq[j] > 0.0 && ss_res[j] > margin * sumsq[j] && gram[j * k + j] > 0.0) {
            return false;
        }
    }
    let inv_sd: Vec<f64> = (0..k).map(|j| 1.0 / gram[j * k + j].sqrt()).collect();
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..i {
            let mut sum = gram[i * k + j] * inv_sd[i] * inv_sd[j];
            for m in 0..j {
                sum -= l[i * k + m] * l[j * k + m];
            }
            l[i * k + j] = sum / l[j * k + j];
        }
        let mut diag = 1.0f64;
        for m in 0..i {
            diag -= l[i * k + m] * l[i * k + m];
        }
        if !(diag.is_finite() && diag > margin) {
            return false;
        }
        l[i * k + i] = diag.sqrt();
    }
    true
}

/// Keeps the columns `keep` (ascending) of the regressors of `d`.
fn keep_columns(d: &mut GlmData, keep: &[usize], pool: &Pool) -> Result<(), RfError> {
    let (n, k, kk) = (d.n, d.k, keep.len());
    let mut x = par::alloc_vec(n * kk, 0.0)?;
    if kk > 0 {
        pool.install(|| {
            x.par_chunks_mut(kk).enumerate().for_each(|(i, row)| {
                for (o, &j) in row.iter_mut().zip(keep) {
                    *o = d.x[i * k + j];
                }
            })
        });
    }
    let old_x = std::mem::replace(&mut d.x, x);
    par::recycle_f64(old_x);
    d.cols = keep.iter().map(|&j| d.cols[j]).collect();
    d.sd_x = keep.iter().map(|&j| d.sd_x[j]).collect();
    d.center = keep.iter().map(|&j| d.center[j]).collect();
    d.k = kk;
    Ok(())
}

/// Takes the means out of the columns `cols` of the regressors of `d` and standardizes them once more: the
/// weights change in every iteration, and with them what the mean leaves behind for want of digits. For models
/// with a constant.
fn center_columns(d: &mut GlmData, cols: &[usize], pool: &Pool) {
    let (n, k) = (d.n, d.k);
    for &j in cols {
        let first = d.x[j];
        let sum = |f: &(dyn Fn(f64) -> f64 + Sync)| par::sum_chunks(pool, n, CHUNK, 1, |range, acc| range.for_each(|i| acc[0] += f(d.x[i * k + j])))[0];
        let mean = first + sum(&|x| x - first) / n as f64;
        let sd = (sum(&|x| (x - mean) * (x - mean)) / (n as f64 - 1.0)).sqrt();
        if sd > 0.0 {
            d.x.iter_mut().skip(j).step_by(k).for_each(|x| *x = (*x - mean) / sd);
            d.sd_x[j] *= sd;
            d.center[j] = (d.center[j] + mean) / sd;
        }
    }
}

fn plural(n: usize) -> &'static str {
    if n > 1 { "s" } else { "" }
}

/// Whether ppmlhdfe's MAP partial-out is exact for these terms: one term's column space contains
/// every other term's, so all the projections commute and one sweep solves the system (its
/// realized accuracy is at machine precision). A single term (reghdfe `G == 1`) is the trivial
/// case; redundant terms nested in another (`absorb(firm industry)`, `absorb(i##c.t c)`) are the
/// others.
pub(crate) fn map_exact(terms: &[Term]) -> bool {
    terms.len() <= 1 || terms.iter().enumerate().any(|(a, ta)| terms.iter().enumerate().all(|(b, tb)| a == b || spans(ta, tb)))
}

/// Codes in row order and number of levels, per term with an intercept. All rows of a level of the others can have
/// vanished, so that none of them shows it for the rest.
fn level_codes(terms: &[Term], order: &[u32]) -> Vec<(Vec<u32>, usize)> {
    terms.iter().filter(|t| t.intercept).map(|t| (order.iter().map(|&i| t.codes[i as usize]).collect(), t.g)).collect()
}

/// The columns of term `b` lie in the span of those of term `a`: every level of `a` lies within
/// one level of `b`, and `a` has an intercept and each slope wherever `b` does.
fn spans(a: &Term, b: &Term) -> bool {
    (a.intercept || !b.intercept)
        && b.slope_vars.iter().all(|v| a.slope_vars.contains(v))
        && a.g >= b.g
        && dof::nested_within(&a.codes, a.g, &b.codes)
}

/// Input checks shared by the GLM entry points.
fn validate(se: &Session, rows: &[f64], lay: &Layout, offset: Option<&[f64]>, s: &Spec, g: &GlmOptions) -> Result<(), RfError> {
    validate_with(se, rows, lay, offset, s, g, false)
}

fn validate_with(
    se: &Session,
    rows: &[f64],
    lay: &Layout,
    offset: Option<&[f64]>,
    s: &Spec,
    g: &GlmOptions,
    allow_noconstant: bool,
) -> Result<(), RfError> {
    if lay.nendog != 0 || lay.ninst != 0 {
        return Err(RfError::InvalidInput("glm: layout has endogenous variables or instruments".into()));
    }
    if rows.len() != se.n() * lay.ncols() {
        return Err(RfError::InvalidInput("glm: data block size differs from N*R".into()));
    }
    validate_common_opts(se, offset, s, g, allow_noconstant)
}

fn validate_common(
    se: &Session,
    lay: &Layout,
    offset: Option<&[f64]>,
    s: &Spec,
    g: &GlmOptions,
    allow_noconstant: bool,
) -> Result<(), RfError> {
    if lay.nendog != 0 || lay.ninst != 0 {
        return Err(RfError::InvalidInput("glm: layout has endogenous variables or instruments".into()));
    }
    validate_common_opts(se, offset, s, g, allow_noconstant)
}

fn validate_common_opts(
    se: &Session,
    offset: Option<&[f64]>,
    s: &Spec,
    g: &GlmOptions,
    allow_noconstant: bool,
) -> Result<(), RfError> {
    if offset.is_some_and(|o| o.len() != se.n()) {
        return Err(RfError::InvalidInput("glm: offset length differs from N".into()));
    }
    if g.family == Family::Gaussian {
        return Err(RfError::InvalidInput("glm: family must be poisson or logit".into()));
    }
    if g.family == Family::Logit && g.separation.relu {
        return Err(RfError::InvalidInput("glm: the relu/simplex separation check is only available for Poisson".into()));
    }
    if s.want_resid {
        return Err(RfError::InvalidInput("glm: residuals are not available; use d and predict".into()));
    }
    if s.noconstant && (!allow_noconstant || !se.terms.is_empty()) {
        return Err(RfError::InvalidInput("glm: noconstant is not allowed".into()));
    }
    if !(g.tol > 0.0 && g.tol <= 1.0 && g.itol > 0.0 && g.maxiter > 0) {
        return Err(RfError::InvalidInput("glm: tolerances must be in (0, 1] and maxiter positive".into()));
    }
    Ok(())
}

impl Session {
    /// GLM on `rows` (N x R row-major in [`Session::row_order`], layout `[y, x...]`); `offset` in row
    /// order. Observations dropped by separation are removed from the session (see
    /// [`Session::keep`]); per-observation outputs refer to the final kept sample. ppmlhdfe /
    /// Stata `logit` conventions ([`GlmConvention::Ppmlhdfe`]).
    pub fn glm(&mut self, rows: Vec<f64>, lay: &Layout, offset: Option<Vec<f64>>, s: &Spec, g: &GlmOptions, ctx: &Ctx) -> Result<EstResult, RfError> {
        self.glm_checked(rows, lay, offset, s, g, GlmConvention::Ppmlhdfe, OutMode::ResultOnly, None, ctx).map(|(res, _, _)| res)
    }

    /// Runs [`Self::glm`] inside an existing worker pool (no nested pool creation).
    #[allow(clippy::too_many_arguments)]
    pub fn glm_in_pool(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<EstResult, RfError> {
        validate(self, &rows, lay, offset.as_deref(), s, g)?;
        let (res, _, _, _) = self.glm_body(rows, lay.nx, offset, s, g, GlmConvention::Ppmlhdfe, OutMode::ResultOnly, false, (false, None, 0.0, None), None, ctx, pool)?;
        Ok(res)
    }

    /// Runs [`Self::glm`] inside an existing worker pool directly from pre-split `y`, `x`, and
    /// chunked sums, skipping the intermediate `[y, x...]` block copy.
    #[allow(clippy::too_many_arguments)]
    pub fn glm_in_pool_presplit(
        &mut self,
        y: Vec<f64>,
        x: Vec<f64>,
        sums: Vec<f64>,
        bad_finite: bool,
        neg_y: bool,
        prescaled: Option<(f64, Vec<f64>, f64)>,
        pre_ylny_lg: Option<(f64, f64)>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<EstResult, RfError> {
        validate_common(self, lay, offset.as_deref(), s, g, false)?;
        let n0 = self.n();
        let nx = lay.nx;
        if y.len() != n0 || x.len() != n0 * nx || sums.len() != 2 * (1 + nx) {
            return Err(RfError::InvalidInput("glm: presplit dimensions differ from N*R".into()));
        }
        let inner_maxiter = s.maxiter;
        let has_const = !(s.noconstant && self.terms.is_empty());
        self.absorber.set_multi_solve(true);
        let (d, status, sd_y, y_mean, deferred_x_sumsq) =
            self.glm_data_from_split(y, x, sums, bad_finite, neg_y, prescaled, pre_ylny_lg, nx, offset, g, inner_maxiter, has_const, pool, ctx)?;
        let (res, _, _, _) = self.glm_body_with_data(
            d,
            status,
            sd_y,
            y_mean,
            deferred_x_sumsq,
            nx,
            s,
            g,
            GlmConvention::Ppmlhdfe,
            OutMode::ResultOnly,
            false,
            (false, None, 0.0, None),
            None,
            ctx,
            pool,
        )?;
        Ok(res)
    }

    /// GLM estimation paired with wild score bootstrap inference.
    #[allow(clippy::too_many_arguments)]
    pub fn glm_with_wildboot(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        hyp: &crate::wildboot::Hypothesis,
        wb_spec: &crate::wildboot::WildBootSpec,
        ctx: &Ctx,
    ) -> Result<(EstResult, crate::wildboot::WildBootResult), RfError> {
        let (res, wb, _) = self.glm_checked(rows, lay, offset, s, g, GlmConvention::Ppmlhdfe, OutMode::ResultOnly, Some((hyp, wb_spec)), ctx)?;
        Ok((res, wb.expect("wb computed")))
    }

    /// [`Session::glm`] under convention `conv`, also returning the per-observation [`GlmParts`].
    #[allow(clippy::too_many_arguments)]
    pub fn glm_parts(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        conv: GlmConvention,
        ctx: &Ctx,
    ) -> Result<(EstResult, GlmParts), RfError> {
        let (res, _, parts) = self.glm_checked(rows, lay, offset, s, g, conv, OutMode::Both, None, ctx)?;
        Ok((res, parts.ok_or_else(|| RfError::Internal("glm: parts were not computed".into()))?))
    }

    /// Fit-layer fast path: runs IRLS under [`GlmConvention::Fixest`] on the caller's `pool` and
    /// materializes only the [`GlmParts`] fields read by `fit::glm` (skipping Stata VCE, DoF,
    /// scalar likelihood passes and `fe_sum`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_fit_parts(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<GlmParts, RfError> {
        validate(self, &rows, lay, offset.as_deref(), s, g)?;
        // The iteration log and drop messages are SMCL for the Stata plugin: only the phase
        // timings of verbose >= 2 ("fixreg: ...") pass.
        let timings = |m: &str| {
            if m.starts_with("fixreg: ") {
                ctx.log(m)
            }
        };
        let muted = Ctx { threads: ctx.threads, verbose: ctx.verbose, interrupt: ctx.interrupt, log: &timings };
        let (_, _, parts, _) =
            self.glm_body(rows, lay.nx, offset, s, g, GlmConvention::Fixest, OutMode::FitPartsOnly, false, (false, None, 0.0, None), None, &muted, pool)?;
        parts.ok_or_else(|| RfError::Internal("glm: parts were not computed".into()))
    }

    /// The Poisson separation check alone on `rows` (layout `[y, x...]`, row order), after the
    /// same preparation as [`Session::glm`] (standardization, collinear regressors dropped):
    /// the rounds of [`Session::glm_separate`]; `s.maxiter` caps the FE solves. Nothing is
    /// estimated. The separated observations are dropped from the session, which is left on the
    /// reduced sample; the returned vectors are in kept order over the sample at the call.
    pub fn glm_separation(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        ctx: &Ctx,
    ) -> Result<SeparationCheck, RfError> {
        validate(self, &rows, lay, offset.as_deref(), s, g)?;
        if g.family != Family::Poisson {
            return Err(RfError::InvalidInput("glm: the separation check is only available for Poisson".into()));
        }
        let n0 = self.n();
        par::with_pool(par::threads_for(ctx.threads, n0), |pool| {
            let (mut d, mut status, _, _, deferred_x_sumsq) = self.glm_data(rows, lay.nx, offset, g, s.maxiter, !s.noconstant, pool, ctx)?;
            let partial_out = !(s.noconstant && self.terms.is_empty());
            let mut rounds = self.glm_separate(&mut d, &mut status, g.itol, s.maxiter, deferred_x_sumsq, partial_out, pool, ctx)?;
            if rounds.undecided {
                self.glm_separate_by_fit(&mut d, &mut status, &mut rounds, s, g, partial_out, pool, ctx)?;
            }
            let mut separated = vec![false; n0];
            let mut certificate = vec![0.0; n0];
            for &(k, z) in &rounds.tagged {
                separated[k as usize] = true;
                certificate[k as usize] = z;
            }
            Ok(SeparationCheck {
                num_separated: rounds.tagged.len(),
                separated,
                certificate,
                complete: rounds.complete,
                iterations: rounds.iterations,
            })
        })?
    }

    #[allow(clippy::too_many_arguments)]
    fn glm_checked(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        conv: GlmConvention,
        mode: OutMode,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        ctx: &Ctx,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>, Option<GlmParts>), RfError> {
        validate(self, &rows, lay, offset.as_deref(), s, g)?;
        // The iteration log and drop messages are SMCL for the Stata plugin; fixest mode reports
        // through EstResult::notes and the returned counts instead.
        let muted = Ctx { threads: ctx.threads, verbose: ctx.verbose, interrupt: ctx.interrupt, log: &|_: &str| {} };
        let ctx = if conv == GlmConvention::Fixest { &muted } else { ctx };
        let reps = self.vce.replications().max(wb.map_or(0, |(_, w)| w.reps));
        let (res, wb_res, parts, _) =
            par::with_pool(par::threads_for_reps(ctx.threads, self.n(), reps), |pool| self.glm_body(rows, lay.nx, offset, s, g, conv, mode, false, (false, None, 0.0, None), wb, ctx, pool))??;
        Ok((res, wb_res, parts))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glm_for_engine(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        conv: GlmConvention,
        keep_unadjusted_vce: bool,
        ml: (bool, Option<f64>, f64, Option<&[f64]>),
        ctx: &Ctx,
    ) -> Result<(EstResult, GlmEngineExtra), RfError> {
        validate_with(self, &rows, lay, offset.as_deref(), s, g, true)?;
        let (res, _, _, extra) = par::with_pool(par::threads_for_reps(ctx.threads, self.n(), self.vce.replications()), |pool| {
            self.glm_body(rows, lay.nx, offset, s, g, conv, OutMode::Engine, keep_unadjusted_vce, ml, None, ctx, pool)
        })??;
        let extra = extra.ok_or_else(|| RfError::Internal("glm_for_engine: missing engine outputs".into()))?;
        Ok((res, extra))
    }

    /// [`Session::glm_collinear`] in a sample to be checked for separation: a regressor that differs from the others
    /// in separated observations only is omitted once these are gone. `extra` as in [`Session::glm_drop`].
    #[allow(clippy::too_many_arguments)]
    fn glm_omit(
        &mut self,
        d: &mut GlmData,
        status: &mut [u8],
        rounds: &mut SepRounds,
        extra: &mut [&mut Vec<f64>],
        itol: f64,
        inner_maxiter: usize,
        partial_out: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(), RfError> {
        d.keep_raw(pool)?;
        while let Some(z) = self.glm_collinear(d, status, itol, inner_maxiter, partial_out, Some(&mut rounds.spared), pool, ctx)? {
            let n_sep = z.iter().filter(|z| **z > 0.0).count();
            ctx.log(&format!("{{txt}}(dropped {n_sep} observation{} separated by a small difference between regressors)", plural(n_sep)));
            self.glm_drop_separated(d, &z, rounds, extra.iter_mut().map(|v| &mut **v).collect(), pool, ctx)?;
        }
        Ok(())
    }

    /// ppmlhdfe `remove_collinears` on the current sample, with the true weights. With `separate`, a certificate of
    /// separation that would be lost with a regressor to omit ([`separation::by_copy`]) is returned instead, and a
    /// regressor that may be part of a certificate stays, which `separate` then tells ([`SepRounds::spared`]).
    #[allow(clippy::too_many_arguments)]
    fn glm_collinear(
        &mut self,
        d: &mut GlmData,
        status: &mut [u8],
        itol: f64,
        inner_maxiter: usize,
        partial_out: bool,
        separate: Option<&mut bool>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<Vec<f64>>, RfError> {
        let k = d.k;
        if k == 0 {
            return Ok(None);
        }
        // They may have been omitted in a larger sample.
        d.cols.iter().for_each(|&c| status[c] = STATUS_OK);
        let intercept = self.has_intercept();
        let (absorbed, gram) = if partial_out {
            self.absorber.set_weights(d.tw.as_deref(), pool, ctx)?;
            // Tolerance of the solve, and the share of a column's sum of squares that must be left
            // for it to settle the question.
            for (loose_tol, margin) in [(if k <= 4 { 5e-3 } else { 2e-3 }, 0.05), (1e-4, 2e-3)] {
                if itol >= loose_tol || d.is_centered() {
                    break;
                }
                let loose = self.absorber.residualize_ols(
                    &mut d.x,
                    k,
                    &SolveOpts { tol: loose_tol, maxiter: inner_maxiter, want_coefs: false },
                    true,
                    None,
                    d.tw.as_deref(),
                    false,
                    pool,
                    ctx,
                )?;
                let sumsq = &loose.col_stats.as_ref().expect("col_stats").sumsq;
                if certain_full_rank(&loose.ss_res, sumsq, &loose.gram, k, margin) {
                    return Ok(None);
                }
            }
            let ctol = ols::collinear_tol(itol);
            let mut centered = false;
            let (abs, mut gram) = loop {
                let res = self.absorber.residualize_ols(
                    &mut d.x,
                    k,
                    &SolveOpts { tol: itol, maxiter: inner_maxiter, want_coefs: false },
                    true,
                    None,
                    d.tw.as_deref(),
                    false,
                    pool,
                    ctx,
                )?;
                let mut sizes = Sizes::of(res.col_stats.as_ref().expect("col_stats"), intercept);
                sizes.raw.iter_mut().zip(&d.center).for_each(|(s, c)| *s += d.n as f64 * c * c);
                let hidden: Vec<usize> = sizes.hidden(&res.ss_res, ctol).into_iter().filter(|&j| d.center[j] == 0.0).collect();
                if hidden.is_empty() || centered {
                    break (sizes.explained(&res.ss_res, ctol), res.gram);
                }
                center_columns(d, &hidden, pool);
                centered = true;
            };
            for (a, &is_abs) in abs.iter().enumerate() {
                if is_abs {
                    for b in 0..k {
                        gram[a * k + b] = 0.0;
                        gram[b * k + a] = 0.0;
                    }
                }
            }
            (abs, gram)
        } else {
            (vec![false; k], stats::gram(&d.x, k, d.tw.as_deref(), pool).0)
        };
        let all: Vec<usize> = (0..k).collect();
        let (mut dropped, _) = ols::stage2_collinear(&gram, k, &all, &vec![1.0; k], COLLINEAR_TOL);
        if let Some(spared) = separate {
            *spared = false;
            let mut kept: Vec<usize> = (0..k).filter(|&j| !dropped[j]).collect();
            // A difference that is too large to omit a regressor may still be too small for the search in the fit, which
            // gives the rows with y > 0 a large weight.
            let mut left: Vec<usize> = kept.iter().copied().filter(|&j| !absorbed[j]).collect();
            for j in left.clone().into_iter().rev() {
                let at = left.iter().position(|&l| l == j).expect("not tested yet");
                let (inv, _) = vcov::invsym(&ols::sub_block(&gram, k, &left), left.len(), INVSYM_TOL);
                left.remove(at);
                if inv[at * (left.len() + 2)] * gram[j * (k + 1)] < separation::COPY_VIF {
                    continue;
                }
                let with: Vec<usize> = left.iter().copied().chain([j]).collect();
                let copy = separation::by_copy(self.absorber.as_mut(), d, &with, inner_maxiter, partial_out, pool, ctx)?;
                if partial_out {
                    self.absorber.set_weights(d.tw.as_deref(), pool, ctx)?;
                }
                if let separation::Copy::Separates(z) = copy {
                    return Ok(Some(z));
                }
            }
            for j in 0..k {
                if !dropped[j] || absorbed[j] {
                    continue;
                }
                let with: Vec<usize> = kept.iter().copied().chain([j]).collect();
                // Unless there is no difference but rounding.
                if vcov::invsym(&ols::sub_block(&gram, k, &with), with.len(), INVSYM_TOL).1[kept.len()] {
                    continue;
                }
                let copy = separation::by_copy(self.absorber.as_mut(), d, &with, inner_maxiter, partial_out, pool, ctx)?;
                if partial_out {
                    self.absorber.set_weights(d.tw.as_deref(), pool, ctx)?;
                }
                match copy {
                    separation::Copy::Separates(z) => return Ok(Some(z)),
                    separation::Copy::Apart => {}
                    separation::Copy::Open => {
                        dropped[j] = false;
                        kept.push(j);
                        *spared = true;
                    }
                }
            }
        }
        let keep: Vec<usize> = (0..k).filter(|&j| !absorbed[j] && !dropped[j]).collect();
        for j in 0..k {
            if absorbed[j] {
                status[d.cols[j]] = STATUS_ABSORBED;
            } else if dropped[j] {
                status[d.cols[j]] = STATUS_COLLINEAR;
            }
        }
        if keep.len() < k {
            keep_columns(d, &keep, pool)?;
        }
        Ok(None)
    }

    /// Rows (row order) that the `fe` rule separates once the `seed` rows are dropped: rows with
    /// y = 0 in groups of an intercept term whose outcomes are all zero, iterated together with
    /// singleton removal (when the session drops singletons) to a fixed point. Each such group's
    /// indicator certifies it on the sample left by the earlier steps; y > 0 rows the iteration
    /// removes are singletons, not separated, and are left to [`Session::drop_obs`].
    fn fe_rule_rows(&self, y: &[f64], seed: Option<&[bool]>, pool: &Pool) -> Vec<bool> {
        let order = self.row_order();
        let n = order.len();
        let mut yk = vec![0.0; n];
        let mut alive = vec![true; n];
        for (row, &kk) in order.iter().enumerate() {
            yk[kk as usize] = y[row];
            alive[kk as usize] = seed.is_none_or(|s| !s[row]);
        }
        let terms: Vec<TermCodes> = self.terms.iter().filter(|t| t.intercept).map(|t| TermCodes { codes: &t.codes, g: t.g }).collect();
        let fw = (self.weight_kind == WeightKind::Fweight).then_some(self.weights.as_deref()).flatten();
        sample::drop_singletons(&terms, &mut alive, fw, Some(SepRule { y: &yk, family: Family::Poisson }), self.drop_singletons, pool);
        order.iter().enumerate().map(|(row, &kk)| !alive[kk as usize] && seed.is_none_or(|s| !s[row]) && y[row] == 0.0).collect()
    }

    /// Poisson separation before the fit: the `fe` rule (when the session did not apply it at
    /// prepare: [`Session::fe_rule_rows`]), the rows that a regressor or a slope separates
    /// ([`separation::by_one_regressor`], [`separation::by_slope`]), then the attempt to prove that nothing else is
    /// separated ([`separation::rule_out`]). Without that proof the question is left to the fit
    /// ([`SepRounds::undecided`]).
    #[allow(clippy::too_many_arguments)]
    fn glm_separate(
        &mut self,
        d: &mut GlmData,
        status: &mut [u8],
        itol: f64,
        inner_maxiter: usize,
        mut deferred_x_sumsq: Option<Vec<f64>>,
        partial_out: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<SepRounds, RfError> {
        let mut out = SepRounds { tagged: Vec::new(), complete: true, iterations: 0, undecided: false, origin: None, near: Vec::new(), spared: false };
        if deferred_x_sumsq.is_none() {
            self.glm_omit(d, status, &mut out, &mut [], itol, inner_maxiter, partial_out, pool, ctx)?;
        }
        if !self.sep_fe {
            let fe = self.fe_rule_rows(&d.y, None, pool);
            let nfe = fe.iter().filter(|v| **v).count();
            if nfe > 0 {
                ctx.log(&format!("{{txt}}({nfe} observation{} separated by a fixed effect: all-zero outcomes in a group)", plural(nfe)));
                let z: Vec<f64> = fe.iter().map(|&s| f64::from(u8::from(s))).collect();
                self.glm_drop_separated(d, &z, &mut out, vec![], pool, ctx)?;
                self.glm_omit(d, status, &mut out, &mut [], itol, inner_maxiter, partial_out, pool, ctx)?;
                deferred_x_sumsq = None;
            }
        }
        loop {
            let levels: Vec<_> = self.terms.iter().filter(|t| t.intercept).map(|t| Some((&t.codes[..], t.g))).collect();
            // Terms with slopes only leave out the constant.
            let constant = partial_out && (self.terms.is_empty() || !levels.is_empty());
            let levels = if levels.is_empty() { vec![None] } else { levels };
            let order = self.row_order();
            let (z, what) = if let Some(z) = separation::by_one_regressor(d, &levels, order, constant) {
                (z, "a regressor")
            } else if let Some(z) = self.terms.iter().flat_map(|t| t.slopes.iter().map(move |s| (t, s))).find_map(|(t, s)| separation::by_slope(d, t, s, order)) {
                (z, "the slope of a fixed effect")
            } else {
                break;
            };
            let n_sep = z.iter().filter(|z| **z > 0.0).count();
            ctx.log(&format!("{{txt}}(dropped {n_sep} observation{} separated by {what})", plural(n_sep)));
            self.glm_drop_separated(d, &z, &mut out, vec![], pool, ctx)?;
            self.glm_omit(d, status, &mut out, &mut [], itol, inner_maxiter, partial_out, pool, ctx)?;
            deferred_x_sumsq = None;
        }
        match separation::rule_out(self.absorber.as_mut(), d, deferred_x_sumsq.as_deref(), pool, ctx)? {
            separation::RuledOut::Yes => out.iterations = 1,
            separation::RuledOut::Undecided => out.undecided = true,
            separation::RuledOut::NeedCollinear => {
                self.glm_omit(d, status, &mut out, &mut [], itol, inner_maxiter, partial_out, pool, ctx)?;
                out.undecided = true;
            }
        }
        Ok(out)
    }

    /// The `fe` rule of a logit for slopes without intercepts ([`separation::by_lone_slope`]), which
    /// [`sample::drop_by_terms`] leaves out: drops the observations and returns their number.
    #[allow(clippy::too_many_arguments)]
    fn glm_drop_by_lone_slopes(&mut self, d: &mut GlmData, status: &mut [u8], itol: f64, inner_maxiter: usize, partial_out: bool, pool: &Pool, ctx: &Ctx) -> Result<u64, RfError> {
        let mut out = SepRounds { tagged: Vec::new(), complete: true, iterations: 0, undecided: false, origin: None, near: Vec::new(), spared: false };
        loop {
            let lone = self.terms.iter().filter(|t| !t.intercept).flat_map(|t| t.slopes.iter().map(move |s| (t, s)));
            let order = self.row_order();
            let Some(z) = { lone }.find_map(|(t, s)| separation::by_lone_slope(d, t, s, order)) else {
                return Ok(out.tagged.len() as u64);
            };
            let n_sep = z.iter().filter(|z| **z > 0.0).count();
            ctx.log(&format!("{{txt}}(dropped {n_sep} observation{} that the slope of a fixed effect predicts perfectly)", plural(n_sep)));
            self.glm_drop_separated(d, &z, &mut out, vec![], pool, ctx)?;
            self.glm_collinear(d, status, itol, inner_maxiter, partial_out, None, pool, ctx)?;
        }
    }

    /// The coupled Newton solver ([`newton::solve_poisson`]) handles `k` regressors.
    fn newton_fits(&mut self, k: usize) -> bool {
        k <= 32 && self.absorber.as_fe_solver_mut().is_some_and(|fe| k.saturating_mul(fe.structure().m).saturating_mul(8) <= (64 << 20))
    }

    /// Settles the candidates of a run ([`IrlsOut::sep_candidates`]): drops those with a
    /// certificate of separation, and sets `cfg` up to continue the fit from `mu` and `eta`.
    /// `Some(complete)` when the fit has converged and the rest of the sample stays, whatever its
    /// steps say (see [`SepRounds::complete`]).
    #[allow(clippy::too_many_arguments)]
    fn glm_settle_candidates(
        &mut self,
        d: &mut GlmData,
        status: &mut [u8],
        mu: &mut Vec<f64>,
        eta: &mut Vec<f64>,
        out: &mut IrlsOut,
        cfg: &mut IrlsCfg,
        rounds: &mut SepRounds,
        itol: f64,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<bool>, RfError> {
        let mut beta = Some(std::mem::take(&mut out.beta));
        let mut done = None;
        let fitted = out.converged.then_some(mu.as_slice());
        let mut verdict = match out.sep_verdict.take() {
            Some(v) => v,
            None => separation::certify_candidates(self.absorber.as_mut(), d, &out.sep_candidates, fitted, cfg.inner_maxiter, cfg.partial_out, pool, ctx)?,
        };
        if out.converged && !matches!(verdict, separation::Certified::Separated(..)) {
            // A separated row need not fall clearly in the last step, and there may be no certificate
            // without it: only a search with every zero row as a candidate can end the matter.
            if d.y.iter().zip(&out.sep_candidates).any(|(&y, &c)| y == 0.0 && c == 0.0) {
                for (c, &y) in out.sep_candidates.iter_mut().zip(&d.y) {
                    if y == 0.0 {
                        *c = c.max(1.0);
                    }
                }
                verdict = verdict.then(separation::certify_candidates(self.absorber.as_mut(), d, &out.sep_candidates, fitted, cfg.inner_maxiter, cfg.partial_out, pool, ctx)?);
            }
        }
        if out.converged && matches!(verdict, separation::Certified::Unclear(_)) {
            verdict = verdict.then(self.glm_plain_verdict(d, cfg, pool, ctx)?);
        }
        match verdict {
            separation::Certified::Separated(z) => {
                let n_sep = z.iter().filter(|z| **z > 0.0).count();
                ctx.log(&format!("{{txt}}(dropped {n_sep} separated observation{} found in the fit)", plural(n_sep)));
                let before = (d.cols.clone(), d.sd_x.clone());
                self.glm_drop_separated(d, &z, rounds, vec![mu, eta], pool, ctx)?;
                self.glm_omit(d, status, rounds, &mut [mu, eta], itol, cfg.inner_maxiter, cfg.partial_out, pool, ctx)?;
                if (&d.cols, &d.sd_x) != (&before.0, &before.1) {
                    beta = None;
                }
                cfg.exact = map_exact(&self.terms);
                cfg.step_sep = Some(separation::STEP_LEVEL);
            }
            verdict if out.converged => {
                // Rows still fall although the deviance has settled, and they are not separated,
                // or only nearly: beyond what the solver can tell.
                done = Some(!matches!(verdict, separation::Certified::Unclear(_)));
                if let separation::Certified::Doubtful(near) = verdict {
                    rounds.near = near;
                }
                cfg.step_sep = None;
            }
            // Too early to tell: judge the steps again when they are smaller.
            _ => cfg.step_sep = cfg.step_sep.map(|level| 0.01 * level),
        }
        cfg.resume = Some(irls::Resume { beta, eps: out.eps, tol_in: out.tol_in });
        Ok(done)
    }

    /// Which observations are separated depends on the regressors, the fixed effects and on where
    /// y = 0, not on the size of the outcomes, the weights or the offset. When these spread the means
    /// so far that the model's own fit cannot tell, this fits the indicator of y > 0 instead,
    /// without weights or offset, and judges that fit. Leaves its own weights in the absorber.
    fn glm_plain_verdict(&mut self, d: &GlmData, cfg: &IrlsCfg, pool: &Pool, ctx: &Ctx) -> Result<separation::Certified, RfError> {
        let y: Vec<f64> = d.y.iter().map(|&y| if y > 0.0 { 1.0 } else { 0.0 }).collect();
        let plain = GlmData {
            family: d.family,
            n: d.n,
            y,
            k: d.k,
            x: d.x.clone(),
            cols: d.cols.clone(),
            sd_x: d.sd_x.clone(),
            center: d.center.clone(),
            off: None,
            tw: None,
            pre_const_lny: None, raw: None,
        };
        // Not too tight: the separated rows vanish in the end.
        let tol = cfg.tol.max(1e-8);
        let cfg = IrlsCfg {
            tol,
            maxiter: cfg.maxiter.max(SEP_MAXITER),
            highest: 0.1 * tol,
            start_tol: irls::START_INNER_TOL.max(tol),
            log: false,
            want_coefs: false,
            lean_poisson_robust: false,
            step_sep: None,
            resume: None,
            from_eta: false,
            low_means: false,
            ..*cfg
        };
        let ybar = wmean(&plain.y, None, pool);
        let mut mu: Vec<f64> = plain.y.iter().map(|&y| 0.5 * (y + ybar)).collect();
        let mut eta = vec![0.0; plain.n];
        if cfg.partial_out {
            self.absorber.set_weights(None, pool, ctx)?;
        }
        let newton = Cell::new(cfg.partial_out && self.newton_fits(plain.k));
        let Some(mut out) = unless_stuck(solve(self.absorber.as_mut(), &newton, &plain, &mut mu, &mut eta, &cfg, None, pool, ctx))? else {
            return Ok(separation::Certified::Unclear(Vec::new()));
        };
        out.sep_certified = false;
        if mu.len() != plain.n {
            mu = eta.iter().map(|e| e.exp()).collect();
        }
        let mut out = self.glm_judge(&plain, &mu, out, &cfg, pool, ctx)?;
        if out.sep_certified {
            return Ok(separation::Certified::Nothing);
        }
        if let Some(verdict) = out.sep_verdict.take() {
            return Ok(verdict);
        }
        let mut certify = |cand: &[f64]| {
            separation::certify_candidates(self.absorber.as_mut(), &plain, cand, Some(&mu), cfg.inner_maxiter, cfg.partial_out, pool, ctx)
        };
        let verdict = certify(&out.sep_candidates)?;
        if matches!(verdict, separation::Certified::Separated(..)) {
            return Ok(verdict);
        }
        let all: Vec<f64> = plain.y.iter().zip(&out.sep_candidates).map(|(&y, &c)| if y == 0.0 { c.max(1.0) } else { 0.0 }).collect();
        Ok(verdict.then(certify(&all)?))
    }

    /// Finishes an undecided separation check ([`SepRounds::undecided`]) where the fit itself
    /// cannot: fits the model for the sake of its steps only, with the Newton solver or, where that
    /// does not apply or gives up, with IRLS. Leaves the weights `d.tw` in the absorber.
    #[allow(clippy::too_many_arguments)]
    fn glm_separate_by_fit(
        &mut self,
        d: &mut GlmData,
        status: &mut [u8],
        rounds: &mut SepRounds,
        s: &Spec,
        g: &GlmOptions,
        partial_out: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(), RfError> {
        rounds.undecided = false;
        let mut cfg = IrlsCfg {
            tol: g.tol,
            maxiter: g.maxiter.max(SEP_MAXITER),
            highest: g.itol.min(0.1 * g.tol).max(1e-12),
            start_tol: irls::START_INNER_TOL.max(g.tol),
            inner_maxiter: s.maxiter,
            exact: map_exact(&self.terms),
            log: false,
            sd_y: 1.0,
            check_sep: false,
            fixest: false,
            may_fall: false,
            collinear: GlmCollinear::Ppmlhdfe,
            partial_out,
            ml_ltol: None,
            ml_ll_const: 0.0,
            init_mean: false,
            has_const: partial_out,
            want_coefs: false,
            lean_poisson_robust: false,
            step_sep: Some(separation::STEP_LEVEL),
            resume: None,
            from_eta: false,
            low_means: false,
        };
        let ybar = wmean(&d.y, d.tw.as_deref(), pool);
        let mut mu: Vec<f64> = d.y.iter().map(|&y| 0.5 * (y + ybar)).collect();
        let mut eta = vec![0.0; d.n];
        let newton = Cell::new(partial_out && self.newton_fits(d.k));
        let complete = loop {
            // Where this fit does not converge, that of the caller will report it.
            let Some(mut out) = unless_stuck(solve(self.absorber.as_mut(), &newton, d, &mut mu, &mut eta, &cfg, None, pool, ctx))? else {
                break false;
            };
            rounds.iterations += out.iter - usize::from(cfg.resume.take().is_some());
            self.glm_doubt(d, &mut mu, &eta, &mut out, pool);
            if !out.sep_certified && out.sep_candidates.is_empty() {
                out = self.glm_judge(d, &mu, out, &cfg, pool, ctx)?;
            }
            if out.sep_certified {
                break true;
            }
            if let Some(complete) = self.glm_settle_candidates(d, status, &mut mu, &mut eta, &mut out, &mut cfg, rounds, g.itol, pool, ctx)? {
                if !complete || rounds.near.is_empty() {
                    break complete;
                }
                cfg.start_tol = out.tol_in;
                cfg.from_eta = true;
                let last = unless_stuck(solve(self.absorber.as_mut(), &newton, d, &mut mu, &mut eta, &cfg, None, pool, ctx))?;
                if mu.len() != d.n {
                    mu = eta.iter().map(|e| e.exp()).collect();
                }
                break last.is_some_and(|last| last.converged) && separation::at_rest(d, &mu, &rounds.near, ctx);
            }
            newton.set(newton.get() && self.newton_fits(d.k));
            cfg.start_tol = out.tol_in;
            cfg.from_eta = true;
        };
        rounds.complete = complete;
        if partial_out {
            self.absorber.set_weights(d.tw.as_deref(), pool, ctx)?;
        }
        Ok(())
    }

    /// Completes a run that has not judged its own steps (IRLS, or Newton's where
    /// [`Session::glm_doubt`] withdrew the verdict) with the verdict of
    /// [`separation::judge_fit`]: `sep_certified` or `sep_candidates`.
    fn glm_judge(&mut self, d: &GlmData, mu: &[f64], mut out: IrlsOut, cfg: &IrlsCfg, pool: &Pool, ctx: &Ctx) -> Result<IrlsOut, RfError> {
        let before = self.absorber.weights().map(<[f64]>::to_vec);
        let (terms, order) = (&self.terms, self.absorber.row_order().to_vec());
        let levels = || level_codes(terms, &order);
        // IRLS returns the weights of its last iteration and the residual of the working response,
        // (y - mu) / mu - step.
        let last = (out.w.len() == d.n && out.resid.len() == d.n).then(|| {
            let mu_before = |i: usize| d.tw.as_deref().map_or(out.w[i], |t| out.w[i] / t[i]);
            (0..d.n).map(|i| out.resid[i] - (d.y[i] - mu_before(i)) / mu_before(i)).collect::<Vec<f64>>()
        });
        match separation::judge_fit(self.absorber.as_mut(), d, mu, last, levels, cfg.inner_maxiter, cfg.partial_out, pool, ctx)? {
            separation::Judged::Candidates(cand) => out.sep_candidates = cand,
            separation::Judged::Settled(cand, verdict) => {
                out.sep_candidates = cand;
                out.sep_verdict = Some(verdict);
            }
            separation::Judged::Free => {
                out.sep_certified = true;
                if cfg.partial_out {
                    self.absorber.set_weights(before.as_deref(), pool, ctx)?;
                }
            }
        }
        Ok(out)
    }

    /// Withdraws the verdict of the Newton solver that no observation is separated where a zero row
    /// has vanished ([`separation::vanishing`]): [`Session::glm_judge`] then looks at it again.
    fn glm_doubt(&self, d: &GlmData, mu: &mut Vec<f64>, eta: &[f64], out: &mut IrlsOut, pool: &Pool) {
        if !out.sep_certified {
            return;
        }
        let from_eta = |mu: &mut Vec<f64>| {
            mu.clear();
            mu.extend(eta.iter().map(|e| e.exp()));
        };
        // The solver may have left the means in the absorber, as its weights.
        let held = self.absorber.weights().filter(|w| mu.len() != d.n && d.tw.is_none() && w.len() == d.n);
        if mu.len() != d.n && held.is_none() {
            from_eta(mu);
        }
        let levels = || level_codes(&self.terms, self.absorber.row_order());
        let rel = if out.fell { separation::VANISHED } else { separation::VANISHED_NEWTON };
        if !separation::vanishing(d, held.unwrap_or(mu), levels, rel, pool).is_empty() {
            out.sep_certified = false;
            if mu.len() != d.n {
                from_eta(mu);
            }
        }
    }

    /// Drops the rows with a certificate `z` > 0 of separation ([`Session::glm_drop`]) and notes them in `rounds`.
    fn glm_drop_separated(&mut self, d: &mut GlmData, z: &[f64], rounds: &mut SepRounds, extra: Vec<&mut Vec<f64>>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        let mut origin = rounds.origin.take().unwrap_or_else(|| self.row_order().iter().map(|&k| f64::from(k)).collect());
        rounds.tagged.extend((0..d.n).filter(|&i| z[i] > 0.0).map(|i| (origin[i] as u32, z[i])));
        let mut all: Vec<&mut Vec<f64>> = extra.into_iter().chain([&mut origin]).collect();
        self.glm_drop(d, &z.iter().map(|z| *z > 0.0).collect::<Vec<_>>(), &mut all, pool, ctx)?;
        rounds.origin = Some(origin);
        Ok(())
    }

    /// Drops the separated rows (row order) through [`Session::drop_obs`] and remaps `d` and the
    /// `extra` row vectors to the new row order.
    fn glm_drop(&mut self, d: &mut GlmData, sep: &[bool], extra: &mut [&mut Vec<f64>], pool: &Pool, ctx: &Ctx) -> Result<DropReport, RfError> {
        let old_kept = self.kept_index().to_vec();
        let old_order: Vec<u32> = self.row_order().to_vec();
        let mut drop = vec![false; old_kept.len()];
        for (row, &s) in sep.iter().enumerate() {
            if s {
                drop[old_order[row] as usize] = true;
            }
        }
        let rep = self.drop_obs(&drop, ctx)?;
        // Old kept position of every new kept observation, then old row of every new row.
        let mut pos = Vec::with_capacity(self.n());
        let mut j = 0usize;
        for &inp in self.kept_index() {
            while old_kept[j] != inp {
                j += 1;
            }
            pos.push(j);
            j += 1;
        }
        let mut inv = vec![0usize; old_kept.len()];
        for (row, &kk) in old_order.iter().enumerate() {
            inv[kk as usize] = row;
        }
        let map: Vec<usize> = self.row_order().iter().map(|&kk| inv[pos[kk as usize]]).collect();
        let pick = |v: &[f64]| -> Vec<f64> { map.iter().map(|&m| v[m]).collect() };
        d.y = pick(&d.y);
        let rows = |x: &[f64], k: usize| -> Vec<f64> { map.iter().flat_map(|&m| x[m * k..(m + 1) * k].iter().copied()).collect() };
        if let Some(raw) = &mut d.raw {
            raw.x = rows(&raw.x, raw.k);
            d.x = raw.x.clone();
            (d.k, d.cols, d.sd_x, d.center) = (raw.k, raw.cols.clone(), raw.sd_x.clone(), raw.center.clone());
        } else {
            d.x = rows(&d.x, d.k);
        }
        d.off = d.off.as_deref().map(pick);
        d.tw = self.weights.as_deref().map(|w| vcov::to_row_order(w, self.row_order(), pool)).transpose()?;
        d.n = map.len();
        d.pre_const_lny = None;
        for v in extra.iter_mut() {
            **v = pick(v);
        }
        let more = rep.singletons + rep.fe_separated;
        if more > 0 {
            ctx.log(&format!("{{txt}}(dropped {more} singleton observation{})", plural(more as usize)));
        }
        Ok(rep)
    }

    /// Splits [y, x...] (row order), validates and standardizes them (y for Poisson, x always),
    /// and drops regressors collinear with the fixed effects or each other. Returns the working
    /// data, the status per regressor sent, and sd_y.
    #[allow(clippy::too_many_arguments)]
    fn glm_data(
        &mut self,
        rows: Vec<f64>,
        nx: usize,
        offset: Option<Vec<f64>>,
        g: &GlmOptions,
        inner_maxiter: usize,
        has_const: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(GlmData, Vec<u8>, f64, f64, Option<Vec<f64>>), RfError> {
        let fam = g.family;
        let n0 = self.n();
        let r0 = 1 + nx;

        // Split [y, x...], validate finiteness / domain, and accumulate standardization sums in
        // fixed chunks (thread-count deterministic).
        let mut y_uninit = par::take_f64_uninit(n0)?;
        let mut x_uninit = par::take_f64_uninit(n0 * nx)?;
        struct SplitPart {
            bad_finite: bool,
            neg_y: bool,
            sums: Vec<f64>,
        }
        let n_sums = 2 * (1 + nx);
        let split_chunk = |yc: &mut [std::mem::MaybeUninit<f64>], xc: &mut [std::mem::MaybeUninit<f64>], rc: &[f64]| -> SplitPart {
            let mut bad_finite = false;
            let mut neg_y = false;
            let mut sums = vec![0.0; n_sums];
            for (k, row) in rc.chunks_exact(r0).enumerate() {
                let raw_y = row[0];
                if !raw_y.is_finite() {
                    bad_finite = true;
                }
                let yi = if fam == Family::Poisson {
                    if raw_y < 0.0 {
                        neg_y = true;
                    }
                    raw_y
                } else {
                    f64::from(u8::from(raw_y != 0.0))
                };
                yc[k].write(yi);
                sums[0] += yi;
                sums[1] += yi * yi;
                let xdst = &mut xc[k * nx..(k + 1) * nx];
                for (j, &xv) in row[1..].iter().enumerate() {
                    if !xv.is_finite() {
                        bad_finite = true;
                    }
                    xdst[j].write(xv);
                    sums[2 + 2 * j] += xv;
                    sums[2 + 2 * j + 1] += xv * xv;
                }
            }
            SplitPart { bad_finite, neg_y, sums }
        };
        let parts: Vec<SplitPart> = if n0 <= CHUNK {
            vec![split_chunk(&mut y_uninit, &mut x_uninit, &rows)]
        } else if pool.threads() <= 1 {
            if nx == 0 {
                y_uninit.chunks_mut(CHUNK).zip(rows.chunks(CHUNK * r0)).map(|(yc, rc)| split_chunk(yc, &mut [], rc)).collect()
            } else {
                y_uninit
                    .chunks_mut(CHUNK)
                    .zip(x_uninit.chunks_mut(CHUNK * nx))
                    .zip(rows.chunks(CHUNK * r0))
                    .map(|((yc, xc), rc)| split_chunk(yc, xc, rc))
                    .collect()
            }
        } else if nx == 0 {
            pool.install(|| {
                y_uninit
                    .par_chunks_mut(CHUNK)
                    .zip(rows.par_chunks(CHUNK * r0))
                    .map(|(yc, rc)| split_chunk(yc, &mut [], rc))
                    .collect()
            })
        } else {
            pool.install(|| {
                y_uninit
                    .par_chunks_mut(CHUNK)
                    .zip(x_uninit.par_chunks_mut(CHUNK * nx))
                    .zip(rows.par_chunks(CHUNK * r0))
                    .map(|((yc, xc), rc)| split_chunk(yc, xc, rc))
                    .collect()
            })
        };
        par::recycle_f64(rows);
        // SAFETY: every slot of `y_uninit` (`0..n0`) and `x_uninit` (`0..n0*nx`) was written above.
        let y = unsafe { par::assume_init(y_uninit) };
        let x = unsafe { par::assume_init(x_uninit) };
        let bad_finite = parts.iter().any(|p| p.bad_finite);
        let neg_y = parts.iter().any(|p| p.neg_y);
        let mut sums = vec![0.0; n_sums];
        for p in &parts {
            for (a, &b) in sums.iter_mut().zip(&p.sums) {
                *a += b;
            }
        }
        self.glm_data_from_split(y, x, sums, bad_finite, neg_y, None, None, nx, offset, g, inner_maxiter, has_const, pool, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn glm_data_from_split(
        &mut self,
        mut y: Vec<f64>,
        mut x: Vec<f64>,
        sums: Vec<f64>,
        bad_finite: bool,
        neg_y: bool,
        prescaled: Option<(f64, Vec<f64>, f64)>,
        pre_ylny_lg: Option<(f64, f64)>,
        nx: usize,
        offset: Option<Vec<f64>>,
        g: &GlmOptions,
        inner_maxiter: usize,
        has_const: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(GlmData, Vec<u8>, f64, f64, Option<Vec<f64>>), RfError> {
        let fam = g.family;
        let n0 = self.n();
        let off_bad = match offset.as_deref() {
            None => false,
            Some(o) if o.len() <= CHUNK || pool.threads() <= 1 => o.iter().any(|v| !v.is_finite()),
            Some(o) => pool.install(|| o.par_chunks(CHUNK).any(|c| c.iter().any(|v| !v.is_finite()))),
        };
        if bad_finite || off_bad {
            par::recycle_f64(y);
            par::recycle_f64(x);
            return Err(RfError::InvalidInput("glm: missing values in the data".into()));
        }
        if fam == Family::Poisson && neg_y {
            par::recycle_f64(y);
            par::recycle_f64(x);
            return Err(RfError::Code(459, "dependent variable must be greater than or equal to zero".into()));
        }
        let nf = n0 as f64;
        // Dividing y by sd_y shifts eta by -ln sd_y, which only a free constant absorbs: without
        // one in the absorbed space (slope-only terms or noabsorb+noconstant) y keeps its scale.
        let (sd_y, sd_x, already_scaled, prescaled_min_pos) = match prescaled {
            Some((p_sdy, p_sdx, p_mp)) if p_sdx.len() == nx => (p_sdy, p_sdx, true, p_mp),
            _ => {
                let sy = if fam == Family::Poisson && self.has_intercept() && has_const { sd_from_sums(nf, sums[0], sums[1]) } else { 1.0 };
                let sx: Vec<f64> = (0..nx).map(|j| sd_from_sums(nf, sums[2 + 2 * j], sums[2 + 2 * j + 1])).collect();
                (sy, sx, false, f64::INFINITY)
            }
        };
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
unsafe fn scale_yx_minpos_avx512(yc: &mut [f64], xc: &mut [f64], inv_sd_y: f64, inv_sd_x: f64) -> f64 {
    use std::arch::x86_64::*;

    let len = yc.len();
    assert_eq!(xc.len(), len);
    // SAFETY: `len` verified equal for `yc` and `xc`, and AVX-512F+DQ+VL verified.
    unsafe {
        let yp = yc.as_mut_ptr();
        let xp = xc.as_mut_ptr();
        let v_sy = _mm512_set1_pd(inv_sd_y);
        let v_sx = _mm512_set1_pd(inv_sd_x);
        let vzero = _mm512_setzero_pd();
        let mut vmp = _mm512_set1_pd(f64::INFINITY);
        let mut j = 0usize;
        while j + 8 <= len {
            let vy = _mm512_mul_pd(_mm512_loadu_pd(yp.add(j)), v_sy);
            let vx = _mm512_mul_pd(_mm512_loadu_pd(xp.add(j)), v_sx);
            _mm512_storeu_pd(yp.add(j), vy);
            _mm512_storeu_pd(xp.add(j), vx);
            let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vy, vzero);
            vmp = _mm512_mask_min_pd(vmp, pos, vy, vmp);
            j += 8;
        }
        let v4 = _mm256_min_pd(_mm512_castpd512_pd256(vmp), _mm512_extractf64x4_pd::<1>(vmp));
        let v2 = _mm_min_pd(_mm256_castpd256_pd128(v4), _mm256_extractf128_pd::<1>(v4));
        let mut mp = _mm_cvtsd_f64(_mm_min_sd(v2, _mm_unpackhi_pd(v2, v2)));
        while j < len {
            let yi = *yp.add(j) * inv_sd_y;
            *yp.add(j) = yi;
            if yi > 0.0 {
                mp = mp.min(yi);
            }
            *xp.add(j) *= inv_sd_x;
            j += 1;
        }
        mp
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn scale_yx_minpos_avx2(yc: &mut [f64], xc: &mut [f64], inv_sd_y: f64, inv_sd_x: f64) -> f64 {
    use std::arch::x86_64::*;

    let len = yc.len();
    assert_eq!(xc.len(), len);
    // SAFETY: `len` verified equal for `yc` and `xc`, and AVX2+FMA verified.
    unsafe {
        let yp = yc.as_mut_ptr();
        let xp = xc.as_mut_ptr();
        let v_sy = _mm256_set1_pd(inv_sd_y);
        let v_sx = _mm256_set1_pd(inv_sd_x);
        let vzero = _mm256_setzero_pd();
        let vinf = _mm256_set1_pd(f64::INFINITY);
        let mut vmp = vinf;
        let mut j = 0usize;
        while j + 4 <= len {
            let vy = _mm256_mul_pd(_mm256_loadu_pd(yp.add(j)), v_sy);
            let vx = _mm256_mul_pd(_mm256_loadu_pd(xp.add(j)), v_sx);
            _mm256_storeu_pd(yp.add(j), vy);
            _mm256_storeu_pd(xp.add(j), vx);
            let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(vy, vzero);
            vmp = _mm256_min_pd(vmp, _mm256_blendv_pd(vinf, vy, pos));
            j += 4;
        }
        let v2 = _mm_min_pd(_mm256_castpd256_pd128(vmp), _mm256_extractf128_pd::<1>(vmp));
        let mut mp = _mm_cvtsd_f64(_mm_min_sd(v2, _mm_unpackhi_pd(v2, v2)));
        while j < len {
            let yi = *yp.add(j) * inv_sd_y;
            *yp.add(j) = yi;
            if yi > 0.0 {
                mp = mp.min(yi);
            }
            *xp.add(j) *= inv_sd_x;
            j += 1;
        }
        mp
    }
}

#[inline]
fn scale_yx_minpos_chunk(yc: &mut [f64], xc: &mut [f64], inv_sd_y: f64, inv_sd_x: f64, has_avx512: bool, has_avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512 {
            // SAFETY: caller verified AVX-512F+DQ+VL+AVX2+FMA.
            return unsafe { scale_yx_minpos_avx512(yc, xc, inv_sd_y, inv_sd_x) };
        }
        if has_avx2 {
            // SAFETY: caller verified AVX2+FMA.
            return unsafe { scale_yx_minpos_avx2(yc, xc, inv_sd_y, inv_sd_x) };
        }
    }
    let _ = (has_avx512, has_avx2);
    let mut mp = f64::INFINITY;
    for (yi, xi) in yc.iter_mut().zip(xc.iter_mut()) {
        *yi *= inv_sd_y;
        if *yi > 0.0 {
            mp = mp.min(*yi);
        }
        *xi *= inv_sd_x;
    }
    mp
}

        if already_scaled {
            if sd_y != 1.0 && prescaled_min_pos <= 1e-6 {
                ctx.log(&format!(
                    "{{err}}warning: dependent variable takes very low values after standardizing ({prescaled_min_pos:e})"
                ));
            }
        } else if sd_y != 1.0 && nx == 1 {
            let inv_sd_y = 1.0 / sd_y;
            let inv_sd_x0 = 1.0 / sd_x[0];
            let has_avx2 = par::has_avx2_fma();
            let has_avx512 = has_avx2 && par::has_avx512();
            let min_pos = if n0 <= CHUNK || pool.threads() <= 1 {
                scale_yx_minpos_chunk(&mut y, &mut x, inv_sd_y, inv_sd_x0, has_avx512, has_avx2)
            } else {
                let mps: Vec<f64> = pool.install(|| {
                    y.par_chunks_mut(CHUNK)
                        .zip(x.par_chunks_mut(CHUNK))
                        .map(|(yc, xc)| scale_yx_minpos_chunk(yc, xc, inv_sd_y, inv_sd_x0, has_avx512, has_avx2))
                        .collect()
                });
                mps.into_iter().fold(f64::INFINITY, f64::min)
            };
            if min_pos <= 1e-6 {
                ctx.log(&format!("{{err}}warning: dependent variable takes very low values after standardizing ({min_pos:e})"));
            }
        } else if sd_y != 1.0 && nx > 0 {
            let inv_sd_y = 1.0 / sd_y;
            let inv_sd_x: Vec<f64> = sd_x.iter().map(|&s| 1.0 / s).collect();
            let min_pos = if n0 <= CHUNK || pool.threads() <= 1 {
                let mut mp = f64::INFINITY;
                for (yi, row) in y.iter_mut().zip(x.chunks_exact_mut(nx)) {
                    *yi *= inv_sd_y;
                    if *yi > 0.0 {
                        mp = mp.min(*yi);
                    }
                    for (v, &inv_s) in row.iter_mut().zip(&inv_sd_x) {
                        *v *= inv_s;
                    }
                }
                mp
            } else {
                let mps: Vec<f64> = pool.install(|| {
                    y.par_chunks_mut(CHUNK)
                        .zip(x.par_chunks_mut(CHUNK * nx))
                        .map(|(yc, xc)| {
                            let mut mp = f64::INFINITY;
                            for (yi, row) in yc.iter_mut().zip(xc.chunks_exact_mut(nx)) {
                                *yi *= inv_sd_y;
                                if *yi > 0.0 {
                                    mp = mp.min(*yi);
                                }
                                for (v, &inv_s) in row.iter_mut().zip(&inv_sd_x) {
                                    *v *= inv_s;
                                }
                            }
                            mp
                        })
                        .collect()
                });
                mps.into_iter().fold(f64::INFINITY, f64::min)
            };
            if min_pos <= 1e-6 {
                ctx.log(&format!("{{err}}warning: dependent variable takes very low values after standardizing ({min_pos:e})"));
            }
        } else {
            if sd_y != 1.0 {
                let inv_sd_y = 1.0 / sd_y;
                let min_pos = if n0 <= CHUNK || pool.threads() <= 1 {
                    let mut mp = f64::INFINITY;
                    for v in &mut y {
                        *v *= inv_sd_y;
                        if *v > 0.0 {
                            mp = mp.min(*v);
                        }
                    }
                    mp
                } else {
                    let mps: Vec<f64> = pool.install(|| {
                        y.par_chunks_mut(CHUNK)
                            .map(|yc| {
                                let mut mp = f64::INFINITY;
                                for v in yc {
                                    *v *= inv_sd_y;
                                    if *v > 0.0 {
                                        mp = mp.min(*v);
                                    }
                                }
                                mp
                            })
                            .collect()
                    });
                    mps.into_iter().fold(f64::INFINITY, f64::min)
                };
                if min_pos <= 1e-6 {
                    ctx.log(&format!("{{err}}warning: dependent variable takes very low values after standardizing ({min_pos:e})"));
                }
            }
            if nx > 0 {
                let inv_sd_x: Vec<f64> = sd_x.iter().map(|&s| 1.0 / s).collect();
                if n0 <= CHUNK || pool.threads() <= 1 {
                    for row in x.chunks_exact_mut(nx) {
                        for (v, &inv_s) in row.iter_mut().zip(&inv_sd_x) {
                            *v *= inv_s;
                        }
                    }
                } else {
                    pool.install(|| {
                        x.par_chunks_mut(CHUNK * nx).for_each(|xc| {
                            for row in xc.chunks_exact_mut(nx) {
                                for (v, &inv_s) in row.iter_mut().zip(&inv_sd_x) {
                                    *v *= inv_s;
                                }
                            }
                        })
                    });
                }
            }
        }
        let tw = self.weights.as_deref().map(|w| vcov::to_row_order(w, self.row_order(), pool)).transpose()?;
        let pre_const_lny = match pre_ylny_lg {
            Some((sum_ylny_orig, _)) if fam == Family::Poisson && tw.is_none() && sum_ylny_orig.is_finite() => {
                if sd_y == 1.0 {
                    Some(sum_ylny_orig)
                } else {
                    let inv_sy = 1.0 / sd_y;
                    let term_shift = inv_sy.ln() * sums[0];
                    let combined = sum_ylny_orig + term_shift;
                    if combined.is_finite() && combined.abs() >= 1e-3 * (sum_ylny_orig.abs() + term_shift.abs()) {
                        Some(inv_sy * combined)
                    } else {
                        None
                    }
                }
            }
            _ => None,
        };
        let mut d = GlmData { family: fam, n: n0, y, k: nx, x, cols: (0..nx).collect(), sd_x, center: vec![0.0; nx], off: offset, tw, pre_const_lny, raw: None };
        let mut status = vec![STATUS_OK; nx];
        let squares = |j: usize| sums[2 + 2 * j + 1];
        if g.collinear == GlmCollinear::Ppmlhdfe {
            // Regressors that are 0 but for rounding errors; ppmlhdfe takes values within 1e-12 for 0.
            let zero = |j: usize| squares(j) > 0.0 && squares(j) <= ols::ZERO_SS.max(1e-24 * nf) * d.sd_x[j] * d.sd_x[j];
            let keep: Vec<usize> = (0..nx).filter(|&j| !zero(j)).collect();
            if keep.len() < nx {
                (0..nx).filter(|&j| zero(j)).for_each(|j| status[j] = STATUS_COLLINEAR);
                keep_columns(&mut d, &keep, pool)?;
            }
        }
        if self.has_intercept() && has_const {
            // Means of more than 1e4 standard deviations.
            let far = |j: usize| squares(j) - sums[2 + 2 * j] * sums[2 + 2 * j] / nf <= 1e-8 * squares(j);
            let far: Vec<usize> = (0..d.k).filter(|&c| far(d.cols[c])).collect();
            center_columns(&mut d, &far, pool);
        }
        let defer_collinear = fam == Family::Poisson
            && g.separation.relu
            && self.sep_fe
            && d.k > 0
            && d.tw.is_none()
            && !d.is_centered()
            && !self.terms.is_empty()
            && self.absorber.as_fe_solver_mut().is_some_and(|fe| fe.can_rule_out_separation(d.k));
        let deferred_x_sumsq = if defer_collinear {
            Some(d.cols.iter().zip(&d.sd_x).map(|(&j, sd)| squares(j) / (sd * sd)).collect())
        } else {
            // By the fixest and pyfixest rules the first IRLS iteration decides on collinearity. The separation
            // check needs columns of full rank and sees to that itself ([`Session::glm_separate`]).
            if g.collinear == GlmCollinear::Ppmlhdfe && !g.separation.relu {
                // Observations may still be dropped by other rules.
                if g.separation.mu || fam == Family::Logit && self.terms.iter().any(|t| !t.intercept) {
                    d.keep_raw(pool)?;
                }
                self.glm_collinear(&mut d, &mut status, g.itol, inner_maxiter, has_const || !self.terms.is_empty(), None, pool, ctx)?;
            }
            None
        };
        ctx.check()?;
        let y_mean = if n0 > 0 { (sums[0] / sd_y) / nf } else { 0.0 };
        Ok((d, status, sd_y, y_mean, deferred_x_sumsq))
    }

    #[allow(clippy::too_many_arguments)]
    fn glm_body(
        &mut self,
        rows: Vec<f64>,
        nx: usize,
        offset: Option<Vec<f64>>,
        s: &Spec,
        g: &GlmOptions,
        conv: GlmConvention,
        mode: OutMode,
        keep_unadjusted_vce: bool,
        ml: (bool, Option<f64>, f64, Option<&[f64]>),
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>, Option<GlmParts>, Option<GlmEngineExtra>), RfError> {
        let has_const = !(s.noconstant && self.terms.is_empty());
        self.absorber.set_multi_solve(true);
        let (d, status, sd_y, y_mean, deferred_x_sumsq) = self.glm_data(rows, nx, offset, g, s.maxiter, has_const, pool, ctx)?;
        self.glm_body_with_data(d, status, sd_y, y_mean, deferred_x_sumsq, nx, s, g, conv, mode, keep_unadjusted_vce, ml, wb, ctx, pool)
    }

    #[allow(clippy::too_many_arguments)]
    fn glm_body_with_data(
        &mut self,
        mut d: GlmData,
        mut status: Vec<u8>,
        sd_y: f64,
        y_mean: f64,
        deferred_x_sumsq: Option<Vec<f64>>,
        nx: usize,
        s: &Spec,
        g: &GlmOptions,
        conv: GlmConvention,
        mode: OutMode,
        keep_unadjusted_vce: bool,
        ml: (bool, Option<f64>, f64, Option<&[f64]>),
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>, Option<GlmParts>, Option<GlmEngineExtra>), RfError> {
        let fam = g.family;
        let inner_maxiter = s.maxiter;
        let has_const = !(s.noconstant && self.terms.is_empty());
        let partial_out = has_const || !self.terms.is_empty();

        // Separation (relu; `fe` ran at prepare). What cannot be ruled out before the fit is settled
        // by the fit's own steps: the main fit's, or, where that follows other rules (fixest or `ml`
        // conventions), those of a fit of its own.
        let mut num_sep = 0u64;
        // False when it could not be settled; the fit then reports the incomplete check.
        let mut sep_complete = true;
        let can_newton = fam == Family::Poisson && conv != GlmConvention::Fixest && ml.1.is_none() && !ml.0 && partial_out && g.collinear == GlmCollinear::Ppmlhdfe;
        let mut in_fit: Option<SepRounds> = None;
        let mut spared = false;
        if g.separation.relu {
            let mut rounds = self.glm_separate(&mut d, &mut status, g.itol, inner_maxiter, deferred_x_sumsq, partial_out, pool, ctx)?;
            if rounds.undecided && !can_newton {
                self.glm_separate_by_fit(&mut d, &mut status, &mut rounds, s, g, partial_out, pool, ctx)?;
            }
            sep_complete = rounds.complete;
            num_sep += rounds.tagged.len() as u64;
            if rounds.spared && !rounds.undecided {
                self.glm_collinear(&mut d, &mut status, g.itol, inner_maxiter, partial_out, None, pool, ctx)?;
            }
            in_fit = rounds.undecided.then_some(SepRounds { tagged: Vec::new(), ..rounds });
        }
        if fam == Family::Logit && self.sep_fe && !ml.0 {
            num_sep += self.glm_drop_by_lone_slopes(&mut d, &mut status, g.itol, inner_maxiter, partial_out, pool, ctx)?;
        }
        if in_fit.is_none() && (g.separation.relu || !g.separation.mu) {
            d.raw = None;
        }

        // Initial values of mu: fixest's `family$initialize` in fixest mode (Poisson y + 0.1, on
        // the standardized scale; binomial (w*y + 1/2)/(w + 1) with the prior weights), else
        // ppmlhdfe `guess()` and, for logit, (y + 1/2)/2.
        let fixest = conv == GlmConvention::Fixest;
        let will_newton = can_newton && self.newton_fits(d.k);
        let defer_simple_mu =
            will_newton && fam == Family::Poisson && matches!(g.guess, Guess::Simple) && ml.3.is_none() && !ml.0 && !fixest && d.tw.is_none();

        let (mut mu, init_simple): (Vec<f64>, Option<f64>) = if defer_simple_mu {
            let ybar = if num_sep == 0 { y_mean } else { wmean(&d.y, None, pool) };
            (Vec::new(), Some(ybar))
        } else {
            let init_mu = |f: &(dyn Fn(usize, f64) -> f64 + Sync)| -> Result<Vec<f64>, RfError> {
                let mut out = par::take_f64_uninit(d.n)?;
                if d.n <= CHUNK || pool.threads() <= 1 {
                    for (i, (m, &yi)) in out.iter_mut().zip(&d.y).enumerate() {
                        m.write(f(i, yi));
                    }
                } else {
                    pool.install(|| {
                        out.par_chunks_mut(CHUNK).zip(d.y.par_chunks(CHUNK)).enumerate().for_each(|(ci, (mc, yc))| {
                            let base = ci * CHUNK;
                            for (k, (m, &yi)) in mc.iter_mut().zip(yc).enumerate() {
                                m.write(f(base + k, yi));
                            }
                        })
                    });
                }
                // SAFETY: every slot of `0..d.n` was written above.
                Ok(unsafe { par::assume_init(out) })
            };
            let mu_vec = if let Some(m0) = ml.3 {
                if m0.len() != d.n {
                    return Err(RfError::InvalidInput(format!("glm: init_mu length {} != {}", m0.len(), d.n)));
                }
                let mut m = vcov::to_row_order(m0, self.row_order(), pool)?;
                if fam == Family::Poisson && sd_y != 1.0 {
                    let inv_sd_y = 1.0 / sd_y;
                    for v in &mut m {
                        *v *= inv_sd_y;
                    }
                }
                m
            } else {
                match (fam, g.guess) {
                    (Family::Poisson, _) if fixest => {
                        let add = 0.1 / sd_y;
                        init_mu(&|_, y| y + add)?
                    }
                    (Family::Poisson, _) if ml.0 => {
                        let ybar = wmean(&d.y, d.tw.as_deref(), pool);
                        init_mu(&|_, _| ybar)?
                    }
                    (Family::Logit, _) if ml.0 => {
                        let p0 = if has_const { wmean(&d.y, d.tw.as_deref(), pool) } else { 0.5 };
                        init_mu(&|_, _| p0)?
                    }
                    (Family::Logit, _) if fixest => {
                        let tw = d.tw.as_deref();
                        init_mu(&|i, y| tw.map_or((y + 0.5) / 2.0, |t| (t[i] * y + 0.5) / (t[i] + 1.0)))?
                    }
                    (Family::Logit, _) => init_mu(&|_, y| (y + 0.5) / 2.0)?,
                    (_, Guess::Simple) => {
                        let ybar = if d.tw.is_none() && num_sep == 0 { y_mean } else { wmean(&d.y, d.tw.as_deref(), pool) };
                        init_mu(&|_, y| 0.5 * (y + ybar))?
                    }
                    (_, Guess::Ols) => self.glm_ols_guess(&d, g, inner_maxiter, partial_out, pool, ctx)?,
                }
            };
            (mu_vec, None)
        };

        let want_fe_coefs = s.want_d || (s.want_fe && self.terms.iter().any(|t| t.save));
        let want_coefs = want_fe_coefs || ((mode == OutMode::Both || mode == OutMode::FitPartsOnly) && self.terms.iter().any(|t| t.save));
        let effective_vce = match (&self.vce, fam, self.weight_kind, conv) {
            (Vce::Unadjusted, Family::Poisson, _, GlmConvention::Ppmlhdfe) | (Vce::Unadjusted, _, WeightKind::Pweight, GlmConvention::Ppmlhdfe)
                if !keep_unadjusted_vce =>
            {
                Vce::Robust
            }
            (v, ..) => v.clone(),
        };
        let lean_poisson_robust =
            fam == Family::Poisson && matches!(effective_vce, Vce::Robust) && mode == OutMode::ResultOnly && !want_fe_coefs && wb.is_none() && d.tw.is_none() && !d.is_centered() && d.k <= 32;

        // IRLS.
        let highest = g.itol.min(0.1 * g.tol).max(1e-12);
        let mut cfg = IrlsCfg {
            tol: g.tol,
            maxiter: g.maxiter,
            highest,
            start_tol: if ml.1.is_some() && self.terms.is_empty() { highest } else { irls::START_INNER_TOL.max(g.tol) },
            inner_maxiter,
            exact: map_exact(&self.terms),
            log: g.log,
            sd_y,
            check_sep: g.separation.mu && !g.separation.relu,
            fixest,
            may_fall: fixest && !g.separation.relu && fam == Family::Poisson,
            collinear: g.collinear,
            partial_out,
            ml_ltol: ml.1,
            ml_ll_const: ml.2,
            init_mean: ml.0,
            has_const,
            want_coefs,
            lean_poisson_robust,
            step_sep: in_fit.as_ref().map(|_| separation::STEP_LEVEL),
            resume: None,
            from_eta: false,
            low_means: false,
        };
        let mut eta_u = par::take_f64_uninit(d.n)?;
        let mut eta = if will_newton {
            // SAFETY: `newton::solve_poisson` initializes every element of `eta` before reading.
            unsafe { par::assume_init(eta_u) }
        } else {
            if d.n <= CHUNK || pool.threads() <= 1 {
                for slot in &mut eta_u {
                    slot.write(0.0);
                }
            } else {
                pool.install(|| eta_u.par_chunks_mut(CHUNK).for_each(|c| c.fill(std::mem::MaybeUninit::new(0.0))));
            }
            // SAFETY: every slot of `0..d.n` was zero-filled above.
            unsafe { par::assume_init(eta_u) }
        };
        let newton = Cell::new(will_newton);
        let mut near = Vec::new();
        let mut out: IrlsOut = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, init_simple, pool, ctx)?;
        let mut iter = out.iter;
        let mut subiter = out.subiter;
        if in_fit.is_some() {
            self.glm_doubt(&d, &mut mu, &eta, &mut out, pool);
        }
        while let Some(rounds) = in_fit.as_mut().filter(|_| !out.sep_certified) {
            if out.sep_candidates.is_empty() {
                out = self.glm_judge(&d, &mu, out, &cfg, pool, ctx)?;
                continue;
            }
            let before = rounds.tagged.len();
            let done = self.glm_settle_candidates(&mut d, &mut status, &mut mu, &mut eta, &mut out, &mut cfg, rounds, g.itol, pool, ctx)?;
            newton.set(newton.get() && self.newton_fits(d.k));
            num_sep += (rounds.tagged.len() - before) as u64;
            if let Some(complete) = done {
                sep_complete = complete;
                near = std::mem::take(&mut rounds.near);
                spared = rounds.spared;
                in_fit = None;
            }
            cfg.start_tol = out.tol_in;
            cfg.from_eta = true;
            out = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, None, pool, ctx)?;
            // The state to continue from was that of the run before: it is used once.
            iter += out.iter - usize::from(cfg.resume.take().is_some());
            subiter += out.subiter;
            if in_fit.is_some() {
                self.glm_doubt(&d, &mut mu, &eta, &mut out, pool);
            }
        }
        if spared || in_fit.is_some_and(|rounds| rounds.spared) {
            let k = d.k;
            self.glm_collinear(&mut d, &mut status, g.itol, inner_maxiter, partial_out, None, pool, ctx)?;
            if d.k < k {
                (cfg.step_sep, cfg.resume) = (None, None);
                cfg.start_tol = out.tol_in;
                cfg.from_eta = true;
                out = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, None, pool, ctx)?;
                iter += out.iter;
                subiter += out.subiter;
            }
        }
        if out.unsettled > 0.0 && cfg.step_sep.take().is_some() && !newton.get() {
            // IRLS has stopped early to have its rows judged; none is separated.
            cfg.start_tol = out.tol_in;
            cfg.from_eta = true;
            out = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, None, pool, ctx)?;
            iter += out.iter;
            subiter += out.subiter;
        }
        if out.n_sep > 0 {
            let n_sep = out.n_sep;
            ctx.log(&format!("{{txt}}(IRLS step detected {n_sep} separated observation{})", plural(n_sep)));
            num_sep += n_sep as u64;
            let sep = std::mem::take(&mut out.separated);
            let excluded = std::mem::take(&mut out.excluded);
            cfg.start_tol = out.tol_in;
            drop(out);
            if g.collinear != GlmCollinear::Ppmlhdfe {
                d.raw = None;
            }
            self.glm_drop(&mut d, &sep, &mut [&mut mu, &mut eta], pool, ctx)?;
            if g.collinear == GlmCollinear::Ppmlhdfe {
                self.glm_collinear(&mut d, &mut status, g.itol, inner_maxiter, partial_out, None, pool, ctx)?;
            } else if excluded.iter().any(|e| *e) {
                // The columns the first run excluded stay out; the re-run decides on the others.
                for (j, _) in excluded.iter().enumerate().filter(|(_, e)| **e) {
                    status[d.cols[j]] = STATUS_COLLINEAR;
                }
                let keep: Vec<usize> = (0..d.k).filter(|&j| !excluded[j]).collect();
                keep_columns(&mut d, &keep, pool)?;
            }
            cfg.check_sep = false;
            cfg.from_eta = false;
            cfg.exact = map_exact(&self.terms);
            out = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, None, pool, ctx)?;
            iter += out.iter;
            subiter += out.subiter;
        }
        if g.log {
            ctx.log("{txt}{hline 108}");
            ctx.log("{txt}(legend: {res}p{txt}: exact partial-out   {res}s{txt}: exact solver   {res}h{txt}: step-halving   {res}o{txt}: epsilon below tolerance)");
        }
        // Regressors that are combinations of the others at the final weights are omitted, and the model is fitted
        // again: the coefficients of the others are not the ones that they have without them.
        let res = loop {
            let (mut caveats, mut collinear) = (Vec::new(), Vec::new());
            if out.converged {
                let checked = self.glm_check(&d, out, &mut mu, &mut eta, &mut cfg.clone(), has_const, !matches!(effective_vce, Vce::Unadjusted), pool, ctx)?;
                iter += checked.iter;
                subiter += checked.subiter;
                (out, caveats, collinear) = (checked.out, checked.caveats, checked.collinear);
            }
            if !collinear.contains(&true) {
                let sep_complete = sep_complete && (near.is_empty() || out.converged && separation::at_rest(&d, &mu, &near, ctx));
                if out.converged && out.unsettled > 0.0 {
                    caveats.push(format!(
                        "warning: the last iteration still moved the linear predictor of some observations, by up to {} (totals, coefficients and standard errors have settled)",
                        fmt_e(out.unsettled, 1)
                    ));
                }
                if out.converged && fam == Family::Logit && !eta.is_empty() && eta.iter().all(|e| e.abs() > CERTAIN) {
                    caveats.push(
                        "warning: the model predicts every outcome perfectly (complete separation), so no finite estimates exist: the coefficients and standard errors below mean nothing"
                            .into(),
                    );
                }
                ctx.log(&format!("{{txt}}Converged in {iter} iterations and {subiter} HDFE sub-iterations (tol = {})", fmt_e(g.tol, 1)));
                ctx.check()?;
                // In a perfect fit, only the rounding of the linear predictor is left.
                if !out.resid.is_empty() && out.resid.iter().zip(&eta).all(|(r, e)| r.abs() <= rounding(*e)) {
                    out.resid.fill(0.0);
                }
                let mut again = None;
                let finished = loop {
                    let fin = Finish { d: &d, out: &out, mu: &mu, eta: &eta, nx, sd_y, num_sep, sep_complete, caveats: &caveats, iter, subiter, conv, mode, has_const, keep_unadjusted_vce, again };
                    match self.glm_finish(&fin, status.clone(), s, g, wb, pool, ctx) {
                        Ok(Finished::Blurred(tol)) => {
                            let opts = SolveOpts { tol, maxiter: inner_maxiter, want_coefs: false };
                            self.absorber.set_weights(Some(&out.w), pool, ctx)?;
                            let mut block = out.block.clone();
                            let solved = separation::unless_stuck(self.absorber.residualize(&mut block, 1 + d.k, &opts, None, pool, ctx))?;
                            if solved.is_some() {
                                out.block = block;
                            }
                            again = Some(if solved.is_some() { tol } else { out.x_tol });
                        }
                        finished => break finished,
                    }
                };
                match finished {
                    Ok(Finished::Collinear(c)) => collinear = c,
                    Ok(Finished::Done(res)) => break Ok(*res),
                    Ok(Finished::Blurred(_)) => unreachable!("handled above"),
                    Err(e) => break Err(e),
                }
            }
            let (keep, omit): (Vec<usize>, Vec<usize>) = (0..d.k).partition(|&j| !collinear[j] && !out.excluded[j]);
            for j in omit {
                status[d.cols[j]] = STATUS_COLLINEAR;
            }
            keep_columns(&mut d, &keep, pool)?;
            // From the means, not the linear predictor: that one is not of the smaller model, whose
            // deviance is higher.
            (cfg.from_eta, cfg.check_sep, cfg.step_sep, cfg.start_tol) = (false, false, None, out.tol_in);
            out = solve(self.absorber.as_mut(), &newton, &d, &mut mu, &mut eta, &cfg, None, pool, ctx)?;
            iter += out.iter;
            subiter += out.subiter;
        };
        par::recycle_f64(d.y);
        par::recycle_f64(d.x);
        if let Some(tw) = d.tw {
            par::recycle_f64(tw);
        }
        if let Some(off) = d.off {
            par::recycle_f64(off);
        }
        par::recycle_f64(mu);
        par::recycle_f64(eta);
        par::recycle_f64(out.block);
        par::recycle_f64(out.w);
        par::recycle_f64(out.resid);
        res
    }

    /// ppmlhdfe `guess(ols)`: OLS of ln(y + ybar/100) on X and the fixed effects (true weights,
    /// tolerance max(1e-4, tol)); mu = exp(ln(y + 1) - residual).
    fn glm_ols_guess(&mut self, d: &GlmData, g: &GlmOptions, inner_maxiter: usize, partial_out: bool, pool: &Pool, ctx: &Ctx) -> Result<Vec<f64>, RfError> {
        let (n, k) = (d.n, d.k);
        let r = 1 + k;
        let ybar = wmean(&d.y, d.tw.as_deref(), pool);
        let mut block = par::alloc_vec(n * r, 0.0)?;
        pool.install(|| {
            block.par_chunks_mut(r).enumerate().for_each(|(i, row)| {
                row[0] = (d.y[i] + ybar / 100.0).ln();
                row[1..].copy_from_slice(&d.x[i * k..(i + 1) * k]);
            })
        });
        if partial_out {
            self.absorber.set_weights(d.tw.as_deref(), pool, ctx)?;
            let opts = SolveOpts { tol: irls::START_INNER_TOL.max(g.tol), maxiter: inner_maxiter, want_coefs: false };
            self.absorber.residualize(&mut block, r, &opts, None, pool, ctx)?;
        }
        let xcols: Vec<usize> = (1..r).collect();
        let b = wls::qr_coefs(&block, r, 0, &xcols, d.tw.as_deref(), pool);
        Ok((0..n)
            .map(|i| {
                let row = &block[i * r..(i + 1) * r];
                let e = row[0] - b.iter().zip(&row[1..]).map(|(b, x)| b * x).sum::<f64>();
                ((d.y[i] + 1.0).ln() - e).exp()
            })
            .collect())
    }

    /// How far the standard errors of a fit may be off because it is not quite at the maximum
    /// ([`check::coef_gap`], `ahead`). A run that has kept only sums over its rows has them worked out again.
    #[allow(clippy::too_many_arguments)]
    fn glm_se_gap(&mut self, d: &GlmData, out: &mut IrlsOut, mu: &[f64], eta: &[f64], cfg: &IrlsCfg, robust: bool, pool: &Pool, ctx: &Ctx) -> Result<f64, RfError> {
        let sums = out.robust_stats.take();
        if sums.is_some() {
            // Such a run is a Poisson fit without weights.
            out.w = mu.to_vec();
            out.resid = d.y.iter().zip(mu).map(|(y, m)| (y - m) / m).collect();
            out.block = d.x.chunks_exact(d.k).flat_map(|x| std::iter::once(0.0).chain(x.iter().copied())).collect();
            self.absorber.set_weights(Some(&out.w), pool, ctx)?;
            let opts = SolveOpts { tol: cfg.highest, maxiter: cfg.inner_maxiter, want_coefs: false };
            if separation::unless_stuck(self.absorber.residualize(&mut out.block, 1 + d.k, &opts, None, pool, ctx))?.is_none() {
                return Ok(f64::INFINITY);
            }
        }
        let gap = check::coef_gap(d, out, mu, eta, &self.terms, self.absorber.row_order(), robust, true, pool).se;
        if sums.is_some() {
            (out.w, out.resid, out.block, out.robust_stats) = (Vec::new(), Vec::new(), Vec::new(), sums);
        }
        Ok(gap)
    }

    /// The final check of a fit ([`check`]). One that does not pass goes on with IRLS, which works the
    /// coefficients out in every iteration, at tighter tolerances: it has stopped too early, or lost
    /// track of its coefficients. If that does not help either, the best state comes back with a warning,
    /// or is refused if it is too far off (for the fixest conventions, as not converged). One whose last
    /// iteration still moved observations passes only if going on leaves the coefficients and standard
    /// errors where they are. `robust`: these are not the classical ones.
    #[allow(clippy::too_many_arguments)]
    fn glm_check(
        &mut self,
        d: &GlmData,
        mut out: IrlsOut,
        mu: &mut Vec<f64>,
        eta: &mut Vec<f64>,
        cfg: &mut IrlsCfg,
        constant: bool,
        robust: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Checked, RfError> {
        struct State {
            gap: f64,
            total: f64,
            coef: f64,
            se: f64,
            out: IrlsOut,
            mu: Vec<f64>,
            eta: Vec<f64>,
        }
        // Loose tolerances of the user's leave larger gaps.
        let loose = (1e3 * cfg.highest / check::TOTAL_GAP).max(1.0);
        let (tol, highest) = (1e-2 * cfg.tol, (1e-2 * cfg.highest).max(1e-12));
        let (mut best, mut least, mut stuck): (Option<State>, f64, usize) = (None, f64::INFINITY, 0);
        let (mut iter, mut subiter) = (0, 0);
        let mut before: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut low_means = false;
        let fixest = cfg.fixest;
        for round in 0.. {
            if mu.len() != d.n {
                *mu = eta.iter().map(|e| e.exp()).collect();
            }
            let total = check::total_gap(d, mu, eta, &out.excluded, &self.terms, self.absorber.row_order(), constant, pool);
            let check::CoefGap { coef: [short, drift, noise], se, allowed, ses, collinear } =
                check::coef_gap(d, &out, mu, eta, &self.terms, self.absorber.row_order(), robust, false, pool);
            if collinear.contains(&true) {
                return Ok(Checked { out, caveats: Vec::new(), iter, subiter, collinear });
            }
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: final check: totals differ by up to {total:.1e}, coefficients (1 = error allowed) by {short:.1e}, {drift:.1e} and {noise:.1e}, standard errors (relative) by {se:.1e}"));
            }
            let mut coef = [short, drift, noise].into_iter().fold(0.0, check::worst);
            // A fit that is good but for observations that still move goes on as it is: lower means make the
            // weighted least squares harder, and there is nothing to gain from them.
            low_means |= !(total <= loose * check::TOTAL_GAP && coef <= loose && se <= check::SE_REL);
            if out.unsettled > 0.0 && d.k > 0 {
                let allowed_se: Vec<f64> = ses.iter().map(|s| check::SE_REL * s).collect();
                let step = before.as_ref().map_or(f64::INFINITY, |(b, s)| check::worst(check::moved(&out.beta, b, &allowed), check::moved(&ses, s, &allowed_se)));
                if ctx.verbose >= 2 {
                    ctx.log(&format!("fixreg: final check: observations moved by {:.1e}, estimates (1 = error allowed) by {step:.1e}", out.unsettled));
                }
                coef = check::worst(coef, step);
            }
            before = Some((out.beta.clone(), ses));
            if total <= loose * check::TOTAL_GAP && coef <= loose && se <= check::SE_REL {
                return Ok(Checked { out, caveats: Vec::new(), iter, subiter, collinear });
            }
            let gap = check::worst(check::worst(coef, total / check::TOTAL_GAP), se / check::SE_REL);
            let gap = if gap.is_nan() { f64::INFINITY } else { gap };
            // Nearly separated samples get closer by a constant factor only, and not in every round.
            if gap <= 0.5 * least {
                (least, stuck) = (gap, 0);
            } else {
                stuck += 1;
            }
            if best.as_ref().is_none_or(|b| gap < b.gap) {
                best = Some(State { gap, total, coef, se, out, mu: mu.clone(), eta: eta.clone() });
            }
            if round == check::ROUNDS || stuck == check::STUCK {
                break;
            }
            (cfg.from_eta, cfg.low_means, cfg.check_sep, cfg.step_sep, cfg.ml_ltol) = (true, low_means, false, None, None);
            (cfg.tol, cfg.highest, cfg.start_tol) = (tol, highest, highest);
            // Not fixest's few iterations: this is about the maximum, which is the same for both.
            if cfg.fixest {
                (cfg.fixest, cfg.maxiter) = (false, cfg.maxiter.max(1000));
            }
            match solve(self.absorber.as_mut(), &Cell::new(false), d, mu, eta, cfg, None, pool, ctx) {
                Ok(next) if next.converged => out = next,
                Ok(_) | Err(RfError::Code(430, _)) => break,
                Err(e) => return Err(e),
            }
            iter += out.iter;
            subiter += out.subiter;
        }
        let State { total, coef, mut se, mut out, mu: best_mu, eta: best_eta, .. } = best.expect("set in the first round");
        (*mu, *eta) = (best_mu, best_eta);
        if coef > loose && coef <= check::COEF_WARN * loose {
            // The way left to the maximum matters for the standard errors, too.
            se = check::worst(se, self.glm_se_gap(d, &mut out, mu, eta, cfg, robust, pool, ctx)?);
        }
        // While observations still move, the accuracy found holds for the coefficients of that iteration
        // only: heavy groups can leave the light observations in them undetermined.
        if total <= loose * check::TOTAL_GAP && coef <= check::COEF_WARN * loose && se <= check::SE_WARN * check::SE_REL && out.unsettled == 0.0 {
            let caveat = if coef > loose {
                format!(
                    "warning: regressors are nearly collinear; the coefficients are accurate only to about {} times the larger of the coefficient and its robust standard error, and the standard errors to about {} times their size",
                    fmt_e(check::COEF_LEFT * coef * check::COEF_REL, 1),
                    fmt_e(check::COEF_LEFT * se.max(check::SE_REL), 1)
                )
            } else {
                format!(
                    "warning: standard errors depend on observations with fitted means of next to 0, and are accurate only to about {} times their size",
                    fmt_e(check::COEF_LEFT * se, 1)
                )
            };
            return Ok(Checked { out, caveats: vec![caveat], iter, subiter, collinear: Vec::new() });
        }
        if fixest {
            out.converged = false;
            return Ok(Checked { out, caveats: Vec::new(), iter, subiter, collinear: Vec::new() });
        }
        let what = if total <= loose * check::TOTAL_GAP && out.unsettled > 0.0 {
            format!("the last iteration still moved observations by up to {}, and coefficients with them", fmt_e(out.unsettled, 1))
        } else if total <= loose * check::TOTAL_GAP && coef <= check::COEF_WARN * loose {
            format!("the standard errors are off by about {} times their size", fmt_e(se, 1))
        } else if total <= loose * check::TOTAL_GAP {
            format!("the coefficients are {} times as far from those of the maximum as the tolerances allow", fmt_e(coef, 1))
        } else {
            format!("the actual and the fitted total of a group or regressor differ by {} (relative), so it is not the maximum", fmt_e(total, 1))
        };
        let certain = d.family == Family::Logit && eta.iter().any(|e| e.abs() > CERTAIN);
        let hint = if certain { ". Some outcomes are predicted next to perfectly (separation), so there may be no maximum" } else { "" };
        Err(RfError::Code(430, format!("Failed to converge: at the point where the fit stopped, {what}{hint}")))
    }

    /// Final beta, VCE, statistics and outputs (ppmlhdfe `GLM::solve` after IRLS).
    #[allow(clippy::too_many_arguments)]
    fn glm_finish(
        &mut self,
        f: &Finish,
        mut status: Vec<u8>,
        s: &Spec,
        g: &GlmOptions,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Finished, RfError> {
        let Finish { d, out, mu, eta, nx, sd_y, num_sep, sep_complete, caveats, iter, subiter, conv, mode, has_const, keep_unadjusted_vce, again } = *f;
        let fam = d.family;
        let n = d.n;
        let k = d.k;
        let r = 1 + k;
        let block = &out.block;
        let w = &out.w;
        let tw = d.tw.as_deref();
        let off = d.off.as_deref();
        let fw = self.weight_kind == WeightKind::Fweight;
        let need_fit_ll = mode != OutMode::FitPartsOnly;
        let mu_min_ln = family::MU_MIN.ln();

        // VCE on the standardized-x scale. ppmlhdfe forces robust for Poisson and pweights unless
        // `keep_unadjusted_vce` is explicitly requested (`engine::glm_fit`).
        let vce = match (&self.vce, fam, self.weight_kind, conv) {
            (Vce::Unadjusted, Family::Poisson, _, GlmConvention::Ppmlhdfe) | (Vce::Unadjusted, _, WeightKind::Pweight, GlmConvention::Ppmlhdfe)
                if !keep_unadjusted_vce =>
            {
                Vce::Robust
            }
            (v, ..) => v.clone(),
        };
        if matches!(&vce, Vce::Bootstrap(b) if b.cluster.is_empty()) && fw {
            return Err(RfError::Code(101, "fweights not allowed with unclustered vce(bootstrap)".into()));
        }

        let msize = k + usize::from(has_const);
        let has_excluded = out.excluded.iter().any(|&ex| ex);
        let fuse_pr = fam == Family::Poisson && matches!(vce, Vce::Robust) && need_fit_ll && !has_excluded && k <= 32;

        let (big_n, cw, xbar, lin_mean, ll0mu, mut gxx, fused_pr) =
            if let Some(rs) = out.robust_stats.as_ref().filter(|_| fuse_pr && !fw && !d.is_centered()) {
                let big_n = n as f64;
                let sumw = rs.sumw;
                let cw = big_n / sumw;
                (
                    big_n,
                    cw,
                    rs.xbar.clone(),
                    rs.lin_mean,
                    rs.ll0mu,
                    rs.gxx.clone(),
                    Some((rs.meat.clone(), rs.rss, rs.ll, rs.ll_0)),
                )
            } else {
                // Fused Pass 1: big_n, sumw, xbar / lin_mean / off_sum (for _cons), and (y_sum, tw_sum) for ll_0.
                let n_const_slots = if has_const { k + 2 } else { 0 };
                let n_ll_slots = if need_fit_ll { 2 } else { 0 };
                let p1_width = 2 + n_const_slots + n_ll_slots;
                let p1 = par::sum_chunks(pool, n, CHUNK, p1_width, |range, acc| {
                    let xbar_off = 2;
                    let lin_slot = 2 + k;
                    let off_slot = 3 + k;
                    let y_slot = 2 + n_const_slots;
                    let tw_slot = 3 + n_const_slots;
                    for i in range {
                        let wi = w[i];
                        let twi = tw.map_or(1.0, |t| t[i]);
                        if fw {
                            acc[0] += twi;
                        }
                        acc[1] += wi;
                        if has_const {
                            for j in 0..k {
                                acc[xbar_off + j] += wi * d.x[i * k + j];
                            }
                            let lm_i = match fam {
                                Family::Poisson => {
                                    if mu[i] > family::MU_MIN { eta[i] } else { mu_min_ln }
                                }
                                _ => eta[i] - off.map_or(0.0, |o| o[i]),
                            };
                            acc[lin_slot] += wi * lm_i;
                            if fam == Family::Poisson {
                                if let Some(o) = off {
                                    acc[off_slot] += wi * o[i];
                                }
                            }
                        }
                        if need_fit_ll {
                            acc[y_slot] += twi * d.y[i];
                            acc[tw_slot] += twi;
                        }
                    }
                });
                let big_n = if fw { p1[0] } else { n as f64 };
                let sumw = p1[1];
                let cw = big_n / sumw;
                let (xbar, lin_mean) = if has_const {
                    let xbar: Vec<f64> = (0..k).map(|j| p1[2 + j] / sumw + d.center[j]).collect();
                    let lin_mean = p1[2 + k] / sumw - if fam == Family::Poisson && off.is_some() { p1[3 + k] / sumw } else { 0.0 };
                    (xbar, lin_mean)
                } else {
                    (Vec::new(), 0.0)
                };
                let ll0mu = if need_fit_ll { p1[2 + n_const_slots] / p1[3 + n_const_slots] } else { 0.0 };

                // reghdfe_rmcoll on the final weighted Gram (normally drops nothing); on Poisson + Robust
                // without excluded columns we fuse `gxx`, `meat`, `rss`, and `(ll, ll_0)` into one pass.
                let (gxx, fused_pr) = if fuse_pr {
                    let g_len = k * k;
                    let m_len = msize * msize;
                    let ln_sd = sd_y.ln();
                    let ll0_c = ll0mu * sd_y;
                    let ll0_ycoef = sd_y * (ll0mu.ln() + ln_sd);
                    let e_out = &out.resid;
                    let acc = par::sum_chunks(pool, n, CHUNK, g_len + m_len + 3, |range, acc| {
                        let (g_acc, rest) = acc.split_at_mut(g_len);
                        let (m_acc, tail) = rest.split_at_mut(m_len);
                        let mut row_a = [0.0f64; 33];
                        for i in range {
                            let row = &block[i * r..(i + 1) * r];
                            let wi = w[i];
                            if k > 0 {
                                vcov::add_outer_upper(g_acc, &row[1..1 + k], wi, k);
                            }
                            for j in 0..k {
                                row_a[j] = if has_const { row[1 + j] + xbar[j] } else { row[1 + j] };
                            }
                            if has_const {
                                row_a[k] = 1.0;
                            }
                            let twi = tw.map_or(1.0, |t| t[i]);
                            let ei = e_out[i];
                            let wv_i = wi * cw;
                            let sc = ei * wv_i;
                            let meat_w = if fw { (sc * sc) / twi } else { sc * sc };
                            vcov::add_outer_upper(m_acc, &row_a[..msize], meat_w, msize);
                            tail[0] += wv_i * ei * ei;

                            let y = d.y[i];
                            let m_sd = mu[i] * sd_y;
                            if y == 0.0 {
                                tail[1] -= twi * m_sd;
                                tail[2] -= twi * ll0_c;
                            } else {
                                let ys = y * sd_y;
                                let lg = family::ln_gamma_plus1(ys);
                                tail[1] += twi * (ys * (eta[i] + ln_sd) - m_sd - lg);
                                tail[2] += twi * (y * ll0_ycoef - ll0_c - lg);
                            }
                        }
                    });
                    let mut g_acc = acc[..g_len].to_vec();
                    vcov::mirror_upper(&mut g_acc, k);
                    g_acc.iter_mut().for_each(|v| *v *= cw);
                    let mut m_acc = acc[g_len..g_len + m_len].to_vec();
                    vcov::mirror_upper(&mut m_acc, msize);
                    (g_acc, Some((m_acc, acc[g_len + m_len], acc[g_len + m_len + 1], acc[g_len + m_len + 2])))
                } else {
                    let g: Vec<f64> = if k == 0 {
                        Vec::new()
                    } else {
                        let gfull = stats::gram(block, r, Some(w), pool).0;
                        (0..k * k).map(|ab| gfull[(1 + ab / k) * r + 1 + ab % k] * cw).collect()
                    };
                    (g, None)
                };
                (big_n, cw, xbar, lin_mean, ll0mu, gxx, fused_pr)
            };
        for j in (0..k).filter(|&j| out.excluded[j]) {
            for l in 0..k {
                gxx[j * k + l] = 0.0;
                gxx[l * k + j] = 0.0;
            }
        }
        let (mut inv_xx, dropped) = vcov::invsym(&gxx, k, INVSYM_TOL);
        let mut beta = out.beta.clone();
        let mut resid_owned: Option<Vec<f64>> = None;
        let new_drops = dropped.iter().zip(&out.excluded).any(|(&dr, &ex)| dr && !ex);
        if new_drops && out.converged {
            // Rounding decided the other way in the check of the fit.
            return Ok(Finished::Collinear(dropped));
        }
        if new_drops {
            let kept_cols: Vec<usize> = (0..k).filter(|&j| !dropped[j]).map(|j| j + 1).collect();
            let bk = wls::qr_coefs(block, r, 0, &kept_cols, Some(w), pool);
            beta = vec![0.0; k];
            for (c, b) in kept_cols.iter().zip(bk) {
                beta[c - 1] = b;
            }
            let mut ro = par::alloc_uninit::<f64>(n)?;
            pool.install(|| {
                ro.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, oc)| {
                    let base = ci * CHUNK;
                    for (j, o) in oc.iter_mut().enumerate() {
                        let i = base + j;
                        let row = &block[i * r..(i + 1) * r];
                        o.write(row[0] - beta.iter().zip(&row[1..]).map(|(b, x)| b * x).sum::<f64>());
                    }
                })
            });
            // SAFETY: every slot of `0..n` was written above.
            resid_owned = Some(unsafe { par::assume_init(ro) });
        }
        for j in (0..k).filter(|&j| dropped[j]) {
            status[d.cols[j]] = STATUS_COLLINEAR;
        }
        let e: &[f64] = resid_owned.as_deref().unwrap_or(&out.resid);
        let rank = (0..k).filter(|&j| !dropped[j]).count();
        let df_m = rank as f64;
        let b0_s = if has_const {
            lin_mean - xbar.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>()
        } else {
            0.0
        };
        // The scores of all rows count for the variances but the classical ones. (Those of a fit that has handed over
        // no rows have been looked at.)
        let mut blurred: Vec<String> = self.absorber.note().map(|note| format!("warning: {note}")).into_iter().collect();
        let net_of_something = has_const || !self.terms.is_empty();
        if net_of_something && (!matches!(vce, Vce::Unadjusted | Vce::Bootstrap(_)) || mode == OutMode::FitPartsOnly) {
            let error = check::RowsError::of(d, out, e, &gxx, &inv_xx, cw, again.unwrap_or(out.x_tol), pool);
            if let (None, Some(tol)) = (again, error.again(out.x_tol)) {
                return Ok(Finished::Blurred(tol));
            }
            let error = error.left();
            blurred.extend((error > check::SE_REL).then(|| {
                format!(
                    "warning: estimates that rest on observations with next to no weight (tiny fitted means or weights) may be off by up to about {} times the standard error",
                    fmt_e(error.min(1.0), 1)
                )
            }));
        }
        if mode == OutMode::FitPartsOnly {
            let cons = b0_s + if has_const && fam == Family::Poisson { sd_y.ln() } else { 0.0 };
            let mut parts = self.glm_parts_out(f, &beta, &dropped, e, &status, cons, false, pool)?;
            parts.caveats.extend(blurred);
            return Ok(Finished::Done(Box::new((EstResult::default(), None, Some(parts), None))));
        }
        let dof = dof::estimate_dof_with_sorted(&self.terms, Some(&self.term_sorted), &self.clusters, n, &s.dof, s.want_groupvar, true, pool);
        // Nearly collinear regressors go through an orthonormal basis, and so do the rows, `inv_xx` and
        // `bread`, with the constant at the means; `posted` leads from there to V.
        let ill = !block.is_empty() && vcov::inflation(&gxx, &inv_xx, k, &xbar, big_n) > vcov::INFLATED;
        let psd = matches!(&vce, Vce::Kernel(kv) if kv.psd != Psd::None);
        let net = |i: usize, a: &mut [f64]| {
            a.copy_from_slice(&block[i * r + 1..(i + 1) * r]);
            w[i] * cw
        };
        let basis = if ill && !psd { vcov::Basis::new(&gxx, k, &dropped, n, net, pool) } else { None };
        // The regressors net of the fixed effects and their means, in the basis.
        let net = |i: usize, a: &mut [f64]| {
            net(i, a);
            if let Some(b) = &basis {
                b.turn(a);
            }
        };
        let means = basis.as_ref().map(|b| {
            inv_xx.clone_from(&b.inner);
            let mut m = xbar.clone();
            if has_const {
                b.turn(&mut m);
            }
            m
        });
        let bread = match (has_const, &basis) {
            (false, _) => inv_xx.clone(),
            (true, None) => vcov::inv_ext(&inv_xx, k, &xbar, big_n),
            (true, Some(_)) => vcov::inv_ext(&inv_xx, k, &vec![0.0; k], big_n),
        };
        // The variance in the basis, for the Wald test, and the rounding error of V where it can matter.
        let (v_test, rounding) = (RefCell::new(None), Cell::new(0.0));
        let posted = |v: Vec<f64>| match (&basis, &means) {
            (Some(b), Some(m)) => {
                let (out, error) = b.back(&v, msize, m);
                rounding.set(error);
                v_test.replace(Some(v));
                out
            }
            _ => v,
        };
        let sandwich = |meat: &[f64], scale: f64| {
            if ill && basis.is_none() {
                rounding.set(vcov::sandwich_rounding(&bread, meat, msize));
            }
            posted(vcov::sandwich(&bread, meat, msize, scale))
        };
        let fill_row = |i: usize, a: &mut [f64]| {
            net(i, &mut a[..k]);
            if has_const {
                if basis.is_none() {
                    a.iter_mut().zip(&xbar).for_each(|(a, m)| *a += m);
                }
                a[k] = 1.0;
            }
        };
        let mut notes = Vec::new();
        if !out.converged {
            let why = if iter < g.maxiter {
                "the fit has stopped before the maximum of the likelihood".to_string()
            } else {
                format!("maximum number of IRLS iterations reached ({})", g.maxiter)
            };
            notes.push(format!("Absence of convergence: {why}. Final deviance: {}.", out.deviance * sd_y));
        }
        if !sep_complete {
            notes.push(
                "warning: the separation check could not be completed; no observation was dropped without proof, so separated observations may remain in the sample (e(separation_complete) = 0)"
                    .to_string(),
            );
        }
        notes.extend_from_slice(caveats);
        notes.extend(blurred);
        let mut df_r = big_n - dof.df_a as f64 - df_m;
        let mut n_clust: Option<(f64, Vec<f64>)> = None;
        let row_order = self.absorber.row_order();
        let g_min = self.clusters.iter().map(|c| c.g).min().unwrap_or(0) as f64;
        let cluster_list = || self.clusters.iter().map(|c| c.g as f64).collect::<Vec<f64>>();
        let mut extra: Vec<(&str, f64)> = Vec::new();
        let mut macros: Vec<(String, String)> = Vec::new();
        let mut boot_summary: Option<(BootstrapSummary, Vec<usize>)> = None;
        let score = |i: usize, a: &mut [f64]| {
            fill_row(i, a);
            e[i] * (w[i] * cw)
        };
        let mut v_s = match &vce {
            Vce::Unadjusted => posted(bread.iter().map(|v| v * cw / sd_y).collect()),
            Vce::Robust => {
                if let (Some((meat, ..)), false, None) = (&fused_pr, new_drops, &basis) {
                    sandwich(meat, big_n / (big_n - 1.0))
                } else {
                    let meat = vcov::robust_meat(n, msize, pool, |i, a| {
                        fill_row(i, a);
                        let sc = e[i] * (w[i] * cw);
                        if fw { sc * sc / tw.map_or(1.0, |t| t[i]) } else { sc * sc }
                    });
                    sandwich(&meat, big_n / (big_n - 1.0))
                }
            }
            Vce::Cluster(_) => {
                if g_min <= 1.0 {
                    vec![0.0; msize * msize]
                } else {
                    let dims: Vec<ClusterCodes> = self.clusters.iter().map(|c| ClusterCodes { codes: &c.codes, g: c.g }).collect();
                    let meat = vcov::multiway_meat(&dims, row_order, msize, pool, score)?;
                    let mut v = sandwich(&meat, g_min / (g_min - 1.0));
                    if self.clusters.len() > 1 && vcov::fix_psd(&mut v, msize, false) {
                        v_test.replace(None);
                        notes.push("Warning: VCV matrix was non-positive semi-definite; adjustment from Cameron, Gelbach & Miller applied.".to_string());
                    }
                    v
                }
            }
            Vce::Hc2 | Vce::Hc3 => {
                // IRLS leverage of the full design; Stata regress eq. (10)/(12), no factor.
                let hc3 = vce == Vce::Hc3;
                let w_kept = fe_recovery::to_kept_order(w, row_order, pool)?;
                let h_fe = stata_vce::fe_leverage(&self.terms, self.has_intercept(), Some(&w_kept), n, ctx, pool)?;
                let h_fe = vcov::to_row_order(&h_fe, row_order, pool)?;
                let meat = vcov::robust_meat(n, msize, pool, |i, a| {
                    net(i, &mut a[..k]);
                    let q: f64 = (0..k).map(|p| a[p] * (0..k).map(|c| inv_xx[p * k + c] * a[c]).sum::<f64>()).sum();
                    fill_row(i, a);
                    let tau = if fw { tw.map_or(1.0, |t| t[i]) } else { 1.0 };
                    let wv_i = w[i] * cw;
                    stata_vce::hc_mult(hc3, e[i] * wv_i, tau, h_fe[i] + wv_i * q)
                });
                sandwich(&meat, 1.0)
            }
            Vce::Crv3(_) => {
                let kept: Vec<usize> = (0..k).filter(|&j| !dropped[j]).collect();
                let kc = |v: &[f64]| fe_recovery::to_kept_order(v, row_order, pool);
                let y = kc(&d.y)?;
                let xs: Vec<Vec<f64>> = kept.iter().map(|&j| kc(&(0..n).map(|i| d.x[i * k + j] + d.center[j]).collect::<Vec<_>>())).collect::<Result<_, _>>()?;
                let xr: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
                let off = d.off.as_deref().map(kc).transpose()?;
                let twk = tw.map(kc).transpose()?;
                let wk = kc(w)?;
                // Working response z = eta - offset + e: its IRLS-weighted mean minus xbar'b is the
                // reported constant.
                let zr: Vec<f64> = (0..n).map(|i| eta[i] - d.off.as_deref().map_or(0.0, |o| o[i]) + e[i]).collect();
                let zk = kc(&zr)?;
                let fe: Vec<FeCols> =
                    self.terms.iter().map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() }).collect();
                let icpt = self.terms.is_empty();
                let bk: Vec<f64> = kept.iter().map(|&j| beta[j]).collect();
                let jk_beta: Vec<f64> = icpt.then_some(b0_s).into_iter().chain(bk.iter().copied()).collect();
                let p = JkProblem {
                    model: if fam == Family::Poisson { JkModel::Poisson } else { JkModel::Logit },
                    n,
                    y: &y,
                    x: xr.clone(),
                    endog: Vec::new(),
                    inst: Vec::new(),
                    intercept: icpt,
                    weights: twk.as_deref(),
                    offset: off.as_deref(),
                    fe,
                    beta: &jk_beta,
                    fixef_tol: g.itol.min(1e-10),
                    fixef_maxiter: s.maxiter,
                    glm_tol: g.tol.min(1e-10),
                    glm_maxiter: g.maxiter,
                    collin_tol: crate::fit::FitSpec::default().collin_tol,
                    separation: g.separation,
                };
                let kk = kept.len();
                let target: Vec<f64> = bk.iter().copied().chain(std::iter::once(b0_s)).collect();
                let augment = |codes: &[u32], gc: usize, betas: Vec<f64>| -> Vec<f64> {
                    if icpt {
                        betas.chunks_exact(kk + 1).flat_map(|b| b[1..].iter().copied().chain(std::iter::once(b[0]))).collect()
                    } else {
                        stata_vce::add_constant(codes, gc, betas, Some(&wk), &zk, &xr)
                    }
                };
                let meat = stata_vce::crv3_meat(&p, &self.clusters, &target, &augment, ctx, pool)?;
                let pos: Vec<usize> = kept.iter().copied().chain(std::iter::once(k)).collect();
                let q = g_min / (g_min - 1.0);
                let mut v = vec![0.0; msize * msize];
                for (a, &pa) in pos.iter().enumerate() {
                    for (b, &pb) in pos.iter().enumerate() {
                        v[pa * msize + pb] = q * meat[a * (kk + 1) + b];
                    }
                }
                if self.clusters.len() > 1 && vcov::fix_psd(&mut v, msize, false) {
                    notes.push("Warning: VCV matrix was non-positive semi-definite; adjustment from Cameron, Gelbach & Miller applied.".to_string());
                }
                v
            }
            Vce::Bootstrap(bs) => {
                let kept_cols: Vec<usize> = (0..k).filter(|&j| !dropped[j]).collect();
                let kc = |v: &[f64]| fe_recovery::to_kept_order(v, row_order, pool);
                let y = kc(&d.y)?;
                let xs: Vec<Vec<f64>> = kept_cols.iter().map(|&j| kc(&(0..n).map(|i| d.x[i * k + j] + d.center[j]).collect::<Vec<_>>())).collect::<Result<_, _>>()?;
                let xr: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
                let off = d.off.as_deref().map(kc).transpose()?;
                let twk = tw.map(kc).transpose()?;
                let fe: Vec<FeCols> =
                    self.terms.iter().map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() }).collect();
                let icpt = self.terms.is_empty() && has_const;
                let append_fe_cons = !icpt && has_const;
                let kk = kept_cols.len();
                let bk: Vec<f64> = kept_cols.iter().map(|&j| beta[j]).collect();
                let beta_target: Vec<f64> = bk.iter().copied().chain(has_const.then_some(b0_s)).collect();
                let reorder = |draw: &[f64]| -> Vec<f64> {
                    draw[1..].iter().copied().chain(std::iter::once(draw[0])).collect()
                };
                let p = BootProblem {
                    model: if fam == Family::Poisson { JkModel::Poisson } else { JkModel::Logit },
                    flavor: crate::fit::Flavor::Fixest,
                    n,
                    y: &y,
                    x: xr,
                    endog: Vec::new(),
                    inst: Vec::new(),
                    intercept: icpt,
                    weights: twk.as_deref(),
                    offset: off.as_deref(),
                    fe,
                    fixef_tol: g.itol,
                    fixef_maxiter: s.maxiter,
                    glm_tol: g.tol,
                    glm_maxiter: g.maxiter,
                    collin_tol: crate::fit::FitSpec::default().collin_tol,
                    separation: g.separation,
                    append_fe_cons,
                };
                let cl = (!bs.cluster.is_empty()).then(|| (self.clusters[0].codes.as_slice(), self.clusters[0].g));
                let st = self.boot_strata.as_ref().map(|st| (st.codes.as_slice(), st.g));
                let opts = BootstrapOptions { reps: bs.reps, seed: bs.seed, level: bs.level };
                let (v_sub, mut summary, boot_notes) = crate::bootstrap::bootstrap_vcov(
                    &p,
                    cl,
                    st,
                    opts,
                    &beta_target,
                    icpt.then_some(&reorder as &(dyn Fn(&[f64]) -> Vec<f64> + Sync)),
                    ctx,
                    pool,
                )?;
                notes.extend(boot_notes);
                let sub_pos: Vec<usize> = kept_cols.iter().copied().chain(has_const.then_some(k)).collect();
                let m_sub = sub_pos.len();
                let mut v = vec![0.0; msize * msize];
                for (a, &pa) in sub_pos.iter().enumerate() {
                    for (b_i, &pb) in sub_pos.iter().enumerate() {
                        v[pa * msize + pb] = v_sub[a * m_sub + b_i];
                    }
                }
                if let Some(u) = summary.n_clusters {
                    n_clust = Some((u as f64, vec![u as f64]));
                }
                // Unstandardize BootstrapSummary to raw scale before pushing Stata matrices.
                for a in 0..kk {
                    let sdx = d.sd_x[kept_cols[a]];
                    summary.b_mean[a] /= sdx;
                    summary.bias[a] /= sdx;
                    summary.se[a] /= sdx;
                    summary.ci_normal[a][0] /= sdx;
                    summary.ci_normal[a][1] /= sdx;
                    summary.ci_percentile[a][0] /= sdx;
                    summary.ci_percentile[a][1] /= sdx;
                    summary.ci_bc[a][0] /= sdx;
                    summary.ci_bc[a][1] /= sdx;
                    for row in summary.draws.chunks_exact_mut(m_sub) {
                        row[a] /= sdx;
                    }
                }
                if has_const && fam == Family::Poisson {
                    let ln_sd = sd_y.ln();
                    summary.b_mean[kk] += ln_sd;
                    summary.ci_normal[kk][0] += ln_sd;
                    summary.ci_normal[kk][1] += ln_sd;
                    summary.ci_percentile[kk][0] += ln_sd;
                    summary.ci_percentile[kk][1] += ln_sd;
                    summary.ci_bc[kk][0] += ln_sd;
                    summary.ci_bc[kk][1] += ln_sd;
                    for row in summary.draws.chunks_exact_mut(m_sub) {
                        row[kk] += ln_sd;
                    }
                }
                let raw_pos: Vec<usize> = kept_cols.iter().map(|&j| d.cols[j]).chain(has_const.then_some(nx)).collect();
                boot_summary = Some((summary, raw_pos));
                v
            }
            Vce::Dkraay { bw, .. } => {
                // reghdfe's formula with ppmlhdfe's asymptotic factor T/(T-1).
                let (meat, bw_used, dk_notes) = stata_vce::dkraay_reghdfe(&self.clusters[0], *bw, row_order, msize, pool, score)?;
                notes.extend(dk_notes);
                let mut v = sandwich(&meat, g_min / (g_min - 1.0));
                if vcov::fix_psd(&mut v, msize, false) {
                    v_test.replace(None);
                }
                extra.push(("dkraay_bw", bw_used as f64));
                v
            }
            Vce::Kernel(kv) => {
                let mut plan = stata_vce::KernelPlan::new(kv, &self.vdata, self.weight_kind, row_order, pool)?;
                if plan.auto_pending {
                    let f: Vec<f64> = (0..n).map(|i| e[i] * block[i * r + 1..(i + 1) * r].iter().sum::<f64>()).collect();
                    plan.resolve_auto(&f, big_n, pool);
                }
                // ivreg2's meat with Z = X~ on b_i = (x~_i, 1); psd0/psda on the x~ block.
                let mut meat = plan.meat(1, msize, big_n, false, pool, |i, bz| {
                    bz[0] = e[i];
                    net(i, &mut bz[1..=k]);
                    if has_const {
                        bz[1 + k] = 1.0;
                    }
                    w[i] * cw
                })?;
                if plan.psd != Psd::None {
                    let mut sx: Vec<f64> = (0..k * k).map(|ab| meat[(ab / k) * msize + ab % k]).collect();
                    stata_vce::apply_psd(&mut sx, k, plan.psd);
                    for ab in 0..k * k {
                        meat[(ab / k) * msize + ab % k] = sx[ab];
                    }
                }
                let meat = if has_const && basis.is_none() { ols::shift_constant(&meat, msize, &xbar) } else { meat };
                let adj = match plan.n_clust() {
                    Some(gc) => gc / (gc - 1.0),
                    None => big_n / (big_n - 1.0),
                };
                if plan.n_clust().is_some() {
                    df_r = df_r.min(g_min - 1.0);
                    n_clust = Some((g_min, cluster_list()));
                }
                extra.push(("bw", plan.bw));
                extra.push(("hac_T", plan.span));
                macros.push(("kernel".into(), plan.kernel.name().into()));
                macros.push(("bwchoice".into(), plan.bwchoice.clone()));
                notes.append(&mut plan.notes);
                sandwich(&meat, adj)
            }
            Vce::Conley(cv) => {
                let (meat, cutoff) = stata_vce::conley_meat(cv, &self.vdata, row_order, msize, pool, score)?;
                extra.push(("cutoff", cutoff));
                sandwich(&meat, big_n / (big_n - 1.0))
            }
        };
        if matches!(vce, Vce::Cluster(_) | Vce::Crv3(_) | Vce::Dkraay { .. }) {
            df_r = df_r.min(g_min - 1.0);
            n_clust = Some((g_min, cluster_list()));
        }
        // Wald test on the non-constant coefficients, or on those of the basis, all of which are 0 together.
        let v_test = v_test.take();
        let b_test = match (&basis, &v_test) {
            (Some(b), Some(_)) => b.coefs(&beta),
            _ => beta.clone(),
        };
        if rounding.get() > check::SE_REL {
            notes.push(format!(
                "warning: regressors are nearly collinear; the standard errors are accurate only to about {} times their size",
                fmt_e(rounding.get(), 1)
            ));
        }
        // Stata posts V only when it is exactly symmetric.
        vcov::make_symmetric(&mut v_s, msize);
        let kept_idx: Vec<usize> = (0..k).filter(|&j| !dropped[j]).collect();
        let mut wald = f64::NAN;
        if !kept_idx.is_empty() {
            let vkk = sub_block(v_test.as_ref().unwrap_or(&v_s), msize, &kept_idx);
            let kk = kept_idx.len();
            let (inv_v, dv) = vcov::invsym(&vkk, kk, INVSYM_TOL);
            if dv.iter().any(|v| *v) {
                notes.push("warning: missing F statistic; dropped variables due to collinearity or too few clusters".to_string());
            } else {
                let bk: Vec<f64> = kept_idx.iter().map(|&j| b_test[j]).collect();
                wald = (0..kk).map(|a| (0..kk).map(|b| bk[a] * inv_v[a * kk + b] * bk[b]).sum::<f64>()).sum::<f64>() / df_m;
                if !wald.is_finite() {
                    notes.push("warning: missing F statistic".to_string());
                    wald = f64::NAN;
                }
            }
        }
        if v_s.iter().any(|v| v.is_nan()) {
            v_s.iter_mut().for_each(|v| *v = 0.0);
        }
        let chi2 = wald * df_m;
        // ppmlhdfe leaves reghdfe5's e(rss) and e(rmse) of the final weighted least squares.
        let mut rss = if let (Some((_, f_rss, _, _)), false) = (&fused_pr, new_drops) {
            *f_rss
        } else {
            par::sum_chunks(pool, n, CHUNK, 1, |range, acc| {
                for i in range {
                    acc[0] += (w[i] * cw) * e[i] * e[i];
                }
            })[0]
        };
        let used_df_r = big_n - dof.df_a as f64 - df_m - dof.df_a_nested as f64;
        // With more parameters counted than observations (df_r < 0, an exact fit) reghdfe5's
        // sqrt(rss / df_r) is 0 for rss == 0 and missing for any rss > 0, and rss there is rounding
        // noise whose size depends on the exp kernel: exactly 0 with the AVX-512 kernel, ~6e-32 with
        // the AVX2 table kernel on glm_p_hard2_keepsing (Fast absorber). An rss below the rounding
        // floor of the working variable is taken as 0, as ppmlhdfe reports it.
        if used_df_r < 0.0 && fits_perfectly(rss, big_n, eta) {
            rss = 0.0;
        }
        let rmse = if used_df_r != 0.0 { (rss / used_df_r).sqrt() } else { rss.sqrt() };

        // Undo the standardization.
        let sx: Vec<f64> = if has_const { d.sd_x.iter().copied().chain(std::iter::once(1.0)).collect() } else { d.sd_x.clone() };
        let mut b_raw: Vec<f64> = if has_const {
            beta.iter().chain(std::iter::once(&b0_s)).zip(&sx).map(|(b, s)| b / s).collect()
        } else {
            beta.iter().zip(&sx).map(|(b, s)| b / s).collect()
        };
        if has_const && fam == Family::Poisson {
            b_raw[k] += sd_y.ln();
        }
        let bread = posted(bread);
        let v_raw: Vec<f64> = (0..msize * msize).map(|ab| v_s[ab] / (sx[ab / msize] * sx[ab % msize])).collect();
        let oim_raw: Vec<f64> = (0..msize * msize).map(|ab| (bread[ab] * cw / sd_y) / (sx[ab / msize] * sx[ab % msize])).collect();
        let k_all = nx + usize::from(has_const);
        let pos: Vec<usize> = if has_const {
            d.cols.iter().copied().chain(std::iter::once(nx)).collect()
        } else {
            d.cols.clone()
        };
        let mut b_out = vec![0.0; k_all];
        let mut v_out = vec![0.0; k_all * k_all];
        let mut bread_out = vec![0.0; k_all * k_all];
        for (a, &pa) in pos.iter().enumerate() {
            if a < k && dropped[a] {
                continue;
            }
            b_out[pa] = b_raw[a];
            for (bidx, &pb) in pos.iter().enumerate() {
                if bidx < k && dropped[bidx] {
                    continue;
                }
                v_out[pa * k_all + pb] = v_raw[a * msize + bidx];
                bread_out[pa * k_all + pb] = oim_raw[a * msize + bidx];
            }
        }

        // Log-likelihoods.
        let (ll, ll_0) = if let Some((_, _, f_ll, f_ll0)) = fused_pr {
            (f_ll, f_ll0)
        } else {
            match fam {
                Family::Poisson => {
                    let ln_sd = sd_y.ln();
                    let acc = par::sum_chunks(pool, n, CHUNK, 2, |range, acc| {
                        for i in range {
                            let wi = tw.map_or(1.0, |t| t[i]);
                            let y = d.y[i];
                            if y == 0.0 {
                                acc[0] -= wi * mu[i] * sd_y;
                                acc[1] -= wi * ll0mu * sd_y;
                            } else {
                                let ys = y * sd_y;
                                let lg = family::ln_gamma_plus1(ys);
                                acc[0] += wi * (ys * (eta[i] + ln_sd) - mu[i] * sd_y - lg);
                                acc[1] += wi * (y * (sd_y * (ll0mu.ln() + ln_sd)) - ll0mu * sd_y - lg);
                            }
                        }
                    });
                    (acc[0], acc[1])
                }
                _ => {
                    let acc = par::sum_chunks(pool, n, CHUNK, 2, |range, acc| {
                        for i in range {
                            let wi = tw.map_or(1.0, |t| t[i]);
                            let y = d.y[i];
                            acc[0] += wi * family::logit_ll(y, eta[i]);
                            acc[1] += wi * if y > 0.0 { ll0mu.ln() } else { (1.0 - ll0mu).ln() };
                        }
                    });
                    (acc[0], acc[1])
                }
            }
        };

        let (num_singletons, num_separated) = match fam {
            Family::Poisson => (self.num_singletons + self.num_fe_separated, num_sep),
            _ => (self.num_singletons, self.num_fe_separated + num_sep),
        };
        let mut res = EstResult { status, notes, ..EstResult::default() };
        let scal = |res: &mut EstResult, name: &str, v: f64| res.set_scalar(name, missing_if_nonfinite(v));
        scal(&mut res, "N", big_n);
        scal(&mut res, "rank", df_m);
        if fam == Family::Poisson {
            scal(&mut res, "df", df_r);
            scal(&mut res, "rss", rss);
            scal(&mut res, "rmse", rmse);
        }
        scal(&mut res, "df_m", df_m);
        scal(&mut res, "ll", ll);
        if has_const {
            scal(&mut res, "ll_0", ll_0);
            scal(&mut res, "r2_p", 1.0 - ll / ll_0);
        } else {
            scal(&mut res, "ll_0", f64::NAN);
            scal(&mut res, "r2_p", f64::NAN);
        }
        scal(&mut res, "deviance", out.deviance * sd_y);
        scal(&mut res, "chi2", chi2);
        scal(&mut res, "converged", f64::from(u8::from(out.converged)));
        scal(&mut res, "ic", iter as f64);
        scal(&mut res, "ic2", subiter as f64);
        scal(&mut res, "num_separated", num_separated as f64);
        scal(&mut res, "separation_complete", f64::from(u8::from(sep_complete)));
        scal(&mut res, "num_singletons", num_singletons as f64);
        scal(&mut res, "num_fe_separated", self.num_fe_separated as f64);
        scal(&mut res, "N_full", big_n + (num_singletons + num_separated) as f64);
        if let Some((g_min, list)) = &n_clust {
            scal(&mut res, "N_clust", *g_min);
            scal(&mut res, "N_clustervars", list.len() as f64);
            for (i, v) in list.iter().enumerate() {
                scal(&mut res, &format!("N_clust{}", i + 1), *v);
            }
        }
        for (name, v) in extra {
            scal(&mut res, name, v);
        }
        res.macros.extend(macros);
        scal(&mut res, "df_a", dof.df_a as f64);
        scal(&mut res, "df_a_initial", dof.df_a_initial as f64);
        scal(&mut res, "df_a_redundant", dof.df_a_redundant as f64);
        scal(&mut res, "df_a_nested", dof.df_a_nested as f64);
        let cons = if has_const { b_out[nx] } else { 0.0 };
        res.matrices.push(NamedMat { name: "b".into(), rows: 1, cols: k_all, data: b_out });
        res.matrices.push(NamedMat { name: "V".into(), rows: k_all, cols: k_all, data: v_out });
        res.matrices.push(NamedMat { name: "dof_table".into(), rows: dof.slots.len(), cols: 5, data: dof.table() });
        if let Some((summary, raw_pos)) = &boot_summary {
            stata_vce::push_bootstrap_results(&mut res, summary, raw_pos, k_all);
        }

        // d = sum FE (weighted mean 0 under the final IRLS weights) and saved FEs.
        let want_coefs = s.want_d || (s.want_fe && self.terms.iter().any(|t| t.save));
        if want_coefs {
            let coefs = out.coefs.as_ref().ok_or_else(|| RfError::Internal("absorber returned no FE coefficients".into()))?;
            let mut c = vec![0.0; r];
            c[0] = 1.0;
            for j in 0..k {
                c[1 + j] = -beta[j];
            }
            let combined = coefs.combine(&c);
            let fit = self.absorber.fit_rows(&combined, 0, pool);
            let shift = wmean(&fit, Some(w), pool);
            if s.want_d {
                res.d = Some(fe_recovery::d_values(self.absorber.as_ref(), &combined, shift, pool)?);
            }
            if s.want_fe {
                res.fe = fe_recovery::saved_fe(self.absorber.as_ref(), &self.terms, &combined, shift);
            }
        }
        if s.want_groupvar {
            res.groupvar = Some(match &dof.groupvar {
                Some(gv) => gv.iter().map(|&v| f64::from(v)).collect(),
                None => vec![f64::NAN; n],
            });
        }
        let parts = if mode == OutMode::Both {
            Some(self.glm_parts_out(f, &beta, &dropped, e, &res.status, cons, true, pool)?)
        } else {
            None
        };
        let engine_extra = if mode == OutMode::Engine {
            let ln_sd = sd_y.ln();
            let eta_kept = fe_recovery::scale_to_kept_order(eta, 1.0, ln_sd, row_order, pool)?;
            let mu_kept = fe_recovery::scale_to_kept_order(mu, sd_y, 0.0, row_order, pool)?;
            let w_kept = fe_recovery::scale_to_kept_order(w, sd_y, 0.0, row_order, pool)?;
            let e_kept = fe_recovery::to_kept_order(e, row_order, pool)?;
            Some(GlmEngineExtra {
                bread: bread_out,
                eta: eta_kept,
                mu: mu_kept,
                w_irls: w_kept,
                resid: e_kept,
                deviance: out.deviance * sd_y,
                dev_trace: out.dev_trace.clone(),
                iterations: iter,
                converged: out.converged,
                msize: k_all,
            })
        } else {
            None
        };
        let wb_out = if let Some((wb_hyp, wb_spec)) = wb {
            let kept_idxs: Vec<usize> = (0..k).filter(|&j| !dropped[j] && !out.excluded[j]).collect();
            let kk_wb = kept_idxs.len();
            if !self.terms.is_empty() && has_const {
                crate::wildboot::reject_absorbed_cons(wb_hyp, nx)?;
            }
            let explicit_cons = self.terms.is_empty() && has_const;
            let kept_pos: Vec<usize> = kept_idxs.iter().map(|&j| d.cols[j]).chain(explicit_cons.then_some(nx)).collect();
            let hyp_kept = crate::wildboot::filter_hypothesis_by_kept(wb_hyp, &kept_pos, k_all)?;

            let k_eff = kk_wb + usize::from(explicit_cons);
            let mut x_raw_wb = par::alloc_vec(n * k_eff, 0.0)?;
            let mut x_tilde_wb = par::alloc_vec(n * k_eff, 0.0)?;
            for i in 0..n {
                let dx_row = &d.x[i * k..(i + 1) * k];
                let bl_row = &block[i * r + 1..(i + 1) * r];
                for (p, &j) in kept_idxs.iter().enumerate() {
                    let sdx = d.sd_x[j];
                    let xraw = (dx_row[j] + d.center[j]) * sdx;
                    x_raw_wb[i * k_eff + p] = xraw;
                    x_tilde_wb[i * k_eff + p] = if explicit_cons { xraw } else { bl_row[j] * sdx };
                }
                if explicit_cons {
                    x_raw_wb[i * k_eff + kk_wb] = 1.0;
                    x_tilde_wb[i * k_eff + kk_wb] = 1.0;
                }
            }
            let bread_idx: Vec<usize> = kept_idxs.iter().copied().chain(explicit_cons.then_some(k)).collect();
            let mut bread_wb = vec![0.0; k_eff * k_eff];
            for (a, &ia) in bread_idx.iter().enumerate() {
                for (b_i, &ib) in bread_idx.iter().enumerate() {
                    bread_wb[a * k_eff + b_i] = oim_raw[ia * msize + ib];
                }
            }
            let beta_wb: Vec<f64> = bread_idx.iter().map(|&i| b_raw[i]).collect();
            let y_raw_wb: Vec<f64> = d.y.iter().map(|&v| v * sd_y).collect();
            let mu_wb: Vec<f64> = mu.iter().map(|&v| v * sd_y).collect();
            let w_irls_wb: Vec<f64> = w.iter().map(|&v| v * sd_y).collect();

            let err_clusters = if matches!(self.vce, Vce::Cluster(_) | Vce::Crv3(_)) { &self.clusters[..] } else { &[][..] };
            let g_cl = err_clusters
                .iter()
                .map(|c| c.g)
                .min()
                .or_else(|| self.wb_cluster.as_ref().map(|c| c.g))
                .unwrap_or(2) as f64;
            let cl_ssc = if g_cl > 1.0 { g_cl / (g_cl - 1.0) } else { 1.0 };
            let row_order_wb = row_order.to_vec();
            let cl_setup = crate::wildboot::OwnedClusterSetup::from_dims(err_clusters, self.wb_cluster.as_ref(), &row_order_wb, cl_ssc, false, pool)?;
            let cl_cfg = cl_setup.as_ref().map(crate::wildboot::OwnedClusterSetup::as_config);
            let ssc_hetero = big_n / (big_n - 1.0);
            let wb_res = crate::wildboot::score::glm_score(
                crate::wildboot::score::GlmScoreInput {
                    family: fam,
                    n,
                    k: k_eff,
                    y_raw: &y_raw_wb,
                    x_raw: &x_raw_wb,
                    x_tilde_u: &x_tilde_wb,
                    beta_u: &beta_wb,
                    e_work_u: e,
                    w_irls_u: &w_irls_wb,
                    bread_u: &bread_wb,
                    mu_u: &mu_wb,
                    offset: d.off.as_deref(),
                    tw,
                    terms: &self.terms,
                    row_order: &row_order_wb,
                    cluster: cl_cfg.as_ref(),
                    ssc_hetero,
                    glm_tol: g.tol,
                    glm_maxiter: g.maxiter,
                    fixef_tol: s.tol,
                    fixef_maxiter: s.maxiter,
                    hyp: &hyp_kept,
                    spec: wb_spec,
                },
                Some(self.absorber.as_mut()),
                ctx,
                pool,
            )?;
            crate::wildboot::attach_wildboot_result(&mut res, &wb_res);
            Some(wb_res)
        } else {
            None
        };
        Ok(Finished::Done(Box::new((res, wb_out, parts, engine_extra))))
    }

    /// [`GlmParts`] in kept order on the original scale (see its field docs). `beta` and `dropped`
    /// are over the columns of `d.x` (standardized scale), `e` the working residuals (row order).
    #[allow(clippy::too_many_arguments)]
    fn glm_parts_out(
        &self,
        f: &Finish,
        beta: &[f64],
        dropped: &[bool],
        e: &[f64],
        status: &[u8],
        cons: f64,
        want_fe_sum: bool,
        pool: &Pool,
    ) -> Result<GlmParts, RfError> {
        let Finish { d, out, mu, eta, nx, sd_y, iter, .. } = *f;
        let (n, k) = (d.n, d.k);
        let r = 1 + k;
        let order = self.absorber.row_order();
        // y was divided by sd_y (Poisson): mu, the IRLS weights and the deviance scale by sd_y and
        // eta shifts by ln sd_y; x'beta, the offset and the working residuals are scale-free.
        let ln_sd = sd_y.ln();
        // Of the means that the regressors have lost ([`GlmData::center`]).
        let lost: f64 = beta.iter().zip(&d.center).map(|(b, c)| b * c).sum();
        let kept: Vec<usize> = (0..k).filter(|&j| !dropped[j]).collect();
        let kk = kept.len();
        let mut coef = vec![f64::NAN; nx];
        for &j in &kept {
            coef[d.cols[j]] = beta[j] / d.sd_x[j];
        }
        let fe_sum = if want_fe_sum {
            let off = d.off.as_deref();
            let mut fs = par::alloc_uninit::<f64>(n)?;
            let ptr = SyncPtr(fs.as_mut_ptr());
            if n <= CHUNK || pool.threads() <= 1 {
                for (i, &p) in order.iter().enumerate() {
                    let xb: f64 = beta.iter().zip(&d.x[i * k..(i + 1) * k]).map(|(b, x)| b * x).sum();
                    // SAFETY: `order` is a permutation of `0..n`.
                    unsafe { ptr.write(p as usize, std::mem::MaybeUninit::new(eta[i] - off.map_or(0.0, |o| o[i]) - xb - lost + ln_sd)) };
                }
            } else {
                pool.install(|| {
                    order.par_chunks(CHUNK).enumerate().for_each(|(ci, oc)| {
                        let base = ci * CHUNK;
                        for (j, &p) in oc.iter().enumerate() {
                            let i = base + j;
                            let xb: f64 = beta.iter().zip(&d.x[i * k..(i + 1) * k]).map(|(b, x)| b * x).sum();
                            // SAFETY: `order` is a permutation of `0..n`, so chunks write disjoint indices.
                            unsafe { ptr.write(p as usize, std::mem::MaybeUninit::new(eta[i] - off.map_or(0.0, |o| o[i]) - xb - lost + ln_sd)) };
                        }
                    })
                });
            }
            // SAFETY: every index `0..n` was written once via `order`.
            unsafe { par::assume_init(fs) }
        } else {
            Vec::new()
        };
        // Kept-order row-major xt: kept position p holds solver row inv[p].
        let xt = if kk == 0 {
            Vec::new()
        } else {
            let mut inv = par::alloc_uninit::<u32>(n)?;
            let inv_ptr = SyncPtr(inv.as_mut_ptr());
            if n <= CHUNK || pool.threads() <= 1 {
                for (row, &p) in order.iter().enumerate() {
                    unsafe { inv_ptr.write(p as usize, std::mem::MaybeUninit::new(row as u32)) };
                }
            } else {
                pool.install(|| {
                    order.par_chunks(CHUNK).enumerate().for_each(|(ci, oc)| {
                        let base = ci * CHUNK;
                        for (j, &p) in oc.iter().enumerate() {
                            // SAFETY: `order` is a permutation of `0..n`.
                            unsafe { inv_ptr.write(p as usize, std::mem::MaybeUninit::new((base + j) as u32)) };
                        }
                    })
                });
            }
            // SAFETY: every slot of `inv` was written once via `order`.
            let inv = unsafe { par::assume_init(inv) };
            let mut xt = par::alloc_uninit::<f64>(n * kk)?;
            let block = &out.block;
            if n <= CHUNK || pool.threads() <= 1 {
                for (o, &row) in xt.chunks_exact_mut(kk).zip(&inv) {
                    let src = &block[row as usize * r + 1..(row as usize + 1) * r];
                    for (v, &j) in o.iter_mut().zip(&kept) {
                        v.write(src[j] * d.sd_x[j]);
                    }
                }
            } else {
                pool.install(|| {
                    xt.par_chunks_mut(CHUNK * kk).zip(inv.par_chunks(CHUNK)).for_each(|(xc, ic)| {
                        for (o, &row) in xc.chunks_exact_mut(kk).zip(ic) {
                            let src = &block[row as usize * r + 1..(row as usize + 1) * r];
                            for (v, &j) in o.iter_mut().zip(&kept) {
                                v.write(src[j] * d.sd_x[j]);
                            }
                        }
                    })
                });
            }
            // SAFETY: every slot of `xt` (`0..n*kk`) was written above.
            unsafe { par::assume_init(xt) }
        };
        let fe = if self.terms.iter().any(|t| t.save) {
            let coefs = out.coefs.as_ref().ok_or_else(|| RfError::Internal("absorber returned no FE coefficients".into()))?;
            let c: Vec<f64> = std::iter::once(1.0).chain(beta.iter().map(|b| -b)).collect();
            fe_recovery::saved_fe(self.absorber.as_ref(), &self.terms, &coefs.combine(&c), lost - ln_sd)
        } else {
            Vec::new()
        };
        Ok(GlmParts {
            coef,
            status: status.to_vec(),
            cons,
            eta: fe_recovery::scale_to_kept_order(eta, 1.0, ln_sd, order, pool)?,
            mu: fe_recovery::scale_to_kept_order(mu, sd_y, 0.0, order, pool)?,
            w: fe_recovery::scale_to_kept_order(&out.w, sd_y, 0.0, order, pool)?,
            k: kk,
            xt,
            working_resid: fe_recovery::to_kept_order(e, order, pool)?,
            fe_sum,
            fe,
            deviance: out.deviance * sd_y,
            iterations: iter,
            converged: out.converged,
            separation_open: !f.sep_complete,
            caveats: f.caveats.to_vec(),
        })
    }
}

/// Outcome of [`Session::glm_finish`].
enum Finished {
    Done(Box<(EstResult, Option<crate::wildboot::WildBootResult>, Option<GlmParts>, Option<GlmEngineExtra>)>),
    /// These regressors are combinations of the others at the final weights: the model has to be fitted without them.
    Collinear(Vec<bool>),
    /// Errors of the solver may show in the standard errors: the fixed effects have to be taken out of what is
    /// left of the regressors once more, to this tolerance. Then only the rounding of the single rows remains.
    Blurred(f64),
}

/// Outcome of the IRLS phase, handed to [`Session::glm_finish`].
#[derive(Clone, Copy)]
struct Finish<'a> {
    d: &'a GlmData,
    out: &'a IrlsOut,
    mu: &'a [f64],
    eta: &'a [f64],
    nx: usize,
    sd_y: f64,
    num_sep: u64,
    sep_complete: bool,
    /// Warnings about the accuracy of the fit.
    caveats: &'a [String],
    iter: usize,
    subiter: usize,
    conv: GlmConvention,
    mode: OutMode,
    has_const: bool,
    keep_unadjusted_vce: bool,
    /// The tolerance of the regressors after [`Finished::Blurred`].
    again: Option<f64>,
}
