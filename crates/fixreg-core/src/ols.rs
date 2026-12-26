//! OLS with reghdfe 6.13.1 conventions (plan Phase 3; reghdfe.mata `reghdfe_solve_ols`
//! l.3567-3760, `check_collinear_with_fe` l.2212, `reghdfe_rmcoll` l.3765, VCE l.3892-4186).
//!
//! reghdfe standardizes every variable by its unweighted sample sd before partialling out and runs
//! the collinearity sweep, the VCE, the PSD fix and the F test on that scale, then undoes the
//! scaling. Residualization is linear, so here the raw columns are residualized and the Gram
//! matrices are rescaled afterwards; all scale-sensitive decisions use the standardized matrices.

pub(crate) mod stata_vce;

use rayon::prelude::*;

use crate::absorber::{OlsResidualize, SolveOpts};
use crate::api::{Ctx, EstResult, Layout, NamedMat, Spec, Vce, WeightKind};
use crate::bootstrap::{BootProblem, BootstrapOptions, BootstrapSummary};
use crate::crv3::{JkModel, JkProblem};
use crate::fit::dist;
use crate::leverage::FeCols;
use crate::dof::{self, Dof};
use crate::error::RfError;
use crate::explained::{self, Sizes};
use crate::fe_recovery;
use crate::glm::{check::SE_REL, irls::fmt_e, wls};
use crate::par::{self, CHUNK, Pool};
use crate::session::Session;
use crate::stats::{self, ColStats};
use crate::vcov::{self, COLLINEAR_TOL, ClusterCodes};

/// Regressor status codes of [`EstResult::status`].
pub(crate) const STATUS_OK: u8 = 0;
pub(crate) const STATUS_ABSORBED: u8 = 2;
pub(crate) const STATUS_COLLINEAR: u8 = 3;

/// reghdfe `collinear_tol = min(1e-6, tolerance/10)`.
pub(crate) fn collinear_tol(tol: f64) -> f64 {
    1e-6f64.min(tol / 10.0)
}

/// Stage 2 (reghdfe and reghdfe5 `reghdfe_rmcoll`): the collinear columns among `cols` of the r x r
/// Gram `g`, on the standardized scale (entry (a,b) divided by sd_a*sd_b), by a sweep in order; by
/// one that takes the largest pivot first where the two do not drop equally many. A pivot is zero up to `tol`.
/// Returns (collinear flag per entry of `cols`, generalized inverse of the standardized block with
/// zero rows/columns for collinear entries, |cols|x|cols|).
pub(crate) fn stage2_collinear(g: &[f64], r: usize, cols: &[usize], sd: &[f64], tol: f64) -> (Vec<bool>, Vec<f64>) {
    let k = cols.len();
    let gs = standardized(g, r, cols, sd);
    let count = |dropped: &[bool]| dropped.iter().filter(|d| **d).count();
    let (mut inv, mut dropped) = vcov::invsym(&gs, k, tol);
    if count(&dropped) > 0 {
        let other = vcov::invsym_greedy(&gs, k, tol);
        if count(&other.1) != count(&dropped) {
            (inv, dropped) = other;
        }
    }
    (dropped, inv)
}

/// Stage 2 of ivreghdfe (ivreg2 `s_rmcoll2`): the sweep in order only.
pub(crate) fn stage2_collinear_ordered(g: &[f64], r: usize, cols: &[usize], sd: &[f64]) -> Vec<bool> {
    vcov::invsym(&standardized(g, r, cols, sd), cols.len(), COLLINEAR_TOL).1
}

/// Sum of squares of a regressor in units of its standard deviation (or of 1e-3, if that is larger) up to which
/// Mata's `invsym`, and with it reghdfe, takes it for 0. Such regressors are the rounding errors of differences.
pub(crate) const ZERO_SS: f64 = 1e-19;

/// The block `cols` of the r x r Gram `g`, entry (a,b) divided by sd_a*sd_b; 0 for a regressor that is 0 up to
/// [`ZERO_SS`].
fn standardized(g: &[f64], r: usize, cols: &[usize], sd: &[f64]) -> Vec<f64> {
    let zero = |a: usize| g[a * r + a] <= ZERO_SS * sd[a] * sd[a];
    let entry = |a: usize, b: usize| if zero(a) || zero(b) { 0.0 } else { g[a * r + b] / (sd[a] * sd[b]) };
    cols.iter().flat_map(|&a| cols.iter().map(move |&b| entry(a, b))).collect()
}

/// Extracts the sub-block of a k x k matrix on `keep` (indices into 0..k).
pub(crate) fn sub_block(m: &[f64], k: usize, keep: &[usize]) -> Vec<f64> {
    keep.iter().flat_map(|&a| keep.iter().map(move |&b| m[a * k + b])).collect()
}

/// Weights as used by reghdfe's regression formulas.
pub(crate) struct Weights {
    pub kind: WeightKind,
    /// Kept observations (rows).
    pub n_obs: usize,
    /// sum raw weights (N_obs when unweighted): `e(sumweights)`.
    pub sumw: f64,
    /// N: sum fw with fweights, N_obs otherwise.
    pub n: f64,
    /// Raw weights in row order.
    pub raw: Option<Vec<f64>>,
    /// Regression weights w_v in row order: w*N_obs/sum w for aw/pw, w for fw, `None` unweighted.
    pub wv: Option<Vec<f64>>,
}

impl Weights {
    pub(crate) fn unit(n_obs: usize) -> Weights {
        Weights { kind: WeightKind::None, n_obs, sumw: n_obs as f64, n: n_obs as f64, raw: None, wv: None }
    }

    /// `kept` are the raw weights in kept order; `row_order` maps rows to kept observations.
    pub(crate) fn new(kind: WeightKind, kept: Option<&[f64]>, row_order: &[u32], pool: &Pool) -> Result<Weights, RfError> {
        let n_obs = row_order.len();
        let raw = kept.map(|w| vcov::to_row_order(w, row_order, pool)).transpose()?;
        let sumw = raw.as_deref().map_or(n_obs as f64, |w| par::sum_chunks(pool, w.len(), CHUNK, 1, |r, acc| acc[0] += w[r].iter().sum::<f64>())[0]);
        let n = if kind == WeightKind::Fweight { sumw } else { n_obs as f64 };
        let wv = match (kind, &raw) {
            (WeightKind::Aweight | WeightKind::Pweight, Some(w)) => {
                let f = n_obs as f64 / sumw;
                let mut v = par::alloc_uninit::<f64>(w.len())?;
                if w.len() <= CHUNK || pool.threads() <= 1 {
                    for (o, &x) in v.iter_mut().zip(w) {
                        o.write(x * f);
                    }
                } else {
                    pool.install(|| {
                        v.par_chunks_mut(CHUNK).zip(w.par_chunks(CHUNK)).for_each(|(oc, wc)| {
                            for (o, &x) in oc.iter_mut().zip(wc) {
                                o.write(x * f);
                            }
                        })
                    });
                }
                // SAFETY: every slot of `v` was written above.
                Some(unsafe { par::assume_init(v) })
            }
            (WeightKind::Fweight, Some(w)) => Some(w.clone()),
            _ => None,
        };
        Ok(Weights { kind, n_obs, sumw, n, raw, wv })
    }

    /// w_v of row i (1 when unweighted).
    #[inline]
    pub(crate) fn wv(&self, i: usize) -> f64 {
        self.wv.as_ref().map_or(1.0, |w| w[i])
    }

    /// reghdfe `tmp_N` of the constant extension: N_obs for aw/pw, sum fw (= N) otherwise.
    pub(crate) fn n_const(&self) -> f64 {
        match self.kind {
            WeightKind::Aweight | WeightKind::Pweight => self.n_obs as f64,
            _ => self.sumw,
        }
    }

    /// reghdfe robust multiplier m_i given the residual: e^2 (none), e^2*w (fw), (e*w_v)^2 (aw/pw).
    #[inline]
    pub(crate) fn robust_mult(&self, i: usize, e: f64) -> f64 {
        match self.kind {
            WeightKind::None => e * e,
            WeightKind::Fweight => e * e * self.wv(i),
            WeightKind::Aweight | WeightKind::Pweight => {
                let x = e * self.wv(i);
                x * x
            }
        }
    }
}

/// reghdfe TSS of each column: sum w(x - xbar_w)^2 with an intercept in the model, else sum w*x^2, scaled
/// by N_obs/sum w for aw/pw.
pub(crate) fn tss_of(cs: &ColStats, w: &Weights, has_intercept: bool) -> Vec<f64> {
    let scale = match w.kind {
        WeightKind::Aweight | WeightKind::Pweight => w.n_obs as f64 / w.sumw,
        _ => 1.0,
    };
    let base = if has_intercept { &cs.wss } else { &cs.wss_unc };
    base.iter().map(|v| v * scale).collect()
}

/// VCE flavour after reghdfe's rule "pweight + unadjusted -> robust".
pub(crate) fn effective_vce(vce: &Vce, kind: WeightKind) -> Vce {
    match vce {
        Vce::Unadjusted if kind == WeightKind::Pweight => Vce::Robust,
        v => v.clone(),
    }
}

/// Stata turns every non-finite result into missing.
pub(crate) fn missing_if_nonfinite(x: f64) -> f64 {
    if x.is_finite() { x } else { f64::NAN }
}

/// Kept-order columns of a row-order block (R columns).
pub(crate) fn kept_columns(rows: &[f64], r: usize, row_order: &[u32]) -> Result<Vec<Vec<f64>>, RfError> {
    let n = row_order.len();
    (0..r)
        .map(|j| {
            let mut c = par::alloc_vec(n, 0.0)?;
            for (i, &k) in row_order.iter().enumerate() {
                c[k as usize] = rows[i * r + j];
            }
            Ok(c)
        })
        .collect()
}

/// Meat on the design rows a = (b_1 + xbar_1, ..., b_k + xbar_k, b_{k+1}) from the meat on b
/// ((k+1) x (k+1), b_{k+1} the constant column): T M T' with T = [[I, xbar], [0, 1]].
pub(crate) fn shift_constant(m: &[f64], msize: usize, xbar: &[f64]) -> Vec<f64> {
    let k = msize - 1;
    let mut t = vec![0.0; msize * msize];
    for p in 0..msize {
        t[p * msize + p] = 1.0;
    }
    for (p, &x) in xbar.iter().enumerate() {
        t[p * msize + k] = x;
    }
    let tm = vcov::matmul(&t, m, msize);
    let mut out = vec![0.0; msize * msize];
    for a in 0..msize {
        for b in 0..msize {
            out[a * msize + b] = (0..msize).map(|c| tm[a * msize + c] * t[b * msize + c]).sum();
        }
    }
    out
}

struct PrecomputedFe1PassA {
    rhs: Vec<f64>,
    wsq: Vec<f64>,
    wsum: Vec<f64>,
    b1sq: Vec<f64>,
    cs: ColStats,
}

impl Session {
    /// OLS on `rows` (N x R row-major in [`Session::row_order`], layout `[y, x...]`).
    pub fn ols(&mut self, rows: Vec<f64>, lay: &Layout, s: &Spec, ctx: &Ctx) -> Result<EstResult, RfError> {
        self.ols_with_opt_wb(rows, lay, s, None, ctx).map(|(res, _)| res)
    }

    /// OLS on `rows` paired with wild bootstrap inference.
    pub fn ols_with_wildboot(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        s: &Spec,
        hyp: &crate::wildboot::Hypothesis,
        wb_spec: &crate::wildboot::WildBootSpec,
        ctx: &Ctx,
    ) -> Result<(EstResult, crate::wildboot::WildBootResult), RfError> {
        let (res, wb) = self.ols_with_opt_wb(rows, lay, s, Some((hyp, wb_spec)), ctx)?;
        Ok((res, wb.expect("wb computed")))
    }

    /// Runs [`Self::ols`] inside an existing worker pool (no nested pool creation).
    pub fn ols_in_pool(&mut self, rows: Vec<f64>, lay: &Layout, s: &Spec, ctx: &Ctx, pool: &Pool) -> Result<EstResult, RfError> {
        if lay.nendog != 0 || lay.ninst != 0 {
            return Err(RfError::InvalidInput("ols: layout has endogenous variables or instruments".into()));
        }
        if rows.len() != self.n() * lay.ncols() {
            return Err(RfError::InvalidInput("ols: data block size differs from N*R".into()));
        }
        self.ols_body(rows, lay.nx, s, None, ctx, pool).map(|(res, _)| res)
    }

    /// True when unweighted i.i.d. Schur-Gram OLS can read kept rows directly from an uncompacted
    /// `n_input x r` block via `kept_index` without allocating or copying a compacted block.
    pub fn can_ols_uncompacted(&self, nx: usize, s: &Spec) -> bool {
        self.weights.is_none()
            && self.weight_kind == WeightKind::None
            && matches!(self.vce, Vce::Unadjusted)
            && !s.want_resid
            && !s.want_d
            && !(s.want_fe && self.terms.iter().any(|t| t.save))
            && self.row_order_is_identity()
            && !self.all_kept()
            && self.absorber.as_fe_solver().is_some_and(|fe| fe.can_schur_gram_uncompacted(1 + nx))
    }

    /// Runs unweighted i.i.d. OLS inside `pool` directly on an uncompacted `n_input x r` block.
    pub fn ols_in_pool_uncompacted(&mut self, mut rows: Vec<f64>, lay: &Layout, s: &Spec, ctx: &Ctx, pool: &Pool) -> Result<EstResult, RfError> {
        if lay.nendog != 0 || lay.ninst != 0 {
            return Err(RfError::InvalidInput("ols_uncompacted: layout has endogenous variables or instruments".into()));
        }
        if rows.len() != self.n_input() * lay.ncols() {
            return Err(RfError::InvalidInput("ols_uncompacted: data block size differs from N_input*R".into()));
        }
        if !self.can_ols_uncompacted(lay.nx, s) {
            if !self.all_kept() {
                let kept = self.kept_index().to_vec();
                crate::solve::compact_rows_in_place(&mut rows, &kept, lay.ncols());
            }
            if !self.row_order_is_identity() {
                let ordered = vcov::to_row_order(&rows, self.row_order(), pool)?;
                par::recycle_f64(rows);
                rows = ordered;
            }
            return self.ols_body(rows, lay.nx, s, None, ctx, pool).map(|(res, _)| res);
        }
        self.ols_body_inner(rows, lay.nx, s, None, true, ctx, pool).map(|(res, _)| res)
    }

    /// True when the session matches an unweighted 3-FE no-slope layout with `fe0_term`
    /// eliminated and `(small_term, large_term)` as the two reduced blocks.
    pub fn matches_3fe_layout(&self, fe0_term: usize, small_term: usize, large_term: usize, g_s: usize, g_l: usize) -> bool {
        self.absorber
            .as_fe_solver()
            .is_some_and(|fe| fe.matches_3fe_layout(fe0_term, small_term, large_term, g_s, g_l))
    }

    /// Solves unweighted i.i.d. Schur-Gram OLS directly from precomputed streaming Pass-A
    /// statistics, returning `Ok(None)` if the Schur or near-exact-fit guard requests a fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn ols_in_pool_from_pass_a(
        &mut self,
        rhs: Vec<f64>,
        wsq: Vec<f64>,
        wsum: Vec<f64>,
        b1sq: Vec<f64>,
        gram_raw_s: Vec<f64>,
        b1_gram: Vec<f64>,
        cs: ColStats,
        lay: &Layout,
        s: &Spec,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<Option<EstResult>, RfError> {
        if lay.nendog != 0
            || lay.ninst != 0
            || !matches!(self.vce, Vce::Unadjusted)
            || self.weight_kind != WeightKind::None
            || self.weights.is_some()
            || !self.all_kept
            || s.want_resid
            || s.want_d
            || s.want_groupvar
            || (s.want_fe && self.terms.iter().any(|t| t.save))
        {
            return Ok(None);
        }
        let mut t = std::time::Instant::now();
        let n = self.n();
        let dof: Dof = dof::estimate_dof_with_sorted(&self.terms, Some(&self.term_sorted), &self.clusters, n, &s.dof, false, false, pool);
        ctx.check()?;
        crate::solve::log_phase(ctx, &mut t, "ols: weights+dof");

        let Some(fe) = self.absorber.as_fe_solver_mut() else {
            return Ok(None);
        };
        let opts = SolveOpts { tol: s.tol, maxiter: s.maxiter, want_coefs: false };
        let Some((info, gram_s, ss_s)) =
            fe.solve_from_precomputed_pass_a(&rhs, &wsq, &wsum, &b1sq, &gram_raw_s, &b1_gram, lay.ncols(), &opts, pool, ctx)?
        else {
            return Ok(None);
        };
        crate::solve::log_phase(ctx, &mut t, "ols: absorb+A+B");
        let res = finish_unadjusted_from_gram(n, lay.nx, self.num_singletons, self.has_intercept(), s, &dof, &cs, gram_s, &ss_s, info.iterations)?;
        if res.is_some() {
            crate::solve::log_phase(ctx, &mut t, "ols: pass C");
        }
        Ok(res)
    }

    /// Estimates 3FE `FE1`-clustered OLS from streaming Pass-A aggregates (`rhs`, `wsq`, `wsum`,
    /// `b1sq`, `cs`) and `row_order`-ordered `c0`-centered `rows`, computing `beta`, `G`, and
    /// `FE1_T` cluster meat in one pass without standalone Pass A or `b1`.
    #[allow(clippy::too_many_arguments)]
    pub fn ols_in_pool_from_pass_a_fe1_cluster(
        &mut self,
        rhs: Vec<f64>,
        wsq: Vec<f64>,
        wsum: Vec<f64>,
        b1sq: Vec<f64>,
        rows: Vec<f64>,
        cs: ColStats,
        lay: &Layout,
        s: &Spec,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<Option<EstResult>, RfError> {
        let r = lay.ncols();
        if lay.nendog != 0
            || lay.ninst != 0
            || !matches!(&self.vce, Vce::Cluster(cl) if cl.len() == 1 && cl[0].as_slice() == [0])
            || self.weight_kind != WeightKind::None
            || self.weights.is_some()
            || !self.all_kept
            || s.want_resid
            || s.want_d
            || s.want_groupvar
            || (s.want_fe && self.terms.iter().any(|t| t.save))
            || !(2..=9).contains(&r)
            || rows.len() < self.n() * r
        {
            par::recycle_f64(rows);
            return Ok(None);
        }
        let fe1_ok = self.clusters.len() == 1
            && self.absorber.as_fe_solver_mut().is_some_and(|fe| {
                fe.st_fe1().is_some_and(|t1| {
                    self.terms[t1].intercept
                        && self.terms[t1].slopes.is_empty()
                        && self.terms[t1].factors == self.clusters[0].factors
                })
            });
        if !fe1_ok {
            par::recycle_f64(rows);
            return Ok(None);
        }
        let pc = PrecomputedFe1PassA { rhs, wsq, wsum, b1sq, cs };
        self.ols_body_with_precomputed(rows, lay.nx, s, None, false, Some(pc), ctx, pool)
            .map(|opt| opt.map(|(res, _)| res))
    }

    fn ols_with_opt_wb(
        &mut self,
        rows: Vec<f64>,
        lay: &Layout,
        s: &Spec,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        ctx: &Ctx,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>), RfError> {
        if lay.nendog != 0 || lay.ninst != 0 {
            return Err(RfError::InvalidInput("ols: layout has endogenous variables or instruments".into()));
        }
        if rows.len() != self.n() * lay.ncols() {
            return Err(RfError::InvalidInput("ols: data block size differs from N*R".into()));
        }
        let reps = self.vce.replications().max(wb.map_or(0, |(_, w)| w.reps));
        par::with_pool(par::threads_for_reps(ctx.threads, self.n(), reps), |pool| self.ols_body(rows, lay.nx, s, wb, ctx, pool))?
    }

    fn ols_body(
        &mut self,
        rows: Vec<f64>,
        nx: usize,
        s: &Spec,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>), RfError> {
        self.ols_body_inner(rows, nx, s, wb, false, ctx, pool)
    }

    fn ols_body_inner(
        &mut self,
        rows: Vec<f64>,
        nx: usize,
        s: &Spec,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        uncompacted: bool,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<(EstResult, Option<crate::wildboot::WildBootResult>), RfError> {
        Ok(self
            .ols_body_with_precomputed(rows, nx, s, wb, uncompacted, None, ctx, pool)?
            .expect("standard OLS never falls back"))
    }

    fn ols_body_with_precomputed(
        &mut self,
        mut rows: Vec<f64>,
        nx: usize,
        s: &Spec,
        wb: Option<(&crate::wildboot::Hypothesis, &crate::wildboot::WildBootSpec)>,
        uncompacted: bool,
        precomputed_fe1: Option<PrecomputedFe1PassA>,
        ctx: &Ctx,
        pool: &Pool,
    ) -> Result<Option<(EstResult, Option<crate::wildboot::WildBootResult>)>, RfError> {
        let n = self.n();
        let mut t = std::time::Instant::now();
        let r = 1 + nx;
        let has_intercept = self.has_intercept();
        let report_constant = has_intercept && !s.noconstant;
        let w = if self.weights.is_none() && self.weight_kind == WeightKind::None {
            Weights::unit(n)
        } else {
            Weights::new(self.weight_kind, self.weights.as_deref(), self.absorber.row_order(), pool)?
        };
        let big_n = w.n;
        let vce = effective_vce(&self.vce, w.kind);
        if matches!(&vce, Vce::Bootstrap(b) if b.cluster.is_empty()) && w.kind == WeightKind::Fweight {
            return Err(RfError::Code(101, "fweights not allowed with unclustered vce(bootstrap)".into()));
        }
        if vce == Vce::Hc3 && w.kind == WeightKind::Pweight {
            return Err(RfError::Code(198, "pweights not allowed with option vce(hc3)".into()));
        }
        // Kernel VCEs are validated against the sample before any heavy work.
        let mut kplan = match &vce {
            Vce::Kernel(kv) => Some(stata_vce::KernelPlan::new(kv, &self.vdata, w.kind, self.absorber.row_order(), pool)?),
            _ => None,
        };
        // CRV3 and bootstrap refits need the raw columns (kept order).
        let raw_cols: Option<Vec<Vec<f64>>> =
            if matches!(vce, Vce::Crv3(_) | Vce::Bootstrap(_)) { Some(kept_columns(&rows, r, self.absorber.row_order())?) } else { None };

        // Degrees of freedom do not depend on the data columns.
        let dof: Dof = dof::estimate_dof_with_sorted(&self.terms, Some(&self.term_sorted), &self.clusters, n, &s.dof, s.want_groupvar, false, pool);
        ctx.check()?;
        crate::solve::log_phase(ctx, &mut t, "ols: weights+dof");

        let fe1_cluster_fast = matches!(vce, Vce::Cluster(_))
            && self.clusters.len() == 1
            && !s.want_resid
            && wb.is_none()
            && r >= 2
            && r <= 9
            && self.absorber.as_fe_solver_mut().is_some_and(|fe| {
                fe.st_fe1().is_some_and(|t1| {
                    self.terms[t1].intercept
                        && self.terms[t1].slopes.is_empty()
                        && self.terms[t1].factors == self.clusters[0].factors
                })
            });

        // Fused Pass A (raw statistics), FE residualization, and Pass B (weighted Gram + residual sumsq).
        let need_rows = s.want_resid || wb.is_some() || (!matches!(vce, Vce::Unadjusted) && !fe1_cluster_fast);
        let need_e = s.want_resid || wb.is_some() || !matches!(vce, Vce::Unadjusted | Vce::Robust | Vce::Cluster(_));
        let want_coefs = s.want_d || (s.want_fe && self.terms.iter().any(|t| t.save));
        let opts = SolveOpts { tol: s.tol, maxiter: s.maxiter, want_coefs };
        let from_pass_a = precomputed_fe1.is_some();
        let (OlsResidualize { mut info, col_stats, gram: mut g, mut ss_res }, mut fe1_t) = if let Some(pc) = precomputed_fe1 {
            let fe = self.absorber.as_fe_solver_mut().expect("fe solver");
            let Some((info, gram, ss_res, tm)) =
                fe.solve_and_fe1_t_from_precomputed_pass_a(&pc.rhs, &pc.wsq, &pc.wsum, &pc.b1sq, &mut rows, r, &opts, pool, ctx)?
            else {
                par::recycle_f64(rows);
                return Ok(None);
            };
            (OlsResidualize { info, col_stats: Some(pc.cs), gram, ss_res }, Some(tm))
        } else if uncompacted {
            let fe = self.absorber.as_fe_solver_mut().expect("fe solver");
            let out = fe.residualize_ols_mapped(&rows, &self.kept_index_explicit, r, &opts, pool, ctx)?;
            (out, None)
        } else if fe1_cluster_fast {
            let fe = self.absorber.as_fe_solver_mut().expect("fe solver");
            let (out, tm) = fe.residualize_ols_fe1_t(&mut rows, r, &opts, true, w.raw.as_deref(), w.wv.as_deref(), pool, ctx)?;
            (out, Some(tm))
        } else {
            let out = self.absorber.residualize_ols(&mut rows, r, &opts, true, w.raw.as_deref(), w.wv.as_deref(), need_rows, pool, ctx)?;
            (out, None)
        };
        let rows_compacted = !uncompacted;
        let mut rows_residualized = need_rows;
        let cs = col_stats.expect("ols col_stats");
        let tss_all = tss_of(&cs, &w, has_intercept);
        let sd = &cs.sd;
        ctx.check()?;
        crate::solve::log_phase(ctx, &mut t, "ols: absorb+A+B");

        if matches!(vce, Vce::Unadjusted) && !s.want_resid && !want_coefs && !s.want_groupvar && wb.is_none() && w.kind == WeightKind::None {
            if let Some(res) =
                finish_unadjusted_from_gram(n, nx, self.num_singletons, has_intercept, s, &dof, &cs, g.clone(), &ss_res, info.iterations)?
            {
                crate::solve::log_phase(ctx, &mut t, "ols: pass C");
                par::recycle_f64(rows);
                return Ok(Some((res, None)));
            }
        }

        // Collinearity, stage 1 (with the fixed effects).
        let ctol = collinear_tol(s.tol);
        let sizes = Sizes::of(&cs, has_intercept);
        let hidden = sizes.hidden(&ss_res, ctol);
        if !hidden.is_empty() {
            if from_pass_a {
                par::recycle_f64(rows);
                return Ok(None);
            }
            if !rows_residualized {
                if !rows_compacted {
                    crate::solve::compact_rows_in_place(&mut rows, &self.kept_index_explicit, r);
                }
                info = self.absorber.residualize(&mut rows, r, &opts, None, pool, ctx)?;
                rows_residualized = true;
            }
            explained::solve_again(self.absorber.as_mut(), &mut rows, r, &hidden, &opts, info.coefs.as_mut(), pool, ctx)?;
            (g, ss_res) = stats::gram(&rows, r, w.wv.as_deref(), pool);
            fe1_t = None;
        }
        let absorbed = sizes.explained(&ss_res, ctol);
        let mut status = vec![STATUS_OK; nx];
        let y_absorbed = nx >= 1 && absorbed[0];
        if y_absorbed {
            // reghdfe zeroes the partialled-out depvar so tss_within, ll and ll_0 are exact.
            if rows_residualized {
                pool.install(|| rows.par_chunks_mut(r).for_each(|row| row[0] = 0.0));
            }
            for j in 0..r {
                g[j] = 0.0;
                g[j * r] = 0.0;
            }
        }
        for j in 1..r {
            if absorbed[j] {
                status[j - 1] = STATUS_ABSORBED;
            }
        }

        // Stage 2: sweep the remaining regressors on the standardized scale.
        let cand: Vec<usize> = (1..r).filter(|&j| status[j - 1] == STATUS_OK).collect();
        let (dropped, inv_cand) = stage2_collinear(&g, r, &cand, sd, COLLINEAR_TOL);
        for (c, &j) in cand.iter().enumerate() {
            if dropped[c] {
                status[j - 1] = STATUS_COLLINEAR;
            }
        }
        let keep_pos: Vec<usize> = (0..cand.len()).filter(|&c| !dropped[c]).collect();
        let kept: Vec<usize> = keep_pos.iter().map(|&c| cand[c]).collect();
        let k = kept.len();
        let inv_s = sub_block(&inv_cand, cand.len(), &keep_pos);

        // Coefficients on the standardized scale, then raw.
        let sd_y = sd[0];
        let xy_s: Vec<f64> = kept.iter().map(|&j| g[j * r] / (sd[j] * sd_y)).collect();
        let mut b_s: Vec<f64> = (0..k).map(|a| (0..k).map(|b| inv_s[a * k + b] * xy_s[b]).sum()).collect();
        let mut beta: Vec<f64> = (0..k).map(|a| b_s[a] * sd_y / sd[kept[a]]).collect();
        // The cross products of nearly collinear regressors have lost digits that the regressors have:
        // these take a QR factorization, and the variances an orthonormal basis (but a kernel VCE's
        // psd0/psda repair is about the regressors as they are).
        let ill = nearly_collinear(&g, r, &kept, &inv_s, sd) && !y_absorbed;
        let psd = matches!(&vce, Vce::Kernel(kv) if kv.psd != crate::api::Psd::None);
        let mut basis = None;
        if ill {
            if !rows_residualized {
                if !rows_compacted {
                    crate::solve::compact_rows_in_place(&mut rows, &self.kept_index_explicit, r);
                }
                self.absorber.residualize(&mut rows, r, &opts, None, pool, ctx)?;
                rows_residualized = true;
            }
            beta = wls::qr_coefs(&rows, r, 0, &kept, w.wv.as_deref(), pool);
            b_s = (0..k).map(|a| beta[a] * sd[kept[a]] / sd_y).collect();
            if !psd {
                let net = |i: usize, a: &mut [f64]| {
                    a.iter_mut().zip(&kept).for_each(|(a, &j)| *a = rows[i * r + j]);
                    w.wv(i)
                };
                basis = vcov::Basis::new(&sub_block(&g, r, &kept), k, &vec![false; k], n, net, pool);
            }
        }
        let basis = basis;

        // Pass C: residuals e = y~ - X~beta (materialized only when needed) and rss = sum w_v e^2.
        let resid_row = |row: &[f64]| -> f64 {
            let mut e = row[0];
            for (a, &j) in kept.iter().enumerate() {
                e -= beta[a] * row[j];
            }
            e
        };
        let e: Option<Vec<f64>> = if need_e {
            let mut e = par::alloc_uninit::<f64>(n)?;
            if n <= CHUNK || pool.threads() <= 1 {
                for (i, v) in e.iter_mut().enumerate() {
                    v.write(resid_row(&rows[i * r..(i + 1) * r]));
                }
            } else {
                pool.install(|| {
                    e.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, ec)| {
                        let base = ci * CHUNK;
                        for (j, v) in ec.iter_mut().enumerate() {
                            let i = base + j;
                            v.write(resid_row(&rows[i * r..(i + 1) * r]));
                        }
                    })
                });
            }
            // SAFETY: every slot of `0..n` was written above.
            Some(unsafe { par::assume_init(e) })
        } else {
            None
        };
        // Without materialized residuals, rss = G_yy - 2*beta'G_xy + beta'G_xx beta from the Gram saves a
        // pass unless cancellation would cost more than ~1e-10 relative (near-perfect fits).
        let rss_gram = || {
            let gy: f64 = kept.iter().zip(&beta).map(|(&j, b)| b * g[j]).sum();
            let gxx: f64 = kept.iter().zip(&beta).map(|(&a, ba)| ba * kept.iter().zip(&beta).map(|(&b, bb)| bb * g[a * r + b]).sum::<f64>()).sum();
            g[0] - 2.0 * gy + gxx
        };
        let rss = if y_absorbed {
            0.0
        } else {
            match (e.is_none() && !ill).then(rss_gram) {
                Some(v) if v.is_finite() && v > 1e-6 * g[0] => v,
                _ => {
                    if !rows_residualized {
                        if !rows_compacted {
                            crate::solve::compact_rows_in_place(&mut rows, &self.kept_index_explicit, r);
                        }
                        // Rare near-exact-fit fallback: materialize residualized rows (skipped during write_back = false).
                        self.absorber.residualize(&mut rows, r, &opts, None, pool, ctx)?;
                        rows_residualized = true;
                    }
                    par::sum_chunks(pool, n, CHUNK, 1, |range, acc| {
                        for i in range {
                            let ei = e.as_ref().map_or_else(|| resid_row(&rows[i * r..(i + 1) * r]), |e| e[i]);
                            acc[0] += w.wv(i) * ei * ei;
                        }
                    })[0]
                }
            }
        };
        let rss_s = rss / (sd_y * sd_y);
        ctx.check()?;
        crate::solve::log_phase(ctx, &mut t, "ols: pass C");

        // Constant (regression through the means) and the extended bread.
        let means_s: Vec<f64> = kept.iter().map(|&j| cs.wmean[j] / sd[j]).collect();
        let ybar_s = cs.wmean[0] / sd_y;
        let b0_s = ybar_s - means_s.iter().zip(&b_s).map(|(m, b)| m * b).sum::<f64>();
        let msize = k + usize::from(report_constant);
        let mut b_full_s = b_s.clone();
        if report_constant {
            b_full_s.push(b0_s);
        }

        // VCE on the standardized scale: first of the coefficients and the mean outcome, on regressors net of
        // their means, or in the basis; `posted` gives that of the coefficients and the constant.
        let df_a = dof.df_a as f64;
        let df_m = k as f64;
        let mut df_r = big_n - df_a - df_m;
        let mut notes: Vec<String> = self.precision_notes().map(|note| format!("warning: {note}")).collect();
        let mut v_s = vec![0.0; msize * msize];
        let mut n_clust: Option<(f64, Vec<f64>)> = None;
        let use_fe1_t = fe1_t.is_some() && !ill && (y_absorbed || (g[0] > 0.0 && rss >= 1e-3 * g[0] && rss.is_finite()));
        if fe1_t.is_some() && !use_fe1_t && !rows_residualized {
            self.absorber.residualize(&mut rows, r, &opts, None, pool, ctx)?;
            rows_residualized = true;
        }
        let _ = rows_residualized;
        let xbar: Vec<f64> = kept.iter().map(|&j| cs.wmean[j]).collect();
        // Design row a_i = (x~_i, 1 if constant), in the basis or not.
        let fill_row = |i: usize, a: &mut [f64]| {
            for (p, &j) in kept.iter().enumerate() {
                a[p] = rows[i * r + j];
            }
            if let Some(b) = &basis {
                b.turn(&mut a[..k]);
            }
            if report_constant {
                a[k] = 1.0;
            }
        };
        let sc: Vec<f64> = kept.iter().map(|&j| sd[j]).chain(report_constant.then_some(1.0)).collect();
        let standardize = |v: &mut [f64]| {
            for ab in 0..msize * msize {
                v[ab] *= sc[ab / msize] * sc[ab % msize];
            }
        };
        // The meat of the raw rows on the standardized scale: M_s(a,b) = M(a,b) / (sc_a*sc_b*sd_y^2); in the
        // basis, which is orthonormal, only the outcome has a scale.
        let standardize_meat = |m: &mut [f64]| {
            for ab in 0..msize * msize {
                let scale = if basis.is_some() { 1.0 } else { sc[ab / msize] * sc[ab % msize] };
                m[ab] /= scale * sd_y * sd_y;
            }
        };
        let bread = vcov::inv_at_means(basis.as_ref().map_or(&inv_s, |b| &b.inner), k, msize, w.n_const());
        // The variance in the basis, for the F test, and the rounding error of V where it can matter.
        let (v_test, rounding) = (std::cell::RefCell::new(None), std::cell::Cell::new(0.0));
        let posted = |v: Vec<f64>| match &basis {
            Some(b) => {
                let mut means = xbar.clone();
                b.turn(&mut means);
                let (mut out, error) = b.back(&v, msize, &means);
                standardize(&mut out);
                rounding.set(error);
                v_test.replace(Some(v));
                out
            }
            None => vcov::at_zero(v, k, msize, &means_s),
        };
        let sandwich = |meat: &[f64], scale: f64| {
            if ill && basis.is_none() {
                rounding.set(vcov::sandwich_rounding(&bread, meat, msize));
            }
            posted(vcov::sandwich(&bread, meat, msize, scale))
        };
        let mut extra: Vec<(&str, f64)> = Vec::new();
        let mut macros: Vec<(String, String)> = Vec::new();
        let mut boot_summary: Option<BootstrapSummary> = None;
        let g_min = self.clusters.iter().map(|c| c.g).min().unwrap_or(0) as f64;
        let cluster_list = || self.clusters.iter().map(|c| c.g as f64).collect::<Vec<f64>>();
        // reghdfe's cluster small-sample factor.
        let nested_adj = if dof.df_a_nested > 0 { 1.0 } else { 0.0 };
        let q_cluster = (big_n - 1.0) / (big_n - nested_adj - df_m - df_a) * g_min / (g_min - 1.0);
        // ivreghdfe's sdofminus (absorb_ct >= 1).
        let sdof = df_a.max(1.0);
        if msize == 0 {
            if let Vce::Bootstrap(bs) = &vce {
                let fe: Vec<FeCols> = self
                    .terms
                    .iter()
                    .map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() })
                    .collect();
                let cols = raw_cols.as_ref().expect("raw columns kept for bootstrap");
                let p = BootProblem {
                    model: JkModel::Linear,
                    flavor: crate::fit::Flavor::Fixest,
                    n,
                    y: &cols[0],
                    x: Vec::new(),
                    endog: Vec::new(),
                    inst: Vec::new(),
                    intercept: false,
                    weights: self.weights.as_deref(),
                    offset: None,
                    fe,
                    fixef_tol: s.tol,
                    fixef_maxiter: s.maxiter,
                    glm_tol: 1e-10,
                    glm_maxiter: 10_000,
                    collin_tol: crate::fit::FitSpec::default().collin_tol,
                    separation: Default::default(),
                    append_fe_cons: false,
                };
                let cl = (!bs.cluster.is_empty()).then(|| (self.clusters[0].codes.as_slice(), self.clusters[0].g));
                let st = self.boot_strata.as_ref().map(|st| (st.codes.as_slice(), st.g));
                let opts = BootstrapOptions { reps: bs.reps, seed: bs.seed, level: bs.level };
                let (_, summary, boot_notes) = crate::bootstrap::bootstrap_vcov(&p, cl, st, opts, &[], None, ctx, pool)?;
                notes.extend(boot_notes);
                if let Some(u) = summary.n_clusters {
                    n_clust = Some((u as f64, vec![u as f64]));
                }
                boot_summary = Some(summary);
            }
        }
        if msize > 0 {
            let e = e.as_deref();
            let res_e = |i: usize| e.map_or_else(|| resid_row(&rows[i * r..(i + 1) * r]), |e| e[i]);
            match &vce {
                Vce::Unadjusted => {
                    let adj = big_n / df_r;
                    v_s = posted(bread.iter().map(|x| (rss_s / big_n) * adj * x).collect());
                }
                Vce::Robust => {
                    let mut meat = vcov::robust_meat(n, msize, pool, |i, a| {
                        fill_row(i, a);
                        w.robust_mult(i, res_e(i))
                    });
                    standardize_meat(&mut meat);
                    v_s = sandwich(&meat, big_n / (big_n - df_a - df_m));
                }
                // One cluster: no variance, which reghdfe posts as 0.
                Vce::Cluster(_) if g_min <= 1.0 => {}
                Vce::Cluster(_) => {
                    let mut meat = if use_fe1_t {
                        if y_absorbed || k == 0 {
                            vec![0.0; msize * msize]
                        } else {
                            let t_mat = fe1_t.as_ref().expect("checked");
                            let k_all = r - 1;
                            let q = k_all + (k_all * (k_all + 1)) / 2;
                            let sym_idx = |a: usize, b: usize| -> usize {
                                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                                lo * k_all - (lo * lo.saturating_sub(1)) / 2 + (hi - lo)
                            };
                            let mut c_mat = vec![0.0f64; k * q];
                            for (p, &cp) in kept.iter().enumerate() {
                                let jp = cp - 1;
                                c_mat[p * q + jp] = 1.0;
                                for (qi, &cq) in kept.iter().enumerate() {
                                    let jq = cq - 1;
                                    c_mat[p * q + k_all + sym_idx(jp, jq)] -= beta[qi];
                                }
                            }
                            let mut ct = vec![0.0f64; k * q];
                            for a in 0..k {
                                let ca = &c_mat[a * q..(a + 1) * q];
                                let cta = &mut ct[a * q..(a + 1) * q];
                                for l in 0..q {
                                    let v = ca[l];
                                    if v != 0.0 {
                                        let tl = &t_mat[l * q..(l + 1) * q];
                                        for m_i in 0..q {
                                            cta[m_i] += v * tl[m_i];
                                        }
                                    }
                                }
                            }
                            let mut m_out = vec![0.0f64; msize * msize];
                            for a in 0..k {
                                let cta = &ct[a * q..(a + 1) * q];
                                for b in a..k {
                                    let cb = &c_mat[b * q..(b + 1) * q];
                                    let mut s_ab = 0.0f64;
                                    for l in 0..q {
                                        s_ab += cta[l] * cb[l];
                                    }
                                    m_out[a * msize + b] = s_ab;
                                    m_out[b * msize + a] = s_ab;
                                }
                            }
                            m_out
                        }
                    } else {
                        let dims: Vec<ClusterCodes> = self.clusters.iter().map(|c| ClusterCodes { codes: &c.codes, g: c.g }).collect();
                        let row_order = self.absorber.row_order();
                        vcov::multiway_meat(&dims, row_order, msize, pool, |i, a| {
                            fill_row(i, a);
                            res_e(i) * w.wv(i)
                        })?
                    };
                    standardize_meat(&mut meat);
                    v_s = sandwich(&meat, q_cluster);
                    if self.clusters.len() > 1 && vcov::fix_psd(&mut v_s, msize, report_constant) {
                        v_test.replace(None);
                        notes.push("Warning: VCV matrix was non-positive semi-definite; adjustment from Cameron, Gelbach & Miller applied.".to_string());
                    }
                }
                Vce::Hc2 | Vce::Hc3 => {
                    // Leverage of the full design: the absorbed part plus w_v x~'(X~'WX~)^-1 x~ (the
                    // reported constant lies in the absorbed span).
                    let hc3 = vce == Vce::Hc3;
                    let h_fe = stata_vce::fe_leverage(&self.terms, has_intercept, self.weights.as_deref(), n, ctx, pool)?;
                    let h_fe = vcov::to_row_order(&h_fe, self.absorber.row_order(), pool)?;
                    let ginv: Vec<f64> = match &basis {
                        Some(b) => b.inner.clone(),
                        None => (0..k * k).map(|ab| inv_s[ab] / (sd[kept[ab / k]] * sd[kept[ab % k]])).collect(),
                    };
                    let fw = w.kind == WeightKind::Fweight;
                    let mut meat = vcov::robust_meat(n, msize, pool, |i, a| {
                        fill_row(i, a);
                        let q: f64 = (0..k).map(|p| a[p] * (0..k).map(|c| ginv[p * k + c] * a[c]).sum::<f64>()).sum();
                        let h = h_fe[i] + w.wv(i) * q;
                        stata_vce::hc_mult(hc3, res_e(i) * w.wv(i), if fw { w.wv(i) } else { 1.0 }, h)
                    });
                    standardize_meat(&mut meat);
                    v_s = sandwich(&meat, 1.0);
                }
                Vce::Crv3(_) => {
                    let cols = raw_cols.as_ref().expect("raw columns kept for CRV3");
                    let xs: Vec<&[f64]> = kept.iter().map(|&j| cols[j].as_slice()).collect();
                    let fe: Vec<FeCols> = self
                        .terms
                        .iter()
                        .map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() })
                        .collect();
                    // A constant is a coefficient of the refits only without absorbed terms.
                    let icpt = self.terms.is_empty() && report_constant;
                    let b0_raw = cs.wmean[0] - xbar.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>();
                    let jk_beta: Vec<f64> = icpt.then_some(b0_raw).into_iter().chain(beta.iter().copied()).collect();
                    let p = JkProblem {
                        model: JkModel::Linear,
                        n,
                        y: &cols[0],
                        x: xs.clone(),
                        endog: Vec::new(),
                        inst: Vec::new(),
                        intercept: icpt,
                        weights: self.weights.as_deref(),
                        offset: None,
                        fe,
                        beta: &jk_beta,
                        fixef_tol: s.tol,
                        fixef_maxiter: s.maxiter,
                        glm_tol: 1e-10,
                        glm_maxiter: 10_000,
                        collin_tol: crate::fit::FitSpec::default().collin_tol,
                        separation: crate::api::Separation::default(),
                    };
                    let target: Vec<f64> = beta.iter().copied().chain(report_constant.then_some(b0_raw)).collect();
                    let wk = self.weights.as_deref();
                    let augment = |codes: &[u32], g: usize, betas: Vec<f64>| -> Vec<f64> {
                        if icpt {
                            // [b0, beta] -> [beta, b0]
                            betas.chunks_exact(k + 1).flat_map(|b| b[1..].iter().copied().chain(std::iter::once(b[0]))).collect()
                        } else if report_constant {
                            stata_vce::add_constant(codes, g, betas, wk, &cols[0], &xs)
                        } else {
                            betas
                        }
                    };
                    let meat = stata_vce::crv3_meat(&p, &self.clusters, &target, &augment, ctx, pool)?;
                    // Raw-scale V -> reghdfe's standardized scale.
                    v_s = (0..msize * msize).map(|ab| q_cluster * meat[ab] * sc[ab / msize] * sc[ab % msize] / (sd_y * sd_y)).collect();
                    if self.clusters.len() > 1 && vcov::fix_psd(&mut v_s, msize, report_constant) {
                        notes.push("Warning: VCV matrix was non-positive semi-definite; adjustment from Cameron, Gelbach & Miller applied.".to_string());
                    }
                }
                Vce::Bootstrap(bs) => {
                    let cols = raw_cols.as_ref().expect("raw columns kept for bootstrap");
                    let xs: Vec<&[f64]> = kept.iter().map(|&j| cols[j].as_slice()).collect();
                    let fe: Vec<FeCols> = self
                        .terms
                        .iter()
                        .map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() })
                        .collect();
                    let icpt = self.terms.is_empty() && report_constant;
                    let append_fe_cons = !icpt && report_constant;
                    let b0_raw = cs.wmean[0] - xbar.iter().zip(&beta).map(|(m, b)| m * b).sum::<f64>();
                    let beta_target: Vec<f64> = beta.iter().copied().chain(report_constant.then_some(b0_raw)).collect();
                    let reorder = |draw: &[f64]| -> Vec<f64> {
                        draw[1..].iter().copied().chain(std::iter::once(draw[0])).collect()
                    };
                    let p = BootProblem {
                        model: JkModel::Linear,
                        flavor: crate::fit::Flavor::Fixest,
                        n,
                        y: &cols[0],
                        x: xs,
                        endog: Vec::new(),
                        inst: Vec::new(),
                        intercept: icpt,
                        weights: self.weights.as_deref(),
                        offset: None,
                        fe,
                        fixef_tol: s.tol,
                        fixef_maxiter: s.maxiter,
                        glm_tol: 1e-10,
                        glm_maxiter: 10_000,
                        collin_tol: crate::fit::FitSpec::default().collin_tol,
                        separation: Default::default(),
                        append_fe_cons,
                    };
                    let cl = (!bs.cluster.is_empty()).then(|| (self.clusters[0].codes.as_slice(), self.clusters[0].g));
                    let st = self.boot_strata.as_ref().map(|st| (st.codes.as_slice(), st.g));
                    let opts = BootstrapOptions { reps: bs.reps, seed: bs.seed, level: bs.level };
                    let (v_raw, summary, boot_notes) = crate::bootstrap::bootstrap_vcov(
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
                    v_s = (0..msize * msize).map(|ab| v_raw[ab] * sc[ab / msize] * sc[ab % msize] / (sd_y * sd_y)).collect();
                    if let Some(u) = summary.n_clusters {
                        n_clust = Some((u as f64, vec![u as f64]));
                    }
                    boot_summary = Some(summary);
                }
                Vce::Dkraay { bw, .. } => {
                    let row_order = self.absorber.row_order();
                    let (mut meat, bw_used, dk_notes) = stata_vce::dkraay_reghdfe(&self.clusters[0], *bw, row_order, msize, pool, |i, a| {
                        fill_row(i, a);
                        res_e(i) * w.wv(i)
                    })?;
                    notes.extend(dk_notes);
                    standardize_meat(&mut meat);
                    // reghdfe: no nested adjustment.
                    let adj = (big_n - 1.0) / (big_n - df_m - df_a) * g_min / (g_min - 1.0);
                    v_s = sandwich(&meat, adj);
                    if vcov::fix_psd(&mut v_s, msize, report_constant) {
                        v_test.replace(None);
                    }
                    extra.push(("dkraay_bw", bw_used as f64));
                }
                Vce::Kernel(_) => {
                    let plan = kplan.as_mut().expect("kernel plan built");
                    // ivreghdfe on OLS: Z = X~ (no constant); psd0/psda act on the x~ block (its S).
                    if plan.auto_pending {
                        let f: Vec<f64> = (0..n).map(|i| res_e(i) * kept.iter().map(|&j| rows[i * r + j]).sum::<f64>()).collect();
                        plan.resolve_auto(&f, big_n, pool);
                    }
                    let mut meat = plan.meat(1, msize, big_n, false, pool, |i, b| {
                        b[0] = res_e(i);
                        fill_row(i, &mut b[1..]);
                        w.wv(i)
                    })?;
                    if plan.psd != crate::api::Psd::None {
                        let mut sx: Vec<f64> = (0..k * k).map(|ab| meat[(ab / k) * msize + ab % k]).collect();
                        stata_vce::apply_psd(&mut sx, k, plan.psd);
                        for ab in 0..k * k {
                            meat[(ab / k) * msize + ab % k] = sx[ab];
                        }
                    }
                    standardize_meat(&mut meat);
                    let adj = match plan.n_clust() {
                        Some(g) => (big_n - 1.0) / (big_n - df_m - sdof) * g / (g - 1.0),
                        None => big_n / (big_n - df_m - sdof),
                    };
                    v_s = sandwich(&meat, adj);
                    notes.append(&mut plan.notes);
                }
                Vce::Conley(cv) => {
                    let row_order = self.absorber.row_order();
                    let (mut meat, cutoff) = stata_vce::conley_meat(cv, &self.vdata, row_order, msize, pool, |i, a| {
                        fill_row(i, a);
                        res_e(i) * w.wv(i)
                    })?;
                    standardize_meat(&mut meat);
                    v_s = sandwich(&meat, big_n / (big_n - df_m - df_a));
                    extra.push(("cutoff", cutoff));
                }
            }
        }
        match &vce {
            Vce::Cluster(_) | Vce::Crv3(_) | Vce::Dkraay { .. } => {
                df_r = df_r.min(g_min - 1.0);
                n_clust = Some((g_min, cluster_list()));
            }
            Vce::Bootstrap(_) => {
                df_r = f64::NAN;
            }
            Vce::Kernel(_) => {
                let plan = kplan.as_ref().expect("kernel plan built");
                df_r = match plan.n_clust() {
                    Some(g) => g - 1.0,
                    None => big_n - df_m - sdof,
                };
                if plan.n_clust().is_some() {
                    n_clust = Some((g_min, cluster_list()));
                }
                extra.push(("bw", plan.bw));
                extra.push(("hac_T", plan.span));
                macros.push(("kernel".into(), plan.kernel.name().into()));
                macros.push(("bwchoice".into(), plan.bwchoice.clone()));
            }
            _ => {}
        }
        // Stata posts V only when it is exactly symmetric; some of the products above round
        // differently in the two triangles.
        vcov::make_symmetric(&mut v_s, msize);
        ctx.check()?;

        // Wald F (or chi2 for bootstrap) on the non-constant coefficients (standardized scale, as reghdfe).
        let mut f_stat = f64::NAN;
        let is_boot = matches!(vce, Vce::Bootstrap(_));
        if k > 0 {
            let v_test = v_test.into_inner();
            // In the basis the coefficients are raw, but on the scale of the outcome.
            let b_test = match (&basis, &v_test) {
                (Some(b), Some(_)) => b.coefs(&beta).iter().map(|b| b / sd_y).collect(),
                _ => b_s.clone(),
            };
            let vkk = sub_block(v_test.as_ref().unwrap_or(&v_s), msize, &(0..k).collect::<Vec<_>>());
            let (inv_v, dropped_v) = vcov::invsym_greedy(&vkk, k, COLLINEAR_TOL);
            if rounding.get() > SE_REL {
                notes.push(format!(
                    "warning: regressors are nearly collinear; the standard errors are accurate only to about {} times their size",
                    fmt_e(rounding.get(), 1)
                ));
            }
            if dropped_v.iter().any(|&d| d) {
                if is_boot {
                    notes.push("warning: missing chi2 statistic; dropped variables due to collinearity or too few clusters".to_string());
                } else {
                    notes.push("warning: missing F statistic; dropped variables due to collinearity or too few clusters".to_string());
                }
            } else {
                let q: f64 = (0..k).map(|a| (0..k).map(|b| b_test[a] * inv_v[a * k + b] * b_test[b]).sum::<f64>()).sum();
                if is_boot {
                    if q.is_finite() {
                        extra.push(("chi2", q));
                        extra.push(("p", dist::pchisq_upper(q, df_m)));
                    } else {
                        notes.push("warning: missing chi2 statistic".to_string());
                    }
                } else {
                    f_stat = q / df_m;
                    if !f_stat.is_finite() {
                        notes.push("warning: missing F statistic".to_string());
                        f_stat = f64::NAN;
                    }
                }
            }
        }
        if v_s.iter().any(|x| x.is_nan()) {
            v_s.iter_mut().for_each(|x| *x = 0.0);
        }

        // Undo the standardization.
        let sx: Vec<f64> = sc.iter().map(|v| v / sd_y).collect();
        let b_raw: Vec<f64> = b_full_s.iter().zip(&sx).map(|(b, s)| b / s).collect();
        let v_raw: Vec<f64> = (0..msize * msize).map(|ab| v_s[ab] / (sx[ab / msize] * sx[ab % msize])).collect();
        let b0 = if report_constant { b_raw[k] } else { 0.0 };

        // Expand to every regressor sent (+ _cons): omitted entries are 0.
        let k_all = nx + usize::from(report_constant);
        let pos: Vec<usize> = kept.iter().map(|&j| j - 1).chain(report_constant.then_some(nx)).collect();
        let mut b_out = vec![0.0; k_all];
        let mut v_out = vec![0.0; k_all * k_all];
        for (a, &pa) in pos.iter().enumerate() {
            b_out[pa] = b_raw[a];
            for (b, &pb) in pos.iter().enumerate() {
                v_out[pa * k_all + pb] = v_raw[a * msize + b];
            }
        }

        // Fit statistics.
        let tss = tss_all[0];
        let tss_within = g[0];
        let used_df_r = big_n - df_a - df_m - dof.df_a_nested as f64;
        let fit = stats::fit_stats(big_n, rss, tss, tss_within, used_df_r, df_m, has_intercept);

        let mut res = EstResult { status, notes, ..EstResult::default() };
        let scal = |res: &mut EstResult, name: &str, v: f64| res.set_scalar(name, missing_if_nonfinite(v));
        scal(&mut res, "N", big_n);
        scal(&mut res, "rank", df_m);
        scal(&mut res, "df_r", df_r);
        scal(&mut res, "df_m", df_m);
        scal(&mut res, "tss", tss);
        scal(&mut res, "tss_within", tss_within);
        scal(&mut res, "rss", rss);
        scal(&mut res, "mss", fit.mss);
        scal(&mut res, "rmse", fit.rmse);
        scal(&mut res, "F", f_stat);
        scal(&mut res, "ll", fit.ll);
        scal(&mut res, "ll_0", fit.ll_0);
        scal(&mut res, "r2", fit.r2);
        scal(&mut res, "r2_within", fit.r2_within);
        scal(&mut res, "r2_a", fit.r2_a);
        scal(&mut res, "r2_a_within", fit.r2_a_within);
        scal(&mut res, "sumweights", w.sumw);
        scal(&mut res, "ic", info.iterations as f64);
        scal(&mut res, "converged", 1.0);
        scal(&mut res, "report_constant", f64::from(u8::from(report_constant)));
        if let Some((g_min, list)) = &n_clust {
            scal(&mut res, "N_clust", *g_min);
            scal(&mut res, "N_clustervars", list.len() as f64);
            for (i, v) in list.iter().enumerate() {
                scal(&mut res, &format!("N_clust{}", i + 1), *v);
            }
        }
        scal(&mut res, "df_a", df_a);
        scal(&mut res, "df_a_initial", dof.df_a_initial as f64);
        scal(&mut res, "df_a_redundant", dof.df_a_redundant as f64);
        scal(&mut res, "df_a_nested", dof.df_a_nested as f64);
        scal(&mut res, "num_singletons", self.num_singletons as f64);
        // reghdfe: e(N_full) = e(N) + num_singletons (e(N) is sum fw with fweights).
        scal(&mut res, "N_full", big_n + self.num_singletons as f64);
        scal(&mut res, "y_absorbed", f64::from(u8::from(y_absorbed)));
        for (name, v) in extra {
            scal(&mut res, name, v);
        }
        res.macros.extend(macros);

        res.matrices.push(NamedMat { name: "b".into(), rows: 1, cols: k_all, data: b_out });
        res.matrices.push(NamedMat { name: "V".into(), rows: k_all, cols: k_all, data: v_out });
        res.matrices.push(NamedMat { name: "dof_table".into(), rows: dof.slots.len(), cols: 5, data: dof.table() });
        if let Some(summary) = &boot_summary {
            stata_vce::push_bootstrap_results(&mut res, summary, &pos, k_all);
        }

        // Per-observation outputs, kept order.
        if s.want_resid {
            let e = e.as_deref().expect("residuals materialized when requested");
            res.resid = Some(fe_recovery::to_kept_order(e, self.absorber.row_order(), pool)?);
        }
        if want_coefs {
            let coefs = info.coefs.as_ref().ok_or_else(|| RfError::Internal("absorber returned no FE coefficients".into()))?;
            let mut c = vec![0.0; r];
            c[0] = 1.0;
            for (a, &j) in kept.iter().enumerate() {
                c[j] = -beta[a];
            }
            let combined = coefs.combine(&c);
            if s.want_d {
                res.d = Some(fe_recovery::d_values(self.absorber.as_ref(), &combined, b0, pool)?);
            }
            if s.want_fe {
                res.fe = fe_recovery::saved_fe(self.absorber.as_ref(), &self.terms, &combined, b0);
            }
        }
        if s.want_groupvar {
            res.groupvar = Some(match &dof.groupvar {
                Some(gv) => gv.iter().map(|&v| f64::from(v)).collect(),
                // reghdfe creates no group variable without a pair of intercept terms.
                None => vec![f64::NAN; n],
            });
        }
        let wb_out = if let Some((wb_hyp, wb_spec)) = wb {
            let err_clusters = if matches!(self.vce, Vce::Cluster(_) | Vce::Crv3(_)) { &self.clusters[..] } else { &[][..] };
            let explicit_cons = self.terms.is_empty() && report_constant;
            let k_eff = k + usize::from(explicit_cons);
            if !self.terms.is_empty() && report_constant {
                crate::wildboot::reject_absorbed_cons(wb_hyp, nx)?;
            }
            let kept_pos: Vec<usize> = kept.iter().map(|&j| j - 1).chain(explicit_cons.then_some(nx)).collect();
            let mut hyp_kept = crate::wildboot::filter_hypothesis_by_kept(wb_hyp, &kept_pos, k_all)?;

            // With a basis, all of it is about the coefficients there.
            let mut means = xbar.clone();
            if let Some(b) = &basis {
                b.turn(&mut means);
                let turned = |p: usize| match (p / k_eff, p % k_eff) {
                    (a, c) if a < k && c < k => b.matrices().0[a * k + c],
                    (a, c) => f64::from(u8::from(a == c)),
                };
                hyp_kept = crate::wildboot::turned_hypothesis(&hyp_kept, &(0..k_eff * k_eff).map(turned).collect::<Vec<_>>());
            }
            let mut x_wb = par::alloc_vec(n * k_eff, 0.0)?;
            let mut row = vec![0.0; msize];
            for i in 0..n {
                fill_row(i, &mut row);
                for p in 0..k {
                    x_wb[i * k_eff + p] = row[p] + if explicit_cons { means[p] } else { 0.0 };
                }
                if explicit_cons {
                    x_wb[i * k_eff + k] = 1.0;
                }
            }
            let inv_raw = match &basis {
                Some(b) => b.inner.clone(),
                None => (0..k * k).map(|ab| inv_s[ab] / (sd[kept[ab / k]] * sd[kept[ab % k]])).collect(),
            };
            let bread_wb = if explicit_cons { vcov::inv_ext(&inv_raw, k, &means, w.n_const()) } else { inv_raw };
            let coefs = basis.as_ref().map_or_else(|| beta.clone(), |b| b.coefs(&beta));
            let beta_wb: Vec<f64> = coefs.into_iter().chain(explicit_cons.then_some(b0)).collect();
            let synth_const: Vec<crate::session::Term> = if self.terms.is_empty() && !report_constant {
                vec![crate::session::Term {
                    factors: Vec::new(),
                    codes: vec![0u32; n].into(),
                    g: 1,
                    intercept: true,
                    slopes: Vec::new(),
                    slope_vars: Vec::new(),
                    save: false,
                }]
            } else {
                Vec::new()
            };
            let terms_wb: &[crate::session::Term] = if self.terms.is_empty() {
                if report_constant { &[] } else { &synth_const }
            } else {
                &self.terms
            };
            let row_order_wb = self.absorber.row_order().to_vec();
            let cl_setup = crate::wildboot::OwnedClusterSetup::from_dims(
                err_clusters,
                self.wb_cluster.as_ref(),
                &row_order_wb,
                q_cluster,
                false,
                pool,
            )?;
            let cl_cfg = cl_setup.as_ref().map(crate::wildboot::OwnedClusterSetup::as_config);
            let e_ref = e.as_deref().expect("residuals materialized for wildboot");
            let wb_res = crate::wildboot::ols::run(
                crate::wildboot::ols::OlsBootInput {
                    n,
                    k: k_eff,
                    x: &x_wb,
                    resid: e_ref,
                    beta: &beta_wb,
                    bread: &bread_wb,
                    w_rows: w.wv.as_deref(),
                    is_fweight: w.kind == WeightKind::Fweight,
                    terms: terms_wb,
                    row_order: &row_order_wb,
                    ssc_hetero: big_n / (big_n - df_a - k as f64),
                    hyp: &hyp_kept,
                    spec: wb_spec,
                    cluster: cl_cfg.as_ref(),
                    fixef_tol: s.tol,
                    fixef_maxiter: s.maxiter,
                },
                (!terms_wb.is_empty()).then_some(self.absorber.as_mut()),
                ctx,
                pool,
            )?;
            crate::wildboot::attach_wildboot_result(&mut res, &wb_res);
            Some(wb_res)
        } else {
            None
        };
        par::recycle_f64(rows);
        if let Some(ev) = e {
            par::recycle_f64(ev);
        }
        Ok(Some((res, wb_out)))
    }
}

/// Whether the regressors `kept` are so close to collinear that their cross products `g` (r x r) and the
/// inverse of these for unit standard deviations `sd` lose too many digits.
fn nearly_collinear(g: &[f64], r: usize, kept: &[usize], inv_s: &[f64], sd: &[f64]) -> bool {
    let k = kept.len();
    kept.iter().enumerate().any(|(p, &j)| g[j * r + j] / (sd[j] * sd[j]) * inv_s[p * k + p] > vcov::INFLATED)
}

/// Completes unweighted `Vce::Unadjusted` OLS estimation from the absorbed within-Gram matrix `g`,
/// residual column energies `ss_res`, [`ColStats`], and [`Dof`]. Returns `Ok(None)` under a rare
/// near-exact fit (`rss <= 1e-6 * g[0]`), for nearly collinear regressors and for columns with a very large
/// mean so callers fall back to materialized residuals.
#[allow(clippy::too_many_arguments)]
pub fn finish_unadjusted_from_gram(
    n: usize,
    nx: usize,
    num_singletons: u64,
    has_intercept: bool,
    s: &Spec,
    dof: &Dof,
    cs: &ColStats,
    mut g: Vec<f64>,
    ss_res: &[f64],
    info_iterations: usize,
) -> Result<Option<EstResult>, RfError> {
    let r = 1 + nx;
    let w = Weights::unit(n);
    let big_n = w.n;
    let report_constant = has_intercept && !s.noconstant;
    let tss_all = tss_of(cs, &w, has_intercept);
    let sd = &cs.sd;

    let ctol = collinear_tol(s.tol);
    let sizes = Sizes::of(cs, has_intercept);
    if !sizes.hidden(ss_res, ctol).is_empty() {
        return Ok(None);
    }
    let absorbed = sizes.explained(ss_res, ctol);
    let mut status = vec![STATUS_OK; nx];
    let y_absorbed = nx >= 1 && absorbed[0];
    if y_absorbed {
        for j in 0..r {
            g[j] = 0.0;
            g[j * r] = 0.0;
        }
    }
    for j in 1..r {
        if absorbed[j] {
            status[j - 1] = STATUS_ABSORBED;
        }
    }

    let cand: Vec<usize> = (1..r).filter(|&j| status[j - 1] == STATUS_OK).collect();
    let (dropped, inv_cand) = stage2_collinear(&g, r, &cand, sd, COLLINEAR_TOL);
    for (c, &j) in cand.iter().enumerate() {
        if dropped[c] {
            status[j - 1] = STATUS_COLLINEAR;
        }
    }
    let keep_pos: Vec<usize> = (0..cand.len()).filter(|&c| !dropped[c]).collect();
    let kept: Vec<usize> = keep_pos.iter().map(|&c| cand[c]).collect();
    let k = kept.len();
    let inv_s = sub_block(&inv_cand, cand.len(), &keep_pos);
    if nearly_collinear(&g, r, &kept, &inv_s, sd) && !y_absorbed {
        return Ok(None);
    }

    let sd_y = sd[0];
    let xy_s: Vec<f64> = kept.iter().map(|&j| g[j * r] / (sd[j] * sd_y)).collect();
    let b_s: Vec<f64> = (0..k).map(|a| (0..k).map(|b| inv_s[a * k + b] * xy_s[b]).sum()).collect();
    let beta: Vec<f64> = (0..k).map(|a| b_s[a] * sd_y / sd[kept[a]]).collect();

    let rss = if y_absorbed {
        0.0
    } else {
        let gy: f64 = kept.iter().zip(&beta).map(|(&j, b)| b * g[j]).sum();
        let gxx: f64 = kept
            .iter()
            .zip(&beta)
            .map(|(&a, ba)| ba * kept.iter().zip(&beta).map(|(&b, bb)| bb * g[a * r + b]).sum::<f64>())
            .sum();
        let v = g[0] - 2.0 * gy + gxx;
        if !(v.is_finite() && v > 1e-6 * g[0]) {
            return Ok(None);
        }
        v
    };
    let rss_s = rss / (sd_y * sd_y);

    let means_s: Vec<f64> = kept.iter().map(|&j| cs.wmean[j] / sd[j]).collect();
    let ybar_s = cs.wmean[0] / sd_y;
    let b0_s = ybar_s - means_s.iter().zip(&b_s).map(|(m, b)| m * b).sum::<f64>();
    let msize = k + usize::from(report_constant);
    let bread = if report_constant { vcov::inv_ext(&inv_s, k, &means_s, w.n_const()) } else { inv_s.clone() };
    let mut b_full_s = b_s.clone();
    if report_constant {
        b_full_s.push(b0_s);
    }

    let df_a = dof.df_a as f64;
    let df_m = k as f64;
    let df_r = big_n - df_a - df_m;
    let mut notes = Vec::new();
    let mut v_s = if msize > 0 {
        let adj = big_n / df_r;
        let mut v: Vec<f64> = bread.iter().map(|x| (rss_s / big_n) * adj * x).collect();
        vcov::make_symmetric(&mut v, msize);
        v
    } else {
        vec![0.0; msize * msize]
    };

    let mut f_stat = f64::NAN;
    if k > 0 {
        let vkk = sub_block(&v_s, msize, &(0..k).collect::<Vec<_>>());
        let (inv_v, dropped_v) = vcov::invsym_greedy(&vkk, k, COLLINEAR_TOL);
        if dropped_v.iter().any(|&d| d) {
            notes.push("warning: missing F statistic; dropped variables due to collinearity or too few clusters".to_string());
        } else {
            let q: f64 = (0..k).map(|a| (0..k).map(|b| b_s[a] * inv_v[a * k + b] * b_s[b]).sum::<f64>()).sum();
            f_stat = q / df_m;
            if !f_stat.is_finite() {
                notes.push("warning: missing F statistic".to_string());
                f_stat = f64::NAN;
            }
        }
    }
    if v_s.iter().any(|x| x.is_nan()) {
        v_s.iter_mut().for_each(|x| *x = 0.0);
    }

    let sc: Vec<f64> = kept.iter().map(|&j| sd[j]).chain(report_constant.then_some(1.0)).collect();
    let sx: Vec<f64> = sc.iter().map(|v| v / sd_y).collect();
    let b_raw: Vec<f64> = b_full_s.iter().zip(&sx).map(|(b, s)| b / s).collect();
    let v_raw: Vec<f64> = (0..msize * msize).map(|ab| v_s[ab] / (sx[ab / msize] * sx[ab % msize])).collect();

    let k_all = nx + usize::from(report_constant);
    let pos: Vec<usize> = kept.iter().map(|&j| j - 1).chain(report_constant.then_some(nx)).collect();
    let mut b_out = vec![0.0; k_all];
    let mut v_out = vec![0.0; k_all * k_all];
    for (a, &pa) in pos.iter().enumerate() {
        b_out[pa] = b_raw[a];
        for (b, &pb) in pos.iter().enumerate() {
            v_out[pa * k_all + pb] = v_raw[a * msize + b];
        }
    }

    let tss = tss_all[0];
    let tss_within = g[0];
    let used_df_r = big_n - df_a - df_m - dof.df_a_nested as f64;
    let fit = stats::fit_stats(big_n, rss, tss, tss_within, used_df_r, df_m, has_intercept);

    let mut res = EstResult { status, notes, ..EstResult::default() };
    let scal = |res: &mut EstResult, name: &str, v: f64| res.set_scalar(name, missing_if_nonfinite(v));
    scal(&mut res, "N", big_n);
    scal(&mut res, "rank", df_m);
    scal(&mut res, "df_r", df_r);
    scal(&mut res, "df_m", df_m);
    scal(&mut res, "tss", tss);
    scal(&mut res, "tss_within", tss_within);
    scal(&mut res, "rss", rss);
    scal(&mut res, "mss", fit.mss);
    scal(&mut res, "rmse", fit.rmse);
    scal(&mut res, "F", f_stat);
    scal(&mut res, "ll", fit.ll);
    scal(&mut res, "ll_0", fit.ll_0);
    scal(&mut res, "r2", fit.r2);
    scal(&mut res, "r2_within", fit.r2_within);
    scal(&mut res, "r2_a", fit.r2_a);
    scal(&mut res, "r2_a_within", fit.r2_a_within);
    scal(&mut res, "sumweights", w.sumw);
    scal(&mut res, "ic", info_iterations as f64);
    scal(&mut res, "converged", 1.0);
    scal(&mut res, "report_constant", f64::from(u8::from(report_constant)));
    scal(&mut res, "df_a", df_a);
    scal(&mut res, "df_a_initial", dof.df_a_initial as f64);
    scal(&mut res, "df_a_redundant", dof.df_a_redundant as f64);
    scal(&mut res, "df_a_nested", dof.df_a_nested as f64);
    scal(&mut res, "num_singletons", num_singletons as f64);
    scal(&mut res, "N_full", big_n + num_singletons as f64);
    scal(&mut res, "y_absorbed", f64::from(u8::from(y_absorbed)));
    res.matrices.push(NamedMat { name: "b".into(), rows: 1, cols: k_all, data: b_out });
    res.matrices.push(NamedMat { name: "V".into(), rows: k_all, cols: k_all, data: v_out });
    res.matrices.push(NamedMat { name: "dof_table".into(), rows: dof.slots.len(), cols: 5, data: dof.table() });
    Ok(Some(res))
}
