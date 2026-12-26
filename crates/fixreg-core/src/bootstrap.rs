//! Nonparametric pairs and cluster bootstrap (`Vce::Bootstrap` / `VcovKind::Bootstrap`).
//!
//! Each bootstrap draw `b` samples `u_count` resampling units (observations or clusters) with
//! replacement within each stratum from [`SplitMix64::stream`]`(seed, b as u64)`, yielding unit
//! multiplicities `m_u >= 0`. Weighting kept observation `i` by `m_i * w_i` and dropping `m_i == 0`
//! reproduces explicit row duplication (`idcluster()` included) identically across OLS, IV/2SLS,
//! Poisson PML, and logit.
//!
//! Three execution paths share one `Path::Auto` (and `Path::Refit` for tests):
//! 1. Clustered linear (OLS/2SLS) with all FE terms nested in the resampling unit (incl. no FEs):
//!    residualizes once on the FEs, precomputes per-unit weighted `r x r` Gram matrices, and solves
//!    `C_b = sum_u m_u * G_u` in parallel across replications.
//! 2. Unclustered linear (OLS/2SLS) without FEs: gathers `[y, (1), x..., endog..., inst...]` once
//!    and accumulates `C_b` directly per replication in parallel without per-rep `O(n)` buffers.
//! 3. General concurrent refits (GLMs, non-nested FEs, unclustered with FEs): memory-bounded
//!    worker pool calling `fit::fit` with `m_i`-weighted observations.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use rayon::prelude::*;

use crate::api::{Ctx, Separation};
use crate::crv3::{
    self, JkModel, Lay, PartialNest, discard, fe_terms_of, n_coef_of, partial_nest, refit_bytes_of, refit_workers, sources_of,
};
use crate::error::RfError;
use crate::factor::{self, Codes};
use crate::fit::{self, CoefSource, FactorCol, FeTerm, FitInput, FitOutput, FitSpec, Flavor, FixefRm, Model, VcovKind, dist};
use crate::gather::{self, Col};
use crate::leverage::FeCols;
use crate::par::{self, Pool};
use crate::rng::SplitMix64;

/// Configuration for nonparametric pairs/cluster bootstrap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BootstrapOptions {
    pub reps: usize,
    pub seed: u64,
    pub level: f64,
}

impl Default for BootstrapOptions {
    fn default() -> Self {
        BootstrapOptions { reps: 50, seed: 1, level: 0.95 }
    }
}

/// Summary statistics and draws of a bootstrap run (in the target coefficient order).
#[derive(Clone, Debug, PartialEq)]
pub struct BootstrapSummary {
    pub reps_requested: usize,
    pub reps_completed: usize,
    pub reps_failed: usize,
    pub seed: u64,
    pub level: f64,
    pub n_strata: Option<usize>,
    pub n_clusters: Option<usize>,
    pub b_mean: Vec<f64>,
    pub bias: Vec<f64>,
    pub se: Vec<f64>,
    pub z0: Vec<f64>,
    pub ci_normal: Vec<[f64; 2]>,
    pub ci_percentile: Vec<[f64; 2]>,
    pub ci_bc: Vec<[f64; 2]>,
    /// Row-major `reps_completed x k` draws in target coefficient order.
    pub draws: Vec<f64>,
}

/// Model specification for [`bootstrap_vcov`] over kept estimation rows.
pub(crate) struct BootProblem<'a> {
    pub model: JkModel,
    pub flavor: Flavor,
    pub n: usize,
    pub y: &'a [f64],
    pub x: Vec<&'a [f64]>,
    pub endog: Vec<&'a [f64]>,
    pub inst: Vec<&'a [f64]>,
    /// Explicit intercept coefficient (when no FE term absorbs a constant).
    pub intercept: bool,
    pub weights: Option<&'a [f64]>,
    /// GLM offset (link scale).
    pub offset: Option<&'a [f64]>,
    pub fe: Vec<FeCols<'a>>,
    pub fixef_tol: f64,
    pub fixef_maxiter: usize,
    pub glm_tol: f64,
    pub glm_maxiter: usize,
    pub collin_tol: f64,
    pub separation: Separation,
    /// Stata OLS/GLM with absorbed FEs and reported `_cons`: append the weighted-mean constant.
    pub append_fe_cons: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Path {
    Auto,
    #[cfg(test)]
    Refit,
}

/// Stata `_pctile` / R `quantile(..., type = 2)` on an ascending slice `sorted`.
pub fn pctile_stata(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 || !p.is_finite() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return sorted[0];
    }
    if p >= 1.0 {
        return sorted[n - 1];
    }
    let nf = n as f64;
    let np = nf * p;
    let r = np.round();
    if (np - r).abs() <= 1e-12 * nf {
        let ri = r as isize;
        if ri <= 0 {
            return sorted[0];
        }
        if ri >= n as isize {
            return sorted[n - 1];
        }
        return 0.5 * (sorted[(ri - 1) as usize] + sorted[ri as usize]);
    }
    let idx = (np.floor() as usize).min(n - 1);
    sorted[idx]
}

/// Bias-correction `z0` and normal / percentile / BC confidence intervals at `level` in `(0, 1)`
/// from row-major `n_reps x k` draws.
#[allow(clippy::type_complexity)]
pub fn ci_from_draws(
    draws: &[f64],
    n_reps: usize,
    beta: &[f64],
    se: &[f64],
    level: f64,
) -> (Vec<f64>, Vec<[f64; 2]>, Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let k = beta.len();
    if k == 0 {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    let invalid = n_reps < 2 || draws.len() != n_reps * k || se.len() != k || !level.is_finite() || level <= 0.0 || level >= 1.0;
    if invalid {
        return (
            vec![f64::NAN; k],
            vec![[f64::NAN, f64::NAN]; k],
            vec![[f64::NAN, f64::NAN]; k],
            vec![[f64::NAN, f64::NAN]; k],
        );
    }
    let z_alpha = dist::qnorm(0.5 * (1.0 + level));
    let p_lo = 0.5 * (1.0 - level);
    let p_hi = 0.5 * (1.0 + level);
    let mut z0 = vec![f64::NAN; k];
    let mut ci_normal = Vec::with_capacity(k);
    let mut ci_percentile = Vec::with_capacity(k);
    let mut ci_bc = Vec::with_capacity(k);
    let mut col = vec![0.0; n_reps];

    for j in 0..k {
        let b_j = beta[j];
        let s_j = se[j];
        ci_normal.push(if b_j.is_finite() && s_j.is_finite() {
            [b_j - z_alpha * s_j, b_j + z_alpha * s_j]
        } else {
            [f64::NAN, f64::NAN]
        });
        for (b, slot) in col.iter_mut().enumerate() {
            *slot = draws[b * k + j];
        }
        if col.iter().any(|v| !v.is_finite()) {
            ci_percentile.push([f64::NAN, f64::NAN]);
            ci_bc.push([f64::NAN, f64::NAN]);
            continue;
        }
        col.sort_by(f64::total_cmp);
        ci_percentile.push([pctile_stata(&col, p_lo), pctile_stata(&col, p_hi)]);
        let z0ct = col.iter().filter(|&&x| x <= b_j).count();
        if b_j.is_finite() && z0ct > 0 && z0ct < n_reps {
            let z0_j = dist::qnorm(z0ct as f64 / n_reps as f64);
            z0[j] = z0_j;
            let q1 = dist::pnorm(2.0 * z0_j - z_alpha);
            let q2 = dist::pnorm(2.0 * z0_j + z_alpha);
            if q1 > 0.0 && q1 < 1.0 && q2 > 0.0 && q2 < 1.0 {
                ci_bc.push([pctile_stata(&col, q1), pctile_stata(&col, q2)]);
            } else {
                ci_bc.push([f64::NAN, f64::NAN]);
            }
        } else {
            ci_bc.push([f64::NAN, f64::NAN]);
        }
    }
    (z0, ci_normal, ci_percentile, ci_bc)
}

/// Computes the empirical covariance matrix (`k x k`, row-major) and [`BootstrapSummary`] from
/// row-major `reps_completed x k` draws.
#[allow(clippy::too_many_arguments)]
pub fn summarize_draws(
    draws: Vec<f64>,
    reps_requested: usize,
    reps_failed: usize,
    seed: u64,
    level: f64,
    n_strata: Option<usize>,
    n_clusters: Option<usize>,
    beta: &[f64],
) -> (Vec<f64>, BootstrapSummary) {
    let k = beta.len();
    let reps_completed = if k == 0 {
        reps_requested - reps_failed
    } else {
        draws.len() / k
    };
    if k == 0 {
        return (
            Vec::new(),
            BootstrapSummary {
                reps_requested,
                reps_completed,
                reps_failed,
                seed,
                level,
                n_strata,
                n_clusters,
                b_mean: Vec::new(),
                bias: Vec::new(),
                se: Vec::new(),
                z0: Vec::new(),
                ci_normal: Vec::new(),
                ci_percentile: Vec::new(),
                ci_bc: Vec::new(),
                draws,
            },
        );
    }

    let mut b_mean = vec![0.0; k];
    for row in draws.chunks_exact(k) {
        for (m, &v) in b_mean.iter_mut().zip(row) {
            *m += v;
        }
    }
    let rf = reps_completed as f64;
    for m in &mut b_mean {
        *m /= rf;
    }
    let bias: Vec<f64> = b_mean.iter().zip(beta).map(|(m, b)| m - b).collect();

    let mut vcov = vec![0.0; k * k];
    let inv_df = 1.0 / (rf - 1.0);
    let mut diff = vec![0.0; k];
    for row in draws.chunks_exact(k) {
        for (d, (&x, &m)) in diff.iter_mut().zip(row.iter().zip(&b_mean)) {
            *d = x - m;
        }
        for i in 0..k {
            let di = diff[i];
            for j in i..k {
                vcov[i * k + j] += di * diff[j];
            }
        }
    }
    for i in 0..k {
        for j in i..k {
            let v = vcov[i * k + j] * inv_df;
            vcov[i * k + j] = v;
            vcov[j * k + i] = v;
        }
    }
    let se: Vec<f64> = (0..k).map(|j| vcov[j * k + j].max(0.0).sqrt()).collect();
    let (z0, ci_normal, ci_percentile, ci_bc) = ci_from_draws(&draws, reps_completed, beta, &se, level);

    (
        vcov,
        BootstrapSummary {
            reps_requested,
            reps_completed,
            reps_failed,
            seed,
            level,
            n_strata,
            n_clusters,
            b_mean,
            bias,
            se,
            z0,
            ci_normal,
            ci_percentile,
            ci_bc,
            draws,
        },
    )
}

#[inline]
fn next_usize(rng: &mut SplitMix64, bound: usize) -> usize {
    debug_assert!(bound > 0);
    if bound == 1 {
        return 0;
    }
    // Lemire's unbiased bounded integer generation in 0..bound.
    let s = bound as u128;
    let mut x = rng.next_u64() as u128;
    let mut m = x * s;
    let mut l = m as u64;
    if l < (bound as u64) {
        let t = (bound as u64).wrapping_neg() % (bound as u64);
        while l < t {
            x = rng.next_u64() as u128;
            m = x * s;
            l = m as u64;
        }
    }
    (m >> 64) as usize
}

struct UnitPlan {
    /// Resampling unit code per kept row (`0..u_count`), or `None` when unit `i` == row `i`.
    unit_codes: Option<Vec<u32>>,
    u_count: usize,
    stratum_off: Vec<usize>,
    stratum_units: Option<Vec<u32>>,
    n_strata: Option<usize>,
    n_clusters: Option<usize>,
    /// Original cluster count and split stratum-local unit count when clusters span strata.
    split_clusters: Option<(usize, usize)>,
}

impl UnitPlan {
    fn build(
        n: usize,
        cluster: Option<(&[u32], usize)>,
        strata: Option<(&[u32], usize)>,
        pool: &Pool,
    ) -> Result<Self, RfError> {
        let bad = |m: &str| Err(RfError::InvalidInput(format!("bootstrap: {m}")));
        if let Some((cl, g)) = cluster {
            if cl.len() != n {
                return bad("cluster length differs from n");
            }
            if g < 2 {
                return bad("at least two clusters are required");
            }
            let mut seen = vec![false; g];
            for &c in cl {
                match seen.get_mut(c as usize) {
                    Some(s) => *s = true,
                    None => return bad("cluster code out of range"),
                }
            }
            if seen.iter().any(|s| !*s) {
                return bad("empty cluster level");
            }
        }
        if let Some((st, s_count)) = strata {
            if st.len() != n {
                return bad("strata length differs from n");
            }
            if s_count == 0 {
                return bad("strata has no levels");
            }
            let mut seen = vec![false; s_count];
            for &s in st {
                match seen.get_mut(s as usize) {
                    Some(x) => *x = true,
                    None => return bad("strata code out of range"),
                }
            }
            if seen.iter().any(|s| !*s) {
                return bad("empty stratum level");
            }
        }

        match (cluster, strata) {
            (None, None) => Ok(UnitPlan {
                unit_codes: None,
                u_count: n,
                stratum_off: vec![0, n],
                stratum_units: None,
                n_strata: None,
                n_clusters: None,
                split_clusters: None,
            }),
            (None, Some((st, s_count))) => {
                let (off, ids) = crate::structure::scatter_by_code(st, s_count, pool)?;
                let stratum_off: Vec<usize> = off.into_iter().map(|v| v as usize).collect();
                if !(0..s_count).any(|s| stratum_off[s + 1] - stratum_off[s] >= 2) {
                    return bad("at least one stratum must contain at least two observations");
                }
                Ok(UnitPlan {
                    unit_codes: None,
                    u_count: n,
                    stratum_off,
                    stratum_units: Some(ids),
                    n_strata: Some(s_count),
                    n_clusters: None,
                    split_clusters: None,
                })
            }
            (Some((cl, g_count)), None) => Ok(UnitPlan {
                unit_codes: Some(cl.to_vec()),
                u_count: g_count,
                stratum_off: vec![0, g_count],
                stratum_units: None,
                n_strata: None,
                n_clusters: Some(g_count),
                split_clusters: None,
            }),
            (Some((cl, g_count)), Some((st, s_count))) => {
                let st_codes = Codes { codes: st.to_vec(), n: s_count as u32 };
                let cl_codes = Codes { codes: cl.to_vec(), n: g_count as u32 };
                // `factor::combine` orders (strata, cluster) lexicographically, so each stratum occupies
                // a contiguous slice of `0..u_count`.
                let combined = factor::combine(&[&st_codes, &cl_codes], pool)?;
                let u_count = combined.n as usize;
                let mut unit_stratum = vec![u32::MAX; u_count];
                for (&u, &s) in combined.codes.iter().zip(st) {
                    unit_stratum[u as usize] = s;
                }
                let mut counts = vec![0usize; s_count];
                for &s in &unit_stratum {
                    debug_assert!(s != u32::MAX);
                    counts[s as usize] += 1;
                }
                if u_count < 2 || !counts.iter().any(|&c| c >= 2) {
                    return bad("at least one stratum must contain at least two clusters");
                }
                let mut stratum_off = Vec::with_capacity(s_count + 1);
                let mut acc = 0usize;
                stratum_off.push(0);
                for c in counts {
                    acc += c;
                    stratum_off.push(acc);
                }
                Ok(UnitPlan {
                    unit_codes: Some(combined.codes),
                    u_count,
                    stratum_off,
                    stratum_units: None,
                    n_strata: Some(s_count),
                    n_clusters: Some(u_count),
                    split_clusters: (u_count > g_count).then_some((g_count, u_count)),
                })
            }
        }
    }

    fn draw_counts(&self, seed: u64, b: usize, out: &mut [u32]) {
        out.fill(0);
        let mut rng = SplitMix64::stream(seed, b as u64);
        let ns = self.stratum_off.len() - 1;
        for s in 0..ns {
            let a = self.stratum_off[s];
            let e = self.stratum_off[s + 1];
            let len = e - a;
            match &self.stratum_units {
                None => {
                    for _ in 0..len {
                        out[a + next_usize(&mut rng, len)] += 1;
                    }
                }
                Some(ids) => {
                    for _ in 0..len {
                        let u = ids[a + next_usize(&mut rng, len)] as usize;
                        out[u] += 1;
                    }
                }
            }
        }
    }
}

fn validate(p: &BootProblem, opts: BootstrapOptions, beta_target: &[f64], has_reorder: bool) -> Result<(), RfError> {
    let bad = |m: &str| Err(RfError::InvalidInput(format!("bootstrap: {m}")));
    let n = p.n;
    if n < 2 {
        return bad("at least two observations are required");
    }
    if opts.reps < 2 {
        return bad("replications must be at least 2");
    }
    if !opts.level.is_finite() || opts.level <= 0.0 || opts.level >= 1.0 {
        return bad("confidence level must be strictly between 0 and 1");
    }
    let cols = std::iter::once(p.y).chain(p.x.iter().copied()).chain(p.endog.iter().copied()).chain(p.inst.iter().copied());
    if cols
        .chain(p.weights)
        .chain(p.offset)
        .chain(p.fe.iter().flat_map(|f| f.slopes.iter().copied()))
        .any(|c| c.len() != n)
        || p.fe.iter().any(|f| f.codes.len() != n)
    {
        return bad("every column must have one entry per estimation row");
    }
    if p.model != JkModel::Linear && !p.endog.is_empty() {
        return bad("instrumental variables are only supported for linear models");
    }
    if p.model == JkModel::Linear && p.offset.is_some() {
        return bad("an offset is only supported for Poisson and logit models");
    }
    if p.inst.len() < p.endog.len() || (p.endog.is_empty() && !p.inst.is_empty()) {
        return bad("IV estimation needs at least as many instruments as endogenous regressors");
    }
    if p.intercept && p.fe.iter().any(|f| f.intercept) {
        return bad("no intercept coefficient with an FE term that has an intercept");
    }
    if p.append_fe_cons && !p.endog.is_empty() {
        return bad("FE constant recovery is not supported for IV");
    }
    if p.append_fe_cons && p.intercept {
        return bad("cannot both fit an intercept and recover an absorbed constant");
    }
    if p.fe.iter().any(|f| (!f.intercept && f.slopes.is_empty()) || f.codes.iter().any(|&c| c as usize >= f.g)) {
        return bad("invalid FE term");
    }
    if !has_reorder {
        let k_expected = n_coef_of(p.intercept, p.x.len(), p.endog.len()) + usize::from(p.append_fe_cons);
        if beta_target.len() != k_expected {
            return bad("target coefficient length mismatch");
        }
    }
    Ok(())
}

/// Runs nonparametric pairs/cluster bootstrap and returns `(vcov, summary, notes)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn bootstrap_vcov(
    p: &BootProblem,
    cluster: Option<(&[u32], usize)>,
    strata: Option<(&[u32], usize)>,
    opts: BootstrapOptions,
    beta_target: &[f64],
    reorder_draw: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
    ctx: &Ctx,
    pool: &Pool,
) -> Result<(Vec<f64>, BootstrapSummary, Vec<String>), RfError> {
    bootstrap_vcov_with(p, cluster, strata, opts, beta_target, reorder_draw, ctx, pool, Path::Auto, None)
}

#[allow(clippy::too_many_arguments)]
fn bootstrap_vcov_with(
    p: &BootProblem,
    cluster: Option<(&[u32], usize)>,
    strata: Option<(&[u32], usize)>,
    opts: BootstrapOptions,
    beta_target: &[f64],
    reorder_draw: Option<&(dyn Fn(&[f64]) -> Vec<f64> + Sync)>,
    ctx: &Ctx,
    pool: &Pool,
    path: Path,
    workers: Option<usize>,
) -> Result<(Vec<f64>, BootstrapSummary, Vec<String>), RfError> {
    validate(p, opts, beta_target, reorder_draw.is_some())?;
    let plan = UnitPlan::build(p.n, cluster, strata, pool)?;
    let k_target = beta_target.len();
    if k_target == 0 {
        let (vcov, summary) = summarize_draws(Vec::new(), 0, 0, opts.seed, opts.level, plan.n_strata, plan.n_clusters, beta_target);
        return Ok((vcov, summary, Vec::new()));
    }

    let raw_draws: Vec<Option<Vec<f64>>> = match path {
        Path::Auto => {
            let unit_codes = plan.unit_codes.as_deref();
            // With dummy columns the streaming fallback costs r^2 / 2 per row and draw, more than
            // a refit once there are many: dummies only when the unit Grams fit.
            if let Some(uc) = unit_codes
                && let Some(pn) = partial_nest(p.model, &p.fe, uc)
                    .filter(|pn| pn.dummies.is_empty() || unit_grams_fit(p, &build_lay(p, pn.dummies.len()), plan.u_count))
            {
                clustered_linear_fast(p, &pn, uc, &plan, opts, ctx, pool)?
            } else if unit_codes.is_none() && p.model == JkModel::Linear && p.fe.is_empty() {
                unclustered_linear_nofe_fast(p, &plan, opts, ctx, pool)?
            } else {
                general_refits(p, &plan, opts, ctx, pool, workers)?
            }
        }
        #[cfg(test)]
        Path::Refit => general_refits(p, &plan, opts, ctx, pool, workers)?,
    };

    let mut draws = Vec::with_capacity(opts.reps * k_target);
    let mut reps_failed = 0usize;
    for slot in raw_draws {
        match slot {
            Some(d) => {
                let d = match reorder_draw {
                    Some(f) => f(&d),
                    None => d,
                };
                if d.len() != k_target {
                    return Err(RfError::Internal(format!(
                        "bootstrap: reordered draw length {} != expected {k_target}",
                        d.len()
                    )));
                }
                draws.extend_from_slice(&d);
            }
            None => reps_failed += 1,
        }
    }
    let reps_completed = opts.reps - reps_failed;
    if reps_completed < 2 {
        return Err(RfError::InvalidInput(format!(
            "bootstrap: insufficient successful replications ({reps_completed} of {} succeeded; need at least 2)",
            opts.reps
        )));
    }
    let mut notes = Vec::new();
    if let Some((g_orig, u_split)) = plan.split_clusters {
        notes.push(format!(
            "Note: cluster variable spans multiple strata; {g_orig} clusters were split into {u_split} stratum-local resampling units (matching Stata bsample)."
        ));
    }
    if reps_failed > 0 {
        notes.push(format!(
            "Note: {reps_failed} of {} bootstrap replications failed (collinearity or non-convergence) and {} excluded.",
            opts.reps,
            if reps_failed == 1 { "was" } else { "were" }
        ));
    }
    if reps_completed <= k_target {
        notes.push(format!(
            "Note: successful bootstrap replications ({reps_completed}) <= estimated parameters ({k_target}); the empirical VCOV matrix is rank-deficient."
        ));
    }
    let (vcov, summary) = summarize_draws(draws, opts.reps, reps_failed, opts.seed, opts.level, plan.n_strata, plan.n_clusters, beta_target);
    Ok((vcov, summary, notes))
}

// ---------------------------------------------------------------------------------------------
// Path 1: clustered linear (nested FEs / no FEs)

fn build_lay(p: &BootProblem, nd: usize) -> Lay {
    Lay {
        r: 1 + usize::from(p.intercept) + nd + p.x.len() + p.endog.len() + p.inst.len(),
        icpt: p.intercept,
        nd,
        nx: p.x.len(),
        ne: p.endog.len(),
        nl: p.inst.len(),
        back: None,
    }
}

fn lay_cols<'a>(p: &'a BootProblem<'a>, dummies: &[(&'a [u32], u32)]) -> Vec<Col<'a>> {
    let mut cols = vec![Col::Values(p.y)];
    if p.intercept {
        cols.push(Col::One);
    }
    cols.extend(dummies.iter().map(|&(codes, level)| Col::Indicator { codes, level }));
    cols.extend(p.x.iter().chain(&p.endog).chain(&p.inst).map(|v| Col::Values(v)));
    cols
}

fn solve_gram_draw(p: &BootProblem, lay: &Lay, c: &[f64], b0_sums: Option<(f64, f64, &[f64])>) -> Option<Vec<f64>> {
    let nx = p.x.len();
    let k_base = n_coef_of(p.intercept, nx, p.endog.len());
    let coef = lay.solve(c, p.collin_tol).ok()?;
    let mut out = vec![0.0; k_base + usize::from(p.append_fe_cons)];
    for (s, v) in coef {
        if !v.is_finite() {
            return None;
        }
        let pos = match s {
            CoefSource::Intercept => 0,
            CoefSource::X(j) => usize::from(p.intercept) + j,
            CoefSource::Endog(j) => usize::from(p.intercept) + nx + j,
            CoefSource::Inst(_) => continue,
        };
        out[pos] = v;
    }
    if let Some((sw, sy, sx)) = b0_sums {
        if !(sw > 0.0) {
            return None;
        }
        let mut b0 = sy / sw;
        for j in 0..nx {
            b0 -= out[j] * (sx[j] / sw);
        }
        if !b0.is_finite() {
            return None;
        }
        out[k_base] = b0;
    }
    Some(out)
}

/// Memory budget of the per-unit Gram matrices of [`clustered_linear_fast`].
const MAX_GRAM_BYTES: usize = 256 * 1024 * 1024;

/// The packed per-unit Grams (and `_cons` sums) of `lay`'s columns fit in [`MAX_GRAM_BYTES`].
fn unit_grams_fit(p: &BootProblem, lay: &Lay, u_count: usize) -> bool {
    let tri = lay.r * (lay.r + 1) / 2;
    let cs = 2 + p.x.len();
    u_count
        .checked_mul(tri)
        .and_then(|g| if p.append_fe_cons { u_count.checked_mul(cs).and_then(|s| g.checked_add(s)) } else { Some(g) })
        .and_then(|f| f.checked_mul(std::mem::size_of::<f64>()))
        .is_some_and(|b| b <= MAX_GRAM_BYTES)
}

fn clustered_linear_fast(
    p: &BootProblem,
    pn: &PartialNest,
    unit_codes: &[u32],
    plan: &UnitPlan,
    opts: BootstrapOptions,
    ctx: &Ctx,
    pool: &Pool,
) -> Result<Vec<Option<Vec<f64>>>, RfError> {
    clustered_linear_fast_with(p, pn, unit_codes, plan, opts, ctx, pool, None)
}

#[allow(clippy::too_many_arguments)]
fn clustered_linear_fast_with(
    p: &BootProblem,
    pn: &PartialNest,
    unit_codes: &[u32],
    plan: &UnitPlan,
    opts: BootstrapOptions,
    ctx: &Ctx,
    pool: &Pool,
    force_stream: Option<bool>,
) -> Result<Vec<Option<Vec<f64>>>, RfError> {
    let n = p.n;
    let mut lay = build_lay(p, pn.dummies.len());
    let r = lay.r;
    let cols = lay_cols(p, &pn.dummies);

    let mut absorber = if pn.absorbed.is_empty() { None } else { Some(crate::solve::build(&fe_terms_of(&pn.absorbed), p.weights, n, pool, ctx)?) };
    let order: Vec<u32> = match &absorber {
        Some(a) => a.row_order().to_vec(),
        None => (0..n as u32).collect(),
    };
    let mut rows = gather::gather_input(&order, None, &cols, pool)?;
    if let Some(a) = absorber.as_mut() {
        crv3::residualize(a.as_mut(), &mut rows, r, p.fixef_tol, p.fixef_maxiter, pool, ctx)?;
    }
    ctx.check()?;
    let w: Option<&[f64]> = match &absorber {
        Some(a) => a.weights(),
        None => p.weights,
    };
    lay.untangle(&mut rows, w, p.collin_tol, pool);
    let u_rows: Vec<u32> = pool.install(|| order.par_iter().map(|&i| unit_codes[i as usize]).collect());
    let u_count = plan.u_count;
    let (off, ids) = crate::structure::scatter_by_code(&u_rows, u_count, pool)?;
    ctx.check()?;

    let rr = r * r;
    let tri = r * (r + 1) / 2;
    let nx = p.x.len();
    let cs = 2 + nx;
    // A draw reads each unit's packed Gram once, never more work than its rows; streaming the
    // rows instead is only for unit Grams beyond the memory budget.
    let stream = force_stream.unwrap_or_else(|| !unit_grams_fit(p, &lay, u_count));

    enum ClusterSrc {
        Precomp { unit_grams: Vec<f64>, unit_sums: Option<Vec<f64>> },
        Stream { rows: Vec<f64>, off: Vec<u32>, ids: Vec<u32> },
    }
    let src = if !stream {
        let mut unit_grams = par::alloc_par(u_count * tri, 0.0, pool)?;
        pool.install(|| {
            unit_grams.par_chunks_exact_mut(tri).enumerate().for_each(|(u, cg)| {
                for &i in &ids[off[u] as usize..off[u + 1] as usize] {
                    let i = i as usize;
                    let row = &rows[i * r..(i + 1) * r];
                    let wi = w.map_or(1.0, |w| w[i]);
                    let mut idx = 0usize;
                    for a in 0..r {
                        let wa = wi * row[a];
                        for b in a..r {
                            cg[idx] += wa * row[b];
                            idx += 1;
                        }
                    }
                }
            });
        });
        drop(rows);
        drop(ids);
        drop(off);

        let unit_sums: Option<Vec<f64>> = if p.append_fe_cons {
            let mut s = par::alloc_vec(u_count * cs, 0.0)?;
            for i in 0..n {
                let u = unit_codes[i] as usize;
                let wi = p.weights.map_or(1.0, |w| w[i]);
                let slot = &mut s[u * cs..(u + 1) * cs];
                slot[0] += wi;
                slot[1] += wi * p.y[i];
                for (j, xcol) in p.x.iter().enumerate() {
                    slot[2 + j] += wi * xcol[i];
                }
            }
            Some(s)
        } else {
            None
        };
        ClusterSrc::Precomp { unit_grams, unit_sums }
    } else {
        ClusterSrc::Stream { rows, off, ids }
    };

    let mut out = Vec::with_capacity(opts.reps);
    const BATCH: usize = 256;
    for start in (0..opts.reps).step_by(BATCH) {
        ctx.check()?;
        let end = (start + BATCH).min(opts.reps);
        let batch: Vec<Option<Vec<f64>>> = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map_init(
                    || -> Result<_, RfError> { Ok((par::alloc_vec(u_count, 0u32)?, par::alloc_vec(rr, 0.0)?, par::alloc_vec(cs, 0.0)?, vec![0.0; tri])) },
                    |bufs, b| {
                        let (counts, c, bsum, packed) = match bufs {
                            Ok(v) => v,
                            Err(_) => return Err(RfError::OutOfMemory),
                        };
                        plan.draw_counts(opts.seed, b, counts);
                        c.fill(0.0);
                        if p.append_fe_cons {
                            bsum.fill(0.0);
                        }
                        match &src {
                            ClusterSrc::Precomp { unit_grams, unit_sums } => {
                                // Packed like the unit Grams: one contiguous multiply-add per unit
                                // (each entry still sums the units in order).
                                packed.fill(0.0);
                                for (u, &m) in counts.iter().enumerate() {
                                    if m == 0 {
                                        continue;
                                    }
                                    let mf = f64::from(m);
                                    let ug = &unit_grams[u * tri..(u + 1) * tri];
                                    axpy(packed, mf, ug);
                                    if let Some(us) = unit_sums {
                                        let src = &us[u * cs..(u + 1) * cs];
                                        for (dst, &v) in bsum.iter_mut().zip(src) {
                                            *dst += mf * v;
                                        }
                                    }
                                }
                                let mut idx = 0usize;
                                for a in 0..r {
                                    for b_i in a..r {
                                        c[a * r + b_i] = packed[idx];
                                        idx += 1;
                                    }
                                }
                            }
                            ClusterSrc::Stream { rows, off, ids } => {
                                for (u, &m) in counts.iter().enumerate() {
                                    if m == 0 {
                                        continue;
                                    }
                                    let mf = f64::from(m);
                                    for &i in &ids[off[u] as usize..off[u + 1] as usize] {
                                        let i = i as usize;
                                        let row = &rows[i * r..(i + 1) * r];
                                        let wi = mf * w.map_or(1.0, |w| w[i]);
                                        for a in 0..r {
                                            let wa = wi * row[a];
                                            for b_i in a..r {
                                                c[a * r + b_i] += wa * row[b_i];
                                            }
                                        }
                                        if p.append_fe_cons {
                                            let orig = order[i] as usize;
                                            let wo = mf * p.weights.map_or(1.0, |pw| pw[orig]);
                                            bsum[0] += wo;
                                            bsum[1] += wo * p.y[orig];
                                            for (j, xcol) in p.x.iter().enumerate() {
                                                bsum[2 + j] += wo * xcol[orig];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        for a in 0..r {
                            for b_i in a + 1..r {
                                c[b_i * r + a] = c[a * r + b_i];
                            }
                        }
                        let b0_s = p.append_fe_cons.then_some((bsum[0], bsum[1], &bsum[2..]));
                        Ok(solve_gram_draw(p, &lay, c, b0_s))
                    },
                )
                .collect::<Result<Vec<_>, _>>()
        })?;
        out.extend(batch);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// Path 2: unclustered linear without FEs

fn unclustered_linear_nofe_fast(
    p: &BootProblem,
    plan: &UnitPlan,
    opts: BootstrapOptions,
    ctx: &Ctx,
    pool: &Pool,
) -> Result<Vec<Option<Vec<f64>>>, RfError> {
    let n = p.n;
    let mut lay = build_lay(p, 0);
    let r = lay.r;
    let cols = lay_cols(p, &[]);
    let order: Vec<u32> = (0..n as u32).collect();
    let mut rows = gather::gather_input(&order, None, &cols, pool)?;
    lay.untangle(&mut rows, p.weights, p.collin_tol, pool);
    ctx.check()?;

    let rr = r * r;
    let ns = plan.stratum_off.len() - 1;
    let w = p.weights;
    const MAX_STREAM_ROWS: usize = 4_000_000;
    let use_counts = n <= MAX_STREAM_ROWS;

    let mut out = Vec::with_capacity(opts.reps);
    const BATCH: usize = 256;
    for start in (0..opts.reps).step_by(BATCH) {
        ctx.check()?;
        let end = (start + BATCH).min(opts.reps);
        let batch: Vec<Option<Vec<f64>>> = pool.install(|| {
            (start..end)
                .into_par_iter()
                .map_init(
                    || -> Result<_, RfError> {
                        let counts = if use_counts { par::alloc_vec(n, 0u32)? } else { Vec::new() };
                        Ok((counts, par::alloc_vec(rr, 0.0)?))
                    },
                    |bufs, b| {
                        let (counts, c) = match bufs {
                            Ok(v) => v,
                            Err(_) => return Err(RfError::OutOfMemory),
                        };
                        c.fill(0.0);
                        if use_counts {
                            plan.draw_counts(opts.seed, b, counts);
                            gram_counts(&rows, counts, w, r, c);
                        } else {
                            let mut rng = SplitMix64::stream(opts.seed, b as u64);
                            for s in 0..ns {
                                let a = plan.stratum_off[s];
                                let e = plan.stratum_off[s + 1];
                                let len = e - a;
                                for _ in 0..len {
                                    let i = match &plan.stratum_units {
                                        None => a + next_usize(&mut rng, len),
                                        Some(ids) => ids[a + next_usize(&mut rng, len)] as usize,
                                    };
                                    let row = &rows[i * r..(i + 1) * r];
                                    let wi = w.map_or(1.0, |w| w[i]);
                                    for row_a in 0..r {
                                        let wa = wi * row[row_a];
                                        for col_b in row_a..r {
                                            c[row_a * r + col_b] += wa * row[col_b];
                                        }
                                    }
                                }
                            }
                        }
                        for row_a in 0..r {
                            for col_b in row_a + 1..r {
                                c[col_b * r + row_a] = c[row_a * r + col_b];
                            }
                        }
                        Ok(solve_gram_draw(p, &lay, c, None))
                    },
                )
                .collect::<Result<Vec<_>, _>>()
        })?;
        out.extend(batch);
    }
    Ok(out)
}

/// `acc += a * x` elementwise.
#[inline]
fn axpy(acc: &mut [f64], a: f64, x: &[f64]) {
    for (s, &v) in acc.iter_mut().zip(x) {
        *s += a * v;
    }
}

/// Upper triangle of `c` (`r * r`, zero on entry) = `sum_i m_i w_i row_i row_i'` over the rows
/// `i` in order (`rows` is `n * r`), skipping rows drawn zero times.
fn gram_counts(rows: &[f64], counts: &[u32], w: Option<&[f64]>, r: usize, c: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if par::has_avx2_fma() {
            // SAFETY: the CPU has AVX2 and FMA.
            return unsafe { gram_counts_avx2(rows, counts, w, r, c) };
        }
    }
    gram_counts_any(rows, counts, w, r, c);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_counts_avx2(rows: &[f64], counts: &[u32], w: Option<&[f64]>, r: usize, c: &mut [f64]) {
    gram_counts_any(rows, counts, w, r, c);
}

#[inline(always)]
fn gram_counts_any(rows: &[f64], counts: &[u32], w: Option<&[f64]>, r: usize, c: &mut [f64]) {
    par::dispatch_width!(r, w.is_none(), gram_counts_w(rows, counts, w, r, c));
}

/// [`gram_counts`] for `R` columns (0 = runtime `r`), the sums in registers; `UNIT`: no weights
/// (`m * 1.0 = m`).
#[inline(always)]
fn gram_counts_w<const R: usize, const UNIT: bool>(rows: &[f64], counts: &[u32], w: Option<&[f64]>, r: usize, c: &mut [f64]) {
    let r = par::width::<R>(r);
    let wt = |i: usize, m: u32| if UNIT { f64::from(m) } else { f64::from(m) * w.map_or(1.0, |w| w[i]) };
    if R == 0 {
        for (i, (&m, row)) in counts.iter().zip(rows.chunks_exact(r)).enumerate() {
            if m == 0 {
                continue;
            }
            let wi = wt(i, m);
            for a in 0..r {
                let wa = wi * row[a];
                for b in a..r {
                    c[a * r + b] += wa * row[b];
                }
            }
        }
        return;
    }
    let mut acc = [0.0f64; par::MAX_DISPATCH_WIDTH * par::MAX_DISPATCH_WIDTH];
    for (i, (&m, row)) in counts.iter().zip(rows.chunks_exact(R)).enumerate() {
        if m == 0 {
            continue;
        }
        let wi = wt(i, m);
        for a in 0..R {
            let wa = wi * row[a];
            for b in a..R {
                acc[a * R + b] += wa * row[b];
            }
        }
    }
    for a in 0..R {
        for b in a..R {
            c[a * R + b] = acc[a * R + b];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Path 3: general concurrent refits

fn extract_refit_draw(p: &BootProblem, want: &[CoefSource], w_buf: &[f64], out: FitOutput) -> Result<Option<Vec<f64>>, RfError> {
    if p.model != JkModel::Linear && (!out.stats.converged || out.dropped.separation_open) {
        return Ok(None);
    }
    let nx = p.x.len();
    let k_base = want.len();
    let mut coefs = Vec::with_capacity(k_base + usize::from(p.append_fe_cons));
    for s in want {
        let Some(pos) = out.coef_source.iter().position(|t| t == s) else {
            return Ok(None);
        };
        let v = out.coef[pos];
        if !v.is_finite() {
            return Ok(None);
        }
        coefs.push(v);
    }
    if p.append_fe_cons {
        if p.model == JkModel::Linear {
            let mut sw = 0.0;
            let mut sy = 0.0;
            let mut sx = vec![0.0; nx];
            for &idx in &out.obs {
                let i = idx as usize;
                let wi = w_buf[i];
                sw += wi;
                sy += wi * p.y[i];
                for (s, xcol) in sx.iter_mut().zip(&p.x) {
                    *s += wi * xcol[i];
                }
            }
            if !(sw > 0.0) {
                return Ok(None);
            }
            let mut b0 = sy / sw;
            for j in 0..nx {
                b0 -= coefs[j] * (sx[j] / sw);
            }
            if !b0.is_finite() {
                return Ok(None);
            }
            coefs.push(b0);
        } else {
            let eta = out.eta.as_deref().ok_or_else(|| RfError::Internal("bootstrap: missing eta".into()))?;
            let wirls = out.irls_weights.as_deref().ok_or_else(|| RfError::Internal("bootstrap: missing irls_weights".into()))?;
            let mut sw = 0.0;
            let mut num = 0.0;
            for (t, &idx) in out.obs.iter().enumerate() {
                let i = idx as usize;
                let w_it = wirls[t];
                let mut xb = 0.0;
                for (j, &bj) in coefs.iter().enumerate() {
                    xb += bj * p.x[j][i];
                }
                let off = p.offset.map_or(0.0, |o| o[i]);
                sw += w_it;
                num += w_it * (eta[t] - off - xb);
            }
            if !(sw > 0.0) {
                return Ok(None);
            }
            let b0 = num / sw;
            if !b0.is_finite() {
                return Ok(None);
            }
            coefs.push(b0);
        }
    }
    Ok(Some(coefs))
}

fn general_refits(
    p: &BootProblem,
    plan: &UnitPlan,
    opts: BootstrapOptions,
    ctx: &Ctx,
    pool: &Pool,
    workers: Option<usize>,
) -> Result<Vec<Option<Vec<f64>>>, RfError> {
    let n = p.n;
    let codes: Vec<Vec<i32>> = p.fe.iter().map(|f| pool.install(|| f.codes.par_iter().map(|&c| c as i32).collect())).collect();
    let mut slopes: Vec<&[f64]> = Vec::new();
    let mut fe: Vec<FeTerm> = Vec::new();
    for (q, f) in p.fe.iter().enumerate() {
        let s0 = slopes.len();
        slopes.extend(f.slopes.iter().copied());
        fe.push(FeTerm { factors: vec![q], intercept: f.intercept, slopes: (s0..slopes.len()).collect() });
    }
    let base = FitInput {
        n,
        y: p.y,
        x: p.x.clone(),
        endog: p.endog.clone(),
        inst: p.inst.clone(),
        factors: codes.iter().zip(&p.fe).map(|(c, f)| FactorCol::Codes { codes: c, nlevels: f.g as u32, base: 0 }).collect(),
        factor_names: (0..p.fe.len()).map(|q| format!("fe{q}")).collect(),
        fe,
        slopes,
        weights: None,
        offset: p.offset,
        cluster: Vec::new(),
        strata: Vec::new(),
        drop: None,
        ..Default::default()
    };
    let spec = FitSpec {
        model: match p.model {
            JkModel::Linear => Model::Ols,
            JkModel::Poisson => Model::Poisson,
            JkModel::Logit => Model::Logit,
        },
        flavor: p.flavor,
        intercept: p.intercept,
        vcov: VcovKind::Iid,
        fixef_rm: FixefRm::Perfect,
        separation: p.separation,
        fixef_tol: p.fixef_tol,
        fixef_maxiter: p.fixef_maxiter,
        glm_tol: p.glm_tol,
        glm_maxiter: p.glm_maxiter,
        collin_tol: p.collin_tol,
        keep_resid: p.append_fe_cons && p.model != JkModel::Linear,
        keep_fixef: false,
        keep_state: false,
        ..FitSpec::default()
    };
    let want = sources_of(p.intercept, p.x.len(), p.endog.len());
    let u_count = plan.u_count;
    let one = |b: usize, counts: &mut [u32], w_buf: &mut [f64], drop_buf: &mut [bool], fctx: &Ctx, fpool: &Pool| -> Result<Option<Vec<f64>>, RfError> {
        plan.draw_counts(opts.seed, b, counts);
        match &plan.unit_codes {
            None => {
                for i in 0..n {
                    let c = counts[i];
                    if c == 0 {
                        drop_buf[i] = true;
                        w_buf[i] = 1.0;
                    } else {
                        drop_buf[i] = false;
                        w_buf[i] = f64::from(c) * p.weights.map_or(1.0, |w| w[i]);
                    }
                }
            }
            Some(uc) => {
                for i in 0..n {
                    let c = counts[uc[i] as usize];
                    if c == 0 {
                        drop_buf[i] = true;
                        w_buf[i] = 1.0;
                    } else {
                        drop_buf[i] = false;
                        w_buf[i] = f64::from(c) * p.weights.map_or(1.0, |w| w[i]);
                    }
                }
            }
        }
        let inp = FitInput { weights: Some(&*w_buf), drop: Some(&*drop_buf), ..base.clone() };
        match fit::fit_coefs_in(&inp, &spec, fctx, fpool) {
            Ok(out) => extract_refit_draw(p, &want, w_buf, out),
            Err(RfError::InvalidInput(_) | RfError::TooFewObs) => Ok(None),
            Err(RfError::Code(430 | 481 | 498 | 2000 | 2001, _)) => Ok(None),
            Err(e) => Err(e),
        }
    };

    let threads = pool.threads();
    let bytes = refit_bytes_of(n, p.x.len(), p.endog.len(), p.inst.len(), true, p.offset.is_some(), &p.fe);
    let workers = workers.unwrap_or_else(|| refit_workers(threads, opts.reps, bytes)).clamp(1, opts.reps);
    if workers == 1 {
        let fctx = Ctx { threads, verbose: 0, interrupt: ctx.interrupt, log: &discard };
        let mut counts = vec![0u32; u_count];
        let mut w_buf = par::alloc_vec(n, 1.0)?;
        let mut drop_buf = par::alloc_vec(n, false)?;
        let mut slots = Vec::with_capacity(opts.reps);
        for b in 0..opts.reps {
            ctx.check()?;
            slots.push(one(b, &mut counts, &mut w_buf, &mut drop_buf, &fctx, pool)?);
        }
        return Ok(slots);
    }

    let next = AtomicUsize::new(0);
    let failed = AtomicUsize::new(usize::MAX);
    let stop = AtomicBool::new(false);
    let interrupted = AtomicBool::new(false);
    type Done = Vec<(usize, Result<Option<Vec<f64>>, RfError>)>;

    let work = |tid: usize, poll: &dyn Fn() -> bool| -> Result<Done, RfError> {
        let t = (threads / workers + usize::from(tid < threads % workers)).max(1);
        let mut counts = par::alloc_vec(u_count, 0u32)?;
        let mut w_buf = par::alloc_vec(n, 1.0)?;
        let mut drop_buf = par::alloc_vec(n, false)?;
        let cur = Cell::new(0usize);
        let interrupt = || stop.load(Ordering::Relaxed) || cur.get() > failed.load(Ordering::Relaxed) || poll();
        let fctx = Ctx { threads: t, verbose: 0, interrupt: &interrupt, log: &discard };
        par::with_pool(par::threads_for(t, n), |wpool| {
            let mut done = Vec::new();
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                if b >= opts.reps || b > failed.load(Ordering::Relaxed) || stop.load(Ordering::Relaxed) {
                    return done;
                }
                cur.set(b);
                let res = one(b, &mut counts, &mut w_buf, &mut drop_buf, &fctx, wpool);
                if res.is_err() {
                    failed.fetch_min(b, Ordering::Relaxed);
                }
                done.push((b, res));
            }
        })
    };

    let main_poll = || {
        let i = (ctx.interrupt)();
        if i {
            interrupted.store(true, Ordering::Relaxed);
            stop.store(true, Ordering::Relaxed);
        }
        i
    };

    let results: Vec<Result<Done, RfError>> = std::thread::scope(|s| {
        let work = &work;
        let handles: Vec<_> = (1..workers).map(|tid| par::spawn_scoped(s, move || work(tid, &|| false))).collect();
        let mine = work(0, &main_poll);
        if mine.is_err() {
            stop.store(true, Ordering::Relaxed);
        }
        while !handles.iter().all(|h| h.is_finished()) {
            main_poll();
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut all = vec![mine];
        for h in handles {
            all.push(h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)));
        }
        all
    });
    collect_refit_results(results, opts.reps, &failed, &interrupted)
}

type RefitDone = Vec<(usize, Result<Option<Vec<f64>>, RfError>)>;

fn collect_refit_results(
    results: Vec<Result<RefitDone, RfError>>,
    reps: usize,
    failed: &AtomicUsize,
    interrupted: &AtomicBool,
) -> Result<Vec<Option<Vec<f64>>>, RfError> {
    if interrupted.load(Ordering::Relaxed) {
        return Err(RfError::Interrupted);
    }
    let mut slots: Vec<Option<Result<Option<Vec<f64>>, RfError>>> = (0..reps).map(|_| None).collect();
    for done in results {
        for (b, res) in done? {
            slots[b] = Some(res);
        }
    }
    let f = failed.load(Ordering::Relaxed);
    if f < reps {
        if let Some(Some(Err(e))) = slots.get_mut(f).map(Option::take) {
            return Err(e);
        }
        return Err(RfError::Internal("bootstrap: lost the error of a failed refit".into()));
    }
    let mut out = Vec::with_capacity(reps);
    for (b, slot) in slots.into_iter().enumerate() {
        match slot {
            Some(Ok(v)) => out.push(v),
            Some(Err(e)) => return Err(e),
            None => return Err(RfError::Internal(format!("bootstrap: replication {b} was not run"))),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pctile_stata_matches_stata_order_statistics() {
        let x50: Vec<f64> = (1..=50).map(|i| i as f64).collect();
        assert_eq!(pctile_stata(&x50, 0.025), 2.0);
        assert_eq!(pctile_stata(&x50, 0.975), 49.0);

        let x100: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        assert_eq!(pctile_stata(&x100, 0.025), 3.0);
        assert_eq!(pctile_stata(&x100, 0.975), 98.0);
        assert_eq!(pctile_stata(&x100, 0.29), 29.5);

        let x200: Vec<f64> = (1..=200).map(|i| i as f64).collect();
        assert_eq!(pctile_stata(&x200, 0.025), 5.5);
        assert_eq!(pctile_stata(&x200, 0.975), 195.5);
    }

    #[test]
    fn ci_from_draws_matches_normal_percentile_bc() {
        let draws: Vec<f64> = (1..=100).map(|i| i as f64).collect();
        let beta = [50.5];
        let se = [29.0];
        let (z0, cn, cp, cb) = ci_from_draws(&draws, 100, &beta, &se, 0.95);
        assert!((z0[0] - 0.0).abs() < 1e-12);
        let z = dist::qnorm(0.975);
        assert!((cn[0][0] - (50.5 - z * 29.0)).abs() < 1e-12);
        assert!((cn[0][1] - (50.5 + z * 29.0)).abs() < 1e-12);
        assert_eq!(cp[0], [3.0, 98.0]);
        assert_eq!(cb[0], [3.0, 98.0]);

        // All draws above beta -> z0 and BC CI are NaN.
        let (z0_edge, _, _, cb_edge) = ci_from_draws(&draws, 100, &[0.0], &se, 0.95);
        assert!(z0_edge[0].is_nan());
        assert!(cb_edge[0][0].is_nan() && cb_edge[0][1].is_nan());
    }

    #[test]
    fn fast_paths_match_general_refits() {
        let mut rng = SplitMix64::new(77);
        let n = 120;
        let cl: Vec<u32> = (0..n).map(|i| (i % 12) as u32).collect();
        let fe_nested: Vec<u32> = (0..n).map(|i| ((i % 12) * 2 + ((i / 12) % 2)) as u32).collect();
        let st: Vec<u32> = (0..n).map(|i| (i % 3) as u32).collect();
        let x1: Vec<f64> = (0..n).map(|_| rng.next_f64() - 0.5).collect();
        let x2: Vec<f64> = (0..n).map(|_| rng.next_f64() * 2.0).collect();
        let z1: Vec<f64> = (0..n).map(|i| x1[i] * 0.7 + rng.next_f64() - 0.5).collect();
        let z2: Vec<f64> = (0..n).map(|i| x1[i] * -0.4 + x2[i] * 0.3 + rng.next_f64()).collect();
        let w: Vec<f64> = (0..n).map(|_| 0.5 + rng.next_f64()).collect();
        let y: Vec<f64> = (0..n)
            .map(|i| 1.0 + 1.5 * x1[i] - 0.8 * x2[i] + 0.2 * (fe_nested[i] as f64) + (rng.next_f64() - 0.5))
            .collect();

        let opts = BootstrapOptions { reps: 30, seed: 42, level: 0.95 };
        let ctx = Ctx::quiet(2);
        par::with_pool(2, |pool| {
            let mut rng2 = SplitMix64::new(333);
            let slope: Vec<f64> = (0..n).map(|_| 0.4 + rng2.next_f64()).collect();
            let y_sl: Vec<f64> = (0..n)
                .map(|i| y[i] + 0.3 * ((fe_nested[i] % 3) as f64) * slope[i])
                .collect();

            // 1. Path 1: clustered linear with nested FE + nested varying slope + append_fe_cons (both precomputed and streaming)
            let p_cl = BootProblem {
                model: JkModel::Linear,
                flavor: Flavor::Fixest,
                n,
                y: &y_sl,
                x: vec![&x1, &x2],
                endog: Vec::new(),
                inst: Vec::new(),
                intercept: false,
                weights: Some(&w),
                offset: None,
                fe: vec![FeCols { codes: &fe_nested, g: 24, intercept: true, slopes: vec![&slope] }],
                fixef_tol: 1e-10,
                fixef_maxiter: 16_000,
                glm_tol: 1e-10,
                glm_maxiter: 25,
                collin_tol: 1e-9,
                separation: Separation::default(),
                append_fe_cons: true,
            };
            let plan_cl = UnitPlan::build(n, Some((&cl, 12)), Some((&st, 3)), pool).unwrap();
            let mut draws_pre = Vec::new();
            for s in clustered_linear_fast_with(&p_cl, &partial_nest(p_cl.model, &p_cl.fe, plan_cl.unit_codes.as_deref().unwrap()).unwrap(), plan_cl.unit_codes.as_deref().unwrap(), &plan_cl, opts, &ctx, pool, Some(false)).unwrap() {
                draws_pre.extend_from_slice(&s.unwrap());
            }
            let mut draws_str = Vec::new();
            for s in clustered_linear_fast_with(&p_cl, &partial_nest(p_cl.model, &p_cl.fe, plan_cl.unit_codes.as_deref().unwrap()).unwrap(), plan_cl.unit_codes.as_deref().unwrap(), &plan_cl, opts, &ctx, pool, Some(true)).unwrap() {
                draws_str.extend_from_slice(&s.unwrap());
            }
            let beta = [1.5, -0.8, 1.0];
            let (v_auto, s_auto, _) = bootstrap_vcov_with(&p_cl, Some((&cl, 12)), Some((&st, 3)), opts, &beta, None, &ctx, pool, Path::Auto, None).unwrap();
            let (v_ref, s_ref, _) = bootstrap_vcov_with(&p_cl, Some((&cl, 12)), Some((&st, 3)), opts, &beta, None, &ctx, pool, Path::Refit, Some(2)).unwrap();
            for (a, b) in v_auto.iter().zip(&v_ref) {
                assert!((a - b).abs() < 1e-10, "clustered nested+slope V mismatch: {a} vs {b}");
            }
            for (a, b) in s_auto.draws.iter().zip(&s_ref.draws) {
                assert!((a - b).abs() < 1e-10, "clustered nested+slope draw mismatch: {a} vs {b}");
            }
            for (a, b) in draws_pre.iter().zip(&draws_str) {
                assert!((a - b).abs() < 1e-12, "precomputed vs streaming OLS draw mismatch: {a} vs {b}");
            }
            for (a, b) in draws_str.iter().zip(&s_ref.draws) {
                assert!((a - b).abs() < 1e-10, "streaming OLS vs refit draw mismatch: {a} vs {b}");
            }

            // 1b. Path 1: clustered IV with nested FE (precomputed + streaming vs refit)
            let p_cl_iv = BootProblem {
                model: JkModel::Linear,
                flavor: Flavor::Fixest,
                n,
                y: &y,
                x: vec![&x2],
                endog: vec![&x1],
                inst: vec![&z1, &z2],
                intercept: false,
                weights: Some(&w),
                offset: None,
                fe: vec![FeCols { codes: &fe_nested, g: 24, intercept: true, slopes: Vec::new() }],
                fixef_tol: 1e-10,
                fixef_maxiter: 16_000,
                glm_tol: 1e-10,
                glm_maxiter: 25,
                collin_tol: 1e-9,
                separation: Separation::default(),
                append_fe_cons: false,
            };
            let beta_cl_iv = [-0.8, 1.5];
            let (v_iv_a, s_iv_a, _) = bootstrap_vcov_with(&p_cl_iv, Some((&cl, 12)), None, opts, &beta_cl_iv, None, &ctx, pool, Path::Auto, None).unwrap();
            let (v_iv_r, s_iv_r, _) = bootstrap_vcov_with(&p_cl_iv, Some((&cl, 12)), None, opts, &beta_cl_iv, None, &ctx, pool, Path::Refit, Some(2)).unwrap();
            let plan_cl_iv = UnitPlan::build(n, Some((&cl, 12)), None, pool).unwrap();
            let mut iv_str = Vec::new();
            for s in clustered_linear_fast_with(&p_cl_iv, &partial_nest(p_cl_iv.model, &p_cl_iv.fe, plan_cl_iv.unit_codes.as_deref().unwrap()).unwrap(), plan_cl_iv.unit_codes.as_deref().unwrap(), &plan_cl_iv, opts, &ctx, pool, Some(true)).unwrap() {
                iv_str.extend_from_slice(&s.unwrap());
            }
            for (a, b) in v_iv_a.iter().zip(&v_iv_r) {
                assert!((a - b).abs() < 1e-10, "clustered IV V mismatch: {a} vs {b}");
            }
            for (a, b) in s_iv_a.draws.iter().zip(&s_iv_r.draws) {
                assert!((a - b).abs() < 1e-10, "clustered IV draw mismatch: {a} vs {b}");
            }
            for (a, b) in iv_str.iter().zip(&s_iv_r.draws) {
                assert!((a - b).abs() < 1e-10, "streaming IV vs refit draw mismatch: {a} vs {b}");
            }

            // 1c. Path 1 with FE terms not nested in the cluster as dummy columns (OLS and IV,
            // stratified, with the reported `_cons`): two crossed terms, alone and with the
            // nested one, against the refits.
            let fe_cross: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
            let fe_cross2: Vec<u32> = (0..n).map(|i| ((i / 7) % 3) as u32).collect();
            let crossed = |nested: bool| {
                let mut fe = vec![FeCols { codes: &fe_cross, g: 5, intercept: true, slopes: Vec::new() }];
                fe.push(FeCols { codes: &fe_cross2, g: 3, intercept: true, slopes: Vec::new() });
                if nested {
                    fe.insert(0, FeCols { codes: &fe_nested, g: 24, intercept: true, slopes: vec![&slope] });
                }
                fe
            };
            for (nested, iv, cons) in [(true, false, true), (false, false, false), (true, true, false), (false, true, false)] {
                let p_x = BootProblem {
                    model: JkModel::Linear,
                    flavor: Flavor::Fixest,
                    n,
                    y: &y_sl,
                    x: if iv { vec![&x2] } else { vec![&x1, &x2] },
                    endog: if iv { vec![&x1] } else { Vec::new() },
                    inst: if iv { vec![&z1, &z2] } else { Vec::new() },
                    intercept: false,
                    weights: Some(&w),
                    offset: None,
                    fe: crossed(nested),
                    fixef_tol: 1e-12,
                    fixef_maxiter: 16_000,
                    glm_tol: 1e-10,
                    glm_maxiter: 25,
                    collin_tol: 1e-9,
                    separation: Separation::default(),
                    append_fe_cons: cons,
                };
                let pn = partial_nest(p_x.model, &p_x.fe, &cl).expect("closed form with crossed terms");
                assert_eq!(pn.dummies.len(), if nested { 4 + 2 } else { 5 + 2 });
                let beta = if cons { vec![1.5, -0.8, 1.0] } else { vec![1.5, -0.8] };
                let (v_a, s_a, _) = bootstrap_vcov_with(&p_x, Some((&cl, 12)), Some((&st, 3)), opts, &beta, None, &ctx, pool, Path::Auto, None).unwrap();
                let (v_r, s_r, _) = bootstrap_vcov_with(&p_x, Some((&cl, 12)), Some((&st, 3)), opts, &beta, None, &ctx, pool, Path::Refit, Some(2)).unwrap();
                assert_eq!(s_a.reps_completed, s_r.reps_completed);
                let scale = s_r.draws.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                for (a, b) in s_a.draws.iter().zip(&s_r.draws) {
                    assert!((a - b).abs() <= 1e-9 * scale, "crossed FE (nested {nested}, iv {iv}) draw mismatch: {a} vs {b}");
                }
                for (a, b) in v_a.iter().zip(&v_r) {
                    assert!((a - b).abs() <= 1e-9 * scale * scale, "crossed FE (nested {nested}, iv {iv}) V mismatch: {a} vs {b}");
                }
            }
            // A crossed term with a slope has no closed form.
            let fe_sl = vec![FeCols { codes: &fe_cross, g: 5, intercept: true, slopes: vec![&slope] }];
            assert!(partial_nest(JkModel::Linear, &fe_sl, &cl).is_none());

            // 2. Path 2: unclustered linear without FEs (2SLS)
            let p_iv = BootProblem {
                model: JkModel::Linear,
                flavor: Flavor::Fixest,
                n,
                y: &y,
                x: vec![&x2],
                endog: vec![&x1],
                inst: vec![&z1, &z2],
                intercept: true,
                weights: Some(&w),
                offset: None,
                fe: Vec::new(),
                fixef_tol: 1e-10,
                fixef_maxiter: 16_000,
                glm_tol: 1e-10,
                glm_maxiter: 25,
                collin_tol: 1e-9,
                separation: Separation::default(),
                append_fe_cons: false,
            };
            let beta_iv = [1.0, -0.8, 1.5];
            let (v_auto, s_auto, _) = bootstrap_vcov_with(&p_iv, None, Some((&st, 3)), opts, &beta_iv, None, &ctx, pool, Path::Auto, None).unwrap();
            let (v_ref, s_ref, _) = bootstrap_vcov_with(&p_iv, None, Some((&st, 3)), opts, &beta_iv, None, &ctx, pool, Path::Refit, Some(2)).unwrap();
            for (a, b) in v_auto.iter().zip(&v_ref) {
                assert!((a - b).abs() < 1e-10, "unclustered IV V mismatch: {a} vs {b}");
            }
            for (a, b) in s_auto.draws.iter().zip(&s_ref.draws) {
                assert!((a - b).abs() < 1e-10, "unclustered IV draw mismatch: {a} vs {b}");
            }
        })
        .unwrap();
    }

    #[test]
    fn errors_notes_and_zero_coef_edge_cases() {
        // M1: collect_refit_results deterministically surfaces lowest failing rep rather than later Interrupted.
        let failed = AtomicUsize::new(1);
        let interrupted = AtomicBool::new(false);
        let res = vec![
            Ok(vec![(0, Ok(Some(vec![1.0]))), (3, Err(RfError::Interrupted))]),
            Ok(vec![(1, Err(RfError::Internal("root cause".into()))), (2, Err(RfError::Interrupted))]),
        ];
        let err = collect_refit_results(res, 4, &failed, &interrupted).unwrap_err();
        assert!(err.to_string().contains("root cause"), "{err}");

        let mut rng = SplitMix64::new(91);
        let n = 60;
        let x1: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let x2: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
        let y: Vec<f64> = (0..n).map(|i| 1.0 + x1[i] - x2[i] + rng.next_f64()).collect();
        let cl: Vec<u32> = (0..n).map(|i| (i % 5) as u32).collect();
        let st: Vec<u32> = (0..n).map(|i| (i % 2) as u32).collect();
        let p = BootProblem {
            model: JkModel::Linear,
            flavor: Flavor::Fixest,
            n,
            y: &y,
            x: vec![&x1, &x2],
            endog: Vec::new(),
            inst: Vec::new(),
            intercept: true,
            weights: None,
            offset: None,
            fe: Vec::new(),
            fixef_tol: 1e-10,
            fixef_maxiter: 16_000,
            glm_tol: 1e-10,
            glm_maxiter: 25,
            collin_tol: 1e-9,
            separation: Separation::default(),
            append_fe_cons: false,
        };
        let ctx = Ctx::quiet(1);
        par::with_pool(1, |pool| {
            // L1: bad reorder_draw length returns Internal error even in release builds.
            let bad_reorder = |_d: &[f64]| vec![1.0];
            let err_l1 = bootstrap_vcov(
                &p,
                None,
                None,
                BootstrapOptions { reps: 5, seed: 1, level: 0.95 },
                &[1.0, 1.0, -1.0],
                Some(&bad_reorder),
                &ctx,
                pool,
            )
            .unwrap_err();
            assert!(matches!(err_l1, RfError::Internal(_)), "{err_l1}");

            // M5 + L10: split clusters across strata note + reps_completed <= k note.
            let (_, _, notes) = bootstrap_vcov(
                &p,
                Some((&cl, 5)),
                Some((&st, 2)),
                BootstrapOptions { reps: 3, seed: 1, level: 0.95 },
                &[1.0, 1.0, -1.0],
                None,
                &ctx,
                pool,
            )
            .unwrap();
            assert!(notes.iter().any(|n| n.contains("stratum-local resampling units")), "{notes:?}");
            assert!(notes.iter().any(|n| n.contains("rank-deficient")), "{notes:?}");

            // N5: k_target == 0 reports 0 replications.
            let p_empty = BootProblem {
                x: Vec::new(),
                intercept: false,
                ..p
            };
            let (_, sum_empty, _) = bootstrap_vcov(&p_empty, None, None, BootstrapOptions::default(), &[], None, &ctx, pool).unwrap();
            assert_eq!(sum_empty.reps_requested, 0);
            assert_eq!(sum_empty.reps_completed, 0);
        })
        .unwrap();
    }
}
