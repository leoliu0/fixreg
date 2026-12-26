//! The boundary between the FE solver and the estimators (plan sec. 1.1b).
//!
//! An [`Absorber`] projects the absorbed fixed effects out of row-major column blocks:
//! v~ = v - D(D'WD)^+ D'Wv for every column v. Rows are always in [`Absorber::row_order`]
//! (the solver's preferred observation order); estimators never see the internal layout.
//!
//! With no absorb terms (`noabsorb`) the absorber projects out the constant.
//!
//! Implementations: `solve::FeSolver` (fast, plan D5) and [`crate::reference::DenseAbsorber`]
//! (explicit dummies, the test oracle). Any change here updates both.

use crate::api::Ctx;
use crate::error::RfError;
use crate::par::Pool;

/// Options for one [`Absorber::residualize`] call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveOpts {
    /// Relative W-norm accuracy of each residualized column.
    pub tol: f64,
    pub maxiter: usize,
    /// Return the FE coefficients (needed for d and savefe).
    pub want_coefs: bool,
}

#[derive(Clone, Debug)]
pub struct SolveInfo {
    /// Solver iterations (closed-form cases report 1, as reghdfe `e(ic)`).
    pub iterations: usize,
    /// The preconditioner was escalated during this solve (with slopes in absorb(): during or before it).
    pub escalated: bool,
    /// FE coefficients of every column, when requested (also usable as the next warm start).
    pub coefs: Option<FeCoefs>,
    /// The reduced system was solved by a direct factorization or in closed form (residuals
    /// exact up to rounding), not to the iterative tolerance.
    pub exact: bool,
}

/// FE coefficients for R columns, in absorber-specific coordinates (`p` rows, row-major p x R).
#[derive(Clone, Debug, PartialEq)]
pub struct FeCoefs {
    pub p: usize,
    pub r: usize,
    pub data: Vec<f64>,
}

impl FeCoefs {
    /// Column `j` as a vector of length `p`.
    pub fn col(&self, j: usize) -> Vec<f64> {
        assert!(j < self.r);
        (0..self.p).map(|i| self.data[i * self.r + j]).collect()
    }

    /// The single column sum_j c_j*col_j (e.g. alpha_y - sum beta_j alpha_xj with c = [1, -beta...]).
    pub fn combine(&self, c: &[f64]) -> FeCoefs {
        assert_eq!(c.len(), self.r, "combine: one weight per column");
        let data = self.data.chunks_exact(self.r).map(|row| row.iter().zip(c).map(|(a, b)| a * b).sum()).collect();
        FeCoefs { p: self.p, r: 1, data }
    }
}

/// Result of a fused OLS residualization + Pass A/B statistics call.
#[doc(hidden)]
pub struct OlsResidualize {
    pub info: SolveInfo,
    pub col_stats: Option<crate::stats::ColStats>,
    pub gram: Vec<f64>,
    pub ss_res: Vec<f64>,
}

pub trait Absorber: Send {
    /// Number of rows (kept observations).
    fn n(&self) -> usize;

    /// Kept-observation index of each row. Every block passed to [`Absorber::residualize`] uses this order.
    fn row_order(&self) -> &[u32];

    /// O(1) hint that `row_order()` equals `0..n`.
    fn row_order_is_identity(&self) -> bool {
        false
    }

    /// Current weights in row order (`None` = all ones).
    fn weights(&self) -> Option<&[f64]>;

    /// Replaces the weights (row order, strictly positive). GLM calls this every IRLS iteration;
    /// the structure is reused and only weight-dependent quantities are refreshed. The values
    /// are copied into the previous weight buffer when it has the same length (no allocation).
    fn set_weights(&mut self, w: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError>;

    /// Residualizes the N x R row-major block `z` in place. `warm` (same R) seeds the solver.
    fn residualize(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<SolveInfo, RfError>;

    /// Returns `Some(&FeSolver)` when this absorber is the fast FE solver.
    #[doc(hidden)]
    fn as_fe_solver(&self) -> Option<&crate::solve::FeSolver> {
        None
    }

    /// Returns `Some(&mut FeSolver)` when this absorber is the fast FE solver.
    #[doc(hidden)]
    fn as_fe_solver_mut(&mut self) -> Option<&mut crate::solve::FeSolver> {
        None
    }

    /// What the user should know about the precision of the fixed effects.
    fn note(&self) -> Option<&'static str> {
        None
    }

    /// Some slope variable is, in some level, more than `times` as large (absolute value) in one of
    /// the rows `sep` as in all others, without being 0 there.
    #[doc(hidden)]
    fn slopes_stand_out(&self, _sep: &[bool], _times: f64) -> bool {
        false
    }

    /// Hints whether the absorber is running inside an outer multi-solve loop (e.g. GLM IRLS/Newton)
    /// so initial collinearity / first-solve preconditioner choices can amortize factorization costs.
    #[doc(hidden)]
    fn set_multi_solve(&mut self, _v: bool) {}

    /// Fused raw-stats + residualize + weighted-Gram pass used by OLS and GLM collinearity.
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn residualize_ols(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        want_col_stats: bool,
        w_raw: Option<&[f64]>,
        w_gram: Option<&[f64]>,
        write_back: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<OlsResidualize, RfError> {
        let col_stats = want_col_stats.then(|| crate::stats::col_stats(z, r, w_raw, pool));
        if write_back {
            let info = self.residualize(z, r, o, None, pool, ctx)?;
            let (gram, ss_res) = crate::stats::gram(z, r, w_gram, pool);
            Ok(OlsResidualize { info, col_stats, gram, ss_res })
        } else {
            use rayon::prelude::*;
            let mut tmp = crate::par::take_f64_uninit(z.len())?;
            if z.len() <= crate::par::CHUNK || pool.threads() <= 1 {
                for (d, &s) in tmp.iter_mut().zip(z.iter()) {
                    d.write(s);
                }
            } else {
                pool.install(|| {
                    tmp.par_chunks_mut(crate::par::CHUNK).zip(z.par_chunks(crate::par::CHUNK)).for_each(|(dc, sc)| {
                        for (d, &s) in dc.iter_mut().zip(sc.iter()) {
                            d.write(s);
                        }
                    })
                });
            }
            // SAFETY: every slot of `tmp` was written above.
            let mut tmp = unsafe { crate::par::assume_init(tmp) };
            let info = self.residualize(&mut tmp, r, o, None, pool, ctx);
            let res = info.map(|info| {
                let (gram, ss_res) = crate::stats::gram(&tmp, r, w_gram, pool);
                OlsResidualize { info, col_stats, gram, ss_res }
            });
            crate::par::recycle_f64(tmp);
            res
        }
    }

    /// FE fit of coefficient column `col`, per row (row order).
    fn fit_rows(&self, c: &FeCoefs, col: usize, pool: &Pool) -> Vec<f64>;

    /// Values of coefficient column `col` per session term and slot: for each term in absorb
    /// order, the intercept slot (if any) then one slot per slope, each with G_q level values.
    /// Normalized: every intercept-only term except FE1 has weighted (current weights) mean 0 over
    /// the rows, and FE1 absorbs the shift. FE1 is the intercept-only term with the most levels
    /// (first such term on ties); without one, no normalization is applied.
    fn term_values(&self, c: &FeCoefs, col: usize) -> Vec<Vec<f64>>;
}

/// Index of FE1 among `terms`: the intercept-only term (no slopes) with the most levels, first on ties.
pub fn fe1_index(terms: &[crate::session::Term]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (q, t) in terms.iter().enumerate() {
        if t.intercept && t.slopes.is_empty() && best.is_none_or(|b| t.g > terms[b].g) {
            best = Some(q);
        }
    }
    best
}
