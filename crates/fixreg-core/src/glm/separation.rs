//! Separated observations of a Poisson fit: rows with y = 0 whose fitted mean goes to 0, along a
//! direction z of the regressors and fixed effects that is 0 where y > 0 and nowhere negative
//! (Correia, Guimaraes and Zylkin; ppmlhdfe `relu`, of which `simplex` is an alias here).
//!
//! Two checks come before the fit: [`by_one_regressor`] finds the rows that a single regressor separates, and
//! [`rule_out`] may prove in one pass that there is nothing to find. The fit then starts with every row, and its own steps show the
//! rows that keep falling ([`scan_step`], [`vanishing`]) or, once it has converged, that none does
//! ([`judge_fit`]). A row is dropped only with such a direction as its certificate, computed in
//! [`certify_candidates`] and valid far beyond rounding ([`super::levels`] finds the certificates
//! that shift levels of the fixed effects). What stays undecided is reported, not guessed.
//!
//! The rule `mu` for small fitted means lives in [`super::irls`].

use std::time::Instant;

use rayon::prelude::*;

use super::GlmData;
use super::family::EPS1;
use super::wls;
use crate::absorber::{Absorber, SolveOpts};
use crate::api::Ctx;
use crate::error::RfError;
use crate::par::{self, CHUNK, Pool};
use crate::rng::SplitMix64;
use crate::session::Term;
use crate::structure::Structure;

/// Relative deviance change below which [`scan_step`] is worth its pass over the rows.
pub(crate) const STEP_EPS: f64 = 1e-3;
/// The same for a look at the moving levels only ([`super::levels`]).
pub(crate) const STEP_EPS_EARLY: f64 = 1e-2;
/// Loosest tolerance of the FE solve behind a step that [`scan_step`] may judge.
pub(crate) const STEP_CG_TOL: f64 = 1e-2;
/// Largest last step (in the linear predictor of any row that is not separated) of a fit that counts
/// as converged. The deviance rule alone also accepts fits where a few rows with small means still
/// move, and with them the coefficients. The VCE uses the weights before that step: without this rule
/// standard errors were off by up to 1.5e-4 (relative) in logit fits, and 2.6e-4 in Poisson ones.
pub(crate) const LAST_STEP: f64 = 1e-6;

/// Iterations that a fit whose deviance has settled goes on for the sake of that rule. They are
/// plenty where the steps shrink at all; where they do not, rounding keeps them up, or separated
/// observations that were not looked for.
pub(crate) const LAST_STEP_WAIT: usize = 50;
/// First level of [`super::irls::IrlsCfg::step_sep`].
pub(crate) const STEP_LEVEL: f64 = 5e-2;
/// Largest prediction on the rows that are not candidates (relative to the maximum) that counts as
/// 0 in a certificate: what rounding leaves of it. It must be that small. A single zero row whose
/// regressor is a million times as large as in all others has a direction that is 1 there and
/// 1e-6 elsewhere, and yet the likelihood has a maximum, which depends on that row.
const CERT_ZERO: f64 = 1e-11;
/// The same for negative predictions on candidates, which the search removes step by step.
pub(crate) const CERT_NEGATIVE: f64 = 1e-6;
/// Regressors that are smaller than this on the rows that are not candidates, relative to their
/// size on the separated ones, could hide such a direction behind [`CERT_ZERO`].
const CERT_APART: f64 = 1e-6;
/// Times that a certificate is worked out more accurately to settle the rows that it leaves open.
const CERT_MORE: usize = 5;
/// Most projections in a search. It also ends when [`CERT_SPAN`] of them have neither brought it
/// closer to a certificate by a fifth, nor shrunk it by as much (toward the verdict that there is
/// none).
const CERT_MAXITER: usize = 2000;
const CERT_SPAN: usize = 300;
/// Most projections in the application of one operator ([`CertSpace::settle`]).
const CERT_INNER: usize = 100;
/// Up to this many candidates the program is solved exactly ([`CertSpace::solve_small`]).
const CERT_SMALL: usize = 150;
/// Step of the search where a bound becomes active (convergent below 2).
const CERT_STEP: f64 = 1.9;
/// Eigenvalues of I - A ([`CertSpace::settle`]) below this are 0 but for rounding.
const CERT_NOISE: f64 = 1e-10;
/// Accuracy of its solves.
const CERT_TOL: f64 = 1e-11;

/// `None` when a solve that only serves the separation check has not converged, which leaves the
/// question open but is no reason to give up the fit.
pub(crate) fn unless_stuck<T>(r: Result<T, RfError>) -> Result<Option<T>, RfError> {
    match r {
        Err(RfError::Convergence(_) | RfError::Code(430, _)) => Ok(None),
        r => r.map(Some),
    }
}

/// The last Newton step of a Poisson fit, seen by the separation check.
///
/// A step `s` solves the weighted normal equations `Z'M(r - s) = 0` (Z = regressors and fixed
/// effects, M = diag(mu), r = (y - mu)/mu, which is -1 where y = 0). A certificate of separation
/// z = Zg is 0 where y > 0 and >= 0 where y = 0, so `sum_{y=0} mu_i z_i (1 + s_i) = 0`: some row
/// with z_i > 0 has s_i <= -1. When every zero row has s_i > -1, no certificate exists and no
/// observation is separated. Conversely the means of separated rows fall by a factor of about e
/// per iteration forever, while the steps of all other rows vanish.
pub(crate) struct StepScan {
    /// Largest -s_i over the rows with y = 0.
    pub max_zero: f64,
    /// Largest |s_i| over the rows with y > 0.
    pub max_pos: f64,
    /// Largest |s_i| over all rows but those with y = 0 and s_i < -1/2 (falling).
    pub max_rest: f64,
    /// Rows with y = 0 that are neither at rest nor clearly falling: level < |s_i| <= 10 level, or rising.
    pub unclear: usize,
    /// Rows with y = 0 and s_i < -1/2.
    pub falling: usize,
}

impl StepScan {
    /// Every row is either at rest (below `level`) or a zero row that is clearly falling.
    pub fn gap(&self, level: f64) -> bool {
        self.max_zero >= 0.5 && self.max_pos <= level && self.unclear == 0
    }
}

pub(crate) fn scan_step(y: &[f64], eta_old: &[f64], eta_new: &[f64], level: f64, pool: &Pool) -> StepScan {
    let parts = par::map_chunks(pool, y.len(), CHUNK, |_, range| {
        let (y, eo, en) = (&y[range.clone()], &eta_old[range.clone()], &eta_new[range]);
        #[cfg(target_arch = "x86_64")]
        if par::has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 on this CPU.
            return unsafe { scan_step_avx2(y, eo, en, level) };
        }
        scan_step_chunk(y, eo, en, level)
    });
    parts.into_iter().fold(StepScan { max_zero: f64::NEG_INFINITY, max_pos: 0.0, max_rest: 0.0, unclear: 0, falling: 0 }, |a, p| StepScan {
        max_zero: a.max_zero.max(p.max_zero),
        max_pos: a.max_pos.max(p.max_pos),
        max_rest: a.max_rest.max(p.max_rest),
        unclear: a.unclear + p.unclear,
        falling: a.falling + p.falling,
    })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn scan_step_avx2(y: &[f64], eta_old: &[f64], eta_new: &[f64], level: f64) -> StepScan {
    scan_step_chunk(y, eta_old, eta_new, level)
}

/// [`scan_step`] over a chunk of rows, in independent lanes so that it vectorizes.
#[inline(always)]
fn scan_step_chunk(y: &[f64], eta_old: &[f64], eta_new: &[f64], level: f64) -> StepScan {
    const L: usize = 16;
    let max = |a: f64, b: f64| if b > a { b } else { a };
    let (mut zero, mut pos, mut rest) = ([f64::NEG_INFINITY; L], [0.0f64; L], [0.0f64; L]);
    let (mut unclear, mut falling) = ([0u64; L], [0u64; L]);
    let mut row = |l: usize, yi: f64, eo: f64, en: f64| {
        let q = eo - en;
        let a = q.abs();
        let is_zero = yi == 0.0;
        zero[l] = max(zero[l], if is_zero { q } else { f64::NEG_INFINITY });
        pos[l] = max(pos[l], if is_zero { 0.0 } else { a });
        rest[l] = max(rest[l], if q <= 0.5 { a } else { 0.0 });
        unclear[l] += u64::from(is_zero & ((q < -level) | ((q > level) & (q <= 10.0 * level))));
        falling[l] += u64::from(is_zero & (q > 0.5));
    };
    let whole = y.len() / L * L;
    for ((yc, oc), nc) in y[..whole].chunks_exact(L).zip(eta_old[..whole].chunks_exact(L)).zip(eta_new[..whole].chunks_exact(L)) {
        for l in 0..L {
            row(l, yc[l], oc[l], nc[l]);
        }
    }
    for i in whole..y.len() {
        row(i - whole, y[i], eta_old[i], eta_new[i]);
    }
    let max_pos = pos.into_iter().fold(0.0, max);
    StepScan {
        max_zero: zero.into_iter().fold(f64::NEG_INFINITY, max),
        max_pos,
        max_rest: rest.into_iter().fold(max_pos, max),
        unclear: unclear.into_iter().sum::<u64>() as usize,
        falling: falling.into_iter().sum::<u64>() as usize,
    }
}

/// Minus the step of the zero rows that fell by more than `floor`, 0 for the other rows.
pub(crate) fn step_candidates(y: &[f64], eta_old: &[f64], eta_new: &[f64], floor: f64, pool: &Pool) -> Vec<f64> {
    par::map_chunks(pool, y.len(), CHUNK, |_, range| {
        range
            .map(|i| {
                let q = eta_old[i] - eta_new[i];
                if y[i] == 0.0 && q > floor { q } else { 0.0 }
            })
            .collect::<Vec<f64>>()
    })
    .concat()
}

/// Outcome of [`certify_candidates`].
pub(crate) enum Certified {
    /// A certificate of separation: positive for the rows that are separated, 0 elsewhere.
    Separated(Vec<f64>),
    /// No certificate is supported on the candidates.
    Nothing,
    /// Neither was established (a near-separation, within the solver's precision). The directions where the
    /// searches ended.
    Unclear(Vec<Vec<f64>>),
    /// The search among all zero rows found nothing, but one among the rows that fall ended near these
    /// directions. Whether the final fit is at rest along them decides ([`at_rest`]).
    Doubtful(Vec<Vec<f64>>),
}

impl Certified {
    /// This verdict, once a wider search has given `next`. That search can take a regressor for redundant
    /// whose difference from the others is all that separates the rows: it does not refute this one.
    pub(crate) fn then(self, next: Certified) -> Certified {
        match (self, next) {
            (Certified::Unclear(near), Certified::Nothing) => Certified::Doubtful(near),
            (Certified::Unclear(mut near), Certified::Doubtful(more)) => {
                near.extend(more);
                Certified::Doubtful(near)
            }
            (_, next) => next,
        }
    }
}

/// Looks for a certificate of separation supported on the candidate rows (`cand` > 0, the start
/// value): a direction in the span of the regressors and fixed effects that is 0 on every other
/// row, whatever its outcome, and nonnegative on the candidates. Leaves its own weights in the
/// absorber. `partial_out`: the model has fixed effects or a constant.
///
/// The certificates (and 0) form a cone: the directions that are 0 on the other rows
/// ([`CertSpace::settle`]) and nonnegative on the candidates. The search looks for the point of the
/// cone next to `cand`, as the ReLU iteration of Correia, Guimaraes and Zylkin does, but with a
/// strict 0 in place of a tolerance, which would accept directions that are only nearly 0 where
/// y > 0 and so drop observations that are not separated. That point is `P(cand + l)`, with P the
/// projection on those directions and l >= 0 the solution of a quadratic program with bounds,
/// min |P(cand + l)|^2 ([`CertSpace::step`]). For any l >= 0 and any certificate z the sum of
/// `P(cand + l)_i z_i` is at least that of `cand_i z_i`; so once every value is below that of `cand`,
/// there is no certificate.
///
/// The other rows are held by a large weight. Next to it a direction that rests on few candidates
/// (a slope in a level whose values are nearly equal) can look redundant to the solvers, so without
/// a certificate the search is repeated with more moderate weights.
///
/// A search can also end near a direction that is almost a certificate. With the means `mu` of a
/// converged fit, [`at_rest_along`] tells whether it is one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn certify_candidates(
    abs: &mut dyn Absorber,
    d: &GlmData,
    cand: &[f64],
    mu: Option<&[f64]>,
    inner_maxiter: usize,
    partial_out: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Certified, RfError> {
    let mut open = Vec::new();
    for hold in [EPS1.powf(-0.5).ceil(), 1e5, 1e3] {
        match certify_holding(abs, d, cand, hold, CERT_SMALL, inner_maxiter, partial_out, pool, ctx)? {
            (Certified::Unclear(_), near) if !mu.is_some_and(|mu| at_rest_along(d, mu, &near, ctx)) => open.push(near),
            (v @ Certified::Separated(..), _) => return Ok(v),
            _ => {}
        }
    }
    Ok(if open.is_empty() { Certified::Nothing } else { Certified::Unclear(open) })
}

/// The converged fit with the means `mu` has an optimum along every direction in `near`.
pub(crate) fn at_rest(d: &GlmData, mu: &[f64], near: &[Vec<f64>], ctx: &Ctx) -> bool {
    near.iter().all(|q| at_rest_along(d, mu, q, ctx))
}

/// The converged fit has an optimum along `q`, a direction in the span of the regressors and fixed
/// effects where the search for a certificate has ended, so that it is not one.
///
/// At the optimum the score vanishes: `sum_i w_i (y_i - mu_i) q_i = 0` over all rows. Were `q` a
/// certificate z >= 0 but for a remainder that the search has not removed yet, the sum would be
/// that of z alone, `-sum_{y=0} w_i mu_i z_i`, and so at least as large as the term of any of its
/// rows, among them those where `q` is largest.
fn at_rest_along(d: &GlmData, mu: &[f64], q: &[f64], ctx: &Ctx) -> bool {
    let weight = |i: usize| d.tw.as_deref().map_or(1.0, |t| t[i]);
    let score: f64 = (0..d.n).map(|i| weight(i) * (d.y[i] - mu[i]) * q[i]).sum();
    let zero_rows = || (0..d.n).filter(|&i| d.y[i] == 0.0);
    let top = zero_rows().map(|i| q[i]).fold(0.0, f64::max);
    let term = zero_rows().filter(|&i| q[i] >= 0.5 * top).map(|i| weight(i) * mu[i] * q[i]).fold(f64::INFINITY, f64::min);
    if ctx.verbose >= 2 {
        ctx.log(&format!("fixreg: the search for a certificate ended near one: score {score:.3e}, least term {term:.3e}"));
    }
    score.abs() < 0.1 * term
}

/// Orthonormal basis (weights `w`) of the columns of `x` (n x k row-major): the basis vectors, and
/// each as a combination of the columns (k coefficients). Columns of which next to nothing, relative
/// to `size`, is left net of the earlier ones are redundant.
fn weighted_basis(x: &[f64], k: usize, w: &[f64], size: &[f64], pool: &Pool) -> Vec<(Vec<f64>, Vec<f64>)> {
    let n = w.len();
    let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for j in 0..k {
        let mut v: Vec<f64> = (0..n).map(|i| x[i * k + j]).collect();
        let mut t = vec![0.0; k];
        t[j] = 1.0;
        for _ in 0..2 {
            for (q, tq) in &basis {
                let c = weighted_dot(q, &v, w, pool);
                add_multiple(&mut v, -c, q, pool);
                t.iter_mut().zip(tq).for_each(|(t, tq)| *t -= c * tq);
            }
        }
        let norm = weighted_dot(&v, &v, w, pool).sqrt();
        if norm > 1e-12 * size[j] {
            v.iter_mut().chain(&mut t).for_each(|v| *v /= norm);
            basis.push((v, t));
        }
    }
    basis
}

fn weighted_dot(a: &[f64], b: &[f64], w: &[f64], pool: &Pool) -> f64 {
    par::map_chunks(pool, w.len(), CHUNK, |_, r| r.map(|i| w[i] * a[i] * b[i]).sum::<f64>()).into_iter().sum()
}

/// y += a*x
fn add_multiple(y: &mut [f64], a: f64, x: &[f64], pool: &Pool) {
    let add = |(y, x): (&mut [f64], &[f64])| y.iter_mut().zip(x).for_each(|(y, x)| *y += a * x);
    if y.len() <= CHUNK || pool.threads() <= 1 {
        add((y, x));
    } else {
        pool.install(|| y.par_chunks_mut(CHUNK).zip(x.par_chunks(CHUNK)).for_each(add));
    }
}

/// The span of the regressors and fixed effects, for the search for certificates on the candidates
/// `cand` (> 0) with the weight `hold` on all other rows.
struct CertSpace<'a> {
    abs: &'a mut dyn Absorber,
    cand: &'a [f64],
    w: Vec<f64>,
    /// Of the regressors net of the fixed effects ([`weighted_basis`]).
    basis: Vec<(Vec<f64>, Vec<f64>)>,
    opts: SolveOpts,
    partial_out: bool,
    /// Projections so far.
    count: usize,
    pool: &'a Pool<'a>,
    ctx: &'a Ctx<'a>,
}

impl CertSpace<'_> {
    /// Replaces `u` by its projection on the span, and returns the coefficients on the basis.
    /// `None` when the solver does not get there.
    ///
    /// Done twice, the second time on what the first has left: a direction that rests on few
    /// candidates weighs next to nothing beside the rows held, so that the solver stops with an error
    /// in it far above its tolerance (1e-8), which [`CertSpace::settle`] would magnify.
    fn project(&mut self, u: &mut [f64], e: &mut [f64]) -> Result<Option<Vec<f64>>, RfError> {
        self.ctx.check()?;
        self.count += 1;
        e.copy_from_slice(u);
        let Some(part) = self.clear(e, 1)? else { return Ok(None) };
        add_multiple(u, -1.0, e, self.pool);
        Ok(u.iter().sum::<f64>().is_finite().then_some(part))
    }

    /// Takes the projection on the span out of the r columns of `e` (row-major); returns its
    /// coefficients on the basis (one row per basis vector).
    fn clear(&mut self, e: &mut [f64], r: usize) -> Result<Option<Vec<f64>>, RfError> {
        let mut part = vec![0.0; self.basis.len() * r];
        for _ in 0..2 {
            if self.partial_out && unless_stuck(self.abs.residualize(e, r, &self.opts, None, self.pool, self.ctx))?.is_none() {
                return Ok(None);
            }
            for ((q, _), part) in self.basis.iter().zip(part.chunks_exact_mut(r)) {
                let c = par::sum_chunks(self.pool, q.len(), CHUNK, r, |range, c| {
                    for i in range {
                        let wq = self.w[i] * q[i];
                        c.iter_mut().zip(&e[i * r..(i + 1) * r]).for_each(|(c, e)| *c += wq * e);
                    }
                });
                self.pool.install(|| {
                    e.par_chunks_mut(CHUNK * r).zip(q.par_chunks(CHUNK)).for_each(|(e, q)| {
                        for (e, q) in e.chunks_exact_mut(r).zip(q) {
                            e.iter_mut().zip(&c).for_each(|(e, c)| *e -= c * q);
                        }
                    });
                });
                part.iter_mut().zip(&c).for_each(|(p, c)| *p += c);
            }
        }
        Ok(Some(part))
    }

    /// Projects `u` (0 on the rows held) on the directions of the span that are 0 on those rows.
    ///
    /// With A the projection of values on the candidates (weights 1) followed by dropping the rows
    /// held, these are the directions with A u = u, and I - A is symmetric and nonnegative. So
    /// `v` with (I - A) v = (I - A) u from the conjugate gradient method leaves `u - v`. Directions
    /// that are only nearly 0 on the rows held have small eigenvalues of their own, a few at most,
    /// and cost a step each. `false` when a solve fails.
    fn settle(&mut self, u: &mut [f64], e: &mut [f64]) -> Result<bool, RfError> {
        let n = u.len();
        // r = (I - A) of a vector on the candidates.
        let mut rest = |space: &mut Self, p: &[f64], out: &mut Vec<f64>| -> Result<bool, RfError> {
            out.clear();
            out.extend_from_slice(p);
            if space.project(out, e)?.is_none() {
                return Ok(false);
            }
            for ((o, &p), &c) in out.iter_mut().zip(p).zip(space.cand) {
                *o = if c > 0.0 { p - *o } else { 0.0 };
            }
            Ok(true)
        };
        let ones = vec![1.0; n];
        let mut r = Vec::with_capacity(n);
        if !rest(self, u, &mut r)? {
            return Ok(false);
        }
        let mut p = r.clone();
        let mut ap = Vec::with_capacity(n);
        let mut rr = weighted_dot(&r, &r, &ones, self.pool);
        let top = u.iter().fold(0.0f64, |t, v| t.max(v.abs()));
        let floor = 1e-15 * top;
        let (mut best, mut since) = (rr, 0);
        for _ in 0..CERT_INNER {
            if rr <= floor * floor || since > 6 {
                break;
            }
            if !rest(self, &p, &mut ap)? {
                return Ok(false);
            }
            let pap = weighted_dot(&p, &ap, &ones, self.pool);
            // What the rows held say about `p` is lost in rounding: a certificate as far as one can
            // tell here.
            if !(pap > CERT_NOISE * weighted_dot(&p, &p, &ones, self.pool)) {
                break;
            }
            add_multiple(u, -rr / pap, &p, self.pool);
            add_multiple(&mut r, -rr / pap, &ap, self.pool);
            let next = weighted_dot(&r, &r, &ones, self.pool);
            let beta = next / rr;
            rr = next;
            since = if rr < 0.25 * best { 0 } else { since + 1 };
            best = best.min(rr);
            for (p, &r) in p.iter_mut().zip(&r) {
                *p = r + beta * *p;
            }
        }
        Ok(true)
    }

    /// A step toward the `l` >= 0 that minimizes |P(cand + l)|^2, with P the projection
    /// [`CertSpace::settle`] and `z` = P(cand + l), which is also the gradient: at the minimum it is
    /// nonnegative, and 0 where `l` > 0. The method is that of Dostal and Schoeberl (2005): conjugate
    /// gradients (`p`, from the step before) on the coordinates where `l` > 0, as long as they
    /// violate the conditions the most, with a projected step where a bound comes in the way.
    fn step(&mut self, l: &mut [f64], z: &mut Vec<f64>, p: &mut Option<Vec<f64>>, e: &mut [f64]) -> Result<bool, RfError> {
        let pool = self.pool;
        let ones = vec![1.0; l.len()];
        let free = |l: &[f64], z: &[f64]| -> Vec<f64> { l.iter().zip(z).map(|(&l, &z)| if l > 0.0 { z } else { 0.0 }).collect() };
        let bound: Vec<f64> = l.iter().zip(&*z).map(|(&l, &z)| if l > 0.0 { 0.0 } else { z.min(0.0) }).collect();
        let phi = free(l, z);
        let reduced: Vec<f64> = l.iter().zip(&phi).map(|(&l, &f)| f.min(l / CERT_STEP)).collect();
        if weighted_dot(&bound, &bound, &ones, pool) > weighted_dot(&reduced, &phi, &ones, pool) {
            // Coordinates at their bound have to leave it.
            let mut ad = bound.clone();
            if !self.settle(&mut ad, e)? {
                return Ok(false);
            }
            let curve = weighted_dot(&bound, &ad, &ones, pool);
            let a = if curve > 0.0 { weighted_dot(z, &bound, &ones, pool) / curve } else { CERT_STEP };
            add_multiple(l, -a, &bound, pool);
            add_multiple(z, -a, &ad, pool);
            *p = None;
            return Ok(true);
        }
        let dir = p.take().unwrap_or(phi);
        let mut ap = dir.clone();
        if !self.settle(&mut ap, e)? {
            return Ok(false);
        }
        let curve = weighted_dot(&dir, &ap, &ones, pool);
        let a = if curve > 0.0 { weighted_dot(z, &dir, &ones, pool) / curve } else { f64::INFINITY };
        let room = l.iter().zip(&dir).filter(|&(_, &p)| p > 0.0).map(|(&l, &p)| l / p).fold(f64::INFINITY, f64::min);
        if a <= room {
            add_multiple(l, -a, &dir, pool);
            add_multiple(z, -a, &ap, pool);
            let next = free(l, z);
            let b = weighted_dot(&next, &ap, &ones, pool) / curve;
            *p = Some(next.iter().zip(&dir).map(|(f, p)| f - b * p).collect());
            return Ok(true);
        }
        if room.is_finite() {
            add_multiple(l, -room, &dir, pool);
            add_multiple(z, -room, &ap, pool);
        }
        for (l, &z) in l.iter_mut().zip(&*z) {
            if *l > 0.0 {
                *l = (*l - CERT_STEP * z).max(0.0);
            }
        }
        z.iter_mut().zip(self.cand).zip(&*l).for_each(|((z, c), l)| *z = c + l);
        self.settle(z, e)
    }

    /// The `l` that [`CertSpace::step`] works toward, in finitely many steps, for few candidates: the
    /// directions that are 0 on the rows held are the eigenvectors with eigenvalue 1 of A (see
    /// [`CertSpace::settle`]), and the program in their coordinates is a least-squares problem with
    /// nonnegative coefficients (Lawson and Hanson 1974). `None` without a solution in reasonable time.
    fn solve_small(&mut self) -> Result<Option<Vec<f64>>, RfError> {
        const WIDTH: usize = 8;
        let n = self.cand.len();
        let rows: Vec<usize> = (0..n).filter(|&i| self.cand[i] > 0.0).collect();
        let m = rows.len();
        let mut a = vec![0.0; m * m];
        for (c, cols) in rows.chunks(WIDTH).enumerate() {
            self.ctx.check()?;
            self.count += cols.len();
            let r = cols.len();
            let mut e = vec![0.0; n * r];
            cols.iter().enumerate().for_each(|(j, &i)| e[i * r + j] = 1.0);
            if self.clear(&mut e, r)?.is_none() {
                return Ok(None);
            }
            for (a, &i) in a.chunks_exact_mut(m).zip(&rows) {
                a[c * WIDTH..c * WIDTH + r].copy_from_slice(&e[i * r..(i + 1) * r]);
            }
        }
        if !a.iter().all(|v| v.is_finite()) {
            return Ok(None);
        }
        // I - A, whose eigenvalues of 0 stand out.
        for i in 0..m {
            for j in 0..i {
                let v = 0.5 * (a[i * m + j] + a[j * m + i]);
                (a[i * m + j], a[j * m + i]) = (v, v);
            }
        }
        let (values, vectors) = crate::vcov::sym_eigen(&a, m);
        let keep: Vec<usize> = (0..m).filter(|&j| values[j] < CERT_NOISE).collect();
        let s = keep.len();
        let dir = |i: usize, j: usize| vectors[i * m + keep[j]];
        // Coordinates of cand + l, and that direction itself.
        let coords = |l: &[f64]| -> Vec<f64> { (0..s).map(|j| (0..m).map(|i| dir(i, j) * (self.cand[rows[i]] + l[i])).sum()).collect() };
        let mut l = vec![0.0; m];
        let mut free: Vec<usize> = Vec::new();
        let start = coords(&l);
        let top = rows.iter().map(|&i| self.cand[i]).fold(0.0, f64::max);
        for _ in 0..10 * m {
            let q = coords(&l);
            let z = |i: usize| (0..s).map(|j| dir(i, j) * q[j]).sum::<f64>();
            let worst = (0..m).filter(|i| !free.contains(i)).map(|i| (z(i), i)).fold((0.0, m), |a, b| if b.0 < a.0 { b } else { a });
            if worst.0 > -1e-12 * top {
                let mut full = vec![0.0; n];
                rows.iter().zip(&l).for_each(|(&i, &l)| full[i] = l);
                return Ok(Some(full));
            }
            free.push(worst.1);
            loop {
                let r = free.len() + 1;
                let mut block = vec![0.0; s * r];
                for (j, row) in block.chunks_exact_mut(r).enumerate() {
                    row[0] = -start[j];
                    row[1..].iter_mut().zip(&free).for_each(|(v, &i)| *v = dir(i, j));
                }
                let t = wls::qr_coefs(&block, r, 0, &(1..r).collect::<Vec<_>>(), None, self.pool);
                let part = free.iter().zip(&t).filter(|&(_, &t)| t <= 0.0).map(|(&i, t)| l[i] / (l[i] - t)).fold(1.0, f64::min);
                free.iter().zip(&t).for_each(|(&i, &t)| l[i] += part * (t - l[i]));
                if part >= 1.0 {
                    break;
                }
                free.retain(|&i| {
                    let stays = l[i] > 1e-14 * top;
                    if !stays {
                        l[i] = 0.0;
                    }
                    stays
                });
            }
        }
        Ok(None)
    }

    /// Some candidate has not lost ground since the start: there may be a certificate.
    fn above(&self, u: &[f64]) -> bool {
        u.iter().zip(self.cand).any(|(&u, &start)| start > 0.0 && u >= (1.0 - 1e-6) * start)
    }
}

/// [`certify_candidates`] with the weight `hold` on the rows that are not candidates, and the exact
/// method for up to `small` candidates; also returns the direction where an unclear search ended.
#[allow(clippy::too_many_arguments)]
fn certify_holding(
    abs: &mut dyn Absorber,
    d: &GlmData,
    cand: &[f64],
    hold: f64,
    small: usize,
    inner_maxiter: usize,
    partial_out: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(Certified, Vec<f64>), RfError> {
    let (n, k) = (d.n, d.k);
    let stuck = || Ok((Certified::Unclear(Vec::new()), vec![0.0; n]));
    let w: Vec<f64> = cand.iter().map(|&c| if c > 0.0 { 1.0 } else { hold }).collect();
    let opts = SolveOpts { tol: CERT_TOL, maxiter: inner_maxiter, want_coefs: false };
    let size: Vec<f64> = (0..k).map(|j| (0..n).map(|i| w[i] * d.x[i * k + j] * d.x[i * k + j]).sum::<f64>().sqrt()).collect();
    let mut x = d.x.clone();
    if partial_out {
        abs.set_weights(Some(&w), pool, ctx)?;
        // Twice: what the first solve leaves of a regressor that the fixed effects span on the rows
        // held is error, which the second removes.
        for _ in 0..if k > 0 { 2 } else { 0 } {
            if unless_stuck(abs.residualize(&mut x, k, &opts, None, pool, ctx))?.is_none() {
                return stuck();
            }
        }
    }
    let basis = weighted_basis(&x, k, &w, &size, pool);
    drop(x);
    let mut space = CertSpace { abs, cand, w, basis, opts, partial_out, count: 0, pool, ctx };
    let mut e = vec![0.0; n];
    let mut found = vec![0.0; n];
    // l, the direction P(cand + l), and the direction of the next step.
    let mut l = vec![0.0; n];
    let mut z = cand.to_vec();
    if !space.settle(&mut z, &mut e)? {
        return stuck();
    }
    if z.iter().any(|&v| v < 0.0) && space.above(&z) && cand.iter().filter(|&&c| c > 0.0).count() <= small {
        if let Some(solved) = space.solve_small()? {
            l = solved;
            z.iter_mut().zip(cand).zip(&l).for_each(|((z, c), l)| *z = c + l);
            if !space.settle(&mut z, &mut e)? {
                return stuck();
            }
        }
    }
    let mut p: Option<Vec<f64>> = None;
    let mut accuracy = CERT_NEGATIVE;
    let mut more = CERT_MORE;
    let (mut next, mut gap_before, mut top_before) = (CERT_SPAN, f64::INFINITY, f64::INFINITY);
    loop {
        // The search, up to the accuracy wanted, ...
        loop {
            let (top, low) = z.iter().fold((0.0f64, 0.0f64), |(t, b), &v| (t.max(v), b.min(v)));
            if -low < 0.5 * accuracy * top || !space.above(&z) {
                break;
            }
            if space.count >= next {
                let gap = -low / top;
                if space.count >= CERT_MAXITER || (gap > 0.8 * gap_before && top > 0.8 * top_before) {
                    return Ok((Certified::Unclear(Vec::new()), z));
                }
                (next, gap_before, top_before) = (space.count + CERT_SPAN, gap, top);
            }
            if !space.step(&mut l, &mut z, &mut p, &mut e)? {
                return stuck();
            }
        }
        // ... and the projection of its result, which is what counts, whatever led to it.
        found.iter_mut().zip(cand).zip(&l).for_each(|((u, c), l)| *u = c + l);
        if !space.settle(&mut found, &mut e)? {
            return stuck();
        }
        let Some(part) = space.project(&mut found, &mut e)? else { return stuck() };
        let (mut top, mut low, mut viol) = (0.0f64, 0.0f64, 0.0f64);
        for (&z, &c) in found.iter().zip(cand) {
            if c > 0.0 {
                top = top.max(z);
                low = low.min(z);
            } else {
                viol = viol.max(z.abs());
            }
        }
        if ctx.verbose >= 2 {
            ctx.log(&format!("fixreg: separation certificate after {} projections: max {top:.3e} min {low:.3e} violation {viol:.3e}", space.count));
        }
        if !space.above(&found) {
            return Ok((Certified::Nothing, Vec::new()));
        }
        // Rows above 0 by more than the error are separated for sure: what is left of directions
        // that are no certificates is larger on no row than `-low / CERT_NEGATIVE` or
        // `viol / CERT_ZERO`. More accuracy settles the others.
        let least = 10.0 * CERT_NEGATIVE * top;
        let floor = least.max(-low / CERT_NEGATIVE).max(viol / CERT_ZERO);
        let open = found.iter().zip(cand).any(|(&v, &c)| c > 0.0 && v > least && v <= floor);
        if floor < top && (!open || more == 0) {
            let sep: Vec<bool> = found.iter().zip(cand).map(|(&v, &c)| c > 0.0 && v > floor).collect();
            if hides_direction(space.abs, d, &sep, &space.basis, &part, top) {
                break;
            }
            for (v, &s) in found.iter_mut().zip(&sep) {
                if !s {
                    *v = 0.0;
                }
            }
            return Ok((Certified::Separated(found), Vec::new()));
        }
        if more == 0 {
            break;
        }
        more -= 1;
        // From here on with this projection: the updates of `z` may have drifted from it.
        if -low < accuracy * top {
            accuracy *= 0.01;
        }
        z.copy_from_slice(&found);
        p = None;
    }
    Ok((Certified::Unclear(Vec::new()), found))
}

/// The regressors (or slopes) behind the certificate of the rows `sep`, with maximum `top`, are so
/// much smaller on the other rows that it could be a direction that is not 0 there, but too small
/// to tell from rounding.
fn hides_direction(abs: &dyn Absorber, d: &GlmData, sep: &[bool], basis: &[(Vec<f64>, Vec<f64>)], part: &[f64], top: f64) -> bool {
    let k = d.k;
    // Largest contribution of each regressor to the rows held, and to those separated.
    let (mut held, mut own) = (vec![0.0f64; k], vec![0.0f64; k]);
    for (row, &s) in d.x.chunks_exact(k.max(1)).zip(sep) {
        let to = if s { &mut own } else { &mut held };
        to.iter_mut().zip(row).for_each(|(t, x)| *t = t.max(x.abs()));
    }
    let mut most = 0.0f64;
    for j in 0..k {
        let b = basis.iter().zip(part).map(|((_, t), c)| c * t[j]).sum::<f64>().abs();
        // Regressors that do not matter, and values of 1e-15 of the largest: zeros that were computed.
        if b * own[j] > CERT_APART * top && held[j] > 1e-15 * own[j] {
            most = most.max(b * held[j]);
        }
    }
    (most > 0.0 && most < CERT_APART * top) || abs.slopes_stand_out(sep, 1.0 / CERT_APART)
}

/// Smallest weight (on the scale of y / sd(y)) in [`judge_fit`]'s step.
const JUDGE_MIN_MU: f64 = 1e-8;

/// Relative weight below which a zero row has vanished next to the other rows of its levels
/// ([`vanishing`]): for a fit of the intercept-only Newton solver in which no zero row fell, and for any
/// other one (slopes make a level's block far more sensitive).
pub(crate) const VANISHED_NEWTON: f64 = 1e-4;
pub(crate) const VANISHED: f64 = 1e-3;
/// Relative weight given to the vanished rows by [`judge_fit`]'s second step.
const REVIVED: f64 = 1e-2;
/// Smallest fall in that step that makes a row a candidate.
const MOVES: f64 = 1e-3;

/// What [`judge_fit`] found.
pub(crate) enum Judged {
    /// No observation is separated.
    Free,
    /// Candidates for [`certify_candidates`] (minus their step, 0 for the other rows).
    Candidates(Vec<f64>),
    /// The same, with the verdict on them.
    Settled(Vec<f64>, Certified),
}

/// The zero rows whose weight is below `rel` times that of the heaviest row of each of their
/// levels (`levels`: codes in row order and number of levels, per FE; without FEs, of the sample),
/// with that heaviest weight; empty when there is none.
pub(crate) fn vanishing(d: &GlmData, mu: &[f64], levels: impl FnOnce() -> Vec<(Vec<u32>, usize)>, rel: f64, pool: &Pool) -> Vec<(usize, f64)> {
    let weight = |i: usize| d.tw.as_deref().map_or(mu[i], |t| mu[i] * t[i]);
    let ends = par::map_chunks(pool, d.n, CHUNK, |_, range| {
        range.fold((f64::INFINITY, 0.0f64), |(lo, hi), i| (if d.y[i] == 0.0 { lo.min(weight(i)) } else { lo }, hi.max(weight(i))))
    });
    let (lo, hi) = ends.into_iter().fold((f64::INFINITY, 0.0f64), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if lo >= rel * hi {
        return Vec::new();
    }
    let levels = levels();
    let tops: Vec<Vec<f64>> = levels
        .iter()
        .map(|(codes, g)| {
            let mut top = vec![0.0f64; *g];
            for (i, &c) in codes.iter().enumerate() {
                top[c as usize] = top[c as usize].max(weight(i));
            }
            top
        })
        .collect();
    (0..d.n)
        .filter(|&i| d.y[i] == 0.0)
        .filter_map(|i| {
            let top = levels.iter().zip(&tops).map(|((codes, _), top)| top[codes[i] as usize]).fold(hi, f64::min);
            (weight(i) < rel * top).then_some((i, top))
        })
        .collect()
}

/// Judges a finished fit, whatever solver produced it, by its last step (`last`, minus the change of
/// eta) and, where the solver did not keep it or rows have vanished, by one more weighted step from its `mu`.
///
/// The proof that no observation is separated ([`StepScan`]) holds for any positive weights as long
/// as the working response of the zero rows is -1, so in that extra step means that have already
/// vanished are given a small weight instead of none. In floating point it needs more: the solvers
/// treat a direction as redundant when it carries next to no weight, and a separated row whose weight
/// has vanished then seems to be at rest. If rows have vanished ([`vanishing`]), the step is therefore repeated with
/// weights for them that the solvers can resolve; if a row falls then, only the search for a
/// certificate among all zero rows can tell.
/// Leaves its own weights in the absorber.
#[allow(clippy::too_many_arguments)]
pub(crate) fn judge_fit(
    abs: &mut dyn Absorber,
    d: &GlmData,
    mu: &[f64],
    last: Option<Vec<f64>>,
    levels: impl FnOnce() -> Vec<(Vec<u32>, usize)>,
    inner_maxiter: usize,
    partial_out: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Judged, RfError> {
    let m: Vec<f64> = mu.iter().map(|m| m.max(JUDGE_MIN_MU)).collect();
    let z: Vec<f64> = (0..d.n).map(|i| if d.y[i] == 0.0 { -1.0 } else { (d.y[i] - mu[i]) / m[i] }).collect();
    let mut w: Vec<f64> = match d.tw.as_deref() {
        Some(tw) => m.iter().zip(tw).map(|(m, t)| m * t).collect(),
        None => m,
    };
    // Every zero row is a candidate where a step cannot be worked out.
    let every = || d.y.iter().map(|&y| if y == 0.0 { 1.0 } else { 0.0 }).collect::<Vec<f64>>();
    // The candidates in a step (minus the change of eta), if a zero row falls in it.
    let falling = |fall: Option<Vec<f64>>| -> Option<Vec<f64>> {
        let Some(fall) = fall.filter(|f| f.iter().all(|v| v.is_finite())) else {
            return Some(every());
        };
        let (mut max_zero, mut max_pos) = (f64::NEG_INFINITY, 0.0f64);
        for (&f, &y) in fall.iter().zip(&d.y) {
            if y == 0.0 {
                max_zero = max_zero.max(f);
            } else {
                max_pos = max_pos.max(f.abs());
            }
        }
        if ctx.verbose >= 2 {
            ctx.log(&format!("fixreg: separation judged after the fit: zero rows fall by up to {max_zero:.3e}, the others move by up to {max_pos:.3e}"));
        }
        let floor = (10.0 * max_pos).clamp(1e-5, 0.1);
        (max_zero >= 0.5).then(|| fall.iter().zip(&d.y).map(|(&f, &y)| if y == 0.0 && f > floor { f } else { 0.0 }).collect())
    };
    // That every row was at rest in the last step is enough if none has vanished: such a row can seem to be.
    let gone = vanishing(d, mu, levels, VANISHED, pool);
    let own_step = last.is_none() || !gone.is_empty();
    if let Some(cand) = last.and_then(|fall| falling(Some(fall))) {
        return Ok(Judged::Candidates(cand));
    }
    if own_step {
        if let Some(cand) = falling(weighted_fall(abs, d, &z, &w, inner_maxiter, partial_out, pool, ctx)?) {
            return Ok(Judged::Candidates(cand));
        }
    }
    if gone.is_empty() {
        return Ok(Judged::Free);
    }
    for &(i, top) in &gone {
        w[i] = REVIVED * top;
    }
    let Some(fall) = weighted_fall(abs, d, &z, &w, inner_maxiter, partial_out, pool, ctx)?.filter(|f| f.iter().all(|v| v.is_finite())) else {
        return Ok(Judged::Candidates(every()));
    };
    let worst = fall.iter().zip(&d.y).filter(|&(_, &y)| y == 0.0).map(|(&f, _)| f).fold(f64::NEG_INFINITY, f64::max);
    if ctx.verbose >= 2 {
        ctx.log(&format!("fixreg: {} zero rows have vanished; with more weight for them, zero rows fall by up to {worst:.3e}", gone.len()));
    }
    if worst < 0.5 {
        return Ok(Judged::Free);
    }
    // The rows that fall or have vanished first, from which a certificate is near; then all.
    let mut cand: Vec<f64> = fall.iter().zip(&d.y).map(|(&f, &y)| if y == 0.0 && f > MOVES { f } else { 0.0 }).collect();
    for &(i, _) in &gone {
        cand[i] = cand[i].max(MOVES);
    }
    let first = certify_candidates(abs, d, &cand, Some(mu), inner_maxiter, partial_out, pool, ctx)?;
    if matches!(first, Certified::Separated(..)) {
        return Ok(Judged::Settled(cand, first));
    }
    cand = every();
    Ok(match first.then(certify_candidates(abs, d, &cand, Some(mu), inner_maxiter, partial_out, pool, ctx)?) {
        Certified::Nothing => Judged::Free,
        verdict => Judged::Settled(cand, verdict),
    })
}

/// Minus the fit (FEs and regressors, weights `w`) of the working response `z`: positive where a
/// row falls. `None` when the solver does not get there.
#[allow(clippy::too_many_arguments)]
fn weighted_fall(abs: &mut dyn Absorber, d: &GlmData, z: &[f64], w: &[f64], inner_maxiter: usize, partial_out: bool, pool: &Pool, ctx: &Ctx) -> Result<Option<Vec<f64>>, RfError> {
    let k = d.k;
    let r = 1 + k;
    let mut block = vec![0.0; d.n * r];
    for (i, row) in block.chunks_exact_mut(r).enumerate() {
        row[0] = z[i];
        row[1..].copy_from_slice(&d.x[i * k..(i + 1) * k]);
    }
    if partial_out {
        abs.set_weights(Some(w), pool, ctx)?;
        let opts = SolveOpts { tol: 1e-10, maxiter: inner_maxiter, want_coefs: false };
        if unless_stuck(abs.residualize(&mut block, r, &opts, None, pool, ctx))?.is_none() {
            return Ok(None);
        }
    }
    let xcols: Vec<usize> = (1..r).collect();
    let b = wls::qr_coefs(&block, r, 0, &xcols, Some(w), pool);
    Ok(Some(block.chunks_exact(r).zip(z).map(|(row, z)| row[0] - b.iter().zip(&row[1..]).map(|(b, x)| b * x).sum::<f64>() - z).collect()))
}

/// Weight in [`by_copy`] of rows that a difference may separate, beside the others. With 1e-12, a row whose values
/// are 1e6 times those of all others would still pull at the coefficients.
const COPY_ZEROS: f64 = 1e-26;
/// Rows whose difference is above these shares of the largest are tried as the separated ones, in this order.
const COPY_SHARES: [f64; 3] = [1e-1, 1e-3, 1e-6];
/// Variance inflation factor from which a regressor counts as nearly a combination of others.
pub(crate) const COPY_VIF: f64 = 1e3;
/// Random columns that show how far an error reaches ([`Net::reach`]).
const COPY_PROBES: usize = 4;

/// What a regressor that nearly equals a combination of others has to do with separation ([`by_copy`]).
pub(crate) enum Copy {
    /// The difference separates observations: the certificate.
    Separates(Vec<f64>),
    /// It is not 0 where y > 0, so that no certificate contains it.
    Apart,
    /// It is 0 there. A certificate may contain it along with others, or there is none.
    Open,
}

/// Whether the difference between nearly identical regressors separates observations: what is left of the last of the
/// columns `with` net of the others and the fixed effects, if that is 0 where y > 0 and has one sign on the other rows.
///
/// A first regression, in which the rows with y = 0 have next to no weight, only suggests which are separated. These
/// rows still pull at it, and what that does to a coefficient shows on other rows with y = 0 whose values are large.
/// In a second one the suggested rows have next to no weight and all others their own. Nothing may be left on
/// any of these: only that proves the separation. Nor is a suggested row separated if rounding errors of this size on
/// the others would explain its difference: it then counts as one of them in a further regression.
#[allow(clippy::too_many_arguments)]
pub(crate) fn by_copy(abs: &mut dyn Absorber, d: &GlmData, with: &[usize], inner_maxiter: usize, partial_out: bool, pool: &Pool, ctx: &Ctx) -> Result<Copy, RfError> {
    let mut net = |light: &dyn Fn(usize) -> bool, probes| net_of_others(abs, d, with, light, probes, inner_maxiter, partial_out, pool, ctx);
    let last = with[with.len() - 1];
    let noise = 10.0 * VALUE_NOISE * d.x.iter().skip(last).step_by(d.k).fold(0.0f64, |s, x| s.max(x.abs()));
    let Some(Net { left, .. }) = net(&|i| d.y[i] == 0.0, 0)? else {
        return Ok(Copy::Open);
    };
    let (mut above, mut below, mut rest) = (0.0f64, 0.0f64, 0.0f64);
    for (&left, &y) in left.iter().zip(&d.y) {
        if y > 0.0 {
            rest = rest.max(left.abs());
        } else {
            (above, below) = (above.max(left), below.max(-left));
        }
    }
    let (top, wrong, sign) = if above >= below { (above, below, 1.0) } else { (below, above, -1.0) };
    if rest > noise || top <= noise {
        return Ok(Copy::Apart);
    }
    let mut tried = 0;
    for share in COPY_SHARES {
        let limit = (share * top).max(noise);
        if wrong > limit {
            break;
        }
        let mut apart: Vec<bool> = left.iter().zip(&d.y).map(|(left, &y)| y == 0.0 && sign * left > limit).collect();
        let count = apart.iter().filter(|a| **a).count();
        if count == tried {
            continue;
        }
        tried = count;
        while apart.contains(&true) {
            let Some(Net { left: z, reach }) = net(&|i| apart[i], COPY_PROBES)? else {
                return Ok(Copy::Open);
            };
            if z.iter().zip(&apart).any(|(z, &apart)| !apart && z.abs() > noise) {
                break;
            }
            let clear: Vec<bool> = (0..d.n).map(|i| apart[i] && sign * z[i] > 10.0 * noise * reach[i]).collect();
            if clear == apart {
                return Ok(Copy::Separates(z.iter().zip(&apart).map(|(z, &apart)| if apart { sign * z } else { 0.0 }).collect()));
            }
            apart = clear;
        }
    }
    Ok(Copy::Open)
}

/// The result of [`net_of_others`].
struct Net {
    left: Vec<f64>,
    /// How far an error of 1 on each of the rows with weight 1 may move `left` on the other rows. It is large where these
    /// have values that are much larger than all values with weight 1. It is found with random columns, and 1 without.
    reach: Vec<f64>,
}

/// What is left of the last of the columns `with` net of the others and the fixed effects, in a regression in which the
/// rows `light` have the weight [`COPY_ZEROS`] and all others 1: separation has nothing to do with the user's weights.
/// `None` when the solver does not get there. Leaves its own weights in the absorber.
#[allow(clippy::too_many_arguments)]
fn net_of_others(
    abs: &mut dyn Absorber,
    d: &GlmData,
    with: &[usize],
    light: &dyn Fn(usize) -> bool,
    probes: usize,
    inner_maxiter: usize,
    partial_out: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<Net>, RfError> {
    let last = with.len() - 1;
    let r = with.len() + probes;
    let w: Vec<f64> = (0..d.n).map(|i| if light(i) { COPY_ZEROS } else { 1.0 }).collect();
    let mut rng = SplitMix64::new(64);
    let mut block = par::take_f64_empty(d.n * r)?;
    for (x, &w) in d.x.chunks_exact(d.k).zip(&w) {
        block.extend(with.iter().map(|&j| x[j]));
        let signs = rng.next_u64();
        block.extend((0..probes).map(|p| if w < 1.0 { 0.0 } else { [-1.0, 1.0][(signs >> p & 1) as usize] }));
    }
    let others: Vec<usize> = (0..last).collect();
    if partial_out {
        abs.set_weights(Some(&w), pool, ctx)?;
    }
    let opts = SolveOpts { tol: 1e-10, maxiter: inner_maxiter, want_coefs: false };
    // The second time on what the first has left, as that is so little.
    for _ in 0..2 {
        if partial_out && unless_stuck(abs.residualize(&mut block, r, &opts, None, pool, ctx))?.is_none() {
            return Ok(None);
        }
        for j in last..r {
            let b = wls::qr_coefs(&block, r, j, &others, Some(&w), pool);
            for row in block.chunks_exact_mut(r) {
                row[j] -= b.iter().zip(&*row).map(|(b, x)| b * x).sum::<f64>();
            }
        }
    }
    let reach = block.chunks_exact(r).map(|row| row[last + 1..].iter().fold(1.0f64, |s, p| s.max(p.abs()))).collect();
    Ok(Some(Net { left: block.iter().skip(last).step_by(r).copied().collect(), reach }))
}

/// Rounding of a regressor, relative to its largest value: a difference this small is none.
const VALUE_NOISE: f64 = 1e-14;

/// A certificate of separation that rests on one regressor, alone or with the levels of one fixed effect: all
/// rows with y > 0 have the same value of it, in each level, and no row with y = 0 has a smaller one (or none a
/// larger one). It compares the values themselves, so it also sees separated rows whose values differ by so
/// little from that one that their means would hardly fall during the fit. `codes`: the levels, by the index
/// in `order` of each row; without fixed effects `None`, where that value must be 0 unless there is a `constant`.
pub(crate) fn by_one_regressor(d: &GlmData, codes: &[Option<(&[u32], usize)>], order: &[u32], constant: bool) -> Option<Vec<f64>> {
    let (n, k) = (d.n, d.k);
    for j in 0..k {
        let x = |i: usize| d.x[i * k + j];
        'levels: for levels in codes {
            let level = |i: usize| levels.map_or(0, |(codes, _)| codes[order[i] as usize] as usize);
            // One plus the first row with y > 0 of each level.
            let mut first = vec![0usize; levels.map_or(1, |(_, g)| g)];
            for i in (0..n).filter(|&i| d.y[i] > 0.0) {
                let f = &mut first[level(i)];
                if *f == 0 {
                    *f = i + 1;
                }
                if x(i) != x(*f - 1) || !constant && x(i) != 0.0 {
                    continue 'levels;
                }
            }
            let apart = |i: usize| match first[level(i)] {
                f if f > 0 && d.y[i] == 0.0 => x(i) - x(f - 1),
                _ => 0.0,
            };
            let (mut above, mut below, mut size) = (false, false, 0.0f64);
            for i in 0..n {
                let a = apart(i);
                (above, below, size) = (above || a > 0.0, below || a < 0.0, size.max(x(i).abs()));
                if above && below {
                    continue 'levels;
                }
            }
            let z: Vec<f64> = (0..n).map(|i| apart(i).abs()).map(|a| if a > VALUE_NOISE * size { a } else { 0.0 }).collect();
            if z.iter().any(|&z| z > 0.0) {
                return Some(z);
            }
        }
    }
    None
}

/// The same for the slopes `values` of the fixed effect `t`, of which each level has its own: the rows with y = 0 of
/// the levels whose rows with y > 0 all have one value (0 if the term has no intercept) that is the least or the
/// largest of the level.
pub(crate) fn by_slope(d: &GlmData, t: &Term, values: &[f64], order: &[u32]) -> Option<Vec<f64>> {
    #[derive(Clone)]
    struct Level {
        /// The value where y > 0, if there is one.
        held: Option<f64>,
        open: bool,
        above: bool,
        below: bool,
    }
    let held = (!t.intercept).then_some(0.0);
    let mut levels = vec![Level { held, open: true, above: false, below: false }; t.g];
    let at = |i: usize| (t.codes[order[i] as usize] as usize, values[order[i] as usize]);
    for i in (0..d.n).filter(|&i| d.y[i] > 0.0) {
        let (g, x) = at(i);
        let l = &mut levels[g];
        l.open &= *l.held.get_or_insert(x) == x;
    }
    for i in (0..d.n).filter(|&i| d.y[i] == 0.0) {
        let (g, x) = at(i);
        let l = &mut levels[g];
        if let Some(held) = l.held {
            (l.above, l.below) = (l.above || x > held, l.below || x < held);
        }
    }
    // Over all levels, as what is 0 may have come out as 1e-17 in one of them.
    let size = (0..d.n).fold(0.0f64, |s, i| s.max(at(i).1.abs()));
    let apart = |i: usize| {
        let (g, x) = at(i);
        let l = &levels[g];
        let a = l.held.map_or(0.0, |held| (x - held).abs());
        if d.y[i] == 0.0 && l.open && l.above != l.below && a > VALUE_NOISE * size { a } else { 0.0 }
    };
    let z: Vec<f64> = (0..d.n).map(apart).collect();
    z.iter().any(|&z| z > 0.0).then_some(z)
}

/// For a logit: the rows that slopes without an intercept, `values` of the term `t`, predict perfectly by themselves.
/// In their level, all rows with a value other than 0 have the same outcome, and their values have the same sign.
pub(crate) fn by_lone_slope(d: &GlmData, t: &Term, values: &[f64], order: &[u32]) -> Option<Vec<f64>> {
    let at = |i: usize| (t.codes[order[i] as usize] as usize, values[order[i] as usize]);
    let size = (0..d.n).fold(0.0f64, |s, i| s.max(at(i).1.abs()));
    let apart = |x: f64| x.abs() > VALUE_NOISE * size;
    // Per level the outcomes (0, 1) and the signs (+, -) of these rows.
    let mut seen = vec![[[false; 2]; 2]; t.g];
    for i in 0..d.n {
        let (g, x) = at(i);
        if apart(x) {
            seen[g][0][usize::from(d.y[i] > 0.0)] = true;
            seen[g][1][usize::from(x < 0.0)] = true;
        }
    }
    let one = |[a, b]: [bool; 2]| a != b;
    let z: Vec<f64> = (0..d.n)
        .map(|i| {
            let (g, x) = at(i);
            if apart(x) && one(seen[g][0]) && one(seen[g][1]) { x.abs() } else { 0.0 }
        })
        .collect();
    z.iter().any(|&z| z > 0.0).then_some(z)
}

/// Outcome of [`rule_out`].
pub(crate) enum RuledOut {
    /// No observation is separated (and the regressors have full rank, if that was asked).
    Yes,
    /// The collinearity check must run first.
    NeedCollinear,
    /// Not settled: the fit has to tell.
    Undecided,
}

/// Tries to prove before the fit that no observation is separated ([`try_combinatorial_no_sep_cert`]);
/// with `x_sumsq_defer`, also that no regressor is collinear.
pub(crate) fn rule_out(abs: &mut dyn Absorber, d: &GlmData, x_sumsq_defer: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<RuledOut, RfError> {
    if let Some(fe) = abs.as_fe_solver_mut().filter(|fe| fe.can_rule_out_separation(d.k)) {
        if d.tw.is_none() && try_combinatorial_no_sep_cert(fe.structure(), &d.y, &d.x, d.k, x_sumsq_defer, pool, ctx)? {
            if fe.weights().is_some() {
                abs.set_weights(None, pool, ctx)?;
            }
            return Ok(RuledOut::Yes);
        }
    }
    Ok(if x_sumsq_defer.is_some() { RuledOut::NeedCollinear } else { RuledOut::Undecided })
}

/// Minimum squared diagonal pivot of `D^{-1/2} G D^{-1/2}` via Cholesky (`0.0` if non-SPD or non-finite),
/// where `D = diag(scale)` (`scale[j] > 0`).
fn scaled_chol_min_diag_sq(g: &[f64], k: usize, scale: &[f64]) -> f64 {
    if k == 0 {
        return f64::INFINITY;
    }
    let mut inv_sd = [0.0f64; 32];
    if k > inv_sd.len() {
        return 0.0;
    }
    for j in 0..k {
        let s = scale[j];
        let d = g[j * k + j];
        if !(s.is_finite() && s > 0.0 && d.is_finite() && d > 0.0) {
            return 0.0;
        }
        inv_sd[j] = 1.0 / s.sqrt();
    }
    let mut l = [0.0f64; 32 * 32];
    let mut min_d = f64::INFINITY;
    for i in 0..k {
        for j in 0..i {
            let mut sum = g[i * k + j] * inv_sd[i] * inv_sd[j];
            for t in 0..j {
                sum -= l[i * k + t] * l[j * k + t];
            }
            l[i * k + j] = sum / l[j * k + j];
        }
        let mut diag = g[i * k + i] * inv_sd[i] * inv_sd[i];
        for t in 0..i {
            diag -= l[i * k + t] * l[i * k + t];
        }
        if !(diag.is_finite() && diag > 0.0) {
            return 0.0;
        }
        min_d = min_d.min(diag);
        l[i * k + i] = diag.sqrt();
    }
    min_d
}

/// Minimum squared Cholesky pivot of the correlation-normalized symmetric matrix `D^{-1/2} M D^{-1/2}`.
fn corr_chol_min_diag_sq(m: &[f64], dim: usize) -> f64 {
    if dim == 0 {
        return f64::INFINITY;
    }
    let mut diag = [0.0f64; 32];
    if dim > diag.len() {
        return 0.0;
    }
    for i in 0..dim {
        let d = m[i * dim + i];
        if !(d.is_finite() && d > 0.0) {
            return 0.0;
        }
        diag[i] = d;
    }
    scaled_chol_min_diag_sq(m, dim, &diag[..dim])
}

/// Deterministic cyclic Jacobi symmetric eigensolver for small matrices (`n <= 16`).
/// Returns `(eigenvalues, eigenvectors_col_major)` where column `j` (`vec[i * n + j]`) is unit-norm.
fn jacobi_sym_eig(mat: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = mat.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..64 {
        let mut off_max = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off_max = off_max.max(a[p * n + q].abs());
            }
        }
        if off_max <= 1e-15 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-16 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[r * n + p] = np;
                        a[p * n + r] = np;
                        a[r * n + q] = nq;
                        a[q * n + r] = nq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

/// Computes the exact Schur complement `G_lb = M_bb - M_yb^T M_yy^{-1} M_yb` of a symmetric PSD
/// `(dim_y + k) x (dim_y + k)` matrix `m`. Returns `None` if `M_yy` is not strictly SPD.
fn schur_complement_bb(m: &[f64], dim_y: usize, k: usize) -> Option<Vec<f64>> {
    let dim = dim_y + k;
    let mut ly = vec![0.0f64; dim_y * dim_y];
    for i in 0..dim_y {
        for j in 0..i {
            let mut sum = m[i * dim + j];
            for t in 0..j {
                sum -= ly[i * dim_y + t] * ly[j * dim_y + t];
            }
            ly[i * dim_y + j] = sum / ly[j * dim_y + j];
        }
        let mut diag = m[i * dim + i];
        for t in 0..i {
            diag -= ly[i * dim_y + t] * ly[i * dim_y + t];
        }
        if !(diag.is_finite() && diag > 1e-12 * m[i * dim + i].max(1.0)) {
            return None;
        }
        ly[i * dim_y + i] = diag.sqrt();
    }
    // Solve `L_y W = M_yb` (`dim_y x k`), then `G_lb = M_bb - W^T W`.
    let mut w = vec![0.0f64; dim_y * k];
    for c in 0..k {
        for i in 0..dim_y {
            let mut sum = m[i * dim + (dim_y + c)];
            for t in 0..i {
                sum -= ly[i * dim_y + t] * w[t * k + c];
            }
            w[i * k + c] = sum / ly[i * dim_y + i];
        }
    }
    let mut g = vec![0.0f64; k * k];
    for a in 0..k {
        for b in a..k {
            let mut v = m[(dim_y + a) * dim + (dim_y + b)];
            for i in 0..dim_y {
                v -= w[i * k + a] * w[i * k + b];
            }
            g[a * k + b] = v;
            g[b * k + a] = v;
        }
    }
    Some(g)
}

/// Exact combinatorial certificate for zero Poisson separation (`ker([X_P, D_P]) = ker([X, D])`)
/// and (when `x_sumsq_defer.is_some()`) unconditional full column rank (`G_lb <= X^T M_D X`).
///
/// Soundness: if this returns `true`, it is mathematically proven that:
/// 1. Every `(b, d_1, d_2, d_3)` vanishing on `P = {i : y_i > 0}` vanishes identically on all
///    `B = {i : y_i = 0}` (so zero observations are separated), and `|B| > 0`;
/// 2. When `x_sumsq_defer = Some(xs)` and `k > 0`, an exact Loewner lower bound `G_lb <= X^T M_D X`
///    satisfies `min_i L_lb[i,i]^2 / xs[i] > 2e-5` (>= 20x above `ols::collinear_tol` and
///    >= 2e7x above `INVSYM_TOL`), guaranteeing zero absorbed/collinear regressors.
///
/// Whenever any guard or check is uncertain, returns `false` so that the fit itself has to tell.
/// Completely thread-count invariant (all parallel reductions use fixed partitions / fixed slices).
#[inline(always)]
fn find_w(mut a: usize, dim: usize, parent: &mut [i32], phi: &mut [f64], path_buf: &mut Vec<usize>) -> usize {
    path_buf.clear();
    while parent[a] as usize != a {
        path_buf.push(a);
        a = parent[a] as usize;
    }
    let root = a;
    let mut acc = [0.0f64; 32];
    for &node in path_buf.iter().rev() {
        let p_off = node * dim;
        for d in 0..dim {
            acc[d] += phi[p_off + d];
            phi[p_off + d] = acc[d];
        }
        parent[node] = root as i32;
    }
    root
}

/// AVX2 Regime-2 strided seeding pass for `all_id10 && use_c16` (`ks == 10`, `dim_y == 9`):
/// computes the 10-bit `y > 0` mask via AVX2 `vcmppd` + `vmovmskpd` (eliminating branch
/// mispredictions), iterates only set bits `> ta`, and streams `y`/`c1_u16`/`seg_anchor_c`
/// 8 stride steps ahead. Bit-for-bit identical to the scalar strided loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn reg2_seed_id10_c16_avx2(
    g1: usize,
    nl: usize,
    stride: usize,
    dim_y: usize,
    target_cyc_y: usize,
    y: &[f64],
    c1_u16_slice: &[u16],
    seg_anchor_c: &[u32],
    parent: &mut [i32],
    size: &mut [u32],
    phi: &mut [f64],
    path_buf: &mut Vec<usize>,
    m_cyc: &mut [f64],
    f_seen: &mut usize,
    f_unions: &mut usize,
    n_cyc: &mut usize,
) {
    use std::arch::x86_64::*;

    assert!(y.len() >= g1 * 10 && c1_u16_slice.len() >= g1 * 10 && seg_anchor_c.len() >= g1);
    let y_ptr = y.as_ptr();
    let c1_ptr = c1_u16_slice.as_ptr();
    let anc_ptr = seg_anchor_c.as_ptr();
    let mut v_edge = [0.0f64; 16];
    let mut w_cyc = [0.0f64; 16];
    // SAFETY: bounds verified by assert above and AVX2 verified by caller.
    unsafe {
        let z4 = _mm256_setzero_pd();
        let z2 = _mm_setzero_pd();
        let mut s_seed = 0usize;
        while s_seed < g1 {
            let pf_s = s_seed + 8 * stride;
            if pf_s < g1 {
                let pf_c = pf_s * 10;
                let yp_pf = y_ptr.add(pf_c);
                _mm_prefetch(yp_pf as *const i8, _MM_HINT_NTA);
                _mm_prefetch(yp_pf.add(8) as *const i8, _MM_HINT_NTA);
                _mm_prefetch(c1_ptr.add(pf_c) as *const i8, _MM_HINT_T0);
                _mm_prefetch(anc_ptr.add(pf_s) as *const i8, _MM_HINT_T0);
            }
            let c0 = s_seed * 10;
            let ca = *anc_ptr.add(s_seed) as usize;
            let ta = ca - c0;
            let fa = *c1_ptr.add(ca) as usize;
            if parent[fa] < 0 {
                parent[fa] = fa as i32;
                size[fa] = 1;
                *f_seen += 1;
            }
            let yp = y_ptr.add(c0);
            let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(yp), z4)) as u32;
            let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(_mm256_loadu_pd(yp.add(4)), z4)) as u32;
            let m2 = _mm_movemask_pd(_mm_cmp_pd::<_CMP_GT_OQ>(_mm_loadu_pd(yp.add(8)), z2)) as u32;
            let pos_mask = m0 | (m1 << 4) | (m2 << 8);
            let mut rem_mask = pos_mask & !((1u32 << (ta + 1)) - 1);
            while rem_mask != 0 {
                let tb = rem_mask.trailing_zeros() as usize;
                rem_mask &= rem_mask - 1;
                let fb = *c1_ptr.add(c0 + tb) as usize;
                if parent[fb] < 0 {
                    parent[fb] = fb as i32;
                    size[fb] = 1;
                    *f_seen += 1;
                }
                if *n_cyc >= target_cyc_y && parent[fa] == parent[fb] {
                    continue;
                }
                let ra = find_w(fa, dim_y, parent, phi, path_buf);
                let rb = find_w(fb, dim_y, parent, phi, path_buf);
                if ra != rb {
                    for d in 0..dim_y {
                        v_edge[d] = 0.0;
                    }
                    if tb > 0 {
                        v_edge[tb - 1] += 1.0;
                    }
                    if ta > 0 {
                        v_edge[ta - 1] -= 1.0;
                    }
                    let pa_off = fa * dim_y;
                    let pb_off = fb * dim_y;
                    *f_unions += 1;
                    if size[ra] < size[rb] {
                        parent[ra] = rb as i32;
                        size[rb] += size[ra];
                        let r_off = ra * dim_y;
                        for d in 0..dim_y {
                            phi[r_off + d] = phi[pb_off + d] - phi[pa_off + d] - v_edge[d];
                        }
                    } else {
                        parent[rb] = ra as i32;
                        size[ra] += size[rb];
                        let r_off = rb * dim_y;
                        for d in 0..dim_y {
                            phi[r_off + d] = v_edge[d] + phi[pa_off + d] - phi[pb_off + d];
                        }
                    }
                } else if *n_cyc < target_cyc_y {
                    let pa_off = fa * dim_y;
                    let pb_off = fb * dim_y;
                    for d in 0..dim_y {
                        w_cyc[d] = phi[pa_off + d] - phi[pb_off + d];
                    }
                    if tb > 0 {
                        w_cyc[tb - 1] += 1.0;
                    }
                    if ta > 0 {
                        w_cyc[ta - 1] -= 1.0;
                    }
                    let mut sq = 0.0f64;
                    for d in 0..dim_y {
                        sq += w_cyc[d] * w_cyc[d];
                    }
                    if sq > 0.0 {
                        let inv_sq = 1.0 / sq;
                        for a in 0..dim_y {
                            let wa = w_cyc[a] * inv_sq;
                            for b in a..dim_y {
                                m_cyc[a * dim_y + b] += wa * w_cyc[b];
                            }
                        }
                        *n_cyc += 1;
                    }
                }
            }
            if *f_seen == nl && *f_unions == nl - 1 && *n_cyc >= target_cyc_y {
                break;
            }
            s_seed += stride;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn stage1a_scan_id10_avx2(y_ptr: *const f64, anc_ptr: *mut u32, s0: usize, n_segs: usize) -> (bool, usize) {
    use std::arch::x86_64::*;

    // SAFETY: caller guarantees `y_ptr` covers `(s0 + n_segs) * 10` f64s and `anc_ptr` covers `n_segs` u32s.
    unsafe {
        let vzero4 = _mm256_setzero_pd();
        let vzero2 = _mm_setzero_pd();
        let vinf4 = _mm256_set1_pd(f64::INFINITY);
        let vinf2 = _mm_set1_pd(f64::INFINITY);
        let mut n_bnd = 0usize;
        let mut c0 = s0 * 10;
        let mut yp = y_ptr.add(c0);
        for off_s in 0..n_segs {
            if off_s + 5 <= n_segs {
                _mm_prefetch(yp.add(40) as *const i8, _MM_HINT_NTA);
                _mm_prefetch(yp.add(48) as *const i8, _MM_HINT_NTA);
            }
            let v0 = _mm256_loadu_pd(yp);
            let v1 = _mm256_loadu_pd(yp.add(4));
            let v2 = _mm_loadu_pd(yp.add(8));
            let ok0 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v0, vzero4), _mm256_cmp_pd::<_CMP_LT_OQ>(v0, vinf4));
            let ok1 = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v1, vzero4), _mm256_cmp_pd::<_CMP_LT_OQ>(v1, vinf4));
            let ok01 = _mm256_and_pd(ok0, ok1);
            let ok2 = _mm_and_pd(_mm_cmp_pd::<_CMP_GE_OQ>(v2, vzero2), _mm_cmp_pd::<_CMP_LT_OQ>(v2, vinf2));
            let m0 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(v0, vzero4)) as u32;
            let m1 = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(v1, vzero4)) as u32;
            let m2 = _mm_movemask_pd(_mm_cmp_pd::<_CMP_GT_OQ>(v2, vzero2)) as u32;
            let pos_mask = m0 | (m1 << 4) | (m2 << 8);
            if _mm256_movemask_pd(ok01) != 0xF || _mm_movemask_pd(ok2) != 0x3 || pos_mask == 0 {
                return (false, 0);
            }
            n_bnd += 10 - pos_mask.count_ones() as usize;
            *anc_ptr.add(off_s) = (c0 + pos_mask.trailing_zeros() as usize) as u32;
            c0 += 10;
            yp = yp.add(10);
        }
        (true, n_bnd)
    }
}

#[allow(clippy::too_many_arguments)]
fn try_combinatorial_no_sep_cert(
    st: &Structure,
    y: &[f64],
    x: &[f64],
    k: usize,
    x_sumsq_defer: Option<&[f64]>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<bool, RfError> {
    ctx.check()?;
    let t_start = Instant::now();
    if st.fe1.is_none() || st.cell_obs_off.is_some() || st.nb != 2 || st.blocks.len() != 2 || k > 12 {
        return Ok(false);
    }
    let ks = st.blocks[0].g;
    let nl = st.blocks[1].g;
    let g1 = st.g1;
    let n = st.n;
    if !(2..=16).contains(&ks) || nl < 2 || nl >= (1 << 24) || g1 < 64 || st.m != ks + nl || y.len() < n || x.len() < n * k {
        return Ok(false);
    }
    if let Some(xs) = x_sumsq_defer {
        if xs.len() != k || !xs.iter().all(|&v| v.is_finite() && v > 0.0) {
            return Ok(false);
        }
    }

    // Prefer packed_nb2 when already available (zero expansion of `cell_codes_lazy`), else fall back to `cell_codes()`.
    let packed = st.packed_nb2(pool);
    let (pk_slice, pk_shift, pk_mask, cc_slice): (&[u32], u8, u32, &[u32]) = match packed {
        Some((pk, sh)) if (ks <= (1usize << sh)) => (pk, sh, (1u32 << sh) - 1, &[]),
        _ => (&[], 0, 0, st.cell_codes()),
    };
    let use_pk = !pk_slice.is_empty();
    let all_id10 = st.all_id10_nb2();
    let probe_f = |c: usize| -> usize {
        if use_pk {
            (pk_slice[c] >> pk_shift) as usize
        } else {
            cc_slice[c * 2 + 1] as usize
        }
    };

    // Stage 0: O(1) 512-segment locality probe (deterministic, zero allocation) to detect banded/local
    // firm graphs (e.g. `fx_difficult`) where direct-indexed disjoint 4-cycles certify `b = 0` immediately.
    let seg_off = &st.seg_off;
    let parts = &st.parts;
    let np = st.nparts();
    if np == 0 {
        return Ok(false);
    }
    let is_local_graph = if k > 0 {
        let stride = (g1 / 512).max(1);
        let mut sampled_pairs = 0usize;
        let mut local_hits = 0usize;
        let mut s_probe = 0usize;
        while s_probe < g1 && sampled_pairs < 512 {
            let c0 = seg_off[s_probe] as usize;
            let c1 = seg_off[s_probe + 1] as usize;
            let mut ca = usize::MAX;
            for c in c0..c1 {
                if y[c] > 0.0 {
                    if ca == usize::MAX {
                        ca = c;
                    } else {
                        let fa = probe_f(ca);
                        let fb = probe_f(c);
                        sampled_pairs += 1;
                        if fa.abs_diff(fb) <= 32 {
                            local_hits += 1;
                        }
                        break;
                    }
                }
            }
            s_probe += stride;
        }
        sampled_pairs >= 16 && local_hits * 4 >= sampled_pairs
    } else {
        false
    };

    // Stage 1a: pure streaming parallel `y`-scan per fixed `st.parts` partition (zero hash tables,
    // zero `cell_tf` lookups): validate all `y >= 0` finite, count boundary rows, record first `P`
    // anchor `seg_anchor_c[s]` per segment, and (only if deferred sumsq not supplied) sum `x^2`.
    let mut seg_anchor_c = vec![0u32; g1];
    #[derive(Copy, Clone)]
    struct SyncMutU32(*mut u32);
    // SAFETY: partitions `parts[p]..parts[p+1]` are strictly disjoint across `p in 0..np`.
    unsafe impl Send for SyncMutU32 {}
    unsafe impl Sync for SyncMutU32 {}
    impl SyncMutU32 {
        #[inline]
        fn ptr(self) -> *mut u32 {
            self.0
        }
    }
    let anc_base = SyncMutU32(seg_anchor_c.as_mut_ptr());
    let need_xs = k > 0 && x_sumsq_defer.is_none();
    #[cfg(target_arch = "x86_64")]
    let use_avx2_s1a = par::has_avx2_fma();

    let run_stage1_part = |p: usize| -> (bool, usize, Vec<f64>) {
        let s0 = parts[p] as usize;
        let s1 = parts[p + 1] as usize;
        // SAFETY: `s0..s1` is disjoint across `p in 0..np` and within `0..g1`.
        let anc = unsafe { std::slice::from_raw_parts_mut(anc_base.ptr().add(s0), s1 - s0) };
        let mut n_bnd = 0usize;
        let mut xs_loc = if need_xs { vec![0.0f64; k] } else { Vec::new() };
        if all_id10 && !need_xs {
            #[cfg(target_arch = "x86_64")]
            if use_avx2_s1a {
                assert!(s1 * 10 <= y.len());
                // SAFETY: `s1 * 10 <= y.len()`, `anc.len() == s1 - s0`, and AVX2+FMA verified.
                let (ok, nb) = unsafe { stage1a_scan_id10_avx2(y.as_ptr(), anc.as_mut_ptr(), s0, s1 - s0) };
                return (ok, nb, xs_loc);
            }
            for (off_s, slot) in anc.iter_mut().enumerate() {
                let c0 = (s0 + off_s) * 10;
                let ys = &y[c0..c0 + 10];
                let mut ca_off = 10usize;
                let mut bad = false;
                for (i, &yv) in ys.iter().enumerate() {
                    bad |= !(yv >= 0.0 && yv.is_finite());
                    if yv == 0.0 {
                        n_bnd += 1;
                    } else if ca_off == 10 {
                        ca_off = i;
                    }
                }
                if bad || ca_off == 10 {
                    return (false, 0, Vec::new());
                }
                *slot = (c0 + ca_off) as u32;
            }
            return (true, n_bnd, xs_loc);
        }
        for (off_s, slot) in anc.iter_mut().enumerate() {
            let s = s0 + off_s;
            let c0 = seg_off[s] as usize;
            let c1 = seg_off[s + 1] as usize;
            let mut ca = usize::MAX;
            for c in c0..c1 {
                let yv = y[c];
                if !yv.is_finite() || yv < 0.0 {
                    return (false, 0, Vec::new());
                }
                if need_xs {
                    let xr = &x[c * k..(c + 1) * k];
                    for j in 0..k {
                        xs_loc[j] += xr[j] * xr[j];
                    }
                }
                if yv == 0.0 {
                    n_bnd += 1;
                } else if ca == usize::MAX {
                    ca = c;
                }
            }
            if ca == usize::MAX {
                return (false, 0, Vec::new());
            }
            *slot = ca as u32;
        }
        (true, n_bnd, xs_loc)
    };

    let s1_parts: Vec<(bool, usize, Vec<f64>)> = if np <= 1 || pool.threads() <= 1 {
        (0..np).map(run_stage1_part).collect()
    } else {
        par::par_map_strided(pool, np, run_stage1_part)
    };
    let mut tot_bnd = 0usize;
    let mut xs_computed = if need_xs { vec![0.0f64; k] } else { Vec::new() };
    for (ok, nb_p, xsp) in s1_parts {
        if !ok {
            return Ok(false);
        }
        tot_bnd += nb_p;
        if need_xs {
            for j in 0..k {
                xs_computed[j] += xsp[j];
            }
        }
    }
    if tot_bnd == 0 {
        return Ok(false);
    }
    let xs_ref: &[f64] = match x_sumsq_defer {
        Some(xs) => xs,
        None => &xs_computed,
    };
    if k > 0 && !xs_ref.iter().all(|&v| v.is_finite() && v > 0.0) {
        return Ok(false);
    }

    // Warm compact 16-bit FE2 codes (`20 MB` vs `40 MB` packed `u32`) right after Stage 1a's NTA
    // `y` scan so Stages 1b/2/3, `seg_contig10_bits`, and subsequent Sinkhorn passes read `c1_u16` hot in L3.
    let c1_u16_slice: &[u16] = if all_id10 { st.c1_id10_u16(pool).unwrap_or(&[]) } else { &[] };
    let use_c16 = !c1_u16_slice.is_empty();
    let cell_tf = |c: usize| -> (usize, usize) {
        if use_c16 {
            (c % 10, c1_u16_slice[c] as usize)
        } else if use_pk {
            let p = pk_slice[c];
            ((p & pk_mask) as usize, (p >> pk_shift) as usize)
        } else {
            (cc_slice[c * 2] as usize, cc_slice[c * 2 + 1] as usize)
        }
    };
    let seg_r0 = |s: usize| -> usize {
        if use_c16 {
            c1_u16_slice[s * 10] as usize
        } else {
            (pk_slice[s * 10] >> 8) as usize
        }
    };

    // Stage 1b: ONLY on local/banded graphs (`is_local_graph`), collect strictly observation-disjoint
    // 4-cycles over `r_h` fixed slices using direct `fa`-indexing (zero hashing, early-stop per slice)
    // to prove `b = 0` and full column rank directly.
    const LOEWNER_COL_MARGIN: f64 = 2e-5; // >= 20x above `ols::collinear_tol <= 1e-6`, >= 2e7x above `INVSYM_TOL`
    let (b_zero_proven, mut collinear_proven) = if k == 0 {
        (true, true)
    } else if !is_local_graph {
        (false, x_sumsq_defer.is_none())
    } else {
        let r_h = (g1 / 8192).clamp(1, 8);
        let target_4cyc_sl = ((n / 500).clamp(512, 32_768) / r_h).max(128);
        let direct_idx = nl <= 262_144;
        let run_local_slice_direct = |sl: usize, slot: &mut [(u32, u32, u32)]| -> Vec<f64> {
            let s_lo = g1 * sl / r_h;
            let s_hi = g1 * (sl + 1) / r_h;
            let epoch = (sl + 1) as u32;
            let epoch_hi = epoch << 16;
            let mut h_loc = vec![0.0f64; k * k];
            let mut d4 = [0.0f64; 12];
            let mut n_4cyc = 0usize;
            for s in s_lo..s_hi {
                let ca = seg_anchor_c[s] as usize;
                let c1 = seg_off[s + 1] as usize;
                let mut cb = usize::MAX;
                for c in (ca + 1)..c1 {
                    if y[c] > 0.0 {
                        cb = c;
                        break;
                    }
                }
                if cb == usize::MAX {
                    continue;
                }
                let (mut ta, mut fa) = cell_tf(ca);
                let (mut tb, mut fb) = cell_tf(cb);
                let (mut ea, mut eb) = (ca, cb);
                if fa > fb || (fa == fb && ta > tb) {
                    std::mem::swap(&mut fa, &mut fb);
                    std::mem::swap(&mut ta, &mut tb);
                    std::mem::swap(&mut ea, &mut eb);
                }
                let df = fb - fa;
                if df > 31 {
                    continue;
                }
                let key = epoch_hi | ((df as u32) << 8) | ((ta as u32) << 4) | (tb as u32);
                let ent = slot[fa];
                if ent.0 == key {
                    slot[fa].0 = 0; // Consume immediately so 4-cycles stay strictly observation-disjoint.
                    let ea2 = ent.1 as usize;
                    let eb2 = ent.2 as usize;
                    for j in 0..k {
                        d4[j] = (x[eb * k + j] - x[ea * k + j]) - (x[eb2 * k + j] - x[ea2 * k + j]);
                    }
                    for a in 0..k {
                        let da = d4[a];
                        for b in a..k {
                            h_loc[a * k + b] += da * d4[b];
                        }
                    }
                    n_4cyc += 1;
                    if n_4cyc >= target_4cyc_sl {
                        break;
                    }
                } else {
                    slot[fa] = (key, ea as u32, eb as u32);
                }
            }
            h_loc
        };
        let run_local_slice_hash = |sl: usize| -> Vec<f64> {
            const HT_SIZE: usize = 32768;
            const HT_MASK: usize = HT_SIZE - 1;
            const HT_EMPTY: u64 = u64::MAX;
            let s_lo = g1 * sl / r_h;
            let s_hi = g1 * (sl + 1) / r_h;
            let mut ht = vec![(HT_EMPTY, 0u32, 0u32); HT_SIZE];
            let mut h_loc = vec![0.0f64; k * k];
            let mut d4 = [0.0f64; 12];
            let mut n_4cyc = 0usize;
            for s in s_lo..s_hi {
                let ca = seg_anchor_c[s] as usize;
                let c1 = seg_off[s + 1] as usize;
                let mut cb = usize::MAX;
                for c in (ca + 1)..c1 {
                    if y[c] > 0.0 {
                        cb = c;
                        break;
                    }
                }
                if cb == usize::MAX {
                    continue;
                }
                let (mut ta, mut fa) = cell_tf(ca);
                let (mut tb, mut fb) = cell_tf(cb);
                let (mut ea, mut eb) = (ca, cb);
                if fa > fb || (fa == fb && ta > tb) {
                    std::mem::swap(&mut fa, &mut fb);
                    std::mem::swap(&mut ta, &mut tb);
                    std::mem::swap(&mut ea, &mut eb);
                }
                let key = ((fa as u64) << 32) | ((fb as u64) << 8) | ((ta as u64) << 4) | (tb as u64);
                let h0 = ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 49) as usize & HT_MASK;
                let mut empty_idx = usize::MAX;
                let mut matched = false;
                for probe in 0..4 {
                    let idx = (h0 + probe) & HT_MASK;
                    let ent = ht[idx];
                    if ent.0 == key {
                        ht[idx].0 = HT_EMPTY;
                        let ea2 = ent.1 as usize;
                        let eb2 = ent.2 as usize;
                        for j in 0..k {
                            d4[j] = (x[eb * k + j] - x[ea * k + j]) - (x[eb2 * k + j] - x[ea2 * k + j]);
                        }
                        for a in 0..k {
                            let da = d4[a];
                            for b in a..k {
                                h_loc[a * k + b] += da * d4[b];
                            }
                        }
                        n_4cyc += 1;
                        matched = true;
                        break;
                    } else if ent.0 == HT_EMPTY && empty_idx == usize::MAX {
                        empty_idx = idx;
                    }
                }
                if matched {
                    if n_4cyc >= target_4cyc_sl {
                        break;
                    }
                } else if empty_idx != usize::MAX {
                    ht[empty_idx] = (key, ea as u32, eb as u32);
                }
            }
            h_loc
        };

        let h_parts: Vec<Vec<f64>> = if direct_idx {
            if r_h <= 1 || pool.threads() <= 1 {
                let mut slot = vec![(0u32, 0u32, 0u32); nl];
                (0..r_h).map(|sl| run_local_slice_direct(sl, &mut slot)).collect()
            } else {
                par::par_map_strided(pool, r_h, |sl| {
                    let mut slot = vec![(0u32, 0u32, 0u32); nl];
                    run_local_slice_direct(sl, &mut slot)
                })
            }
        } else if r_h <= 1 || pool.threads() <= 1 {
            (0..r_h).map(run_local_slice_hash).collect()
        } else {
            par::par_map_strided(pool, r_h, run_local_slice_hash)
        };
        let mut h4 = vec![0.0f64; k * k];
        for hp in h_parts {
            for a in 0..k {
                for b in a..k {
                    h4[a * k + b] += hp[a * k + b];
                }
            }
        }
        for a in 0..k {
            h4[a * k + a] *= 0.25;
            for b in (a + 1)..k {
                let v = 0.25 * h4[a * k + b];
                h4[a * k + b] = v;
                h4[b * k + a] = v;
            }
        }
        let ok = scaled_chol_min_diag_sq(&h4, k, xs_ref) > LOEWNER_COL_MARGIN;
        (ok, ok || x_sumsq_defer.is_none())
    };

    // Stage 2: weighted spanning forest on `G_P` (`0..nl`) + cycle Gram `M_cyc`, split cleanly into:
    // - Regime 1 (`!b_zero_proven`, e.g. random firms): stop weighted `phi` DSU as soon as `M_cyc` is
    //   full rank (~2048 cycles), drop `phi`, and finish `G_P` connectivity with L1-resident `in_giant`
    //   parallel chunk scanning;
    // - Regime 2 (`b_zero_proven`, e.g. banded/APC firms): exact unit-normalized integer `M_yy` with
    //   fast post-8000-cycle skip and parallel `P`-witness nullspace refinement so rare boundary-bounce
    //   edges (e.g. `fx_difficult`) separate true parity nullspaces from almost-null linear trends.
    let dim_y = ks - 1;
    let dim = if b_zero_proven { dim_y } else { dim_y + k };
    let mut parent = vec![-1i32; nl];
    let mut size = vec![0u32; nl];
    let mut phi = vec![0.0f64; nl * dim];
    let mut path_buf: Vec<usize> = Vec::with_capacity(64);
    let mut m_cyc = vec![0.0f64; dim * dim];
    let mut f_seen = 0usize;
    let mut f_unions = 0usize;
    let mut n_cyc = 0usize;
    let mut v_edge = [0.0f64; 32];
    let mut w_cyc = [0.0f64; 32];

    let find_plain = |mut a: usize, parent: &mut [i32]| -> usize {
        while parent[a] as usize != a {
            let p = parent[a] as usize;
            let gp = parent[p] as usize;
            parent[a] = gp as i32;
            a = gp;
        }
        a
    };
    let check_m_full_rank = |m_upper: &[f64], d: usize, check_x: bool, tol: f64| -> bool {
        let diag_ok = (0..dim_y).all(|i| m_upper[i * d + i] > 0.0)
            && (!check_x || (0..k).all(|j| m_upper[(dim_y + j) * d + (dim_y + j)] > 1e-8 * xs_ref[j]));
        if !diag_ok {
            return false;
        }
        let mut m_sym = vec![0.0f64; d * d];
        for a in 0..d {
            m_sym[a * d + a] = m_upper[a * d + a];
            for b in (a + 1)..d {
                let v = m_upper[a * d + b];
                m_sym[a * d + b] = v;
                m_sym[b * d + a] = v;
            }
        }
        corr_chol_min_diag_sq(&m_sym, d) > tol
    };

    let mut d_null_logged = 0usize;
    if !b_zero_proven {
        // Regime 1: require full-rank `M_cyc` (`dim_y + k`), then drop `phi` and finish connectivity.
        let mut m_full_rank = false;
        let mut s_after_m = g1;
        let mut next_chk = 256usize;
        for s in 0..g1 {
            let c1 = seg_off[s + 1] as usize;
            let ca = seg_anchor_c[s] as usize;
            let (ta, fa) = cell_tf(ca);
            if parent[fa] < 0 {
                parent[fa] = fa as i32;
                size[fa] = 1;
                f_seen += 1;
            }
            for c in (ca + 1)..c1 {
                if y[c] <= 0.0 {
                    continue;
                }
                let (tb, fb) = cell_tf(c);
                if parent[fb] < 0 {
                    parent[fb] = fb as i32;
                    size[fb] = 1;
                    f_seen += 1;
                }
                let ra = find_w(fa, dim, &mut parent, &mut phi, &mut path_buf);
                let rb = find_w(fb, dim, &mut parent, &mut phi, &mut path_buf);
                for d in 0..dim_y {
                    v_edge[d] = 0.0;
                }
                if tb > 0 {
                    v_edge[tb - 1] += 1.0;
                }
                if ta > 0 {
                    v_edge[ta - 1] -= 1.0;
                }
                for j in 0..k {
                    v_edge[dim_y + j] = x[c * k + j] - x[ca * k + j];
                }
                let pa_off = fa * dim;
                let pb_off = fb * dim;
                if ra != rb {
                    f_unions += 1;
                    if size[ra] < size[rb] {
                        parent[ra] = rb as i32;
                        size[rb] += size[ra];
                        let r_off = ra * dim;
                        for d in 0..dim {
                            phi[r_off + d] = phi[pb_off + d] - phi[pa_off + d] - v_edge[d];
                        }
                    } else {
                        parent[rb] = ra as i32;
                        size[ra] += size[rb];
                        let r_off = rb * dim;
                        for d in 0..dim {
                            phi[r_off + d] = v_edge[d] + phi[pa_off + d] - phi[pb_off + d];
                        }
                    }
                } else if n_cyc < 16_384 {
                    for d in 0..dim {
                        w_cyc[d] = v_edge[d] + phi[pa_off + d] - phi[pb_off + d];
                    }
                    for a in 0..dim {
                        let wa = w_cyc[a];
                        for b in a..dim {
                            m_cyc[a * dim + b] += wa * w_cyc[b];
                        }
                    }
                    n_cyc += 1;
                }
            }
            if n_cyc >= next_chk {
                if check_m_full_rank(&m_cyc, dim, true, 1e-4) {
                    m_full_rank = true;
                    s_after_m = s + 1;
                    break;
                }
                if n_cyc >= 16_384 {
                    break;
                }
                next_chk = (next_chk * 2).min(16_384);
            }
        }
        if !m_full_rank && check_m_full_rank(&m_cyc, dim, true, 1e-4) {
            m_full_rank = true;
        }
        if !m_full_rank {
            return Ok(false);
        }
        drop(phi);

        // Plain non-weighted connectivity for remaining segments `s_after_m..g1`.
        let mut s_cur = s_after_m;
        if !(f_seen == nl && f_unions == nl - 1) && s_cur < g1 {
            let s_burst = (s_cur + nl).min(g1);
            for s in s_cur..s_burst {
                let c1 = seg_off[s + 1] as usize;
                let ca = seg_anchor_c[s] as usize;
                let (_, fa) = cell_tf(ca);
                if parent[fa] < 0 {
                    parent[fa] = fa as i32;
                    size[fa] = 1;
                    f_seen += 1;
                }
                for c in (ca + 1)..c1 {
                    if y[c] <= 0.0 {
                        continue;
                    }
                    let (_, fb) = cell_tf(c);
                    if parent[fb] < 0 {
                        parent[fb] = fb as i32;
                        size[fb] = 1;
                        f_seen += 1;
                    }
                    if parent[fa] == parent[fb] {
                        continue;
                    }
                    let ra = find_plain(fa, &mut parent);
                    let rb = find_plain(fb, &mut parent);
                    if ra != rb {
                        f_unions += 1;
                        if size[ra] < size[rb] {
                            parent[ra] = rb as i32;
                            size[rb] += size[ra];
                        } else {
                            parent[rb] = ra as i32;
                            size[ra] += size[rb];
                        }
                    }
                }
                if f_seen == nl && f_unions == nl - 1 {
                    break;
                }
            }
            s_cur = s_burst;
        }
        // Parallel `in_giant` L1-bitset chunk scan for any remaining segments until `single_comp`.
        if !(f_seen == nl && f_unions == nl - 1) && s_cur < g1 {
            let chunk_segs = (nl * 2).max(4096);
            let n_words = nl.div_ceil(64);
            let mut in_giant = vec![0u64; n_words];
            while s_cur < g1 && !(f_seen == nl && f_unions == nl - 1) {
                let mut giant_root = 0usize;
                let mut giant_sz = 0u32;
                for f in 0..nl {
                    if parent[f] >= 0 {
                        let r = find_plain(f, &mut parent);
                        parent[f] = r as i32;
                        if size[r] > giant_sz {
                            giant_sz = size[r];
                            giant_root = r;
                        }
                    }
                }
                in_giant.fill(0);
                let gr_i32 = giant_root as i32;
                for f in 0..nl {
                    if parent[f] == gr_i32 {
                        in_giant[f >> 6] |= 1u64 << (f & 63);
                    }
                }
                if pool.threads() <= 1 {
                    for s in s_cur..g1 {
                        let c1 = seg_off[s + 1] as usize;
                        let ca = seg_anchor_c[s] as usize;
                        let (_, fa) = cell_tf(ca);
                        let fa_in = ((in_giant[fa >> 6] >> (fa & 63)) & 1) != 0;
                        if !fa_in && parent[fa] < 0 {
                            parent[fa] = fa as i32;
                            size[fa] = 1;
                            f_seen += 1;
                        }
                        for c in (ca + 1)..c1 {
                            if y[c] <= 0.0 {
                                continue;
                            }
                            let (_, fb) = cell_tf(c);
                            let fb_in = ((in_giant[fb >> 6] >> (fb & 63)) & 1) != 0;
                            if !fa_in || !fb_in {
                                if parent[fb] < 0 {
                                    parent[fb] = fb as i32;
                                    size[fb] = 1;
                                    f_seen += 1;
                                }
                                if fa != fb && parent[fa] != parent[fb] {
                                    let ra = find_plain(fa, &mut parent);
                                    let rb = find_plain(fb, &mut parent);
                                    if ra != rb {
                                        f_unions += 1;
                                        if size[ra] < size[rb] {
                                            parent[ra] = rb as i32;
                                            size[rb] += size[ra];
                                        } else {
                                            parent[rb] = ra as i32;
                                            size[ra] += size[rb];
                                        }
                                    }
                                }
                            }
                        }
                        if f_seen == nl && f_unions == nl - 1 {
                            break;
                        }
                    }
                    break;
                }
                let c_lo = s_cur;
                let c_hi = (s_cur + chunk_segs).min(g1);
                let n_sub = if c_hi - c_lo >= 2048 { 16usize } else { 1usize };
                let scan_sub = |sub: usize| -> Vec<(u32, u32)> {
                    let lo = c_lo + (c_hi - c_lo) * sub / n_sub;
                    let hi = c_lo + (c_hi - c_lo) * (sub + 1) / n_sub;
                    let mut out = Vec::new();
                    for s in lo..hi {
                        let c1 = seg_off[s + 1] as usize;
                        let ca = seg_anchor_c[s] as usize;
                        let (_, fa) = cell_tf(ca);
                        let fa_in = ((in_giant[fa >> 6] >> (fa & 63)) & 1) != 0;
                        let mut pushed_fa = false;
                        for c in (ca + 1)..c1 {
                            if y[c] <= 0.0 {
                                continue;
                            }
                            let (_, fb) = cell_tf(c);
                            let fb_in = ((in_giant[fb >> 6] >> (fb & 63)) & 1) != 0;
                            if !fa_in || !fb_in {
                                out.push((fa as u32, fb as u32));
                                pushed_fa = true;
                            }
                        }
                        if !fa_in && !pushed_fa {
                            out.push((fa as u32, fa as u32));
                        }
                    }
                    out
                };
                let edge_lists: Vec<Vec<(u32, u32)>> = if n_sub == 1 {
                    vec![scan_sub(0)]
                } else {
                    par::par_map_strided(pool, n_sub, scan_sub)
                };
                for elist in edge_lists {
                    for (fa_u, fb_u) in elist {
                        let fa = fa_u as usize;
                        let fb = fb_u as usize;
                        if parent[fa] < 0 {
                            parent[fa] = fa as i32;
                            size[fa] = 1;
                            f_seen += 1;
                        }
                        if parent[fb] < 0 {
                            parent[fb] = fb as i32;
                            size[fb] = 1;
                            f_seen += 1;
                        }
                        if fa != fb && parent[fa] != parent[fb] {
                            let ra = find_plain(fa, &mut parent);
                            let rb = find_plain(fb, &mut parent);
                            if ra != rb {
                                f_unions += 1;
                                if size[ra] < size[rb] {
                                    parent[ra] = rb as i32;
                                    size[rb] += size[ra];
                                } else {
                                    parent[rb] = ra as i32;
                                    size[ra] += size[rb];
                                }
                            }
                        }
                    }
                }
                s_cur = c_hi;
            }
        }
        let single_comp = f_seen == nl && f_unions == nl - 1;
        if !single_comp {
            for f in 0..nl {
                if parent[f] >= 0 {
                    let r = find_plain(f, &mut parent);
                    parent[f] = r as i32;
                }
            }
            let check_b_comp = |p: usize| -> bool {
                let s0 = parts[p] as usize;
                let s1 = parts[p + 1] as usize;
                for s in s0..s1 {
                    let ca = seg_anchor_c[s] as usize;
                    let (_, fa) = cell_tf(ca);
                    let ra = parent[fa];
                    let c0 = seg_off[s] as usize;
                    let c1 = seg_off[s + 1] as usize;
                    for c in c0..c1 {
                        if y[c] != 0.0 {
                            continue;
                        }
                        let (_, fc) = cell_tf(c);
                        if parent[fc] != ra {
                            return false;
                        }
                    }
                }
                true
            };
            let b_ok = if np <= 1 || pool.threads() <= 1 {
                (0..np).all(check_b_comp)
            } else {
                par::par_map_strided(pool, np, check_b_comp).into_iter().all(|v| v)
            };
            if !b_ok {
                return Ok(false);
            }
        }
    } else {
        // Regime 2: `b = 0` already proven by disjoint 4-cycles; build exact unit-normalized integer
        // cycle Gram `M_yy` (`dim_y x dim_y`) and refine any candidate nullspace against all `P` & `B`.
        // Seed with a strided pass across `0..g1` (`stride = (g1 / s_init).max(1)`) so monotone/banded
        // firm layouts cover all `nl` levels immediately instead of spilling millions of unseen edges into
        // `scan_rem`; fall back to parallel `same_c10`/`parent` scan over unvisited segments if needed.
        const TARGET_CYC_Y: usize = 8_000;
        let s_init = (nl * 2).max(16_384).min(g1);
        let stride = (g1 / s_init).max(1);
        let fast_id10_c16 = all_id10 && use_c16;

        macro_rules! reg2_process_seg {
            ($s:expr) => {{
                let s = $s;
                let ca = seg_anchor_c[s] as usize;
                let (c0_id10, c1, ta, fa) = if fast_id10_c16 {
                    let c0 = s * 10;
                    (c0, c0 + 10, ca - c0, c1_u16_slice[ca] as usize)
                } else {
                    let (ta0, fa0) = cell_tf(ca);
                    (0usize, seg_off[s + 1] as usize, ta0, fa0)
                };
                if parent[fa] < 0 {
                    parent[fa] = fa as i32;
                    size[fa] = 1;
                    f_seen += 1;
                }
                for c in (ca + 1)..c1 {
                    if y[c] <= 0.0 {
                        continue;
                    }
                    let (tb, fb) = if fast_id10_c16 {
                        (c - c0_id10, c1_u16_slice[c] as usize)
                    } else {
                        cell_tf(c)
                    };
                    if parent[fb] < 0 {
                        parent[fb] = fb as i32;
                        size[fb] = 1;
                        f_seen += 1;
                    }
                    if n_cyc >= TARGET_CYC_Y && parent[fa] == parent[fb] {
                        continue;
                    }
                    let ra = find_w(fa, dim_y, &mut parent, &mut phi, &mut path_buf);
                    let rb = find_w(fb, dim_y, &mut parent, &mut phi, &mut path_buf);
                    if ra != rb {
                        for d in 0..dim_y {
                            v_edge[d] = 0.0;
                        }
                        if tb > 0 {
                            v_edge[tb - 1] += 1.0;
                        }
                        if ta > 0 {
                            v_edge[ta - 1] -= 1.0;
                        }
                        let pa_off = fa * dim_y;
                        let pb_off = fb * dim_y;
                        f_unions += 1;
                        if size[ra] < size[rb] {
                            parent[ra] = rb as i32;
                            size[rb] += size[ra];
                            let r_off = ra * dim_y;
                            for d in 0..dim_y {
                                phi[r_off + d] = phi[pb_off + d] - phi[pa_off + d] - v_edge[d];
                            }
                        } else {
                            parent[rb] = ra as i32;
                            size[ra] += size[rb];
                            let r_off = rb * dim_y;
                            for d in 0..dim_y {
                                phi[r_off + d] = v_edge[d] + phi[pa_off + d] - phi[pb_off + d];
                            }
                        }
                    } else if n_cyc < TARGET_CYC_Y {
                        let pa_off = fa * dim_y;
                        let pb_off = fb * dim_y;
                        for d in 0..dim_y {
                            w_cyc[d] = phi[pa_off + d] - phi[pb_off + d];
                        }
                        if tb > 0 {
                            w_cyc[tb - 1] += 1.0;
                        }
                        if ta > 0 {
                            w_cyc[ta - 1] -= 1.0;
                        }
                        let mut sq = 0.0f64;
                        for d in 0..dim_y {
                            sq += w_cyc[d] * w_cyc[d];
                        }
                        if sq > 0.0 {
                            let inv_sq = 1.0 / sq;
                            for a in 0..dim_y {
                                let wa = w_cyc[a] * inv_sq;
                                for b in a..dim_y {
                                    m_cyc[a * dim_y + b] += wa * w_cyc[b];
                                }
                            }
                            n_cyc += 1;
                        }
                    }
                }
            }};
        }

        #[cfg(target_arch = "x86_64")]
        let did_avx2_seed = if fast_id10_c16 && use_avx2_s1a {
            // SAFETY: `fast_id10_c16` implies `ks == 10`, `y/c1_u16` have length `>= g1 * 10`,
            // `use_avx2_s1a` verifies AVX2 support.
            unsafe {
                reg2_seed_id10_c16_avx2(
                    g1,
                    nl,
                    stride,
                    dim_y,
                    TARGET_CYC_Y,
                    y,
                    c1_u16_slice,
                    &seg_anchor_c,
                    &mut parent,
                    &mut size,
                    &mut phi,
                    &mut path_buf,
                    &mut m_cyc,
                    &mut f_seen,
                    &mut f_unions,
                    &mut n_cyc,
                );
            }
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let did_avx2_seed = false;

        if !did_avx2_seed {
            let mut s_seed = 0usize;
            while s_seed < g1 {
                reg2_process_seg!(s_seed);
                if f_seen == nl && f_unions == nl - 1 && n_cyc >= TARGET_CYC_Y {
                    break;
                }
                s_seed += stride;
            }
        }

        if stride > 1 && !(f_seen == nl && f_unions == nl - 1 && n_cyc >= TARGET_CYC_Y) {
            let mut s_rem = 0usize;
            if n_cyc >= TARGET_CYC_Y {
                // Touch the tiny start/end boundary strips (at most `2 * stride` segments) to catch
                // boundary firms (`0` or `nl - 1`) before falling back to a full parallel scan.
                let hi_lo = g1.saturating_sub(stride).max(stride);
                for s in (1..stride.min(g1)).chain(hi_lo..g1) {
                    if s % stride == 0 {
                        continue;
                    }
                    reg2_process_seg!(s);
                    if f_seen == nl && f_unions == nl - 1 {
                        break;
                    }
                }
            } else {
                // Sparse positive graph: keep collecting cycles on unvisited segments until `TARGET_CYC_Y`.
                s_rem = g1;
                for s in 0..g1 {
                    if s % stride == 0 {
                        continue;
                    }
                    reg2_process_seg!(s);
                    if f_seen == nl && f_unions == nl - 1 && n_cyc >= TARGET_CYC_Y {
                        break;
                    }
                    if n_cyc >= TARGET_CYC_Y {
                        s_rem = s + 1;
                        break;
                    }
                }
            }
            if !(f_seen == nl && f_unions == nl - 1) && n_cyc >= TARGET_CYC_Y && s_rem < g1 {
                // Compress current forest so parallel filter sees exact component roots.
                for f in 0..nl {
                    if parent[f] >= 0 {
                        find_w(f, dim_y, &mut parent, &mut phi, &mut path_buf);
                    }
                }
                let c10_conn = if (use_c16 || (use_pk && pk_shift == 8)) && ks == 10 { st.seg_contig10_bits(pool) } else { None };
                let same_c10: Vec<u64> = if c10_conn.is_some() {
                    let mut bits = vec![0u64; nl.div_ceil(64)];
                    for r0 in 0..nl.saturating_sub(9) {
                        let r_comp = parent[r0];
                        if r_comp < 0 {
                            continue;
                        }
                        let mut ok10 = true;
                        for t in 1..10 {
                            if parent[r0 + t] != r_comp {
                                ok10 = false;
                                break;
                            }
                        }
                        if ok10 {
                            bits[r0 >> 6] |= 1u64 << (r0 & 63);
                        }
                    }
                    bits
                } else {
                    Vec::new()
                };
                let n_sub = if g1 - s_rem >= 4096 && pool.threads() > 1 { 16usize } else { 1usize };
                let scan_rem = |sub: usize| -> Vec<(u32, u32)> {
                    let lo = s_rem + (g1 - s_rem) * sub / n_sub;
                    let hi = s_rem + (g1 - s_rem) * (sub + 1) / n_sub;
                    let mut out = Vec::new();
                    let rem_lo = lo % stride;
                    let mut next_skip = if rem_lo == 0 { lo } else { lo + (stride - rem_lo) };
                    for ss in lo..hi {
                        if ss == next_skip {
                            next_skip += stride;
                            continue;
                        }
                        if let Some(c10b) = c10_conn {
                            if ((c10b[ss >> 6] >> (ss & 63)) & 1) != 0 {
                                let r0 = seg_r0(ss);
                                if ((same_c10[r0 >> 6] >> (r0 & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                        }
                        let ca_s = seg_anchor_c[ss] as usize;
                        let (c1_s, fa_s) = if fast_id10_c16 {
                            (ss * 10 + 10, c1_u16_slice[ca_s] as usize)
                        } else {
                            (seg_off[ss + 1] as usize, cell_tf(ca_s).1)
                        };
                        let pa_s = parent[fa_s];
                        let mut pushed = false;
                        for cc in (ca_s + 1)..c1_s {
                            if y[cc] <= 0.0 {
                                continue;
                            }
                            let fb_s = if fast_id10_c16 { c1_u16_slice[cc] as usize } else { cell_tf(cc).1 };
                            if pa_s < 0 || parent[fb_s] != pa_s {
                                out.push((ca_s as u32, cc as u32));
                                pushed = true;
                            }
                        }
                        if pa_s < 0 && !pushed {
                            out.push((ca_s as u32, ca_s as u32));
                        }
                    }
                    out
                };
                let rem_lists: Vec<Vec<(u32, u32)>> = if n_sub == 1 {
                    vec![scan_rem(0)]
                } else {
                    par::par_map_strided(pool, n_sub, scan_rem)
                };
                for rlist in rem_lists {
                    for (ca_u, cc_u) in rlist {
                        let ca_s = ca_u as usize;
                        let cc_s = cc_u as usize;
                        let (ta_s, fa_s) = cell_tf(ca_s);
                        if parent[fa_s] < 0 {
                            parent[fa_s] = fa_s as i32;
                            size[fa_s] = 1;
                            f_seen += 1;
                        }
                        if ca_s == cc_s {
                            continue;
                        }
                        let (tb_s, fb_s) = cell_tf(cc_s);
                        if parent[fb_s] < 0 {
                            parent[fb_s] = fb_s as i32;
                            size[fb_s] = 1;
                            f_seen += 1;
                        }
                        let ra = find_w(fa_s, dim_y, &mut parent, &mut phi, &mut path_buf);
                        let rb = find_w(fb_s, dim_y, &mut parent, &mut phi, &mut path_buf);
                        if ra != rb {
                            for d in 0..dim_y {
                                v_edge[d] = 0.0;
                            }
                            if tb_s > 0 {
                                v_edge[tb_s - 1] += 1.0;
                            }
                            if ta_s > 0 {
                                v_edge[ta_s - 1] -= 1.0;
                            }
                            let pa_off = fa_s * dim_y;
                            let pb_off = fb_s * dim_y;
                            f_unions += 1;
                            if size[ra] < size[rb] {
                                parent[ra] = rb as i32;
                                size[rb] += size[ra];
                                let r_off = ra * dim_y;
                                for d in 0..dim_y {
                                    phi[r_off + d] = phi[pb_off + d] - phi[pa_off + d] - v_edge[d];
                                }
                            } else {
                                parent[rb] = ra as i32;
                                size[ra] += size[rb];
                                let r_off = rb * dim_y;
                                for d in 0..dim_y {
                                    phi[r_off + d] = v_edge[d] + phi[pa_off + d] - phi[pb_off + d];
                                }
                            }
                        }
                    }
                }
            }
        }
        let mut max_abs_phi = 0.0f64;
        for f in 0..nl {
            if parent[f] >= 0 {
                find_w(f, dim_y, &mut parent, &mut phi, &mut path_buf);
                let off = f * dim_y;
                for d in 0..dim_y {
                    let v = phi[off + d].abs();
                    if v > max_abs_phi {
                        max_abs_phi = v;
                    }
                }
            }
        }
        if !(max_abs_phi.is_finite() && max_abs_phi <= 1e9) {
            return Ok(false);
        }
        for a in 0..dim_y {
            for b in (a + 1)..dim_y {
                m_cyc[b * dim_y + a] = m_cyc[a * dim_y + b];
            }
        }
        let single_comp = f_seen == nl && f_unions == nl - 1;
        let mut certified = false;
        let mut b_comp_verified = single_comp;
        let c10_bits_opt = if (use_c16 || (use_pk && pk_shift == 8)) && ks == 10 {
            st.seg_contig10_bits(pool)
        } else {
            None
        };

        for round in 0..4 {
            // Since `M_yy = sum (w_c w_c^T / ||w_c||^2)` is formed from exact integer cycle vectors,
            // backward error of `corr_chol` / `jacobi_sym_eig` on `dim_y <= 15` is <= `1e-13 * max_eig`.
            if (0..dim_y).all(|i| m_cyc[i * dim_y + i] > 0.0) && corr_chol_min_diag_sq(&m_cyc, dim_y) > 1e-9 {
                d_null_logged = 0;
                certified = true;
                break;
            }
            let (evals, evecs) = jacobi_sym_eig(&m_cyc, dim_y);
            let max_eig = evals.iter().copied().fold(0.0f64, f64::max);
            if !(max_eig.is_finite() && max_eig > 0.0) {
                return Ok(false);
            }
            let mut null_cols = Vec::new();
            for (j, &lam) in evals.iter().enumerate() {
                if lam > 1e-9 * max_eig {
                    continue;
                }
                if lam <= 1e-12 * max_eig {
                    let mut qv = 0.0f64;
                    for a in 0..dim_y {
                        let va = evecs[a * dim_y + j];
                        for b in 0..dim_y {
                            qv += va * m_cyc[a * dim_y + b] * evecs[b * dim_y + j];
                        }
                    }
                    if !(qv.is_finite() && qv.abs() <= 1e-12 * max_eig) {
                        return Ok(false);
                    }
                    null_cols.push(j);
                } else {
                    return Ok(false);
                }
            }
            if null_cols.is_empty() {
                d_null_logged = 0;
                certified = true;
                break;
            }
            if null_cols.len() > 3 {
                return Ok(false);
            }
            let mut null_u2: Vec<[f64; 16]> = Vec::with_capacity(null_cols.len());
            let mut null_u3: Vec<Vec<f64>> = Vec::with_capacity(null_cols.len());
            for &j in &null_cols {
                let mut u2 = [0.0f64; 16];
                for t in 1..ks {
                    u2[t] = evecs[(t - 1) * dim_y + j];
                }
                let mut u3 = vec![0.0f64; nl];
                for f in 0..nl {
                    if parent[f] >= 0 {
                        let off = f * dim_y;
                        let mut dot = 0.0f64;
                        for d in 0..dim_y {
                            dot += phi[off + d] * evecs[d * dim_y + j];
                        }
                        u3[f] = -dot;
                    }
                }
                null_u2.push(u2);
                null_u3.push(u3);
            }
            // On any `contig10` graph (`pk_shift == 8, ks == 10`), precompute an L1-resident `r0_ok`
            // bitset (`O(nl)`): any `contig10` segment with `r0_ok[r0]` satisfies BOTH:
            //   1. `parent[r0 + t] == parent[r0] >= 0` for all `t in 0..10` (same P-component, works for
            //      single- AND multi-component graphs like `fx_difficult_10M`), and
            //   2. `|(u2[q][t] + u3[q][r0 + t]) - (u2[q][0] + u3[q][r0])| <= 4e-10` for all `t in 1..10`
            //      and all `q in 0..d_null`, proving by triangle inequality `<= 8e-10 < 1e-9` for all 10
            //      cells with a single `c1_u16`/`pk` read and zero `y` / `u3` / `parent` lookups.
            // Precomputing `r0_ok_bits` before `probe_wits` lets round-0 witness probing skip already-certified
            // `contig10` segments without touching `y` or `u3`.
            let r0_ok_bits: Vec<u64> = if c10_bits_opt.is_some() {
                let mut bits = vec![0u64; nl.div_ceil(64)];
                for r0 in 0..nl.saturating_sub(9) {
                    let r_comp = parent[r0];
                    if r_comp < 0 {
                        continue;
                    }
                    let mut ok10 = true;
                    for t in 1..10 {
                        if parent[r0 + t] != r_comp {
                            ok10 = false;
                            break;
                        }
                    }
                    if !ok10 {
                        continue;
                    }
                    'qloop: for q in 0..null_u2.len() {
                        let u2_q = &null_u2[q];
                        let u3_q = &null_u3[q];
                        let base = u2_q[0] + u3_q[r0];
                        if !base.is_finite() {
                            ok10 = false;
                            break;
                        }
                        for t in 1..10 {
                            let v = (u2_q[t] + u3_q[r0 + t]) - base;
                            if !(v.is_finite() && v.abs() <= 4e-10) {
                                ok10 = false;
                                break 'qloop;
                            }
                        }
                    }
                    if ok10 {
                        bits[r0 >> 6] |= 1u64 << (r0 & 63);
                    }
                }
                bits
            } else {
                Vec::new()
            };

            // Fast O(min(g1, 32768)) `P`-witness pre-probe on round 0 catches rare wraparound/bounce
            // `P`-edges (eliminating false linear trends before scanning the full dataset).
            if round == 0 && g1 > 4096 {
                let mut probe_wits: Vec<(u32, u32)> = Vec::new();
                let s_lim = g1.min(32_768);
                for s in 0..s_lim {
                    if let Some(c10_bits) = c10_bits_opt {
                        if ((c10_bits[s >> 6] >> (s & 63)) & 1) != 0 {
                            let r0 = seg_r0(s);
                            if ((r0_ok_bits[r0 >> 6] >> (r0 & 63)) & 1) != 0 {
                                continue;
                            }
                        }
                    }
                    let ca = seg_anchor_c[s] as usize;
                    let (c0_id10, c1, ta, fa) = if fast_id10_c16 {
                        let c0 = s * 10;
                        (c0, c0 + 10, ca - c0, c1_u16_slice[ca] as usize)
                    } else {
                        let (ta0, fa0) = cell_tf(ca);
                        (0usize, seg_off[s + 1] as usize, ta0, fa0)
                    };
                    for c in (ca + 1)..c1 {
                        if y[c] <= 0.0 {
                            continue;
                        }
                        let (tc, fc) = if fast_id10_c16 {
                            (c - c0_id10, c1_u16_slice[c] as usize)
                        } else {
                            cell_tf(c)
                        };
                        for q in 0..null_u2.len() {
                            let val = (null_u2[q][tc] + null_u3[q][fc]) - (null_u2[q][ta] + null_u3[q][fa]);
                            if !(val.is_finite() && val.abs() <= 1e-9) {
                                probe_wits.push((ca as u32, c as u32));
                                break;
                            }
                        }
                        if probe_wits.len() >= 16 {
                            break;
                        }
                    }
                    if probe_wits.len() >= 16 {
                        break;
                    }
                }
                if !probe_wits.is_empty() {
                    for (ca_u, c_u) in probe_wits {
                        let (ta, fa) = cell_tf(ca_u as usize);
                        let (tb, fb) = cell_tf(c_u as usize);
                        let pa_off = fa * dim_y;
                        let pb_off = fb * dim_y;
                        for d in 0..dim_y {
                            w_cyc[d] = phi[pa_off + d] - phi[pb_off + d];
                        }
                        if tb > 0 {
                            w_cyc[tb - 1] += 1.0;
                        }
                        if ta > 0 {
                            w_cyc[ta - 1] -= 1.0;
                        }
                        let mut sq = 0.0f64;
                        for d in 0..dim_y {
                            sq += w_cyc[d] * w_cyc[d];
                        }
                        if sq > 0.0 {
                            let inv_sq = 1.0 / sq;
                            for a in 0..dim_y {
                                let wa = w_cyc[a] * inv_sq;
                                for b in a..dim_y {
                                    m_cyc[a * dim_y + b] += wa * w_cyc[b];
                                }
                            }
                        }
                    }
                    for a in 0..dim_y {
                        for b in (a + 1)..dim_y {
                            m_cyc[b * dim_y + a] = m_cyc[a * dim_y + b];
                        }
                    }
                    continue;
                }
            }

            let check_pb_part = |p: usize| -> (bool, bool, Vec<(u32, u32)>) {
                let s0 = parts[p] as usize;
                let s1 = parts[p + 1] as usize;
                let mut b_null_bad = false;
                let mut p_wits: Vec<(u32, u32)> = Vec::new();
                if null_u2.len() == 1 {
                    let u2_0 = &null_u2[0];
                    let u3_0 = &null_u3[0];
                    for s in s0..s1 {
                        if let Some(c10_bits) = c10_bits_opt {
                            if ((c10_bits[s >> 6] >> (s & 63)) & 1) != 0 {
                                let r0 = seg_r0(s);
                                if ((r0_ok_bits[r0 >> 6] >> (r0 & 63)) & 1) != 0 {
                                    continue;
                                }
                            }
                        }
                        let ca = seg_anchor_c[s] as usize;
                        let (c0, c1, ta, fa) = if fast_id10_c16 {
                            let c0_i = s * 10;
                            (c0_i, c0_i + 10, ca - c0_i, c1_u16_slice[ca] as usize)
                        } else {
                            let (ta0, fa0) = cell_tf(ca);
                            (seg_off[s] as usize, seg_off[s + 1] as usize, ta0, fa0)
                        };
                        let ra = parent[fa];
                        let ref_v = u2_0[ta] + u3_0[fa];
                        for c in c0..c1 {
                            if c == ca {
                                continue;
                            }
                            let (tc, fc) = if fast_id10_c16 {
                                (c - c0, c1_u16_slice[c] as usize)
                            } else {
                                cell_tf(c)
                            };
                            if !single_comp && parent[fc] != ra {
                                if y[c] == 0.0 {
                                    return (true, b_null_bad, p_wits);
                                }
                                continue;
                            }
                            let val = (u2_0[tc] + u3_0[fc]) - ref_v;
                            if !(val.is_finite() && val.abs() <= 1e-9) {
                                if y[c] == 0.0 {
                                    b_null_bad = true;
                                } else if p_wits.len() < 8 {
                                    p_wits.push((ca as u32, c as u32));
                                }
                            }
                        }
                    }
                    return (false, b_null_bad, p_wits);
                }
                for s in s0..s1 {
                    if let Some(c10_bits) = c10_bits_opt {
                        if ((c10_bits[s >> 6] >> (s & 63)) & 1) != 0 {
                            let r0 = seg_r0(s);
                            if ((r0_ok_bits[r0 >> 6] >> (r0 & 63)) & 1) != 0 {
                                continue;
                            }
                        }
                    }
                    let ca = seg_anchor_c[s] as usize;
                    let (ta, fa) = cell_tf(ca);
                    let ra = parent[fa];
                    let c0 = seg_off[s] as usize;
                    let c1 = seg_off[s + 1] as usize;
                    for c in c0..c1 {
                        if c == ca {
                            continue;
                        }
                        let (tc, fc) = cell_tf(c);
                        if y[c] == 0.0 {
                            if !single_comp && parent[fc] != ra {
                                return (true, b_null_bad, p_wits);
                            }
                            if !b_null_bad {
                                for q in 0..null_u2.len() {
                                    let val = (null_u2[q][tc] + null_u3[q][fc]) - (null_u2[q][ta] + null_u3[q][fa]);
                                    if !(val.is_finite() && val.abs() <= 1e-9) {
                                        b_null_bad = true;
                                        break;
                                    }
                                }
                            }
                        } else if p_wits.len() < 8 {
                            for q in 0..null_u2.len() {
                                let val = (null_u2[q][tc] + null_u3[q][fc]) - (null_u2[q][ta] + null_u3[q][fa]);
                                if !(val.is_finite() && val.abs() <= 1e-9) {
                                    p_wits.push((ca as u32, c as u32));
                                    break;
                                }
                            }
                        }
                    }
                }
                (false, b_null_bad, p_wits)
            };
            let pb_res: Vec<(bool, bool, Vec<(u32, u32)>)> = if np <= 1 || pool.threads() <= 1 {
                (0..np).map(check_pb_part).collect()
            } else {
                par::par_map_strided(pool, np, check_pb_part)
            };
            let mut b_comp_bad = false;
            let mut b_null_bad = false;
            let mut p_wits_all: Vec<(u32, u32)> = Vec::new();
            for (cb, nb, pw) in pb_res {
                b_comp_bad |= cb;
                b_null_bad |= nb;
                if p_wits_all.len() < 64 {
                    let take = (64 - p_wits_all.len()).min(pw.len());
                    p_wits_all.extend_from_slice(&pw[..take]);
                }
            }
            if b_comp_bad {
                return Ok(false);
            }
            b_comp_verified = true;
            if !p_wits_all.is_empty() {
                if round == 3 {
                    return Ok(false);
                }
                // Add violating `P`-edge cycle vectors to `M_yy` so false nullspace directions get >0 eigenvalue.
                for (ca_u, c_u) in p_wits_all {
                    let (ta, fa) = cell_tf(ca_u as usize);
                    let (tb, fb) = cell_tf(c_u as usize);
                    let pa_off = fa * dim_y;
                    let pb_off = fb * dim_y;
                    for d in 0..dim_y {
                        w_cyc[d] = phi[pa_off + d] - phi[pb_off + d];
                    }
                    if tb > 0 {
                        w_cyc[tb - 1] += 1.0;
                    }
                    if ta > 0 {
                        w_cyc[ta - 1] -= 1.0;
                    }
                    let mut sq = 0.0f64;
                    for d in 0..dim_y {
                        sq += w_cyc[d] * w_cyc[d];
                    }
                    if sq > 0.0 {
                        let inv_sq = 1.0 / sq;
                        for a in 0..dim_y {
                            let wa = w_cyc[a] * inv_sq;
                            for b in a..dim_y {
                                m_cyc[a * dim_y + b] += wa * w_cyc[b];
                            }
                        }
                    }
                }
                for a in 0..dim_y {
                    for b in (a + 1)..dim_y {
                        m_cyc[b * dim_y + a] = m_cyc[a * dim_y + b];
                    }
                }
                continue;
            }
            if b_null_bad {
                return Ok(false);
            }
            d_null_logged = null_u2.len();
            certified = true;
            break;
        }
        if !certified {
            return Ok(false);
        }
        if !b_comp_verified {
            let check_b_comp = |p: usize| -> bool {
                let s0 = parts[p] as usize;
                let s1 = parts[p + 1] as usize;
                for s in s0..s1 {
                    let ca = seg_anchor_c[s] as usize;
                    let (_, fa) = cell_tf(ca);
                    let ra = parent[fa];
                    let c0 = seg_off[s] as usize;
                    let c1 = seg_off[s + 1] as usize;
                    for c in c0..c1 {
                        if y[c] != 0.0 {
                            continue;
                        }
                        let (_, fc) = cell_tf(c);
                        if parent[fc] != ra {
                            return false;
                        }
                    }
                }
                true
            };
            let b_ok = if np <= 1 || pool.threads() <= 1 {
                (0..np).all(check_b_comp)
            } else {
                par::par_map_strided(pool, np, check_b_comp).into_iter().all(|v| v)
            };
            if !b_ok {
                return Ok(false);
            }
        }
    }

    // Stage 3: when collinearity certification is requested and disjoint 4-cycles did not already certify it,
    // compute an exact Cauchy-Schwarz Loewner lower bound using strictly disjoint tree-edge observation pairs.
    // - For large `k == 1` graphs (`nl >= 16_384 && g1 >= nl * 2`), run a single-slice Multi-Source
    //   Pigeonhole BFS forest (`k_trees = 64` vertex-disjoint trees, `B_CAP = 8`, L2-resident 8-byte
    //   `Walk8` walk table, `u64` per-segment tree bitmask, exact 1x1 Schur early-stop);
    // - Otherwise, run the general `R`-slice single-root BFS bound (`B_CAP = 16`).
    if let Some(xs) = x_sumsq_defer {
        if k > 0 && !collinear_proven {
            let dim_lb = dim_y + k;
            const MAX_PATH_LEN: usize = 20;
            const MAX_BFS_DEPTH: i32 = 100;

            if k == 1 && nl >= 16_384 && g1 >= nl * 2 {
                const B_CAP_MS: u8 = 8;
                #[repr(C)]
                #[derive(Copy, Clone)]
                struct Walk8 {
                    par: i32,
                    dep: i16,
                    uses: u8,
                    tree: u8,
                }
                let max_tree_edges = ((nl * 5) / 4).max(1024);
                let s_mid_cap = (g1 * 3) / 5;
                let mut edges: Vec<(u32, u32, u16, f64)> = Vec::with_capacity(max_tree_edges.min(s_mid_cap * 2));
                let mut deg = vec![0u32; nl];
                let mut s_tree_end = s_mid_cap;
                for s in 0..s_mid_cap {
                    let c0 = if use_c16 { s * 10 } else { seg_off[s] as usize };
                    let c1 = if use_c16 { c0 + 10 } else { seg_off[s + 1] as usize };
                    let mut prev_c = usize::MAX;
                    for c in c0..c1 {
                        if y[c] > 0.0 {
                            if prev_c == usize::MAX {
                                prev_c = c;
                            } else {
                                let (ta, fa) = if use_c16 {
                                    (prev_c - c0, c1_u16_slice[prev_c] as usize)
                                } else {
                                    cell_tf(prev_c)
                                };
                                let (tb, fb) = if use_c16 {
                                    (c - c0, c1_u16_slice[c] as usize)
                                } else {
                                    cell_tf(c)
                                };
                                if fa != fb {
                                    let tatb = ((ta as u16) << 8) | (tb as u16);
                                    edges.push((fa as u32, fb as u32, tatb, x[c] - x[prev_c]));
                                    deg[fa] += 1;
                                    deg[fb] += 1;
                                }
                                prev_c = usize::MAX;
                            }
                        }
                    }
                    if edges.len() >= max_tree_edges {
                        s_tree_end = s + 1;
                        break;
                    }
                }
                if edges.is_empty() {
                    return Ok(false);
                }
                let mut csr_off = vec![0u32; nl + 1];
                for f in 0..nl {
                    csr_off[f + 1] = csr_off[f] + deg[f];
                }
                let mut cursor = csr_off[..nl].to_vec();
                let mut csr_adj = vec![(0u32, 0u16, 0.0f64); csr_off[nl] as usize];
                for &(fa, fb, tatb, dx) in &edges {
                    let pa = cursor[fa as usize] as usize;
                    cursor[fa as usize] += 1;
                    csr_adj[pa] = (fb, tatb, dx);
                    let pb = cursor[fb as usize] as usize;
                    cursor[fb as usize] += 1;
                    let tbta = (tatb >> 8) | ((tatb & 0xff) << 8);
                    csr_adj[pb] = (fa, tbta, -dx);
                }
                drop(edges);
                drop(cursor);

                let mut w8 = vec![Walk8 { par: -1, dep: -1, uses: 0, tree: 0 }; nl];
                let mut t_phi_y = vec![[0i8; 16]; nl];
                let mut t_phi_x = vec![0.0f64; nl];
                let k_trees = if ks >= 6 { 64usize } else { 16usize };
                let mut queue = Vec::with_capacity(nl);
                for b in 0..k_trees {
                    let f0 = nl * b / k_trees;
                    let f1 = nl * (b + 1) / k_trees;
                    let mut best_f = usize::MAX;
                    let mut best_d = 0u32;
                    for f in f0..f1 {
                        let d = deg[f];
                        if d > best_d {
                            best_d = d;
                            best_f = f;
                        }
                    }
                    if best_f != usize::MAX {
                        w8[best_f] = Walk8 { par: best_f as i32, dep: 0, uses: 0, tree: b as u8 };
                        queue.push(best_f as u32);
                    }
                }
                drop(deg);
                if queue.is_empty() {
                    return Ok(false);
                }

                let mut head = 0usize;
                while head < queue.len() {
                    let u = queue[head] as usize;
                    head += 1;
                    let wu = w8[u];
                    let du = wu.dep + 1;
                    if (du as i32) > MAX_BFS_DEPTH {
                        continue;
                    }
                    let tr_u = wu.tree;
                    let py_u = t_phi_y[u];
                    let px_u = t_phi_x[u];
                    let a0 = csr_off[u] as usize;
                    let a1 = csr_off[u + 1] as usize;
                    for &(v_u32, tatb, dx) in &csr_adj[a0..a1] {
                        let v = v_u32 as usize;
                        if w8[v].dep < 0 {
                            w8[v] = Walk8 { par: u as i32, dep: du, uses: 0, tree: tr_u };
                            let ta = (tatb >> 8) as usize;
                            let tb = (tatb & 0xff) as usize;
                            let mut py_v = py_u;
                            if tb > 0 {
                                py_v[tb - 1] += 1;
                            }
                            if ta > 0 {
                                py_v[ta - 1] -= 1;
                            }
                            t_phi_y[v] = py_v;
                            t_phi_x[v] = px_u + dx;
                            queue.push(v_u32);
                        }
                    }
                }
                drop(csr_off);
                drop(csr_adj);
                drop(queue);

                let mut max_use = 0u8;
                let mut n_cyc_sl = 0usize;
                let mut m_loc = vec![0.0f64; dim_lb * dim_lb];
                let mut m_chk = vec![0.0f64; dim_lb * dim_lb];
                let mut p_nodes = [0usize; MAX_PATH_LEN + 1];
                let mut w_v = [0.0f64; 32];
                let s_cyc_end = (s_tree_end + (nl * 2).max(4096)).min(g1);
                let early_diag_guard = 1.05 * LOEWNER_COL_MARGIN * xs[0];
                let mut tree_seen = [0u32; 64];

                for s in s_tree_end..s_cyc_end {
                    let c0 = if use_c16 { s * 10 } else { seg_off[s] as usize };
                    let c1 = if use_c16 { c0 + 10 } else { seg_off[s + 1] as usize };
                    let mut seen_mask = 0u64;
                    let mut accepted = false;
                    for c in c0..c1 {
                        if y[c] <= 0.0 {
                            continue;
                        }
                        let (tb, fb) = if use_c16 {
                            (c - c0, c1_u16_slice[c] as usize)
                        } else {
                            cell_tf(c)
                        };
                        let wb = w8[fb];
                        if wb.dep < 0 || wb.uses >= B_CAP_MS {
                            continue;
                        }
                        let tr = wb.tree as usize;
                        let bit = 1u64 << tr;
                        if (seen_mask & bit) == 0 {
                            seen_mask |= bit;
                            tree_seen[tr] = c as u32;
                            continue;
                        }
                        let ca = tree_seen[tr] as usize;
                        let (ta, fa) = if use_c16 {
                            (ca - c0, c1_u16_slice[ca] as usize)
                        } else {
                            cell_tf(ca)
                        };
                        if fb == fa {
                            continue;
                        }
                        let mut u = fa;
                        let mut v = fb;
                        let mut plen = 0usize;
                        let mut ok = true;
                        while u != v {
                            if plen >= MAX_PATH_LEN {
                                ok = false;
                                break;
                            }
                            let wu = w8[u];
                            let wv = w8[v];
                            if wu.dep >= wv.dep {
                                if wu.uses >= B_CAP_MS {
                                    ok = false;
                                    break;
                                }
                                p_nodes[plen] = u;
                                plen += 1;
                                u = wu.par as usize;
                            } else {
                                if wv.uses >= B_CAP_MS {
                                    ok = false;
                                    break;
                                }
                                p_nodes[plen] = v;
                                plen += 1;
                                v = wv.par as usize;
                            }
                        }
                        if ok {
                            for &nd in &p_nodes[..plen] {
                                w8[nd].uses += 1;
                                if w8[nd].uses > max_use {
                                    max_use = w8[nd].uses;
                                }
                            }
                            let inv_sq = 1.0 / (2.0 * (plen + 1) as f64);
                            let pya = &t_phi_y[fa];
                            let pyb = &t_phi_y[fb];
                            for d in 0..dim_y {
                                w_v[d] = (pya[d] as i32 - pyb[d] as i32) as f64;
                            }
                            if tb > 0 {
                                w_v[tb - 1] += 1.0;
                            }
                            if ta > 0 {
                                w_v[ta - 1] -= 1.0;
                            }
                            w_v[dim_y] = (t_phi_x[fa] - t_phi_x[fb]) + (x[c] - x[ca]);
                            for a in 0..dim_lb {
                                let wa = w_v[a] * inv_sq;
                                for b in a..dim_lb {
                                    m_loc[a * dim_lb + b] += wa * w_v[b];
                                }
                            }
                            n_cyc_sl += 1;
                            accepted = true;
                            break; // At most 1 cycle per segment -> every non-tree obs has use <= 1.
                        }
                        tree_seen[tr] = c as u32;
                    }
                    if accepted && n_cyc_sl >= 256 && (n_cyc_sl & 63) == 0 {
                        let d_cur = max_use.max(1) as f64;
                        if m_loc[dim_y * dim_lb + dim_y] > early_diag_guard * d_cur
                            && (0..dim_y).all(|i| m_loc[i * dim_lb + i] > 0.0)
                        {
                            let inv_d = 1.0 / d_cur;
                            for a in 0..dim_lb {
                                m_chk[a * dim_lb + a] = m_loc[a * dim_lb + a] * inv_d;
                                for b in (a + 1)..dim_lb {
                                    let val = m_loc[a * dim_lb + b] * inv_d;
                                    m_chk[a * dim_lb + b] = val;
                                    m_chk[b * dim_lb + a] = val;
                                }
                            }
                            if let Some(g_lb) = schur_complement_bb(&m_chk, dim_y, 1) {
                                if scaled_chol_min_diag_sq(&g_lb, 1, xs) > LOEWNER_COL_MARGIN {
                                    collinear_proven = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if !collinear_proven && n_cyc_sl > 0 {
                    let inv_d = 1.0 / (max_use.max(1) as f64);
                    for a in 0..dim_lb {
                        m_chk[a * dim_lb + a] = m_loc[a * dim_lb + a] * inv_d;
                        for b in (a + 1)..dim_lb {
                            let val = m_loc[a * dim_lb + b] * inv_d;
                            m_chk[a * dim_lb + b] = val;
                            m_chk[b * dim_lb + a] = val;
                        }
                    }
                    if let Some(g_lb) = schur_complement_bb(&m_chk, dim_y, 1) {
                        collinear_proven = scaled_chol_min_diag_sq(&g_lb, 1, xs) > LOEWNER_COL_MARGIN;
                    }
                }
                if !collinear_proven {
                    return Ok(false);
                }
            } else {
                let r_slices = (g1 / (nl.max(1) * 3)).clamp(1, 4);
                const B_CAP: u8 = 16;
                let max_tree_edges = if nl >= 16_384 && k == 1 {
                    ((nl * 5) / 4).max(1024)
                } else {
                    ((nl * 3) / 2).max(1024)
                };
                let max_cyc_segs = (nl / 3).max(2048);
                let target_eff_sl = ((n / 6000).max(128 * k) / r_slices).max(96);

                let run_slice = |sl: usize| -> (Vec<f64>, u8) {
                    let s_lo = g1 * sl / r_slices;
                    let s_hi = g1 * (sl + 1) / r_slices;
                    if s_hi <= s_lo + 4 {
                        return (vec![0.0f64; dim_lb * dim_lb], 0);
                    }
                    let s_mid_cap = s_lo + ((s_hi - s_lo) * 3) / 5;
                    let mut t_par = vec![-1i32; nl];
                    let mut t_dep = vec![-1i32; nl];
                    // Compact `[i8; 16]` for year offsets (`|val| <= MAX_BFS_DEPTH = 100 < 127`) + `f64` for `k` regressors.
                    let mut t_phi_y = vec![[0i8; 16]; nl];
                    let mut t_phi_x = vec![0.0f64; nl * k];
                    let mut s_tree_end = s_mid_cap;

                    if k == 1 {
                        // For `k == 1`, pack `(ta, tb)` and `dx = x[cb] - x[ca]` directly during the
                        // sequential scan so BFS touches zero random `x`/`pk` DRAM cache lines.
                        let mut edges: Vec<(u32, u32, u16, f64)> =
                            Vec::with_capacity(max_tree_edges.min((s_mid_cap - s_lo) * 2));
                        let mut deg = vec![0u32; nl];
                        for s in s_lo..s_mid_cap {
                            let c0 = seg_off[s] as usize;
                            let c1 = seg_off[s + 1] as usize;
                            let mut prev_c = usize::MAX;
                            for c in c0..c1 {
                                if y[c] > 0.0 {
                                    if prev_c == usize::MAX {
                                        prev_c = c;
                                    } else {
                                        let (ta, fa) = cell_tf(prev_c);
                                        let (tb, fb) = cell_tf(c);
                                        if fa != fb {
                                            let tatb = ((ta as u16) << 8) | (tb as u16);
                                            edges.push((fa as u32, fb as u32, tatb, x[c] - x[prev_c]));
                                            deg[fa] += 1;
                                            deg[fb] += 1;
                                        }
                                        prev_c = usize::MAX;
                                    }
                                }
                            }
                            if edges.len() >= max_tree_edges {
                                s_tree_end = s + 1;
                                break;
                            }
                        }
                        if edges.is_empty() {
                            return (vec![0.0f64; dim_lb * dim_lb], 0);
                        }
                        let mut start = 0usize;
                        let mut best_deg = 0u32;
                        let mut csr_off = vec![0u32; nl + 1];
                        for f in 0..nl {
                            let d = deg[f];
                            if d > best_deg {
                                best_deg = d;
                                start = f;
                            }
                            csr_off[f + 1] = csr_off[f] + d;
                        }
                        if best_deg == 0 {
                            return (vec![0.0f64; dim_lb * dim_lb], 0);
                        }
                        let mut cursor = csr_off[..nl].to_vec();
                        let mut csr_adj = vec![(0u32, 0u16, 0.0f64); csr_off[nl] as usize];
                        for &(fa, fb, tatb, dx) in &edges {
                            let pa = cursor[fa as usize] as usize;
                            cursor[fa as usize] += 1;
                            csr_adj[pa] = (fb, tatb, dx);
                            let pb = cursor[fb as usize] as usize;
                            cursor[fb as usize] += 1;
                            let tbta = (tatb >> 8) | ((tatb & 0xff) << 8);
                            csr_adj[pb] = (fa, tbta, -dx);
                        }
                        drop(edges);
                        drop(cursor);
                        drop(deg);

                        let mut queue = Vec::with_capacity(nl);
                        t_par[start] = start as i32;
                        t_dep[start] = 0;
                        queue.push(start as u32);
                        let mut head = 0usize;
                        while head < queue.len() {
                            let u = queue[head] as usize;
                            head += 1;
                            let du = t_dep[u] + 1;
                            if du > MAX_BFS_DEPTH {
                                continue;
                            }
                            let py_u = t_phi_y[u];
                            let px_u = t_phi_x[u];
                            let a0 = csr_off[u] as usize;
                            let a1 = csr_off[u + 1] as usize;
                            for &(v_u32, tatb, dx) in &csr_adj[a0..a1] {
                                let v = v_u32 as usize;
                                if t_dep[v] < 0 {
                                    t_dep[v] = du;
                                    t_par[v] = u as i32;
                                    let ta = (tatb >> 8) as usize;
                                    let tb = (tatb & 0xff) as usize;
                                    let mut py_v = py_u;
                                    if tb > 0 {
                                        py_v[tb - 1] += 1;
                                    }
                                    if ta > 0 {
                                        py_v[ta - 1] -= 1;
                                    }
                                    t_phi_y[v] = py_v;
                                    t_phi_x[v] = px_u + dx;
                                    queue.push(v_u32);
                                }
                            }
                        }
                    } else {
                        // Collect strictly observation-disjoint `P`-pairs `(c0, c1), (c2, c3), ...` up to `max_tree_edges`.
                        let mut edges: Vec<(u32, u32, u32, u32)> =
                            Vec::with_capacity(max_tree_edges.min((s_mid_cap - s_lo) * 2));
                        let mut deg = vec![0u32; nl];
                        for s in s_lo..s_mid_cap {
                            let c0 = seg_off[s] as usize;
                            let c1 = seg_off[s + 1] as usize;
                            let mut prev_c = usize::MAX;
                            for c in c0..c1 {
                                if y[c] > 0.0 {
                                    if prev_c == usize::MAX {
                                        prev_c = c;
                                    } else {
                                        let (_, fa) = cell_tf(prev_c);
                                        let (_, fb) = cell_tf(c);
                                        if fa != fb {
                                            edges.push((fa as u32, fb as u32, prev_c as u32, c as u32));
                                            deg[fa] += 1;
                                            deg[fb] += 1;
                                        }
                                        prev_c = usize::MAX;
                                    }
                                }
                            }
                            if edges.len() >= max_tree_edges {
                                s_tree_end = s + 1;
                                break;
                            }
                        }
                        if edges.is_empty() {
                            return (vec![0.0f64; dim_lb * dim_lb], 0);
                        }
                        let mut start = 0usize;
                        let mut best_deg = 0u32;
                        let mut csr_off = vec![0u32; nl + 1];
                        for f in 0..nl {
                            let d = deg[f];
                            if d > best_deg {
                                best_deg = d;
                                start = f;
                            }
                            csr_off[f + 1] = csr_off[f] + d;
                        }
                        if best_deg == 0 {
                            return (vec![0.0f64; dim_lb * dim_lb], 0);
                        }
                        let mut cursor = csr_off[..nl].to_vec();
                        let mut csr_adj = vec![(0u32, 0u32, 0u32); csr_off[nl] as usize];
                        for &(fa, fb, ca, cb) in &edges {
                            let pa = cursor[fa as usize] as usize;
                            cursor[fa as usize] += 1;
                            csr_adj[pa] = (fb, ca, cb);
                            let pb = cursor[fb as usize] as usize;
                            cursor[fb as usize] += 1;
                            csr_adj[pb] = (fa, cb, ca);
                        }
                        drop(edges);
                        drop(cursor);
                        drop(deg);

                        let mut queue = Vec::with_capacity(nl);
                        t_par[start] = start as i32;
                        t_dep[start] = 0;
                        queue.push(start as u32);
                        let mut head = 0usize;
                        while head < queue.len() {
                            let u = queue[head] as usize;
                            head += 1;
                            let du = t_dep[u] + 1;
                            if du > MAX_BFS_DEPTH {
                                continue;
                            }
                            let py_u = t_phi_y[u];
                            let u_x = u * k;
                            let a0 = csr_off[u] as usize;
                            let a1 = csr_off[u + 1] as usize;
                            for &(v_u32, ca_u32, cb_u32) in &csr_adj[a0..a1] {
                                let v = v_u32 as usize;
                                if t_dep[v] < 0 {
                                    t_dep[v] = du;
                                    t_par[v] = u as i32;
                                    let ca = ca_u32 as usize;
                                    let cb = cb_u32 as usize;
                                    let (ta, _) = cell_tf(ca);
                                    let (tb, _) = cell_tf(cb);
                                    let mut py_v = py_u;
                                    if tb > 0 {
                                        py_v[tb - 1] += 1;
                                    }
                                    if ta > 0 {
                                        py_v[ta - 1] -= 1;
                                    }
                                    t_phi_y[v] = py_v;
                                    let v_x = v * k;
                                    for j in 0..k {
                                        t_phi_x[v_x + j] = t_phi_x[u_x + j] + (x[cb * k + j] - x[ca * k + j]);
                                    }
                                    queue.push(v_u32);
                                }
                            }
                        }
                    }

                    let mut uses = vec![0u8; nl];
                    let mut max_use = 0u8;
                    let mut n_cyc_sl = 0usize;
                    let mut m_loc = vec![0.0f64; dim_lb * dim_lb];
                    let mut p_nodes = [0usize; MAX_PATH_LEN + 1];
                    let mut w_v = [0.0f64; 32];
                    let s_cyc_end = (s_tree_end + max_cyc_segs).min(s_hi);
                    for s in s_tree_end..s_cyc_end {
                        let c0 = seg_off[s] as usize;
                        let c1 = seg_off[s + 1] as usize;
                        let mut ca = usize::MAX;
                        let mut fa = 0usize;
                        let mut ta = 0usize;
                        for c in c0..c1 {
                            if y[c] <= 0.0 {
                                continue;
                            }
                            if ca == usize::MAX {
                                ca = c;
                                (ta, fa) = cell_tf(c);
                                if t_dep[fa] < 0 || uses[fa] >= B_CAP {
                                    ca = usize::MAX;
                                }
                                continue;
                            }
                            let (tb, fb) = cell_tf(c);
                            if fb == fa || t_dep[fb] < 0 || uses[fb] >= B_CAP {
                                continue;
                            }
                            let mut u = fa;
                            let mut v = fb;
                            let mut plen = 0usize;
                            let mut ok = true;
                            while u != v {
                                if plen >= MAX_PATH_LEN {
                                    ok = false;
                                    break;
                                }
                                if t_dep[u] >= t_dep[v] {
                                    if uses[u] >= B_CAP {
                                        ok = false;
                                        break;
                                    }
                                    p_nodes[plen] = u;
                                    plen += 1;
                                    u = t_par[u] as usize;
                                } else {
                                    if uses[v] >= B_CAP {
                                        ok = false;
                                        break;
                                    }
                                    p_nodes[plen] = v;
                                    plen += 1;
                                    v = t_par[v] as usize;
                                }
                            }
                            if ok {
                                for &nd in &p_nodes[..plen] {
                                    uses[nd] += 1;
                                    if uses[nd] > max_use {
                                        max_use = uses[nd];
                                    }
                                }
                                let inv_sq = 1.0 / (2.0 * (plen + 1) as f64);
                                let pya = &t_phi_y[fa];
                                let pyb = &t_phi_y[fb];
                                for d in 0..dim_y {
                                    w_v[d] = (pya[d] as i32 - pyb[d] as i32) as f64;
                                }
                                if tb > 0 {
                                    w_v[tb - 1] += 1.0;
                                }
                                if ta > 0 {
                                    w_v[ta - 1] -= 1.0;
                                }
                                let fa_x = fa * k;
                                let fb_x = fb * k;
                                for j in 0..k {
                                    w_v[dim_y + j] = (t_phi_x[fa_x + j] - t_phi_x[fb_x + j]) + (x[c * k + j] - x[ca * k + j]);
                                }
                                for a in 0..dim_lb {
                                    let wa = w_v[a] * inv_sq;
                                    for b in a..dim_lb {
                                        m_loc[a * dim_lb + b] += wa * w_v[b];
                                    }
                                }
                                n_cyc_sl += 1;
                                break; // At most 1 cycle per segment -> every non-tree obs has use <= 1.
                            }
                        }
                        if n_cyc_sl >= target_eff_sl * (max_use.max(1) as usize) {
                            break;
                        }
                    }
                    (m_loc, max_use)
                };

                let slice_out: Vec<(Vec<f64>, u8)> = if r_slices <= 1 || pool.threads() <= 1 {
                    (0..r_slices).map(run_slice).collect()
                } else {
                    par::par_map_strided(pool, r_slices, run_slice)
                };
                let mut m_lb = vec![0.0f64; dim_lb * dim_lb];
                let mut d_max = 1u8;
                for (ml, mu) in slice_out {
                    if mu > d_max {
                        d_max = mu;
                    }
                    for a in 0..dim_lb {
                        for b in a..dim_lb {
                            m_lb[a * dim_lb + b] += ml[a * dim_lb + b];
                        }
                    }
                }
                let inv_d = 1.0 / (d_max as f64);
                for a in 0..dim_lb {
                    m_lb[a * dim_lb + a] *= inv_d;
                    for b in (a + 1)..dim_lb {
                        let v = m_lb[a * dim_lb + b] * inv_d;
                        m_lb[a * dim_lb + b] = v;
                        m_lb[b * dim_lb + a] = v;
                    }
                }
                if let Some(g_lb) = schur_complement_bb(&m_lb, dim_y, k) {
                    collinear_proven = scaled_chol_min_diag_sq(&g_lb, k, xs) > LOEWNER_COL_MARGIN;
                }
                if !collinear_proven {
                    return Ok(false);
                }
            }
        }
    }

    if ctx.verbose >= 2 {
        ctx.log(&format!(
            "fixreg: sep: combinatorial cert (d_null={}, b_short={}, {:.4}s)",
            d_null_logged,
            b_zero_proven,
            t_start.elapsed().as_secs_f64()
        ));
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn permute_glm_data(d: &GlmData, order: &[u32]) -> GlmData {
        let mut y = Vec::with_capacity(d.n);
        let mut x = Vec::with_capacity(d.n * d.k);
        for &src in order {
            let s = src as usize;
            y.push(d.y[s]);
            if d.k > 0 {
                x.extend_from_slice(&d.x[s * d.k..(s + 1) * d.k]);
            }
        }
        GlmData {
            family: d.family,
            n: d.n,
            y,
            k: d.k,
            x,
            cols: d.cols.clone(),
            sd_x: d.sd_x.clone(),
            center: d.center.clone(),
            off: None,
            tw: None,
            pre_const_lny: None, raw: None,
        }
    }

    /// Two crossed fixed effects, `k` regressors, most of which the fixed effects span where y > 0 and
    /// which lean to one side where y = 0, and starting values for all rows with y = 0.
    fn random_candidates(seed: u64, n: usize, k: usize) -> (Vec<crate::session::Term>, GlmData, Vec<f64>) {
        let mut rng = crate::rng::SplitMix64::new(seed);
        let mut below = |m: usize| (rng.next_f64() * m as f64) as usize;
        let y: Vec<f64> = (0..n).map(|_| if below(10) < 4 { 0.0 } else { 1.0 + below(5) as f64 }).collect();
        let term = |codes: Vec<u32>, g: usize| crate::session::Term {
            factors: vec![0],
            codes: codes.into(),
            g,
            intercept: true,
            slopes: Vec::new(),
            slope_vars: Vec::new(),
            save: false,
        };
        let (g1, g2) = (n / 8, 5);
        let terms = vec![term((0..n).map(|i| (i % g1) as u32).collect(), g1), term((0..n).map(|i| if i < g2 { i } else { below(g2) } as u32).collect(), g2)];
        let mut x = vec![0.0; n * k];
        for j in 0..k {
            let (spanned, other_side) = (below(4) > 0, [1000, 60, 30][below(3)]);
            let shift: Vec<f64> = (0..g1).map(|_| below(5) as f64).collect();
            for (i, &y) in y.iter().enumerate() {
                let own = if y == 0.0 { below(3) as f64 * if below(other_side) == 0 { -1.0 } else { 1.0 } } else if spanned { 0.0 } else { below(3) as f64 };
                x[i * k + j] = own + shift[i % g1];
            }
        }
        let cand = y.iter().map(|&y| if y == 0.0 { 0.1 + below(1000) as f64 / 500.0 } else { 0.0 }).collect();
        let d = GlmData { family: crate::api::Family::Poisson, n, y, k, x, cols: (0..k).collect(), sd_x: vec![1.0; k], center: vec![0.0; k], off: None, tw: None, pre_const_lny: None, raw: None };
        (terms, d, cand)
    }

    /// The iterative search, which only many candidates need, against the exact method.
    #[test]
    fn iterative_and_exact_certificates_agree() {
        use crate::solve::{FeSolver, SolverConfig};
        let (mut separated, mut none, mut unclear) = (0, 0, 0);
        for seed in 0..150u64 {
            let (terms, d, cand) = random_candidates(seed, 60 + 20 * (seed as usize % 5), 1 + seed as usize % 4);
            crate::par::with_pool(1 + seed as usize % 3, |pool| {
                let ctx = Ctx::quiet(1);
                let mut fe = FeSolver::new(&terms, None, d.n, SolverConfig::default(), pool, &ctx).unwrap();
                let order = fe.row_order().to_vec();
                let d = permute_glm_data(&d, &order);
                let cand: Vec<f64> = order.iter().map(|&i| cand[i as usize]).collect();
                let hold = EPS1.powf(-0.5).ceil();
                let mut by = |small: usize| certify_holding(&mut fe, &d, &cand, hold, small, 5000, true, pool, &ctx).unwrap().0;
                match (by(usize::MAX), by(0)) {
                    (Certified::Separated(a), Certified::Separated(z)) => {
                        assert_eq!(a.iter().map(|a| *a > 0.0).collect::<Vec<_>>(), z.iter().map(|z| *z > 0.0).collect::<Vec<_>>(), "seed {seed}");
                        assert!(z.iter().zip(&d.y).all(|(&z, &y)| z >= 0.0 && (y == 0.0 || z == 0.0)));
                        separated += 1;
                    }
                    (Certified::Nothing, Certified::Nothing) => none += 1,
                    // The search may give up, which the fit then reports.
                    (exact, Certified::Unclear(_)) if !matches!(exact, Certified::Unclear(_)) => unclear += 1,
                    (a, b) => panic!("seed {seed}: exact {}, iterative {}", name(&a), name(&b)),
                }
            })
            .unwrap();
        }
        eprintln!("{separated} separated, {none} not, {unclear} left open by the search");
        assert!(separated >= 20 && none >= 20 && unclear <= 3, "{separated} separated, {none} not, {unclear} open");
    }

    fn name(c: &Certified) -> &'static str {
        match c {
            Certified::Separated(..) => "separated",
            Certified::Nothing => "nothing",
            Certified::Unclear(_) => "unclear",
            Certified::Doubtful(_) => "doubtful",
        }
    }

    /// More candidates than the exact method takes, of which the regressor separates a known part:
    /// it is 0 where y > 0 and has both signs next to it only on the other candidates.
    #[test]
    fn many_candidates_are_told_apart() {
        use crate::solve::{FeSolver, SolverConfig};
        for (seed, one_sided) in [(1u64, true), (2, true), (3, false)] {
            let n = 4000;
            let (terms, mut d, mut cand) = random_candidates(seed, n, 2);
            // No level without positive outcomes.
            d.y[..n / 8].fill(1.0);
            cand[..n / 8].fill(0.0);
            let mut rng = crate::rng::SplitMix64::new(seed + 100);
            let mut sep = vec![false; n];
            for i in 0..n {
                let zero = d.y[i] == 0.0;
                sep[i] = zero && one_sided && i % 7 == 0;
                d.x[2 * i] = if sep[i] || (zero && !one_sided && i % 7 == 0) { 1.0 + rng.next_f64() } else { 0.0 };
                if !one_sided && i % 14 == 0 {
                    d.x[2 * i] = -d.x[2 * i];
                }
                d.x[2 * i + 1] = rng.next_f64() - 0.5;
            }
            assert!(cand.iter().filter(|&&c| c > 0.0).count() > 4 * CERT_SMALL);
            for threads in [1, 4] {
                crate::par::with_pool(threads, |pool| {
                    let ctx = Ctx::quiet(threads);
                    let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                    let order = fe.row_order().to_vec();
                    let d = permute_glm_data(&d, &order);
                    let cand: Vec<f64> = order.iter().map(|&i| cand[i as usize]).collect();
                    let want: Vec<bool> = order.iter().map(|&i| sep[i as usize]).collect();
                    match certify_candidates(&mut fe, &d, &cand, None, 5000, true, pool, &ctx).unwrap() {
                        Certified::Separated(z) if one_sided => assert_eq!(z.iter().map(|z| *z > 0.0).collect::<Vec<_>>(), want, "seed {seed}"),
                        Certified::Nothing if !one_sided => {}
                        other => panic!("seed {seed}: {}", name(&other)),
                    }
                })
                .unwrap();
            }
        }
    }

    /// The value where y > 0 may be any, one per level with fixed effects, but 0 without a constant; a
    /// difference by rounding is none; and a single row on the other side is enough for a maximum.
    #[test]
    fn one_regressor_separates_rows_whatever_their_values() {
        // Four rows of each of three levels, the first two with y > 0.
        let (n, codes) = (12, [0u32, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
        let y: Vec<f64> = (0..n).map(|i| if i % 4 < 2 { 1.0 } else { 0.0 }).collect();
        let order: Vec<u32> = (0..n as u32).collect();
        let noise: Vec<f64> = (0..n).map(|i| (i as f64 * 1.3).sin()).collect();
        let check = |x: [f64; 12], fe: bool, constant: bool| {
            let rows = x.iter().zip(&noise).flat_map(|(x, e)| [*e, *x]).collect();
            let d = GlmData { y: y.clone(), x: rows, tw: None, off: None, n, k: 2, cols: vec![0, 1], sd_x: vec![1.0; 2], center: vec![0.0; 2], family: crate::api::Family::Poisson, pre_const_lny: None, raw: None };
            let levels = if fe { Some((&codes[..], 3)) } else { None };
            by_one_regressor(&d, &[levels], &order, constant).map(|z| (0..n).filter(|&i| z[i] > 0.0).collect::<Vec<_>>())
        };
        let zeros = [0.0, 0.0, 1e-10, 180.0, 0.0, 0.0, 0.0, 1e-3, 0.0, 0.0, 7.0, 0.0];
        assert_eq!(check(zeros, false, false), Some(vec![2, 3, 7, 10]));
        assert_eq!(check(zeros, true, true), Some(vec![2, 3, 7, 10]));
        assert_eq!(check(zeros.map(|x| -x), false, false), Some(vec![2, 3, 7, 10]));
        let fives = zeros.map(|x| 5.0 - x);
        assert_eq!(check(fives, false, true), Some(vec![2, 3, 7, 10]));
        assert_eq!(check(fives, false, false), None);
        // A value of its own in each level. Next to 1e6, 1e-10 is rounding.
        for (large, want) in [(1e3, vec![2, 3, 7, 10]), (1e6, vec![3, 7, 10])] {
            let mut by_level = zeros;
            (0..n).for_each(|i| by_level[i] += [0.3, -2.0, large][codes[i] as usize]);
            assert_eq!(check(by_level, true, true), Some(want));
            assert_eq!(check(by_level, false, true), None);
        }
        // Both sides, and different values where y > 0.
        let (mut both, mut varies) = (zeros, zeros);
        (both[6], varies[5]) = (-1e-9, 1e-9);
        assert_eq!(check(both, true, true), None);
        assert_eq!(check(varies, true, true), None);
        // Only rounding: 0.1 + 0.2 for 0.3.
        let mut rounded = [0.3; 12];
        rounded[6] = 0.1 + 0.2;
        assert!(rounded[6] > 0.3);
        assert_eq!(check(rounded, false, true), None);
        rounded[10] = 0.4;
        assert_eq!(check(rounded, false, true), Some(vec![10]));
    }

    #[test]
    fn combinatorial_no_sep_cert_handles_random_banded_apc_separated_and_collinear() {
        use crate::api::Family;
        use crate::session::Term;
        use crate::solve::{FeSolver, SolverConfig};

        let mk_term = |codes: Vec<u32>, g: usize| Term {
            factors: vec![0],
            codes: codes.into(),
            g,
            intercept: true,
            slopes: Vec::new(),
            slope_vars: Vec::new(),
            save: false,
        };
        let mut rng = 0x51a7_cafe_1234_5678_u64;
        let mut next_u = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        // Case A: Random 3-way FE (`fx_simple`-like, full rank M_cyc, Stage 3 BFS Loewner bound).
        {
            let g1 = 1200usize;
            let ks = 10usize;
            let nl = 80usize;
            let n = g1 * ks;
            let k = 2usize;
            let mut f1 = Vec::with_capacity(n);
            let mut f2 = Vec::with_capacity(n);
            let mut f3 = Vec::with_capacity(n);
            let mut y = Vec::with_capacity(n);
            let mut x = Vec::with_capacity(n * k);
            for s in 0..g1 {
                for t in 0..ks {
                    f1.push(s as u32);
                    f2.push(t as u32);
                    f3.push((next_u() as usize % nl) as u32);
                    // Ensure at least 4 positive rows per segment and ~50% boundary rows.
                    let pos = t < 4 || (next_u() & 1) == 0;
                    y.push(if pos { 1.0 + (next_u() % 5) as f64 } else { 0.0 });
                    for _ in 0..k {
                        x.push((((next_u() as f64) / (u32::MAX as f64)) - 0.5) * 2.0);
                    }
                }
            }
            let terms = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3, nl)];
            let d = GlmData { y, x, tw: None, off: None, n, k, cols: (0..k).collect(), sd_x: vec![1.0; k], center: vec![0.0; k], family: Family::Poisson, pre_const_lny: None, raw: None };
            for threads in [1usize, 4usize] {
                crate::par::with_pool(threads, |pool| {
                    let ctx = Ctx::quiet(threads);
                    let fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                    let d_ord = permute_glm_data(&d, fe.row_order());
                    let xs: Vec<f64> = (0..k).map(|j| (0..n).map(|i| d_ord.x[i * k + j].powi(2)).sum()).collect();
                    assert!(
                        try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                        "random 3-way FE full-rank case should certify (T={threads})"
                    );
                })
                .unwrap();
            }
        }

        // Case B: Banded age-period-cohort (`fx_difficult`-like, `f = r0 + t`, 1-D exact nullspace in M_yy).
        {
            let g1 = 1500usize;
            let ks = 10usize;
            let nl = 90usize;
            let n = g1 * ks;
            let k = 2usize;
            let mut f1 = Vec::with_capacity(n);
            let mut f2 = Vec::with_capacity(n);
            let mut f3 = Vec::with_capacity(n);
            let mut y = Vec::with_capacity(n);
            let mut x = Vec::with_capacity(n * k);
            for s in 0..g1 {
                let r0 = s % (nl - ks);
                for t in 0..ks {
                    f1.push(s as u32);
                    f2.push(t as u32);
                    f3.push((r0 + t) as u32);
                    let pos = t == 0 || t == 5 || (next_u() % 3 == 0);
                    y.push(if pos { 1.0 + (next_u() % 4) as f64 } else { 0.0 });
                    for _ in 0..k {
                        x.push((((next_u() as f64) / (u32::MAX as f64)) - 0.5) * 2.0);
                    }
                }
            }
            let terms_ok = vec![mk_term(f1.clone(), g1), mk_term(f2.clone(), ks), mk_term(f3.clone(), nl)];
            let d_ok = GlmData {
                y: y.clone(),
                x: x.clone(),
                tw: None,
                off: None,
                n,
                k,
                cols: (0..k).collect(),
                sd_x: vec![1.0; k],
                center: vec![0.0; k],
                family: Family::Poisson,
                pre_const_lny: None, raw: None,
            };
            crate::par::with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let fe = FeSolver::new(&terms_ok, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d_ok, fe.row_order());
                let xs: Vec<f64> = (0..k).map(|j| (0..n).map(|i| d_ord.x[i * k + j].powi(2)).sum()).collect();
                assert!(
                    try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                    "APC banded case (f = r0 + t) with no separation should certify via d_null=1"
                );
            })
            .unwrap();

            // Inject a TRUE separated boundary observation that violates `f = r0 + t` (`f3[idx] = r0 + t + 3`, y=0)!
            // With `d2[t] = t, d3[f] = -f, d1[s] = r0`, every `y > 0` obs has `d1+d2+d3 == 0`, while this `y == 0`
            // obs has `d1+d2+d3 = -3 != 0` (flip sign => `+3 > 0`, TRUE separation!).
            // The certificate MUST return `false`.
            let mut f3_sep = f3;
            let sep_idx = (0..n).find(|&i| y[i] == 0.0 && (f3_sep[i] as usize) + 3 < nl).unwrap();
            f3_sep[sep_idx] += 3;
            let terms_sep = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3_sep, nl)];
            crate::par::with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let fe = FeSolver::new(&terms_sep, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d_ok, fe.row_order());
                let xs: Vec<f64> = (0..k).map(|j| (0..n).map(|i| d_ord.x[i * k + j].powi(2)).sum()).collect();
                assert!(
                    !try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                    "APC violation separating a boundary row MUST NOT certify"
                );
            })
            .unwrap();
        }

        // Case C: Banded APC with rare late bounces (`fx_difficult_10M`-like):
        // C1: 99% of workers have `f = r0 + t`, 1% late workers (`s >= g1 - 12`) bounce by `-1` at `t >= 5`
        //     including positive cells -> `P`-witness refinement breaks the linear trend and proves `d_null = 0`.
        // C2: Same `f = r0 + t` on all `y > 0` cells, but late `y == 0` cells bounce by `-2` -> TRUE separation,
        //     so the certificate MUST return `false`.
        {
            let g1 = 1800usize;
            let ks = 10usize;
            let nl = 90usize;
            let n = g1 * ks;
            let k = 1usize;
            let mut f1 = Vec::with_capacity(n);
            let mut f2 = Vec::with_capacity(n);
            let mut f3_c1 = Vec::with_capacity(n);
            let mut f3_c2 = Vec::with_capacity(n);
            let mut y = Vec::with_capacity(n);
            let mut x = Vec::with_capacity(n * k);
            for s in 0..g1 {
                let r0 = s % (nl - ks);
                let bounce = s >= g1 - 12;
                let mut f_cur = r0;
                for t in 0..ks {
                    if t > 0 {
                        if bounce && t >= 5 && f_cur > 0 {
                            f_cur -= 1;
                        } else {
                            f_cur += 1;
                        }
                    }
                    let pos = t == 0 || t == 5 || t == 8 || (next_u() % 3 == 0);
                    let yv = if pos { 1.0 + (next_u() % 4) as f64 } else { 0.0 };
                    f1.push(s as u32);
                    f2.push(t as u32);
                    f3_c1.push(f_cur as u32);
                    let f_lin = r0 + t;
                    f3_c2.push(if bounce && !pos && t >= 5 && f_lin >= 2 {
                        (f_lin - 2) as u32
                    } else {
                        f_lin as u32
                    });
                    y.push(yv);
                    x.push((((next_u() as f64) / (u32::MAX as f64)) - 0.5) * 2.0);
                }
            }
            let terms_c1 = vec![mk_term(f1.clone(), g1), mk_term(f2.clone(), ks), mk_term(f3_c1, nl)];
            let d_ok = GlmData {
                y: y.clone(),
                x: x.clone(),
                tw: None,
                off: None,
                n,
                k,
                cols: vec![0],
                sd_x: vec![1.0],
                center: vec![0.0],
                family: Family::Poisson,
                pre_const_lny: None, raw: None,
            };
            for threads in [1usize, 4usize] {
                crate::par::with_pool(threads, |pool| {
                    let ctx = Ctx::quiet(threads);
                    let fe = FeSolver::new(&terms_c1, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                    let d_ord = permute_glm_data(&d_ok, fe.row_order());
                    let xs: Vec<f64> = vec![d_ord.x.iter().map(|v| v * v).sum()];
                    assert!(
                        try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                        "banded APC + positive late bounce must certify via P-witness refinement (T={threads})"
                    );
                })
                .unwrap();
            }
            // C2: boundary-only bounce violates linear trend on `B` while `P` obeys `f = r0 + t` -> MUST NOT certify.
            let terms_c2 = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3_c2, nl)];
            crate::par::with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let fe = FeSolver::new(&terms_c2, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d_ok, fe.row_order());
                let xs: Vec<f64> = vec![d_ord.x.iter().map(|v| v * v).sum()];
                assert!(
                    !try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                    "boundary-only bounce separating B rows MUST NOT certify"
                );
            })
            .unwrap();
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn p144_stage1a_scan_id10_avx2_edge_cases() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        let scalar_ref = |y: &[f64], s0: usize, n_segs: usize| -> (bool, usize, Vec<u32>) {
            let mut anc = vec![0u32; n_segs];
            let mut n_bnd = 0usize;
            for (off_s, slot) in anc.iter_mut().enumerate() {
                let c0 = (s0 + off_s) * 10;
                let mut ca_off = 10usize;
                let mut bad = false;
                for (i, &yv) in y[c0..c0 + 10].iter().enumerate() {
                    bad |= !(yv >= 0.0 && yv.is_finite());
                    if yv == 0.0 {
                        n_bnd += 1;
                    } else if ca_off == 10 {
                        ca_off = i;
                    }
                }
                if bad || ca_off == 10 {
                    return (false, 0, Vec::new());
                }
                *slot = (c0 + ca_off) as u32;
            }
            (true, n_bnd, anc)
        };
        // Valid segments with first positive at every position 0..10 and `-0.0` mixed in.
        let mut y = vec![0.0f64; 12 * 10];
        for s in 0..10 {
            y[s * 10 + s] = 1.5;
            if s > 0 {
                y[s * 10] = -0.0;
            }
        }
        y[10 * 10 + 9] = 1e-300;
        y[11 * 10 + 3] = 2.0;
        y[11 * 10 + 7] = 5.0;
        let (ok_s, nb_s, anc_s) = scalar_ref(&y, 2, 10);
        let mut anc_a = vec![0u32; 10];
        let (ok_a, nb_a) = unsafe { stage1a_scan_id10_avx2(y.as_ptr(), anc_a.as_mut_ptr(), 2, 10) };
        assert_eq!((ok_a, nb_a), (ok_s, nb_s));
        assert_eq!(anc_a, anc_s);

        // Reject invalid values in every lane 0..10 (NaN, +inf, -inf, negative, all-zero).
        for bad_val in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-300, -1.0] {
            for lane in 0..10 {
                let mut yb = vec![1.0f64; 20];
                yb[10 + lane] = bad_val;
                let (ok_s, _, _) = scalar_ref(&yb, 0, 2);
                let mut aa = vec![0u32; 2];
                let (ok_a, _) = unsafe { stage1a_scan_id10_avx2(yb.as_ptr(), aa.as_mut_ptr(), 0, 2) };
                assert!(!ok_s && !ok_a, "failed to reject {bad_val} at lane {lane}");
            }
        }
        let mut yz = vec![1.0f64; 20];
        yz[10..20].fill(-0.0);
        let mut aa = vec![0u32; 2];
        assert!(!unsafe { stage1a_scan_id10_avx2(yz.as_ptr(), aa.as_mut_ptr(), 0, 2) }.0);
    }

    #[test]
    fn p149_stage3_multisource_pigeonhole_bfs_cert_and_collinear_reject() {
        use crate::session::Term;
        use crate::solve::{FeSolver, Purpose, SolverConfig};

        let mk_term = |codes: Vec<u32>, g: usize| Term {
            factors: vec![0],
            codes: codes.into(),
            g,
            intercept: true,
            slopes: Vec::new(),
            slope_vars: Vec::new(),
            save: false,
        };
        let mut rng = 0x1490_babe_cafe_feed_u64;
        let mut next_u = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        // `nl = 16_384`, `g1 = 50_000`, `ks = 10` (`n = 500_000`) triggers BOTH `c1_u16` AND
        // Stage 3 Multi-Source Pigeonhole BFS (`k == 1 && nl >= 16_384 && g1 >= nl * 2`).
        let g1 = 50_000usize;
        let ks = 10usize;
        let nl = 16_384usize;
        let n = g1 * ks;
        let mut f1 = Vec::with_capacity(n);
        let mut f2 = Vec::with_capacity(n);
        let mut f3 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x_ok = Vec::with_capacity(n);
        let mut x_yr_corr = Vec::with_capacity(n);
        let mut x_yr_abs = Vec::with_capacity(n);
        let mut x_fe_abs = Vec::with_capacity(n);
        for s in 0..g1 {
            let s_eff = ((s % 97) as f64) * 0.1;
            for t in 0..ks {
                let firm = (next_u() as usize) % nl;
                f1.push(s as u32);
                f2.push(t as u32);
                f3.push(firm as u32);
                let pos = t == 0 || (next_u() % 5 != 0); // ~18% boundary zeros, >=1 pos per seg
                y.push(if pos { 1.0 + (next_u() % 4) as f64 } else { 0.0 });
                let noise = (((next_u() as f64) / (u32::MAX as f64)) - 0.5) * 2.0;
                x_ok.push(noise);
                x_yr_corr.push(0.3 * (t as f64 - 4.5) + noise);
                x_yr_abs.push((t as f64) * 1.5 - 3.0);
                x_fe_abs.push(s_eff + 0.7 * (t as f64) - 0.01 * ((firm % 113) as f64));
            }
        }
        let terms = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3, nl)];
        crate::par::with_pool(4, |pool| {
            let ctx = Ctx::quiet(4);
            let fe = FeSolver::new_with_opts_sorted(&terms, Some(&[true, false, false]), None, n, SolverConfig::default(), Purpose::Newton, pool, &ctx).unwrap();
            assert!(fe.structure().all_id10_nb2(), "expected fused id10 structure");
            let ord = fe.row_order();
            let perm = |v: &[f64]| -> Vec<f64> { ord.iter().map(|&i| v[i as usize]).collect() };
            let y_ord = perm(&y);
            let x_ok_ord = perm(&x_ok);
            let x_corr_ord = perm(&x_yr_corr);
            let x_yr_ord = perm(&x_yr_abs);
            let x_fe_ord = perm(&x_fe_abs);
            let xs_ok = [x_ok_ord.iter().map(|v| v * v).sum::<f64>()];
            let xs_corr = [x_corr_ord.iter().map(|v| v * v).sum::<f64>()];
            let xs_yr = [x_yr_ord.iter().map(|v| v * v).sum::<f64>()];
            let xs_fe = [x_fe_ord.iter().map(|v| v * v).sum::<f64>()];

            assert!(
                try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_ok_ord, 1, Some(&xs_ok), pool, &ctx).unwrap(),
                "multi-source Pigeonhole BFS should certify full-rank k=1 nl=16384 graph (T=4)"
            );
            assert!(fe.structure().c1_id10_u16_cached().is_some(), "expected c1_u16 to be warmed by cert");
            assert!(
                try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_corr_ord, 1, Some(&xs_corr), pool, &ctx).unwrap(),
                "multi-source Pigeonhole BFS should certify year-correlated full-rank x"
            );
            assert!(
                !try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_yr_ord, 1, Some(&xs_yr), pool, &ctx).unwrap(),
                "year-absorbed x MUST NOT certify"
            );
            assert!(
                !try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_fe_ord, 1, Some(&xs_fe), pool, &ctx).unwrap(),
                "3-way FE-absorbed x MUST NOT certify"
            );

            crate::par::with_pool(1, |pool1| {
                let ctx1 = Ctx::quiet(1);
                assert!(
                    try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_ok_ord, 1, Some(&xs_ok), pool1, &ctx1).unwrap(),
                    "multi-source Pigeonhole BFS should also certify at T=1"
                );
            })
            .unwrap();
        })
        .unwrap();
    }

    #[test]
    fn p153_reg2_seed_avx2_parity_and_contig10_probe_skip() {
        use crate::session::Term;
        use crate::solve::{FeSolver, Purpose, SolverConfig};

        let mk_term = |codes: Vec<u32>, g: usize| Term {
            factors: vec![0],
            codes: codes.into(),
            g,
            intercept: true,
            slopes: Vec::new(),
            slope_vars: Vec::new(),
            save: false,
        };
        let mut rng = 0x1530_cafe_babe_d00d_u64;
        let mut next_u = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng >> 32
        };

        // Banded `contig10` graph (`firm = r0 + t`, `g1 = 50_000 > nl * 4`, `nl = 5_000 > SMALL_LIMIT`,
        // `ks = 10`, `n = 500_000` so `nb == 2`, `packed_nb2`, and `c1_u16` activate): exercises
        // Regime 2 (`b_short = true`), `s_init = nl`, `reg2_seed_id10_c16_avx2`, `r0_ok_bits` before
        // `probe_wits`, and `fast_id10_c16` in `check_pb_part`.
        let g1 = 50_000usize;
        let ks = 10usize;
        let nl = 5_000usize;
        let n = g1 * ks;
        let mut f1 = Vec::with_capacity(n);
        let mut f2 = Vec::with_capacity(n);
        let mut f3 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x = Vec::with_capacity(n);
        for s in 0..g1 {
            let r0 = (s * (nl - 10)) / g1;
            for t in 0..ks {
                f1.push(s as u32);
                f2.push(t as u32);
                f3.push((r0 + t) as u32);
                let pos = t == 0 || (next_u() % 3 != 0);
                y.push(if pos { 1.0 + (next_u() % 5) as f64 } else { 0.0 });
                x.push((((next_u() as f64) / (u32::MAX as f64)) - 0.5) * 2.0);
            }
        }
        let terms = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3, nl)];
        crate::par::with_pool(4, |pool| {
            let ctx = Ctx::quiet(4);
            let fe = FeSolver::new_with_opts_sorted(&terms, Some(&[true, false, false]), None, n, SolverConfig::default(), Purpose::Newton, pool, &ctx).unwrap();
            assert!(fe.structure().all_id10_nb2());
            let ord = fe.row_order();
            let y_ord: Vec<f64> = ord.iter().map(|&i| y[i as usize]).collect();
            let x_ord: Vec<f64> = ord.iter().map(|&i| x[i as usize]).collect();
            let xs = [x_ord.iter().map(|v| v * v).sum::<f64>()];

            assert!(
                try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_ord, 1, Some(&xs), pool, &ctx).unwrap(),
                "banded contig10 graph with d_null=1 should certify at T=4"
            );

            // Direct bit-for-bit parity check between `reg2_seed_id10_c16_avx2` and scalar loop.
            #[cfg(target_arch = "x86_64")]
            if par::has_avx2_fma() {
                let c1 = fe.structure().c1_id10_u16(pool).unwrap();
                let mut anc = vec![0u32; g1];
                for s in 0..g1 {
                    let c0 = s * 10;
                    let off = (0..10).find(|&t| y_ord[c0 + t] > 0.0).unwrap();
                    anc[s] = (c0 + off) as u32;
                }
                let dim_y = ks - 1;
                let stride = (g1 / nl.max(16_384).min(g1)).max(1);
                let mut p_avx = vec![-1i32; nl];
                let mut s_avx = vec![0u32; nl];
                let mut phi_avx = vec![0.0f64; nl * dim_y];
                let mut pb_avx = Vec::with_capacity(64);
                let mut m_avx = vec![0.0f64; dim_y * dim_y];
                let (mut fs_a, mut fu_a, mut nc_a) = (0usize, 0usize, 0usize);
                unsafe {
                    reg2_seed_id10_c16_avx2(
                        g1, nl, stride, dim_y, 8_000, &y_ord, c1, &anc, &mut p_avx, &mut s_avx, &mut phi_avx,
                        &mut pb_avx, &mut m_avx, &mut fs_a, &mut fu_a, &mut nc_a,
                    );
                }
                let mut p_ref = vec![-1i32; nl];
                let mut s_ref = vec![0u32; nl];
                let mut phi_ref = vec![0.0f64; nl * dim_y];
                let mut pb_ref = Vec::with_capacity(64);
                let mut m_ref = vec![0.0f64; dim_y * dim_y];
                let (mut fs_r, mut fu_r, mut nc_r) = (0usize, 0usize, 0usize);
                let mut v_edge = [0.0f64; 16];
                let mut w_cyc = [0.0f64; 16];
                let mut s_seed = 0usize;
                while s_seed < g1 {
                    let c0 = s_seed * 10;
                    let ca = anc[s_seed] as usize;
                    let ta = ca - c0;
                    let fa = c1[ca] as usize;
                    if p_ref[fa] < 0 {
                        p_ref[fa] = fa as i32;
                        s_ref[fa] = 1;
                        fs_r += 1;
                    }
                    for c in (ca + 1)..(c0 + 10) {
                        if y_ord[c] <= 0.0 {
                            continue;
                        }
                        let tb = c - c0;
                        let fb = c1[c] as usize;
                        if p_ref[fb] < 0 {
                            p_ref[fb] = fb as i32;
                            s_ref[fb] = 1;
                            fs_r += 1;
                        }
                        if nc_r >= 8_000 && p_ref[fa] == p_ref[fb] {
                            continue;
                        }
                        let ra = find_w(fa, dim_y, &mut p_ref, &mut phi_ref, &mut pb_ref);
                        let rb = find_w(fb, dim_y, &mut p_ref, &mut phi_ref, &mut pb_ref);
                        if ra != rb {
                            for d in 0..dim_y {
                                v_edge[d] = 0.0;
                            }
                            if tb > 0 {
                                v_edge[tb - 1] += 1.0;
                            }
                            if ta > 0 {
                                v_edge[ta - 1] -= 1.0;
                            }
                            let pa_off = fa * dim_y;
                            let pb_off = fb * dim_y;
                            fu_r += 1;
                            if s_ref[ra] < s_ref[rb] {
                                p_ref[ra] = rb as i32;
                                s_ref[rb] += s_ref[ra];
                                let r_off = ra * dim_y;
                                for d in 0..dim_y {
                                    phi_ref[r_off + d] = phi_ref[pb_off + d] - phi_ref[pa_off + d] - v_edge[d];
                                }
                            } else {
                                p_ref[rb] = ra as i32;
                                s_ref[ra] += s_ref[rb];
                                let r_off = rb * dim_y;
                                for d in 0..dim_y {
                                    phi_ref[r_off + d] = v_edge[d] + phi_ref[pa_off + d] - phi_ref[pb_off + d];
                                }
                            }
                        } else if nc_r < 8_000 {
                            let pa_off = fa * dim_y;
                            let pb_off = fb * dim_y;
                            for d in 0..dim_y {
                                w_cyc[d] = phi_ref[pa_off + d] - phi_ref[pb_off + d];
                            }
                            if tb > 0 {
                                w_cyc[tb - 1] += 1.0;
                            }
                            if ta > 0 {
                                w_cyc[ta - 1] -= 1.0;
                            }
                            let mut sq = 0.0f64;
                            for d in 0..dim_y {
                                sq += w_cyc[d] * w_cyc[d];
                            }
                            if sq > 0.0 {
                                let inv_sq = 1.0 / sq;
                                for a in 0..dim_y {
                                    let wa = w_cyc[a] * inv_sq;
                                    for b in a..dim_y {
                                        m_ref[a * dim_y + b] += wa * w_cyc[b];
                                    }
                                }
                                nc_r += 1;
                            }
                        }
                    }
                    if fs_r == nl && fu_r == nl - 1 && nc_r >= 8_000 {
                        break;
                    }
                    s_seed += stride;
                }
                assert_eq!((fs_a, fu_a, nc_a), (fs_r, fu_r, nc_r));
                assert_eq!(p_avx, p_ref);
                assert_eq!(s_avx, s_ref);
                assert_eq!(phi_avx, phi_ref);
                assert_eq!(m_avx, m_ref);
            }

            // Flip a single firm's last year to create a true separating boundary zero on an
            // off-diagonal cell violating the linear trend: must NOT certify.
            let mut y_sep = y_ord.clone();
            for s in 0..g1 {
                let c0 = s * 10;
                if fe.structure().c1_id10_u16(pool).unwrap()[c0] == 0 {
                    y_sep[c0] = 0.0;
                }
            }
            assert!(
                !try_combinatorial_no_sep_cert(fe.structure(), &y_sep, &x_ord, 1, Some(&xs), pool, &ctx).unwrap(),
                "separated boundary firm MUST NOT certify"
            );

            crate::par::with_pool(1, |pool1| {
                let ctx1 = Ctx::quiet(1);
                assert!(
                    try_combinatorial_no_sep_cert(fe.structure(), &y_ord, &x_ord, 1, Some(&xs), pool1, &ctx1).unwrap(),
                    "banded contig10 graph should also certify at T=1"
                );
            })
            .unwrap();
        })
        .unwrap();
    }
}
