//! Lockstep preconditioned conjugate gradient over R columns (plan D5).
//!
//! Each column keeps its own scalars. Column j stops when the Hestenes-Stiefel window estimate
//! sum_{i=k-d}^{k-1} gamma_i rho_i (a lower bound on ||x* - x_{k-d}||^2_S = W-norm error of the residualized
//! column) falls below max(tol^2*SS_k, (1e-13)^2*SS_0). With an exact preconditioner (M = S on the
//! whole reduced space, a reflexive generalized inverse) the solution is x + M^-1 (rhs - S x): it
//! is applied directly, with no matvec or stopping check. Independently, a
//! column stops once rho_k <= (1e-13)^2*SS_0: the recursive residual has reached roundoff, and further
//! steps break down (gamma explodes) before a tight window could be satisfied. At iterations 6 and
//! 12 after the start and after every restart the system is probed ([`CgSystem::probe`]) with
//! the observed contraction and the projected remaining iterations, and may strengthen the
//! preconditioner (default rule at iteration 12: escalate once when the contraction is slow),
//! after which PCG restarts from the current x.
//! Converged columns are frozen (their direction is zeroed so the shared matvec leaves them
//! untouched). Dot products use the fixed-chunk reduction (thread-count invariant).

use rayon::prelude::*;

use crate::api::Ctx;
use crate::error::RfError;
use crate::par::{AlignedF64, CHUNK, MAX_DISPATCH_WIDTH, Pool, dispatch_width, has_avx2_fma, sum_chunks, width};

/// Window length d of the stopping rule.
pub const WINDOW: usize = 5;
/// Iteration of the escalation probe, and the reference iteration of the contraction estimate
/// rhohat = (rho_12/rho_7)^{1/5}. (The plan's rho_2 reference overstates the asymptotic rate: the first
/// iterations remove the high-frequency error, e.g. rho drops 800x from k = 2 to 12 on a band
/// graph that then needs 270 Jacobi iterations.)
pub const PROBE_AT: usize = 12;
pub const PROBE_FROM: usize = 7;
/// Escalate when the per-iteration contraction rhohat of some active column exceeds this.
pub const PROBE_RATIO: f64 = 0.6;
/// Earliest probe (`k = 2`, `rho_hat = rho_2 / rho_1`) for rapid block / operator escalation.
pub const FAST_EARLY_PROBE_AT: usize = 2;
const FAST_EARLY_PROBE_FROM: usize = 1;
/// Very early slope-escalation probe at k = 3 (`rho_hat = (rho_3 / rho_1)^{1/2}`).
pub const SLOPE_PROBE_AT: usize = 3;
pub const SLOPE_PROBE_FROM: usize = 1;
/// Earlier probe (no default rule; only systems with a cost model act on it), with
/// rhohat = (rho_6/rho_3)^{1/3}. The early contraction is faster than the asymptotic one, so the
/// remaining-iteration estimate is low (conservative): ~33 instead of 56 on the AKM panels.
pub const EARLY_PROBE_AT: usize = 6;
pub const EARLY_PROBE_FROM: usize = 3;
/// Even earlier probe for multi-large-block systems (`m_small <= 64`, `nl >= 2`),
/// evaluating `rho_hat = (rho_4 / rho_2)^{1/2}`.
pub const MULTI_EARLY_PROBE_AT: usize = 4;
pub const MULTI_EARLY_PROBE_FROM: usize = 2;
/// Late safety probe for high-multiplicity graphs that slip past [`PROBE_AT`].
pub const LATE_PROBE_AT: usize = 24;
pub const LATE_PROBE_FROM: usize = 19;

/// State of the iteration at a probe ([`CgSystem::probe`]).
pub struct Probe {
    /// Iterations done since the start: [`EARLY_PROBE_AT`] or [`PROBE_AT`].
    pub k: usize,
    /// Largest contraction estimate rhohat = (rho_k/rho_from)^{1/(k-from)} over the active columns
    /// (from = [`EARLY_PROBE_FROM`] or [`PROBE_FROM`]).
    pub rho_hat: f64,
    /// Estimated further iterations with the current preconditioner:
    /// max_j ln(rho_k,j / thr_j) / ln(1/rhohat_j) over the active columns (thr_j the stopping
    /// threshold; capped by the remaining `maxiter`).
    pub remaining: f64,
}

#[doc(hidden)]
pub struct FastWaveState<'a> {
    pub x: &'a mut [f64],
    pub r: &'a mut [f64],
    pub z: &'a mut [f64],
    pub p: &'a mut [f64],
    pub q: &'a mut [f64],
    pub rhs: &'a [f64],
    pub active: &'a mut [bool],
    pub rho: &'a mut [f64],
    pub gamma: &'a mut [f64],
    pub beta: &'a mut [f64],
    pub thr: &'a mut [f64],
    pub ring: &'a mut [[f64; WINDOW]],
    pub ss1: &'a [f64],
    pub floor: &'a [f64],
    pub tol: f64,
    pub iterations: &'a mut usize,
    pub k: &'a mut usize,
    pub maxiter: usize,
    pub had_breakdown: &'a mut bool,
    pub rho_from: &'a mut [f64],
    pub rho_slope: &'a mut [f64],
    pub rho_fast_early: &'a mut [f64],
    pub rho_multi_early: &'a mut [f64],
    pub rho_early: &'a mut [f64],
    pub rho_late: &'a mut [f64],
}

#[doc(hidden)]
pub enum FastWaveResult {
    Done,
    MaxIter,
    Probe(Vec<f64>),
    Continue,
}

/// The reduced system as seen by PCG.
pub trait CgSystem {
    /// q = S p (m x w row-major).
    fn matvec(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<(), RfError>;
    /// Variant of [`CgSystem::matvec`] aware of which columns are non-zero.
    fn matvec_active(&mut self, p: &[f64], q: &mut [f64], _active: &[bool], pool: &Pool) -> Result<(), RfError> {
        self.matvec(p, q, pool)
    }
    /// Optional fused `q = S p` and `p'q` (must be deterministic across thread counts).
    /// Returning `Ok(None)` falls back to [`CgSystem::matvec`] followed by `dots(p, q)`.
    fn matvec_and_dot(&mut self, _p: &[f64], _q: &mut [f64], _pool: &Pool) -> Result<Option<Vec<f64>>, RfError> {
        Ok(None)
    }
    /// Variant of [`CgSystem::matvec_and_dot`] aware of which columns remain active.
    fn matvec_and_dot_active(&mut self, p: &[f64], q: &mut [f64], _active: &[bool], pool: &Pool) -> Result<Option<Vec<f64>>, RfError> {
        self.matvec_and_dot(p, q, pool)
    }
    /// z = M^-1 r.
    fn precond(&mut self, r: &[f64], z: &mut [f64], pool: &Pool);
    /// Optional fused `z = M^-1 r` and `r'z` over [`CHUNK`] rows (must be bit-identical to
    /// `precond` followed by `dots(r, z)`).
    fn precond_and_dot(&mut self, _r: &[f64], _z: &mut [f64], _pool: &Pool) -> Option<Vec<f64>> {
        None
    }
    /// Optional fused `x += gamma * p`, `r -= gamma * q`, `(xb, xr)` dot products,
    /// `z = M^-1 r`, and `rho_new = r'z`. Returning `None` falls back to separate passes.
    #[allow(clippy::too_many_arguments)]
    fn update_xr_precond_dots(
        &mut self,
        _x: &mut [f64],
        _r: &mut [f64],
        _z: &mut [f64],
        _p: &[f64],
        _q: &[f64],
        _rhs: &[f64],
        _gamma: &[f64],
        _pool: &Pool,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        None
    }
    /// M = S exactly (the preconditioner residual norm is the error).
    fn exact(&self) -> bool;
    /// Whether `direct_finish` is active for this restart.
    fn has_direct_finish(&self) -> bool {
        false
    }
    /// Optionally finishes all remaining active columns directly (e.g. unit-scaled Eisenstat
    /// SSOR-CG) from current `r = rhs - S x`. Returning `Ok(Some(iters))` updates `iterations`
    /// and finishes PCG; returning `Ok(None)` triggers a clean restart after `sys` upgraded the
    /// preconditioner and updated `x`.
    #[allow(clippy::too_many_arguments)]
    fn direct_finish(
        &mut self,
        _r: &[f64],
        _x: &mut [f64],
        _active: &[bool],
        _base_xbr: &[f64],
        _ss1: &[f64],
        _ss0: &[f64],
        _tol: f64,
        _maxiter_rem: usize,
        _total_so_far: usize,
        _total_maxiter: usize,
        _pool: &Pool,
        _ctx: &Ctx,
    ) -> Result<Option<usize>, RfError> {
        Ok(None)
    }
    /// Variant of [`CgSystem::direct_finish`] that also optionally returns the `W x W`
    /// symmetric update `0.5 * (dx^T (r_in + r_final) + (r_in + r_final)^T dx)` when
    /// `want_q_sym` is true.
    #[allow(clippy::too_many_arguments)]
    fn direct_finish_with_q(
        &mut self,
        r: &[f64],
        x: &mut [f64],
        active: &[bool],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        total_so_far: usize,
        total_maxiter: usize,
        want_q_sym: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(usize, Option<Vec<f64>>)>, RfError> {
        let _ = want_q_sym;
        Ok(self
            .direct_finish(r, x, active, base_xbr, ss1, ss0, tol, maxiter_rem, total_so_far, total_maxiter, pool, ctx)?
            .map(|iters| (iters, None)))
    }
    /// Whether this system opts in to the multi-block `k = 4` early probe.
    fn wants_multi_early_probe(&self) -> bool {
        false
    }
    /// Whether this system opts in to the `k = 2` fast early probe.
    fn wants_fast_early_probe(&self) -> bool {
        false
    }
    /// Whether a stronger preconditioner is available.
    fn can_escalate(&self) -> bool;
    /// Builds the stronger preconditioner; `Ok(true)` when it changed.
    fn escalate(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError>;
    /// Policy hook at k = [`EARLY_PROBE_AT`] and k = [`PROBE_AT`] after the start and after
    /// every restart. `Ok(Some(changed))` is the system's own decision; `Ok(None)` applies the
    /// default rule (at [`PROBE_AT`] only: [`CgSystem::escalate`] when rhohat > [`PROBE_RATIO`] and
    /// [`CgSystem::can_escalate`]). Implementations must not report a change indefinitely.
    fn probe(&mut self, _p: &Probe, _pool: &Pool, _ctx: &Ctx) -> Result<Option<bool>, RfError> {
        Ok(None)
    }
    #[doc(hidden)]
    fn run_fast_wave(
        &mut self,
        _ws: &mut FastWaveState<'_>,
        _pool: &Pool,
        _ctx: &Ctx,
    ) -> Result<Option<FastWaveResult>, RfError> {
        Ok(None)
    }
}

pub struct CgOutcome {
    pub iterations: usize,
    pub escalated: bool,
    /// The final (re)start used an exact preconditioner: x solves S x = rhs directly.
    pub exact: bool,
}

/// Per-column dot products of two m x w row-major blocks.
pub fn dots(a: &[f64], b: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
    if w == 0 || a.is_empty() {
        return vec![0.0; w];
    }
    let m = a.len() / w;
    sum_chunks(pool, m, CHUNK, w, |range, acc| dispatch_width!(w, false, dots_chunk(a, b, w, range, acc)))
}

fn dots_chunk<const W: usize, const _B: bool>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { dots_chunk_avx2::<W>(a, b, w, range, acc) };
        return;
    }
    dots_chunk_inner::<W>(a, b, w, range, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots_chunk_avx2<const W: usize>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    dots_chunk_inner::<W>(a, b, w, range, acc);
}

#[inline(always)]
fn dots_chunk_inner<const W: usize>(a: &[f64], b: &[f64], w: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    let w = width::<W>(w);
    let (sa, sb) = (&a[range.start * w..range.end * w], &b[range.start * w..range.end * w]);
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut s = [0.0f64; MAX_DISPATCH_WIDTH];
        for (ra, rb) in sa.chunks_exact(w).zip(sb.chunks_exact(w)) {
            for j in 0..w {
                s[j] += ra[j] * rb[j];
            }
        }
        for j in 0..w {
            acc[j] += s[j];
        }
    } else {
        for (ra, rb) in sa.chunks_exact(w).zip(sb.chunks_exact(w)) {
            for j in 0..w {
                acc[j] += ra[j] * rb[j];
            }
        }
    }
}

/// State of the final PCG residual `rhs - S x` returned alongside [`CgOutcome`].
pub(crate) enum FinalResidual {
    Zero,
    Aligned(AlignedF64),
    QSym(Vec<f64>),
    Unavailable,
}

/// Computes symmetric `0.5 * (X^T (rhs + r_fin) + (rhs + r_fin)^T X)` over the first `w_keep`
/// columns of `m x stride` row-major blocks in fixed [`CHUNK`] chunks (thread-count invariant).
pub(crate) fn sym_quad_cols(
    x: &[f64],
    rhs: &[f64],
    r_fin: Option<&[f64]>,
    stride: usize,
    w_keep: usize,
    m: usize,
    pool: &Pool,
) -> Vec<f64> {
    if m == 0 || w_keep == 0 {
        return vec![0.0; w_keep * w_keep];
    }
    let raw = sum_chunks(pool, m, CHUNK, w_keep * w_keep, |range, acc| {
        if let Some(rf) = r_fin {
            for i in range {
                let off = i * stride;
                let xr = &x[off..off + w_keep];
                let br = &rhs[off..off + w_keep];
                let rr = &rf[off..off + w_keep];
                for a in 0..w_keep {
                    let xa = xr[a];
                    for b in 0..w_keep {
                        acc[a * w_keep + b] += xa * (br[b] + rr[b]);
                    }
                }
            }
        } else {
            for i in range {
                let off = i * stride;
                let xr = &x[off..off + w_keep];
                let br = &rhs[off..off + w_keep];
                for a in 0..w_keep {
                    let xa = xr[a];
                    for b in 0..w_keep {
                        acc[a * w_keep + b] += xa * br[b];
                    }
                }
            }
        }
    });
    let mut out = vec![0.0f64; w_keep * w_keep];
    for a in 0..w_keep {
        for b in a..w_keep {
            let v = 0.5 * (raw[a * w_keep + b] + raw[b * w_keep + a]);
            out[a * w_keep + b] = v;
            out[b * w_keep + a] = v;
        }
    }
    out
}

/// Solves S x = rhs for the w columns of `rhs` (m x w); `x` holds the start (warm or zero).
/// `ss1`: per-column sum of squares after removing FE1 only; `ss0`: centered sum of squares
/// (0 = constant column, stops at once).
#[allow(clippy::too_many_arguments)]
pub fn pcg(
    sys: &mut dyn CgSystem,
    rhs: &[f64],
    x: &mut [f64],
    w: usize,
    ss1: &[f64],
    ss0: &[f64],
    tol: f64,
    maxiter: usize,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<CgOutcome, RfError> {
    let (out, _) = pcg_with_residual(sys, rhs, x, w, ss1, ss0, tol, maxiter, false, pool, ctx)?;
    Ok(out)
}

/// Variant of [`pcg`] that also optionally preserves the final residual / exact quadratic form
/// state in [`FinalResidual`] without extra passes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn pcg_with_residual(
    sys: &mut dyn CgSystem,
    rhs: &[f64],
    x: &mut [f64],
    w: usize,
    ss1: &[f64],
    ss0: &[f64],
    tol: f64,
    maxiter: usize,
    want_residual: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(CgOutcome, FinalResidual), RfError> {
    let n = rhs.len();
    let mut r_buf = AlignedF64::zeroed(n, pool)?;
    let mut z_buf = AlignedF64::zeroed(n, pool)?;
    let mut p_buf = AlignedF64::zeroed(n, pool)?;
    let mut q_buf = AlignedF64::zeroed(n, pool)?;
    let r = r_buf.as_mut_slice();
    let z = z_buf.as_mut_slice();
    let p = p_buf.as_mut_slice();
    let q = q_buf.as_mut_slice();
    let mut active: Vec<bool> = ss0.iter().map(|&s| s > 0.0).collect();
    let mut iterations = 0usize;
    let mut escalated = false;
    let mut exact = false;
    let floor: Vec<f64> = ss0.iter().map(|s| 1e-26 * s).collect();
    let mut thr = vec![0.0; w];
    let mut ring = vec![[0.0f64; WINDOW]; w];
    let mut rho_from = vec![f64::NAN; w];
    let mut rho_slope = vec![f64::NAN; w];
    let mut rho_fast_early = vec![f64::NAN; w];
    let mut rho_multi_early = vec![f64::NAN; w];
    let mut rho_early = vec![f64::NAN; w];
    let mut rho_late = vec![f64::NAN; w];
    let mut gamma = vec![0.0; w];
    let mut beta = vec![0.0; w];

    let mut direct_q: Option<Vec<f64>> = None;
    let mut had_breakdown = false;
    let mut exact_all_zero = false;
    let mut r_fresh = false;
    'restart: loop {
        // r = rhs - S x, z = M^-1 r, p = z, rho = r'z.
        let mut x_col_nz = vec![false; w];
        let x_nonzero = if w <= 1 {
            let nz = if n <= CHUNK || pool.threads() <= 1 {
                x.iter().any(|v| *v != 0.0)
            } else {
                pool.install(|| x.par_chunks(CHUNK).any(|c| c.iter().any(|v| *v != 0.0)))
            };
            if nz {
                x_col_nz.fill(true);
            }
            nz
        } else if pool.threads() > 1 && n > CHUNK * w {
            let parts: Vec<Vec<bool>> = pool.install(|| {
                x.par_chunks(CHUNK * w)
                    .map(|chunk| {
                        let mut loc = vec![false; w];
                        let mut rem = w;
                        for row in chunk.chunks_exact(w) {
                            for j in 0..w {
                                if !loc[j] && row[j] != 0.0 {
                                    loc[j] = true;
                                    rem -= 1;
                                    if rem == 0 {
                                        return loc;
                                    }
                                }
                            }
                        }
                        loc
                    })
                    .collect()
            });
            for loc in parts {
                for j in 0..w {
                    x_col_nz[j] |= loc[j];
                }
            }
            x_col_nz.iter().any(|&v| v)
        } else {
            let mut rem = w;
            for row in x.chunks_exact(w) {
                for j in 0..w {
                    if !x_col_nz[j] && row[j] != 0.0 {
                        x_col_nz[j] = true;
                        rem -= 1;
                        if rem == 0 {
                            break;
                        }
                    }
                }
                if rem == 0 {
                    break;
                }
            }
            x_col_nz.iter().any(|&v| v)
        };
        let reuse_r = r_fresh && !sys.exact();
        r_fresh = false;
        if !reuse_r {
            if x_nonzero {
                sys.matvec_active(x, q, &x_col_nz, pool)?;
                par_zip3(r, rhs, q, pool, |r, a, b| *r = a - b);
            } else {
                copy_slice(r, rhs, pool);
            }
        }
        ctx.check()?;
        if sys.exact() {
            sys.precond(r, z, pool);
            // x* = x + M^-1 (rhs - S x) for the active columns (the others stay frozen).
            let act = &active;
            let all_active_or_const = (0..w).all(|j| act[j] || ss0[j] == 0.0);
            if n <= CHUNK * w || pool.threads() <= 1 {
                for (xr, zr) in x.chunks_exact_mut(w).zip(z.chunks_exact(w)) {
                    for j in 0..w {
                        if act[j] {
                            xr[j] += zr[j];
                        }
                    }
                }
                if want_residual && !all_active_or_const {
                    for rr in r.chunks_exact_mut(w) {
                        for j in 0..w {
                            if act[j] {
                                rr[j] = 0.0;
                            }
                        }
                    }
                }
            } else {
                pool.install(|| {
                    x.par_chunks_mut(CHUNK * w).zip(z.par_chunks(CHUNK * w)).for_each(|(xc, zc)| {
                        for (xr, zr) in xc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
                            for j in 0..w {
                                if act[j] {
                                    xr[j] += zr[j];
                                }
                            }
                        }
                    });
                    if want_residual && !all_active_or_const {
                        r.par_chunks_mut(CHUNK * w).for_each(|rc| {
                            for rr in rc.chunks_exact_mut(w) {
                                for j in 0..w {
                                    if act[j] {
                                        rr[j] = 0.0;
                                    }
                                }
                            }
                        });
                    }
                });
            }
            iterations += 1;
            exact = true;
            exact_all_zero = all_active_or_const;
            break 'restart;
        }
        if sys.has_direct_finish() {
            let base_xbr = if x_nonzero {
                let xb = dots(x, rhs, w, pool);
                let xr = dots(x, &r, w, pool);
                xb.into_iter().zip(xr).map(|(a, b)| a + b).collect()
            } else {
                vec![0.0; w]
            };
            let base_q = if want_residual {
                if x_nonzero && w > 0 {
                    Some(sym_quad_cols(x, rhs, Some(r), w, w, n / w, pool))
                } else {
                    Some(vec![0.0; w * w])
                }
            } else {
                None
            };
            if let Some((iters, q_delta_opt)) = sys.direct_finish_with_q(
                r,
                x,
                &active,
                &base_xbr,
                ss1,
                ss0,
                tol,
                maxiter.saturating_sub(iterations),
                iterations,
                maxiter,
                want_residual,
                pool,
                ctx,
            )? {
                iterations += iters;
                if let (Some(mut bq), Some(dq)) = (base_q, q_delta_opt) {
                    for (a, &b) in bq.iter_mut().zip(&dq) {
                        *a += b;
                    }
                    direct_q = Some(bq);
                }
                break 'restart;
            }
            continue 'restart;
        }
        let mut rho = match sys.precond_and_dot(r, z, pool) {
            Some(v) => v,
            None => {
                sys.precond(r, z, pool);
                dots(r, z, w, pool)
            }
        };
        copy_slice(p, z, pool);
        for j in 0..w {
            if !(rho[j] > 0.0) {
                active[j] = false;
            }
        }
        mask_inactive(p, &active, w, pool);
        ring.iter_mut().for_each(|v| v.fill(0.0));
        rho_from.fill(f64::NAN);
        rho_slope.fill(f64::NAN);
        rho_fast_early.fill(f64::NAN);
        rho_multi_early.fill(f64::NAN);
        rho_early.fill(f64::NAN);
        rho_late.fill(f64::NAN);
        let mut k = 0usize;
        loop {
            if !active.iter().any(|a| *a) {
                break 'restart;
            }
            if iterations >= maxiter {
                return Err(RfError::Convergence(maxiter));
            }
            ctx.check()?;
            let wave_res = {
                let mut ws = FastWaveState {
                    x,
                    r,
                    z,
                    p,
                    q,
                    rhs,
                    active: &mut active,
                    rho: &mut rho,
                    gamma: &mut gamma,
                    beta: &mut beta,
                    thr: &mut thr,
                    ring: &mut ring,
                    ss1,
                    floor: &floor,
                    tol,
                    iterations: &mut iterations,
                    k: &mut k,
                    maxiter,
                    had_breakdown: &mut had_breakdown,
                    rho_from: &mut rho_from,
                    rho_slope: &mut rho_slope,
                    rho_fast_early: &mut rho_fast_early,
                    rho_multi_early: &mut rho_multi_early,
                    rho_early: &mut rho_early,
                    rho_late: &mut rho_late,
                };
                sys.run_fast_wave(&mut ws, pool, ctx)?
            };
            let rho_new = if let Some(wave) = wave_res {
                match wave {
                    FastWaveResult::Done => break 'restart,
                    FastWaveResult::MaxIter => return Err(RfError::Convergence(maxiter)),
                    FastWaveResult::Continue => continue,
                    FastWaveResult::Probe(rn) => rn,
                }
            } else {
                let pq = match sys.matvec_and_dot_active(p, q, &active, pool)? {
                    Some(v) => v,
                    None => {
                        sys.matvec(p, q, pool)?;
                        dots(p, q, w, pool)
                    }
                };
                gamma.fill(0.0);
                for j in 0..w {
                    if active[j] {
                        if pq[j] > 0.0 && pq[j].is_finite() {
                            gamma[j] = rho[j] / pq[j];
                        } else {
                            active[j] = false;
                            had_breakdown = true;
                        }
                    }
                }
                // Fused x += gamma p, r -= gamma q, xb = x'rhs, xr = x'r, z = M^-1 r, rho_new = r'z
                // when supported; otherwise fused update_xr_dots + precond_and_dot/precond.
                let (xb, xr, rho_new) = match sys.update_xr_precond_dots(x, r, z, p, q, rhs, &gamma, pool) {
                    Some(v) => v,
                    None => {
                        let xdots = update_xr_dots(x, r, p, q, rhs, &gamma, w, pool);
                        let (xb, xr) = xdots.split_at(w);
                        let rho_new = match sys.precond_and_dot(r, z, pool) {
                            Some(v) => v,
                            None => {
                                sys.precond(r, z, pool);
                                dots(r, z, w, pool)
                            }
                        };
                        (xb.to_vec(), xr.to_vec(), rho_new)
                    }
                };
                iterations += 1;
                k += 1;
                let _is_probe = step_update_convergence_and_probes(
                    &mut active,
                    &rho,
                    &gamma,
                    &mut thr,
                    &mut ring,
                    ss1,
                    &floor,
                    tol,
                    k,
                    &mut had_breakdown,
                    &mut rho_from,
                    &mut rho_slope,
                    &mut rho_fast_early,
                    &mut rho_multi_early,
                    &mut rho_early,
                    &mut rho_late,
                    &xb,
                    &xr,
                    &rho_new,
                    w,
                    sys.wants_fast_early_probe(),
                    sys.wants_multi_early_probe(),
                    sys.can_escalate(),
                );
                rho_new
            };
            if k == FAST_EARLY_PROBE_AT && sys.wants_fast_early_probe()
                || k == SLOPE_PROBE_AT
                || (k == MULTI_EARLY_PROBE_AT && sys.wants_multi_early_probe())
                || k == EARLY_PROBE_AT
                || k == PROBE_AT
                || (k == LATE_PROBE_AT && sys.can_escalate())
            {
                let (from, refv) = if k == LATE_PROBE_AT {
                    (LATE_PROBE_FROM, &rho_late)
                } else if k == PROBE_AT {
                    (PROBE_FROM, &rho_from)
                } else if k == EARLY_PROBE_AT {
                    (EARLY_PROBE_FROM, &rho_early)
                } else if k == MULTI_EARLY_PROBE_AT {
                    (MULTI_EARLY_PROBE_FROM, &rho_multi_early)
                } else if k == FAST_EARLY_PROBE_AT {
                    (FAST_EARLY_PROBE_FROM, &rho_fast_early)
                } else {
                    (SLOPE_PROBE_FROM, &rho_slope)
                };
                let span = (k - from) as f64;
                let (mut rho_hat, mut remaining) = (0.0f64, 0.0f64);
                let left = maxiter.saturating_sub(iterations) as f64;
                for j in (0..w).filter(|&j| active[j] && refv[j] > 0.0) {
                    let rh = (rho_new[j] / refv[j]).powf(1.0 / span);
                    rho_hat = rho_hat.max(rh);
                    let rem = if rh < 1.0 { (rho_new[j] / thr[j]).ln().max(0.0) / (1.0 / rh).ln() } else { left };
                    remaining = remaining.max(rem.min(left));
                }
                let changed = match sys.probe(&Probe { k, rho_hat, remaining }, pool, ctx)? {
                    Some(changed) => changed,
                    None => k == PROBE_AT && rho_hat > PROBE_RATIO && sys.can_escalate() && sys.escalate(pool, ctx)?,
                };
                if changed {
                    escalated = true;
                    r_fresh = k <= 4 && !had_breakdown;
                    continue 'restart;
                }
            }
            // p = z + beta p.
            beta.fill(0.0);
            for j in 0..w {
                if active[j] {
                    beta[j] = rho_new[j] / rho[j];
                }
            }
            update_p(p, z, &beta, &active, w, pool);
            rho = rho_new;
        }
    }
    let fres = if !want_residual || had_breakdown {
        FinalResidual::Unavailable
    } else if exact_all_zero {
        FinalResidual::Zero
    } else if let Some(q) = direct_q {
        FinalResidual::QSym(q)
    } else if sys.has_direct_finish() {
        FinalResidual::Unavailable
    } else {
        drop((z_buf, p_buf, q_buf));
        FinalResidual::Aligned(r_buf)
    };
    Ok((CgOutcome { iterations, escalated, exact }, fres))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn step_update_convergence_and_probes(
    active: &mut [bool],
    rho: &[f64],
    gamma: &[f64],
    thr: &mut [f64],
    ring: &mut [[f64; WINDOW]],
    ss1: &[f64],
    floor: &[f64],
    tol: f64,
    k: usize,
    had_breakdown: &mut bool,
    rho_from: &mut [f64],
    rho_slope: &mut [f64],
    rho_fast_early: &mut [f64],
    rho_multi_early: &mut [f64],
    rho_early: &mut [f64],
    rho_late: &mut [f64],
    xb: &[f64],
    xr: &[f64],
    rho_new: &[f64],
    w: usize,
    wants_fast_early_probe: bool,
    wants_multi_early_probe: bool,
    can_escalate: bool,
) -> bool {
    for j in 0..w {
        if !active[j] {
            continue;
        }
        ring[j][(k - 1) % WINDOW] = gamma[j] * rho[j];
        // Negative `ss1[j]` selects relative-to-solution-norm stopping (coupled Newton-CG),
        // with `-ss1[j]` scaling the column tolerance (`-1.0` = `tol`, `-10.0` = `10 * tol`).
        let (ssk, tol_j) = if ss1[j] < 0.0 {
            ((xb[j] + xr[j]).max(0.0), tol * (-ss1[j]))
        } else {
            (ss1[j] - (xb[j] + xr[j]), tol)
        };
        thr[j] = (tol_j * tol_j * ssk).max(floor[j]);
        let win = if ss1[j] < 0.0 && tol_j >= 1e-3 {
            2
        } else if tol_j >= 1e-5 {
            3
        } else {
            WINDOW
        };
        let ring_sum: f64 = if win == WINDOW {
            ring[j].iter().sum()
        } else {
            (0..win).map(|d| ring[j][(k - 1 + WINDOW - d) % WINDOW]).sum()
        };
        let xi1 = ring[j][(k - 1) % WINDOW];
        let xi2 = ring[j][(k + WINDOW - 2) % WINDOW];
        let xi3 = ring[j][(k + WINDOW - 3) % WINDOW];
        let fast_done = k >= 2
            && xi1 <= 0.25 * thr[j]
            && xi1 <= 0.25 * xi2
            && rho_new[j] <= 0.25 * rho[j]
            && gamma[j] * rho_new[j] <= 0.05 * thr[j];
        let geo_done = if k >= 3 && xi2 > 0.0 && xi3 > 0.0 && rho[j] > 0.0 {
            let q = (xi1 / xi2).max(xi2 / xi3).max(rho_new[j] / rho[j]);
            if q <= 0.85 {
                let inv_1mq = 1.0 / (1.0 - q);
                xi1 * (q * inv_1mq) <= 0.50 * thr[j] && gamma[j] * rho_new[j] * inv_1mq <= 0.50 * thr[j]
            } else {
                false
            }
        } else {
            false
        };
        let done = (k >= win && ring_sum <= thr[j]) || fast_done || geo_done;
        // The preconditioned residual reached roundoff: the recursion cannot improve x
        // further and more steps only amplify rounding errors (breakdown).
        let at_roundoff = rho_new[j] <= floor[j];
        if done || at_roundoff || !(rho_new[j] > 0.0) {
            if !done && !at_roundoff {
                *had_breakdown = true;
            }
            active[j] = false;
        }
    }
    if k == SLOPE_PROBE_FROM {
        rho_slope.copy_from_slice(rho_new);
    }
    if k == FAST_EARLY_PROBE_FROM {
        rho_fast_early.copy_from_slice(rho_new);
    }
    if k == MULTI_EARLY_PROBE_FROM {
        rho_multi_early.copy_from_slice(rho_new);
    }
    if k == EARLY_PROBE_FROM {
        rho_early.copy_from_slice(rho_new);
    }
    if k == PROBE_FROM {
        rho_from.copy_from_slice(rho_new);
    }
    if k == LATE_PROBE_FROM {
        rho_late.copy_from_slice(rho_new);
    }
    (k == FAST_EARLY_PROBE_AT && wants_fast_early_probe)
        || k == SLOPE_PROBE_AT
        || (k == MULTI_EARLY_PROBE_AT && wants_multi_early_probe)
        || k == EARLY_PROBE_AT
        || k == PROBE_AT
        || (k == LATE_PROBE_AT && can_escalate)
}

fn copy_slice(dst: &mut [f64], src: &[f64], pool: &Pool) {
    if dst.len() <= CHUNK || pool.threads() <= 1 {
        dst.copy_from_slice(src);
    } else {
        pool.install(|| dst.par_chunks_mut(CHUNK).zip(src.par_chunks(CHUNK)).for_each(|(d, s)| d.copy_from_slice(s)));
    }
}

fn par_zip3(out: &mut [f64], a: &[f64], b: &[f64], pool: &Pool, f: impl Fn(&mut f64, f64, f64) + Sync) {
    if out.len() <= CHUNK || pool.threads() <= 1 {
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            f(o, *a, *b);
        }
        return;
    }
    pool.install(|| {
        out.par_chunks_mut(CHUNK).zip(a.par_chunks(CHUNK)).zip(b.par_chunks(CHUNK)).for_each(|((o, a), b)| {
            for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
                f(o, *a, *b);
            }
        })
    });
}

fn mask_inactive(p: &mut [f64], active: &[bool], w: usize, pool: &Pool) {
    if active.iter().all(|a| *a) || w == 0 {
        return;
    }
    let rows = w * 1024;
    if p.len() <= rows || pool.threads() <= 1 {
        for row in p.chunks_exact_mut(w) {
            for (v, a) in row.iter_mut().zip(active) {
                if !a {
                    *v = 0.0;
                }
            }
        }
        return;
    }
    pool.install(|| {
        p.par_chunks_mut(rows).for_each(|ch| {
            for row in ch.chunks_exact_mut(w) {
                for (v, a) in row.iter_mut().zip(active) {
                    if !a {
                        *v = 0.0;
                    }
                }
            }
        })
    });
}

/// Updates `x += gamma * p` and `r -= gamma * q` in place over chunks of [`CHUNK`] rows, and
/// returns `[x'rhs (w), x'r (w)]` reduced in chunk order.
#[allow(clippy::too_many_arguments)]
fn update_xr_dots(x: &mut [f64], r: &mut [f64], p: &[f64], q: &[f64], rhs: &[f64], gamma: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
    if w == 0 || x.is_empty() {
        return vec![0.0; 2 * w];
    }
    dispatch_width!(w, false, update_xr_dots_w(x, r, p, q, rhs, gamma, w, pool))
}

#[inline(always)]
fn update_xr_chunk_inner<const W: usize>(xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], gamma: &[f64], w: usize, out: &mut [f64]) {
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut xb = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut xr = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut g = [0.0f64; MAX_DISPATCH_WIDTH];
        g[..w].copy_from_slice(&gamma[..w]);
        for ((((xrow, rrow), prow), qrow), brow) in
            xc.chunks_exact_mut(w).zip(rc.chunks_exact_mut(w)).zip(pc.chunks_exact(w)).zip(qc.chunks_exact(w)).zip(bc.chunks_exact(w))
        {
            for j in 0..w {
                let xv = xrow[j] + g[j] * prow[j];
                let rv = rrow[j] - g[j] * qrow[j];
                xrow[j] = xv;
                rrow[j] = rv;
                xb[j] += xv * brow[j];
                xr[j] += xv * rv;
            }
        }
        out[..w].copy_from_slice(&xb[..w]);
        out[w..2 * w].copy_from_slice(&xr[..w]);
    } else {
        out[..2 * w].fill(0.0);
        let (xb, xr) = out.split_at_mut(w);
        for ((((xrow, rrow), prow), qrow), brow) in
            xc.chunks_exact_mut(w).zip(rc.chunks_exact_mut(w)).zip(pc.chunks_exact(w)).zip(qc.chunks_exact(w)).zip(bc.chunks_exact(w))
        {
            for j in 0..w {
                let xv = xrow[j] + gamma[j] * prow[j];
                let rv = rrow[j] - gamma[j] * qrow[j];
                xrow[j] = xv;
                rrow[j] = rv;
                xb[j] += xv * brow[j];
                xr[j] += xv * rv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn update_xr_chunk_avx2<const W: usize>(xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], gamma: &[f64], w: usize, out: &mut [f64]) {
    update_xr_chunk_inner::<W>(xc, rc, pc, qc, bc, gamma, w, out);
}

#[allow(clippy::too_many_arguments)]
fn update_xr_dots_w<const W: usize, const _B: bool>(
    x: &mut [f64],
    r: &mut [f64],
    p: &[f64],
    q: &[f64],
    rhs: &[f64],
    gamma: &[f64],
    w: usize,
    pool: &Pool,
) -> Vec<f64> {
    let w = width::<W>(w);
    let step = CHUNK * w;
    let avx2 = has_avx2_fma();
    let chunk_into = |xc: &mut [f64], rc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], out: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` checked AVX2 and FMA support.
            unsafe { update_xr_chunk_avx2::<W>(xc, rc, pc, qc, bc, gamma, w, out) };
            return;
        }
        let _ = avx2;
        update_xr_chunk_inner::<W>(xc, rc, pc, qc, bc, gamma, w, out);
    };
    if x.len() <= step {
        let mut out = vec![0.0; 2 * w];
        chunk_into(x, r, p, q, rhs, &mut out);
        return out;
    }
    if pool.threads() <= 1 {
        let mut tot = vec![0.0; 2 * w];
        let mut arr = [0.0f64; 2 * MAX_DISPATCH_WIDTH];
        let mut vec_buf = Vec::new();
        let part: &mut [f64] = if 2 * w <= arr.len() {
            &mut arr[..2 * w]
        } else {
            vec_buf.resize(2 * w, 0.0);
            &mut vec_buf
        };
        for ((((xc, rc), pc), qc), bc) in
            x.chunks_mut(step).zip(r.chunks_mut(step)).zip(p.chunks(step)).zip(q.chunks(step)).zip(rhs.chunks(step))
        {
            chunk_into(xc, rc, pc, qc, bc, part);
            for (t, &v) in tot.iter_mut().zip(part.iter()) {
                *t += v;
            }
        }
        return tot;
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        x.par_chunks_mut(step)
            .zip(r.par_chunks_mut(step))
            .zip(p.par_chunks(step).zip(q.par_chunks(step)).zip(rhs.par_chunks(step)))
            .map(|((xc, rc), ((pc, qc), bc))| {
                let mut part = vec![0.0; 2 * w];
                chunk_into(xc, rc, pc, qc, bc, &mut part);
                part
            })
            .collect()
    });
    let mut tot = vec![0.0; 2 * w];
    for part in parts {
        for (t, v) in tot.iter_mut().zip(part) {
            *t += v;
        }
    }
    tot
}

fn update_p(p: &mut [f64], z: &[f64], beta: &[f64], active: &[bool], w: usize, pool: &Pool) {
    if w == 0 || p.is_empty() {
        return;
    }
    let all_active = active.iter().all(|a| *a);
    dispatch_width!(w, all_active, update_p_w(p, z, beta, active, w, pool));
}

#[inline(always)]
fn update_p_body<const W: usize, const ALL_ACTIVE: bool>(pc: &mut [f64], zc: &[f64], beta: &[f64], active: &[bool], w: usize) {
    let w = width::<W>(w);
    if ALL_ACTIVE {
        if W > 0 && W <= MAX_DISPATCH_WIDTH {
            let mut b = [0.0f64; MAX_DISPATCH_WIDTH];
            b[..W].copy_from_slice(&beta[..W]);
            for (pr, zr) in pc.chunks_exact_mut(W).zip(zc.chunks_exact(W)) {
                for j in 0..W {
                    pr[j] = zr[j] + b[j] * pr[j];
                }
            }
        } else {
            for (pr, zr) in pc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
                for j in 0..w {
                    pr[j] = zr[j] + beta[j] * pr[j];
                }
            }
        }
    } else {
        for (pr, zr) in pc.chunks_exact_mut(w).zip(zc.chunks_exact(w)) {
            for j in 0..w {
                pr[j] = if active[j] { zr[j] + beta[j] * pr[j] } else { 0.0 };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn update_p_body_avx2<const W: usize, const ALL_ACTIVE: bool>(
    pc: &mut [f64],
    zc: &[f64],
    beta: &[f64],
    active: &[bool],
    w: usize,
) {
    if ALL_ACTIVE && matches!(W, 1 | 2 | 4 | 8 | 12) {
        use std::arch::x86_64::*;
        let n_elems = pc.len().min(zc.len());
        let pp = pc.as_mut_ptr();
        let zp = zc.as_ptr();
        // SAFETY: callers ensure valid slices matching `W` columns; `n_elems <= min(pc.len(), zc.len())`.
        unsafe {
            match W {
                1 => {
                    let b0 = beta[0];
                    let bv = _mm256_set1_pd(b0);
                    let mut i = 0usize;
                    while i + 4 <= n_elems {
                        let p = crate::par::loadu_pd256(pp.add(i));
                        let z = crate::par::loadu_pd256(zp.add(i));
                        crate::par::storeu_pd256(pp.add(i), _mm256_fmadd_pd(bv, p, z));
                        i += 4;
                    }
                    while i < n_elems {
                        *pp.add(i) = b0.mul_add(*pp.add(i), *zp.add(i));
                        i += 1;
                    }
                }
                2 => {
                    let b2 = _mm_loadu_pd(beta.as_ptr());
                    let bv = _mm256_set_pd(beta[1], beta[0], beta[1], beta[0]);
                    let n2 = n_elems & !1;
                    let mut i = 0usize;
                    while i + 4 <= n2 {
                        let p = crate::par::loadu_pd256(pp.add(i));
                        let z = crate::par::loadu_pd256(zp.add(i));
                        crate::par::storeu_pd256(pp.add(i), _mm256_fmadd_pd(bv, p, z));
                        i += 4;
                    }
                    if i + 2 <= n2 {
                        let p = _mm_loadu_pd(pp.add(i));
                        let z = _mm_loadu_pd(zp.add(i));
                        _mm_storeu_pd(pp.add(i), _mm_fmadd_pd(b2, p, z));
                    }
                }
                4 => {
                    let bv = _mm256_loadu_pd(beta.as_ptr());
                    let mut i = 0usize;
                    while i + 4 <= n_elems {
                        let p = crate::par::loadu_pd256(pp.add(i));
                        let z = crate::par::loadu_pd256(zp.add(i));
                        crate::par::storeu_pd256(pp.add(i), _mm256_fmadd_pd(bv, p, z));
                        i += 4;
                    }
                }
                8 => {
                    let b0 = _mm256_loadu_pd(beta.as_ptr());
                    let b1 = _mm256_loadu_pd(beta.as_ptr().add(4));
                    let mut i = 0usize;
                    while i + 8 <= n_elems {
                        let p0 = crate::par::loadu_pd256(pp.add(i));
                        let z0 = crate::par::loadu_pd256(zp.add(i));
                        crate::par::storeu_pd256(pp.add(i), _mm256_fmadd_pd(b0, p0, z0));
                        let p1 = crate::par::loadu_pd256(pp.add(i + 4));
                        let z1 = crate::par::loadu_pd256(zp.add(i + 4));
                        crate::par::storeu_pd256(pp.add(i + 4), _mm256_fmadd_pd(b1, p1, z1));
                        i += 8;
                    }
                }
                _ => {
                    let b0 = _mm256_loadu_pd(beta.as_ptr());
                    let b1 = _mm256_loadu_pd(beta.as_ptr().add(4));
                    let b2 = _mm256_loadu_pd(beta.as_ptr().add(8));
                    let mut i = 0usize;
                    while i + 12 <= n_elems {
                        let p0 = crate::par::loadu_pd256(pp.add(i));
                        let z0 = crate::par::loadu_pd256(zp.add(i));
                        crate::par::storeu_pd256(pp.add(i), _mm256_fmadd_pd(b0, p0, z0));
                        let p1 = crate::par::loadu_pd256(pp.add(i + 4));
                        let z1 = crate::par::loadu_pd256(zp.add(i + 4));
                        crate::par::storeu_pd256(pp.add(i + 4), _mm256_fmadd_pd(b1, p1, z1));
                        let p2 = crate::par::loadu_pd256(pp.add(i + 8));
                        let z2 = crate::par::loadu_pd256(zp.add(i + 8));
                        crate::par::storeu_pd256(pp.add(i + 8), _mm256_fmadd_pd(b2, p2, z2));
                        i += 12;
                    }
                }
            }
        }
        return;
    }
    update_p_body::<W, ALL_ACTIVE>(pc, zc, beta, active, w);
}

fn update_p_chunk_w<const W: usize, const ALL_ACTIVE: bool>(
    pc: &mut [f64],
    zc: &[f64],
    beta: &[f64],
    active: &[bool],
    w: usize,
    avx2: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` verified AVX2 and FMA support.
        unsafe { update_p_body_avx2::<W, ALL_ACTIVE>(pc, zc, beta, active, w) };
        return;
    }
    let _ = avx2;
    update_p_body::<W, ALL_ACTIVE>(pc, zc, beta, active, w);
}

pub(crate) fn update_p_chunk_dispatch(
    pc: &mut [f64],
    zc: &[f64],
    beta: &[f64],
    active: &[bool],
    w: usize,
    all_active: bool,
    avx2: bool,
) {
    dispatch_width!(w, all_active, update_p_chunk_w(pc, zc, beta, active, w, avx2));
}

fn update_p_w<const W: usize, const ALL_ACTIVE: bool>(p: &mut [f64], z: &[f64], beta: &[f64], active: &[bool], w: usize, pool: &Pool) {
    let w = width::<W>(w);
    let rows = w * 4096;
    let avx2 = has_avx2_fma();
    if p.len() <= rows.max(CHUNK) || pool.threads() <= 1 {
        update_p_chunk_w::<W, ALL_ACTIVE>(p, z, beta, active, w, avx2);
        return;
    }
    pool.install(|| {
        p.par_chunks_mut(rows).zip(z.par_chunks(rows)).for_each(|(pc, zc)| update_p_chunk_w::<W, ALL_ACTIVE>(pc, zc, beta, active, w, avx2))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;

    struct DiagSystem<'a> {
        diag: &'a [f64],
    }

    impl CgSystem for DiagSystem<'_> {
        fn matvec(&mut self, p: &[f64], q: &mut [f64], _pool: &Pool) -> Result<(), RfError> {
            for ((qi, pi), di) in q.iter_mut().zip(p.iter()).zip(self.diag.iter()) {
                *qi = di * pi;
            }
            Ok(())
        }

        fn precond(&mut self, r: &[f64], z: &mut [f64], _pool: &Pool) {
            z.copy_from_slice(r);
        }

        fn exact(&self) -> bool {
            false
        }

        fn can_escalate(&self) -> bool {
            false
        }

        fn escalate(&mut self, _pool: &Pool, _ctx: &Ctx) -> Result<bool, RfError> {
            Ok(false)
        }
    }

    #[test]
    fn pcg_fast_done_stops_before_window_on_fast_decay() {
        let diag = [1.0, 1.005, 1.01, 1.015, 1.02, 1.025, 1.03, 1.035];
        let rhs = [1.0, -0.7, 0.5, 1.2, -0.9, 0.3, -1.1, 0.8];
        let ss1: f64 = rhs.iter().map(|v| v * v).sum();
        let mut x = vec![0.0; rhs.len()];
        let mut sys = DiagSystem { diag: &diag };
        let ctx = Ctx::quiet(1);
        let out = with_pool(1, |pool| {
            pcg(&mut sys, &rhs, &mut x, 1, &[ss1], &[ss1], 1e-4, 50, pool, &ctx)
        })
        .unwrap()
        .unwrap();
        assert!(
            out.iterations < WINDOW,
            "expected fast_done to stop before WINDOW={WINDOW}, got {} iters",
            out.iterations
        );
        let mut err_sq = 0.0;
        let mut ref_sq = 0.0;
        for ((xi, bi), di) in x.iter().zip(rhs.iter()).zip(diag.iter()) {
            let exact = bi / di;
            err_sq += (xi - exact).powi(2) * di;
            ref_sq += exact.powi(2) * di;
        }
        assert!((err_sq / ref_sq).sqrt() <= 1e-4);
    }

    #[test]
    fn pcg_slow_decay_reaches_full_accuracy() {
        let diag = [1.0, 4.0, 11.0, 23.0, 41.0, 67.0, 97.0, 130.0];
        let rhs = [1.0, -2.0, 1.5, -0.5, 3.0, -1.2, 0.7, 2.2];
        let ss1: f64 = rhs.iter().map(|v| v * v).sum();
        let mut x = vec![0.0; rhs.len()];
        let mut sys = DiagSystem { diag: &diag };
        let ctx = Ctx::quiet(1);
        let out = with_pool(1, |pool| {
            pcg(&mut sys, &rhs, &mut x, 1, &[ss1], &[ss1], 1e-8, 100, pool, &ctx)
        })
        .unwrap()
        .unwrap();
        assert!(out.iterations >= WINDOW);
        let mut err_sq = 0.0;
        let mut ref_sq = 0.0;
        for ((xi, bi), di) in x.iter().zip(rhs.iter()).zip(diag.iter()) {
            let exact = bi / di;
            err_sq += (xi - exact).powi(2) * di;
            ref_sq += exact.powi(2) * di;
        }
        assert!((err_sq / ref_sq).sqrt() <= 1e-8);
    }

    #[test]
    fn pcg_geo_done_stops_early_and_keeps_accuracy() {
        let n = 24;
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 1.3 + 0.4).sin() + 0.3 * ((i & 1) as f64)).collect();
        let ss1: f64 = rhs.iter().map(|v| v * v).sum();
        let ctx = Ctx::quiet(1);

        // Narrow spectrum [1, 3] at tol=5e-2: `fast_done` stays false while `geo_done` fires before `WINDOW=5`.
        let diag_narrow: Vec<f64> = (0..n).map(|i| 1.0 + 2.0 * (i as f64) / ((n - 1) as f64)).collect();
        let mut x_narrow = vec![0.0; n];
        let mut sys_narrow = DiagSystem { diag: &diag_narrow };
        let out_narrow = with_pool(1, |pool| pcg(&mut sys_narrow, &rhs, &mut x_narrow, 1, &[ss1], &[ss1], 5e-2, 50, pool, &ctx))
            .unwrap()
            .unwrap();
        assert!(
            out_narrow.iterations < WINDOW,
            "expected geo_done to stop before WINDOW={WINDOW}, got {} iters",
            out_narrow.iterations
        );
        let (mut err_sq, mut ref_sq) = (0.0, 0.0);
        for ((xi, bi), di) in x_narrow.iter().zip(rhs.iter()).zip(diag_narrow.iter()) {
            let exact = bi / di;
            err_sq += (xi - exact).powi(2) * di;
            ref_sq += exact.powi(2) * di;
        }
        assert!((err_sq / ref_sq).sqrt() <= 5e-2);

        // Mid spectrum [1, 7] at tol=1e-2: `geo_done` saves iterations relative to `WINDOW=5` and preserves accuracy.
        let diag_mid: Vec<f64> = (0..n).map(|i| 1.0 + 6.0 * (i as f64) / ((n - 1) as f64)).collect();
        let mut x_mid = vec![0.0; n];
        let mut sys_mid = DiagSystem { diag: &diag_mid };
        let out_mid = with_pool(1, |pool| pcg(&mut sys_mid, &rhs, &mut x_mid, 1, &[ss1], &[ss1], 1e-2, 50, pool, &ctx))
            .unwrap()
            .unwrap();
        assert!(
            out_mid.iterations <= 8,
            "expected geo_done to stop by iter 8, got {} iters",
            out_mid.iterations
        );
        let (mut err_sq, mut ref_sq) = (0.0, 0.0);
        for ((xi, bi), di) in x_mid.iter().zip(rhs.iter()).zip(diag_mid.iter()) {
            let exact = bi / di;
            err_sq += (xi - exact).powi(2) * di;
            ref_sq += exact.powi(2) * di;
        }
        assert!((err_sq / ref_sq).sqrt() <= 1e-2);
    }

    #[test]
    fn pcg_negative_ss1_scales_col_tolerance_and_is_bitwise_deterministic() {
        let n = 64;
        let diag: Vec<f64> = (0..n).map(|i| 1.0 + 19.0 * (i as f64) / ((n - 1) as f64)).collect();
        let rhs: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.9 + 0.3).sin()).collect();
        let ss0: f64 = rhs.iter().map(|v| v * v).sum();
        let ctx = Ctx::quiet(4);

        let run = |ss1_val: f64, threads: usize| -> (Vec<u64>, usize, f64) {
            let mut x = vec![0.0; n];
            let mut sys = DiagSystem { diag: &diag };
            let out = with_pool(threads, |pool| pcg(&mut sys, &rhs, &mut x, 1, &[ss1_val], &[ss0], 1e-5, 200, pool, &ctx))
                .unwrap()
                .unwrap();
            let (mut err_sq, mut ref_sq) = (0.0, 0.0);
            for ((xi, bi), di) in x.iter().zip(rhs.iter()).zip(diag.iter()) {
                let exact = bi / di;
                err_sq += (xi - exact).powi(2) * di;
                ref_sq += exact.powi(2) * di;
            }
            (x.iter().map(|v| v.to_bits()).collect(), out.iterations, (err_sq / ref_sq).sqrt())
        };
        let (bits_1x, it_1x, err_1x) = run(-1.0, 1);
        let (bits_10x_t1, it_10x_t1, err_10x) = run(-10.0, 1);
        let (bits_10x_t4, it_10x_t4, _) = run(-10.0, 4);
        assert!(it_10x_t1 < it_1x, "expected -10.0 scaling to stop earlier ({it_10x_t1} vs {it_1x})");
        assert!(err_1x <= 1e-5, "err_1x={err_1x:e}");
        assert!(err_10x <= 1e-4, "err_10x={err_10x:e}");
        assert_eq!(it_10x_t1, it_10x_t4);
        assert_eq!(bits_10x_t1, bits_10x_t4);
        assert_ne!(bits_1x, bits_10x_t1);
    }

    struct EscalatingDiagSystem<'a> {
        diag: &'a [f64],
        escalated_to_exact: bool,
        escalated_inexact: bool,
        matvec_calls: usize,
        make_exact: bool,
    }

    impl CgSystem for EscalatingDiagSystem<'_> {
        fn matvec(&mut self, p: &[f64], q: &mut [f64], _pool: &Pool) -> Result<(), RfError> {
            self.matvec_calls += 1;
            for ((qi, pi), di) in q.iter_mut().zip(p.iter()).zip(self.diag.iter()) {
                *qi = di * pi;
            }
            Ok(())
        }

        fn precond(&mut self, r: &[f64], z: &mut [f64], _pool: &Pool) {
            if self.escalated_to_exact {
                for ((zi, ri), di) in z.iter_mut().zip(r.iter()).zip(self.diag.iter()) {
                    *zi = ri / di;
                }
            } else if self.escalated_inexact {
                for ((zi, ri), di) in z.iter_mut().zip(r.iter()).zip(self.diag.iter()) {
                    *zi = ri / (1.0 + 0.8 * (di - 1.0));
                }
            } else {
                z.copy_from_slice(r);
            }
        }

        fn exact(&self) -> bool {
            self.escalated_to_exact
        }

        fn wants_fast_early_probe(&self) -> bool {
            !self.escalated_to_exact && !self.escalated_inexact
        }

        fn can_escalate(&self) -> bool {
            !self.escalated_to_exact && !self.escalated_inexact
        }

        fn probe(&mut self, p: &Probe, _pool: &Pool, _ctx: &Ctx) -> Result<Option<bool>, RfError> {
            if p.k == FAST_EARLY_PROBE_AT && self.can_escalate() {
                if self.make_exact {
                    self.escalated_to_exact = true;
                } else {
                    self.escalated_inexact = true;
                }
                return Ok(Some(true));
            }
            Ok(None)
        }

        fn escalate(&mut self, _pool: &Pool, _ctx: &Ctx) -> Result<bool, RfError> {
            Ok(false)
        }
    }

    #[test]
    fn pcg_early_restart_reuses_r_fresh_inexact_and_recomputes_when_exact() {
        let diag: Vec<f64> = (0..128).map(|i| 1.0 + (i as f64) * 2.5).collect();
        let rhs: Vec<f64> = (0..128).map(|i| ((i as f64) * 0.7 + 0.2).sin()).collect();
        let ss1: f64 = rhs.iter().map(|v| v * v).sum();
        let ctx = Ctx::quiet(4);

        for make_exact in [false, true] {
            let mut det = Vec::new();
            for threads in [1usize, 4] {
                let mut x = vec![0.0; rhs.len()];
                let mut sys = EscalatingDiagSystem {
                    diag: &diag,
                    escalated_to_exact: false,
                    escalated_inexact: false,
                    matvec_calls: 0,
                    make_exact,
                };
                let out = with_pool(threads, |pool| pcg(&mut sys, &rhs, &mut x, 1, &[ss1], &[ss1], 1e-10, 200, pool, &ctx))
                    .unwrap()
                    .unwrap();
                assert!(out.escalated);
                assert_eq!(out.exact, make_exact);
                // On exact escalation at k=2, restart must recompute r = rhs - S x (3 matvecs: 2 prior + 1 exact restart).
                // On inexact escalation at k=2, r_fresh skips the restart matvec: iterations == matvec_calls!
                if make_exact {
                    assert_eq!(sys.matvec_calls, 3);
                    assert_eq!(out.iterations, 3);
                } else {
                    assert_eq!(sys.matvec_calls, out.iterations);
                }
                let max_err = x.iter().zip(&rhs).zip(&diag).map(|((xi, ri), di)| (xi - ri / di).abs()).fold(0.0f64, f64::max);
                assert!(max_err < 1e-9, "make_exact={make_exact} max_err={max_err:e}");
                det.push(x);
            }
            assert!(det[0].iter().zip(&det[1]).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}
