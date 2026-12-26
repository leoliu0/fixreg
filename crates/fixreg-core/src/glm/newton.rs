//! Coupled single-RHS Poisson Newton solver: solves the `(k + m)` saddle-like normal
//! equations jointly with FE1 eliminated by Schur complement, then residualizes `X` once
//! after convergence (plan Phase 2).

use std::time::Instant;

use rayon::prelude::*;

use crate::absorber::{Absorber, FeCoefs, SolveOpts};
use crate::api::{Ctx, Family};
use crate::error::RfError;
use crate::operator::{CoupledRhs, PreparedWeights};
use crate::par::{self, CHUNK, Pool};
use crate::solve::FeSolver;
use crate::structure::split_bounds;

use super::GlmData;
use super::family::{self, EPS1};
use super::irls::{self, IrlsCfg, IrlsOut, RobustStats};
use super::levels;
use super::separation;

fn recycle_crhs(crhs: CoupledRhs) {
    par::recycle_f64(crhs.b1);
    par::recycle_f64(crhs.g_r);
    par::recycle_f64(crhs.s_xr);
}

fn recycle_prepared(pw: PreparedWeights) {
    if !pw.w_rows.is_empty() {
        par::recycle_f64(pw.w_rows);
    }
    par::recycle_f64(pw.n1);
    par::recycle_f64(pw.inv_n1);
    par::recycle_f64(pw.nr);
    par::recycle_f64(pw.diag);
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

struct PooledF64(Vec<f64>);

impl PooledF64 {
    fn uninit(len: usize) -> Result<Self, RfError> {
        if len == 0 {
            return Ok(Self(Vec::new()));
        }
        let v = par::take_f64_uninit(len)?;
        // SAFETY: callers overwrite every element of the returned buffer before reading it.
        Ok(Self(unsafe { par::assume_init(v) }))
    }

    fn from_weights_mu(tw: Option<&[f64]>, mu: &[f64], pool: &Pool) -> Result<Self, RfError> {
        let len = mu.len();
        if len == 0 {
            return Ok(Self(Vec::new()));
        }
        let mut v = par::take_f64_uninit(len)?;
        match tw {
            Some(tw) => {
                assert_eq!(tw.len(), len);
                if len <= CHUNK || pool.threads() <= 1 {
                    for (dst, (&t, &m)) in v.iter_mut().zip(tw.iter().zip(mu)) {
                        dst.write(t * m);
                    }
                } else {
                    let vp = SyncMutPtr(v.as_mut_ptr().cast::<f64>());
                    par::par_for_strided(pool, par::n_chunks(len, CHUNK), |ci| {
                        let _ = &vp;
                        let r = par::chunk_range(ci, len, CHUNK);
                        // SAFETY: `r` is disjoint across `ci` and within `0..len == tw.len() == mu.len()`.
                        unsafe {
                            let dst = std::slice::from_raw_parts_mut(vp.0.add(r.start), r.end - r.start);
                            for (d, (&t, &m)) in dst.iter_mut().zip(tw[r.clone()].iter().zip(&mu[r])) {
                                *d = t * m;
                            }
                        }
                    });
                }
            }
            None => {
                par::par_copy_uninit(&mut v, mu, pool);
            }
        }
        // SAFETY: every slot of `0..len` was initialized above.
        Ok(Self(unsafe { par::assume_init(v) }))
    }

    fn copy_from_slice(src: &[f64], pool: &Pool) -> Result<Self, RfError> {
        let len = src.len();
        if len == 0 {
            return Ok(Self(Vec::new()));
        }
        let mut v = par::take_f64_uninit(len)?;
        par::par_copy_uninit(&mut v, src, pool);
        // SAFETY: every slot of `0..len` was initialized above.
        Ok(Self(unsafe { par::assume_init(v) }))
    }

    fn into_inner(mut self) -> Vec<f64> {
        std::mem::take(&mut self.0)
    }
}

impl Drop for PooledF64 {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.0);
        if !buf.is_empty() {
            par::recycle_f64(buf);
        }
    }
}

fn add_scaled(dst: &mut [f64], src: &[f64], step: f64, pool: &Pool) {
    if dst.is_empty() {
        return;
    }
    let len = dst.len();
    assert_eq!(src.len(), len);
    if len <= CHUNK || pool.threads() <= 1 {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d += step * s;
        }
        return;
    }
    let dp = SyncMutPtr(dst.as_mut_ptr());
    par::par_for_strided(pool, par::n_chunks(len, CHUNK), |ci| {
        let _ = &dp;
        let r = par::chunk_range(ci, len, CHUNK);
        // SAFETY: `r` is disjoint across `ci` and within `0..len == src.len()`.
        unsafe {
            let dc = std::slice::from_raw_parts_mut(dp.0.add(r.start), r.end - r.start);
            for (d, &s) in dc.iter_mut().zip(&src[r]) {
                *d += step * s;
            }
        }
    });
}

fn copy_vec(dst: &mut [f64], src: &[f64], pool: &Pool) {
    if dst.is_empty() {
        return;
    }
    let len = dst.len();
    assert_eq!(src.len(), len);
    if len <= CHUNK || pool.threads() <= 1 {
        dst.copy_from_slice(src);
        return;
    }
    let dp = SyncMutPtr(dst.as_mut_ptr());
    par::par_for_strided(pool, par::n_chunks(len, CHUNK), |ci| {
        let _ = &dp;
        let r = par::chunk_range(ci, len, CHUNK);
        // SAFETY: `r` is disjoint across `ci` and within `0..len == src.len()`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(r.start), dp.0.add(r.start), r.end - r.start);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn maybe_materialize_lny(
    d: &GlmData,
    eta: &[f64],
    mu: &mut [f64],
    sep: Option<&[bool]>,
    lny: &mut Vec<f64>,
    const_lny: &mut f64,
    raw_sum: &mut f64,
    pool: &Pool,
) -> Result<(), RfError> {
    let cur = *raw_sum + *const_lny;
    if !lny.is_empty() || !cur.is_finite() || const_lny.abs() <= 1e6 * cur.abs().max(1.0) {
        return Ok(());
    }
    *lny = irls::ln_y(Family::Poisson, &d.y, pool)?;
    *const_lny = 0.0;
    let tw = d.tw.as_deref();
    let lny_ref = lny.as_slice();
    assert_eq!(mu.len(), d.n);
    let parts: Vec<f64> = if d.n <= CHUNK || pool.threads() <= 1 {
        mu.chunks_mut(CHUNK)
            .enumerate()
            .map(|(c, mc)| {
                let base = c * CHUNK;
                let end = base + mc.len();
                irls::mu_dev_slices(Family::Poisson, &d.y, tw, base, &eta[base..end], sep.map(|s| &s[base..end]), lny_ref, mc)
            })
            .collect()
    } else {
        let mp = SyncMutPtr(mu.as_mut_ptr());
        par::par_map_strided(pool, par::n_chunks(d.n, CHUNK), |ci| {
            let _ = &mp;
            let r = par::chunk_range(ci, d.n, CHUNK);
            // SAFETY: `r` is disjoint across `ci` and within `0..d.n == mu.len()`.
            let mc = unsafe { std::slice::from_raw_parts_mut(mp.0.add(r.start), r.end - r.start) };
            irls::mu_dev_slices(
                Family::Poisson,
                &d.y,
                tw,
                r.start,
                &eta[r.clone()],
                sep.map(|s| &s[r]),
                lny_ref,
                mc,
            )
        })
    };
    *raw_sum = parts.into_iter().fold(0.0, |a, b| a + b);
    Ok(())
}

/// Runs coupled single-RHS Poisson Newton iterations from `mu` (updating `mu` and `eta` in place).
/// Returns `Ok(None)` without discarding the last finite accepted `(mu, eta)` when the solver
/// detects collinearity or fails to step cleanly, so the caller can fall back to [`super::irls::irls`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_poisson(
    fe: &mut FeSolver,
    d: &GlmData,
    mu: &mut Vec<f64>,
    eta: &mut Vec<f64>,
    c: &IrlsCfg,
    init_simple: Option<f64>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<IrlsOut>, RfError> {
    let n = d.n;
    if n == 0 {
        return Ok(None);
    }
    let k = d.k;
    let m = fe.structure().m;
    let g1 = fe.structure().g1;
    let r = 1 + k;
    let newton_highest = (0.1 * c.tol).max(c.highest);
    // The tolerance of the regressors net of the fixed effects, at the end.
    let x_tol = if c.exact { 0.0 } else { newton_highest };

    if init_simple.is_some() && mu.len() != n {
        let mu_u = par::take_f64_uninit(n)?;
        // SAFETY: every slot of `0..n` in `*mu` is initialized immediately below before any fallback.
        *mu = unsafe { par::assume_init(mu_u) };
    }
    let no_tw = d.tw.is_none();
    let avx2 = par::has_avx2_fma();
    let mut eta_cand = PooledF64::uninit(n)?;
    let mut mu_cand = PooledF64::uninit(n)?;
    let (mut lny, mut const_lny, mut pending_next, init_fv, init_beta0, init_dev0) = if let Some(rs) = &c.resume {
        assert!(mu.len() == n && eta.len() == n && d.y.len() == n);
        let lny = irls::ln_y(Family::Poisson, &d.y, pool)?;
        // No censoring of `mu`: `eta` is the fit so far, and rows with tiny means keep theirs.
        let dev0 = irls::update_mu_deviance(Family::Poisson, d, eta, None, &lny, mu, pool);
        let beta = if c.want_coefs { None } else { rs.beta.clone().filter(|b| b.len() == k) };
        (lny, 0.0, None, beta.is_some(), beta.unwrap_or_default(), dev0)
    } else if no_tw {
        if init_simple.is_some() && d.off.is_none() && fe.can_sinkhorn_init_with_rhs(k) {
            let (info, mut pw, crhs) = fe.poisson_sinkhorn_init_with_rhs(&d.y, &d.x, k, !c.want_coefs, d.pre_const_lny, mu, eta, pool)?;
            pw.w_rows = std::mem::take(mu);
            let d0 = if info.fit_valid && info.dev0_sum.is_finite() {
                let d0_raw = info.dev0_sum + info.const_lny;
                if d0_raw.is_finite() && info.const_lny.abs() <= 1e6 * d0_raw.abs().max(1.0) {
                    irls::finish_deviance(d0_raw, n)
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            (Vec::new(), info.const_lny, Some((pw, crhs)), info.fit_valid, info.beta0, d0)
        } else if init_simple.is_some() && d.off.is_none() && fe.can_sinkhorn_init() {
            let info = fe.poisson_sinkhorn_init(&d.y, &d.x, k, !c.want_coefs, d.pre_const_lny, mu, eta, pool)?;
            let d0 = if info.fit_valid && info.dev0_sum.is_finite() {
                let d0_raw = info.dev0_sum + info.const_lny;
                if d0_raw.is_finite() && info.const_lny.abs() <= 1e6 * d0_raw.abs().max(1.0) {
                    irls::finish_deviance(d0_raw, n)
                } else {
                    f64::NAN
                }
            } else {
                f64::NAN
            };
            (Vec::new(), info.const_lny, None, info.fit_valid, info.beta0, d0)
        } else {
            assert!(mu.len() == n && eta.len() == n && d.y.len() == n);
            let parts: Vec<f64> = if n <= CHUNK || pool.threads() <= 1 {
                mu.chunks_mut(CHUNK)
                    .zip(eta.chunks_mut(CHUNK))
                    .zip(d.y.chunks(CHUNK))
                    .map(|((mc, ec), yc)| family::poisson_init_chunk_no_lny(mc, ec, yc, init_simple, avx2))
                    .collect()
            } else {
                let mp = SyncMutPtr(mu.as_mut_ptr());
                let ep = SyncMutPtr(eta.as_mut_ptr());
                par::par_map_strided(pool, par::n_chunks(n, CHUNK), |ci| {
                    let _ = (&mp, &ep);
                    let r = par::chunk_range(ci, n, CHUNK);
                    // SAFETY: `r` is disjoint across `ci` and within `0..n == mu.len() == eta.len() == d.y.len()`.
                    let (mc, ec) = unsafe {
                        (
                            std::slice::from_raw_parts_mut(mp.0.add(r.start), r.end - r.start),
                            std::slice::from_raw_parts_mut(ep.0.add(r.start), r.end - r.start),
                        )
                    };
                    family::poisson_init_chunk_no_lny(mc, ec, &d.y[r], init_simple, avx2)
                })
            };
            (Vec::new(), parts.into_iter().fold(0.0, |a, b| a + b), None, false, Vec::new(), f64::NAN)
        }
    } else {
        assert!(mu.len() == n && eta.len() == n && d.y.len() == n);
        let init_chunk = |mc: &mut [f64], ec: &mut [f64], lc: &mut [std::mem::MaybeUninit<f64>], yc: &[f64]| {
            for (((m, e), l), &yi) in mc.iter_mut().zip(ec).zip(lc).zip(yc) {
                let c = (0.05 * yi).max(1e-3);
                let mv = if let Some(yb) = init_simple { 0.5 * (yi + yb) } else { *m };
                *m = if mv < c { c } else { mv };
                *e = family::link(Family::Poisson, *m);
                l.write(if yi > 0.0 { yi.ln() } else { 0.0 });
            }
        };
        let mut lny_u = par::take_f64_uninit(n)?;
        if n <= CHUNK || pool.threads() <= 1 {
            init_chunk(mu, eta, &mut lny_u, &d.y);
        } else {
            let mp = SyncMutPtr(mu.as_mut_ptr());
            let ep = SyncMutPtr(eta.as_mut_ptr());
            let lp = SyncMutPtr(lny_u.as_mut_ptr());
            par::par_for_strided(pool, par::n_chunks(n, CHUNK), |ci| {
                let _ = (&mp, &ep, &lp);
                let r = par::chunk_range(ci, n, CHUNK);
                // SAFETY: `r` is disjoint across `ci` and within `0..n == mu.len() == eta.len() == lny_u.len() == d.y.len()`.
                let (mc, ec, lc) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(mp.0.add(r.start), r.end - r.start),
                        std::slice::from_raw_parts_mut(ep.0.add(r.start), r.end - r.start),
                        std::slice::from_raw_parts_mut(lp.0.add(r.start), r.end - r.start),
                    )
                };
                init_chunk(mc, ec, lc, &d.y[r]);
            });
        }
        // SAFETY: every slot of `0..n` was written above.
        (unsafe { par::assume_init(lny_u) }, 0.0, None, false, Vec::new(), f64::NAN)
    };
    let mut w_cur = if no_tw { None } else { Some(PooledF64::from_weights_mu(d.tw.as_deref(), mu, pool)?) };
    let mut w_cand = if no_tw { None } else { Some(PooledF64::uninit(n)?) };

    let mut beta_cur = if init_fv && init_beta0.len() == k { init_beta0 } else { vec![0.0; k] };
    let mut gamma_1_cur = if c.want_coefs { vec![0.0; g1] } else { Vec::new() };
    let mut gamma_r_cur = if c.want_coefs { vec![0.0; m] } else { Vec::new() };
    let mut d_gamma_1 = if c.want_coefs { vec![0.0; g1] } else { Vec::new() };
    let mut fit_valid = init_fv;

    let log_septol = irls::MU_TOL.ln();
    let mut sep = if c.check_sep { vec![false; n] } else { Vec::new() };
    let mut n_sep = 0usize;
    let mut dev_trace = Vec::new();
    let mut tol_in = c.start_tol;
    let mut alt_tol = f64::NAN;
    let mut hist = [f64::NAN; 3];
    let mut eps = f64::NAN;
    let mut prev_eps = f64::NAN;
    let mut init_eps1 = f64::NAN;
    let mut dev = init_dev0;
    let mut iter = 0usize;
    let mut subiter = 0usize;
    let (mut unsettled, mut waited) = (0.0f64, 0usize);
    let mut prev_halved = false;
    let noise = std::cell::OnceCell::new();
    let noise = || *noise.get_or_init(|| irls::deviance_noise(d, pool));
    let mut final_crhs = None;
    let mut x_fe_warm: Option<PooledF64> = None;
    let mut final_x_fe: Option<PooledF64> = None;
    let mut candidates: Vec<f64> = Vec::new();
    let mut verdict: Option<separation::Certified> = None;
    let mut sep_certified = false;
    // Some zero row fell in one of the scans.
    let mut fell = false;
    if let Some(rs) = &c.resume {
        // The former run's last iteration counts as this run's first.
        iter = 1;
        eps = rs.eps;
        tol_in = rs.tol_in.max(newton_highest);
    }

    loop {
        iter += 1;
        if iter > c.maxiter {
            if let Some((pw, crhs_p)) = pending_next.take() {
                recycle_prepared(pw);
                recycle_crhs(crhs_p);
            }
            if !lny.is_empty() {
                par::recycle_f64(lny);
            }
            return Err(RfError::Code(430, format!("Failed to converge in {} iterations (eps={})", c.maxiter, irls::fmt_e(eps, 6))));
        }
        ctx.check()?;
        let mut t_phase = Instant::now();
        let predicted_hist = irls::predict_eps(&mut hist, eps);
        let predicted = if predicted_hist.is_finite() {
            predicted_hist
        } else if prev_eps.is_finite() && prev_eps > 0.0 && eps.is_finite() && eps > 0.0 && eps < 0.05 * prev_eps {
            eps * (eps / prev_eps)
        } else {
            f64::NAN
        };
        let fast = k > 0 && tol_in > c.tol * 11.0 && (eps.is_nan() || eps >= c.tol) && (predicted.is_nan() || predicted > c.tol);
        let next_polish = iter > 1
            && (eps < 5.0 * c.tol
                || (eps < 50.0 * c.tol && predicted.is_finite() && predicted < 5e-4 * c.tol))
            && tol_in <= newton_highest
            && !fast;
        let cg_tol = if c.resume.is_some() && !fit_valid {
            // Solves for the whole linear predictor: loose, it would lose the fit so far.
            newton_highest
        } else if prev_halved {
            tol_in.min(1e-4)
        } else if c.exact || next_polish || (iter > 1 && eps < c.tol) {
            tol_in
        } else if iter == 1 {
            if fit_valid && k >= 2 && k <= 16 {
                tol_in.max(1.5e-2)
            } else {
                tol_in.max(6.0e-2)
            }
        } else if eps.is_nan() {
            if init_eps1.is_finite() && init_eps1 < 2e-2 && fit_valid && k >= 2 && k <= 16 {
                (0.04 * init_eps1.sqrt()).clamp(tol_in, 2.0e-3)
            } else {
                tol_in.max(6.0e-2)
            }
        } else if eps > 1e-3 {
            (0.40 * eps.sqrt()).clamp(tol_in, 6.0e-2)
        } else if k >= 2 && k <= 16 {
            if eps > 1e-4 {
                (0.35 * eps.sqrt()).clamp(tol_in, 1.5e-2)
            } else {
                (0.08 * eps.sqrt()).clamp(tol_in, 5.0e-4)
            }
        } else if k == 1 && eps > 1e-4 {
            (0.75 * eps.sqrt()).clamp(tol_in, 6.0e-2)
        } else {
            (0.25 * eps.sqrt()).clamp(tol_in, 6.0e-2)
        };
        let likely_final = next_polish && n_sep == 0 && cg_tol <= 1.1 * newton_highest;
        let warm_penult = !likely_final
            && k > 0
            && k <= 2
            && iter > 1
            && eps.is_finite()
            && eps < 5e-5
            && cg_tol <= 2.5e-3
            && n_sep == 0
            && !prev_halved
            && !fe.has_exact_coupled_ready();
        let want_x_fe = (likely_final || warm_penult) && k > 0 && k <= 12;
        let col0_tol_mult = if c.resume.is_some() {
            // `eps` is tiny right after a resume; the relaxed final solve would cost the VCE digits.
            1.0
        } else if likely_final && eps.is_finite() && eps < 3e-9 {
            1000.0
        } else if likely_final && eps.is_finite() && eps < 5e-9 {
            120.0
        } else if likely_final && eps.is_finite() && eps < 1e-8 {
            40.0
        } else if likely_final && eps.is_finite() && eps < 1e-7 {
            2.0
        } else if likely_final && eps.is_finite() && eps < 1e-6 {
            1.0
        } else {
            1.0
        };

        let crhs = if let Some((pw, crhs_p)) = pending_next.take() {
            if ctx.check().is_err() {
                recycle_prepared(pw);
                recycle_crhs(crhs_p);
                if !lny.is_empty() {
                    par::recycle_f64(lny);
                }
                return Err(RfError::Interrupted);
            }
            let prev_w = fe.commit_prepared_weights(pw, ctx);
            if let Some(buf) = prev_w {
                if buf.len() == n {
                    if mu_cand.0.len() != n {
                        mu_cand.0 = buf;
                    } else if mu.len() != n {
                        *mu = buf;
                    } else {
                        par::recycle_f64(buf);
                    }
                } else {
                    par::recycle_f64(buf);
                }
            }
            crhs_p
        } else if no_tw {
            let w_in = std::mem::take(mu);
            let (prev_w, crhs) = fe.set_weights_and_coupled_rhs(w_in, &d.y, None, None, eta, d.off.as_deref(), fit_valid, &d.x, k, pool, ctx)?;
            if let Some(buf) = prev_w {
                if buf.len() == n {
                    if mu_cand.0.len() != n {
                        mu_cand.0 = buf;
                    } else if mu.len() != n {
                        *mu = buf;
                    } else {
                        par::recycle_f64(buf);
                    }
                } else {
                    par::recycle_f64(buf);
                }
            }
            crhs
        } else {
            let wc = w_cur.take().expect("w_cur when tw is Some");
            let (prev_w, crhs) = fe.set_weights_and_coupled_rhs(
                wc.into_inner(),
                &d.y,
                Some(mu),
                d.tw.as_deref(),
                eta,
                d.off.as_deref(),
                fit_valid,
                &d.x,
                k,
                pool,
                ctx,
            )?;
            w_cur = Some(match prev_w {
                Some(buf) if buf.len() == n => PooledF64(buf),
                Some(buf) => {
                    par::recycle_f64(buf);
                    PooledF64::uninit(n)?
                }
                None => PooledF64::uninit(n)?,
            });
            crhs
        };
        crate::solve::log_phase(ctx, &mut t_phase, "newton: set weights + coupled rhs");

        let x_warm_ref = x_fe_warm.as_ref().map(|w| w.0.as_slice());
        let Some(mut sol) =
            fe.solve_coupled_step(&crhs, k, cg_tol, c.inner_maxiter, want_x_fe, col0_tol_mult, x_warm_ref, pool, ctx)?
        else {
            if no_tw {
                if let Some(ws) = fe.weights() {
                    mu.resize(n, 0.0);
                    copy_vec(mu, ws, pool);
                }
            }
            par::recycle_f64(crhs.b1);
            par::recycle_f64(crhs.g_r);
            par::recycle_f64(crhs.s_xr);
            if !lny.is_empty() {
                par::recycle_f64(lny);
            }
            return Ok(None);
        };
        subiter += sol.iterations;
        crate::solve::log_phase(ctx, &mut t_phase, "newton: coupled solve");

        let mut step = 1.0f64;
        let mut halved = false;
        let cur_x_fe = sol.x_fe.take().map(PooledF64);
        let check_sep = c.check_sep && n_sep > 0;
        if mu_cand.0.len() != n {
            mu_cand = PooledF64::uninit(n)?;
        }
        // With one fixed effect, the pass that also prepares the next step is the faster one.
        let (mut upd, mut next_opt) = if no_tw && (!likely_final || fe.structure().blocks.is_empty()) {
            fe.coupled_step_and_next_rhs(
                &crhs.b1,
                &sol.d_beta,
                &sol.d_gamma_r,
                &mut d_gamma_1,
                fit_valid,
                &d.x,
                k,
                &d.y,
                d.off.as_deref(),
                &lny,
                check_sep.then_some(sep.as_slice()),
                eta,
                &mut eta_cand.0,
                &mut mu_cand.0,
                pool,
            )?
        } else {
            let u = fe.coupled_step_update(
                &crhs.b1,
                &sol.d_beta,
                &sol.d_gamma_r,
                &mut d_gamma_1,
                fit_valid,
                step,
                true,
                &d.x,
                k,
                &d.y,
                d.tw.as_deref(),
                d.off.as_deref(),
                &lny,
                check_sep.then_some(sep.as_slice()),
                eta,
                &mut eta_cand.0,
                &mut mu_cand.0,
                w_cand.as_mut().map(|w| w.0.as_mut_slice()),
                pool,
            );
            (u, None)
        };
        if upd.all_finite && lny.is_empty() {
            if let Err(e) = maybe_materialize_lny(
                d,
                &eta_cand.0,
                &mut mu_cand.0,
                check_sep.then_some(sep.as_slice()),
                &mut lny,
                &mut const_lny,
                &mut upd.dev_sum,
                pool,
            ) {
                if let Some((pw, crhs_n)) = next_opt.take() {
                    recycle_prepared(pw);
                    recycle_crhs(crhs_n);
                }
                recycle_crhs(crhs);
                par::recycle_f64(sol.d_gamma_r);
                return Err(e);
            }
        }
        let mut cand_dev = irls::finish_deviance(upd.dev_sum + const_lny, n);
        let mut h = 0usize;
        let higher = |cand: f64| (iter > 1 || dev.is_finite()) && cand > dev + 1e-9 * dev.abs().max(1.0) && cand > dev + noise();
        while h < 16 && (!upd.all_finite || !cand_dev.is_finite() || higher(cand_dev)) {
            if let Some((pw, crhs_n)) = next_opt.take() {
                recycle_prepared(pw);
                recycle_crhs(crhs_n);
            }
            if let Err(e) = ctx.check() {
                recycle_crhs(crhs);
                par::recycle_f64(sol.d_gamma_r);
                if !lny.is_empty() {
                    par::recycle_f64(lny);
                }
                return Err(e);
            }
            step *= 0.5;
            halved = true;
            let compute_dg1_half = d_gamma_1.is_empty();
            if compute_dg1_half {
                d_gamma_1.resize(g1, 0.0);
            }
            upd = fe.coupled_step_update(
                &crhs.b1,
                &sol.d_beta,
                &sol.d_gamma_r,
                &mut d_gamma_1,
                fit_valid,
                step,
                compute_dg1_half,
                &d.x,
                k,
                &d.y,
                d.tw.as_deref(),
                d.off.as_deref(),
                &lny,
                check_sep.then_some(sep.as_slice()),
                eta,
                &mut eta_cand.0,
                &mut mu_cand.0,
                w_cand.as_mut().map(|w| w.0.as_mut_slice()),
                pool,
            );
            if upd.all_finite && lny.is_empty() {
                if let Err(e) = maybe_materialize_lny(
                    d,
                    &eta_cand.0,
                    &mut mu_cand.0,
                    check_sep.then_some(sep.as_slice()),
                    &mut lny,
                    &mut const_lny,
                    &mut upd.dev_sum,
                    pool,
                ) {
                    recycle_crhs(crhs);
                    par::recycle_f64(sol.d_gamma_r);
                    return Err(e);
                }
            }
            cand_dev = irls::finish_deviance(upd.dev_sum + const_lny, n);
            h += 1;
        }
        // Not a step to take, however short: IRLS goes on from the last good means.
        let astray = halved && dev.is_finite() && cand_dev > dev + dev.abs().max(1.0);
        if !upd.all_finite || !cand_dev.is_finite() || astray {
            if let Some((pw, crhs_n)) = next_opt.take() {
                recycle_prepared(pw);
                recycle_crhs(crhs_n);
            }
            if no_tw {
                if let Some(ws) = fe.weights() {
                    mu.resize(n, 0.0);
                    copy_vec(mu, ws, pool);
                }
            }
            recycle_crhs(crhs);
            par::recycle_f64(sol.d_gamma_r);
            if !lny.is_empty() {
                par::recycle_f64(lny);
            }
            return Ok(None);
        }

        let old_dev = dev;
        let mut dev_sum = upd.dev_sum;
        let mut min_eta = upd.min_unsep;
        if c.check_sep {
            let adj0 = log_septol + (upd.min_pos + 5.0).min(0.0);
            if upd.min_zero_unsep <= adj0 {
                if let Some((pw, crhs_n)) = next_opt.take() {
                    recycle_prepared(pw);
                    recycle_crhs(crhs_n);
                }
                let st = fe.structure();
                let tb = &st.parts;
                let nt = tb.len().saturating_sub(1);
                let cb = st.cell_bounds(tb);
                let rb: Vec<usize> = cb.iter().map(|&cell| st.cell_row(cell)).collect();
                let tw = d.tw.as_deref();
                let sp_pieces = split_bounds(&mut sep[..n], &rb);
                let mp_pieces = split_bounds(&mut mu_cand.0[..n], &rb);
                let wp_pieces: Vec<Option<&mut [f64]>> = match w_cand.as_mut() {
                    Some(wc) => split_bounds(&mut wc.0[..n], &rb).into_iter().map(Some).collect(),
                    None => (0..nt).map(|_| None).collect(),
                };
                let eta_cand_ref = &eta_cand.0;
                let sep_task = |(t, ((sc, mc), wc_opt)): (usize, ((&mut [bool], &mut [f64]), Option<&mut [f64]>))| -> (usize, f64, f64) {
                    let row0 = rb[t];
                    let mut cnt = 0usize;
                    let mut lmin = f64::INFINITY;
                    for (j, s) in sc.iter_mut().enumerate() {
                        let i = row0 + j;
                        let ev = eta_cand_ref[i];
                        if !*s && d.y[i] == 0.0 && ev <= adj0 {
                            *s = true;
                        }
                        if *s {
                            cnt += 1;
                        } else {
                            lmin = lmin.min(ev);
                        }
                    }
                    let dp = irls::mu_dev_slices(Family::Poisson, &d.y, tw, row0, &eta_cand_ref[row0..row0 + sc.len()], Some(sc), &lny, mc);
                    if let Some(wc) = wc_opt {
                        if let Some(tws) = tw {
                            for (j, (&mv, wo)) in mc.iter().zip(wc.iter_mut()).enumerate() {
                                *wo = tws[row0 + j] * mv;
                            }
                        } else {
                            wc.copy_from_slice(mc);
                        }
                    }
                    (cnt, dp, lmin)
                };
                let parts: Vec<(usize, f64, f64)> = if nt <= 1 || pool.threads() <= 1 {
                    sp_pieces.into_iter().zip(mp_pieces).zip(wp_pieces).enumerate().map(sep_task).collect()
                } else {
                    pool.install(|| sp_pieces.into_par_iter().zip(mp_pieces).zip(wp_pieces).enumerate().map(sep_task).collect())
                };
                let (cnt, new_sum, new_min) =
                    parts.into_iter().fold((0usize, 0.0f64, f64::INFINITY), |a, p| (a.0 + p.0, a.1 + p.1, a.2.min(p.2)));
                n_sep = cnt;
                dev_sum = new_sum;
                min_eta = new_min;
                if lny.is_empty() {
                    if let Err(e) = maybe_materialize_lny(d, &eta_cand.0, &mut mu_cand.0, Some(&sep[..n]), &mut lny, &mut const_lny, &mut dev_sum, pool)
                    {
                        recycle_crhs(crhs);
                        par::recycle_f64(sol.d_gamma_r);
                        return Err(e);
                    }
                }
            }
        }
        dev = irls::finish_deviance(dev_sum + const_lny, n);
        dev_trace.push(dev * c.sd_y);
        crate::solve::log_phase(ctx, &mut t_phase, "newton: step update");

        let mut delta = old_dev - dev;
        if !delta.is_nan() && dev < 0.1 * delta {
            delta = dev;
        }
        if iter > 1 {
            prev_eps = eps;
            let denom = dev.min(old_dev).max(0.1);
            eps = delta.abs() / denom;
            if iter >= irls::NOISE_ITER && eps >= c.tol && (old_dev - dev).abs() <= noise() {
                eps = 0.0;
            }
        } else if old_dev.is_finite() {
            let denom = dev.min(old_dev).max(0.1);
            init_eps1 = delta.abs() / denom;
        }
        let need_polish = !c.exact && (tol_in > 1.1 * newton_highest || cg_tol > 1.1 * newton_highest);
        let mut converged = iter > 1 && !halved && eps < c.tol && !fast && !need_polish;
        let level = c.step_sep.unwrap_or(separation::STEP_LEVEL);
        // The search for a certificate on the whole sample waits until the candidates are settled;
        // the one on the moving levels alone costs next to nothing and starts earlier.
        let settled = converged || (eps < separation::STEP_EPS && cg_tol <= separation::STEP_CG_TOL);
        let judge = c.step_sep.is_some() && iter > 1 && !halved && (settled || eps < separation::STEP_EPS_EARLY);
        if judge || converged {
            let s = separation::scan_step(&d.y, eta, &eta_cand.0, level, pool);
            if converged {
                let step = if c.may_fall { s.max_pos } else { s.max_rest };
                let settled = step <= separation::LAST_STEP;
                unsettled = if settled { 0.0 } else { step };
                waited += usize::from(!settled);
                converged = settled || waited > separation::LAST_STEP_WAIT || c.may_fall && iter == c.maxiter;
            }
            fell |= s.max_zero >= 0.5;
            if judge && converged && s.max_zero < 0.5 {
                sep_certified = true;
            } else if judge && s.max_zero >= 0.5 {
                let last = levels::LastStep { eta_old: eta, eta_new: &eta_cand.0, x: &d.x, d_beta: &sol.d_beta, d_gamma: &sol.d_gamma_r };
                let falls = |i: usize| d.y[i] == 0.0 && last.eta_old[i] - last.eta_new[i] > 0.5;
                let found = levels::certify_by_levels(fe.structure(), falls, s.falling, &last, separation::STEP_LEVEL, pool);
                if ctx.verbose >= 2 {
                    let (sure, left) = found.as_ref().map_or((0, 0), |v| (v.found, v.left));
                    ctx.log(&format!("fixreg: separation certificate on the moving levels: {sure} rows, {left} candidates left"));
                }
                // A few candidates may be left: zero rows that still fall for another reason, or
                // that need a regressor to separate. The rest of the fit judges them.
                if let Some(v) = found.filter(|v| 4 * v.left <= v.found) {
                    candidates = separation::step_candidates(&d.y, eta, &eta_cand.0, 0.5, pool);
                    verdict = Some(separation::Certified::Separated(v.z));
                } else if settled && (converged || s.gap(level)) {
                    let floor = if converged { (10.0 * s.max_pos).max(1e-5) } else { level };
                    candidates = separation::step_candidates(&d.y, eta, &eta_cand.0, floor, pool);
                }
            }
            crate::solve::log_phase(ctx, &mut t_phase, "newton: separation scan");
        }
        if c.log {
            let flags = format!(
                "{}{}{}{}",
                if iter > 1 { ' ' } else { 'P' },
                if sol.exact { 'S' } else { ' ' },
                if halved { 'H' } else { ' ' },
                if converged { 'O' } else { ' ' }
            );
            let mut line = format!(
                "{{txt}}Iteration {iter}:{{col 16}}deviance = {{res}}{:<11}{{col 39}}{{txt}}eps = {{res}}{:<9}{{txt}}{{col 55}}iters = {{res}}{}{{col 68}}{{txt}}tol ={{res}}{:>8}{{col 82}}{{txt}} min(eta) = {{res}}{:>6.2}  {{txt}}{flags}",
                irls::fmt_e(dev * c.sd_y, 4),
                irls::fmt_e(eps, 2),
                sol.iterations,
                irls::fmt_e(tol_in, 1),
                min_eta
            );
            if n_sep > 0 {
                line.push_str(&format!("{{col 108}}{{txt}} sep.obs. = {{res}}{n_sep}"));
            }
            ctx.log(&line);
        }

        if fit_valid {
            for (b, &db) in beta_cur.iter_mut().zip(&sol.d_beta) {
                *b += step * db;
            }
            if c.want_coefs {
                add_scaled(&mut gamma_1_cur, &d_gamma_1, step, pool);
                add_scaled(&mut gamma_r_cur, &sol.d_gamma_r, step, pool);
            }
        } else if step == 1.0 {
            beta_cur.copy_from_slice(&sol.d_beta);
            if c.want_coefs {
                copy_vec(&mut gamma_1_cur, &d_gamma_1, pool);
                copy_vec(&mut gamma_r_cur, &sol.d_gamma_r, pool);
            }
            fit_valid = true;
        }
        par::recycle_f64(sol.d_gamma_r);

        if converged && n_sep == 0 && candidates.is_empty() {
            if let Some((pw, crhs_n)) = next_opt.take() {
                recycle_prepared(pw);
                recycle_crhs(crhs_n);
            }
            // Keep `w_old` (already owned by `fe`), `mu_old`, `eta` (= eta_old), and `crhs`
            // intact so post-convergence finalization can residualize `X` without re-walking rows.
            final_crhs = Some(crhs);
            final_x_fe = cur_x_fe;
            break;
        }
        recycle_crhs(crhs);
        x_fe_warm = if !halved && n_sep == 0 { cur_x_fe } else { None };

        std::mem::swap(eta, &mut eta_cand.0);
        if converged || !candidates.is_empty() {
            if let Some((pw, crhs_n)) = next_opt.take() {
                recycle_prepared(pw);
                recycle_crhs(crhs_n);
            }
            std::mem::swap(mu, &mut mu_cand.0);
            if let (Some(wc), Some(wd)) = (w_cur.as_mut(), w_cand.as_mut()) {
                std::mem::swap(&mut wc.0, &mut wd.0);
            }
            break;
        }
        if let Some((mut pw, crhs_next)) = next_opt.take() {
            pw.w_rows = std::mem::take(&mut mu_cand.0);
            if mu.len() == n {
                mu_cand.0 = std::mem::take(mu);
            }
            pending_next = Some((pw, crhs_next));
        } else {
            std::mem::swap(mu, &mut mu_cand.0);
            if let (Some(wc), Some(wd)) = (w_cur.as_mut(), w_cand.as_mut()) {
                std::mem::swap(&mut wc.0, &mut wd.0);
            }
        }
        prev_halved = halved;

        if iter > 1 && eps < c.tol && (need_polish || fast) {
            tol_in = newton_highest;
        } else {
            if eps < tol_in {
                tol_in = (0.1 * tol_in).min(alt_tol).max(newton_highest);
                alt_tol = 10f64.powf(-(1.0 / (0.1 * eps).max(EPS1)).log10().ceil());
            }
            if irls::inrange(c.tol, predicted, eps) && irls::inrange(tol_in / newton_highest, 1.1, 10.1) {
                tol_in *= 0.1;
            }
            if eps <= 5e-4 && m > 0 && !c.exact {
                let mut h_next = hist;
                let pred_h = irls::predict_eps(&mut h_next, eps);
                let pred_next = if pred_h.is_finite() {
                    pred_h
                } else if prev_eps.is_finite() && prev_eps > 0.0 && eps > 0.0 && eps < 0.05 * prev_eps {
                    eps * (eps / prev_eps)
                } else {
                    f64::NAN
                };
                let next_final = eps < 5.0 * c.tol
                    || (eps < 50.0 * c.tol && pred_next.is_finite() && pred_next < 5e-4 * c.tol);
                let target = if next_final {
                    newton_highest
                } else {
                    (0.1 * eps).max(100.0 * newton_highest)
                };
                tol_in = target.min(tol_in).max(newton_highest);
                if tol_in <= 10.0 * newton_highest {
                    tol_in = newton_highest;
                }
            }
        }
    }

    drop(x_fe_warm);
    if !lny.is_empty() {
        par::recycle_f64(lny);
    }

    if !candidates.is_empty() {
        return Ok(Some(IrlsOut {
            iter,
            subiter,
            deviance: dev,
            dev_trace,
            block: Vec::new(),
            w: Vec::new(),
            beta: beta_cur,
            resid: Vec::new(),
            coefs: None,
            robust_stats: None,
            separated: Vec::new(),
            n_sep: 0,
            tol_in,
            x_tol: 0.0,
            converged: eps < c.tol,
            excluded: vec![false; k],
            sep_candidates: candidates,
            sep_verdict: verdict,
            sep_certified: false,
            fell,
            unsettled,
            eps,
        }));
    }

    if n_sep > 0 {
        drop(final_x_fe);
        let w_ret = if no_tw {
            PooledF64::copy_from_slice(mu, pool)?.into_inner()
        } else {
            w_cur.take().expect("w_cur when tw is Some").into_inner()
        };
        return Ok(Some(IrlsOut {
            iter,
            subiter,
            deviance: dev,
            dev_trace,
            block: Vec::new(),
            w: w_ret,
            beta: beta_cur,
            resid: Vec::new(),
            coefs: None,
            robust_stats: None,
            separated: sep,
            n_sep,
            tol_in,
            x_tol,
            converged: true,
            excluded: vec![false; k],
            sep_candidates: Vec::new(),
            sep_verdict: None,
            sep_certified,
            fell,
            unsettled,
            eps,
        }));
    }

    if !fit_valid {
        drop(final_x_fe);
        if no_tw {
            if let Some(ws) = fe.weights() {
                mu.resize(n, 0.0);
                copy_vec(mu, ws, pool);
            }
        }
        return Ok(None);
    }

    let mut t_phase = Instant::now();
    // `fe` already has `w_cur` (= w_old) loaded from the final Newton step, so its
    // preconditioners remain fresh for residualizing `X`.
    let (x_res_guard, x_coefs) = if k > 0 {
        if !c.want_coefs && c.lean_poisson_robust && no_tw && k <= 32 && final_crhs.is_some() {
            let crhs = final_crhs.take().expect("checked");
            let (raw, x_fe) = if let Some(cached) = final_x_fe.take() {
                let raw = fe.poisson_robust_from_cached_x_fe(
                    &d.x,
                    k,
                    &beta_cur,
                    &crhs,
                    &cached.0,
                    &d.y,
                    d.off.as_deref(),
                    eta,
                    &eta_cand.0,
                    &mu_cand.0,
                    c.has_const,
                    c.sd_y,
                    family::MU_MIN,
                    pool,
                    ctx,
                );
                crate::solve::log_phase(ctx, &mut t_phase, "newton: post residualize+robust");
                (raw, cached.into_inner())
            } else {
                let opts = SolveOpts { tol: newton_highest, maxiter: c.inner_maxiter, want_coefs: false };
                let (x_info, raw, x_fe) = fe.residualize_x_poisson_robust(
                    &d.x,
                    k,
                    &beta_cur,
                    &crhs,
                    &d.y,
                    d.off.as_deref(),
                    eta,
                    &eta_cand.0,
                    &mu_cand.0,
                    c.has_const,
                    c.sd_y,
                    family::MU_MIN,
                    &opts,
                    pool,
                    ctx,
                )?;
                subiter += x_info.iterations;
                crate::solve::log_phase(ctx, &mut t_phase, "newton: post residualize+robust");
                (raw, x_fe)
            };

            let big_n = n as f64;
            let sumw = raw.sumw;
            let cw = big_n / sumw;
            let (xbar, lin_mean) = if c.has_const {
                let xbar: Vec<f64> = raw.mx_sum.iter().map(|&v| v / sumw).collect();
                let lin_mean = raw.lin_sum / sumw - if d.off.is_some() { raw.off_sum / sumw } else { 0.0 };
                (xbar, lin_mean)
            } else {
                (Vec::new(), 0.0)
            };
            let ll0mu = raw.y_sum / big_n;
            let mut gxx = raw.gxx_upper;
            crate::vcov::mirror_upper(&mut gxx, k);
            gxx.iter_mut().for_each(|v| *v *= cw);
            let (inv, dropped) = crate::vcov::invsym(&gxx, k, crate::vcov::INVSYM_TOL);
            let msize = k + usize::from(c.has_const);
            let mut meat = vec![0.0f64; msize * msize];
            let cw2 = cw * cw;
            for a in 0..k {
                let xa = if c.has_const { xbar[a] } else { 0.0 };
                for b in a..k {
                    let xb = if c.has_const { xbar[b] } else { 0.0 };
                    meat[a * msize + b] = cw2 * (raw.meat0_zz[a * k + b] + xa * raw.meat0_z[b] + xb * raw.meat0_z[a] + xa * xb * raw.meat0_1);
                }
                if c.has_const {
                    meat[a * msize + k] = cw2 * (raw.meat0_z[a] + xa * raw.meat0_1);
                }
            }
            if c.has_const {
                meat[k * msize + k] = cw2 * raw.meat0_1;
            }
            crate::vcov::mirror_upper(&mut meat, msize);
            let mut meat_net = raw.meat0_zz;
            crate::vcov::mirror_upper(&mut meat_net, k);
            let floored = par::sum_chunks(pool, n, CHUNK, 1, |range, acc| acc[0] += mu_cand.0[range].iter().filter(|&&m| m <= family::MU_MIN).count() as f64);
            // Nearly collinear regressors take a basis, which needs their rows.
            let rounded = || {
                let bread = if c.has_const { crate::vcov::inv_ext(&inv, k, &xbar, big_n) } else { inv.clone() };
                crate::vcov::sandwich_rounding(&bread, &meat, msize) > super::check::SE_REL
            };
            let nearly_collinear = crate::vcov::inflation(&gxx, &inv, k, &xbar, big_n) > crate::vcov::INFLATED && rounded();
            let check_needs_rows = nearly_collinear || super::fits_perfectly(cw * raw.rss0, big_n, &eta_cand.0) || super::check::needs_rows(&gxx, &inv, &meat_net, raw.meat0_1, &raw.drift, floored[0] as usize, &beta_cur, cw, big_n, x_tol, &d.x, pool);
            if !dropped.iter().any(|&dr| dr) && !check_needs_rows {
                let ln_sd = c.sd_y.ln();
                let ll0_c = ll0mu * c.sd_y;
                let ll0_ycoef = c.sd_y * (ll0mu.ln() + ln_sd);
                let ll_0 = raw.y_sum * ll0_ycoef - big_n * ll0_c - raw.sum_lg;
                par::recycle_f64(crhs.b1);
                par::recycle_f64(crhs.g_r);
                par::recycle_f64(crhs.s_xr);
                par::recycle_f64(x_fe);
                std::mem::swap(eta, &mut eta_cand.0);
                std::mem::swap(mu, &mut mu_cand.0);
                drop(eta_cand);
                drop(mu_cand);
                drop(w_cur);
                drop(w_cand);
                return Ok(Some(IrlsOut {
                    iter,
                    subiter,
                    deviance: dev,
                    dev_trace,
                    block: Vec::new(),
                    w: Vec::new(),
                    beta: beta_cur,
                    resid: Vec::new(),
                    coefs: None,
                    robust_stats: Some(RobustStats {
                        sumw,
                        xbar,
                        lin_mean,
                        ll0mu,
                        gxx,
                        meat,
                        rss: cw * raw.rss0,
                        ll: raw.ll,
                        ll_0,
                        meat_net,
                        score: raw.score,
                        drift: raw.drift,
                    }),
                    separated: sep,
                    n_sep: 0,
                    tol_in,
                    x_tol,
                    converged: true,
                    excluded: vec![false; k],
                    sep_candidates: Vec::new(),
                    sep_verdict: None,
                    sep_certified,
                    fell,
                    unsettled,
                    eps,
                }));
            }
            let mut x_res = PooledF64::copy_from_slice(&d.x, pool)?;
            let _ = fe.materialize_x_res_from_coupled(&mut x_res.0, k, &crhs, &x_fe, false, pool)?;
            par::recycle_f64(crhs.b1);
            par::recycle_f64(crhs.g_r);
            par::recycle_f64(crhs.s_xr);
            par::recycle_f64(x_fe);
            (Some(x_res), None)
        } else if final_crhs.is_some() && final_x_fe.is_some() {
            let crhs = final_crhs.take().expect("checked");
            let x_fe = final_x_fe.take().expect("checked");
            let mut x_res = PooledF64::copy_from_slice(&d.x, pool)?;
            let x_coefs = fe.materialize_x_res_from_coupled(&mut x_res.0, k, &crhs, &x_fe.0, c.want_coefs, pool)?;
            par::recycle_f64(crhs.b1);
            par::recycle_f64(crhs.g_r);
            par::recycle_f64(crhs.s_xr);
            drop(x_fe);
            crate::solve::log_phase(ctx, &mut t_phase, "newton: post residualize X");
            (Some(x_res), x_coefs)
        } else {
            drop(final_x_fe.take());
            let mut x_res = PooledF64::copy_from_slice(&d.x, pool)?;
            let opts = SolveOpts { tol: newton_highest, maxiter: c.inner_maxiter, want_coefs: c.want_coefs };
            let x_info = match final_crhs.take() {
                Some(crhs) => {
                    let info = fe.residualize_with_coupled_rhs(&mut x_res.0, k, &crhs, &opts, pool, ctx)?;
                    par::recycle_f64(crhs.b1);
                    par::recycle_f64(crhs.g_r);
                    par::recycle_f64(crhs.s_xr);
                    info
                }
                None => fe.residualize(&mut x_res.0, k, &opts, None, pool, ctx)?,
            };
            subiter += x_info.iterations;
            crate::solve::log_phase(ctx, &mut t_phase, "newton: post residualize X");
            (Some(x_res), x_info.coefs)
        }
    } else {
        drop(final_x_fe.take());
        if let Some(crhs) = final_crhs.take() {
            par::recycle_f64(crhs.b1);
            par::recycle_f64(crhs.g_r);
            par::recycle_f64(crhs.s_xr);
        }
        (None, None)
    };

    let x_res_slice: &[f64] = x_res_guard.as_ref().map_or(&[], |x| x.0.as_slice());
    let mu_old: &[f64] = if no_tw { fe.weights().expect("fe owns mu_old") } else { mu.as_slice() };

    if c.lean_poisson_robust && no_tw && k == 0 {
        let off = d.off.as_deref();
        let mu_min_ln = family::MU_MIN.ln();
        let head = par::sum_chunks(pool, n, CHUNK, 4, |range, acc| {
            for i in range {
                let mi = mu_old[i];
                acc[0] += mi;
                if c.has_const {
                    acc[1] += mi * if mu_cand.0[i] > family::MU_MIN { eta_cand.0[i] } else { mu_min_ln };
                    acc[2] += off.map_or(0.0, |o| mi * o[i]);
                }
                acc[3] += d.y[i];
            }
        });
        let big_n = n as f64;
        let sumw = head[0];
        let cw = big_n / sumw;
        let ll0mu = head[3] / big_n;
        let ln_sd = c.sd_y.ln();
        let ll0_c = ll0mu * c.sd_y;
        let ll0_ycoef = c.sd_y * (ll0mu.ln() + ln_sd);
        // Meat of the constant, residual sum of squares, and the two log-likelihoods.
        let tail = par::sum_chunks(pool, n, CHUNK, 4, |range, acc| {
            for i in range {
                let (yi, mi) = (d.y[i], mu_old[i]);
                let res_i = (yi - mi) / mi - (eta_cand.0[i] - eta[i]);
                let wv_i = mi * cw;
                let sc = res_i * wv_i;
                acc[0] += sc * sc;
                acc[1] += wv_i * res_i * res_i;
                let m_sd = mu_cand.0[i] * c.sd_y;
                if yi == 0.0 {
                    acc[2] -= m_sd;
                    acc[3] -= ll0_c;
                } else {
                    let ys = yi * c.sd_y;
                    let lg = family::ln_gamma_plus1(ys);
                    acc[2] += ys * (eta_cand.0[i] + ln_sd) - m_sd - lg;
                    acc[3] += yi * ll0_ycoef - ll0_c - lg;
                }
            }
        });
        std::mem::swap(eta, &mut eta_cand.0);
        std::mem::swap(mu, &mut mu_cand.0);
        let rss = if super::fits_perfectly(tail[1], big_n, eta) { 0.0 } else { tail[1] };
        return Ok(Some(IrlsOut {
            iter,
            subiter,
            deviance: dev,
            dev_trace,
            block: Vec::new(),
            w: Vec::new(),
            beta: beta_cur,
            resid: Vec::new(),
            coefs: None,
            robust_stats: Some(RobustStats {
                sumw,
                xbar: Vec::new(),
                lin_mean: if c.has_const { (head[1] - head[2]) / sumw } else { 0.0 },
                ll0mu,
                gxx: Vec::new(),
                meat: if c.has_const { vec![if rss > 0.0 { tail[0] } else { 0.0 }] } else { Vec::new() },
                rss,
                ll: tail[2],
                ll_0: tail[3],
                meat_net: Vec::new(),
                score: Vec::new(),
                drift: Vec::new(),
            }),
            separated: sep,
            n_sep: 0,
            tol_in,
            x_tol: 0.0,
            converged: true,
            excluded: Vec::new(),
            sep_candidates: Vec::new(),
            sep_verdict: None,
            sep_certified,
            fell,
            unsettled,
            eps,
        }));
    }

    let mut resid_u = par::take_f64_uninit(n)?;
    let mut block_u = par::take_f64_uninit(n * r)?;

    let fill_out = |(base, ((rc, bc), ((yc, mc), (eoc, enc)))): (
        usize,
        (
            (&mut [std::mem::MaybeUninit<f64>], &mut [std::mem::MaybeUninit<f64>]),
            ((&[f64], &[f64]), (&[f64], &[f64])),
        ),
    )| {
        if k == 0 {
            for ((ro, bo), ((&yi, &mi), (&eo, &en))) in rc.iter_mut().zip(bc.iter_mut()).zip(yc.iter().zip(mc).zip(eoc.iter().zip(enc))) {
                let res_i = (yi - mi) / mi - (en - eo);
                ro.write(res_i);
                bo.write(res_i);
            }
        } else if k == 1 {
            let b0 = beta_cur[0];
            for (j, ((ro, brow), ((&yi, &mi), (&eo, &en)))) in
                rc.iter_mut().zip(bc.chunks_exact_mut(2)).zip(yc.iter().zip(mc).zip(eoc.iter().zip(enc))).enumerate()
            {
                let res_i = (yi - mi) / mi - (en - eo);
                let xv = x_res_slice[base + j];
                ro.write(res_i);
                brow[0].write(res_i + b0 * xv);
                brow[1].write(xv);
            }
        } else {
            for (j, ((ro, brow), ((&yi, &mi), (&eo, &en)))) in
                rc.iter_mut().zip(bc.chunks_exact_mut(r)).zip(yc.iter().zip(mc).zip(eoc.iter().zip(enc))).enumerate()
            {
                let res_i = (yi - mi) / mi - (en - eo);
                let xr = &x_res_slice[(base + j) * k..(base + j + 1) * k];
                let mut dot = 0.0;
                for c in 0..k {
                    let xv = xr[c];
                    dot += beta_cur[c] * xv;
                    brow[1 + c].write(xv);
                }
                ro.write(res_i);
                brow[0].write(res_i + dot);
            }
        }
    };
    if n <= CHUNK || pool.threads() <= 1 {
        fill_out((0, ((&mut resid_u, &mut block_u), ((&d.y, mu_old), (eta, &eta_cand.0)))));
    } else {
        pool.install(|| {
            resid_u
                .par_chunks_mut(CHUNK)
                .zip(block_u.par_chunks_mut(CHUNK * r))
                .zip(d.y.par_chunks(CHUNK).zip(mu_old.par_chunks(CHUNK)).zip(eta.par_chunks(CHUNK).zip(eta_cand.0.par_chunks(CHUNK))))
                .enumerate()
                .for_each(|(ci, item)| fill_out((ci * CHUNK, item)));
        });
    }
    std::mem::swap(eta, &mut eta_cand.0);
    std::mem::swap(mu, &mut mu_cand.0);
    drop(x_res_guard);
    drop(eta_cand);
    drop(mu_cand);
    drop(w_cur);
    drop(w_cand);
    let w_out = PooledF64::copy_from_slice(fe.weights().unwrap_or(&[]), pool)?;
    // SAFETY: every slot of `0..n` and `0..n*r` was initialized above.
    let resid = unsafe { par::assume_init(resid_u) };
    let block = unsafe { par::assume_init(block_u) };

    let coefs = if c.want_coefs {
        let p = m + g1;
        let mut coef_data = vec![0.0; p * r];
        if k == 0 {
            coef_data[..m].copy_from_slice(&gamma_r_cur);
            coef_data[m..].copy_from_slice(&gamma_1_cur);
        } else {
            let x_data = x_coefs.as_ref().map(|xc| xc.data.as_slice()).unwrap_or(&[]);
            for row in 0..p {
                let g0 = if row < m { gamma_r_cur[row] } else { gamma_1_cur[row - m] };
                let xr = &x_data[row * k..(row + 1) * k];
                let mut bsum = g0;
                for j in 0..k {
                    let xv = xr[j];
                    coef_data[row * r + 1 + j] = xv;
                    bsum += beta_cur[j] * xv;
                }
                coef_data[row * r] = bsum;
            }
        }
        Some(FeCoefs { p, r, data: coef_data })
    } else {
        None
    };

    Ok(Some(IrlsOut {
        iter,
        subiter,
        deviance: dev,
        dev_trace,
        block,
        w: w_out.into_inner(),
        beta: beta_cur,
        resid,
        coefs,
        robust_stats: None,
        separated: sep,
        n_sep: 0,
        tol_in,
        x_tol,
        converged: true,
        excluded: vec![false; k],
        sep_candidates: Vec::new(),
        sep_verdict: None,
        sep_certified,
        fell,
        unsettled,
        eps,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::GlmCollinear;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;
    use crate::session::Term;
    use crate::solve::SolverConfig;

    fn make_poisson_panel(k: usize) -> (Vec<Term>, GlmData) {
        let g1 = 48usize;
        let per = 10usize;
        let n = g1 * per;
        let g2 = 12usize;
        let mut rng = SplitMix64::new(0x1234_5678_9abc_def0 + k as u64);
        let mut c1 = Vec::with_capacity(n);
        let mut c2 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x = vec![0.0f64; n * k];
        for i in 0..g1 {
            let a1 = 0.25 * ((i % 7) as f64 - 3.0) / 3.0;
            for t in 0..per {
                let row = i * per + t;
                c1.push(i as u32);
                c2.push(((i * 3 + t * 5) % g2) as u32);
                let mut lp = 0.3 + a1 + 0.15 * (((row % g2) as f64) / (g2 as f64) - 0.5);
                for j in 0..k {
                    let xv = (rng.next_f64() - 0.5) * 1.4;
                    x[row * k + j] = xv;
                    lp += (0.25 / ((j + 1) as f64)) * xv;
                }
                let mean = lp.exp();
                let u = rng.next_f64();
                let yi = if t >= 2 && u < 0.28 {
                    0.0
                } else {
                    (mean + 1.5 * rng.next_f64()).round().max(1.0)
                };
                y.push(yi);
            }
        }
        let terms = vec![
            Term { factors: vec![0], codes: c1.into(), g: g1, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: c2.into(), g: g2, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let d = GlmData {
            family: Family::Poisson,
            n,
            y,
            k,
            x,
            cols: (0..k).collect(),
            sd_x: vec![1.0; k],
            center: vec![0.0; k],
            off: None,
            tw: None,
            pre_const_lny: None, raw: None,
        };
        (terms, d)
    }

    fn base_cfg(lean_poisson_robust: bool) -> IrlsCfg {
        IrlsCfg {
            tol: 1e-8,
            maxiter: 100,
            highest: 1e-12,
            start_tol: 1e-4,
            inner_maxiter: 5000,
            exact: false,
            log: false,
            sd_y: 1.0,
            check_sep: false,
            fixest: false,
            may_fall: false,
            collinear: GlmCollinear::Ppmlhdfe,
            partial_out: true,
            ml_ltol: None,
            ml_ll_const: 0.0,
            init_mean: false,
            has_const: true,
            want_coefs: false,
            lean_poisson_robust,
            step_sep: None,
            resume: None,
            from_eta: false,
            low_means: false,
        }
    }

    #[test]
    fn solve_poisson_final_schur_and_robust_parity_and_determinism() {
        for k in [1usize, 5usize] {
            let (terms, d) = make_poisson_panel(k);
            let n = d.n;
            let ybar: f64 = d.y.iter().sum::<f64>() / n as f64;
            let mu0: Vec<f64> = d.y.iter().map(|&yi| 0.5 * (yi + ybar)).collect();

            // Reference: plain IRLS.
            let cfg_ref = base_cfg(false);
            let ref_out = with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                fe.set_multi_solve(true);
                let mut mu = mu0.clone();
                let mut eta = vec![0.0f64; n];
                irls::irls(&mut fe, &d, &mut mu, &mut eta, &cfg_ref, pool, &ctx).unwrap()
            })
            .unwrap();
            assert!(ref_out.converged);

            // Standard final Schur solve (materialize_x_res_from_coupled) + lean_poisson_robust.
            for lean in [false, true] {
                let cfg = base_cfg(lean);
                let mut runs = Vec::new();
                for threads in [1usize, 4usize] {
                    let out = with_pool(threads, |pool| {
                        let ctx = Ctx::quiet(threads);
                        let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                        fe.set_multi_solve(true);
                        let mut mu = mu0.clone();
                        let mut eta = vec![0.0f64; n];
                        solve_poisson(&mut fe, &d, &mut mu, &mut eta, &cfg, None, pool, &ctx).unwrap().expect("newton handled")
                    })
                    .unwrap();
                    assert!(out.converged);
                    let dc = out
                        .beta
                        .iter()
                        .zip(&ref_out.beta)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    let ds = (out.deviance - ref_out.deviance).abs();
                    assert!(dc < 1e-12, "k={k} lean={lean} T={threads} beta diff={dc:e}");
                    assert!(ds < 1e-11, "k={k} lean={lean} T={threads} dev diff={ds:e}");

                    if lean {
                        let rs = out.robust_stats.as_ref().expect("robust_stats populated");
                        let sumw: f64 = ref_out.w.iter().sum();
                        let cw = (n as f64) / sumw;
                        let r = 1 + k;
                        let mut want_gxx = vec![0.0f64; k * k];
                        let mut want_rss = 0.0f64;
                        for i in 0..n {
                            let wi = ref_out.w[i];
                            let ri = ref_out.resid[i];
                            want_rss += wi * ri * ri;
                            let xr = &ref_out.block[i * r + 1..(i + 1) * r];
                            for a in 0..k {
                                for b in 0..k {
                                    want_gxx[a * k + b] += wi * xr[a] * xr[b];
                                }
                            }
                        }
                        want_rss *= cw;
                        for v in &mut want_gxx {
                            *v *= cw;
                        }
                        let gxx_rel = rs
                            .gxx
                            .iter()
                            .zip(&want_gxx)
                            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
                            .fold(0.0, f64::max);
                        let rss_rel = (rs.rss - want_rss).abs() / want_rss.abs().max(1.0);
                        assert!(gxx_rel < 1e-8, "k={k} gxx rel diff={gxx_rel:e}");
                        assert!(rss_rel < 1e-8, "k={k} rss rel diff={rss_rel:e}");
                    }
                    runs.push(out);
                }

                // T=1 vs T=4 bitwise determinism.
                let a = &runs[0];
                let b = &runs[1];
                assert_eq!(a.deviance.to_bits(), b.deviance.to_bits());
                assert!(a.beta.iter().zip(&b.beta).all(|(x, y)| x.to_bits() == y.to_bits()));
                if lean {
                    let ra = a.robust_stats.as_ref().unwrap();
                    let rb = b.robust_stats.as_ref().unwrap();
                    assert_eq!(ra.rss.to_bits(), rb.rss.to_bits());
                    assert_eq!(ra.ll.to_bits(), rb.ll.to_bits());
                    assert_eq!(ra.ll_0.to_bits(), rb.ll_0.to_bits());
                    assert!(ra.gxx.iter().zip(&rb.gxx).all(|(x, y)| x.to_bits() == y.to_bits()));
                    assert!(ra.meat.iter().zip(&rb.meat).all(|(x, y)| x.to_bits() == y.to_bits()));
                } else {
                    assert!(a.w.iter().zip(&b.w).all(|(x, y)| x.to_bits() == y.to_bits()));
                    assert!(a.resid.iter().zip(&b.resid).all(|(x, y)| x.to_bits() == y.to_bits()));
                    assert!(a.block.iter().zip(&b.block).all(|(x, y)| x.to_bits() == y.to_bits()));
                }
            }
        }
    }

    #[test]
    fn solve_poisson_sinkhorn_init_matches_irls_and_deterministic() {
        for k in [1usize, 5usize] {
            let (terms, d) = make_poisson_panel(k);
            let n = d.n;
            let ybar: f64 = d.y.iter().sum::<f64>() / n as f64;
            let mu0: Vec<f64> = d.y.iter().map(|&yi| 0.5 * (yi + ybar)).collect();
            let mut cfg_ref = base_cfg(false);
            cfg_ref.tol = 1e-12;
            let ref_out = with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                fe.set_multi_solve(true);
                let mut mu = mu0;
                let mut eta = vec![0.0f64; n];
                irls::irls(&mut fe, &d, &mut mu, &mut eta, &cfg_ref, pool, &ctx).unwrap()
            })
            .unwrap();
            assert!(ref_out.converged);

            for lean in [false, true] {
                let mut cfg = base_cfg(lean);
                cfg.tol = 1e-12;
                let mut runs = Vec::new();
                for threads in [1usize, 4usize] {
                    let out = with_pool(threads, |pool| {
                        let ctx = Ctx::quiet(threads);
                        let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                        assert!(fe.can_sinkhorn_init(), "panel should satisfy Sinkhorn preconditions");
                        fe.set_multi_solve(true);
                        let mut mu = Vec::new();
                        let mut eta = vec![0.0f64; n];
                        solve_poisson(&mut fe, &d, &mut mu, &mut eta, &cfg, Some(ybar), pool, &ctx)
                            .unwrap()
                            .expect("newton handled")
                    })
                    .unwrap();
                    assert!(out.converged);
                    let dc = out.beta.iter().zip(&ref_out.beta).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    let ds = (out.deviance - ref_out.deviance).abs();
                    assert!(dc < 1e-11, "k={k} lean={lean} T={threads} dc={dc:e}");
                    assert!(ds < 1e-10, "k={k} lean={lean} T={threads} ds={ds:e}");
                    runs.push(out);
                }
                let a = &runs[0];
                let b = &runs[1];
                assert_eq!(a.deviance.to_bits(), b.deviance.to_bits());
                assert!(a.beta.iter().zip(&b.beta).all(|(x, y)| x.to_bits() == y.to_bits()));
                assert_eq!(a.iter, b.iter);
            }
        }
    }
}
