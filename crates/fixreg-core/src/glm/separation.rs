//! ReLU separation check (ppmlhdfe 2.3.3 `relu_fix_separation`,
//! ppmlhdfe_separation_relu.mata, with `solve_lse` from ppmlhdfe_functions.mata).
//!
//! Iteratively solves the least-squares problem with equality constraints (method of weighting:
//! weight M = ceil(eps^{-1/2}) on y > 0, 1 on y = 0) of the ReLU working variable u on the regressors
//! and the fixed effects, until the prediction is non-negative on the boundary sample.
//! Deviation: ppmlhdfe aborts after 100 iterations and keeps every observation; here the
//! iteration continues while it makes progress (see [`RELU_MAXITER`]), and a check that still
//! stops uncertified is reported ([`ReluOut::complete`]). One check finds a certificate, not
//! necessarily one of maximal support; the caller repeats it on the remaining sample
//! (`Session::glm_separate`).
//! The `simplex` method is accepted as an alias of this one; the IRLS-step `mu` rule lives in
//! [`super::irls`].

use std::time::Instant;

use rayon::prelude::*;

use super::GlmData;
use super::family::EPS1;
use super::wls;
use crate::absorber::{Absorber, FeCoefs, SolveOpts};
use crate::api::Ctx;
use crate::error::RfError;
use crate::par::{self, CHUNK, Pool};
use crate::structure::Structure;

/// ppmlhdfe `relu_tol`.
const RELU_TOL: f64 = 1e-4;
/// ppmlhdfe `relu_zero_tol`.
const RELU_ZERO_TOL: f64 = 1e-8;
/// ppmlhdfe `relu_maxiter`: ppmlhdfe aborts here. The iteration converges linearly (each step
/// shrinks the negative predictions on the boundary sample by a roughly constant factor, ~=0.94
/// on a 36k-row panel that needed 138 iterations), so past this point it continues while that
/// shrinkage continues ([`RELU_STALL`]), up to [`RELU_HARD_MAXITER`].
const RELU_MAXITER: usize = 100;
const RELU_HARD_MAXITER: usize = 2000;
/// Past [`RELU_MAXITER`], stop (incomplete) when the sum of the negative boundary predictions
/// did not fall below this share of its value [`RELU_STALL_SPAN`] iterations earlier.
const RELU_STALL: f64 = 0.99;
const RELU_STALL_SPAN: usize = 10;

/// The sum of the negative boundary predictions (history `hist`, one entry per iteration) has
/// not fallen below [`RELU_STALL`] times its value [`RELU_STALL_SPAN`] iterations earlier.
fn stalled(hist: &[f64]) -> bool {
    let n = hist.len();
    n > RELU_STALL_SPAN && hist[n - 1] > RELU_STALL * hist[n - 1 - RELU_STALL_SPAN]
}

/// Outcome of [`relu`].
pub(crate) struct ReluOut {
    /// Separated observations (row order), when any were found.
    pub separated: Option<Vec<bool>>,
    /// The check certified its result: false when it stopped at the iteration cap or for lack
    /// of progress (separated observations may remain in the sample).
    pub complete: bool,
    /// Certificate of separation (row order): the final prediction x'b + d on the boundary
    /// sample, positive exactly on the separated observations, 0 elsewhere (ppmlhdfe `zvarname`).
    pub certificate: Vec<f64>,
    pub iterations: usize,
}

/// Guard returning large pooled `f64` buffers to `par::BUF_POOL` on drop (including early returns).
struct PooledF64(Vec<f64>);

impl PooledF64 {
    fn take_uninit(n: usize) -> Result<Vec<std::mem::MaybeUninit<f64>>, RfError> {
        par::take_f64_uninit(n)
    }

    unsafe fn from_written(v: Vec<std::mem::MaybeUninit<f64>>) -> Self {
        // SAFETY: caller guarantees every element was initialized.
        Self(unsafe { par::assume_init(v) })
    }
}

impl Drop for PooledF64 {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            par::recycle_f64(std::mem::take(&mut self.0));
        }
    }
}

impl std::ops::Deref for PooledF64 {
    type Target = [f64];
    fn deref(&self) -> &[f64] {
        &self.0
    }
}

impl std::ops::DerefMut for PooledF64 {
    fn deref_mut(&mut self) -> &mut [f64] {
        &mut self.0
    }
}

/// Outcome of [`relu_with_collinear_cert`] when an optional initial collinearity check may be
/// deferred and discharged via Loewner comparison on the ReLU Iter-1 unweighted Gram.
pub(crate) enum ReluOutcome {
    Done(ReluOut),
    NeedCollinear,
}

fn loewner_full_rank(gram: &[f64], r: usize, k: usize, big_m: f64, x_sumsq: &[f64], margin: f64) -> bool {
    if k == 0 {
        return true;
    }
    debug_assert_eq!(x_sumsq.len(), k);
    let mut inv_scale = Vec::with_capacity(k);
    for j in 0..k {
        let xs = x_sumsq[j];
        let dg = gram[(1 + j) * r + (1 + j)];
        if !(xs.is_finite() && xs > 0.0 && dg.is_finite() && dg > margin * big_m * xs) {
            return false;
        }
        inv_scale.push(1.0 / (big_m * xs).sqrt());
    }
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..i {
            let mut sum = gram[(1 + i) * r + (1 + j)] * inv_scale[i] * inv_scale[j];
            for t in 0..j {
                sum -= l[i * k + t] * l[j * k + t];
            }
            l[i * k + j] = sum / l[j * k + j];
        }
        let mut diag = gram[(1 + i) * r + (1 + i)] * inv_scale[i] * inv_scale[i];
        for t in 0..i {
            diag -= l[i * k + t] * l[i * k + t];
        }
        if !(diag.is_finite() && diag > margin) {
            return false;
        }
        l[i * k + i] = diag.sqrt();
    }
    true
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
/// Whenever any guard or check is uncertain, returns `false` so the caller runs standard ReLU.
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

/// Runs the ReLU check on the current sample. When `restore_weights` is true, the absorber
/// weights are restored to `d.tw` before returning.
#[cfg(test)]
pub(crate) fn relu(abs: &mut dyn Absorber, d: &GlmData, inner_maxiter: usize, restore_weights: bool, pool: &Pool, ctx: &Ctx) -> Result<ReluOut, RfError> {
    match relu_with_collinear_cert(abs, d, inner_maxiter, restore_weights, None, pool, ctx)? {
        ReluOutcome::Done(out) => Ok(out),
        ReluOutcome::NeedCollinear => unreachable!("NeedCollinear without x_sumsq_defer"),
    }
}

/// Variant of [`relu`] that can defer initial collinearity checking when `x_sumsq_defer` is
/// supplied (`Some(x_sumsq)`), certifying full rank from the ReLU Iter-1 Gram via
/// [`loewner_full_rank`] or returning [`ReluOutcome::NeedCollinear`] if uncertain.
pub(crate) fn relu_with_collinear_cert(
    abs: &mut dyn Absorber,
    d: &GlmData,
    inner_maxiter: usize,
    restore_weights: bool,
    x_sumsq_defer: Option<&[f64]>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<ReluOutcome, RfError> {
    let n = d.n;
    let k = d.k;
    let r = 1 + k;
    // Van Loan's rule of thumb (solve_lse: M = ceil(epsilon(1)^(-1/2))).
    let big_m = EPS1.powf(-0.5).ceil();
    let regtol = (RELU_TOL * RELU_TOL).max(1e-13);

    let mut fused_state: Option<(Vec<bool>, PooledF64, usize, Vec<f64>, Vec<f64>, usize)> = None;
    let can_fuse = abs.as_fe_solver_mut().is_some_and(|fe| fe.can_fuse_relu_iter1(k));
    if x_sumsq_defer.is_some() && !can_fuse {
        return Ok(ReluOutcome::NeedCollinear);
    }
    if can_fuse {
        let fe = abs.as_fe_solver_mut().expect("checked");
        if d.tw.is_none() && try_combinatorial_no_sep_cert(fe.structure(), &d.y, &d.x, k, x_sumsq_defer, pool, ctx)? {
            if restore_weights && fe.weights().is_some() {
                abs.set_weights(None, pool, ctx)?;
            }
            return Ok(ReluOutcome::Done(ReluOut { separated: None, complete: true, certificate: Vec::new(), iterations: 1 }));
        }
        let Some((prev_w, init)) = fe.set_relu_weights_and_rhs(&d.y, &d.x, k, big_m, pool, ctx)? else {
            if x_sumsq_defer.is_some() {
                return Ok(ReluOutcome::NeedCollinear);
            }
            return Ok(ReluOutcome::Done(ReluOut { separated: None, complete: true, certificate: Vec::new(), iterations: 0 }));
        };
        if let Some(prev) = prev_w {
            par::recycle_f64(prev);
        }
        let num_boundary = init.num_boundary;
        let col_abs = init.col_abs;
        let ratio = if k == 0 {
            1.0
        } else {
            let max_pos = col_abs[..k].iter().copied().fold(0.0, f64::max);
            let max_bnd = col_abs[k..].iter().copied().fold(0.0, f64::max);
            let ratio = max_pos / max_bnd;
            if ratio.is_finite() { ratio.max(1.0) } else { 1.0 }
        };
        let epsilon = ((num_boundary as f64) / big_m * ratio * ratio).max(1e-8);
        let delta = epsilon + RELU_TOL;
        let (info, x_fe) = match fe.solve_rhs_only(&init.rhs, r, &SolveOpts { tol: regtol, maxiter: inner_maxiter, want_coefs: false }, pool, ctx) {
            Ok(v) => v,
            Err(e) => {
                par::recycle_f64(init.rhs.rhs);
                par::recycle_f64(init.rhs.b1);
                return Err(e);
            }
        };
        let gram = fe.schur_gram_from_rhs(&init.gram_raw, &init.rhs, &x_fe, r, pool);
        if let Some(x_sumsq) = x_sumsq_defer {
            if !loewner_full_rank(&gram, r, k, big_m, x_sumsq, 0.06) {
                par::recycle_f64(init.rhs.rhs);
                par::recycle_f64(init.rhs.b1);
                par::recycle_f64(x_fe);
                if restore_weights {
                    abs.set_weights(d.tw.as_deref(), pool, ctx)?;
                }
                return Ok(ReluOutcome::NeedCollinear);
            }
        }
        let diag_ok = k == 0 || (0..k).all(|j| gram[(1 + j) * r + (1 + j)] > 1e-6 * init.gram_raw[(1 + j) * r + (1 + j)]);
        let b_opt = if k == 0 {
            Some(Vec::new())
        } else if diag_ok {
            solve_chol_gram(&gram, k)
        } else {
            None
        };
        let mut fast_done = false;
        if let Some(ref b) = b_opt {
            let (all_nonneg, num_sep_pos, _mr, _ns, near_tol) =
                fe.eval_relu_iter1_readonly(&d.y, &d.x, k, b, &x_fe, &init.rhs.b1, delta, RELU_ZERO_TOL, pool);
            if !near_tol && all_nonneg && num_sep_pos == 0 {
                fast_done = true;
            }
        }
        if fast_done {
            par::recycle_f64(init.rhs.rhs);
            par::recycle_f64(init.rhs.b1);
            par::recycle_f64(x_fe);
            if restore_weights {
                abs.set_weights(d.tw.as_deref(), pool, ctx)?;
            }
            return Ok(ReluOutcome::Done(ReluOut { separated: None, complete: true, certificate: Vec::new(), iterations: 1 }));
        }

        // Fallback when Iter 1 finds separation or needs Iter 2+: materialize `boundary` and
        // residualized `block` using `x_fe` and `init.rhs.b1` without re-solving PCG.
        let mut boundary_uninit = par::alloc_uninit::<bool>(n)?;
        let mut block_u = match par::take_f64_uninit(n * r) {
            Ok(v) => v,
            Err(e) => {
                par::recycle_f64(init.rhs.rhs);
                par::recycle_f64(init.rhs.b1);
                par::recycle_f64(x_fe);
                return Err(e);
            }
        };
        let mat_chunk = |(yc, xc, (bc_out, block_c)): (&[f64], &[f64], (&mut [std::mem::MaybeUninit<bool>], &mut [std::mem::MaybeUninit<f64>]))| {
            for (i, &yi) in yc.iter().enumerate() {
                let bd = yi == 0.0;
                bc_out[i].write(bd);
                let row = &mut block_c[i * r..(i + 1) * r];
                row[0].write(if bd { 1.0 } else { 0.0 });
                if k > 0 {
                    let xr = &xc[i * k..(i + 1) * k];
                    for j in 0..k {
                        row[1 + j].write(xr[j]);
                    }
                }
            }
        };
        if n <= CHUNK || pool.threads() <= 1 {
            if k == 0 {
                d.y.chunks(CHUNK)
                    .zip(boundary_uninit.chunks_mut(CHUNK).zip(block_u.chunks_mut(CHUNK * r)))
                    .for_each(|(yc, outs)| mat_chunk((yc, &[], outs)));
            } else {
                d.y.chunks(CHUNK)
                    .zip(d.x.chunks(CHUNK * k))
                    .zip(boundary_uninit.chunks_mut(CHUNK).zip(block_u.chunks_mut(CHUNK * r)))
                    .for_each(|((yc, xc), outs)| mat_chunk((yc, xc, outs)));
            }
        } else if k == 0 {
            pool.install(|| {
                d.y.par_chunks(CHUNK)
                    .zip(boundary_uninit.par_chunks_mut(CHUNK).zip(block_u.par_chunks_mut(CHUNK * r)))
                    .for_each(|(yc, outs)| mat_chunk((yc, &[], outs)));
            });
        } else {
            pool.install(|| {
                d.y.par_chunks(CHUNK)
                    .zip(d.x.par_chunks(CHUNK * k))
                    .zip(boundary_uninit.par_chunks_mut(CHUNK).zip(block_u.par_chunks_mut(CHUNK * r)))
                    .for_each(|((yc, xc), outs)| mat_chunk((yc, xc, outs)));
            });
        }
        // SAFETY: every slot of `boundary_uninit` and `block_u` was written above.
        let boundary = unsafe { par::assume_init(boundary_uninit) };
        let mut block = unsafe { PooledF64::from_written(block_u) };
        fe.residualize_rows_from_x_fe(&mut block, r, &x_fe, &init.rhs.b1, pool);
        let b = match b_opt {
            Some(bv) => bv,
            None => {
                let xcols: Vec<usize> = (1..r).collect();
                let w_ref = fe.weights();
                wls::qr_coefs(&block, r, 0, &xcols, w_ref, pool)
            }
        };
        par::recycle_f64(init.rhs.rhs);
        par::recycle_f64(init.rhs.b1);
        par::recycle_f64(x_fe);
        fused_state = Some((boundary, block, num_boundary, col_abs, b, info.iterations));
    }

    let (boundary, mut block, num_boundary, col_abs, w_hold, owned_w, mut fused_iter1) =
        if let Some((boundary, block, num_boundary, col_abs, b, iters1)) = fused_state {
            (boundary, block, num_boundary, col_abs, PooledF64(Vec::new()), true, Some((b, iters1)))
        } else {
            let mut boundary_uninit = par::alloc_uninit::<bool>(n)?;
            let mut w_uninit = PooledF64::take_uninit(n)?;
            let mut block_u = par::take_f64_uninit(n * r)?;

            let init_chunk = |(yc, xc, (bc_out, (wc_out, block_c))): (
                &[f64],
                &[f64],
                (&mut [std::mem::MaybeUninit<bool>], (&mut [std::mem::MaybeUninit<f64>], &mut [std::mem::MaybeUninit<f64>])),
            )| -> (usize, Vec<f64>) {
                let mut nb_loc = 0usize;
                let mut col_abs = vec![0.0f64; 2 * k];
                let (pos_acc, bnd_acc) = col_abs.split_at_mut(k);
                for (i, &yi) in yc.iter().enumerate() {
                    let bd = yi == 0.0;
                    bc_out[i].write(bd);
                    wc_out[i].write(if bd { 1.0 } else { big_m });
                    let row = &mut block_c[i * r..(i + 1) * r];
                    row[0].write(if bd { 1.0 } else { 0.0 });
                    if bd {
                        nb_loc += 1;
                    }
                    if k > 0 {
                        let dst_abs = if bd { &mut *bnd_acc } else { &mut *pos_acc };
                        let xr = &xc[i * k..(i + 1) * k];
                        for j in 0..k {
                            let xv = xr[j];
                            row[1 + j].write(xv);
                            dst_abs[j] += xv.abs();
                        }
                    }
                }
                (nb_loc, col_abs)
            };

            let init_parts: Vec<(usize, Vec<f64>)> = if n <= CHUNK || pool.threads() <= 1 {
                if k == 0 {
                    d.y.chunks(CHUNK)
                        .zip(boundary_uninit.chunks_mut(CHUNK).zip(w_uninit.chunks_mut(CHUNK).zip(block_u.chunks_mut(CHUNK * r))))
                        .map(|(yc, outs)| init_chunk((yc, &[], outs)))
                        .collect()
                } else {
                    d.y.chunks(CHUNK)
                        .zip(d.x.chunks(CHUNK * k))
                        .zip(boundary_uninit.chunks_mut(CHUNK).zip(w_uninit.chunks_mut(CHUNK).zip(block_u.chunks_mut(CHUNK * r))))
                        .map(|((yc, xc), outs)| init_chunk((yc, xc, outs)))
                        .collect()
                }
            } else if k == 0 {
                pool.install(|| {
                    d.y.par_chunks(CHUNK)
                        .zip(boundary_uninit.par_chunks_mut(CHUNK).zip(w_uninit.par_chunks_mut(CHUNK).zip(block_u.par_chunks_mut(CHUNK * r))))
                        .map(|(yc, outs)| init_chunk((yc, &[], outs)))
                        .collect()
                })
            } else {
                pool.install(|| {
                    d.y.par_chunks(CHUNK)
                        .zip(d.x.par_chunks(CHUNK * k))
                        .zip(boundary_uninit.par_chunks_mut(CHUNK).zip(w_uninit.par_chunks_mut(CHUNK).zip(block_u.par_chunks_mut(CHUNK * r))))
                        .map(|((yc, xc), outs)| init_chunk((yc, xc, outs)))
                        .collect()
                })
            };

            // SAFETY: every slot of `boundary_uninit`, `w_uninit`, and `block_u` was written above.
            let boundary = unsafe { par::assume_init(boundary_uninit) };
            let w_vec = unsafe { par::assume_init(w_uninit) };
            let block = unsafe { PooledF64::from_written(block_u) };

            let mut num_boundary = 0usize;
            let mut col_abs = vec![0.0f64; 2 * k];
            for (nb_loc, ca) in init_parts {
                num_boundary += nb_loc;
                for (a, v) in col_abs.iter_mut().zip(ca) {
                    *a += v;
                }
            }
            if num_boundary == 0 {
                par::recycle_f64(w_vec);
                if x_sumsq_defer.is_some() {
                    return Ok(ReluOutcome::NeedCollinear);
                }
                return Ok(ReluOutcome::Done(ReluOut { separated: None, complete: true, certificate: Vec::new(), iterations: 0 }));
            }

            let mut w_hold = PooledF64(Vec::new());
            let owned_w = if let Some(fe) = abs.as_fe_solver_mut() {
                if let Some(prev) = fe.set_weights_owned(w_vec, pool, ctx)? {
                    par::recycle_f64(prev);
                }
                true
            } else {
                let w = PooledF64(w_vec);
                abs.set_weights(Some(&w), pool, ctx)?;
                w_hold = w;
                false
            };
            (boundary, block, num_boundary, col_abs, w_hold, owned_w, None)
        };

    let ratio = if k == 0 {
        1.0
    } else {
        let max_pos = col_abs[..k].iter().copied().fold(0.0, f64::max);
        let max_bnd = col_abs[k..].iter().copied().fold(0.0, f64::max);
        let ratio = max_pos / max_bnd;
        // Mata max() ignores missing values (0/0 and x/0 are missing in Mata).
        if ratio.is_finite() { ratio.max(1.0) } else { 1.0 }
    };

    let xcols: Vec<usize> = (1..r).collect();
    let mut warm: Option<FeCoefs> = None;
    let mut u: Option<PooledF64> = None;
    let mut xbd: Option<PooledF64> = None;
    let mut resid: Option<PooledF64> = None;
    let nchunks = n.div_ceil(CHUNK);
    let mut uu_chunks = vec![0.0f64; nchunks];
    let mut chunk_stats = vec![(true, 0usize, f64::INFINITY, 0.0f64); nchunks];
    let mut total_iter = 0usize;
    let mut num_sep = 0usize;
    let mut found = false;
    let mut iter = 0usize;
    // Sum of the negative boundary predictions per iteration (progress past RELU_MAXITER).
    let mut negsum_hist: Vec<f64> = Vec::new();
    loop {
        iter += 1;
        ctx.check()?;
        let (uu, info_iters, b) = if let Some((b_ready, iters1)) = fused_iter1.take() {
            (num_boundary as f64, iters1, b_ready)
        } else {
            let uu: f64 = if iter == 1 {
                num_boundary as f64
            } else {
                let u_ref = u.as_ref().expect("u initialized for iter >= 2");
                let fill_chunk = |(ci, ((bc, uc), uuc)): (usize, ((&mut [f64], &[f64]), &mut f64))| {
                    let mut sum_u = 0.0;
                    if k == 0 {
                        for (row, &ui) in bc.iter_mut().zip(uc) {
                            *row = ui;
                            sum_u += ui * ui;
                        }
                    } else {
                        let xc = &d.x[ci * CHUNK * k..];
                        for (i, row) in bc.chunks_exact_mut(r).enumerate() {
                            let ui = uc[i];
                            row[0] = ui;
                            sum_u += ui * ui;
                            row[1..].copy_from_slice(&xc[i * k..(i + 1) * k]);
                        }
                    }
                    *uuc = sum_u;
                };
                if n <= CHUNK || pool.threads() <= 1 {
                    block.chunks_mut(CHUNK * r).zip(u_ref.chunks(CHUNK)).zip(&mut uu_chunks).enumerate().for_each(fill_chunk);
                } else {
                    pool.install(|| {
                        block
                            .par_chunks_mut(CHUNK * r)
                            .zip(u_ref.par_chunks(CHUNK))
                            .zip(uu_chunks.par_iter_mut())
                            .enumerate()
                            .for_each(fill_chunk)
                    });
                }
                uu_chunks.iter().sum()
            };
            let opts = SolveOpts { tol: regtol, maxiter: inner_maxiter, want_coefs: iter > 1 };
            let (info, b) = if k > 0 && k <= 32 && owned_w {
                let (info, gram) = abs
                    .as_fe_solver_mut()
                    .expect("owned_w implies FeSolver")
                    .residualize_with_own_weights_gram(&mut block, r, &opts, warm.as_ref(), pool, ctx)?;
                let b = if let Some(b) = solve_chol_gram(&gram, k) {
                    b
                } else {
                    let w_ref = abs.as_fe_solver_mut().and_then(|fe| fe.weights()).expect("fe owns weights");
                    wls::qr_coefs(&block, r, 0, &xcols, Some(w_ref), pool)
                };
                (info, b)
            } else {
                let info = abs.residualize(&mut block, r, &opts, warm.as_ref(), pool, ctx)?;
                let b = {
                    let w_ref = if owned_w {
                        abs.as_fe_solver_mut().and_then(|fe| fe.weights()).expect("fe owns weights")
                    } else {
                        &w_hold
                    };
                    wls::qr_coefs(&block, r, 0, &xcols, Some(w_ref), pool)
                };
                (info, b)
            };
            warm = info.coefs;
            (uu, info.iterations, b)
        };
        total_iter += info_iters;

        // solve_lse's implied tolerance (maxiter = 0 refinements).
        let epsilon = (uu / big_m * ratio * ratio).max(1e-8);
        let delta = epsilon + RELU_TOL;
        if iter == 1 {
            let eval_ro = |(bc, bdc): (&[f64], &[bool])| -> (bool, usize, f64, f64) {
                let mut an = true;
                let mut nsp = 0usize;
                let mut mr = f64::INFINITY;
                let mut ns = 0.0f64;
                for i in 0..bdc.len() {
                    let row = &bc[i * r..(i + 1) * r];
                    let mut ri = row[0];
                    for (bi, &xi) in b.iter().zip(&row[1..]) {
                        ri -= bi * xi;
                    }
                    let bd = bdc[i];
                    let ui = if bd { 1.0 } else { 0.0 };
                    let mut x_i = ui - ri;
                    if !bd || (-0.1 * delta <= x_i && x_i <= delta) {
                        x_i = 0.0;
                    }
                    if bd {
                        if !(x_i >= 0.0) {
                            an = false;
                            ns += -x_i;
                        } else if x_i > 0.0 {
                            nsp += 1;
                        }
                    }
                    if ri.abs() <= RELU_ZERO_TOL {
                        ri = 0.0;
                    }
                    if bd {
                        mr = mr.min(ri);
                    }
                }
                (an, nsp, mr, ns)
            };
            let parts: Vec<(bool, usize, f64, f64)> = if n <= CHUNK || pool.threads() <= 1 {
                block.chunks(CHUNK * r).zip(boundary.chunks(CHUNK)).map(eval_ro).collect()
            } else {
                pool.install(|| block.par_chunks(CHUNK * r).zip(boundary.par_chunks(CHUNK)).map(eval_ro).collect())
            };
            let mut all_nonneg = true;
            let mut num_sep_pos = 0usize;
            let mut min_resid = f64::INFINITY;
            let mut negsum = 0.0f64;
            for (an, nsp, mr, ns) in parts {
                all_nonneg &= an;
                num_sep_pos += nsp;
                min_resid = min_resid.min(mr);
                negsum += ns;
            }
            if all_nonneg && num_sep_pos == 0 {
                num_sep = 0;
                found = true;
                break;
            }
            let mut u_vec = PooledF64::take_uninit(n)?;
            let mut xbd_vec = PooledF64::take_uninit(n)?;
            let mut resid_vec = PooledF64::take_uninit(n)?;
            let fill_eval = |((bc, bdc), (uc, (xc, rc))): (
                (&[f64], &[bool]),
                (&mut [std::mem::MaybeUninit<f64>], (&mut [std::mem::MaybeUninit<f64>], &mut [std::mem::MaybeUninit<f64>])),
            )| {
                for i in 0..bdc.len() {
                    let row = &bc[i * r..(i + 1) * r];
                    let mut ri = row[0];
                    for (bi, &xi) in b.iter().zip(&row[1..]) {
                        ri -= bi * xi;
                    }
                    let bd = bdc[i];
                    let ui = if bd { 1.0 } else { 0.0 };
                    let mut x_i = ui - ri;
                    if !bd || (-0.1 * delta <= x_i && x_i <= delta) {
                        x_i = 0.0;
                    }
                    if ri.abs() <= RELU_ZERO_TOL {
                        ri = 0.0;
                    }
                    uc[i].write(ui);
                    xc[i].write(x_i);
                    rc[i].write(ri);
                }
            };
            if n <= CHUNK || pool.threads() <= 1 {
                block
                    .chunks(CHUNK * r)
                    .zip(boundary.chunks(CHUNK))
                    .zip(u_vec.chunks_mut(CHUNK).zip(xbd_vec.chunks_mut(CHUNK).zip(resid_vec.chunks_mut(CHUNK))))
                    .for_each(fill_eval);
            } else {
                pool.install(|| {
                    block
                        .par_chunks(CHUNK * r)
                        .zip(boundary.par_chunks(CHUNK))
                        .zip(u_vec.par_chunks_mut(CHUNK).zip(xbd_vec.par_chunks_mut(CHUNK).zip(resid_vec.par_chunks_mut(CHUNK))))
                        .for_each(fill_eval)
                });
            }
            // SAFETY: every slot of `u_vec`, `xbd_vec`, `resid_vec` was initialized above.
            u = Some(unsafe { PooledF64::from_written(u_vec) });
            xbd = Some(unsafe { PooledF64::from_written(xbd_vec) });
            resid = Some(unsafe { PooledF64::from_written(resid_vec) });
            if all_nonneg {
                num_sep = num_sep_pos;
                found = true;
                break;
            }
            let xbd_ref = xbd.as_deref_mut().expect("xbd");
            let resid_ref = resid.as_deref().expect("resid");
            if min_resid >= 0.0 {
                if n <= CHUNK || pool.threads() <= 1 {
                    for ((xc, bdc), rc) in xbd_ref.chunks_mut(CHUNK).zip(boundary.chunks(CHUNK)).zip(resid_ref.chunks(CHUNK)) {
                        for i in 0..xc.len() {
                            if bdc[i] && rc[i] > delta {
                                xc[i] = 0.0;
                            }
                        }
                    }
                } else {
                    pool.install(|| {
                        xbd_ref.par_chunks_mut(CHUNK).zip(boundary.par_chunks(CHUNK)).zip(resid_ref.par_chunks(CHUNK)).for_each(|((xc, bdc), rc)| {
                            for i in 0..xc.len() {
                                if bdc[i] && rc[i] > delta {
                                    xc[i] = 0.0;
                                }
                            }
                        })
                    });
                }
                num_sep = par::map_chunks(pool, n, CHUNK, |_, range| {
                    range.filter(|&i| boundary[i] && xbd_ref[i] > 0.0).count()
                })
                .into_iter()
                .sum();
                ctx.log(&format!(
                    "{{txt}} $$ Stopping (no negative residuals); separation found in {{res}}{num_sep}{{txt}} observations ({iter} iterations and {total_iter} subiterations)"
                ));
                found = true;
                break;
            }
            negsum_hist.push(negsum);
            if iter >= RELU_MAXITER && (stalled(&negsum_hist) || iter >= RELU_HARD_MAXITER) {
                ctx.log(&format!("{{err}}(ReLU separation check: no convergence in {iter} iterations; separated observations may remain in the sample)"));
                break;
            }
            let u_ref = u.as_deref_mut().expect("u");
            if n <= CHUNK || pool.threads() <= 1 {
                for ((uc, bdc), xc) in u_ref.chunks_mut(CHUNK).zip(boundary.chunks(CHUNK)).zip(xbd_ref.chunks(CHUNK)) {
                    for i in 0..uc.len() {
                        if bdc[i] {
                            uc[i] = xc[i].max(0.0);
                        }
                    }
                }
            } else {
                pool.install(|| {
                    u_ref.par_chunks_mut(CHUNK).zip(boundary.par_chunks(CHUNK)).zip(xbd_ref.par_chunks(CHUNK)).for_each(|((uc, bdc), xc)| {
                        for i in 0..uc.len() {
                            if bdc[i] {
                                uc[i] = xc[i].max(0.0);
                            }
                        }
                    })
                });
            }
            continue;
        }

        let u_ref = u.as_deref_mut().expect("u initialized for iter >= 2");
        let xbd_ref = xbd.as_deref_mut().expect("xbd initialized for iter >= 2");
        let resid_ref = resid.as_deref_mut().expect("resid initialized for iter >= 2");
        let eval_chunk = |(((bc, uc), (bdc, xc)), (rc, st_out)): (
            ((&[f64], &[f64]), (&[bool], &mut [f64])),
            (&mut [f64], &mut (bool, usize, f64, f64)),
        )| {
            let mut an = true;
            let mut nsp = 0usize;
            let mut mr = f64::INFINITY;
            let mut ns = 0.0f64;
            for i in 0..uc.len() {
                let row = &bc[i * r..(i + 1) * r];
                let mut ri = row[0];
                for (bi, &xi) in b.iter().zip(&row[1..]) {
                    ri -= bi * xi;
                }
                let bd = bdc[i];
                let mut x_i = uc[i] - ri;
                if !bd || (-0.1 * delta <= x_i && x_i <= delta) {
                    x_i = 0.0;
                }
                xc[i] = x_i;
                if bd {
                    if !(x_i >= 0.0) {
                        an = false;
                        ns += -x_i;
                    } else if x_i > 0.0 {
                        nsp += 1;
                    }
                }
                if ri.abs() <= RELU_ZERO_TOL {
                    ri = 0.0;
                }
                rc[i] = ri;
                if bd {
                    mr = mr.min(ri);
                }
            }
            *st_out = (an, nsp, mr, ns);
        };
        if n <= CHUNK || pool.threads() <= 1 {
            block
                .chunks(CHUNK * r)
                .zip(u_ref.chunks(CHUNK))
                .zip(boundary.chunks(CHUNK).zip(xbd_ref.chunks_mut(CHUNK)))
                .zip(resid_ref.chunks_mut(CHUNK).zip(chunk_stats.iter_mut()))
                .for_each(eval_chunk);
        } else {
            pool.install(|| {
                block
                    .par_chunks(CHUNK * r)
                    .zip(u_ref.par_chunks(CHUNK))
                    .zip(boundary.par_chunks(CHUNK).zip(xbd_ref.par_chunks_mut(CHUNK)))
                    .zip(resid_ref.par_chunks_mut(CHUNK).zip(chunk_stats.par_iter_mut()))
                    .for_each(eval_chunk)
            });
        }
        let mut all_nonneg = true;
        let mut num_sep_pos = 0usize;
        let mut min_resid = f64::INFINITY;
        let mut negsum = 0.0f64;
        for &(an, nsp, mr, ns) in &chunk_stats {
            all_nonneg &= an;
            num_sep_pos += nsp;
            min_resid = min_resid.min(mr);
            negsum += ns;
        }
        // Separation found when the prediction is non-negative on the boundary sample.
        if all_nonneg {
            num_sep = num_sep_pos;
            found = true;
            break;
        }
        // ... or when no boundary residual is negative (normal equations: z'e = 0 with z >= 0).
        if min_resid >= 0.0 {
            if n <= CHUNK || pool.threads() <= 1 {
                for ((xc, bdc), rc) in xbd_ref.chunks_mut(CHUNK).zip(boundary.chunks(CHUNK)).zip(resid_ref.chunks(CHUNK)) {
                    for i in 0..xc.len() {
                        if bdc[i] && rc[i] > delta {
                            xc[i] = 0.0;
                        }
                    }
                }
            } else {
                pool.install(|| {
                    xbd_ref.par_chunks_mut(CHUNK).zip(boundary.par_chunks(CHUNK)).zip(resid_ref.par_chunks(CHUNK)).for_each(|((xc, bdc), rc)| {
                        for i in 0..xc.len() {
                            if bdc[i] && rc[i] > delta {
                                xc[i] = 0.0;
                            }
                        }
                    })
                });
            }
            num_sep = par::map_chunks(pool, n, CHUNK, |_, range| {
                range.filter(|&i| boundary[i] && xbd_ref[i] > 0.0).count()
            })
            .into_iter()
            .sum();
            ctx.log(&format!(
                "{{txt}} $$ Stopping (no negative residuals); separation found in {{res}}{num_sep}{{txt}} observations ({iter} iterations and {total_iter} subiterations)"
            ));
            found = true;
            break;
        }
        negsum_hist.push(negsum);
        if iter >= RELU_MAXITER && (stalled(&negsum_hist) || iter >= RELU_HARD_MAXITER) {
            ctx.log(&format!("{{err}}(ReLU separation check: no convergence in {iter} iterations; separated observations may remain in the sample)"));
            break;
        }
        // ReLU update of the working variable on the boundary sample.
        if n <= CHUNK || pool.threads() <= 1 {
            for ((uc, bdc), xc) in u_ref.chunks_mut(CHUNK).zip(boundary.chunks(CHUNK)).zip(xbd_ref.chunks(CHUNK)) {
                for i in 0..uc.len() {
                    if bdc[i] {
                        uc[i] = xc[i].max(0.0);
                    }
                }
            }
        } else {
            pool.install(|| {
                u_ref.par_chunks_mut(CHUNK).zip(boundary.par_chunks(CHUNK)).zip(xbd_ref.par_chunks(CHUNK)).for_each(|((uc, bdc), xc)| {
                    for i in 0..uc.len() {
                        if bdc[i] {
                            uc[i] = xc[i].max(0.0);
                        }
                    }
                })
            });
        }
    }
    drop(w_hold);
    drop(u);
    drop(block);
    drop(resid);
    if restore_weights {
        abs.set_weights(d.tw.as_deref(), pool, ctx)?;
    }
    if !found || num_sep == 0 {
        return Ok(ReluOutcome::Done(ReluOut { separated: None, complete: found, certificate: Vec::new(), iterations: iter }));
    }
    let xbd_ref = xbd.as_deref().expect("xbd initialized when num_sep > 0");
    ctx.log(&format!("{{txt}}(ReLU method dropped {num_sep} separated observation{} in {iter} iterations)", if num_sep > 1 { "s" } else { "" }));
    let mut sep_u = par::alloc_uninit::<bool>(n)?;
    let mut cert_u = par::alloc_uninit::<f64>(n)?;
    if n <= CHUNK || pool.threads() <= 1 {
        for (((so, co), &bd), &xv) in sep_u.iter_mut().zip(cert_u.iter_mut()).zip(&boundary).zip(xbd_ref) {
            let keep = bd && xv > 0.0;
            so.write(keep);
            co.write(if keep { xv } else { 0.0 });
        }
    } else {
        pool.install(|| {
            sep_u
                .par_chunks_mut(CHUNK)
                .zip(cert_u.par_chunks_mut(CHUNK))
                .zip(boundary.par_chunks(CHUNK))
                .zip(xbd_ref.par_chunks(CHUNK))
                .for_each(|(((sc, cc), bdc), xc)| {
                    for (((so, co), &bd), &xv) in sc.iter_mut().zip(cc.iter_mut()).zip(bdc).zip(xc) {
                        let keep = bd && xv > 0.0;
                        so.write(keep);
                        co.write(if keep { xv } else { 0.0 });
                    }
                })
        });
    }
    // SAFETY: every slot of `sep_u` and `cert_u` was written above.
    let separated = unsafe { par::assume_init(sep_u) };
    let certificate = unsafe { par::assume_init(cert_u) };
    Ok(ReluOutcome::Done(ReluOut { separated: Some(separated), complete: true, certificate, iterations: iter }))
}

/// Solves symmetric normal equations `G_xx b = g_xy` extracted from an `r x r` Gram matrix
/// (`r = 1 + k`, column 0 is response `y`). Returns `None` if `k > 32` or Cholesky is ill-conditioned.
fn solve_chol_gram(gram: &[f64], k: usize) -> Option<Vec<f64>> {
    if k == 0 || k > 32 {
        return None;
    }
    let r = 1 + k;
    if k == 1 {
        let d = gram[r + 1];
        if d > 1e-30 && d.is_finite() {
            let b0 = gram[1] / d;
            if b0.is_finite() {
                return Some(vec![b0]);
            }
        }
        return None;
    }
    let mut l = [0.0f64; 32 * 32];
    let mut max_diag = 0.0f64;
    let mut min_l_diag = f64::INFINITY;
    for i in 0..k {
        let d_raw = gram[(1 + i) * r + (1 + i)];
        if !d_raw.is_finite() {
            return None;
        }
        max_diag = max_diag.max(d_raw);
        for j in 0..i {
            let mut s = gram[(1 + i) * r + (1 + j)];
            for t in 0..j {
                s -= l[i * 32 + t] * l[j * 32 + t];
            }
            l[i * 32 + j] = s / l[j * 32 + j];
        }
        let mut d = d_raw;
        for t in 0..i {
            let lij = l[i * 32 + t];
            d -= lij * lij;
        }
        if !(d > 0.0) || !d.is_finite() {
            return None;
        }
        let lii = d.sqrt();
        l[i * 32 + i] = lii;
        min_l_diag = min_l_diag.min(lii);
    }
    if !(max_diag > 0.0) || min_l_diag * min_l_diag < 1e-8 * max_diag {
        return None;
    }
    let mut y = [0.0f64; 32];
    for i in 0..k {
        let mut s = gram[(1 + i) * r];
        for j in 0..i {
            s -= l[i * 32 + j] * y[j];
        }
        y[i] = s / l[i * 32 + i];
    }
    let mut b = vec![0.0f64; k];
    for i in (0..k).rev() {
        let mut s = y[i];
        for j in (i + 1)..k {
            s -= l[j * 32 + i] * b[j];
        }
        let bi = s / l[i * 32 + i];
        if !bi.is_finite() {
            return None;
        }
        b[i] = bi;
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stall_rule_follows_linear_convergence() {
        // Contraction 0.94 per iteration (the field panel): progressing.
        let h: Vec<f64> = (0..40).map(|i| 0.94f64.powi(i)).collect();
        assert!(!stalled(&h));
        // Too short a history to judge.
        assert!(!stalled(&h[..RELU_STALL_SPAN]));
        // Contraction 0.9995 per iteration: 0.995 over the span, stalled.
        let h: Vec<f64> = (0..40).map(|i| 0.9995f64.powi(i)).collect();
        assert!(stalled(&h));
        // Flat: stalled.
        assert!(stalled(&[1.0; 20]));
    }

    struct NoFuseAbs<'a>(&'a mut crate::solve::FeSolver);

    impl Absorber for NoFuseAbs<'_> {
        fn n(&self) -> usize {
            self.0.n()
        }
        fn row_order(&self) -> &[u32] {
            self.0.row_order()
        }
        fn weights(&self) -> Option<&[f64]> {
            self.0.weights()
        }
        fn set_weights(&mut self, w: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
            self.0.set_weights(w, pool, ctx)
        }
        fn residualize(&mut self, z: &mut [f64], r: usize, o: &SolveOpts, warm: Option<&FeCoefs>, pool: &Pool, ctx: &Ctx) -> Result<crate::absorber::SolveInfo, RfError> {
            self.0.residualize(z, r, o, warm, pool, ctx)
        }
        fn set_multi_solve(&mut self, v: bool) {
            self.0.set_multi_solve(v);
        }
        fn fit_rows(&self, c: &FeCoefs, col: usize, pool: &Pool) -> Vec<f64> {
            self.0.fit_rows(c, col, pool)
        }
        fn term_values(&self, c: &FeCoefs, col: usize) -> Vec<Vec<f64>> {
            self.0.term_values(c, col)
        }
    }

    fn make_relu_case(k: usize, mode: u8) -> (Vec<crate::session::Term>, GlmData) {
        let g1 = 40usize;
        let per = 12usize;
        let n = g1 * per;
        let g2 = 23usize;
        let mut rng = crate::rng::SplitMix64::new(0xfeed_beef_cafe_0001 + mode as u64);
        let mut c1 = Vec::with_capacity(n);
        let mut c2 = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut x = vec![0.0f64; n * k];
        let mut bd_idx = 0usize;
        for i in 0..g1 {
            for t in 0..per {
                let row = i * per + t;
                c1.push(i as u32);
                c2.push(((i * 5 + t * 7) % g2) as u32);
                let is_zero = t % 4 == 3;
                let yi = if is_zero { 0.0 } else { ((row % 4) + 1) as f64 };
                y.push(yi);
                if k == 2 {
                    match mode {
                        1 => {
                            x[row * k] = if is_zero && i < 10 && t == 11 { 1.0 } else { 0.0 };
                            x[row * k + 1] = rng.next_f64() - 0.5;
                        }
                        2 => {
                            if is_zero {
                                let (x0, x1) = if bd_idx < 25 {
                                    (1.0, 1.0)
                                } else if bd_idx < 35 {
                                    (0.6, -0.5)
                                } else if bd_idx < 45 {
                                    (0.0, -1.0)
                                } else if bd_idx < 75 {
                                    (0.0, 0.5)
                                } else {
                                    (0.0, 0.0)
                                };
                                x[row * k] = x0;
                                x[row * k + 1] = x1;
                            }
                        }
                        _ => {
                            for j in 0..k {
                                x[row * k + j] = rng.next_f64() - 0.5;
                            }
                        }
                    }
                } else {
                    for j in 0..k {
                        x[row * k + j] = rng.next_f64() - 0.5;
                    }
                }
                if is_zero {
                    bd_idx += 1;
                }
            }
        }
        if k == 0 && mode == 1 {
            // Make group 0 all zeros so k == 0 detects separation.
            for row in 0..per {
                y[row] = 0.0;
            }
        }
        let terms = vec![
            crate::session::Term { factors: vec![0], codes: c1.into(), g: g1, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            crate::session::Term { factors: vec![1], codes: c2.into(), g: g2, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let d = GlmData {
            family: crate::api::Family::Poisson,
            n,
            y,
            k,
            x,
            cols: (0..k).collect(),
            sd_x: vec![1.0; k],
            off: None,
            tw: None,
            pre_const_lny: None,
            pre_sum_lg: None,
        };
        (terms, d)
    }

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
            off: None,
            tw: None,
            pre_const_lny: None,
            pre_sum_lg: None,
        }
    }

    #[test]
    fn relu_fused_iter1_matches_reference_and_determinism() {
        use crate::absorber::SolveOpts;
        use crate::solve::{FeSolver, SolverConfig};

        let cases = [
            (2usize, 0u8, "k2 non-separated"),
            (2usize, 1u8, "k2 separated 1-iter"),
            (2usize, 2u8, "k2 separated multi-iter"),
            (0usize, 0u8, "k0 non-separated"),
            (0usize, 1u8, "k0 separated"),
        ];
        for (k, mode, label) in cases {
            let (terms, d) = make_relu_case(k, mode);
            let n = d.n;
            let mut fused_runs = Vec::new();
            let ref_out = crate::par::with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d, fe.row_order());
                let mut unfused = NoFuseAbs(&mut fe);
                relu(&mut unfused, &d_ord, 5000, true, pool, &ctx).unwrap()
            })
            .unwrap();

            for threads in [1usize, 4usize] {
                let out = crate::par::with_pool(threads, |pool| {
                    let ctx = Ctx::quiet(threads);
                    let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                    assert!(fe.can_fuse_relu_iter1(k));
                    let d_ord = permute_glm_data(&d, fe.row_order());
                    relu(&mut fe, &d_ord, 5000, true, pool, &ctx).unwrap()
                })
                .unwrap();
                assert_eq!(out.complete, ref_out.complete, "{label}: complete mismatch");
                assert_eq!(out.separated, ref_out.separated, "{label}: separated mismatch");
                if mode == 0 {
                    assert_eq!(out.iterations, 1, "{label}: expected 1 iter");
                    assert!(
                        out.separated.is_none(),
                        "{label}: unexpected separation n_sep={} max_cert={:.3e}",
                        out.separated.as_ref().map_or(0, |s| s.iter().filter(|&&v| v).count()),
                        out.certificate.iter().copied().fold(0.0f64, f64::max)
                    );
                } else {
                    let sep = out.separated.as_ref().unwrap_or_else(|| panic!("{label}: expected separation"));
                    let ref_sep = ref_out.separated.as_ref().unwrap();
                    assert_eq!(sep, ref_sep);
                    let cert_diff = out.certificate.iter().zip(&ref_out.certificate).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                    assert!(cert_diff < 1e-8, "{label}: cert diff={cert_diff:e}");
                }
                let _ = std::hint::black_box(SolveOpts { tol: 1e-8, maxiter: 1, want_coefs: false });
                fused_runs.push(out);
            }

            let a = &fused_runs[0];
            let b = &fused_runs[1];
            assert_eq!(a.iterations, b.iterations, "{label}: iter determinism");
            assert_eq!(a.complete, b.complete, "{label}: complete determinism");
            assert_eq!(a.separated, b.separated, "{label}: sep determinism");
            assert!(a.certificate.iter().zip(&b.certificate).all(|(x, y)| x.to_bits() == y.to_bits()), "{label}: cert determinism");
        }
    }

    #[test]
    fn relu_collinear_cert_covers_full_rank_collinear_boundary_and_positive_y() {
        use crate::solve::{FeSolver, SolverConfig};

        let x_sumsq_of = |d: &GlmData| -> Vec<f64> {
            (0..d.k)
                .map(|j| (0..d.n).map(|i| d.x[i * d.k + j] * d.x[i * d.k + j]).sum())
                .collect()
        };

        // 1. Full-rank Poisson with y == 0 boundary rows -> Done matching relu bit-for-bit.
        let (terms, d_fr) = make_relu_case(2, 0);
        let n = d_fr.n;
        crate::par::with_pool(1, |pool| {
            let ctx = Ctx::quiet(1);
            let mut fe_ref = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ref = permute_glm_data(&d_fr, fe_ref.row_order());
            let ref_out = relu(&mut fe_ref, &d_ref, 5000, true, pool, &ctx).unwrap();

            let mut fe = FeSolver::new(&terms, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ord = permute_glm_data(&d_fr, fe.row_order());
            let xs = x_sumsq_of(&d_ord);
            match relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap() {
                ReluOutcome::Done(out) => {
                    assert_eq!(out.iterations, ref_out.iterations);
                    assert_eq!(out.complete, ref_out.complete);
                    assert_eq!(out.separated, ref_out.separated);
                    assert!(out.certificate.iter().zip(&ref_out.certificate).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                ReluOutcome::NeedCollinear => panic!("expected Loewner certification on full-rank case"),
            }
        })
        .unwrap();

        // 2. Absorbed regressor (constant within FE1): must request NeedCollinear.
        let (terms_abs, mut d_abs) = make_relu_case(2, 0);
        for row in 0..n {
            d_abs.x[row * 2] = (terms_abs[0].codes[row] % 7) as f64 + 1.0;
        }
        crate::par::with_pool(1, |pool| {
            let ctx = Ctx::quiet(1);
            let mut fe = FeSolver::new(&terms_abs, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ord = permute_glm_data(&d_abs, fe.row_order());
            let xs = x_sumsq_of(&d_ord);
            assert!(matches!(
                relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap(),
                ReluOutcome::NeedCollinear
            ));
            assert!(fe.weights().is_none(), "restore_weights must restore weights on NeedCollinear");
        })
        .unwrap();

        // 3. Collinear regressor pair (x2 = 2 * x1): must request NeedCollinear.
        let (terms_col, mut d_col) = make_relu_case(2, 0);
        for row in 0..n {
            d_col.x[row * 2 + 1] = 2.0 * d_col.x[row * 2];
        }
        crate::par::with_pool(1, |pool| {
            let ctx = Ctx::quiet(1);
            let mut fe = FeSolver::new(&terms_col, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ord = permute_glm_data(&d_col, fe.row_order());
            let xs = x_sumsq_of(&d_ord);
            assert!(matches!(
                relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap(),
                ReluOutcome::NeedCollinear
            ));
        })
        .unwrap();

        // 4. Boundary-only regressor (nonzero only on y == 0 rows): must request NeedCollinear.
        let (terms_bd, mut d_bd) = make_relu_case(2, 0);
        for row in 0..n {
            if d_bd.y[row] > 0.0 {
                d_bd.x[row * 2 + 1] = 0.0;
            }
        }
        crate::par::with_pool(1, |pool| {
            let ctx = Ctx::quiet(1);
            let mut fe = FeSolver::new(&terms_bd, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ord = permute_glm_data(&d_bd, fe.row_order());
            let xs = x_sumsq_of(&d_ord);
            assert!(matches!(
                relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap(),
                ReluOutcome::NeedCollinear
            ));
        })
        .unwrap();

        // 5. All-positive y > 0 (num_boundary == 0): must request NeedCollinear.
        let (terms_pos, mut d_pos) = make_relu_case(2, 0);
        for row in 0..n {
            if d_pos.y[row] == 0.0 {
                d_pos.y[row] = 1.0;
            }
        }
        crate::par::with_pool(1, |pool| {
            let ctx = Ctx::quiet(1);
            let mut fe = FeSolver::new(&terms_pos, None, n, SolverConfig::default(), pool, &ctx).unwrap();
            let d_ord = permute_glm_data(&d_pos, fe.row_order());
            let xs = x_sumsq_of(&d_ord);
            assert!(matches!(
                relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap(),
                ReluOutcome::NeedCollinear
            ));
        })
        .unwrap();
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
            let d = GlmData { y, x, tw: None, off: None, n, k, cols: (0..k).collect(), sd_x: vec![1.0; k], family: Family::Poisson, pre_const_lny: None, pre_sum_lg: None };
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
                family: Family::Poisson,
                pre_const_lny: None,
                pre_sum_lg: None,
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
            // Our certificate MUST return `false` and fall back to ReLU, which MUST detect the separated obs!
            let mut f3_sep = f3;
            let sep_idx = (0..n).find(|&i| y[i] == 0.0 && (f3_sep[i] as usize) + 3 < nl).unwrap();
            f3_sep[sep_idx] += 3;
            let terms_sep = vec![mk_term(f1, g1), mk_term(f2, ks), mk_term(f3_sep, nl)];
            crate::par::with_pool(1, |pool| {
                let ctx = Ctx::quiet(1);
                let mut fe = FeSolver::new(&terms_sep, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d_ok, fe.row_order());
                let xs: Vec<f64> = (0..k).map(|j| (0..n).map(|i| d_ord.x[i * k + j].powi(2)).sum()).collect();
                assert!(
                    !try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                    "APC violation separating a boundary row MUST NOT certify"
                );
                match relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap() {
                    ReluOutcome::Done(out) => {
                        let sep = out.separated.expect("ReLU fallback must detect the APC-separated boundary row");
                        assert!(sep.iter().any(|&v| v));
                    }
                    ReluOutcome::NeedCollinear => panic!("expected separation, not collinearity"),
                }
            })
            .unwrap();
        }

        // Case C: Banded APC with rare late bounces (`fx_difficult_10M`-like):
        // C1: 99% of workers have `f = r0 + t`, 1% late workers (`s >= g1 - 12`) bounce by `-1` at `t >= 5`
        //     including positive cells -> `P`-witness refinement breaks the linear trend and proves `d_null = 0`.
        // C2: Same `f = r0 + t` on all `y > 0` cells, but late `y == 0` cells bounce by `-2` -> TRUE separation,
        //     so cert MUST return `false` and ReLU MUST detect the separated boundary rows.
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
                family: Family::Poisson,
                pre_const_lny: None,
                pre_sum_lg: None,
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
                let mut fe = FeSolver::new(&terms_c2, None, n, SolverConfig::default(), pool, &ctx).unwrap();
                let d_ord = permute_glm_data(&d_ok, fe.row_order());
                let xs: Vec<f64> = vec![d_ord.x.iter().map(|v| v * v).sum()];
                assert!(
                    !try_combinatorial_no_sep_cert(fe.structure(), &d_ord.y, &d_ord.x, k, Some(&xs), pool, &ctx).unwrap(),
                    "boundary-only bounce separating B rows MUST NOT certify"
                );
                match relu_with_collinear_cert(&mut fe, &d_ord, 5000, true, Some(&xs), pool, &ctx).unwrap() {
                    ReluOutcome::Done(out) => {
                        let sep = out.separated.expect("ReLU fallback must detect the separated bounce boundary rows");
                        assert!(sep.iter().any(|&v| v));
                    }
                    ReluOutcome::NeedCollinear => panic!("expected separation, not collinearity"),
                }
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
            let fe = FeSolver::new_with_opts_sorted(&terms, Some(&[true, false, false]), None, n, SolverConfig::default(), true, pool, &ctx).unwrap();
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
            let fe = FeSolver::new_with_opts_sorted(&terms, Some(&[true, false, false]), None, n, SolverConfig::default(), true, pool, &ctx).unwrap();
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
