//! Jacobi (diagonal) preconditioner entries: 1/d, 0 for redundant coordinates.

use rayon::prelude::*;

use crate::par::{CHUNK, MAX_DISPATCH_WIDTH, Pool, dispatch_width, has_avx2_fma, width};

pub(crate) const JACOBI_CHUNK: usize = 2048;

pub fn inverse_diagonal(diag: &[f64], redundant: &[bool]) -> Vec<f64> {
    diag.iter().zip(redundant).map(|(d, red)| if *red || !(*d > 0.0) { 0.0 } else { 1.0 / d }).collect()
}

/// z = inv_diag .* r row-wise (`w` columns).
pub fn apply(inv_diag: &[f64], r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
    if z.is_empty() || w == 0 {
        return;
    }
    dispatch_width!(w, false, apply_w(inv_diag, r, z, w, pool));
}

#[inline(always)]
fn apply_chunk_inner<const W: usize>(inv_diag: &[f64], rc: &[f64], zc: &mut [f64], w: usize) {
    let w = width::<W>(w);
    for (i, (zr, rr)) in zc.chunks_exact_mut(w).zip(rc.chunks_exact(w)).enumerate() {
        let d = inv_diag[i];
        for j in 0..w {
            zr[j] = d * rr[j];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_chunk_avx2<const W: usize>(inv_diag: &[f64], rc: &[f64], zc: &mut [f64], w: usize) {
    apply_chunk_inner::<W>(inv_diag, rc, zc, w);
}

fn apply_w<const W: usize, const _B: bool>(inv_diag: &[f64], r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
    let w = width::<W>(w);
    let step = w * 4096;
    let avx2 = has_avx2_fma();
    let run_chunk = |id: &[f64], rc: &[f64], zc: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` verified AVX2 and FMA support.
            unsafe { apply_chunk_avx2::<W>(id, rc, zc, w) };
            return;
        }
        let _ = avx2;
        apply_chunk_inner::<W>(id, rc, zc, w);
    };
    if z.len() <= step.max(CHUNK) || pool.threads() <= 1 {
        run_chunk(inv_diag, r, z);
        return;
    }
    pool.install(|| {
        z.par_chunks_mut(step).zip(r.par_chunks(step)).enumerate().for_each(|(ci, (zc, rc))| {
            let base = ci * 4096;
            run_chunk(&inv_diag[base..], rc, zc);
        })
    });
}

/// Fused Jacobi preconditioning on rows `>= skip` (rows `< skip` already reside in `z`) and
/// per-column dot products `r'z` over fixed [`CHUNK`] ranges (bit-identical to `apply` + `dots`).
pub fn apply_and_dot(inv_diag: &[f64], r: &[f64], z: &mut [f64], skip: usize, w: usize, pool: &Pool) -> Vec<f64> {
    if z.is_empty() || w == 0 {
        return vec![0.0; w];
    }
    dispatch_width!(w, false, apply_and_dot_w(inv_diag, r, z, skip, w, pool))
}

#[inline(always)]
fn apply_and_dot_chunk_inner<const W: usize>(inv_diag: &[f64], rc: &[f64], zc: &mut [f64], base: usize, skip: usize, w: usize, out: &mut [f64]) {
    let w = width::<W>(w);
    let nrows = inv_diag.len();
    let all_jacobi = base >= skip;
    let all_skip = base + nrows <= skip;
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut s = [0.0f64; MAX_DISPATCH_WIDTH];
        if all_jacobi {
            for (i, (zr, rr)) in zc.chunks_exact_mut(w).zip(rc.chunks_exact(w)).enumerate() {
                let d = inv_diag[i];
                for j in 0..w {
                    let zv = d * rr[j];
                    zr[j] = zv;
                    s[j] += rr[j] * zv;
                }
            }
        } else if all_skip {
            for (zr, rr) in zc.chunks_exact(w).zip(rc.chunks_exact(w)) {
                for j in 0..w {
                    s[j] += rr[j] * zr[j];
                }
            }
        } else {
            let cut = skip - base;
            for (zr, rr) in zc[..cut * w].chunks_exact(w).zip(rc[..cut * w].chunks_exact(w)) {
                for j in 0..w {
                    s[j] += rr[j] * zr[j];
                }
            }
            for (i, (zr, rr)) in zc[cut * w..].chunks_exact_mut(w).zip(rc[cut * w..].chunks_exact(w)).enumerate() {
                let d = inv_diag[cut + i];
                for j in 0..w {
                    let zv = d * rr[j];
                    zr[j] = zv;
                    s[j] += rr[j] * zv;
                }
            }
        }
        out[..w].copy_from_slice(&s[..w]);
    } else {
        out[..w].fill(0.0);
        if all_jacobi {
            for (i, (zr, rr)) in zc.chunks_exact_mut(w).zip(rc.chunks_exact(w)).enumerate() {
                let d = inv_diag[i];
                for j in 0..w {
                    let zv = d * rr[j];
                    zr[j] = zv;
                    out[j] += rr[j] * zv;
                }
            }
        } else if all_skip {
            for (zr, rr) in zc.chunks_exact(w).zip(rc.chunks_exact(w)) {
                for j in 0..w {
                    out[j] += rr[j] * zr[j];
                }
            }
        } else {
            let cut = skip - base;
            for (zr, rr) in zc[..cut * w].chunks_exact(w).zip(rc[..cut * w].chunks_exact(w)) {
                for j in 0..w {
                    out[j] += rr[j] * zr[j];
                }
            }
            for (i, (zr, rr)) in zc[cut * w..].chunks_exact_mut(w).zip(rc[cut * w..].chunks_exact(w)).enumerate() {
                let d = inv_diag[cut + i];
                for j in 0..w {
                    let zv = d * rr[j];
                    zr[j] = zv;
                    out[j] += rr[j] * zv;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn apply_and_dot_chunk_avx2<const W: usize>(inv_diag: &[f64], rc: &[f64], zc: &mut [f64], base: usize, skip: usize, w: usize, out: &mut [f64]) {
    apply_and_dot_chunk_inner::<W>(inv_diag, rc, zc, base, skip, w, out);
}

fn apply_and_dot_w<const W: usize, const _B: bool>(inv_diag: &[f64], r: &[f64], z: &mut [f64], skip: usize, w: usize, pool: &Pool) -> Vec<f64> {
    let w = width::<W>(w);
    let step = CHUNK * w;
    let avx2 = has_avx2_fma();
    let run_chunk = |id: &[f64], rc: &[f64], zc: &mut [f64], base: usize, out: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` verified AVX2 and FMA support.
            unsafe { apply_and_dot_chunk_avx2::<W>(id, rc, zc, base, skip, w, out) };
            return;
        }
        let _ = avx2;
        apply_and_dot_chunk_inner::<W>(id, rc, zc, base, skip, w, out);
    };
    if z.len() <= step {
        let mut out = vec![0.0; w];
        run_chunk(inv_diag, r, z, 0, &mut out);
        return out;
    }
    if pool.threads() <= 1 {
        let mut out = vec![0.0; w];
        let mut arr = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut vec_buf = Vec::new();
        let part: &mut [f64] = if w <= MAX_DISPATCH_WIDTH {
            &mut arr[..w]
        } else {
            vec_buf.resize(w, 0.0);
            &mut vec_buf
        };
        for (ci, ((zc, rc), id)) in z.chunks_mut(step).zip(r.chunks(step)).zip(inv_diag.chunks(CHUNK)).enumerate() {
            run_chunk(id, rc, zc, ci * CHUNK, part);
            for (o, &v) in out.iter_mut().zip(part.iter()) {
                *o += v;
            }
        }
        return out;
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        z.par_chunks_mut(step)
            .zip(r.par_chunks(step))
            .zip(inv_diag.par_chunks(CHUNK))
            .enumerate()
            .map(|(ci, ((zc, rc), id))| {
                let mut part = vec![0.0; w];
                run_chunk(id, rc, zc, ci * CHUNK, &mut part);
                part
            })
            .collect()
    });
    let mut out = vec![0.0; w];
    for part in parts {
        for (o, v) in out.iter_mut().zip(part) {
            *o += v;
        }
    }
    out
}

/// Fuses `x += gamma * p`, `r -= gamma * q`, `[xb = x'rhs, xr = x'r]` over all rows (`CHUNK` chunks),
/// `z[skip..] = inv_diag[skip..] * r[skip..]`, and `rz_large = r[skip..]' z[skip..]` over fixed `CHUNK`
/// chunks. Returns `(xb, xr, rz_large)`.
#[allow(clippy::too_many_arguments)]
pub fn update_xr_precond_dots(
    inv_diag: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    z: &mut [f64],
    p: &[f64],
    q: &[f64],
    rhs: &[f64],
    gamma: &[f64],
    skip: usize,
    w: usize,
    pool: &Pool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    if z.is_empty() || w == 0 {
        return (vec![0.0; w], vec![0.0; w], vec![0.0; w]);
    }
    dispatch_width!(
        w,
        false,
        update_xr_precond_dots_w(inv_diag, x, r, z, p, q, rhs, gamma, skip, w, pool)
    )
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn update_xr_precond_dots_chunk_inner<const W: usize>(
    inv_diag: &[f64],
    xc: &mut [f64],
    rc: &mut [f64],
    zc: &mut [f64],
    pc: &[f64],
    qc: &[f64],
    bc: &[f64],
    gamma: &[f64],
    base: usize,
    skip: usize,
    w: usize,
    out: &mut [f64],
) {
    let w = width::<W>(w);
    let nrows = inv_diag.len();
    let all_jacobi = base >= skip;
    let all_skip = base + nrows <= skip;
    if W > 0 && W <= MAX_DISPATCH_WIDTH {
        let mut xb = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut xr = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut rz = [0.0f64; MAX_DISPATCH_WIDTH];
        let mut g = [0.0f64; MAX_DISPATCH_WIDTH];
        g[..w].copy_from_slice(&gamma[..w]);
        if all_jacobi {
            for (((((xrow, rrow), zrow), prow), qrow), (i, brow)) in xc
                .chunks_exact_mut(w)
                .zip(rc.chunks_exact_mut(w))
                .zip(zc.chunks_exact_mut(w))
                .zip(pc.chunks_exact(w))
                .zip(qc.chunks_exact(w))
                .zip(bc.chunks_exact(w).enumerate())
            {
                let d = inv_diag[i];
                for j in 0..w {
                    let xv = xrow[j] + g[j] * prow[j];
                    let rv = rrow[j] - g[j] * qrow[j];
                    let zv = d * rv;
                    xrow[j] = xv;
                    rrow[j] = rv;
                    zrow[j] = zv;
                    xb[j] += xv * brow[j];
                    xr[j] += xv * rv;
                    rz[j] += rv * zv;
                }
            }
        } else if all_skip {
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
        } else {
            let cut = skip - base;
            let cw = cut * w;
            for ((((xrow, rrow), prow), qrow), brow) in xc[..cw]
                .chunks_exact_mut(w)
                .zip(rc[..cw].chunks_exact_mut(w))
                .zip(pc[..cw].chunks_exact(w))
                .zip(qc[..cw].chunks_exact(w))
                .zip(bc[..cw].chunks_exact(w))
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
            for (((((xrow, rrow), zrow), prow), qrow), (i, brow)) in xc[cw..]
                .chunks_exact_mut(w)
                .zip(rc[cw..].chunks_exact_mut(w))
                .zip(zc[cw..].chunks_exact_mut(w))
                .zip(pc[cw..].chunks_exact(w))
                .zip(qc[cw..].chunks_exact(w))
                .zip(bc[cw..].chunks_exact(w).enumerate())
            {
                let d = inv_diag[cut + i];
                for j in 0..w {
                    let xv = xrow[j] + g[j] * prow[j];
                    let rv = rrow[j] - g[j] * qrow[j];
                    let zv = d * rv;
                    xrow[j] = xv;
                    rrow[j] = rv;
                    zrow[j] = zv;
                    xb[j] += xv * brow[j];
                    xr[j] += xv * rv;
                    rz[j] += rv * zv;
                }
            }
        }
        out[..w].copy_from_slice(&xb[..w]);
        out[w..2 * w].copy_from_slice(&xr[..w]);
        out[2 * w..3 * w].copy_from_slice(&rz[..w]);
    } else {
        out[..3 * w].fill(0.0);
        let (xb, rest) = out.split_at_mut(w);
        let (xr, rz) = rest.split_at_mut(w);
        if all_jacobi {
            for (((((xrow, rrow), zrow), prow), qrow), (i, brow)) in xc
                .chunks_exact_mut(w)
                .zip(rc.chunks_exact_mut(w))
                .zip(zc.chunks_exact_mut(w))
                .zip(pc.chunks_exact(w))
                .zip(qc.chunks_exact(w))
                .zip(bc.chunks_exact(w).enumerate())
            {
                let d = inv_diag[i];
                for j in 0..w {
                    let xv = xrow[j] + gamma[j] * prow[j];
                    let rv = rrow[j] - gamma[j] * qrow[j];
                    let zv = d * rv;
                    xrow[j] = xv;
                    rrow[j] = rv;
                    zrow[j] = zv;
                    xb[j] += xv * brow[j];
                    xr[j] += xv * rv;
                    rz[j] += rv * zv;
                }
            }
        } else if all_skip {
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
        } else {
            let cut = skip - base;
            let cw = cut * w;
            for ((((xrow, rrow), prow), qrow), brow) in xc[..cw]
                .chunks_exact_mut(w)
                .zip(rc[..cw].chunks_exact_mut(w))
                .zip(pc[..cw].chunks_exact(w))
                .zip(qc[..cw].chunks_exact(w))
                .zip(bc[..cw].chunks_exact(w))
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
            for (((((xrow, rrow), zrow), prow), qrow), (i, brow)) in xc[cw..]
                .chunks_exact_mut(w)
                .zip(rc[cw..].chunks_exact_mut(w))
                .zip(zc[cw..].chunks_exact_mut(w))
                .zip(pc[cw..].chunks_exact(w))
                .zip(qc[cw..].chunks_exact(w))
                .zip(bc[cw..].chunks_exact(w).enumerate())
            {
                let d = inv_diag[cut + i];
                for j in 0..w {
                    let xv = xrow[j] + gamma[j] * prow[j];
                    let rv = rrow[j] - gamma[j] * qrow[j];
                    let zv = d * rv;
                    xrow[j] = xv;
                    rrow[j] = rv;
                    zrow[j] = zv;
                    xb[j] += xv * brow[j];
                    xr[j] += xv * rv;
                    rz[j] += rv * zv;
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn update_xr_precond_dots_chunk_avx2<const W: usize>(
    inv_diag: &[f64],
    xc: &mut [f64],
    rc: &mut [f64],
    zc: &mut [f64],
    pc: &[f64],
    qc: &[f64],
    bc: &[f64],
    gamma: &[f64],
    base: usize,
    skip: usize,
    w: usize,
    out: &mut [f64],
) {
    if W == 1 && base >= skip {
        use std::arch::x86_64::*;
        let n = inv_diag.len().min(xc.len()).min(rc.len()).min(zc.len()).min(pc.len()).min(qc.len()).min(bc.len());
        let g0 = gamma[0];
        let g0v = _mm256_set1_pd(g0);
        let mut v_xb = _mm256_setzero_pd();
        let mut v_xr = _mm256_setzero_pd();
        let mut v_rz = _mm256_setzero_pd();
        let idp = inv_diag.as_ptr();
        let xp = xc.as_mut_ptr();
        let rp = rc.as_mut_ptr();
        let zp = zc.as_mut_ptr();
        let pp = pc.as_ptr();
        let qp = qc.as_ptr();
        let bp = bc.as_ptr();
        let mut i = 0usize;
        while i + 4 <= n {
            // SAFETY: `i + 4 <= n <= min len` of all 7 slices.
            unsafe {
                let xv = _mm256_fmadd_pd(g0v, crate::par::loadu_pd256(pp.add(i)), crate::par::loadu_pd256(xp.add(i)));
                crate::par::storeu_pd256(xp.add(i), xv);
                let rv = _mm256_fnmadd_pd(g0v, crate::par::loadu_pd256(qp.add(i)), crate::par::loadu_pd256(rp.add(i)));
                crate::par::storeu_pd256(rp.add(i), rv);
                let zv = _mm256_mul_pd(crate::par::loadu_pd256(idp.add(i)), rv);
                crate::par::storeu_pd256(zp.add(i), zv);
                v_xb = _mm256_fmadd_pd(xv, crate::par::loadu_pd256(bp.add(i)), v_xb);
                v_xr = _mm256_fmadd_pd(xv, rv, v_xr);
                v_rz = _mm256_fmadd_pd(rv, zv, v_rz);
            }
            i += 4;
        }
        let mut t4 = crate::par::Align32([0.0f64; 4]);
        // SAFETY: `t4` is 32-byte aligned with 4 `f64` elements.
        let mut xb = unsafe {
            _mm256_store_pd(t4.0.as_mut_ptr(), v_xb);
            (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3])
        };
        let mut xr = unsafe {
            _mm256_store_pd(t4.0.as_mut_ptr(), v_xr);
            (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3])
        };
        let mut rz = unsafe {
            _mm256_store_pd(t4.0.as_mut_ptr(), v_rz);
            (t4.0[0] + t4.0[1]) + (t4.0[2] + t4.0[3])
        };
        for j in i..n {
            let xv = xc[j] + g0 * pc[j];
            let rv = rc[j] - g0 * qc[j];
            let zv = inv_diag[j] * rv;
            xc[j] = xv;
            rc[j] = rv;
            zc[j] = zv;
            xb += xv * bc[j];
            xr += xv * rv;
            rz += rv * zv;
        }
        out[0] = xb;
        out[1] = xr;
        out[2] = rz;
        return;
    }
    update_xr_precond_dots_chunk_inner::<W>(inv_diag, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out);
}

fn update_xr_precond_dots_chunk_w<const W: usize, const _B: bool>(
    inv_diag: &[f64],
    xc: &mut [f64],
    rc: &mut [f64],
    zc: &mut [f64],
    pc: &[f64],
    qc: &[f64],
    bc: &[f64],
    gamma: &[f64],
    base: usize,
    skip: usize,
    w: usize,
    out: &mut [f64],
) {
    let w = width::<W>(w);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { update_xr_precond_dots_chunk_avx2::<W>(inv_diag, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out) };
        return;
    }
    update_xr_precond_dots_chunk_inner::<W>(inv_diag, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn update_xr_precond_dots_chunk_dispatch(
    inv_diag: &[f64],
    xc: &mut [f64],
    rc: &mut [f64],
    zc: &mut [f64],
    pc: &[f64],
    qc: &[f64],
    bc: &[f64],
    gamma: &[f64],
    base: usize,
    skip: usize,
    w: usize,
    out: &mut [f64],
) {
    dispatch_width!(
        w,
        false,
        update_xr_precond_dots_chunk_w(inv_diag, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out)
    );
}

#[allow(clippy::too_many_arguments)]
fn update_xr_precond_dots_w<const W: usize, const _B: bool>(
    inv_diag: &[f64],
    x: &mut [f64],
    r: &mut [f64],
    z: &mut [f64],
    p: &[f64],
    q: &[f64],
    rhs: &[f64],
    gamma: &[f64],
    skip: usize,
    w: usize,
    pool: &Pool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let w = width::<W>(w);
    let step = JACOBI_CHUNK * w;
    let avx2 = has_avx2_fma();
    let run_chunk = |id: &[f64], xc: &mut [f64], rc: &mut [f64], zc: &mut [f64], pc: &[f64], qc: &[f64], bc: &[f64], base: usize, out: &mut [f64]| {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` verified AVX2 and FMA support.
            unsafe { update_xr_precond_dots_chunk_avx2::<W>(id, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out) };
            return;
        }
        let _ = avx2;
        update_xr_precond_dots_chunk_inner::<W>(id, xc, rc, zc, pc, qc, bc, gamma, base, skip, w, out);
    };
    if x.len() <= step {
        let mut out = vec![0.0; 3 * w];
        run_chunk(inv_diag, x, r, z, p, q, rhs, 0, &mut out);
        let rz = out.split_off(2 * w);
        let xr = out.split_off(w);
        return (out, xr, rz);
    }
    if pool.threads() <= 1 {
        let mut tot = vec![0.0; 3 * w];
        let mut arr = [0.0f64; 3 * MAX_DISPATCH_WIDTH];
        let mut vec_buf = Vec::new();
        let part: &mut [f64] = if 3 * w <= arr.len() {
            &mut arr[..3 * w]
        } else {
            vec_buf.resize(3 * w, 0.0);
            &mut vec_buf
        };
        for (ci, (((((id, xc), rc), zc), pc), (qc, bc))) in inv_diag
            .chunks(JACOBI_CHUNK)
            .zip(x.chunks_mut(step))
            .zip(r.chunks_mut(step))
            .zip(z.chunks_mut(step))
            .zip(p.chunks(step))
            .zip(q.chunks(step).zip(rhs.chunks(step)))
            .enumerate()
        {
            run_chunk(id, xc, rc, zc, pc, qc, bc, ci * JACOBI_CHUNK, part);
            for (t, &v) in tot.iter_mut().zip(part.iter()) {
                *t += v;
            }
        }
        let rz = tot.split_off(2 * w);
        let xr = tot.split_off(w);
        return (tot, xr, rz);
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        inv_diag
            .par_chunks(JACOBI_CHUNK)
            .zip(x.par_chunks_mut(step))
            .zip(r.par_chunks_mut(step))
            .zip(z.par_chunks_mut(step))
            .zip(p.par_chunks(step))
            .zip(q.par_chunks(step).zip(rhs.par_chunks(step)))
            .enumerate()
            .map(|(ci, (((((id, xc), rc), zc), pc), (qc, bc)))| {
                let mut part = vec![0.0; 3 * w];
                run_chunk(id, xc, rc, zc, pc, qc, bc, ci * JACOBI_CHUNK, &mut part);
                part
            })
            .collect()
    });
    let mut tot = vec![0.0; 3 * w];
    for part in parts {
        for (t, v) in tot.iter_mut().zip(part) {
            *t += v;
        }
    }
    let rz = tot.split_off(2 * w);
    let xr = tot.split_off(w);
    (tot, xr, rz)
}
