//! Streaming column statistics and fit statistics (plan Phase 3.1 and 3.8, reghdfe 6.13.1).
//!
//! All row passes are chunked by [`CHUNK`] with chunk-ordered combination, so results do not
//! depend on the thread count. Blocks are N x R row-major.

#[cfg(target_arch = "x86_64")]
use crate::par::has_avx2_fma;
use crate::par::{self, CHUNK, MAX_DISPATCH_WIDTH, Pool, dispatch_width, width};

/// Pass-A statistics of the raw (un-residualized) columns.
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct ColStats {
    /// Unweighted raw sum x^2 (reghdfe `norm2`, the stage-1 collinearity denominator).
    pub sumsq: Vec<f64>,
    /// reghdfe `compute_stdevs`: unweighted sample sd (denominator n-1), floored at 1e-3.
    pub sd: Vec<f64>,
    /// Weighted means with the raw weights (reghdfe `mean(data, weights)`).
    pub wmean: Vec<f64>,
    /// sum w(x - xbar_w)^2 with the raw weights.
    pub wss: Vec<f64>,
    /// sum w*x^2 with the raw weights.
    pub wss_unc: Vec<f64>,
}

#[derive(Clone)]
pub(crate) struct Part {
    pub(crate) n: f64,
    pub(crate) mean: Vec<f64>,
    pub(crate) m2: Vec<f64>,
    pub(crate) sumsq: Vec<f64>,
    pub(crate) w: f64,
    pub(crate) wmean: Vec<f64>,
    pub(crate) wm2: Vec<f64>,
    pub(crate) wsumsq: Vec<f64>,
}

/// Fused Pass A over `rows` (N x r, row-major) with optional raw weights (same row order).
/// Within a chunk means and centered sums are two-pass; chunks are merged with Chan's update in
/// chunk order.
pub(crate) fn col_stats(rows: &[f64], r: usize, w: Option<&[f64]>, pool: &Pool) -> ColStats {
    let n = rows.len().checked_div(r).unwrap_or(0);
    let parts: Vec<Part> = par::map_chunks(pool, n, CHUNK, |_, range| dispatch_width!(r, w.is_some(), col_stats_chunk(rows, r, w, range)));
    finish_col_stats(parts, r)
}

/// Pass-A statistics of one chunk. Unweighted (`W = false`), the weighted sums equal the
/// unweighted ones bit for bit (w = 1), so they are copied instead of recomputed.
fn col_stats_chunk<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        return unsafe { col_stats_chunk_avx2::<R, W>(rows, r, w, range) };
    }
    col_stats_chunk_inner::<R, W>(rows, r, w, range)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn col_stats_chunk_avx2<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    col_stats_chunk_inner::<R, W>(rows, r, w, range)
}

#[inline(always)]
fn col_stats_chunk_inner<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>) -> Part {
    let r = width::<R>(r);
    let cn = range.len() as f64;
    let rows = &rows[range.start * r..range.end * r];
    // Accumulators in a local array for const widths (kept in registers; accumulating into heap
    // slices chains every term through store-to-load forwarding).
    let (mut arr, mut heap) = ([0.0f64; 7 * MAX_DISPATCH_WIDTH], Vec::new());
    let buf: &mut [f64] = if R > 0 && R <= MAX_DISPATCH_WIDTH {
        &mut arr[..7 * r]
    } else {
        heap.resize(7 * r, 0.0);
        &mut heap
    };
    let (mean_s, rest) = buf.split_at_mut(r);
    let (m2_s, rest) = rest.split_at_mut(r);
    let (sumsq_s, rest) = rest.split_at_mut(r);
    let (wsx_s, rest) = rest.split_at_mut(r);
    let (wmean_s, rest) = rest.split_at_mut(r);
    let (wm2_s, wsumsq_s) = rest.split_at_mut(r);
    if range.is_empty() {
        return Part {
            n: 0.0,
            mean: vec![0.0; r],
            m2: vec![0.0; r],
            sumsq: vec![0.0; r],
            w: 0.0,
            wmean: vec![0.0; r],
            wm2: vec![0.0; r],
            wsumsq: vec![0.0; r],
        };
    }
    let base = &rows[..r];
    if !W {
        for row in rows.chunks_exact(r) {
            for j in 0..r {
                let x = row[j];
                mean_s[j] += x - base[j];
                sumsq_s[j] += x * x;
            }
        }
        for j in 0..r {
            mean_s[j] = base[j] + mean_s[j] / cn;
        }
        for row in rows.chunks_exact(r) {
            for j in 0..r {
                let d = row[j] - mean_s[j];
                m2_s[j] += d * d;
            }
        }
        let (mean, m2, sumsq) = (mean_s.to_vec(), m2_s.to_vec(), sumsq_s.to_vec());
        return Part { n: cn, w: cn, wmean: mean.clone(), wm2: m2.clone(), wsumsq: sumsq.clone(), mean, m2, sumsq };
    }
    let w = &w.expect("weighted chunk")[range];
    let mut pw = 0.0;
    for (row, &wi) in rows.chunks_exact(r).zip(w) {
        pw += wi;
        for j in 0..r {
            let x = row[j];
            let dx = x - base[j];
            mean_s[j] += dx;
            sumsq_s[j] += x * x;
            wsx_s[j] += wi * dx;
            wsumsq_s[j] += wi * x * x;
        }
    }
    for j in 0..r {
        mean_s[j] = base[j] + mean_s[j] / cn;
        wmean_s[j] = base[j] + wsx_s[j] / pw;
    }
    for (row, &wi) in rows.chunks_exact(r).zip(w) {
        for j in 0..r {
            let d = row[j] - mean_s[j];
            m2_s[j] += d * d;
            let dw = row[j] - wmean_s[j];
            wm2_s[j] += wi * dw * dw;
        }
    }
    Part {
        n: cn,
        mean: mean_s.to_vec(),
        m2: m2_s.to_vec(),
        sumsq: sumsq_s.to_vec(),
        w: pw,
        wmean: wmean_s.to_vec(),
        wm2: wm2_s.to_vec(),
        wsumsq: wsumsq_s.to_vec(),
    }
}

/// Merges one non-empty chunk/part into `acc` using Chan's update.
pub(crate) fn merge_part(acc: &mut Part, p: &Part) {
    if p.n == 0.0 {
        return;
    }
    if acc.n == 0.0 {
        *acc = p.clone();
        return;
    }
    let n = acc.n + p.n;
    let w = acc.w + p.w;
    for j in 0..acc.mean.len() {
        let d = p.mean[j] - acc.mean[j];
        acc.mean[j] += d * p.n / n;
        acc.m2[j] += p.m2[j] + d * d * acc.n * p.n / n;
        acc.sumsq[j] += p.sumsq[j];
        let dw = p.wmean[j] - acc.wmean[j];
        acc.wmean[j] += dw * p.w / w;
        acc.wm2[j] += p.wm2[j] + dw * dw * acc.w * p.w / w;
        acc.wsumsq[j] += p.wsumsq[j];
    }
    acc.n = n;
    acc.w = w;
}

/// Merges raw slice accumulators into `acc_opt`, allocating `Part` at most once per task.
#[allow(clippy::too_many_arguments)]
pub(crate) fn merge_part_slices(
    acc_opt: &mut Option<Part>,
    n: f64,
    mean: &[f64],
    m2: &[f64],
    sumsq: &[f64],
    w: f64,
    wmean: &[f64],
    wm2: &[f64],
    wsumsq: &[f64],
) {
    if n == 0.0 {
        return;
    }
    match acc_opt {
        None => {
            *acc_opt = Some(Part {
                n,
                mean: mean.to_vec(),
                m2: m2.to_vec(),
                sumsq: sumsq.to_vec(),
                w,
                wmean: wmean.to_vec(),
                wm2: wm2.to_vec(),
                wsumsq: wsumsq.to_vec(),
            });
        }
        Some(acc) if acc.n == 0.0 => {
            acc.n = n;
            acc.mean.copy_from_slice(mean);
            acc.m2.copy_from_slice(m2);
            acc.sumsq.copy_from_slice(sumsq);
            acc.w = w;
            acc.wmean.copy_from_slice(wmean);
            acc.wm2.copy_from_slice(wm2);
            acc.wsumsq.copy_from_slice(wsumsq);
        }
        Some(acc) => {
            let n_tot = acc.n + n;
            let w_tot = acc.w + w;
            for j in 0..acc.mean.len() {
                let d = mean[j] - acc.mean[j];
                acc.mean[j] += d * n / n_tot;
                acc.m2[j] += m2[j] + d * d * acc.n * n / n_tot;
                acc.sumsq[j] += sumsq[j];
                let dw = wmean[j] - acc.wmean[j];
                acc.wmean[j] += dw * w / w_tot;
                acc.wm2[j] += wm2[j] + dw * dw * acc.w * w / w_tot;
                acc.wsumsq[j] += wsumsq[j];
            }
            acc.n = n_tot;
            acc.w = w_tot;
        }
    }
}

/// Merges chunk statistics in chunk order (Chan's update).
pub(crate) fn finish_col_stats(parts: Vec<Part>, r: usize) -> ColStats {
    let mut it = parts.into_iter().filter(|p| p.n > 0.0);
    let mut acc = it.next().unwrap_or(Part {
        n: 0.0,
        mean: vec![0.0; r],
        m2: vec![0.0; r],
        sumsq: vec![0.0; r],
        w: 0.0,
        wmean: vec![0.0; r],
        wm2: vec![0.0; r],
        wsumsq: vec![0.0; r],
    });
    for p in it {
        merge_part(&mut acc, &p);
    }
    let sd = acc.m2.iter().map(|m2| (m2 / (acc.n - 1.0)).sqrt().max(1e-3)).collect();
    ColStats { sumsq: acc.sumsq, sd, wmean: acc.wmean, wss: acc.wm2, wss_unc: acc.wsumsq }
}

/// reghdfe `compute_stdevs` for one variable: unweighted sample sd floored at 1e-3.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn sum_and_finite_avx512(x: &[f64]) -> (f64, bool) {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_ptr();
    // SAFETY: AVX-512F+DQ+VL verified by caller; all pointer accesses stay within `0..n`.
    unsafe {
        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();
        let mut nf: __mmask8 = 0;
        let mut i = 0usize;
        while i + 32 <= n {
            let v0 = _mm512_loadu_pd(p.add(i));
            let v1 = _mm512_loadu_pd(p.add(i + 8));
            let v2 = _mm512_loadu_pd(p.add(i + 16));
            let v3 = _mm512_loadu_pd(p.add(i + 24));
            nf |= _mm512_fpclass_pd_mask::<0x99>(v0)
                | _mm512_fpclass_pd_mask::<0x99>(v1)
                | _mm512_fpclass_pd_mask::<0x99>(v2)
                | _mm512_fpclass_pd_mask::<0x99>(v3);
            s0 = _mm512_add_pd(s0, v0);
            s1 = _mm512_add_pd(s1, v1);
            s2 = _mm512_add_pd(s2, v2);
            s3 = _mm512_add_pd(s3, v3);
            i += 32;
        }
        let mut s = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
        while i + 8 <= n {
            let v = _mm512_loadu_pd(p.add(i));
            nf |= _mm512_fpclass_pd_mask::<0x99>(v);
            s = _mm512_add_pd(s, v);
            i += 8;
        }
        let s256 = _mm256_add_pd(_mm512_castpd512_pd256(s), _mm512_extractf64x4_pd::<1>(s));
        let s128 = _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd::<1>(s256));
        let mut total = _mm_cvtsd_f64(s128) + _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
        let mut finite = nf == 0;
        while i < n {
            let v = *p.add(i);
            finite &= v.is_finite();
            total += v;
            i += 1;
        }
        (total, finite)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn m2_avx512(x: &[f64], mean: f64) -> f64 {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_ptr();
    // SAFETY: AVX-512F+DQ+VL+FMA verified by caller; all pointer accesses stay within `0..n`.
    unsafe {
        let vm = _mm512_set1_pd(mean);
        let mut s0 = _mm512_setzero_pd();
        let mut s1 = _mm512_setzero_pd();
        let mut s2 = _mm512_setzero_pd();
        let mut s3 = _mm512_setzero_pd();
        let mut i = 0usize;
        while i + 32 <= n {
            let d0 = _mm512_sub_pd(_mm512_loadu_pd(p.add(i)), vm);
            let d1 = _mm512_sub_pd(_mm512_loadu_pd(p.add(i + 8)), vm);
            let d2 = _mm512_sub_pd(_mm512_loadu_pd(p.add(i + 16)), vm);
            let d3 = _mm512_sub_pd(_mm512_loadu_pd(p.add(i + 24)), vm);
            s0 = _mm512_fmadd_pd(d0, d0, s0);
            s1 = _mm512_fmadd_pd(d1, d1, s1);
            s2 = _mm512_fmadd_pd(d2, d2, s2);
            s3 = _mm512_fmadd_pd(d3, d3, s3);
            i += 32;
        }
        let mut s = _mm512_add_pd(_mm512_add_pd(s0, s1), _mm512_add_pd(s2, s3));
        while i + 8 <= n {
            let d = _mm512_sub_pd(_mm512_loadu_pd(p.add(i)), vm);
            s = _mm512_fmadd_pd(d, d, s);
            i += 8;
        }
        let s256 = _mm256_add_pd(_mm512_castpd512_pd256(s), _mm512_extractf64x4_pd::<1>(s));
        let s128 = _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd::<1>(s256));
        let mut total = _mm_cvtsd_f64(s128) + _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
        while i < n {
            let d = *p.add(i) - mean;
            total += d * d;
            i += 1;
        }
        total
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sum_and_finite_avx2(x: &[f64]) -> (f64, bool) {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_ptr();
    // SAFETY: AVX2+FMA verified by caller; all pointer accesses stay within `0..n`.
    unsafe {
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut s2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= n {
            s0 = _mm256_add_pd(s0, _mm256_loadu_pd(p.add(i)));
            s1 = _mm256_add_pd(s1, _mm256_loadu_pd(p.add(i + 4)));
            s2 = _mm256_add_pd(s2, _mm256_loadu_pd(p.add(i + 8)));
            s3 = _mm256_add_pd(s3, _mm256_loadu_pd(p.add(i + 12)));
            i += 16;
        }
        let mut s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        while i + 4 <= n {
            s = _mm256_add_pd(s, _mm256_loadu_pd(p.add(i)));
            i += 4;
        }
        let s128 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd::<1>(s));
        let mut total = _mm_cvtsd_f64(s128) + _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
        while i < n {
            total += *p.add(i);
            i += 1;
        }
        (total, total.is_finite())
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn m2_avx2(x: &[f64], mean: f64) -> f64 {
    use std::arch::x86_64::*;
    let n = x.len();
    let p = x.as_ptr();
    // SAFETY: AVX2+FMA verified by caller; all pointer accesses stay within `0..n`.
    unsafe {
        let vm = _mm256_set1_pd(mean);
        let mut s0 = _mm256_setzero_pd();
        let mut s1 = _mm256_setzero_pd();
        let mut s2 = _mm256_setzero_pd();
        let mut s3 = _mm256_setzero_pd();
        let mut i = 0usize;
        while i + 16 <= n {
            let d0 = _mm256_sub_pd(_mm256_loadu_pd(p.add(i)), vm);
            let d1 = _mm256_sub_pd(_mm256_loadu_pd(p.add(i + 4)), vm);
            let d2 = _mm256_sub_pd(_mm256_loadu_pd(p.add(i + 8)), vm);
            let d3 = _mm256_sub_pd(_mm256_loadu_pd(p.add(i + 12)), vm);
            s0 = _mm256_fmadd_pd(d0, d0, s0);
            s1 = _mm256_fmadd_pd(d1, d1, s1);
            s2 = _mm256_fmadd_pd(d2, d2, s2);
            s3 = _mm256_fmadd_pd(d3, d3, s3);
            i += 16;
        }
        let mut s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        while i + 4 <= n {
            let d = _mm256_sub_pd(_mm256_loadu_pd(p.add(i)), vm);
            s = _mm256_fmadd_pd(d, d, s);
            i += 4;
        }
        let s128 = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd::<1>(s));
        let mut total = _mm_cvtsd_f64(s128) + _mm_cvtsd_f64(_mm_unpackhi_pd(s128, s128));
        while i < n {
            let d = *p.add(i) - mean;
            total += d * d;
            i += 1;
        }
        total
    }
}

pub(crate) fn stdev_and_finite(x: &[f64]) -> (f64, bool) {
    let n = x.len() as f64;
    #[cfg(target_arch = "x86_64")]
    {
        if crate::par::has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support.
            let (sum, finite) = unsafe { sum_and_finite_avx512(x) };
            let mean = sum / n;
            let m2 = unsafe { m2_avx512(x, mean) };
            return ((m2 / (n - 1.0)).sqrt().max(1e-3), finite);
        }
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA support.
            let (sum, finite) = unsafe { sum_and_finite_avx2(x) };
            let mean = sum / n;
            let m2 = unsafe { m2_avx2(x, mean) };
            return ((m2 / (n - 1.0)).sqrt().max(1e-3), finite && m2.is_finite());
        }
    }
    let mut finite = true;
    let mut sum = 0.0f64;
    for &v in x {
        finite &= v.is_finite();
        sum += v;
    }
    let mean = sum / n;
    let m2: f64 = x.iter().map(|v| (v - mean) * (v - mean)).sum();
    ((m2 / (n - 1.0)).sqrt().max(1e-3), finite)
}

/// Pass B: weighted Gram G = sum w_i z_i z_i^T (r x r) and unweighted sum z^2 per column.
pub(crate) fn gram(rows: &[f64], r: usize, w: Option<&[f64]>, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len().checked_div(r).unwrap_or(0);
    let acc = par::sum_chunks(pool, n, CHUNK, r * r + r, |range, acc| dispatch_width!(r, w.is_some(), gram_chunk(rows, r, w, range, acc)));
    let mut g = acc[..r * r].to_vec();
    for a in 0..r {
        for b in 0..a {
            g[a * r + b] = g[b * r + a];
        }
    }
    (g, acc[r * r..].to_vec())
}

/// Pass B over one chunk (upper triangle of G, then sum z^2).
fn gram_chunk<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>, acc: &mut [f64]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
        unsafe { gram_chunk_avx2::<R, W>(rows, r, w, range, acc) };
        return;
    }
    gram_chunk_inner::<R, W>(rows, r, w, range, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gram_chunk_avx2<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>, acc: &mut [f64]) {
    gram_chunk_inner::<R, W>(rows, r, w, range, acc);
}

#[inline(always)]
fn gram_chunk_inner<const R: usize, const W: bool>(rows: &[f64], r: usize, w: Option<&[f64]>, range: std::ops::Range<usize>, acc: &mut [f64]) {
    let r = width::<R>(r);
    // Accumulate in a local array for const widths (registers), then add to the zeroed `acc`.
    const BUF_CAP: usize = MAX_DISPATCH_WIDTH * MAX_DISPATCH_WIDTH + MAX_DISPATCH_WIDTH;
    let mut arr = [0.0f64; BUF_CAP];
    let local = R > 0 && R <= MAX_DISPATCH_WIDTH;
    let buf: &mut [f64] = if local { &mut arr[..r * r + r] } else { &mut acc[..r * r + r] };
    let (g, ss) = buf.split_at_mut(r * r);
    let w = if W { &w.expect("weighted chunk")[range.clone()] } else { &[][..] };
    for (i, row) in rows[range.start * r..range.end * r].chunks_exact(r).enumerate() {
        let wi = if W { w[i] } else { 1.0 };
        for a in 0..r {
            let za = row[a];
            ss[a] += za * za;
            let wa = if W { wi * za } else { za };
            let grow = &mut g[a * r..(a + 1) * r];
            for b in a..r {
                grow[b] += wa * row[b];
            }
        }
    }
    if local {
        for (a, v) in acc.iter_mut().zip(&arr[..r * r + r]) {
            *a += v;
        }
    }
}

/// reghdfe fit statistics (`reghdfe_solve_ols`, "Results" block).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FitStats {
    pub r2: f64,
    pub r2_a: f64,
    pub r2_within: f64,
    pub r2_a_within: f64,
    pub rmse: f64,
    pub ll: f64,
    pub ll_0: f64,
    pub mss: f64,
}

/// `n` = N (sum fw for fweights), `used_df_r` = N - df_a - df_m - df_a_nested.
pub(crate) fn fit_stats(n: f64, rss: f64, tss: f64, tss_within: f64, used_df_r: f64, rank: f64, has_intercept: bool) -> FitStats {
    let ln2pi = (2.0 * std::f64::consts::PI).ln();
    let hi = if has_intercept { 1.0 } else { 0.0 };
    FitStats {
        r2: 1.0 - rss / tss,
        r2_a: 1.0 - (rss / used_df_r) / (tss / (n - hi)),
        r2_within: 1.0 - rss / tss_within,
        r2_a_within: 1.0 - (rss / used_df_r) / (tss_within / (used_df_r + rank)),
        rmse: if used_df_r != 0.0 { (rss / used_df_r).sqrt() } else { rss.sqrt() },
        ll: -0.5 * n * (1.0 + ln2pi + (rss / n).ln()),
        ll_0: -0.5 * n * (1.0 + ln2pi + (tss_within / n).ln()),
        mss: tss - rss,
    }
}
