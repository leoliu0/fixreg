//! Direct banded + border `L D L^T` factorization for nearly-banded large FE blocks
//! (half-bandwidth `<= 36`, vertex cover of outlier edges `<= 32`), bypassing CSR construction,
//! AMD ordering, symbolic fill counts, and generic sparse Cholesky.

use faer::Mat;
use rayon::prelude::*;

use crate::error::RfError;
use crate::operator::BandBlockRaw;
#[cfg(target_arch = "x86_64")]
use crate::par::{loadu_pd256, storeu_pd256, Align32};
use crate::par::{assume_init, has_avx2_fma, has_avx512, recycle_f64, take_f64_uninit, Pool};
use crate::precond::dense::{GROUND, PIVOT_TOL};

pub const MAX_BW: usize = 36;
pub const MAX_BORDER: usize = 32;

/// Exact banded + border `L D L^T` factor (`A_scaled = D_s A D_s = L D L^T`).
///
/// Vertices are partitioned into interior indices `0..nb` (preserving relative order of
/// non-border vertices so interior half-bandwidth `eff_bw <= raw_bw <= 36`) followed by a
/// deterministic vertex cover `nb..nb + border` (`border <= 32`) covering all outlier edges
/// with original distance `> raw_bw`.
pub struct BandBorderChol {
    n: usize,
    raw_bw: usize,
    eff_bw: usize,
    nb: usize,
    p: usize,
    orig_to_new: Vec<u32>,
    new_to_orig: Vec<u32>,
    scale: Vec<f64>,
    inv_d: Vec<f64>,
    l_band: Vec<f64>,
    l_bi: Vec<f64>,
    s_bb: Vec<f64>,
    has_border: Vec<u8>,
    work_diag: Vec<f64>,
}

impl BandBorderChol {
    #[inline]
    pub fn n(&self) -> usize {
        self.n
    }

    #[inline]
    pub fn raw_bw(&self) -> usize {
        self.raw_bw
    }

    #[inline]
    pub fn eff_bw(&self) -> usize {
        self.eff_bw
    }

    #[inline]
    pub fn nb(&self) -> usize {
        self.nb
    }

    #[inline]
    pub fn border(&self) -> usize {
        self.p
    }

    /// Number of stored scalar factor entries (`diag + l_band + l_bi + s_bb` upper).
    #[inline]
    pub fn len_val(&self) -> usize {
        self.n + self.nb * self.eff_bw + self.nb * self.p + (self.p * (self.p + 1)) / 2
    }

    /// Approximate factorization FLOP count for cost-model accounting.
    #[inline]
    pub fn flops(&self) -> f64 {
        let m = self.eff_bw as f64;
        let pf = self.p as f64;
        (self.nb as f64) * (m * m + 2.0 * m * pf + pf * pf) + pf * pf * pf / 3.0
    }

    /// Attempts to build and factor `raw` into a [`BandBorderChol`].
    /// Returns `Ok(None)` when `raw.n == 0`, `raw.bw > 36`, `border > 32`, or `nb == 0`.
    pub fn try_from_band_raw(raw: &BandBlockRaw) -> Result<Option<Self>, RfError> {
        let n = raw.n;
        if n == 0 || raw.bw == 0 || raw.bw > MAX_BW {
            return Ok(None);
        }

        let mut out_edges: Vec<(u32, u32)> = Vec::new();
        if !raw.out_off.is_empty() {
            for lo in 0..n {
                let o0 = raw.out_off[lo] as usize;
                let ol = raw.out_lens[lo] as usize;
                for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                    if v != 0.0 && (lo as u32) < hi && (hi as usize) < n {
                        out_edges.push((lo as u32, hi));
                    }
                }
            }
        }

        let mut in_border = vec![false; n];
        let mut p = 0usize;
        if !out_edges.is_empty() {
            let mut deg = vec![0u32; n];
            let mut touched: Vec<u32> = Vec::new();
            loop {
                touched.clear();
                let mut uncov = 0usize;
                for &(lo, hi) in &out_edges {
                    if !in_border[lo as usize] && !in_border[hi as usize] {
                        uncov += 1;
                        if deg[lo as usize] == 0 {
                            touched.push(lo);
                        }
                        deg[lo as usize] += 1;
                        if deg[hi as usize] == 0 {
                            touched.push(hi);
                        }
                        deg[hi as usize] += 1;
                    }
                }
                if uncov == 0 {
                    break;
                }
                if p >= MAX_BORDER {
                    return Ok(None);
                }
                let mut best_v = touched[0];
                let mut best_d = deg[best_v as usize];
                for &v in &touched[1..] {
                    let d = deg[v as usize];
                    if d > best_d || (d == best_d && v < best_v) {
                        best_v = v;
                        best_d = d;
                    }
                }
                for &v in &touched {
                    deg[v as usize] = 0;
                }
                in_border[best_v as usize] = true;
                p += 1;
            }
        }

        let nb = n - p;
        if nb == 0 {
            return Ok(None);
        }

        let mut orig_to_new = vec![0u32; n];
        let mut new_to_orig = vec![0u32; n];
        let mut ci = 0usize;
        let mut cb = nb;
        for orig in 0..n {
            if in_border[orig] {
                orig_to_new[orig] = cb as u32;
                new_to_orig[cb] = orig as u32;
                cb += 1;
            } else {
                orig_to_new[orig] = ci as u32;
                new_to_orig[ci] = orig as u32;
                ci += 1;
            }
        }

        let mut max_diff = 1usize;
        for lo in 0..n {
            if in_border[lo] {
                continue;
            }
            let n_lo = orig_to_new[lo] as usize;
            let max_d = (n - 1 - lo).min(raw.bw);
            let row_band = &raw.band[lo * raw.bw..lo * raw.bw + max_d];
            for (d, &v) in row_band.iter().enumerate() {
                if v != 0.0 {
                    let hi = lo + 1 + d;
                    if !in_border[hi] {
                        let diff = orig_to_new[hi] as usize - n_lo;
                        if diff > max_diff {
                            max_diff = diff;
                        }
                    }
                }
            }
        }
        if max_diff > MAX_BW {
            return Ok(None);
        }
        let eff_bw = max_diff;

        let mut chol = Self {
            n,
            raw_bw: raw.bw,
            eff_bw,
            nb,
            p,
            orig_to_new,
            new_to_orig,
            scale: vec![0.0; n],
            inv_d: vec![0.0; n],
            l_band: vec![0.0; nb * eff_bw],
            l_bi: vec![0.0; nb * p],
            s_bb: vec![0.0; p * p],
            has_border: vec![0u8; nb],
            work_diag: vec![0.0; n],
        };
        if !chol.scatter_and_factor(raw) {
            return Ok(None);
        }
        Ok(Some(chol))
    }

    /// Re-factors in place for updated weights on a compatible pattern.
    /// Returns `Ok(false)` when `raw.n != self.n` or an interior edge exceeds `(eff_bw, border)`.
    pub fn refactor_from_band_raw(&mut self, raw: &BandBlockRaw) -> Result<bool, RfError> {
        if raw.n != self.n {
            return Ok(false);
        }
        Ok(self.scatter_and_factor(raw))
    }

    #[inline(always)]
    fn scatter_edge(&mut self, a: usize, b: usize, vs: f64) -> bool {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        if hi < self.nb {
            let diff = hi - lo;
            if diff == 0 || diff > self.eff_bw {
                return false;
            }
            self.l_band[lo * self.eff_bw + diff - 1] += vs;
        } else if lo < self.nb {
            let bi = hi - self.nb;
            self.l_bi[lo * self.p + bi] += vs;
            self.has_border[lo] = 1;
        } else {
            let b1 = lo - self.nb;
            let b2 = hi - self.nb;
            self.s_bb[b1 * self.p + b2] += vs;
        }
        true
    }

    fn scatter_and_factor(&mut self, raw: &BandBlockRaw) -> bool {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            return unsafe { self.scatter_and_factor_avx2(raw) };
        }
        self.scatter_and_factor_scalar(raw)
    }

    fn scatter_and_factor_scalar(&mut self, raw: &BandBlockRaw) -> bool {
        let n = self.n;
        for i in 0..n {
            let d = raw.diag[self.new_to_orig[i] as usize];
            if d > 0.0 && d.is_finite() {
                self.scale[i] = 1.0 / d.sqrt();
                self.work_diag[i] = 1.0;
            } else {
                self.scale[i] = 1.0;
                self.work_diag[i] = 0.0;
            }
        }
        self.l_band.fill(0.0);
        self.l_bi.fill(0.0);
        self.s_bb.fill(0.0);
        self.has_border.fill(0);

        let raw_bw = raw.bw;
        let has_out = !raw.out_off.is_empty();
        for lo in 0..n {
            let n_lo = self.orig_to_new[lo] as usize;
            let s_lo = self.scale[n_lo];
            let max_d = (n - 1 - lo).min(raw_bw);
            let row_band = &raw.band[lo * raw_bw..lo * raw_bw + max_d];
            for (d, &v) in row_band.iter().enumerate() {
                if v == 0.0 {
                    continue;
                }
                let hi = lo + 1 + d;
                let n_hi = self.orig_to_new[hi] as usize;
                let vs = v * s_lo * self.scale[n_hi];
                if !self.scatter_edge(n_lo, n_hi, vs) {
                    return false;
                }
            }
            if has_out {
                let o0 = raw.out_off[lo] as usize;
                let ol = raw.out_lens[lo] as usize;
                for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                    if v == 0.0 {
                        continue;
                    }
                    let hiu = hi as usize;
                    if hiu >= n {
                        return false;
                    }
                    let n_hi = self.orig_to_new[hiu] as usize;
                    let vs = v * s_lo * self.scale[n_hi];
                    if !self.scatter_edge(n_lo, n_hi, vs) {
                        return false;
                    }
                }
            }
        }

        for b in 0..self.p {
            self.s_bb[b * self.p + b] = self.work_diag[self.nb + b];
        }

        self.factor_in_place_scalar();
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn scatter_and_factor_avx2(&mut self, raw: &BandBlockRaw) -> bool {
        use std::arch::x86_64::*;

        let n = self.n;
        let nb = self.nb;
        let eff_bw = self.eff_bw;
        let p = self.p;
        let raw_bw = raw.bw;
        assert!(
            n >= nb + p
                && self.new_to_orig.len() == n
                && self.orig_to_new.len() == n
                && self.scale.len() == n
                && self.work_diag.len() == n
                && raw.diag.len() >= n
                && raw.band.len() >= n * raw_bw
                && self.l_band.len() == nb * eff_bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
        );

        let n2o_p = self.new_to_orig.as_ptr();
        let o2n_p = self.orig_to_new.as_ptr();
        let scale_p = self.scale.as_mut_ptr();
        let wd_p = self.work_diag.as_mut_ptr();
        let rdiag_p = raw.diag.as_ptr();
        // SAFETY: exact `n` lengths asserted above.
        unsafe {
            let vzero = _mm256_setzero_pd();
            let vone = _mm256_set1_pd(1.0);
            let vinf = _mm256_set1_pd(f64::INFINITY);
            let mut i = 0usize;
            while i + 4 <= n {
                let d0 = *rdiag_p.add(*n2o_p.add(i) as usize);
                let d1 = *rdiag_p.add(*n2o_p.add(i + 1) as usize);
                let d2 = *rdiag_p.add(*n2o_p.add(i + 2) as usize);
                let d3 = *rdiag_p.add(*n2o_p.add(i + 3) as usize);
                let vd = _mm256_set_pd(d3, d2, d1, d0);
                let ok = _mm256_and_pd(_mm256_cmp_pd::<_CMP_GT_OQ>(vd, vzero), _mm256_cmp_pd::<_CMP_LT_OQ>(vd, vinf));
                if _mm256_movemask_pd(ok) == 0xF {
                    storeu_pd256(scale_p.add(i), _mm256_div_pd(vone, _mm256_sqrt_pd(vd)));
                    storeu_pd256(wd_p.add(i), vone);
                } else {
                    for k in 0..4usize {
                        let d = *rdiag_p.add(*n2o_p.add(i + k) as usize);
                        if d > 0.0 && d.is_finite() {
                            *scale_p.add(i + k) = 1.0 / d.sqrt();
                            *wd_p.add(i + k) = 1.0;
                        } else {
                            *scale_p.add(i + k) = 1.0;
                            *wd_p.add(i + k) = 0.0;
                        }
                    }
                }
                i += 4;
            }
            while i < n {
                let d = *rdiag_p.add(*n2o_p.add(i) as usize);
                if d > 0.0 && d.is_finite() {
                    *scale_p.add(i) = 1.0 / d.sqrt();
                    *wd_p.add(i) = 1.0;
                } else {
                    *scale_p.add(i) = 1.0;
                    *wd_p.add(i) = 0.0;
                }
                i += 1;
            }
        }
        self.l_bi.fill(0.0);
        self.s_bb.fill(0.0);
        self.has_border.fill(0);

        let l_band_p = self.l_band.as_mut_ptr();
        let l_bi_p = self.l_bi.as_mut_ptr();
        let s_bb_p = self.s_bb.as_mut_ptr();
        let hb_p = self.has_border.as_mut_ptr();
        let rband_p = raw.band.as_ptr();
        let has_out = !raw.out_off.is_empty();
        if has_out {
            assert!(raw.out_off.len() >= n && raw.out_lens.len() >= n);
        }

        // SAFETY: all slices bounded above; zero-check via `_CMP_NEQ_UQ` preserves IEEE `v != 0.0` (including NaN).
        // Because `orig_to_new` is strictly increasing on interior vertices `0..nb`, every interior row `n_lo`
        // is initialized/overwritten at `lo` before any `+=` from `out_pairs` (same row or earlier rows) touches it.
        unsafe {
            let zero = _mm256_setzero_pd();
            let scatter = |a: usize, b: usize, vs: f64| -> bool {
                let (lo, hi) = if a < b { (a, b) } else { (b, a) };
                if hi < nb {
                    let diff = hi - lo;
                    if diff == 0 || diff > eff_bw {
                        return false;
                    }
                    *l_band_p.add(lo * eff_bw + diff - 1) += vs;
                } else if lo < nb {
                    let bi = hi - nb;
                    *l_bi_p.add(lo * p + bi) += vs;
                    *hb_p.add(lo) = 1;
                } else {
                    let b1 = lo - nb;
                    let b2 = hi - nb;
                    *s_bb_p.add(b1 * p + b2) += vs;
                }
                true
            };
            for lo in 0..n {
                let n_lo = *o2n_p.add(lo) as usize;
                let s_lo = *scale_p.add(n_lo);
                let row_p = rband_p.add(lo * raw_bw);
                if eff_bw <= raw_bw
                    && n_lo + raw_bw < nb
                    && lo + raw_bw < n
                    && *o2n_p.add(lo + raw_bw) as usize == n_lo + raw_bw
                {
                    let dst_p = l_band_p.add(n_lo * eff_bw);
                    let sc_p = scale_p.add(n_lo + 1);
                    let vs_lo = _mm256_set1_pd(s_lo);
                    if eff_bw == 9 {
                        let v0 = loadu_pd256(row_p);
                        let sc0 = loadu_pd256(sc_p);
                        storeu_pd256(dst_p, _mm256_mul_pd(_mm256_mul_pd(v0, vs_lo), sc0));
                        let v1 = loadu_pd256(row_p.add(4));
                        let sc1 = loadu_pd256(sc_p.add(4));
                        storeu_pd256(dst_p.add(4), _mm256_mul_pd(_mm256_mul_pd(v1, vs_lo), sc1));
                        *dst_p.add(8) = (*row_p.add(8) * s_lo) * *sc_p.add(8);
                    } else {
                        let mut d = 0usize;
                        while d + 4 <= eff_bw {
                            let v = loadu_pd256(row_p.add(d));
                            let sc = loadu_pd256(sc_p.add(d));
                            storeu_pd256(dst_p.add(d), _mm256_mul_pd(_mm256_mul_pd(v, vs_lo), sc));
                            d += 4;
                        }
                        if d + 2 <= eff_bw {
                            let v = _mm_loadu_pd(row_p.add(d));
                            let sc = _mm_loadu_pd(sc_p.add(d));
                            _mm_storeu_pd(dst_p.add(d), _mm_mul_pd(_mm_mul_pd(v, _mm256_castpd256_pd128(vs_lo)), sc));
                            d += 2;
                        }
                        if d < eff_bw {
                            *dst_p.add(d) = (*row_p.add(d) * s_lo) * *sc_p.add(d);
                        }
                    }
                    for d in eff_bw..raw_bw {
                        if *row_p.add(d) != 0.0 {
                            return false;
                        }
                    }
                } else {
                    if n_lo < nb {
                        std::ptr::write_bytes(l_band_p.add(n_lo * eff_bw), 0, eff_bw);
                    }
                    let max_d = (n - 1 - lo).min(raw_bw);
                    let mut d = 0usize;
                    while d + 4 <= max_d {
                        let v = loadu_pd256(row_p.add(d));
                        let mut m = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_UQ>(v, zero)) as u32;
                        while m != 0 {
                            let bit = m.trailing_zeros() as usize;
                            m &= m - 1;
                            let dd = d + bit;
                            let vs = *row_p.add(dd);
                            let hi = lo + 1 + dd;
                            let n_hi = *o2n_p.add(hi) as usize;
                            let scaled = vs * s_lo * *scale_p.add(n_hi);
                            if !scatter(n_lo, n_hi, scaled) {
                                return false;
                            }
                        }
                        d += 4;
                    }
                    while d < max_d {
                        let v = *row_p.add(d);
                        if v != 0.0 {
                            let hi = lo + 1 + d;
                            let n_hi = *o2n_p.add(hi) as usize;
                            let scaled = v * s_lo * *scale_p.add(n_hi);
                            if !scatter(n_lo, n_hi, scaled) {
                                return false;
                            }
                        }
                        d += 1;
                    }
                }
                if has_out {
                    let o0 = raw.out_off[lo] as usize;
                    let ol = raw.out_lens[lo] as usize;
                    for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                        if v == 0.0 {
                            continue;
                        }
                        let hiu = hi as usize;
                        if hiu >= n {
                            return false;
                        }
                        let n_hi = *o2n_p.add(hiu) as usize;
                        let scaled = v * s_lo * *scale_p.add(n_hi);
                        if !scatter(n_lo, n_hi, scaled) {
                            return false;
                        }
                    }
                }
            }
            for b in 0..p {
                *s_bb_p.add(b * p + b) = *wd_p.add(nb + b);
            }
        }

        // SAFETY: `has_avx2_fma()` checked by caller.
        unsafe { self.factor_in_place_avx2() };
        true
    }

    fn factor_in_place_scalar(&mut self) {
        let (nb, bw, p) = (self.nb, self.eff_bw, self.p);
        let mut f_buf = [0.0f64; MAX_BW];
        let mut b_buf = [0.0f64; MAX_BORDER];

        for j in 0..nb {
            let dj = self.work_diag[j];
            let m_j = bw.min(nb - 1 - j);
            let row_j = j * bw;
            let hb = p > 0 && self.has_border[j] != 0;
            if !dj.is_finite() || dj <= PIVOT_TOL {
                self.inv_d[j] = 1.0 / GROUND;
                self.l_band[row_j..row_j + m_j].fill(0.0);
                if hb {
                    self.l_bi[j * p..(j + 1) * p].fill(0.0);
                    self.has_border[j] = 0;
                }
                continue;
            }
            let inv = 1.0 / dj;
            self.inv_d[j] = inv;
            for t in 0..m_j {
                let fv = self.l_band[row_j + t];
                f_buf[t] = fv;
                self.l_band[row_j + t] = fv * inv;
            }
            for t in 0..m_j {
                let fv = f_buf[t];
                if fv == 0.0 {
                    continue;
                }
                let ut = self.l_band[row_j + t];
                let k = j + 1 + t;
                self.work_diag[k] -= fv * ut;
                let rem = m_j - 1 - t;
                let k_off = k * bw;
                for r in 0..rem {
                    self.l_band[k_off + r] -= ut * f_buf[t + 1 + r];
                }
            }
            if hb {
                let bi_off = j * p;
                for b in 0..p {
                    let fb = self.l_bi[bi_off + b];
                    b_buf[b] = fb;
                    self.l_bi[bi_off + b] = fb * inv;
                }
                for t in 0..m_j {
                    let ut = self.l_band[row_j + t];
                    if ut != 0.0 {
                        let k = j + 1 + t;
                        self.has_border[k] = 1;
                        let k_off = k * p;
                        for b in 0..p {
                            self.l_bi[k_off + b] -= ut * b_buf[b];
                        }
                    }
                }
                for b1 in 0..p {
                    let wb1 = self.l_bi[bi_off + b1];
                    if wb1 != 0.0 {
                        let s_off = b1 * p;
                        for b2 in b1..p {
                            self.s_bb[s_off + b2] -= wb1 * b_buf[b2];
                        }
                    }
                }
            }
        }

        for b1 in 0..p {
            let db = self.s_bb[b1 * p + b1];
            if !db.is_finite() || db <= PIVOT_TOL {
                self.inv_d[nb + b1] = 1.0 / GROUND;
                self.s_bb[b1 * p + b1 + 1..(b1 + 1) * p].fill(0.0);
                continue;
            }
            let inv = 1.0 / db;
            self.inv_d[nb + b1] = inv;
            for b2 in b1 + 1..p {
                let f = self.s_bb[b1 * p + b2];
                b_buf[b2] = f;
                self.s_bb[b1 * p + b2] = f * inv;
            }
            for b2 in b1 + 1..p {
                let u = self.s_bb[b1 * p + b2];
                if u != 0.0 {
                    let s_off = b2 * p;
                    for b3 in b2..p {
                        self.s_bb[s_off + b3] -= u * b_buf[b3];
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    unsafe fn elim_lbi_bw9_4cols_avx2(
        j_start: usize,
        nb: usize,
        l_band_p: *const f64,
        inv_d_p: *const f64,
        l_bi_p: *mut f64,
        col_off: usize,
    ) {
        use std::arch::x86_64::*;

        // Decoupled 4-column sliding-window forward solve `L_band * (D_band * U_bi) = A_bi`
        // for `bw == 9, p == 8`: holds 9 active rows in YMM registers (`w0..w8`, 12 live YMMs total -> 0 spills)
        // reducing `l_bi` traffic by 9x compared to updating `l_bi[j+1..j+10]` in memory per row.
        // SAFETY: caller guarantees `nb >= 10`, `j_start < nb - 9`, `col_off <= 4`, and exact buffer sizes.
        unsafe {
            let base = l_bi_p.add(col_off);
            let mut w0 = loadu_pd256(base.add(j_start * 8));
            let mut w1 = loadu_pd256(base.add((j_start + 1) * 8));
            let mut w2 = loadu_pd256(base.add((j_start + 2) * 8));
            let mut w3 = loadu_pd256(base.add((j_start + 3) * 8));
            let mut w4 = loadu_pd256(base.add((j_start + 4) * 8));
            let mut w5 = loadu_pd256(base.add((j_start + 5) * 8));
            let mut w6 = loadu_pd256(base.add((j_start + 6) * 8));
            let mut w7 = loadu_pd256(base.add((j_start + 7) * 8));
            let mut w8 = loadu_pd256(base.add((j_start + 8) * 8));
            let lim = nb - 9;
            for j in j_start..lim {
                let bj = w0;
                let vinv = _mm256_broadcast_sd(&*inv_d_p.add(j));
                storeu_pd256(base.add(j * 8), _mm256_mul_pd(bj, vinv));
                let w_next = loadu_pd256(base.add((j + 9) * 8));
                let row_p = l_band_p.add(j * 9);
                w0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p), bj, w1);
                w1 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(1)), bj, w2);
                w2 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(2)), bj, w3);
                w3 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(3)), bj, w4);
                w4 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(4)), bj, w5);
                w5 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(5)), bj, w6);
                w6 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(6)), bj, w7);
                w7 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(7)), bj, w8);
                w8 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(8)), bj, w_next);
            }
            storeu_pd256(base.add(lim * 8), w0);
            storeu_pd256(base.add((lim + 1) * 8), w1);
            storeu_pd256(base.add((lim + 2) * 8), w2);
            storeu_pd256(base.add((lim + 3) * 8), w3);
            storeu_pd256(base.add((lim + 4) * 8), w4);
            storeu_pd256(base.add((lim + 5) * 8), w5);
            storeu_pd256(base.add((lim + 6) * 8), w6);
            storeu_pd256(base.add((lim + 7) * 8), w7);
            storeu_pd256(base.add((lim + 8) * 8), w8);
            for j in lim..nb {
                let bj = loadu_pd256(base.add(j * 8));
                let vinv = _mm256_broadcast_sd(&*inv_d_p.add(j));
                storeu_pd256(base.add(j * 8), _mm256_mul_pd(bj, vinv));
                let m_j = nb - 1 - j;
                let row_p = l_band_p.add(j * 9);
                for t in 0..m_j {
                    let kp = base.add((j + 1 + t) * 8);
                    storeu_pd256(kp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), bj, loadu_pd256(kp)));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    unsafe fn syrk_sbb_p8_avx2(nb: usize, l_bi_p: *const f64, wd_p: *const f64, hb_p: *const u8, s_bb_p: *mut f64) {
        use std::arch::x86_64::*;

        // Decoupled 12-YMM register-resident 8x8 upper-triangular Schur complement update:
        // `s_bb[b1, b2] -= sum_{j: hb[j]!=0} u_bi[j, b1] * (u_bi[j, b2] * dj)`.
        // 12 YMM accumulators + 3 scratch YMMs = 15 YMMs -> zero register spills on Zen 3.
        unsafe {
            let mut s0_lo = loadu_pd256(s_bb_p);
            let mut s0_hi = loadu_pd256(s_bb_p.add(4));
            let mut s1_lo = loadu_pd256(s_bb_p.add(8));
            let mut s1_hi = loadu_pd256(s_bb_p.add(12));
            let mut s2_lo = loadu_pd256(s_bb_p.add(16));
            let mut s2_hi = loadu_pd256(s_bb_p.add(20));
            let mut s3_lo = loadu_pd256(s_bb_p.add(24));
            let mut s3_hi = loadu_pd256(s_bb_p.add(28));
            let mut s4_hi = loadu_pd256(s_bb_p.add(36));
            let mut s5_hi = loadu_pd256(s_bb_p.add(44));
            let mut s6_hi = loadu_pd256(s_bb_p.add(52));
            let mut s7_hi = loadu_pd256(s_bb_p.add(60));

            for j in 0..nb {
                if *hb_p.add(j) == 0 {
                    continue;
                }
                let bi_p = l_bi_p.add(j * 8);
                let vdj = _mm256_broadcast_sd(&*wd_p.add(j));
                let f03 = _mm256_mul_pd(loadu_pd256(bi_p), vdj);
                let f47 = _mm256_mul_pd(loadu_pd256(bi_p.add(4)), vdj);

                let u0 = _mm256_broadcast_sd(&*bi_p);
                s0_lo = _mm256_fnmadd_pd(u0, f03, s0_lo);
                s0_hi = _mm256_fnmadd_pd(u0, f47, s0_hi);

                let u1 = _mm256_broadcast_sd(&*bi_p.add(1));
                s1_lo = _mm256_fnmadd_pd(u1, f03, s1_lo);
                s1_hi = _mm256_fnmadd_pd(u1, f47, s1_hi);

                let u2 = _mm256_broadcast_sd(&*bi_p.add(2));
                s2_lo = _mm256_fnmadd_pd(u2, f03, s2_lo);
                s2_hi = _mm256_fnmadd_pd(u2, f47, s2_hi);

                let u3 = _mm256_broadcast_sd(&*bi_p.add(3));
                s3_lo = _mm256_fnmadd_pd(u3, f03, s3_lo);
                s3_hi = _mm256_fnmadd_pd(u3, f47, s3_hi);

                s4_hi = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*bi_p.add(4)), f47, s4_hi);
                s5_hi = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*bi_p.add(5)), f47, s5_hi);
                s6_hi = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*bi_p.add(6)), f47, s6_hi);
                s7_hi = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*bi_p.add(7)), f47, s7_hi);
            }

            let mut tmp = Align32([0.0f64; 64]);
            let tp = tmp.0.as_mut_ptr();
            _mm256_store_pd(tp, s0_lo);
            _mm256_store_pd(tp.add(4), s0_hi);
            _mm256_store_pd(tp.add(8), s1_lo);
            _mm256_store_pd(tp.add(12), s1_hi);
            _mm256_store_pd(tp.add(16), s2_lo);
            _mm256_store_pd(tp.add(20), s2_hi);
            _mm256_store_pd(tp.add(24), s3_lo);
            _mm256_store_pd(tp.add(28), s3_hi);
            _mm256_store_pd(tp.add(36), s4_hi);
            _mm256_store_pd(tp.add(44), s5_hi);
            _mm256_store_pd(tp.add(52), s6_hi);
            _mm256_store_pd(tp.add(60), s7_hi);
            for b1 in 0..8usize {
                for b2 in b1..8usize {
                    *s_bb_p.add(b1 * 8 + b2) = *tp.add(b1 * 8 + b2);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn factor_in_place_avx2(&mut self) {
        use std::arch::x86_64::*;

        let (nb, bw, p) = (self.nb, self.eff_bw, self.p);
        assert!(
            bw <= MAX_BW
                && p <= MAX_BORDER
                && self.n >= nb + p
                && self.work_diag.len() == self.n
                && self.inv_d.len() == self.n
                && self.l_band.len() == nb * bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
        );
        let mut f_buf = Align32([0.0f64; MAX_BW]);
        let mut b_buf = Align32([0.0f64; MAX_BORDER]);
        let f_p = f_buf.0.as_mut_ptr();
        let b_p = b_buf.0.as_mut_ptr();
        let wd_p = self.work_diag.as_mut_ptr();
        let inv_d_p = self.inv_d.as_mut_ptr();
        let l_band_p = self.l_band.as_mut_ptr();
        let l_bi_p = self.l_bi.as_mut_ptr();
        let s_bb_p = self.s_bb.as_mut_ptr();
        let hb_p = self.has_border.as_mut_ptr();

        // SAFETY: exact buffer bounds verified by `assert!` above.
        unsafe {
            if bw == 9 && p == 8 {
                let nb_main = nb.saturating_sub(9);
                let mut any_singular = false;
                for j in 0..nb_main {
                    let dj = *wd_p.add(j);
                    let row_p = l_band_p.add(j * 9);
                    if !dj.is_finite() || dj <= PIVOT_TOL {
                        any_singular = true;
                        *inv_d_p.add(j) = 1.0 / GROUND;
                        std::ptr::write_bytes(row_p, 0, 9);
                        continue;
                    }
                    let inv = 1.0 / dj;
                    *inv_d_p.add(j) = inv;
                    let vinv = _mm256_set1_pd(inv);

                    let f03 = loadu_pd256(row_p);
                    let f47 = loadu_pd256(row_p.add(4));
                    let f8 = *row_p.add(8);
                    let u03 = _mm256_mul_pd(f03, vinv);
                    let u47 = _mm256_mul_pd(f47, vinv);
                    let u8 = f8 * inv;
                    storeu_pd256(row_p, u03);
                    storeu_pd256(row_p.add(4), u47);
                    *row_p.add(8) = u8;

                    let wj1 = wd_p.add(j + 1);
                    storeu_pd256(wj1, _mm256_fnmadd_pd(u03, f03, loadu_pd256(wj1)));
                    storeu_pd256(wj1.add(4), _mm256_fnmadd_pd(u47, f47, loadu_pd256(wj1.add(4))));
                    *wj1.add(8) = u8.mul_add(-f8, *wj1.add(8));

                    let f25 = _mm256_permute2f128_pd::<0x21>(f03, f47);
                    let f67_128 = _mm256_extractf128_pd::<1>(f47);
                    let f67_8z = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(f67_128), _mm_set_sd(f8));
                    let f14 = _mm256_shuffle_pd::<0x5>(f03, f25);
                    let f58 = _mm256_shuffle_pd::<0x5>(f47, f67_8z);
                    let f36 = _mm256_shuffle_pd::<0x5>(f25, f47);
                    let f78_128 = _mm256_extractf128_pd::<1>(f58);

                    let u01 = _mm256_castpd256_pd128(u03);
                    let u23 = _mm256_extractf128_pd::<1>(u03);
                    let u45 = _mm256_castpd256_pd128(u47);
                    let u67 = _mm256_extractf128_pd::<1>(u47);

                    let k1 = row_p.add(9);
                    let vu0 = _mm256_broadcastsd_pd(u01);
                    storeu_pd256(k1, _mm256_fnmadd_pd(vu0, f14, loadu_pd256(k1)));
                    storeu_pd256(k1.add(4), _mm256_fnmadd_pd(vu0, f58, loadu_pd256(k1.add(4))));

                    let k2 = row_p.add(18);
                    let u1_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u01, u01));
                    let vu1 = _mm256_set1_pd(u1_s);
                    storeu_pd256(k2, _mm256_fnmadd_pd(vu1, f25, loadu_pd256(k2)));
                    _mm_storeu_pd(k2.add(4), _mm_fnmadd_pd(_mm256_castpd256_pd128(vu1), f67_128, _mm_loadu_pd(k2.add(4))));
                    *k2.add(6) = u1_s.mul_add(-f8, *k2.add(6));

                    let k3 = row_p.add(27);
                    let vu2 = _mm256_broadcastsd_pd(u23);
                    storeu_pd256(k3, _mm256_fnmadd_pd(vu2, f36, loadu_pd256(k3)));
                    _mm_storeu_pd(k3.add(4), _mm_fnmadd_pd(_mm256_castpd256_pd128(vu2), f78_128, _mm_loadu_pd(k3.add(4))));

                    let k4 = row_p.add(36);
                    let u3_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u23, u23));
                    let vu3 = _mm256_set1_pd(u3_s);
                    storeu_pd256(k4, _mm256_fnmadd_pd(vu3, f47, loadu_pd256(k4)));
                    *k4.add(4) = u3_s.mul_add(-f8, *k4.add(4));

                    let k5 = row_p.add(45);
                    let vu4 = _mm256_broadcastsd_pd(u45);
                    storeu_pd256(k5, _mm256_fnmadd_pd(vu4, f58, loadu_pd256(k5)));

                    let k6 = row_p.add(54);
                    let u5_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u45, u45));
                    let vu5_2 = _mm_set1_pd(u5_s);
                    _mm_storeu_pd(k6, _mm_fnmadd_pd(vu5_2, f67_128, _mm_loadu_pd(k6)));
                    *k6.add(2) = u5_s.mul_add(-f8, *k6.add(2));

                    let k7 = row_p.add(63);
                    let vu6_2 = _mm_movedup_pd(u67);
                    _mm_storeu_pd(k7, _mm_fnmadd_pd(vu6_2, f78_128, _mm_loadu_pd(k7)));

                    let k8 = row_p.add(72);
                    let u7_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u67, u67));
                    *k8 = u7_s.mul_add(-f8, *k8);
                }
                for j in nb_main..nb {
                    let dj = *wd_p.add(j);
                    let m_j = 9usize.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * 9);
                    if !dj.is_finite() || dj <= PIVOT_TOL {
                        any_singular = true;
                        *inv_d_p.add(j) = 1.0 / GROUND;
                        std::ptr::write_bytes(row_p, 0, m_j);
                        continue;
                    }
                    let inv = 1.0 / dj;
                    *inv_d_p.add(j) = inv;
                    for t in 0..m_j {
                        let fv = *row_p.add(t);
                        *f_p.add(t) = fv;
                        *row_p.add(t) = fv * inv;
                    }
                    for t in 0..m_j {
                        let fv = *f_p.add(t);
                        if fv == 0.0 {
                            continue;
                        }
                        let ut = *row_p.add(t);
                        let k = j + 1 + t;
                        *wd_p.add(k) = ut.mul_add(-fv, *wd_p.add(k));
                        let rem = m_j - 1 - t;
                        if rem > 0 {
                            let k_p = l_band_p.add(k * 9);
                            let src_p = f_p.add(t + 1);
                            for r in 0..rem {
                                *k_p.add(r) = ut.mul_add(-*src_p.add(r), *k_p.add(r));
                            }
                        }
                    }
                }
                let mut j_start = 0usize;
                while j_start < nb && *hb_p.add(j_start) == 0 {
                    j_start += 1;
                }
                if j_start < nb {
                    if !any_singular && j_start < nb_main {
                        std::ptr::write_bytes(hb_p.add(j_start), 1, nb - j_start);
                        Self::elim_lbi_bw9_4cols_avx2(j_start, nb, l_band_p, inv_d_p, l_bi_p, 0);
                        Self::elim_lbi_bw9_4cols_avx2(j_start, nb, l_band_p, inv_d_p, l_bi_p, 4);
                    } else {
                        for j in j_start..nb {
                            if *hb_p.add(j) == 0 {
                                continue;
                            }
                            let dj = *wd_p.add(j);
                            let bi_p = l_bi_p.add(j * 8);
                            if !dj.is_finite() || dj <= PIVOT_TOL {
                                std::ptr::write_bytes(bi_p, 0, 8);
                                *hb_p.add(j) = 0;
                                continue;
                            }
                            let vinv = _mm256_broadcast_sd(&*inv_d_p.add(j));
                            let b03 = loadu_pd256(bi_p);
                            let b47 = loadu_pd256(bi_p.add(4));
                            storeu_pd256(bi_p, _mm256_mul_pd(b03, vinv));
                            storeu_pd256(bi_p.add(4), _mm256_mul_pd(b47, vinv));
                            let m_j = 9usize.min(nb - 1 - j);
                            let row_p = l_band_p.add(j * 9);
                            for t in 0..m_j {
                                let ut = *row_p.add(t);
                                if ut != 0.0 {
                                    let k = j + 1 + t;
                                    *hb_p.add(k) = 1;
                                    let kp = l_bi_p.add(k * 8);
                                    let vut = _mm256_set1_pd(ut);
                                    storeu_pd256(kp, _mm256_fnmadd_pd(vut, b03, loadu_pd256(kp)));
                                    storeu_pd256(kp.add(4), _mm256_fnmadd_pd(vut, b47, loadu_pd256(kp.add(4))));
                                }
                            }
                        }
                    }
                    Self::syrk_sbb_p8_avx2(nb, l_bi_p, wd_p, hb_p, s_bb_p);
                }
            } else {
                for j in 0..nb {
                    let dj = *wd_p.add(j);
                    let m_j = bw.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * bw);
                    let hb = p > 0 && *hb_p.add(j) != 0;
                    if !dj.is_finite() || dj <= PIVOT_TOL {
                        *inv_d_p.add(j) = 1.0 / GROUND;
                        std::ptr::write_bytes(row_p, 0, m_j);
                        if hb {
                            std::ptr::write_bytes(l_bi_p.add(j * p), 0, p);
                            *hb_p.add(j) = 0;
                        }
                        continue;
                    }
                    let inv = 1.0 / dj;
                    *inv_d_p.add(j) = inv;
                    let vinv = _mm256_set1_pd(inv);
                    if bw == 9 && m_j == 9 {
                        // Register-resident bw == 9 elimination: zero branches, zero stack STLF stalls.
                        let f03 = loadu_pd256(row_p);
                        let f47 = loadu_pd256(row_p.add(4));
                        let f8 = *row_p.add(8);
                        let u03 = _mm256_mul_pd(f03, vinv);
                        let u47 = _mm256_mul_pd(f47, vinv);
                        let u8 = f8 * inv;
                        storeu_pd256(row_p, u03);
                        storeu_pd256(row_p.add(4), u47);
                        *row_p.add(8) = u8;

                        let wj1 = wd_p.add(j + 1);
                        storeu_pd256(wj1, _mm256_fnmadd_pd(u03, f03, loadu_pd256(wj1)));
                        storeu_pd256(wj1.add(4), _mm256_fnmadd_pd(u47, f47, loadu_pd256(wj1.add(4))));
                        *wj1.add(8) = u8.mul_add(-f8, *wj1.add(8));

                        let f25 = _mm256_permute2f128_pd::<0x21>(f03, f47);
                        let f67_128 = _mm256_extractf128_pd::<1>(f47);
                        let f67_8z = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(f67_128), _mm_set_sd(f8));
                        let f14 = _mm256_shuffle_pd::<0x5>(f03, f25);
                        let f58 = _mm256_shuffle_pd::<0x5>(f47, f67_8z);
                        let f36 = _mm256_shuffle_pd::<0x5>(f25, f47);
                        let f78_128 = _mm256_extractf128_pd::<1>(f58);

                        let u01 = _mm256_castpd256_pd128(u03);
                        let u23 = _mm256_extractf128_pd::<1>(u03);
                        let u45 = _mm256_castpd256_pd128(u47);
                        let u67 = _mm256_extractf128_pd::<1>(u47);

                        let k1 = row_p.add(9);
                        let vu0 = _mm256_broadcastsd_pd(u01);
                        storeu_pd256(k1, _mm256_fnmadd_pd(vu0, f14, loadu_pd256(k1)));
                        storeu_pd256(k1.add(4), _mm256_fnmadd_pd(vu0, f58, loadu_pd256(k1.add(4))));

                        let k2 = row_p.add(18);
                        let u1_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u01, u01));
                        let vu1 = _mm256_set1_pd(u1_s);
                        storeu_pd256(k2, _mm256_fnmadd_pd(vu1, f25, loadu_pd256(k2)));
                        _mm_storeu_pd(k2.add(4), _mm_fnmadd_pd(_mm256_castpd256_pd128(vu1), f67_128, _mm_loadu_pd(k2.add(4))));
                        *k2.add(6) = u1_s.mul_add(-f8, *k2.add(6));

                        let k3 = row_p.add(27);
                        let vu2 = _mm256_broadcastsd_pd(u23);
                        storeu_pd256(k3, _mm256_fnmadd_pd(vu2, f36, loadu_pd256(k3)));
                        _mm_storeu_pd(k3.add(4), _mm_fnmadd_pd(_mm256_castpd256_pd128(vu2), f78_128, _mm_loadu_pd(k3.add(4))));

                        let k4 = row_p.add(36);
                        let u3_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u23, u23));
                        let vu3 = _mm256_set1_pd(u3_s);
                        storeu_pd256(k4, _mm256_fnmadd_pd(vu3, f47, loadu_pd256(k4)));
                        *k4.add(4) = u3_s.mul_add(-f8, *k4.add(4));

                        let k5 = row_p.add(45);
                        let vu4 = _mm256_broadcastsd_pd(u45);
                        storeu_pd256(k5, _mm256_fnmadd_pd(vu4, f58, loadu_pd256(k5)));

                        let k6 = row_p.add(54);
                        let u5_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u45, u45));
                        let vu5_2 = _mm_set1_pd(u5_s);
                        _mm_storeu_pd(k6, _mm_fnmadd_pd(vu5_2, f67_128, _mm_loadu_pd(k6)));
                        *k6.add(2) = u5_s.mul_add(-f8, *k6.add(2));

                        let k7 = row_p.add(63);
                        let vu6_2 = _mm_movedup_pd(u67);
                        _mm_storeu_pd(k7, _mm_fnmadd_pd(vu6_2, f78_128, _mm_loadu_pd(k7)));

                        let k8 = row_p.add(72);
                        let u7_s = _mm_cvtsd_f64(_mm_unpackhi_pd(u67, u67));
                        *k8 = u7_s.mul_add(-f8, *k8);
                    } else {
                        let mut t = 0usize;
                        while t + 4 <= m_j {
                            let fv = loadu_pd256(row_p.add(t));
                            _mm256_store_pd(f_p.add(t), fv);
                            storeu_pd256(row_p.add(t), _mm256_mul_pd(fv, vinv));
                            t += 4;
                        }
                        while t < m_j {
                            let fv = *row_p.add(t);
                            *f_p.add(t) = fv;
                            *row_p.add(t) = fv * inv;
                            t += 1;
                        }

                        for t in 0..m_j {
                            let fv = *f_p.add(t);
                            if fv == 0.0 {
                                continue;
                            }
                            let ut = *row_p.add(t);
                            let k = j + 1 + t;
                            *wd_p.add(k) = ut.mul_add(-fv, *wd_p.add(k));
                            let rem = m_j - 1 - t;
                            if rem > 0 {
                                let k_p = l_band_p.add(k * bw);
                                let src_p = f_p.add(t + 1);
                                let vut = _mm256_set1_pd(ut);
                                let mut r = 0usize;
                                while r + 4 <= rem {
                                    let cur = loadu_pd256(k_p.add(r));
                                    let fb = loadu_pd256(src_p.add(r));
                                    storeu_pd256(k_p.add(r), _mm256_fnmadd_pd(vut, fb, cur));
                                    r += 4;
                                }
                                if r + 2 <= rem {
                                    let cur = _mm_loadu_pd(k_p.add(r));
                                    let fb = _mm_loadu_pd(src_p.add(r));
                                    _mm_storeu_pd(k_p.add(r), _mm_fnmadd_pd(_mm256_castpd256_pd128(vut), fb, cur));
                                    r += 2;
                                }
                                if r < rem {
                                    *k_p.add(r) = ut.mul_add(-*src_p.add(r), *k_p.add(r));
                                }
                            }
                        }
                    }

                    if hb {
                        let bi_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 4 <= p {
                            let fb = loadu_pd256(bi_p.add(b));
                            _mm256_store_pd(b_p.add(b), fb);
                            storeu_pd256(bi_p.add(b), _mm256_mul_pd(fb, vinv));
                            b += 4;
                        }
                        while b < p {
                            let fb = *bi_p.add(b);
                            *b_p.add(b) = fb;
                            *bi_p.add(b) = fb * inv;
                            b += 1;
                        }
                        for t in 0..m_j {
                            let ut = *row_p.add(t);
                            if ut != 0.0 {
                                let k = j + 1 + t;
                                *hb_p.add(k) = 1;
                                let k_p = l_bi_p.add(k * p);
                                let vut = _mm256_set1_pd(ut);
                                let mut b = 0usize;
                                while b + 4 <= p {
                                    let cur = loadu_pd256(k_p.add(b));
                                    let bb = _mm256_load_pd(b_p.add(b));
                                    storeu_pd256(k_p.add(b), _mm256_fnmadd_pd(vut, bb, cur));
                                    b += 4;
                                }
                                if b + 2 <= p {
                                    let cur = _mm_loadu_pd(k_p.add(b));
                                    let bb = _mm_loadu_pd(b_p.add(b));
                                    _mm_storeu_pd(k_p.add(b), _mm_fnmadd_pd(_mm256_castpd256_pd128(vut), bb, cur));
                                    b += 2;
                                }
                                if b < p {
                                    *k_p.add(b) = ut.mul_add(-*b_p.add(b), *k_p.add(b));
                                }
                            }
                        }
                        for b1 in 0..p {
                            let wb1 = *bi_p.add(b1);
                            if wb1 != 0.0 {
                                let s_p = s_bb_p.add(b1 * p);
                                let vw = _mm256_set1_pd(wb1);
                                let mut b2 = b1;
                                while b2 + 4 <= p {
                                    let cur = loadu_pd256(s_p.add(b2));
                                    let bb = loadu_pd256(b_p.add(b2));
                                    storeu_pd256(s_p.add(b2), _mm256_fnmadd_pd(vw, bb, cur));
                                    b2 += 4;
                                }
                                if b2 + 2 <= p {
                                    let cur = _mm_loadu_pd(s_p.add(b2));
                                    let bb = _mm_loadu_pd(b_p.add(b2));
                                    _mm_storeu_pd(s_p.add(b2), _mm_fnmadd_pd(_mm256_castpd256_pd128(vw), bb, cur));
                                    b2 += 2;
                                }
                                if b2 < p {
                                    *s_p.add(b2) = wb1.mul_add(-*b_p.add(b2), *s_p.add(b2));
                                }
                            }
                        }
                    }
                }
            }

            for b1 in 0..p {
                let row_p = s_bb_p.add(b1 * p);
                let db = *row_p.add(b1);
                if !db.is_finite() || db <= PIVOT_TOL {
                    *inv_d_p.add(nb + b1) = 1.0 / GROUND;
                    std::ptr::write_bytes(row_p.add(b1 + 1), 0, p - 1 - b1);
                    continue;
                }
                let inv = 1.0 / db;
                *inv_d_p.add(nb + b1) = inv;
                for b2 in b1 + 1..p {
                    let f = *row_p.add(b2);
                    *b_p.add(b2) = f;
                    *row_p.add(b2) = f * inv;
                }
                for b2 in b1 + 1..p {
                    let u = *row_p.add(b2);
                    if u != 0.0 {
                        let s_p = s_bb_p.add(b2 * p);
                        let vu = _mm256_set1_pd(u);
                        let mut b3 = b2;
                        while b3 + 4 <= p {
                            let cur = loadu_pd256(s_p.add(b3));
                            let bb = loadu_pd256(b_p.add(b3));
                            storeu_pd256(s_p.add(b3), _mm256_fnmadd_pd(vu, bb, cur));
                            b3 += 4;
                        }
                        if b3 + 2 <= p {
                            let cur = _mm_loadu_pd(s_p.add(b3));
                            let bb = _mm_loadu_pd(b_p.add(b3));
                            _mm_storeu_pd(s_p.add(b3), _mm_fnmadd_pd(_mm256_castpd256_pd128(vu), bb, cur));
                            b3 += 2;
                        }
                        if b3 < p {
                            *s_p.add(b3) = u.mul_add(-*b_p.add(b3), *s_p.add(b3));
                        }
                    }
                }
            }
        }
    }

    fn solve_1col(&self, y: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            unsafe { self.solve_1col_avx2(y) };
            return;
        }
        self.solve_1col_scalar(y);
    }

    fn solve_1col_scalar(&self, y: &mut [f64]) {
        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        for j in 0..nb {
            let yj = y[j];
            let m_j = bw.min(nb - 1 - j);
            let row = &self.l_band[j * bw..j * bw + m_j];
            for t in 0..m_j {
                y[j + 1 + t] -= row[t] * yj;
            }
            if p > 0 && self.has_border[j] != 0 {
                let lb = &self.l_bi[j * p..(j + 1) * p];
                for b in 0..p {
                    y[nb + b] -= lb[b] * yj;
                }
            }
        }
        for b1 in 0..p {
            let yb = y[nb + b1];
            let row = &self.s_bb[b1 * p..(b1 + 1) * p];
            for b2 in b1 + 1..p {
                y[nb + b2] -= row[b2] * yb;
            }
        }
        for i in 0..n {
            y[i] *= self.inv_d[i];
        }
        for b1 in (0..p).rev() {
            let mut sum = y[nb + b1];
            let row = &self.s_bb[b1 * p..(b1 + 1) * p];
            for b2 in b1 + 1..p {
                sum -= row[b2] * y[nb + b2];
            }
            y[nb + b1] = sum;
        }
        for j in (0..nb).rev() {
            let mut sum = y[j];
            let m_j = bw.min(nb - 1 - j);
            let row = &self.l_band[j * bw..j * bw + m_j];
            for t in 0..m_j {
                sum -= row[t] * y[j + 1 + t];
            }
            if p > 0 && self.has_border[j] != 0 {
                let lb = &self.l_bi[j * p..(j + 1) * p];
                for b in 0..p {
                    sum -= lb[b] * y[nb + b];
                }
            }
            y[j] = sum;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn solve_1col_avx2(&self, y: &mut [f64]) {
        use std::arch::x86_64::*;

        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        assert!(
            y.len() >= n
                && self.inv_d.len() == n
                && self.l_band.len() == nb * bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
                && self.n >= nb + p
        );
        let y_p = y.as_mut_ptr();
        let inv_d_p = self.inv_d.as_ptr();
        let l_band_p = self.l_band.as_ptr();
        let l_bi_p = self.l_bi.as_ptr();
        let s_bb_p = self.s_bb.as_ptr();
        let hb_p = self.has_border.as_ptr();

        // SAFETY: all slice lengths asserted above.
        unsafe {
            for j in 0..nb {
                let yj = *y_p.add(j);
                let vyj = _mm256_set1_pd(yj);
                let m_j = bw.min(nb - 1 - j);
                let row_p = l_band_p.add(j * bw);
                let dst_p = y_p.add(j + 1);
                let mut t = 0usize;
                while t + 4 <= m_j {
                    let cur = loadu_pd256(dst_p.add(t));
                    let rv = loadu_pd256(row_p.add(t));
                    storeu_pd256(dst_p.add(t), _mm256_fnmadd_pd(vyj, rv, cur));
                    t += 4;
                }
                if t + 2 <= m_j {
                    let cur = _mm_loadu_pd(dst_p.add(t));
                    let rv = _mm_loadu_pd(row_p.add(t));
                    _mm_storeu_pd(dst_p.add(t), _mm_fnmadd_pd(_mm256_castpd256_pd128(vyj), rv, cur));
                    t += 2;
                }
                if t < m_j {
                    *dst_p.add(t) = yj.mul_add(-*row_p.add(t), *dst_p.add(t));
                }
                if p > 0 && *hb_p.add(j) != 0 {
                    let lb_p = l_bi_p.add(j * p);
                    let yb_p = y_p.add(nb);
                    let mut b = 0usize;
                    while b + 4 <= p {
                        let cur = loadu_pd256(yb_p.add(b));
                        let lv = loadu_pd256(lb_p.add(b));
                        storeu_pd256(yb_p.add(b), _mm256_fnmadd_pd(vyj, lv, cur));
                        b += 4;
                    }
                    if b + 2 <= p {
                        let cur = _mm_loadu_pd(yb_p.add(b));
                        let lv = _mm_loadu_pd(lb_p.add(b));
                        _mm_storeu_pd(yb_p.add(b), _mm_fnmadd_pd(_mm256_castpd256_pd128(vyj), lv, cur));
                        b += 2;
                    }
                    if b < p {
                        *yb_p.add(b) = yj.mul_add(-*lb_p.add(b), *yb_p.add(b));
                    }
                }
            }

            let yb_p = y_p.add(nb);
            for b1 in 0..p {
                let yb = *yb_p.add(b1);
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    *yb_p.add(b2) = yb.mul_add(-*row_p.add(b2), *yb_p.add(b2));
                }
            }

            let mut i = 0usize;
            while i + 4 <= n {
                let yv = loadu_pd256(y_p.add(i));
                let iv = loadu_pd256(inv_d_p.add(i));
                storeu_pd256(y_p.add(i), _mm256_mul_pd(yv, iv));
                i += 4;
            }
            while i < n {
                *y_p.add(i) *= *inv_d_p.add(i);
                i += 1;
            }

            for b1 in (0..p).rev() {
                let mut sum = *yb_p.add(b1);
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    sum = (*row_p.add(b2)).mul_add(-*yb_p.add(b2), sum);
                }
                *yb_p.add(b1) = sum;
            }

            for j in (0..nb).rev() {
                let m_j = bw.min(nb - 1 - j);
                let row_p = l_band_p.add(j * bw);
                let src_p = y_p.add(j + 1);
                let mut dot4 = _mm256_setzero_pd();
                let mut t = 0usize;
                while t + 4 <= m_j {
                    dot4 = _mm256_fmadd_pd(loadu_pd256(row_p.add(t)), loadu_pd256(src_p.add(t)), dot4);
                    t += 4;
                }
                let mut tail = 0.0f64;
                while t < m_j {
                    tail = (*row_p.add(t)).mul_add(*src_p.add(t), tail);
                    t += 1;
                }
                if p > 0 && *hb_p.add(j) != 0 {
                    let lb_p = l_bi_p.add(j * p);
                    let mut b = 0usize;
                    while b + 4 <= p {
                        dot4 = _mm256_fmadd_pd(loadu_pd256(lb_p.add(b)), loadu_pd256(yb_p.add(b)), dot4);
                        b += 4;
                    }
                    while b < p {
                        tail = (*lb_p.add(b)).mul_add(*yb_p.add(b), tail);
                        b += 1;
                    }
                }
                let lo = _mm256_castpd256_pd128(dot4);
                let hi = _mm256_extractf128_pd::<1>(dot4);
                let s2 = _mm_add_pd(lo, hi);
                let dot = _mm_cvtsd_f64(s2) + _mm_cvtsd_f64(_mm_unpackhi_pd(s2, s2)) + tail;
                *y_p.add(j) -= dot;
            }
        }
    }

    /// Interleaved 2-column solve over row-major `y` (`n x 2`).
    fn solve_2cols(&self, y: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support on this CPU.
                unsafe { self.solve_2cols_avx512(y) };
                return;
            }
            if has_avx2_fma() {
                // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
                unsafe { self.solve_2cols_avx2(y) };
                return;
            }
        }
        self.solve_2cols_scalar(y);
    }

    fn solve_2cols_scalar(&self, y: &mut [f64]) {
        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        for j in 0..nb {
            let y0 = y[j * 2];
            let y1 = y[j * 2 + 1];
            let m_j = bw.min(nb - 1 - j);
            let row = &self.l_band[j * bw..j * bw + m_j];
            for t in 0..m_j {
                let l = row[t];
                let d = (j + 1 + t) * 2;
                y[d] -= l * y0;
                y[d + 1] -= l * y1;
            }
            if p > 0 && self.has_border[j] != 0 {
                let lb = &self.l_bi[j * p..(j + 1) * p];
                for b in 0..p {
                    let l = lb[b];
                    let d = (nb + b) * 2;
                    y[d] -= l * y0;
                    y[d + 1] -= l * y1;
                }
            }
        }
        for b1 in 0..p {
            let y0 = y[(nb + b1) * 2];
            let y1 = y[(nb + b1) * 2 + 1];
            let row = &self.s_bb[b1 * p..(b1 + 1) * p];
            for b2 in b1 + 1..p {
                let l = row[b2];
                let d = (nb + b2) * 2;
                y[d] -= l * y0;
                y[d + 1] -= l * y1;
            }
        }
        for i in 0..n {
            let iv = self.inv_d[i];
            y[i * 2] *= iv;
            y[i * 2 + 1] *= iv;
        }
        for b1 in (0..p).rev() {
            let mut s0 = y[(nb + b1) * 2];
            let mut s1 = y[(nb + b1) * 2 + 1];
            let row = &self.s_bb[b1 * p..(b1 + 1) * p];
            for b2 in b1 + 1..p {
                let l = row[b2];
                let d = (nb + b2) * 2;
                s0 -= l * y[d];
                s1 -= l * y[d + 1];
            }
            y[(nb + b1) * 2] = s0;
            y[(nb + b1) * 2 + 1] = s1;
        }
        for j in (0..nb).rev() {
            let mut s0 = y[j * 2];
            let mut s1 = y[j * 2 + 1];
            let m_j = bw.min(nb - 1 - j);
            let row = &self.l_band[j * bw..j * bw + m_j];
            for t in 0..m_j {
                let l = row[t];
                let d = (j + 1 + t) * 2;
                s0 -= l * y[d];
                s1 -= l * y[d + 1];
            }
            if p > 0 && self.has_border[j] != 0 {
                let lb = &self.l_bi[j * p..(j + 1) * p];
                for b in 0..p {
                    let l = lb[b];
                    let d = (nb + b) * 2;
                    s0 -= l * y[d];
                    s1 -= l * y[d + 1];
                }
            }
            y[j * 2] = s0;
            y[j * 2 + 1] = s1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    unsafe fn solve_2cols_avx512(&self, y: &mut [f64]) {
        use std::arch::x86_64::*;

        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        assert!(
            y.len() >= n * 2
                && self.inv_d.len() == n
                && self.l_band.len() == nb * bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
                && self.n >= nb + p
        );
        let y_p = y.as_mut_ptr();
        let inv_d_p = self.inv_d.as_ptr();
        let l_band_p = self.l_band.as_ptr();
        let l_bi_p = self.l_bi.as_ptr();
        let s_bb_p = self.s_bb.as_ptr();
        let hb_p = self.has_border.as_ptr();

        // SAFETY: exact buffer sizes asserted above.
        unsafe {
            let dup4 = _mm512_setr_epi64(0, 0, 1, 1, 2, 2, 3, 3);
            for j in 0..nb {
                let yj = _mm_loadu_pd(y_p.add(j * 2));
                let yj2 = _mm256_set_m128d(yj, yj);
                let yj4 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(yj2), yj2);
                let m_j = bw.min(nb - 1 - j);
                let row_p = l_band_p.add(j * bw);
                let dst_p = y_p.add((j + 1) * 2);
                let mut t = 0usize;
                while t + 4 <= m_j {
                    let lv4 = _mm256_loadu_pd(row_p.add(t));
                    let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                    let dp = dst_p.add(t * 2);
                    _mm512_storeu_pd(dp, _mm512_fnmadd_pd(l_dup8, yj4, _mm512_loadu_pd(dp)));
                    t += 4;
                }
                if t + 2 <= m_j {
                    let lv = _mm_loadu_pd(row_p.add(t));
                    let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                    let dp = dst_p.add(t * 2);
                    _mm256_storeu_pd(dp, _mm256_fnmadd_pd(l_dup, yj2, _mm256_loadu_pd(dp)));
                    t += 2;
                }
                if t < m_j {
                    let l_dup = _mm_set1_pd(*row_p.add(t));
                    let dp = dst_p.add(t * 2);
                    _mm_storeu_pd(dp, _mm_fnmadd_pd(l_dup, yj, _mm_loadu_pd(dp)));
                }
                if p > 0 && *hb_p.add(j) != 0 {
                    let lb_p = l_bi_p.add(j * p);
                    let yb_p = y_p.add(nb * 2);
                    let mut b = 0usize;
                    while b + 4 <= p {
                        let lv4 = _mm256_loadu_pd(lb_p.add(b));
                        let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                        let dp = yb_p.add(b * 2);
                        _mm512_storeu_pd(dp, _mm512_fnmadd_pd(l_dup8, yj4, _mm512_loadu_pd(dp)));
                        b += 4;
                    }
                    if b + 2 <= p {
                        let lv = _mm_loadu_pd(lb_p.add(b));
                        let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                        let dp = yb_p.add(b * 2);
                        _mm256_storeu_pd(dp, _mm256_fnmadd_pd(l_dup, yj2, _mm256_loadu_pd(dp)));
                        b += 2;
                    }
                    if b < p {
                        let l_dup = _mm_set1_pd(*lb_p.add(b));
                        let dp = yb_p.add(b * 2);
                        _mm_storeu_pd(dp, _mm_fnmadd_pd(l_dup, yj, _mm_loadu_pd(dp)));
                    }
                }
            }

            let yb_p = y_p.add(nb * 2);
            for b1 in 0..p {
                let yj = _mm_loadu_pd(yb_p.add(b1 * 2));
                let yj2 = _mm256_set_m128d(yj, yj);
                let yj4 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(yj2), yj2);
                let row_p = s_bb_p.add(b1 * p);
                let mut b2 = b1 + 1;
                while b2 + 4 <= p {
                    let lv4 = _mm256_loadu_pd(row_p.add(b2));
                    let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                    let dp = yb_p.add(b2 * 2);
                    _mm512_storeu_pd(dp, _mm512_fnmadd_pd(l_dup8, yj4, _mm512_loadu_pd(dp)));
                    b2 += 4;
                }
                if b2 + 2 <= p {
                    let lv = _mm_loadu_pd(row_p.add(b2));
                    let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                    let dp = yb_p.add(b2 * 2);
                    _mm256_storeu_pd(dp, _mm256_fnmadd_pd(l_dup, yj2, _mm256_loadu_pd(dp)));
                    b2 += 2;
                }
                if b2 < p {
                    let lv = _mm_set1_pd(*row_p.add(b2));
                    let dp = yb_p.add(b2 * 2);
                    _mm_storeu_pd(dp, _mm_fnmadd_pd(lv, yj, _mm_loadu_pd(dp)));
                }
            }

            let mut i = 0usize;
            while i + 4 <= n {
                let iv = _mm256_loadu_pd(inv_d_p.add(i));
                let iv_dup = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(iv));
                let yp = y_p.add(i * 2);
                _mm512_storeu_pd(yp, _mm512_mul_pd(_mm512_loadu_pd(yp), iv_dup));
                i += 4;
            }
            if i + 2 <= n {
                let iv = _mm_loadu_pd(inv_d_p.add(i));
                let iv_dup = _mm256_set_m128d(_mm_unpackhi_pd(iv, iv), _mm_movedup_pd(iv));
                let yp = y_p.add(i * 2);
                _mm256_storeu_pd(yp, _mm256_mul_pd(_mm256_loadu_pd(yp), iv_dup));
                i += 2;
            }
            if i < n {
                let iv = _mm_set1_pd(*inv_d_p.add(i));
                let yp = y_p.add(i * 2);
                _mm_storeu_pd(yp, _mm_mul_pd(_mm_loadu_pd(yp), iv));
            }

            for b1 in (0..p).rev() {
                let row_p = s_bb_p.add(b1 * p);
                let mut acc8 = _mm512_setzero_pd();
                let mut acc4 = _mm256_setzero_pd();
                let mut acc2 = _mm_setzero_pd();
                let mut b2 = b1 + 1;
                while b2 + 4 <= p {
                    let lv4 = _mm256_loadu_pd(row_p.add(b2));
                    let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                    acc8 = _mm512_fmadd_pd(l_dup8, _mm512_loadu_pd(yb_p.add(b2 * 2)), acc8);
                    b2 += 4;
                }
                if b2 + 2 <= p {
                    let lv = _mm_loadu_pd(row_p.add(b2));
                    let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                    acc4 = _mm256_fmadd_pd(l_dup, _mm256_loadu_pd(yb_p.add(b2 * 2)), acc4);
                    b2 += 2;
                }
                if b2 < p {
                    let lv = _mm_set1_pd(*row_p.add(b2));
                    acc2 = _mm_fmadd_pd(lv, _mm_loadu_pd(yb_p.add(b2 * 2)), acc2);
                }
                acc4 = _mm256_add_pd(acc4, _mm256_add_pd(_mm512_castpd512_pd256(acc8), _mm512_extractf64x4_pd::<1>(acc8)));
                let sum2 = _mm_add_pd(acc2, _mm_add_pd(_mm256_castpd256_pd128(acc4), _mm256_extractf128_pd::<1>(acc4)));
                let bp = yb_p.add(b1 * 2);
                _mm_storeu_pd(bp, _mm_sub_pd(_mm_loadu_pd(bp), sum2));
            }

            for j in (0..nb).rev() {
                let m_j = bw.min(nb - 1 - j);
                let row_p = l_band_p.add(j * bw);
                let src_p = y_p.add((j + 1) * 2);
                let mut acc8 = _mm512_setzero_pd();
                let mut acc4 = _mm256_setzero_pd();
                let mut acc2 = _mm_setzero_pd();
                let mut t = 0usize;
                while t + 4 <= m_j {
                    let lv4 = _mm256_loadu_pd(row_p.add(t));
                    let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                    acc8 = _mm512_fmadd_pd(l_dup8, _mm512_loadu_pd(src_p.add(t * 2)), acc8);
                    t += 4;
                }
                if t + 2 <= m_j {
                    let lv = _mm_loadu_pd(row_p.add(t));
                    let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                    acc4 = _mm256_fmadd_pd(l_dup, _mm256_loadu_pd(src_p.add(t * 2)), acc4);
                    t += 2;
                }
                if t < m_j {
                    let l_dup = _mm_set1_pd(*row_p.add(t));
                    acc2 = _mm_fmadd_pd(l_dup, _mm_loadu_pd(src_p.add(t * 2)), acc2);
                }
                if p > 0 && *hb_p.add(j) != 0 {
                    let lb_p = l_bi_p.add(j * p);
                    let mut b = 0usize;
                    while b + 4 <= p {
                        let lv4 = _mm256_loadu_pd(lb_p.add(b));
                        let l_dup8 = _mm512_permutexvar_pd(dup4, _mm512_castpd256_pd512(lv4));
                        acc8 = _mm512_fmadd_pd(l_dup8, _mm512_loadu_pd(yb_p.add(b * 2)), acc8);
                        b += 4;
                    }
                    if b + 2 <= p {
                        let lv = _mm_loadu_pd(lb_p.add(b));
                        let l_dup = _mm256_set_m128d(_mm_unpackhi_pd(lv, lv), _mm_movedup_pd(lv));
                        acc4 = _mm256_fmadd_pd(l_dup, _mm256_loadu_pd(yb_p.add(b * 2)), acc4);
                        b += 2;
                    }
                    if b < p {
                        let l_dup = _mm_set1_pd(*lb_p.add(b));
                        acc2 = _mm_fmadd_pd(l_dup, _mm_loadu_pd(yb_p.add(b * 2)), acc2);
                    }
                }
                acc4 = _mm256_add_pd(acc4, _mm256_add_pd(_mm512_castpd512_pd256(acc8), _mm512_extractf64x4_pd::<1>(acc8)));
                let sum2 = _mm_add_pd(acc2, _mm_add_pd(_mm256_castpd256_pd128(acc4), _mm256_extractf128_pd::<1>(acc4)));
                let jp = y_p.add(j * 2);
                _mm_storeu_pd(jp, _mm_sub_pd(_mm_loadu_pd(jp), sum2));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn solve_2cols_avx2(&self, y: &mut [f64]) {
        use std::arch::x86_64::*;

        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        assert!(
            y.len() >= n * 2
                && self.inv_d.len() == n
                && self.l_band.len() == nb * bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
                && self.n >= nb + p
        );
        let y_p = y.as_mut_ptr();
        let inv_d_p = self.inv_d.as_ptr();
        let l_band_p = self.l_band.as_ptr();
        let l_bi_p = self.l_bi.as_ptr();
        let s_bb_p = self.s_bb.as_ptr();
        let hb_p = self.has_border.as_ptr();

        // SAFETY: exact buffer sizes asserted above.
        unsafe {
            let yb_p = y_p.add(nb * 2);
            let mut j_border0 = 0usize;
            if bw == 9 && p == 8 && nb >= 10 {
                while j_border0 < nb && *hb_p.add(j_border0) == 0 {
                    j_border0 += 1;
                }
                let mut w0 = _mm_loadu_pd(y_p);
                let mut w1 = _mm_loadu_pd(y_p.add(2));
                let mut w2 = _mm_loadu_pd(y_p.add(4));
                let mut w3 = _mm_loadu_pd(y_p.add(6));
                let mut w4 = _mm_loadu_pd(y_p.add(8));
                let mut w5 = _mm_loadu_pd(y_p.add(10));
                let mut w6 = _mm_loadu_pd(y_p.add(12));
                let mut w7 = _mm_loadu_pd(y_p.add(14));
                let mut w8 = _mm_loadu_pd(y_p.add(16));
                let lim = nb - 9;
                for j in 0..lim {
                    let yj = w0;
                    _mm_storeu_pd(y_p.add(j * 2), yj);
                    let w_next = _mm_loadu_pd(y_p.add((j + 9) * 2));
                    let row_p = l_band_p.add(j * 9);
                    w0 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p), yj, w1);
                    w1 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(1)), yj, w2);
                    w2 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(2)), yj, w3);
                    w3 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(3)), yj, w4);
                    w4 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(4)), yj, w5);
                    w5 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(5)), yj, w6);
                    w6 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(6)), yj, w7);
                    w7 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(7)), yj, w8);
                    w8 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(8)), yj, w_next);
                }
                _mm_storeu_pd(y_p.add(lim * 2), w0);
                _mm_storeu_pd(y_p.add((lim + 1) * 2), w1);
                _mm_storeu_pd(y_p.add((lim + 2) * 2), w2);
                _mm_storeu_pd(y_p.add((lim + 3) * 2), w3);
                _mm_storeu_pd(y_p.add((lim + 4) * 2), w4);
                _mm_storeu_pd(y_p.add((lim + 5) * 2), w5);
                _mm_storeu_pd(y_p.add((lim + 6) * 2), w6);
                _mm_storeu_pd(y_p.add((lim + 7) * 2), w7);
                _mm_storeu_pd(y_p.add((lim + 8) * 2), w8);
                for j in lim..nb {
                    let yj = _mm_loadu_pd(y_p.add(j * 2));
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let dst_p = y_p.add((j + 1) * 2);
                    for t in 0..m_j {
                        let dp = dst_p.add(t * 2);
                        _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(t)), yj, _mm_loadu_pd(dp)));
                    }
                }
                if j_border0 < nb {
                    let mut yb0 = _mm_loadu_pd(yb_p);
                    let mut yb1 = _mm_loadu_pd(yb_p.add(2));
                    let mut yb2 = _mm_loadu_pd(yb_p.add(4));
                    let mut yb3 = _mm_loadu_pd(yb_p.add(6));
                    let mut yb4 = _mm_loadu_pd(yb_p.add(8));
                    let mut yb5 = _mm_loadu_pd(yb_p.add(10));
                    let mut yb6 = _mm_loadu_pd(yb_p.add(12));
                    let mut yb7 = _mm_loadu_pd(yb_p.add(14));
                    for j in j_border0..nb {
                        if *hb_p.add(j) == 0 {
                            continue;
                        }
                        let yj = _mm_loadu_pd(y_p.add(j * 2));
                        let lb_p = l_bi_p.add(j * 8);
                        yb0 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p), yj, yb0);
                        yb1 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(1)), yj, yb1);
                        yb2 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(2)), yj, yb2);
                        yb3 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(3)), yj, yb3);
                        yb4 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(4)), yj, yb4);
                        yb5 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(5)), yj, yb5);
                        yb6 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(6)), yj, yb6);
                        yb7 = _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(7)), yj, yb7);
                    }
                    _mm_storeu_pd(yb_p, yb0);
                    _mm_storeu_pd(yb_p.add(2), yb1);
                    _mm_storeu_pd(yb_p.add(4), yb2);
                    _mm_storeu_pd(yb_p.add(6), yb3);
                    _mm_storeu_pd(yb_p.add(8), yb4);
                    _mm_storeu_pd(yb_p.add(10), yb5);
                    _mm_storeu_pd(yb_p.add(12), yb6);
                    _mm_storeu_pd(yb_p.add(14), yb7);
                }
            } else if bw == 9 && nb >= 10 {
                let mut w0 = _mm_loadu_pd(y_p);
                let mut w1 = _mm_loadu_pd(y_p.add(2));
                let mut w2 = _mm_loadu_pd(y_p.add(4));
                let mut w3 = _mm_loadu_pd(y_p.add(6));
                let mut w4 = _mm_loadu_pd(y_p.add(8));
                let mut w5 = _mm_loadu_pd(y_p.add(10));
                let mut w6 = _mm_loadu_pd(y_p.add(12));
                let mut w7 = _mm_loadu_pd(y_p.add(14));
                let mut w8 = _mm_loadu_pd(y_p.add(16));
                let lim = nb - 9;
                for j in 0..lim {
                    let yj = w0;
                    _mm_storeu_pd(y_p.add(j * 2), yj);
                    let w_next = _mm_loadu_pd(y_p.add((j + 9) * 2));
                    let row_p = l_band_p.add(j * 9);
                    w0 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p), yj, w1);
                    w1 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(1)), yj, w2);
                    w2 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(2)), yj, w3);
                    w3 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(3)), yj, w4);
                    w4 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(4)), yj, w5);
                    w5 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(5)), yj, w6);
                    w6 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(6)), yj, w7);
                    w7 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(7)), yj, w8);
                    w8 = _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(8)), yj, w_next);
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        for b in 0..p {
                            let dp = yb_p.add(b * 2);
                            _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(b)), yj, _mm_loadu_pd(dp)));
                        }
                    }
                }
                _mm_storeu_pd(y_p.add(lim * 2), w0);
                _mm_storeu_pd(y_p.add((lim + 1) * 2), w1);
                _mm_storeu_pd(y_p.add((lim + 2) * 2), w2);
                _mm_storeu_pd(y_p.add((lim + 3) * 2), w3);
                _mm_storeu_pd(y_p.add((lim + 4) * 2), w4);
                _mm_storeu_pd(y_p.add((lim + 5) * 2), w5);
                _mm_storeu_pd(y_p.add((lim + 6) * 2), w6);
                _mm_storeu_pd(y_p.add((lim + 7) * 2), w7);
                _mm_storeu_pd(y_p.add((lim + 8) * 2), w8);
                for j in lim..nb {
                    let yj = _mm_loadu_pd(y_p.add(j * 2));
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let dst_p = y_p.add((j + 1) * 2);
                    for t in 0..m_j {
                        let dp = dst_p.add(t * 2);
                        _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(t)), yj, _mm_loadu_pd(dp)));
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        for b in 0..p {
                            let dp = yb_p.add(b * 2);
                            _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(b)), yj, _mm_loadu_pd(dp)));
                        }
                    }
                }
            } else {
                for j in 0..nb {
                    let yj = _mm_loadu_pd(y_p.add(j * 2));
                    let m_j = bw.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * bw);
                    let dst_p = y_p.add((j + 1) * 2);
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        let dp0 = dst_p.add(t * 2);
                        let dp1 = dp0.add(2);
                        _mm_storeu_pd(dp0, _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(t)), yj, _mm_loadu_pd(dp0)));
                        _mm_storeu_pd(dp1, _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(t + 1)), yj, _mm_loadu_pd(dp1)));
                        t += 2;
                    }
                    if t < m_j {
                        let dp = dst_p.add(t * 2);
                        _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(row_p.add(t)), yj, _mm_loadu_pd(dp)));
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            let dp0 = yb_p.add(b * 2);
                            let dp1 = dp0.add(2);
                            _mm_storeu_pd(dp0, _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(b)), yj, _mm_loadu_pd(dp0)));
                            _mm_storeu_pd(dp1, _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(b + 1)), yj, _mm_loadu_pd(dp1)));
                            b += 2;
                        }
                        if b < p {
                            let dp = yb_p.add(b * 2);
                            _mm_storeu_pd(dp, _mm_fnmadd_pd(_mm_loaddup_pd(lb_p.add(b)), yj, _mm_loadu_pd(dp)));
                        }
                    }
                }
            }

            for b1 in 0..p {
                let yj = _mm_loadu_pd(yb_p.add(b1 * 2));
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    let lv = _mm_loaddup_pd(row_p.add(b2));
                    let dp = yb_p.add(b2 * 2);
                    _mm_storeu_pd(dp, _mm_fnmadd_pd(lv, yj, _mm_loadu_pd(dp)));
                }
            }

            let mut i = 0usize;
            while i + 2 <= n {
                let yp0 = y_p.add(i * 2);
                let yp1 = yp0.add(2);
                _mm_storeu_pd(yp0, _mm_mul_pd(_mm_loadu_pd(yp0), _mm_loaddup_pd(inv_d_p.add(i))));
                _mm_storeu_pd(yp1, _mm_mul_pd(_mm_loadu_pd(yp1), _mm_loaddup_pd(inv_d_p.add(i + 1))));
                i += 2;
            }
            if i < n {
                let yp = y_p.add(i * 2);
                _mm_storeu_pd(yp, _mm_mul_pd(_mm_loadu_pd(yp), _mm_loaddup_pd(inv_d_p.add(i))));
            }

            for b1 in (0..p).rev() {
                let mut sum = _mm_loadu_pd(yb_p.add(b1 * 2));
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    let lv = _mm_loaddup_pd(row_p.add(b2));
                    sum = _mm_fnmadd_pd(lv, _mm_loadu_pd(yb_p.add(b2 * 2)), sum);
                }
                _mm_storeu_pd(yb_p.add(b1 * 2), sum);
            }

            if bw == 9 && p == 8 && nb >= 10 {
                if j_border0 < nb {
                    let yb0 = _mm_loadu_pd(yb_p);
                    let yb1 = _mm_loadu_pd(yb_p.add(2));
                    let yb2 = _mm_loadu_pd(yb_p.add(4));
                    let yb3 = _mm_loadu_pd(yb_p.add(6));
                    let yb4 = _mm_loadu_pd(yb_p.add(8));
                    let yb5 = _mm_loadu_pd(yb_p.add(10));
                    let yb6 = _mm_loadu_pd(yb_p.add(12));
                    let yb7 = _mm_loadu_pd(yb_p.add(14));
                    for j in j_border0..nb {
                        if *hb_p.add(j) == 0 {
                            continue;
                        }
                        let lb_p = l_bi_p.add(j * 8);
                        let mut be = _mm_mul_pd(_mm_loaddup_pd(lb_p), yb0);
                        let mut bo = _mm_mul_pd(_mm_loaddup_pd(lb_p.add(1)), yb1);
                        be = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(2)), yb2, be);
                        bo = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(3)), yb3, bo);
                        be = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(4)), yb4, be);
                        bo = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(5)), yb5, bo);
                        be = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(6)), yb6, be);
                        bo = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(7)), yb7, bo);
                        let jp = y_p.add(j * 2);
                        _mm_storeu_pd(jp, _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(be, bo)));
                    }
                }
                let lim = nb - 9;
                for j in (lim..nb).rev() {
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let src_p = y_p.add((j + 1) * 2);
                    let mut acc_e = _mm_setzero_pd();
                    let mut acc_o = _mm_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                        acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t + 1)), _mm_loadu_pd(src_p.add((t + 1) * 2)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                    }
                    let jp = y_p.add(j * 2);
                    _mm_storeu_pd(jp, _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(acc_e, acc_o)));
                }
                let mut w0 = _mm_loadu_pd(y_p.add(lim * 2));
                let mut w1 = _mm_loadu_pd(y_p.add((lim + 1) * 2));
                let mut w2 = _mm_loadu_pd(y_p.add((lim + 2) * 2));
                let mut w3 = _mm_loadu_pd(y_p.add((lim + 3) * 2));
                let mut w4 = _mm_loadu_pd(y_p.add((lim + 4) * 2));
                let mut w5 = _mm_loadu_pd(y_p.add((lim + 5) * 2));
                let mut w6 = _mm_loadu_pd(y_p.add((lim + 6) * 2));
                let mut w7 = _mm_loadu_pd(y_p.add((lim + 7) * 2));
                let mut w8 = _mm_loadu_pd(y_p.add((lim + 8) * 2));
                for j in (0..lim).rev() {
                    let row_p = l_band_p.add(j * 9);
                    let mut acc_e = _mm_mul_pd(_mm_loaddup_pd(row_p), w0);
                    let mut acc_o = _mm_mul_pd(_mm_loaddup_pd(row_p.add(1)), w1);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(2)), w2, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(3)), w3, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(4)), w4, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(5)), w5, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(6)), w6, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(7)), w7, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(8)), w8, acc_e);
                    let jp = y_p.add(j * 2);
                    let yj = _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(acc_e, acc_o));
                    _mm_storeu_pd(jp, yj);
                    w8 = w7;
                    w7 = w6;
                    w6 = w5;
                    w5 = w4;
                    w4 = w3;
                    w3 = w2;
                    w2 = w1;
                    w1 = w0;
                    w0 = yj;
                }
            } else if bw == 9 && nb >= 10 {
                let lim = nb - 9;
                for j in (lim..nb).rev() {
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let src_p = y_p.add((j + 1) * 2);
                    let mut acc_e = _mm_setzero_pd();
                    let mut acc_o = _mm_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                        acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t + 1)), _mm_loadu_pd(src_p.add((t + 1) * 2)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                            acc_o = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b + 1)), _mm_loadu_pd(yb_p.add((b + 1) * 2)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 2);
                    _mm_storeu_pd(jp, _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(acc_e, acc_o)));
                }
                let mut w0 = _mm_loadu_pd(y_p.add(lim * 2));
                let mut w1 = _mm_loadu_pd(y_p.add((lim + 1) * 2));
                let mut w2 = _mm_loadu_pd(y_p.add((lim + 2) * 2));
                let mut w3 = _mm_loadu_pd(y_p.add((lim + 3) * 2));
                let mut w4 = _mm_loadu_pd(y_p.add((lim + 4) * 2));
                let mut w5 = _mm_loadu_pd(y_p.add((lim + 5) * 2));
                let mut w6 = _mm_loadu_pd(y_p.add((lim + 6) * 2));
                let mut w7 = _mm_loadu_pd(y_p.add((lim + 7) * 2));
                let mut w8 = _mm_loadu_pd(y_p.add((lim + 8) * 2));
                for j in (0..lim).rev() {
                    let row_p = l_band_p.add(j * 9);
                    let mut acc_e = _mm_mul_pd(_mm_loaddup_pd(row_p), w0);
                    let mut acc_o = _mm_mul_pd(_mm_loaddup_pd(row_p.add(1)), w1);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(2)), w2, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(3)), w3, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(4)), w4, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(5)), w5, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(6)), w6, acc_e);
                    acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(7)), w7, acc_o);
                    acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(8)), w8, acc_e);
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                            acc_o = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b + 1)), _mm_loadu_pd(yb_p.add((b + 1) * 2)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 2);
                    let yj = _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(acc_e, acc_o));
                    _mm_storeu_pd(jp, yj);
                    w8 = w7;
                    w7 = w6;
                    w6 = w5;
                    w5 = w4;
                    w4 = w3;
                    w3 = w2;
                    w2 = w1;
                    w1 = w0;
                    w0 = yj;
                }
            } else {
                for j in (0..nb).rev() {
                    let m_j = bw.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * bw);
                    let src_p = y_p.add((j + 1) * 2);
                    let mut acc_e = _mm_setzero_pd();
                    let mut acc_o = _mm_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                        acc_o = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t + 1)), _mm_loadu_pd(src_p.add((t + 1) * 2)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm_fmadd_pd(_mm_loaddup_pd(row_p.add(t)), _mm_loadu_pd(src_p.add(t * 2)), acc_e);
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                            acc_o = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b + 1)), _mm_loadu_pd(yb_p.add((b + 1) * 2)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm_fmadd_pd(_mm_loaddup_pd(lb_p.add(b)), _mm_loadu_pd(yb_p.add(b * 2)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 2);
                    _mm_storeu_pd(jp, _mm_sub_pd(_mm_loadu_pd(jp), _mm_add_pd(acc_e, acc_o)));
                }
            }
        }
    }

    /// Interleaved 4-column AVX2 solve over row-major `y` (`n x 4`), bit-identical per column to `solve_2cols_avx2`.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    unsafe fn solve_4cols_avx2(&self, y: &mut [f64]) {
        use std::arch::x86_64::*;

        let (n, nb, bw, p) = (self.n, self.nb, self.eff_bw, self.p);
        assert!(
            y.len() >= n * 4
                && self.inv_d.len() == n
                && self.l_band.len() == nb * bw
                && self.l_bi.len() == nb * p
                && self.s_bb.len() == p * p
                && self.has_border.len() == nb
                && self.n >= nb + p
        );
        let y_p = y.as_mut_ptr();
        let inv_d_p = self.inv_d.as_ptr();
        let l_band_p = self.l_band.as_ptr();
        let l_bi_p = self.l_bi.as_ptr();
        let s_bb_p = self.s_bb.as_ptr();
        let hb_p = self.has_border.as_ptr();

        // SAFETY: exact buffer sizes asserted above.
        unsafe {
            let yb_p = y_p.add(nb * 4);
            let mut j_border0 = 0usize;
            if bw == 9 && p == 8 && nb >= 10 {
                while j_border0 < nb && *hb_p.add(j_border0) == 0 {
                    j_border0 += 1;
                }
                let mut w0 = loadu_pd256(y_p);
                let mut w1 = loadu_pd256(y_p.add(4));
                let mut w2 = loadu_pd256(y_p.add(8));
                let mut w3 = loadu_pd256(y_p.add(12));
                let mut w4 = loadu_pd256(y_p.add(16));
                let mut w5 = loadu_pd256(y_p.add(20));
                let mut w6 = loadu_pd256(y_p.add(24));
                let mut w7 = loadu_pd256(y_p.add(28));
                let mut w8 = loadu_pd256(y_p.add(32));
                let lim = nb - 9;
                for j in 0..lim {
                    let yj = w0;
                    storeu_pd256(y_p.add(j * 4), yj);
                    let w_next = loadu_pd256(y_p.add((j + 9) * 4));
                    let row_p = l_band_p.add(j * 9);
                    w0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p), yj, w1);
                    w1 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(1)), yj, w2);
                    w2 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(2)), yj, w3);
                    w3 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(3)), yj, w4);
                    w4 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(4)), yj, w5);
                    w5 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(5)), yj, w6);
                    w6 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(6)), yj, w7);
                    w7 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(7)), yj, w8);
                    w8 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(8)), yj, w_next);
                }
                storeu_pd256(y_p.add(lim * 4), w0);
                storeu_pd256(y_p.add((lim + 1) * 4), w1);
                storeu_pd256(y_p.add((lim + 2) * 4), w2);
                storeu_pd256(y_p.add((lim + 3) * 4), w3);
                storeu_pd256(y_p.add((lim + 4) * 4), w4);
                storeu_pd256(y_p.add((lim + 5) * 4), w5);
                storeu_pd256(y_p.add((lim + 6) * 4), w6);
                storeu_pd256(y_p.add((lim + 7) * 4), w7);
                storeu_pd256(y_p.add((lim + 8) * 4), w8);
                for j in lim..nb {
                    let yj = loadu_pd256(y_p.add(j * 4));
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let dst_p = y_p.add((j + 1) * 4);
                    for t in 0..m_j {
                        let dp = dst_p.add(t * 4);
                        storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), yj, loadu_pd256(dp)));
                    }
                }
                if j_border0 < nb {
                    let mut yb0 = loadu_pd256(yb_p);
                    let mut yb1 = loadu_pd256(yb_p.add(4));
                    let mut yb2 = loadu_pd256(yb_p.add(8));
                    let mut yb3 = loadu_pd256(yb_p.add(12));
                    let mut yb4 = loadu_pd256(yb_p.add(16));
                    let mut yb5 = loadu_pd256(yb_p.add(20));
                    let mut yb6 = loadu_pd256(yb_p.add(24));
                    let mut yb7 = loadu_pd256(yb_p.add(28));
                    for j in j_border0..nb {
                        if *hb_p.add(j) == 0 {
                            continue;
                        }
                        let yj = loadu_pd256(y_p.add(j * 4));
                        let lb_p = l_bi_p.add(j * 8);
                        yb0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p), yj, yb0);
                        yb1 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(1)), yj, yb1);
                        yb2 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(2)), yj, yb2);
                        yb3 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(3)), yj, yb3);
                        yb4 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(4)), yj, yb4);
                        yb5 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(5)), yj, yb5);
                        yb6 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(6)), yj, yb6);
                        yb7 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(7)), yj, yb7);
                    }
                    storeu_pd256(yb_p, yb0);
                    storeu_pd256(yb_p.add(4), yb1);
                    storeu_pd256(yb_p.add(8), yb2);
                    storeu_pd256(yb_p.add(12), yb3);
                    storeu_pd256(yb_p.add(16), yb4);
                    storeu_pd256(yb_p.add(20), yb5);
                    storeu_pd256(yb_p.add(24), yb6);
                    storeu_pd256(yb_p.add(28), yb7);
                }
            } else if bw == 9 && nb >= 10 {
                let mut w0 = loadu_pd256(y_p);
                let mut w1 = loadu_pd256(y_p.add(4));
                let mut w2 = loadu_pd256(y_p.add(8));
                let mut w3 = loadu_pd256(y_p.add(12));
                let mut w4 = loadu_pd256(y_p.add(16));
                let mut w5 = loadu_pd256(y_p.add(20));
                let mut w6 = loadu_pd256(y_p.add(24));
                let mut w7 = loadu_pd256(y_p.add(28));
                let mut w8 = loadu_pd256(y_p.add(32));
                let lim = nb - 9;
                for j in 0..lim {
                    let yj = w0;
                    storeu_pd256(y_p.add(j * 4), yj);
                    let w_next = loadu_pd256(y_p.add((j + 9) * 4));
                    let row_p = l_band_p.add(j * 9);
                    w0 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p), yj, w1);
                    w1 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(1)), yj, w2);
                    w2 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(2)), yj, w3);
                    w3 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(3)), yj, w4);
                    w4 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(4)), yj, w5);
                    w5 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(5)), yj, w6);
                    w6 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(6)), yj, w7);
                    w7 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(7)), yj, w8);
                    w8 = _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(8)), yj, w_next);
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        for b in 0..p {
                            let dp = yb_p.add(b * 4);
                            storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), yj, loadu_pd256(dp)));
                        }
                    }
                }
                storeu_pd256(y_p.add(lim * 4), w0);
                storeu_pd256(y_p.add((lim + 1) * 4), w1);
                storeu_pd256(y_p.add((lim + 2) * 4), w2);
                storeu_pd256(y_p.add((lim + 3) * 4), w3);
                storeu_pd256(y_p.add((lim + 4) * 4), w4);
                storeu_pd256(y_p.add((lim + 5) * 4), w5);
                storeu_pd256(y_p.add((lim + 6) * 4), w6);
                storeu_pd256(y_p.add((lim + 7) * 4), w7);
                storeu_pd256(y_p.add((lim + 8) * 4), w8);
                for j in lim..nb {
                    let yj = loadu_pd256(y_p.add(j * 4));
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let dst_p = y_p.add((j + 1) * 4);
                    for t in 0..m_j {
                        let dp = dst_p.add(t * 4);
                        storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), yj, loadu_pd256(dp)));
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        for b in 0..p {
                            let dp = yb_p.add(b * 4);
                            storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), yj, loadu_pd256(dp)));
                        }
                    }
                }
            } else {
                for j in 0..nb {
                    let yj = loadu_pd256(y_p.add(j * 4));
                    let m_j = bw.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * bw);
                    let dst_p = y_p.add((j + 1) * 4);
                    for t in 0..m_j {
                        let dp = dst_p.add(t * 4);
                        storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), yj, loadu_pd256(dp)));
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        for b in 0..p {
                            let dp = yb_p.add(b * 4);
                            storeu_pd256(dp, _mm256_fnmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), yj, loadu_pd256(dp)));
                        }
                    }
                }
            }

            for b1 in 0..p {
                let yj = loadu_pd256(yb_p.add(b1 * 4));
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    let lv = _mm256_broadcast_sd(&*row_p.add(b2));
                    let dp = yb_p.add(b2 * 4);
                    storeu_pd256(dp, _mm256_fnmadd_pd(lv, yj, loadu_pd256(dp)));
                }
            }

            for i in 0..n {
                let yp = y_p.add(i * 4);
                storeu_pd256(yp, _mm256_mul_pd(loadu_pd256(yp), _mm256_broadcast_sd(&*inv_d_p.add(i))));
            }

            for b1 in (0..p).rev() {
                let mut sum = loadu_pd256(yb_p.add(b1 * 4));
                let row_p = s_bb_p.add(b1 * p);
                for b2 in b1 + 1..p {
                    let lv = _mm256_broadcast_sd(&*row_p.add(b2));
                    sum = _mm256_fnmadd_pd(lv, loadu_pd256(yb_p.add(b2 * 4)), sum);
                }
                storeu_pd256(yb_p.add(b1 * 4), sum);
            }

            if bw == 9 && p == 8 && nb >= 10 {
                if j_border0 < nb {
                    let yb0 = loadu_pd256(yb_p);
                    let yb1 = loadu_pd256(yb_p.add(4));
                    let yb2 = loadu_pd256(yb_p.add(8));
                    let yb3 = loadu_pd256(yb_p.add(12));
                    let yb4 = loadu_pd256(yb_p.add(16));
                    let yb5 = loadu_pd256(yb_p.add(20));
                    let yb6 = loadu_pd256(yb_p.add(24));
                    let yb7 = loadu_pd256(yb_p.add(28));
                    for j in j_border0..nb {
                        if *hb_p.add(j) == 0 {
                            continue;
                        }
                        let lb_p = l_bi_p.add(j * 8);
                        let mut be = _mm256_mul_pd(_mm256_broadcast_sd(&*lb_p), yb0);
                        let mut bo = _mm256_mul_pd(_mm256_broadcast_sd(&*lb_p.add(1)), yb1);
                        be = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(2)), yb2, be);
                        bo = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(3)), yb3, bo);
                        be = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(4)), yb4, be);
                        bo = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(5)), yb5, bo);
                        be = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(6)), yb6, be);
                        bo = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(7)), yb7, bo);
                        let jp = y_p.add(j * 4);
                        storeu_pd256(jp, _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(be, bo)));
                    }
                }
                let lim = nb - 9;
                for j in (lim..nb).rev() {
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let src_p = y_p.add((j + 1) * 4);
                    let mut acc_e = _mm256_setzero_pd();
                    let mut acc_o = _mm256_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                        acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t + 1)), loadu_pd256(src_p.add((t + 1) * 4)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                    }
                    let jp = y_p.add(j * 4);
                    storeu_pd256(jp, _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(acc_e, acc_o)));
                }
                let mut w0 = loadu_pd256(y_p.add(lim * 4));
                let mut w1 = loadu_pd256(y_p.add((lim + 1) * 4));
                let mut w2 = loadu_pd256(y_p.add((lim + 2) * 4));
                let mut w3 = loadu_pd256(y_p.add((lim + 3) * 4));
                let mut w4 = loadu_pd256(y_p.add((lim + 4) * 4));
                let mut w5 = loadu_pd256(y_p.add((lim + 5) * 4));
                let mut w6 = loadu_pd256(y_p.add((lim + 6) * 4));
                let mut w7 = loadu_pd256(y_p.add((lim + 7) * 4));
                let mut w8 = loadu_pd256(y_p.add((lim + 8) * 4));
                for j in (0..lim).rev() {
                    let row_p = l_band_p.add(j * 9);
                    let mut acc_e = _mm256_mul_pd(_mm256_broadcast_sd(&*row_p), w0);
                    let mut acc_o = _mm256_mul_pd(_mm256_broadcast_sd(&*row_p.add(1)), w1);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(2)), w2, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(3)), w3, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(4)), w4, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(5)), w5, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(6)), w6, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(7)), w7, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(8)), w8, acc_e);
                    let jp = y_p.add(j * 4);
                    let yj = _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(acc_e, acc_o));
                    storeu_pd256(jp, yj);
                    w8 = w7;
                    w7 = w6;
                    w6 = w5;
                    w5 = w4;
                    w4 = w3;
                    w3 = w2;
                    w2 = w1;
                    w1 = w0;
                    w0 = yj;
                }
            } else if bw == 9 && nb >= 10 {
                let lim = nb - 9;
                for j in (lim..nb).rev() {
                    let m_j = nb - 1 - j;
                    let row_p = l_band_p.add(j * 9);
                    let src_p = y_p.add((j + 1) * 4);
                    let mut acc_e = _mm256_setzero_pd();
                    let mut acc_o = _mm256_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                        acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t + 1)), loadu_pd256(src_p.add((t + 1) * 4)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                            acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b + 1)), loadu_pd256(yb_p.add((b + 1) * 4)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 4);
                    storeu_pd256(jp, _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(acc_e, acc_o)));
                }
                let mut w0 = loadu_pd256(y_p.add(lim * 4));
                let mut w1 = loadu_pd256(y_p.add((lim + 1) * 4));
                let mut w2 = loadu_pd256(y_p.add((lim + 2) * 4));
                let mut w3 = loadu_pd256(y_p.add((lim + 3) * 4));
                let mut w4 = loadu_pd256(y_p.add((lim + 4) * 4));
                let mut w5 = loadu_pd256(y_p.add((lim + 5) * 4));
                let mut w6 = loadu_pd256(y_p.add((lim + 6) * 4));
                let mut w7 = loadu_pd256(y_p.add((lim + 7) * 4));
                let mut w8 = loadu_pd256(y_p.add((lim + 8) * 4));
                for j in (0..lim).rev() {
                    let row_p = l_band_p.add(j * 9);
                    let mut acc_e = _mm256_mul_pd(_mm256_broadcast_sd(&*row_p), w0);
                    let mut acc_o = _mm256_mul_pd(_mm256_broadcast_sd(&*row_p.add(1)), w1);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(2)), w2, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(3)), w3, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(4)), w4, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(5)), w5, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(6)), w6, acc_e);
                    acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(7)), w7, acc_o);
                    acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(8)), w8, acc_e);
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                            acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b + 1)), loadu_pd256(yb_p.add((b + 1) * 4)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 4);
                    let yj = _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(acc_e, acc_o));
                    storeu_pd256(jp, yj);
                    w8 = w7;
                    w7 = w6;
                    w6 = w5;
                    w5 = w4;
                    w4 = w3;
                    w3 = w2;
                    w2 = w1;
                    w1 = w0;
                    w0 = yj;
                }
            } else {
                for j in (0..nb).rev() {
                    let m_j = bw.min(nb - 1 - j);
                    let row_p = l_band_p.add(j * bw);
                    let src_p = y_p.add((j + 1) * 4);
                    let mut acc_e = _mm256_setzero_pd();
                    let mut acc_o = _mm256_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                        acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t + 1)), loadu_pd256(src_p.add((t + 1) * 4)), acc_o);
                        t += 2;
                    }
                    if t < m_j {
                        acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*row_p.add(t)), loadu_pd256(src_p.add(t * 4)), acc_e);
                    }
                    if p > 0 && *hb_p.add(j) != 0 {
                        let lb_p = l_bi_p.add(j * p);
                        let mut b = 0usize;
                        while b + 2 <= p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                            acc_o = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b + 1)), loadu_pd256(yb_p.add((b + 1) * 4)), acc_o);
                            b += 2;
                        }
                        if b < p {
                            acc_e = _mm256_fmadd_pd(_mm256_broadcast_sd(&*lb_p.add(b)), loadu_pd256(yb_p.add(b * 4)), acc_e);
                        }
                    }
                    let jp = y_p.add(j * 4);
                    storeu_pd256(jp, _mm256_sub_pd(loadu_pd256(jp), _mm256_add_pd(acc_e, acc_o)));
                }
            }
        }
    }

    /// Solves `A z = r` in place over column-major `rhs` (`n x ncols`, using pair grouping for determinism).
    pub fn solve_mat(&self, rhs: &mut Mat<f64>, pool: &Pool) {
        let ncols = rhs.ncols();
        if self.n == 0 || ncols == 0 {
            return;
        }
        let n = self.n;
        let solve_1 = |col_slice: &mut [f64], y: &mut [f64]| {
            for i in 0..n {
                y[i] = col_slice[self.new_to_orig[i] as usize] * self.scale[i];
            }
            self.solve_1col(y);
            for i in 0..n {
                col_slice[self.new_to_orig[i] as usize] = y[i] * self.scale[i];
            }
        };
        let solve_2 = |c0: &[f64], c1: &[f64], y: &mut [f64]| -> Vec<f64> {
            for i in 0..n {
                let o = self.new_to_orig[i] as usize;
                let s = self.scale[i];
                y[i * 2] = c0[o] * s;
                y[i * 2 + 1] = c1[o] * s;
            }
            self.solve_2cols(y);
            // SAFETY: all `0..n * 2` elements are written below before being read.
            let mut out = take_f64_uninit(n * 2)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n * 2]);
            for i in 0..n {
                let o = self.new_to_orig[i] as usize;
                let s = self.scale[i];
                out[o] = y[i * 2] * s;
                out[n + o] = y[i * 2 + 1] * s;
            }
            out
        };
        if ncols == 1 {
            // SAFETY: overwritten element-by-element inside `solve_1` before being read.
            let mut y = take_f64_uninit(n)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n]);
            solve_1(rhs.col_as_slice_mut(0), &mut y);
            recycle_f64(y);
            return;
        }
        let pairs: Vec<(usize, usize)> = (0..ncols.div_ceil(2)).map(|g| (g * 2, ((g + 1) * 2).min(ncols))).collect();
        if pairs.len() <= 1 || pool.threads() <= 1 {
            #[cfg(target_arch = "x86_64")]
            let use_4 = ncols >= 4 && has_avx2_fma() && !has_avx512();
            #[cfg(not(target_arch = "x86_64"))]
            let use_4 = false;
            if use_4 {
                #[cfg(target_arch = "x86_64")]
                {
                    // SAFETY: overwritten element-by-element before being read; `solve_4cols_avx2` is bit-exact per col with `solve_2cols_avx2`.
                    let mut y4 = take_f64_uninit(n * 4)
                        .map(|u| unsafe { assume_init(u) })
                        .unwrap_or_else(|_| vec![0.0f64; n * 4]);
                    let mut c = 0usize;
                    while c + 4 <= ncols {
                        {
                            let c0 = rhs.col_as_slice(c);
                            let c1 = rhs.col_as_slice(c + 1);
                            let c2 = rhs.col_as_slice(c + 2);
                            let c3 = rhs.col_as_slice(c + 3);
                            for i in 0..n {
                                let o = self.new_to_orig[i] as usize;
                                let s = self.scale[i];
                                let b = i * 4;
                                y4[b] = c0[o] * s;
                                y4[b + 1] = c1[o] * s;
                                y4[b + 2] = c2[o] * s;
                                y4[b + 3] = c3[o] * s;
                            }
                        }
                        // SAFETY: `has_avx2_fma()` checked in `use_4`.
                        unsafe { self.solve_4cols_avx2(&mut y4) };
                        {
                            let s0 = rhs.col_as_slice_mut(c);
                            for i in 0..n {
                                s0[self.new_to_orig[i] as usize] = y4[i * 4] * self.scale[i];
                            }
                        }
                        {
                            let s1 = rhs.col_as_slice_mut(c + 1);
                            for i in 0..n {
                                s1[self.new_to_orig[i] as usize] = y4[i * 4 + 1] * self.scale[i];
                            }
                        }
                        {
                            let s2 = rhs.col_as_slice_mut(c + 2);
                            for i in 0..n {
                                s2[self.new_to_orig[i] as usize] = y4[i * 4 + 2] * self.scale[i];
                            }
                        }
                        {
                            let s3 = rhs.col_as_slice_mut(c + 3);
                            for i in 0..n {
                                s3[self.new_to_orig[i] as usize] = y4[i * 4 + 3] * self.scale[i];
                            }
                        }
                        c += 4;
                    }
                    if c + 2 <= ncols {
                        let out = solve_2(rhs.col_as_slice(c), rhs.col_as_slice(c + 1), &mut y4[..n * 2]);
                        rhs.col_as_slice_mut(c).copy_from_slice(&out[..n]);
                        rhs.col_as_slice_mut(c + 1).copy_from_slice(&out[n..]);
                        recycle_f64(out);
                        c += 2;
                    }
                    if c < ncols {
                        solve_1(rhs.col_as_slice_mut(c), &mut y4[..n]);
                    }
                    recycle_f64(y4);
                    return;
                }
            }
            // SAFETY: overwritten element-by-element inside `solve_1`/`solve_2` before being read.
            let mut y = take_f64_uninit(n * 2)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n * 2]);
            for (c0, c1) in pairs {
                if c1 - c0 == 1 {
                    solve_1(rhs.col_as_slice_mut(c0), &mut y[..n]);
                } else {
                    let out = solve_2(rhs.col_as_slice(c0), rhs.col_as_slice(c0 + 1), &mut y);
                    rhs.col_as_slice_mut(c0).copy_from_slice(&out[..n]);
                    rhs.col_as_slice_mut(c0 + 1).copy_from_slice(&out[n..]);
                    recycle_f64(out);
                }
            }
            recycle_f64(y);
        } else {
            let sols: Vec<Vec<f64>> = pool.install(|| {
                pairs
                    .par_iter()
                    .map(|&(c0, c1)| {
                        if c1 - c0 == 1 {
                            let mut col = take_f64_uninit(n)
                                .map(|u| unsafe { assume_init(u) })
                                .unwrap_or_else(|_| vec![0.0f64; n]);
                            col.copy_from_slice(rhs.col_as_slice(c0));
                            let mut y = take_f64_uninit(n)
                                .map(|u| unsafe { assume_init(u) })
                                .unwrap_or_else(|_| vec![0.0f64; n]);
                            solve_1(&mut col, &mut y);
                            recycle_f64(y);
                            col
                        } else {
                            let mut y = take_f64_uninit(n * 2)
                                .map(|u| unsafe { assume_init(u) })
                                .unwrap_or_else(|_| vec![0.0f64; n * 2]);
                            let out = solve_2(rhs.col_as_slice(c0), rhs.col_as_slice(c0 + 1), &mut y);
                            recycle_f64(y);
                            out
                        }
                    })
                    .collect()
            });
            for ((c0, c1), out) in pairs.into_iter().zip(sols) {
                if c1 - c0 == 1 {
                    rhs.col_as_slice_mut(c0).copy_from_slice(&out);
                } else {
                    rhs.col_as_slice_mut(c0).copy_from_slice(&out[..n]);
                    rhs.col_as_slice_mut(c0 + 1).copy_from_slice(&out[n..]);
                }
                recycle_f64(out);
            }
        }
    }

    /// Direct row-major strided solve (`w` columns at `[off_z + keep[i]] * w_z`),
    /// avoiding temporary `Mat` allocations on `w == 1` and `w == 2`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_strided(
        &self,
        keep: &[u32],
        r: &[f64],
        off_r: usize,
        w_r: usize,
        z: &mut [f64],
        off_z: usize,
        w_z: usize,
        w: usize,
        pool: &Pool,
    ) {
        let n = self.n;
        if n == 0 || w == 0 {
            return;
        }
        debug_assert_eq!(keep.len(), n);
        if w == 1 && w_r == 1 && w_z == 1 {
            // SAFETY: all `0..n` elements written before `solve_1col`.
            let mut y = take_f64_uninit(n)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n]);
            for i in 0..n {
                let orig = self.new_to_orig[i] as usize;
                y[i] = r[off_r + keep[orig] as usize] * self.scale[i];
            }
            self.solve_1col(&mut y);
            for i in 0..n {
                let orig = self.new_to_orig[i] as usize;
                z[off_z + keep[orig] as usize] = y[i] * self.scale[i];
            }
            recycle_f64(y);
            return;
        }
        if w == 2 && w_r == 2 && w_z == 2 {
            // SAFETY: all `0..n * 2` elements written before `solve_2cols`.
            let mut y = take_f64_uninit(n * 2)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n * 2]);
            for i in 0..n {
                let orig = self.new_to_orig[i] as usize;
                let s = self.scale[i];
                let src = (off_r + keep[orig] as usize) * 2;
                y[i * 2] = r[src] * s;
                y[i * 2 + 1] = r[src + 1] * s;
            }
            self.solve_2cols(&mut y);
            for i in 0..n {
                let orig = self.new_to_orig[i] as usize;
                let s = self.scale[i];
                let dst = (off_z + keep[orig] as usize) * 2;
                z[dst] = y[i * 2] * s;
                z[dst + 1] = y[i * 2 + 1] * s;
            }
            recycle_f64(y);
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if w >= 4 && pool.threads() <= 1 && has_avx2_fma() && !has_avx512() {
            // Bit-exact per column with `solve_2cols_avx2`; halves `l_band` passes for multi-RHS solves (e.g. Woodbury ks=10).
            let mut y4 = take_f64_uninit(n * 4)
                .map(|u| unsafe { assume_init(u) })
                .unwrap_or_else(|_| vec![0.0f64; n * 4]);
            let mut c = 0usize;
            while c + 4 <= w {
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    let s = self.scale[i];
                    let src = (off_r + keep[orig] as usize) * w_r + c;
                    let b = i * 4;
                    y4[b] = r[src] * s;
                    y4[b + 1] = r[src + 1] * s;
                    y4[b + 2] = r[src + 2] * s;
                    y4[b + 3] = r[src + 3] * s;
                }
                // SAFETY: `has_avx2_fma()` verified above.
                unsafe { self.solve_4cols_avx2(&mut y4) };
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    let s = self.scale[i];
                    let dst = (off_z + keep[orig] as usize) * w_z + c;
                    let b = i * 4;
                    z[dst] = y4[b] * s;
                    z[dst + 1] = y4[b + 1] * s;
                    z[dst + 2] = y4[b + 2] * s;
                    z[dst + 3] = y4[b + 3] * s;
                }
                c += 4;
            }
            if c + 2 <= w {
                let y2 = &mut y4[..n * 2];
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    let s = self.scale[i];
                    let src = (off_r + keep[orig] as usize) * w_r + c;
                    y2[i * 2] = r[src] * s;
                    y2[i * 2 + 1] = r[src + 1] * s;
                }
                self.solve_2cols(y2);
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    let s = self.scale[i];
                    let dst = (off_z + keep[orig] as usize) * w_z + c;
                    z[dst] = y2[i * 2] * s;
                    z[dst + 1] = y2[i * 2 + 1] * s;
                }
                c += 2;
            }
            if c < w {
                let y1 = &mut y4[..n];
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    y1[i] = r[(off_r + keep[orig] as usize) * w_r + c] * self.scale[i];
                }
                self.solve_1col(y1);
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    z[(off_z + keep[orig] as usize) * w_z + c] = y1[i] * self.scale[i];
                }
            }
            recycle_f64(y4);
            return;
        }

        let pairs: Vec<(usize, usize)> = (0..w.div_ceil(2)).map(|g| (g * 2, ((g + 1) * 2).min(w))).collect();
        let solve_pair = |&(c0, c1): &(usize, usize)| -> Vec<f64> {
            if c1 - c0 == 1 {
                let mut y = take_f64_uninit(n)
                    .map(|u| unsafe { assume_init(u) })
                    .unwrap_or_else(|_| vec![0.0f64; n]);
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    y[i] = r[(off_r + keep[orig] as usize) * w_r + c0] * self.scale[i];
                }
                self.solve_1col(&mut y);
                for i in 0..n {
                    y[i] *= self.scale[i];
                }
                y
            } else {
                let mut y = take_f64_uninit(n * 2)
                    .map(|u| unsafe { assume_init(u) })
                    .unwrap_or_else(|_| vec![0.0f64; n * 2]);
                for i in 0..n {
                    let orig = self.new_to_orig[i] as usize;
                    let s = self.scale[i];
                    let src = (off_r + keep[orig] as usize) * w_r + c0;
                    y[i * 2] = r[src] * s;
                    y[i * 2 + 1] = r[src + 1] * s;
                }
                self.solve_2cols(&mut y);
                for i in 0..n {
                    let s = self.scale[i];
                    y[i * 2] *= s;
                    y[i * 2 + 1] *= s;
                }
                y
            }
        };
        let sols: Vec<Vec<f64>> = if pairs.len() <= 1 || pool.threads() <= 1 {
            pairs.iter().map(solve_pair).collect()
        } else {
            pool.install(|| pairs.par_iter().map(solve_pair).collect())
        };
        if pool.threads() > 1
            && n >= 4096
            && pairs.len() > 1
            && (off_z + n) * w_z <= z.len()
            && keep.len() >= n
            && (0..n).all(|idx| keep[idx] as usize == idx)
        {
            let chunk_rows = n.div_ceil(pool.threads()).max(1024);
            let z_dst = &mut z[off_z * w_z..(off_z + n) * w_z];
            let o2n = &self.orig_to_new;
            pool.install(|| {
                z_dst.par_chunks_mut(chunk_rows * w_z).enumerate().for_each(|(ci, z_chunk)| {
                    let o0 = ci * chunk_rows;
                    let nr = z_chunk.len() / w_z;
                    for r_off in 0..nr {
                        let i = o2n[o0 + r_off] as usize;
                        let dst = &mut z_chunk[r_off * w_z..(r_off + 1) * w_z];
                        for (&(c0, c1), out) in pairs.iter().zip(sols.iter()) {
                            if c1 - c0 == 1 {
                                dst[c0] = out[i];
                            } else {
                                dst[c0] = out[i * 2];
                                dst[c0 + 1] = out[i * 2 + 1];
                            }
                        }
                    }
                });
            });
            for out in sols {
                recycle_f64(out);
            }
        } else {
            for ((c0, c1), out) in pairs.into_iter().zip(sols) {
                if c1 - c0 == 1 {
                    for i in 0..n {
                        let orig = self.new_to_orig[i] as usize;
                        z[(off_z + keep[orig] as usize) * w_z + c0] = out[i];
                    }
                } else {
                    for i in 0..n {
                        let orig = self.new_to_orig[i] as usize;
                        let dst = (off_z + keep[orig] as usize) * w_z + c0;
                        z[dst] = out[i * 2];
                        z[dst + 1] = out[i * 2 + 1];
                    }
                }
                recycle_f64(out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::{Csr, Ops};
    use crate::par::with_pool;
    use crate::precond::sparse_chol::SparseChol;
    use crate::rng::SplitMix64;
    use crate::structure::Block;
    use crate::Term;

    fn term(codes: Vec<u32>) -> Term {
        let g = *codes.iter().max().unwrap() as usize + 1;
        Term { factors: vec![0], codes: codes.into(), g, intercept: true, slopes: vec![], slope_vars: vec![], save: false }
    }

    fn make_raw_from_edges(n: usize, bw: usize, edges: &[(usize, usize, f64)]) -> BandBlockRaw {
        let mut band = vec![0.0f64; n * bw];
        let mut raw_out: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for &(u, v, val) in edges {
            let (lo, hi) = if u < v { (u, v) } else { (v, u) };
            let diff = hi - lo;
            if diff <= bw {
                band[lo * bw + diff - 1] += val;
            } else {
                raw_out[lo].push((hi as u32, val));
            }
        }
        let mut out_off = Vec::new();
        let mut out_lens = Vec::new();
        let mut out_pairs = Vec::new();
        let total_out: usize = raw_out.iter().map(Vec::len).sum();
        if total_out > 0 {
            out_off.push(0);
            for lst in &mut raw_out {
                lst.sort_by_key(|&(hi, _)| hi);
                out_lens.push(lst.len() as u32);
                out_pairs.extend_from_slice(lst);
                out_off.push(out_pairs.len() as u32);
            }
        }
        let mut diag = vec![0.0f64; n];
        let mut upper_nnz = 0u64;
        for lo in 0..n {
            let max_d = (n - 1 - lo).min(bw);
            let mut d_lo = 0.0f64;
            for (d, &v) in band[lo * bw..lo * bw + max_d].iter().enumerate() {
                if v != 0.0 {
                    upper_nnz += 1;
                    d_lo -= v;
                    diag[lo + 1 + d] -= v;
                }
            }
            if !out_off.is_empty() {
                let o0 = out_off[lo] as usize;
                let ol = out_lens[lo] as usize;
                upper_nnz += ol as u64;
                for &(hi, v) in &out_pairs[o0..o0 + ol] {
                    d_lo -= v;
                    diag[hi as usize] -= v;
                }
            }
            diag[lo] += d_lo;
        }
        BandBlockRaw {
            n,
            bw,
            diag,
            band,
            out_off,
            out_lens,
            out_pairs,
            upper_nnz,
            s_ls: Vec::new(),
            seg_work: 0,
        }
    }

    fn csr_matvec(csr: &Csr, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0; csr.n];
        for r in 0..csr.n {
            let mut s = 0.0;
            for e in csr.ptr[r] as usize..csr.ptr[r + 1] as usize {
                s += csr.val[e] * x[csr.col[e] as usize];
            }
            y[r] = s;
        }
        y
    }

    fn clone_raw(raw: &BandBlockRaw) -> BandBlockRaw {
        BandBlockRaw {
            n: raw.n,
            bw: raw.bw,
            diag: raw.diag.clone(),
            band: raw.band.clone(),
            out_off: raw.out_off.clone(),
            out_lens: raw.out_lens.clone(),
            out_pairs: raw.out_pairs.clone(),
            upper_nnz: raw.upper_nnz,
            s_ls: raw.s_ls.clone(),
            seg_work: raw.seg_work,
        }
    }

    #[test]
    fn pure_band_and_singular_components_match_sparse_chol() {
        with_pool(1, |pool| {
            let mut rng = SplitMix64::new(11);
            let n = 120usize;
            let mut edges = Vec::new();
            // Two disconnected components within half-bandwidth 9: 0..60 and 60..120.
            for comp in [0..60usize, 60..120usize] {
                for u in comp.start..comp.end {
                    for d in 1..=9usize {
                        if u + d < comp.end {
                            edges.push((u, u + d, -(0.2 + rng.next_f64())));
                        }
                    }
                }
            }
            let raw = make_raw_from_edges(n, 16, &edges);
            let chol = BandBorderChol::try_from_band_raw(&raw).unwrap().expect("pure band");
            assert_eq!(chol.border(), 0);
            assert_eq!(chol.eff_bw(), 9);
            let keep: Vec<u32> = (0..n as u32).collect();
            let (csr, _, _, _) = Ops::band_raw_to_csr(clone_raw(&raw), n, &keep).unwrap();
            let sp = SparseChol::try_factor(&csr, pool).unwrap().expect("sparse");

            let mut rhs = vec![0.0; n];
            let mut sum0 = 0.0;
            let mut sum1 = 0.0;
            for i in 0..n {
                let v = rng.next_f64() - 0.5;
                rhs[i] = v;
                if i < 60 {
                    sum0 += v;
                } else {
                    sum1 += v;
                }
            }
            for i in 0..60 {
                rhs[i] -= sum0 / 60.0;
            }
            for i in 60..120 {
                rhs[i] -= sum1 / 60.0;
            }

            let mut z_band = vec![0.0; n];
            chol.solve_strided(&keep, &rhs, 0, 1, &mut z_band, 0, 1, 1, pool);
            let mut sp_mat = Mat::from_fn(n, 1, |i, _| rhs[i]);
            sp.solve(&mut sp_mat);
            let r_band = csr_matvec(&csr, &z_band);
            let r_sp = csr_matvec(&csr, sp_mat.col_as_slice(0));
            let err_band = r_band.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            let err_sp = r_sp.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(err_band < 1e-11, "err_band={err_band}");
            assert!(err_sp < 1e-11, "err_sp={err_sp}");
        })
        .unwrap();
    }

    #[test]
    fn ring_border_refactor_multicomp_and_determinism() {
        let mut rng = SplitMix64::new(77);
        let n = 500usize;
        let mut edges = Vec::new();
        for u in 0..n {
            for d in 1..=9usize {
                let v = (u + d) % n;
                edges.push((u, v, -(0.5 + rng.next_f64())));
            }
        }
        let raw = make_raw_from_edges(n, 16, &edges);
        let raw_updated = {
            let updated_edges: Vec<(usize, usize, f64)> = edges.iter().map(|&(u, v, val)| (u, v, val * (0.7 + 0.6 * rng.next_f64()))).collect();
            make_raw_from_edges(n, 16, &updated_edges)
        };
        let keep: Vec<u32> = (0..n as u32).collect();
        let rhs5 = {
            let mut r = vec![0.0; n * 5];
            for c in 0..5 {
                let mut mean = 0.0;
                for i in 0..n {
                    let val = (rng.next_f64() - 0.5) * ((c + 1) as f64);
                    r[i * 5 + c] = val;
                    mean += val;
                }
                mean /= n as f64;
                for i in 0..n {
                    r[i * 5 + c] -= mean;
                }
            }
            r
        };

        let mut det = Vec::new();
        for threads in [1usize, 4] {
            with_pool(threads, |pool| {
                let mut chol = BandBorderChol::try_from_band_raw(&raw).unwrap().expect("ring border");
                assert_eq!(chol.border(), 9);
                assert_eq!(chol.eff_bw(), 9);
                assert!(chol.refactor_from_band_raw(&raw_updated).unwrap());

                let (csr, _, _, _) = Ops::band_raw_to_csr(clone_raw(&raw_updated), n, &keep).unwrap();
                let sp = SparseChol::try_factor(&csr, pool).unwrap().expect("sparse");

                for w in [1usize, 2, 5] {
                    let rhs: Vec<f64> = if w == 5 {
                        rhs5.clone()
                    } else {
                        let mut r = vec![0.0; n * w];
                        for c in 0..w {
                            for i in 0..n {
                                r[i * w + c] = rhs5[i * 5 + c];
                            }
                        }
                        r
                    };
                    let mut z = vec![0.0; n * w];
                    chol.solve_strided(&keep, &rhs, 0, w, &mut z, 0, w, w, pool);
                    let mut sp_mat = Mat::from_fn(n, w, |i, c| rhs[i * w + c]);
                    sp.solve(&mut sp_mat);

                    let mut mat2 = Mat::from_fn(n, w, |i, c| rhs[i * w + c]);
                    chol.solve_mat(&mut mat2, pool);
                    for c in 0..w {
                        let col_z: Vec<f64> = (0..n).map(|i| z[i * w + c]).collect();
                        let col_m = mat2.col_as_slice(c);
                        let az = csr_matvec(&csr, &col_z);
                        let res = az.iter().enumerate().map(|(i, &v)| (v - rhs[i * w + c]).abs()).fold(0.0, f64::max);
                        assert!(res < 1e-11, "w={w} res={res}");
                        let asp = csr_matvec(&csr, sp_mat.col_as_slice(c));
                        let diff_sp = az.iter().zip(&asp).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                        assert!(diff_sp < 1e-11, "w={w} diff_sp={diff_sp}");
                        assert!(col_z.iter().zip(col_m).all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                    if w == 5 {
                        det.push(z);
                    }
                }

                // Real 3FE ring structure test (`g2=500`, `bw=16`, `border<=32`).
                let m_obs = 6000usize;
                let f1: Vec<u32> = (0..m_obs).map(|i| (i / 4) as u32).collect();
                let s0: Vec<u32> = (0..m_obs).map(|i| (i % 5) as u32).collect();
                let f2: Vec<u32> = (0..m_obs).map(|i| ((i / 12 + (i % 7)) % 500) as u32).collect();
                let st = crate::structure::build(&[term(f1), term(s0), term(f2)], m_obs, 16, pool).unwrap();
                let ws = crate::operator::weight_state(&st, None, pool).unwrap();
                let ops = Ops { st: &st, ws: &ws };
                let ns = st.blocks.iter().take_while(|blk: &&Block| blk.small).count();
                let lk: Vec<u32> = (0..st.blocks[ns].g as u32).collect();
                let sk: Vec<u32> = (0..st.m_small).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let s_raw = ops.assemble_block1_band_raw(ns, &lk, &sk, None, u64::MAX, pool).unwrap().expect("raw");
                let c_real = BandBorderChol::try_from_band_raw(&s_raw).unwrap().expect("real ring border");
                assert!(c_real.border() <= MAX_BORDER && c_real.border() > 0);
            })
            .unwrap();
        }
        assert_eq!(det.len(), 2);
        assert!(det[0].iter().zip(&det[1]).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn band_chol_avx2_matches_scalar_across_bw_and_border() {
        let mut rng = SplitMix64::new(31415);
        for (bw, border_cnt) in [(1usize, 0usize), (5, 3), (9, 8), (16, 12)] {
            let n = 180usize;
            let mut edges = Vec::new();
            for u in 0..n {
                for d in 1..=bw {
                    if u + d < n {
                        edges.push((u, u + d, -(0.3 + rng.next_f64())));
                    }
                }
            }
            for b in 0..border_cnt {
                let u = b * 3;
                let v = (u + bw + 20 + b * 2) % n;
                if u != v {
                    edges.push((u, v, -(0.4 + rng.next_f64())));
                }
            }
            let raw = make_raw_from_edges(n, 16.max(bw), &edges);
            let Some(mut chol_sc) = BandBorderChol::try_from_band_raw(&raw).unwrap() else {
                continue;
            };
            let chol_avx = BandBorderChol::try_from_band_raw(&raw).unwrap().unwrap();
            assert!(chol_sc.refactor_from_band_raw(&raw).unwrap());
            chol_sc.l_band.fill(0.0);
            chol_sc.l_bi.fill(0.0);
            chol_sc.s_bb.fill(0.0);
            chol_sc.has_border.fill(0);
            assert!(chol_sc.scatter_and_factor_scalar(&raw));

            let mut r1 = vec![0.0; n];
            let mut mean1 = 0.0;
            for v in &mut r1 {
                *v = rng.next_f64() - 0.5;
                mean1 += *v;
            }
            for v in &mut r1 {
                *v -= mean1 / (n as f64);
            }
            let mut y1_sc = Vec::with_capacity(n);
            let mut y1_avx = Vec::with_capacity(n);
            for i in 0..n {
                let o = chol_sc.new_to_orig[i] as usize;
                y1_sc.push(r1[o] * chol_sc.scale[i]);
                y1_avx.push(r1[o] * chol_avx.scale[i]);
            }
            chol_sc.solve_1col_scalar(&mut y1_sc);
            chol_avx.solve_1col(&mut y1_avx);
            let norm1 = y1_sc.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let d1 = y1_sc.iter().zip(&y1_avx).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(d1 <= 1e-12 * norm1, "bw={bw} border={border_cnt} d1={d1} norm1={norm1}");

            let mut y2_sc = vec![0.0; n * 2];
            let mut y2_avx = vec![0.0; n * 2];
            for i in 0..n {
                y2_sc[i * 2] = rng.next_f64() - 0.5;
                y2_sc[i * 2 + 1] = (rng.next_f64() - 0.5) * 2.0;
                y2_avx[i * 2] = y2_sc[i * 2];
                y2_avx[i * 2 + 1] = y2_sc[i * 2 + 1];
            }
            chol_sc.solve_2cols_scalar(&mut y2_sc);
            chol_avx.solve_2cols(&mut y2_avx);
            let norm2 = y2_sc.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
            let d2 = y2_sc.iter().zip(&y2_avx).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            assert!(d2 <= 1e-12 * norm2, "bw={bw} border={border_cnt} d2={d2} norm2={norm2}");

            #[cfg(target_arch = "x86_64")]
            if has_avx2_fma() {
                let mut y2_a = vec![0.0; n * 2];
                let mut y2_b = vec![0.0; n * 2];
                let mut y4 = vec![0.0; n * 4];
                for i in 0..n {
                    let v0 = rng.next_f64() - 0.5;
                    let v1 = rng.next_f64() - 0.5;
                    let v2 = rng.next_f64() - 0.5;
                    let v3 = rng.next_f64() - 0.5;
                    y2_a[i * 2] = v0;
                    y2_a[i * 2 + 1] = v1;
                    y2_b[i * 2] = v2;
                    y2_b[i * 2 + 1] = v3;
                    y4[i * 4] = v0;
                    y4[i * 4 + 1] = v1;
                    y4[i * 4 + 2] = v2;
                    y4[i * 4 + 3] = v3;
                }
                unsafe {
                    chol_avx.solve_2cols_avx2(&mut y2_a);
                    chol_avx.solve_2cols_avx2(&mut y2_b);
                    chol_avx.solve_4cols_avx2(&mut y4);
                }
                for i in 0..n {
                    assert_eq!(y4[i * 4].to_bits(), y2_a[i * 2].to_bits());
                    assert_eq!(y4[i * 4 + 1].to_bits(), y2_a[i * 2 + 1].to_bits());
                    assert_eq!(y4[i * 4 + 2].to_bits(), y2_b[i * 2].to_bits());
                    assert_eq!(y4[i * 4 + 3].to_bits(), y2_b[i * 2 + 1].to_bits());
                }
            }
        }
    }

    #[test]
    fn p152_bw9_p8_fast_scatter_syrk_and_par_solve_strided() {
        let n = 4200usize;
        let raw_bw = 10usize;
        let mut rng = SplitMix64::new(0x152b_9008);
        let mut edges: Vec<(usize, usize, f64)> = Vec::new();
        for lo in 0..n {
            for d in 1..=9usize {
                if lo + d < n {
                    edges.push((lo, lo + d, -(0.05 + 0.02 * rng.next_f64())));
                }
            }
        }
        // 8 deterministic border hubs spread across 0..n, each with >= 2 outlier edges > raw_bw.
        let hubs = [17usize, 511, 1024, 1777, 2333, 3001, 3555, 4123];
        for (h_idx, &h) in hubs.iter().enumerate() {
            for target in [h.wrapping_add(250) % n, h.wrapping_add(997) % n, (h + 1900 + h_idx * 31) % n] {
                if target != h && h.abs_diff(target) > raw_bw {
                    edges.push((h, target, -(0.08 + 0.04 * rng.next_f64())));
                }
            }
        }
        let raw = make_raw_from_edges(n, raw_bw, &edges);
        let mut chol_avx = BandBorderChol::try_from_band_raw(&raw).unwrap().expect("bw9 p8 builds");
        assert_eq!(chol_avx.eff_bw(), 9);
        assert_eq!(chol_avx.border(), 8);

        let mut chol_sc = BandBorderChol {
            n: chol_avx.n,
            raw_bw: chol_avx.raw_bw,
            eff_bw: chol_avx.eff_bw,
            nb: chol_avx.nb,
            p: chol_avx.p,
            orig_to_new: chol_avx.orig_to_new.clone(),
            new_to_orig: chol_avx.new_to_orig.clone(),
            scale: vec![0.0; n],
            inv_d: vec![0.0; n],
            l_band: vec![0.0; chol_avx.nb * chol_avx.eff_bw],
            l_bi: vec![0.0; chol_avx.nb * chol_avx.p],
            s_bb: vec![0.0; chol_avx.p * chol_avx.p],
            has_border: vec![0u8; chol_avx.nb],
            work_diag: vec![0.0; n],
        };
        assert!(chol_sc.scatter_and_factor_scalar(&raw));

        // Verify factor match vs scalar, then refactor with perturbed weights to test overwrite with zero stale state.
        let edges2: Vec<(usize, usize, f64)> = edges.iter().map(|&(u, v, w)| (u, v, w * 0.83)).collect();
        let mut raw2 = make_raw_from_edges(n, raw_bw, &edges2);
        for v in &mut raw2.diag {
            *v *= 1.37;
        }
        assert!(chol_avx.refactor_from_band_raw(&raw2).unwrap());
        assert!(chol_sc.scatter_and_factor_scalar(&raw2));

        let d_inv = chol_sc.inv_d.iter().zip(&chol_avx.inv_d).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_inv <= 1e-12, "inv_d diff={d_inv}");
        let d_bi = chol_sc.l_bi.iter().zip(&chol_avx.l_bi).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_bi <= 1e-12, "l_bi diff={d_bi}");
        for b1 in 0..8 {
            for b2 in b1..8 {
                let diff = (chol_sc.s_bb[b1 * 8 + b2] - chol_avx.s_bb[b1 * 8 + b2]).abs();
                assert!(diff <= 1e-11, "s_bb[{b1},{b2}] diff={diff}");
            }
        }

        let w = 10usize;
        let keep: Vec<u32> = (0..n as u32).collect();
        let rhs: Vec<f64> = (0..n * w).map(|_| rng.next_f64() - 0.5).collect();
        let mut z_sc = vec![0.0; n * w];
        let mut z_t1 = vec![0.0; n * w];
        let mut z_t4 = vec![0.0; n * w];
        with_pool(1, |p1| {
            chol_sc.solve_strided(&keep, &rhs, 0, w, &mut z_sc, 0, w, w, p1);
            chol_avx.solve_strided(&keep, &rhs, 0, w, &mut z_t1, 0, w, w, p1);
        })
        .unwrap();
        with_pool(4, |p4| {
            chol_avx.solve_strided(&keep, &rhs, 0, w, &mut z_t4, 0, w, w, p4);
        })
        .unwrap();
        let norm = z_sc.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let d_sc = z_sc.iter().zip(&z_t4).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_sc <= 1e-11 * norm, "solve_strided diff={d_sc} norm={norm}");
        for (a, b) in z_t1.iter().zip(&z_t4) {
            assert_eq!(a.to_bits(), b.to_bits(), "T=1 vs T=4 solve_strided must be bit-identical");
        }

        // Negative check: non-zero entry at d = eff_bw (9) on monotone interior row must return Ok(false).
        let old_slot9 = raw2.band[100 * raw_bw + 9];
        raw2.band[100 * raw_bw + 9] = -0.1;
        assert!(!chol_avx.refactor_from_band_raw(&raw2).unwrap());
        raw2.band[100 * raw_bw + 9] = old_slot9;

        // Singular pivot check (`any_singular == true` fallback in decoupled `bw == 9 && p == 8` factor):
        // zero out an interior vertex's diagonal + incident band entries so it hits `dj <= PIVOT_TOL`.
        let mut raw_sing = raw2;
        let dead = 900usize;
        raw_sing.diag[dead] = 0.0;
        for d in 0..raw_bw {
            raw_sing.band[dead * raw_bw + d] = 0.0;
            if dead >= d + 1 {
                raw_sing.band[(dead - 1 - d) * raw_bw + d] = 0.0;
            }
        }
        assert!(chol_avx.refactor_from_band_raw(&raw_sing).unwrap());
        assert!(chol_sc.scatter_and_factor_scalar(&raw_sing));
        let d_inv_s = chol_sc.inv_d.iter().zip(&chol_avx.inv_d).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_inv_s <= 1e-12, "singular inv_d diff={d_inv_s}");
        let d_bi_s = chol_sc.l_bi.iter().zip(&chol_avx.l_bi).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_bi_s <= 1e-12, "singular l_bi diff={d_bi_s}");
        let mut z_sc_s = vec![0.0; n * w];
        let mut z_avx_s = vec![0.0; n * w];
        with_pool(1, |p1| {
            chol_sc.solve_strided(&keep, &rhs, 0, w, &mut z_sc_s, 0, w, w, p1);
            chol_avx.solve_strided(&keep, &rhs, 0, w, &mut z_avx_s, 0, w, w, p1);
        })
        .unwrap();
        let norm_s = z_sc_s.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
        let d_s = z_sc_s.iter().zip(&z_avx_s).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
        assert!(d_s <= 1e-11 * norm_s, "singular solve_strided diff={d_s} norm={norm_s}");
    }
}
