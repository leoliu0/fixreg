//! Fused single-pass direct-to-Eisenstat OLS solver for unweighted sorted-ID panels (`G2` / `G3`).
//!
//! Bypasses `compact`, `Structure` cell packing, separate `weights` / `diag`, standalone
//! Pass A, standalone `dof` bipartite scans over `Fe0`, and segment-major upper assembly:
//! reads raw codes + raw model columns, prunes singletons in place, runs one fixed-task
//! parallel segment pass emitting `(S_LL, S_LS, S_SS, rhs, g_xx, b1_gram, b1sq, ColStats, DoF)`,
//! builds `EisenstatSsor` directly, and finishes via Schur Gram + `finish_unadjusted_from_gram`.

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::Instant;

use crate::api::{Ctx, EstResult, Spec};
use crate::cg::{self, WINDOW};
use crate::dof::{Dof, DofSlot};
use crate::error::RfError;
use crate::ols;
use crate::operator::REDUNDANT;
use crate::par::{self, CHUNK, Pool, SpinBarrier};
use crate::precond::dense::Dense;
use crate::precond::eisenstat::{self, EisenstatSsor};
use crate::solve;
use crate::stats::ColStats;

/// Structural role of each absorbed factor inside [`solve_panel_eisenstat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelRole {
    /// Sorted segment factor (`indiv_id`) eliminated algebraically in O(1) per segment.
    Fe0,
    /// Small direct-table factor (`year`, `span <= 64`).
    Small,
    /// Primary large factor (`firm_id`).
    Large1,
    /// Secondary large factor (`occ_id`, optional 4-FE).
    Large2,
}

/// Estimated panel OLS output plus dropped 0-based observation indices for updating Stata `touse`.
pub struct PanelOlsOut {
    pub n_kept: usize,
    pub num_singletons: u64,
    pub dropped_0based: Vec<u32>,
    pub res: EstResult,
}

const EDGE_ZERO_TOL: f64 = 1e-14;

struct RawBufs {
    fu_s: Option<Vec<u8>>,
    fu_l1: Option<Vec<u32>>,
    fu_l2: Option<Vec<u32>>,
    model: Option<Vec<f64>>,
}

impl RawBufs {
    fn recycle_u8(slot: &mut Option<Vec<u8>>) {
        if let Some(v) = slot.take() {
            if !v.is_empty() {
                par::recycle_u8(v);
            }
        }
    }

    fn recycle_u32(slot: &mut Option<Vec<u32>>) {
        if let Some(v) = slot.take() {
            if !v.is_empty() {
                par::recycle_u32(v);
            }
        }
    }

    fn recycle_f64(slot: &mut Option<Vec<f64>>) {
        if let Some(v) = slot.take() {
            if !v.is_empty() {
                par::recycle_f64(v);
            }
        }
    }
}

impl Drop for RawBufs {
    fn drop(&mut self) {
        Self::recycle_u8(&mut self.fu_s);
        Self::recycle_u32(&mut self.fu_l1);
        Self::recycle_u32(&mut self.fu_l2);
        Self::recycle_f64(&mut self.model);
    }
}

#[derive(Clone, Copy)]
struct SyncMutU32Ptr(*mut u32);
unsafe impl Send for SyncMutU32Ptr {}
unsafe impl Sync for SyncMutU32Ptr {}

#[derive(Clone, Copy)]
struct SyncMutF64Ptr(*mut f64);
unsafe impl Send for SyncMutF64Ptr {}
unsafe impl Sync for SyncMutF64Ptr {}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T> Send for SyncMutPtr<T> {}
unsafe impl<T> Sync for SyncMutPtr<T> {}

const INV_K_LUT: [f64; 33] = [
    0.0,
    1.0 / 1.0, 1.0 / 2.0, 1.0 / 3.0, 1.0 / 4.0,
    1.0 / 5.0, 1.0 / 6.0, 1.0 / 7.0, 1.0 / 8.0,
    1.0 / 9.0, 1.0 / 10.0, 1.0 / 11.0, 1.0 / 12.0,
    1.0 / 13.0, 1.0 / 14.0, 1.0 / 15.0, 1.0 / 16.0,
    1.0 / 17.0, 1.0 / 18.0, 1.0 / 19.0, 1.0 / 20.0,
    1.0 / 21.0, 1.0 / 22.0, 1.0 / 23.0, 1.0 / 24.0,
    1.0 / 25.0, 1.0 / 26.0, 1.0 / 27.0, 1.0 / 28.0,
    1.0 / 29.0, 1.0 / 30.0, 1.0 / 31.0, 1.0 / 32.0,
];

const DIAG_K10_LUT: [f64; 11] = [
    0.0,
    1.0 - 1.0 * INV_K_LUT[10],
    2.0 - 4.0 * INV_K_LUT[10],
    3.0 - 9.0 * INV_K_LUT[10],
    4.0 - 16.0 * INV_K_LUT[10],
    5.0 - 25.0 * INV_K_LUT[10],
    6.0 - 36.0 * INV_K_LUT[10],
    7.0 - 49.0 * INV_K_LUT[10],
    8.0 - 64.0 * INV_K_LUT[10],
    9.0 - 81.0 * INV_K_LUT[10],
    10.0 - 100.0 * INV_K_LUT[10],
];

const M_K10_LUT: [f64; 11] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];

trait K10Avx512Acc: Copy {
    /// # Safety
    /// Caller guarantees valid readable `mptr[..20]`, writable `dptr[..20]` when `store_d`, and valid `seg_sum_ptr[..2]`.
    unsafe fn step_k10(
        &mut self,
        mptr: *const f64,
        dptr: *mut f64,
        add_rhs: bool,
        store_d: bool,
        seg_sum_ptr: *mut f64,
    );
    /// # Safety
    /// Caller guarantees valid `rhs_ptr[..20]` if `rhs` was added, and valid `sum_d_out[..2]`, `r2_out[..2]`, `gd_out[..2]`.
    unsafe fn flush(
        &self,
        rhs_ptr: *mut f64,
        sum_d_out: *mut f64,
        r2_out: *mut f64,
        gd_out: *mut f64,
        g01_out: &mut f64,
    ) -> bool;
}

#[derive(Clone, Copy)]
struct NoopK10Acc;

impl K10Avx512Acc for NoopK10Acc {
    #[inline(always)]
    unsafe fn step_k10(&mut self, _mptr: *const f64, _dptr: *mut f64, _add_rhs: bool, _store_d: bool, _seg_sum_ptr: *mut f64) {}

    #[inline(always)]
    unsafe fn flush(&self, _rhs_ptr: *mut f64, _sum_d_out: *mut f64, _r2_out: *mut f64, _gd_out: *mut f64, _g01_out: &mut f64) -> bool {
        false
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Avx512K10Acc {
    vc0_8: std::arch::x86_64::__m512d,
    rhs0: std::arch::x86_64::__m512d,
    rhs1: std::arch::x86_64::__m512d,
    rhs2: std::arch::x86_64::__m256d,
    r2_8: std::arch::x86_64::__m512d,
    gd_8: std::arch::x86_64::__m512d,
    g01_8: std::arch::x86_64::__m512d,
    sum_d2: std::arch::x86_64::__m128d,
    used_k10: bool,
    used_rhs: bool,
}

#[cfg(target_arch = "x86_64")]
impl Avx512K10Acc {
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn new(c0_ptr: *const f64) -> Self {
        use std::arch::x86_64::*;
        // SAFETY: `c0_ptr` covers at least 2 doubles and AVX-512F+DQ+VL verified.
        unsafe {
            let vc0_2 = _mm_loadu_pd(c0_ptr);
            let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
            let vc0_8 = _mm512_broadcast_f64x4(vc0_4);
            let z512 = _mm512_setzero_pd();
            let z256 = _mm256_setzero_pd();
            Self {
                vc0_8,
                rhs0: z512,
                rhs1: z512,
                rhs2: z256,
                r2_8: z512,
                gd_8: z512,
                g01_8: z512,
                sum_d2: _mm_setzero_pd(),
                used_k10: false,
                used_rhs: false,
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
impl K10Avx512Acc for Avx512K10Acc {
    #[inline(always)]
    unsafe fn step_k10(&mut self, mptr: *const f64, dptr: *mut f64, add_rhs: bool, store_d: bool, seg_sum_ptr: *mut f64) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `mptr[..20]`, `dptr[..20]` when `store_d`, and `seg_sum_ptr[..2]`.
        unsafe {
            self.used_k10 = true;
            let vc0_4 = _mm512_castpd512_pd256(self.vc0_8);
            let vz0 = _mm512_loadu_pd(mptr);
            let vz1 = _mm512_loadu_pd(mptr.add(8));
            let vz2 = _mm256_loadu_pd(mptr.add(16));
            let vd0 = _mm512_sub_pd(vz0, self.vc0_8);
            let vd1 = _mm512_sub_pd(vz1, self.vc0_8);
            let vd2 = _mm256_sub_pd(vz2, vc0_4);
            if add_rhs {
                self.used_rhs = true;
                self.rhs0 = _mm512_add_pd(self.rhs0, vd0);
                self.rhs1 = _mm512_add_pd(self.rhs1, vd1);
                self.rhs2 = _mm256_add_pd(self.rhs2, vd2);
            }
            if store_d {
                _mm512_storeu_pd(dptr, vd0);
                _mm512_storeu_pd(dptr.add(8), vd1);
                _mm256_storeu_pd(dptr.add(16), vd2);
            }
            let vs_512 = _mm512_add_pd(vd0, vd1);
            let vs_a256 = _mm256_add_pd(_mm256_add_pd(_mm512_castpd512_pd256(vs_512), _mm512_extractf64x4_pd::<1>(vs_512)), vd2);
            let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs_a256), _mm256_extractf128_pd::<1>(vs_a256));
            _mm_storeu_pd(seg_sum_ptr, vs_2);
            self.sum_d2 = _mm_add_pd(self.sum_d2, vs_2);
            let vz2_512 = _mm512_insertf64x4::<0>(_mm512_setzero_pd(), vz2);
            let vd2_512 = _mm512_insertf64x4::<0>(_mm512_setzero_pd(), vd2);
            self.r2_8 = _mm512_fmadd_pd(vz2_512, vz2_512, _mm512_fmadd_pd(vz1, vz1, _mm512_fmadd_pd(vz0, vz0, self.r2_8)));
            self.gd_8 = _mm512_fmadd_pd(vd2_512, vd2_512, _mm512_fmadd_pd(vd1, vd1, _mm512_fmadd_pd(vd0, vd0, self.gd_8)));
            self.g01_8 = _mm512_fmadd_pd(
                vd2_512,
                _mm512_permute_pd::<0x55>(vd2_512),
                _mm512_fmadd_pd(vd1, _mm512_permute_pd::<0x55>(vd1), _mm512_fmadd_pd(vd0, _mm512_permute_pd::<0x55>(vd0), self.g01_8)),
            );
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn flush(&self, rhs_ptr: *mut f64, sum_d_out: *mut f64, r2_out: *mut f64, gd_out: *mut f64, g01_out: &mut f64) -> bool {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `rhs_ptr[..20]` when `used_rhs` and 2-element output buffers.
        unsafe {
            if self.used_rhs {
                _mm512_storeu_pd(rhs_ptr, _mm512_add_pd(_mm512_loadu_pd(rhs_ptr), self.rhs0));
                _mm512_storeu_pd(rhs_ptr.add(8), _mm512_add_pd(_mm512_loadu_pd(rhs_ptr.add(8)), self.rhs1));
                _mm256_storeu_pd(rhs_ptr.add(16), _mm256_add_pd(_mm256_loadu_pd(rhs_ptr.add(16)), self.rhs2));
            }
            if self.used_k10 {
                _mm_storeu_pd(sum_d_out, self.sum_d2);
                let fold_512 = |a512: __m512d| -> __m128d {
                    let s256 = _mm256_add_pd(_mm512_castpd512_pd256(a512), _mm512_extractf64x4_pd::<1>(a512));
                    _mm_add_pd(_mm256_castpd256_pd128(s256), _mm256_extractf128_pd::<1>(s256))
                };
                _mm_storeu_pd(r2_out, fold_512(self.r2_8));
                _mm_storeu_pd(gd_out, fold_512(self.gd_8));
                *g01_out = _mm_cvtsd_f64(fold_512(self.g01_8));
                return true;
            }
            false
        }
    }
}

#[derive(Clone, Copy, Default)]
struct DenseSlot {
    sum: f64,
    stamp: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct HashSlot {
    stamp: u32,
    key: u32,
    sum: f64,
}

const _: () = assert!(std::mem::size_of::<HashSlot>() == 16 && std::mem::align_of::<HashSlot>() == 16);

struct DenseMergeScratch {
    slots: Vec<DenseSlot>,
    dense_touched: Vec<u32>,
    dense_tag: u32,
    h_slots: [HashSlot; 1024],
    h_touched: [u16; 256],
    h_tag: u32,
}

impl Default for DenseMergeScratch {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            dense_touched: Vec::new(),
            dense_tag: 0,
            h_slots: [HashSlot { stamp: 0, key: 0, sum: 0.0 }; 1024],
            h_touched: [0; 256],
            h_tag: 0,
        }
    }
}

#[derive(Default)]
struct MergeScratch {
    row_off: Vec<u32>,
    row_cur: Vec<u32>,
    pairs: Vec<(u32, f64)>,
    dense: DenseMergeScratch,
}

#[cfg(target_arch = "x86_64")]
macro_rules! write_packed64_bal_row_avx512 {
    ($bal_cnt:expr, $u_ptr:expr, $has_u:expr, $g_s:expr, $inv_gs:expr, $dst_ptr:expr) => {{
        let bal_cnt: &[u16; 16] = $bal_cnt;
        let g_s: usize = $g_s;
        let dst_ptr: *mut f64 = $dst_ptr;
        let mut tot_b = 0u32;
        for ai in 0..g_s {
            tot_b += u32::from(bal_cnt[ai]);
        }
        let b_ptr = bal_cnt.as_ptr();
        if tot_b > 0 {
            let bias_s = f64::from(tot_b) * $inv_gs;
            let vbias8 = _mm512_set1_pd(bias_s);
            let vbias4 = _mm512_castpd512_pd256(vbias8);
            let vbias2 = _mm256_castpd256_pd128(vbias4);
            if $has_u {
                let u_ptr: *const f64 = $u_ptr;
                let mut ai = 0usize;
                if g_s >= 8 {
                    let v16 = _mm_loadu_si128(b_ptr.cast::<__m128i>());
                    let v32 = _mm256_cvtepu16_epi32(v16);
                    let vf = _mm512_cvtepi32_pd(v32);
                    let res = _mm512_add_pd(_mm512_sub_pd(vf, vbias8), _mm512_loadu_pd(u_ptr));
                    _mm512_storeu_pd(dst_ptr, res);
                    ai = 8;
                }
                if g_s == 10 {
                    let b8 = f64::from(u32::from(*b_ptr.add(8)));
                    let b9 = f64::from(u32::from(*b_ptr.add(9)));
                    let vf2 = _mm_set_pd(b9, b8);
                    let res2 = _mm_add_pd(_mm_sub_pd(vf2, vbias2), _mm_loadu_pd(u_ptr.add(8)));
                    _mm_storeu_pd(dst_ptr.add(8), res2);
                } else {
                    while ai + 4 <= g_s {
                        let v16 = _mm_loadl_epi64(b_ptr.add(ai).cast::<__m128i>());
                        let v32 = _mm_cvtepu16_epi32(v16);
                        let vf = _mm256_cvtepi32_pd(v32);
                        let res = _mm256_add_pd(_mm256_sub_pd(vf, vbias4), _mm256_loadu_pd(u_ptr.add(ai)));
                        _mm256_storeu_pd(dst_ptr.add(ai), res);
                        ai += 4;
                    }
                    while ai < g_s {
                        *dst_ptr.add(ai) = (f64::from(u32::from(*b_ptr.add(ai))) - bias_s) + *u_ptr.add(ai);
                        ai += 1;
                    }
                }
            } else {
                let mut ai = 0usize;
                if g_s >= 8 {
                    let v16 = _mm_loadu_si128(b_ptr.cast::<__m128i>());
                    let v32 = _mm256_cvtepu16_epi32(v16);
                    let vf = _mm512_cvtepi32_pd(v32);
                    let res = _mm512_sub_pd(vf, vbias8);
                    _mm512_storeu_pd(dst_ptr, res);
                    ai = 8;
                }
                if g_s == 10 {
                    let b8 = f64::from(u32::from(*b_ptr.add(8)));
                    let b9 = f64::from(u32::from(*b_ptr.add(9)));
                    let res2 = _mm_sub_pd(_mm_set_pd(b9, b8), vbias2);
                    _mm_storeu_pd(dst_ptr.add(8), res2);
                } else {
                    while ai + 4 <= g_s {
                        let v16 = _mm_loadl_epi64(b_ptr.add(ai).cast::<__m128i>());
                        let v32 = _mm_cvtepu16_epi32(v16);
                        let vf = _mm256_cvtepi32_pd(v32);
                        let res = _mm256_sub_pd(vf, vbias4);
                        _mm256_storeu_pd(dst_ptr.add(ai), res);
                        ai += 4;
                    }
                    while ai < g_s {
                        *dst_ptr.add(ai) = f64::from(u32::from(*b_ptr.add(ai))) - bias_s;
                        ai += 1;
                    }
                }
            }
        } else if $has_u {
            let u_ptr: *const f64 = $u_ptr;
            if g_s == 10 {
                _mm512_storeu_pd(dst_ptr, _mm512_loadu_pd(u_ptr));
                _mm_storeu_pd(dst_ptr.add(8), _mm_loadu_pd(u_ptr.add(8)));
            } else {
                let mut ai = 0usize;
                while ai + 4 <= g_s {
                    _mm256_storeu_pd(dst_ptr.add(ai), _mm256_loadu_pd(u_ptr.add(ai)));
                    ai += 4;
                }
                while ai < g_s {
                    *dst_ptr.add(ai) = *u_ptr.add(ai);
                    ai += 1;
                }
            }
        } else if g_s == 10 {
            let z512 = _mm512_setzero_pd();
            _mm512_storeu_pd(dst_ptr, z512);
            _mm_storeu_pd(dst_ptr.add(8), _mm512_castpd512_pd128(z512));
        } else {
            let z256 = _mm256_setzero_pd();
            let mut ai = 0usize;
            while ai + 4 <= g_s {
                _mm256_storeu_pd(dst_ptr.add(ai), z256);
                ai += 4;
            }
            while ai < g_s {
                *dst_ptr.add(ai) = 0.0;
                ai += 1;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! write_packed64_bal_row_avx2 {
    ($bal_cnt:expr, $u_ptr:expr, $has_u:expr, $g_s:expr, $inv_gs:expr, $dst_ptr:expr) => {{
        let bal_cnt: &[u16; 16] = $bal_cnt;
        let g_s: usize = $g_s;
        let dst_ptr: *mut f64 = $dst_ptr;
        let mut tot_b = 0u32;
        for ai in 0..g_s {
            tot_b += u32::from(bal_cnt[ai]);
        }
        let b_ptr = bal_cnt.as_ptr();
        if tot_b > 0 {
            let bias_s = f64::from(tot_b) * $inv_gs;
            let vbias = _mm256_set1_pd(bias_s);
            if $has_u {
                let u_ptr: *const f64 = $u_ptr;
                let mut ai = 0usize;
                while ai + 4 <= g_s {
                    let v16 = _mm_loadl_epi64(b_ptr.add(ai).cast::<__m128i>());
                    let v32 = _mm_cvtepu16_epi32(v16);
                    let vf = _mm256_cvtepi32_pd(v32);
                    let res = _mm256_add_pd(_mm256_sub_pd(vf, vbias), _mm256_loadu_pd(u_ptr.add(ai)));
                    _mm256_storeu_pd(dst_ptr.add(ai), res);
                    ai += 4;
                }
                while ai < g_s {
                    *dst_ptr.add(ai) = (f64::from(u32::from(*b_ptr.add(ai))) - bias_s) + *u_ptr.add(ai);
                    ai += 1;
                }
            } else {
                let mut ai = 0usize;
                while ai + 4 <= g_s {
                    let v16 = _mm_loadl_epi64(b_ptr.add(ai).cast::<__m128i>());
                    let v32 = _mm_cvtepu16_epi32(v16);
                    let vf = _mm256_cvtepi32_pd(v32);
                    let res = _mm256_sub_pd(vf, vbias);
                    _mm256_storeu_pd(dst_ptr.add(ai), res);
                    ai += 4;
                }
                while ai < g_s {
                    *dst_ptr.add(ai) = f64::from(u32::from(*b_ptr.add(ai))) - bias_s;
                    ai += 1;
                }
            }
        } else if $has_u {
            let u_ptr: *const f64 = $u_ptr;
            let mut ai = 0usize;
            while ai + 4 <= g_s {
                _mm256_storeu_pd(dst_ptr.add(ai), _mm256_loadu_pd(u_ptr.add(ai)));
                ai += 4;
            }
            while ai < g_s {
                *dst_ptr.add(ai) = *u_ptr.add(ai);
                ai += 1;
            }
        } else {
            let z256 = _mm256_setzero_pd();
            let mut ai = 0usize;
            while ai + 4 <= g_s {
                _mm256_storeu_pd(dst_ptr.add(ai), z256);
                ai += 4;
            }
            while ai < g_s {
                *dst_ptr.add(ai) = 0.0;
                ai += 1;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compact_panel_packed64_avx512(
    nodes: &[PanelNode64],
    unbal_s_ls: Option<&[f64]>,
    all_kept: bool,
    keep_id_ref: &[u32],
    row0: usize,
    r: usize,
    g_s: usize,
    inv_gs: f64,
    d_out: &mut [MaybeUninit<f64>],
    r_out: &mut [MaybeUninit<f64>],
    s_out: &mut [MaybeUninit<f64>],
) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `g_s <= 16`, `keep_id_ref` covers `row0..row0 + nodes.len()`,
    // `d_out`, `r_out`, `s_out` fit all kept nodes, and `unbal_s_ls` (when `Some`) has `nodes.len() * g_s` elements.
    unsafe {
        let mut ii_loc = 0usize;
        let d_ptr = d_out.as_mut_ptr().cast::<f64>();
        let r_ptr = r_out.as_mut_ptr().cast::<f64>();
        let s_ptr = s_out.as_mut_ptr().cast::<f64>();
        let k_ptr = keep_id_ref.as_ptr();
        match unbal_s_ls {
            Some(uls) => {
                let uls_base = uls.as_ptr();
                for (loc, n) in nodes.iter().enumerate() {
                    if !all_kept && *k_ptr.add(row0 + loc) == u32::MAX {
                        continue;
                    }
                    *d_ptr.add(ii_loc) = n.diag;
                    let rp = r_ptr.add(ii_loc * r);
                    *rp = n.rhs[0];
                    if r >= 2 {
                        *rp.add(1) = n.rhs[1];
                    }
                    write_packed64_bal_row_avx512!(
                        &n.bal_cnt,
                        uls_base.add(loc * g_s),
                        true,
                        g_s,
                        inv_gs,
                        s_ptr.add(ii_loc * g_s)
                    );
                    ii_loc += 1;
                }
            }
            None => {
                for (loc, n) in nodes.iter().enumerate() {
                    if !all_kept && *k_ptr.add(row0 + loc) == u32::MAX {
                        continue;
                    }
                    *d_ptr.add(ii_loc) = n.diag;
                    let rp = r_ptr.add(ii_loc * r);
                    *rp = n.rhs[0];
                    if r >= 2 {
                        *rp.add(1) = n.rhs[1];
                    }
                    write_packed64_bal_row_avx512!(
                        &n.bal_cnt,
                        std::ptr::null(),
                        false,
                        g_s,
                        inv_gs,
                        s_ptr.add(ii_loc * g_s)
                    );
                    ii_loc += 1;
                }
            }
        }
        ii_loc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compact_panel_packed64_avx2(
    nodes: &[PanelNode64],
    unbal_s_ls: Option<&[f64]>,
    all_kept: bool,
    keep_id_ref: &[u32],
    row0: usize,
    r: usize,
    g_s: usize,
    inv_gs: f64,
    d_out: &mut [MaybeUninit<f64>],
    r_out: &mut [MaybeUninit<f64>],
    s_out: &mut [MaybeUninit<f64>],
) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `g_s <= 16`, `keep_id_ref` covers `row0..row0 + nodes.len()`,
    // `d_out`, `r_out`, `s_out` fit all kept nodes, and `unbal_s_ls` (when `Some`) has `nodes.len() * g_s` elements.
    unsafe {
        let mut ii_loc = 0usize;
        let d_ptr = d_out.as_mut_ptr().cast::<f64>();
        let r_ptr = r_out.as_mut_ptr().cast::<f64>();
        let s_ptr = s_out.as_mut_ptr().cast::<f64>();
        let k_ptr = keep_id_ref.as_ptr();
        match unbal_s_ls {
            Some(uls) => {
                let uls_base = uls.as_ptr();
                for (loc, n) in nodes.iter().enumerate() {
                    if !all_kept && *k_ptr.add(row0 + loc) == u32::MAX {
                        continue;
                    }
                    *d_ptr.add(ii_loc) = n.diag;
                    let rp = r_ptr.add(ii_loc * r);
                    *rp = n.rhs[0];
                    if r >= 2 {
                        *rp.add(1) = n.rhs[1];
                    }
                    write_packed64_bal_row_avx2!(
                        &n.bal_cnt,
                        uls_base.add(loc * g_s),
                        true,
                        g_s,
                        inv_gs,
                        s_ptr.add(ii_loc * g_s)
                    );
                    ii_loc += 1;
                }
            }
            None => {
                for (loc, n) in nodes.iter().enumerate() {
                    if !all_kept && *k_ptr.add(row0 + loc) == u32::MAX {
                        continue;
                    }
                    *d_ptr.add(ii_loc) = n.diag;
                    let rp = r_ptr.add(ii_loc * r);
                    *rp = n.rhs[0];
                    if r >= 2 {
                        *rp.add(1) = n.rhs[1];
                    }
                    write_packed64_bal_row_avx2!(
                        &n.bal_cnt,
                        std::ptr::null(),
                        false,
                        g_s,
                        inv_gs,
                        s_ptr.add(ii_loc * g_s)
                    );
                    ii_loc += 1;
                }
            }
        }
        ii_loc
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compact_factb_packed64_avx512(
    nodes: *const FactBNode64,
    raw_cnt: *const u32,
    g0: usize,
    g1: usize,
    init_keep: usize,
    redundant_eps: f64,
    g_s: usize,
    ks_pad: usize,
    inv_gs: f64,
    keep_p: *mut MaybeUninit<u32>,
    inv_p: *mut MaybeUninit<f64>,
    rhs_p: *mut MaybeUninit<f64>,
    nm_p: *mut MaybeUninit<f64>,
    sls_p: *mut MaybeUninit<f64>,
) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid disjoint output slots for `[init_keep..)` and `[g0..g1]`, with `g_s <= 16`.
    unsafe {
        let mut cur_keep = init_keep;
        for g in g0..g1 {
            let node = &*nodes.add(g);
            let rc = *raw_cnt.add(g);
            if rc == 0 || !(node.diag > redundant_eps * f64::from(rc)) {
                (*keep_p.add(g)).write(u32::MAX);
                continue;
            }
            let ii = cur_keep;
            cur_keep += 1;
            (*keep_p.add(g)).write(ii as u32);
            (*inv_p.add(ii)).write(1.0 / node.diag);
            (*rhs_p.add(ii * 2)).write(node.rhs[0]);
            (*rhs_p.add(ii * 2 + 1)).write(node.rhs[1]);
            (*nm_p.add(ii)).write(f64::from(node.n_mover));
            let dst_ptr = sls_p.add(ii * ks_pad).cast::<f64>();
            write_packed64_bal_row_avx512!(&node.bal_cnt, std::ptr::null(), false, g_s, inv_gs, dst_ptr);
            for ai in g_s..ks_pad {
                *dst_ptr.add(ai) = 0.0;
            }
        }
        cur_keep
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compact_factb_packed64_avx2(
    nodes: *const FactBNode64,
    raw_cnt: *const u32,
    g0: usize,
    g1: usize,
    init_keep: usize,
    redundant_eps: f64,
    g_s: usize,
    ks_pad: usize,
    inv_gs: f64,
    keep_p: *mut MaybeUninit<u32>,
    inv_p: *mut MaybeUninit<f64>,
    rhs_p: *mut MaybeUninit<f64>,
    nm_p: *mut MaybeUninit<f64>,
    sls_p: *mut MaybeUninit<f64>,
) -> usize {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid disjoint output slots for `[init_keep..)` and `[g0..g1]`, with `g_s <= 16`.
    unsafe {
        let mut cur_keep = init_keep;
        for g in g0..g1 {
            let node = &*nodes.add(g);
            let rc = *raw_cnt.add(g);
            if rc == 0 || !(node.diag > redundant_eps * f64::from(rc)) {
                (*keep_p.add(g)).write(u32::MAX);
                continue;
            }
            let ii = cur_keep;
            cur_keep += 1;
            (*keep_p.add(g)).write(ii as u32);
            (*inv_p.add(ii)).write(1.0 / node.diag);
            (*rhs_p.add(ii * 2)).write(node.rhs[0]);
            (*rhs_p.add(ii * 2 + 1)).write(node.rhs[1]);
            (*nm_p.add(ii)).write(f64::from(node.n_mover));
            let dst_ptr = sls_p.add(ii * ks_pad).cast::<f64>();
            write_packed64_bal_row_avx2!(&node.bal_cnt, std::ptr::null(), false, g_s, inv_gs, dst_ptr);
            for ai in g_s..ks_pad {
                *dst_ptr.add(ai) = 0.0;
            }
        }
        cur_keep
    }
}

#[inline(always)]
unsafe fn dense_merge_pairs<const PREF: bool>(
    slen: usize,
    base: usize,
    tag: u32,
    dense_len: usize,
    sl_p: *const (u32, f64),
    slots_p: *mut DenseSlot,
    dt_p: *mut u32,
) -> usize {
    let mut dt_len = 0usize;
    let pref_end = if PREF { slen.saturating_sub(16) } else { 0 };
    // SAFETY: caller guarantees `base <= hi < base + dense_len` for all `0..slen`, `slots_p` covers `dense_len`, and `dt_p` covers `slen.min(dense_len)`.
    unsafe {
        for idx in 0..pref_end {
            #[cfg(target_arch = "x86_64")]
            {
                let nhi = (*sl_p.add(idx + 16)).0 as usize;
                let noff = nhi - base;
                debug_assert!(noff < dense_len);
                std::arch::x86_64::_mm_prefetch(slots_p.add(noff).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
            }
            let (hi, val) = *sl_p.add(idx);
            let off = (hi as usize) - base;
            debug_assert!(off < dense_len);
            let slot = &mut *slots_p.add(off);
            if slot.stamp != tag {
                slot.stamp = tag;
                slot.sum = val;
                *dt_p.add(dt_len) = hi;
                dt_len += 1;
            } else {
                slot.sum += val;
            }
        }
        for idx in pref_end..slen {
            let (hi, val) = *sl_p.add(idx);
            let off = (hi as usize) - base;
            debug_assert!(off < dense_len);
            let slot = &mut *slots_p.add(off);
            if slot.stamp != tag {
                slot.stamp = tag;
                slot.sum = val;
                *dt_p.add(dt_len) = hi;
                dt_len += 1;
            } else {
                slot.sum += val;
            }
        }
    }
    dt_len
}

#[inline(always)]
fn merge_row_pairs(
    g_row_keep: usize,
    nl_keep: usize,
    max_dense_span: usize,
    slice: &mut [(u32, f64)],
    sc: &mut DenseMergeScratch,
    cols: &mut Vec<u32>,
    vals: &mut Vec<f64>,
) -> u32 {
    let slen = slice.len();
    if slen == 0 {
        return 0;
    }
    let base_len = cols.len();
    debug_assert_eq!(vals.len(), base_len);
    vec_ensure_cap(cols, slen);
    vec_ensure_cap(vals, slen);
    if slen == 1 {
        let (hi, val) = slice[0];
        if val.abs() > EDGE_ZERO_TOL {
            // SAFETY: reserved at least `slen == 1` element in `cols` and `vals`.
            unsafe {
                cols.as_mut_ptr().add(base_len).write(hi);
                vals.as_mut_ptr().add(base_len).write(val);
                cols.set_len(base_len + 1);
                vals.set_len(base_len + 1);
            }
            return 1;
        }
        return 0;
    }
    if slen == 2 {
        let (h0, v0) = slice[0];
        let (h1, v1) = slice[1];
        // SAFETY: reserved at least `slen == 2` elements in `cols` and `vals`.
        unsafe {
            let cp = cols.as_mut_ptr().add(base_len);
            let vp = vals.as_mut_ptr().add(base_len);
            if h0 == h1 {
                let sum = v0 + v1;
                if sum.abs() > EDGE_ZERO_TOL {
                    cp.write(h0);
                    vp.write(sum);
                    cols.set_len(base_len + 1);
                    vals.set_len(base_len + 1);
                    return 1;
                }
                return 0;
            }
            let (lo_h, lo_v, hi_h, hi_v) = if h0 < h1 { (h0, v0, h1, v1) } else { (h1, v1, h0, v0) };
            let mut row_cnt = 0usize;
            if lo_v.abs() > EDGE_ZERO_TOL {
                cp.write(lo_h);
                vp.write(lo_v);
                row_cnt = 1;
            }
            if hi_v.abs() > EDGE_ZERO_TOL {
                cp.add(row_cnt).write(hi_h);
                vp.add(row_cnt).write(hi_v);
                row_cnt += 1;
            }
            cols.set_len(base_len + row_cnt);
            vals.set_len(base_len + row_cnt);
            return row_cnt as u32;
        }
    }
    if slen <= 8 {
        for i in 1..slen {
            let cur = slice[i];
            let mut j = i;
            while j > 0 && slice[j - 1].0 > cur.0 {
                slice[j] = slice[j - 1];
                j -= 1;
            }
            slice[j] = cur;
        }
    } else if slen <= 256 {
        if sc.h_tag == u32::MAX {
            for sl in sc.h_slots.iter_mut() {
                sl.stamp = 0;
            }
            sc.h_tag = 1;
        } else {
            sc.h_tag += 1;
        }
        let tag = sc.h_tag;
        let h_slots_p = sc.h_slots.as_mut_ptr();
        let h_touched_p = sc.h_touched.as_mut_ptr();
        let mut touched_cnt = 0usize;
        for &(hi, val) in slice.iter() {
            let mut idx = (hi.wrapping_mul(0x9E37_79B1) >> 22) as usize;
            // SAFETY: `idx` is masked to `0..1024`, table holds at most `slen <= 256 < 1024` distinct entries (<= 25% load),
            // and `sc.h_touched` has length `256 >= slen >= touched_cnt`.
            unsafe {
                loop {
                    let sl = &mut *h_slots_p.add(idx);
                    if sl.stamp != tag {
                        sl.stamp = tag;
                        sl.key = hi;
                        sl.sum = val;
                        *h_touched_p.add(touched_cnt) = idx as u16;
                        touched_cnt += 1;
                        break;
                    }
                    if sl.key == hi {
                        sl.sum += val;
                        break;
                    }
                    idx = (idx + 1) & 1023;
                }
            }
        }
        // SAFETY: at most `touched_cnt <= slen` elements written within reserved capacity.
        unsafe {
            let cp = cols.as_mut_ptr().add(base_len);
            let vp = vals.as_mut_ptr().add(base_len);
            let mut row_cnt = 0usize;
            for i in 0..touched_cnt {
                let sl = &*h_slots_p.add(*h_touched_p.add(i) as usize);
                if sl.sum.abs() > EDGE_ZERO_TOL {
                    cp.add(row_cnt).write(sl.key);
                    vp.add(row_cnt).write(sl.sum);
                    row_cnt += 1;
                }
            }
            cols.set_len(base_len + row_cnt);
            vals.set_len(base_len + row_cnt);
            return row_cnt as u32;
        }
    } else {
        let span = nl_keep.saturating_sub(g_row_keep + 1);
        let dense_len = span;
        if dense_len > 0 && dense_len <= max_dense_span {
            if sc.slots.len() < dense_len {
                sc.slots.resize(dense_len, DenseSlot::default());
            }
            if sc.dense_tag == u32::MAX {
                for s in &mut sc.slots {
                    s.stamp = 0;
                }
                sc.dense_tag = 1;
            } else {
                sc.dense_tag += 1;
            }
            let tag = sc.dense_tag;
            let base = g_row_keep + 1;
            sc.dense_touched.clear();
            let max_touch = slen.min(dense_len);
            if sc.dense_touched.capacity() < max_touch {
                sc.dense_touched.reserve(max_touch);
            }
            // SAFETY: upper-triangular pairs satisfy `base <= hi < nl_keep` (`hi - base < dense_len <= sc.slots.len()`),
            // `sc.dense_touched` has capacity `>= slen.min(dense_len)`, and `cols`/`vals` have capacity `>= base_len + slen`.
            unsafe {
                let slots_p = sc.slots.as_mut_ptr();
                let dt_p = sc.dense_touched.as_mut_ptr();
                let sl_p = slice.as_ptr();
                // `dense_len <= max_dense_span <= 65_536` fits cleanly in L2/L3; unprefetched
                // sequential scan beats `_mm_prefetch` by ~9-15% across all sizes up to 65_536
                // and eliminates the duplicate inlined loop in `finish_panel_eisenstat_from_pass`.
                let dt_len = dense_merge_pairs::<false>(slen, base, tag, dense_len, sl_p, slots_p, dt_p);
                sc.dense_touched.set_len(dt_len);
                let cp = cols.as_mut_ptr().add(base_len);
                let vp = vals.as_mut_ptr().add(base_len);
                let mut row_cnt = 0usize;
                for i in 0..dt_len {
                    let hi = *dt_p.add(i);
                    let sum = (*slots_p.add((hi as usize) - base)).sum;
                    if sum.abs() > EDGE_ZERO_TOL {
                        cp.add(row_cnt).write(hi);
                        vp.add(row_cnt).write(sum);
                        row_cnt += 1;
                    }
                }
                cols.set_len(base_len + row_cnt);
                vals.set_len(base_len + row_cnt);
                return row_cnt as u32;
            }
        }
        slice.sort_by_key(|&(hi, _)| hi);
    }
    // SAFETY: at most `slen` unique merged elements written within reserved capacity.
    unsafe {
        let cp = cols.as_mut_ptr().add(base_len);
        let vp = vals.as_mut_ptr().add(base_len);
        let mut idx = 0usize;
        let mut row_cnt = 0usize;
        while idx < slen {
            let hi = slice.get_unchecked(idx).0;
            let mut sum = slice.get_unchecked(idx).1;
            idx += 1;
            while idx < slen && slice.get_unchecked(idx).0 == hi {
                sum += slice.get_unchecked(idx).1;
                idx += 1;
            }
            if sum.abs() > EDGE_ZERO_TOL {
                cp.add(row_cnt).write(hi);
                vp.add(row_cnt).write(sum);
                row_cnt += 1;
            }
        }
        cols.set_len(base_len + row_cnt);
        vals.set_len(base_len + row_cnt);
        row_cnt as u32
    }
}

#[inline(always)]
fn uf_find(parent: &mut [u32], mut x: u32) -> u32 {
    let mut p = parent[x as usize];
    if p == x {
        return x;
    }
    loop {
        let gp = parent[p as usize];
        if gp == p {
            return p;
        }
        parent[x as usize] = gp;
        x = gp;
        p = parent[x as usize];
        if p == x {
            return x;
        }
    }
}

#[inline(never)]
fn uf_union_stop(parent: &mut [u32], a: u32, b: u32, comps: &mut usize, stop_at: usize) -> bool {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra != rb {
        if ra < rb {
            parent[rb as usize] = ra;
        } else {
            parent[ra as usize] = rb;
        }
        *comps -= 1;
        if *comps <= stop_at {
            return true;
        }
    }
    false
}

#[inline(always)]
unsafe fn uf_find_fast(parent: *mut u32, mut x: u32) -> u32 {
    // SAFETY: caller guarantees `x` and all chain links are in-bounds of `parent`.
    unsafe {
        let mut p = *parent.add(x as usize);
        if p == x {
            return x;
        }
        loop {
            let gp = *parent.add(p as usize);
            if gp == p {
                return p;
            }
            *parent.add(x as usize) = gp;
            x = gp;
            p = *parent.add(x as usize);
            if p == x {
                return x;
            }
        }
    }
}

#[cold]
#[inline(never)]
fn grow_push_cold<T>(v: &mut Vec<T>, item: T) {
    v.push(item);
}

#[cold]
#[inline(never)]
fn reserve_cold<T>(v: &mut Vec<T>, extra: usize) {
    v.reserve(extra);
}

#[inline(always)]
fn vec_push_fast<T>(v: &mut Vec<T>, item: T) {
    let len = v.len();
    if len == v.capacity() {
        grow_push_cold(v, item);
        return;
    }
    // SAFETY: `len < v.capacity()`.
    unsafe {
        v.as_mut_ptr().add(len).write(item);
        v.set_len(len + 1);
    }
}

#[inline(always)]
fn vec_ensure_cap<T>(v: &mut Vec<T>, extra: usize) {
    if v.capacity() - v.len() < extra {
        reserve_cold(v, extra);
    }
}

#[inline(always)]
unsafe fn vec_push_unchecked<T>(v: &mut Vec<T>, item: T) {
    let len = v.len();
    debug_assert!(len < v.capacity());
    // SAFETY: caller ensured `len < v.capacity()` via `vec_ensure_cap`.
    unsafe {
        v.as_mut_ptr().add(len).write(item);
        v.set_len(len + 1);
    }
}

#[cold]
#[inline(never)]
fn alloc_unbal_bkt_cold(slot: &mut Option<Vec<f64>>, len: usize) -> &mut [f64] {
    slot.get_or_insert_with(|| vec![0.0f64; len]).as_mut_slice()
}

struct SmallAcc {
    sum_d: [f64; 4],
    sum_d2: [f64; 4],
    sum_raw2: [f64; 4],
    b1sq: [f64; 4],
    bal_s_cnt: u64,
    raw_pairs: u64,
    g_xx: Vec<f64>,
    b1_gram: Vec<f64>,
    s_ss: Vec<f64>,
    rhs_s: Vec<f64>,
}

impl SmallAcc {
    fn new(r: usize, g_s: usize) -> Self {
        Self {
            sum_d: [0.0; 4],
            sum_d2: [0.0; 4],
            sum_raw2: [0.0; 4],
            b1sq: [0.0; 4],
            bal_s_cnt: 0,
            raw_pairs: 0,
            g_xx: vec![0.0; r * r],
            b1_gram: vec![0.0; r * r],
            s_ss: vec![0.0; g_s * g_s],
            rhs_s: vec![0.0; g_s * r],
        }
    }

    fn fold_into(&self, dst: &mut Self, r: usize) {
        for j in 0..r {
            dst.sum_d[j] += self.sum_d[j];
            dst.sum_d2[j] += self.sum_d2[j];
            dst.sum_raw2[j] += self.sum_raw2[j];
            dst.b1sq[j] += self.b1sq[j];
        }
        dst.bal_s_cnt += self.bal_s_cnt;
        dst.raw_pairs += self.raw_pairs;
        for (a, &b) in dst.g_xx.iter_mut().zip(&self.g_xx) {
            *a += b;
        }
        for (a, &b) in dst.b1_gram.iter_mut().zip(&self.b1_gram) {
            *a += b;
        }
        for (a, &b) in dst.s_ss.iter_mut().zip(&self.s_ss) {
            *a += b;
        }
        for (a, &b) in dst.rhs_s.iter_mut().zip(&self.rhs_s) {
            *a += b;
        }
    }
}

trait MaskWord: Copy + Send + Sync {
    fn from_u64(v: u64) -> Self;
    fn to_u64(self) -> u64;
}

impl MaskWord for u32 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v as u32
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        u64::from(self)
    }
}

impl MaskWord for u64 {
    #[inline(always)]
    fn from_u64(v: u64) -> Self {
        v
    }

    #[inline(always)]
    fn to_u64(self) -> u64 {
        self
    }
}

#[derive(Clone, Copy)]
struct NodeUpd<const R: usize, M: MaskWord> {
    diag: f64,
    rhs: [f64; R],
    u: u32,
    bal_yr_mask: M,
}

struct BktLayout {
    g_l1: usize,
    g_l2: usize,
    shift_l1: u32,
    n_bkt_l1: usize,
    shift_l2: u32,
    n_bkt_l2: usize,
    direct_l2_nodes: bool,
    direct_l2_pairs: bool,
    bkt_bounds: Vec<usize>,
}

impl BktLayout {
    fn new(g_l1: usize, g_l2: usize, has_l2: bool) -> Self {
        let raw_s1 = g_l1.div_ceil(64).max(1).next_power_of_two().trailing_zeros();
        let shift_l1 = if raw_s1 > 0 && ((g_l1 - 1) >> raw_s1) + 1 < 48 { raw_s1 - 1 } else { raw_s1 };
        let n_bkt_l1 = ((g_l1 - 1) >> shift_l1) + 1;

        if !has_l2 {
            let mut bkt_bounds = Vec::with_capacity(n_bkt_l1 + 1);
            bkt_bounds.push(0);
            for bk in 0..n_bkt_l1 {
                bkt_bounds.push(((bk + 1) << shift_l1).min(g_l1));
            }
            return Self {
                g_l1,
                g_l2: 0,
                shift_l1,
                n_bkt_l1,
                shift_l2: 0,
                n_bkt_l2: 0,
                direct_l2_nodes: false,
                direct_l2_pairs: false,
                bkt_bounds,
            };
        }

        let direct_l2_nodes = g_l2 <= 1280;
        let direct_l2_pairs = g_l2 <= 256;
        let (shift_l2, n_bkt_l2) = if direct_l2_pairs {
            (0u32, 16usize.min(g_l2).max(1))
        } else {
            let raw_s2 = g_l2.div_ceil(16).max(1).next_power_of_two().trailing_zeros();
            let s2 = if raw_s2 > 0 && ((g_l2 - 1) >> raw_s2) + 1 < 12 { raw_s2 - 1 } else { raw_s2 };
            let nb2 = ((g_l2 - 1) >> s2) + 1;
            (s2, nb2)
        };
        let mut bkt_bounds = Vec::with_capacity(n_bkt_l1 + n_bkt_l2 + 1);
        bkt_bounds.push(0);
        for bk in 0..n_bkt_l1 {
            bkt_bounds.push(((bk + 1) << shift_l1).min(g_l1));
        }
        if direct_l2_pairs {
            for bk2 in 0..n_bkt_l2 {
                bkt_bounds.push(g_l1 + ((bk2 + 1) * g_l2) / n_bkt_l2);
            }
        } else {
            for bk2 in 0..n_bkt_l2 {
                bkt_bounds.push(g_l1 + ((bk2 + 1) << shift_l2).min(g_l2));
            }
        }
        Self {
            g_l1,
            g_l2,
            shift_l1,
            n_bkt_l1,
            shift_l2,
            n_bkt_l2,
            direct_l2_nodes,
            direct_l2_pairs,
            bkt_bounds,
        }
    }

    fn uniform(g_l1: usize, bkt_shift: u32) -> Self {
        let n_bkt_l1 = ((g_l1 - 1) >> bkt_shift) + 1;
        let mut bkt_bounds = Vec::with_capacity(n_bkt_l1 + 1);
        bkt_bounds.push(0);
        for bk in 0..n_bkt_l1 {
            bkt_bounds.push(((bk + 1) << bkt_shift).min(g_l1));
        }
        Self {
            g_l1,
            g_l2: 0,
            shift_l1: bkt_shift,
            n_bkt_l1,
            shift_l2: 0,
            n_bkt_l2: 0,
            direct_l2_nodes: false,
            direct_l2_pairs: false,
            bkt_bounds,
        }
    }

    #[inline(always)]
    fn n_bkt_tot(&self) -> usize {
        self.n_bkt_l1 + self.n_bkt_l2
    }

    #[inline(always)]
    fn node_bkts_len(&self) -> usize {
        if self.direct_l2_nodes { self.n_bkt_l1 } else { self.n_bkt_l1 + self.n_bkt_l2 }
    }

    #[inline(always)]
    fn pair_bkts_len(&self) -> usize {
        if self.direct_l2_pairs { self.n_bkt_l1 } else { self.n_bkt_l1 + self.n_bkt_l2 }
    }
}

struct L2NodeAcc {
    diag: Vec<f64>,
    rhs: Vec<f64>,
    bal_cnt: Vec<u32>,
    unbal_s_ls: Option<Vec<f64>>,
    g_l2: usize,
    g_s: usize,
    r: usize,
    has_avx2: bool,
}

impl L2NodeAcc {
    fn new(g_l2: usize, r: usize, g_s: usize, has_avx2: bool) -> Self {
        Self {
            diag: vec![0.0f64; g_l2],
            rhs: vec![0.0f64; g_l2 * r],
            bal_cnt: vec![0u32; g_l2 * g_s],
            unbal_s_ls: None,
            g_l2,
            g_s,
            r,
            has_avx2,
        }
    }

    fn reset(&mut self) {
        self.diag.fill(0.0);
        self.rhs.fill(0.0);
        self.bal_cnt.fill(0);
        if let Some(u) = &mut self.unbal_s_ls {
            u.fill(0.0);
        }
    }

    #[inline(always)]
    fn push_node(&mut self, u2_raw: usize, diag: f64, rhs: &[f64], bal_yr_mask: u64) {
        self.diag[u2_raw] += diag;
        let r_off = u2_raw * self.r;
        for j in 0..self.r {
            self.rhs[r_off + j] += rhs[j];
        }
        if bal_yr_mask != 0 {
            let b_off = u2_raw * self.g_s;
            add_bal_mask_u32(&mut self.bal_cnt[b_off..b_off + self.g_s], self.g_s, bal_yr_mask, self.has_avx2);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_k10_avx2(&mut self, u2_raw: usize, diag: f64, rhs0: f64, rhs1: f64, bal_yr_mask: u16) {
        // SAFETY: caller verified `u2_raw < self.g_l2`, `self.r == 2`, `self.g_s == 10`, and AVX2 enabled.
        unsafe {
            *self.diag.get_unchecked_mut(u2_raw) += diag;
            let r_off = u2_raw * 2;
            *self.rhs.get_unchecked_mut(r_off) += rhs0;
            *self.rhs.get_unchecked_mut(r_off + 1) += rhs1;
            if bal_yr_mask != 0 {
                add_bal_mask_u32_k10_inline(self.bal_cnt.as_mut_ptr().add(u2_raw * 10), u32::from(bal_yr_mask));
            }
        }
    }

    #[inline(always)]
    fn push_unbal_ls(&mut self, u2_raw: usize, col: u8, val: f64) {
        let len = self.g_l2 * self.g_s;
        let buf = if let Some(v) = self.unbal_s_ls.as_mut() {
            v.as_mut_slice()
        } else {
            alloc_unbal_bkt_cold(&mut self.unbal_s_ls, len)
        };
        buf[u2_raw * self.g_s + (col as usize)] += val;
    }

    fn fold_from(&mut self, src: &Self) {
        for (d, &s) in self.diag.iter_mut().zip(&src.diag) {
            *d += s;
        }
        for (d, &s) in self.rhs.iter_mut().zip(&src.rhs) {
            *d += s;
        }
        for (d, &s) in self.bal_cnt.iter_mut().zip(&src.bal_cnt) {
            *d += s;
        }
        if let Some(su) = &src.unbal_s_ls {
            let len = self.g_l2 * self.g_s;
            let du = self.unbal_s_ls.get_or_insert_with(|| vec![0.0f64; len]);
            for (d, &s) in du.iter_mut().zip(su) {
                *d += s;
            }
        }
    }
}

struct L2PairAcc {
    vals: Vec<f64>,
    row_off: Vec<isize>,
    g_l2: usize,
}

impl L2PairAcc {
    fn new(g_l2: usize) -> Self {
        let len = g_l2.saturating_mul(g_l2.saturating_sub(1)) / 2;
        let mut row_off = Vec::with_capacity(g_l2);
        let mut cur = 0isize;
        for u in 0..g_l2 {
            row_off.push(cur - (u as isize + 1));
            cur += (g_l2 - 1 - u) as isize;
        }
        Self {
            vals: if len > 0 { par::take_f64_zeroed(len, &Pool::serial()).unwrap_or_else(|_| vec![0.0f64; len]) } else { Vec::new() },
            row_off,
            g_l2,
        }
    }

    #[inline(always)]
    fn idx(&self, u2_lo: usize, u2_hi: usize) -> usize {
        debug_assert!(u2_lo < u2_hi && u2_hi < self.g_l2);
        (self.row_off[u2_lo] + u2_hi as isize) as usize
    }

    #[inline(always)]
    fn add_pair(&mut self, u: usize, v: usize, val: f64) {
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        let i = self.idx(lo, hi);
        self.vals[i] += val;
    }

    #[inline(always)]
    unsafe fn add_pair_unchecked(&mut self, u: usize, v: usize, val: f64) {
        let (lo, hi) = if u < v { (u, v) } else { (v, u) };
        // SAFETY: caller verified `lo < hi < self.g_l2`.
        unsafe {
            let i = (*self.row_off.get_unchecked(lo) + hi as isize) as usize;
            *self.vals.get_unchecked_mut(i) += val;
        }
    }

    fn fold_from(&mut self, src: &Self) {
        for (d, &s) in self.vals.iter_mut().zip(&src.vals) {
            *d += s;
        }
    }
}

impl Drop for L2PairAcc {
    fn drop(&mut self) {
        let v = std::mem::take(&mut self.vals);
        if !v.is_empty() {
            par::recycle_f64(v);
        }
    }
}

struct PanelPairSink<'a> {
    pair_bkts: &'a mut [Vec<(u64, f64)>],
    l2_pairs: Option<&'a mut L2PairAcc>,
    g_l1: usize,
    shift_l1: u32,
    n_bkt_l1: usize,
    shift_l2: u32,
}

impl<'a> PanelPairSink<'a> {
    fn new(pair_bkts: &'a mut [Vec<(u64, f64)>], l2_pairs: Option<&'a mut L2PairAcc>, bkt: &BktLayout) -> Self {
        Self {
            pair_bkts,
            l2_pairs,
            g_l1: bkt.g_l1,
            shift_l1: bkt.shift_l1,
            n_bkt_l1: bkt.n_bkt_l1,
            shift_l2: bkt.shift_l2,
        }
    }

    #[inline(always)]
    fn l1_bkt(&mut self, u1_lo: usize) -> &mut Vec<(u64, f64)> {
        &mut self.pair_bkts[u1_lo >> self.shift_l1]
    }

    #[inline(always)]
    fn push_l1(&mut self, u1_lo: usize, hi_global: usize, val: f64) {
        let key = ((u1_lo as u64) << 32) | (hi_global as u64);
        vec_push_fast(&mut self.pair_bkts[u1_lo >> self.shift_l1], (key, val));
    }

    #[inline(always)]
    fn push_l2(&mut self, u2a_raw: usize, u2b_raw: usize, val: f64) {
        if let Some(acc) = self.l2_pairs.as_deref_mut() {
            acc.add_pair(u2a_raw, u2b_raw, val);
        } else {
            let (lo, hi) = if u2a_raw < u2b_raw { (u2a_raw, u2b_raw) } else { (u2b_raw, u2a_raw) };
            let bk = self.n_bkt_l1 + (lo >> self.shift_l2);
            let key = (((self.g_l1 + lo) as u64) << 32) | ((self.g_l1 + hi) as u64);
            vec_push_fast(&mut self.pair_bkts[bk], (key, val));
        }
    }

    #[inline(always)]
    fn has_room_l1(&self, u1_lo: usize, need: usize) -> bool {
        let bk = u1_lo >> self.shift_l1;
        bk < self.pair_bkts.len() && self.pair_bkts[bk].len() + need <= self.pair_bkts[bk].capacity()
    }

    #[inline(always)]
    fn has_room_l2(&self, u2a_raw: usize, u2b_raw: usize, need: usize) -> bool {
        if let Some(acc) = self.l2_pairs.as_deref() {
            u2a_raw < acc.g_l2 && u2b_raw < acc.g_l2 && u2a_raw != u2b_raw
        } else {
            let lo = u2a_raw.min(u2b_raw);
            let bk = self.n_bkt_l1 + (lo >> self.shift_l2);
            bk < self.pair_bkts.len() && self.pair_bkts[bk].len() + need <= self.pair_bkts[bk].capacity()
        }
    }

    #[inline(always)]
    fn has_room_l2_node(&self, u2_raw: usize, need: usize) -> bool {
        if let Some(acc) = self.l2_pairs.as_deref() {
            u2_raw < acc.g_l2
        } else {
            let bk = self.n_bkt_l1 + (u2_raw >> self.shift_l2);
            bk < self.pair_bkts.len() && self.pair_bkts[bk].len() + need <= self.pair_bkts[bk].capacity()
        }
    }

    #[inline(always)]
    unsafe fn push_l1_unchecked(&mut self, u1_lo: usize, hi_global: usize, val: f64) {
        let key = ((u1_lo as u64) << 32) | (hi_global as u64);
        // SAFETY: caller verified `has_room_l1(u1_lo, ...)` before pushing.
        unsafe {
            vec_push_unchecked(self.pair_bkts.get_unchecked_mut(u1_lo >> self.shift_l1), (key, val));
        }
    }

    #[inline(always)]
    unsafe fn push_l2_unchecked(&mut self, u2a_raw: usize, u2b_raw: usize, val: f64) {
        // SAFETY: caller verified `has_room_l2(u2a_raw, u2b_raw, ...)` before pushing.
        unsafe {
            if let Some(acc) = self.l2_pairs.as_deref_mut() {
                acc.add_pair_unchecked(u2a_raw, u2b_raw, val);
            } else {
                let (lo, hi) = if u2a_raw < u2b_raw { (u2a_raw, u2b_raw) } else { (u2b_raw, u2a_raw) };
                let bk = self.n_bkt_l1 + (lo >> self.shift_l2);
                let key = (((self.g_l1 + lo) as u64) << 32) | ((self.g_l1 + hi) as u64);
                vec_push_unchecked(self.pair_bkts.get_unchecked_mut(bk), (key, val));
            }
        }
    }
}

trait NodeSink<const R: usize> {
    #[inline(always)]
    fn prefetch_l1(&self, _u1: usize) {}
    #[inline(always)]
    fn prefetch_l2(&self, _u2_raw: usize) {}
    #[inline(always)]
    fn supports_fast10_nocall(&self) -> bool {
        false
    }
    #[inline(always)]
    fn fast10_room_l1(&self, _u1: usize, _need: usize) -> bool {
        false
    }
    #[inline(always)]
    fn fast10_room_l2(&self, _u2_raw: usize, _need: usize) -> bool {
        false
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l1_k10_avx2(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        self.push_node_l1(u1, diag, rhs, u64::from(bal_yr_mask));
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l2_k10_avx2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        self.push_node_l2(u2_raw, diag, rhs, u64::from(bal_yr_mask));
    }
    fn push_node_l1(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64);
    fn push_unbal_ls_l1(&mut self, u1: usize, col: u8, val: f64);
    fn push_node_l2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64);
    fn push_unbal_ls_l2(&mut self, u2_raw: usize, col: u8, val: f64);
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct PanelNode64 {
    diag: f64,
    rhs: [f64; 2],
    _pad: u64,
    bal_cnt: [u16; 16],
}

const _: () = assert!(std::mem::size_of::<PanelNode64>() == 64 && std::mem::align_of::<PanelNode64>() == 64);

struct PanelNode64Sink<'a> {
    nodes: &'a mut [PanelNode64],
    unbal_bkts: Vec<Option<Vec<f64>>>,
    l2_acc: Option<L2NodeAcc>,
    g_l1: usize,
    g_s: usize,
    nl_nodes: usize,
    n_bkt_l1: usize,
    shift_l1: u32,
    shift_l2: u32,
    has_avx2: bool,
}

impl<'a> PanelNode64Sink<'a> {
    fn new(nodes: &'a mut [PanelNode64], bkt: &BktLayout, r: usize, g_s: usize, direct_l2_in_sink: bool) -> Self {
        let has_avx2 = par::has_avx2_fma();
        let l2_acc = if direct_l2_in_sink && bkt.direct_l2_nodes {
            Some(L2NodeAcc::new(bkt.g_l2, r, g_s, has_avx2))
        } else {
            None
        };
        let nl_nodes = nodes.len();
        let nb_unbal = bkt.node_bkts_len();
        Self {
            nodes,
            unbal_bkts: (0..nb_unbal).map(|_| None).collect(),
            l2_acc,
            g_l1: bkt.g_l1,
            g_s,
            nl_nodes,
            n_bkt_l1: bkt.n_bkt_l1,
            shift_l1: bkt.shift_l1,
            shift_l2: bkt.shift_l2,
            has_avx2,
        }
    }
}

impl<const R: usize> NodeSink<R> for PanelNode64Sink<'_> {
    #[inline(always)]
    fn supports_fast10_nocall(&self) -> bool {
        R == 2 && self.g_s == 10 && self.has_avx2 && self.l2_acc.as_ref().is_none_or(|l2| l2.r == 2 && l2.g_s == 10)
    }

    #[inline(always)]
    fn fast10_room_l1(&self, u1: usize, _need: usize) -> bool {
        u1 < self.nodes.len()
    }

    #[inline(always)]
    fn fast10_room_l2(&self, u2_raw: usize, _need: usize) -> bool {
        if let Some(l2) = self.l2_acc.as_ref() {
            u2_raw < l2.g_l2
        } else {
            self.g_l1 + u2_raw < self.nodes.len()
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l1_k10_avx2(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        use std::arch::x86_64::*;
        debug_assert_eq!(R, 2);
        // SAFETY: caller verified `fast10_room_l1(u1, 1)` and AVX2 enabled.
        unsafe {
            let n = self.nodes.get_unchecked_mut(u1);
            n.diag += diag;
            let rp = n.rhs.as_mut_ptr();
            _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), _mm_loadu_pd(rhs.as_ptr())));
            if bal_yr_mask != 0 {
                add_bal_mask_u16_inline(n.bal_cnt.as_mut_ptr(), bal_yr_mask);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l2_k10_avx2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        use std::arch::x86_64::*;
        debug_assert_eq!(R, 2);
        // SAFETY: caller verified `fast10_room_l2(u2_raw, 1)`, `supports_fast10_nocall()`, and AVX2 enabled.
        unsafe {
            let r0 = *rhs.get_unchecked(0);
            let r1 = *rhs.get_unchecked(1);
            if let Some(l2) = self.l2_acc.as_mut() {
                l2.push_node_k10_avx2(u2_raw, diag, r0, r1, bal_yr_mask);
                return;
            }
            let n = self.nodes.get_unchecked_mut(self.g_l1 + u2_raw);
            n.diag += diag;
            let rp = n.rhs.as_mut_ptr();
            _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), _mm_loadu_pd(rhs.as_ptr())));
            if bal_yr_mask != 0 {
                add_bal_mask_u16_inline(n.bal_cnt.as_mut_ptr(), bal_yr_mask);
            }
        }
    }

    #[inline(always)]
    fn prefetch_l1(&self, u1: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: caller passes valid node index `u1 < nodes.len()`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(self.nodes.as_ptr().add(u1).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = u1;
    }

    #[inline(always)]
    fn prefetch_l2(&self, u2_raw: usize) {
        #[cfg(target_arch = "x86_64")]
        if self.l2_acc.is_none() {
            // SAFETY: `g_l1 + u2_raw < nodes.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(self.nodes.as_ptr().add(self.g_l1 + u2_raw).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = u2_raw;
    }

    #[inline(always)]
    fn push_node_l1(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        debug_assert_eq!(R, 2);
        let n = &mut self.nodes[u1];
        n.diag += diag;
        n.rhs[0] += rhs[0];
        if R >= 2 {
            n.rhs[1] += rhs[1];
        }
        if bal_yr_mask != 0 {
            debug_assert_eq!(n.bal_cnt.as_ptr() as usize & 31, 0);
            add_bal_mask_u16(&mut n.bal_cnt, self.g_s, bal_yr_mask, self.has_avx2);
        }
    }

    #[inline(always)]
    fn push_unbal_ls_l1(&mut self, u1: usize, col: u8, val: f64) {
        let bk = u1 >> self.shift_l1;
        let row0 = bk << self.shift_l1;
        let row1 = ((bk + 1) << self.shift_l1).min(self.g_l1);
        let nr = row1 - row0;
        let slot = &mut self.unbal_bkts[bk];
        let len = nr * self.g_s;
        let buf = if let Some(v) = slot.as_mut() {
            v.as_mut_slice()
        } else {
            alloc_unbal_bkt_cold(slot, len)
        };
        buf[(u1 - row0) * self.g_s + (col as usize)] += val;
    }

    #[inline(always)]
    fn push_node_l2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_node(u2_raw, diag, &rhs, bal_yr_mask);
            return;
        }
        debug_assert_eq!(R, 2);
        let n = &mut self.nodes[self.g_l1 + u2_raw];
        n.diag += diag;
        n.rhs[0] += rhs[0];
        if R >= 2 {
            n.rhs[1] += rhs[1];
        }
        if bal_yr_mask != 0 {
            debug_assert_eq!(n.bal_cnt.as_ptr() as usize & 31, 0);
            add_bal_mask_u16(&mut n.bal_cnt, self.g_s, bal_yr_mask, self.has_avx2);
        }
    }

    #[inline(always)]
    fn push_unbal_ls_l2(&mut self, u2_raw: usize, col: u8, val: f64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_unbal_ls(u2_raw, col, val);
            return;
        }
        let u = self.g_l1 + u2_raw;
        let b2 = u2_raw >> self.shift_l2;
        let bk = self.n_bkt_l1 + b2;
        let row0 = self.g_l1 + (b2 << self.shift_l2);
        let row1 = (self.g_l1 + ((b2 + 1) << self.shift_l2)).min(self.nl_nodes);
        let nr = row1 - row0;
        let slot = &mut self.unbal_bkts[bk];
        let len = nr * self.g_s;
        let buf = if let Some(v) = slot.as_mut() {
            v.as_mut_slice()
        } else {
            alloc_unbal_bkt_cold(slot, len)
        };
        buf[(u - row0) * self.g_s + (col as usize)] += val;
    }
}

struct DirectNodeSink {
    diag: Vec<f64>,
    rhs: Vec<f64>,
    bal_cnt: Vec<u32>,
    unbal_bkts: Vec<Option<Vec<f64>>>,
    l2_acc: Option<L2NodeAcc>,
    g_l1: usize,
    g_s: usize,
    nl_nodes: usize,
    n_bkt_l1: usize,
    shift_l1: u32,
    shift_l2: u32,
    has_avx2: bool,
}

impl DirectNodeSink {
    fn new(bkt: &BktLayout, r: usize, g_s: usize, direct_l2_in_sink: bool) -> Self {
        let has_avx2 = par::has_avx2_fma();
        let l2_acc = if direct_l2_in_sink && bkt.direct_l2_nodes {
            Some(L2NodeAcc::new(bkt.g_l2, r, g_s, has_avx2))
        } else {
            None
        };
        let nl_nodes = if bkt.direct_l2_nodes { bkt.g_l1 } else { bkt.g_l1 + bkt.g_l2 };
        let nb_unbal = bkt.node_bkts_len();
        Self {
            diag: vec![0.0f64; nl_nodes],
            rhs: vec![0.0f64; nl_nodes * r],
            bal_cnt: vec![0u32; nl_nodes * g_s],
            unbal_bkts: (0..nb_unbal).map(|_| None).collect(),
            l2_acc,
            g_l1: bkt.g_l1,
            g_s,
            nl_nodes,
            n_bkt_l1: bkt.n_bkt_l1,
            shift_l1: bkt.shift_l1,
            shift_l2: bkt.shift_l2,
            has_avx2,
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn add_bal_mask_u32_k10_inline(dst: *mut u32, mask: u32) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 enabled and `dst` has at least 10 writable `u32` elements.
    unsafe {
        let vbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
        let cur = _mm256_loadu_si256(dst.cast::<__m256i>());
        let vm = _mm256_set1_epi32(mask as i32);
        let cmp = _mm256_cmpeq_epi32(_mm256_and_si256(vm, vbits), vbits);
        _mm256_storeu_si256(dst.cast::<__m256i>(), _mm256_sub_epi32(cur, cmp));
        *dst.add(8) += (mask >> 8) & 1;
        *dst.add(9) += (mask >> 9) & 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn add_bal_mask_u32_inline(dst: *mut u32, g_s: usize, mask: u32) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 enabled, `dst` has at least `g_s` `u32` elements, and `g_s <= 16`.
    unsafe {
        if g_s == 10 {
            add_bal_mask_u32_k10_inline(dst, mask);
        } else if g_s >= 8 {
            let vbits = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            let cur = _mm256_loadu_si256(dst.cast::<__m256i>());
            let vm = _mm256_set1_epi32(mask as i32);
            let cmp = _mm256_cmpeq_epi32(_mm256_and_si256(vm, vbits), vbits);
            _mm256_storeu_si256(dst.cast::<__m256i>(), _mm256_sub_epi32(cur, cmp));
            for a in 8..g_s {
                *dst.add(a) += (mask >> a) & 1;
            }
        } else {
            for a in 0..g_s {
                *dst.add(a) += (mask >> a) & 1;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_bal_mask_u32_avx2(dst: *mut u32, g_s: usize, mask: u32) {
    // SAFETY: AVX2 enabled by target_feature and caller guarantees `dst` has `g_s <= 16` elements.
    unsafe {
        add_bal_mask_u32_inline(dst, g_s, mask);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k10_change_mask_avx2(s: *const u32) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees `s` points to at least 10 readable `u32` values.
    unsafe {
        let a = _mm256_loadu_si256(s.cast::<__m256i>());
        let b = _mm256_loadu_si256(s.add(1).cast::<__m256i>());
        let eq = _mm256_cmpeq_epi32(a, b);
        let eq_mask = _mm256_movemask_ps(_mm256_castsi256_ps(eq)) as u32;
        (eq_mask ^ 0xFFu32) | (u32::from(*s.add(8) != *s.add(9)) << 8)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k10_change_mask_avx512(s: *const u32) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX-512F and `s` points to at least 10 readable `u32` values.
    unsafe {
        let v = _mm512_maskz_loadu_epi32(0x03FF, s.cast());
        let v_next = _mm512_alignr_epi32::<1>(v, v);
        _mm512_mask_cmpneq_epi32_mask(0x01FF, v, v_next) as u32
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn k10_change_mask_avx512_unmasked(s: *const u32) -> u32 {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX-512F and `s` points to at least 16 readable `u32` values.
    unsafe {
        let v = _mm512_loadu_si512(s.cast());
        let v_next = _mm512_alignr_epi32::<1>(v, v);
        _mm512_mask_cmpneq_epi32_mask(0x01FF, v, v_next) as u32
    }
}

#[inline(always)]
fn add_bal_mask_u32(dst: &mut [u32], g_s: usize, mut mask: u64, avx2: bool) {
    if mask == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if avx2 && g_s <= 16 {
        debug_assert!(dst.len() >= g_s);
        // SAFETY: `avx2` verified AVX2 support and `dst.len() >= g_s`.
        unsafe {
            add_bal_mask_u32_avx2(dst.as_mut_ptr(), g_s, mask as u32);
        }
        return;
    }
    let _ = avx2;
    while mask != 0 {
        let a = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        dst[a] += 1;
    }
}

impl<const R: usize> NodeSink<R> for DirectNodeSink {
    #[inline(always)]
    fn prefetch_l1(&self, u1: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: caller passes valid node index `u1 < diag.len()`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(self.diag.as_ptr().add(u1).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
            std::arch::x86_64::_mm_prefetch(self.rhs.as_ptr().add(u1 * R).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = u1;
    }

    #[inline(always)]
    fn prefetch_l2(&self, u2_raw: usize) {
        #[cfg(target_arch = "x86_64")]
        if self.l2_acc.is_none() {
            let u = self.g_l1 + u2_raw;
            // SAFETY: `u < diag.len()` and `u * R < rhs.len()`.
            unsafe {
                std::arch::x86_64::_mm_prefetch(self.diag.as_ptr().add(u).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                std::arch::x86_64::_mm_prefetch(self.rhs.as_ptr().add(u * R).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = u2_raw;
    }

    #[inline(always)]
    fn push_node_l1(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        self.diag[u1] += diag;
        let r_off = u1 * R;
        for j in 0..R {
            self.rhs[r_off + j] += rhs[j];
        }
        if bal_yr_mask != 0 {
            let b_off = u1 * self.g_s;
            add_bal_mask_u32(&mut self.bal_cnt[b_off..b_off + self.g_s], self.g_s, bal_yr_mask, self.has_avx2);
        }
    }

    #[inline(always)]
    fn push_unbal_ls_l1(&mut self, u1: usize, col: u8, val: f64) {
        let bk = u1 >> self.shift_l1;
        let row0 = bk << self.shift_l1;
        let row1 = ((bk + 1) << self.shift_l1).min(self.g_l1);
        let nr = row1 - row0;
        let slot = &mut self.unbal_bkts[bk];
        let len = nr * self.g_s;
        let buf = if let Some(v) = slot.as_mut() {
            v.as_mut_slice()
        } else {
            alloc_unbal_bkt_cold(slot, len)
        };
        buf[(u1 - row0) * self.g_s + (col as usize)] += val;
    }

    #[inline(always)]
    fn push_node_l2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_node(u2_raw, diag, &rhs, bal_yr_mask);
            return;
        }
        let u = self.g_l1 + u2_raw;
        self.diag[u] += diag;
        let r_off = u * R;
        for j in 0..R {
            self.rhs[r_off + j] += rhs[j];
        }
        if bal_yr_mask != 0 {
            let b_off = u * self.g_s;
            add_bal_mask_u32(&mut self.bal_cnt[b_off..b_off + self.g_s], self.g_s, bal_yr_mask, self.has_avx2);
        }
    }

    #[inline(always)]
    fn push_unbal_ls_l2(&mut self, u2_raw: usize, col: u8, val: f64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_unbal_ls(u2_raw, col, val);
            return;
        }
        let u = self.g_l1 + u2_raw;
        let b2 = u2_raw >> self.shift_l2;
        let bk = self.n_bkt_l1 + b2;
        let row0 = self.g_l1 + (b2 << self.shift_l2);
        let row1 = (self.g_l1 + ((b2 + 1) << self.shift_l2)).min(self.nl_nodes);
        let nr = row1 - row0;
        let slot = &mut self.unbal_bkts[bk];
        let len = nr * self.g_s;
        let buf = if let Some(v) = slot.as_mut() {
            v.as_mut_slice()
        } else {
            alloc_unbal_bkt_cold(slot, len)
        };
        buf[(u - row0) * self.g_s + (col as usize)] += val;
    }
}

struct BktNodeSink<const R: usize, M: MaskWord> {
    node_bkts: Vec<Vec<NodeUpd<R, M>>>,
    unbal_ls_bkts: Vec<Vec<(u64, f64)>>,
    l2_acc: Option<L2NodeAcc>,
    g_l1: usize,
    n_bkt_l1: usize,
    shift_l1: u32,
    shift_l2: u32,
}

impl<const R: usize, M: MaskWord> BktNodeSink<R, M> {
    fn new(bkt: &BktLayout, node_cap: usize, g_s: usize) -> Self {
        let nb = bkt.node_bkts_len();
        let l2_acc = if bkt.direct_l2_nodes {
            Some(L2NodeAcc::new(bkt.g_l2, R, g_s, par::has_avx2_fma()))
        } else {
            None
        };
        Self {
            node_bkts: (0..nb).map(|_| Vec::with_capacity(node_cap)).collect(),
            unbal_ls_bkts: (0..nb).map(|_| Vec::new()).collect(),
            l2_acc,
            g_l1: bkt.g_l1,
            n_bkt_l1: bkt.n_bkt_l1,
            shift_l1: bkt.shift_l1,
            shift_l2: bkt.shift_l2,
        }
    }
}

impl<const R: usize, M: MaskWord> NodeSink<R> for BktNodeSink<R, M> {
    #[inline(always)]
    fn supports_fast10_nocall(&self) -> bool {
        R == 2 && self.l2_acc.as_ref().is_none_or(|l2| l2.r == 2 && l2.g_s == 10 && l2.has_avx2)
    }

    #[inline(always)]
    fn fast10_room_l1(&self, u1: usize, need: usize) -> bool {
        let bk = u1 >> self.shift_l1;
        bk < self.node_bkts.len() && self.node_bkts[bk].len() + need <= self.node_bkts[bk].capacity()
    }

    #[inline(always)]
    fn fast10_room_l2(&self, u2_raw: usize, need: usize) -> bool {
        if let Some(l2) = self.l2_acc.as_ref() {
            u2_raw < l2.g_l2
        } else {
            let bk = self.n_bkt_l1 + (u2_raw >> self.shift_l2);
            bk < self.node_bkts.len() && self.node_bkts[bk].len() + need <= self.node_bkts[bk].capacity()
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l1_k10_avx2(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        // SAFETY: caller verified `fast10_room_l1(u1, ...)` before pushing.
        unsafe {
            vec_push_unchecked(
                self.node_bkts.get_unchecked_mut(u1 >> self.shift_l1),
                NodeUpd {
                    diag,
                    rhs,
                    u: u1 as u32,
                    bal_yr_mask: M::from_u64(u64::from(bal_yr_mask)),
                },
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_node_l2_k10_avx2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u16) {
        // SAFETY: caller verified `fast10_room_l2(u2_raw, ...)` and `supports_fast10_nocall()`.
        unsafe {
            if let Some(l2) = self.l2_acc.as_mut() {
                l2.push_node_k10_avx2(u2_raw, diag, *rhs.get_unchecked(0), *rhs.get_unchecked(1), bal_yr_mask);
                return;
            }
            let u = self.g_l1 + u2_raw;
            vec_push_unchecked(
                self.node_bkts.get_unchecked_mut(self.n_bkt_l1 + (u2_raw >> self.shift_l2)),
                NodeUpd {
                    diag,
                    rhs,
                    u: u as u32,
                    bal_yr_mask: M::from_u64(u64::from(bal_yr_mask)),
                },
            );
        }
    }

    #[inline(always)]
    fn push_node_l1(&mut self, u1: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        vec_push_fast(
            &mut self.node_bkts[u1 >> self.shift_l1],
            NodeUpd {
                diag,
                rhs,
                u: u1 as u32,
                bal_yr_mask: M::from_u64(bal_yr_mask),
            },
        );
    }

    #[inline(always)]
    fn push_unbal_ls_l1(&mut self, u1: usize, col: u8, val: f64) {
        vec_push_fast(&mut self.unbal_ls_bkts[u1 >> self.shift_l1], (((u1 as u64) << 8) | u64::from(col), val));
    }

    #[inline(always)]
    fn push_node_l2(&mut self, u2_raw: usize, diag: f64, rhs: [f64; R], bal_yr_mask: u64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_node(u2_raw, diag, &rhs, bal_yr_mask);
            return;
        }
        let u = self.g_l1 + u2_raw;
        vec_push_fast(
            &mut self.node_bkts[self.n_bkt_l1 + (u2_raw >> self.shift_l2)],
            NodeUpd {
                diag,
                rhs,
                u: u as u32,
                bal_yr_mask: M::from_u64(bal_yr_mask),
            },
        );
    }

    #[inline(always)]
    fn push_unbal_ls_l2(&mut self, u2_raw: usize, col: u8, val: f64) {
        if let Some(l2) = self.l2_acc.as_mut() {
            l2.push_unbal_ls(u2_raw, col, val);
            return;
        }
        let u = self.g_l1 + u2_raw;
        vec_push_fast(
            &mut self.unbal_ls_bkts[self.n_bkt_l1 + (u2_raw >> self.shift_l2)],
            (((u as u64) << 8) | u64::from(col), val),
        );
    }
}

struct BktNodes {
    diag_bk: Vec<f64>,
    rhs_bk: Vec<f64>,
    bal_cnt_bk: Vec<u32>,
    unbal_s_ls: Option<Vec<f64>>,
    nr_keep: usize,
    nr_keep_l1: usize,
}

enum NodesOut {
    Direct {
        diag: Vec<f64>,
        rhs: Vec<f64>,
        bal_cnt: Vec<u32>,
        unbal_bkts: Vec<Option<Vec<f64>>>,
        l2_nodes: Option<L2NodeAcc>,
        nr_keep: Vec<usize>,
        nr_keep_l1: Vec<usize>,
    },
    Bkts(Vec<BktNodes>),
    Packed64 {
        raw: Vec<f64>,
        ptr_off: usize,
        len: usize,
        unbal_bkts: Vec<Option<Vec<f64>>>,
        l2_nodes: Option<L2NodeAcc>,
        nr_keep: Vec<usize>,
        nr_keep_l1: Vec<usize>,
    },
}

impl Drop for NodesOut {
    fn drop(&mut self) {
        if let NodesOut::Packed64 { raw, .. } = self {
            let v = std::mem::take(raw);
            if !v.is_empty() {
                par::recycle_f64(v);
            }
        }
    }
}

enum NodeView<'a> {
    Generic {
        diag_bk: &'a [f64],
        rhs_bk: &'a [f64],
        bal_cnt_bk: &'a [u32],
        unbal_s_ls: Option<&'a [f64]>,
        nr_keep: usize,
    },
    Packed64 {
        nodes: &'a [PanelNode64],
        unbal_s_ls: Option<&'a [f64]>,
        nr_keep: usize,
    },
}

impl<'a> NodeView<'a> {
    #[inline(always)]
    fn nr_keep(&self) -> usize {
        match self {
            NodeView::Generic { nr_keep, .. } | NodeView::Packed64 { nr_keep, .. } => *nr_keep,
        }
    }
}

impl NodesOut {
    fn nr_keep_sums(&self) -> (usize, usize) {
        match self {
            NodesOut::Direct { nr_keep, nr_keep_l1, .. } | NodesOut::Packed64 { nr_keep, nr_keep_l1, .. } => {
                (nr_keep.iter().sum(), nr_keep_l1.iter().sum())
            }
            NodesOut::Bkts(bkts) => (bkts.iter().map(|b| b.nr_keep).sum(), bkts.iter().map(|b| b.nr_keep_l1).sum()),
        }
    }

    fn views(&self, bkt: &BktLayout, r: usize, g_s: usize) -> Vec<NodeView<'_>> {
        let nb = bkt.n_bkt_tot();
        match self {
            NodesOut::Direct {
                diag,
                rhs,
                bal_cnt,
                unbal_bkts,
                l2_nodes,
                nr_keep,
                nr_keep_l1: _,
            } => (0..nb)
                .map(|bk| {
                    let row0 = bkt.bkt_bounds[bk];
                    let row1 = bkt.bkt_bounds[bk + 1];
                    if bk >= bkt.n_bkt_l1 {
                        if let Some(l2) = l2_nodes {
                            let l2_r0 = row0 - bkt.g_l1;
                            let l2_r1 = row1 - bkt.g_l1;
                            return NodeView::Generic {
                                diag_bk: &l2.diag[l2_r0..l2_r1],
                                rhs_bk: &l2.rhs[l2_r0 * r..l2_r1 * r],
                                bal_cnt_bk: &l2.bal_cnt[l2_r0 * g_s..l2_r1 * g_s],
                                unbal_s_ls: l2.unbal_s_ls.as_ref().map(|u| &u[l2_r0 * g_s..l2_r1 * g_s]),
                                nr_keep: nr_keep[bk],
                            };
                        }
                    }
                    NodeView::Generic {
                        diag_bk: &diag[row0..row1],
                        rhs_bk: &rhs[row0 * r..row1 * r],
                        bal_cnt_bk: &bal_cnt[row0 * g_s..row1 * g_s],
                        unbal_s_ls: unbal_bkts[bk].as_deref(),
                        nr_keep: nr_keep[bk],
                    }
                })
                .collect(),
            NodesOut::Bkts(bkts) => bkts
                .iter()
                .map(|b| NodeView::Generic {
                    diag_bk: &b.diag_bk,
                    rhs_bk: &b.rhs_bk,
                    bal_cnt_bk: &b.bal_cnt_bk,
                    unbal_s_ls: b.unbal_s_ls.as_deref(),
                    nr_keep: b.nr_keep,
                })
                .collect(),
            NodesOut::Packed64 {
                raw,
                ptr_off,
                len,
                unbal_bkts,
                l2_nodes,
                nr_keep,
                nr_keep_l1: _,
            } => {
                // SAFETY: `raw` has `(len + 1) * 64` bytes aligned at `ptr_off`; all `0..len` slots initialized.
                let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + *ptr_off) as *const PanelNode64, *len) };
                (0..nb)
                    .map(|bk| {
                        let row0 = bkt.bkt_bounds[bk];
                        let row1 = bkt.bkt_bounds[bk + 1];
                        if bk >= bkt.n_bkt_l1 {
                            if let Some(l2) = l2_nodes {
                                let l2_r0 = row0 - bkt.g_l1;
                                let l2_r1 = row1 - bkt.g_l1;
                                return NodeView::Generic {
                                    diag_bk: &l2.diag[l2_r0..l2_r1],
                                    rhs_bk: &l2.rhs[l2_r0 * r..l2_r1 * r],
                                    bal_cnt_bk: &l2.bal_cnt[l2_r0 * g_s..l2_r1 * g_s],
                                    unbal_s_ls: l2.unbal_s_ls.as_ref().map(|u| &u[l2_r0 * g_s..l2_r1 * g_s]),
                                    nr_keep: nr_keep[bk],
                                };
                            }
                        }
                        NodeView::Packed64 {
                            nodes: &nodes_sl[row0..row1],
                            unbal_s_ls: unbal_bkts[bk].as_deref(),
                            nr_keep: nr_keep[bk],
                        }
                    })
                    .collect()
            }
        }
    }
}

struct PanelPassOut {
    tot_small: SmallAcc,
    nodes: NodesOut,
    all_pair_bkts: Vec<Vec<Vec<(u64, f64)>>>,
    l2_pair_accs: Vec<L2PairAcc>,
    bkt: BktLayout,
    comp_l1_l2: Option<u64>,
}

trait UfSink {
    fn is_done(&self) -> bool;
    fn union_edge(&mut self, u1_dense: usize, u2_dense: usize);
    /// Call-free fast path: handles `is_done`, `first == sy`, `first == MAX`, and `parent[f] == parent[sy]` inline.
    /// Returns `false` only when a full union-find tree merge is needed (caller falls back cleanly).
    fn try_union_edge_nocall(&mut self, u1_dense: usize, u2_dense: usize) -> bool;
}

struct L1L2Uf {
    parent: Vec<u32>,
    first: Vec<u32>,
    comps: usize,
    l2_is_small: bool,
    early_exit: bool,
}

impl L1L2Uf {
    fn new(g_l1: usize, g_l2: usize) -> Self {
        Self::new_with_exit(g_l1, g_l2, true)
    }

    fn new_with_exit(g_l1: usize, g_l2: usize, early_exit: bool) -> Self {
        let l2_is_small = g_l2 <= g_l1;
        let (n_small, n_big) = if l2_is_small { (g_l2, g_l1) } else { (g_l1, g_l2) };
        Self {
            parent: (0..n_small as u32).collect(),
            first: vec![u32::MAX; n_big],
            comps: n_small,
            l2_is_small,
            early_exit,
        }
    }
}

impl UfSink for L1L2Uf {
    #[inline(always)]
    fn is_done(&self) -> bool {
        self.early_exit && self.comps <= 1
    }

    #[inline(always)]
    fn union_edge(&mut self, u1_dense: usize, u2_dense: usize) {
        if self.early_exit && self.comps <= 1 {
            return;
        }
        let (bx, sy) = if self.l2_is_small {
            (u1_dense, u2_dense as u32)
        } else {
            (u2_dense, u1_dense as u32)
        };
        let fs = &mut self.first[bx];
        let f = *fs;
        if f == u32::MAX {
            *fs = sy;
        } else if f != sy && self.parent[f as usize] != self.parent[sy as usize] {
            uf_union_stop(&mut self.parent, f, sy, &mut self.comps, 1);
        }
    }

    #[inline(always)]
    fn try_union_edge_nocall(&mut self, u1_dense: usize, u2_dense: usize) -> bool {
        if self.early_exit && self.comps <= 1 {
            return true;
        }
        let (bx, sy) = if self.l2_is_small {
            (u1_dense, u2_dense as u32)
        } else {
            (u2_dense, u1_dense as u32)
        };
        if bx >= self.first.len() || (sy as usize) >= self.parent.len() {
            return false;
        }
        // SAFETY: `bx < self.first.len()` and `sy < self.parent.len()` checked above; every stored `f != u32::MAX` is `< self.parent.len()`.
        unsafe {
            let fs = self.first.get_unchecked_mut(bx);
            let f = *fs;
            if f == sy {
                return true;
            }
            if f == u32::MAX {
                *fs = sy;
                return true;
            }
            *self.parent.get_unchecked(f as usize) == *self.parent.get_unchecked(sy as usize)
        }
    }
}

struct ParL1L2Uf<'a> {
    first: &'a [AtomicU32],
    done: &'a AtomicBool,
    parent: Vec<u32>,
    comps: usize,
    l2_is_small: bool,
    early_exit: bool,
}

impl UfSink for ParL1L2Uf<'_> {
    #[inline(always)]
    fn is_done(&self) -> bool {
        self.early_exit && (self.comps <= 1 || self.done.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn union_edge(&mut self, u1_dense: usize, u2_dense: usize) {
        if self.early_exit && (self.comps <= 1 || self.done.load(Ordering::Relaxed)) {
            return;
        }
        let (bx, sy) = if self.l2_is_small {
            (u1_dense, u2_dense as u32)
        } else {
            (u2_dense, u1_dense as u32)
        };
        let slot = &self.first[bx];
        let f = slot.load(Ordering::Relaxed);
        if f == sy {
            return;
        }
        if f == u32::MAX {
            if let Err(other) = slot.compare_exchange(u32::MAX, sy, Ordering::Relaxed, Ordering::Relaxed) {
                if other != sy
                    && self.parent[other as usize] != self.parent[sy as usize]
                    && uf_union_stop(&mut self.parent, other, sy, &mut self.comps, 1)
                    && self.early_exit
                {
                    self.done.store(true, Ordering::Release);
                }
            }
        } else if self.parent[f as usize] != self.parent[sy as usize]
            && uf_union_stop(&mut self.parent, f, sy, &mut self.comps, 1)
            && self.early_exit
        {
            self.done.store(true, Ordering::Release);
        }
    }

    #[inline(always)]
    fn try_union_edge_nocall(&mut self, u1_dense: usize, u2_dense: usize) -> bool {
        if self.early_exit && (self.comps <= 1 || self.done.load(Ordering::Relaxed)) {
            return true;
        }
        let (bx, sy) = if self.l2_is_small {
            (u1_dense, u2_dense as u32)
        } else {
            (u2_dense, u1_dense as u32)
        };
        if bx >= self.first.len() || (sy as usize) >= self.parent.len() {
            return false;
        }
        // SAFETY: `bx < self.first.len()` and `sy < self.parent.len()` checked above; every stored `f != u32::MAX` is `< self.parent.len()`.
        unsafe {
            let slot = self.first.get_unchecked(bx);
            let f = slot.load(Ordering::Relaxed);
            if f == sy {
                return true;
            }
            if f == u32::MAX {
                match slot.compare_exchange(u32::MAX, sy, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => true,
                    Err(other) => {
                        other == sy || *self.parent.get_unchecked(other as usize) == *self.parent.get_unchecked(sy as usize)
                    }
                }
            } else {
                *self.parent.get_unchecked(f as usize) == *self.parent.get_unchecked(sy as usize)
            }
        }
    }
}

struct SegScratch {
    d_buf: Vec<f64>,
    cs: Vec<u32>,
    cl1: Vec<u32>,
    cl2: Vec<u32>,
    tmp_u32: Vec<u32>,
    u1: Vec<usize>,
    m1: Vec<f64>,
    u2: Vec<usize>,
    m2: Vec<f64>,
    co_pairs: Vec<u64>,
    rhs_many: Vec<f64>,
    ym_many: Vec<u64>,
    unbal_cnts: Vec<u32>,
    seg_cnt_s: [u32; 64],
    us: [usize; 64],
    ms: [f64; 64],
}

impl Default for SegScratch {
    fn default() -> Self {
        Self {
            d_buf: Vec::new(),
            cs: Vec::new(),
            cl1: Vec::new(),
            cl2: Vec::new(),
            tmp_u32: Vec::new(),
            u1: Vec::new(),
            m1: Vec::new(),
            u2: Vec::new(),
            m2: Vec::new(),
            co_pairs: Vec::new(),
            rhs_many: Vec::new(),
            ym_many: Vec::new(),
            unbal_cnts: Vec::new(),
            seg_cnt_s: [0u32; 64],
            us: [0usize; 64],
            ms: [0.0f64; 64],
        }
    }
}

#[derive(Clone, Copy)]
enum DistinctKind {
    One,
    Two([usize; 2], [f64; 2], u32),
    Many(usize),
}

#[inline(always)]
fn insertion_sort_u32(slice: &mut [u32]) {
    for i in 1..slice.len() {
        let cur = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1] > cur {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = cur;
    }
}

#[inline(always)]
fn distinct_from_sorted_u32(sorted: &[u32], u_out: &mut Vec<usize>, m_out: &mut Vec<f64>) -> usize {
    u_out.clear();
    m_out.clear();
    let k = sorted.len();
    let mut i = 0usize;
    while i < k {
        let v = sorted[i];
        let start = i;
        i += 1;
        while i < k && sorted[i] == v {
            i += 1;
        }
        u_out.push(v as usize);
        m_out.push((i - start) as f64);
    }
    u_out.len()
}

#[inline(always)]
fn classify_u32(src: &[u32], scratch: &mut Vec<u32>, u_out: &mut Vec<usize>, m_out: &mut Vec<f64>) -> DistinctKind {
    let k = src.len();
    let v0 = src[0];
    let mut c0 = 1u32;
    let mut i = 1usize;
    while i < k && src[i] == v0 {
        c0 += 1;
        i += 1;
    }
    if i == k {
        return DistinctKind::One;
    }
    let v1 = src[i];
    let mut c1 = 1u32;
    let mut m1_b = if i < 32 { 1u32 << i } else { 0 };
    i += 1;
    while i < k {
        let x = src[i];
        if x == v0 {
            c0 += 1;
        } else if x == v1 {
            c1 += 1;
            if i < 32 {
                m1_b |= 1u32 << i;
            }
        } else if k <= 32 {
            let mut buf = [0u32; 32];
            buf[..k].copy_from_slice(src);
            insertion_sort_u32(&mut buf[..k]);
            return DistinctKind::Many(distinct_from_sorted_u32(&buf[..k], u_out, m_out));
        } else {
            scratch.clear();
            scratch.extend_from_slice(src);
            scratch.sort_unstable();
            return DistinctKind::Many(distinct_from_sorted_u32(scratch, u_out, m_out));
        }
        i += 1;
    }
    if v0 < v1 {
        DistinctKind::Two([v0 as usize, v1 as usize], [f64::from(c0), f64::from(c1)], if k <= 32 { m1_b } else { 0 })
    } else {
        let m1_sw = if k <= 32 {
            (((1u64 << k) - 1) as u32) ^ m1_b
        } else {
            0
        };
        DistinctKind::Two([v1 as usize, v0 as usize], [f64::from(c1), f64::from(c0)], m1_sw)
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_large_block<const R: usize, const IS_L2: bool, S: NodeSink<R>>(
    kind: DistinctKind,
    k: usize,
    inv_k: f64,
    bal_s: bool,
    is_id_s: bool,
    has_multi_s: bool,
    h_s: usize,
    g_s: usize,
    task_pair_limit: u64,
    cs: &[u32],
    cl: &[u32],
    d_buf: &[f64],
    us: &[usize; 64],
    ms: &[f64; 64],
    u_many: &[usize],
    m_many: &[f64],
    rhs_many_buf: &mut Vec<f64>,
    ym_many_buf: &mut Vec<u64>,
    unbal_cnts: &mut Vec<u32>,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    raw_pairs: &mut u64,
) -> bool {
    match kind {
        DistinctKind::One => true,
        DistinctKind::Two([u0_raw, u1_raw], [m0, m1], mask_u1) => {
            let mut rhs0 = [0.0f64; R];
            let mut rhs1 = [0.0f64; R];
            let mut ym0 = 0u64;
            let mut ym1 = 0u64;
            if k <= 32 {
                let full_k = ((1u64 << k) - 1) as u32;
                let mask_u0 = full_k ^ mask_u1;
                if is_id_s {
                    ym0 = u64::from(mask_u0);
                    ym1 = u64::from(mask_u1);
                    let mut b0 = mask_u0;
                    while b0 != 0 {
                        let t = b0.trailing_zeros() as usize;
                        b0 &= b0 - 1;
                        let d_off = t * R;
                        for j in 0..R {
                            rhs0[j] += d_buf[d_off + j];
                        }
                    }
                    let mut b1 = mask_u1;
                    while b1 != 0 {
                        let t = b1.trailing_zeros() as usize;
                        b1 &= b1 - 1;
                        let d_off = t * R;
                        for j in 0..R {
                            rhs1[j] += d_buf[d_off + j];
                        }
                    }
                } else {
                    let mut b0 = mask_u0;
                    while b0 != 0 {
                        let t = b0.trailing_zeros() as usize;
                        b0 &= b0 - 1;
                        ym0 |= 1u64 << (cs[t] as usize);
                        let d_off = t * R;
                        for j in 0..R {
                            rhs0[j] += d_buf[d_off + j];
                        }
                    }
                    let mut b1 = mask_u1;
                    while b1 != 0 {
                        let t = b1.trailing_zeros() as usize;
                        b1 &= b1 - 1;
                        ym1 |= 1u64 << (cs[t] as usize);
                        let d_off = t * R;
                        for j in 0..R {
                            rhs1[j] += d_buf[d_off + j];
                        }
                    }
                }
            } else {
                let u0_32 = u0_raw as u32;
                for t in 0..k {
                    let bit = 1u64 << (cs[t] as usize);
                    let d_off = t * R;
                    if cl[t] == u0_32 {
                        ym0 |= bit;
                        for j in 0..R {
                            rhs0[j] += d_buf[d_off + j];
                        }
                    } else {
                        ym1 |= bit;
                        for j in 0..R {
                            rhs1[j] += d_buf[d_off + j];
                        }
                    }
                }
            }
            if IS_L2 {
                pair_sink.push_l2(u0_raw, u1_raw, -(m0 * m1) * inv_k);
            } else {
                pair_sink.push_l1(u0_raw, u1_raw, -(m0 * m1) * inv_k);
            }
            *raw_pairs += 1;
            if *raw_pairs > task_pair_limit {
                return false;
            }
            if IS_L2 {
                node_sink.push_node_l2(u0_raw, m0 - (m0 * m0) * inv_k, rhs0, if bal_s { ym0 } else { 0 });
                node_sink.push_node_l2(u1_raw, m1 - (m1 * m1) * inv_k, rhs1, if bal_s { ym1 } else { 0 });
            } else {
                node_sink.push_node_l1(u0_raw, m0 - (m0 * m0) * inv_k, rhs0, if bal_s { ym0 } else { 0 });
                node_sink.push_node_l1(u1_raw, m1 - (m1 * m1) * inv_k, rhs1, if bal_s { ym1 } else { 0 });
            }
            if !bal_s && has_multi_s {
                let mut c_ls0 = [0u32; 64];
                let mut c_ls1 = [0u32; 64];
                if k <= 32 {
                    let full_k = ((1u64 << k) - 1) as u32;
                    let mut b0 = full_k ^ mask_u1;
                    while b0 != 0 {
                        let t = b0.trailing_zeros() as usize;
                        b0 &= b0 - 1;
                        c_ls0[cs[t] as usize] += 1;
                    }
                    let mut b1 = mask_u1;
                    while b1 != 0 {
                        let t = b1.trailing_zeros() as usize;
                        b1 &= b1 - 1;
                        c_ls1[cs[t] as usize] += 1;
                    }
                } else {
                    let u0_32 = u0_raw as u32;
                    for t in 0..k {
                        let cs_t = cs[t] as usize;
                        if cl[t] == u0_32 {
                            c_ls0[cs_t] += 1;
                        } else {
                            c_ls1[cs_t] += 1;
                        }
                    }
                }
                let d0 = m0 * inv_k;
                let d1 = m1 * inv_k;
                for a in 0..h_s {
                    let col = us[a];
                    let v = f64::from(c_ls0[col]) - d0 * ms[a];
                    if v != 0.0 {
                        if IS_L2 {
                            node_sink.push_unbal_ls_l2(u0_raw, col as u8, v);
                        } else {
                            node_sink.push_unbal_ls_l1(u0_raw, col as u8, v);
                        }
                    }
                }
                for a in 0..h_s {
                    let col = us[a];
                    let v = f64::from(c_ls1[col]) - d1 * ms[a];
                    if v != 0.0 {
                        if IS_L2 {
                            node_sink.push_unbal_ls_l2(u1_raw, col as u8, v);
                        } else {
                            node_sink.push_unbal_ls_l1(u1_raw, col as u8, v);
                        }
                    }
                }
            }
            true
        }
        DistinctKind::Many(h) => {
            *raw_pairs += (h * (h - 1) / 2) as u64;
            if *raw_pairs > task_pair_limit {
                return false;
            }
            if h <= 32 {
                let mut rhs_loc = [[0.0f64; R]; 32];
                let mut ym_loc = [0u64; 32];
                if !bal_s && has_multi_s {
                    unbal_cnts.clear();
                    unbal_cnts.resize(h * g_s, 0);
                }
                for t in 0..k {
                    let u_raw = cl[t] as usize;
                    let p = if h <= 16 {
                        let mut p = 0usize;
                        while u_many[p] != u_raw {
                            p += 1;
                        }
                        p
                    } else {
                        u_many[..h].binary_search(&u_raw).expect("u_raw in u_many")
                    };
                    let cs_t = cs[t] as usize;
                    ym_loc[p] |= 1u64 << cs_t;
                    let d_off = t * R;
                    for j in 0..R {
                        rhs_loc[p][j] += d_buf[d_off + j];
                    }
                    if !bal_s && has_multi_s {
                        unbal_cnts[p * g_s + cs_t] += 1;
                    }
                }
                for p in 0..h {
                    let u_raw = u_many[p];
                    let mp = m_many[p];
                    let ym = ym_loc[p];
                    if IS_L2 {
                        node_sink.push_node_l2(u_raw, mp - (mp * mp) * inv_k, rhs_loc[p], if bal_s { ym } else { 0 });
                        for q in (p + 1)..h {
                            pair_sink.push_l2(u_raw, u_many[q], -(mp * m_many[q]) * inv_k);
                        }
                    } else {
                        node_sink.push_node_l1(u_raw, mp - (mp * mp) * inv_k, rhs_loc[p], if bal_s { ym } else { 0 });
                        for q in (p + 1)..h {
                            pair_sink.push_l1(u_raw, u_many[q], -(mp * m_many[q]) * inv_k);
                        }
                    }
                    if !bal_s && has_multi_s {
                        let mp_inv = mp * inv_k;
                        for a in 0..h_s {
                            let col = us[a];
                            let v = f64::from(unbal_cnts[p * g_s + col]) - mp_inv * ms[a];
                            if v != 0.0 {
                                if IS_L2 {
                                    node_sink.push_unbal_ls_l2(u_raw, col as u8, v);
                                } else {
                                    node_sink.push_unbal_ls_l1(u_raw, col as u8, v);
                                }
                            }
                        }
                    }
                }
            } else {
                rhs_many_buf.clear();
                rhs_many_buf.resize(h * R, 0.0);
                ym_many_buf.clear();
                ym_many_buf.resize(h, 0);
                if !bal_s && has_multi_s {
                    unbal_cnts.clear();
                    unbal_cnts.resize(h * g_s, 0);
                }
                for t in 0..k {
                    let u_raw = cl[t] as usize;
                    let p = u_many[..h].binary_search(&u_raw).expect("u_raw in u_many");
                    let cs_t = cs[t] as usize;
                    ym_many_buf[p] |= 1u64 << cs_t;
                    let d_off = t * R;
                    let r_off = p * R;
                    for j in 0..R {
                        rhs_many_buf[r_off + j] += d_buf[d_off + j];
                    }
                    if !bal_s && has_multi_s {
                        unbal_cnts[p * g_s + cs_t] += 1;
                    }
                }
                for p in 0..h {
                    let u_raw = u_many[p];
                    let mp = m_many[p];
                    let ym = ym_many_buf[p];
                    let mut rhs_arr = [0.0f64; R];
                    rhs_arr.copy_from_slice(&rhs_many_buf[p * R..(p + 1) * R]);
                    if IS_L2 {
                        node_sink.push_node_l2(u_raw, mp - (mp * mp) * inv_k, rhs_arr, if bal_s { ym } else { 0 });
                        for q in (p + 1)..h {
                            pair_sink.push_l2(u_raw, u_many[q], -(mp * m_many[q]) * inv_k);
                        }
                    } else {
                        node_sink.push_node_l1(u_raw, mp - (mp * mp) * inv_k, rhs_arr, if bal_s { ym } else { 0 });
                        for q in (p + 1)..h {
                            pair_sink.push_l1(u_raw, u_many[q], -(mp * m_many[q]) * inv_k);
                        }
                    }
                    if !bal_s && has_multi_s {
                        let mp_inv = mp * inv_k;
                        for a in 0..h_s {
                            let col = us[a];
                            let v = f64::from(unbal_cnts[p * g_s + col]) - mp_inv * ms[a];
                            if v != 0.0 {
                                if IS_L2 {
                                    node_sink.push_unbal_ls_l2(u_raw, col as u8, v);
                                } else {
                                    node_sink.push_unbal_ls_l1(u_raw, col as u8, v);
                                }
                            }
                        }
                    }
                }
            }
            true
        }
    }
}

#[inline(always)]
fn distinct_kind_slice<'a>(kind: &'a DistinctKind, u_many: &'a [usize], m_many: &'a [f64]) -> (&'a [usize], &'a [f64]) {
    match kind {
        DistinctKind::Two(u2, m2, _) => (u2.as_slice(), m2.as_slice()),
        DistinctKind::Many(h) => (&u_many[..*h], &m_many[..*h]),
        DistinctKind::One => (&[], &[]),
    }
}

#[inline(always)]
fn sort_u32_u8(slice: &mut [(u32, u8)]) {
    if slice.len() == 2 {
        if slice[0].0 > slice[1].0 {
            slice.swap(0, 1);
        }
        return;
    }
    for i in 1..slice.len() {
        let cur = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].0 > cur.0 {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = cur;
    }
}

#[inline(always)]
fn sort_u32_u32(slice: &mut [(u32, u32)]) {
    if slice.len() == 2 {
        if slice[0].0 > slice[1].0 {
            slice.swap(0, 1);
        }
        return;
    }
    for i in 1..slice.len() {
        let cur = slice[i];
        let mut j = i;
        while j > 0 && slice[j - 1].0 > cur.0 {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[j] = cur;
    }
}

#[cold]
#[inline(never)]
fn update_unbal_s_ss(cs: &[u32], seg_s_mask: u64, g_s: usize, inv_k: f64, s_ss: &mut [f64]) {
    let mut seg_cnt_s = [0u32; 64];
    for &cs_u in cs {
        seg_cnt_s[cs_u as usize] += 1;
    }
    let mut us = [0usize; 64];
    let mut ms = [0.0f64; 64];
    let mut m_bits = seg_s_mask;
    let mut hs = 0usize;
    while m_bits != 0 {
        let a = m_bits.trailing_zeros() as usize;
        m_bits &= m_bits - 1;
        us[hs] = a;
        ms[hs] = f64::from(seg_cnt_s[a]);
        hs += 1;
    }
    for p in 0..hs {
        let ua = us[p];
        let ma = ms[p];
        s_ss[ua * g_s + ua] += ma - (ma * ma) * inv_k;
        for q in (p + 1)..hs {
            let ub = us[q];
            let off = -(ma * ms[q]) * inv_k;
            s_ss[ua * g_s + ub] += off;
            s_ss[ub * g_s + ua] += off;
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn emit_unbal_ls_mask<const R: usize, const IS_L2: bool, S: NodeSink<R>>(
    u_raw: usize,
    m_u: f64,
    mask_u: u32,
    inv_k: f64,
    cs: &[u32],
    seg_s_mask: u64,
    node_sink: &mut S,
) {
    let mut cs_total = [0u32; 64];
    let mut cs_u = [0u32; 64];
    for &cs_i in cs {
        cs_total[cs_i as usize] += 1;
    }
    let mut b = mask_u;
    while b != 0 {
        let t = b.trailing_zeros() as usize;
        b &= b - 1;
        cs_u[cs[t] as usize] += 1;
    }
    let du = m_u * inv_k;
    let mut m_bits = seg_s_mask;
    while m_bits != 0 {
        let col = m_bits.trailing_zeros() as usize;
        m_bits &= m_bits - 1;
        let v = f64::from(cs_u[col]) - du * f64::from(cs_total[col]);
        if v != 0.0 {
            if IS_L2 {
                node_sink.push_unbal_ls_l2(u_raw, col as u8, v);
            } else {
                node_sink.push_unbal_ls_l1(u_raw, col as u8, v);
            }
        }
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_panel_seg_slow<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    g_l1: usize,
    full_s_mask: u64,
    task_pair_limit: u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    raw_pairs: &mut u64,
    l1l2_uf: &mut Option<&mut U>,
    sc_opt: &mut Option<SegScratch>,
) -> bool {
    let sc = sc_opt.get_or_insert_with(SegScratch::default);
    sc.d_buf.clear();
    sc.cs.clear();
    sc.cl1.clear();
    if HAS_L2 {
        sc.cl2.clear();
    }
    let mut seg_sum = [0.0f64; R];
    let mut seg_s_mask = 0u64;
    if full_seg {
        for idx in r0..r1 {
            let cs = map_s[fu_s[idx] as usize];
            sc.cs.push(cs);
            seg_s_mask |= 1u64 << (cs as usize);
            let l1_id = map_l1[fu_l1[idx] as usize];
            sc.cl1.push(l1_id);
            if HAS_L2 {
                let l2_id = ml2_ref[fl2_ref[idx] as usize];
                sc.cl2.push(l2_id);
            }
            let zrow = &model[idx * R..(idx + 1) * R];
            let mut dr = [0.0f64; R];
            for j in 0..R {
                let z = zrow[j];
                let d = z - c0_arr[j];
                dr[j] = d;
                sc.d_buf.push(d);
                loc_sum_d[j] += d;
                loc_sum_raw2[j] += z * z;
                seg_sum[j] += d;
            }
            for a in 0..R {
                let da = dr[a];
                for b in a..R {
                    loc_g_xx[a][b] += da * dr[b];
                }
            }
        }
    } else {
        let al = alive.expect("partial seg requires alive");
        for idx in r0..r1 {
            if al[idx] == 0 {
                continue;
            }
            let cs = map_s[fu_s[idx] as usize];
            sc.cs.push(cs);
            seg_s_mask |= 1u64 << (cs as usize);
            let l1_id = map_l1[fu_l1[idx] as usize];
            sc.cl1.push(l1_id);
            if HAS_L2 {
                let l2_id = ml2_ref[fl2_ref[idx] as usize];
                sc.cl2.push(l2_id);
            }
            let zrow = &model[idx * R..(idx + 1) * R];
            let mut dr = [0.0f64; R];
            for j in 0..R {
                let z = zrow[j];
                let d = z - c0_arr[j];
                dr[j] = d;
                sc.d_buf.push(d);
                loc_sum_d[j] += d;
                loc_sum_raw2[j] += z * z;
                seg_sum[j] += d;
            }
            for a in 0..R {
                let da = dr[a];
                for b in a..R {
                    loc_g_xx[a][b] += da * dr[b];
                }
            }
        }
    }
    if HAS_L2 {
        if let Some(uf) = l1l2_uf.as_deref_mut() {
            if !uf.is_done() {
                let mut prev1 = u32::MAX;
                let mut prev2 = u32::MAX;
                for (&c1, &c2) in sc.cl1.iter().zip(&sc.cl2) {
                    if c1 != prev1 || c2 != prev2 {
                        uf.union_edge(c1 as usize, c2 as usize);
                        prev1 = c1;
                        prev2 = c2;
                    }
                }
            }
        }
    }
    let k1 = classify_u32(&sc.cl1, &mut sc.tmp_u32, &mut sc.u1, &mut sc.m1);
    let k2 = if HAS_L2 {
        Some(classify_u32(&sc.cl2, &mut sc.tmp_u32, &mut sc.u2, &mut sc.m2))
    } else {
        None
    };

    let inv_k = 1.0 / (k as f64);
    let mut seg_mean = [0.0f64; R];
    for j in 0..R {
        seg_mean[j] = seg_sum[j] * inv_k;
        let rb1 = (k as f64) * c0_arr[j] + seg_sum[j];
        loc_b1sq[j] += (rb1 * rb1) * inv_k;
    }
    for a in 0..R {
        let ma = seg_mean[a];
        for b in a..R {
            loc_b1_gram[a][b] += ma * seg_sum[b];
        }
    }

    let bal_s = g_s >= 2 && k == g_s && seg_s_mask == full_s_mask;
    let has_multi_s = !seg_s_mask.is_power_of_two();
    let h_s = if bal_s {
        *loc_bal_s_cnt += 1;
        g_s
    } else if has_multi_s {
        for &cs_u in &sc.cs {
            sc.seg_cnt_s[cs_u as usize] += 1;
        }
        let mut m_bits = seg_s_mask;
        let mut hs = 0usize;
        while m_bits != 0 {
            let a = m_bits.trailing_zeros() as usize;
            m_bits &= m_bits - 1;
            sc.us[hs] = a;
            sc.ms[hs] = f64::from(sc.seg_cnt_s[a]);
            sc.seg_cnt_s[a] = 0;
            hs += 1;
        }
        for p in 0..hs {
            let ua = sc.us[p];
            let ma = sc.ms[p];
            small.s_ss[ua * g_s + ua] += ma - (ma * ma) * inv_k;
            for q in (p + 1)..hs {
                let ub = sc.us[q];
                let off = -(ma * sc.ms[q]) * inv_k;
                small.s_ss[ua * g_s + ub] += off;
                small.s_ss[ub * g_s + ua] += off;
            }
        }
        hs
    } else {
        1usize
    };

    let l1_varies = !matches!(k1, DistinctKind::One);
    let l2_varies = matches!(k2, Some(DistinctKind::Two(..) | DistinctKind::Many(_)));
    if !l1_varies && !l2_varies {
        if has_multi_s {
            if bal_s {
                for j in 0..R {
                    vbal_mean_sub[j] += seg_mean[j];
                }
                for t in 0..k {
                    let cs_t = sc.cs[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &sc.d_buf[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = sc.cs[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &sc.d_buf[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j] - seg_mean[j];
                    }
                }
            }
        }
        return true;
    }

    let d_sl = &mut sc.d_buf[..k * R];
    for t in 0..k {
        let dst = &mut d_sl[t * R..(t + 1) * R];
        for j in 0..R {
            dst[j] -= seg_mean[j];
        }
    }
    if has_multi_s {
        for t in 0..k {
            let cs_t = sc.cs[t] as usize;
            let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
            let src = &d_sl[t * R..(t + 1) * R];
            for j in 0..R {
                dst[j] += src[j];
            }
        }
    }
    if !emit_large_block::<R, false, S>(
        k1,
        k,
        inv_k,
        bal_s,
        false,
        has_multi_s,
        h_s,
        g_s,
        task_pair_limit,
        &sc.cs,
        &sc.cl1,
        d_sl,
        &sc.us,
        &sc.ms,
        &sc.u1,
        &sc.m1,
        &mut sc.rhs_many,
        &mut sc.ym_many,
        &mut sc.unbal_cnts,
        node_sink,
        pair_sink,
        raw_pairs,
    ) {
        return false;
    }
    if let Some(k2_kind) = k2 {
        if !emit_large_block::<R, true, S>(
            k2_kind,
            k,
            inv_k,
            bal_s,
            false,
            has_multi_s,
            h_s,
            g_s,
            task_pair_limit,
            &sc.cs,
            &sc.cl2,
            d_sl,
            &sc.us,
            &sc.ms,
            &sc.u2,
            &sc.m2,
            &mut sc.rhs_many,
            &mut sc.ym_many,
            &mut sc.unbal_cnts,
            node_sink,
            pair_sink,
            raw_pairs,
        ) {
            return false;
        }
        if l1_varies && l2_varies {
            let (u1s, m1s) = distinct_kind_slice(&k1, &sc.u1, &sc.m1);
            let (u2s, m2s) = distinct_kind_slice(&k2_kind, &sc.u2, &sc.m2);
            let h1 = u1s.len();
            let h2 = u2s.len();
            sc.co_pairs.clear();
            for t in 0..k {
                sc.co_pairs.push(((sc.cl1[t] as u64) << 32) | (sc.cl2[t] as u64));
            }
            sc.co_pairs.sort_unstable();
            let mut co_idx = 0usize;
            for p in 0..h1 {
                let u1 = u1s[p];
                let mp_inv = m1s[p] * inv_k;
                let key_hi_base = (u1 as u64) << 32;
                for q in 0..h2 {
                    let u2 = u2s[q];
                    let target = key_hi_base | (u2 as u64);
                    let mut co = 0usize;
                    while co_idx < k && sc.co_pairs[co_idx] == target {
                        co += 1;
                        co_idx += 1;
                    }
                    let val = (co as f64) - mp_inv * m2s[q];
                    if val != 0.0 {
                        pair_sink.push_l1(u1, g_l1 + u2, val);
                    }
                }
            }
            debug_assert_eq!(co_idx, k);
            *raw_pairs += (h1 * h2) as u64;
            if *raw_pairs > task_pair_limit {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn run_panel_task_r<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    g_l1: usize,
    task_pair_limit: u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: Option<&mut U>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if R == 2 && par::has_avx512() {
        // SAFETY: `par::has_avx512()` verified AVX-512F/DQ/VL + AVX2 + FMA support.
        return unsafe {
            run_panel_task_r_avx512::<R, HAS_L2, S, U>(
                seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1,
                task_pair_limit, small, node_sink, pair_sink, l1l2_uf,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
        return unsafe {
            run_panel_task_r_avx2::<R, HAS_L2, S, U>(
                seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1,
                task_pair_limit, small, node_sink, pair_sink, l1l2_uf,
            )
        };
    }
    run_panel_task_r_impl::<R, HAS_L2, false, false, S, U, NoopK10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1,
        task_pair_limit, small, node_sink, pair_sink, l1l2_uf, NoopK10Acc,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_task_r_avx512<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    g_l1: usize,
    task_pair_limit: u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: Option<&mut U>,
) -> bool {
    let k10_acc = unsafe { Avx512K10Acc::new(c0.as_ptr()) };
    run_panel_task_r_impl::<R, HAS_L2, true, true, S, U, Avx512K10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1,
        task_pair_limit, small, node_sink, pair_sink, l1l2_uf, k10_acc,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_task_r_avx2<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    g_l1: usize,
    task_pair_limit: u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: Option<&mut U>,
) -> bool {
    run_panel_task_r_impl::<R, HAS_L2, true, false, S, U, NoopK10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1,
        task_pair_limit, small, node_sink, pair_sink, l1l2_uf, NoopK10Acc,
    )
}

#[inline(always)]
fn k10_decode_multi_runs(s: &[u32], chg: u32, u_raw: &mut [u32; 32], u_mask: &mut [u32; 32]) -> usize {
    let mut h = 1usize;
    let mut rem = chg;
    let first_end = rem.trailing_zeros() as usize + 1;
    rem &= rem - 1;
    u_mask[0] = (1u32 << first_end) - 1;
    let mut prev_t = first_end;
    loop {
        let next_end = if rem != 0 {
            let sp = rem.trailing_zeros() as usize + 1;
            rem &= rem - 1;
            sp
        } else {
            10
        };
        let run_mask = ((1u32 << next_end) - 1) ^ ((1u32 << prev_t) - 1);
        let rl = s[prev_t];
        let mut p = 0usize;
        while p < h && u_raw[p] != rl {
            p += 1;
        }
        if p == h {
            u_raw[h] = rl;
            u_mask[h] = run_mask;
            h += 1;
        } else {
            u_mask[p] |= run_mask;
        }
        if next_end == 10 {
            break;
        }
        prev_t = next_end;
    }
    h
}

#[inline]
fn single_split_rhs_k10<const R: usize>(split: usize, d_a: &[f64; 128], seg_mean: &[f64; R]) -> ([f64; R], [f64; R]) {
    let m0 = split as f64;
    let m1 = (10 - split) as f64;
    let mut r0 = [0.0f64; 2];
    let mut r1 = [0.0f64; 2];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `1 <= split <= 9`, `d_a.len() >= 20`, `seg_mean.len() >= 2` when `R == 2`, `r0/r1.len() == 2`.
    unsafe {
        use std::arch::x86_64::*;
        let dptr = d_a.as_ptr();
        let vmean = _mm_loadu_pd(seg_mean.as_ptr());
        let vzero = _mm_setzero_pd();
        if split <= 5 {
            let mut vr0 = vzero;
            for t in 0..split {
                vr0 = _mm_add_pd(vr0, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr0 = _mm_sub_pd(vr0, _mm_mul_pd(_mm_set1_pd(m0), vmean));
            _mm_storeu_pd(r0.as_mut_ptr(), vr0);
            _mm_storeu_pd(r1.as_mut_ptr(), _mm_sub_pd(vzero, vr0));
        } else {
            let mut vr1 = vzero;
            for t in split..10 {
                vr1 = _mm_add_pd(vr1, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr1 = _mm_sub_pd(vr1, _mm_mul_pd(_mm_set1_pd(m1), vmean));
            _mm_storeu_pd(r1.as_mut_ptr(), vr1);
            _mm_storeu_pd(r0.as_mut_ptr(), _mm_sub_pd(vzero, vr1));
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        if split <= 5 {
            for t in 0..split {
                r0[0] += d_a[t * 2];
                r0[1] += d_a[t * 2 + 1];
            }
            r0[0] -= m0 * seg_mean[0];
            r0[1] -= m0 * seg_mean[1];
            r1[0] = -r0[0];
            r1[1] = -r0[1];
        } else {
            for t in split..10 {
                r1[0] += d_a[t * 2];
                r1[1] += d_a[t * 2 + 1];
            }
            r1[0] -= m1 * seg_mean[0];
            r1[1] -= m1 * seg_mean[1];
            r0[0] = -r1[0];
            r0[1] = -r1[1];
        }
    }
    let mut rhs0 = [0.0f64; R];
    let mut rhs1 = [0.0f64; R];
    if R == 2 {
        rhs0[0] = r0[0];
        rhs0[1] = r0[1];
        rhs1[0] = r1[0];
        rhs1[1] = r1[1];
    }
    (rhs0, rhs1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_same_part_k10_avx512<const R: usize, S: NodeSink<R>, U: UfSink>(
    h1: usize,
    g_l1: usize,
    u1_id: &[u32; 32],
    u1_mask: &[u32; 32],
    u2_id: &[u32; 32],
    d_a: &[f64; 128],
    seg_mean: &[f64; R],
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;
    debug_assert!(R == 2 && h1 >= 2 && h1 <= 10);
    let inv_k = INV_K_LUT[10];
    let mut rhs_u = MaybeUninit::<[[f64; R]; 10]>::uninit();
    let mut cnt_u = MaybeUninit::<[u8; 10]>::uninit();
    let mut ord1_u = MaybeUninit::<[(u32, u8); 10]>::uninit();
    let mut ord2_u = MaybeUninit::<[(u32, u8); 10]>::uninit();
    let rhs_p = rhs_u.as_mut_ptr().cast::<[f64; R]>();
    let cnt_p = cnt_u.as_mut_ptr().cast::<u8>();
    let ord1_p = ord1_u.as_mut_ptr().cast::<(u32, u8)>();
    let ord2_p = ord2_u.as_mut_ptr().cast::<(u32, u8)>();

    // SAFETY: `R == 2`, `2 <= h1 <= 10`, all masks have bits in `0..10` (`d_a.len() == 128 >= 20`), and AVX-512+AVX2+FMA enabled.
    unsafe {
        if let Some(uf) = l1l2_uf.as_deref_mut() {
            if !uf.is_done() {
                for p in 0..h1 {
                    let u1 = *u1_id.get_unchecked(p) as usize;
                    let u2 = *u2_id.get_unchecked(p) as usize;
                    if !uf.try_union_edge_nocall(u1, u2) {
                        uf.union_edge(u1, u2);
                    }
                }
            }
        }
        let dptr = d_a.as_ptr();
        let vsm = _mm_loadu_pd(seg_mean.as_ptr());
        for p in 0..h1 {
            let mk = *u1_mask.get_unchecked(p);
            let cnt = mk.count_ones() as usize;
            *cnt_p.add(p) = cnt as u8;
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let mut b = mk;
            let t0 = b.trailing_zeros() as usize;
            b &= b - 1;
            let mut vr = _mm_loadu_pd(dptr.add(t0 * 2));
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr = _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), vsm));
            _mm_storeu_pd(rhs_p.add(p).cast::<f64>(), vr);
            *ord1_p.add(p) = (*u1_id.get_unchecked(p), p as u8);
            *ord2_p.add(p) = (*u2_id.get_unchecked(p), p as u8);
        }
        let ord1 = std::slice::from_raw_parts_mut(ord1_p, h1);
        let ord2 = std::slice::from_raw_parts_mut(ord2_p, h1);
        if h1 == 2 {
            if ord1.get_unchecked(0).0 > ord1.get_unchecked(1).0 {
                ord1.swap(0, 1);
            }
            if ord2.get_unchecked(0).0 > ord2.get_unchecked(1).0 {
                ord2.swap(0, 1);
            }
        } else {
            sort_u32_u8(ord1);
            sort_u32_u8(ord2);
        }

        let nocall_ok = node_sink.supports_fast10_nocall();
        for p in 0..h1 {
            let (u1_32, op_u8) = *ord1.get_unchecked(p);
            let u1 = u1_32 as usize;
            let op = op_u8 as usize;
            let mk = *u1_mask.get_unchecked(op) as u16;
            let cnt = usize::from(*cnt_p.add(op));
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let diag = *DIAG_K10_LUT.get_unchecked(cnt);
            let rp = *rhs_p.add(op);
            if nocall_ok && node_sink.fast10_room_l1(u1, 1) {
                node_sink.push_node_l1_k10_avx2(u1, diag, rp, mk);
            } else {
                node_sink.push_node_l1(u1, diag, rp, u64::from(mk));
            }
            let rem = h1 - 1 - p;
            let mp_inv = mp * inv_k;
            let bkt = pair_sink.l1_bkt(u1);
            vec_ensure_cap(bkt, rem + h1);
            let key_hi = (u1 as u64) << 32;
            for q in (p + 1)..h1 {
                let (uq, oq_u8) = *ord1.get_unchecked(q);
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(oq_u8 as usize)));
                vec_push_unchecked(bkt, (key_hi | (uq as u64), -mp_inv * mq));
            }
            for q in 0..h1 {
                let (u2_32, op2_u8) = *ord2.get_unchecked(q);
                let op2 = op2_u8 as usize;
                let co = if op == op2 { mp } else { 0.0 };
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(op2)));
                let val = co - mp_inv * mq;
                if val != 0.0 {
                    vec_push_unchecked(bkt, (key_hi | ((g_l1 + u2_32 as usize) as u64), val));
                }
            }
        }
        for p in 0..h1 {
            let (u2_32, op_u8) = *ord2.get_unchecked(p);
            let u2_raw_id = u2_32 as usize;
            let op = op_u8 as usize;
            let mk = *u1_mask.get_unchecked(op) as u16;
            let cnt = usize::from(*cnt_p.add(op));
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let diag = *DIAG_K10_LUT.get_unchecked(cnt);
            let rp = *rhs_p.add(op);
            if nocall_ok && node_sink.fast10_room_l2(u2_raw_id, 1) {
                node_sink.push_node_l2_k10_avx2(u2_raw_id, diag, rp, mk);
            } else {
                node_sink.push_node_l2(u2_raw_id, diag, rp, u64::from(mk));
            }
            let mp_inv = mp * inv_k;
            for q in (p + 1)..h1 {
                let (u2q, oq_u8) = *ord2.get_unchecked(q);
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(oq_u8 as usize)));
                pair_sink.push_l2(u2_raw_id, u2q as usize, -mp_inv * mq);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_same_part_k10_avx2<const R: usize, S: NodeSink<R>, U: UfSink>(
    h1: usize,
    g_l1: usize,
    u1_id: &[u32; 32],
    u1_mask: &[u32; 32],
    u2_id: &[u32; 32],
    d_a: &[f64; 128],
    seg_mean: &[f64; R],
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) {
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;
    debug_assert!(R == 2 && h1 >= 2 && h1 <= 10);
    let inv_k = INV_K_LUT[10];
    let mut rhs_u = MaybeUninit::<[[f64; R]; 10]>::uninit();
    let mut cnt_u = MaybeUninit::<[u8; 10]>::uninit();
    let mut ord1_u = MaybeUninit::<[(u32, u8); 10]>::uninit();
    let mut ord2_u = MaybeUninit::<[(u32, u8); 10]>::uninit();
    let rhs_p = rhs_u.as_mut_ptr().cast::<[f64; R]>();
    let cnt_p = cnt_u.as_mut_ptr().cast::<u8>();
    let ord1_p = ord1_u.as_mut_ptr().cast::<(u32, u8)>();
    let ord2_p = ord2_u.as_mut_ptr().cast::<(u32, u8)>();

    // SAFETY: `R == 2`, `2 <= h1 <= 10`, all masks have bits in `0..10` (`d_a.len() == 128 >= 20`), and AVX2+FMA enabled.
    unsafe {
        if let Some(uf) = l1l2_uf.as_deref_mut() {
            if !uf.is_done() {
                for p in 0..h1 {
                    let u1 = *u1_id.get_unchecked(p) as usize;
                    let u2 = *u2_id.get_unchecked(p) as usize;
                    if !uf.try_union_edge_nocall(u1, u2) {
                        uf.union_edge(u1, u2);
                    }
                }
            }
        }
        let dptr = d_a.as_ptr();
        let vsm = _mm_loadu_pd(seg_mean.as_ptr());
        for p in 0..h1 {
            let mk = *u1_mask.get_unchecked(p);
            let cnt = mk.count_ones() as usize;
            *cnt_p.add(p) = cnt as u8;
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let mut b = mk;
            let t0 = b.trailing_zeros() as usize;
            b &= b - 1;
            let mut vr = _mm_loadu_pd(dptr.add(t0 * 2));
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr = _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), vsm));
            _mm_storeu_pd(rhs_p.add(p).cast::<f64>(), vr);
            *ord1_p.add(p) = (*u1_id.get_unchecked(p), p as u8);
            *ord2_p.add(p) = (*u2_id.get_unchecked(p), p as u8);
        }
        let ord1 = std::slice::from_raw_parts_mut(ord1_p, h1);
        let ord2 = std::slice::from_raw_parts_mut(ord2_p, h1);
        if h1 == 2 {
            if ord1.get_unchecked(0).0 > ord1.get_unchecked(1).0 {
                ord1.swap(0, 1);
            }
            if ord2.get_unchecked(0).0 > ord2.get_unchecked(1).0 {
                ord2.swap(0, 1);
            }
        } else {
            sort_u32_u8(ord1);
            sort_u32_u8(ord2);
        }

        let nocall_ok = node_sink.supports_fast10_nocall();
        for p in 0..h1 {
            let (u1_32, op_u8) = *ord1.get_unchecked(p);
            let u1 = u1_32 as usize;
            let op = op_u8 as usize;
            let mk = *u1_mask.get_unchecked(op) as u16;
            let cnt = usize::from(*cnt_p.add(op));
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let diag = *DIAG_K10_LUT.get_unchecked(cnt);
            let rp = *rhs_p.add(op);
            if nocall_ok && node_sink.fast10_room_l1(u1, 1) {
                node_sink.push_node_l1_k10_avx2(u1, diag, rp, mk);
            } else {
                node_sink.push_node_l1(u1, diag, rp, u64::from(mk));
            }
            let rem = h1 - 1 - p;
            let mp_inv = mp * inv_k;
            let bkt = pair_sink.l1_bkt(u1);
            vec_ensure_cap(bkt, rem + h1);
            let key_hi = (u1 as u64) << 32;
            for q in (p + 1)..h1 {
                let (uq, oq_u8) = *ord1.get_unchecked(q);
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(oq_u8 as usize)));
                vec_push_unchecked(bkt, (key_hi | (uq as u64), -mp_inv * mq));
            }
            for q in 0..h1 {
                let (u2_32, op2_u8) = *ord2.get_unchecked(q);
                let op2 = op2_u8 as usize;
                let co = if op == op2 { mp } else { 0.0 };
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(op2)));
                let val = co - mp_inv * mq;
                if val != 0.0 {
                    vec_push_unchecked(bkt, (key_hi | ((g_l1 + u2_32 as usize) as u64), val));
                }
            }
        }
        for p in 0..h1 {
            let (u2_32, op_u8) = *ord2.get_unchecked(p);
            let u2_raw_id = u2_32 as usize;
            let op = op_u8 as usize;
            let mk = *u1_mask.get_unchecked(op) as u16;
            let cnt = usize::from(*cnt_p.add(op));
            let mp = *M_K10_LUT.get_unchecked(cnt);
            let diag = *DIAG_K10_LUT.get_unchecked(cnt);
            let rp = *rhs_p.add(op);
            if nocall_ok && node_sink.fast10_room_l2(u2_raw_id, 1) {
                node_sink.push_node_l2_k10_avx2(u2_raw_id, diag, rp, mk);
            } else {
                node_sink.push_node_l2(u2_raw_id, diag, rp, u64::from(mk));
            }
            let mp_inv = mp * inv_k;
            for q in (p + 1)..h1 {
                let (u2q, oq_u8) = *ord2.get_unchecked(q);
                let mq = *M_K10_LUT.get_unchecked(usize::from(*cnt_p.add(oq_u8 as usize)));
                pair_sink.push_l2(u2_raw_id, u2q as usize, -mp_inv * mq);
            }
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_panel_same_part_general<const R: usize, S: NodeSink<R>, U: UfSink>(
    h1: usize,
    k: usize,
    inv_k: f64,
    g_l1: usize,
    is_id_s: bool,
    bal_s: bool,
    bal_id_s: bool,
    has_multi_s: bool,
    seg_s_mask: u64,
    cs_a: &[u32; 32],
    u1_id: &[u32; 32],
    u1_mask: &[u32; 32],
    u2_id: &[u32; 32],
    d_a: &[f64; 128],
    seg_mean: &[f64; R],
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) {
    let mut rhs_all = [[0.0f64; R]; 32];
    let mut ym_all = [0u64; 32];
    let mut m_all = [0.0f64; 32];
    let mut ord1 = [(0u32, 0u8); 32];
    let mut ord2 = [(0u32, 0u8); 32];

    if let Some(uf) = l1l2_uf.as_deref_mut() {
        if !uf.is_done() {
            for p in 0..h1 {
                uf.union_edge(u1_id[p] as usize, u2_id[p] as usize);
            }
        }
    }
    for p in 0..h1 {
        let mk = u1_mask[p];
        let mp = f64::from(mk.count_ones());
        m_all[p] = mp;
        let mut rhs_p = [0.0f64; R];
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `t < k <= 32`, `d_a.len() >= k * 2`, `rhs_p.len() == 2`.
            unsafe {
                use std::arch::x86_64::*;
                let dptr = d_a.as_ptr();
                let mut vr = _mm_setzero_pd();
                if is_id_s {
                    ym_all[p] = u64::from(mk);
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                    }
                } else {
                    let mut ym = 0u64;
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        ym |= 1u64 << (cs_a[t] as usize);
                        vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                    }
                    ym_all[p] = ym;
                }
                if bal_id_s {
                    vr = _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), _mm_loadu_pd(seg_mean.as_ptr())));
                }
                _mm_storeu_pd(rhs_p.as_mut_ptr(), vr);
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                if is_id_s {
                    ym_all[p] = u64::from(mk);
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        rhs_p[0] += d_a[t * 2];
                        rhs_p[1] += d_a[t * 2 + 1];
                    }
                } else {
                    let mut ym = 0u64;
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        ym |= 1u64 << (cs_a[t] as usize);
                        rhs_p[0] += d_a[t * 2];
                        rhs_p[1] += d_a[t * 2 + 1];
                    }
                    ym_all[p] = ym;
                }
                if bal_id_s {
                    rhs_p[0] -= mp * seg_mean[0];
                    rhs_p[1] -= mp * seg_mean[1];
                }
            }
        } else {
            if is_id_s {
                ym_all[p] = u64::from(mk);
                let mut b = mk;
                while b != 0 {
                    let t = b.trailing_zeros() as usize;
                    b &= b - 1;
                    let off = t * R;
                    for j in 0..R {
                        rhs_p[j] += d_a[off + j];
                    }
                }
            } else {
                let mut ym = 0u64;
                let mut b = mk;
                while b != 0 {
                    let t = b.trailing_zeros() as usize;
                    b &= b - 1;
                    ym |= 1u64 << (cs_a[t] as usize);
                    let off = t * R;
                    for j in 0..R {
                        rhs_p[j] += d_a[off + j];
                    }
                }
                ym_all[p] = ym;
            }
            if bal_id_s {
                for j in 0..R {
                    rhs_p[j] -= mp * seg_mean[j];
                }
            }
        }
        rhs_all[p] = rhs_p;
    }

    for p in 0..h1 {
        ord1[p] = (u1_id[p], p as u8);
        ord2[p] = (u2_id[p], p as u8);
    }
    if h1 == 2 {
        if ord1[0].0 > ord1[1].0 {
            ord1.swap(0, 1);
        }
        if ord2[0].0 > ord2[1].0 {
            ord2.swap(0, 1);
        }
    } else if h1 > 2 {
        sort_u32_u8(&mut ord1[..h1]);
        sort_u32_u8(&mut ord2[..h1]);
    }

    for p in 0..h1 {
        let (u1, op) = (ord1[p].0 as usize, ord1[p].1 as usize);
        let ym = ym_all[op];
        let mp = m_all[op];
        node_sink.push_node_l1(u1, mp - (mp * mp) * inv_k, rhs_all[op], if bal_s { ym } else { 0 });
        let rem = h1 - 1 - p;
        let mp_inv = mp * inv_k;
        let bkt = pair_sink.l1_bkt(u1);
        vec_ensure_cap(bkt, rem + h1);
        let key_hi = (u1 as u64) << 32;
        for q in (p + 1)..h1 {
            let oq = ord1[q].1 as usize;
            // SAFETY: `vec_ensure_cap(bkt, rem + h1)` reserved at least `rem + h1` slots.
            unsafe { vec_push_unchecked(bkt, (key_hi | (ord1[q].0 as u64), -mp_inv * m_all[oq])) };
        }
        for q in 0..h1 {
            let (u2_raw_id, op2) = (ord2[q].0 as usize, ord2[q].1 as usize);
            let co = if op == op2 { mp } else { 0.0 };
            let val = co - mp_inv * m_all[op2];
            if val != 0.0 {
                // SAFETY: `vec_ensure_cap(bkt, rem + h1)` reserved up to `h1` cross entries.
                unsafe { vec_push_unchecked(bkt, (key_hi | ((g_l1 + u2_raw_id) as u64), val)) };
            }
        }
        if !bal_s && has_multi_s {
            emit_unbal_ls_mask::<R, false, S>(u1, mp, u1_mask[op], inv_k, &cs_a[..k], seg_s_mask, node_sink);
        }
    }
    for p in 0..h1 {
        let (u2_raw_id, op) = (ord2[p].0 as usize, ord2[p].1 as usize);
        let ym = ym_all[op];
        let mp = m_all[op];
        node_sink.push_node_l2(u2_raw_id, mp - (mp * mp) * inv_k, rhs_all[op], if bal_s { ym } else { 0 });
        let mp_inv = mp * inv_k;
        for q in (p + 1)..h1 {
            let oq = ord2[q].1 as usize;
            pair_sink.push_l2(u2_raw_id, ord2[q].0 as usize, -mp_inv * m_all[oq]);
        }
        if !bal_s && has_multi_s {
            emit_unbal_ls_mask::<R, true, S>(u2_raw_id, mp, u1_mask[op], inv_k, &cs_a[..k], seg_s_mask, node_sink);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_panel_diff_part_general<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    h1: usize,
    h2: usize,
    k: usize,
    chg1_nz: u32,
    chg2_nz: u32,
    inv_k: f64,
    g_l1: usize,
    is_id_s: bool,
    bal_s: bool,
    bal_id_s: bool,
    has_multi_s: bool,
    seg_s_mask: u64,
    cs_a: &[u32; 32],
    u1_id: &[u32; 32],
    u1_mask: &[u32; 32],
    u2_id: &[u32; 32],
    u2_mask: &[u32; 32],
    d_a: &[f64; 128],
    seg_mean: &[f64; R],
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) {
    let mut p1 = [(0u32, 0u32); 32];
    let mut p2 = [(0u32, 0u32); 32];
    if HAS_L2 {
        if let Some(uf) = l1l2_uf.as_deref_mut() {
            if !uf.is_done() {
                if h1 == 1 {
                    let u1_0 = u1_id[0] as usize;
                    for q in 0..h2 {
                        uf.union_edge(u1_0, u2_id[q] as usize);
                    }
                } else if h2 == 1 {
                    let u2_0 = u2_id[0] as usize;
                    for p in 0..h1 {
                        uf.union_edge(u1_id[p] as usize, u2_0);
                    }
                } else {
                    for p in 0..h1 {
                        let m1p = u1_mask[p];
                        let u1p = u1_id[p] as usize;
                        for q in 0..h2 {
                            if (m1p & u2_mask[q]) != 0 {
                                uf.union_edge(u1p, u2_id[q] as usize);
                            }
                        }
                    }
                }
            }
        }
    }

    if h1 == 1 {
    } else if HAS_L2
        && R == 2
        && bal_id_s
        && k == 10
        && h1 == 2
        && h2 == 2
        && chg1_nz != 0
        && (chg1_nz & (chg1_nz - 1)) == 0
        && chg2_nz != 0
        && (chg2_nz & (chg2_nz - 1)) == 0
    {
        let u1a = u1_id[0] as usize;
        let u1b = u1_id[1] as usize;
        let u2a = u2_id[0] as usize;
        let u2b = u2_id[1] as usize;
        let split1 = chg1_nz.trailing_zeros() as usize + 1;
        let split2 = chg2_nz.trailing_zeros() as usize + 1;
        let w1 = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
        let w2 = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
        let (rhs1_0, rhs1_1) = single_split_rhs_k10(split1, d_a, seg_mean);
        let (rhs2_0, rhs2_1) = single_split_rhs_k10(split2, d_a, seg_mean);
        node_sink.push_node_l1(u1a, w1, rhs1_0, u64::from(u1_mask[0]));
        node_sink.push_node_l1(u1b, w1, rhs1_1, u64::from(u1_mask[1]));
        let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
        pair_sink.push_l1(u1_lo, u1_hi, -w1);
        node_sink.push_node_l2(u2a, w2, rhs2_0, u64::from(u2_mask[0]));
        node_sink.push_node_l2(u2b, w2, rhs2_1, u64::from(u2_mask[1]));
        let (u2_lo, u2_hi) = if u2a < u2b { (u2a, u2b) } else { (u2b, u2a) };
        pair_sink.push_l2(u2_lo, u2_hi, -w2);
        for p in 0..2 {
            let u1p = u1_id[p] as usize;
            let mk1 = u1_mask[p];
            let mp_inv = f64::from(mk1.count_ones()) * inv_k;
            for q in 0..2 {
                let u2q = u2_id[q] as usize;
                let mk2 = u2_mask[q];
                let co = (mk1 & mk2).count_ones();
                let val = f64::from(co) - mp_inv * f64::from(mk2.count_ones());
                if val != 0.0 {
                    pair_sink.push_l1(u1p, g_l1 + u2q, val);
                }
            }
        }
        return;
    } else if (!HAS_L2 || h2 == 1) && R == 2 && bal_id_s && k == 10 && h1 == 2 && chg1_nz != 0 && (chg1_nz & (chg1_nz - 1)) == 0 {
        let u1a = u1_id[0] as usize;
        let u1b = u1_id[1] as usize;
        let split = chg1_nz.trailing_zeros() as usize + 1;
        let w_pair = ((split as f64) * ((10 - split) as f64)) * inv_k;
        let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, seg_mean);
        node_sink.push_node_l1(u1a, w_pair, rhs0, u64::from(u1_mask[0]));
        node_sink.push_node_l1(u1b, w_pair, rhs1, u64::from(u1_mask[1]));
        let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
        pair_sink.push_l1(u1_lo, u1_hi, -w_pair);
        return;
    } else {
        for p in 0..h1 {
            p1[p] = (u1_id[p], u1_mask[p]);
        }
        if h1 == 2 {
            if p1[0].0 > p1[1].0 {
                p1.swap(0, 1);
            }
        } else {
            sort_u32_u32(&mut p1[..h1]);
        }
        for p in 0..h1 {
            let (u1_u, mk) = p1[p];
            let u1 = u1_u as usize;
            let mp = f64::from(mk.count_ones());
            let mut rhs_p = [0.0f64; R];
            let ym = if R == 2 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `t < k <= 32`, `d_a.len() >= k * 2`, `rhs_p.len() == 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let dptr = d_a.as_ptr();
                    let mut vr = _mm_setzero_pd();
                    let ym_out = if is_id_s {
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        u64::from(mk)
                    } else {
                        let mut ym_loc = 0u64;
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            ym_loc |= 1u64 << (cs_a[t] as usize);
                            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        ym_loc
                    };
                    if bal_id_s {
                        vr = _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), _mm_loadu_pd(seg_mean.as_ptr())));
                    }
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), vr);
                    ym_out
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let ym_out = if is_id_s {
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            rhs_p[0] += d_a[t * 2];
                            rhs_p[1] += d_a[t * 2 + 1];
                        }
                        u64::from(mk)
                    } else {
                        let mut ym_loc = 0u64;
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            ym_loc |= 1u64 << (cs_a[t] as usize);
                            rhs_p[0] += d_a[t * 2];
                            rhs_p[1] += d_a[t * 2 + 1];
                        }
                        ym_loc
                    };
                    if bal_id_s {
                        rhs_p[0] -= mp * seg_mean[0];
                        rhs_p[1] -= mp * seg_mean[1];
                    }
                    ym_out
                }
            } else {
                let ym_out = if is_id_s {
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        let off = t * R;
                        for j in 0..R {
                            rhs_p[j] += d_a[off + j];
                        }
                    }
                    u64::from(mk)
                } else {
                    let mut ym_loc = 0u64;
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        ym_loc |= 1u64 << (cs_a[t] as usize);
                        let off = t * R;
                        for j in 0..R {
                            rhs_p[j] += d_a[off + j];
                        }
                    }
                    ym_loc
                };
                if bal_id_s {
                    for j in 0..R {
                        rhs_p[j] -= mp * seg_mean[j];
                    }
                }
                ym_out
            };
            node_sink.push_node_l1(u1, mp - (mp * mp) * inv_k, rhs_p, if bal_s { ym } else { 0 });
            let rem = h1 - 1 - p;
            if rem > 0 {
                let mp_inv = mp * inv_k;
                let bkt = pair_sink.l1_bkt(u1);
                vec_ensure_cap(bkt, rem);
                let key_hi = (u1 as u64) << 32;
                for q in (p + 1)..h1 {
                    let (v_u, vmk) = p1[q];
                    // SAFETY: `vec_ensure_cap(bkt, rem)` reserved `rem` slots.
                    unsafe { vec_push_unchecked(bkt, (key_hi | (v_u as u64), -mp_inv * f64::from(vmk.count_ones()))) };
                }
            }
            if !bal_s && has_multi_s {
                emit_unbal_ls_mask::<R, false, S>(u1, mp, mk, inv_k, &cs_a[..k], seg_s_mask, node_sink);
            }
        }
    }

    if HAS_L2 && h2 > 1 {
        if h1 == 1 && R == 2 && bal_id_s && k == 10 && h2 == 2 && chg2_nz != 0 && (chg2_nz & (chg2_nz - 1)) == 0 {
            let u2a = u2_id[0] as usize;
            let u2b = u2_id[1] as usize;
            let split = chg2_nz.trailing_zeros() as usize + 1;
            let w_pair = ((split as f64) * ((10 - split) as f64)) * inv_k;
            let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, seg_mean);
            node_sink.push_node_l2(u2a, w_pair, rhs0, u64::from(u2_mask[0]));
            node_sink.push_node_l2(u2b, w_pair, rhs1, u64::from(u2_mask[1]));
            let (u2_lo, u2_hi) = if u2a < u2b { (u2a, u2b) } else { (u2b, u2a) };
            pair_sink.push_l2(u2_lo, u2_hi, -w_pair);
            return;
        }
        for q in 0..h2 {
            p2[q] = (u2_id[q], u2_mask[q]);
        }
        if h2 == 2 {
            if p2[0].0 > p2[1].0 {
                p2.swap(0, 1);
            }
        } else {
            sort_u32_u32(&mut p2[..h2]);
        }
        for p in 0..h2 {
            let (u2_raw_u, mk) = p2[p];
            let u2_raw_id = u2_raw_u as usize;
            let mp = f64::from(mk.count_ones());
            let mut rhs_p = [0.0f64; R];
            let ym = if R == 2 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `t < k <= 32`, `d_a.len() >= k * 2`, `rhs_p.len() == 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let dptr = d_a.as_ptr();
                    let mut vr = _mm_setzero_pd();
                    let ym_out = if is_id_s {
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        u64::from(mk)
                    } else {
                        let mut ym_loc = 0u64;
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            ym_loc |= 1u64 << (cs_a[t] as usize);
                            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        ym_loc
                    };
                    if bal_id_s {
                        vr = _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), _mm_loadu_pd(seg_mean.as_ptr())));
                    }
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), vr);
                    ym_out
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    let ym_out = if is_id_s {
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            rhs_p[0] += d_a[t * 2];
                            rhs_p[1] += d_a[t * 2 + 1];
                        }
                        u64::from(mk)
                    } else {
                        let mut ym_loc = 0u64;
                        let mut b = mk;
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            ym_loc |= 1u64 << (cs_a[t] as usize);
                            rhs_p[0] += d_a[t * 2];
                            rhs_p[1] += d_a[t * 2 + 1];
                        }
                        ym_loc
                    };
                    if bal_id_s {
                        rhs_p[0] -= mp * seg_mean[0];
                        rhs_p[1] -= mp * seg_mean[1];
                    }
                    ym_out
                }
            } else {
                let ym_out = if is_id_s {
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        let off = t * R;
                        for j in 0..R {
                            rhs_p[j] += d_a[off + j];
                        }
                    }
                    u64::from(mk)
                } else {
                    let mut ym_loc = 0u64;
                    let mut b = mk;
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        ym_loc |= 1u64 << (cs_a[t] as usize);
                        let off = t * R;
                        for j in 0..R {
                            rhs_p[j] += d_a[off + j];
                        }
                    }
                    ym_loc
                };
                if bal_id_s {
                    for j in 0..R {
                        rhs_p[j] -= mp * seg_mean[j];
                    }
                }
                ym_out
            };
            node_sink.push_node_l2(u2_raw_id, mp - (mp * mp) * inv_k, rhs_p, if bal_s { ym } else { 0 });
            let mp_inv = mp * inv_k;
            for q in (p + 1)..h2 {
                let (v_u, vmk) = p2[q];
                pair_sink.push_l2(u2_raw_id, v_u as usize, -mp_inv * f64::from(vmk.count_ones()));
            }
            if !bal_s && has_multi_s {
                emit_unbal_ls_mask::<R, true, S>(u2_raw_id, mp, mk, inv_k, &cs_a[..k], seg_s_mask, node_sink);
            }
        }
        if h1 >= 2 {
            for p in 0..h1 {
                let (u1_u, mk1) = p1[p];
                let u1 = u1_u as usize;
                let mp_inv = f64::from(mk1.count_ones()) * inv_k;
                let bkt = pair_sink.l1_bkt(u1);
                vec_ensure_cap(bkt, h2);
                let key_hi = (u1 as u64) << 32;
                for q in 0..h2 {
                    let (u2_u, mk2) = p2[q];
                    let co = (mk1 & mk2).count_ones();
                    let val = f64::from(co) - mp_inv * f64::from(mk2.count_ones());
                    if val != 0.0 {
                        // SAFETY: `vec_ensure_cap(bkt, h2)` reserved up to `h2` slots.
                        unsafe { vec_push_unchecked(bkt, (key_hi | ((g_l1 + u2_u as usize) as u64), val)) };
                    }
                }
            }
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_panel_seg_nonfast10_inner<const R: usize, const HAS_L2: bool, const AVX2: bool, S: NodeSink<R>, U: UfSink>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    g_l1: usize,
    full_s_mask: u64,
    task_pair_limit: u64,
    raw_pairs: &mut u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
    d_a: &mut [f64; 128],
) -> bool {
    let mut cs_a = [0u32; 32];
    let mut u1_raw = [0u32; 32];
    let mut u1_mask = [0u32; 32];
    let mut u2_raw = [0u32; 32];
    let mut u2_mask = [0u32; 32];
    let mut l1_tmp = [0u32; 32];
    let mut l2_tmp = [0u32; 32];
    let mut m_tmp = [0.0f64; 128];
    let mut u1_id = [0u32; 32];
    let mut u2_id = [0u32; 32];

    let (is_id_s, seg_s_mask) = if fast_s10 {
        (true, 0x3FFu64)
    } else if full_seg {
        let mut id_s = true;
        let mut smask = 0u64;
        for t in 0..k {
            let cs = map_s[fu_s[r0 + t] as usize];
            cs_a[t] = cs;
            id_s &= cs == t as u32;
            smask |= 1u64 << (cs as usize);
        }
        (id_s, smask)
    } else {
        let Some(al) = alive else { return false };
        let mut id_s = true;
        let mut smask = 0u64;
        let mut t = 0usize;
        for idx in r0..r1 {
            if al[idx] == 0 {
                continue;
            }
            let cs = map_s[fu_s[idx] as usize];
            cs_a[t] = cs;
            id_s &= cs == t as u32;
            smask |= 1u64 << (cs as usize);
            l1_tmp[t] = fu_l1[idx];
            if HAS_L2 {
                l2_tmp[t] = fl2_ref[idx];
            }
            m_tmp[t * R..(t + 1) * R].copy_from_slice(&model[idx * R..(idx + 1) * R]);
            t += 1;
        }
        debug_assert_eq!(t, k);
        (id_s, smask)
    };
    let l1_seg: &[u32] = if full_seg { &fu_l1[r0..r0 + k] } else { &l1_tmp[..k] };
    let l2_seg: &[u32] = if !HAS_L2 {
        &[]
    } else if full_seg {
        &fl2_ref[r0..r0 + k]
    } else {
        &l2_tmp[..k]
    };

    let rl1_0 = l1_seg[0];
    u1_raw[0] = rl1_0;
    let mut chg1_nz = 0u32;
    let mut h1 = 1usize;
    if k == 10 {
        let s = l1_seg;
        #[cfg(target_arch = "x86_64")]
        let chg1 = if AVX2 {
            // SAFETY: `s` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
            unsafe { k10_change_mask_avx2(s.as_ptr()) }
        } else {
            ((s[0] != s[1]) as u32)
                | (((s[1] != s[2]) as u32) << 1)
                | (((s[2] != s[3]) as u32) << 2)
                | (((s[3] != s[4]) as u32) << 3)
                | (((s[4] != s[5]) as u32) << 4)
                | (((s[5] != s[6]) as u32) << 5)
                | (((s[6] != s[7]) as u32) << 6)
                | (((s[7] != s[8]) as u32) << 7)
                | (((s[8] != s[9]) as u32) << 8)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let chg1 = ((s[0] != s[1]) as u32)
            | (((s[1] != s[2]) as u32) << 1)
            | (((s[2] != s[3]) as u32) << 2)
            | (((s[3] != s[4]) as u32) << 3)
            | (((s[4] != s[5]) as u32) << 4)
            | (((s[5] != s[6]) as u32) << 5)
            | (((s[6] != s[7]) as u32) << 6)
            | (((s[7] != s[8]) as u32) << 7)
            | (((s[8] != s[9]) as u32) << 8);
        chg1_nz = chg1;
        if chg1 == 0 {
            u1_mask[0] = 0x3FFu32;
        } else if (chg1 & (chg1 - 1)) == 0 {
            let split1 = chg1.trailing_zeros() as usize + 1;
            let m0 = (1u32 << split1) - 1;
            h1 = 2;
            u1_raw[1] = s[split1];
            u1_mask[0] = m0;
            u1_mask[1] = 0x3FFu32 ^ m0;
        } else {
            h1 = k10_decode_multi_runs(s, chg1, &mut u1_raw, &mut u1_mask);
        }
    } else {
        u1_mask[0] = 1u32;
        let mut last_raw1 = rl1_0;
        let mut last_p1 = 0usize;
        for t in 1..k {
            let rl1 = l1_seg[t];
            let bit_t = 1u32 << t;
            if rl1 == last_raw1 {
                u1_mask[last_p1] |= bit_t;
            } else {
                let mut p = 0usize;
                while p < h1 && u1_raw[p] != rl1 {
                    p += 1;
                }
                if p == h1 {
                    u1_raw[h1] = rl1;
                    u1_mask[h1] = bit_t;
                    last_p1 = h1;
                    h1 += 1;
                } else {
                    u1_mask[p] |= bit_t;
                    last_p1 = p;
                }
                last_raw1 = rl1;
            }
        }
    }

    let mut chg2_nz = 0u32;
    let h2 = if HAS_L2 {
        let rl2_0 = l2_seg[0];
        u2_raw[0] = rl2_0;
        if k == 10 {
            let s = l2_seg;
            #[cfg(target_arch = "x86_64")]
            let chg2 = if AVX2 {
                // SAFETY: `s` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
                unsafe { k10_change_mask_avx2(s.as_ptr()) }
            } else {
                ((s[0] != s[1]) as u32)
                    | (((s[1] != s[2]) as u32) << 1)
                    | (((s[2] != s[3]) as u32) << 2)
                    | (((s[3] != s[4]) as u32) << 3)
                    | (((s[4] != s[5]) as u32) << 4)
                    | (((s[5] != s[6]) as u32) << 5)
                    | (((s[6] != s[7]) as u32) << 6)
                    | (((s[7] != s[8]) as u32) << 7)
                    | (((s[8] != s[9]) as u32) << 8)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let chg2 = ((s[0] != s[1]) as u32)
                | (((s[1] != s[2]) as u32) << 1)
                | (((s[2] != s[3]) as u32) << 2)
                | (((s[3] != s[4]) as u32) << 3)
                | (((s[4] != s[5]) as u32) << 4)
                | (((s[5] != s[6]) as u32) << 5)
                | (((s[6] != s[7]) as u32) << 6)
                | (((s[7] != s[8]) as u32) << 7)
                | (((s[8] != s[9]) as u32) << 8);
            chg2_nz = chg2;
            if chg2 == 0 {
                u2_mask[0] = 0x3FFu32;
                1usize
            } else if (chg2 & (chg2 - 1)) == 0 {
                let split2 = chg2.trailing_zeros() as usize + 1;
                let m0 = (1u32 << split2) - 1;
                u2_raw[1] = s[split2];
                u2_mask[0] = m0;
                u2_mask[1] = 0x3FFu32 ^ m0;
                2usize
            } else {
                k10_decode_multi_runs(s, chg2, &mut u2_raw, &mut u2_mask)
            }
        } else {
            u2_mask[0] = 1u32;
            let mut h2_loc = 1usize;
            let mut last_raw2 = rl2_0;
            let mut last_p2 = 0usize;
            for t in 1..k {
                let rl2 = l2_seg[t];
                let bit_t = 1u32 << t;
                if rl2 == last_raw2 {
                    u2_mask[last_p2] |= bit_t;
                } else {
                    let mut p = 0usize;
                    while p < h2_loc && u2_raw[p] != rl2 {
                        p += 1;
                    }
                    if p == h2_loc {
                        u2_raw[h2_loc] = rl2;
                        u2_mask[h2_loc] = bit_t;
                        last_p2 = h2_loc;
                        h2_loc += 1;
                    } else {
                        u2_mask[p] |= bit_t;
                        last_p2 = p;
                    }
                    last_raw2 = rl2;
                }
            }
            h2_loc
        }
    } else {
        0usize
    };
    let is_stayer = h1 == 1 && (!HAS_L2 || h2 == 1);
    let fused_stayer_s10 = R == 2 && is_stayer && fast_s10;

    let mut seg_sum = [0.0f64; R];
    if R == 2 {
        #[cfg(target_arch = "x86_64")]
        if AVX2 {
            // SAFETY: `r0 + k <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= k * 2`, `small.rhs_s.len() >= 20` if `fused_stayer_s10`.
            unsafe {
                use std::arch::x86_64::*;
                let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
                let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
                let mptr = if full_seg { model.as_ptr().add(r0 * 2) } else { m_tmp.as_ptr() };
                let dptr = d_a.as_mut_ptr();
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let mut vs = _mm256_setzero_pd();
                let mut vgdiag = _mm256_setzero_pd();
                let mut vg01 = _mm256_setzero_pd();
                let mut vsr2 = _mm256_setzero_pd();
                let mut t = 0usize;
                while t + 2 <= k {
                    let vz = _mm256_loadu_pd(mptr.add(t * 2));
                    let vd = _mm256_sub_pd(vz, vc0_4);
                    if fused_stayer_s10 {
                        let rp = rhs_ptr.add(t * 2);
                        _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
                    } else {
                        _mm256_storeu_pd(dptr.add(t * 2), vd);
                    }
                    vs = _mm256_add_pd(vs, vd);
                    vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                    vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                    vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                    t += 2;
                }
                let mut vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
                let mut vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
                let mut vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
                let mut g01 = _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01))
                    + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
                if t < k {
                    let vz = _mm_loadu_pd(mptr.add(t * 2));
                    let vd = _mm_sub_pd(vz, vc0_2);
                    _mm_storeu_pd(dptr.add(t * 2), vd);
                    vs_2 = _mm_add_pd(vs_2, vd);
                    vsr2_2 = _mm_fmadd_pd(vz, vz, vsr2_2);
                    vgdiag_2 = _mm_fmadd_pd(vd, vd, vgdiag_2);
                    g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                }
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
                _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs_2));
                _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2_2));
                let mut gtmp = [0.0f64; 2];
                _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag_2);
                loc_g_xx[0][0] += gtmp[0];
                loc_g_xx[0][1] += g01;
                loc_g_xx[1][1] += gtmp[1];
            }
        } else {
            // SAFETY: `r0 + k <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let vc0 = _mm_loadu_pd(c0_arr.as_ptr());
                let mptr = if full_seg { model.as_ptr().add(r0 * 2) } else { m_tmp.as_ptr() };
                let dptr = d_a.as_mut_ptr();
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let mut vs = _mm_setzero_pd();
                let mut vgdiag = _mm_setzero_pd();
                let mut g01 = 0.0f64;
                let mut vsr2 = _mm_setzero_pd();
                for t in 0..k {
                    let vz = _mm_loadu_pd(mptr.add(t * 2));
                    let vd = _mm_sub_pd(vz, vc0);
                    if fused_stayer_s10 {
                        let rp = rhs_ptr.add(t * 2);
                        _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), vd));
                    } else {
                        _mm_storeu_pd(dptr.add(t * 2), vd);
                    }
                    vs = _mm_add_pd(vs, vd);
                    vsr2 = _mm_add_pd(vsr2, _mm_mul_pd(vz, vz));
                    vgdiag = _mm_add_pd(vgdiag, _mm_mul_pd(vd, vd));
                    g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                }
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs);
                _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs));
                _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2));
                let mut gtmp = [0.0f64; 2];
                _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag);
                loc_g_xx[0][0] += gtmp[0];
                loc_g_xx[0][1] += g01;
                loc_g_xx[1][1] += gtmp[1];
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let m_sl: &[f64] = if full_seg { &model[r0 * 2..(r0 + k) * 2] } else { &m_tmp[..k * 2] };
            for t in 0..k {
                let base = t * 2;
                let z0 = m_sl[base];
                let z1 = m_sl[base + 1];
                let d0 = z0 - c0_arr[0];
                let d1 = z1 - c0_arr[1];
                if fused_stayer_s10 {
                    small.rhs_s[t * 2] += d0;
                    small.rhs_s[t * 2 + 1] += d1;
                } else {
                    d_a[t * 2] = d0;
                    d_a[t * 2 + 1] = d1;
                }
                loc_sum_d[0] += d0;
                loc_sum_d[1] += d1;
                loc_sum_raw2[0] += z0 * z0;
                loc_sum_raw2[1] += z1 * z1;
                seg_sum[0] += d0;
                seg_sum[1] += d1;
                loc_g_xx[0][0] += d0 * d0;
                loc_g_xx[0][1] += d0 * d1;
                loc_g_xx[1][1] += d1 * d1;
            }
        }
    } else {
        let m_sl: &[f64] = if full_seg { &model[r0 * R..(r0 + k) * R] } else { &m_tmp[..k * R] };
        for t in 0..k {
            let zrow = &m_sl[t * R..(t + 1) * R];
            let mut dr = [0.0f64; R];
            let d_off = t * R;
            for j in 0..R {
                let z = zrow[j];
                let d = z - c0_arr[j];
                dr[j] = d;
                d_a[d_off + j] = d;
                loc_sum_d[j] += d;
                loc_sum_raw2[j] += z * z;
                seg_sum[j] += d;
            }
            for a in 0..R {
                let da = dr[a];
                for b in a..R {
                    loc_g_xx[a][b] += da * dr[b];
                }
            }
        }
    }

    // SAFETY: `1 <= k <= 32`.
    let inv_k = unsafe { *INV_K_LUT.get_unchecked(k) };
    let mut seg_mean = [0.0f64; R];
    for j in 0..R {
        seg_mean[j] = seg_sum[j] * inv_k;
        let rb1 = (k as f64) * c0_arr[j] + seg_sum[j];
        loc_b1sq[j] += (rb1 * rb1) * inv_k;
    }
    for a in 0..R {
        let ma = seg_mean[a];
        for b in a..R {
            loc_b1_gram[a][b] += ma * seg_sum[b];
        }
    }

    let bal_s = g_s >= 2 && k == g_s && seg_s_mask == full_s_mask;
    let has_multi_s = !seg_s_mask.is_power_of_two();
    if bal_s {
        *loc_bal_s_cnt += 1;
    } else if has_multi_s {
        update_unbal_s_ss(&cs_a[..k], seg_s_mask, g_s, inv_k, &mut small.s_ss);
    }

    if is_stayer {
        if HAS_L2 {
            if let Some(uf) = l1l2_uf.as_deref_mut() {
                if !uf.is_done() {
                    let u1_0 = map_l1[u1_raw[0] as usize];
                    let u2_0 = ml2_ref[u2_raw[0] as usize];
                    uf.union_edge(u1_0 as usize, u2_0 as usize);
                }
            }
        }
        if has_multi_s {
            if bal_s {
                for j in 0..R {
                    vbal_mean_sub[j] += seg_mean[j];
                }
                if fused_stayer_s10 {
                } else if R == 2 {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `cs_a[..k] < g_s <= 64`, `small.rhs_s.len() >= g_s * 2`, `d_a.len() >= k * 2`.
                    unsafe {
                        use std::arch::x86_64::*;
                        let rhs_ptr = small.rhs_s.as_mut_ptr();
                        let dptr = d_a.as_ptr();
                        if is_id_s {
                            for t in 0..k {
                                let dst = rhs_ptr.add(t * 2);
                                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                            }
                        } else {
                            for t in 0..k {
                                let dst = rhs_ptr.add((cs_a[t] as usize) * 2);
                                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for t in 0..k {
                        let c = if is_id_s { t } else { cs_a[t] as usize };
                        small.rhs_s[c * 2] += d_a[t * 2];
                        small.rhs_s[c * 2 + 1] += d_a[t * 2 + 1];
                    }
                } else if is_id_s {
                    for t in 0..k {
                        let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                        let src = &d_a[t * R..(t + 1) * R];
                        for j in 0..R {
                            dst[j] += src[j];
                        }
                    }
                } else {
                    for t in 0..k {
                        let cs_t = cs_a[t] as usize;
                        let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                        let src = &d_a[t * R..(t + 1) * R];
                        for j in 0..R {
                            dst[j] += src[j];
                        }
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = cs_a[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j] - seg_mean[j];
                    }
                }
            }
        }
        return true;
    }

    let u1_0 = map_l1[u1_raw[0] as usize];
    u1_id[0] = u1_0;
    node_sink.prefetch_l1(u1_0 as usize);
    for p in 1..h1 {
        let u1p = map_l1[u1_raw[p] as usize];
        u1_id[p] = u1p;
        node_sink.prefetch_l1(u1p as usize);
    }
    if HAS_L2 {
        for q in 0..h2 {
            let u2q = ml2_ref[u2_raw[q] as usize];
            u2_id[q] = u2q;
            node_sink.prefetch_l2(u2q as usize);
        }
    }
    let same_part = if HAS_L2 && h1 == h2 {
        if h1 == 1 {
            u1_mask[0] == u2_mask[0]
        } else if h1 == 2 {
            u1_mask[0] == u2_mask[0] && u1_mask[1] == u2_mask[1]
        } else {
            let mut diff = 0u32;
            for idx in 0..h1 {
                diff |= u1_mask[idx] ^ u2_mask[idx];
            }
            diff == 0
        }
    } else {
        false
    };

    let bal_id_s = bal_s && is_id_s;
    if bal_id_s {
        for j in 0..R {
            vbal_mean_sub[j] += seg_mean[j];
        }
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `small.rhs_s.len() >= g_s * 2 >= k * 2`, `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let dptr = d_a.as_ptr();
                if AVX2 && k == 10 {
                    for t in (0..10).step_by(2) {
                        let dst = rhs_ptr.add(t * 2);
                        _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(dptr.add(t * 2))));
                    }
                } else {
                    for t in 0..k {
                        let dst = rhs_ptr.add(t * 2);
                        _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..k {
                small.rhs_s[t * 2] += d_a[t * 2];
                small.rhs_s[t * 2 + 1] += d_a[t * 2 + 1];
            }
        } else {
            for t in 0..k {
                let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                let src = &d_a[t * R..(t + 1) * R];
                for j in 0..R {
                    dst[j] += src[j];
                }
            }
        }
    } else {
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let vm = _mm_loadu_pd(seg_mean.as_ptr());
                let dptr = d_a.as_mut_ptr();
                for t in 0..k {
                    let p = dptr.add(t * 2);
                    _mm_storeu_pd(p, _mm_sub_pd(_mm_loadu_pd(p), vm));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..k {
                d_a[t * 2] -= seg_mean[0];
                d_a[t * 2 + 1] -= seg_mean[1];
            }
        } else {
            for t in 0..k {
                let dst = &mut d_a[t * R..(t + 1) * R];
                for j in 0..R {
                    dst[j] -= seg_mean[j];
                }
            }
        }
        if has_multi_s {
            if R == 2 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `cs_a[..k] < g_s <= 64`, `small.rhs_s.len() >= g_s * 2`, `d_a.len() >= k * 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let dptr = d_a.as_ptr();
                    if is_id_s {
                        for t in 0..k {
                            let dst = rhs_ptr.add(t * 2);
                            _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                        }
                    } else {
                        for t in 0..k {
                            let dst = rhs_ptr.add((cs_a[t] as usize) * 2);
                            _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for t in 0..k {
                    let c = if is_id_s { t } else { cs_a[t] as usize };
                    small.rhs_s[c * 2] += d_a[t * 2];
                    small.rhs_s[c * 2 + 1] += d_a[t * 2 + 1];
                }
            } else if is_id_s {
                for t in 0..k {
                    let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = cs_a[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            }
        }
    }

    let p1_cnt = h1.saturating_sub(1) * h1 / 2;
    let p2_cnt = if HAS_L2 { h2.saturating_sub(1) * h2 / 2 } else { 0 };
    let px_cnt = if HAS_L2 && h1 >= 2 && h2 >= 2 { h1 * h2 } else { 0 };
    *raw_pairs += (p1_cnt + p2_cnt + px_cnt) as u64;
    if *raw_pairs > task_pair_limit {
        return false;
    }

    if same_part {
        if R == 2 && bal_id_s && k == 10 && h1 == 2 && chg1_nz != 0 && (chg1_nz & (chg1_nz - 1)) == 0 {
            let u1a = u1_id[0] as usize;
            let u1b = u1_id[1] as usize;
            let u2a = u2_id[0] as usize;
            let u2b = u2_id[1] as usize;
            if let Some(uf) = l1l2_uf.as_deref_mut() {
                if !uf.is_done() {
                    uf.union_edge(u1a, u2a);
                    uf.union_edge(u1b, u2b);
                }
            }
            let split = chg1_nz.trailing_zeros() as usize + 1;
            let m0 = split as f64;
            let m1 = (10 - split) as f64;
            let w_pair = (m0 * m1) * inv_k;
            let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, &seg_mean);
            node_sink.push_node_l1(u1a, w_pair, rhs0, u64::from(u1_mask[0]));
            node_sink.push_node_l1(u1b, w_pair, rhs1, u64::from(u1_mask[1]));
            let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
            pair_sink.push_l1(u1_lo, u1_hi, -w_pair);
            node_sink.push_node_l2(u2a, w_pair, rhs0, u64::from(u1_mask[0]));
            node_sink.push_node_l2(u2b, w_pair, rhs1, u64::from(u1_mask[1]));
            pair_sink.push_l2(u2a, u2b, -w_pair);
            let b1a = pair_sink.l1_bkt(u1a);
            let k1a = (u1a as u64) << 32;
            vec_ensure_cap(b1a, 2);
            // SAFETY: `vec_ensure_cap(b1a, 2)` guaranteed capacity for 2 pushes.
            unsafe {
                vec_push_unchecked(b1a, (k1a | ((g_l1 + u2a) as u64), w_pair));
                vec_push_unchecked(b1a, (k1a | ((g_l1 + u2b) as u64), -w_pair));
            }
            let b1b = pair_sink.l1_bkt(u1b);
            let k1b = (u1b as u64) << 32;
            vec_ensure_cap(b1b, 2);
            // SAFETY: `vec_ensure_cap(b1b, 2)` guaranteed capacity for 2 pushes.
            unsafe {
                vec_push_unchecked(b1b, (k1b | ((g_l1 + u2b) as u64), w_pair));
                vec_push_unchecked(b1b, (k1b | ((g_l1 + u2a) as u64), -w_pair));
            }
            return true;
        }
        run_panel_same_part_general::<R, S, U>(
            h1, k, inv_k, g_l1, is_id_s, bal_s, bal_id_s, has_multi_s, seg_s_mask, &cs_a, &u1_id, &u1_mask, &u2_id, d_a, &seg_mean, node_sink,
            pair_sink, l1l2_uf,
        );
        return true;
    }

    run_panel_diff_part_general::<R, HAS_L2, S, U>(
        h1, h2, k, chg1_nz, chg2_nz, inv_k, g_l1, is_id_s, bal_s, bal_id_s, has_multi_s, seg_s_mask, &cs_a, &u1_id, &u1_mask, &u2_id, &u2_mask,
        d_a, &seg_mean, node_sink, pair_sink, l1l2_uf,
    );
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_seg_nonfast10_avx2<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    g_l1: usize,
    full_s_mask: u64,
    task_pair_limit: u64,
    raw_pairs: &mut u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
    d_a: &mut [f64; 128],
) -> bool {
    run_panel_seg_nonfast10_inner::<R, HAS_L2, true, S, U>(
        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, c0_arr, g_s, g_l1, full_s_mask,
        task_pair_limit, raw_pairs, loc_sum_d, loc_sum_raw2, loc_b1sq, loc_g_xx, loc_b1_gram, vbal_mean_sub, loc_bal_s_cnt, small, node_sink,
        pair_sink, l1l2_uf, d_a,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_panel_seg_nonfast10_scalar<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    g_l1: usize,
    full_s_mask: u64,
    task_pair_limit: u64,
    raw_pairs: &mut u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
    d_a: &mut [f64; 128],
) -> bool {
    run_panel_seg_nonfast10_inner::<R, HAS_L2, false, S, U>(
        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, c0_arr, g_s, g_l1, full_s_mask,
        task_pair_limit, raw_pairs, loc_sum_d, loc_sum_raw2, loc_b1sq, loc_g_xx, loc_b1_gram, vbal_mean_sub, loc_bal_s_cnt, small, node_sink,
        pair_sink, l1l2_uf, d_a,
    )
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn single_split_rhs_k10_ptr<const R: usize>(split: usize, dptr: *const f64, seg_mean: [f64; 2]) -> ([f64; R], [f64; R]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(R, 2);
    let mut r0 = [0.0f64; R];
    let mut r1 = [0.0f64; R];
    // SAFETY: caller guarantees `1 <= split <= 9`, `dptr` covers 20 `f64`s, `R == 2`, and AVX2 enabled.
    unsafe {
        let vmean = _mm_loadu_pd(seg_mean.as_ptr());
        let vzero = _mm_setzero_pd();
        if split <= 5 {
            let mut vr0 = vzero;
            for t in 0..split {
                vr0 = _mm_add_pd(vr0, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr0 = _mm_sub_pd(vr0, _mm_mul_pd(_mm_set1_pd(split as f64), vmean));
            _mm_storeu_pd(r0.as_mut_ptr(), vr0);
            _mm_storeu_pd(r1.as_mut_ptr(), _mm_sub_pd(vzero, vr0));
        } else {
            let mut vr1 = vzero;
            for t in split..10 {
                vr1 = _mm_add_pd(vr1, _mm_loadu_pd(dptr.add(t * 2)));
            }
            vr1 = _mm_sub_pd(vr1, _mm_mul_pd(_mm_set1_pd((10 - split) as f64), vmean));
            _mm_storeu_pd(r1.as_mut_ptr(), vr1);
            _mm_storeu_pd(r0.as_mut_ptr(), _mm_sub_pd(vzero, vr1));
        }
    }
    (r0, r1)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn subset_sum_k10_r2_avx512(
    mask: u32,
    d0: std::arch::x86_64::__m512d,
    d1: std::arch::x86_64::__m512d,
    d2: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m128d {
    use std::arch::x86_64::*;
    const EXPAND2_4BIT: [u8; 16] = [
        0x00, 0x03, 0x0C, 0x0F, 0x30, 0x33, 0x3C, 0x3F,
        0xC0, 0xC3, 0xCC, 0xCF, 0xF0, 0xF3, 0xFC, 0xFF,
    ];
    // SAFETY: masked shifts bound all indices to `0..16`; AVX-512F+DQ+VL verified.
    unsafe {
        let k0 = *EXPAND2_4BIT.get_unchecked((mask & 0xF) as usize);
        let k1 = *EXPAND2_4BIT.get_unchecked(((mask >> 4) & 0xF) as usize);
        let k2 = *EXPAND2_4BIT.get_unchecked(((mask >> 8) & 0x3) as usize);
        let s0 = _mm512_maskz_mov_pd(k0, d0);
        let s01 = _mm512_mask_add_pd(s0, k1, s0, d1);
        let h256 = _mm256_add_pd(_mm512_castpd512_pd256(s01), _mm512_extractf64x4_pd::<1>(s01));
        let h256 = _mm256_mask_add_pd(h256, k2, h256, d2);
        _mm_add_pd(_mm256_castpd256_pd128(h256), _mm256_extractf128_pd::<1>(h256))
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn single_split_rhs_k10_avx512<const R: usize>(
    split: usize,
    d0: std::arch::x86_64::__m512d,
    d1: std::arch::x86_64::__m512d,
    d2: std::arch::x86_64::__m256d,
    vmean: std::arch::x86_64::__m128d,
) -> ([f64; R], [f64; R]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(R, 2);
    debug_assert!((1..=9).contains(&split));
    let mut r0 = [0.0f64; R];
    let mut r1 = [0.0f64; R];
    // SAFETY: `1 <= split <= 9`, `R == 2`, and AVX-512F+DQ+VL+FMA verified.
    unsafe {
        let mk0 = (1u32 << split) - 1;
        let sum0 = subset_sum_k10_r2_avx512(mk0, d0, d1, d2);
        let vr0 = _mm_sub_pd(sum0, _mm_mul_pd(_mm_set1_pd(*M_K10_LUT.get_unchecked(split)), vmean));
        let vr1 = _mm_sub_pd(_mm_setzero_pd(), vr0);
        _mm_storeu_pd(r0.as_mut_ptr(), vr0);
        _mm_storeu_pd(r1.as_mut_ptr(), vr1);
    }
    (r0, r1)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sort_u64_small_ptr(p: *mut u64, n: usize) {
    // SAFETY: caller guarantees `p` is valid for `n` elements (`n <= 10`).
    unsafe {
        for i in 1..n {
            let cur = *p.add(i);
            let mut j = i;
            while j > 0 && *p.add(j - 1) > cur {
                *p.add(j) = *p.add(j - 1);
                j -= 1;
            }
            *p.add(j) = cur;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn subset_sum_k10_r2_avx2(mask: u32, dptr: *const f64) -> std::arch::x86_64::__m128d {
    use std::arch::x86_64::*;
    let mut b = mask;
    // SAFETY: caller guarantees `mask != 0` with bits in `0..10` and `dptr` covers 20 `f64`s.
    unsafe {
        let mut vr = _mm_setzero_pd();
        while b != 0 {
            let t = b.trailing_zeros() as usize;
            b &= b - 1;
            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
        }
        vr
    }
}

/// Register-resident AVX2 run decoder + fused map lookup + prefetch for `k == 10` multi-switch segments.
/// Pure AVX2 (no AVX-512 instructions) so it inlines safely into both `_avx512` and `_avx2` chunk loops.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn k10_decode_panel_multi_runs_avx2<F: Fn(usize)>(
    s_ptr: *const u32,
    r0_raw: u32,
    chg: u32,
    map_ptr: *const u32,
    map_len: usize,
    pref: F,
    u_id: &mut [u32; 16],
    u_cnt: &mut [u8; 16],
    u_mask: &mut [u32; 16],
) -> usize {
    use std::arch::x86_64::*;
    let mut rem = chg & 0x1FF;
    debug_assert!(rem != 0 && (rem & (rem - 1)) != 0);
    // SAFETY: caller guarantees AVX2 support, `s_ptr` has >= 10 entries, and `chg & 0x1FF` has >= 2 bits set.
    unsafe {
        if (r0_raw as usize) >= map_len {
            return usize::MAX;
        }
        let up0 = *map_ptr.add(r0_raw as usize);
        *u_id.get_unchecked_mut(0) = up0;
        pref(up0 as usize);
        let first_end = rem.trailing_zeros() as usize + 1;
        rem &= rem - 1;
        *u_cnt.get_unchecked_mut(0) = first_end as u8;
        *u_mask.get_unchecked_mut(0) = (1u32 << first_end) - 1;

        let r1_raw = *s_ptr.add(first_end);
        if (r1_raw as usize) >= map_len {
            return usize::MAX;
        }
        let up1 = *map_ptr.add(r1_raw as usize);
        *u_id.get_unchecked_mut(1) = up1;
        pref(up1 as usize);
        let second_end = if rem != 0 {
            let sp = rem.trailing_zeros() as usize + 1;
            rem &= rem - 1;
            sp
        } else {
            10
        };
        *u_cnt.get_unchecked_mut(1) = (second_end - first_end) as u8;
        *u_mask.get_unchecked_mut(1) = ((1u32 << second_end) - 1) ^ ((1u32 << first_end) - 1);
        if second_end == 10 {
            return 2;
        }

        let mut v_raw = _mm256_castsi128_si256(_mm_set_epi32(0, 0, r1_raw as i32, r0_raw as i32));
        let lane_masks_p = K10_LANE_MASKS.0.as_ptr();
        let mut h = 2usize;
        let mut prev_t = second_end;
        loop {
            let next_end = if rem != 0 {
                let sp = rem.trailing_zeros() as usize + 1;
                rem &= rem - 1;
                sp
            } else {
                10
            };
            let run_len = (next_end - prev_t) as u8;
            let run_mask = ((1u32 << next_end) - 1) ^ ((1u32 << prev_t) - 1);
            let rcur = *s_ptr.add(prev_t);
            let v_rcur = _mm256_set1_epi32(rcur as i32);
            let valid_mask = (1u32 << h.min(8)) - 1;
            let eq_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_raw, v_rcur))) as u32) & valid_mask;
            if eq_mask == 0 {
                if (rcur as usize) >= map_len {
                    return usize::MAX;
                }
                let up = *map_ptr.add(rcur as usize);
                *u_id.get_unchecked_mut(h) = up;
                pref(up as usize);
                if h < 8 {
                    v_raw = _mm256_blendv_epi8(v_raw, v_rcur, _mm256_load_si256(lane_masks_p.add(h).cast()));
                }
                *u_cnt.get_unchecked_mut(h) = run_len;
                *u_mask.get_unchecked_mut(h) = run_mask;
                h += 1;
            } else {
                let p = eq_mask.trailing_zeros() as usize;
                *u_cnt.get_unchecked_mut(p) += run_len;
                *u_mask.get_unchecked_mut(p) |= run_mask;
            }
            if next_end == 10 {
                break;
            }
            prev_t = next_end;
        }
        h
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_fast10_chunk_avx512<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink, A: K10Avx512Acc>(
    mut s: usize,
    seg_end: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_l1: usize,
    task_pair_limit: u64,
    raw_pairs: &mut u64,
    fast_b1sq: &mut [f64; R],
    fast_b1_gram: &mut [[f64; R]; R],
    fast_vbal_mean_sub: &mut [f64; R],
    fast_bal_s_cnt: &mut u64,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
    k10_acc: &mut A,
) -> usize {
    debug_assert_eq!(R, 2);
    if s >= seg_end || seg_end >= seg_off.len() || seg_end > seg_cnt.len() {
        return s;
    }
    let row_end = seg_off[seg_end] as usize;
    if row_end > fu_s.len() || row_end > fu_l1.len() || row_end * 2 > model.len() {
        return s;
    }
    if HAS_L2 && row_end > fl2_ref.len() {
        return s;
    }

    const ID8_BYTES: u64 = u64::from_ne_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
    const ID2_BYTES: u16 = u16::from_ne_bytes([8, 9]);
    let inv_k = INV_K_LUT[10];
    let seg_off_ptr = seg_off.as_ptr();
    let seg_cnt_ptr = seg_cnt.as_ptr();
    let fu_s_ptr = fu_s.as_ptr();
    let fu_l1_ptr = fu_l1.as_ptr();
    let fl2_ptr = fl2_ref.as_ptr();
    let map_l1_ptr = map_l1.as_ptr();
    let map_l1_len = map_l1.len();
    let ml2_ptr = ml2_ref.as_ptr();
    let ml2_len = ml2_ref.len();
    let model_ptr = model.as_ptr();

    let mut acc_loc = *k10_acc;
    let c0_0 = c0_arr[0];
    let c0_1 = c0_arr[1];
    let mut b1sq_0 = fast_b1sq[0];
    let mut b1sq_1 = fast_b1sq[1];
    let mut b1g_00 = fast_b1_gram[0][0];
    let mut b1g_01 = fast_b1_gram[0][1];
    let mut b1g_11 = fast_b1_gram[1][1];
    let mut vbal_0 = fast_vbal_mean_sub[0];
    let mut vbal_1 = fast_vbal_mean_sub[1];
    let mut cnt_loc = *fast_bal_s_cnt;
    let mut rp_loc = *raw_pairs;

    let mut d_a_buf = par::Align64([0.0f64; 24]);
    let dptr = d_a_buf.0.as_mut_ptr();
    let mut u1_id = [0u32; 16];
    let mut u1_cnt = [0u8; 16];
    let mut u1_mask = [0u32; 16];
    let mut u2_id = [0u32; 16];
    let mut u2_cnt = [0u8; 16];
    let mut u2_mask = [0u32; 16];
    let mut ord1 = [0u64; 10];
    let mut ord2 = [0u64; 10];
    let mut rhs1 = [[0.0f64; R]; 10];
    let mut rhs2 = [[0.0f64; R]; 10];

    // SAFETY: all slice bounds up to `seg_end`/`row_end` verified above; node/pair room checked before every unchecked write.
    unsafe {
        while s < seg_end {
            let k = *seg_cnt_ptr.add(s) as usize;
            let r0 = *seg_off_ptr.add(s) as usize;
            let r1 = *seg_off_ptr.add(s + 1) as usize;
            if k != 10
                || r1.wrapping_sub(r0) != 10
                || fu_s_ptr.add(r0).cast::<u64>().read_unaligned() != ID8_BYTES
                || fu_s_ptr.add(r0 + 8).cast::<u16>().read_unaligned() != ID2_BYTES
            {
                break;
            }

            // 2-stage software-pipelined prefetch: `s + 4` warms `map_l1`/`map_l2` for movers, `s + 2` warms `node_sink`.
            // Skips stayers (`f9 == f0` / `g9 == g0`) to avoid random `map_l1` misses and L1D cache pollution.
            if s + 4 < seg_end {
                let r4 = *seg_off_ptr.add(s + 4) as usize;
                if r4 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r4) as usize;
                    let f9 = *fu_l1_ptr.add(r4 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            std::arch::x86_64::_mm_prefetch(map_l1_ptr.add(f0).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                        if f9 < map_l1_len {
                            std::arch::x86_64::_mm_prefetch(map_l1_ptr.add(f9).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                    if HAS_L2 {
                        let g0 = *fl2_ptr.add(r4) as usize;
                        let g9 = *fl2_ptr.add(r4 + 9) as usize;
                        if g9 != g0 {
                            if g0 < ml2_len {
                                std::arch::x86_64::_mm_prefetch(ml2_ptr.add(g0).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            }
                            if g9 < ml2_len {
                                std::arch::x86_64::_mm_prefetch(ml2_ptr.add(g9).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            }
                        }
                    }
                }
            }
            if s + 2 < seg_end {
                let r2 = *seg_off_ptr.add(s + 2) as usize;
                if r2 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r2) as usize;
                    let f9 = *fu_l1_ptr.add(r2 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f0) as usize);
                        }
                        if f9 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f9) as usize);
                        }
                    }
                    if HAS_L2 {
                        let g0 = *fl2_ptr.add(r2) as usize;
                        let g9 = *fl2_ptr.add(r2 + 9) as usize;
                        if g9 != g0 {
                            if g0 < ml2_len {
                                node_sink.prefetch_l2(*ml2_ptr.add(g0) as usize);
                            }
                            if g9 < ml2_len {
                                node_sink.prefetch_l2(*ml2_ptr.add(g9) as usize);
                            }
                        }
                    }
                }
            }

            let fl1_p = fu_l1_ptr.add(r0);
            let unmasked_ok = r0 + 16 <= row_end;
            let chg1 = if unmasked_ok {
                k10_change_mask_avx512_unmasked(fl1_p)
            } else {
                k10_change_mask_avx512(fl1_p)
            };
            let chg2 = if HAS_L2 {
                let fl2_p0 = fl2_ptr.add(r0);
                if unmasked_ok {
                    k10_change_mask_avx512_unmasked(fl2_p0)
                } else {
                    k10_change_mask_avx512(fl2_p0)
                }
            } else {
                0u32
            };

            let multi1 = (chg1 & chg1.wrapping_sub(1)) != 0;
            let multi2 = HAS_L2 && (chg2 & chg2.wrapping_sub(1)) != 0;
            if multi1 || multi2 {
                let h1 = if chg1 == 0 {
                    let r_a = *fl1_p as usize;
                    if r_a >= map_l1_len {
                        break;
                    }
                    *u1_id.get_unchecked_mut(0) = *map_l1_ptr.add(r_a);
                    *u1_cnt.get_unchecked_mut(0) = 10;
                    *u1_mask.get_unchecked_mut(0) = 0x3FFu32;
                    1usize
                } else if !multi1 {
                    let split1 = chg1.trailing_zeros() as usize + 1;
                    let r_a = *fl1_p as usize;
                    let r_b = *fl1_p.add(split1) as usize;
                    if r_a >= map_l1_len || r_b >= map_l1_len {
                        break;
                    }
                    let a = *map_l1_ptr.add(r_a);
                    let b = *map_l1_ptr.add(r_b);
                    if a == b {
                        break;
                    }
                    *u1_id.get_unchecked_mut(0) = a;
                    *u1_id.get_unchecked_mut(1) = b;
                    node_sink.prefetch_l1(a as usize);
                    node_sink.prefetch_l1(b as usize);
                    *u1_cnt.get_unchecked_mut(0) = split1 as u8;
                    *u1_cnt.get_unchecked_mut(1) = (10 - split1) as u8;
                    let m0 = (1u32 << split1) - 1;
                    *u1_mask.get_unchecked_mut(0) = m0;
                    *u1_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
                    2usize
                } else {
                    let hm = k10_decode_panel_multi_runs_avx2(
                        fl1_p,
                        *fl1_p,
                        chg1,
                        map_l1_ptr,
                        map_l1_len,
                        |u| node_sink.prefetch_l1(u),
                        &mut u1_id,
                        &mut u1_cnt,
                        &mut u1_mask,
                    );
                    if hm == usize::MAX {
                        break;
                    }
                    hm
                };
                let h2 = if !HAS_L2 {
                    0usize
                } else if chg2 == 0 {
                    let fl2_p = fl2_ptr.add(r0);
                    let r_a = *fl2_p as usize;
                    if r_a >= ml2_len {
                        break;
                    }
                    *u2_id.get_unchecked_mut(0) = *ml2_ptr.add(r_a);
                    *u2_cnt.get_unchecked_mut(0) = 10;
                    *u2_mask.get_unchecked_mut(0) = 0x3FFu32;
                    1usize
                } else if !multi2 {
                    let fl2_p = fl2_ptr.add(r0);
                    let split2 = chg2.trailing_zeros() as usize + 1;
                    let r_a = *fl2_p as usize;
                    let r_b = *fl2_p.add(split2) as usize;
                    if r_a >= ml2_len || r_b >= ml2_len {
                        break;
                    }
                    let a = *ml2_ptr.add(r_a);
                    let b = *ml2_ptr.add(r_b);
                    if a == b {
                        break;
                    }
                    *u2_id.get_unchecked_mut(0) = a;
                    *u2_id.get_unchecked_mut(1) = b;
                    node_sink.prefetch_l2(a as usize);
                    node_sink.prefetch_l2(b as usize);
                    *u2_cnt.get_unchecked_mut(0) = split2 as u8;
                    *u2_cnt.get_unchecked_mut(1) = (10 - split2) as u8;
                    let m0 = (1u32 << split2) - 1;
                    *u2_mask.get_unchecked_mut(0) = m0;
                    *u2_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
                    2usize
                } else {
                    let fl2_p = fl2_ptr.add(r0);
                    let hm = k10_decode_panel_multi_runs_avx2(
                        fl2_p,
                        *fl2_p,
                        chg2,
                        ml2_ptr,
                        ml2_len,
                        |u| node_sink.prefetch_l2(u),
                        &mut u2_id,
                        &mut u2_cnt,
                        &mut u2_mask,
                    );
                    if hm == usize::MAX {
                        break;
                    }
                    hm
                };

                let p1_cnt = h1.saturating_sub(1) * h1 / 2;
                let p2_cnt = if HAS_L2 { h2.saturating_sub(1) * h2 / 2 } else { 0 };
                let px_cnt = if HAS_L2 && h1 >= 2 && h2 >= 2 { h1 * h2 } else { 0 };
                let add_pairs = (p1_cnt + p2_cnt + px_cnt) as u64;
                if rp_loc + add_pairs > task_pair_limit {
                    break;
                }

                let mut room_ok = true;
                if h1 >= 2 {
                    let need_p1 = p1_cnt + px_cnt;
                    for p in 0..h1 {
                        let u = *u1_id.get_unchecked(p);
                        let uu = u as usize;
                        if !node_sink.fast10_room_l1(uu, h1) || !pair_sink.has_room_l1(uu, need_p1) {
                            room_ok = false;
                            break;
                        }
                        *ord1.get_unchecked_mut(p) = (u64::from(u) << 32) | (u64::from(*u1_cnt.get_unchecked(p)) << 8) | (p as u64);
                    }
                    if room_ok {
                        sort_u64_small_ptr(ord1.as_mut_ptr(), h1);
                        for p in 1..h1 {
                            if (*ord1.get_unchecked(p) >> 32) == (*ord1.get_unchecked(p - 1) >> 32) {
                                room_ok = false;
                                break;
                            }
                        }
                    }
                }
                if room_ok && HAS_L2 && h2 >= 2 {
                    for q in 0..h2 {
                        let u = *u2_id.get_unchecked(q);
                        let uu = u as usize;
                        if !node_sink.fast10_room_l2(uu, h2) || !pair_sink.has_room_l2_node(uu, p2_cnt) {
                            room_ok = false;
                            break;
                        }
                        *ord2.get_unchecked_mut(q) = (u64::from(u) << 32) | (u64::from(*u2_cnt.get_unchecked(q)) << 8) | (q as u64);
                    }
                    if room_ok {
                        sort_u64_small_ptr(ord2.as_mut_ptr(), h2);
                        for q in 1..h2 {
                            if (*ord2.get_unchecked(q) >> 32) == (*ord2.get_unchecked(q - 1) >> 32) {
                                room_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !room_ok {
                    break;
                }

                let same_part = if HAS_L2 && h1 == h2 {
                    let mut diff = 0u32;
                    for idx in 0..h1 {
                        diff |= *u1_mask.get_unchecked(idx) ^ *u2_mask.get_unchecked(idx);
                    }
                    diff == 0
                } else {
                    false
                };
                if HAS_L2 {
                    if let Some(uf) = l1l2_uf.as_deref_mut() {
                        if !uf.is_done() {
                            let mut uf_ok = true;
                            if same_part {
                                for p in 0..h1 {
                                    if !uf.try_union_edge_nocall(*u1_id.get_unchecked(p) as usize, *u2_id.get_unchecked(p) as usize) {
                                        uf_ok = false;
                                        break;
                                    }
                                }
                            } else if h1 == 1 {
                                let u1_0 = *u1_id.get_unchecked(0) as usize;
                                for q in 0..h2 {
                                    if !uf.try_union_edge_nocall(u1_0, *u2_id.get_unchecked(q) as usize) {
                                        uf_ok = false;
                                        break;
                                    }
                                }
                            } else if h2 == 1 {
                                let u2_0 = *u2_id.get_unchecked(0) as usize;
                                for p in 0..h1 {
                                    if !uf.try_union_edge_nocall(*u1_id.get_unchecked(p) as usize, u2_0) {
                                        uf_ok = false;
                                        break;
                                    }
                                }
                            } else {
                                'uf_scan: for p in 0..h1 {
                                    let m1p = *u1_mask.get_unchecked(p);
                                    let u1p = *u1_id.get_unchecked(p) as usize;
                                    for q in 0..h2 {
                                        if (m1p & *u2_mask.get_unchecked(q)) != 0
                                            && !uf.try_union_edge_nocall(u1p, *u2_id.get_unchecked(q) as usize)
                                        {
                                            uf_ok = false;
                                            break 'uf_scan;
                                        }
                                    }
                                }
                            }
                            if !uf_ok {
                                break;
                            }
                        }
                    }
                }

                let mut seg_sum = [0.0f64; 2];
                acc_loc.step_k10(model_ptr.add(r0 * 2), dptr, true, true, seg_sum.as_mut_ptr());
                let s0 = seg_sum[0];
                let s1 = seg_sum[1];
                let m0 = s0 * inv_k;
                let m1 = s1 * inv_k;
                let rb0 = 10.0 * c0_0 + s0;
                let rb1 = 10.0 * c0_1 + s1;
                b1sq_0 += (rb0 * rb0) * inv_k;
                b1sq_1 += (rb1 * rb1) * inv_k;
                vbal_0 += m0;
                vbal_1 += m1;
                b1g_00 += m0 * s0;
                b1g_01 += m0 * s1;
                b1g_11 += m1 * s1;
                cnt_loc += 1;
                rp_loc += add_pairs;

                let d0 = std::arch::x86_64::_mm512_load_pd(dptr);
                let d1 = std::arch::x86_64::_mm512_load_pd(dptr.add(8));
                let d2 = std::arch::x86_64::_mm256_load_pd(dptr.add(16));
                let vmean = std::arch::x86_64::_mm_set_pd(m1, m0);

                if h1 >= 2 {
                    for p in 0..h1 {
                        let vr = subset_sum_k10_r2_avx512(*u1_mask.get_unchecked(p), d0, d1, d2);
                        let mp = *M_K10_LUT.get_unchecked(usize::from(*u1_cnt.get_unchecked(p)));
                        std::arch::x86_64::_mm_storeu_pd(
                            rhs1.get_unchecked_mut(p).as_mut_ptr(),
                            std::arch::x86_64::_mm_sub_pd(vr, std::arch::x86_64::_mm_mul_pd(std::arch::x86_64::_mm_set1_pd(mp), vmean)),
                        );
                    }
                }
                if same_part {
                    for p in 0..h1 {
                        let e1 = *ord1.get_unchecked(p);
                        let u1 = (e1 >> 32) as usize;
                        let cnt1 = ((e1 >> 8) & 0xFF) as usize;
                        let op = (e1 & 0xFF) as usize;
                        let mk = *u1_mask.get_unchecked(op) as u16;
                        let mp = *M_K10_LUT.get_unchecked(cnt1);
                        let diag = *DIAG_K10_LUT.get_unchecked(cnt1);
                        node_sink.push_node_l1_k10_avx2(u1, diag, *rhs1.get_unchecked(op), mk);
                        let mp_inv = mp * inv_k;
                        for q in (p + 1)..h1 {
                            let eq = *ord1.get_unchecked(q);
                            let uq = (eq >> 32) as usize;
                            let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                            pair_sink.push_l1_unchecked(u1, uq, -mp_inv * mq);
                        }
                        for q in 0..h1 {
                            let e2 = *ord2.get_unchecked(q);
                            let u2 = (e2 >> 32) as usize;
                            let op2 = (e2 & 0xFF) as usize;
                            let co = if op == op2 { mp } else { 0.0 };
                            let mq = *M_K10_LUT.get_unchecked(((e2 >> 8) & 0xFF) as usize);
                            let val = co - mp_inv * mq;
                            if val != 0.0 {
                                pair_sink.push_l1_unchecked(u1, g_l1 + u2, val);
                            }
                        }
                    }
                    for p in 0..h1 {
                        let e2 = *ord2.get_unchecked(p);
                        let u2 = (e2 >> 32) as usize;
                        let cnt2 = ((e2 >> 8) & 0xFF) as usize;
                        let op = (e2 & 0xFF) as usize;
                        let mk = *u1_mask.get_unchecked(op) as u16;
                        let mp = *M_K10_LUT.get_unchecked(cnt2);
                        let diag = *DIAG_K10_LUT.get_unchecked(cnt2);
                        node_sink.push_node_l2_k10_avx2(u2, diag, *rhs1.get_unchecked(op), mk);
                        let mp_inv = mp * inv_k;
                        for q in (p + 1)..h1 {
                            let eq = *ord2.get_unchecked(q);
                            let u2q = (eq >> 32) as usize;
                            let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                            pair_sink.push_l2_unchecked(u2, u2q, -mp_inv * mq);
                        }
                    }
                } else {
                    if h1 >= 2 {
                        for p in 0..h1 {
                            let e1 = *ord1.get_unchecked(p);
                            let u1 = (e1 >> 32) as usize;
                            let cnt1 = ((e1 >> 8) & 0xFF) as usize;
                            let op = (e1 & 0xFF) as usize;
                            let mk1 = *u1_mask.get_unchecked(op);
                            let mp = *M_K10_LUT.get_unchecked(cnt1);
                            let diag = *DIAG_K10_LUT.get_unchecked(cnt1);
                            node_sink.push_node_l1_k10_avx2(u1, diag, *rhs1.get_unchecked(op), mk1 as u16);
                            let mp_inv = mp * inv_k;
                            for q in (p + 1)..h1 {
                                let eq = *ord1.get_unchecked(q);
                                let uq = (eq >> 32) as usize;
                                let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                                pair_sink.push_l1_unchecked(u1, uq, -mp_inv * mq);
                            }
                            if HAS_L2 && h2 >= 2 {
                                for q in 0..h2 {
                                    let e2 = *ord2.get_unchecked(q);
                                    let u2 = (e2 >> 32) as usize;
                                    let op2 = (e2 & 0xFF) as usize;
                                    let mk2 = *u2_mask.get_unchecked(op2);
                                    let co = (mk1 & mk2).count_ones();
                                    let mq = *M_K10_LUT.get_unchecked(((e2 >> 8) & 0xFF) as usize);
                                    let val = f64::from(co) - mp_inv * mq;
                                    if val != 0.0 {
                                        pair_sink.push_l1_unchecked(u1, g_l1 + u2, val);
                                    }
                                }
                            }
                        }
                    }
                    if HAS_L2 && h2 >= 2 {
                        for q in 0..h2 {
                            let vr = subset_sum_k10_r2_avx512(*u2_mask.get_unchecked(q), d0, d1, d2);
                            let mq = *M_K10_LUT.get_unchecked(usize::from(*u2_cnt.get_unchecked(q)));
                            std::arch::x86_64::_mm_storeu_pd(
                                rhs2.get_unchecked_mut(q).as_mut_ptr(),
                                std::arch::x86_64::_mm_sub_pd(vr, std::arch::x86_64::_mm_mul_pd(std::arch::x86_64::_mm_set1_pd(mq), vmean)),
                            );
                        }
                        for p in 0..h2 {
                            let e2 = *ord2.get_unchecked(p);
                            let u2 = (e2 >> 32) as usize;
                            let cnt2 = ((e2 >> 8) & 0xFF) as usize;
                            let op = (e2 & 0xFF) as usize;
                            let mk2 = *u2_mask.get_unchecked(op) as u16;
                            let mp = *M_K10_LUT.get_unchecked(cnt2);
                            let diag = *DIAG_K10_LUT.get_unchecked(cnt2);
                            node_sink.push_node_l2_k10_avx2(u2, diag, *rhs2.get_unchecked(op), mk2);
                            let mp_inv = mp * inv_k;
                            for q in (p + 1)..h2 {
                                let eq = *ord2.get_unchecked(q);
                                let u2q = (eq >> 32) as usize;
                                let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                                pair_sink.push_l2_unchecked(u2, u2q, -mp_inv * mq);
                            }
                        }
                    }
                }
                s += 1;
                continue;
            }

            let is_stayer = chg1 == 0 && (!HAS_L2 || chg2 == 0);
            if is_stayer {
                if HAS_L2 {
                    if let Some(uf) = l1l2_uf.as_deref_mut() {
                        if !uf.is_done() {
                            let r1_0 = *fl1_p as usize;
                            let r2_0 = *fl2_ptr.add(r0) as usize;
                            if r1_0 >= map_l1_len || r2_0 >= ml2_len {
                                break;
                            }
                            if !uf.try_union_edge_nocall(*map_l1_ptr.add(r1_0) as usize, *ml2_ptr.add(r2_0) as usize) {
                                break;
                            }
                        }
                    }
                }
                let mut seg_sum = [0.0f64; 2];
                acc_loc.step_k10(model_ptr.add(r0 * 2), dptr, true, false, seg_sum.as_mut_ptr());
                let s0 = seg_sum[0];
                let s1 = seg_sum[1];
                let m0 = s0 * inv_k;
                let m1 = s1 * inv_k;
                let rb0 = 10.0 * c0_0 + s0;
                let rb1 = 10.0 * c0_1 + s1;
                b1sq_0 += (rb0 * rb0) * inv_k;
                b1sq_1 += (rb1 * rb1) * inv_k;
                vbal_0 += m0;
                vbal_1 += m1;
                b1g_00 += m0 * s0;
                b1g_01 += m0 * s1;
                b1g_11 += m1 * s1;
                cnt_loc += 1;
                s += 1;
                continue;
            }

            // Mover (1-switch on L1, L2, or both): validate IDs, pair limit, and bucket room BEFORE mutating any state.
            let split1 = if chg1 != 0 { chg1.trailing_zeros() as usize + 1 } else { 0usize };
            let split2 = if HAS_L2 && chg2 != 0 { chg2.trailing_zeros() as usize + 1 } else { 0usize };
            let (u1a, u1b) = if chg1 != 0 {
                let r_a = *fl1_p as usize;
                let r_b = *fl1_p.add(split1) as usize;
                if r_a >= map_l1_len || r_b >= map_l1_len {
                    break;
                }
                let a = *map_l1_ptr.add(r_a) as usize;
                let b = *map_l1_ptr.add(r_b) as usize;
                if a == b {
                    break;
                }
                (a, b)
            } else if HAS_L2 {
                let r_a = *fl1_p as usize;
                if r_a >= map_l1_len {
                    break;
                }
                let a = *map_l1_ptr.add(r_a) as usize;
                (a, a)
            } else {
                (0usize, 0usize)
            };
            let (u2a, u2b) = if HAS_L2 && chg2 != 0 {
                let fl2_p = fl2_ptr.add(r0);
                let r_a = *fl2_p as usize;
                let r_b = *fl2_p.add(split2) as usize;
                if r_a >= ml2_len || r_b >= ml2_len {
                    break;
                }
                let a = *ml2_ptr.add(r_a) as usize;
                let b = *ml2_ptr.add(r_b) as usize;
                if a == b {
                    break;
                }
                (a, b)
            } else if HAS_L2 {
                let r_a = *fl2_ptr.add(r0) as usize;
                if r_a >= ml2_len {
                    break;
                }
                let a = *ml2_ptr.add(r_a) as usize;
                (a, a)
            } else {
                (0usize, 0usize)
            };

            let add_pairs = if HAS_L2 && chg1 != 0 && chg2 != 0 { 6u64 } else { 1u64 };
            if rp_loc + add_pairs > task_pair_limit {
                break;
            }
            if chg1 != 0 {
                if !node_sink.fast10_room_l1(u1a, 2) || !node_sink.fast10_room_l1(u1b, 2) {
                    break;
                }
                let need_p1 = if HAS_L2 && chg2 != 0 { 5usize } else { 1usize };
                let (u1_lo, _) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                if !pair_sink.has_room_l1(u1_lo, need_p1) {
                    break;
                }
                if HAS_L2 && chg2 != 0 && (!pair_sink.has_room_l1(u1a, 5) || !pair_sink.has_room_l1(u1b, 5)) {
                    break;
                }
            }
            if HAS_L2 && chg2 != 0 {
                if !node_sink.fast10_room_l2(u2a, 2) || !node_sink.fast10_room_l2(u2b, 2) || !pair_sink.has_room_l2(u2a, u2b, 1) {
                    break;
                }
            }
            if HAS_L2 {
                if let Some(uf) = l1l2_uf.as_deref_mut() {
                    if !uf.is_done() {
                        let ok = if chg1 != 0 && chg2 != 0 {
                            if chg1 == chg2 {
                                uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2b)
                            } else {
                                let mid_ok = if split2 < split1 {
                                    uf.try_union_edge_nocall(u1a, u2b)
                                } else {
                                    uf.try_union_edge_nocall(u1b, u2a)
                                };
                                uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2b) && mid_ok
                            }
                        } else if chg1 != 0 {
                            uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2a)
                        } else {
                            uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1a, u2b)
                        };
                        if !ok {
                            break;
                        }
                    }
                }
            }

            let mut seg_sum = [0.0f64; 2];
            acc_loc.step_k10(model_ptr.add(r0 * 2), dptr, true, true, seg_sum.as_mut_ptr());
            let s0 = seg_sum[0];
            let s1 = seg_sum[1];
            let m0 = s0 * inv_k;
            let m1 = s1 * inv_k;
            let rb0 = 10.0 * c0_0 + s0;
            let rb1 = 10.0 * c0_1 + s1;
            b1sq_0 += (rb0 * rb0) * inv_k;
            b1sq_1 += (rb1 * rb1) * inv_k;
            vbal_0 += m0;
            vbal_1 += m1;
            b1g_00 += m0 * s0;
            b1g_01 += m0 * s1;
            b1g_11 += m1 * s1;
            cnt_loc += 1;
            rp_loc += add_pairs;

            let d0 = std::arch::x86_64::_mm512_load_pd(dptr);
            let d1 = std::arch::x86_64::_mm512_load_pd(dptr.add(8));
            let d2 = std::arch::x86_64::_mm256_load_pd(dptr.add(16));
            let vmean = std::arch::x86_64::_mm_set_pd(m1, m0);
            if HAS_L2 && chg1 != 0 && chg2 != 0 {
                if chg1 == chg2 {
                    let mk0 = ((1u32 << split1) - 1) as u16;
                    let mk1 = 0x3FFu16 ^ mk0;
                    let w_pair = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                    let (rhs0, rhs1) = single_split_rhs_k10_avx512::<R>(split1, d0, d1, d2, vmean);
                    node_sink.push_node_l1_k10_avx2(u1a, w_pair, rhs0, mk0);
                    node_sink.push_node_l1_k10_avx2(u1b, w_pair, rhs1, mk1);
                    let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                    pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w_pair);
                    node_sink.push_node_l2_k10_avx2(u2a, w_pair, rhs0, mk0);
                    node_sink.push_node_l2_k10_avx2(u2b, w_pair, rhs1, mk1);
                    pair_sink.push_l2_unchecked(u2a, u2b, -w_pair);
                    pair_sink.push_l1_unchecked(u1a, g_l1 + u2a, w_pair);
                    pair_sink.push_l1_unchecked(u1a, g_l1 + u2b, -w_pair);
                    pair_sink.push_l1_unchecked(u1b, g_l1 + u2b, w_pair);
                    pair_sink.push_l1_unchecked(u1b, g_l1 + u2a, -w_pair);
                } else {
                    let m1_0 = ((1u32 << split1) - 1) as u16;
                    let m1_1 = 0x3FFu16 ^ m1_0;
                    let m2_0 = ((1u32 << split2) - 1) as u16;
                    let m2_1 = 0x3FFu16 ^ m2_0;
                    let w1 = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                    let w2 = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
                    let (rhs1_0, rhs1_1) = single_split_rhs_k10_avx512::<R>(split1, d0, d1, d2, vmean);
                    let (rhs2_0, rhs2_1) = single_split_rhs_k10_avx512::<R>(split2, d0, d1, d2, vmean);
                    node_sink.push_node_l1_k10_avx2(u1a, w1, rhs1_0, m1_0);
                    node_sink.push_node_l1_k10_avx2(u1b, w1, rhs1_1, m1_1);
                    let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                    pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w1);
                    node_sink.push_node_l2_k10_avx2(u2a, w2, rhs2_0, m2_0);
                    node_sink.push_node_l2_k10_avx2(u2b, w2, rhs2_1, m2_1);
                    pair_sink.push_l2_unchecked(u2a, u2b, -w2);
                    let u1s = [u1a, u1b];
                    let mk1s = [m1_0, m1_1];
                    let u2s = [u2a, u2b];
                    let mk2s = [m2_0, m2_1];
                    for p in 0..2 {
                        let u1p = u1s[p];
                        let mk1 = mk1s[p];
                        let mp_inv = f64::from(mk1.count_ones()) * inv_k;
                        for q in 0..2 {
                            let u2q = u2s[q];
                            let mk2 = mk2s[q];
                            let co = (mk1 & mk2).count_ones();
                            let val = f64::from(co) - mp_inv * f64::from(mk2.count_ones());
                            if val != 0.0 {
                                pair_sink.push_l1_unchecked(u1p, g_l1 + u2q, val);
                            }
                        }
                    }
                }
            } else if chg1 != 0 {
                let mk0 = ((1u32 << split1) - 1) as u16;
                let mk1 = 0x3FFu16 ^ mk0;
                let w_pair = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                let (rhs0, rhs1) = single_split_rhs_k10_avx512::<R>(split1, d0, d1, d2, vmean);
                node_sink.push_node_l1_k10_avx2(u1a, w_pair, rhs0, mk0);
                node_sink.push_node_l1_k10_avx2(u1b, w_pair, rhs1, mk1);
                let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w_pair);
            } else {
                let mk0 = ((1u32 << split2) - 1) as u16;
                let mk1 = 0x3FFu16 ^ mk0;
                let w_pair = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
                let (rhs0, rhs1) = single_split_rhs_k10_avx512::<R>(split2, d0, d1, d2, vmean);
                node_sink.push_node_l2_k10_avx2(u2a, w_pair, rhs0, mk0);
                node_sink.push_node_l2_k10_avx2(u2b, w_pair, rhs1, mk1);
                pair_sink.push_l2_unchecked(u2a, u2b, -w_pair);
            }
            s += 1;
        }
    }

    *k10_acc = acc_loc;
    fast_b1sq[0] = b1sq_0;
    fast_b1sq[1] = b1sq_1;
    fast_b1_gram[0][0] = b1g_00;
    fast_b1_gram[0][1] = b1g_01;
    fast_b1_gram[1][1] = b1g_11;
    fast_vbal_mean_sub[0] = vbal_0;
    fast_vbal_mean_sub[1] = vbal_1;
    *fast_bal_s_cnt = cnt_loc;
    *raw_pairs = rp_loc;
    s
}

#[cfg(target_arch = "x86_64")]
struct Fast10MultiCtx {
    fu_l1_ptr: *const u32,
    fl2_ptr: *const u32,
    map_l1_ptr: *const u32,
    map_l1_len: usize,
    ml2_ptr: *const u32,
    ml2_len: usize,
    model_ptr: *const f64,
    rhs_s_ptr: *mut f64,
    g_l1: usize,
    task_pair_limit: u64,
    c0_0: f64,
    c0_1: f64,
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Fast10MultiAcc {
    tot_d: [f64; 2],
    tot_r2: [f64; 2],
    tot_gd: [f64; 2],
    tot_g01: f64,
    b1sq_0: f64,
    b1sq_1: f64,
    b1g_00: f64,
    b1g_01: f64,
    b1g_11: f64,
    vbal_0: f64,
    vbal_1: f64,
    cnt_loc: u64,
    rp_loc: u64,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_fast10_multi_avx2<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    ctx: &Fast10MultiCtx,
    r0: usize,
    chg1: u32,
    chg2: u32,
    multi1: bool,
    multi2: bool,
    acc: &mut Fast10MultiAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) -> bool {
    use std::arch::x86_64::*;

    debug_assert_eq!(R, 2);
    let inv_k = INV_K_LUT[10];
    let fl1_p = unsafe { ctx.fu_l1_ptr.add(r0) };
    let fl2_ptr = ctx.fl2_ptr;
    let map_l1_ptr = ctx.map_l1_ptr;
    let map_l1_len = ctx.map_l1_len;
    let ml2_ptr = ctx.ml2_ptr;
    let ml2_len = ctx.ml2_len;
    let model_ptr = ctx.model_ptr;
    let rhs_s_ptr = ctx.rhs_s_ptr;
    let g_l1 = ctx.g_l1;
    let task_pair_limit = ctx.task_pair_limit;
    let c0_0 = ctx.c0_0;
    let c0_1 = ctx.c0_1;

    let mut d_a_buf = par::Align32([0.0f64; 24]);
    let dptr = d_a_buf.0.as_mut_ptr();
    let mut u1_id = [0u32; 16];
    let mut u1_cnt = [0u8; 16];
    let mut u1_mask = [0u32; 16];
    let mut u2_id = [0u32; 16];
    let mut u2_cnt = [0u8; 16];
    let mut u2_mask = [0u32; 16];
    let mut ord1 = [0u64; 10];
    let mut ord2 = [0u64; 10];
    let mut rhs1 = [[0.0f64; R]; 10];
    let mut rhs2 = [[0.0f64; R]; 10];

    // SAFETY: caller verified slice bounds up to `r0 + 10` and `rhs_s.len() >= 20`.
    unsafe {
        let h1 = if chg1 == 0 {
            let r_a = *fl1_p as usize;
            if r_a >= map_l1_len {
                return false;
            }
            *u1_id.get_unchecked_mut(0) = *map_l1_ptr.add(r_a);
            *u1_cnt.get_unchecked_mut(0) = 10;
            *u1_mask.get_unchecked_mut(0) = 0x3FFu32;
            1usize
        } else if !multi1 {
            let split1 = chg1.trailing_zeros() as usize + 1;
            let r_a = *fl1_p as usize;
            let r_b = *fl1_p.add(split1) as usize;
            if r_a >= map_l1_len || r_b >= map_l1_len {
                return false;
            }
            let a = *map_l1_ptr.add(r_a);
            let b = *map_l1_ptr.add(r_b);
            if a == b {
                return false;
            }
            *u1_id.get_unchecked_mut(0) = a;
            *u1_id.get_unchecked_mut(1) = b;
            node_sink.prefetch_l1(a as usize);
            node_sink.prefetch_l1(b as usize);
            *u1_cnt.get_unchecked_mut(0) = split1 as u8;
            *u1_cnt.get_unchecked_mut(1) = (10 - split1) as u8;
            let m0 = (1u32 << split1) - 1;
            *u1_mask.get_unchecked_mut(0) = m0;
            *u1_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
            2usize
        } else {
            let hm = k10_decode_panel_multi_runs_avx2(
                fl1_p,
                *fl1_p,
                chg1,
                map_l1_ptr,
                map_l1_len,
                |u| node_sink.prefetch_l1(u),
                &mut u1_id,
                &mut u1_cnt,
                &mut u1_mask,
            );
            if hm == usize::MAX {
                return false;
            }
            hm
        };
        let h2 = if !HAS_L2 {
            0usize
        } else if chg2 == 0 {
            let fl2_p = fl2_ptr.add(r0);
            let r_a = *fl2_p as usize;
            if r_a >= ml2_len {
                return false;
            }
            *u2_id.get_unchecked_mut(0) = *ml2_ptr.add(r_a);
            *u2_cnt.get_unchecked_mut(0) = 10;
            *u2_mask.get_unchecked_mut(0) = 0x3FFu32;
            1usize
        } else if !multi2 {
            let fl2_p = fl2_ptr.add(r0);
            let split2 = chg2.trailing_zeros() as usize + 1;
            let r_a = *fl2_p as usize;
            let r_b = *fl2_p.add(split2) as usize;
            if r_a >= ml2_len || r_b >= ml2_len {
                return false;
            }
            let a = *ml2_ptr.add(r_a);
            let b = *ml2_ptr.add(r_b);
            if a == b {
                return false;
            }
            *u2_id.get_unchecked_mut(0) = a;
            *u2_id.get_unchecked_mut(1) = b;
            node_sink.prefetch_l2(a as usize);
            node_sink.prefetch_l2(b as usize);
            *u2_cnt.get_unchecked_mut(0) = split2 as u8;
            *u2_cnt.get_unchecked_mut(1) = (10 - split2) as u8;
            let m0 = (1u32 << split2) - 1;
            *u2_mask.get_unchecked_mut(0) = m0;
            *u2_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
            2usize
        } else {
            let fl2_p = fl2_ptr.add(r0);
            let hm = k10_decode_panel_multi_runs_avx2(
                fl2_p,
                *fl2_p,
                chg2,
                ml2_ptr,
                ml2_len,
                |u| node_sink.prefetch_l2(u),
                &mut u2_id,
                &mut u2_cnt,
                &mut u2_mask,
            );
            if hm == usize::MAX {
                return false;
            }
            hm
        };

        let p1_cnt = h1.saturating_sub(1) * h1 / 2;
        let p2_cnt = if HAS_L2 { h2.saturating_sub(1) * h2 / 2 } else { 0 };
        let px_cnt = if HAS_L2 && h1 >= 2 && h2 >= 2 { h1 * h2 } else { 0 };
        let add_pairs = (p1_cnt + p2_cnt + px_cnt) as u64;
        if acc.rp_loc + add_pairs > task_pair_limit {
            return false;
        }

        let mut room_ok = true;
        if h1 >= 2 {
            let need_p1 = p1_cnt + px_cnt;
            for p in 0..h1 {
                let u = *u1_id.get_unchecked(p);
                let uu = u as usize;
                if !node_sink.fast10_room_l1(uu, h1) || !pair_sink.has_room_l1(uu, need_p1) {
                    room_ok = false;
                    break;
                }
                *ord1.get_unchecked_mut(p) = (u64::from(u) << 32) | (u64::from(*u1_cnt.get_unchecked(p)) << 8) | (p as u64);
            }
            if room_ok {
                sort_u64_small_ptr(ord1.as_mut_ptr(), h1);
                for p in 1..h1 {
                    if (*ord1.get_unchecked(p) >> 32) == (*ord1.get_unchecked(p - 1) >> 32) {
                        room_ok = false;
                        break;
                    }
                }
            }
        }
        if room_ok && HAS_L2 && h2 >= 2 {
            for q in 0..h2 {
                let u = *u2_id.get_unchecked(q);
                let uu = u as usize;
                if !node_sink.fast10_room_l2(uu, h2) || !pair_sink.has_room_l2_node(uu, p2_cnt) {
                    room_ok = false;
                    break;
                }
                *ord2.get_unchecked_mut(q) = (u64::from(u) << 32) | (u64::from(*u2_cnt.get_unchecked(q)) << 8) | (q as u64);
            }
            if room_ok {
                sort_u64_small_ptr(ord2.as_mut_ptr(), h2);
                for q in 1..h2 {
                    if (*ord2.get_unchecked(q) >> 32) == (*ord2.get_unchecked(q - 1) >> 32) {
                        room_ok = false;
                        break;
                    }
                }
            }
        }
        if !room_ok {
            return false;
        }

        let same_part = if HAS_L2 && h1 == h2 {
            let mut diff = 0u32;
            for idx in 0..h1 {
                diff |= *u1_mask.get_unchecked(idx) ^ *u2_mask.get_unchecked(idx);
            }
            diff == 0
        } else {
            false
        };
        if HAS_L2 {
            if let Some(uf) = l1l2_uf.as_deref_mut() {
                if !uf.is_done() {
                    let mut uf_ok = true;
                    if same_part {
                        for p in 0..h1 {
                            if !uf.try_union_edge_nocall(*u1_id.get_unchecked(p) as usize, *u2_id.get_unchecked(p) as usize) {
                                uf_ok = false;
                                break;
                            }
                        }
                    } else if h1 == 1 {
                        let u1_0 = *u1_id.get_unchecked(0) as usize;
                        for q in 0..h2 {
                            if !uf.try_union_edge_nocall(u1_0, *u2_id.get_unchecked(q) as usize) {
                                uf_ok = false;
                                break;
                            }
                        }
                    } else if h2 == 1 {
                        let u2_0 = *u2_id.get_unchecked(0) as usize;
                        for p in 0..h1 {
                            if !uf.try_union_edge_nocall(*u1_id.get_unchecked(p) as usize, u2_0) {
                                uf_ok = false;
                                break;
                            }
                        }
                    } else {
                        'uf_scan: for p in 0..h1 {
                            let m1p = *u1_mask.get_unchecked(p);
                            let u1p = *u1_id.get_unchecked(p) as usize;
                            for q in 0..h2 {
                                if (m1p & *u2_mask.get_unchecked(q)) != 0
                                    && !uf.try_union_edge_nocall(u1p, *u2_id.get_unchecked(q) as usize)
                                {
                                    uf_ok = false;
                                    break 'uf_scan;
                                }
                            }
                        }
                    }
                    if !uf_ok {
                        return false;
                    }
                }
            }
        }

        let vc0_2 = _mm_set_pd(c0_1, c0_0);
        let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
        let mptr = model_ptr.add(r0 * 2);
        let mut vs = _mm256_setzero_pd();
        let mut vgdiag = _mm256_setzero_pd();
        let mut vg01 = _mm256_setzero_pd();
        let mut vsr2 = _mm256_setzero_pd();
        let mut t = 0usize;
        while t < 10 {
            let vz = _mm256_loadu_pd(mptr.add(t * 2));
            let vd = _mm256_sub_pd(vz, vc0_4);
            let rp = rhs_s_ptr.add(t * 2);
            _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
            _mm256_store_pd(dptr.add(t * 2), vd);
            vs = _mm256_add_pd(vs, vd);
            vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
            vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
            vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
            t += 2;
        }
        let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
        let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
        let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
        _mm_storeu_pd(acc.tot_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(acc.tot_d.as_ptr()), vs_2));
        _mm_storeu_pd(acc.tot_r2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(acc.tot_r2.as_ptr()), vsr2_2));
        _mm_storeu_pd(acc.tot_gd.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(acc.tot_gd.as_ptr()), vgdiag_2));
        acc.tot_g01 += _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01)) + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));

        let mut seg_sum = [0.0f64; 2];
        _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
        let s0 = seg_sum[0];
        let s1 = seg_sum[1];
        let m0 = s0 * inv_k;
        let m1 = s1 * inv_k;
        let rb0 = 10.0 * c0_0 + s0;
        let rb1 = 10.0 * c0_1 + s1;
        acc.b1sq_0 += (rb0 * rb0) * inv_k;
        acc.b1sq_1 += (rb1 * rb1) * inv_k;
        acc.vbal_0 += m0;
        acc.vbal_1 += m1;
        acc.b1g_00 += m0 * s0;
        acc.b1g_01 += m0 * s1;
        acc.b1g_11 += m1 * s1;
        acc.cnt_loc += 1;
        acc.rp_loc += add_pairs;

        let vmean = _mm_set_pd(m1, m0);
        if h1 >= 2 {
            for p in 0..h1 {
                let vr = subset_sum_k10_r2_avx2(*u1_mask.get_unchecked(p), dptr);
                let mp = *M_K10_LUT.get_unchecked(usize::from(*u1_cnt.get_unchecked(p)));
                _mm_storeu_pd(
                    rhs1.get_unchecked_mut(p).as_mut_ptr(),
                    _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mp), vmean)),
                );
            }
        }
        if same_part {
            for p in 0..h1 {
                let e1 = *ord1.get_unchecked(p);
                let u1 = (e1 >> 32) as usize;
                let cnt1 = ((e1 >> 8) & 0xFF) as usize;
                let op = (e1 & 0xFF) as usize;
                let mk = *u1_mask.get_unchecked(op) as u16;
                let mp = *M_K10_LUT.get_unchecked(cnt1);
                let diag = *DIAG_K10_LUT.get_unchecked(cnt1);
                node_sink.push_node_l1_k10_avx2(u1, diag, *rhs1.get_unchecked(op), mk);
                let mp_inv = mp * inv_k;
                for q in (p + 1)..h1 {
                    let eq = *ord1.get_unchecked(q);
                    let uq = (eq >> 32) as usize;
                    let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                    pair_sink.push_l1_unchecked(u1, uq, -mp_inv * mq);
                }
                for q in 0..h1 {
                    let e2 = *ord2.get_unchecked(q);
                    let u2 = (e2 >> 32) as usize;
                    let op2 = (e2 & 0xFF) as usize;
                    let co = if op == op2 { mp } else { 0.0 };
                    let mq = *M_K10_LUT.get_unchecked(((e2 >> 8) & 0xFF) as usize);
                    let val = co - mp_inv * mq;
                    if val != 0.0 {
                        pair_sink.push_l1_unchecked(u1, g_l1 + u2, val);
                    }
                }
            }
            for p in 0..h1 {
                let e2 = *ord2.get_unchecked(p);
                let u2 = (e2 >> 32) as usize;
                let cnt2 = ((e2 >> 8) & 0xFF) as usize;
                let op = (e2 & 0xFF) as usize;
                let mk = *u1_mask.get_unchecked(op) as u16;
                let mp = *M_K10_LUT.get_unchecked(cnt2);
                let diag = *DIAG_K10_LUT.get_unchecked(cnt2);
                node_sink.push_node_l2_k10_avx2(u2, diag, *rhs1.get_unchecked(op), mk);
                let mp_inv = mp * inv_k;
                for q in (p + 1)..h1 {
                    let eq = *ord2.get_unchecked(q);
                    let u2q = (eq >> 32) as usize;
                    let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                    pair_sink.push_l2_unchecked(u2, u2q, -mp_inv * mq);
                }
            }
        } else {
            if h1 >= 2 {
                for p in 0..h1 {
                    let e1 = *ord1.get_unchecked(p);
                    let u1 = (e1 >> 32) as usize;
                    let cnt1 = ((e1 >> 8) & 0xFF) as usize;
                    let op = (e1 & 0xFF) as usize;
                    let mk1 = *u1_mask.get_unchecked(op);
                    let mp = *M_K10_LUT.get_unchecked(cnt1);
                    let diag = *DIAG_K10_LUT.get_unchecked(cnt1);
                    node_sink.push_node_l1_k10_avx2(u1, diag, *rhs1.get_unchecked(op), mk1 as u16);
                    let mp_inv = mp * inv_k;
                    for q in (p + 1)..h1 {
                        let eq = *ord1.get_unchecked(q);
                        let uq = (eq >> 32) as usize;
                        let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                        pair_sink.push_l1_unchecked(u1, uq, -mp_inv * mq);
                    }
                    if HAS_L2 && h2 >= 2 {
                        for q in 0..h2 {
                            let e2 = *ord2.get_unchecked(q);
                            let u2 = (e2 >> 32) as usize;
                            let op2 = (e2 & 0xFF) as usize;
                            let mk2 = *u2_mask.get_unchecked(op2);
                            let co = (mk1 & mk2).count_ones();
                            let mq = *M_K10_LUT.get_unchecked(((e2 >> 8) & 0xFF) as usize);
                            let val = f64::from(co) - mp_inv * mq;
                            if val != 0.0 {
                                pair_sink.push_l1_unchecked(u1, g_l1 + u2, val);
                            }
                        }
                    }
                }
            }
            if HAS_L2 && h2 >= 2 {
                for q in 0..h2 {
                    let vr = subset_sum_k10_r2_avx2(*u2_mask.get_unchecked(q), dptr);
                    let mq = *M_K10_LUT.get_unchecked(usize::from(*u2_cnt.get_unchecked(q)));
                    _mm_storeu_pd(
                        rhs2.get_unchecked_mut(q).as_mut_ptr(),
                        _mm_sub_pd(vr, _mm_mul_pd(_mm_set1_pd(mq), vmean)),
                    );
                }
                for p in 0..h2 {
                    let e2 = *ord2.get_unchecked(p);
                    let u2 = (e2 >> 32) as usize;
                    let cnt2 = ((e2 >> 8) & 0xFF) as usize;
                    let op = (e2 & 0xFF) as usize;
                    let mk2 = *u2_mask.get_unchecked(op) as u16;
                    let mp = *M_K10_LUT.get_unchecked(cnt2);
                    let diag = *DIAG_K10_LUT.get_unchecked(cnt2);
                    node_sink.push_node_l2_k10_avx2(u2, diag, *rhs2.get_unchecked(op), mk2);
                    let mp_inv = mp * inv_k;
                    for q in (p + 1)..h2 {
                        let eq = *ord2.get_unchecked(q);
                        let u2q = (eq >> 32) as usize;
                        let mq = *M_K10_LUT.get_unchecked(((eq >> 8) & 0xFF) as usize);
                        pair_sink.push_l2_unchecked(u2, u2q, -mp_inv * mq);
                    }
                }
            }
        }
        true
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_panel_fast10_chunk_avx2<const R: usize, const HAS_L2: bool, S: NodeSink<R>, U: UfSink>(
    mut s: usize,
    seg_end: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    fu_s: &[u8],
    fu_l1: &[u32],
    fl2_ref: &[u32],
    map_l1: &[u32],
    ml2_ref: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_l1: usize,
    task_pair_limit: u64,
    raw_pairs: &mut u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    fast_b1sq: &mut [f64; R],
    fast_b1_gram: &mut [[f64; R]; R],
    fast_vbal_mean_sub: &mut [f64; R],
    fast_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    l1l2_uf: &mut Option<&mut U>,
) -> usize {
    use std::arch::x86_64::*;

    debug_assert_eq!(R, 2);
    if s >= seg_end || seg_end >= seg_off.len() || seg_end > seg_cnt.len() || small.rhs_s.len() < 20 {
        return s;
    }
    let row_end = seg_off[seg_end] as usize;
    if row_end > fu_s.len() || row_end > fu_l1.len() || row_end * 2 > model.len() {
        return s;
    }
    if HAS_L2 && row_end > fl2_ref.len() {
        return s;
    }

    const ID8_BYTES: u64 = u64::from_ne_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
    const ID2_BYTES: u16 = u16::from_ne_bytes([8, 9]);
    let inv_k = INV_K_LUT[10];
    let seg_off_ptr = seg_off.as_ptr();
    let seg_cnt_ptr = seg_cnt.as_ptr();
    let fu_s_ptr = fu_s.as_ptr();
    let fu_l1_ptr = fu_l1.as_ptr();
    let fl2_ptr = fl2_ref.as_ptr();
    let map_l1_ptr = map_l1.as_ptr();
    let map_l1_len = map_l1.len();
    let ml2_ptr = ml2_ref.as_ptr();
    let ml2_len = ml2_ref.len();
    let model_ptr = model.as_ptr();
    let rhs_s_ptr = small.rhs_s.as_mut_ptr();

    let c0_0 = c0_arr[0];
    let c0_1 = c0_arr[1];
    let mut b1sq_0 = fast_b1sq[0];
    let mut b1sq_1 = fast_b1sq[1];
    let mut b1g_00 = fast_b1_gram[0][0];
    let mut b1g_01 = fast_b1_gram[0][1];
    let mut b1g_11 = fast_b1_gram[1][1];
    let mut vbal_0 = fast_vbal_mean_sub[0];
    let mut vbal_1 = fast_vbal_mean_sub[1];
    let mut cnt_loc = *fast_bal_s_cnt;
    let mut rp_loc = *raw_pairs;

    let mut d_a_buf = par::Align32([0.0f64; 24]);
    let dptr = d_a_buf.0.as_mut_ptr();
    let multi_ctx = Fast10MultiCtx {
        fu_l1_ptr,
        fl2_ptr,
        map_l1_ptr,
        map_l1_len,
        ml2_ptr,
        ml2_len,
        model_ptr,
        rhs_s_ptr,
        g_l1,
        task_pair_limit,
        c0_0,
        c0_1,
    };

    // SAFETY: all slice bounds up to `seg_end`/`row_end` verified above; node/pair room checked before every unchecked write.
    unsafe {
        let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
        let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
        let mut tot_d = _mm_loadu_pd(loc_sum_d.as_ptr());
        let mut tot_r2 = _mm_loadu_pd(loc_sum_raw2.as_ptr());
        let mut tot_gd = _mm_set_pd(loc_g_xx[1][1], loc_g_xx[0][0]);
        let mut tot_g01 = loc_g_xx[0][1];
        let mut vrhs0 = _mm256_loadu_pd(rhs_s_ptr);
        let mut vrhs1 = _mm256_loadu_pd(rhs_s_ptr.add(4));
        let mut vrhs2 = _mm256_loadu_pd(rhs_s_ptr.add(8));
        let mut vrhs3 = _mm256_loadu_pd(rhs_s_ptr.add(12));
        let mut vrhs4 = _mm256_loadu_pd(rhs_s_ptr.add(16));

        while s < seg_end {
            let k = *seg_cnt_ptr.add(s) as usize;
            let r0 = *seg_off_ptr.add(s) as usize;
            let r1 = *seg_off_ptr.add(s + 1) as usize;
            if k != 10
                || r1.wrapping_sub(r0) != 10
                || fu_s_ptr.add(r0).cast::<u64>().read_unaligned() != ID8_BYTES
                || fu_s_ptr.add(r0 + 8).cast::<u16>().read_unaligned() != ID2_BYTES
            {
                break;
            }

            // 2-stage software-pipelined prefetch: `s + 4` warms `map_l1`/`map_l2` for movers, `s + 2` warms `node_sink`.
            // Skips stayers (`f9 == f0` / `g9 == g0`) to avoid random `map_l1` misses and L1D cache pollution.
            if s + 4 < seg_end {
                let r4 = *seg_off_ptr.add(s + 4) as usize;
                if r4 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r4) as usize;
                    let f9 = *fu_l1_ptr.add(r4 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f0).cast::<i8>(), _MM_HINT_T0);
                        }
                        if f9 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f9).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                    if HAS_L2 {
                        let g0 = *fl2_ptr.add(r4) as usize;
                        let g9 = *fl2_ptr.add(r4 + 9) as usize;
                        if g9 != g0 {
                            if g0 < ml2_len {
                                _mm_prefetch(ml2_ptr.add(g0).cast::<i8>(), _MM_HINT_T0);
                            }
                            if g9 < ml2_len {
                                _mm_prefetch(ml2_ptr.add(g9).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                    }
                }
            }
            if s + 2 < seg_end {
                let r2 = *seg_off_ptr.add(s + 2) as usize;
                if r2 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r2) as usize;
                    let f9 = *fu_l1_ptr.add(r2 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f0) as usize);
                        }
                        if f9 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f9) as usize);
                        }
                    }
                    if HAS_L2 {
                        let g0 = *fl2_ptr.add(r2) as usize;
                        let g9 = *fl2_ptr.add(r2 + 9) as usize;
                        if g9 != g0 {
                            if g0 < ml2_len {
                                node_sink.prefetch_l2(*ml2_ptr.add(g0) as usize);
                            }
                            if g9 < ml2_len {
                                node_sink.prefetch_l2(*ml2_ptr.add(g9) as usize);
                            }
                        }
                    }
                }
            }

            let fl1_p = fu_l1_ptr.add(r0);
            let chg1 = k10_change_mask_avx2(fl1_p);
            let chg2 = if HAS_L2 { k10_change_mask_avx2(fl2_ptr.add(r0)) } else { 0u32 };

            let multi1 = (chg1 & chg1.wrapping_sub(1)) != 0;
            let multi2 = HAS_L2 && (chg2 & chg2.wrapping_sub(1)) != 0;
            if multi1 || multi2 {
                // Flush in-order accumulators & `vrhs0..4` so multi-mover preserves exact segment-order
                // floating-point addition across `T=1/4/8/16` (independent of sink break points).
                _mm256_storeu_pd(rhs_s_ptr, vrhs0);
                _mm256_storeu_pd(rhs_s_ptr.add(4), vrhs1);
                _mm256_storeu_pd(rhs_s_ptr.add(8), vrhs2);
                _mm256_storeu_pd(rhs_s_ptr.add(12), vrhs3);
                _mm256_storeu_pd(rhs_s_ptr.add(16), vrhs4);
                let mut m_acc = Fast10MultiAcc {
                    tot_d: [0.0; 2],
                    tot_r2: [0.0; 2],
                    tot_gd: [0.0; 2],
                    tot_g01,
                    b1sq_0,
                    b1sq_1,
                    b1g_00,
                    b1g_01,
                    b1g_11,
                    vbal_0,
                    vbal_1,
                    cnt_loc,
                    rp_loc,
                };
                _mm_storeu_pd(m_acc.tot_d.as_mut_ptr(), tot_d);
                _mm_storeu_pd(m_acc.tot_r2.as_mut_ptr(), tot_r2);
                _mm_storeu_pd(m_acc.tot_gd.as_mut_ptr(), tot_gd);
                let ok = run_panel_fast10_multi_avx2::<R, HAS_L2, S, U>(
                    &multi_ctx,
                    r0,
                    chg1,
                    chg2,
                    multi1,
                    multi2,
                    &mut m_acc,
                    node_sink,
                    pair_sink,
                    l1l2_uf,
                );
                vrhs0 = _mm256_loadu_pd(rhs_s_ptr);
                vrhs1 = _mm256_loadu_pd(rhs_s_ptr.add(4));
                vrhs2 = _mm256_loadu_pd(rhs_s_ptr.add(8));
                vrhs3 = _mm256_loadu_pd(rhs_s_ptr.add(12));
                vrhs4 = _mm256_loadu_pd(rhs_s_ptr.add(16));
                tot_d = _mm_loadu_pd(m_acc.tot_d.as_ptr());
                tot_r2 = _mm_loadu_pd(m_acc.tot_r2.as_ptr());
                tot_gd = _mm_loadu_pd(m_acc.tot_gd.as_ptr());
                tot_g01 = m_acc.tot_g01;
                b1sq_0 = m_acc.b1sq_0;
                b1sq_1 = m_acc.b1sq_1;
                b1g_00 = m_acc.b1g_00;
                b1g_01 = m_acc.b1g_01;
                b1g_11 = m_acc.b1g_11;
                vbal_0 = m_acc.vbal_0;
                vbal_1 = m_acc.vbal_1;
                cnt_loc = m_acc.cnt_loc;
                rp_loc = m_acc.rp_loc;
                if !ok {
                    break;
                }
                s += 1;
                continue;
            }

            let is_stayer = chg1 == 0 && (!HAS_L2 || chg2 == 0);
            if is_stayer {
                if HAS_L2 {
                    if let Some(uf) = l1l2_uf.as_deref_mut() {
                        if !uf.is_done() {
                            let r1_0 = *fl1_p as usize;
                            let r2_0 = *fl2_ptr.add(r0) as usize;
                            if r1_0 >= map_l1_len || r2_0 >= ml2_len {
                                break;
                            }
                            if !uf.try_union_edge_nocall(*map_l1_ptr.add(r1_0) as usize, *ml2_ptr.add(r2_0) as usize) {
                                break;
                            }
                        }
                    }
                }
                let mptr = model_ptr.add(r0 * 2);
                let mut vs = _mm256_setzero_pd();
                let mut vgdiag = _mm256_setzero_pd();
                let mut vg01 = _mm256_setzero_pd();
                let mut vsr2 = _mm256_setzero_pd();
                macro_rules! step_stayer_pair {
                    ($off:expr, $vrhs:ident) => {{
                        let vz = _mm256_loadu_pd(mptr.add($off));
                        let vd = _mm256_sub_pd(vz, vc0_4);
                        $vrhs = _mm256_add_pd($vrhs, vd);
                        vs = _mm256_add_pd(vs, vd);
                        vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                        vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                        vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                    }};
                }
                step_stayer_pair!(0, vrhs0);
                step_stayer_pair!(4, vrhs1);
                step_stayer_pair!(8, vrhs2);
                step_stayer_pair!(12, vrhs3);
                step_stayer_pair!(16, vrhs4);
                let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
                let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
                let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
                tot_d = _mm_add_pd(tot_d, vs_2);
                tot_r2 = _mm_add_pd(tot_r2, vsr2_2);
                tot_gd = _mm_add_pd(tot_gd, vgdiag_2);
                tot_g01 += _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01)) + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
                let mut seg_sum = [0.0f64; 2];
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
                let s0 = seg_sum[0];
                let s1 = seg_sum[1];
                let m0 = s0 * inv_k;
                let m1 = s1 * inv_k;
                let rb0 = 10.0 * c0_0 + s0;
                let rb1 = 10.0 * c0_1 + s1;
                b1sq_0 += (rb0 * rb0) * inv_k;
                b1sq_1 += (rb1 * rb1) * inv_k;
                vbal_0 += m0;
                vbal_1 += m1;
                b1g_00 += m0 * s0;
                b1g_01 += m0 * s1;
                b1g_11 += m1 * s1;
                cnt_loc += 1;
                s += 1;
                continue;
            }

            let split1 = if chg1 != 0 { chg1.trailing_zeros() as usize + 1 } else { 0usize };
            let split2 = if HAS_L2 && chg2 != 0 { chg2.trailing_zeros() as usize + 1 } else { 0usize };
            let (u1a, u1b) = if chg1 != 0 {
                let r_a = *fl1_p as usize;
                let r_b = *fl1_p.add(split1) as usize;
                if r_a >= map_l1_len || r_b >= map_l1_len {
                    break;
                }
                let a = *map_l1_ptr.add(r_a) as usize;
                let b = *map_l1_ptr.add(r_b) as usize;
                if a == b {
                    break;
                }
                (a, b)
            } else if HAS_L2 {
                let r_a = *fl1_p as usize;
                if r_a >= map_l1_len {
                    break;
                }
                let a = *map_l1_ptr.add(r_a) as usize;
                (a, a)
            } else {
                (0usize, 0usize)
            };
            let (u2a, u2b) = if HAS_L2 && chg2 != 0 {
                let fl2_p = fl2_ptr.add(r0);
                let r_a = *fl2_p as usize;
                let r_b = *fl2_p.add(split2) as usize;
                if r_a >= ml2_len || r_b >= ml2_len {
                    break;
                }
                let a = *ml2_ptr.add(r_a) as usize;
                let b = *ml2_ptr.add(r_b) as usize;
                if a == b {
                    break;
                }
                (a, b)
            } else if HAS_L2 {
                let r_a = *fl2_ptr.add(r0) as usize;
                if r_a >= ml2_len {
                    break;
                }
                let a = *ml2_ptr.add(r_a) as usize;
                (a, a)
            } else {
                (0usize, 0usize)
            };

            let add_pairs = if HAS_L2 && chg1 != 0 && chg2 != 0 { 6u64 } else { 1u64 };
            if rp_loc + add_pairs > task_pair_limit {
                break;
            }
            if chg1 != 0 {
                if !node_sink.fast10_room_l1(u1a, 2) || !node_sink.fast10_room_l1(u1b, 2) {
                    break;
                }
                let need_p1 = if HAS_L2 && chg2 != 0 { 5usize } else { 1usize };
                let (u1_lo, _) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                if !pair_sink.has_room_l1(u1_lo, need_p1) {
                    break;
                }
                if HAS_L2 && chg2 != 0 && (!pair_sink.has_room_l1(u1a, 5) || !pair_sink.has_room_l1(u1b, 5)) {
                    break;
                }
            }
            if HAS_L2 && chg2 != 0 {
                if !node_sink.fast10_room_l2(u2a, 2) || !node_sink.fast10_room_l2(u2b, 2) || !pair_sink.has_room_l2(u2a, u2b, 1) {
                    break;
                }
            }

            if HAS_L2 {
                if let Some(uf) = l1l2_uf.as_deref_mut() {
                    if !uf.is_done() {
                        let ok = if chg1 != 0 && chg2 != 0 {
                            if chg1 == chg2 {
                                uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2b)
                            } else {
                                let mid_ok = if split2 < split1 {
                                    uf.try_union_edge_nocall(u1a, u2b)
                                } else {
                                    uf.try_union_edge_nocall(u1b, u2a)
                                };
                                uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2b) && mid_ok
                            }
                        } else if chg1 != 0 {
                            uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1b, u2a)
                        } else {
                            uf.try_union_edge_nocall(u1a, u2a) && uf.try_union_edge_nocall(u1a, u2b)
                        };
                        if !ok {
                            break;
                        }
                    }
                }
            }

            // Single-pass AVX2 accumulate into register-resident `vrhs0..vrhs4` and `dptr` for 1-switch mover.
            let mptr = model_ptr.add(r0 * 2);
            let mut vs = _mm256_setzero_pd();
            let mut vgdiag = _mm256_setzero_pd();
            let mut vg01 = _mm256_setzero_pd();
            let mut vsr2 = _mm256_setzero_pd();
            macro_rules! step_mover_pair {
                ($off:expr, $vrhs:ident) => {{
                    let vz = _mm256_loadu_pd(mptr.add($off));
                    let vd = _mm256_sub_pd(vz, vc0_4);
                    $vrhs = _mm256_add_pd($vrhs, vd);
                    _mm256_store_pd(dptr.add($off), vd);
                    vs = _mm256_add_pd(vs, vd);
                    vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                    vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                    vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                }};
            }
            step_mover_pair!(0, vrhs0);
            step_mover_pair!(4, vrhs1);
            step_mover_pair!(8, vrhs2);
            step_mover_pair!(12, vrhs3);
            step_mover_pair!(16, vrhs4);
            let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
            let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
            let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
            tot_d = _mm_add_pd(tot_d, vs_2);
            tot_r2 = _mm_add_pd(tot_r2, vsr2_2);
            tot_gd = _mm_add_pd(tot_gd, vgdiag_2);
            tot_g01 += _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01)) + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));

            let mut seg_sum = [0.0f64; 2];
            _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
            let s0 = seg_sum[0];
            let s1 = seg_sum[1];
            let m0 = s0 * inv_k;
            let m1 = s1 * inv_k;
            let rb0 = 10.0 * c0_0 + s0;
            let rb1 = 10.0 * c0_1 + s1;
            b1sq_0 += (rb0 * rb0) * inv_k;
            b1sq_1 += (rb1 * rb1) * inv_k;
            vbal_0 += m0;
            vbal_1 += m1;
            b1g_00 += m0 * s0;
            b1g_01 += m0 * s1;
            b1g_11 += m1 * s1;
            cnt_loc += 1;
            rp_loc += add_pairs;
            let seg_mean = [m0, m1];
            if HAS_L2 && chg1 != 0 && chg2 != 0 {
                if chg1 == chg2 {
                    let mk0 = ((1u32 << split1) - 1) as u16;
                    let mk1 = 0x3FFu16 ^ mk0;
                    let w_pair = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                    let (rhs0, rhs1) = single_split_rhs_k10_ptr::<R>(split1, dptr, seg_mean);
                    node_sink.push_node_l1_k10_avx2(u1a, w_pair, rhs0, mk0);
                    node_sink.push_node_l1_k10_avx2(u1b, w_pair, rhs1, mk1);
                    let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                    pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w_pair);
                    node_sink.push_node_l2_k10_avx2(u2a, w_pair, rhs0, mk0);
                    node_sink.push_node_l2_k10_avx2(u2b, w_pair, rhs1, mk1);
                    pair_sink.push_l2_unchecked(u2a, u2b, -w_pair);
                    pair_sink.push_l1_unchecked(u1a, g_l1 + u2a, w_pair);
                    pair_sink.push_l1_unchecked(u1a, g_l1 + u2b, -w_pair);
                    pair_sink.push_l1_unchecked(u1b, g_l1 + u2b, w_pair);
                    pair_sink.push_l1_unchecked(u1b, g_l1 + u2a, -w_pair);
                } else {
                    let m1_0 = ((1u32 << split1) - 1) as u16;
                    let m1_1 = 0x3FFu16 ^ m1_0;
                    let m2_0 = ((1u32 << split2) - 1) as u16;
                    let m2_1 = 0x3FFu16 ^ m2_0;
                    let w1 = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                    let w2 = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
                    let (rhs1_0, rhs1_1) = single_split_rhs_k10_ptr::<R>(split1, dptr, seg_mean);
                    let (rhs2_0, rhs2_1) = single_split_rhs_k10_ptr::<R>(split2, dptr, seg_mean);
                    node_sink.push_node_l1_k10_avx2(u1a, w1, rhs1_0, m1_0);
                    node_sink.push_node_l1_k10_avx2(u1b, w1, rhs1_1, m1_1);
                    let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                    pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w1);
                    node_sink.push_node_l2_k10_avx2(u2a, w2, rhs2_0, m2_0);
                    node_sink.push_node_l2_k10_avx2(u2b, w2, rhs2_1, m2_1);
                    pair_sink.push_l2_unchecked(u2a, u2b, -w2);
                    let u1s = [u1a, u1b];
                    let mk1s = [m1_0, m1_1];
                    let u2s = [u2a, u2b];
                    let mk2s = [m2_0, m2_1];
                    for p in 0..2 {
                        let u1p = u1s[p];
                        let mk1 = mk1s[p];
                        let mp_inv = f64::from(mk1.count_ones()) * inv_k;
                        for q in 0..2 {
                            let u2q = u2s[q];
                            let mk2 = mk2s[q];
                            let co = (mk1 & mk2).count_ones();
                            let val = f64::from(co) - mp_inv * f64::from(mk2.count_ones());
                            if val != 0.0 {
                                pair_sink.push_l1_unchecked(u1p, g_l1 + u2q, val);
                            }
                        }
                    }
                }
            } else if chg1 != 0 {
                let mk0 = ((1u32 << split1) - 1) as u16;
                let mk1 = 0x3FFu16 ^ mk0;
                let w_pair = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
                let (rhs0, rhs1) = single_split_rhs_k10_ptr::<R>(split1, dptr, seg_mean);
                node_sink.push_node_l1_k10_avx2(u1a, w_pair, rhs0, mk0);
                node_sink.push_node_l1_k10_avx2(u1b, w_pair, rhs1, mk1);
                let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                pair_sink.push_l1_unchecked(u1_lo, u1_hi, -w_pair);
            } else {
                let mk0 = ((1u32 << split2) - 1) as u16;
                let mk1 = 0x3FFu16 ^ mk0;
                let w_pair = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
                let (rhs0, rhs1) = single_split_rhs_k10_ptr::<R>(split2, dptr, seg_mean);
                node_sink.push_node_l2_k10_avx2(u2a, w_pair, rhs0, mk0);
                node_sink.push_node_l2_k10_avx2(u2b, w_pair, rhs1, mk1);
                pair_sink.push_l2_unchecked(u2a, u2b, -w_pair);
            }
            s += 1;
        }

        _mm256_storeu_pd(rhs_s_ptr, vrhs0);
        _mm256_storeu_pd(rhs_s_ptr.add(4), vrhs1);
        _mm256_storeu_pd(rhs_s_ptr.add(8), vrhs2);
        _mm256_storeu_pd(rhs_s_ptr.add(12), vrhs3);
        _mm256_storeu_pd(rhs_s_ptr.add(16), vrhs4);
        _mm_storeu_pd(loc_sum_d.as_mut_ptr(), tot_d);
        _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), tot_r2);
        let mut gtmp = [0.0f64; 2];
        _mm_storeu_pd(gtmp.as_mut_ptr(), tot_gd);
        loc_g_xx[0][0] = gtmp[0];
        loc_g_xx[0][1] = tot_g01;
        loc_g_xx[1][1] = gtmp[1];
    }

    fast_b1sq[0] = b1sq_0;
    fast_b1sq[1] = b1sq_1;
    fast_b1_gram[0][0] = b1g_00;
    fast_b1_gram[0][1] = b1g_01;
    fast_b1_gram[1][1] = b1g_11;
    fast_vbal_mean_sub[0] = vbal_0;
    fast_vbal_mean_sub[1] = vbal_1;
    *fast_bal_s_cnt = cnt_loc;
    *raw_pairs = rp_loc;
    s
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_panel_task_r_impl<const R: usize, const HAS_L2: bool, const AVX2: bool, const AVX512: bool, S: NodeSink<R>, U: UfSink, A: K10Avx512Acc>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    g_l1: usize,
    task_pair_limit: u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    pair_sink: &mut PanelPairSink<'_>,
    mut l1l2_uf: Option<&mut U>,
    mut k10_acc: A,
) -> bool {
    let mut sc_opt: Option<SegScratch> = None;
    let mut raw_pairs = 0u64;
    let full_s_mask: u64 = if g_s == 64 { u64::MAX } else { (1u64 << g_s) - 1 };
    let id_map_s = (0..g_s).all(|i| map_s[i] == i as u32);
    let c0_arr = *c0;
    let mut loc_sum_d = [0.0f64; R];
    let mut loc_sum_raw2 = [0.0f64; R];
    let mut loc_b1sq = [0.0f64; R];
    let mut loc_g_xx = [[0.0f64; R]; R];
    let mut loc_b1_gram = [[0.0f64; R]; R];
    let mut vbal_mean_sub = [0.0f64; R];
    let mut loc_bal_s_cnt = 0u64;
    let mut fast_b1sq = [0.0f64; R];
    let mut fast_b1_gram = [[0.0f64; R]; R];
    let mut fast_vbal_mean_sub = [0.0f64; R];
    let mut fast_bal_s_cnt = 0u64;

    let mut u1_raw = [0u32; 32];
    let mut u1_mask = [0u32; 32];
    let mut u2_raw = [0u32; 32];
    let mut u2_mask = [0u32; 32];
    let mut d_a_buf = par::Align64([0.0f64; 128]);
    let d_a = &mut d_a_buf.0;
    let mut u1_id = [0u32; 32];
    let mut u2_id = [0u32; 32];
    let cs_dummy = [0u32; 32];
    let fl2_ref = fu_l2.unwrap_or(&[]);
    let ml2_ref = map_l2.unwrap_or(&[]);

    let mut s_cur = seg_range.start;
    let seg_end = seg_range.end;
    while s_cur < seg_end {
        #[cfg(target_arch = "x86_64")]
        if R == 2
            && id_map_s
            && g_s == 10
            && (AVX512 || AVX2)
            && node_sink.supports_fast10_nocall()
        {
            let k0 = seg_cnt[s_cur] as usize;
            if k0 == 10 {
                let r0 = seg_off[s_cur] as usize;
                let r1 = seg_off[s_cur + 1] as usize;
                if r1 - r0 == 10 && fu_s[r0..r0 + 8] == [0, 1, 2, 3, 4, 5, 6, 7] && fu_s[r0 + 8..r0 + 10] == [8, 9] {
                    let next_s = if AVX512 {
                        // SAFETY: AVX-512F+DQ+VL+AVX2+FMA verified by caller (`AVX512 == true`), `R == 2`, `g_s == 10`.
                        unsafe {
                            run_panel_fast10_chunk_avx512::<R, HAS_L2, S, U, A>(
                                s_cur, seg_end, seg_off, seg_cnt, fu_s, fu_l1, fl2_ref, map_l1, ml2_ref, model, &c0_arr, g_l1, task_pair_limit,
                                &mut raw_pairs, &mut fast_b1sq, &mut fast_b1_gram, &mut fast_vbal_mean_sub, &mut fast_bal_s_cnt, node_sink,
                                pair_sink, &mut l1l2_uf, &mut k10_acc,
                            )
                        }
                    } else {
                        // SAFETY: AVX2+FMA verified by caller (`AVX2 == true`), `R == 2`, `g_s == 10`.
                        unsafe {
                            run_panel_fast10_chunk_avx2::<R, HAS_L2, S, U>(
                                s_cur, seg_end, seg_off, seg_cnt, fu_s, fu_l1, fl2_ref, map_l1, ml2_ref, model, &c0_arr, g_l1, task_pair_limit,
                                &mut raw_pairs, &mut loc_sum_d, &mut loc_sum_raw2, &mut loc_g_xx, &mut fast_b1sq, &mut fast_b1_gram,
                                &mut fast_vbal_mean_sub, &mut fast_bal_s_cnt, small, node_sink, pair_sink, &mut l1l2_uf,
                            )
                        }
                    };
                    if next_s >= seg_end {
                        break;
                    }
                    s_cur = next_s;
                }
            }
        }
        let s = s_cur;
        s_cur += 1;
        let k = seg_cnt[s] as usize;
        if k == 0 {
            continue;
        }
        let r0 = seg_off[s] as usize;
        let r1 = seg_off[s + 1] as usize;
        let full_seg = k == (r1 - r0);
        if k > 32 || k * R > d_a.len() {
            if !run_panel_seg_slow::<R, HAS_L2, S, U>(
                r0, r1, k, full_seg, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, &c0_arr, g_s, g_l1, full_s_mask,
                task_pair_limit, &mut loc_sum_d, &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram, &mut vbal_mean_sub,
                &mut loc_bal_s_cnt, small, node_sink, pair_sink, &mut raw_pairs, &mut l1l2_uf, &mut sc_opt,
            ) {
                return false;
            }
            continue;
        }

        let fast_s10 = full_seg
            && id_map_s
            && g_s == 10
            && k == 10
            && fu_s[r0..r0 + 8] == [0, 1, 2, 3, 4, 5, 6, 7]
            && fu_s[r0 + 8..r0 + 10] == [8, 9];
        if R != 2 || !fast_s10 {
            #[cfg(target_arch = "x86_64")]
            let ok = if AVX2 {
                // SAFETY: AVX2+FMA enabled by `run_panel_task_r_avx512` / `run_panel_task_r_avx2`.
                unsafe {
                    run_panel_seg_nonfast10_avx2::<R, HAS_L2, S, U>(
                        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, &c0_arr, g_s, g_l1,
                        full_s_mask, task_pair_limit, &mut raw_pairs, &mut loc_sum_d, &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx,
                        &mut loc_b1_gram, &mut vbal_mean_sub, &mut loc_bal_s_cnt, small, node_sink, pair_sink, &mut l1l2_uf, d_a,
                    )
                }
            } else {
                run_panel_seg_nonfast10_scalar::<R, HAS_L2, S, U>(
                    r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, &c0_arr, g_s, g_l1, full_s_mask,
                    task_pair_limit, &mut raw_pairs, &mut loc_sum_d, &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram,
                    &mut vbal_mean_sub, &mut loc_bal_s_cnt, small, node_sink, pair_sink, &mut l1l2_uf, d_a,
                )
            };
            #[cfg(not(target_arch = "x86_64"))]
            let ok = run_panel_seg_nonfast10_scalar::<R, HAS_L2, S, U>(
                r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, fl2_ref, map_s, map_l1, ml2_ref, model, &c0_arr, g_s, g_l1, full_s_mask,
                task_pair_limit, &mut raw_pairs, &mut loc_sum_d, &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram,
                &mut vbal_mean_sub, &mut loc_bal_s_cnt, small, node_sink, pair_sink, &mut l1l2_uf, d_a,
            );
            if !ok {
                return false;
            }
            continue;
        }

        let l1_seg = &fu_l1[r0..r0 + 10];
        let rl1_0 = l1_seg[0];
        u1_raw[0] = rl1_0;
        #[cfg(target_arch = "x86_64")]
        let chg1 = if AVX2 {
            // SAFETY: `l1_seg` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
            unsafe { k10_change_mask_avx2(l1_seg.as_ptr()) }
        } else {
            ((l1_seg[0] != l1_seg[1]) as u32)
                | (((l1_seg[1] != l1_seg[2]) as u32) << 1)
                | (((l1_seg[2] != l1_seg[3]) as u32) << 2)
                | (((l1_seg[3] != l1_seg[4]) as u32) << 3)
                | (((l1_seg[4] != l1_seg[5]) as u32) << 4)
                | (((l1_seg[5] != l1_seg[6]) as u32) << 5)
                | (((l1_seg[6] != l1_seg[7]) as u32) << 6)
                | (((l1_seg[7] != l1_seg[8]) as u32) << 7)
                | (((l1_seg[8] != l1_seg[9]) as u32) << 8)
        };
        #[cfg(not(target_arch = "x86_64"))]
        let chg1 = ((l1_seg[0] != l1_seg[1]) as u32)
            | (((l1_seg[1] != l1_seg[2]) as u32) << 1)
            | (((l1_seg[2] != l1_seg[3]) as u32) << 2)
            | (((l1_seg[3] != l1_seg[4]) as u32) << 3)
            | (((l1_seg[4] != l1_seg[5]) as u32) << 4)
            | (((l1_seg[5] != l1_seg[6]) as u32) << 5)
            | (((l1_seg[6] != l1_seg[7]) as u32) << 6)
            | (((l1_seg[7] != l1_seg[8]) as u32) << 7)
            | (((l1_seg[8] != l1_seg[9]) as u32) << 8);
        let chg1_nz = chg1;
        let h1 = if chg1 == 0 {
            u1_mask[0] = 0x3FFu32;
            1usize
        } else if (chg1 & (chg1 - 1)) == 0 {
            let split1 = chg1.trailing_zeros() as usize + 1;
            let m0 = (1u32 << split1) - 1;
            u1_raw[1] = l1_seg[split1];
            u1_mask[0] = m0;
            u1_mask[1] = 0x3FFu32 ^ m0;
            2usize
        } else {
            k10_decode_multi_runs(l1_seg, chg1, &mut u1_raw, &mut u1_mask)
        };

        let mut chg2_nz = 0u32;
        let h2 = if HAS_L2 {
            let l2_seg = &fl2_ref[r0..r0 + 10];
            u2_raw[0] = l2_seg[0];
            #[cfg(target_arch = "x86_64")]
            let chg2 = if AVX2 {
                // SAFETY: `l2_seg` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
                unsafe { k10_change_mask_avx2(l2_seg.as_ptr()) }
            } else {
                ((l2_seg[0] != l2_seg[1]) as u32)
                    | (((l2_seg[1] != l2_seg[2]) as u32) << 1)
                    | (((l2_seg[2] != l2_seg[3]) as u32) << 2)
                    | (((l2_seg[3] != l2_seg[4]) as u32) << 3)
                    | (((l2_seg[4] != l2_seg[5]) as u32) << 4)
                    | (((l2_seg[5] != l2_seg[6]) as u32) << 5)
                    | (((l2_seg[6] != l2_seg[7]) as u32) << 6)
                    | (((l2_seg[7] != l2_seg[8]) as u32) << 7)
                    | (((l2_seg[8] != l2_seg[9]) as u32) << 8)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let chg2 = ((l2_seg[0] != l2_seg[1]) as u32)
                | (((l2_seg[1] != l2_seg[2]) as u32) << 1)
                | (((l2_seg[2] != l2_seg[3]) as u32) << 2)
                | (((l2_seg[3] != l2_seg[4]) as u32) << 3)
                | (((l2_seg[4] != l2_seg[5]) as u32) << 4)
                | (((l2_seg[5] != l2_seg[6]) as u32) << 5)
                | (((l2_seg[6] != l2_seg[7]) as u32) << 6)
                | (((l2_seg[7] != l2_seg[8]) as u32) << 7)
                | (((l2_seg[8] != l2_seg[9]) as u32) << 8);
            chg2_nz = chg2;
            if chg2 == 0 {
                u2_mask[0] = 0x3FFu32;
                1usize
            } else if (chg2 & (chg2 - 1)) == 0 {
                let split2 = chg2.trailing_zeros() as usize + 1;
                let m0 = (1u32 << split2) - 1;
                u2_raw[1] = l2_seg[split2];
                u2_mask[0] = m0;
                u2_mask[1] = 0x3FFu32 ^ m0;
                2usize
            } else {
                k10_decode_multi_runs(l2_seg, chg2, &mut u2_raw, &mut u2_mask)
            }
        } else {
            0usize
        };
        let is_stayer = h1 == 1 && (!HAS_L2 || h2 == 1);

        let mut seg_sum = [0.0f64; R];
        #[cfg(target_arch = "x86_64")]
        if AVX512 {
            // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`, AVX-512F+DQ+VL verified.
            unsafe {
                k10_acc.step_k10(model.as_ptr().add(r0 * 2), d_a.as_mut_ptr(), true, !is_stayer, seg_sum.as_mut_ptr());
            }
        } else if AVX2 {
            // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`, `small.rhs_s.len() >= 20` if `is_stayer`.
            unsafe {
                use std::arch::x86_64::*;
                let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
                let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
                let mptr = model.as_ptr().add(r0 * 2);
                let dptr = d_a.as_mut_ptr();
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let mut vs = _mm256_setzero_pd();
                let mut vgdiag = _mm256_setzero_pd();
                let mut vg01 = _mm256_setzero_pd();
                let mut vsr2 = _mm256_setzero_pd();
                let mut t = 0usize;
                while t + 2 <= 10 {
                    let vz = _mm256_loadu_pd(mptr.add(t * 2));
                    let vd = _mm256_sub_pd(vz, vc0_4);
                    if is_stayer {
                        let rp = rhs_ptr.add(t * 2);
                        _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
                    } else {
                        _mm256_storeu_pd(dptr.add(t * 2), vd);
                    }
                    vs = _mm256_add_pd(vs, vd);
                    vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                    vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                    vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                    t += 2;
                }
                let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
                let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
                let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
                let g01 = _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01))
                    + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
                _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs_2));
                _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2_2));
                let mut gtmp = [0.0f64; 2];
                _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag_2);
                loc_g_xx[0][0] += gtmp[0];
                loc_g_xx[0][1] += g01;
                loc_g_xx[1][1] += gtmp[1];
            }
        } else {
            // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`.
            unsafe {
                use std::arch::x86_64::*;
                let vc0 = _mm_loadu_pd(c0_arr.as_ptr());
                let mptr = model.as_ptr().add(r0 * 2);
                let dptr = d_a.as_mut_ptr();
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let mut vs = _mm_setzero_pd();
                let mut vgdiag = _mm_setzero_pd();
                let mut g01 = 0.0f64;
                let mut vsr2 = _mm_setzero_pd();
                for t in 0..10 {
                    let vz = _mm_loadu_pd(mptr.add(t * 2));
                    let vd = _mm_sub_pd(vz, vc0);
                    if is_stayer {
                        let rp = rhs_ptr.add(t * 2);
                        _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), vd));
                    } else {
                        _mm_storeu_pd(dptr.add(t * 2), vd);
                    }
                    vs = _mm_add_pd(vs, vd);
                    vsr2 = _mm_add_pd(vsr2, _mm_mul_pd(vz, vz));
                    vgdiag = _mm_add_pd(vgdiag, _mm_mul_pd(vd, vd));
                    g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                }
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs);
                _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs));
                _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2));
                let mut gtmp = [0.0f64; 2];
                _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag);
                loc_g_xx[0][0] += gtmp[0];
                loc_g_xx[0][1] += g01;
                loc_g_xx[1][1] += gtmp[1];
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let m_sl = &model[r0 * 2..(r0 + 10) * 2];
            for t in 0..10 {
                let base = t * 2;
                let z0 = m_sl[base];
                let z1 = m_sl[base + 1];
                let d0 = z0 - c0_arr[0];
                let d1 = z1 - c0_arr[1];
                if is_stayer {
                    small.rhs_s[t * 2] += d0;
                    small.rhs_s[t * 2 + 1] += d1;
                } else {
                    d_a[t * 2] = d0;
                    d_a[t * 2 + 1] = d1;
                }
                loc_sum_d[0] += d0;
                loc_sum_d[1] += d1;
                loc_sum_raw2[0] += z0 * z0;
                loc_sum_raw2[1] += z1 * z1;
                seg_sum[0] += d0;
                seg_sum[1] += d1;
                loc_g_xx[0][0] += d0 * d0;
                loc_g_xx[0][1] += d0 * d1;
                loc_g_xx[1][1] += d1 * d1;
            }
        }

        // SAFETY: `10 <= INV_K_LUT.len()`.
        let inv_k = unsafe { *INV_K_LUT.get_unchecked(10) };
        let mut seg_mean = [0.0f64; R];
        for j in 0..R {
            seg_mean[j] = seg_sum[j] * inv_k;
            let rb1 = 10.0 * c0_arr[j] + seg_sum[j];
            fast_b1sq[j] += (rb1 * rb1) * inv_k;
            fast_vbal_mean_sub[j] += seg_mean[j];
        }
        for a in 0..R {
            let ma = seg_mean[a];
            for b in a..R {
                fast_b1_gram[a][b] += ma * seg_sum[b];
            }
        }
        fast_bal_s_cnt += 1;

        if is_stayer {
            if HAS_L2 {
                if let Some(uf) = l1l2_uf.as_deref_mut() {
                    if !uf.is_done() {
                        let u1_0 = map_l1[u1_raw[0] as usize];
                        let u2_0 = ml2_ref[u2_raw[0] as usize];
                        uf.union_edge(u1_0 as usize, u2_0 as usize);
                    }
                }
            }
            continue;
        }

        let u1_0 = map_l1[u1_raw[0] as usize];
        u1_id[0] = u1_0;
        node_sink.prefetch_l1(u1_0 as usize);
        for p in 1..h1 {
            let u1p = map_l1[u1_raw[p] as usize];
            u1_id[p] = u1p;
            node_sink.prefetch_l1(u1p as usize);
        }
        if HAS_L2 {
            for q in 0..h2 {
                let u2q = ml2_ref[u2_raw[q] as usize];
                u2_id[q] = u2q;
                node_sink.prefetch_l2(u2q as usize);
            }
        }
        let same_part = if HAS_L2 && h1 == h2 {
            if h1 == 1 {
                u1_mask[0] == u2_mask[0]
            } else if h1 == 2 {
                u1_mask[0] == u2_mask[0] && u1_mask[1] == u2_mask[1]
            } else {
                let mut diff = 0u32;
                for idx in 0..h1 {
                    diff |= u1_mask[idx] ^ u2_mask[idx];
                }
                diff == 0
            }
        } else {
            false
        };

        if !AVX512 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `small.rhs_s.len() >= g_s * 2 >= 20`, `d_a.len() >= 20`.
            unsafe {
                use std::arch::x86_64::*;
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let dptr = d_a.as_ptr();
                if AVX2 {
                    for t in (0..10).step_by(2) {
                        let dst = rhs_ptr.add(t * 2);
                        _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(dptr.add(t * 2))));
                    }
                } else {
                    for t in 0..10 {
                        let dst = rhs_ptr.add(t * 2);
                        _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..10 {
                small.rhs_s[t * 2] += d_a[t * 2];
                small.rhs_s[t * 2 + 1] += d_a[t * 2 + 1];
            }
        }

        let p1_cnt = h1.saturating_sub(1) * h1 / 2;
        let p2_cnt = if HAS_L2 { h2.saturating_sub(1) * h2 / 2 } else { 0 };
        let px_cnt = if HAS_L2 && h1 >= 2 && h2 >= 2 { h1 * h2 } else { 0 };
        raw_pairs += (p1_cnt + p2_cnt + px_cnt) as u64;
        if raw_pairs > task_pair_limit {
            return false;
        }

        if same_part {
            if h1 == 2 && chg1_nz != 0 && (chg1_nz & (chg1_nz - 1)) == 0 {
                let u1a = u1_id[0] as usize;
                let u1b = u1_id[1] as usize;
                let u2a = u2_id[0] as usize;
                let u2b = u2_id[1] as usize;
                if let Some(uf) = l1l2_uf.as_deref_mut() {
                    if !uf.is_done() {
                        uf.union_edge(u1a, u2a);
                        uf.union_edge(u1b, u2b);
                    }
                }
                let split = chg1_nz.trailing_zeros() as usize + 1;
                let m0 = split as f64;
                let m1 = (10 - split) as f64;
                let w_pair = (m0 * m1) * inv_k;
                let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, &seg_mean);
                node_sink.push_node_l1(u1a, w_pair, rhs0, u64::from(u1_mask[0]));
                node_sink.push_node_l1(u1b, w_pair, rhs1, u64::from(u1_mask[1]));
                let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
                pair_sink.push_l1(u1_lo, u1_hi, -w_pair);
                node_sink.push_node_l2(u2a, w_pair, rhs0, u64::from(u1_mask[0]));
                node_sink.push_node_l2(u2b, w_pair, rhs1, u64::from(u1_mask[1]));
                pair_sink.push_l2(u2a, u2b, -w_pair);
                let b1a = pair_sink.l1_bkt(u1a);
                let k1a = (u1a as u64) << 32;
                vec_ensure_cap(b1a, 2);
                // SAFETY: `vec_ensure_cap(b1a, 2)` guaranteed capacity for 2 pushes.
                unsafe {
                    vec_push_unchecked(b1a, (k1a | ((g_l1 + u2a) as u64), w_pair));
                    vec_push_unchecked(b1a, (k1a | ((g_l1 + u2b) as u64), -w_pair));
                }
                let b1b = pair_sink.l1_bkt(u1b);
                let k1b = (u1b as u64) << 32;
                vec_ensure_cap(b1b, 2);
                // SAFETY: `vec_ensure_cap(b1b, 2)` guaranteed capacity for 2 pushes.
                unsafe {
                    vec_push_unchecked(b1b, (k1b | ((g_l1 + u2b) as u64), w_pair));
                    vec_push_unchecked(b1b, (k1b | ((g_l1 + u2a) as u64), -w_pair));
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if AVX512 && R == 2 {
                // SAFETY: `AVX512` enabled by caller and `k == 10`, `R == 2`, `2 <= h1 <= 10`, `bal_id_s == true`.
                unsafe {
                    run_panel_same_part_k10_avx512::<R, S, U>(
                        h1, g_l1, &u1_id, &u1_mask, &u2_id, d_a, &seg_mean, node_sink, pair_sink, &mut l1l2_uf,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if AVX2 && R == 2 {
                // SAFETY: `AVX2` enabled by caller and `k == 10`, `R == 2`, `2 <= h1 <= 10`, `bal_id_s == true`.
                unsafe {
                    run_panel_same_part_k10_avx2::<R, S, U>(
                        h1, g_l1, &u1_id, &u1_mask, &u2_id, d_a, &seg_mean, node_sink, pair_sink, &mut l1l2_uf,
                    );
                }
                continue;
            }
            run_panel_same_part_general::<R, S, U>(
                h1, 10, inv_k, g_l1, true, true, true, true, 0x3FF, &cs_dummy, &u1_id, &u1_mask, &u2_id, d_a, &seg_mean, node_sink, pair_sink,
                &mut l1l2_uf,
            );
            continue;
        }

        let single_1 = h1 == 2 && chg1_nz != 0 && (chg1_nz & (chg1_nz - 1)) == 0;
        let single_2 = h2 == 2 && chg2_nz != 0 && (chg2_nz & (chg2_nz - 1)) == 0;
        if HAS_L2 && single_1 && single_2 {
            let u1a = u1_id[0] as usize;
            let u1b = u1_id[1] as usize;
            let u2a = u2_id[0] as usize;
            let u2b = u2_id[1] as usize;
            if let Some(uf) = l1l2_uf.as_deref_mut() {
                if !uf.is_done() {
                    if (u1_mask[0] & u2_mask[0]) != 0 { uf.union_edge(u1a, u2a); }
                    if (u1_mask[0] & u2_mask[1]) != 0 { uf.union_edge(u1a, u2b); }
                    if (u1_mask[1] & u2_mask[0]) != 0 { uf.union_edge(u1b, u2a); }
                    if (u1_mask[1] & u2_mask[1]) != 0 { uf.union_edge(u1b, u2b); }
                }
            }
            let split1 = chg1_nz.trailing_zeros() as usize + 1;
            let split2 = chg2_nz.trailing_zeros() as usize + 1;
            let w1 = ((split1 as f64) * ((10 - split1) as f64)) * inv_k;
            let w2 = ((split2 as f64) * ((10 - split2) as f64)) * inv_k;
            let (rhs1_0, rhs1_1) = single_split_rhs_k10(split1, d_a, &seg_mean);
            let (rhs2_0, rhs2_1) = single_split_rhs_k10(split2, d_a, &seg_mean);
            node_sink.push_node_l1(u1a, w1, rhs1_0, u64::from(u1_mask[0]));
            node_sink.push_node_l1(u1b, w1, rhs1_1, u64::from(u1_mask[1]));
            let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
            pair_sink.push_l1(u1_lo, u1_hi, -w1);
            node_sink.push_node_l2(u2a, w2, rhs2_0, u64::from(u2_mask[0]));
            node_sink.push_node_l2(u2b, w2, rhs2_1, u64::from(u2_mask[1]));
            let (u2_lo, u2_hi) = if u2a < u2b { (u2a, u2b) } else { (u2b, u2a) };
            pair_sink.push_l2(u2_lo, u2_hi, -w2);
            for p in 0..2 {
                let u1p = u1_id[p] as usize;
                let mk1 = u1_mask[p];
                let mp_inv = f64::from(mk1.count_ones()) * inv_k;
                for q in 0..2 {
                    let u2q = u2_id[q] as usize;
                    let mk2 = u2_mask[q];
                    let co = (mk1 & mk2).count_ones();
                    let val = f64::from(co) - mp_inv * f64::from(mk2.count_ones());
                    if val != 0.0 {
                        pair_sink.push_l1(u1p, g_l1 + u2q, val);
                    }
                }
            }
            continue;
        }
        if (!HAS_L2 || h2 == 1) && single_1 {
            let u1a = u1_id[0] as usize;
            let u1b = u1_id[1] as usize;
            if HAS_L2 {
                if let Some(uf) = l1l2_uf.as_deref_mut() {
                    if !uf.is_done() {
                        let u2_0 = u2_id[0] as usize;
                        uf.union_edge(u1a, u2_0);
                        uf.union_edge(u1b, u2_0);
                    }
                }
            }
            let split = chg1_nz.trailing_zeros() as usize + 1;
            let w_pair = ((split as f64) * ((10 - split) as f64)) * inv_k;
            let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, &seg_mean);
            node_sink.push_node_l1(u1a, w_pair, rhs0, u64::from(u1_mask[0]));
            node_sink.push_node_l1(u1b, w_pair, rhs1, u64::from(u1_mask[1]));
            let (u1_lo, u1_hi) = if u1a < u1b { (u1a, u1b) } else { (u1b, u1a) };
            pair_sink.push_l1(u1_lo, u1_hi, -w_pair);
            continue;
        }
        if HAS_L2 && h1 == 1 && single_2 {
            let u2a = u2_id[0] as usize;
            let u2b = u2_id[1] as usize;
            if let Some(uf) = l1l2_uf.as_deref_mut() {
                if !uf.is_done() {
                    uf.union_edge(u1_0 as usize, u2a);
                    uf.union_edge(u1_0 as usize, u2b);
                }
            }
            let split = chg2_nz.trailing_zeros() as usize + 1;
            let w_pair = ((split as f64) * ((10 - split) as f64)) * inv_k;
            let (rhs0, rhs1) = single_split_rhs_k10(split, d_a, &seg_mean);
            node_sink.push_node_l2(u2a, w_pair, rhs0, u64::from(u2_mask[0]));
            node_sink.push_node_l2(u2b, w_pair, rhs1, u64::from(u2_mask[1]));
            let (u2_lo, u2_hi) = if u2a < u2b { (u2a, u2b) } else { (u2b, u2a) };
            pair_sink.push_l2(u2_lo, u2_hi, -w_pair);
            continue;
        }
        run_panel_diff_part_general::<R, HAS_L2, S, U>(
            h1, h2, 10, chg1_nz, chg2_nz, inv_k, g_l1, true, true, true, true, 0x3FF, &cs_dummy, &u1_id, &u1_mask, &u2_id, &u2_mask, d_a,
            &seg_mean, node_sink, pair_sink, &mut l1l2_uf,
        );
    }

    if R == 2 && AVX512 {
        let mut sum_d_add = [0.0f64; 2];
        let mut r2_add = [0.0f64; 2];
        let mut gd_add = [0.0f64; 2];
        let mut g01_add = 0.0f64;
        // SAFETY: `R == 2`, `AVX512` matches `K10Avx512Acc` impl, stack arrays have len 2.
        let flushed = unsafe {
            k10_acc.flush(
                small.rhs_s.as_mut_ptr(),
                sum_d_add.as_mut_ptr(),
                r2_add.as_mut_ptr(),
                gd_add.as_mut_ptr(),
                &mut g01_add,
            )
        };
        if flushed {
            loc_sum_d[0] += sum_d_add[0];
            loc_sum_d[1] += sum_d_add[1];
            loc_sum_raw2[0] += r2_add[0];
            loc_sum_raw2[1] += r2_add[1];
            loc_g_xx[0][0] += gd_add[0];
            loc_g_xx[1][1] += gd_add[1];
            loc_g_xx[0][1] += g01_add;
        }
    }
    for j in 0..R {
        loc_b1sq[j] += fast_b1sq[j];
        vbal_mean_sub[j] += fast_vbal_mean_sub[j];
        for b in j..R {
            loc_b1_gram[j][b] += fast_b1_gram[j][b];
        }
    }
    loc_bal_s_cnt += fast_bal_s_cnt;

    if vbal_mean_sub.iter().any(|&v| v != 0.0) {
        for a in 0..g_s {
            let dst = &mut small.rhs_s[a * R..(a + 1) * R];
            for j in 0..R {
                dst[j] -= vbal_mean_sub[j];
            }
        }
    }
    for j in 0..R {
        small.sum_d[j] += loc_sum_d[j];
        small.sum_d2[j] += loc_g_xx[j][j];
        small.sum_raw2[j] += loc_sum_raw2[j];
        small.b1sq[j] += loc_b1sq[j];
        for b in j..R {
            small.g_xx[j * R + b] += loc_g_xx[j][b];
            small.b1_gram[j * R + b] += loc_b1_gram[j][b];
        }
    }
    small.bal_s_cnt += loc_bal_s_cnt;
    small.raw_pairs += raw_pairs;
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_node_bkts_avx2<const R: usize, M: MaskWord>(
    all_node_bkts: &[Vec<Vec<NodeUpd<R, M>>>],
    bk: usize,
    row0: usize,
    g_s: usize,
    diag_bk: &mut [f64],
    rhs_bk: &mut [f64],
    bal_cnt_bk: &mut [u32],
) {
    for tb in all_node_bkts {
        for upd in &tb[bk] {
            let loc = (upd.u as usize) - row0;
            diag_bk[loc] += upd.diag;
            let r_off = loc * R;
            for j in 0..R {
                rhs_bk[r_off + j] += upd.rhs[j];
            }
            let m = upd.bal_yr_mask.to_u64();
            if m != 0 {
                let b_off = loc * g_s;
                if g_s <= 16 {
                    // SAFETY: caller verified AVX2 and `b_off + g_s <= bal_cnt_bk.len()`.
                    unsafe { add_bal_mask_u32_inline(bal_cnt_bk.as_mut_ptr().add(b_off), g_s, m as u32) };
                } else {
                    add_bal_mask_u32(&mut bal_cnt_bk[b_off..b_off + g_s], g_s, m, true);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_node_bkts_packed64_avx2<const R: usize, M: MaskWord>(
    all_node_bkts: &[Vec<Vec<NodeUpd<R, M>>>],
    bk: usize,
    row0: usize,
    nodes_bk: &mut [PanelNode64],
) {
    for tb in all_node_bkts {
        for upd in &tb[bk] {
            let loc = (upd.u as usize) - row0;
            let n = &mut nodes_bk[loc];
            n.diag += upd.diag;
            n.rhs[0] += upd.rhs[0];
            if R >= 2 {
                n.rhs[1] += upd.rhs[1];
            }
            let m = upd.bal_yr_mask.to_u64();
            if m != 0 {
                debug_assert_eq!(n.bal_cnt.as_ptr() as usize & 31, 0);
                // SAFETY: caller verified AVX2 and `n.bal_cnt` is 32-byte aligned inside `PanelNode64`.
                unsafe { add_bal_mask_u16_avx2(n.bal_cnt.as_mut_ptr(), m as u16) };
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_panel_pass_par<const R: usize, M: MaskWord + Send + Sync>(
    tb: &[usize],
    nt: usize,
    bkt: BktLayout,
    task_pair_limit: u64,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    g_l1: usize,
    g_l2: usize,
    raw_cnt_l: &[u32],
    pool: &Pool,
) -> Result<Option<PanelPassOut>, RfError> {
    let has_l2 = fu_l2.is_some();
    let l2_is_small = g_l2 <= g_l1;
    let (n_small_uf, n_big_uf) = if l2_is_small { (g_l2, g_l1) } else { (g_l1, g_l2) };
    let need_par_uf = has_l2 && g_l1 > 1 && g_l2 > 1;
    let uf_first: Vec<AtomicU32> = if need_par_uf {
        (0..n_big_uf).map(|_| AtomicU32::new(u32::MAX)).collect()
    } else {
        Vec::new()
    };
    let uf_done = AtomicBool::new(false);
    type TaskOut<const R: usize, M> = (
        SmallAcc,
        Vec<Vec<NodeUpd<R, M>>>,
        Vec<Vec<(u64, f64)>>,
        Vec<Vec<(u64, f64)>>,
        Option<L2NodeAcc>,
        Option<L2PairAcc>,
        Vec<u32>,
    );
    let nb_pairs = bkt.pair_bkts_len();
    let bkt_ref = &bkt;
    let parts: Vec<Result<TaskOut<R, M>, RfError>> = par::par_map_strided(pool, nt, |t| {
        let segs_t = tb[t + 1] - tb[t];
        let pair_cap = (segs_t.saturating_mul(6) / nb_pairs.max(1)).clamp(16, 4096);
        let node_cap = (segs_t.saturating_mul(2) / bkt_ref.node_bkts_len().max(1)).clamp(16, 4096);
        let mut node_sink = BktNodeSink::<R, M>::new(bkt_ref, node_cap, g_s);
        let mut pair_bkts: Vec<Vec<(u64, f64)>> = (0..nb_pairs).map(|_| Vec::with_capacity(pair_cap)).collect();
        let mut l2_pairs = if bkt_ref.direct_l2_pairs {
            Some(L2PairAcc::new(bkt_ref.g_l2))
        } else {
            None
        };
        let mut pair_sink = PanelPairSink::new(&mut pair_bkts, l2_pairs.as_mut(), bkt_ref);
        let mut loc_small = SmallAcc::new(R, g_s);
        let mut uf_loc = if need_par_uf {
            Some(ParL1L2Uf {
                first: &uf_first,
                done: &uf_done,
                parent: (0..n_small_uf as u32).collect(),
                comps: n_small_uf,
                l2_is_small,
                early_exit: true,
            })
        } else {
            None
        };
        let ok = if has_l2 {
            run_panel_task_r::<R, true, BktNodeSink<R, M>, ParL1L2Uf<'_>>(
                tb[t]..tb[t + 1],
                seg_off,
                seg_cnt,
                alive,
                fu_s,
                fu_l1,
                fu_l2,
                map_s,
                map_l1,
                map_l2,
                model,
                c0_arr,
                g_s,
                g_l1,
                task_pair_limit,
                &mut loc_small,
                &mut node_sink,
                &mut pair_sink,
                uf_loc.as_mut(),
            )
        } else {
            run_panel_task_r::<R, false, BktNodeSink<R, M>, ParL1L2Uf<'_>>(
                tb[t]..tb[t + 1],
                seg_off,
                seg_cnt,
                alive,
                fu_s,
                fu_l1,
                fu_l2,
                map_s,
                map_l1,
                map_l2,
                model,
                c0_arr,
                g_s,
                g_l1,
                task_pair_limit,
                &mut loc_small,
                &mut node_sink,
                &mut pair_sink,
                None,
            )
        };
        if !ok {
            return Err(RfError::Internal("panel_pair_limit".into()));
        }
        let uf_parent = uf_loc.map_or_else(Vec::new, |u| {
            if uf_done.load(Ordering::Relaxed) { Vec::new() } else { u.parent }
        });
        Ok((
            loc_small,
            node_sink.node_bkts,
            pair_bkts,
            node_sink.unbal_ls_bkts,
            node_sink.l2_acc,
            l2_pairs,
            uf_parent,
        ))
    });
    let mut ok_parts = Vec::with_capacity(nt);
    for p in parts {
        match p {
            Ok(v) => ok_parts.push(v),
            Err(RfError::Internal(msg)) if msg == "panel_pair_limit" => return Ok(None),
            Err(e) => return Err(e),
        }
    }
    let mut it = ok_parts.into_iter();
    let (mut tot_small, nb0, pb0, ub0, l2n0, l2p0, up0) = it.next().expect("nt >= 1");
    let mut all_node_bkts = Vec::with_capacity(nt);
    let mut all_pair_bkts = Vec::with_capacity(nt);
    let mut all_unbal_ls_bkts = Vec::with_capacity(nt);
    let mut all_l2_nodes = Vec::with_capacity(nt);
    let mut l2_pair_accs = Vec::with_capacity(nt);
    let mut all_uf_parents = Vec::with_capacity(nt);
    all_node_bkts.push(nb0);
    all_pair_bkts.push(pb0);
    all_unbal_ls_bkts.push(ub0);
    if let Some(a) = l2n0 {
        all_l2_nodes.push(a);
    }
    if let Some(a) = l2p0 {
        l2_pair_accs.push(a);
    }
    all_uf_parents.push(up0);
    for (loc_small, nb, pb, ub, l2n, l2p, up) in it {
        loc_small.fold_into(&mut tot_small, R);
        all_node_bkts.push(nb);
        all_pair_bkts.push(pb);
        all_unbal_ls_bkts.push(ub);
        if let Some(a) = l2n {
            all_l2_nodes.push(a);
        }
        if let Some(a) = l2p {
            l2_pair_accs.push(a);
        }
        all_uf_parents.push(up);
    }

    if tot_small.raw_pairs > 2_000_000 {
        return Ok(None);
    }

    // 5a. Parallel node reduction per bucket in deterministic task order.
    let nodes = reduce_bkt_panel_nodes::<R, M>(
        &bkt,
        &all_node_bkts,
        &all_unbal_ls_bkts,
        &all_l2_nodes,
        g_s,
        g_l1,
        g_l2,
        raw_cnt_l,
        pool,
    )?;
    drop(all_node_bkts);
    drop(all_unbal_ls_bkts);
    drop(all_l2_nodes);
    let comp_l1_l2 = if !has_l2 {
        None
    } else if g_l1 <= 1 || g_l2 <= 1 || uf_done.load(Ordering::Acquire) {
        Some(1u64)
    } else {
        let mut merged: Vec<u32> = (0..n_small_uf as u32).collect();
        let mut comps = n_small_uf;
        let mut hit_one = false;
        'merge_uf: for p_vec in all_uf_parents {
            if p_vec.is_empty() {
                hit_one = true;
                break;
            }
            for (v, &p) in p_vec.iter().enumerate() {
                let vu = v as u32;
                if p != vu && uf_union_stop(&mut merged, vu, p, &mut comps, 1) {
                    hit_one = true;
                    break 'merge_uf;
                }
            }
        }
        Some(if hit_one { 1 } else { comps as u64 })
    };

    Ok(Some(PanelPassOut {
        tot_small,
        nodes,
        all_pair_bkts,
        l2_pair_accs,
        bkt,
        comp_l1_l2,
    }))
}

#[allow(clippy::too_many_arguments)]
fn reduce_bkt_panel_nodes<const R: usize, M: MaskWord>(
    bkt: &BktLayout,
    all_node_bkts: &[Vec<Vec<NodeUpd<R, M>>>],
    all_unbal_ls_bkts: &[Vec<Vec<(u64, f64)>>],
    all_l2_nodes: &[L2NodeAcc],
    g_s: usize,
    g_l1: usize,
    g_l2: usize,
    raw_cnt_l: &[u32],
    pool: &Pool,
) -> Result<NodesOut, RfError> {
    let has_avx2 = par::has_avx2_fma();
    let nb_tot = bkt.n_bkt_tot();
    let nl_raw = g_l1 + g_l2;
    let has_unbal_l2 = bkt.direct_l2_nodes && all_l2_nodes.iter().any(|a| a.unbal_s_ls.is_some());
    let max_p64_raw = if g_s >= 2 {
        (u16::MAX as u32).saturating_mul((g_s as u32) / 2).max(u16::MAX as u32)
    } else {
        u16::MAX as u32
    };
    let use_packed64 = R == 2 && g_s <= 16 && nl_raw > 0 && raw_cnt_l[..nl_raw].iter().all(|&c| c <= max_p64_raw);
    let need_sat_check = use_packed64 && raw_cnt_l[..nl_raw].iter().any(|&c| c >= u16::MAX as u32);
    let packed_out = if use_packed64 {
        let raw_u = par::take_f64_uninit(nl_raw * 8 + 8)?;
        // SAFETY: all `0..nl_raw` `PanelNode64` slots are zero-initialized in parallel per bucket before reading.
        let mut raw = unsafe { par::assume_init(raw_u) };
        let base_addr = raw.as_mut_ptr() as usize;
        let ptr_off = (64 - (base_addr & 63)) & 63;
        debug_assert_eq!((base_addr + ptr_off) & 63, 0);
        let (unbal_bkts, nr_keep, nr_keep_l1, saturated) = {
            let nodes_p = SyncMutPtr((base_addr + ptr_off) as *mut PanelNode64);
            let reduce_bkt_p64 = |bk: usize| -> (Option<Vec<f64>>, usize, usize, bool) {
                let _ = &nodes_p;
                let row0 = bkt.bkt_bounds[bk];
                let nr = bkt.bkt_bounds[bk + 1] - row0;
                // SAFETY: `bk` owns disjoint slice `[row0..row0 + nr]` within aligned `(base_addr + ptr_off)..`.
                let nodes_bk = unsafe { std::slice::from_raw_parts_mut(nodes_p.0.add(row0), nr) };
                // SAFETY: `PanelNode64` is all-zeros-valid POD covering `0..nr`.
                unsafe { std::ptr::write_bytes(nodes_bk.as_mut_ptr(), 0, nr) };
                let unbal_s_ls = if bk >= bkt.n_bkt_l1 && bkt.direct_l2_nodes {
                    let l2_r0 = row0 - g_l1;
                    let l2_r1 = l2_r0 + nr;
                    let mut uls = if has_unbal_l2 { Some(vec![0.0f64; nr * g_s]) } else { None };
                    for acc in all_l2_nodes {
                        for (loc, n) in nodes_bk.iter_mut().enumerate() {
                            let l2_i = l2_r0 + loc;
                            n.diag += acc.diag[l2_i];
                            n.rhs[0] += acc.rhs[l2_i * R];
                            n.rhs[1] += acc.rhs[l2_i * R + 1];
                            let b_src = &acc.bal_cnt[l2_i * g_s..(l2_i + 1) * g_s];
                            for (a, &c) in b_src.iter().enumerate() {
                                let cu = c.min(u32::from(u16::MAX)) as u16;
                                n.bal_cnt[a] = n.bal_cnt[a].saturating_add(cu);
                            }
                        }
                        if let (Some(dst_u), Some(src_u)) = (uls.as_deref_mut(), acc.unbal_s_ls.as_deref()) {
                            for (d, &s) in dst_u.iter_mut().zip(&src_u[l2_r0 * g_s..l2_r1 * g_s]) {
                                *d += s;
                            }
                        }
                    }
                    uls
                } else {
                    let has_unbal = all_unbal_ls_bkts.iter().any(|tb| !tb[bk].is_empty());
                    let mut uls = if has_unbal { Some(vec![0.0f64; nr * g_s]) } else { None };
                    #[cfg(target_arch = "x86_64")]
                    if has_avx2 {
                        // SAFETY: `has_avx2` verified AVX2 support and `nodes_bk` is 64-byte aligned.
                        unsafe {
                            reduce_node_bkts_packed64_avx2(all_node_bkts, bk, row0, nodes_bk);
                        }
                    } else {
                        for tb in all_node_bkts {
                            for upd in &tb[bk] {
                                let loc = (upd.u as usize) - row0;
                                let n = &mut nodes_bk[loc];
                                n.diag += upd.diag;
                                n.rhs[0] += upd.rhs[0];
                                n.rhs[1] += upd.rhs[1];
                                let m = upd.bal_yr_mask.to_u64();
                                if m != 0 {
                                    add_bal_mask_u16(&mut n.bal_cnt, g_s, m, false);
                                }
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for tb in all_node_bkts {
                        for upd in &tb[bk] {
                            let loc = (upd.u as usize) - row0;
                            let n = &mut nodes_bk[loc];
                            n.diag += upd.diag;
                            n.rhs[0] += upd.rhs[0];
                            n.rhs[1] += upd.rhs[1];
                            let m = upd.bal_yr_mask.to_u64();
                            if m != 0 {
                                add_bal_mask_u16(&mut n.bal_cnt, g_s, m, false);
                            }
                        }
                    }
                    if let Some(ref mut uls_dst) = uls {
                        for tb in all_unbal_ls_bkts {
                            for &(key, val) in &tb[bk] {
                                let loc = ((key >> 8) as usize) - row0;
                                uls_dst[loc * g_s + ((key & 0xff) as usize)] += val;
                            }
                        }
                    }
                    uls
                };
                let mut nk = 0usize;
                let mut nk1 = 0usize;
                let mut bkt_sat = false;
                for (loc, n) in nodes_bk.iter().enumerate() {
                    let g = row0 + loc;
                    let rc = raw_cnt_l[g];
                    if need_sat_check && rc >= u16::MAX as u32 && n.bal_cnt[..g_s].iter().any(|&v| v == u16::MAX) {
                        bkt_sat = true;
                    }
                    if rc > 0 && n.diag > REDUNDANT * f64::from(rc) {
                        nk += 1;
                        if g < g_l1 {
                            nk1 += 1;
                        }
                    }
                }
                (unbal_s_ls, nk, nk1, bkt_sat)
            };
            let parts_bkt: Vec<(Option<Vec<f64>>, usize, usize, bool)> = par::par_map_strided(pool, nb_tot, reduce_bkt_p64);
            let mut ub = Vec::with_capacity(nb_tot);
            let mut nk = Vec::with_capacity(nb_tot);
            let mut nk1 = Vec::with_capacity(nb_tot);
            let mut any_sat = false;
            for (u, k_tot, k_1, b_sat) in parts_bkt {
                ub.push(u);
                nk.push(k_tot);
                nk1.push(k_1);
                any_sat |= b_sat;
            }
            (ub, nk, nk1, any_sat)
        };
        if saturated {
            par::recycle_f64(raw);
            None
        } else {
            Some(NodesOut::Packed64 {
                raw,
                ptr_off,
                len: nl_raw,
                unbal_bkts,
                l2_nodes: None,
                nr_keep,
                nr_keep_l1,
            })
        }
    } else {
        None
    };
    Ok(if let Some(p64) = packed_out {
        p64
    } else {
        let reduce_bkt = |bk: usize| -> BktNodes {
            let row0 = bkt.bkt_bounds[bk];
            let row1 = bkt.bkt_bounds[bk + 1];
            let nr = row1 - row0;
            let mut diag_bk = vec![0.0f64; nr];
            let mut rhs_bk = vec![0.0f64; nr * R];
            let mut bal_cnt_bk = vec![0u32; nr * g_s];
            let unbal_s_ls = if bk >= bkt.n_bkt_l1 && bkt.direct_l2_nodes {
                let l2_r0 = row0 - g_l1;
                let l2_r1 = row1 - g_l1;
                let mut uls = if has_unbal_l2 { Some(vec![0.0f64; nr * g_s]) } else { None };
                for acc in all_l2_nodes {
                    for (d, &s) in diag_bk.iter_mut().zip(&acc.diag[l2_r0..l2_r1]) {
                        *d += s;
                    }
                    for (d, &s) in rhs_bk.iter_mut().zip(&acc.rhs[l2_r0 * R..l2_r1 * R]) {
                        *d += s;
                    }
                    for (d, &s) in bal_cnt_bk.iter_mut().zip(&acc.bal_cnt[l2_r0 * g_s..l2_r1 * g_s]) {
                        *d += s;
                    }
                    if let (Some(dst_u), Some(src_u)) = (uls.as_deref_mut(), acc.unbal_s_ls.as_deref()) {
                        for (d, &s) in dst_u.iter_mut().zip(&src_u[l2_r0 * g_s..l2_r1 * g_s]) {
                            *d += s;
                        }
                    }
                }
                uls
            } else {
                let has_unbal = all_unbal_ls_bkts.iter().any(|tb| !tb[bk].is_empty());
                let mut uls = if has_unbal { Some(vec![0.0f64; nr * g_s]) } else { None };
                #[cfg(target_arch = "x86_64")]
                if has_avx2 {
                    // SAFETY: `has_avx2` verified AVX2 support and slices cover bucket `bk`.
                    unsafe {
                        reduce_node_bkts_avx2(all_node_bkts, bk, row0, g_s, &mut diag_bk, &mut rhs_bk, &mut bal_cnt_bk);
                    }
                } else {
                    for tb in all_node_bkts {
                        for upd in &tb[bk] {
                            let loc = (upd.u as usize) - row0;
                            diag_bk[loc] += upd.diag;
                            let r_off = loc * R;
                            for j in 0..R {
                                rhs_bk[r_off + j] += upd.rhs[j];
                            }
                            let m = upd.bal_yr_mask.to_u64();
                            if m != 0 {
                                let b_off = loc * g_s;
                                add_bal_mask_u32(&mut bal_cnt_bk[b_off..b_off + g_s], g_s, m, false);
                            }
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for tb in all_node_bkts {
                    for upd in &tb[bk] {
                        let loc = (upd.u as usize) - row0;
                        diag_bk[loc] += upd.diag;
                        let r_off = loc * R;
                        for j in 0..R {
                            rhs_bk[r_off + j] += upd.rhs[j];
                        }
                        let m = upd.bal_yr_mask.to_u64();
                        if m != 0 {
                            let b_off = loc * g_s;
                            add_bal_mask_u32(&mut bal_cnt_bk[b_off..b_off + g_s], g_s, m, has_avx2);
                        }
                    }
                }
                if let Some(ref mut uls_dst) = uls {
                    for tb in all_unbal_ls_bkts {
                        for &(key, val) in &tb[bk] {
                            let loc = ((key >> 8) as usize) - row0;
                            uls_dst[loc * g_s + ((key & 0xff) as usize)] += val;
                        }
                    }
                }
                uls
            };
            let mut nr_keep = 0usize;
            let mut nr_keep_l1 = 0usize;
            for (loc, &d) in diag_bk.iter().enumerate() {
                let g = row0 + loc;
                let rc = raw_cnt_l[g];
                if rc > 0 && d > REDUNDANT * f64::from(rc) {
                    nr_keep += 1;
                    if g < g_l1 {
                        nr_keep_l1 += 1;
                    }
                }
            }
            BktNodes {
                diag_bk,
                rhs_bk,
                bal_cnt_bk,
                unbal_s_ls,
                nr_keep,
                nr_keep_l1,
            }
        };
        let bkt_nodes: Vec<BktNodes> = par::par_map_strided(pool, nb_tot, reduce_bkt);
        NodesOut::Bkts(bkt_nodes)
    })
}

#[allow(clippy::too_many_arguments)]
fn run_panel_pass<const R: usize>(
    n_seg0_tot: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64],
    g_s: usize,
    g_l1: usize,
    g_l2: usize,
    raw_cnt_l: &[u32],
    pool: &Pool,
) -> Result<Option<PanelPassOut>, RfError> {
    let has_l2 = fu_l2.is_some();
    let mut c0_arr = [0.0f64; R];
    c0_arr.copy_from_slice(&c0[..R]);

    let nt = n_seg0_tot.div_ceil(6_250).clamp(1, 16);
    let mut tb = Vec::with_capacity(nt + 1);
    for t in 0..=nt {
        tb.push((t * n_seg0_tot) / nt);
    }
    let bkt = BktLayout::new(g_l1, g_l2, has_l2);
    let task_pair_limit = 2_000_000u64;

    if nt == 1 || pool.threads() <= 1 {
        let nb_pairs = bkt.pair_bkts_len();
        let pair_cap = (n_seg0_tot.saturating_mul(6) / nb_pairs.max(1)).clamp(16, 16_384);
        let nl_nodes = if bkt.direct_l2_nodes { bkt.g_l1 } else { bkt.g_l1 + bkt.g_l2 };
        let max_p64_raw = if g_s >= 2 {
            (u16::MAX as u32).saturating_mul((g_s as u32) / 2).max(u16::MAX as u32)
        } else {
            u16::MAX as u32
        };
        let use_packed64 = R == 2 && g_s <= 16 && nl_nodes > 0 && raw_cnt_l[..nl_nodes].iter().all(|&c| c <= max_p64_raw);
        let need_sat_check = use_packed64 && raw_cnt_l[..nl_nodes].iter().any(|&c| c >= u16::MAX as u32);
        let mut pair_bkts: Vec<Vec<(u64, f64)>> = (0..nb_pairs).map(|_| Vec::with_capacity(pair_cap)).collect();
        let mut tot_l2_pairs = if bkt.direct_l2_pairs { Some(L2PairAcc::new(g_l2)) } else { None };
        let mut loc_l2_pairs = if nt > 1 && bkt.direct_l2_pairs {
            Some(L2PairAcc::new(g_l2))
        } else {
            None
        };
        let mut tot_small = SmallAcc::new(R, g_s);
        let mut l1l2_uf = if has_l2 && g_l1 > 1 && g_l2 > 1 {
            Some(L1L2Uf::new(g_l1, g_l2))
        } else {
            None
        };
        if use_packed64 {
            let mut raw = par::take_f64_zeroed(nl_nodes * 8 + 8, pool)?;
            let base_addr = raw.as_mut_ptr() as usize;
            let ptr_off = (64 - (base_addr & 63)) & 63;
            debug_assert_eq!((base_addr + ptr_off) & 63, 0);
            let mut tot_l2_nodes = if nt > 1 && bkt.direct_l2_nodes {
                Some(L2NodeAcc::new(g_l2, R, g_s, par::has_avx2_fma()))
            } else {
                None
            };
            let (ok_all, unbal_bkts, l2_single) = {
                // SAFETY: `raw` has `(nl_nodes + 1) * 64` zero-initialized bytes with `ptr_off <= 56`.
                let nodes_sl = unsafe { std::slice::from_raw_parts_mut((base_addr + ptr_off) as *mut PanelNode64, nl_nodes) };
                let mut node_sink = PanelNode64Sink::new(nodes_sl, &bkt, R, g_s, true);
                let mut ok_all = true;
                for t in 0..nt {
                    if nt > 1 {
                        if let Some(l2) = node_sink.l2_acc.as_mut() {
                            l2.reset();
                        }
                        if let Some(lp) = loc_l2_pairs.as_mut() {
                            lp.vals.fill(0.0);
                        }
                    }
                    let mut pair_sink = PanelPairSink::new(
                        &mut pair_bkts,
                        if nt == 1 { tot_l2_pairs.as_mut() } else { loc_l2_pairs.as_mut() },
                        &bkt,
                    );
                    let mut loc_small = SmallAcc::new(R, g_s);
                    let ok = if has_l2 {
                        run_panel_task_r::<R, true, PanelNode64Sink<'_>, L1L2Uf>(
                            tb[t]..tb[t + 1],
                            seg_off,
                            seg_cnt,
                            alive,
                            fu_s,
                            fu_l1,
                            fu_l2,
                            map_s,
                            map_l1,
                            map_l2,
                            model,
                            &c0_arr,
                            g_s,
                            g_l1,
                            task_pair_limit,
                            &mut loc_small,
                            &mut node_sink,
                            &mut pair_sink,
                            l1l2_uf.as_mut(),
                        )
                    } else {
                        run_panel_task_r::<R, false, PanelNode64Sink<'_>, L1L2Uf>(
                            tb[t]..tb[t + 1],
                            seg_off,
                            seg_cnt,
                            alive,
                            fu_s,
                            fu_l1,
                            fu_l2,
                            map_s,
                            map_l1,
                            map_l2,
                            model,
                            &c0_arr,
                            g_s,
                            g_l1,
                            task_pair_limit,
                            &mut loc_small,
                            &mut node_sink,
                            &mut pair_sink,
                            None,
                        )
                    };
                    if !ok {
                        ok_all = false;
                        break;
                    }
                    if t == 0 {
                        tot_small = loc_small;
                    } else {
                        loc_small.fold_into(&mut tot_small, R);
                    }
                    if nt > 1 {
                        if let (Some(tot), Some(loc)) = (tot_l2_nodes.as_mut(), node_sink.l2_acc.as_ref()) {
                            tot.fold_from(loc);
                        }
                        if let (Some(tot), Some(loc)) = (tot_l2_pairs.as_mut(), loc_l2_pairs.as_ref()) {
                            tot.fold_from(loc);
                        }
                    }
                }
                (ok_all, node_sink.unbal_bkts, node_sink.l2_acc.take())
            };
            if !ok_all || tot_small.raw_pairs > 2_000_000 {
                par::recycle_f64(raw);
                return Ok(None);
            }
            let saturated = need_sat_check && {
                // SAFETY: same aligned slice covering `0..nl_nodes`, immutable borrow only.
                let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + ptr_off) as *const PanelNode64, nl_nodes) };
                (0..nl_nodes).any(|g| raw_cnt_l[g] >= u16::MAX as u32 && nodes_sl[g].bal_cnt[..g_s].iter().any(|&v| v == u16::MAX))
            };
            if !saturated {
                let l2_nodes = if nt > 1 { tot_l2_nodes } else { l2_single };
                // SAFETY: same aligned slice covering `0..nl_nodes`, immutable borrow only.
                let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + ptr_off) as *const PanelNode64, nl_nodes) };
                let nb_tot = bkt.n_bkt_tot();
                let mut nr_keep = Vec::with_capacity(nb_tot);
                let mut nr_keep_l1 = Vec::with_capacity(nb_tot);
                for bk in 0..nb_tot {
                    let row0 = bkt.bkt_bounds[bk];
                    let row1 = bkt.bkt_bounds[bk + 1];
                    let mut nk = 0usize;
                    let mut nk1 = 0usize;
                    if bk >= bkt.n_bkt_l1 {
                        if let Some(ref l2) = l2_nodes {
                            for g in row0..row1 {
                                let rc = raw_cnt_l[g];
                                if rc > 0 && l2.diag[g - g_l1] > REDUNDANT * f64::from(rc) {
                                    nk += 1;
                                }
                            }
                            nr_keep.push(nk);
                            nr_keep_l1.push(0);
                            continue;
                        }
                    }
                    for g in row0..row1 {
                        let rc = raw_cnt_l[g];
                        if rc > 0 && nodes_sl[g].diag > REDUNDANT * f64::from(rc) {
                            nk += 1;
                            if g < g_l1 {
                                nk1 += 1;
                            }
                        }
                    }
                    nr_keep.push(nk);
                    nr_keep_l1.push(nk1);
                }
                let comp_l1_l2 = if has_l2 {
                    Some(l1l2_uf.map_or(1, |u| u.comps as u64))
                } else {
                    None
                };
                return Ok(Some(PanelPassOut {
                    tot_small,
                    nodes: NodesOut::Packed64 {
                        raw,
                        ptr_off,
                        len: nl_nodes,
                        unbal_bkts,
                        l2_nodes,
                        nr_keep,
                        nr_keep_l1,
                    },
                    all_pair_bkts: vec![pair_bkts],
                    l2_pair_accs: tot_l2_pairs.into_iter().collect(),
                    bkt,
                    comp_l1_l2,
                }));
            }
            par::recycle_f64(raw);
            for b in &mut pair_bkts {
                b.clear();
            }
            if let Some(ref mut lp) = tot_l2_pairs {
                lp.vals.fill(0.0);
            }
            if let Some(ref mut lp) = loc_l2_pairs {
                lp.vals.fill(0.0);
            }
            if l1l2_uf.is_some() {
                l1l2_uf = Some(L1L2Uf::new(g_l1, g_l2));
            }
        }

        let mut node_sink = DirectNodeSink::new(&bkt, R, g_s, true);
        let mut tot_l2_nodes = if nt > 1 && bkt.direct_l2_nodes {
            Some(L2NodeAcc::new(g_l2, R, g_s, par::has_avx2_fma()))
        } else {
            None
        };
        {
            for t in 0..nt {
                if nt > 1 {
                    if let Some(l2) = node_sink.l2_acc.as_mut() {
                        l2.reset();
                    }
                    if let Some(lp) = loc_l2_pairs.as_mut() {
                        lp.vals.fill(0.0);
                    }
                }
                let mut pair_sink = PanelPairSink::new(
                    &mut pair_bkts,
                    if nt == 1 { tot_l2_pairs.as_mut() } else { loc_l2_pairs.as_mut() },
                    &bkt,
                );
                let mut loc_small = SmallAcc::new(R, g_s);
                let ok = if has_l2 {
                    run_panel_task_r::<R, true, DirectNodeSink, L1L2Uf>(
                        tb[t]..tb[t + 1],
                        seg_off,
                        seg_cnt,
                        alive,
                        fu_s,
                        fu_l1,
                        fu_l2,
                        map_s,
                        map_l1,
                        map_l2,
                        model,
                        &c0_arr,
                        g_s,
                        g_l1,
                        task_pair_limit,
                        &mut loc_small,
                        &mut node_sink,
                        &mut pair_sink,
                        l1l2_uf.as_mut(),
                    )
                } else {
                    run_panel_task_r::<R, false, DirectNodeSink, L1L2Uf>(
                        tb[t]..tb[t + 1],
                        seg_off,
                        seg_cnt,
                        alive,
                        fu_s,
                        fu_l1,
                        fu_l2,
                        map_s,
                        map_l1,
                        map_l2,
                        model,
                        &c0_arr,
                        g_s,
                        g_l1,
                        task_pair_limit,
                        &mut loc_small,
                        &mut node_sink,
                        &mut pair_sink,
                        None,
                    )
                };
                if !ok {
                    return Ok(None);
                }
                if t == 0 {
                    tot_small = loc_small;
                } else {
                    loc_small.fold_into(&mut tot_small, R);
                }
                if nt > 1 {
                    if let (Some(tot), Some(loc)) = (tot_l2_nodes.as_mut(), node_sink.l2_acc.as_ref()) {
                        tot.fold_from(loc);
                    }
                    if let (Some(tot), Some(loc)) = (tot_l2_pairs.as_mut(), loc_l2_pairs.as_ref()) {
                        tot.fold_from(loc);
                    }
                }
            }
        }
        let l2_nodes = if nt > 1 { tot_l2_nodes } else { node_sink.l2_acc.take() };
        if tot_small.raw_pairs > 2_000_000 {
            return Ok(None);
        }
        let nb_tot = bkt.n_bkt_tot();
        let mut nr_keep = Vec::with_capacity(nb_tot);
        let mut nr_keep_l1 = Vec::with_capacity(nb_tot);
        for bk in 0..nb_tot {
            let row0 = bkt.bkt_bounds[bk];
            let row1 = bkt.bkt_bounds[bk + 1];
            let mut nk = 0usize;
            let mut nk1 = 0usize;
            if bk >= bkt.n_bkt_l1 {
                if let Some(ref l2) = l2_nodes {
                    for g in row0..row1 {
                        let rc = raw_cnt_l[g];
                        if rc > 0 && l2.diag[g - g_l1] > REDUNDANT * f64::from(rc) {
                            nk += 1;
                        }
                    }
                    nr_keep.push(nk);
                    nr_keep_l1.push(0);
                    continue;
                }
            }
            for g in row0..row1 {
                let rc = raw_cnt_l[g];
                if rc > 0 && node_sink.diag[g] > REDUNDANT * f64::from(rc) {
                    nk += 1;
                    if g < g_l1 {
                        nk1 += 1;
                    }
                }
            }
            nr_keep.push(nk);
            nr_keep_l1.push(nk1);
        }
        let comp_l1_l2 = if has_l2 {
            Some(l1l2_uf.map_or(1, |u| u.comps as u64))
        } else {
            None
        };
        return Ok(Some(PanelPassOut {
            tot_small,
            nodes: NodesOut::Direct {
                diag: node_sink.diag,
                rhs: node_sink.rhs,
                bal_cnt: node_sink.bal_cnt,
                unbal_bkts: node_sink.unbal_bkts,
                l2_nodes,
                nr_keep,
                nr_keep_l1,
            },
            all_pair_bkts: vec![pair_bkts],
            l2_pair_accs: tot_l2_pairs.into_iter().collect(),
            bkt,
            comp_l1_l2,
        }));
    }

    if g_s <= 32 {
        run_panel_pass_par::<R, u32>(
            &tb,
            nt,
            bkt,
            task_pair_limit,
            seg_off,
            seg_cnt,
            alive,
            fu_s,
            fu_l1,
            fu_l2,
            map_s,
            map_l1,
            map_l2,
            model,
            &c0_arr,
            g_s,
            g_l1,
            g_l2,
            raw_cnt_l,
            pool,
        )
    } else {
        run_panel_pass_par::<R, u64>(
            &tb,
            nt,
            bkt,
            task_pair_limit,
            seg_off,
            seg_cnt,
            alive,
            fu_s,
            fu_l1,
            fu_l2,
            map_s,
            map_l1,
            map_l2,
            model,
            &c0_arr,
            g_s,
            g_l1,
            g_l2,
            raw_cnt_l,
            pool,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_panel_pass_dispatch(
    r: usize,
    n_seg0_tot: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    fu_l2: Option<&[u32]>,
    map_s: &[u32; 64],
    map_l1: &[u32],
    map_l2: Option<&[u32]>,
    model: &[f64],
    c0: &[f64],
    g_s: usize,
    g_l1: usize,
    g_l2: usize,
    raw_cnt_l: &[u32],
    pool: &Pool,
) -> Result<Option<PanelPassOut>, RfError> {
    match r {
        1 => run_panel_pass::<1>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1, g_l2, raw_cnt_l, pool),
        2 => run_panel_pass::<2>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1, g_l2, raw_cnt_l, pool),
        3 => run_panel_pass::<3>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1, g_l2, raw_cnt_l, pool),
        4 => run_panel_pass::<4>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, fu_l2, map_s, map_l1, map_l2, model, c0, g_s, g_l1, g_l2, raw_cnt_l, pool),
        _ => unreachable!("ols_panel only handles 1 <= r <= 4"),
    }
}

fn build_col_stats_shifted(n: usize, r: usize, c0: &[f64], sum_d: &[f64], sum_d2: &[f64], sum_raw2: &[f64]) -> Option<ColStats> {
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mut wmean = Vec::with_capacity(r);
    let mut wss = Vec::with_capacity(r);
    let mut sd = Vec::with_capacity(r);
    for j in 0..r {
        if !sum_raw2[j].is_finite() || !sum_d[j].is_finite() || !sum_d2[j].is_finite() {
            return None;
        }
        let delta = sum_d[j] / nf;
        let mean = c0[j] + delta;
        let m2 = sum_d2[j] - nf * delta * delta;
        if !m2.is_finite() || m2 < 0.0 || (sum_d2[j] > 0.0 && m2 < 0.05 * sum_d2[j]) {
            return None;
        }
        wmean.push(mean);
        wss.push(m2);
        sd.push((m2 / (nf - 1.0)).sqrt().max(1e-3));
    }
    Some(ColStats {
        sumsq: sum_raw2[..r].to_vec(),
        sd,
        wmean,
        wss,
        wss_unc: sum_raw2[..r].to_vec(),
    })
}

#[inline]
fn symmetrize_upper_in_place(m: &mut [f64], r: usize) {
    for a in 0..r {
        for b in a + 1..r {
            let v = m[a * r + b];
            m[b * r + a] = v;
        }
    }
}

fn components_large1_large2(
    alive: Option<&[u8]>,
    fu_l1: &[u32],
    fu_l2: &[u32],
    cnt_l1: &[u32],
    cnt_l2: &[u32],
    g_l1: usize,
    g_l2: usize,
    stop_at: usize,
    pool: &Pool,
) -> u64 {
    let stop_at = stop_at.max(1);
    if g_l1 <= 1 || g_l2 <= 1 {
        return 1;
    }
    let (big, small, span_big, span_small, mut s_comps) = if g_l2 <= g_l1 {
        (fu_l1, fu_l2, cnt_l1.len(), cnt_l2.len(), g_l2)
    } else {
        (fu_l2, fu_l1, cnt_l2.len(), cnt_l1.len(), g_l1)
    };
    if s_comps <= stop_at {
        return s_comps as u64;
    }
    let n = big.len();
    if n >= 131_072 && pool.threads() > 1 && (span_big + span_small) <= 500_000 {
        let prefix_n = n.min(65_536);
        let mut parent_p: Vec<u32> = (0..span_small as u32).collect();
        let mut first_p = vec![u32::MAX; span_big];
        let mut comps_p = s_comps;
        let mut prev_bx = u32::MAX;
        let mut prev_sy = u32::MAX;
        if let Some(al) = alive {
            for idx in 0..prefix_n {
                if al[idx] == 0 {
                    continue;
                }
                let bx_u32 = big[idx];
                let sy = small[idx];
                if bx_u32 == prev_bx && sy == prev_sy {
                    continue;
                }
                prev_bx = bx_u32;
                prev_sy = sy;
                let fs = &mut first_p[bx_u32 as usize];
                if *fs == u32::MAX {
                    *fs = sy;
                } else if *fs != sy && uf_union_stop(&mut parent_p, *fs, sy, &mut comps_p, stop_at) {
                    return stop_at as u64;
                }
            }
        } else {
            for idx in 0..prefix_n {
                let bx_u32 = big[idx];
                let sy = small[idx];
                if bx_u32 == prev_bx && sy == prev_sy {
                    continue;
                }
                prev_bx = bx_u32;
                prev_sy = sy;
                let fs = &mut first_p[bx_u32 as usize];
                if *fs == u32::MAX {
                    *fs = sy;
                } else if *fs != sy && uf_union_stop(&mut parent_p, *fs, sy, &mut comps_p, stop_at) {
                    return stop_at as u64;
                }
            }
        }
        let rem = n - prefix_n;
        if rem == 0 {
            return comps_p as u64;
        }
        let nc = (rem / 65_536).clamp(2, pool.threads().min(8));
        let stop_flag = AtomicBool::new(false);
        let chunks: Vec<(Vec<u32>, Vec<u32>, usize)> = par::par_map_strided(pool, nc, |cid| {
            let r0 = prefix_n + (cid * rem) / nc;
            let r1 = prefix_n + ((cid + 1) * rem) / nc;
            let mut parent: Vec<u32> = (0..span_small as u32).collect();
            let mut first = vec![u32::MAX; span_big];
            let mut comps = s_comps;
            let mut prev_bx = u32::MAX;
            let mut prev_sy = u32::MAX;
            if let Some(al) = alive {
                for idx in r0..r1 {
                    if (idx & 255) == 0 && stop_flag.load(Ordering::Relaxed) {
                        return (Vec::new(), Vec::new(), comps);
                    }
                    if al[idx] == 0 {
                        continue;
                    }
                    let bx_u32 = big[idx];
                    let sy = small[idx];
                    if bx_u32 == prev_bx && sy == prev_sy {
                        continue;
                    }
                    prev_bx = bx_u32;
                    prev_sy = sy;
                    let fs = &mut first[bx_u32 as usize];
                    if *fs == u32::MAX {
                        *fs = sy;
                    } else if *fs != sy && uf_union_stop(&mut parent, *fs, sy, &mut comps, stop_at) {
                        stop_flag.store(true, Ordering::Relaxed);
                        return (Vec::new(), Vec::new(), stop_at);
                    }
                }
            } else {
                for idx in r0..r1 {
                    if (idx & 255) == 0 && stop_flag.load(Ordering::Relaxed) {
                        return (Vec::new(), Vec::new(), comps);
                    }
                    let bx_u32 = big[idx];
                    let sy = small[idx];
                    if bx_u32 == prev_bx && sy == prev_sy {
                        continue;
                    }
                    prev_bx = bx_u32;
                    prev_sy = sy;
                    let fs = &mut first[bx_u32 as usize];
                    if *fs == u32::MAX {
                        *fs = sy;
                    } else if *fs != sy && uf_union_stop(&mut parent, *fs, sy, &mut comps, stop_at) {
                        stop_flag.store(true, Ordering::Relaxed);
                        return (Vec::new(), Vec::new(), stop_at);
                    }
                }
            }
            (parent, first, comps)
        });
        if stop_flag.load(Ordering::Relaxed) {
            return stop_at as u64;
        }
        for (lp, lfc, _) in chunks {
            for (s, &p_s) in lp.iter().enumerate() {
                if p_s != s as u32 && uf_union_stop(&mut parent_p, s as u32, p_s, &mut comps_p, stop_at) {
                    return stop_at as u64;
                }
            }
            for (bx, &sy) in lfc.iter().enumerate() {
                if sy != u32::MAX {
                    let f0 = &mut first_p[bx];
                    if *f0 == u32::MAX {
                        *f0 = sy;
                    } else if *f0 != sy && uf_union_stop(&mut parent_p, *f0, sy, &mut comps_p, stop_at) {
                        return stop_at as u64;
                    }
                }
            }
        }
        return comps_p as u64;
    }

    let mut parent_s: Vec<u32> = (0..span_small as u32).collect();
    let mut first_s = vec![u32::MAX; span_big];
    let mut prev_bx = u32::MAX;
    let mut prev_sy = u32::MAX;
    if let Some(al) = alive {
        for ((&a, &bx_u32), &sy) in al.iter().zip(big).zip(small) {
            if a == 0 || (bx_u32 == prev_bx && sy == prev_sy) {
                continue;
            }
            prev_bx = bx_u32;
            prev_sy = sy;
            let fs = &mut first_s[bx_u32 as usize];
            if *fs == u32::MAX {
                *fs = sy;
            } else if *fs != sy && uf_union_stop(&mut parent_s, *fs, sy, &mut s_comps, stop_at) {
                return stop_at as u64;
            }
        }
    } else {
        for (&bx_u32, &sy) in big.iter().zip(small) {
            if bx_u32 == prev_bx && sy == prev_sy {
                continue;
            }
            prev_bx = bx_u32;
            prev_sy = sy;
            let fs = &mut first_s[bx_u32 as usize];
            if *fs == u32::MAX {
                *fs = sy;
            } else if *fs != sy && uf_union_stop(&mut parent_s, *fs, sy, &mut s_comps, stop_at) {
                return stop_at as u64;
            }
        }
    }
    s_comps as u64
}

fn components_small_large(g_s: usize, masks: &[u64], stop_at: usize) -> u64 {
    let stop_at = stop_at.max(1);
    if g_s <= 1 || masks.len() <= 1 {
        return 1;
    }
    if g_s <= stop_at {
        return g_s as u64;
    }
    let mut parent = [0u32; 64];
    for a in 0..g_s {
        parent[a] = a as u32;
    }
    let mut comps = g_s;
    for &mask in masks {
        if mask.count_ones() <= 1 {
            continue;
        }
        let first = mask.trailing_zeros();
        let mut m = mask & (mask - 1);
        while m != 0 {
            let b = m.trailing_zeros();
            m &= m - 1;
            if uf_union_stop(&mut parent[..g_s], first, b, &mut comps, stop_at) {
                return stop_at as u64;
            }
        }
    }
    comps as u64
}

#[inline(always)]
fn connected_small_large_dof(g_s: usize, g_l: usize, stop_at: usize) -> u64 {
    let stop_at = stop_at.max(1);
    if g_s <= 1 || g_l <= 1 {
        1
    } else if g_s <= stop_at {
        g_s as u64
    } else {
        stop_at as u64
    }
}

#[cold]
#[inline(never)]
fn build_exact_small_large_masks(
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l: &[u32],
    map_s: &[u32; 64],
    map_l: &[u32],
    g_l: usize,
) -> Vec<u64> {
    let mut masks = vec![0u64; g_l];
    if let Some(al) = alive {
        for ((&a, &fs), &fl) in al.iter().zip(fu_s).zip(fu_l) {
            if a == 0 {
                continue;
            }
            masks[map_l[fl as usize] as usize] |= 1u64 << (map_s[fs as usize] as usize);
        }
    } else {
        for (&fs, &fl) in fu_s.iter().zip(fu_l) {
            masks[map_l[fl as usize] as usize] |= 1u64 << (map_s[fs as usize] as usize);
        }
    }
    masks
}

fn small_large_connected_from_nodes(g_s: usize, g_l: usize, nodes: &NodesOut, bkt: &BktLayout, is_l2: bool, r: usize) -> bool {
    if g_s <= 1 || g_l <= 1 {
        return true;
    }
    let mut parent = [0u32; 64];
    for a in 0..g_s {
        parent[a] = a as u32;
    }
    let mut comps = g_s;
    let views = nodes.views(bkt, r, g_s);
    let bk_range = if is_l2 { bkt.n_bkt_l1..bkt.n_bkt_tot() } else { 0..bkt.n_bkt_l1 };
    for bk in bk_range {
        match &views[bk] {
            NodeView::Generic { bal_cnt_bk, .. } => {
                for bal_row in bal_cnt_bk.chunks_exact(g_s) {
                    let mut first = u32::MAX;
                    for (a, &cnt) in bal_row.iter().enumerate() {
                        if cnt != 0 {
                            if first == u32::MAX {
                                first = a as u32;
                            } else if uf_union_stop(&mut parent[..g_s], first, a as u32, &mut comps, 1) {
                                return true;
                            }
                        }
                    }
                }
            }
            NodeView::Packed64 { nodes, .. } => {
                for n in nodes.iter() {
                    let mut first = u32::MAX;
                    for (a, &cnt) in n.bal_cnt[..g_s].iter().enumerate() {
                        if cnt != 0 {
                            if first == u32::MAX {
                                first = a as u32;
                            } else if uf_union_stop(&mut parent[..g_s], first, a as u32, &mut comps, 1) {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    comps <= 1
}

struct PanelPrepared {
    n_seg0_tot: usize,
    seg_cnt: Vec<u32>,
    dropped_0based: Vec<u32>,
    alive: Option<Vec<u8>>,
    n_kept: usize,
    num_singletons: u64,
    c0: [f64; 4],
    g0: usize,
    g_s: usize,
    g_l1: usize,
    g_l2: usize,
    map_s: [u32; 64],
    raw_cnt_s: Vec<u32>,
    map_l1: Vec<u32>,
    map_l2: Option<Vec<u32>>,
    raw_cnt_l: Vec<u32>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_panel_maps(
    n_total: usize,
    seg_off: &[u32],
    bufs: &RawBufs,
    cnt_s: &mut [u32],
    cnt_l1: &mut [u32],
    mut cnt_l2: Option<&mut [u32]>,
    xor_s: Option<[u32; 64]>,
    mut xor_l1: Option<Vec<u32>>,
    mut xor_l2: Option<Vec<u32>>,
    has_seg0_sing: bool,
    r: usize,
    nfac: usize,
    drop_singletons: bool,
    spec: &Spec,
    pool: &Pool,
    freq_order_l1: bool,
) -> Result<Option<PanelPrepared>, RfError> {
    let recycle_xor = |xl1: &mut Option<Vec<u32>>, xl2: &mut Option<Vec<u32>>| {
        if let Some(v) = xl1.take() {
            par::recycle_u32(v);
        }
        if let Some(v) = xl2.take() {
            par::recycle_u32(v);
        }
    };
    let has_l2 = bufs.fu_l2.is_some();
    if n_total < 2
        || seg_off.len() < 2
        || seg_off[0] != 0
        || seg_off[seg_off.len() - 1] as usize != n_total
        || !(1..=4).contains(&r)
        || (nfac != 3 && nfac != 4)
        || (has_l2 && nfac != 4)
        || (!has_l2 && nfac != 3)
        || cnt_l2.is_some() != has_l2
        || cnt_s.len() > 64
        || spec.want_resid
        || spec.want_d
        || spec.want_fe
        || spec.want_groupvar
    {
        recycle_xor(&mut xor_l1, &mut xor_l2);
        return Ok(None);
    }

    let n_seg0_tot = seg_off.len() - 1;
    let mut seg_cnt_u = par::take_u32_uninit(n_seg0_tot)?;
    let mut g0_cur = 0usize;
    for s in 0..n_seg0_tot {
        let d = seg_off[s + 1] - seg_off[s];
        seg_cnt_u[s].write(d);
        g0_cur += usize::from(d > 0);
    }
    // SAFETY: every slot of `0..n_seg0_tot` was initialized above.
    let mut seg_cnt: Vec<u32> = unsafe { par::assume_init(seg_cnt_u) };
    let has_s1 = cnt_s.contains(&1);
    let has_l1_1 = cnt_l1.contains(&1);
    let has_l2_1 = cnt_l2.as_ref().is_some_and(|c| c.contains(&1));
    let any_sing = drop_singletons && (has_seg0_sing || has_s1 || has_l1_1 || has_l2_1);
    let mut dropped_0based: Vec<u32> = Vec::new();
    let alive: Option<Vec<u8>> = if !any_sing {
        recycle_xor(&mut xor_l1, &mut xor_l2);
        None
    } else if xor_s.is_some() && xor_l1.is_some() && (!has_l2 || xor_l2.is_some()) {
        let mut xs = xor_s.expect("checked");
        let mut xl1 = xor_l1.take().expect("checked");
        let mut xl2_opt = xor_l2.take();
        let fs_ref = bufs.fu_s.as_deref().expect("fu_s present");
        let fl1_ref = bufs.fu_l1.as_deref().expect("fu_l1 present");
        let fl2_ref = bufs.fu_l2.as_deref();
        let mut queue: Vec<(u32, u32)> = Vec::new();
        for (s, &sc) in seg_cnt.iter().enumerate() {
            if sc == 1 {
                queue.push((seg_off[s], s as u32));
            }
        }
        if has_s1 {
            for (c, &cnt) in cnt_s.iter().enumerate() {
                if cnt == 1 {
                    queue.push((xs[c], u32::MAX));
                }
            }
        }
        if has_l1_1 {
            for (c, &cnt) in cnt_l1.iter().enumerate() {
                if cnt == 1 {
                    queue.push((xl1[c], u32::MAX));
                }
            }
        }
        if has_l2_1 {
            if let (Some(c2), Some(xl2)) = (cnt_l2.as_deref(), xl2_opt.as_deref()) {
                for (c, &cnt) in c2.iter().enumerate() {
                    if cnt == 1 {
                        queue.push((xl2[c], u32::MAX));
                    }
                }
            }
        }
        if queue.is_empty() {
            par::recycle_u32(xl1);
            if let Some(xl2) = xl2_opt {
                par::recycle_u32(xl2);
            }
            None
        } else {
            let mut al_u = par::take_u8_uninit(n_total)?;
            if pool.threads() > 1 && n_total >= 4_194_304 {
                par::par_fill_uninit(&mut al_u, 1u8, 4_194_303, pool);
            } else {
                // SAFETY: `al_u` owns `n_total` contiguous `MaybeUninit<u8>` bytes.
                unsafe { std::ptr::write_bytes(al_u.as_mut_ptr(), 1, n_total) };
            }
            // SAFETY: every slot of `0..n_total` was initialized to `1u8`.
            let mut al = unsafe { par::assume_init(al_u) };
            while let Some((i_u32, s_hint)) = queue.pop() {
                let i = i_u32 as usize;
                if al[i] == 0 {
                    continue;
                }
                al[i] = 0;
                dropped_0based.push(i_u32);
                let s = if s_hint != u32::MAX {
                    s_hint as usize
                } else {
                    let est = ((i * n_seg0_tot) / n_total).min(n_seg0_tot - 1);
                    if seg_off[est] <= i_u32 && i_u32 < seg_off[est + 1] {
                        est
                    } else if est > 0 && seg_off[est - 1] <= i_u32 && i_u32 < seg_off[est] {
                        est - 1
                    } else if est + 1 < n_seg0_tot && seg_off[est + 1] <= i_u32 && i_u32 < seg_off[est + 2] {
                        est + 1
                    } else {
                        seg_off.partition_point(|&off| off <= i_u32) - 1
                    }
                };
                seg_cnt[s] -= 1;
                if seg_cnt[s] == 0 {
                    g0_cur -= 1;
                } else if seg_cnt[s] == 1 {
                    let r0 = seg_off[s] as usize;
                    let r1 = seg_off[s + 1] as usize;
                    for j in r0..r1 {
                        if al[j] != 0 {
                            queue.push((j as u32, s as u32));
                            break;
                        }
                    }
                }
                let cs = fs_ref[i] as usize;
                cnt_s[cs] -= 1;
                xs[cs] ^= i_u32;
                if cnt_s[cs] == 1 {
                    queue.push((xs[cs], u32::MAX));
                }
                let cl1 = fl1_ref[i] as usize;
                cnt_l1[cl1] -= 1;
                xl1[cl1] ^= i_u32;
                if cnt_l1[cl1] == 1 {
                    queue.push((xl1[cl1], u32::MAX));
                }
                if let (Some(fl2), Some(c2), Some(xl2)) = (fl2_ref, cnt_l2.as_deref_mut(), xl2_opt.as_deref_mut()) {
                    let cl2 = fl2[i] as usize;
                    c2[cl2] -= 1;
                    xl2[cl2] ^= i_u32;
                    if c2[cl2] == 1 {
                        queue.push((xl2[cl2], u32::MAX));
                    }
                }
            }
            par::recycle_u32(xl1);
            if let Some(xl2) = xl2_opt {
                par::recycle_u32(xl2);
            }
            if dropped_0based.is_empty() {
                par::recycle_u8(al);
                None
            } else {
                dropped_0based.sort_unstable();
                Some(al)
            }
        }
    } else {
        recycle_xor(&mut xor_l1, &mut xor_l2);
        let mut al: Vec<u8> = Vec::new();
        let fs_ref = bufs.fu_s.as_deref().expect("fu_s present");
        let fl1_ref = bufs.fu_l1.as_deref().expect("fu_l1 present");
        let fl2_ref = bufs.fu_l2.as_deref();
        let mut dirty_segs: Vec<u32> = Vec::new();
        let mut need_full_scan = true;
        let mut first_pass = true;
        let mut cur_s1 = has_s1;
        let mut cur_l1_1 = has_l1_1;
        let mut cur_l2_1 = has_l2_1;
        let prune_chunks: Vec<(usize, usize)> = {
            let nt_p = 16usize.min(n_seg0_tot).max(1);
            (0..nt_p).map(|t| ((t * n_seg0_tot) / nt_p, ((t + 1) * n_seg0_tot) / nt_p)).collect()
        };
        let mut cands: Vec<(u32, u32)> = Vec::new();

        loop {
            cands.clear();
            if need_full_scan {
                let c2_ref = cnt_l2.as_deref();
                let al_slice: &[u8] = if first_pass { &[] } else { &al };
                let scan_range = |s0: usize, s1: usize| -> Vec<(u32, u32)> {
                    let mut out = Vec::new();
                    let scan_l1_only = !cur_s1 && cur_l1_1 && !cur_l2_1;
                    let any_col1 = cur_s1 || cur_l1_1 || cur_l2_1;
                    if al_slice.is_empty() {
                        for s in s0..s1 {
                            let sc = seg_cnt[s];
                            if sc == 0 {
                                continue;
                            }
                            let r0 = seg_off[s] as usize;
                            let r1 = seg_off[s + 1] as usize;
                            if sc == 1 {
                                out.push((r0 as u32, s as u32));
                                continue;
                            }
                            if !any_col1 {
                                continue;
                            }
                            if scan_l1_only {
                                for i in r0..r1 {
                                    if cnt_l1[fl1_ref[i] as usize] == 1 {
                                        out.push((i as u32, s as u32));
                                    }
                                }
                            } else {
                                for i in r0..r1 {
                                    if (cur_s1 && cnt_s[fs_ref[i] as usize] == 1)
                                        || (cur_l1_1 && cnt_l1[fl1_ref[i] as usize] == 1)
                                        || (cur_l2_1 && fl2_ref.zip(c2_ref).is_some_and(|(fl2, c2)| c2[fl2[i] as usize] == 1))
                                    {
                                        out.push((i as u32, s as u32));
                                    }
                                }
                            }
                        }
                    } else {
                        for s in s0..s1 {
                            if seg_cnt[s] == 0 {
                                continue;
                            }
                            let r0 = seg_off[s] as usize;
                            let r1 = seg_off[s + 1] as usize;
                            if seg_cnt[s] == 1 {
                                for i in r0..r1 {
                                    if al_slice[i] != 0 {
                                        out.push((i as u32, s as u32));
                                        break;
                                    }
                                }
                                continue;
                            }
                            if !any_col1 {
                                continue;
                            }
                            if scan_l1_only {
                                for i in r0..r1 {
                                    if al_slice[i] != 0 && cnt_l1[fl1_ref[i] as usize] == 1 {
                                        out.push((i as u32, s as u32));
                                    }
                                }
                            } else {
                                for i in r0..r1 {
                                    if al_slice[i] == 0 {
                                        continue;
                                    }
                                    if (cur_s1 && cnt_s[fs_ref[i] as usize] == 1)
                                        || (cur_l1_1 && cnt_l1[fl1_ref[i] as usize] == 1)
                                        || (cur_l2_1 && fl2_ref.zip(c2_ref).is_some_and(|(fl2, c2)| c2[fl2[i] as usize] == 1))
                                    {
                                        out.push((i as u32, s as u32));
                                    }
                                }
                            }
                        }
                    }
                    out
                };
                if n_total <= CHUNK || pool.threads() <= 1 || prune_chunks.len() <= 1 {
                    cands = scan_range(0, n_seg0_tot);
                } else {
                    let parts: Vec<Vec<(u32, u32)>> = par::par_map_strided(pool, prune_chunks.len(), |i| {
                        let (s0, s1) = prune_chunks[i];
                        scan_range(s0, s1)
                    });
                    for p in parts {
                        cands.extend(p);
                    }
                }
            } else {
                for &s_u32 in &dirty_segs {
                    let s = s_u32 as usize;
                    if seg_cnt[s] != 1 {
                        continue;
                    }
                    let r0 = seg_off[s] as usize;
                    let r1 = seg_off[s + 1] as usize;
                    for i in r0..r1 {
                        if al[i] != 0 {
                            cands.push((i as u32, s_u32));
                            break;
                        }
                    }
                }
            }
            dirty_segs.clear();
            if cands.is_empty() {
                break;
            }
            if first_pass {
                let mut al_u = par::take_u8_uninit(n_total)?;
                al_u.fill(MaybeUninit::new(1));
                // SAFETY: every slot of `0..n_total` was initialized to `1u8`.
                al = unsafe { par::assume_init(al_u) };
                first_pass = false;
            }
            let mut next_s1 = false;
            let mut next_l1_1 = false;
            let mut next_l2_1 = false;
            for &(i_u32, s_u32) in &cands {
                let i = i_u32 as usize;
                if al[i] == 0 {
                    continue;
                }
                al[i] = 0;
                dropped_0based.push(i_u32);
                let s = s_u32 as usize;
                seg_cnt[s] -= 1;
                if seg_cnt[s] == 0 {
                    g0_cur -= 1;
                } else if seg_cnt[s] == 1 {
                    dirty_segs.push(s_u32);
                }
                let cs = fs_ref[i] as usize;
                cnt_s[cs] -= 1;
                if cnt_s[cs] == 1 {
                    next_s1 = true;
                }
                let cl1 = fl1_ref[i] as usize;
                cnt_l1[cl1] -= 1;
                if cnt_l1[cl1] == 1 {
                    next_l1_1 = true;
                }
                if let (Some(fl2), Some(c2)) = (fl2_ref, cnt_l2.as_deref_mut()) {
                    let cl2 = fl2[i] as usize;
                    c2[cl2] -= 1;
                    if c2[cl2] == 1 {
                        next_l2_1 = true;
                    }
                }
            }
            cur_s1 = next_s1;
            cur_l1_1 = next_l1_1;
            cur_l2_1 = next_l2_1;
            need_full_scan = cur_s1 || cur_l1_1 || cur_l2_1;
            if !need_full_scan && dirty_segs.is_empty() {
                break;
            }
        }
        if al.is_empty() {
            None
        } else {
            dropped_0based.sort_unstable();
            Some(al)
        }
    };
    let n_kept = n_total - dropped_0based.len();
    let num_singletons = dropped_0based.len() as u64;
    if n_kept < 2 {
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        return Ok(None);
    }

    let first_alive = match alive.as_deref() {
        None => 0usize,
        Some(al) => al.iter().position(|&v| v != 0).expect("n_kept >= 2"),
    };
    let c0: [f64; 4] = {
        let m_ref = bufs.model.as_deref().expect("model present");
        let mut a = [0.0f64; 4];
        a[..r].copy_from_slice(&m_ref[first_alive * r..(first_alive + 1) * r]);
        a
    };
    debug_assert_eq!(g0_cur, seg_cnt.iter().filter(|&&c| c > 0).count());
    let g0 = g0_cur;

    let mut map_s = [0u32; 64];
    let mut raw_cnt_s = Vec::with_capacity(64);
    for (raw, &cnt) in cnt_s.iter().enumerate() {
        if cnt > 0 {
            map_s[raw] = raw_cnt_s.len() as u32;
            raw_cnt_s.push(cnt);
        }
    }
    let g_s = raw_cnt_s.len();

    let mut map_l1 = par::take_u32_zeroed(cnt_l1.len(), pool)?;
    let (raw_cnt_l1, g_l1) = if freq_order_l1 {
        let mut bkt_cnt = [0usize; 32];
        let mut gl1 = 0usize;
        for &cnt in cnt_l1.iter() {
            if cnt > 0 {
                bkt_cnt[cnt.leading_zeros() as usize] += 1;
                gl1 += 1;
            }
        }
        let mut bkt_cur = [0u32; 32];
        let mut acc = 0u32;
        for b in 0..32 {
            bkt_cur[b] = acc;
            acc += bkt_cnt[b] as u32;
        }
        let mut rc = vec![0u32; gl1];
        for (raw, &cnt) in cnt_l1.iter().enumerate() {
            if cnt > 0 {
                let b = cnt.leading_zeros() as usize;
                let id = bkt_cur[b];
                bkt_cur[b] += 1;
                map_l1[raw] = id;
                rc[id as usize] = cnt;
            }
        }
        (rc, gl1)
    } else {
        let mut rc = Vec::new();
        for (raw, &cnt) in cnt_l1.iter().enumerate() {
            if cnt > 0 {
                map_l1[raw] = rc.len() as u32;
                rc.push(cnt);
            }
        }
        let gl1 = rc.len();
        (rc, gl1)
    };

    let (map_l2, mut raw_cnt_l2, g_l2) = match cnt_l2 {
        Some(c2) => {
            let mut m2 = par::take_u32_zeroed(c2.len(), pool)?;
            let mut rc2 = Vec::new();
            for (raw, &cnt) in c2.iter().enumerate() {
                if cnt > 0 {
                    m2[raw] = rc2.len() as u32;
                    rc2.push(cnt);
                }
            }
            let gl2 = rc2.len();
            (Some(m2), Some(rc2), gl2)
        }
        None => (None, None, 0usize),
    };
    if g0 == 0 || g_s == 0 || g_l1 == 0 || (has_l2 && g_l2 == 0) {
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(map_l1);
        if let Some(m2) = map_l2 {
            par::recycle_u32(m2);
        }
        return Ok(None);
    }

    let mut raw_cnt_l = raw_cnt_l1;
    if let Some(ref mut rc2) = raw_cnt_l2 {
        raw_cnt_l.append(rc2);
    }

    Ok(Some(PanelPrepared {
        n_seg0_tot,
        seg_cnt,
        dropped_0based,
        alive,
        n_kept,
        num_singletons,
        c0,
        g0,
        g_s,
        g_l1,
        g_l2,
        map_s,
        raw_cnt_s,
        map_l1,
        map_l2,
        raw_cnt_l,
    }))
}

/// Fused panel solver from raw `(seg_off, fu_s, fu_l1, [fu_l2], model)` columns directly to
/// `EisenstatSsor` OLS estimation. Returns `Ok(None)` if any structural, numerical, or sparsity
/// check requests fallback to the general solver.
#[allow(clippy::too_many_arguments)]
pub fn solve_panel_eisenstat(
    n_total: usize,
    seg_off: Vec<u32>,
    fu_s: Vec<u8>,
    fu_l1: Vec<u32>,
    fu_l2: Option<Vec<u32>>,
    cnt_s: Vec<u32>,
    cnt_l1: Vec<u32>,
    cnt_l2: Option<Vec<u32>>,
    has_seg0_sing: bool,
    model: Vec<f64>,
    r: usize,
    term_roles: &[PanelRole],
    drop_singletons: bool,
    spec: &Spec,
    min_nl: usize,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    solve_panel_eisenstat_with_xor(
        n_total,
        seg_off,
        fu_s,
        fu_l1,
        fu_l2,
        cnt_s,
        cnt_l1,
        cnt_l2,
        None,
        None,
        None,
        has_seg0_sing,
        model,
        r,
        term_roles,
        drop_singletons,
        spec,
        min_nl,
        pool,
        ctx,
    )
}

/// Like [`solve_panel_eisenstat`], accepting precomputed per-level observation-index XOR accumulators
/// (`xor_s`, `xor_l1`, `xor_l2`) for O(1) singleton peeling.
#[allow(clippy::too_many_arguments)]
pub fn solve_panel_eisenstat_with_xor(
    n_total: usize,
    seg_off: Vec<u32>,
    fu_s: Vec<u8>,
    fu_l1: Vec<u32>,
    fu_l2: Option<Vec<u32>>,
    mut cnt_s: Vec<u32>,
    mut cnt_l1: Vec<u32>,
    mut cnt_l2: Option<Vec<u32>>,
    xor_s: Option<[u32; 64]>,
    xor_l1: Option<Vec<u32>>,
    xor_l2: Option<Vec<u32>>,
    has_seg0_sing: bool,
    model: Vec<f64>,
    r: usize,
    term_roles: &[PanelRole],
    drop_singletons: bool,
    spec: &Spec,
    min_nl: usize,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    let mut bufs = RawBufs {
        fu_s: Some(fu_s),
        fu_l1: Some(fu_l1),
        fu_l2,
        model: Some(model),
    };
    let nfac = term_roles.len();
    let has_l2 = bufs.fu_l2.is_some();
    let Some(prep) = prepare_panel_maps(
        n_total,
        &seg_off,
        &bufs,
        &mut cnt_s,
        &mut cnt_l1,
        cnt_l2.as_deref_mut(),
        xor_s,
        xor_l1,
        xor_l2,
        has_seg0_sing,
        r,
        nfac,
        drop_singletons,
        spec,
        pool,
        false,
    )?
    else {
        par::recycle_u32(seg_off);
        par::recycle_u32(cnt_l1);
        if let Some(c2) = cnt_l2 {
            par::recycle_u32(c2);
        }
        return Ok(None);
    };
    let PanelPrepared {
        n_seg0_tot,
        seg_cnt,
        dropped_0based,
        alive,
        n_kept,
        num_singletons,
        c0,
        g0,
        g_s,
        g_l1,
        g_l2,
        map_s,
        raw_cnt_s,
        map_l1,
        map_l2,
        raw_cnt_l,
    } = prep;
    let nl_raw = g_l1 + g_l2;
    if nl_raw < min_nl {
        par::recycle_u32(seg_off);
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(map_l1);
        if let Some(m2) = map_l2 {
            par::recycle_u32(m2);
        }
        par::recycle_u32(raw_cnt_l);
        par::recycle_u32(cnt_l1);
        if let Some(c2) = cnt_l2 {
            par::recycle_u32(c2);
        }
        return Ok(None);
    }

    // 4. ONE fused fixed-task parallel segment pass (bitwise identical across T=1..16).
    let Some(pass_out) = run_panel_pass_dispatch(
        r,
        n_seg0_tot,
        &seg_off,
        &seg_cnt,
        alive.as_deref(),
        bufs.fu_s.as_deref().expect("fu_s"),
        bufs.fu_l1.as_deref().expect("fu_l1"),
        bufs.fu_l2.as_deref(),
        &map_s,
        &map_l1,
        map_l2.as_deref(),
        bufs.model.as_deref().expect("model"),
        &c0,
        g_s,
        g_l1,
        g_l2,
        &raw_cnt_l,
        pool,
    )?
    else {
        par::recycle_u32(seg_off);
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(map_l1);
        if let Some(m2) = map_l2 {
            par::recycle_u32(m2);
        }
        par::recycle_u32(raw_cnt_l);
        par::recycle_u32(cnt_l1);
        if let Some(c2) = cnt_l2 {
            par::recycle_u32(c2);
        }
        return Ok(None);
    };
    let need_sl_dof = (spec.dof.pairwise || spec.dof.firstpair) && g_s > 1;
    let mask_l1 = if need_sl_dof && g_l1 > 1 && !small_large_connected_from_nodes(g_s, g_l1, &pass_out.nodes, &pass_out.bkt, false, r) {
        Some(build_exact_small_large_masks(
            alive.as_deref(),
            bufs.fu_s.as_deref().expect("fu_s"),
            bufs.fu_l1.as_deref().expect("fu_l1"),
            &map_s,
            &map_l1,
            g_l1,
        ))
    } else {
        None
    };
    let mask_l2 = if need_sl_dof && has_l2 && g_l2 > 1 && !small_large_connected_from_nodes(g_s, g_l2, &pass_out.nodes, &pass_out.bkt, true, r) {
        Some(build_exact_small_large_masks(
            alive.as_deref(),
            bufs.fu_s.as_deref().expect("fu_s"),
            bufs.fu_l2.as_deref().expect("fu_l2"),
            &map_s,
            map_l2.as_deref().expect("map_l2"),
            g_l2,
        ))
    } else {
        None
    };

    RawBufs::recycle_u8(&mut bufs.fu_s);
    RawBufs::recycle_f64(&mut bufs.model);
    if pass_out.comp_l1_l2.is_some() || !has_l2 {
        RawBufs::recycle_u32(&mut bufs.fu_l1);
        RawBufs::recycle_u32(&mut bufs.fu_l2);
    }
    par::recycle_u32(seg_off);
    par::recycle_u32(seg_cnt);
    par::recycle_u32(map_l1);
    if let Some(m2) = map_l2 {
        par::recycle_u32(m2);
    }

    finish_panel_eisenstat_from_pass(
        pass_out,
        PanelTailArgs {
            n_kept,
            num_singletons,
            dropped_0based,
            c0,
            g0,
            g_s,
            active_l1: g_l1,
            active_l2: g_l2,
            raw_cnt_s,
            raw_cnt_l,
            r,
            nfac,
            has_l2,
            term_roles,
            spec,
            min_nl,
            log_prefix: "fixreg: panel-eisenstat",
            mask_l1,
            mask_l2,
            alive,
            buf_fu_l1: bufs.fu_l1.take(),
            buf_fu_l2: bufs.fu_l2.take(),
            cnt_l1,
            cnt_l2,
        },
        pool,
        ctx,
    )
}

struct PanelTailArgs<'a> {
    n_kept: usize,
    num_singletons: u64,
    dropped_0based: Vec<u32>,
    c0: [f64; 4],
    g0: usize,
    g_s: usize,
    active_l1: usize,
    active_l2: usize,
    raw_cnt_s: Vec<u32>,
    raw_cnt_l: Vec<u32>,
    r: usize,
    nfac: usize,
    has_l2: bool,
    term_roles: &'a [PanelRole],
    spec: &'a Spec,
    min_nl: usize,
    log_prefix: &'a str,
    mask_l1: Option<Vec<u64>>,
    mask_l2: Option<Vec<u64>>,
    alive: Option<Vec<u8>>,
    buf_fu_l1: Option<Vec<u32>>,
    buf_fu_l2: Option<Vec<u32>>,
    cnt_l1: Vec<u32>,
    cnt_l2: Option<Vec<u32>>,
}

fn finish_panel_eisenstat_from_pass(
    pass_out: PanelPassOut,
    mut args: PanelTailArgs<'_>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    let PanelTailArgs {
        n_kept,
        num_singletons,
        dropped_0based,
        c0,
        g0,
        g_s,
        active_l1,
        active_l2,
        raw_cnt_s,
        raw_cnt_l,
        r,
        nfac,
        has_l2,
        term_roles,
        spec,
        min_nl,
        log_prefix,
        mask_l1,
        mask_l2,
        alive,
        ref mut buf_fu_l1,
        ref mut buf_fu_l2,
        cnt_l1,
        cnt_l2,
    } = args;
    let PanelPassOut {
        mut tot_small,
        nodes,
        all_pair_bkts,
        l2_pair_accs,
        bkt,
        comp_l1_l2,
    } = pass_out;
    let g_l1 = bkt.g_l1;
    let g_l2 = bkt.g_l2;
    let nl_raw = g_l1 + g_l2;
    let n_bkt = bkt.n_bkt_tot();

    if tot_small.bal_s_cnt > 0 {
        let b = tot_small.bal_s_cnt as f64;
        let inv_gs = 1.0 / (g_s as f64);
        let diag_add = b * (1.0 - inv_gs);
        let off_add = -b * inv_gs;
        for a in 0..g_s {
            tot_small.s_ss[a * g_s + a] += diag_add;
            for c in (a + 1)..g_s {
                tot_small.s_ss[a * g_s + c] += off_add;
                tot_small.s_ss[c * g_s + a] += off_add;
            }
        }
    }

    // 5. Prefix-sum kept coordinates + Step 5b fused parallel pair merge & compaction.
    let mut small_keep_raw = Vec::with_capacity(g_s);
    for a in 0..g_s {
        if raw_cnt_s[a] > 0 && tot_small.s_ss[a * g_s + a] > REDUNDANT * f64::from(raw_cnt_s[a]) {
            small_keep_raw.push(a as u32);
        }
    }
    let ks = small_keep_raw.len();
    let (nl_keep, nl_keep_l1) = nodes.nr_keep_sums();
    let nl_keep_l2 = nl_keep - nl_keep_l1;
    let m_keep = ks + nl_keep;

    let mut keep_id_u = par::take_u32_uninit(nl_raw)?;
    par::par_fill_uninit(&mut keep_id_u, u32::MAX, 262_144, pool);
    // SAFETY: every slot of `0..nl_raw` was initialized to `u32::MAX`.
    let mut keep_id: Vec<u32> = unsafe { par::assume_init(keep_id_u) };
    let mut bkt_keep_off = Vec::with_capacity(n_bkt + 1);
    bkt_keep_off.push(0usize);
    let mut s_ss_keep = vec![0.0f64; ks * ks];
    for (ai, &araw) in small_keep_raw.iter().enumerate() {
        let ar = araw as usize;
        for (bi, &braw) in small_keep_raw.iter().enumerate() {
            s_ss_keep[ai * ks + bi] = tot_small.s_ss[ar * g_s + braw as usize];
        }
    }
    let mut diag_l_keep_u = par::take_f64_uninit(nl_keep)?;
    let mut s_ls_keep_u = par::take_f64_uninit(nl_keep * ks)?;
    let mut rhs_keep_u = par::take_f64_uninit(m_keep * r)?;
    for (ai, &araw) in small_keep_raw.iter().enumerate() {
        let ar = araw as usize;
        let src = &tot_small.rhs_s[ar * r..(ar + 1) * r];
        for j in 0..r {
            rhs_keep_u[ai * r + j].write(src[j]);
        }
    }

    let (diag_l_keep, s_ls_keep, rhs_keep, u_ptr, u_col, u_val) = if nl_keep == 0 {
        drop(nodes);
        drop(all_pair_bkts);
        drop(l2_pair_accs);
        par::recycle_u32(raw_cnt_l);
        par::recycle_u32(keep_id);
        // SAFETY: `nl_keep == 0` and `0..ks * r` in `rhs_keep_u` were initialized above.
        (
            unsafe { par::assume_init(diag_l_keep_u) },
            unsafe { par::assume_init(s_ls_keep_u) },
            unsafe { par::assume_init(rhs_keep_u) },
            vec![0u32],
            Vec::new(),
            Vec::new(),
        )
    } else {
        let mut u_ptr = vec![0u32; nl_keep + 1];
        let (fused_cv_opt, u_ptr_prefixed, fused_err_opt, over_edge_limit) = {
            let node_views = nodes.views(&bkt, r, g_s);
            let mut cur_keep = 0usize;
            let mut no_pos_diag_dropped = true;
            for (bk, bn) in node_views.iter().enumerate() {
                let row0 = bkt.bkt_bounds[bk];
                match bn {
                    NodeView::Generic { diag_bk, .. } => {
                        for (loc, &d) in diag_bk.iter().enumerate() {
                            let g = row0 + loc;
                            let rc = raw_cnt_l[g];
                            if rc > 0 && d > REDUNDANT * f64::from(rc) {
                                keep_id[g] = cur_keep as u32;
                                cur_keep += 1;
                            } else if d > 0.0 {
                                no_pos_diag_dropped = false;
                            }
                        }
                    }
                    NodeView::Packed64 { nodes, .. } => {
                        for (loc, n) in nodes.iter().enumerate() {
                            let d = n.diag;
                            let g = row0 + loc;
                            let rc = raw_cnt_l[g];
                            if rc > 0 && d > REDUNDANT * f64::from(rc) {
                                keep_id[g] = cur_keep as u32;
                                cur_keep += 1;
                            } else if d > 0.0 {
                                no_pos_diag_dropped = false;
                            }
                        }
                    }
                }
                bkt_keep_off.push(cur_keep);
            }
            debug_assert_eq!(cur_keep, nl_keep);
            par::recycle_u32(raw_cnt_l);

            let bkt_s_off: Vec<usize> = bkt_keep_off.iter().map(|&o| o * ks).collect();
            let bkt_r_off: Vec<usize> = bkt_keep_off.iter().map(|&o| o * r).collect();
            let bkt_s_off_ref = &bkt_s_off;
            let bkt_r_off_ref = &bkt_r_off;
            let d_base_p = SyncMutPtr(diag_l_keep_u.as_mut_ptr());
            let s_base_p = SyncMutPtr(if ks > 0 { s_ls_keep_u.as_mut_ptr() } else { std::ptr::null_mut() });
            // SAFETY: `rhs_keep_u` covers `(ks + nl_keep) * r` slots.
            let r_base_p = SyncMutPtr(unsafe { rhs_keep_u.as_mut_ptr().add(ks * r) });

            let keep_id_ref = &keep_id;
            let small_keep_raw_ref = &small_keep_raw;
            let bkt_keep_off_ref = &bkt_keep_off;
            let bkt_ref = &bkt;
            let l2_pair_accs_ref = &l2_pair_accs;
            let nt_bk = all_pair_bkts.len();
            let n_pair_bkts = bkt.pair_bkts_len();
            let inv_gs = if g_s > 0 { 1.0 / (g_s as f64) } else { 0.0 };
            let full_small = ks == g_s;
            let all_kept = nl_keep == nl_raw;
            let has_avx512 = par::has_avx512();
            let has_avx2 = par::has_avx2_fma();
            let per_bkt_pairs: Vec<Vec<&[(u64, f64)]>> = (0..n_bkt)
                .map(|bk| {
                    if bk < n_pair_bkts {
                        (0..nt_bk).map(|t| all_pair_bkts[t][bk].as_slice()).collect()
                    } else {
                        Vec::new()
                    }
                })
                .collect();

            let run_bkt_5b_into = |bk: usize,
                                   node: &NodeView<'_>,
                                   lists: &[&[(u64, f64)]],
                                   d_out: &mut [MaybeUninit<f64>],
                                   s_out: &mut [MaybeUninit<f64>],
                                   r_out: &mut [MaybeUninit<f64>],
                                   lens_out: &mut [u32],
                                   cols: &mut Vec<u32>,
                                   vals: &mut Vec<f64>,
                                   sc: &mut MergeScratch| {
                let row0 = bkt_ref.bkt_bounds[bk];
                let mut ii_loc = 0usize;
                match node {
                    NodeView::Generic { diag_bk, rhs_bk, bal_cnt_bk, unbal_s_ls, nr_keep: _ } => {
                        for (loc, &d) in diag_bk.iter().enumerate() {
                            if !all_kept && keep_id_ref[row0 + loc] == u32::MAX {
                                continue;
                            }
                            d_out[ii_loc].write(d);
                            let r_src = &rhs_bk[loc * r..(loc + 1) * r];
                            for j in 0..r {
                                r_out[ii_loc * r + j].write(r_src[j]);
                            }
                            if ks > 0 {
                                let s_row = &mut s_out[ii_loc * ks..(ii_loc + 1) * ks];
                                let bal_row = &bal_cnt_bk[loc * g_s..(loc + 1) * g_s];
                                let tot_b: u32 = bal_row.iter().sum();
                                if full_small {
                                    let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                    match unbal_s_ls {
                                        Some(uls) => {
                                            let u_row = &uls[loc * g_s..(loc + 1) * g_s];
                                            if tot_b > 0 {
                                                for ai in 0..g_s {
                                                    s_row[ai].write((f64::from(bal_row[ai]) - bias) + u_row[ai]);
                                                }
                                            } else {
                                                for ai in 0..g_s {
                                                    s_row[ai].write(0.0 + u_row[ai]);
                                                }
                                            }
                                        }
                                        None => {
                                            if tot_b > 0 {
                                                for ai in 0..g_s {
                                                    s_row[ai].write(f64::from(bal_row[ai]) - bias);
                                                }
                                            } else {
                                                s_row.fill(MaybeUninit::new(0.0));
                                            }
                                        }
                                    }
                                } else {
                                    let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                    for (ai, &araw) in small_keep_raw_ref.iter().enumerate() {
                                        let ar = araw as usize;
                                        let mut v = if tot_b > 0 { f64::from(bal_row[ar]) - bias } else { 0.0 };
                                        if let Some(uls) = unbal_s_ls {
                                            v += uls[loc * g_s + ar];
                                        }
                                        s_row[ai].write(v);
                                    }
                                }
                            }
                            ii_loc += 1;
                        }
                    }
                    NodeView::Packed64 { nodes, unbal_s_ls, nr_keep: _ } => 'packed64: {
                        #[cfg(target_arch = "x86_64")]
                        if ks > 0 && full_small && g_s <= 16 {
                            if has_avx512 {
                                // SAFETY: `has_avx512` verified AVX-512F/DQ/VL+AVX2, `full_small` guarantees `ks == g_s <= 16`.
                                ii_loc = unsafe {
                                    compact_panel_packed64_avx512(
                                        nodes,
                                        unbal_s_ls.as_deref(),
                                        all_kept,
                                        keep_id_ref,
                                        row0,
                                        r,
                                        g_s,
                                        inv_gs,
                                        d_out,
                                        r_out,
                                        s_out,
                                    )
                                };
                                break 'packed64;
                            } else if has_avx2 {
                                // SAFETY: `has_avx2` verified AVX2, `full_small` guarantees `ks == g_s <= 16`.
                                ii_loc = unsafe {
                                    compact_panel_packed64_avx2(
                                        nodes,
                                        unbal_s_ls.as_deref(),
                                        all_kept,
                                        keep_id_ref,
                                        row0,
                                        r,
                                        g_s,
                                        inv_gs,
                                        d_out,
                                        r_out,
                                        s_out,
                                    )
                                };
                                break 'packed64;
                            }
                        }
                        let _ = (has_avx512, has_avx2);
                        for (loc, n) in nodes.iter().enumerate() {
                            if !all_kept && keep_id_ref[row0 + loc] == u32::MAX {
                                continue;
                            }
                            d_out[ii_loc].write(n.diag);
                            r_out[ii_loc * r].write(n.rhs[0]);
                            if r >= 2 {
                                r_out[ii_loc * r + 1].write(n.rhs[1]);
                            }
                            if ks > 0 {
                                let s_row = &mut s_out[ii_loc * ks..(ii_loc + 1) * ks];
                                let tot_b: u32 = n.bal_cnt[..g_s].iter().map(|&c| u32::from(c)).sum();
                                if full_small {
                                    let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                    match unbal_s_ls {
                                        Some(uls) => {
                                            let u_row = &uls[loc * g_s..(loc + 1) * g_s];
                                            if tot_b > 0 {
                                                for ai in 0..g_s {
                                                    s_row[ai].write((f64::from(u32::from(n.bal_cnt[ai])) - bias) + u_row[ai]);
                                                }
                                            } else {
                                                for ai in 0..g_s {
                                                    s_row[ai].write(0.0 + u_row[ai]);
                                                }
                                            }
                                        }
                                        None => {
                                            if tot_b > 0 {
                                                for ai in 0..g_s {
                                                    s_row[ai].write(f64::from(u32::from(n.bal_cnt[ai])) - bias);
                                                }
                                            } else {
                                                s_row.fill(MaybeUninit::new(0.0));
                                            }
                                        }
                                    }
                                } else {
                                    let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                    for (ai, &araw) in small_keep_raw_ref.iter().enumerate() {
                                        let ar = araw as usize;
                                        let mut v = if tot_b > 0 { f64::from(u32::from(n.bal_cnt[ar])) - bias } else { 0.0 };
                                        if let Some(uls) = unbal_s_ls {
                                            v += uls[loc * g_s + ar];
                                        }
                                        s_row[ai].write(v);
                                    }
                                }
                            }
                            ii_loc += 1;
                        }
                    }
                }
                debug_assert_eq!(ii_loc, node.nr_keep());

                let nr_keep = node.nr_keep();
                debug_assert_eq!(lens_out.len(), nr_keep);
                if nr_keep == 0 {
                    return;
                }
                if bk >= bkt_ref.n_bkt_l1 && bkt_ref.direct_l2_pairs {
                    let row1 = bkt_ref.bkt_bounds[bk + 1];
                    let l2_r0 = row0 - bkt_ref.g_l1;
                    let l2_r1 = row1 - bkt_ref.g_l1;
                    cols.reserve(nr_keep * 8);
                    vals.reserve(nr_keep * 8);
                    let mut row_sums = [0.0f64; 256];
                    let mut ii_row = 0usize;
                    for u2_lo in l2_r0..l2_r1 {
                        let g_row = bkt_ref.g_l1 + u2_lo;
                        if !all_kept && keep_id_ref[g_row] == u32::MAX {
                            continue;
                        }
                        let n_hi = bkt_ref.g_l2 - 1 - u2_lo;
                        if n_hi == 0 {
                            lens_out[ii_row] = 0;
                            ii_row += 1;
                            continue;
                        }
                        row_sums[..n_hi].fill(0.0);
                        for acc in l2_pair_accs_ref {
                            let base = (acc.row_off[u2_lo] + (u2_lo as isize + 1)) as usize;
                            let src = &acc.vals[base..base + n_hi];
                            for (dst, &v) in row_sums[..n_hi].iter_mut().zip(src) {
                                *dst += v;
                            }
                        }
                        let mut cnt = 0u32;
                        if all_kept {
                            for off in 0..n_hi {
                                let v = row_sums[off];
                                if v.abs() > EDGE_ZERO_TOL {
                                    cols.push((bkt_ref.g_l1 + u2_lo + 1 + off) as u32);
                                    vals.push(v);
                                    cnt += 1;
                                }
                            }
                        } else if no_pos_diag_dropped {
                            for off in 0..n_hi {
                                let v = row_sums[off];
                                if v.abs() > EDGE_ZERO_TOL {
                                    let hk = keep_id_ref[bkt_ref.g_l1 + u2_lo + 1 + off];
                                    debug_assert_ne!(hk, u32::MAX);
                                    cols.push(hk);
                                    vals.push(v);
                                    cnt += 1;
                                }
                            }
                        } else {
                            for off in 0..n_hi {
                                let v = row_sums[off];
                                if v.abs() > EDGE_ZERO_TOL {
                                    let hk = keep_id_ref[bkt_ref.g_l1 + u2_lo + 1 + off];
                                    if hk != u32::MAX {
                                        cols.push(hk);
                                        vals.push(v);
                                        cnt += 1;
                                    }
                                }
                            }
                        }
                        lens_out[ii_row] = cnt;
                        ii_row += 1;
                    }
                    debug_assert_eq!(ii_row, nr_keep);
                    return;
                }

                let tot_raw: usize = lists.iter().map(|v| v.len()).sum();
                if tot_raw == 0 {
                    return;
                }
                let first_keep = bkt_keep_off_ref[bk];
                sc.row_off.clear();
                sc.row_off.resize(nr_keep + 1, 0);
                let roff_p = sc.row_off.as_mut_ptr();
                let keep_p = keep_id_ref.as_ptr();
                let tot_kept = if all_kept {
                    for lst in lists {
                        for &(key, _) in lst.iter() {
                            let lo_raw = (key >> 32) as usize;
                            let r_loc = lo_raw - row0;
                            debug_assert!(r_loc < nr_keep);
                            // SAFETY: `r_loc < nr_keep` and `sc.row_off` has length `nr_keep + 1`.
                            unsafe { *roff_p.add(r_loc + 1) += 1 };
                        }
                    }
                    tot_raw
                } else if no_pos_diag_dropped {
                    let pref_keep = nl_raw > 131_072;
                    for lst in lists {
                        let lp = lst.as_ptr();
                        let llen = lst.len();
                        for idx in 0..llen {
                            // SAFETY: `idx < llen` (`lp`), `idx + 8 < llen` checked before lookahead prefetch,
                            // `lo_raw < keep_id_ref.len()`, `no_pos_diag_dropped` guarantees kept endpoints, and `r_loc < nr_keep`.
                            unsafe {
                                if pref_keep && idx + 8 < llen {
                                    let np = (*lp.add(idx + 8)).0;
                                    let nlo = (np >> 32) as usize;
                                    debug_assert!(nlo < keep_id_ref.len());
                                    #[cfg(target_arch = "x86_64")]
                                    std::arch::x86_64::_mm_prefetch(keep_p.add(nlo).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                }
                                let key = (*lp.add(idx)).0;
                                let lo_raw = (key >> 32) as usize;
                                debug_assert!(lo_raw < keep_id_ref.len());
                                let lk = *keep_p.add(lo_raw);
                                debug_assert_ne!(lk, u32::MAX);
                                let r_loc = lk as usize - first_keep;
                                debug_assert!(r_loc < nr_keep);
                                *roff_p.add(r_loc + 1) += 1;
                            }
                        }
                    }
                    tot_raw
                } else {
                    let mut kept_cnt = 0usize;
                    for lst in lists {
                        for &(key, _) in lst.iter() {
                            let lo_raw = (key >> 32) as usize;
                            let lk = keep_id_ref[lo_raw];
                            if lk != u32::MAX && keep_id_ref[key as u32 as usize] != u32::MAX {
                                let r_loc = lk as usize - first_keep;
                                debug_assert!(r_loc < nr_keep);
                                // SAFETY: `r_loc < nr_keep` and `sc.row_off` has length `nr_keep + 1`.
                                unsafe { *roff_p.add(r_loc + 1) += 1 };
                                kept_cnt += 1;
                            }
                        }
                    }
                    kept_cnt
                };
                if tot_kept == 0 {
                    return;
                }
                for row in 0..nr_keep {
                    // SAFETY: `row + 1 < nr_keep + 1 == sc.row_off.len()`.
                    unsafe {
                        let prev = *roff_p.add(row);
                        *roff_p.add(row + 1) += prev;
                    }
                }
                sc.row_cur.clear();
                sc.row_cur.extend_from_slice(&sc.row_off[..nr_keep]);
                if sc.pairs.len() < tot_kept {
                    sc.pairs.resize(tot_kept, (0, 0.0));
                }
                let pairs = &mut sc.pairs[..tot_kept];
                let rcur_p = sc.row_cur.as_mut_ptr();
                let pairs_p = pairs.as_mut_ptr();
                if all_kept {
                    let pref_pairs = tot_kept >= 16_384;
                    for lst in lists {
                        let lp = lst.as_ptr();
                        let llen = lst.len();
                        for idx in 0..llen {
                            // SAFETY: `idx < llen`, `r_loc < nr_keep`, and prefix-summed `row_cur` stays within `0..tot_kept`.
                            unsafe {
                                #[cfg(target_arch = "x86_64")]
                                if pref_pairs && idx + 8 < llen {
                                    let n_loc = (((*lp.add(idx + 8)).0 >> 32) as usize) - row0;
                                    if n_loc < nr_keep {
                                        let np = *rcur_p.add(n_loc) as usize;
                                        if np < tot_kept {
                                            std::arch::x86_64::_mm_prefetch(pairs_p.add(np).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                        }
                                    }
                                }
                                let (key, val) = *lp.add(idx);
                                let r_loc = ((key >> 32) as usize) - row0;
                                debug_assert!(r_loc < nr_keep);
                                let cur_p = rcur_p.add(r_loc);
                                let p = *cur_p as usize;
                                *cur_p = (p + 1) as u32;
                                debug_assert!(p < tot_kept);
                                *pairs_p.add(p) = (key as u32, val);
                            }
                        }
                    }
                } else if no_pos_diag_dropped {
                    let pref_keep = nl_raw > 131_072;
                    let pref_pairs = tot_kept >= 16_384;
                    for lst in lists {
                        let lp = lst.as_ptr();
                        let llen = lst.len();
                        if pref_keep {
                            for idx in 0..llen {
                                // SAFETY: `idx < llen` (`lp`), `idx + 8 < llen` checked before lookahead prefetch,
                                // `lo_raw, key as u32 < keep_id_ref.len()`, `no_pos_diag_dropped` guarantees kept endpoints, and `p < tot_kept`.
                                unsafe {
                                    if idx + 8 < llen {
                                        let np = (*lp.add(idx + 8)).0;
                                        let nlo = (np >> 32) as usize;
                                        let nhi = np as u32 as usize;
                                        debug_assert!(nlo < keep_id_ref.len() && nhi < keep_id_ref.len());
                                        #[cfg(target_arch = "x86_64")]
                                        {
                                            std::arch::x86_64::_mm_prefetch(keep_p.add(nlo).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                            std::arch::x86_64::_mm_prefetch(keep_p.add(nhi).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                        }
                                    }
                                    let (key, val) = *lp.add(idx);
                                    let lo_raw = (key >> 32) as usize;
                                    let lk = *keep_p.add(lo_raw);
                                    let hk = *keep_p.add(key as u32 as usize);
                                    debug_assert!(lk != u32::MAX && hk != u32::MAX);
                                    let r_loc = lk as usize - first_keep;
                                    debug_assert!(r_loc < nr_keep);
                                    let cur_p = rcur_p.add(r_loc);
                                    let p = *cur_p as usize;
                                    *cur_p = (p + 1) as u32;
                                    debug_assert!(p < tot_kept);
                                    *pairs_p.add(p) = (hk, val);
                                }
                            }
                        } else if pref_pairs {
                            for idx in 0..llen {
                                // SAFETY: `idx < llen`, `keep_p` and `rcur_p` bounds verified by `no_pos_diag_dropped`.
                                unsafe {
                                    #[cfg(target_arch = "x86_64")]
                                    if idx + 16 < llen {
                                        let nlo = (((*lp.add(idx + 16)).0) >> 32) as usize;
                                        let nlk = *keep_p.add(nlo) as usize;
                                        let n_loc = nlk - first_keep;
                                        debug_assert!(n_loc < nr_keep);
                                        let np = *rcur_p.add(n_loc) as usize;
                                        if np < tot_kept {
                                            std::arch::x86_64::_mm_prefetch(pairs_p.add(np).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                        }
                                    }
                                    let (key, val) = *lp.add(idx);
                                    let lo_raw = (key >> 32) as usize;
                                    let lk = *keep_p.add(lo_raw);
                                    let hk = *keep_p.add(key as u32 as usize);
                                    debug_assert!(lk != u32::MAX && hk != u32::MAX);
                                    let r_loc = lk as usize - first_keep;
                                    debug_assert!(r_loc < nr_keep);
                                    let cur_p = rcur_p.add(r_loc);
                                    let p = *cur_p as usize;
                                    *cur_p = (p + 1) as u32;
                                    debug_assert!(p < tot_kept);
                                    *pairs_p.add(p) = (hk, val);
                                }
                            }
                        } else {
                            for idx in 0..llen {
                                // SAFETY: `idx < llen`, `no_pos_diag_dropped` guarantees kept endpoints, and `p < tot_kept`.
                                unsafe {
                                    let (key, val) = *lp.add(idx);
                                    let lo_raw = (key >> 32) as usize;
                                    let lk = *keep_p.add(lo_raw);
                                    let hk = *keep_p.add(key as u32 as usize);
                                    debug_assert!(lk != u32::MAX && hk != u32::MAX);
                                    let r_loc = lk as usize - first_keep;
                                    debug_assert!(r_loc < nr_keep);
                                    let cur_p = rcur_p.add(r_loc);
                                    let p = *cur_p as usize;
                                    *cur_p = (p + 1) as u32;
                                    debug_assert!(p < tot_kept);
                                    *pairs_p.add(p) = (hk, val);
                                }
                            }
                        }
                    }
                } else {
                    for lst in lists {
                        for &(key, val) in lst.iter() {
                            let lo_raw = (key >> 32) as usize;
                            let lk = keep_id_ref[lo_raw];
                            if lk != u32::MAX {
                                let hk = keep_id_ref[key as u32 as usize];
                                if hk != u32::MAX {
                                    let r_loc = lk as usize - first_keep;
                                    debug_assert!(r_loc < nr_keep);
                                    // SAFETY: `r_loc < nr_keep` and `p < tot_kept`.
                                    unsafe {
                                        let cur_p = rcur_p.add(r_loc);
                                        let p = *cur_p as usize;
                                        *cur_p = (p + 1) as u32;
                                        debug_assert!(p < tot_kept);
                                        *pairs_p.add(p) = (hk, val);
                                    }
                                }
                            }
                        }
                    }
                }
                let max_dense_span = if nl_keep <= 65_536 { nl_keep } else { 16_384 };
                if cols.is_empty() {
                    let est_bkt = ((tot_kept / 2).max(nr_keep * 2)).min(tot_kept).min(nl_keep * 16);
                    cols.reserve(est_bkt);
                    vals.reserve(est_bkt);
                }
                for row in 0..nr_keep {
                    let s0 = sc.row_off[row] as usize;
                    let s1 = sc.row_off[row + 1] as usize;
                    lens_out[row] = merge_row_pairs(first_keep + row, nl_keep, max_dense_span, &mut pairs[s0..s1], &mut sc.dense, cols, vals);
                }
            };

            let u_ptr_p = SyncMutU32Ptr(u_ptr.as_mut_ptr());
            let exec_bkt_5b_into = |bk: usize, sc: &mut MergeScratch, cols: &mut Vec<u32>, vals: &mut Vec<f64>| {
                let _ = (&d_base_p, &s_base_p, &r_base_p, &u_ptr_p);
                let d0 = bkt_keep_off_ref[bk];
                let d1 = bkt_keep_off_ref[bk + 1];
                let s0 = bkt_s_off_ref[bk];
                let s1 = bkt_s_off_ref[bk + 1];
                let r0 = bkt_r_off_ref[bk];
                let r1 = bkt_r_off_ref[bk + 1];
                // SAFETY: bucket `bk` owns disjoint ranges `[d0..d1]`, `[s0..s1]`, `[r0..r1]`, and `u_ptr[d0 + 1 .. d1 + 1]`.
                let (d_o, s_o, r_o, lens_o) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(d_base_p.0.add(d0), d1 - d0),
                        if ks > 0 {
                            std::slice::from_raw_parts_mut(s_base_p.0.add(s0), s1 - s0)
                        } else {
                            &mut [][..]
                        },
                        std::slice::from_raw_parts_mut(r_base_p.0.add(r0), r1 - r0),
                        std::slice::from_raw_parts_mut(u_ptr_p.0.add(d0 + 1), d1 - d0),
                    )
                };
                run_bkt_5b_into(bk, &node_views[bk], &per_bkt_pairs[bk], d_o, s_o, r_o, lens_o, cols, vals, sc);
            };
            let nt_b = if pool.threads() <= 1 || n_bkt <= 1 {
                1
            } else {
                pool.rayon().map_or(1, |rp| rp.current_num_threads().min(n_bkt))
            };
            if nt_b <= 1 {
                let tot_raw_all: usize = per_bkt_pairs.iter().flat_map(|ls| ls.iter()).map(|s| s.len()).sum();
                let est_cap = tot_raw_all.max(nl_keep * 2).min(2_500_000);
                let mut u_col_s = par::take_u32_empty(est_cap)?;
                let mut u_val_s = par::take_f64_empty(est_cap)?;
                let mut sc = MergeScratch::default();
                let mut over = false;
                for bk in 0..n_bkt {
                    exec_bkt_5b_into(bk, &mut sc, &mut u_col_s, &mut u_val_s);
                    if u_col_s.len() > 2_500_000 {
                        over = true;
                        break;
                    }
                }
                (Some((u_col_s, u_val_s)), false, None, over)
            } else {
                let rp = pool.rayon().expect("nt_b > 1 implies rayon pool");
                let mut out: Vec<MaybeUninit<(Vec<u32>, Vec<f64>)>> = Vec::with_capacity(n_bkt);
                // SAFETY: every slot `0..n_bkt` is initialized in Phase 1 and dropped in Phase 3 before `out` drops.
                unsafe { out.set_len(n_bkt) };
                let out_p = SyncMutPtr(out.as_mut_ptr());
                let mut bkt_spans: Vec<(usize, usize)> = vec![(0, 0); n_bkt];
                let bkt_spans_p = SyncMutPtr(bkt_spans.as_mut_ptr());
                let u_col_u_slot = std::sync::Mutex::new(None::<Vec<MaybeUninit<u32>>>);
                let u_val_u_slot = std::sync::Mutex::new(None::<Vec<MaybeUninit<f64>>>);
                let alloc_err = std::sync::Mutex::new(None::<RfError>);
                let u_col_raw = std::sync::atomic::AtomicUsize::new(0);
                let u_val_raw = std::sync::atomic::AtomicUsize::new(0);
                let over_flag = std::sync::atomic::AtomicBool::new(false);
                let bar = par::SpinBarrier::new(nt_b);
                rp.broadcast(|bctx| {
                    let _ = (&out_p, &bkt_spans_p, &u_ptr_p);
                    let tid = bctx.index();
                    if tid < nt_b {
                        let mut sc = MergeScratch::default();
                        let mut bk = tid;
                        while bk < n_bkt {
                            let mut cols = Vec::new();
                            let mut vals = Vec::new();
                            exec_bkt_5b_into(bk, &mut sc, &mut cols, &mut vals);
                            // SAFETY: `bk` is unique to `tid` within `0..n_bkt`.
                            unsafe { (*out_p.0.add(bk)).write((cols, vals)) };
                            bk += nt_b;
                        }
                        bar.wait();
                        if tid == 0 {
                            // SAFETY: Phase 1 finished writing `u_ptr[1..=nl_keep]` and `out[0..n_bkt]`; `tid == 0` is exclusive between barriers.
                            unsafe {
                                let mut tot_u = 0u32;
                                for row in 1..=nl_keep {
                                    let p = u_ptr_p.0.add(row);
                                    tot_u += *p;
                                    *p = tot_u;
                                }
                                let tot_e = tot_u as usize;
                                let mut off = 0usize;
                                for bk in 0..n_bkt {
                                    let len = (*out_p.0.add(bk)).assume_init_ref().0.len();
                                    *bkt_spans_p.0.add(bk) = (off, len);
                                    off += len;
                                }
                                debug_assert_eq!(off, tot_e);
                                if tot_e > 2_500_000 {
                                    over_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                } else {
                                    match par::take_u32_uninit(tot_e) {
                                        Ok(mut uc) => match par::take_f64_uninit(tot_e) {
                                            Ok(mut uv) => {
                                                u_col_raw.store(uc.as_mut_ptr().cast::<u32>() as usize, std::sync::atomic::Ordering::Relaxed);
                                                u_val_raw.store(uv.as_mut_ptr().cast::<f64>() as usize, std::sync::atomic::Ordering::Relaxed);
                                                *u_col_u_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(uc);
                                                *u_val_u_slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(uv);
                                            }
                                            Err(e) => {
                                                par::recycle_u32_uninit(uc);
                                                *alloc_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                                            }
                                        },
                                        Err(e) => {
                                            *alloc_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(e);
                                        }
                                    }
                                }
                            }
                        }
                        bar.wait();
                        let uc_addr = u_col_raw.load(std::sync::atomic::Ordering::Relaxed);
                        let uv_addr = u_val_raw.load(std::sync::atomic::Ordering::Relaxed);
                        let skip = over_flag.load(std::sync::atomic::Ordering::Relaxed) || uc_addr == 0 || uv_addr == 0;
                        let uc_dst = uc_addr as *mut u32;
                        let uv_dst = uv_addr as *mut f64;
                        let mut bk = tid;
                        while bk < n_bkt {
                            // SAFETY: `bk` is unique to `tid`, initialized in Phase 1, copied to disjoint `[s..s+len]`, and dropped here once.
                            unsafe {
                                if !skip {
                                    let (cols, vals) = (*out_p.0.add(bk)).assume_init_ref();
                                    let (s, _) = *bkt_spans_p.0.add(bk);
                                    std::ptr::copy_nonoverlapping(cols.as_ptr(), uc_dst.add(s), cols.len());
                                    std::ptr::copy_nonoverlapping(vals.as_ptr(), uv_dst.add(s), vals.len());
                                }
                                (*out_p.0.add(bk)).assume_init_drop();
                            }
                            bk += nt_b;
                        }
                    }
                });
                let err_opt = alloc_err.into_inner().unwrap_or_else(|e| e.into_inner());
                let over = over_flag.load(std::sync::atomic::Ordering::Relaxed);
                let cv_opt = if !over && err_opt.is_none() {
                    let uc = u_col_u_slot.into_inner().unwrap_or_else(|e| e.into_inner()).expect("u_col_u");
                    let uv = u_val_u_slot.into_inner().unwrap_or_else(|e| e.into_inner()).expect("u_val_u");
                    // SAFETY: every slot of `0..tot_e` was copied across the `nt_b` strided tasks.
                    Some((unsafe { par::assume_init(uc) }, unsafe { par::assume_init(uv) }))
                } else {
                    None
                };
                (cv_opt, true, err_opt, over)
            }
        };
        drop(nodes);
        drop(all_pair_bkts);
        drop(l2_pair_accs);
        par::recycle_u32(keep_id);

        let tot_e = if u_ptr_prefixed {
            u_ptr[nl_keep] as usize
        } else {
            let mut tot_u = 0u32;
            for p in &mut u_ptr[1..] {
                tot_u += *p;
                *p = tot_u;
            }
            tot_u as usize
        };
        if fused_err_opt.is_some() || over_edge_limit || tot_e > 2_500_000 {
            if let Some((uc, uv)) = fused_cv_opt {
                par::recycle_u32(uc);
                par::recycle_f64(uv);
            }
            par::recycle_u32(u_ptr);
            par::recycle_f64_uninit(diag_l_keep_u);
            par::recycle_f64_uninit(s_ls_keep_u);
            par::recycle_f64_uninit(rhs_keep_u);
            if let Some(al) = alive {
                par::recycle_u8(al);
            }
            par::recycle_u32(cnt_l1);
            if let Some(c2) = cnt_l2 {
                par::recycle_u32(c2);
            }
            if let Some(e) = fused_err_opt {
                return Err(e);
            }
            return Ok(None);
        }
        // SAFETY: all kept slots in `diag_l_keep_u`, `s_ls_keep_u`, and `rhs_keep_u` were initialized in `run_bkt_5b_into` and above.
        let diag_l_keep = unsafe { par::assume_init(diag_l_keep_u) };
        let s_ls_keep = unsafe { par::assume_init(s_ls_keep_u) };
        let rhs_keep = unsafe { par::assume_init(rhs_keep_u) };

        let (u_col, u_val) = fused_cv_opt.expect("fused_cv_opt");
        debug_assert_eq!(u_col.len(), tot_e);
        debug_assert_eq!(u_val.len(), tot_e);
        (diag_l_keep, s_ls_keep, rhs_keep, u_ptr, u_col, u_val)
    };
    if has_l2 && 2 * u_col.len() as u64 + nl_keep as u64 > 4 * n_kept as u64 {
        par::recycle_u32(u_col);
        par::recycle_f64(u_val);
        par::recycle_f64(diag_l_keep);
        par::recycle_f64(s_ls_keep);
        par::recycle_f64(rhs_keep);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(cnt_l1);
        if let Some(c2) = cnt_l2 {
            par::recycle_u32(c2);
        }
        return Ok(None);
    }

    // 6. Exact pairwise DoF matching `dof::estimate_dof` in original `term_roles` absorb order.
    let role_g = |role: PanelRole| -> usize {
        match role {
            PanelRole::Fe0 => g0,
            PanelRole::Small => g_s,
            PanelRole::Large1 => active_l1,
            PanelRole::Large2 => active_l2,
        }
    };
    let mut slots: Vec<DofSlot> = term_roles
        .iter()
        .enumerate()
        .map(|(q, &role)| DofSlot {
            k: role_g(role) as u64,
            m: if q == 0 { 0 } else { 1 },
            exact: q == 0,
            nested: false,
        })
        .collect();
    if spec.dof.pairwise || spec.dof.firstpair {
        let mut pairs = Vec::new();
        'outer: for a in 0..nfac {
            for b in a + 1..nfac {
                pairs.push((a, b));
                if spec.dof.firstpair {
                    break 'outer;
                }
            }
        }
        let comp_fe0_small = |stop_at: usize| -> u64 {
            let stop_at = stop_at.max(1);
            if g_s <= stop_at {
                return g_s as u64;
            }
            let mut parent = [0u32; 64];
            for a in 0..g_s {
                parent[a] = a as u32;
            }
            let mut comps = g_s;
            for a in 0..g_s {
                for b in a + 1..g_s {
                    if tot_small.s_ss[a * g_s + b] < 0.0 && uf_union_stop(&mut parent[..g_s], a as u32, b as u32, &mut comps, stop_at) {
                        return stop_at as u64;
                    }
                }
            }
            comps as u64
        };
        let uf_components_upper_csr = |row_start: usize, row_end: usize, col_hi: usize, stop_movers: usize| -> usize {
            let n_v = row_end - row_start;
            let n_e = (u_ptr[row_end] - u_ptr[row_start]) as usize;
            let take_init_parent = || -> Vec<u32> {
                match par::take_u32_uninit(n_v) {
                    Ok(mut v) => {
                        for (idx, slot) in v.iter_mut().enumerate() {
                            slot.write(idx as u32);
                        }
                        // SAFETY: every slot of `0..n_v` initialized above.
                        unsafe { par::assume_init(v) }
                    }
                    Err(_) => (0..n_v as u32).collect(),
                }
            };
            assert!(row_start <= row_end && row_end < u_ptr.len() && (u_ptr[row_end] as usize) <= u_col.len());
            if pool.threads() > 1 && n_v >= 16_384 && n_e >= 65_536 {
                let nt_u = pool.threads().min(4);
                let base_e = u_ptr[row_start] as usize;
                let mut r_bounds = Vec::with_capacity(nt_u + 1);
                r_bounds.push(row_start);
                for t in 1..nt_u {
                    let target = base_e + (t * n_e) / nt_u;
                    let off = u_ptr[row_start..row_end].partition_point(|&p| (p as usize) < target);
                    r_bounds.push((row_start + off).min(row_end));
                }
                r_bounds.push(row_end);
                let mut parts: Vec<(Vec<u32>, usize)> = par::par_map_strided(pool, nt_u, |t| {
                    let mut p = take_init_parent();
                    let mut comps = n_v;
                    let r0 = r_bounds[t];
                    let r1 = r_bounds[t + 1];
                    let p_ptr = p.as_mut_ptr();
                    let u_ptr_p = u_ptr.as_ptr();
                    let u_col_p = u_col.as_ptr();
                    // SAFETY: `r0 <= r1 <= row_end < u_ptr.len()`, `u_ptr[row_end] as usize <= u_col.len()`, and `p.len() == n_v`.
                    'edge_loop: for i in r0..r1 {
                        let (p0, p1) = unsafe { (*u_ptr_p.add(i) as usize, *u_ptr_p.add(i + 1) as usize) };
                        if p0 == p1 {
                            continue;
                        }
                        let ui = (i - row_start) as u32;
                        let mut r0_uf = unsafe { uf_find_fast(p_ptr, ui) };
                        for e in p0..p1 {
                            let c = unsafe { *u_col_p.add(e) as usize };
                            if c < col_hi {
                                let v = (c - row_start) as u32;
                                debug_assert!((v as usize) < n_v);
                                if unsafe { *p_ptr.add(v as usize) } == r0_uf {
                                    continue;
                                }
                                let rv = unsafe { uf_find_fast(p_ptr, v) };
                                if rv != r0_uf {
                                    if r0_uf < rv {
                                        unsafe { *p_ptr.add(rv as usize) = r0_uf };
                                    } else {
                                        unsafe { *p_ptr.add(r0_uf as usize) = rv };
                                        r0_uf = rv;
                                    }
                                    comps -= 1;
                                    if comps <= 1 {
                                        break 'edge_loop;
                                    }
                                }
                            }
                        }
                    }
                    (p, comps)
                });
                let min_idx = parts
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, (_, c))| *c)
                    .map_or(0, |(idx, _)| idx);
                let (mut parent, mut comps_movers) = parts.swap_remove(min_idx);
                if comps_movers <= stop_movers {
                    for (p_t, _) in parts {
                        par::recycle_u32(p_t);
                    }
                    par::recycle_u32(parent);
                    return comps_movers;
                }
                let mut stopped = false;
                for (p_t, _) in parts {
                    if !stopped {
                        for (u, &root) in p_t.iter().enumerate() {
                            if root != u as u32 && uf_union_stop(&mut parent, u as u32, root, &mut comps_movers, stop_movers) {
                                stopped = true;
                                break;
                            }
                        }
                    }
                    par::recycle_u32(p_t);
                }
                par::recycle_u32(parent);
                comps_movers
            } else {
                let mut parent = take_init_parent();
                let mut comps_movers = n_v;
                let p_ptr = parent.as_mut_ptr();
                let u_ptr_p = u_ptr.as_ptr();
                let u_col_p = u_col.as_ptr();
                // SAFETY: `row_start <= row_end < u_ptr.len()`, `u_ptr[row_end] as usize <= u_col.len()`, and `parent.len() == n_v`.
                'edge_uf: for i in row_start..row_end {
                    let (p0, p1) = unsafe { (*u_ptr_p.add(i) as usize, *u_ptr_p.add(i + 1) as usize) };
                    if p0 == p1 {
                        continue;
                    }
                    let ui = (i - row_start) as u32;
                    let mut r0_uf = unsafe { uf_find_fast(p_ptr, ui) };
                    for e in p0..p1 {
                        let c = unsafe { *u_col_p.add(e) as usize };
                        if c < col_hi {
                            let v = (c - row_start) as u32;
                            debug_assert!((v as usize) < n_v);
                            if unsafe { *p_ptr.add(v as usize) } == r0_uf {
                                continue;
                            }
                            let rv = unsafe { uf_find_fast(p_ptr, v) };
                            if rv != r0_uf {
                                if r0_uf < rv {
                                    unsafe { *p_ptr.add(rv as usize) = r0_uf };
                                } else {
                                    unsafe { *p_ptr.add(r0_uf as usize) = rv };
                                    r0_uf = rv;
                                }
                                comps_movers -= 1;
                                if comps_movers <= stop_movers {
                                    break 'edge_uf;
                                }
                            }
                        }
                    }
                }
                par::recycle_u32(parent);
                comps_movers
            }
        };
        let comp_fe0_l1 = |stop_at: usize| -> u64 {
            let stop_at = stop_at.max(1);
            if active_l1 <= stop_at {
                return active_l1 as u64;
            }
            let stayers = active_l1 - nl_keep_l1;
            let stop_movers = if stop_at > stayers { stop_at - stayers } else { 1 };
            if nl_keep_l1 == 0 {
                return active_l1 as u64;
            }
            if nl_keep_l1 <= stop_movers {
                return (nl_keep_l1 + stayers).max(stop_at) as u64;
            }
            let comps_movers = uf_components_upper_csr(0, nl_keep_l1, nl_keep_l1, stop_movers);
            (comps_movers + stayers).max(stop_at) as u64
        };
        let comp_fe0_l2 = |stop_at: usize| -> u64 {
            let stop_at = stop_at.max(1);
            if active_l2 <= stop_at {
                return active_l2 as u64;
            }
            let stayers = active_l2 - nl_keep_l2;
            let stop_movers = if stop_at > stayers { stop_at - stayers } else { 1 };
            if nl_keep_l2 == 0 {
                return active_l2 as u64;
            }
            if nl_keep_l2 <= stop_movers {
                return (nl_keep_l2 + stayers).max(stop_at) as u64;
            }
            let comps_movers = uf_components_upper_csr(nl_keep_l1, nl_keep, nl_keep, stop_movers);
            (comps_movers + stayers).max(stop_at) as u64
        };

        for (pair_idx, &(qa, qb)) in pairs.iter().enumerate() {
            let stop_at = if pair_idx > 0 {
                let mb = slots[qb].m.max(1);
                if (role_g(term_roles[qa]).min(role_g(term_roles[qb])) as u64) <= mb {
                    continue;
                }
                mb as usize
            } else {
                1usize
            };
            let ra = term_roles[qa];
            let rb = term_roles[qb];
            let (r_lo, r_hi) = match (ra, rb) {
                (PanelRole::Fe0, x) | (x, PanelRole::Fe0) => (PanelRole::Fe0, x),
                (PanelRole::Small, x) | (x, PanelRole::Small) => (PanelRole::Small, x),
                _ => (PanelRole::Large1, PanelRole::Large2),
            };
            let m_val = match (r_lo, r_hi) {
                (PanelRole::Fe0, PanelRole::Large1) => comp_fe0_l1(stop_at),
                (PanelRole::Fe0, PanelRole::Large2) => comp_fe0_l2(stop_at),
                (PanelRole::Fe0, PanelRole::Small) => comp_fe0_small(stop_at),
                (PanelRole::Small, PanelRole::Large1) => match mask_l1 {
                    Some(ref m) => components_small_large(g_s, m, stop_at),
                    None => connected_small_large_dof(g_s, active_l1, stop_at),
                },
                (PanelRole::Small, PanelRole::Large2) => match mask_l2 {
                    Some(ref m) => components_small_large(g_s, m, stop_at),
                    None => connected_small_large_dof(g_s, active_l2, stop_at),
                },
                (PanelRole::Large1, PanelRole::Large2) => {
                    if let Some(c) = comp_l1_l2 {
                        c.max(stop_at as u64)
                    } else {
                        let fl1 = buf_fu_l1.as_deref().expect("fu_l1");
                        let fl2 = buf_fu_l2.as_deref().expect("fu_l2");
                        let c2 = cnt_l2.as_deref().expect("cnt_l2");
                        components_large1_large2(alive.as_deref(), fl1, fl2, &cnt_l1, c2, active_l1, active_l2, stop_at, pool)
                    }
                }
                _ => unreachable!("duplicate panel roles"),
            };
            slots[qb].m = slots[qb].m.max(m_val);
            if pair_idx == 0 {
                slots[qb].exact = true;
            }
        }
    }
    RawBufs::recycle_u32(buf_fu_l1);
    RawBufs::recycle_u32(buf_fu_l2);
    if let Some(al) = alive {
        par::recycle_u8(al);
    }
    par::recycle_u32(cnt_l1);
    if let Some(c2) = cnt_l2 {
        par::recycle_u32(c2);
    }

    let df_a_initial: u64 = slots.iter().map(|s| s.k).sum();
    let df_a_redundant: u64 = slots.iter().map(|s| s.m).sum();
    let dof = Dof {
        slots,
        df_a: df_a_initial - df_a_redundant,
        df_a_initial,
        df_a_redundant,
        df_a_nested: 0,
        groupvar: None,
    };

    // 7. Build EisenstatSsor and solve normal equations directly via `solve_columns_with_q`.
    let Some(cs) = build_col_stats_shifted(n_kept, r, &c0, &tot_small.sum_d, &tot_small.sum_d2, &tot_small.sum_raw2) else {
        par::recycle_u32(u_col);
        par::recycle_f64(u_val);
        par::recycle_f64(diag_l_keep);
        par::recycle_f64(s_ls_keep);
        par::recycle_f64(rhs_keep);
        return Ok(None);
    };
    symmetrize_upper_in_place(&mut tot_small.g_xx, r);
    symmetrize_upper_in_place(&mut tot_small.b1_gram, r);

    let small_keep: Vec<u32> = (0..ks as u32).collect();
    let large_keep: Vec<u32> = (ks as u32..m_keep as u32).collect();
    let es = if !has_l2 {
        if nl_keep >= 4_096 {
            let (is_exp, adj_opt) = eisenstat::is_expander_upper_with_adj_par(&u_ptr, &u_col, pool);
            if !is_exp && min_nl > 0 {
                par::recycle_u32(u_col);
                par::recycle_f64(u_val);
                par::recycle_f64(diag_l_keep);
                par::recycle_f64(s_ls_keep);
                par::recycle_f64(rhs_keep);
                return Ok(None);
            }
            EisenstatSsor::from_joint_large_upper_no_peel_no_ic0_with_adj(
                m_keep,
                small_keep,
                large_keep,
                &s_ss_keep,
                &s_ls_keep,
                u_ptr,
                u_col,
                u_val,
                &diag_l_keep,
                adj_opt,
                pool,
            )
        } else {
            let (is_exp, adj_opt) = eisenstat::is_expander_upper_with_adj_pos_par(&u_ptr, &u_col, pool);
            if !is_exp && min_nl > 0 {
                par::recycle_u32(u_col);
                par::recycle_f64(u_val);
                par::recycle_f64(diag_l_keep);
                par::recycle_f64(s_ls_keep);
                par::recycle_f64(rhs_keep);
                return Ok(None);
            }
            EisenstatSsor::from_joint_large_upper_with_adj_pos(
                m_keep,
                small_keep,
                large_keep,
                &s_ss_keep,
                &s_ls_keep,
                u_ptr,
                u_col,
                u_val,
                &diag_l_keep,
                adj_opt,
                pool,
            )
        }
    } else {
        let adj = if pool.threads() <= 1 || u_col.len() < 65_536 {
            Some(eisenstat::build_upper_adj(&u_ptr, &u_col))
        } else {
            None
        };
        EisenstatSsor::from_joint_large_upper_no_peel_with_adj(
            m_keep,
            small_keep,
            large_keep,
            &s_ss_keep,
            &s_ls_keep,
            u_ptr,
            u_col,
            u_val,
            &diag_l_keep,
            adj,
            pool,
        )
    };
    par::recycle_f64(diag_l_keep);
    par::recycle_f64(s_ls_keep);

    let t_solve = Instant::now();
    let mut ss0 = Vec::with_capacity(r);
    let mut ss1 = Vec::with_capacity(r);
    let mut active = Vec::with_capacity(r);
    for j in 0..r {
        let s0 = if cs.wss[j] > 1e-15 * tot_small.sum_raw2[j] { cs.wss[j] } else { 0.0 };
        ss0.push(s0);
        ss1.push((tot_small.g_xx[j * r + j] - tot_small.b1_gram[j * r + j]).max(0.0));
        active.push(s0 > 0.0);
    }

    let mut x = par::take_f64_zeroed(m_keep * r, pool)?;
    let mut q_sym = vec![0.0f64; r * r];
    let base_xbr = [0.0f64; 4];
    let allow_stall = !has_l2;
    let out_res = es.solve_columns_with_q(
        m_keep,
        &rhs_keep,
        &mut x,
        &active,
        &base_xbr[..r],
        &ss1,
        &ss0,
        spec.tol,
        spec.maxiter,
        0,
        spec.maxiter,
        allow_stall,
        Some(&mut q_sym),
        pool,
        ctx,
    );
    par::recycle_f64(rhs_keep);
    par::recycle_f64(x);
    let out = out_res?;
    if out.stalled || !out.q_computed {
        return Ok(None);
    }

    let Some((gram_s, ss_s)) = solve::compute_schur_gram(&tot_small.g_xx, &tot_small.b1_gram, &q_sym, Some(&ss0), r) else {
        return Ok(None);
    };
    let Some(res) = ols::finish_unadjusted_from_gram(
        n_kept,
        r - 1,
        num_singletons,
        true,
        spec,
        &dof,
        &cs,
        gram_s,
        &ss_s,
        out.iters.max(1),
    )? else {
        return Ok(None);
    };
    if ctx.verbose >= 2 {
        ctx.log(&format!(
            "{log_prefix}{} (n={n_kept}, sing={num_singletons}, nl={}, peeled={}, nnz_l={}, ks={ks}, iters={}) in {:.4}s",
            if es.has_ic0() { " [ic0]" } else { "" },
            es.large_len(),
            es.peeled_len(),
            es.nnz_l(),
            out.iters,
            t_solve.elapsed().as_secs_f64()
        ));
    }
    Ok(Some(PanelOlsOut {
        n_kept,
        num_singletons,
        dropped_0based,
        res,
    }))
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct FactBNode64 {
    diag: f64,
    n_mover: u32,
    _pad: u32,
    rhs: [f64; 2],
    bal_cnt: [u16; 16],
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn add_bal_mask_u16_inline(dst: *mut u16, mask: u16) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees AVX2 enabled and `dst` points to a 32-byte aligned `[u16; 16]`.
    unsafe {
        let bits = _mm256_setr_epi16(
            1,
            2,
            4,
            8,
            16,
            32,
            64,
            128,
            256,
            512,
            1024,
            2048,
            4096,
            8192,
            16384,
            i16::MIN,
        );
        let m = _mm256_set1_epi16(mask as i16);
        let hit = _mm256_cmpeq_epi16(_mm256_and_si256(m, bits), bits);
        let inc = _mm256_srli_epi16::<15>(hit);
        let cur = _mm256_load_si256(dst as *const __m256i);
        _mm256_store_si256(dst as *mut __m256i, _mm256_adds_epu16(cur, inc));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn add_bal_mask_u16_avx2(dst: *mut u16, mask: u16) {
    // SAFETY: AVX2 enabled by target_feature and caller guarantees 32-byte aligned `[u16; 16]`.
    unsafe {
        add_bal_mask_u16_inline(dst, mask);
    }
}

#[inline(always)]
fn add_bal_mask_u16(dst: &mut [u16; 16], g_s: usize, mask: u64, avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 && g_s <= 16 {
        // SAFETY: `avx2` verified AVX2 support and `dst` is within `PanelNode64` / `FactBNode64` (32-byte aligned at +32).
        unsafe { add_bal_mask_u16_avx2(dst.as_mut_ptr(), mask as u16) };
        return;
    }
    let _ = avx2;
    let mut m = mask;
    while m != 0 {
        let a = m.trailing_zeros() as usize;
        m &= m - 1;
        if a < g_s {
            dst[a] = dst[a].saturating_add(1);
        }
    }
}

trait FactBSink<const R: usize> {
    #[inline(always)]
    fn prefetch_l1(&self, _u1: usize) {}
    #[inline(always)]
    fn supports_fast10_nocall(&self) -> bool {
        false
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_factb_node_l1_k10_avx2(&mut self, u: usize, diag: f64, mp: u32, rhs: [f64; R], bal_yr_mask: u64) -> bool {
        self.push_factb_node_l1(u, diag, mp, rhs, bal_yr_mask);
        true
    }
    fn push_factb_node_l1(&mut self, u: usize, diag: f64, mp: u32, rhs: [f64; R], bal_yr_mask: u64);
    fn push_factb_unbal_ls_l1(&mut self, u: usize, col: u8, val: f64);
}

impl<const R: usize> FactBSink<R> for DirectNodeSink {
    #[inline(always)]
    fn prefetch_l1(&self, u1: usize) {
        NodeSink::<R>::prefetch_l1(self, u1);
    }

    #[inline(always)]
    fn push_factb_node_l1(&mut self, u: usize, diag: f64, _mp: u32, rhs: [f64; R], bal_yr_mask: u64) {
        self.push_node_l1(u, diag, rhs, bal_yr_mask);
    }

    #[inline(always)]
    fn push_factb_unbal_ls_l1(&mut self, u: usize, col: u8, val: f64) {
        <Self as NodeSink<R>>::push_unbal_ls_l1(self, u, col, val);
    }
}

impl<const R: usize> FactBSink<R> for BktNodeSink<R, u32> {
    #[inline(always)]
    fn push_factb_node_l1(&mut self, u: usize, diag: f64, _mp: u32, rhs: [f64; R], bal_yr_mask: u64) {
        self.push_node_l1(u, diag, rhs, bal_yr_mask);
    }

    #[inline(always)]
    fn push_factb_unbal_ls_l1(&mut self, u: usize, col: u8, val: f64) {
        <Self as NodeSink<R>>::push_unbal_ls_l1(self, u, col, val);
    }
}

struct FactBNode64Sink<'a> {
    nodes: &'a mut [FactBNode64],
    /// Packed `(key = (u << 8) | col, val)` avoids 3-byte tuple padding and 4+1+8->16B STLF stalls on push.
    unbal_ls: Vec<(u64, f64)>,
    g_s: usize,
    avx2: bool,
}

impl<const R: usize> FactBSink<R> for FactBNode64Sink<'_> {
    #[inline(always)]
    fn prefetch_l1(&self, u1: usize) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `u1 < self.nodes.len()`.
        unsafe {
            std::arch::x86_64::_mm_prefetch(self.nodes.as_ptr().add(u1).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = u1;
    }

    #[inline(always)]
    fn supports_fast10_nocall(&self) -> bool {
        true
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn push_factb_node_l1_k10_avx2(&mut self, u: usize, diag: f64, mp: u32, rhs: [f64; R], bal_yr_mask: u64) -> bool {
        use std::arch::x86_64::*;
        let Some(n) = self.nodes.get_mut(u) else {
            return false;
        };
        n.diag += diag;
        n.n_mover += mp;
        // SAFETY: `R == 2`, `n.rhs` has 2 `f64`, AVX2 enabled, and `bal_cnt` is 32-byte aligned at +32.
        unsafe {
            let rp = n.rhs.as_mut_ptr();
            _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), _mm_loadu_pd(rhs.as_ptr())));
            add_bal_mask_u16_inline(n.bal_cnt.as_mut_ptr(), bal_yr_mask as u16);
        }
        true
    }

    #[inline(always)]
    fn push_factb_node_l1(&mut self, u: usize, diag: f64, mp: u32, rhs: [f64; R], bal_yr_mask: u64) {
        debug_assert_eq!(R, 2);
        let n = &mut self.nodes[u];
        n.diag += diag;
        n.n_mover += mp;
        n.rhs[0] += rhs[0];
        if R >= 2 {
            n.rhs[1] += rhs[1];
        }
        if bal_yr_mask != 0 {
            add_bal_mask_u16(&mut n.bal_cnt, self.g_s, bal_yr_mask, self.avx2);
        }
    }

    #[inline(always)]
    fn push_factb_unbal_ls_l1(&mut self, u: usize, col: u8, val: f64) {
        vec_push_fast(&mut self.unbal_ls, (((u as u64) << 8) | u64::from(col), val));
    }
}

enum FactBNodesOut {
    Packed64 {
        raw: Vec<f64>,
        ptr_off: usize,
        len: usize,
        unbal_ls: Vec<(u64, f64)>,
        nl_keep: usize,
    },
    Generic(NodesOut),
}

impl FactBNodesOut {
    fn nl_keep(&self) -> usize {
        match self {
            Self::Packed64 { nl_keep, .. } => *nl_keep,
            Self::Generic(n) => n.nr_keep_sums().0,
        }
    }
}

struct FactBPassOut {
    tot_small: SmallAcc,
    nodes: FactBNodesOut,
    b_entries: Vec<u32>,
    b_lens: Vec<u8>,
    b_inv_k: Vec<f64>,
    n_bkt: usize,
    bkt_shift: u32,
}

#[allow(clippy::too_many_arguments)]
fn run_factb_task_r<const R: usize, S: FactBSink<R>>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: Option<&mut Vec<u32>>,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if R == 2 && par::has_avx512() {
        // SAFETY: `par::has_avx512()` verified AVX-512F/DQ/VL + AVX2 + FMA support.
        return unsafe {
            run_factb_task_r_avx512::<R, S>(
                seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0,
            )
        };
    }
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
        return unsafe {
            run_factb_task_r_avx2::<R, S>(
                seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0,
            )
        };
    }
    run_factb_task_r_inner::<R, false, false, S, NoopK10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0, NoopK10Acc,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_factb_task_r_avx512<const R: usize, S: FactBSink<R>>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: Option<&mut Vec<u32>>,
) -> bool {
    let k10_acc = unsafe { Avx512K10Acc::new(c0.as_ptr()) };
    run_factb_task_r_inner::<R, true, true, S, Avx512K10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0, k10_acc,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_factb_task_r_avx2<const R: usize, S: FactBSink<R>>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: Option<&mut Vec<u32>>,
) -> bool {
    run_factb_task_r_inner::<R, true, false, S, NoopK10Acc>(
        seg_range, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0, NoopK10Acc,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_factb_seg_slow_r<const R: usize, S: FactBSink<R>>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    full_s_mask: u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: Option<&mut Vec<u32>>,
    sc_opt: &mut Option<SegScratch>,
) -> bool {
    let mut seg_sum = [0.0f64; R];
    let sc = sc_opt.get_or_insert_with(SegScratch::default);
    sc.d_buf.clear();
    sc.cs.clear();
    sc.cl1.clear();
    let mut seg_s_mask = 0u64;
    if full_seg {
        for idx in r0..r1 {
            let cs = map_s[fu_s[idx] as usize];
            sc.cs.push(cs);
            seg_s_mask |= 1u64 << (cs as usize);
            sc.cl1.push(map_l1[fu_l1[idx] as usize]);
            let zrow = &model[idx * R..(idx + 1) * R];
            let mut dr = [0.0f64; R];
            for j in 0..R {
                let z = zrow[j];
                let d = z - c0_arr[j];
                dr[j] = d;
                sc.d_buf.push(d);
                loc_sum_d[j] += d;
                loc_sum_raw2[j] += z * z;
                seg_sum[j] += d;
            }
            for a in 0..R {
                let da = dr[a];
                for b in a..R {
                    loc_g_xx[a][b] += da * dr[b];
                }
            }
        }
    } else {
        let Some(al) = alive else { return false };
        for idx in r0..r1 {
            if al[idx] == 0 {
                continue;
            }
            let cs = map_s[fu_s[idx] as usize];
            sc.cs.push(cs);
            seg_s_mask |= 1u64 << (cs as usize);
            sc.cl1.push(map_l1[fu_l1[idx] as usize]);
            let zrow = &model[idx * R..(idx + 1) * R];
            let mut dr = [0.0f64; R];
            for j in 0..R {
                let z = zrow[j];
                let d = z - c0_arr[j];
                dr[j] = d;
                sc.d_buf.push(d);
                loc_sum_d[j] += d;
                loc_sum_raw2[j] += z * z;
                seg_sum[j] += d;
            }
            for a in 0..R {
                let da = dr[a];
                for b in a..R {
                    loc_g_xx[a][b] += da * dr[b];
                }
            }
        }
    }
    let k1 = classify_u32(&sc.cl1, &mut sc.tmp_u32, &mut sc.u1, &mut sc.m1);
    if !matches!(k1, DistinctKind::One) && k > 15 {
        return false;
    }
    // SAFETY: `1 <= k <= 32`.
    let inv_k = unsafe { *INV_K_LUT.get_unchecked(k) };
    let mut seg_mean = [0.0f64; R];
    for j in 0..R {
        seg_mean[j] = seg_sum[j] * inv_k;
        let rb1 = (k as f64) * c0_arr[j] + seg_sum[j];
        loc_b1sq[j] += (rb1 * rb1) * inv_k;
    }
    for a in 0..R {
        let ma = seg_mean[a];
        for b in a..R {
            loc_b1_gram[a][b] += ma * seg_sum[b];
        }
    }
    let bal_s = g_s >= 2 && k == g_s && seg_s_mask == full_s_mask;
    let has_multi_s = !seg_s_mask.is_power_of_two();
    let h_s = if bal_s {
        *loc_bal_s_cnt += 1;
        g_s
    } else if has_multi_s {
        for &cs_u in &sc.cs {
            sc.seg_cnt_s[cs_u as usize] += 1;
        }
        let mut m_bits = seg_s_mask;
        let mut hs = 0usize;
        while m_bits != 0 {
            let a = m_bits.trailing_zeros() as usize;
            m_bits &= m_bits - 1;
            sc.us[hs] = a;
            sc.ms[hs] = f64::from(sc.seg_cnt_s[a]);
            sc.seg_cnt_s[a] = 0;
            hs += 1;
        }
        for p in 0..hs {
            let ua = sc.us[p];
            let ma = sc.ms[p];
            small.s_ss[ua * g_s + ua] += ma - (ma * ma) * inv_k;
            for q in (p + 1)..hs {
                let ub = sc.us[q];
                let off = -(ma * sc.ms[q]) * inv_k;
                small.s_ss[ua * g_s + ub] += off;
                small.s_ss[ub * g_s + ua] += off;
            }
        }
        hs
    } else {
        1usize
    };
    if let DistinctKind::One = k1 {
        if has_multi_s {
            if bal_s {
                for j in 0..R {
                    vbal_mean_sub[j] += seg_mean[j];
                }
                for t in 0..k {
                    let cs_t = sc.cs[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &sc.d_buf[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = sc.cs[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &sc.d_buf[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j] - seg_mean[j];
                    }
                }
            }
        }
        return true;
    }
    for t in 0..k {
        let dst = &mut sc.d_buf[t * R..(t + 1) * R];
        for j in 0..R {
            dst[j] -= seg_mean[j];
        }
    }
    if has_multi_s {
        for t in 0..k {
            let cs_t = sc.cs[t] as usize;
            let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
            let src = &sc.d_buf[t * R..(t + 1) * R];
            for j in 0..R {
                dst[j] += src[j];
            }
        }
    }
    match k1 {
        DistinctKind::One => unreachable!(),
        DistinctKind::Two([u0, u1], [m0, m1], _) => {
            let mut rhs0 = [0.0f64; R];
            let mut rhs1 = [0.0f64; R];
            let mut ym0 = 0u64;
            let mut ym1 = 0u64;
            let u0_32 = u0 as u32;
            for t in 0..k {
                let bit = 1u64 << (sc.cs[t] as usize);
                let d_off = t * R;
                if sc.cl1[t] == u0_32 {
                    ym0 |= bit;
                    for j in 0..R {
                        rhs0[j] += sc.d_buf[d_off + j];
                    }
                } else {
                    ym1 |= bit;
                    for j in 0..R {
                        rhs1[j] += sc.d_buf[d_off + j];
                    }
                }
            }
            let m0_u32 = m0 as u32;
            let m1_u32 = m1 as u32;
            b_lens.push(2u8);
            b_inv_k.push(inv_k);
            if let Some(br) = b_r0 {
                br.push(row_base + r0 as u32);
            }
            b_entries.push(((u0 as u32) << 4) | m0_u32);
            b_entries.push(((u1 as u32) << 4) | m1_u32);
            node_sink.push_factb_node_l1(u0, m0 - (m0 * m0) * inv_k, m0_u32, rhs0, if bal_s { ym0 } else { 0 });
            node_sink.push_factb_node_l1(u1, m1 - (m1 * m1) * inv_k, m1_u32, rhs1, if bal_s { ym1 } else { 0 });
            if !bal_s && has_multi_s {
                let mut c_ls0 = [0u32; 16];
                let mut c_ls1 = [0u32; 16];
                for t in 0..k {
                    let cs_t = sc.cs[t] as usize;
                    if sc.cl1[t] == u0_32 {
                        c_ls0[cs_t] += 1;
                    } else {
                        c_ls1[cs_t] += 1;
                    }
                }
                let d0 = m0 * inv_k;
                let d1 = m1 * inv_k;
                for a in 0..h_s {
                    let col = sc.us[a];
                    let v = f64::from(c_ls0[col]) - d0 * sc.ms[a];
                    if v != 0.0 {
                        node_sink.push_factb_unbal_ls_l1(u0, col as u8, v);
                    }
                }
                for a in 0..h_s {
                    let col = sc.us[a];
                    let v = f64::from(c_ls1[col]) - d1 * sc.ms[a];
                    if v != 0.0 {
                        node_sink.push_factb_unbal_ls_l1(u1, col as u8, v);
                    }
                }
            }
        }
        DistinctKind::Many(h) => {
            debug_assert!(h <= 15);
            let mut rhs_loc = [[0.0f64; R]; 16];
            let mut ym_loc = [0u64; 16];
            if !bal_s && has_multi_s {
                sc.unbal_cnts.clear();
                sc.unbal_cnts.resize(h * g_s, 0);
            }
            for t in 0..k {
                let u_raw = sc.cl1[t] as usize;
                let mut p = 0usize;
                while sc.u1[p] != u_raw {
                    p += 1;
                }
                let cs_t = sc.cs[t] as usize;
                ym_loc[p] |= 1u64 << cs_t;
                let d_off = t * R;
                for j in 0..R {
                    rhs_loc[p][j] += sc.d_buf[d_off + j];
                }
                if !bal_s && has_multi_s {
                    sc.unbal_cnts[p * g_s + cs_t] += 1;
                }
            }
            b_lens.push(h as u8);
            b_inv_k.push(inv_k);
            if let Some(br) = b_r0 {
                br.push(row_base + r0 as u32);
            }
            for p in 0..h {
                let u = sc.u1[p];
                let mp = sc.m1[p];
                let mp_u32 = mp as u32;
                let ym = ym_loc[p];
                b_entries.push(((u as u32) << 4) | mp_u32);
                node_sink.push_factb_node_l1(u, mp - (mp * mp) * inv_k, mp_u32, rhs_loc[p], if bal_s { ym } else { 0 });
                if !bal_s && has_multi_s {
                    let mp_inv = mp * inv_k;
                    for a in 0..h_s {
                        let col = sc.us[a];
                        let v = f64::from(sc.unbal_cnts[p * g_s + col]) - mp_inv * sc.ms[a];
                        if v != 0.0 {
                            node_sink.push_factb_unbal_ls_l1(u, col as u8, v);
                        }
                    }
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct K10LaneMasks([[i32; 8]; 8]);

#[cfg(target_arch = "x86_64")]
static K10_LANE_MASKS: K10LaneMasks = K10LaneMasks([
    [-1, 0, 0, 0, 0, 0, 0, 0],
    [0, -1, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, 0, 0, 0, 0, 0],
    [0, 0, 0, -1, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, 0, 0, 0],
    [0, 0, 0, 0, 0, -1, 0, 0],
    [0, 0, 0, 0, 0, 0, -1, 0],
    [0, 0, 0, 0, 0, 0, 0, -1],
]);

/// Register-resident AVX2 run decoder + fused `map_l1` lookup + `node_sink.prefetch_l1` for `k == 10` multi-switch segments.
/// Eliminates the scalar linear-scan `while` loop, avoids 4B->32B STLF stalls on `u1_raw`, and pipelines `map_l1`/`node_sink`
/// lookups across all runs in the segment. Returns `usize::MAX` if any raw firm ID exceeds `map_l1_len`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn k10_decode_multi_runs_map_avx2<const R: usize, S: FactBSink<R>>(
    s_l1: *const u32,
    r0_raw: u32,
    chg1: u32,
    map_l1_ptr: *const u32,
    map_l1_len: usize,
    node_sink: &S,
    u1_id: &mut [u32; 16],
    u1_cnt: &mut [u8; 16],
    u1_mask: &mut [u32; 16],
) -> usize {
    use std::arch::x86_64::*;
    let mut rem = chg1 & 0x1FF;
    debug_assert!(rem != 0 && (rem & (rem - 1)) != 0);
    // SAFETY: caller guarantees AVX2 support, `s_l1` has >= 10 entries, and `chg1 & 0x1FF` has >= 2 bits set.
    unsafe {
        if (r0_raw as usize) >= map_l1_len {
            return usize::MAX;
        }
        let up0 = *map_l1_ptr.add(r0_raw as usize);
        *u1_id.get_unchecked_mut(0) = up0;
        node_sink.prefetch_l1(up0 as usize);
        let first_end = rem.trailing_zeros() as usize + 1;
        rem &= rem - 1;
        *u1_cnt.get_unchecked_mut(0) = first_end as u8;
        *u1_mask.get_unchecked_mut(0) = (1u32 << first_end) - 1;

        // Run 1 is mathematically distinct from Run 0 (`s_l1[first_end] != s_l1[first_end - 1] == r0_raw`).
        let r1_raw = *s_l1.add(first_end);
        if (r1_raw as usize) >= map_l1_len {
            return usize::MAX;
        }
        let up1 = *map_l1_ptr.add(r1_raw as usize);
        *u1_id.get_unchecked_mut(1) = up1;
        node_sink.prefetch_l1(up1 as usize);
        let second_end = if rem != 0 {
            let sp = rem.trailing_zeros() as usize + 1;
            rem &= rem - 1;
            sp
        } else {
            10
        };
        *u1_cnt.get_unchecked_mut(1) = (second_end - first_end) as u8;
        *u1_mask.get_unchecked_mut(1) = ((1u32 << second_end) - 1) ^ ((1u32 << first_end) - 1);
        if second_end == 10 {
            return 2;
        }

        let mut v_raw = _mm256_castsi128_si256(_mm_set_epi32(0, 0, r1_raw as i32, r0_raw as i32));
        let lane_masks_p = K10_LANE_MASKS.0.as_ptr();
        let mut h = 2usize;
        let mut prev_t = second_end;
        loop {
            let next_end = if rem != 0 {
                let sp = rem.trailing_zeros() as usize + 1;
                rem &= rem - 1;
                sp
            } else {
                10
            };
            let run_len = (next_end - prev_t) as u8;
            let run_mask = ((1u32 << next_end) - 1) ^ ((1u32 << prev_t) - 1);
            let rl1 = *s_l1.add(prev_t);
            let v_rl1 = _mm256_set1_epi32(rl1 as i32);
            // When `h == 9`, all 9 prior runs were distinct so `u1_raw[8] == s_l1[8] != s_l1[9] == rl1`;
            // thus checking slots `0..h.min(8)` is exact for all `h in 2..=9`.
            let valid_mask = (1u32 << h.min(8)) - 1;
            let eq_mask = (_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v_raw, v_rl1))) as u32) & valid_mask;
            if eq_mask == 0 {
                if (rl1 as usize) >= map_l1_len {
                    return usize::MAX;
                }
                let up = *map_l1_ptr.add(rl1 as usize);
                *u1_id.get_unchecked_mut(h) = up;
                node_sink.prefetch_l1(up as usize);
                if h < 8 {
                    v_raw = _mm256_blendv_epi8(v_raw, v_rl1, _mm256_load_si256(lane_masks_p.add(h).cast()));
                }
                *u1_cnt.get_unchecked_mut(h) = run_len;
                *u1_mask.get_unchecked_mut(h) = run_mask;
                h += 1;
            } else {
                let p = eq_mask.trailing_zeros() as usize;
                *u1_cnt.get_unchecked_mut(p) += run_len;
                *u1_mask.get_unchecked_mut(p) |= run_mask;
            }
            if next_end == 10 {
                break;
            }
            prev_t = next_end;
        }
        h
    }
}

#[inline(always)]
fn k10_decode_multi_runs_cnt(s_l1: &[u32], chg1: u32, u1_raw: &mut [u32; 16], u1_cnt: &mut [u8; 16], u1_mask: &mut [u32; 16]) -> usize {
    let mut rem = chg1 & 0x1FF;
    debug_assert!(s_l1.len() >= 10 && rem != 0);
    // SAFETY: `s_l1` has >= 10 entries; `rem` only has bits in `0..9`, so `first_end in 1..=9`,
    // `prev_t < next_end <= 10`, and at most 9 transitions give `h <= 10 < 16` (`p < h < 16`).
    unsafe {
        let mut h = 1usize;
        let first_end = rem.trailing_zeros() as usize + 1;
        rem &= rem - 1;
        *u1_cnt.get_unchecked_mut(0) = first_end as u8;
        *u1_mask.get_unchecked_mut(0) = (1u32 << first_end) - 1;
        let mut prev_t = first_end;
        loop {
            let next_end = if rem != 0 {
                let sp = rem.trailing_zeros() as usize + 1;
                rem &= rem - 1;
                sp
            } else {
                10
            };
            let run_len = (next_end - prev_t) as u8;
            let run_mask = ((1u32 << next_end) - 1) ^ ((1u32 << prev_t) - 1);
            let rl1 = *s_l1.get_unchecked(prev_t);
            let mut p = 0usize;
            while p < h && *u1_raw.get_unchecked(p) != rl1 {
                p += 1;
            }
            if p == h {
                *u1_raw.get_unchecked_mut(h) = rl1;
                *u1_cnt.get_unchecked_mut(h) = run_len;
                *u1_mask.get_unchecked_mut(h) = run_mask;
                h += 1;
            } else {
                *u1_cnt.get_unchecked_mut(p) += run_len;
                *u1_mask.get_unchecked_mut(p) |= run_mask;
            }
            if next_end == 10 {
                break;
            }
            prev_t = next_end;
        }
        h
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_factb_seg_nonfast10_inner<const R: usize, const AVX2: bool, S: FactBSink<R>>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    full_s_mask: u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: &mut Option<&mut Vec<u32>>,
    d_a: &mut [f64; 128],
    u1_raw: &mut [u32; 16],
    u1_cnt: &mut [u8; 16],
    u1_mask: &mut [u32; 16],
    u1_id: &mut [usize; 16],
    rhs_loc: &mut [[f64; R]; 16],
) -> bool {
    let mut cs_a = [0u32; 32];
    let mut seg_cnt_s = [0u8; 64];
    let mut s_us = [0usize; 64];
    let mut s_ms = [0.0f64; 64];
    let mut seg_sum = [0.0f64; R];

    let mut h = 1usize;
    let mut single_split_k10 = 0usize;
    let (is_id_s, seg_s_mask, fused_stayer_s10) = if full_seg {
        let (is_id_s, seg_s_mask) = if fast_s10 {
            (true, 0x3FFu64)
        } else {
            let mut id_s = true;
            let mut smask = 0u64;
            for t in 0..k {
                let cs = map_s[fu_s[r0 + t] as usize];
                cs_a[t] = cs;
                id_s &= cs == t as u32;
                smask |= 1u64 << (cs as usize);
            }
            (id_s, smask)
        };

        let fl1_seg = &fu_l1[r0..r0 + k];
        let r0_raw = fl1_seg[0];
        u1_raw[0] = r0_raw;
        if k == 10 {
            let s_l1 = fl1_seg;
            #[cfg(target_arch = "x86_64")]
            let chg1 = if AVX2 {
                // SAFETY: `s_l1` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
                unsafe { k10_change_mask_avx2(s_l1.as_ptr()) }
            } else {
                ((s_l1[0] != s_l1[1]) as u32)
                    | (((s_l1[1] != s_l1[2]) as u32) << 1)
                    | (((s_l1[2] != s_l1[3]) as u32) << 2)
                    | (((s_l1[3] != s_l1[4]) as u32) << 3)
                    | (((s_l1[4] != s_l1[5]) as u32) << 4)
                    | (((s_l1[5] != s_l1[6]) as u32) << 5)
                    | (((s_l1[6] != s_l1[7]) as u32) << 6)
                    | (((s_l1[7] != s_l1[8]) as u32) << 7)
                    | (((s_l1[8] != s_l1[9]) as u32) << 8)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let chg1 = ((s_l1[0] != s_l1[1]) as u32)
                | (((s_l1[1] != s_l1[2]) as u32) << 1)
                | (((s_l1[2] != s_l1[3]) as u32) << 2)
                | (((s_l1[3] != s_l1[4]) as u32) << 3)
                | (((s_l1[4] != s_l1[5]) as u32) << 4)
                | (((s_l1[5] != s_l1[6]) as u32) << 5)
                | (((s_l1[6] != s_l1[7]) as u32) << 6)
                | (((s_l1[7] != s_l1[8]) as u32) << 7)
                | (((s_l1[8] != s_l1[9]) as u32) << 8);
            if chg1 == 0 {
                u1_cnt[0] = 10;
                u1_mask[0] = 0x3FFu32;
            } else if (chg1 & (chg1 - 1)) == 0 {
                let split = chg1.trailing_zeros() as usize + 1;
                single_split_k10 = split;
                h = 2;
                u1_raw[1] = s_l1[split];
                u1_cnt[0] = split as u8;
                u1_cnt[1] = (10 - split) as u8;
                let m0 = (1u32 << split) - 1;
                u1_mask[0] = m0;
                u1_mask[1] = 0x3FFu32 ^ m0;
            } else {
                h = k10_decode_multi_runs_cnt(s_l1, chg1, u1_raw, u1_cnt, u1_mask);
            }
        } else {
            u1_cnt[0] = 1;
            u1_mask[0] = 1;
            let mut prev_r = r0_raw;
            let mut prev_p = 0u8;
            for t in 1..k {
                let rt = fl1_seg[t];
                let p = if rt == prev_r {
                    prev_p as usize
                } else {
                    let mut q = 0usize;
                    while q < h && u1_raw[q] != rt {
                        q += 1;
                    }
                    if q == h {
                        if h >= 15 {
                            return false;
                        }
                        u1_raw[h] = rt;
                        u1_cnt[h] = 0;
                        u1_mask[h] = 0;
                        h += 1;
                    }
                    prev_r = rt;
                    prev_p = q as u8;
                    q
                };
                u1_cnt[p] += 1;
                u1_mask[p] |= 1u32 << t;
            }
        }
        if h >= 2 && k > 15 {
            return false;
        }
        let fused_stayer_s10 = R == 2 && h == 1 && fast_s10;

        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                // SAFETY: `r0 + k <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= k * 2`, `small.rhs_s.len() >= 20` if `fused_stayer_s10`.
                unsafe {
                    use std::arch::x86_64::*;
                    let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
                    let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
                    let mptr = model.as_ptr().add(r0 * 2);
                    let dptr = d_a.as_mut_ptr();
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let mut vs = _mm256_setzero_pd();
                    let mut vgdiag = _mm256_setzero_pd();
                    let mut vg01 = _mm256_setzero_pd();
                    let mut vsr2 = _mm256_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= k {
                        let vz = _mm256_loadu_pd(mptr.add(t * 2));
                        let vd = _mm256_sub_pd(vz, vc0_4);
                        if fused_stayer_s10 {
                            let rp = rhs_ptr.add(t * 2);
                            _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
                        } else {
                            _mm256_storeu_pd(dptr.add(t * 2), vd);
                        }
                        vs = _mm256_add_pd(vs, vd);
                        vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                        vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                        vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                        t += 2;
                    }
                    let mut vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
                    let mut vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
                    let mut vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
                    let mut g01 = _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01))
                        + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
                    if t < k {
                        let vz = _mm_loadu_pd(mptr.add(t * 2));
                        let vd = _mm_sub_pd(vz, vc0_2);
                        _mm_storeu_pd(dptr.add(t * 2), vd);
                        vs_2 = _mm_add_pd(vs_2, vd);
                        vsr2_2 = _mm_fmadd_pd(vz, vz, vsr2_2);
                        vgdiag_2 = _mm_fmadd_pd(vd, vd, vgdiag_2);
                        g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                    }
                    _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
                    _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs_2));
                    _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2_2));
                    let mut gtmp = [0.0f64; 2];
                    _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag_2);
                    loc_g_xx[0][0] += gtmp[0];
                    loc_g_xx[0][1] += g01;
                    loc_g_xx[1][1] += gtmp[1];
                }
            } else {
                // SAFETY: `r0 + k <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= k * 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let vc0 = _mm_loadu_pd(c0_arr.as_ptr());
                    let mptr = model.as_ptr().add(r0 * 2);
                    let dptr = d_a.as_mut_ptr();
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let mut vs = _mm_setzero_pd();
                    let mut vgdiag = _mm_setzero_pd();
                    let mut g01 = 0.0f64;
                    let mut vsr2 = _mm_setzero_pd();
                    for t in 0..k {
                        let vz = _mm_loadu_pd(mptr.add(t * 2));
                        let vd = _mm_sub_pd(vz, vc0);
                        if fused_stayer_s10 {
                            let rp = rhs_ptr.add(t * 2);
                            _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), vd));
                        } else {
                            _mm_storeu_pd(dptr.add(t * 2), vd);
                        }
                        vs = _mm_add_pd(vs, vd);
                        vsr2 = _mm_add_pd(vsr2, _mm_mul_pd(vz, vz));
                        vgdiag = _mm_add_pd(vgdiag, _mm_mul_pd(vd, vd));
                        g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                    }
                    _mm_storeu_pd(seg_sum.as_mut_ptr(), vs);
                    _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs));
                    _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2));
                    let mut gtmp = [0.0f64; 2];
                    _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag);
                    loc_g_xx[0][0] += gtmp[0];
                    loc_g_xx[0][1] += g01;
                    loc_g_xx[1][1] += gtmp[1];
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..k {
                let base = (r0 + t) * 2;
                let z0 = model[base];
                let z1 = model[base + 1];
                let d0 = z0 - c0_arr[0];
                let d1 = z1 - c0_arr[1];
                if fused_stayer_s10 {
                    small.rhs_s[t * 2] += d0;
                    small.rhs_s[t * 2 + 1] += d1;
                } else {
                    d_a[t * 2] = d0;
                    d_a[t * 2 + 1] = d1;
                }
                loc_sum_d[0] += d0;
                loc_sum_d[1] += d1;
                loc_sum_raw2[0] += z0 * z0;
                loc_sum_raw2[1] += z1 * z1;
                seg_sum[0] += d0;
                seg_sum[1] += d1;
                loc_g_xx[0][0] += d0 * d0;
                loc_g_xx[0][1] += d0 * d1;
                loc_g_xx[1][1] += d1 * d1;
            }
        } else {
            for t in 0..k {
                let idx = r0 + t;
                let zrow = &model[idx * R..(idx + 1) * R];
                let mut dr = [0.0f64; R];
                let d_off = t * R;
                for j in 0..R {
                    let z = zrow[j];
                    let d = z - c0_arr[j];
                    dr[j] = d;
                    d_a[d_off + j] = d;
                    loc_sum_d[j] += d;
                    loc_sum_raw2[j] += z * z;
                    seg_sum[j] += d;
                }
                for a in 0..R {
                    let da = dr[a];
                    for b in a..R {
                        loc_g_xx[a][b] += da * dr[b];
                    }
                }
            }
        }
        (is_id_s, seg_s_mask, fused_stayer_s10)
    } else {
        // Non-full segment (`k < r1 - r0`, `k <= 32`): compact alive rows directly on stack without heap scratch.
        let Some(al) = alive else { return false };
        let mut id_s = true;
        let mut smask = 0u64;
        let mut t = 0usize;
        let mut prev_r = 0u32;
        let mut prev_p = 0u8;
        h = 0;
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `r1 <= al.len()`, `fu_s`/`fu_l1`/`model` cover `r1`, `k <= 32`, `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let vc0 = _mm_loadu_pd(c0_arr.as_ptr());
                let mptr = model.as_ptr();
                let dptr = d_a.as_mut_ptr();
                let mut vs = _mm_setzero_pd();
                let mut vsr2 = _mm_setzero_pd();
                let mut vgdiag = _mm_setzero_pd();
                let mut g01 = 0.0f64;
                for idx in r0..r1 {
                    if *al.get_unchecked(idx) == 0 {
                        continue;
                    }
                    let cs = map_s[*fu_s.get_unchecked(idx) as usize];
                    *cs_a.get_unchecked_mut(t) = cs;
                    id_s &= cs == t as u32;
                    smask |= 1u64 << (cs as usize);
                    let rt = *fu_l1.get_unchecked(idx);
                    if h == 0 {
                        *u1_raw.get_unchecked_mut(0) = rt;
                        *u1_cnt.get_unchecked_mut(0) = 1;
                        *u1_mask.get_unchecked_mut(0) = 1u32 << t;
                        prev_r = rt;
                        prev_p = 0;
                        h = 1;
                    } else {
                        let p = if rt == prev_r {
                            prev_p as usize
                        } else {
                            let mut q = 0usize;
                            while q < h && *u1_raw.get_unchecked(q) != rt {
                                q += 1;
                            }
                            if q == h {
                                if h >= 15 {
                                    return false;
                                }
                                *u1_raw.get_unchecked_mut(h) = rt;
                                *u1_cnt.get_unchecked_mut(h) = 0;
                                *u1_mask.get_unchecked_mut(h) = 0;
                                h += 1;
                            }
                            prev_r = rt;
                            prev_p = q as u8;
                            q
                        };
                        *u1_cnt.get_unchecked_mut(p) += 1;
                        *u1_mask.get_unchecked_mut(p) |= 1u32 << t;
                    }
                    let vz = _mm_loadu_pd(mptr.add(idx * 2));
                    let vd = _mm_sub_pd(vz, vc0);
                    _mm_storeu_pd(dptr.add(t * 2), vd);
                    vs = _mm_add_pd(vs, vd);
                    if AVX2 {
                        vsr2 = _mm_fmadd_pd(vz, vz, vsr2);
                        vgdiag = _mm_fmadd_pd(vd, vd, vgdiag);
                    } else {
                        vsr2 = _mm_add_pd(vsr2, _mm_mul_pd(vz, vz));
                        vgdiag = _mm_add_pd(vgdiag, _mm_mul_pd(vd, vd));
                    }
                    g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                    t += 1;
                }
                _mm_storeu_pd(seg_sum.as_mut_ptr(), vs);
                _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs));
                _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2));
                let mut gtmp = [0.0f64; 2];
                _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag);
                loc_g_xx[0][0] += gtmp[0];
                loc_g_xx[0][1] += g01;
                loc_g_xx[1][1] += gtmp[1];
            }
            #[cfg(not(target_arch = "x86_64"))]
            for idx in r0..r1 {
                if al[idx] == 0 {
                    continue;
                }
                let cs = map_s[fu_s[idx] as usize];
                cs_a[t] = cs;
                id_s &= cs == t as u32;
                smask |= 1u64 << (cs as usize);
                let rt = fu_l1[idx];
                if h == 0 {
                    u1_raw[0] = rt;
                    u1_cnt[0] = 1;
                    u1_mask[0] = 1u32 << t;
                    prev_r = rt;
                    prev_p = 0;
                    h = 1;
                } else {
                    let p = if rt == prev_r {
                        prev_p as usize
                    } else {
                        let mut q = 0usize;
                        while q < h && u1_raw[q] != rt {
                            q += 1;
                        }
                        if q == h {
                            if h >= 15 {
                                return false;
                            }
                            u1_raw[h] = rt;
                            u1_cnt[h] = 0;
                            u1_mask[h] = 0;
                            h += 1;
                        }
                        prev_r = rt;
                        prev_p = q as u8;
                        q
                    };
                    u1_cnt[p] += 1;
                    u1_mask[p] |= 1u32 << t;
                }
                let base = idx * 2;
                let z0 = model[base];
                let z1 = model[base + 1];
                let d0 = z0 - c0_arr[0];
                let d1 = z1 - c0_arr[1];
                d_a[t * 2] = d0;
                d_a[t * 2 + 1] = d1;
                loc_sum_d[0] += d0;
                loc_sum_d[1] += d1;
                loc_sum_raw2[0] += z0 * z0;
                loc_sum_raw2[1] += z1 * z1;
                seg_sum[0] += d0;
                seg_sum[1] += d1;
                loc_g_xx[0][0] += d0 * d0;
                loc_g_xx[0][1] += d0 * d1;
                loc_g_xx[1][1] += d1 * d1;
                t += 1;
            }
        } else {
            for idx in r0..r1 {
                if al[idx] == 0 {
                    continue;
                }
                let cs = map_s[fu_s[idx] as usize];
                cs_a[t] = cs;
                id_s &= cs == t as u32;
                smask |= 1u64 << (cs as usize);
                let rt = fu_l1[idx];
                if h == 0 {
                    u1_raw[0] = rt;
                    u1_cnt[0] = 1;
                    u1_mask[0] = 1u32 << t;
                    prev_r = rt;
                    prev_p = 0;
                    h = 1;
                } else {
                    let p = if rt == prev_r {
                        prev_p as usize
                    } else {
                        let mut q = 0usize;
                        while q < h && u1_raw[q] != rt {
                            q += 1;
                        }
                        if q == h {
                            if h >= 15 {
                                return false;
                            }
                            u1_raw[h] = rt;
                            u1_cnt[h] = 0;
                            u1_mask[h] = 0;
                            h += 1;
                        }
                        prev_r = rt;
                        prev_p = q as u8;
                        q
                    };
                    u1_cnt[p] += 1;
                    u1_mask[p] |= 1u32 << t;
                }
                let zrow = &model[idx * R..(idx + 1) * R];
                let mut dr = [0.0f64; R];
                let d_off = t * R;
                for j in 0..R {
                    let z = zrow[j];
                    let d = z - c0_arr[j];
                    dr[j] = d;
                    d_a[d_off + j] = d;
                    loc_sum_d[j] += d;
                    loc_sum_raw2[j] += z * z;
                    seg_sum[j] += d;
                }
                for a in 0..R {
                    let da = dr[a];
                    for b in a..R {
                        loc_g_xx[a][b] += da * dr[b];
                    }
                }
                t += 1;
            }
        }
        debug_assert_eq!(t, k);
        if h >= 2 && k > 15 {
            return false;
        }
        (id_s, smask, false)
    };

    // SAFETY: `1 <= k <= 32`.
    let inv_k = unsafe { *INV_K_LUT.get_unchecked(k) };
    let mut seg_mean = [0.0f64; R];
    for j in 0..R {
        seg_mean[j] = seg_sum[j] * inv_k;
        let rb1 = (k as f64) * c0_arr[j] + seg_sum[j];
        loc_b1sq[j] += (rb1 * rb1) * inv_k;
    }
    for a in 0..R {
        let ma = seg_mean[a];
        for b in a..R {
            loc_b1_gram[a][b] += ma * seg_sum[b];
        }
    }

    let bal_s = g_s >= 2 && k == g_s && seg_s_mask == full_s_mask;
    let has_multi_s = !seg_s_mask.is_power_of_two();
    let h_s = if bal_s {
        *loc_bal_s_cnt += 1;
        g_s
    } else if has_multi_s {
        for &cs_u in &cs_a[..k] {
            seg_cnt_s[cs_u as usize] += 1;
        }
        let mut m_bits = seg_s_mask;
        let mut hs = 0usize;
        while m_bits != 0 {
            let a = m_bits.trailing_zeros() as usize;
            m_bits &= m_bits - 1;
            s_us[hs] = a;
            s_ms[hs] = f64::from(seg_cnt_s[a]);
            seg_cnt_s[a] = 0;
            hs += 1;
        }
        for p in 0..hs {
            let ua = s_us[p];
            let ma = s_ms[p];
            small.s_ss[ua * g_s + ua] += ma - (ma * ma) * inv_k;
            for q in (p + 1)..hs {
                let ub = s_us[q];
                let off = -(ma * s_ms[q]) * inv_k;
                small.s_ss[ua * g_s + ub] += off;
                small.s_ss[ub * g_s + ua] += off;
            }
        }
        hs
    } else {
        1usize
    };

    if h == 1 {
        if has_multi_s {
            if bal_s {
                for j in 0..R {
                    vbal_mean_sub[j] += seg_mean[j];
                }
                if fused_stayer_s10 {
                } else if R == 2 {
                    #[cfg(target_arch = "x86_64")]
                    // SAFETY: `cs_a[..k] < g_s <= 64`, `small.rhs_s.len() >= g_s * 2`, `d_a.len() >= k * 2`.
                    unsafe {
                        use std::arch::x86_64::*;
                        let rhs_ptr = small.rhs_s.as_mut_ptr();
                        let dptr = d_a.as_ptr();
                        if is_id_s {
                            for t in 0..k {
                                let dst = rhs_ptr.add(t * 2);
                                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                            }
                        } else {
                            for t in 0..k {
                                let dst = rhs_ptr.add((cs_a[t] as usize) * 2);
                                _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                            }
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for t in 0..k {
                        let c = if is_id_s { t } else { cs_a[t] as usize };
                        small.rhs_s[c * 2] += d_a[t * 2];
                        small.rhs_s[c * 2 + 1] += d_a[t * 2 + 1];
                    }
                } else if is_id_s {
                    for t in 0..k {
                        let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                        let src = &d_a[t * R..(t + 1) * R];
                        for j in 0..R {
                            dst[j] += src[j];
                        }
                    }
                } else {
                    for t in 0..k {
                        let cs_t = cs_a[t] as usize;
                        let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                        let src = &d_a[t * R..(t + 1) * R];
                        for j in 0..R {
                            dst[j] += src[j];
                        }
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = cs_a[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j] - seg_mean[j];
                    }
                }
            }
        }
        return true;
    }

    for p in 0..h {
        let up = map_l1[u1_raw[p] as usize] as usize;
        u1_id[p] = up;
        node_sink.prefetch_l1(up);
    }
    let bal_id_s = bal_s && is_id_s;
    if bal_id_s {
        for j in 0..R {
            vbal_mean_sub[j] += seg_mean[j];
        }
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `small.rhs_s.len() >= g_s * 2 >= k * 2`, `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let rhs_ptr = small.rhs_s.as_mut_ptr();
                let dptr = d_a.as_ptr();
                if AVX2 && k == 10 {
                    for t in (0..10).step_by(2) {
                        let dst = rhs_ptr.add(t * 2);
                        _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(dptr.add(t * 2))));
                    }
                } else {
                    for t in 0..k {
                        let dst = rhs_ptr.add(t * 2);
                        _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..k {
                small.rhs_s[t * 2] += d_a[t * 2];
                small.rhs_s[t * 2 + 1] += d_a[t * 2 + 1];
            }
        } else {
            for t in 0..k {
                let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                let src = &d_a[t * R..(t + 1) * R];
                for j in 0..R {
                    dst[j] += src[j];
                }
            }
        }
    } else {
        if R == 2 {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `d_a.len() >= k * 2`.
            unsafe {
                use std::arch::x86_64::*;
                let vm = _mm_loadu_pd(seg_mean.as_ptr());
                let dptr = d_a.as_mut_ptr();
                for t in 0..k {
                    let p = dptr.add(t * 2);
                    _mm_storeu_pd(p, _mm_sub_pd(_mm_loadu_pd(p), vm));
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..k {
                d_a[t * 2] -= seg_mean[0];
                d_a[t * 2 + 1] -= seg_mean[1];
            }
        } else {
            for t in 0..k {
                let dst = &mut d_a[t * R..(t + 1) * R];
                for j in 0..R {
                    dst[j] -= seg_mean[j];
                }
            }
        }
        if has_multi_s {
            if R == 2 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `cs_a[..k] < g_s <= 64`, `small.rhs_s.len() >= g_s * 2`, `d_a.len() >= k * 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let dptr = d_a.as_ptr();
                    if is_id_s {
                        for t in 0..k {
                            let dst = rhs_ptr.add(t * 2);
                            _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                        }
                    } else {
                        for t in 0..k {
                            let dst = rhs_ptr.add((cs_a[t] as usize) * 2);
                            _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for t in 0..k {
                    let c = if is_id_s { t } else { cs_a[t] as usize };
                    small.rhs_s[c * 2] += d_a[t * 2];
                    small.rhs_s[c * 2 + 1] += d_a[t * 2 + 1];
                }
            } else if is_id_s {
                for t in 0..k {
                    let dst = &mut small.rhs_s[t * R..(t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            } else {
                for t in 0..k {
                    let cs_t = cs_a[t] as usize;
                    let dst = &mut small.rhs_s[cs_t * R..(cs_t + 1) * R];
                    let src = &d_a[t * R..(t + 1) * R];
                    for j in 0..R {
                        dst[j] += src[j];
                    }
                }
            }
        }
    }

    if R == 2 && bal_id_s && single_split_k10 != 0 {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `1 <= single_split_k10 <= 9`, `d_a.len() >= 20`, `seg_sum.len() == 2`, `rhs_loc.len() >= 2`.
        unsafe {
            use std::arch::x86_64::*;
            let dptr = d_a.as_ptr();
            let vsum = _mm_loadu_pd(seg_sum.as_ptr());
            let rptr = rhs_loc.as_mut_ptr().cast::<f64>();
            if single_split_k10 <= 5 {
                let mut vr0 = _mm_setzero_pd();
                for t in 0..single_split_k10 {
                    vr0 = _mm_add_pd(vr0, _mm_loadu_pd(dptr.add(t * 2)));
                }
                _mm_storeu_pd(rptr, vr0);
                _mm_storeu_pd(rptr.add(2), _mm_sub_pd(vsum, vr0));
            } else {
                let mut vr1 = _mm_setzero_pd();
                for t in single_split_k10..10 {
                    vr1 = _mm_add_pd(vr1, _mm_loadu_pd(dptr.add(t * 2)));
                }
                _mm_storeu_pd(rptr.add(2), vr1);
                _mm_storeu_pd(rptr, _mm_sub_pd(vsum, vr1));
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            if single_split_k10 <= 5 {
                let (mut r0a, mut r0b) = (0.0f64, 0.0f64);
                for t in 0..single_split_k10 {
                    r0a += d_a[t * 2];
                    r0b += d_a[t * 2 + 1];
                }
                rhs_loc[0][0] = r0a;
                rhs_loc[0][1] = r0b;
                rhs_loc[1][0] = seg_sum[0] - r0a;
                rhs_loc[1][1] = seg_sum[1] - r0b;
            } else {
                let (mut r1a, mut r1b) = (0.0f64, 0.0f64);
                for t in single_split_k10..10 {
                    r1a += d_a[t * 2];
                    r1b += d_a[t * 2 + 1];
                }
                rhs_loc[1][0] = r1a;
                rhs_loc[1][1] = r1b;
                rhs_loc[0][0] = seg_sum[0] - r1a;
                rhs_loc[0][1] = seg_sum[1] - r1b;
            }
        }
    } else if R == 2 {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `h <= 15`, `u1_mask[p] != 0` has bits in `0..k`, `d_a.len() >= k * 2`.
        unsafe {
            use std::arch::x86_64::*;
            let dptr = d_a.as_ptr();
            let rptr = rhs_loc.as_mut_ptr().cast::<f64>();
            for p in 0..h {
                let mut b = u1_mask[p];
                let t0 = b.trailing_zeros() as usize;
                b &= b - 1;
                let mut vr = _mm_loadu_pd(dptr.add(t0 * 2));
                while b != 0 {
                    let t = b.trailing_zeros() as usize;
                    b &= b - 1;
                    vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                }
                _mm_storeu_pd(rptr.add(p * 2), vr);
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        for p in 0..h {
            let mut r0 = 0.0f64;
            let mut r1 = 0.0f64;
            let mut b = u1_mask[p];
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                r0 += d_a[t * 2];
                r1 += d_a[t * 2 + 1];
            }
            rhs_loc[p][0] = r0;
            rhs_loc[p][1] = r1;
        }
    } else {
        for p in 0..h {
            let mut acc = [0.0f64; R];
            let mut b = u1_mask[p];
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                let d_off = t * R;
                for j in 0..R {
                    acc[j] += d_a[d_off + j];
                }
            }
            rhs_loc[p] = acc;
        }
    }

    vec_push_fast(b_lens, h as u8);
    vec_push_fast(b_inv_k, inv_k);
    if let Some(br) = b_r0.as_deref_mut() {
        vec_push_fast(br, row_base + r0 as u32);
    }
    vec_ensure_cap(b_entries, h);
    let emit_order: &[usize] = if h == 2 && u1_id[0] > u1_id[1] { &[1, 0] } else { &[0, 1] };
    for p_idx in 0..h {
        let p = if h == 2 { emit_order[p_idx] } else { p_idx };
        let u = u1_id[p];
        let mp_u32 = u32::from(u1_cnt[p]);
        let mp = f64::from(mp_u32);
        let mut rhs_p = rhs_loc[p];
        if bal_id_s {
            for j in 0..R {
                rhs_p[j] -= mp * seg_mean[j];
            }
        }
        let ym = if !bal_s {
            0
        } else if is_id_s {
            u64::from(u1_mask[p])
        } else {
            let mut ym_loc = 0u64;
            let mut b = u1_mask[p];
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                ym_loc |= 1u64 << (cs_a[t] as usize);
            }
            ym_loc
        };
        // SAFETY: `vec_ensure_cap(b_entries, h)` reserved `h` slots for this loop.
        unsafe { vec_push_unchecked(b_entries, ((u as u32) << 4) | mp_u32) };
        node_sink.push_factb_node_l1(u, mp - (mp * mp) * inv_k, mp_u32, rhs_p, ym);
        if !bal_s && has_multi_s {
            let mut c_ls_p = [0u8; 64];
            let mut b = u1_mask[p];
            while b != 0 {
                let t = b.trailing_zeros() as usize;
                b &= b - 1;
                c_ls_p[(cs_a[t] as usize) & 63] += 1;
            }
            let mp_inv = mp * inv_k;
            for a in 0..h_s {
                let col = s_us[a] & 63;
                let v = f64::from(c_ls_p[col]) - mp_inv * s_ms[a];
                if v != 0.0 {
                    node_sink.push_factb_unbal_ls_l1(u, col as u8, v);
                }
            }
        }
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_factb_seg_nonfast10_avx2<const R: usize, S: FactBSink<R>>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    full_s_mask: u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: &mut Option<&mut Vec<u32>>,
    d_a: &mut [f64; 128],
    u1_raw: &mut [u32; 16],
    u1_cnt: &mut [u8; 16],
    u1_mask: &mut [u32; 16],
    u1_id: &mut [usize; 16],
    rhs_loc: &mut [[f64; R]; 16],
) -> bool {
    run_factb_seg_nonfast10_inner::<R, true, S>(
        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, map_s, map_l1, model, c0_arr, g_s, full_s_mask, loc_sum_d, loc_sum_raw2, loc_b1sq,
        loc_g_xx, loc_b1_gram, vbal_mean_sub, loc_bal_s_cnt, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0, d_a, u1_raw, u1_cnt,
        u1_mask, u1_id, rhs_loc,
    )
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn run_factb_seg_nonfast10_scalar<const R: usize, S: FactBSink<R>>(
    r0: usize,
    r1: usize,
    k: usize,
    full_seg: bool,
    fast_s10: bool,
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    g_s: usize,
    full_s_mask: u64,
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_b1sq: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    loc_b1_gram: &mut [[f64; R]; R],
    vbal_mean_sub: &mut [f64; R],
    loc_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: &mut Option<&mut Vec<u32>>,
    d_a: &mut [f64; 128],
    u1_raw: &mut [u32; 16],
    u1_cnt: &mut [u8; 16],
    u1_mask: &mut [u32; 16],
    u1_id: &mut [usize; 16],
    rhs_loc: &mut [[f64; R]; 16],
) -> bool {
    run_factb_seg_nonfast10_inner::<R, false, S>(
        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, map_s, map_l1, model, c0_arr, g_s, full_s_mask, loc_sum_d, loc_sum_raw2, loc_b1sq,
        loc_g_xx, loc_b1_gram, vbal_mean_sub, loc_bal_s_cnt, small, node_sink, b_entries, b_lens, b_inv_k, row_base, b_r0, d_a, u1_raw, u1_cnt,
        u1_mask, u1_id, rhs_loc,
    )
}

/// Call-free AVX-512 fast10 inner loop for `run_factb_task_r_inner` (`R == 2`, `g_s == 10`, `id_map_s`, `FactBNode64Sink`).
/// Keeping cold fallbacks and `Vec` growth out of this function keeps all `Avx512K10Acc` ZMM accumulators pinned in registers (`v_rsp == 0`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_factb_fast10_chunk_avx512<const R: usize, S: FactBSink<R>, A: K10Avx512Acc>(
    mut s: usize,
    seg_end: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    fu_s: &[u8],
    fu_l1: &[u32],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    fast_b1sq: &mut [f64; R],
    fast_b1_gram: &mut [[f64; R]; R],
    fast_vbal_mean_sub: &mut [f64; R],
    fast_bal_s_cnt: &mut u64,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: &mut Option<&mut Vec<u32>>,
    k10_acc: &mut A,
) -> usize {
    use std::arch::x86_64::*;

    debug_assert_eq!(R, 2);
    if s >= seg_end || seg_end >= seg_off.len() || seg_end > seg_cnt.len() {
        return s;
    }
    let row_end = seg_off[seg_end] as usize;
    if row_end > fu_s.len() || row_end > fu_l1.len() || row_end * 2 > model.len() {
        return s;
    }

    const ID8_BYTES: u64 = u64::from_ne_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
    const ID2_BYTES: u16 = u16::from_ne_bytes([8, 9]);
    let inv_k = INV_K_LUT[10];
    let seg_off_ptr = seg_off.as_ptr();
    let seg_cnt_ptr = seg_cnt.as_ptr();
    let fu_s_ptr = fu_s.as_ptr();
    let fu_l1_ptr = fu_l1.as_ptr();
    let map_l1_ptr = map_l1.as_ptr();
    let map_l1_len = map_l1.len();
    let model_ptr = model.as_ptr();

    let be_ptr = b_entries.as_mut_ptr();
    let mut be_len = b_entries.len();
    let be_cap = b_entries.capacity();
    let bl_ptr = b_lens.as_mut_ptr();
    let mut bl_len = b_lens.len();
    let bl_cap = b_lens.capacity();
    let bi_ptr = b_inv_k.as_mut_ptr();
    let mut bi_len = b_inv_k.len();
    let bi_cap = b_inv_k.capacity();
    let (br_ptr, mut br_len, br_cap) = match b_r0.as_deref_mut() {
        Some(br) => (br.as_mut_ptr(), br.len(), br.capacity()),
        None => (std::ptr::null_mut(), 0usize, usize::MAX),
    };

    let mut acc_loc = *k10_acc;
    let c0_0 = c0_arr[0];
    let c0_1 = c0_arr[1];
    let mut b1sq_0 = fast_b1sq[0];
    let mut b1sq_1 = fast_b1sq[1];
    let mut b1g_00 = fast_b1_gram[0][0];
    let mut b1g_01 = fast_b1_gram[0][1];
    let mut b1g_11 = fast_b1_gram[1][1];
    let mut vbal_0 = fast_vbal_mean_sub[0];
    let mut vbal_1 = fast_vbal_mean_sub[1];
    let mut cnt_loc = *fast_bal_s_cnt;

    let mut d_a_buf = par::Align64([0.0f64; 24]);
    let dptr = d_a_buf.0.as_mut_ptr();
    let mut u1_cnt = [0u8; 16];
    let mut u1_mask = [0u32; 16];
    let mut u1_id = [0u32; 16];

    // SAFETY: all slice lengths up to `seg_end` / `row_end` verified above, and `Vec` capacities checked before every write.
    unsafe {
        while s < seg_end {
            if bl_len >= bl_cap || bi_len >= bi_cap || be_len + 10 > be_cap || (!br_ptr.is_null() && br_len >= br_cap) {
                break;
            }
            let k = *seg_cnt_ptr.add(s) as usize;
            let r0 = *seg_off_ptr.add(s) as usize;
            let r1 = *seg_off_ptr.add(s + 1) as usize;
            if k != 10
                || r1.wrapping_sub(r0) != 10
                || fu_s_ptr.add(r0).cast::<u64>().read_unaligned() != ID8_BYTES
                || fu_s_ptr.add(r0 + 8).cast::<u16>().read_unaligned() != ID2_BYTES
            {
                break;
            }

            // 2-stage software-pipelined prefetch: `s + 4` warms `map_l1` for movers, `s + 2` warms `FactBNode64` lines.
            // Skips stayers (`f9 == f0`) to eliminate useless `map_l1` L2/L3 misses and L1D pollution.
            if s + 4 < seg_end {
                let r4 = *seg_off_ptr.add(s + 4) as usize;
                if r4 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r4) as usize;
                    let f9 = *fu_l1_ptr.add(r4 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f0).cast::<i8>(), _MM_HINT_T0);
                        }
                        if f9 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f9).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                }
            }
            if s + 2 < seg_end {
                let r2 = *seg_off_ptr.add(s + 2) as usize;
                if r2 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r2) as usize;
                    let f9 = *fu_l1_ptr.add(r2 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f0) as usize);
                        }
                        if f9 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f9) as usize);
                        }
                    }
                }
            }

            let fl1_p = fu_l1_ptr.add(r0);
            let r0_raw = *fl1_p;
            let chg1 = if r0 + 16 <= row_end {
                k10_change_mask_avx512_unmasked(fl1_p)
            } else {
                k10_change_mask_avx512(fl1_p)
            };
            let h = if chg1 == 0 {
                *u1_cnt.get_unchecked_mut(0) = 10;
                *u1_mask.get_unchecked_mut(0) = 0x3FFu32;
                1usize
            } else if (chg1 & (chg1 - 1)) == 0 {
                let split = chg1.trailing_zeros() as usize + 1;
                let r1_raw = *fl1_p.add(split);
                if (r0_raw.max(r1_raw) as usize) >= map_l1_len {
                    break;
                }
                *u1_id.get_unchecked_mut(0) = *map_l1_ptr.add(r0_raw as usize);
                *u1_id.get_unchecked_mut(1) = *map_l1_ptr.add(r1_raw as usize);
                *u1_cnt.get_unchecked_mut(0) = split as u8;
                *u1_cnt.get_unchecked_mut(1) = (10 - split) as u8;
                let m0 = (1u32 << split) - 1;
                *u1_mask.get_unchecked_mut(0) = m0;
                *u1_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
                2usize
            } else {
                let hm = k10_decode_multi_runs_map_avx2(
                    fl1_p,
                    r0_raw,
                    chg1,
                    map_l1_ptr,
                    map_l1_len,
                    node_sink,
                    &mut u1_id,
                    &mut u1_cnt,
                    &mut u1_mask,
                );
                if hm == usize::MAX {
                    break;
                }
                hm
            };

            let mut seg_sum = [0.0f64; 2];
            acc_loc.step_k10(model_ptr.add(r0 * 2), dptr, true, h > 1, seg_sum.as_mut_ptr());

            let ss0 = seg_sum[0];
            let ss1 = seg_sum[1];
            let sm0 = ss0 * inv_k;
            let sm1 = ss1 * inv_k;
            let rb0 = 10.0 * c0_0 + ss0;
            let rb1 = 10.0 * c0_1 + ss1;
            b1sq_0 += (rb0 * rb0) * inv_k;
            b1sq_1 += (rb1 * rb1) * inv_k;
            vbal_0 += sm0;
            vbal_1 += sm1;
            b1g_00 += sm0 * ss0;
            b1g_01 += sm0 * ss1;
            b1g_11 += sm1 * ss1;
            cnt_loc += 1;

            if h == 1 {
                s += 1;
                continue;
            }

            *bl_ptr.add(bl_len) = h as u8;
            bl_len += 1;
            *bi_ptr.add(bi_len) = inv_k;
            bi_len += 1;
            if !br_ptr.is_null() {
                *br_ptr.add(br_len) = row_base + r0 as u32;
                br_len += 1;
            }
            let vsm = _mm_set_pd(sm1, sm0);
            let d0 = _mm512_load_pd(dptr);
            let d1 = _mm512_load_pd(dptr.add(8));
            let d2 = _mm256_load_pd(dptr.add(16));
            let mut be_cur = be_ptr.add(be_len);
            if h == 2 {
                let vsum = _mm_loadu_pd(seg_sum.as_ptr());
                let vr0 = subset_sum_k10_r2_avx512(*u1_mask.get_unchecked(0), d0, d1, d2);
                let vr1 = _mm_sub_pd(vsum, vr0);
                let swap2 = *u1_id.get_unchecked(0) > *u1_id.get_unchecked(1);
                let (p_first, vr_first, p_second, vr_second) = if swap2 { (1usize, vr1, 0usize, vr0) } else { (0usize, vr0, 1usize, vr1) };
                for (p, vr) in [(p_first, vr_first), (p_second, vr_second)] {
                    let u_u32 = *u1_id.get_unchecked(p);
                    let u = u_u32 as usize;
                    let mp_us = usize::from(*u1_cnt.get_unchecked(p));
                    let mp_u32 = mp_us as u32;
                    let mp = *M_K10_LUT.get_unchecked(mp_us);
                    let diag = *DIAG_K10_LUT.get_unchecked(mp_us);
                    let mut rhs_p = [0.0f64; R];
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), _mm_fnmadd_pd(_mm_set1_pd(mp), vsm, vr));
                    let ym = u64::from(*u1_mask.get_unchecked(p));
                    *be_cur = (u_u32 << 4) | mp_u32;
                    be_cur = be_cur.add(1);
                    let _ = node_sink.push_factb_node_l1_k10_avx2(u, diag, mp_u32, rhs_p, ym);
                }
            } else {
                let mut vr_rem = _mm_loadu_pd(seg_sum.as_ptr());
                for p in 0..h {
                    let mask_p = *u1_mask.get_unchecked(p);
                    let vr = if p + 1 < h {
                        let v = subset_sum_k10_r2_avx512(mask_p, d0, d1, d2);
                        vr_rem = _mm_sub_pd(vr_rem, v);
                        v
                    } else {
                        vr_rem
                    };
                    let u_u32 = *u1_id.get_unchecked(p);
                    let u = u_u32 as usize;
                    let mp_us = usize::from(*u1_cnt.get_unchecked(p));
                    let mp_u32 = mp_us as u32;
                    let mp = *M_K10_LUT.get_unchecked(mp_us);
                    let diag = *DIAG_K10_LUT.get_unchecked(mp_us);
                    let mut rhs_p = [0.0f64; R];
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), _mm_fnmadd_pd(_mm_set1_pd(mp), vsm, vr));
                    let ym = u64::from(mask_p);
                    *be_cur = (u_u32 << 4) | mp_u32;
                    be_cur = be_cur.add(1);
                    let _ = node_sink.push_factb_node_l1_k10_avx2(u, diag, mp_u32, rhs_p, ym);
                }
            }
            be_len += h;
            s += 1;
        }
        b_entries.set_len(be_len);
        b_lens.set_len(bl_len);
        b_inv_k.set_len(bi_len);
        if let Some(br) = b_r0.as_deref_mut() {
            br.set_len(br_len);
        }
    }

    *k10_acc = acc_loc;
    fast_b1sq[0] = b1sq_0;
    fast_b1sq[1] = b1sq_1;
    fast_b1_gram[0][0] = b1g_00;
    fast_b1_gram[0][1] = b1g_01;
    fast_b1_gram[1][1] = b1g_11;
    fast_vbal_mean_sub[0] = vbal_0;
    fast_vbal_mean_sub[1] = vbal_1;
    *fast_bal_s_cnt = cnt_loc;
    s
}

/// Call-free AVX2 fast10 inner loop for `run_factb_task_r_inner` (`R == 2`, `g_s == 10`, `id_map_s`, `FactBNode64Sink`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn run_factb_fast10_chunk_avx2<const R: usize, S: FactBSink<R>>(
    mut s: usize,
    seg_end: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    fu_s: &[u8],
    fu_l1: &[u32],
    map_l1: &[u32],
    model: &[f64],
    c0_arr: &[f64; R],
    loc_sum_d: &mut [f64; R],
    loc_sum_raw2: &mut [f64; R],
    loc_g_xx: &mut [[f64; R]; R],
    fast_b1sq: &mut [f64; R],
    fast_b1_gram: &mut [[f64; R]; R],
    fast_vbal_mean_sub: &mut [f64; R],
    fast_bal_s_cnt: &mut u64,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    b_r0: &mut Option<&mut Vec<u32>>,
) -> usize {
    use std::arch::x86_64::*;

    debug_assert_eq!(R, 2);
    if s >= seg_end || seg_end >= seg_off.len() || seg_end > seg_cnt.len() || small.rhs_s.len() < 20 {
        return s;
    }
    let row_end = seg_off[seg_end] as usize;
    if row_end > fu_s.len() || row_end > fu_l1.len() || row_end * 2 > model.len() {
        return s;
    }

    const ID8_BYTES: u64 = u64::from_ne_bytes([0, 1, 2, 3, 4, 5, 6, 7]);
    const ID2_BYTES: u16 = u16::from_ne_bytes([8, 9]);
    let inv_k = INV_K_LUT[10];
    let seg_off_ptr = seg_off.as_ptr();
    let seg_cnt_ptr = seg_cnt.as_ptr();
    let fu_s_ptr = fu_s.as_ptr();
    let fu_l1_ptr = fu_l1.as_ptr();
    let map_l1_ptr = map_l1.as_ptr();
    let map_l1_len = map_l1.len();
    let model_ptr = model.as_ptr();
    let rhs_ptr = small.rhs_s.as_mut_ptr();

    let be_ptr = b_entries.as_mut_ptr();
    let mut be_len = b_entries.len();
    let be_cap = b_entries.capacity();
    let bl_ptr = b_lens.as_mut_ptr();
    let mut bl_len = b_lens.len();
    let bl_cap = b_lens.capacity();
    let bi_ptr = b_inv_k.as_mut_ptr();
    let mut bi_len = b_inv_k.len();
    let bi_cap = b_inv_k.capacity();
    let (br_ptr, mut br_len, br_cap) = match b_r0.as_deref_mut() {
        Some(br) => (br.as_mut_ptr(), br.len(), br.capacity()),
        None => (std::ptr::null_mut(), 0usize, usize::MAX),
    };

    let c0_0 = c0_arr[0];
    let c0_1 = c0_arr[1];
    let mut sum_d0 = loc_sum_d[0];
    let mut sum_d1 = loc_sum_d[1];
    let mut raw2_0 = loc_sum_raw2[0];
    let mut raw2_1 = loc_sum_raw2[1];
    let mut gxx_00 = loc_g_xx[0][0];
    let mut gxx_01 = loc_g_xx[0][1];
    let mut gxx_11 = loc_g_xx[1][1];
    let mut b1sq_0 = fast_b1sq[0];
    let mut b1sq_1 = fast_b1sq[1];
    let mut b1g_00 = fast_b1_gram[0][0];
    let mut b1g_01 = fast_b1_gram[0][1];
    let mut b1g_11 = fast_b1_gram[1][1];
    let mut vbal_0 = fast_vbal_mean_sub[0];
    let mut vbal_1 = fast_vbal_mean_sub[1];
    let mut cnt_loc = *fast_bal_s_cnt;

    let mut d_a_buf = par::Align32([0.0f64; 24]);
    let dptr = d_a_buf.0.as_mut_ptr();
    let mut u1_cnt = [0u8; 16];
    let mut u1_mask = [0u32; 16];
    let mut u1_id = [0u32; 16];

    // SAFETY: all slice lengths up to `seg_end` / `row_end` verified above, and `Vec` capacities checked before every write.
    unsafe {
        let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
        let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
        while s < seg_end {
            if bl_len >= bl_cap || bi_len >= bi_cap || be_len + 10 > be_cap || (!br_ptr.is_null() && br_len >= br_cap) {
                break;
            }
            let k = *seg_cnt_ptr.add(s) as usize;
            let r0 = *seg_off_ptr.add(s) as usize;
            let r1 = *seg_off_ptr.add(s + 1) as usize;
            if k != 10
                || r1.wrapping_sub(r0) != 10
                || fu_s_ptr.add(r0).cast::<u64>().read_unaligned() != ID8_BYTES
                || fu_s_ptr.add(r0 + 8).cast::<u16>().read_unaligned() != ID2_BYTES
            {
                break;
            }

            if s + 4 < seg_end {
                let r4 = *seg_off_ptr.add(s + 4) as usize;
                if r4 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r4) as usize;
                    let f9 = *fu_l1_ptr.add(r4 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f0).cast::<i8>(), _MM_HINT_T0);
                        }
                        if f9 < map_l1_len {
                            _mm_prefetch(map_l1_ptr.add(f9).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                }
            }
            if s + 2 < seg_end {
                let r2 = *seg_off_ptr.add(s + 2) as usize;
                if r2 + 10 <= row_end {
                    let f0 = *fu_l1_ptr.add(r2) as usize;
                    let f9 = *fu_l1_ptr.add(r2 + 9) as usize;
                    if f9 != f0 {
                        if f0 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f0) as usize);
                        }
                        if f9 < map_l1_len {
                            node_sink.prefetch_l1(*map_l1_ptr.add(f9) as usize);
                        }
                    }
                }
            }

            let fl1_p = fu_l1_ptr.add(r0);
            let r0_raw = *fl1_p;
            let chg1 = k10_change_mask_avx2(fl1_p);
            let mut single_split_k10 = 0usize;
            let h = if chg1 == 0 {
                *u1_cnt.get_unchecked_mut(0) = 10;
                *u1_mask.get_unchecked_mut(0) = 0x3FFu32;
                1usize
            } else if (chg1 & (chg1 - 1)) == 0 {
                let split = chg1.trailing_zeros() as usize + 1;
                single_split_k10 = split;
                let r1_raw = *fl1_p.add(split);
                if (r0_raw.max(r1_raw) as usize) >= map_l1_len {
                    break;
                }
                *u1_id.get_unchecked_mut(0) = *map_l1_ptr.add(r0_raw as usize);
                *u1_id.get_unchecked_mut(1) = *map_l1_ptr.add(r1_raw as usize);
                *u1_cnt.get_unchecked_mut(0) = split as u8;
                *u1_cnt.get_unchecked_mut(1) = (10 - split) as u8;
                let m0 = (1u32 << split) - 1;
                *u1_mask.get_unchecked_mut(0) = m0;
                *u1_mask.get_unchecked_mut(1) = 0x3FFu32 ^ m0;
                2usize
            } else {
                let hm = k10_decode_multi_runs_map_avx2(
                    fl1_p,
                    r0_raw,
                    chg1,
                    map_l1_ptr,
                    map_l1_len,
                    node_sink,
                    &mut u1_id,
                    &mut u1_cnt,
                    &mut u1_mask,
                );
                if hm == usize::MAX {
                    break;
                }
                hm
            };

            let mptr = model_ptr.add(r0 * 2);
            let mut vs = _mm256_setzero_pd();
            let mut vgdiag = _mm256_setzero_pd();
            let mut vg01 = _mm256_setzero_pd();
            let mut vsr2 = _mm256_setzero_pd();
            let mut t = 0usize;
            while t + 2 <= 10 {
                let vz = _mm256_loadu_pd(mptr.add(t * 2));
                let vd = _mm256_sub_pd(vz, vc0_4);
                let rp = rhs_ptr.add(t * 2);
                _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
                if h > 1 {
                    _mm256_storeu_pd(dptr.add(t * 2), vd);
                }
                vs = _mm256_add_pd(vs, vd);
                vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                t += 2;
            }
            let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
            let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
            let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
            let g01 = _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01)) + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
            let ss0 = _mm_cvtsd_f64(vs_2);
            let ss1 = _mm_cvtsd_f64(_mm_unpackhi_pd(vs_2, vs_2));
            sum_d0 += ss0;
            sum_d1 += ss1;
            raw2_0 += _mm_cvtsd_f64(vsr2_2);
            raw2_1 += _mm_cvtsd_f64(_mm_unpackhi_pd(vsr2_2, vsr2_2));
            gxx_00 += _mm_cvtsd_f64(vgdiag_2);
            gxx_01 += g01;
            gxx_11 += _mm_cvtsd_f64(_mm_unpackhi_pd(vgdiag_2, vgdiag_2));

            let sm0 = ss0 * inv_k;
            let sm1 = ss1 * inv_k;
            let rb0 = 10.0 * c0_0 + ss0;
            let rb1 = 10.0 * c0_1 + ss1;
            b1sq_0 += (rb0 * rb0) * inv_k;
            b1sq_1 += (rb1 * rb1) * inv_k;
            vbal_0 += sm0;
            vbal_1 += sm1;
            b1g_00 += sm0 * ss0;
            b1g_01 += sm0 * ss1;
            b1g_11 += sm1 * ss1;
            cnt_loc += 1;

            if h == 1 {
                s += 1;
                continue;
            }

            *bl_ptr.add(bl_len) = h as u8;
            bl_len += 1;
            *bi_ptr.add(bi_len) = inv_k;
            bi_len += 1;
            if !br_ptr.is_null() {
                *br_ptr.add(br_len) = row_base + r0 as u32;
                br_len += 1;
            }
            let vsm = _mm_set_pd(sm1, sm0);
            let mut be_cur = be_ptr.add(be_len);
            if single_split_k10 != 0 {
                let (vr0, vr1) = if single_split_k10 <= 5 {
                    let mut vr = _mm_loadu_pd(dptr);
                    for t in 1..single_split_k10 {
                        vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                    }
                    (vr, _mm_sub_pd(vs_2, vr))
                } else {
                    let mut vr = _mm_loadu_pd(dptr.add(single_split_k10 * 2));
                    for t in (single_split_k10 + 1)..10 {
                        vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                    }
                    (_mm_sub_pd(vs_2, vr), vr)
                };
                let swap2 = *u1_id.get_unchecked(0) > *u1_id.get_unchecked(1);
                let (p_first, vr_first, p_second, vr_second) = if swap2 { (1usize, vr1, 0usize, vr0) } else { (0usize, vr0, 1usize, vr1) };
                for (p, vr) in [(p_first, vr_first), (p_second, vr_second)] {
                    let u_u32 = *u1_id.get_unchecked(p);
                    let u = u_u32 as usize;
                    let mp_us = usize::from(*u1_cnt.get_unchecked(p));
                    let mp_u32 = mp_us as u32;
                    let mp = *M_K10_LUT.get_unchecked(mp_us);
                    let diag = *DIAG_K10_LUT.get_unchecked(mp_us);
                    let mut rhs_p = [0.0f64; R];
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), _mm_fnmadd_pd(_mm_set1_pd(mp), vsm, vr));
                    let ym = u64::from(*u1_mask.get_unchecked(p));
                    *be_cur = (u_u32 << 4) | mp_u32;
                    be_cur = be_cur.add(1);
                    let _ = node_sink.push_factb_node_l1_k10_avx2(u, diag, mp_u32, rhs_p, ym);
                }
            } else {
                let swap2 = h == 2 && *u1_id.get_unchecked(0) > *u1_id.get_unchecked(1);
                let mut vr_rem = vs_2;
                for p_idx in 0..h {
                    let p = if swap2 { 1 - p_idx } else { p_idx };
                    let mask_p = *u1_mask.get_unchecked(p);
                    let vr = if p_idx + 1 < h {
                        let mut b = mask_p;
                        let t0 = b.trailing_zeros() as usize;
                        b &= b - 1;
                        let mut v = _mm_loadu_pd(dptr.add(t0 * 2));
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            v = _mm_add_pd(v, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        vr_rem = _mm_sub_pd(vr_rem, v);
                        v
                    } else {
                        vr_rem
                    };
                    let u_u32 = *u1_id.get_unchecked(p);
                    let u = u_u32 as usize;
                    let mp_us = usize::from(*u1_cnt.get_unchecked(p));
                    let mp_u32 = mp_us as u32;
                    let mp = *M_K10_LUT.get_unchecked(mp_us);
                    let diag = *DIAG_K10_LUT.get_unchecked(mp_us);
                    let mut rhs_p = [0.0f64; R];
                    _mm_storeu_pd(rhs_p.as_mut_ptr(), _mm_fnmadd_pd(_mm_set1_pd(mp), vsm, vr));
                    let ym = u64::from(mask_p);
                    *be_cur = (u_u32 << 4) | mp_u32;
                    be_cur = be_cur.add(1);
                    let _ = node_sink.push_factb_node_l1_k10_avx2(u, diag, mp_u32, rhs_p, ym);
                }
            }
            be_len += h;
            s += 1;
        }
        b_entries.set_len(be_len);
        b_lens.set_len(bl_len);
        b_inv_k.set_len(bi_len);
        if let Some(br) = b_r0.as_deref_mut() {
            br.set_len(br_len);
        }
    }

    loc_sum_d[0] = sum_d0;
    loc_sum_d[1] = sum_d1;
    loc_sum_raw2[0] = raw2_0;
    loc_sum_raw2[1] = raw2_1;
    loc_g_xx[0][0] = gxx_00;
    loc_g_xx[0][1] = gxx_01;
    loc_g_xx[1][1] = gxx_11;
    fast_b1sq[0] = b1sq_0;
    fast_b1sq[1] = b1sq_1;
    fast_b1_gram[0][0] = b1g_00;
    fast_b1_gram[0][1] = b1g_01;
    fast_b1_gram[1][1] = b1g_11;
    fast_vbal_mean_sub[0] = vbal_0;
    fast_vbal_mean_sub[1] = vbal_1;
    *fast_bal_s_cnt = cnt_loc;
    s
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_factb_task_r_inner<const R: usize, const AVX2: bool, const AVX512: bool, S: FactBSink<R>, A: K10Avx512Acc>(
    seg_range: std::ops::Range<usize>,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64; R],
    g_s: usize,
    small: &mut SmallAcc,
    node_sink: &mut S,
    b_entries: &mut Vec<u32>,
    b_lens: &mut Vec<u8>,
    b_inv_k: &mut Vec<f64>,
    row_base: u32,
    mut b_r0: Option<&mut Vec<u32>>,
    mut k10_acc: A,
) -> bool {
    let mut sc_opt: Option<SegScratch> = None;
    let full_s_mask: u64 = if g_s == 64 { u64::MAX } else { (1u64 << g_s) - 1 };
    let id_map_s = (0..g_s).all(|i| map_s[i] == i as u32);
    let c0_arr = *c0;
    let mut loc_sum_d = [0.0f64; R];
    let mut loc_sum_raw2 = [0.0f64; R];
    let mut loc_b1sq = [0.0f64; R];
    let mut loc_g_xx = [[0.0f64; R]; R];
    let mut loc_b1_gram = [[0.0f64; R]; R];
    let mut vbal_mean_sub = [0.0f64; R];
    let mut loc_bal_s_cnt = 0u64;
    let mut fast_b1sq = [0.0f64; R];
    let mut fast_b1_gram = [[0.0f64; R]; R];
    let mut fast_vbal_mean_sub = [0.0f64; R];
    let mut fast_bal_s_cnt = 0u64;

    let mut d_a_buf = par::Align64([0.0f64; 128]);
    let d_a = &mut d_a_buf.0;
    let mut u1_raw = [0u32; 16];
    let mut u1_cnt = [0u8; 16];
    let mut u1_mask = [0u32; 16];
    let mut u1_id = [0usize; 16];
    let mut rhs_loc = [[0.0f64; R]; 16];

    let mut s_cur = seg_range.start;
    let seg_end = seg_range.end;
    while s_cur < seg_end {
        #[cfg(target_arch = "x86_64")]
        if R == 2 && id_map_s && g_s == 10 && (AVX512 || AVX2) && node_sink.supports_fast10_nocall() {
            let k0 = seg_cnt[s_cur] as usize;
            if k0 == 10 {
                let r0 = seg_off[s_cur] as usize;
                let r1 = seg_off[s_cur + 1] as usize;
                if r1 - r0 == 10 && fu_s[r0..r0 + 8] == [0, 1, 2, 3, 4, 5, 6, 7] && fu_s[r0 + 8..r0 + 10] == [8, 9] {
                    if b_lens.len() == b_lens.capacity() {
                        b_lens.reserve(1);
                    }
                    if b_inv_k.len() == b_inv_k.capacity() {
                        b_inv_k.reserve(1);
                    }
                    if b_entries.len() + 10 > b_entries.capacity() {
                        b_entries.reserve(10);
                    }
                    if let Some(br) = b_r0.as_deref_mut() {
                        if br.len() == br.capacity() {
                            br.reserve(1);
                        }
                    }
                    let next_s = if AVX512 {
                        // SAFETY: AVX-512F+DQ+VL+AVX2+FMA verified by caller (`AVX512 == true`), `R == 2`, `g_s == 10`.
                        unsafe {
                            run_factb_fast10_chunk_avx512::<R, S, A>(
                                s_cur, seg_end, seg_off, seg_cnt, fu_s, fu_l1, map_l1, model, &c0_arr, &mut fast_b1sq, &mut fast_b1_gram,
                                &mut fast_vbal_mean_sub, &mut fast_bal_s_cnt, node_sink, b_entries, b_lens, b_inv_k, row_base, &mut b_r0, &mut k10_acc,
                            )
                        }
                    } else {
                        // SAFETY: AVX2+FMA verified by caller (`AVX2 == true`), `R == 2`, `g_s == 10`.
                        unsafe {
                            run_factb_fast10_chunk_avx2::<R, S>(
                                s_cur, seg_end, seg_off, seg_cnt, fu_s, fu_l1, map_l1, model, &c0_arr, &mut loc_sum_d, &mut loc_sum_raw2,
                                &mut loc_g_xx, &mut fast_b1sq, &mut fast_b1_gram, &mut fast_vbal_mean_sub, &mut fast_bal_s_cnt, small, node_sink,
                                b_entries, b_lens, b_inv_k, row_base, &mut b_r0,
                            )
                        }
                    };
                    if next_s > s_cur {
                        s_cur = next_s;
                        continue;
                    }
                }
            }
        }
        let s = s_cur;
        s_cur += 1;
        let k = seg_cnt[s] as usize;
        if k == 0 {
            continue;
        }
        let r0 = seg_off[s] as usize;
        let r1 = seg_off[s + 1] as usize;
        let full_seg = k == (r1 - r0);

        if k <= 32 && k * R <= d_a.len() && (full_seg || alive.is_some()) {
            let fast_s10 = full_seg
                && id_map_s
                && g_s == 10
                && k == 10
                && fu_s[r0..r0 + 8] == [0, 1, 2, 3, 4, 5, 6, 7]
                && fu_s[r0 + 8..r0 + 10] == [8, 9];
            if R != 2 || !fast_s10 {
                #[cfg(target_arch = "x86_64")]
                let ok = if AVX2 {
                    // SAFETY: AVX2+FMA enabled by `run_factb_task_r_avx512` / `run_factb_task_r_avx2`.
                    unsafe {
                        run_factb_seg_nonfast10_avx2::<R, S>(
                            r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, map_s, map_l1, model, &c0_arr, g_s, full_s_mask, &mut loc_sum_d,
                            &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram, &mut vbal_mean_sub, &mut loc_bal_s_cnt, small,
                            node_sink, b_entries, b_lens, b_inv_k, row_base, &mut b_r0, d_a, &mut u1_raw, &mut u1_cnt, &mut u1_mask, &mut u1_id,
                            &mut rhs_loc,
                        )
                    }
                } else {
                    run_factb_seg_nonfast10_scalar::<R, S>(
                        r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, map_s, map_l1, model, &c0_arr, g_s, full_s_mask, &mut loc_sum_d,
                        &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram, &mut vbal_mean_sub, &mut loc_bal_s_cnt, small,
                        node_sink, b_entries, b_lens, b_inv_k, row_base, &mut b_r0, d_a, &mut u1_raw, &mut u1_cnt, &mut u1_mask, &mut u1_id,
                        &mut rhs_loc,
                    )
                };
                #[cfg(not(target_arch = "x86_64"))]
                let ok = run_factb_seg_nonfast10_scalar::<R, S>(
                    r0, r1, k, full_seg, fast_s10, alive, fu_s, fu_l1, map_s, map_l1, model, &c0_arr, g_s, full_s_mask, &mut loc_sum_d,
                    &mut loc_sum_raw2, &mut loc_b1sq, &mut loc_g_xx, &mut loc_b1_gram, &mut vbal_mean_sub, &mut loc_bal_s_cnt, small, node_sink,
                    b_entries, b_lens, b_inv_k, row_base, &mut b_r0, d_a, &mut u1_raw, &mut u1_cnt, &mut u1_mask, &mut u1_id, &mut rhs_loc,
                );
                if !ok {
                    return false;
                }
                continue;
            }

            let fl1_seg = &fu_l1[r0..r0 + 10];
            let r0_raw = fl1_seg[0];
            u1_raw[0] = r0_raw;
            #[cfg(target_arch = "x86_64")]
            let chg1 = if AVX2 {
                // SAFETY: `fl1_seg` has length 10 and caller guarantees AVX2 when `AVX2 == true`.
                unsafe { k10_change_mask_avx2(fl1_seg.as_ptr()) }
            } else {
                ((fl1_seg[0] != fl1_seg[1]) as u32)
                    | (((fl1_seg[1] != fl1_seg[2]) as u32) << 1)
                    | (((fl1_seg[2] != fl1_seg[3]) as u32) << 2)
                    | (((fl1_seg[3] != fl1_seg[4]) as u32) << 3)
                    | (((fl1_seg[4] != fl1_seg[5]) as u32) << 4)
                    | (((fl1_seg[5] != fl1_seg[6]) as u32) << 5)
                    | (((fl1_seg[6] != fl1_seg[7]) as u32) << 6)
                    | (((fl1_seg[7] != fl1_seg[8]) as u32) << 7)
                    | (((fl1_seg[8] != fl1_seg[9]) as u32) << 8)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let chg1 = ((fl1_seg[0] != fl1_seg[1]) as u32)
                | (((fl1_seg[1] != fl1_seg[2]) as u32) << 1)
                | (((fl1_seg[2] != fl1_seg[3]) as u32) << 2)
                | (((fl1_seg[3] != fl1_seg[4]) as u32) << 3)
                | (((fl1_seg[4] != fl1_seg[5]) as u32) << 4)
                | (((fl1_seg[5] != fl1_seg[6]) as u32) << 5)
                | (((fl1_seg[6] != fl1_seg[7]) as u32) << 6)
                | (((fl1_seg[7] != fl1_seg[8]) as u32) << 7)
                | (((fl1_seg[8] != fl1_seg[9]) as u32) << 8);
            let mut single_split_k10 = 0usize;
            let h = if chg1 == 0 {
                u1_cnt[0] = 10;
                u1_mask[0] = 0x3FFu32;
                1usize
            } else if (chg1 & (chg1 - 1)) == 0 {
                let split = chg1.trailing_zeros() as usize + 1;
                single_split_k10 = split;
                u1_raw[1] = fl1_seg[split];
                u1_cnt[0] = split as u8;
                u1_cnt[1] = (10 - split) as u8;
                let m0 = (1u32 << split) - 1;
                u1_mask[0] = m0;
                u1_mask[1] = 0x3FFu32 ^ m0;
                2usize
            } else {
                k10_decode_multi_runs_cnt(fl1_seg, chg1, &mut u1_raw, &mut u1_cnt, &mut u1_mask)
            };

            let mut seg_sum = [0.0f64; R];
            #[cfg(target_arch = "x86_64")]
            if AVX512 {
                // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`, AVX-512F+DQ+VL verified.
                unsafe {
                    k10_acc.step_k10(model.as_ptr().add(r0 * 2), d_a.as_mut_ptr(), true, h > 1, seg_sum.as_mut_ptr());
                }
            } else if AVX2 {
                // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`, `small.rhs_s.len() >= 20`.
                unsafe {
                    use std::arch::x86_64::*;
                    let vc0_2 = _mm_loadu_pd(c0_arr.as_ptr());
                    let vc0_4 = _mm256_set_m128d(vc0_2, vc0_2);
                    let mptr = model.as_ptr().add(r0 * 2);
                    let dptr = d_a.as_mut_ptr();
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let mut vs = _mm256_setzero_pd();
                    let mut vgdiag = _mm256_setzero_pd();
                    let mut vg01 = _mm256_setzero_pd();
                    let mut vsr2 = _mm256_setzero_pd();
                    let mut t = 0usize;
                    while t + 2 <= 10 {
                        let vz = _mm256_loadu_pd(mptr.add(t * 2));
                        let vd = _mm256_sub_pd(vz, vc0_4);
                        if h == 1 {
                            let rp = rhs_ptr.add(t * 2);
                            _mm256_storeu_pd(rp, _mm256_add_pd(_mm256_loadu_pd(rp), vd));
                        } else {
                            _mm256_storeu_pd(dptr.add(t * 2), vd);
                        }
                        vs = _mm256_add_pd(vs, vd);
                        vsr2 = _mm256_fmadd_pd(vz, vz, vsr2);
                        vgdiag = _mm256_fmadd_pd(vd, vd, vgdiag);
                        vg01 = _mm256_fmadd_pd(vd, _mm256_permute_pd::<0b0101>(vd), vg01);
                        t += 2;
                    }
                    let vs_2 = _mm_add_pd(_mm256_castpd256_pd128(vs), _mm256_extractf128_pd::<1>(vs));
                    let vsr2_2 = _mm_add_pd(_mm256_castpd256_pd128(vsr2), _mm256_extractf128_pd::<1>(vsr2));
                    let vgdiag_2 = _mm_add_pd(_mm256_castpd256_pd128(vgdiag), _mm256_extractf128_pd::<1>(vgdiag));
                    let g01 = _mm_cvtsd_f64(_mm256_castpd256_pd128(vg01))
                        + _mm_cvtsd_f64(_mm256_extractf128_pd::<1>(vg01));
                    _mm_storeu_pd(seg_sum.as_mut_ptr(), vs_2);
                    _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs_2));
                    _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2_2));
                    let mut gtmp = [0.0f64; 2];
                    _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag_2);
                    loc_g_xx[0][0] += gtmp[0];
                    loc_g_xx[0][1] += g01;
                    loc_g_xx[1][1] += gtmp[1];
                }
            } else {
                // SAFETY: `r0 + 10 <= model.len()`, `c0_arr.len() == 2`, `d_a.len() >= 20`.
                unsafe {
                    use std::arch::x86_64::*;
                    let vc0 = _mm_loadu_pd(c0_arr.as_ptr());
                    let mptr = model.as_ptr().add(r0 * 2);
                    let dptr = d_a.as_mut_ptr();
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let mut vs = _mm_setzero_pd();
                    let mut vgdiag = _mm_setzero_pd();
                    let mut g01 = 0.0f64;
                    let mut vsr2 = _mm_setzero_pd();
                    for t in 0..10 {
                        let vz = _mm_loadu_pd(mptr.add(t * 2));
                        let vd = _mm_sub_pd(vz, vc0);
                        if h == 1 {
                            let rp = rhs_ptr.add(t * 2);
                            _mm_storeu_pd(rp, _mm_add_pd(_mm_loadu_pd(rp), vd));
                        } else {
                            _mm_storeu_pd(dptr.add(t * 2), vd);
                        }
                        vs = _mm_add_pd(vs, vd);
                        vsr2 = _mm_add_pd(vsr2, _mm_mul_pd(vz, vz));
                        vgdiag = _mm_add_pd(vgdiag, _mm_mul_pd(vd, vd));
                        g01 += _mm_cvtsd_f64(vd) * _mm_cvtsd_f64(_mm_unpackhi_pd(vd, vd));
                    }
                    _mm_storeu_pd(seg_sum.as_mut_ptr(), vs);
                    _mm_storeu_pd(loc_sum_d.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_d.as_ptr()), vs));
                    _mm_storeu_pd(loc_sum_raw2.as_mut_ptr(), _mm_add_pd(_mm_loadu_pd(loc_sum_raw2.as_ptr()), vsr2));
                    let mut gtmp = [0.0f64; 2];
                    _mm_storeu_pd(gtmp.as_mut_ptr(), vgdiag);
                    loc_g_xx[0][0] += gtmp[0];
                    loc_g_xx[0][1] += g01;
                    loc_g_xx[1][1] += gtmp[1];
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for t in 0..10 {
                let base = (r0 + t) * 2;
                let z0 = model[base];
                let z1 = model[base + 1];
                let d0 = z0 - c0_arr[0];
                let d1 = z1 - c0_arr[1];
                if h == 1 {
                    small.rhs_s[t * 2] += d0;
                    small.rhs_s[t * 2 + 1] += d1;
                } else {
                    d_a[t * 2] = d0;
                    d_a[t * 2 + 1] = d1;
                }
                loc_sum_d[0] += d0;
                loc_sum_d[1] += d1;
                loc_sum_raw2[0] += z0 * z0;
                loc_sum_raw2[1] += z1 * z1;
                seg_sum[0] += d0;
                seg_sum[1] += d1;
                loc_g_xx[0][0] += d0 * d0;
                loc_g_xx[0][1] += d0 * d1;
                loc_g_xx[1][1] += d1 * d1;
            }

            // SAFETY: `10 <= INV_K_LUT.len()`.
            let inv_k = unsafe { *INV_K_LUT.get_unchecked(10) };
            let mut seg_mean = [0.0f64; R];
            for j in 0..R {
                seg_mean[j] = seg_sum[j] * inv_k;
                let rb1 = 10.0 * c0_arr[j] + seg_sum[j];
                fast_b1sq[j] += (rb1 * rb1) * inv_k;
                fast_vbal_mean_sub[j] += seg_mean[j];
            }
            for a in 0..R {
                let ma = seg_mean[a];
                for b in a..R {
                    fast_b1_gram[a][b] += ma * seg_sum[b];
                }
            }
            fast_bal_s_cnt += 1;

            if h == 1 {
                continue;
            }

            for p in 0..h {
                let up = map_l1[u1_raw[p] as usize] as usize;
                u1_id[p] = up;
                node_sink.prefetch_l1(up);
            }
            if !AVX512 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `small.rhs_s.len() >= g_s * 2 >= 20`, `d_a.len() >= 20`.
                unsafe {
                    use std::arch::x86_64::*;
                    let rhs_ptr = small.rhs_s.as_mut_ptr();
                    let dptr = d_a.as_ptr();
                    if AVX2 {
                        for t in (0..10).step_by(2) {
                            let dst = rhs_ptr.add(t * 2);
                            _mm256_storeu_pd(dst, _mm256_add_pd(_mm256_loadu_pd(dst), _mm256_loadu_pd(dptr.add(t * 2))));
                        }
                    } else {
                        for t in 0..10 {
                            let dst = rhs_ptr.add(t * 2);
                            _mm_storeu_pd(dst, _mm_add_pd(_mm_loadu_pd(dst), _mm_loadu_pd(dptr.add(t * 2))));
                        }
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for t in 0..10 {
                    small.rhs_s[t * 2] += d_a[t * 2];
                    small.rhs_s[t * 2 + 1] += d_a[t * 2 + 1];
                }
            }

            if single_split_k10 != 0 {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `1 <= single_split_k10 <= 9`, `d_a.len() >= 20`, `seg_sum.len() == 2`, `rhs_loc.len() >= 2`.
                unsafe {
                    use std::arch::x86_64::*;
                    let dptr = d_a.as_ptr();
                    let vsum = _mm_loadu_pd(seg_sum.as_ptr());
                    let rptr = rhs_loc.as_mut_ptr().cast::<f64>();
                    if single_split_k10 <= 5 {
                        let mut vr0 = _mm_setzero_pd();
                        for t in 0..single_split_k10 {
                            vr0 = _mm_add_pd(vr0, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        _mm_storeu_pd(rptr, vr0);
                        _mm_storeu_pd(rptr.add(2), _mm_sub_pd(vsum, vr0));
                    } else {
                        let mut vr1 = _mm_setzero_pd();
                        for t in single_split_k10..10 {
                            vr1 = _mm_add_pd(vr1, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        _mm_storeu_pd(rptr.add(2), vr1);
                        _mm_storeu_pd(rptr, _mm_sub_pd(vsum, vr1));
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    if single_split_k10 <= 5 {
                        let (mut r0a, mut r0b) = (0.0f64, 0.0f64);
                        for t in 0..single_split_k10 {
                            r0a += d_a[t * 2];
                            r0b += d_a[t * 2 + 1];
                        }
                        rhs_loc[0][0] = r0a;
                        rhs_loc[0][1] = r0b;
                        rhs_loc[1][0] = seg_sum[0] - r0a;
                        rhs_loc[1][1] = seg_sum[1] - r0b;
                    } else {
                        let (mut r1a, mut r1b) = (0.0f64, 0.0f64);
                        for t in single_split_k10..10 {
                            r1a += d_a[t * 2];
                            r1b += d_a[t * 2 + 1];
                        }
                        rhs_loc[1][0] = r1a;
                        rhs_loc[1][1] = r1b;
                        rhs_loc[0][0] = seg_sum[0] - r1a;
                        rhs_loc[0][1] = seg_sum[1] - r1b;
                    }
                }
            } else {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: `h <= 10`, `u1_mask[p] != 0` has bits in `0..10`, `d_a.len() >= 20`.
                unsafe {
                    use std::arch::x86_64::*;
                    let dptr = d_a.as_ptr();
                    let rptr = rhs_loc.as_mut_ptr().cast::<f64>();
                    for p in 0..h {
                        let mut b = u1_mask[p];
                        let t0 = b.trailing_zeros() as usize;
                        b &= b - 1;
                        let mut vr = _mm_loadu_pd(dptr.add(t0 * 2));
                        while b != 0 {
                            let t = b.trailing_zeros() as usize;
                            b &= b - 1;
                            vr = _mm_add_pd(vr, _mm_loadu_pd(dptr.add(t * 2)));
                        }
                        _mm_storeu_pd(rptr.add(p * 2), vr);
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for p in 0..h {
                    let mut r0 = 0.0f64;
                    let mut r1 = 0.0f64;
                    let mut b = u1_mask[p];
                    while b != 0 {
                        let t = b.trailing_zeros() as usize;
                        b &= b - 1;
                        r0 += d_a[t * 2];
                        r1 += d_a[t * 2 + 1];
                    }
                    rhs_loc[p][0] = r0;
                    rhs_loc[p][1] = r1;
                }
            }

            vec_push_fast(b_lens, h as u8);
            vec_push_fast(b_inv_k, inv_k);
            if let Some(br) = b_r0.as_deref_mut() {
                vec_push_fast(br, row_base + r0 as u32);
            }
            vec_ensure_cap(b_entries, h);
            let emit_order: &[usize] = if h == 2 && u1_id[0] > u1_id[1] { &[1, 0] } else { &[0, 1] };
            for p_idx in 0..h {
                let p = if h == 2 { emit_order[p_idx] } else { p_idx };
                let u = u1_id[p];
                let mp_u32 = u32::from(u1_cnt[p]);
                let mp = f64::from(mp_u32);
                let mut rhs_p = rhs_loc[p];
                for j in 0..R {
                    rhs_p[j] -= mp * seg_mean[j];
                }
                let ym = u64::from(u1_mask[p]);
                // SAFETY: `vec_ensure_cap(b_entries, h)` reserved `h` slots for this loop.
                unsafe { vec_push_unchecked(b_entries, ((u as u32) << 4) | mp_u32) };
                node_sink.push_factb_node_l1(u, mp - (mp * mp) * inv_k, mp_u32, rhs_p, ym);
            }
            continue;
        }

        if !run_factb_seg_slow_r::<R, S>(
            r0,
            r1,
            k,
            full_seg,
            alive,
            fu_s,
            fu_l1,
            map_s,
            map_l1,
            model,
            &c0_arr,
            g_s,
            full_s_mask,
            &mut loc_sum_d,
            &mut loc_sum_raw2,
            &mut loc_b1sq,
            &mut loc_g_xx,
            &mut loc_b1_gram,
            &mut vbal_mean_sub,
            &mut loc_bal_s_cnt,
            small,
            node_sink,
            b_entries,
            b_lens,
            b_inv_k,
            row_base,
            b_r0.as_deref_mut(),
            &mut sc_opt,
        ) {
            return false;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if R == 2 && AVX512 {
        let mut sum_d_add = [0.0f64; 2];
        let mut r2_add = [0.0f64; 2];
        let mut gd_add = [0.0f64; 2];
        let mut g01_add = 0.0f64;
        // SAFETY: `R == 2`, `AVX512` matches `K10Avx512Acc` impl, stack arrays have len 2.
        let flushed = unsafe {
            k10_acc.flush(
                small.rhs_s.as_mut_ptr(),
                sum_d_add.as_mut_ptr(),
                r2_add.as_mut_ptr(),
                gd_add.as_mut_ptr(),
                &mut g01_add,
            )
        };
        if flushed {
            loc_sum_d[0] += sum_d_add[0];
            loc_sum_d[1] += sum_d_add[1];
            loc_sum_raw2[0] += r2_add[0];
            loc_sum_raw2[1] += r2_add[1];
            loc_g_xx[0][0] += gd_add[0];
            loc_g_xx[1][1] += gd_add[1];
            loc_g_xx[0][1] += g01_add;
        }
    }
    for j in 0..R {
        loc_b1sq[j] += fast_b1sq[j];
        vbal_mean_sub[j] += fast_vbal_mean_sub[j];
        for b in j..R {
            loc_b1_gram[j][b] += fast_b1_gram[j][b];
        }
    }
    loc_bal_s_cnt += fast_bal_s_cnt;

    if vbal_mean_sub.iter().any(|&v| v != 0.0) {
        for a in 0..g_s {
            let dst = &mut small.rhs_s[a * R..(a + 1) * R];
            for j in 0..R {
                dst[j] -= vbal_mean_sub[j];
            }
        }
    }
    for j in 0..R {
        small.sum_d[j] += loc_sum_d[j];
        small.sum_d2[j] += loc_g_xx[j][j];
        small.sum_raw2[j] += loc_sum_raw2[j];
        small.b1sq[j] += loc_b1sq[j];
        for b in j..R {
            small.g_xx[j * R + b] += loc_g_xx[j][b];
            small.b1_gram[j * R + b] += loc_b1_gram[j][b];
        }
    }
    small.bal_s_cnt += loc_bal_s_cnt;
    true
}

fn small_large_connected_from_factb(g_s: usize, g_l1: usize, nodes: &FactBNodesOut, bkt_shift: u32, r: usize) -> bool {
    if g_s <= 1 || g_l1 <= 1 {
        return true;
    }
    match nodes {
        FactBNodesOut::Packed64 { raw, ptr_off, len, .. } => {
            let mut parent = [0u32; 64];
            for a in 0..g_s {
                parent[a] = a as u32;
            }
            let mut comps = g_s;
            // SAFETY: `raw` + `ptr_off` holds `len` aligned `FactBNode64` elements.
            let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + *ptr_off) as *const FactBNode64, *len) };
            for n in nodes_sl {
                let mut first = u32::MAX;
                for (a, &cnt) in n.bal_cnt[..g_s].iter().enumerate() {
                    if cnt != 0 {
                        if first == u32::MAX {
                            first = a as u32;
                        } else if uf_union_stop(&mut parent[..g_s], first, a as u32, &mut comps, 1) {
                            return true;
                        }
                    }
                }
            }
            comps <= 1
        }
        FactBNodesOut::Generic(n) => small_large_connected_from_nodes(g_s, g_l1, n, &BktLayout::uniform(g_l1, bkt_shift), false, r),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_factb_pass<const R: usize>(
    n_seg0_tot: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64],
    g_s: usize,
    g_l1: usize,
    raw_cnt_l1: &[u32],
    pool: &Pool,
) -> Result<Option<FactBPassOut>, RfError> {
    let mut c0_arr = [0.0f64; R];
    c0_arr.copy_from_slice(&c0[..R]);

    let nt = n_seg0_tot.div_ceil(6_250).clamp(1, 16);
    let mut tb = Vec::with_capacity(nt + 1);
    for t in 0..=nt {
        tb.push((t * n_seg0_tot) / nt);
    }
    const NB: usize = 32;
    let bkt_shift = g_l1.div_ceil(NB).max(1).next_power_of_two().trailing_zeros();
    let n_bkt = ((g_l1 - 1) >> bkt_shift) + 1;
    let bkt_fb = BktLayout::uniform(g_l1, bkt_shift);

    let max_p64_raw = if g_s >= 2 {
        (u16::MAX as u32).saturating_mul((g_s as u32) / 2).max(u16::MAX as u32)
    } else {
        u16::MAX as u32
    };
    let use_packed64 = R == 2 && g_s <= 16 && g_l1 > 0 && raw_cnt_l1[..g_l1].iter().all(|&c| c <= max_p64_raw);
    let need_sat_check = use_packed64 && raw_cnt_l1[..g_l1].iter().any(|&c| c >= u16::MAX as u32);

    if nt == 1 || pool.threads() <= 1 {
        let mut b_entries = Vec::with_capacity(n_seg0_tot.saturating_mul(6));
        let mut b_lens = Vec::with_capacity(n_seg0_tot);
        let mut b_inv_k = Vec::with_capacity(n_seg0_tot);
        let mut tot_small = SmallAcc::new(R, g_s);
        if use_packed64 {
            let mut raw = par::take_f64_zeroed(g_l1 * 8 + 8, pool)?;
            let base_addr = raw.as_mut_ptr() as usize;
            let ptr_off = (64 - (base_addr & 63)) & 63;
            let unbal_ls = {
                // SAFETY: `raw` has `(g_l1 + 1) * 64` bytes, `ptr_off <= 56`, aligned to 64 bytes; `FactBNode64` is 64-byte all-zeros-valid POD.
                let nodes_sl = unsafe { std::slice::from_raw_parts_mut((base_addr + ptr_off) as *mut FactBNode64, g_l1) };
                let mut node_sink = FactBNode64Sink {
                    nodes: nodes_sl,
                    unbal_ls: Vec::new(),
                    g_s,
                    avx2: par::has_avx2_fma(),
                };
                for t in 0..nt {
                    let mut loc_small = SmallAcc::new(R, g_s);
                    let ok = run_factb_task_r::<R, FactBNode64Sink<'_>>(
                        tb[t]..tb[t + 1],
                        seg_off,
                        seg_cnt,
                        alive,
                        fu_s,
                        fu_l1,
                        map_s,
                        map_l1,
                        model,
                        &c0_arr,
                        g_s,
                        &mut loc_small,
                        &mut node_sink,
                        &mut b_entries,
                        &mut b_lens,
                        &mut b_inv_k,
                        0,
                        None,
                    );
                    if !ok {
                        par::recycle_f64(raw);
                        par::recycle_u32(b_entries);
                        par::recycle_u8(b_lens);
                        par::recycle_f64(b_inv_k);
                        return Ok(None);
                    }
                    if t == 0 {
                        tot_small = loc_small;
                    } else {
                        loc_small.fold_into(&mut tot_small, R);
                    }
                }
                node_sink.unbal_ls
            };
            // SAFETY: same aligned slice covering `0..g_l1`, immutable borrow only.
            let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + ptr_off) as *const FactBNode64, g_l1) };
            let saturated = need_sat_check
                && (0..g_l1).any(|g| raw_cnt_l1[g] >= u16::MAX as u32 && nodes_sl[g].bal_cnt[..g_s].iter().any(|&v| v == u16::MAX));
            if !saturated {
                let mut tot_keep = 0usize;
                for bk in 0..n_bkt {
                    let row0 = bk << bkt_shift;
                    let row1 = ((bk + 1) << bkt_shift).min(g_l1);
                    let nk = (row0..row1)
                        .filter(|&g| raw_cnt_l1[g] > 0 && nodes_sl[g].diag > REDUNDANT * f64::from(raw_cnt_l1[g]))
                        .count();
                    tot_keep += nk;
                }
                return Ok(Some(FactBPassOut {
                    tot_small,
                    nodes: FactBNodesOut::Packed64 {
                        raw,
                        ptr_off,
                        len: g_l1,
                        unbal_ls,
                        nl_keep: tot_keep,
                    },
                    b_entries,
                    b_lens,
                    b_inv_k,
                    n_bkt,
                    bkt_shift,
                }));
            }
            par::recycle_f64(raw);
            b_entries.clear();
            b_lens.clear();
            b_inv_k.clear();
        }

        let mut node_sink = DirectNodeSink::new(&bkt_fb, R, g_s, false);
        for t in 0..nt {
            let mut loc_small = SmallAcc::new(R, g_s);
            let ok = run_factb_task_r::<R, DirectNodeSink>(
                tb[t]..tb[t + 1],
                seg_off,
                seg_cnt,
                alive,
                fu_s,
                fu_l1,
                map_s,
                map_l1,
                model,
                &c0_arr,
                g_s,
                &mut loc_small,
                &mut node_sink,
                &mut b_entries,
                &mut b_lens,
                &mut b_inv_k,
                0,
                None,
            );
            if !ok {
                par::recycle_u32(b_entries);
                par::recycle_u8(b_lens);
                par::recycle_f64(b_inv_k);
                return Ok(None);
            }
            if t == 0 {
                tot_small = loc_small;
            } else {
                loc_small.fold_into(&mut tot_small, R);
            }
        }
        let mut nr_keep = Vec::with_capacity(n_bkt);
        let mut nr_keep_l1 = Vec::with_capacity(n_bkt);
        for bk in 0..n_bkt {
            let row0 = bk << bkt_shift;
            let row1 = ((bk + 1) << bkt_shift).min(g_l1);
            let nk = (row0..row1)
                .filter(|&g| raw_cnt_l1[g] > 0 && node_sink.diag[g] > REDUNDANT * f64::from(raw_cnt_l1[g]))
                .count();
            nr_keep.push(nk);
            nr_keep_l1.push(nk);
        }
        return Ok(Some(FactBPassOut {
            tot_small,
            nodes: FactBNodesOut::Generic(NodesOut::Direct {
                diag: node_sink.diag,
                rhs: node_sink.rhs,
                bal_cnt: node_sink.bal_cnt,
                unbal_bkts: node_sink.unbal_bkts,
                l2_nodes: None,
                nr_keep,
                nr_keep_l1,
            }),
            b_entries,
            b_lens,
            b_inv_k,
            n_bkt,
            bkt_shift,
        }));
    }

    type TaskOut<const R: usize> = (SmallAcc, Vec<Vec<NodeUpd<R, u32>>>, Vec<Vec<(u64, f64)>>, Vec<u32>, Vec<u8>, Vec<f64>);
    let parts: Vec<Result<TaskOut<R>, RfError>> = par::par_map_strided(pool, nt, |t| {
        let segs_t = tb[t + 1] - tb[t];
        let node_cap = (segs_t.saturating_mul(2) / n_bkt.max(1)).clamp(16, 4096);
        let mut node_sink = BktNodeSink::<R, u32>::new(&bkt_fb, node_cap, g_s);
        let mut loc_small = SmallAcc::new(R, g_s);
        let mut b_ent = Vec::with_capacity(segs_t * 6);
        let mut b_ln = Vec::with_capacity(segs_t);
        let mut b_ik = Vec::with_capacity(segs_t);
        let ok = run_factb_task_r::<R, BktNodeSink<R, u32>>(
            tb[t]..tb[t + 1],
            seg_off,
            seg_cnt,
            alive,
            fu_s,
            fu_l1,
            map_s,
            map_l1,
            model,
            &c0_arr,
            g_s,
            &mut loc_small,
            &mut node_sink,
            &mut b_ent,
            &mut b_ln,
            &mut b_ik,
            0,
            None,
        );
        if !ok {
            return Err(RfError::Internal("factb_seg_limit".into()));
        }
        Ok((loc_small, node_sink.node_bkts, node_sink.unbal_ls_bkts, b_ent, b_ln, b_ik))
    });
    let mut ok_parts = Vec::with_capacity(nt);
    for p in parts {
        match p {
            Ok(v) => ok_parts.push(v),
            Err(RfError::Internal(msg)) if msg == "factb_seg_limit" => return Ok(None),
            Err(e) => return Err(e),
        }
    }

    let mut be_off = Vec::with_capacity(nt + 1);
    let mut bl_off = Vec::with_capacity(nt + 1);
    be_off.push(0usize);
    bl_off.push(0usize);
    let mut tot_be = 0usize;
    let mut tot_bl = 0usize;
    for p in &ok_parts {
        tot_be += p.3.len();
        tot_bl += p.4.len();
        be_off.push(tot_be);
        bl_off.push(tot_bl);
    }

    let mut all_node_bkts = Vec::with_capacity(nt);
    let mut all_unbal_ls_bkts = Vec::with_capacity(nt);
    let mut be_chunks = Vec::with_capacity(nt);
    let mut bl_chunks = Vec::with_capacity(nt);
    let mut bik_chunks = Vec::with_capacity(nt);
    let mut it = ok_parts.into_iter();
    let (mut tot_small, nb0, ub0, be0, bl0, bik0) = it.next().expect("nt >= 1");
    all_node_bkts.push(nb0);
    all_unbal_ls_bkts.push(ub0);
    be_chunks.push(be0);
    bl_chunks.push(bl0);
    bik_chunks.push(bik0);
    for (loc_small, nb, ub, be, bl, bik) in it {
        loc_small.fold_into(&mut tot_small, R);
        all_node_bkts.push(nb);
        all_unbal_ls_bkts.push(ub);
        be_chunks.push(be);
        bl_chunks.push(bl);
        bik_chunks.push(bik);
    }

    let (b_entries, b_lens, b_inv_k) = if pool.threads() > 1 && tot_be >= 65_536 {
        let mut be_u = par::take_u32_uninit(tot_be)?;
        let mut bl_u = par::take_u8_uninit(tot_bl)?;
        let mut bik_u = par::take_f64_uninit(tot_bl)?;
        let be_p = SyncMutPtr(be_u.as_mut_ptr());
        let bl_p = SyncMutPtr(bl_u.as_mut_ptr());
        let bik_p = SyncMutPtr(bik_u.as_mut_ptr());
        let be_chunks_ref = &be_chunks;
        let bl_chunks_ref = &bl_chunks;
        let bik_chunks_ref = &bik_chunks;
        let be_off_ref = &be_off;
        let bl_off_ref = &bl_off;
        par::par_for_strided(pool, nt, |t| {
            let _ = (&be_p, &bl_p, &bik_p);
            let be_s = &be_chunks_ref[t];
            let bl_s = &bl_chunks_ref[t];
            let bik_s = &bik_chunks_ref[t];
            // SAFETY: exact matching slice lengths, initialized sources copied into disjoint `MaybeUninit` destinations.
            unsafe {
                std::ptr::copy_nonoverlapping(be_s.as_ptr() as *const MaybeUninit<u32>, be_p.0.add(be_off_ref[t]), be_s.len());
                std::ptr::copy_nonoverlapping(bl_s.as_ptr() as *const MaybeUninit<u8>, bl_p.0.add(bl_off_ref[t]), bl_s.len());
                std::ptr::copy_nonoverlapping(bik_s.as_ptr() as *const MaybeUninit<f64>, bik_p.0.add(bl_off_ref[t]), bik_s.len());
            }
        });
        drop(be_chunks);
        drop(bl_chunks);
        drop(bik_chunks);
        // SAFETY: every element of `0..tot_be` / `0..tot_bl` was overwritten above.
        unsafe { (par::assume_init(be_u), par::assume_init(bl_u), par::assume_init(bik_u)) }
    } else {
        let mut b_entries = Vec::with_capacity(tot_be);
        let mut b_lens = Vec::with_capacity(tot_bl);
        let mut b_inv_k = Vec::with_capacity(tot_bl);
        for ((be, bl), bik) in be_chunks.into_iter().zip(bl_chunks).zip(bik_chunks) {
            b_entries.extend(be);
            b_lens.extend(bl);
            b_inv_k.extend(bik);
        }
        (b_entries, b_lens, b_inv_k)
    };

    let nodes = reduce_bkt_panel_nodes::<R, u32>(
        &bkt_fb,
        &all_node_bkts,
        &all_unbal_ls_bkts,
        &[],
        g_s,
        g_l1,
        0,
        raw_cnt_l1,
        pool,
    )?;

    Ok(Some(FactBPassOut {
        tot_small,
        nodes: FactBNodesOut::Generic(nodes),
        b_entries,
        b_lens,
        b_inv_k,
        n_bkt,
        bkt_shift,
    }))
}

#[allow(clippy::too_many_arguments)]
fn run_factb_pass_dispatch(
    r: usize,
    n_seg0_tot: usize,
    seg_off: &[u32],
    seg_cnt: &[u32],
    alive: Option<&[u8]>,
    fu_s: &[u8],
    fu_l1: &[u32],
    map_s: &[u32; 64],
    map_l1: &[u32],
    model: &[f64],
    c0: &[f64],
    g_s: usize,
    g_l1: usize,
    raw_cnt_l1: &[u32],
    pool: &Pool,
) -> Result<Option<FactBPassOut>, RfError> {
    match r {
        1 => run_factb_pass::<1>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, g_l1, raw_cnt_l1, pool),
        2 => run_factb_pass::<2>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, g_l1, raw_cnt_l1, pool),
        3 => run_factb_pass::<3>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, g_l1, raw_cnt_l1, pool),
        4 => run_factb_pass::<4>(n_seg0_tot, seg_off, seg_cnt, alive, fu_s, fu_l1, map_s, map_l1, model, c0, g_s, g_l1, raw_cnt_l1, pool),
        _ => unreachable!("ols_panel only handles 1 <= r <= 4"),
    }
}

static FACTB_M_LUT: [f64; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0,
    8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
];

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_onepass_r2_avx2(s0: usize, s1: usize, b_off: &[u32], b_entries: &[u32], b_inv_k: &[f64], p_l: &[f64], acc_out: &mut [f64]) {
    use std::arch::x86_64::*;
    let bo_ptr = b_off.as_ptr();
    let be_ptr = b_entries.as_ptr();
    let ik_ptr = b_inv_k.as_ptr();
    let pl_ptr = p_l.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let acc_ptr = acc_out.as_mut_ptr();
    for s in s0..s1 {
        // SAFETY: `s < b_off.len() - 1`, `e0..e1 <= b_entries.len() - 16` (`16` zero sentinels at tail), `u < nl_keep`, `s < b_inv_k.len()`.
        unsafe {
            let e0 = *bo_ptr.add(s) as usize;
            let e1 = *bo_ptr.add(s + 1) as usize;
            let ik = _mm_set1_pd(*ik_ptr.add(s));
            let mut tv0 = _mm_setzero_pd();
            let mut tv1 = _mm_setzero_pd();
            let mut p = e0;
            while p + 2 <= e1 {
                let ep = *be_ptr.add(p + 8);
                let up = ((ep >> 4) as usize) * 2;
                _mm_prefetch(pl_ptr.add(up).cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(acc_ptr.add(up).cast::<i8>(), _MM_HINT_T0);
                let ea = *be_ptr.add(p);
                let eb = *be_ptr.add(p + 1);
                let ma = _mm_load1_pd(lut_ptr.add((ea & 0xF) as usize));
                let mb = _mm_load1_pd(lut_ptr.add((eb & 0xF) as usize));
                tv0 = _mm_fmadd_pd(ma, _mm_loadu_pd(pl_ptr.add(((ea >> 4) as usize) * 2)), tv0);
                tv1 = _mm_fmadd_pd(mb, _mm_loadu_pd(pl_ptr.add(((eb >> 4) as usize) * 2)), tv1);
                p += 2;
            }
            let mut tv = _mm_add_pd(tv0, tv1);
            if p < e1 {
                let e = *be_ptr.add(p);
                let m = _mm_load1_pd(lut_ptr.add((e & 0xF) as usize));
                tv = _mm_fmadd_pd(m, _mm_loadu_pd(pl_ptr.add(((e >> 4) as usize) * 2)), tv);
            }
            tv = _mm_mul_pd(tv, ik);
            for p in e0..e1 {
                let e = *be_ptr.add(p);
                let u = ((e >> 4) as usize) * 2;
                let m = _mm_load1_pd(lut_ptr.add((e & 0xF) as usize));
                let ap = acc_ptr.add(u);
                _mm_storeu_pd(ap, _mm_fmadd_pd(m, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Default)]
struct FactBChunkBuckets {
    ent: [Vec<u32>; 11],
    ik: [Vec<f64>; 11],
    other_off: Vec<u32>,
    other_ent: Vec<u32>,
    other_ik: Vec<f64>,
}

#[cfg(target_arch = "x86_64")]
fn build_factb_chunk_bucket(s0: usize, s1: usize, b_off: &[u32], b_entries: &[u32], b_inv_k: &[f64]) -> FactBChunkBuckets {
    let mut cnt = [0usize; 11];
    let mut other_segs = 0usize;
    let mut other_nnz = 0usize;
    for s in s0..s1 {
        let h = (b_off[s + 1] - b_off[s]) as usize;
        if (2..=10).contains(&h) {
            cnt[h] += 1;
        } else {
            other_segs += 1;
            other_nnz += h;
        }
    }
    let mut cb = FactBChunkBuckets::default();
    for h in 2..=10 {
        if cnt[h] > 0 {
            cb.ent[h].reserve_exact(cnt[h] * h);
            cb.ik[h].reserve_exact(cnt[h]);
        }
    }
    if other_segs > 0 {
        cb.other_off.reserve_exact(other_segs + 1);
        cb.other_off.push(0);
        cb.other_ent.reserve_exact(other_nnz);
        cb.other_ik.reserve_exact(other_segs);
    }
    for s in s0..s1 {
        let e0 = b_off[s] as usize;
        let e1 = b_off[s + 1] as usize;
        let h = e1 - e0;
        if (2..=10).contains(&h) {
            cb.ent[h].extend_from_slice(&b_entries[e0..e1]);
            cb.ik[h].push(b_inv_k[s]);
        } else {
            cb.other_ent.extend_from_slice(&b_entries[e0..e1]);
            cb.other_off.push(cb.other_ent.len() as u32);
            cb.other_ik.push(b_inv_k[s]);
        }
    }
    cb
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_onepass_pa_h_r2_avx2<const H: usize, const PREF: bool>(n: usize, ent: &[u32], ik: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    if n == 0 {
        return;
    }
    debug_assert!(H >= 2 && H <= 10 && ent.len() >= n * H && ik.len() >= n);
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pa_u16 = pa.as_mut_ptr().cast::<u16>();
    let pf_dist: usize = if H <= 3 { 8 } else if H <= 6 { 6 } else { 4 };
    macro_rules! ld_pa2 {
        ($idx:expr, $u:ident, $m:ident, $p:ident, $ep:expr) => {
            let e = *$ep.add($idx) as usize;
            let $u = e & !0xF;
            let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
            let $p = _mm_loadu_pd(pa_u16.add($u).cast::<f64>());
        };
    }
    macro_rules! st_pa2 {
        ($u:expr, $m:ident, $tv:expr) => {
            let ap = pa_u16.add($u + 8).cast::<f64>();
            _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
        };
    }
    if H <= 3 {
        let mut s = 0usize;
        while s + 2 <= n {
            // SAFETY: `s + 1 < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                if PREF && s + pf_dist + 1 < n {
                    let np = ent_ptr.add((s + pf_dist) * H);
                    for i in 0..(2 * H) {
                        _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                let epa = ent_ptr.add(s * H);
                let epb = epa.add(H);
                if H == 2 {
                    ld_pa2!(0, u0a, m0a, p0a, epa);
                    ld_pa2!(1, u1a, m1a, p1a, epa);
                    let tva = _mm_mul_pd(_mm_fmadd_pd(m1a, p1a, _mm_mul_pd(m0a, p0a)), _mm_set1_pd(*ik_ptr.add(s)));
                    ld_pa2!(0, u0b, m0b, p0b, epb);
                    ld_pa2!(1, u1b, m1b, p1b, epb);
                    let tvb = _mm_mul_pd(_mm_fmadd_pd(m1b, p1b, _mm_mul_pd(m0b, p0b)), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_pa2!(u0a, m0a, tva);
                    st_pa2!(u1a, m1a, tva);
                    st_pa2!(u0b, m0b, tvb);
                    st_pa2!(u1b, m1b, tvb);
                } else {
                    ld_pa2!(0, u0a, m0a, p0a, epa);
                    ld_pa2!(1, u1a, m1a, p1a, epa);
                    ld_pa2!(2, u2a, m2a, p2a, epa);
                    let tva = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)), _mm_mul_pd(m1a, p1a)),
                        _mm_set1_pd(*ik_ptr.add(s)),
                    );
                    ld_pa2!(0, u0b, m0b, p0b, epb);
                    ld_pa2!(1, u1b, m1b, p1b, epb);
                    ld_pa2!(2, u2b, m2b, p2b, epb);
                    let tvb = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)), _mm_mul_pd(m1b, p1b)),
                        _mm_set1_pd(*ik_ptr.add(s + 1)),
                    );
                    st_pa2!(u0a, m0a, tva);
                    st_pa2!(u1a, m1a, tva);
                    st_pa2!(u2a, m2a, tva);
                    st_pa2!(u0b, m0b, tvb);
                    st_pa2!(u1b, m1b, tvb);
                    st_pa2!(u2b, m2b, tvb);
                }
            }
            s += 2;
        }
        if s < n {
            // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                let ep = ent_ptr.add(s * H);
                if H == 2 {
                    ld_pa2!(0, u0, m0, p0, ep);
                    ld_pa2!(1, u1, m1, p1, ep);
                    let tv = _mm_mul_pd(_mm_fmadd_pd(m1, p1, _mm_mul_pd(m0, p0)), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa2!(u0, m0, tv);
                    st_pa2!(u1, m1, tv);
                } else {
                    ld_pa2!(0, u0, m0, p0, ep);
                    ld_pa2!(1, u1, m1, p1, ep);
                    ld_pa2!(2, u2, m2, p2, ep);
                    let tv = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)), _mm_mul_pd(m1, p1)),
                        _mm_set1_pd(*ik_ptr.add(s)),
                    );
                    st_pa2!(u0, m0, tv);
                    st_pa2!(u1, m1, tv);
                    st_pa2!(u2, m2, tv);
                }
            }
        }
        return;
    }
    for s in 0..n {
        // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
        unsafe {
            if PREF && s + pf_dist < n {
                let np = ent_ptr.add((s + pf_dist) * H);
                for i in 0..H {
                    _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let ep = ent_ptr.add(s * H);
            if H == 4 {
                ld_pa2!(0, u0, m0, p0, ep);
                ld_pa2!(1, u1, m1, p1, ep);
                ld_pa2!(2, u2, m2, p2, ep);
                ld_pa2!(3, u3, m3, p3, ep);
                let acc0 = _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa2!(u0, m0, tv);
                st_pa2!(u1, m1, tv);
                st_pa2!(u2, m2, tv);
                st_pa2!(u3, m3, tv);
                continue;
            }
            if H == 5 {
                ld_pa2!(0, u0, m0, p0, ep);
                ld_pa2!(1, u1, m1, p1, ep);
                ld_pa2!(2, u2, m2, p2, ep);
                ld_pa2!(3, u3, m3, p3, ep);
                ld_pa2!(4, u4, m4, p4, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa2!(u0, m0, tv);
                st_pa2!(u1, m1, tv);
                st_pa2!(u2, m2, tv);
                st_pa2!(u3, m3, tv);
                st_pa2!(u4, m4, tv);
                continue;
            }
            if H == 6 {
                ld_pa2!(0, u0, m0, p0, ep);
                ld_pa2!(1, u1, m1, p1, ep);
                ld_pa2!(2, u2, m2, p2, ep);
                ld_pa2!(3, u3, m3, p3, ep);
                ld_pa2!(4, u4, m4, p4, ep);
                ld_pa2!(5, u5, m5, p5, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1)));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa2!(u0, m0, tv);
                st_pa2!(u1, m1, tv);
                st_pa2!(u2, m2, tv);
                st_pa2!(u3, m3, tv);
                st_pa2!(u4, m4, tv);
                st_pa2!(u5, m5, tv);
                continue;
            }
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let u = ei & !0xF;
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                let pv = _mm_loadu_pd(pa_u16.add(u).cast::<f64>());
                if (i & 1) == 0 {
                    acc0 = _mm_fmadd_pd(mv, pv, acc0);
                } else {
                    acc1 = _mm_fmadd_pd(mv, pv, acc1);
                }
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let ap = pa_u16.add((ei & !0xF) + 8).cast::<f64>();
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(mv, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_onepass_pa_other_r2_avx2<const PREF: bool>(off: &[u32], ent: &[u32], ik: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    if ik.is_empty() {
        return;
    }
    let off_ptr = off.as_ptr();
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pa_u16 = pa.as_mut_ptr().cast::<u16>();
    let n_other = ik.len();
    for s in 0..n_other {
        // SAFETY: `s < ik.len()`, `off.len() == ik.len() + 1`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
        unsafe {
            if PREF && s + 2 < n_other {
                let ne0 = *off_ptr.add(s + 2) as usize;
                let ne1 = *off_ptr.add(s + 3) as usize;
                let lim = ne1.min(ne0 + 4);
                for q in ne0..lim {
                    _mm_prefetch(pa_u16.add((*ent_ptr.add(q) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let e0 = *off_ptr.add(s) as usize;
            let e1 = *off_ptr.add(s + 1) as usize;
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut p = e0;
            while p + 2 <= e1 {
                let ea = *ent_ptr.add(p) as usize;
                let eb = *ent_ptr.add(p + 1) as usize;
                let ma = _mm_load1_pd(lut_ptr.add(ea & 0xF));
                let mb = _mm_load1_pd(lut_ptr.add(eb & 0xF));
                acc0 = _mm_fmadd_pd(ma, _mm_loadu_pd(pa_u16.add(ea & !0xF).cast::<f64>()), acc0);
                acc1 = _mm_fmadd_pd(mb, _mm_loadu_pd(pa_u16.add(eb & !0xF).cast::<f64>()), acc1);
                p += 2;
            }
            if p < e1 {
                let e = *ent_ptr.add(p) as usize;
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                acc0 = _mm_fmadd_pd(m, _mm_loadu_pd(pa_u16.add(e & !0xF).cast::<f64>()), acc0);
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for q in e0..e1 {
                let e = *ent_ptr.add(q) as usize;
                let ap = pa_u16.add((e & !0xF) + 8).cast::<f64>();
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(m, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_run_chunk_pa_r2_avx2<const PREF: bool>(cb: &FactBChunkBuckets, pa: &mut [f64]) {
    // SAFETY: bucket slices and `pa` match caller invariants.
    unsafe {
        factb_onepass_pa_h_r2_avx2::<2, PREF>(cb.ik[2].len(), &cb.ent[2], &cb.ik[2], pa);
        factb_onepass_pa_h_r2_avx2::<3, PREF>(cb.ik[3].len(), &cb.ent[3], &cb.ik[3], pa);
        factb_onepass_pa_h_r2_avx2::<4, PREF>(cb.ik[4].len(), &cb.ent[4], &cb.ik[4], pa);
        factb_onepass_pa_h_r2_avx2::<5, PREF>(cb.ik[5].len(), &cb.ent[5], &cb.ik[5], pa);
        factb_onepass_pa_h_r2_avx2::<6, PREF>(cb.ik[6].len(), &cb.ent[6], &cb.ik[6], pa);
        factb_onepass_pa_h_r2_avx2::<7, PREF>(cb.ik[7].len(), &cb.ent[7], &cb.ik[7], pa);
        factb_onepass_pa_h_r2_avx2::<8, PREF>(cb.ik[8].len(), &cb.ent[8], &cb.ik[8], pa);
        factb_onepass_pa_h_r2_avx2::<9, PREF>(cb.ik[9].len(), &cb.ent[9], &cb.ik[9], pa);
        factb_onepass_pa_h_r2_avx2::<10, PREF>(cb.ik[10].len(), &cb.ent[10], &cb.ik[10], pa);
        factb_onepass_pa_other_r2_avx2::<PREF>(&cb.other_off, &cb.other_ent, &cb.other_ik, pa);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_onepass_sep_h_r2_avx2<const H: usize, const PREF: bool>(n: usize, ent: &[u32], ik: &[f64], p_l: &[f64], acc: &mut [f64]) {
    use std::arch::x86_64::*;
    if n == 0 {
        return;
    }
    debug_assert!(H >= 2 && H <= 10 && ent.len() >= n * H && ik.len() >= n);
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pl_bytes = p_l.as_ptr().cast::<u8>();
    let acc_bytes = acc.as_mut_ptr().cast::<u8>();
    let pf_dist: usize = if H <= 3 { 8 } else if H <= 6 { 6 } else { 4 };
    for s in 0..n {
        // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
        unsafe {
            if PREF && s + pf_dist < n {
                let np = ent_ptr.add((s + pf_dist) * H);
                for i in 0..H {
                    let u = (*np.add(i) as usize) & !0xF;
                    _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let ep = ent_ptr.add(s * H);
            macro_rules! ld_sep2 {
                ($idx:expr, $u:ident, $m:ident, $p:ident) => {
                    let e = *ep.add($idx) as usize;
                    let $u = e & !0xF;
                    let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                    let $p = _mm_loadu_pd(pl_bytes.add($u).cast::<f64>());
                };
            }
            macro_rules! st_sep2 {
                ($u:expr, $m:ident, $tv:expr) => {
                    let ap = acc_bytes.add($u).cast::<f64>();
                    _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
                };
            }
            if H == 2 {
                ld_sep2!(0, u0, m0, p0);
                ld_sep2!(1, u1, m1, p1);
                let tv = _mm_mul_pd(_mm_fmadd_pd(m1, p1, _mm_mul_pd(m0, p0)), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep2!(u0, m0, tv);
                st_sep2!(u1, m1, tv);
                continue;
            }
            if H == 3 {
                ld_sep2!(0, u0, m0, p0);
                ld_sep2!(1, u1, m1, p1);
                ld_sep2!(2, u2, m2, p2);
                let acc0 = _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0));
                let acc1 = _mm_mul_pd(m1, p1);
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep2!(u0, m0, tv);
                st_sep2!(u1, m1, tv);
                st_sep2!(u2, m2, tv);
                continue;
            }
            if H == 4 {
                ld_sep2!(0, u0, m0, p0);
                ld_sep2!(1, u1, m1, p1);
                ld_sep2!(2, u2, m2, p2);
                ld_sep2!(3, u3, m3, p3);
                let acc0 = _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep2!(u0, m0, tv);
                st_sep2!(u1, m1, tv);
                st_sep2!(u2, m2, tv);
                st_sep2!(u3, m3, tv);
                continue;
            }
            if H == 5 {
                ld_sep2!(0, u0, m0, p0);
                ld_sep2!(1, u1, m1, p1);
                ld_sep2!(2, u2, m2, p2);
                ld_sep2!(3, u3, m3, p3);
                ld_sep2!(4, u4, m4, p4);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep2!(u0, m0, tv);
                st_sep2!(u1, m1, tv);
                st_sep2!(u2, m2, tv);
                st_sep2!(u3, m3, tv);
                st_sep2!(u4, m4, tv);
                continue;
            }
            if H == 6 {
                ld_sep2!(0, u0, m0, p0);
                ld_sep2!(1, u1, m1, p1);
                ld_sep2!(2, u2, m2, p2);
                ld_sep2!(3, u3, m3, p3);
                ld_sep2!(4, u4, m4, p4);
                ld_sep2!(5, u5, m5, p5);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1)));
                let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep2!(u0, m0, tv);
                st_sep2!(u1, m1, tv);
                st_sep2!(u2, m2, tv);
                st_sep2!(u3, m3, tv);
                st_sep2!(u4, m4, tv);
                st_sep2!(u5, m5, tv);
                continue;
            }
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let u = ei & !0xF;
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                let pv = _mm_loadu_pd(pl_bytes.add(u).cast::<f64>());
                if (i & 1) == 0 {
                    acc0 = _mm_fmadd_pd(mv, pv, acc0);
                } else {
                    acc1 = _mm_fmadd_pd(mv, pv, acc1);
                }
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let ap = acc_bytes.add(ei & !0xF).cast::<f64>();
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(mv, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_onepass_sep_other_r2_avx2<const PREF: bool>(off: &[u32], ent: &[u32], ik: &[f64], p_l: &[f64], acc: &mut [f64]) {
    use std::arch::x86_64::*;
    if ik.is_empty() {
        return;
    }
    let off_ptr = off.as_ptr();
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pl_bytes = p_l.as_ptr().cast::<u8>();
    let acc_bytes = acc.as_mut_ptr().cast::<u8>();
    let n_other = ik.len();
    for s in 0..n_other {
        // SAFETY: `s < ik.len()`, `off.len() == ik.len() + 1`, `u < nl_keep`.
        unsafe {
            if PREF && s + 2 < n_other {
                let ne0 = *off_ptr.add(s + 2) as usize;
                let ne1 = *off_ptr.add(s + 3) as usize;
                let lim = ne1.min(ne0 + 4);
                for q in ne0..lim {
                    let u = (*ent_ptr.add(q) as usize) & !0xF;
                    _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let e0 = *off_ptr.add(s) as usize;
            let e1 = *off_ptr.add(s + 1) as usize;
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut p = e0;
            while p + 2 <= e1 {
                let ea = *ent_ptr.add(p) as usize;
                let eb = *ent_ptr.add(p + 1) as usize;
                let ma = _mm_load1_pd(lut_ptr.add(ea & 0xF));
                let mb = _mm_load1_pd(lut_ptr.add(eb & 0xF));
                acc0 = _mm_fmadd_pd(ma, _mm_loadu_pd(pl_bytes.add(ea & !0xF).cast::<f64>()), acc0);
                acc1 = _mm_fmadd_pd(mb, _mm_loadu_pd(pl_bytes.add(eb & !0xF).cast::<f64>()), acc1);
                p += 2;
            }
            if p < e1 {
                let e = *ent_ptr.add(p) as usize;
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                acc0 = _mm_fmadd_pd(m, _mm_loadu_pd(pl_bytes.add(e & !0xF).cast::<f64>()), acc0);
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for q in e0..e1 {
                let e = *ent_ptr.add(q) as usize;
                let ap = acc_bytes.add(e & !0xF).cast::<f64>();
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(m, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_run_chunk_sep_r2_avx2<const PREF: bool>(cb: &FactBChunkBuckets, p_l: &[f64], acc: &mut [f64]) {
    // SAFETY: bucket slices, `p_l`, and `acc` match caller invariants.
    unsafe {
        factb_onepass_sep_h_r2_avx2::<2, PREF>(cb.ik[2].len(), &cb.ent[2], &cb.ik[2], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<3, PREF>(cb.ik[3].len(), &cb.ent[3], &cb.ik[3], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<4, PREF>(cb.ik[4].len(), &cb.ent[4], &cb.ik[4], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<5, PREF>(cb.ik[5].len(), &cb.ent[5], &cb.ik[5], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<6, PREF>(cb.ik[6].len(), &cb.ent[6], &cb.ik[6], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<7, PREF>(cb.ik[7].len(), &cb.ent[7], &cb.ik[7], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<8, PREF>(cb.ik[8].len(), &cb.ent[8], &cb.ik[8], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<9, PREF>(cb.ik[9].len(), &cb.ent[9], &cb.ik[9], p_l, acc);
        factb_onepass_sep_h_r2_avx2::<10, PREF>(cb.ik[10].len(), &cb.ent[10], &cb.ik[10], p_l, acc);
        factb_onepass_sep_other_r2_avx2::<PREF>(&cb.other_off, &cb.other_ent, &cb.other_ik, p_l, acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_onepass_pa_h_r2_avx512<const H: usize, const PREF: bool>(n: usize, ent: &[u32], ik: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    if n == 0 {
        return;
    }
    debug_assert!(H >= 2 && H <= 10 && ent.len() >= n * H && ik.len() >= n);
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pa_u16 = pa.as_mut_ptr().cast::<u16>();
    let pf_dist: usize = if H <= 3 { 16 } else if H <= 6 { 10 } else { 6 };
    macro_rules! ld_pa {
        ($idx:expr, $u:ident, $m:ident, $p:ident, $ep:expr) => {
            let e = *$ep.add($idx) as usize;
            let $u = e & !0xF;
            let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
            let $p = _mm_loadu_pd(pa_u16.add($u).cast::<f64>());
        };
    }
    macro_rules! ldb_pa {
        ($idx:expr, $m:ident, $p:ident, $ep:expr) => {
            let e = *$ep.add($idx) as usize;
            let u = e & !0xF;
            let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
            let $p = _mm_loadu_pd(pa_u16.add(u).cast::<f64>());
        };
    }
    macro_rules! st_pa {
        ($u:expr, $m:ident, $tv:expr) => {
            let ap = pa_u16.add($u + 8).cast::<f64>();
            _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
        };
    }
    macro_rules! stb_pa {
        ($idx:expr, $m:ident, $tv:expr, $ep:expr) => {
            let u = (*$ep.add($idx) as usize) & !0xF;
            let ap = pa_u16.add(u + 8).cast::<f64>();
            _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
        };
    }
    if H <= 4 {
        let mut s = 0usize;
        if H == 2 {
            while s + 4 <= n {
                // SAFETY: `s + 3 < n`, `ent` covers `n * 2`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
                unsafe {
                    if PREF && s + pf_dist + 3 < n {
                        let np = ent_ptr.add((s + pf_dist) * 2);
                        for i in 0..8 {
                            _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                    let epa = ent_ptr.add(s * 2);
                    let epb = epa.add(2);
                    let epc = epa.add(4);
                    let epd = epa.add(6);
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    ld_pa!(0, u0b, m0b, p0b, epb);
                    ld_pa!(1, u1b, m1b, p1b, epb);
                    ldb_pa!(0, m0c, p0c, epc);
                    ldb_pa!(1, m1c, p1c, epc);
                    ldb_pa!(0, m0d, p0d, epd);
                    ldb_pa!(1, m1d, p1d, epd);
                    let tva = _mm_mul_pd(_mm_fmadd_pd(m1a, p1a, _mm_mul_pd(m0a, p0a)), _mm_set1_pd(*ik_ptr.add(s)));
                    let tvb = _mm_mul_pd(_mm_fmadd_pd(m1b, p1b, _mm_mul_pd(m0b, p0b)), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    let tvc = _mm_mul_pd(_mm_fmadd_pd(m1c, p1c, _mm_mul_pd(m0c, p0c)), _mm_set1_pd(*ik_ptr.add(s + 2)));
                    let tvd = _mm_mul_pd(_mm_fmadd_pd(m1d, p1d, _mm_mul_pd(m0d, p0d)), _mm_set1_pd(*ik_ptr.add(s + 3)));
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u0b, m0b, tvb);
                    st_pa!(u1b, m1b, tvb);
                    stb_pa!(0, m0c, tvc, epc);
                    stb_pa!(1, m1c, tvc, epc);
                    stb_pa!(0, m0d, tvd, epd);
                    stb_pa!(1, m1d, tvd, epd);
                }
                s += 4;
            }
        }
        while s + 2 <= n {
            // SAFETY: `s + 1 < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                if PREF && s + pf_dist + 1 < n {
                    let np = ent_ptr.add((s + pf_dist) * H);
                    for i in 0..(2 * H) {
                        _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                let epa = ent_ptr.add(s * H);
                let epb = epa.add(H);
                if H == 2 {
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    let tva = _mm_mul_pd(_mm_fmadd_pd(m1a, p1a, _mm_mul_pd(m0a, p0a)), _mm_set1_pd(*ik_ptr.add(s)));
                    ld_pa!(0, u0b, m0b, p0b, epb);
                    ld_pa!(1, u1b, m1b, p1b, epb);
                    let tvb = _mm_mul_pd(_mm_fmadd_pd(m1b, p1b, _mm_mul_pd(m0b, p0b)), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u0b, m0b, tvb);
                    st_pa!(u1b, m1b, tvb);
                } else if H == 3 {
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    ld_pa!(2, u2a, m2a, p2a, epa);
                    let tva = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)), _mm_mul_pd(m1a, p1a)),
                        _mm_set1_pd(*ik_ptr.add(s)),
                    );
                    ld_pa!(0, u0b, m0b, p0b, epb);
                    ld_pa!(1, u1b, m1b, p1b, epb);
                    ld_pa!(2, u2b, m2b, p2b, epb);
                    let tvb = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)), _mm_mul_pd(m1b, p1b)),
                        _mm_set1_pd(*ik_ptr.add(s + 1)),
                    );
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u2a, m2a, tva);
                    st_pa!(u0b, m0b, tvb);
                    st_pa!(u1b, m1b, tvb);
                    st_pa!(u2b, m2b, tvb);
                } else {
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    ld_pa!(2, u2a, m2a, p2a, epa);
                    ld_pa!(3, u3a, m3a, p3a, epa);
                    let acc0a = _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a));
                    let acc1a = _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ld_pa!(0, u0b, m0b, p0b, epb);
                    ld_pa!(1, u1b, m1b, p1b, epb);
                    ld_pa!(2, u2b, m2b, p2b, epb);
                    ld_pa!(3, u3b, m3b, p3b, epb);
                    let acc0b = _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b));
                    let acc1b = _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u2a, m2a, tva);
                    st_pa!(u3a, m3a, tva);
                    st_pa!(u0b, m0b, tvb);
                    st_pa!(u1b, m1b, tvb);
                    st_pa!(u2b, m2b, tvb);
                    st_pa!(u3b, m3b, tvb);
                }
            }
            s += 2;
        }
        if s < n {
            // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                let ep = ent_ptr.add(s * H);
                if H == 2 {
                    ld_pa!(0, u0, m0, p0, ep);
                    ld_pa!(1, u1, m1, p1, ep);
                    let tv = _mm_mul_pd(_mm_fmadd_pd(m1, p1, _mm_mul_pd(m0, p0)), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa!(u0, m0, tv);
                    st_pa!(u1, m1, tv);
                } else if H == 3 {
                    ld_pa!(0, u0, m0, p0, ep);
                    ld_pa!(1, u1, m1, p1, ep);
                    ld_pa!(2, u2, m2, p2, ep);
                    let tv = _mm_mul_pd(_mm_add_pd(_mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)), _mm_mul_pd(m1, p1)), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa!(u0, m0, tv);
                    st_pa!(u1, m1, tv);
                    st_pa!(u2, m2, tv);
                } else {
                    ld_pa!(0, u0, m0, p0, ep);
                    ld_pa!(1, u1, m1, p1, ep);
                    ld_pa!(2, u2, m2, p2, ep);
                    ld_pa!(3, u3, m3, p3, ep);
                    let acc0 = _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0));
                    let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa!(u0, m0, tv);
                    st_pa!(u1, m1, tv);
                    st_pa!(u2, m2, tv);
                    st_pa!(u3, m3, tv);
                }
            }
        }
        return;
    }
    if H == 5 || H == 6 {
        let mut s = 0usize;
        while s + 2 <= n {
            // SAFETY: `s + 1 < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                if PREF && s + pf_dist + 1 < n {
                    let np = ent_ptr.add((s + pf_dist) * H);
                    for i in 0..(2 * H) {
                        _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                let epa = ent_ptr.add(s * H);
                let epb = epa.add(H);
                if H == 5 {
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    ld_pa!(2, u2a, m2a, p2a, epa);
                    ld_pa!(3, u3a, m3a, p3a, epa);
                    ld_pa!(4, u4a, m4a, p4a, epa);
                    let acc0a = _mm_fmadd_pd(m4a, p4a, _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)));
                    let acc1a = _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ldb_pa!(0, m0b, p0b, epb);
                    ldb_pa!(1, m1b, p1b, epb);
                    ldb_pa!(2, m2b, p2b, epb);
                    ldb_pa!(3, m3b, p3b, epb);
                    ldb_pa!(4, m4b, p4b, epb);
                    let acc0b = _mm_fmadd_pd(m4b, p4b, _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)));
                    let acc1b = _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u2a, m2a, tva);
                    st_pa!(u3a, m3a, tva);
                    st_pa!(u4a, m4a, tva);
                    stb_pa!(0, m0b, tvb, epb);
                    stb_pa!(1, m1b, tvb, epb);
                    stb_pa!(2, m2b, tvb, epb);
                    stb_pa!(3, m3b, tvb, epb);
                    stb_pa!(4, m4b, tvb, epb);
                } else {
                    ld_pa!(0, u0a, m0a, p0a, epa);
                    ld_pa!(1, u1a, m1a, p1a, epa);
                    ld_pa!(2, u2a, m2a, p2a, epa);
                    ld_pa!(3, u3a, m3a, p3a, epa);
                    ld_pa!(4, u4a, m4a, p4a, epa);
                    ld_pa!(5, u5a, m5a, p5a, epa);
                    let acc0a = _mm_fmadd_pd(m4a, p4a, _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)));
                    let acc1a = _mm_fmadd_pd(m5a, p5a, _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a)));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ldb_pa!(0, m0b, p0b, epb);
                    ldb_pa!(1, m1b, p1b, epb);
                    ldb_pa!(2, m2b, p2b, epb);
                    ldb_pa!(3, m3b, p3b, epb);
                    ldb_pa!(4, m4b, p4b, epb);
                    ldb_pa!(5, m5b, p5b, epb);
                    let acc0b = _mm_fmadd_pd(m4b, p4b, _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)));
                    let acc1b = _mm_fmadd_pd(m5b, p5b, _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b)));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_pa!(u0a, m0a, tva);
                    st_pa!(u1a, m1a, tva);
                    st_pa!(u2a, m2a, tva);
                    st_pa!(u3a, m3a, tva);
                    st_pa!(u4a, m4a, tva);
                    st_pa!(u5a, m5a, tva);
                    stb_pa!(0, m0b, tvb, epb);
                    stb_pa!(1, m1b, tvb, epb);
                    stb_pa!(2, m2b, tvb, epb);
                    stb_pa!(3, m3b, tvb, epb);
                    stb_pa!(4, m4b, tvb, epb);
                    stb_pa!(5, m5b, tvb, epb);
                }
            }
            s += 2;
        }
        if s < n {
            // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
            unsafe {
                let ep = ent_ptr.add(s * H);
                if H == 5 {
                    ld_pa!(0, u0, m0, p0, ep);
                    ld_pa!(1, u1, m1, p1, ep);
                    ld_pa!(2, u2, m2, p2, ep);
                    ld_pa!(3, u3, m3, p3, ep);
                    ld_pa!(4, u4, m4, p4, ep);
                    let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                    let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa!(u0, m0, tv);
                    st_pa!(u1, m1, tv);
                    st_pa!(u2, m2, tv);
                    st_pa!(u3, m3, tv);
                    st_pa!(u4, m4, tv);
                } else {
                    ld_pa!(0, u0, m0, p0, ep);
                    ld_pa!(1, u1, m1, p1, ep);
                    ld_pa!(2, u2, m2, p2, ep);
                    ld_pa!(3, u3, m3, p3, ep);
                    ld_pa!(4, u4, m4, p4, ep);
                    ld_pa!(5, u5, m5, p5, ep);
                    let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                    let acc1 = _mm_fmadd_pd(m5, p5, _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1)));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_pa!(u0, m0, tv);
                    st_pa!(u1, m1, tv);
                    st_pa!(u2, m2, tv);
                    st_pa!(u3, m3, tv);
                    st_pa!(u4, m4, tv);
                    st_pa!(u5, m5, tv);
                }
            }
        }
        return;
    }
    for s in 0..n {
        // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
        unsafe {
            if PREF && s + pf_dist < n {
                let np = ent_ptr.add((s + pf_dist) * H);
                for i in 0..H {
                    _mm_prefetch(pa_u16.add((*np.add(i) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let ep = ent_ptr.add(s * H);
            if H == 7 {
                ld_pa!(0, u0, m0, p0, ep);
                ld_pa!(1, u1, m1, p1, ep);
                ld_pa!(2, u2, m2, p2, ep);
                ld_pa!(3, u3, m3, p3, ep);
                ldb_pa!(4, m4, p4, ep);
                ldb_pa!(5, m5, p5, ep);
                ldb_pa!(6, m6, p6, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_mul_pd(m3, p3);
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa!(u0, m0, tv);
                st_pa!(u1, m1, tv);
                st_pa!(u2, m2, tv);
                st_pa!(u3, m3, tv);
                stb_pa!(4, m4, tv, ep);
                stb_pa!(5, m5, tv, ep);
                stb_pa!(6, m6, tv, ep);
                continue;
            }
            if H == 8 {
                ld_pa!(0, u0, m0, p0, ep);
                ld_pa!(1, u1, m1, p1, ep);
                ld_pa!(2, u2, m2, p2, ep);
                ld_pa!(3, u3, m3, p3, ep);
                ldb_pa!(4, m4, p4, ep);
                ldb_pa!(5, m5, p5, ep);
                ldb_pa!(6, m6, p6, ep);
                ldb_pa!(7, m7, p7, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa!(u0, m0, tv);
                st_pa!(u1, m1, tv);
                st_pa!(u2, m2, tv);
                st_pa!(u3, m3, tv);
                stb_pa!(4, m4, tv, ep);
                stb_pa!(5, m5, tv, ep);
                stb_pa!(6, m6, tv, ep);
                stb_pa!(7, m7, tv, ep);
                continue;
            }
            if H == 9 {
                ld_pa!(0, u0, m0, p0, ep);
                ld_pa!(1, u1, m1, p1, ep);
                ld_pa!(2, u2, m2, p2, ep);
                ld_pa!(3, u3, m3, p3, ep);
                ldb_pa!(4, m4, p4, ep);
                ldb_pa!(5, m5, p5, ep);
                ldb_pa!(6, m6, p6, ep);
                ldb_pa!(7, m7, p7, ep);
                ldb_pa!(8, m8, p8, ep);
                let acc0 = _mm_fmadd_pd(m8, p8, _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa!(u0, m0, tv);
                st_pa!(u1, m1, tv);
                st_pa!(u2, m2, tv);
                st_pa!(u3, m3, tv);
                stb_pa!(4, m4, tv, ep);
                stb_pa!(5, m5, tv, ep);
                stb_pa!(6, m6, tv, ep);
                stb_pa!(7, m7, tv, ep);
                stb_pa!(8, m8, tv, ep);
                continue;
            }
            if H == 10 {
                ld_pa!(0, u0, m0, p0, ep);
                ld_pa!(1, u1, m1, p1, ep);
                ld_pa!(2, u2, m2, p2, ep);
                ld_pa!(3, u3, m3, p3, ep);
                ldb_pa!(4, m4, p4, ep);
                ldb_pa!(5, m5, p5, ep);
                ldb_pa!(6, m6, p6, ep);
                ldb_pa!(7, m7, p7, ep);
                ldb_pa!(8, m8, p8, ep);
                ldb_pa!(9, m9, p9, ep);
                let acc0 = _mm_fmadd_pd(m8, p8, _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m9, p9, _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1)));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_pa!(u0, m0, tv);
                st_pa!(u1, m1, tv);
                st_pa!(u2, m2, tv);
                st_pa!(u3, m3, tv);
                stb_pa!(4, m4, tv, ep);
                stb_pa!(5, m5, tv, ep);
                stb_pa!(6, m6, tv, ep);
                stb_pa!(7, m7, tv, ep);
                stb_pa!(8, m8, tv, ep);
                stb_pa!(9, m9, tv, ep);
                continue;
            }
            let mut us = [0usize; H];
            let mut ms = [_mm_setzero_pd(); H];
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let u = ei & !0xF;
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                *us.get_unchecked_mut(i) = u;
                *ms.get_unchecked_mut(i) = mv;
                let pv = _mm_loadu_pd(pa_u16.add(u).cast::<f64>());
                if (i & 1) == 0 {
                    acc0 = _mm_fmadd_pd(mv, pv, acc0);
                } else {
                    acc1 = _mm_fmadd_pd(mv, pv, acc1);
                }
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for i in 0..H {
                let ap = pa_u16.add(*us.get_unchecked(i) + 8).cast::<f64>();
                _mm_storeu_pd(ap, _mm_fmadd_pd(*ms.get_unchecked(i), tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_onepass_pa_other_r2_avx512<const PREF: bool>(off: &[u32], ent: &[u32], ik: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    if ik.is_empty() {
        return;
    }
    let off_ptr = off.as_ptr();
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pa_u16 = pa.as_mut_ptr().cast::<u16>();
    let n_other = ik.len();
    for s in 0..n_other {
        // SAFETY: `s < ik.len()`, `off.len() == ik.len() + 1`, `u < nl_keep` (`pa.len() == nl_keep * 4`).
        unsafe {
            if PREF && s + 2 < n_other {
                let ne0 = *off_ptr.add(s + 2) as usize;
                let ne1 = *off_ptr.add(s + 3) as usize;
                let lim = ne1.min(ne0 + 4);
                for q in ne0..lim {
                    _mm_prefetch(pa_u16.add((*ent_ptr.add(q) as usize) & !0xF).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let e0 = *off_ptr.add(s) as usize;
            let e1 = *off_ptr.add(s + 1) as usize;
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut p = e0;
            while p + 2 <= e1 {
                let ea = *ent_ptr.add(p) as usize;
                let eb = *ent_ptr.add(p + 1) as usize;
                let ma = _mm_load1_pd(lut_ptr.add(ea & 0xF));
                let mb = _mm_load1_pd(lut_ptr.add(eb & 0xF));
                acc0 = _mm_fmadd_pd(ma, _mm_loadu_pd(pa_u16.add(ea & !0xF).cast::<f64>()), acc0);
                acc1 = _mm_fmadd_pd(mb, _mm_loadu_pd(pa_u16.add(eb & !0xF).cast::<f64>()), acc1);
                p += 2;
            }
            if p < e1 {
                let e = *ent_ptr.add(p) as usize;
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                acc0 = _mm_fmadd_pd(m, _mm_loadu_pd(pa_u16.add(e & !0xF).cast::<f64>()), acc0);
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for q in e0..e1 {
                let e = *ent_ptr.add(q) as usize;
                let ap = pa_u16.add((e & !0xF) + 8).cast::<f64>();
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(m, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_run_chunk_pa_r2_avx512<const PREF: bool>(cb: &FactBChunkBuckets, pa: &mut [f64]) {
    // SAFETY: bucket slices and `pa` match caller invariants.
    unsafe {
        factb_onepass_pa_h_r2_avx512::<2, PREF>(cb.ik[2].len(), &cb.ent[2], &cb.ik[2], pa);
        factb_onepass_pa_h_r2_avx512::<3, PREF>(cb.ik[3].len(), &cb.ent[3], &cb.ik[3], pa);
        factb_onepass_pa_h_r2_avx512::<4, PREF>(cb.ik[4].len(), &cb.ent[4], &cb.ik[4], pa);
        factb_onepass_pa_h_r2_avx512::<5, PREF>(cb.ik[5].len(), &cb.ent[5], &cb.ik[5], pa);
        factb_onepass_pa_h_r2_avx512::<6, PREF>(cb.ik[6].len(), &cb.ent[6], &cb.ik[6], pa);
        factb_onepass_pa_h_r2_avx512::<7, PREF>(cb.ik[7].len(), &cb.ent[7], &cb.ik[7], pa);
        factb_onepass_pa_h_r2_avx512::<8, PREF>(cb.ik[8].len(), &cb.ent[8], &cb.ik[8], pa);
        factb_onepass_pa_h_r2_avx512::<9, PREF>(cb.ik[9].len(), &cb.ent[9], &cb.ik[9], pa);
        factb_onepass_pa_h_r2_avx512::<10, PREF>(cb.ik[10].len(), &cb.ent[10], &cb.ik[10], pa);
        factb_onepass_pa_other_r2_avx512::<PREF>(&cb.other_off, &cb.other_ent, &cb.other_ik, pa);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_onepass_sep_h_r2_avx512<const H: usize, const PREF: bool>(n: usize, ent: &[u32], ik: &[f64], p_l: &[f64], acc: &mut [f64]) {
    use std::arch::x86_64::*;
    if n == 0 {
        return;
    }
    debug_assert!(H >= 2 && H <= 10 && ent.len() >= n * H && ik.len() >= n);
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pl_bytes = p_l.as_ptr().cast::<u8>();
    let acc_bytes = acc.as_mut_ptr().cast::<u8>();
    let pf_dist: usize = if H <= 3 { 10 } else if H <= 6 { 8 } else { 4 };
    macro_rules! ld_sep {
        ($idx:expr, $u:ident, $m:ident, $p:ident, $ep:expr) => {
            let e = *$ep.add($idx) as usize;
            let $u = e & !0xF;
            let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
            let $p = _mm_loadu_pd(pl_bytes.add($u).cast::<f64>());
        };
    }
    macro_rules! ldb_sep {
        ($idx:expr, $m:ident, $p:ident, $ep:expr) => {
            let e = *$ep.add($idx) as usize;
            let u = e & !0xF;
            let $m = _mm_load1_pd(lut_ptr.add(e & 0xF));
            let $p = _mm_loadu_pd(pl_bytes.add(u).cast::<f64>());
        };
    }
    macro_rules! st_sep {
        ($u:expr, $m:ident, $tv:expr) => {
            let ap = acc_bytes.add($u).cast::<f64>();
            _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
        };
    }
    macro_rules! stb_sep {
        ($idx:expr, $m:ident, $tv:expr, $ep:expr) => {
            let u = (*$ep.add($idx) as usize) & !0xF;
            let ap = acc_bytes.add(u).cast::<f64>();
            _mm_storeu_pd(ap, _mm_fmadd_pd($m, $tv, _mm_loadu_pd(ap)));
        };
    }
    if H <= 4 {
        let mut s = 0usize;
        while s + 2 <= n {
            // SAFETY: `s + 1 < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
            unsafe {
                if PREF && s + pf_dist + 1 < n {
                    let np = ent_ptr.add((s + pf_dist) * H);
                    for i in 0..(2 * H) {
                        let u = (*np.add(i) as usize) & !0xF;
                        _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                let epa = ent_ptr.add(s * H);
                let epb = epa.add(H);
                if H == 2 {
                    ld_sep!(0, u0a, m0a, p0a, epa);
                    ld_sep!(1, u1a, m1a, p1a, epa);
                    let tva = _mm_mul_pd(_mm_fmadd_pd(m1a, p1a, _mm_mul_pd(m0a, p0a)), _mm_set1_pd(*ik_ptr.add(s)));
                    ld_sep!(0, u0b, m0b, p0b, epb);
                    ld_sep!(1, u1b, m1b, p1b, epb);
                    let tvb = _mm_mul_pd(_mm_fmadd_pd(m1b, p1b, _mm_mul_pd(m0b, p0b)), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_sep!(u0a, m0a, tva);
                    st_sep!(u1a, m1a, tva);
                    st_sep!(u0b, m0b, tvb);
                    st_sep!(u1b, m1b, tvb);
                } else if H == 3 {
                    ld_sep!(0, u0a, m0a, p0a, epa);
                    ld_sep!(1, u1a, m1a, p1a, epa);
                    ld_sep!(2, u2a, m2a, p2a, epa);
                    let tva = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)), _mm_mul_pd(m1a, p1a)),
                        _mm_set1_pd(*ik_ptr.add(s)),
                    );
                    ld_sep!(0, u0b, m0b, p0b, epb);
                    ld_sep!(1, u1b, m1b, p1b, epb);
                    ld_sep!(2, u2b, m2b, p2b, epb);
                    let tvb = _mm_mul_pd(
                        _mm_add_pd(_mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)), _mm_mul_pd(m1b, p1b)),
                        _mm_set1_pd(*ik_ptr.add(s + 1)),
                    );
                    st_sep!(u0a, m0a, tva);
                    st_sep!(u1a, m1a, tva);
                    st_sep!(u2a, m2a, tva);
                    st_sep!(u0b, m0b, tvb);
                    st_sep!(u1b, m1b, tvb);
                    st_sep!(u2b, m2b, tvb);
                } else {
                    ld_sep!(0, u0a, m0a, p0a, epa);
                    ld_sep!(1, u1a, m1a, p1a, epa);
                    ld_sep!(2, u2a, m2a, p2a, epa);
                    ld_sep!(3, u3a, m3a, p3a, epa);
                    let acc0a = _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a));
                    let acc1a = _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ld_sep!(0, u0b, m0b, p0b, epb);
                    ld_sep!(1, u1b, m1b, p1b, epb);
                    ld_sep!(2, u2b, m2b, p2b, epb);
                    ld_sep!(3, u3b, m3b, p3b, epb);
                    let acc0b = _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b));
                    let acc1b = _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_sep!(u0a, m0a, tva);
                    st_sep!(u1a, m1a, tva);
                    st_sep!(u2a, m2a, tva);
                    st_sep!(u3a, m3a, tva);
                    st_sep!(u0b, m0b, tvb);
                    st_sep!(u1b, m1b, tvb);
                    st_sep!(u2b, m2b, tvb);
                    st_sep!(u3b, m3b, tvb);
                }
            }
            s += 2;
        }
        if s < n {
            // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
            unsafe {
                let ep = ent_ptr.add(s * H);
                if H == 2 {
                    ld_sep!(0, u0, m0, p0, ep);
                    ld_sep!(1, u1, m1, p1, ep);
                    let tv = _mm_mul_pd(_mm_fmadd_pd(m1, p1, _mm_mul_pd(m0, p0)), _mm_set1_pd(*ik_ptr.add(s)));
                    st_sep!(u0, m0, tv);
                    st_sep!(u1, m1, tv);
                } else if H == 3 {
                    ld_sep!(0, u0, m0, p0, ep);
                    ld_sep!(1, u1, m1, p1, ep);
                    ld_sep!(2, u2, m2, p2, ep);
                    let tv = _mm_mul_pd(_mm_add_pd(_mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)), _mm_mul_pd(m1, p1)), _mm_set1_pd(*ik_ptr.add(s)));
                    st_sep!(u0, m0, tv);
                    st_sep!(u1, m1, tv);
                    st_sep!(u2, m2, tv);
                } else {
                    ld_sep!(0, u0, m0, p0, ep);
                    ld_sep!(1, u1, m1, p1, ep);
                    ld_sep!(2, u2, m2, p2, ep);
                    ld_sep!(3, u3, m3, p3, ep);
                    let acc0 = _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0));
                    let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_sep!(u0, m0, tv);
                    st_sep!(u1, m1, tv);
                    st_sep!(u2, m2, tv);
                    st_sep!(u3, m3, tv);
                }
            }
        }
        return;
    }
    if H == 5 || H == 6 {
        let mut s = 0usize;
        while s + 2 <= n {
            // SAFETY: `s + 1 < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
            unsafe {
                if PREF && s + pf_dist + 1 < n {
                    let np = ent_ptr.add((s + pf_dist) * H);
                    for i in 0..(2 * H) {
                        let u = (*np.add(i) as usize) & !0xF;
                        _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                let epa = ent_ptr.add(s * H);
                let epb = epa.add(H);
                if H == 5 {
                    ld_sep!(0, u0a, m0a, p0a, epa);
                    ld_sep!(1, u1a, m1a, p1a, epa);
                    ld_sep!(2, u2a, m2a, p2a, epa);
                    ld_sep!(3, u3a, m3a, p3a, epa);
                    ld_sep!(4, u4a, m4a, p4a, epa);
                    let acc0a = _mm_fmadd_pd(m4a, p4a, _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)));
                    let acc1a = _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ldb_sep!(0, m0b, p0b, epb);
                    ldb_sep!(1, m1b, p1b, epb);
                    ldb_sep!(2, m2b, p2b, epb);
                    ldb_sep!(3, m3b, p3b, epb);
                    ldb_sep!(4, m4b, p4b, epb);
                    let acc0b = _mm_fmadd_pd(m4b, p4b, _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)));
                    let acc1b = _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_sep!(u0a, m0a, tva);
                    st_sep!(u1a, m1a, tva);
                    st_sep!(u2a, m2a, tva);
                    st_sep!(u3a, m3a, tva);
                    st_sep!(u4a, m4a, tva);
                    stb_sep!(0, m0b, tvb, epb);
                    stb_sep!(1, m1b, tvb, epb);
                    stb_sep!(2, m2b, tvb, epb);
                    stb_sep!(3, m3b, tvb, epb);
                    stb_sep!(4, m4b, tvb, epb);
                } else {
                    ld_sep!(0, u0a, m0a, p0a, epa);
                    ld_sep!(1, u1a, m1a, p1a, epa);
                    ld_sep!(2, u2a, m2a, p2a, epa);
                    ld_sep!(3, u3a, m3a, p3a, epa);
                    ld_sep!(4, u4a, m4a, p4a, epa);
                    ld_sep!(5, u5a, m5a, p5a, epa);
                    let acc0a = _mm_fmadd_pd(m4a, p4a, _mm_fmadd_pd(m2a, p2a, _mm_mul_pd(m0a, p0a)));
                    let acc1a = _mm_fmadd_pd(m5a, p5a, _mm_fmadd_pd(m3a, p3a, _mm_mul_pd(m1a, p1a)));
                    let tva = _mm_mul_pd(_mm_add_pd(acc0a, acc1a), _mm_set1_pd(*ik_ptr.add(s)));
                    ldb_sep!(0, m0b, p0b, epb);
                    ldb_sep!(1, m1b, p1b, epb);
                    ldb_sep!(2, m2b, p2b, epb);
                    ldb_sep!(3, m3b, p3b, epb);
                    ldb_sep!(4, m4b, p4b, epb);
                    ldb_sep!(5, m5b, p5b, epb);
                    let acc0b = _mm_fmadd_pd(m4b, p4b, _mm_fmadd_pd(m2b, p2b, _mm_mul_pd(m0b, p0b)));
                    let acc1b = _mm_fmadd_pd(m5b, p5b, _mm_fmadd_pd(m3b, p3b, _mm_mul_pd(m1b, p1b)));
                    let tvb = _mm_mul_pd(_mm_add_pd(acc0b, acc1b), _mm_set1_pd(*ik_ptr.add(s + 1)));
                    st_sep!(u0a, m0a, tva);
                    st_sep!(u1a, m1a, tva);
                    st_sep!(u2a, m2a, tva);
                    st_sep!(u3a, m3a, tva);
                    st_sep!(u4a, m4a, tva);
                    st_sep!(u5a, m5a, tva);
                    stb_sep!(0, m0b, tvb, epb);
                    stb_sep!(1, m1b, tvb, epb);
                    stb_sep!(2, m2b, tvb, epb);
                    stb_sep!(3, m3b, tvb, epb);
                    stb_sep!(4, m4b, tvb, epb);
                    stb_sep!(5, m5b, tvb, epb);
                }
            }
            s += 2;
        }
        if s < n {
            // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
            unsafe {
                let ep = ent_ptr.add(s * H);
                if H == 5 {
                    ld_sep!(0, u0, m0, p0, ep);
                    ld_sep!(1, u1, m1, p1, ep);
                    ld_sep!(2, u2, m2, p2, ep);
                    ld_sep!(3, u3, m3, p3, ep);
                    ld_sep!(4, u4, m4, p4, ep);
                    let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                    let acc1 = _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_sep!(u0, m0, tv);
                    st_sep!(u1, m1, tv);
                    st_sep!(u2, m2, tv);
                    st_sep!(u3, m3, tv);
                    st_sep!(u4, m4, tv);
                } else {
                    ld_sep!(0, u0, m0, p0, ep);
                    ld_sep!(1, u1, m1, p1, ep);
                    ld_sep!(2, u2, m2, p2, ep);
                    ld_sep!(3, u3, m3, p3, ep);
                    ld_sep!(4, u4, m4, p4, ep);
                    ld_sep!(5, u5, m5, p5, ep);
                    let acc0 = _mm_fmadd_pd(m4, p4, _mm_fmadd_pd(m2, p2, _mm_mul_pd(m0, p0)));
                    let acc1 = _mm_fmadd_pd(m5, p5, _mm_fmadd_pd(m3, p3, _mm_mul_pd(m1, p1)));
                    let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
                    st_sep!(u0, m0, tv);
                    st_sep!(u1, m1, tv);
                    st_sep!(u2, m2, tv);
                    st_sep!(u3, m3, tv);
                    st_sep!(u4, m4, tv);
                    st_sep!(u5, m5, tv);
                }
            }
        }
        return;
    }
    for s in 0..n {
        // SAFETY: `s < n`, `ent` covers `n * H`, `u < nl_keep` (`p_l.len(), acc.len() == nl_keep * 2`).
        unsafe {
            if PREF && s + pf_dist < n {
                let np = ent_ptr.add((s + pf_dist) * H);
                for i in 0..H {
                    let u = (*np.add(i) as usize) & !0xF;
                    _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let ep = ent_ptr.add(s * H);
            if H == 7 {
                ld_sep!(0, u0, m0, p0, ep);
                ld_sep!(1, u1, m1, p1, ep);
                ld_sep!(2, u2, m2, p2, ep);
                ld_sep!(3, u3, m3, p3, ep);
                ld_sep!(4, u4, m4, p4, ep);
                ld_sep!(5, u5, m5, p5, ep);
                ld_sep!(6, u6, m6, p6, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_mul_pd(m3, p3);
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep!(u0, m0, tv);
                st_sep!(u1, m1, tv);
                st_sep!(u2, m2, tv);
                st_sep!(u3, m3, tv);
                st_sep!(u4, m4, tv);
                st_sep!(u5, m5, tv);
                st_sep!(u6, m6, tv);
                continue;
            }
            if H == 8 {
                ld_sep!(0, u0, m0, p0, ep);
                ld_sep!(1, u1, m1, p1, ep);
                ld_sep!(2, u2, m2, p2, ep);
                ld_sep!(3, u3, m3, p3, ep);
                ld_sep!(4, u4, m4, p4, ep);
                ld_sep!(5, u5, m5, p5, ep);
                ld_sep!(6, u6, m6, p6, ep);
                ld_sep!(7, u7, m7, p7, ep);
                let acc0 = _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep!(u0, m0, tv);
                st_sep!(u1, m1, tv);
                st_sep!(u2, m2, tv);
                st_sep!(u3, m3, tv);
                st_sep!(u4, m4, tv);
                st_sep!(u5, m5, tv);
                st_sep!(u6, m6, tv);
                st_sep!(u7, m7, tv);
                continue;
            }
            if H == 9 {
                ld_sep!(0, u0, m0, p0, ep);
                ld_sep!(1, u1, m1, p1, ep);
                ld_sep!(2, u2, m2, p2, ep);
                ld_sep!(3, u3, m3, p3, ep);
                ld_sep!(4, u4, m4, p4, ep);
                ld_sep!(5, u5, m5, p5, ep);
                ld_sep!(6, u6, m6, p6, ep);
                ld_sep!(7, u7, m7, p7, ep);
                ld_sep!(8, u8, m8, p8, ep);
                let acc0 = _mm_fmadd_pd(m8, p8, _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep!(u0, m0, tv);
                st_sep!(u1, m1, tv);
                st_sep!(u2, m2, tv);
                st_sep!(u3, m3, tv);
                st_sep!(u4, m4, tv);
                st_sep!(u5, m5, tv);
                st_sep!(u6, m6, tv);
                st_sep!(u7, m7, tv);
                st_sep!(u8, m8, tv);
                continue;
            }
            if H == 10 {
                ld_sep!(0, u0, m0, p0, ep);
                ld_sep!(1, u1, m1, p1, ep);
                ld_sep!(2, u2, m2, p2, ep);
                ld_sep!(3, u3, m3, p3, ep);
                ld_sep!(4, u4, m4, p4, ep);
                ld_sep!(5, u5, m5, p5, ep);
                ld_sep!(6, u6, m6, p6, ep);
                ld_sep!(7, u7, m7, p7, ep);
                ld_sep!(8, u8, m8, p8, ep);
                ld_sep!(9, u9, m9, p9, ep);
                let acc0 = _mm_fmadd_pd(m8, p8, _mm_fmadd_pd(m4, p4, _mm_mul_pd(m0, p0)));
                let acc1 = _mm_fmadd_pd(m9, p9, _mm_fmadd_pd(m5, p5, _mm_mul_pd(m1, p1)));
                let acc2 = _mm_fmadd_pd(m6, p6, _mm_mul_pd(m2, p2));
                let acc3 = _mm_fmadd_pd(m7, p7, _mm_mul_pd(m3, p3));
                let tv = _mm_mul_pd(_mm_add_pd(_mm_add_pd(acc0, acc1), _mm_add_pd(acc2, acc3)), _mm_set1_pd(*ik_ptr.add(s)));
                st_sep!(u0, m0, tv);
                st_sep!(u1, m1, tv);
                st_sep!(u2, m2, tv);
                st_sep!(u3, m3, tv);
                st_sep!(u4, m4, tv);
                st_sep!(u5, m5, tv);
                st_sep!(u6, m6, tv);
                st_sep!(u7, m7, tv);
                st_sep!(u8, m8, tv);
                st_sep!(u9, m9, tv);
                continue;
            }
            let mut us = [0usize; H];
            let mut ms = [_mm_setzero_pd(); H];
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            for i in 0..H {
                let ei = *ep.add(i) as usize;
                let u = ei & !0xF;
                let mv = _mm_load1_pd(lut_ptr.add(ei & 0xF));
                *us.get_unchecked_mut(i) = u;
                *ms.get_unchecked_mut(i) = mv;
                let pv = _mm_loadu_pd(pl_bytes.add(u).cast::<f64>());
                if (i & 1) == 0 {
                    acc0 = _mm_fmadd_pd(mv, pv, acc0);
                } else {
                    acc1 = _mm_fmadd_pd(mv, pv, acc1);
                }
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for i in 0..H {
                let ap = acc_bytes.add(*us.get_unchecked(i)).cast::<f64>();
                _mm_storeu_pd(ap, _mm_fmadd_pd(*ms.get_unchecked(i), tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_onepass_sep_other_r2_avx512<const PREF: bool>(off: &[u32], ent: &[u32], ik: &[f64], p_l: &[f64], acc: &mut [f64]) {
    use std::arch::x86_64::*;
    if ik.is_empty() {
        return;
    }
    let off_ptr = off.as_ptr();
    let ent_ptr = ent.as_ptr();
    let ik_ptr = ik.as_ptr();
    let lut_ptr = FACTB_M_LUT.as_ptr();
    let pl_bytes = p_l.as_ptr().cast::<u8>();
    let acc_bytes = acc.as_mut_ptr().cast::<u8>();
    let n_other = ik.len();
    for s in 0..n_other {
        // SAFETY: `s < ik.len()`, `off.len() == ik.len() + 1`, `u < nl_keep`.
        unsafe {
            if PREF && s + 2 < n_other {
                let ne0 = *off_ptr.add(s + 2) as usize;
                let ne1 = *off_ptr.add(s + 3) as usize;
                let lim = ne1.min(ne0 + 4);
                for q in ne0..lim {
                    let u = (*ent_ptr.add(q) as usize) & !0xF;
                    _mm_prefetch(pl_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(acc_bytes.add(u).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let e0 = *off_ptr.add(s) as usize;
            let e1 = *off_ptr.add(s + 1) as usize;
            let mut acc0 = _mm_setzero_pd();
            let mut acc1 = _mm_setzero_pd();
            let mut p = e0;
            while p + 2 <= e1 {
                let ea = *ent_ptr.add(p) as usize;
                let eb = *ent_ptr.add(p + 1) as usize;
                let ma = _mm_load1_pd(lut_ptr.add(ea & 0xF));
                let mb = _mm_load1_pd(lut_ptr.add(eb & 0xF));
                acc0 = _mm_fmadd_pd(ma, _mm_loadu_pd(pl_bytes.add(ea & !0xF).cast::<f64>()), acc0);
                acc1 = _mm_fmadd_pd(mb, _mm_loadu_pd(pl_bytes.add(eb & !0xF).cast::<f64>()), acc1);
                p += 2;
            }
            if p < e1 {
                let e = *ent_ptr.add(p) as usize;
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                acc0 = _mm_fmadd_pd(m, _mm_loadu_pd(pl_bytes.add(e & !0xF).cast::<f64>()), acc0);
            }
            let tv = _mm_mul_pd(_mm_add_pd(acc0, acc1), _mm_set1_pd(*ik_ptr.add(s)));
            for q in e0..e1 {
                let e = *ent_ptr.add(q) as usize;
                let ap = acc_bytes.add(e & !0xF).cast::<f64>();
                let m = _mm_load1_pd(lut_ptr.add(e & 0xF));
                _mm_storeu_pd(ap, _mm_fmadd_pd(m, tv, _mm_loadu_pd(ap)));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_run_chunk_sep_r2_avx512<const PREF: bool>(cb: &FactBChunkBuckets, p_l: &[f64], acc: &mut [f64]) {
    // SAFETY: bucket slices, `p_l`, and `acc` match caller invariants.
    unsafe {
        factb_onepass_sep_h_r2_avx512::<2, PREF>(cb.ik[2].len(), &cb.ent[2], &cb.ik[2], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<3, PREF>(cb.ik[3].len(), &cb.ent[3], &cb.ik[3], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<4, PREF>(cb.ik[4].len(), &cb.ent[4], &cb.ik[4], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<5, PREF>(cb.ik[5].len(), &cb.ent[5], &cb.ik[5], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<6, PREF>(cb.ik[6].len(), &cb.ent[6], &cb.ik[6], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<7, PREF>(cb.ik[7].len(), &cb.ent[7], &cb.ik[7], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<8, PREF>(cb.ik[8].len(), &cb.ent[8], &cb.ik[8], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<9, PREF>(cb.ik[9].len(), &cb.ent[9], &cb.ik[9], p_l, acc);
        factb_onepass_sep_h_r2_avx512::<10, PREF>(cb.ik[10].len(), &cb.ent[10], &cb.ik[10], p_l, acc);
        factb_onepass_sep_other_r2_avx512::<PREF>(&cb.other_off, &cb.other_ent, &cb.other_ik, p_l, acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn factb_pa_step_r2<const AVX512: bool, const PREF: bool>(
    cbs: &[FactBChunkBuckets],
    nl_keep: usize,
    pa_sl: &mut [f64],
    t0_sl: &mut [f64],
    t1_sl: &mut [f64],
    t2_sl: &mut [f64],
) {
    // SAFETY: caller verified `AVX512`/AVX2 support, `cbs.len() == 8`, and buffer lengths fit `nl_keep`.
    unsafe {
        let take = |dst: &mut [f64], pa: &mut [f64]| {
            if AVX512 { factb_pa_take_avx512(nl_keep, dst, pa) } else { factb_pa_take_avx2(nl_keep, dst, pa) }
        };
        let add = |dst: &mut [f64], pa: &mut [f64]| {
            if AVX512 { factb_pa_add_avx512(nl_keep, dst, pa) } else { factb_pa_add_avx2(nl_keep, dst, pa) }
        };
        let run_pa = |cb: &FactBChunkBuckets, pa: &mut [f64]| {
            if AVX512 { factb_run_chunk_pa_r2_avx512::<PREF>(cb, pa) } else { factb_run_chunk_pa_r2_avx2::<PREF>(cb, pa) }
        };
        run_pa(&cbs[0], pa_sl);
        take(t0_sl, pa_sl);
        run_pa(&cbs[1], pa_sl);
        add(t0_sl, pa_sl);
        run_pa(&cbs[2], pa_sl);
        take(t1_sl, pa_sl);
        run_pa(&cbs[3], pa_sl);
        if AVX512 {
            factb_pa_add_pair_avx512(nl_keep, t0_sl, t1_sl, pa_sl);
        } else {
            factb_pa_add_pair_avx2(nl_keep, t0_sl, t1_sl, pa_sl);
        }
        run_pa(&cbs[4], pa_sl);
        take(t1_sl, pa_sl);
        run_pa(&cbs[5], pa_sl);
        add(t1_sl, pa_sl);
        run_pa(&cbs[6], pa_sl);
        take(t2_sl, pa_sl);
        run_pa(&cbs[7], pa_sl);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_pack_pa_r2_avx2(nl: usize, p_l: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let pl_ptr = p_l.as_ptr();
    let pa_ptr = pa.as_mut_ptr();
    for u in 0..nl {
        // SAFETY: `p_l.len() >= nl * 2` and `pa.len() >= nl * 4`.
        unsafe {
            _mm_storeu_pd(pa_ptr.add(u * 4), _mm_loadu_pd(pl_ptr.add(u * 2)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_pack_pa_r2_avx512(nl: usize, p_l: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let pl_ptr = p_l.as_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `p_l.len() >= nl * 2`, `pa.len() >= nl * 4`, and AVX-512F+DQ+VL verified.
    unsafe {
        let mut u = 0usize;
        // Zero-extended 256-bit stores avoid microcoded `vexpandpd` from `_mm512_permutex2var_pd`.
        while u + 8 <= nl {
            let pv0 = _mm512_loadu_pd(pl_ptr.add(u * 2));
            let pv1 = _mm512_loadu_pd(pl_ptr.add(u * 2 + 8));
            let pa_u = pa_ptr.add(u * 4);
            _mm256_storeu_pd(pa_u, _mm256_zextpd128_pd256(_mm512_castpd512_pd128(pv0)));
            _mm256_storeu_pd(pa_u.add(4), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(pv0)));
            _mm256_storeu_pd(pa_u.add(8), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(pv0)));
            _mm256_storeu_pd(pa_u.add(12), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(pv0)));
            _mm256_storeu_pd(pa_u.add(16), _mm256_zextpd128_pd256(_mm512_castpd512_pd128(pv1)));
            _mm256_storeu_pd(pa_u.add(20), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(pv1)));
            _mm256_storeu_pd(pa_u.add(24), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(pv1)));
            _mm256_storeu_pd(pa_u.add(28), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(pv1)));
            u += 8;
        }
        while u + 4 <= nl {
            let pv = _mm512_loadu_pd(pl_ptr.add(u * 2));
            let pa_u = pa_ptr.add(u * 4);
            _mm256_storeu_pd(pa_u, _mm256_zextpd128_pd256(_mm512_castpd512_pd128(pv)));
            _mm256_storeu_pd(pa_u.add(4), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(pv)));
            _mm256_storeu_pd(pa_u.add(8), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(pv)));
            _mm256_storeu_pd(pa_u.add(12), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(pv)));
            u += 4;
        }
        let z2 = _mm_setzero_pd();
        while u < nl {
            _mm_storeu_pd(pa_ptr.add(u * 4), _mm_loadu_pd(pl_ptr.add(u * 2)));
            _mm_storeu_pd(pa_ptr.add(u * 4 + 2), z2);
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_pa_take_avx2(nl: usize, dst: &mut [f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len() >= nl * 2` and `pa.len() >= nl * 4`.
    unsafe {
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 4 <= nl {
            if u + 20 <= nl {
                let pf_pa = pa_ptr.add((u + 16) * 4);
                let pf_dst = dst_ptr.add((u + 16) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
            }
            let p0 = pa_ptr.add(u * 4 + 2);
            let p1 = p0.add(4);
            let p2 = p0.add(8);
            let p3 = p0.add(12);
            let a0 = _mm_loadu_pd(p0);
            let a1 = _mm_loadu_pd(p1);
            let a2 = _mm_loadu_pd(p2);
            let a3 = _mm_loadu_pd(p3);
            _mm256_storeu_pd(dst_ptr.add(u * 2), _mm256_set_m128d(a1, a0));
            _mm256_storeu_pd(dst_ptr.add(u * 2 + 4), _mm256_set_m128d(a3, a2));
            _mm_storeu_pd(p0, z);
            _mm_storeu_pd(p1, z);
            _mm_storeu_pd(p2, z);
            _mm_storeu_pd(p3, z);
            u += 4;
        }
        while u < nl {
            let ap = pa_ptr.add(u * 4 + 2);
            _mm_storeu_pd(dst_ptr.add(u * 2), _mm_loadu_pd(ap));
            _mm_storeu_pd(ap, z);
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_pa_take_avx512(nl: usize, dst: &mut [f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len() >= nl * 2`, `pa.len() >= nl * 4`, and AVX-512F+DQ+VL verified.
    unsafe {
        let idx_a = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 8 <= nl {
            if u + 40 <= nl {
                let pf_pa = pa_ptr.add((u + 32) * 4);
                let pf_dst = dst_ptr.add((u + 32) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(16).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(24).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.add(8).cast::<i8>());
            }
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pp2 = pp0.add(16);
            let pp3 = pp0.add(24);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            let pa2 = _mm512_loadu_pd(pp2);
            let pa3 = _mm512_loadu_pd(pp3);
            _mm512_storeu_pd(dst_ptr.add(u * 2), _mm512_permutex2var_pd(pa0, idx_a, pa1));
            _mm512_storeu_pd(dst_ptr.add(u * 2 + 8), _mm512_permutex2var_pd(pa2, idx_a, pa3));
            // Zero only `[a0, a1]` lanes with zero-dependency 128-bit stores instead of `vandpd` + rewriting `[p0, p1]`.
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            _mm_storeu_pd(pp2.add(2), z);
            _mm_storeu_pd(pp2.add(6), z);
            _mm_storeu_pd(pp3.add(2), z);
            _mm_storeu_pd(pp3.add(6), z);
            u += 8;
        }
        while u + 4 <= nl {
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            _mm512_storeu_pd(dst_ptr.add(u * 2), _mm512_permutex2var_pd(pa0, idx_a, pa1));
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            u += 4;
        }
        while u < nl {
            let ap = pa_ptr.add(u * 4 + 2);
            _mm_storeu_pd(dst_ptr.add(u * 2), _mm_loadu_pd(ap));
            _mm_storeu_pd(ap, z);
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_pa_add_avx2(nl: usize, dst: &mut [f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len() >= nl * 2` and `pa.len() >= nl * 4`.
    unsafe {
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 4 <= nl {
            if u + 20 <= nl {
                let pf_pa = pa_ptr.add((u + 16) * 4);
                let pf_dst = dst_ptr.add((u + 16) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
            }
            let p0 = pa_ptr.add(u * 4 + 2);
            let p1 = p0.add(4);
            let p2 = p0.add(8);
            let p3 = p0.add(12);
            let av0 = _mm256_set_m128d(_mm_loadu_pd(p1), _mm_loadu_pd(p0));
            let av1 = _mm256_set_m128d(_mm_loadu_pd(p3), _mm_loadu_pd(p2));
            _mm_storeu_pd(p0, z);
            _mm_storeu_pd(p1, z);
            _mm_storeu_pd(p2, z);
            _mm_storeu_pd(p3, z);
            let dp0 = dst_ptr.add(u * 2);
            let dp1 = dp0.add(4);
            _mm256_storeu_pd(dp0, _mm256_add_pd(_mm256_loadu_pd(dp0), av0));
            _mm256_storeu_pd(dp1, _mm256_add_pd(_mm256_loadu_pd(dp1), av1));
            u += 4;
        }
        while u < nl {
            let dp = dst_ptr.add(u * 2);
            let ap = pa_ptr.add(u * 4 + 2);
            _mm_storeu_pd(dp, _mm_add_pd(_mm_loadu_pd(dp), _mm_loadu_pd(ap)));
            _mm_storeu_pd(ap, z);
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_pa_add_avx512(nl: usize, dst: &mut [f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len() >= nl * 2`, `pa.len() >= nl * 4`, and AVX-512F+DQ+VL verified.
    unsafe {
        let idx_a = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 8 <= nl {
            if u + 40 <= nl {
                let pf_pa = pa_ptr.add((u + 32) * 4);
                let pf_dst = dst_ptr.add((u + 32) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(16).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(24).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.add(8).cast::<i8>());
            }
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pp2 = pp0.add(16);
            let pp3 = pp0.add(24);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            let pa2 = _mm512_loadu_pd(pp2);
            let pa3 = _mm512_loadu_pd(pp3);
            let av0 = _mm512_permutex2var_pd(pa0, idx_a, pa1);
            let av1 = _mm512_permutex2var_pd(pa2, idx_a, pa3);
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            _mm_storeu_pd(pp2.add(2), z);
            _mm_storeu_pd(pp2.add(6), z);
            _mm_storeu_pd(pp3.add(2), z);
            _mm_storeu_pd(pp3.add(6), z);
            let dp0 = dst_ptr.add(u * 2);
            let dp1 = dp0.add(8);
            _mm512_storeu_pd(dp0, _mm512_add_pd(_mm512_loadu_pd(dp0), av0));
            _mm512_storeu_pd(dp1, _mm512_add_pd(_mm512_loadu_pd(dp1), av1));
            u += 8;
        }
        while u + 4 <= nl {
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            let av = _mm512_permutex2var_pd(pa0, idx_a, pa1);
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            let dp = dst_ptr.add(u * 2);
            _mm512_storeu_pd(dp, _mm512_add_pd(_mm512_loadu_pd(dp), av));
            u += 4;
        }
        while u < nl {
            let dp = dst_ptr.add(u * 2);
            let ap = pa_ptr.add(u * 4 + 2);
            _mm_storeu_pd(dp, _mm_add_pd(_mm_loadu_pd(dp), _mm_loadu_pd(ap)));
            _mm_storeu_pd(ap, z);
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_pa_add_pair_avx2(nl: usize, dst: &mut [f64], add1: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let a1_ptr = add1.as_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len(), add1.len() >= nl * 2` and `pa.len() >= nl * 4`.
    unsafe {
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 4 <= nl {
            if u + 20 <= nl {
                let pf_pa = pa_ptr.add((u + 16) * 4);
                let pf_a1 = a1_ptr.add((u + 16) * 2);
                let pf_dst = dst_ptr.add((u + 16) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_a1.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
            }
            let p0 = pa_ptr.add(u * 4 + 2);
            let p1 = p0.add(4);
            let p2 = p0.add(8);
            let p3 = p0.add(12);
            let av0 = _mm256_set_m128d(_mm_loadu_pd(p1), _mm_loadu_pd(p0));
            let av1 = _mm256_set_m128d(_mm_loadu_pd(p3), _mm_loadu_pd(p2));
            _mm_storeu_pd(p0, z);
            _mm_storeu_pd(p1, z);
            _mm_storeu_pd(p2, z);
            _mm_storeu_pd(p3, z);
            let ap0 = a1_ptr.add(u * 2);
            let dp0 = dst_ptr.add(u * 2);
            let s0 = _mm256_add_pd(_mm256_loadu_pd(ap0), av0);
            let s1 = _mm256_add_pd(_mm256_loadu_pd(ap0.add(4)), av1);
            _mm256_storeu_pd(dp0, _mm256_add_pd(_mm256_loadu_pd(dp0), s0));
            _mm256_storeu_pd(dp0.add(4), _mm256_add_pd(_mm256_loadu_pd(dp0.add(4)), s1));
            u += 4;
        }
        while u < nl {
            let dp = dst_ptr.add(u * 2);
            let ap = pa_ptr.add(u * 4 + 2);
            let s23 = _mm_add_pd(_mm_loadu_pd(a1_ptr.add(u * 2)), _mm_loadu_pd(ap));
            _mm_storeu_pd(ap, z);
            _mm_storeu_pd(dp, _mm_add_pd(_mm_loadu_pd(dp), s23));
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_pa_add_pair_avx512(nl: usize, dst: &mut [f64], add1: &[f64], pa: &mut [f64]) {
    use std::arch::x86_64::*;
    let dst_ptr = dst.as_mut_ptr();
    let a1_ptr = add1.as_ptr();
    let pa_ptr = pa.as_mut_ptr();
    // SAFETY: `dst.len(), add1.len() >= nl * 2`, `pa.len() >= nl * 4`, and AVX-512F+DQ+VL verified.
    unsafe {
        let idx_a = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let z = _mm_setzero_pd();
        let mut u = 0usize;
        while u + 8 <= nl {
            if u + 40 <= nl {
                let pf_pa = pa_ptr.add((u + 32) * 4);
                let pf_a1 = a1_ptr.add((u + 32) * 2);
                let pf_dst = dst_ptr.add((u + 32) * 2);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(16).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(24).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_a1.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_a1.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_dst.add(8).cast::<i8>());
            }
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pp2 = pp0.add(16);
            let pp3 = pp0.add(24);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            let pa2 = _mm512_loadu_pd(pp2);
            let pa3 = _mm512_loadu_pd(pp3);
            let av0 = _mm512_permutex2var_pd(pa0, idx_a, pa1);
            let av1 = _mm512_permutex2var_pd(pa2, idx_a, pa3);
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            _mm_storeu_pd(pp2.add(2), z);
            _mm_storeu_pd(pp2.add(6), z);
            _mm_storeu_pd(pp3.add(2), z);
            _mm_storeu_pd(pp3.add(6), z);
            let ap0 = a1_ptr.add(u * 2);
            let dp0 = dst_ptr.add(u * 2);
            let s23_0 = _mm512_add_pd(_mm512_loadu_pd(ap0), av0);
            let s23_1 = _mm512_add_pd(_mm512_loadu_pd(ap0.add(8)), av1);
            _mm512_storeu_pd(dp0, _mm512_add_pd(_mm512_loadu_pd(dp0), s23_0));
            _mm512_storeu_pd(dp0.add(8), _mm512_add_pd(_mm512_loadu_pd(dp0.add(8)), s23_1));
            u += 8;
        }
        while u + 4 <= nl {
            let pp0 = pa_ptr.add(u * 4);
            let pp1 = pp0.add(8);
            let pa0 = _mm512_loadu_pd(pp0);
            let pa1 = _mm512_loadu_pd(pp1);
            let av = _mm512_permutex2var_pd(pa0, idx_a, pa1);
            _mm_storeu_pd(pp0.add(2), z);
            _mm_storeu_pd(pp0.add(6), z);
            _mm_storeu_pd(pp1.add(2), z);
            _mm_storeu_pd(pp1.add(6), z);
            let s23 = _mm512_add_pd(_mm512_loadu_pd(a1_ptr.add(u * 2)), av);
            let dp = dst_ptr.add(u * 2);
            _mm512_storeu_pd(dp, _mm512_add_pd(_mm512_loadu_pd(dp), s23));
            u += 4;
        }
        while u < nl {
            let dp = dst_ptr.add(u * 2);
            let ap = pa_ptr.add(u * 4 + 2);
            let s23 = _mm_add_pd(_mm_loadu_pd(a1_ptr.add(u * 2)), _mm_loadu_pd(ap));
            _mm_storeu_pd(ap, z);
            _mm_storeu_pd(dp, _mm_add_pd(_mm_loadu_pd(dp), s23));
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_r2_avx2<const N4: usize, const HAS_TAIL2: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    acc_ptrs: &[SyncMutF64Ptr],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    // SAFETY: `PA_MODE == false` ignores `t0/t1/t2/pa`.
    unsafe {
        factb_finalize_q_r2_avx2_inner::<N4, HAS_TAIL2, false>(
            u0, u1, ks, ks_pad, n_mover_l, acc_ptrs, &[], &[], &[], &mut [], s_ls_pad, p_s, p_l, q_l_out, qs_out, pq_out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_pa_r2_avx2<const N4: usize, const HAS_TAIL2: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    t0: &[f64],
    t1: &[f64],
    t2: &[f64],
    pa: &[f64],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    // SAFETY: `PA_MODE == true` uses `t0/t1/t2/pa` and ignores `acc_ptrs`.
    unsafe {
        factb_finalize_q_r2_avx2_inner::<N4, HAS_TAIL2, true>(
            u0, u1, ks, ks_pad, n_mover_l, &[], t0, t1, t2, pa, s_ls_pad, p_s, p_l, q_l_out, qs_out, pq_out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_r2_avx2_inner<const N4: usize, const HAS_TAIL2: bool, const PA_MODE: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    acc_ptrs: &[SyncMutF64Ptr],
    t0: &[f64],
    t1: &[f64],
    t2: &[f64],
    pa: &[f64],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    use std::arch::x86_64::*;
    assert!(ks <= 16 && u0 <= u1 && p_s.len() >= ks * 2);
    if u0 < u1 {
        assert!(n_mover_l.len() >= u1);
        assert!(q_l_out.len() >= (u1 - u0) * 2);
        if PA_MODE {
            assert!(pa.len() >= u1 * 4 && t0.len() >= u1 * 2 && t1.len() >= u1 * 2 && t2.len() >= u1 * 2);
        } else {
            assert!(p_l.len() >= u1 * 2);
            for ap in acc_ptrs {
                assert!(!ap.0.is_null());
            }
        }
        if N4 > 0 || HAS_TAIL2 {
            assert!(s_ls_pad.len() >= u1 * ks_pad && ks_pad >= N4 * 4 + 2 * usize::from(HAS_TAIL2));
        }
    }
    let mut ps_c0 = par::Align32([0.0f64; 16]);
    let mut ps_c1 = par::Align32([0.0f64; 16]);
    for ai in 0..ks {
        // SAFETY: `ai < ks <= 16` and `p_s.len() >= ks * 2` asserted above.
        unsafe {
            *ps_c0.0.get_unchecked_mut(ai) = *p_s.get_unchecked(ai * 2);
            *ps_c1.0.get_unchecked_mut(ai) = *p_s.get_unchecked(ai * 2 + 1);
        }
    }
    let ps_c0_ptr = ps_c0.0.as_ptr();
    let ps_c1_ptr = ps_c1.0.as_ptr();

    let mut qs0 = [_mm256_setzero_pd(); 4];
    let mut qs1 = [_mm256_setzero_pd(); 4];
    let mut qs0_tail = _mm_setzero_pd();
    let mut qs1_tail = _mm_setzero_pd();
    let mut pq_v = _mm_setzero_pd();
    let mut pq_v256 = _mm256_setzero_pd();
    let zero = _mm_setzero_pd();
    let zero256 = _mm256_setzero_pd();

    let len = u1 - u0;
    let ql_ptr = q_l_out.as_mut_ptr();
    // SAFETY: `len > 0` implies `u0 < u1` and all slice bounds were asserted above.
    let (pl_ptr, nm_ptr, sls_ptr, t0_ptr, t1_ptr, t2_ptr, pa_ptr) = unsafe {
        if len > 0 {
            let u2 = u0 * 2;
            (
                if PA_MODE { p_l.as_ptr() } else { p_l.as_ptr().add(u2) },
                n_mover_l.as_ptr().add(u0),
                if N4 > 0 || HAS_TAIL2 { s_ls_pad.as_ptr().add(u0 * ks_pad) } else { s_ls_pad.as_ptr() },
                if PA_MODE { t0.as_ptr().add(u2) } else { t0.as_ptr() },
                if PA_MODE { t1.as_ptr().add(u2) } else { t1.as_ptr() },
                if PA_MODE { t2.as_ptr().add(u2) } else { t2.as_ptr() },
                if PA_MODE { pa.as_ptr().add(u0 * 4) } else { pa.as_ptr() },
            )
        } else {
            (p_l.as_ptr(), n_mover_l.as_ptr(), s_ls_pad.as_ptr(), t0.as_ptr(), t1.as_ptr(), t2.as_ptr(), pa.as_ptr())
        }
    };
    let is_8 = !PA_MODE && acc_ptrs.len() == 8;
    let (p0, p1, p2, p3, p4, p5, p6, p7) = if is_8 {
        let off = if len > 0 { u0 * 2 } else { 0 };
        // SAFETY: `is_8` verifies `acc_ptrs.len() == 8`.
        unsafe {
            (
                acc_ptrs.get_unchecked(0).0.add(off),
                acc_ptrs.get_unchecked(1).0.add(off),
                acc_ptrs.get_unchecked(2).0.add(off),
                acc_ptrs.get_unchecked(3).0.add(off),
                acc_ptrs.get_unchecked(4).0.add(off),
                acc_ptrs.get_unchecked(5).0.add(off),
                acc_ptrs.get_unchecked(6).0.add(off),
                acc_ptrs.get_unchecked(7).0.add(off),
            )
        }
    } else {
        let nul: *mut f64 = std::ptr::null_mut();
        (nul, nul, nul, nul, nul, nul, nul, nul)
    };

    macro_rules! finalize_firm_r2_avx2 {
        ($p128:expr, $sls_u:expr) => {{
            let pu0 = _mm256_broadcastsd_pd($p128);
            let pu1 = _mm256_broadcastsd_pd(_mm_unpackhi_pd($p128, $p128));
            let mut s0_v = zero256;
            let mut s1_v = zero256;
            for c in 0..N4 {
                let sv = _mm256_loadu_pd($sls_u.add(c * 4));
                let pc0 = _mm256_load_pd(ps_c0_ptr.add(c * 4));
                let pc1 = _mm256_load_pd(ps_c1_ptr.add(c * 4));
                if c == 0 {
                    s0_v = _mm256_mul_pd(sv, pc0);
                    s1_v = _mm256_mul_pd(sv, pc1);
                } else {
                    s0_v = _mm256_fmadd_pd(sv, pc0, s0_v);
                    s1_v = _mm256_fmadd_pd(sv, pc1, s1_v);
                }
                let q0 = qs0.get_unchecked_mut(c);
                *q0 = _mm256_fmadd_pd(sv, pu0, *q0);
                let q1 = qs1.get_unchecked_mut(c);
                *q1 = _mm256_fmadd_pd(sv, pu1, *q1);
            }
            let mut s_add = if N4 > 0 {
                let p0 = _mm_add_pd(_mm256_castpd256_pd128(s0_v), _mm256_extractf128_pd::<1>(s0_v));
                let p1 = _mm_add_pd(_mm256_castpd256_pd128(s1_v), _mm256_extractf128_pd::<1>(s1_v));
                _mm_add_pd(_mm_unpacklo_pd(p0, p1), _mm_unpackhi_pd(p0, p1))
            } else {
                zero
            };
            if HAS_TAIL2 {
                let sv_t = _mm_loadu_pd($sls_u.add(N4 * 4));
                let t0 = _mm_mul_pd(sv_t, _mm_loadu_pd(ps_c0_ptr.add(N4 * 4)));
                let t1 = _mm_mul_pd(sv_t, _mm_loadu_pd(ps_c1_ptr.add(N4 * 4)));
                let tail_add = _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1));
                s_add = if N4 > 0 { _mm_add_pd(s_add, tail_add) } else { tail_add };
                qs0_tail = _mm_fmadd_pd(sv_t, _mm256_castpd256_pd128(pu0), qs0_tail);
                qs1_tail = _mm_fmadd_pd(sv_t, _mm256_castpd256_pd128(pu1), qs1_tail);
            }
            s_add
        }};
    }

    let mut u = 0usize;
    while u + 2 <= len {
        let u2 = u * 2;
        // SAFETY: all slice bounds were asserted above and pointers were rebased by `u0` for `u..u+2 <= len`.
        unsafe {
            if PA_MODE && (u & 2) == 0 && u + 16 <= len {
                let pf_u = u + 12;
                let pf_u2 = pf_u * 2;
                let pf_pa = pa_ptr.add(pf_u * 4);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t2_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(ql_ptr.add(pf_u2).cast::<i8>());
                if N4 > 0 || HAS_TAIL2 {
                    let pf_sls = sls_ptr.add(pf_u * ks_pad);
                    _mm_prefetch::<_MM_HINT_T0>(pf_sls.cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(pf_sls.add(ks_pad * 2).cast::<i8>());
                }
            }
            let (pl_v, acc_sub) = if PA_MODE {
                let pp0 = pa_ptr.add(u * 4);
                let pa0 = _mm256_loadu_pd(pp0);
                let pa1 = _mm256_loadu_pd(pp0.add(4));
                let pv = _mm256_permute2f128_pd::<0x20>(pa0, pa1);
                let a7 = _mm256_permute2f128_pd::<0x31>(pa0, pa1);
                let s67 = _mm256_add_pd(_mm256_loadu_pd(t2_ptr.add(u2)), a7);
                let s47 = _mm256_add_pd(_mm256_loadu_pd(t1_ptr.add(u2)), s67);
                (pv, _mm256_add_pd(_mm256_loadu_pd(t0_ptr.add(u2)), s47))
            } else if is_8 {
                let pv = _mm256_loadu_pd(pl_ptr.add(u2));
                let q0 = p0.add(u2);
                let q1 = p1.add(u2);
                let q2 = p2.add(u2);
                let q3 = p3.add(u2);
                let q4 = p4.add(u2);
                let q5 = p5.add(u2);
                let q6 = p6.add(u2);
                let q7 = p7.add(u2);
                let a0 = _mm256_loadu_pd(q0);
                let a1 = _mm256_loadu_pd(q1);
                let a2 = _mm256_loadu_pd(q2);
                let a3 = _mm256_loadu_pd(q3);
                let a4 = _mm256_loadu_pd(q4);
                let a5 = _mm256_loadu_pd(q5);
                let a6 = _mm256_loadu_pd(q6);
                let a7 = _mm256_loadu_pd(q7);
                _mm256_storeu_pd(q0, zero256);
                _mm256_storeu_pd(q1, zero256);
                _mm256_storeu_pd(q2, zero256);
                _mm256_storeu_pd(q3, zero256);
                _mm256_storeu_pd(q4, zero256);
                _mm256_storeu_pd(q5, zero256);
                _mm256_storeu_pd(q6, zero256);
                _mm256_storeu_pd(q7, zero256);
                let s01 = _mm256_add_pd(a0, a1);
                let s23 = _mm256_add_pd(a2, a3);
                let s45 = _mm256_add_pd(a4, a5);
                let s67 = _mm256_add_pd(a6, a7);
                let s03 = _mm256_add_pd(s01, s23);
                let s47 = _mm256_add_pd(s45, s67);
                (pv, _mm256_add_pd(s03, s47))
            } else {
                let pv = _mm256_loadu_pd(pl_ptr.add(u2));
                let mut acc_sum = zero256;
                let ap_ptr = acc_ptrs.as_ptr();
                let u_abs2 = (u0 + u) * 2;
                for ai in 0..acc_ptrs.len() {
                    let qp = (*ap_ptr.add(ai)).0.add(u_abs2);
                    acc_sum = _mm256_add_pd(acc_sum, _mm256_loadu_pd(qp));
                    _mm256_storeu_pd(qp, zero256);
                }
                (pv, acc_sum)
            };
            let nm2 = _mm256_castpd128_pd256(_mm_loadu_pd(nm_ptr.add(u)));
            let nm4 = _mm256_permute4x64_pd::<0b01_01_00_00>(nm2);
            let mut qv = _mm256_sub_pd(_mm256_mul_pd(nm4, pl_v), acc_sub);
            if N4 > 0 || HAS_TAIL2 {
                let sls_0 = sls_ptr.add(u * ks_pad);
                let sls_1 = sls_0.add(ks_pad);
                let s_add0 = finalize_firm_r2_avx2!(_mm256_castpd256_pd128(pl_v), sls_0);
                let s_add1 = finalize_firm_r2_avx2!(_mm256_extractf128_pd::<1>(pl_v), sls_1);
                qv = _mm256_add_pd(qv, _mm256_set_m128d(s_add1, s_add0));
            }
            _mm256_storeu_pd(ql_ptr.add(u2), qv);
            pq_v256 = _mm256_fmadd_pd(pl_v, qv, pq_v256);
        }
        u += 2;
    }

    if u < len {
        let u2 = u * 2;
        // SAFETY: all slice bounds were asserted above and pointers were rebased by `u0` for `u < len`.
        unsafe {
            let (pl_v, acc_sub) = if PA_MODE {
                let pa_256 = _mm256_loadu_pd(pa_ptr.add(u * 4));
                let pv = _mm256_castpd256_pd128(pa_256);
                let a7 = _mm256_extractf128_pd::<1>(pa_256);
                let s67 = _mm_add_pd(_mm_loadu_pd(t2_ptr.add(u2)), a7);
                let s47 = _mm_add_pd(_mm_loadu_pd(t1_ptr.add(u2)), s67);
                (pv, _mm_add_pd(_mm_loadu_pd(t0_ptr.add(u2)), s47))
            } else if is_8 {
                let pv = _mm_loadu_pd(pl_ptr.add(u2));
                let q0 = p0.add(u2);
                let q1 = p1.add(u2);
                let q2 = p2.add(u2);
                let q3 = p3.add(u2);
                let q4 = p4.add(u2);
                let q5 = p5.add(u2);
                let q6 = p6.add(u2);
                let q7 = p7.add(u2);
                let a0 = _mm_loadu_pd(q0);
                let a1 = _mm_loadu_pd(q1);
                let a2 = _mm_loadu_pd(q2);
                let a3 = _mm_loadu_pd(q3);
                let a4 = _mm_loadu_pd(q4);
                let a5 = _mm_loadu_pd(q5);
                let a6 = _mm_loadu_pd(q6);
                let a7 = _mm_loadu_pd(q7);
                _mm_storeu_pd(q0, zero);
                _mm_storeu_pd(q1, zero);
                _mm_storeu_pd(q2, zero);
                _mm_storeu_pd(q3, zero);
                _mm_storeu_pd(q4, zero);
                _mm_storeu_pd(q5, zero);
                _mm_storeu_pd(q6, zero);
                _mm_storeu_pd(q7, zero);
                let s01 = _mm_add_pd(a0, a1);
                let s23 = _mm_add_pd(a2, a3);
                let s45 = _mm_add_pd(a4, a5);
                let s67 = _mm_add_pd(a6, a7);
                let s03 = _mm_add_pd(s01, s23);
                let s47 = _mm_add_pd(s45, s67);
                (pv, _mm_add_pd(s03, s47))
            } else {
                let pv = _mm_loadu_pd(pl_ptr.add(u2));
                let mut acc_sum = zero;
                let ap_ptr = acc_ptrs.as_ptr();
                let u_abs2 = (u0 + u) * 2;
                for ai in 0..acc_ptrs.len() {
                    let qp = (*ap_ptr.add(ai)).0.add(u_abs2);
                    acc_sum = _mm_add_pd(acc_sum, _mm_loadu_pd(qp));
                    _mm_storeu_pd(qp, zero);
                }
                (pv, acc_sum)
            };
            let mut qv = _mm_sub_pd(_mm_mul_pd(_mm_loaddup_pd(nm_ptr.add(u)), pl_v), acc_sub);
            if N4 > 0 || HAS_TAIL2 {
                let sls_u = sls_ptr.add(u * ks_pad);
                let s_add = finalize_firm_r2_avx2!(pl_v, sls_u);
                qv = _mm_add_pd(qv, s_add);
            }
            _mm_storeu_pd(ql_ptr.add(u2), qv);
            pq_v = _mm_fmadd_pd(pl_v, qv, pq_v);
        }
    }

    // SAFETY: local aligned stack buffers for `storeu`, length 18; `ks <= 16` asserted above.
    unsafe {
        pq_v = _mm_add_pd(pq_v, _mm_add_pd(_mm256_castpd256_pd128(pq_v256), _mm256_extractf128_pd::<1>(pq_v256)));
        _mm_storeu_pd(pq_out.as_mut_ptr(), pq_v);
        if N4 > 0 || HAS_TAIL2 {
            let mut q0_buf = [0.0f64; 18];
            let mut q1_buf = [0.0f64; 18];
            for c in 0..N4 {
                _mm256_storeu_pd(q0_buf.as_mut_ptr().add(c * 4), *qs0.get_unchecked(c));
                _mm256_storeu_pd(q1_buf.as_mut_ptr().add(c * 4), *qs1.get_unchecked(c));
            }
            if HAS_TAIL2 {
                _mm_storeu_pd(q0_buf.as_mut_ptr().add(N4 * 4), qs0_tail);
                _mm_storeu_pd(q1_buf.as_mut_ptr().add(N4 * 4), qs1_tail);
            }
            for ai in 0..ks {
                *qs_out.get_unchecked_mut(ai * 2) = *q0_buf.get_unchecked(ai);
                *qs_out.get_unchecked_mut(ai * 2 + 1) = *q1_buf.get_unchecked(ai);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_vec_upd_r2_avx2(
    u0: usize,
    u1: usize,
    x_l: *mut f64,
    r_l: *mut f64,
    z_l: *mut f64,
    rhs_l: *const f64,
    p_l: *const f64,
    q_l: *const f64,
    inv_d_l: *const f64,
    alpha: &[f64; 2],
    dots_out: &mut [f64; 12],
) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1`.
    unsafe {
        let av = _mm_loadu_pd(alpha.as_ptr());
        let av256 = _mm256_set_m128d(av, av);
        let mut xb_0 = _mm256_setzero_pd();
        let mut xb_1 = _mm256_setzero_pd();
        let mut xr_0 = _mm256_setzero_pd();
        let mut xr_1 = _mm256_setzero_pd();
        let mut rz_0 = _mm256_setzero_pd();
        let mut rz_1 = _mm256_setzero_pd();
        let mut u = u0;
        while u + 4 <= u1 {
            if u + 20 <= u1 {
                let pf_off = (u + 16) * 2;
                _mm_prefetch::<_MM_HINT_T0>(x_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(r_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(inv_d_l.add(u + 16).cast::<i8>());
            }
            let off0 = u * 2;
            let off1 = off0 + 4;
            let pv0 = _mm256_loadu_pd(p_l.add(off0));
            let pv1 = _mm256_loadu_pd(p_l.add(off1));
            let qv0 = _mm256_loadu_pd(q_l.add(off0));
            let qv1 = _mm256_loadu_pd(q_l.add(off1));
            let id_src = _mm256_loadu_pd(inv_d_l.add(u));
            let id0 = _mm256_permute4x64_pd::<0b01_01_00_00>(id_src);
            let id1 = _mm256_permute4x64_pd::<0b11_11_10_10>(id_src);
            let xv0 = _mm256_fmadd_pd(av256, pv0, _mm256_loadu_pd(x_l.add(off0)));
            let xv1 = _mm256_fmadd_pd(av256, pv1, _mm256_loadu_pd(x_l.add(off1)));
            let rv0 = _mm256_fnmadd_pd(av256, qv0, _mm256_loadu_pd(r_l.add(off0)));
            let rv1 = _mm256_fnmadd_pd(av256, qv1, _mm256_loadu_pd(r_l.add(off1)));
            let zv0 = _mm256_mul_pd(id0, rv0);
            let zv1 = _mm256_mul_pd(id1, rv1);
            let bv0 = _mm256_loadu_pd(rhs_l.add(off0));
            let bv1 = _mm256_loadu_pd(rhs_l.add(off1));
            _mm256_storeu_pd(x_l.add(off0), xv0);
            _mm256_storeu_pd(x_l.add(off1), xv1);
            _mm256_storeu_pd(r_l.add(off0), rv0);
            _mm256_storeu_pd(r_l.add(off1), rv1);
            _mm256_storeu_pd(z_l.add(off0), zv0);
            _mm256_storeu_pd(z_l.add(off1), zv1);
            xb_0 = _mm256_fmadd_pd(xv0, bv0, xb_0);
            xb_1 = _mm256_fmadd_pd(xv1, bv1, xb_1);
            xr_0 = _mm256_fmadd_pd(xv0, rv0, xr_0);
            xr_1 = _mm256_fmadd_pd(xv1, rv1, xr_1);
            rz_0 = _mm256_fmadd_pd(rv0, zv0, rz_0);
            rz_1 = _mm256_fmadd_pd(rv1, zv1, rz_1);
            u += 4;
        }
        let mut xb_v256 = _mm256_add_pd(xb_0, xb_1);
        let mut xr_v256 = _mm256_add_pd(xr_0, xr_1);
        let mut rz_v256 = _mm256_add_pd(rz_0, rz_1);
        while u + 2 <= u1 {
            let off = u * 2;
            let pv = _mm256_loadu_pd(p_l.add(off));
            let qv = _mm256_loadu_pd(q_l.add(off));
            let xv = _mm256_fmadd_pd(av256, pv, _mm256_loadu_pd(x_l.add(off)));
            let rv = _mm256_fnmadd_pd(av256, qv, _mm256_loadu_pd(r_l.add(off)));
            let id2 = _mm256_castpd128_pd256(_mm_loadu_pd(inv_d_l.add(u)));
            let id4 = _mm256_permute4x64_pd::<0b01_01_00_00>(id2);
            let zv = _mm256_mul_pd(id4, rv);
            let bv = _mm256_loadu_pd(rhs_l.add(off));
            _mm256_storeu_pd(x_l.add(off), xv);
            _mm256_storeu_pd(r_l.add(off), rv);
            _mm256_storeu_pd(z_l.add(off), zv);
            xb_v256 = _mm256_fmadd_pd(xv, bv, xb_v256);
            xr_v256 = _mm256_fmadd_pd(xv, rv, xr_v256);
            rz_v256 = _mm256_fmadd_pd(rv, zv, rz_v256);
            u += 2;
        }
        let mut xb_v = _mm_add_pd(_mm256_castpd256_pd128(xb_v256), _mm256_extractf128_pd::<1>(xb_v256));
        let mut xr_v = _mm_add_pd(_mm256_castpd256_pd128(xr_v256), _mm256_extractf128_pd::<1>(xr_v256));
        let mut rz_v = _mm_add_pd(_mm256_castpd256_pd128(rz_v256), _mm256_extractf128_pd::<1>(rz_v256));
        if u < u1 {
            let off = u * 2;
            let pv = _mm_loadu_pd(p_l.add(off));
            let qv = _mm_loadu_pd(q_l.add(off));
            let xv = _mm_fmadd_pd(av, pv, _mm_loadu_pd(x_l.add(off)));
            let rv = _mm_fnmadd_pd(av, qv, _mm_loadu_pd(r_l.add(off)));
            let zv = _mm_mul_pd(_mm_set1_pd(*inv_d_l.add(u)), rv);
            let bv = _mm_loadu_pd(rhs_l.add(off));
            _mm_storeu_pd(x_l.add(off), xv);
            _mm_storeu_pd(r_l.add(off), rv);
            _mm_storeu_pd(z_l.add(off), zv);
            xb_v = _mm_fmadd_pd(xv, bv, xb_v);
            xr_v = _mm_fmadd_pd(xv, rv, xr_v);
            rz_v = _mm_fmadd_pd(rv, zv, rz_v);
        }
        _mm_storeu_pd(dots_out.as_mut_ptr(), xb_v);
        _mm_storeu_pd(dots_out.as_mut_ptr().add(4), xr_v);
        _mm_storeu_pd(dots_out.as_mut_ptr().add(8), rz_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_update_p_r2_avx2(u0: usize, u1: usize, p_l: *mut f64, z_l: *const f64, beta: &[f64; 2]) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1`.
    unsafe {
        let bv = _mm_loadu_pd(beta.as_ptr());
        let bv256 = _mm256_set_m128d(bv, bv);
        let mut u = u0;
        while u + 2 <= u1 {
            let off = u * 2;
            let zv = _mm256_loadu_pd(z_l.add(off));
            let pv = _mm256_loadu_pd(p_l.add(off));
            _mm256_storeu_pd(p_l.add(off), _mm256_fmadd_pd(bv256, pv, zv));
            u += 2;
        }
        if u < u1 {
            let off = u * 2;
            let zv = _mm_loadu_pd(z_l.add(off));
            let pv = _mm_loadu_pd(p_l.add(off));
            _mm_storeu_pd(p_l.add(off), _mm_fmadd_pd(bv, pv, zv));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn factb_update_p_and_pack_pa_r2_avx2(u0: usize, u1: usize, p_l: *mut f64, z_l: *const f64, beta: &[f64; 2], pa: *mut f64) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1`, `pa` covers `(u1 * 4)`.
    unsafe {
        let bv = _mm_loadu_pd(beta.as_ptr());
        let bv256 = _mm256_set_m128d(bv, bv);
        let z2 = _mm_setzero_pd();
        let mut u = u0;
        while u + 4 <= u1 {
            if u + 20 <= u1 {
                let pf_off = (u + 16) * 2;
                let pf_pa = pa.add((u + 16) * 4);
                _mm_prefetch::<_MM_HINT_T0>(p_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
            }
            let off0 = u * 2;
            let off1 = off0 + 4;
            let new_p0 = _mm256_fmadd_pd(bv256, _mm256_loadu_pd(p_l.add(off0)), _mm256_loadu_pd(z_l.add(off0)));
            let new_p1 = _mm256_fmadd_pd(bv256, _mm256_loadu_pd(p_l.add(off1)), _mm256_loadu_pd(z_l.add(off1)));
            _mm256_storeu_pd(p_l.add(off0), new_p0);
            _mm256_storeu_pd(p_l.add(off1), new_p1);
            let pa_u = pa.add(u * 4);
            _mm_storeu_pd(pa_u, _mm256_castpd256_pd128(new_p0));
            _mm_storeu_pd(pa_u.add(2), z2);
            _mm_storeu_pd(pa_u.add(4), _mm256_extractf128_pd::<1>(new_p0));
            _mm_storeu_pd(pa_u.add(6), z2);
            _mm_storeu_pd(pa_u.add(8), _mm256_castpd256_pd128(new_p1));
            _mm_storeu_pd(pa_u.add(10), z2);
            _mm_storeu_pd(pa_u.add(12), _mm256_extractf128_pd::<1>(new_p1));
            _mm_storeu_pd(pa_u.add(14), z2);
            u += 4;
        }
        while u + 2 <= u1 {
            let off = u * 2;
            let new_p = _mm256_fmadd_pd(bv256, _mm256_loadu_pd(p_l.add(off)), _mm256_loadu_pd(z_l.add(off)));
            _mm256_storeu_pd(p_l.add(off), new_p);
            let pa_u = pa.add(u * 4);
            _mm_storeu_pd(pa_u, _mm256_castpd256_pd128(new_p));
            _mm_storeu_pd(pa_u.add(2), z2);
            _mm_storeu_pd(pa_u.add(4), _mm256_extractf128_pd::<1>(new_p));
            _mm_storeu_pd(pa_u.add(6), z2);
            u += 2;
        }
        if u < u1 {
            let off = u * 2;
            let new_p = _mm_fmadd_pd(bv, _mm_loadu_pd(p_l.add(off)), _mm_loadu_pd(z_l.add(off)));
            _mm_storeu_pd(p_l.add(off), new_p);
            let pa_u = pa.add(u * 4);
            _mm_storeu_pd(pa_u, new_p);
            _mm_storeu_pd(pa_u.add(2), z2);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_r2_avx512<const N4: usize, const HAS_TAIL2: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    acc_ptrs: &[SyncMutF64Ptr],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    // SAFETY: `PA_MODE == false` ignores `t0/t1/t2/pa`.
    unsafe {
        factb_finalize_q_r2_avx512_inner::<N4, HAS_TAIL2, false>(
            u0, u1, ks, ks_pad, n_mover_l, acc_ptrs, &[], &[], &[], &mut [], s_ls_pad, p_s, p_l, q_l_out, qs_out, pq_out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_pa_r2_avx512<const N4: usize, const HAS_TAIL2: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    t0: &[f64],
    t1: &[f64],
    t2: &[f64],
    pa: &[f64],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    // SAFETY: `PA_MODE == true` uses `t0/t1/t2/pa` and ignores `acc_ptrs`.
    unsafe {
        factb_finalize_q_r2_avx512_inner::<N4, HAS_TAIL2, true>(
            u0, u1, ks, ks_pad, n_mover_l, &[], t0, t1, t2, pa, s_ls_pad, p_s, p_l, q_l_out, qs_out, pq_out,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_finalize_q_r2_avx512_inner<const N4: usize, const HAS_TAIL2: bool, const PA_MODE: bool>(
    u0: usize,
    u1: usize,
    ks: usize,
    ks_pad: usize,
    n_mover_l: &[f64],
    acc_ptrs: &[SyncMutF64Ptr],
    t0: &[f64],
    t1: &[f64],
    t2: &[f64],
    pa: &[f64],
    s_ls_pad: &[f64],
    p_s: &[f64],
    p_l: &[f64],
    q_l_out: &mut [f64],
    qs_out: &mut [f64; 64],
    pq_out: &mut [f64; 4],
) {
    use std::arch::x86_64::*;
    assert!(ks <= 16 && u0 <= u1 && p_s.len() >= ks * 2);
    if u0 < u1 {
        assert!(n_mover_l.len() >= u1);
        assert!(q_l_out.len() >= (u1 - u0) * 2);
        if PA_MODE {
            assert!(pa.len() >= u1 * 4 && t0.len() >= u1 * 2 && t1.len() >= u1 * 2 && t2.len() >= u1 * 2);
        } else {
            assert!(p_l.len() >= u1 * 2);
            for ap in acc_ptrs {
                assert!(!ap.0.is_null());
            }
        }
        if N4 > 0 || HAS_TAIL2 {
            assert!(s_ls_pad.len() >= u1 * ks_pad && ks_pad >= N4 * 4 + 2 * usize::from(HAS_TAIL2));
        }
    }
    let n8 = N4 / 2;
    let has_mid4 = (N4 & 1) != 0;
    let dup4_idx = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);
    let idx_p = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
    let idx_a = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);

    let mut ps_pair = par::Align64([0.0f64; 36]);
    for ai in 0..ks {
        // SAFETY: `ai < ks <= 16` and `p_s.len() >= ks * 2` asserted above.
        unsafe {
            *ps_pair.0.get_unchecked_mut(ai * 2) = *p_s.get_unchecked(ai * 2);
            *ps_pair.0.get_unchecked_mut(ai * 2 + 1) = *p_s.get_unchecked(ai * 2 + 1);
        }
    }
    let mut ps_even_512 = [_mm512_setzero_pd(); 2];
    let mut ps_odd_512 = [_mm512_setzero_pd(); 2];
    for c in 0..n8 {
        // SAFETY: `c < n8 <= 2`, `ps_pair` has length 36 (`c * 16 + 16 <= 32`).
        unsafe {
            let pp = ps_pair.0.as_ptr().add(c * 16);
            let a = _mm512_loadu_pd(pp);
            let b = _mm512_loadu_pd(pp.add(8));
            *ps_even_512.get_unchecked_mut(c) = _mm512_permutex2var_pd(a, idx_p, b);
            *ps_odd_512.get_unchecked_mut(c) = _mm512_permutex2var_pd(a, idx_a, b);
        }
    }
    // SAFETY: `n8 * 16 + 8 <= 32` when `has_mid4`, `N4 * 8 + 4 <= 36`.
    let (ps_even_mid, ps_odd_mid) = if has_mid4 {
        unsafe {
            let pp = ps_pair.0.as_ptr().add(n8 * 16);
            let a = _mm256_loadu_pd(pp);
            let b = _mm256_loadu_pd(pp.add(4));
            (_mm256_permute2f128_pd::<0x20>(a, b), _mm256_permute2f128_pd::<0x31>(a, b))
        }
    } else {
        (_mm256_setzero_pd(), _mm256_setzero_pd())
    };
    let ps_t0_128 = unsafe { _mm_loadu_pd(ps_pair.0.as_ptr().add(N4 * 8)) };
    let ps_t1_128 = unsafe { _mm_loadu_pd(ps_pair.0.as_ptr().add(N4 * 8 + 2)) };
    let ps_t0_512 = _mm512_broadcast_f64x2(ps_t0_128);
    let ps_t1_512 = _mm512_broadcast_f64x2(ps_t1_128);

    let mut qs0_512 = [_mm512_setzero_pd(); 2];
    let mut qs1_512 = [_mm512_setzero_pd(); 2];
    let mut qs0_512_b = [_mm512_setzero_pd(); 2];
    let mut qs1_512_b = [_mm512_setzero_pd(); 2];
    let mut qs0_512_c = _mm512_setzero_pd();
    let mut qs1_512_c = _mm512_setzero_pd();
    let mut qs0_512_d = _mm512_setzero_pd();
    let mut qs1_512_d = _mm512_setzero_pd();
    let mut qs0_mid = _mm256_setzero_pd();
    let mut qs1_mid = _mm256_setzero_pd();
    let mut qs0_mid_b = _mm256_setzero_pd();
    let mut qs1_mid_b = _mm256_setzero_pd();
    let mut qs0_tail_512 = _mm512_setzero_pd();
    let mut qs1_tail_512 = _mm512_setzero_pd();
    let mut pq_v = _mm_setzero_pd();
    let mut pq_v512 = _mm512_setzero_pd();
    let zero = _mm_setzero_pd();
    let zero512 = _mm512_setzero_pd();

    let len = u1 - u0;
    let ql_ptr = q_l_out.as_mut_ptr();
    // SAFETY: `len > 0` implies `u0 < u1` and all slice bounds were asserted above.
    let (pl_ptr, nm_ptr, sls_ptr, t0_ptr, t1_ptr, t2_ptr, pa_ptr) = unsafe {
        if len > 0 {
            let u2 = u0 * 2;
            (
                if PA_MODE { p_l.as_ptr() } else { p_l.as_ptr().add(u2) },
                n_mover_l.as_ptr().add(u0),
                if N4 > 0 || HAS_TAIL2 { s_ls_pad.as_ptr().add(u0 * ks_pad) } else { s_ls_pad.as_ptr() },
                if PA_MODE { t0.as_ptr().add(u2) } else { t0.as_ptr() },
                if PA_MODE { t1.as_ptr().add(u2) } else { t1.as_ptr() },
                if PA_MODE { t2.as_ptr().add(u2) } else { t2.as_ptr() },
                if PA_MODE { pa.as_ptr().add(u0 * 4) } else { pa.as_ptr() },
            )
        } else {
            (p_l.as_ptr(), n_mover_l.as_ptr(), s_ls_pad.as_ptr(), t0.as_ptr(), t1.as_ptr(), t2.as_ptr(), pa.as_ptr())
        }
    };
    let is_8 = !PA_MODE && acc_ptrs.len() == 8;
    let (p0, p1, p2, p3, p4, p5, p6, p7) = if is_8 {
        let off = if len > 0 { u0 * 2 } else { 0 };
        // SAFETY: `is_8` verifies `acc_ptrs.len() == 8` and each accumulator covers `u1 * 2`.
        unsafe {
            (
                acc_ptrs.get_unchecked(0).0.add(off),
                acc_ptrs.get_unchecked(1).0.add(off),
                acc_ptrs.get_unchecked(2).0.add(off),
                acc_ptrs.get_unchecked(3).0.add(off),
                acc_ptrs.get_unchecked(4).0.add(off),
                acc_ptrs.get_unchecked(5).0.add(off),
                acc_ptrs.get_unchecked(6).0.add(off),
                acc_ptrs.get_unchecked(7).0.add(off),
            )
        }
    } else {
        let nul: *mut f64 = std::ptr::null_mut();
        (nul, nul, nul, nul, nul, nul, nul, nul)
    };

    let mut u = 0usize;
    while u + 4 <= len {
        let u2 = u * 2;
        // SAFETY: all slice bounds were asserted above and pointers were rebased by `u0` for `u..u+4 <= len`.
        unsafe {
            if PA_MODE && u + 20 <= len {
                let pf_u = u + 16;
                let pf_u2 = pf_u * 2;
                let pf_pa = pa_ptr.add(pf_u * 4);
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t0_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t1_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(t2_ptr.add(pf_u2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(ql_ptr.add(pf_u2).cast::<i8>());
                if N4 > 0 || HAS_TAIL2 {
                    let pf_sls = sls_ptr.add(pf_u * ks_pad);
                    _mm_prefetch::<_MM_HINT_T0>(pf_sls.cast::<i8>());
                    _mm_prefetch::<_MM_HINT_T0>(pf_sls.add(ks_pad * 2).cast::<i8>());
                }
            }
            let (pl_v, acc_sub) = if PA_MODE {
                let pp0 = pa_ptr.add(u * 4);
                let pa0 = _mm512_loadu_pd(pp0);
                let pa1 = _mm512_loadu_pd(pp0.add(8));
                let pv = _mm512_permutex2var_pd(pa0, idx_p, pa1);
                let a7 = _mm512_permutex2var_pd(pa0, idx_a, pa1);
                let s67 = _mm512_add_pd(_mm512_loadu_pd(t2_ptr.add(u2)), a7);
                let s47 = _mm512_add_pd(_mm512_loadu_pd(t1_ptr.add(u2)), s67);
                (pv, _mm512_add_pd(_mm512_loadu_pd(t0_ptr.add(u2)), s47))
            } else if is_8 {
                let pv = _mm512_loadu_pd(pl_ptr.add(u2));
                let q0 = p0.add(u2);
                let q1 = p1.add(u2);
                let q2 = p2.add(u2);
                let q3 = p3.add(u2);
                let q4 = p4.add(u2);
                let q5 = p5.add(u2);
                let q6 = p6.add(u2);
                let q7 = p7.add(u2);
                let a0 = _mm512_loadu_pd(q0);
                let a1 = _mm512_loadu_pd(q1);
                let a2 = _mm512_loadu_pd(q2);
                let a3 = _mm512_loadu_pd(q3);
                let a4 = _mm512_loadu_pd(q4);
                let a5 = _mm512_loadu_pd(q5);
                let a6 = _mm512_loadu_pd(q6);
                let a7 = _mm512_loadu_pd(q7);
                _mm512_storeu_pd(q0, zero512);
                _mm512_storeu_pd(q1, zero512);
                _mm512_storeu_pd(q2, zero512);
                _mm512_storeu_pd(q3, zero512);
                _mm512_storeu_pd(q4, zero512);
                _mm512_storeu_pd(q5, zero512);
                _mm512_storeu_pd(q6, zero512);
                _mm512_storeu_pd(q7, zero512);
                let s01 = _mm512_add_pd(a0, a1);
                let s23 = _mm512_add_pd(a2, a3);
                let s45 = _mm512_add_pd(a4, a5);
                let s67 = _mm512_add_pd(a6, a7);
                let s03 = _mm512_add_pd(s01, s23);
                let s47 = _mm512_add_pd(s45, s67);
                (pv, _mm512_add_pd(s03, s47))
            } else {
                let pv = _mm512_loadu_pd(pl_ptr.add(u2));
                let mut acc_sum = zero512;
                let ap_ptr = acc_ptrs.as_ptr();
                let u_abs2 = (u0 + u) * 2;
                for ai in 0..acc_ptrs.len() {
                    let qp = (*ap_ptr.add(ai)).0.add(u_abs2);
                    acc_sum = _mm512_add_pd(acc_sum, _mm512_loadu_pd(qp));
                    _mm512_storeu_pd(qp, zero512);
                }
                (pv, acc_sum)
            };
            let nm4 = _mm512_castpd256_pd512(_mm256_loadu_pd(nm_ptr.add(u)));
            let nm8 = _mm512_permutexvar_pd(dup4_idx, nm4);
            let mut qv = _mm512_sub_pd(_mm512_mul_pd(nm8, pl_v), acc_sub);
            if N4 > 0 || HAS_TAIL2 {
                let sls_0 = sls_ptr.add(u * ks_pad);
                let sls_1 = sls_0.add(ks_pad);
                let sls_2 = sls_1.add(ks_pad);
                let sls_3 = sls_2.add(ks_pad);
                let mut s_512 = zero512;
                if N4 > 0 {
                    let pl_lo = _mm512_castpd512_pd256(pl_v);
                    let pl_hi = _mm512_extractf64x4_pd::<1>(pl_v);
                    let p0_128 = _mm256_castpd256_pd128(pl_lo);
                    let p1_128 = _mm256_extractf128_pd::<1>(pl_lo);
                    let p2_128 = _mm256_castpd256_pd128(pl_hi);
                    let p3_128 = _mm256_extractf128_pd::<1>(pl_hi);
                    if n8 == 1 {
                        // Break the 4-deep (16-cycle) serial FMA dependency chain on `qs0_512[0]`/`qs1_512[0]`
                        // with 4 independent ZMM accumulators (one per firm in the `u += 4` group).
                        let pe0 = *ps_even_512.get_unchecked(0);
                        let po0 = *ps_odd_512.get_unchecked(0);
                        macro_rules! firm_acc_n8_1 {
                            ($p128:expr, $sls_u:expr, $q0:expr, $q1:expr, $qm0:expr, $qm1:expr) => {{
                                let pu0 = _mm512_broadcastsd_pd($p128);
                                let pu1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd($p128, $p128));
                                let sv = _mm512_loadu_pd($sls_u);
                                let sv_e = _mm512_movedup_pd(sv);
                                let sv_o = _mm512_unpackhi_pd(sv, sv);
                                let mut acc = _mm512_fmadd_pd(sv_o, po0, _mm512_mul_pd(sv_e, pe0));
                                $q0 = _mm512_fmadd_pd(sv, pu0, $q0);
                                $q1 = _mm512_fmadd_pd(sv, pu1, $q1);
                                if has_mid4 {
                                    let sv_m = _mm256_loadu_pd($sls_u.add(8));
                                    let acc_m = _mm256_fmadd_pd(
                                        _mm256_unpackhi_pd(sv_m, sv_m),
                                        ps_odd_mid,
                                        _mm256_mul_pd(_mm256_movedup_pd(sv_m), ps_even_mid),
                                    );
                                    acc = _mm512_mask_add_pd(acc, 0x0F, acc, _mm512_castpd256_pd512(acc_m));
                                    $qm0 = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu0), $qm0);
                                    $qm1 = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu1), $qm1);
                                }
                                acc
                            }};
                        }
                        let a0 = firm_acc_n8_1!(p0_128, sls_0, qs0_512[0], qs1_512[0], qs0_mid, qs1_mid);
                        let a1 = firm_acc_n8_1!(p1_128, sls_1, qs0_512_b[0], qs1_512_b[0], qs0_mid_b, qs1_mid_b);
                        let a2 = firm_acc_n8_1!(p2_128, sls_2, qs0_512_c, qs1_512_c, qs0_mid, qs1_mid);
                        let a3 = firm_acc_n8_1!(p3_128, sls_3, qs0_512_d, qs1_512_d, qs0_mid_b, qs1_mid_b);
                        let s01 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(a0, a1), _mm512_shuffle_f64x2::<0xDD>(a0, a1));
                        let s23 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(a2, a3), _mm512_shuffle_f64x2::<0xDD>(a2, a3));
                        s_512 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(s01, s23), _mm512_shuffle_f64x2::<0xDD>(s01, s23));
                    } else if n8 > 0 {
                        macro_rules! firm_acc_512 {
                            ($p128:expr, $sls_u:expr, $q0_arr:expr, $q1_arr:expr, $qm0:expr, $qm1:expr) => {{
                                let pu0 = _mm512_broadcastsd_pd($p128);
                                let pu1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd($p128, $p128));
                                let mut acc = zero512;
                                for c in 0..n8 {
                                    let sv = _mm512_loadu_pd($sls_u.add(c * 8));
                                    let sv_e = _mm512_movedup_pd(sv);
                                    let sv_o = _mm512_unpackhi_pd(sv, sv);
                                    let pe = *ps_even_512.get_unchecked(c);
                                    let po = *ps_odd_512.get_unchecked(c);
                                    if c == 0 {
                                        acc = _mm512_fmadd_pd(sv_o, po, _mm512_mul_pd(sv_e, pe));
                                    } else {
                                        acc = _mm512_fmadd_pd(sv_o, po, _mm512_fmadd_pd(sv_e, pe, acc));
                                    }
                                    let q0 = $q0_arr.get_unchecked_mut(c);
                                    *q0 = _mm512_fmadd_pd(sv, pu0, *q0);
                                    let q1 = $q1_arr.get_unchecked_mut(c);
                                    *q1 = _mm512_fmadd_pd(sv, pu1, *q1);
                                }
                                if has_mid4 {
                                    let sv_m = _mm256_loadu_pd($sls_u.add(n8 * 8));
                                    let acc_m = _mm256_fmadd_pd(
                                        _mm256_unpackhi_pd(sv_m, sv_m),
                                        ps_odd_mid,
                                        _mm256_mul_pd(_mm256_movedup_pd(sv_m), ps_even_mid),
                                    );
                                    acc = _mm512_mask_add_pd(acc, 0x0F, acc, _mm512_castpd256_pd512(acc_m));
                                    $qm0 = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu0), $qm0);
                                    $qm1 = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu1), $qm1);
                                }
                                acc
                            }};
                        }
                        let a0 = firm_acc_512!(p0_128, sls_0, qs0_512, qs1_512, qs0_mid, qs1_mid);
                        let a1 = firm_acc_512!(p1_128, sls_1, qs0_512_b, qs1_512_b, qs0_mid_b, qs1_mid_b);
                        let a2 = firm_acc_512!(p2_128, sls_2, qs0_512, qs1_512, qs0_mid, qs1_mid);
                        let a3 = firm_acc_512!(p3_128, sls_3, qs0_512_b, qs1_512_b, qs0_mid_b, qs1_mid_b);
                        let s01 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(a0, a1), _mm512_shuffle_f64x2::<0xDD>(a0, a1));
                        let s23 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(a2, a3), _mm512_shuffle_f64x2::<0xDD>(a2, a3));
                        s_512 = _mm512_add_pd(_mm512_shuffle_f64x2::<0x88>(s01, s23), _mm512_shuffle_f64x2::<0xDD>(s01, s23));
                    } else {
                        macro_rules! firm_acc_mid {
                            ($p128:expr, $sls_u:expr, $qm0:expr, $qm1:expr) => {{
                                let pu0 = _mm256_broadcastsd_pd($p128);
                                let pu1 = _mm256_broadcastsd_pd(_mm_unpackhi_pd($p128, $p128));
                                let sv_m = _mm256_loadu_pd($sls_u);
                                $qm0 = _mm256_fmadd_pd(sv_m, pu0, $qm0);
                                $qm1 = _mm256_fmadd_pd(sv_m, pu1, $qm1);
                                _mm256_fmadd_pd(
                                    _mm256_unpackhi_pd(sv_m, sv_m),
                                    ps_odd_mid,
                                    _mm256_mul_pd(_mm256_movedup_pd(sv_m), ps_even_mid),
                                )
                            }};
                        }
                        let m0 = firm_acc_mid!(p0_128, sls_0, qs0_mid, qs1_mid);
                        let m1 = firm_acc_mid!(p1_128, sls_1, qs0_mid_b, qs1_mid_b);
                        let m2 = firm_acc_mid!(p2_128, sls_2, qs0_mid, qs1_mid);
                        let m3 = firm_acc_mid!(p3_128, sls_3, qs0_mid_b, qs1_mid_b);
                        let sum01 = _mm256_add_pd(_mm256_permute2f128_pd::<0x20>(m0, m1), _mm256_permute2f128_pd::<0x31>(m0, m1));
                        let sum23 = _mm256_add_pd(_mm256_permute2f128_pd::<0x20>(m2, m3), _mm256_permute2f128_pd::<0x31>(m2, m3));
                        s_512 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(sum01), sum23);
                    }
                }
                if HAS_TAIL2 {
                    let sv_t01 = _mm256_set_m128d(_mm_loadu_pd(sls_1.add(N4 * 4)), _mm_loadu_pd(sls_0.add(N4 * 4)));
                    let sv_t23 = _mm256_set_m128d(_mm_loadu_pd(sls_3.add(N4 * 4)), _mm_loadu_pd(sls_2.add(N4 * 4)));
                    let sv_t512 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(sv_t01), sv_t23);
                    let sv_te = _mm512_movedup_pd(sv_t512);
                    let sv_to = _mm512_unpackhi_pd(sv_t512, sv_t512);
                    if N4 > 0 {
                        s_512 = _mm512_fmadd_pd(sv_to, ps_t1_512, _mm512_fmadd_pd(sv_te, ps_t0_512, s_512));
                    } else {
                        s_512 = _mm512_fmadd_pd(sv_to, ps_t1_512, _mm512_mul_pd(sv_te, ps_t0_512));
                    }
                    qs0_tail_512 = _mm512_fmadd_pd(sv_t512, _mm512_movedup_pd(pl_v), qs0_tail_512);
                    qs1_tail_512 = _mm512_fmadd_pd(sv_t512, _mm512_unpackhi_pd(pl_v, pl_v), qs1_tail_512);
                }
                qv = _mm512_add_pd(qv, s_512);
            }
            _mm512_storeu_pd(ql_ptr.add(u2), qv);
            pq_v512 = _mm512_fmadd_pd(pl_v, qv, pq_v512);
        }
        u += 4;
    }

    if n8 == 1 {
        qs0_512[0] = _mm512_add_pd(_mm512_add_pd(qs0_512[0], qs0_512_b[0]), _mm512_add_pd(qs0_512_c, qs0_512_d));
        qs1_512[0] = _mm512_add_pd(_mm512_add_pd(qs1_512[0], qs1_512_b[0]), _mm512_add_pd(qs1_512_c, qs1_512_d));
    } else {
        for c in 0..n8 {
            // SAFETY: `c < n8 <= 2`.
            unsafe {
                *qs0_512.get_unchecked_mut(c) = _mm512_add_pd(*qs0_512.get_unchecked(c), *qs0_512_b.get_unchecked(c));
                *qs1_512.get_unchecked_mut(c) = _mm512_add_pd(*qs1_512.get_unchecked(c), *qs1_512_b.get_unchecked(c));
            }
        }
    }
    if has_mid4 {
        qs0_mid = _mm256_add_pd(qs0_mid, qs0_mid_b);
        qs1_mid = _mm256_add_pd(qs1_mid, qs1_mid_b);
    }

    let mut qs0_tail = if HAS_TAIL2 {
        let v256 = _mm256_add_pd(_mm512_castpd512_pd256(qs0_tail_512), _mm512_extractf64x4_pd::<1>(qs0_tail_512));
        _mm_add_pd(_mm256_castpd256_pd128(v256), _mm256_extractf128_pd::<1>(v256))
    } else {
        zero
    };
    let mut qs1_tail = if HAS_TAIL2 {
        let v256 = _mm256_add_pd(_mm512_castpd512_pd256(qs1_tail_512), _mm512_extractf64x4_pd::<1>(qs1_tail_512));
        _mm_add_pd(_mm256_castpd256_pd128(v256), _mm256_extractf128_pd::<1>(v256))
    } else {
        zero
    };

    while u < len {
        let u2 = u * 2;
        // SAFETY: all slice bounds were asserted above and pointers were rebased by `u0` for `u < len`.
        unsafe {
            let (pl_v, acc_sub) = if PA_MODE {
                let pa_256 = _mm256_loadu_pd(pa_ptr.add(u * 4));
                let pv = _mm256_castpd256_pd128(pa_256);
                let a7 = _mm256_extractf128_pd::<1>(pa_256);
                let s67 = _mm_add_pd(_mm_loadu_pd(t2_ptr.add(u2)), a7);
                let s47 = _mm_add_pd(_mm_loadu_pd(t1_ptr.add(u2)), s67);
                (pv, _mm_add_pd(_mm_loadu_pd(t0_ptr.add(u2)), s47))
            } else if is_8 {
                let pv = _mm_loadu_pd(pl_ptr.add(u2));
                let q0 = p0.add(u2);
                let q1 = p1.add(u2);
                let q2 = p2.add(u2);
                let q3 = p3.add(u2);
                let q4 = p4.add(u2);
                let q5 = p5.add(u2);
                let q6 = p6.add(u2);
                let q7 = p7.add(u2);
                let a0 = _mm_loadu_pd(q0);
                let a1 = _mm_loadu_pd(q1);
                let a2 = _mm_loadu_pd(q2);
                let a3 = _mm_loadu_pd(q3);
                let a4 = _mm_loadu_pd(q4);
                let a5 = _mm_loadu_pd(q5);
                let a6 = _mm_loadu_pd(q6);
                let a7 = _mm_loadu_pd(q7);
                _mm_storeu_pd(q0, zero);
                _mm_storeu_pd(q1, zero);
                _mm_storeu_pd(q2, zero);
                _mm_storeu_pd(q3, zero);
                _mm_storeu_pd(q4, zero);
                _mm_storeu_pd(q5, zero);
                _mm_storeu_pd(q6, zero);
                _mm_storeu_pd(q7, zero);
                let s01 = _mm_add_pd(a0, a1);
                let s23 = _mm_add_pd(a2, a3);
                let s45 = _mm_add_pd(a4, a5);
                let s67 = _mm_add_pd(a6, a7);
                let s03 = _mm_add_pd(s01, s23);
                let s47 = _mm_add_pd(s45, s67);
                (pv, _mm_add_pd(s03, s47))
            } else {
                let pv = _mm_loadu_pd(pl_ptr.add(u2));
                let mut acc_sum = zero;
                let ap_ptr = acc_ptrs.as_ptr();
                let u_abs2 = (u0 + u) * 2;
                for ai in 0..acc_ptrs.len() {
                    let qp = (*ap_ptr.add(ai)).0.add(u_abs2);
                    acc_sum = _mm_add_pd(acc_sum, _mm_loadu_pd(qp));
                    _mm_storeu_pd(qp, zero);
                }
                (pv, acc_sum)
            };
            let mut qv = _mm_sub_pd(_mm_mul_pd(_mm_loaddup_pd(nm_ptr.add(u)), pl_v), acc_sub);
            if N4 > 0 || HAS_TAIL2 {
                let pu0_512 = _mm512_broadcastsd_pd(pl_v);
                let pu1_512 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(pl_v, pl_v));
                let sls_u = sls_ptr.add(u * ks_pad);
                let mut acc_512 = zero512;
                for c in 0..n8 {
                    let sv = _mm512_loadu_pd(sls_u.add(c * 8));
                    let sv_e = _mm512_movedup_pd(sv);
                    let sv_o = _mm512_unpackhi_pd(sv, sv);
                    let pe = *ps_even_512.get_unchecked(c);
                    let po = *ps_odd_512.get_unchecked(c);
                    if c == 0 {
                        acc_512 = _mm512_fmadd_pd(sv_o, po, _mm512_mul_pd(sv_e, pe));
                    } else {
                        acc_512 = _mm512_fmadd_pd(sv_o, po, _mm512_fmadd_pd(sv_e, pe, acc_512));
                    }
                    let q0 = qs0_512.get_unchecked_mut(c);
                    *q0 = _mm512_fmadd_pd(sv, pu0_512, *q0);
                    let q1 = qs1_512.get_unchecked_mut(c);
                    *q1 = _mm512_fmadd_pd(sv, pu1_512, *q1);
                }
                let mut acc_256 = if n8 > 0 {
                    _mm256_add_pd(_mm512_castpd512_pd256(acc_512), _mm512_extractf64x4_pd::<1>(acc_512))
                } else {
                    _mm256_setzero_pd()
                };
                if has_mid4 {
                    let sv_m = _mm256_loadu_pd(sls_u.add(n8 * 8));
                    let sv_me = _mm256_movedup_pd(sv_m);
                    let sv_mo = _mm256_unpackhi_pd(sv_m, sv_m);
                    if n8 > 0 {
                        acc_256 = _mm256_fmadd_pd(sv_mo, ps_odd_mid, _mm256_fmadd_pd(sv_me, ps_even_mid, acc_256));
                    } else {
                        acc_256 = _mm256_fmadd_pd(sv_mo, ps_odd_mid, _mm256_mul_pd(sv_me, ps_even_mid));
                    }
                    qs0_mid = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu0_512), qs0_mid);
                    qs1_mid = _mm256_fmadd_pd(sv_m, _mm512_castpd512_pd256(pu1_512), qs1_mid);
                }
                let mut s_add = if N4 > 0 {
                    _mm_add_pd(_mm256_castpd256_pd128(acc_256), _mm256_extractf128_pd::<1>(acc_256))
                } else {
                    zero
                };
                if HAS_TAIL2 {
                    let sv2 = _mm_loadu_pd(sls_u.add(N4 * 4));
                    let sv2_e = _mm_movedup_pd(sv2);
                    let sv2_o = _mm_unpackhi_pd(sv2, sv2);
                    if N4 > 0 {
                        s_add = _mm_fmadd_pd(sv2_o, ps_t1_128, _mm_fmadd_pd(sv2_e, ps_t0_128, s_add));
                    } else {
                        s_add = _mm_fmadd_pd(sv2_o, ps_t1_128, _mm_mul_pd(sv2_e, ps_t0_128));
                    }
                    qs0_tail = _mm_fmadd_pd(sv2, _mm512_castpd512_pd128(pu0_512), qs0_tail);
                    qs1_tail = _mm_fmadd_pd(sv2, _mm512_castpd512_pd128(pu1_512), qs1_tail);
                }
                qv = _mm_add_pd(qv, s_add);
            }
            _mm_storeu_pd(ql_ptr.add(u2), qv);
            pq_v = _mm_fmadd_pd(pl_v, qv, pq_v);
        }
        u += 1;
    }

    // SAFETY: local aligned stack buffers for `storeu`, length 18; `ks <= 16` asserted above.
    unsafe {
        let pq256 = _mm256_add_pd(_mm512_castpd512_pd256(pq_v512), _mm512_extractf64x4_pd::<1>(pq_v512));
        pq_v = _mm_add_pd(pq_v, _mm_add_pd(_mm256_castpd256_pd128(pq256), _mm256_extractf128_pd::<1>(pq256)));
        _mm_storeu_pd(pq_out.as_mut_ptr(), pq_v);
        if N4 > 0 || HAS_TAIL2 {
            let mut q0_buf = [0.0f64; 18];
            let mut q1_buf = [0.0f64; 18];
            for c in 0..n8 {
                _mm512_storeu_pd(q0_buf.as_mut_ptr().add(c * 8), *qs0_512.get_unchecked(c));
                _mm512_storeu_pd(q1_buf.as_mut_ptr().add(c * 8), *qs1_512.get_unchecked(c));
            }
            if has_mid4 {
                _mm256_storeu_pd(q0_buf.as_mut_ptr().add(n8 * 8), qs0_mid);
                _mm256_storeu_pd(q1_buf.as_mut_ptr().add(n8 * 8), qs1_mid);
            }
            if HAS_TAIL2 {
                _mm_storeu_pd(q0_buf.as_mut_ptr().add(N4 * 4), qs0_tail);
                _mm_storeu_pd(q1_buf.as_mut_ptr().add(N4 * 4), qs1_tail);
            }
            for ai in 0..ks {
                *qs_out.get_unchecked_mut(ai * 2) = *q0_buf.get_unchecked(ai);
                *qs_out.get_unchecked_mut(ai * 2 + 1) = *q1_buf.get_unchecked(ai);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn factb_vec_upd_r2_avx512(
    u0: usize,
    u1: usize,
    x_l: *mut f64,
    r_l: *mut f64,
    z_l: *mut f64,
    rhs_l: *const f64,
    p_l: *const f64,
    q_l: *const f64,
    inv_d_l: *const f64,
    alpha: &[f64; 2],
    dots_out: &mut [f64; 12],
) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1` and AVX-512F+DQ+VL verified.
    unsafe {
        let av = _mm_loadu_pd(alpha.as_ptr());
        let av512 = _mm512_broadcast_f64x4(_mm256_set_m128d(av, av));
        let dup_idx = _mm512_set_epi64(3, 3, 2, 2, 1, 1, 0, 0);
        let dup_hi = _mm512_set_epi64(7, 7, 6, 6, 5, 5, 4, 4);
        let mut xb_512 = _mm512_setzero_pd();
        let mut xb_512_b = _mm512_setzero_pd();
        let mut xr_512 = _mm512_setzero_pd();
        let mut xr_512_b = _mm512_setzero_pd();
        let mut rz_512 = _mm512_setzero_pd();
        let mut rz_512_b = _mm512_setzero_pd();
        let mut u = u0;
        while u + 8 <= u1 {
            if u + 32 <= u1 {
                let pf_off = (u + 24) * 2;
                _mm_prefetch::<_MM_HINT_T0>(x_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(x_l.add(pf_off + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(r_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(r_l.add(pf_off + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(inv_d_l.add(u + 24).cast::<i8>());
            }
            let off0 = u * 2;
            let off1 = off0 + 8;
            let pv0 = _mm512_loadu_pd(p_l.add(off0));
            let pv1 = _mm512_loadu_pd(p_l.add(off1));
            let qv0 = _mm512_loadu_pd(q_l.add(off0));
            let qv1 = _mm512_loadu_pd(q_l.add(off1));
            let id_src = _mm512_loadu_pd(inv_d_l.add(u));
            let id0 = _mm512_permutexvar_pd(dup_idx, id_src);
            let id1 = _mm512_permutexvar_pd(dup_hi, id_src);
            let xv0 = _mm512_fmadd_pd(av512, pv0, _mm512_loadu_pd(x_l.add(off0)));
            let xv1 = _mm512_fmadd_pd(av512, pv1, _mm512_loadu_pd(x_l.add(off1)));
            let rv0 = _mm512_fnmadd_pd(av512, qv0, _mm512_loadu_pd(r_l.add(off0)));
            let rv1 = _mm512_fnmadd_pd(av512, qv1, _mm512_loadu_pd(r_l.add(off1)));
            let zv0 = _mm512_mul_pd(id0, rv0);
            let zv1 = _mm512_mul_pd(id1, rv1);
            let bv0 = _mm512_loadu_pd(rhs_l.add(off0));
            let bv1 = _mm512_loadu_pd(rhs_l.add(off1));
            _mm512_storeu_pd(x_l.add(off0), xv0);
            _mm512_storeu_pd(x_l.add(off1), xv1);
            _mm512_storeu_pd(r_l.add(off0), rv0);
            _mm512_storeu_pd(r_l.add(off1), rv1);
            _mm512_storeu_pd(z_l.add(off0), zv0);
            _mm512_storeu_pd(z_l.add(off1), zv1);
            xb_512 = _mm512_fmadd_pd(xv0, bv0, xb_512);
            xb_512_b = _mm512_fmadd_pd(xv1, bv1, xb_512_b);
            xr_512 = _mm512_fmadd_pd(xv0, rv0, xr_512);
            xr_512_b = _mm512_fmadd_pd(xv1, rv1, xr_512_b);
            rz_512 = _mm512_fmadd_pd(rv0, zv0, rz_512);
            rz_512_b = _mm512_fmadd_pd(rv1, zv1, rz_512_b);
            u += 8;
        }
        xb_512 = _mm512_add_pd(xb_512, xb_512_b);
        xr_512 = _mm512_add_pd(xr_512, xr_512_b);
        rz_512 = _mm512_add_pd(rz_512, rz_512_b);
        while u + 4 <= u1 {
            let off = u * 2;
            let pv = _mm512_loadu_pd(p_l.add(off));
            let qv = _mm512_loadu_pd(q_l.add(off));
            let xv = _mm512_fmadd_pd(av512, pv, _mm512_loadu_pd(x_l.add(off)));
            let rv = _mm512_fnmadd_pd(av512, qv, _mm512_loadu_pd(r_l.add(off)));
            let id4 = _mm512_castpd256_pd512(_mm256_loadu_pd(inv_d_l.add(u)));
            let id8 = _mm512_permutexvar_pd(dup_idx, id4);
            let zv = _mm512_mul_pd(id8, rv);
            let bv = _mm512_loadu_pd(rhs_l.add(off));
            _mm512_storeu_pd(x_l.add(off), xv);
            _mm512_storeu_pd(r_l.add(off), rv);
            _mm512_storeu_pd(z_l.add(off), zv);
            xb_512 = _mm512_fmadd_pd(xv, bv, xb_512);
            xr_512 = _mm512_fmadd_pd(xv, rv, xr_512);
            rz_512 = _mm512_fmadd_pd(rv, zv, rz_512);
            u += 4;
        }
        let fold512 = |v: __m512d| -> __m128d {
            let a = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd::<1>(v));
            _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd::<1>(a))
        };
        let mut xb_v = fold512(xb_512);
        let mut xr_v = fold512(xr_512);
        let mut rz_v = fold512(rz_512);
        while u < u1 {
            let off = u * 2;
            let pv = _mm_loadu_pd(p_l.add(off));
            let qv = _mm_loadu_pd(q_l.add(off));
            let xv = _mm_fmadd_pd(av, pv, _mm_loadu_pd(x_l.add(off)));
            let rv = _mm_fnmadd_pd(av, qv, _mm_loadu_pd(r_l.add(off)));
            let zv = _mm_mul_pd(_mm_set1_pd(*inv_d_l.add(u)), rv);
            let bv = _mm_loadu_pd(rhs_l.add(off));
            _mm_storeu_pd(x_l.add(off), xv);
            _mm_storeu_pd(r_l.add(off), rv);
            _mm_storeu_pd(z_l.add(off), zv);
            xb_v = _mm_fmadd_pd(xv, bv, xb_v);
            xr_v = _mm_fmadd_pd(xv, rv, xr_v);
            rz_v = _mm_fmadd_pd(rv, zv, rz_v);
            u += 1;
        }
        _mm_storeu_pd(dots_out.as_mut_ptr(), xb_v);
        _mm_storeu_pd(dots_out.as_mut_ptr().add(4), xr_v);
        _mm_storeu_pd(dots_out.as_mut_ptr().add(8), rz_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_update_p_r2_avx512(u0: usize, u1: usize, p_l: *mut f64, z_l: *const f64, beta: &[f64; 2]) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1` and AVX-512F+DQ+VL verified.
    unsafe {
        let bv = _mm_loadu_pd(beta.as_ptr());
        let bv512 = _mm512_broadcast_f64x4(_mm256_set_m128d(bv, bv));
        let mut u = u0;
        while u + 4 <= u1 {
            let off = u * 2;
            let zv = _mm512_loadu_pd(z_l.add(off));
            let pv = _mm512_loadu_pd(p_l.add(off));
            _mm512_storeu_pd(p_l.add(off), _mm512_fmadd_pd(bv512, pv, zv));
            u += 4;
        }
        while u < u1 {
            let off = u * 2;
            let zv = _mm_loadu_pd(z_l.add(off));
            let pv = _mm_loadu_pd(p_l.add(off));
            _mm_storeu_pd(p_l.add(off), _mm_fmadd_pd(bv, pv, zv));
            u += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn factb_update_p_and_pack_pa_r2_avx512(u0: usize, u1: usize, p_l: *mut f64, z_l: *const f64, beta: &[f64; 2], pa: *mut f64) {
    use std::arch::x86_64::*;
    // SAFETY: caller ensures valid pointers for `u in u0..u1`, `pa` covers `(u1 * 4)`, and AVX-512F+DQ+VL verified.
    unsafe {
        let bv = _mm_loadu_pd(beta.as_ptr());
        let bv512 = _mm512_broadcast_f64x4(_mm256_set_m128d(bv, bv));
        let mut u = u0;
        // Zero-extended 256-bit stores avoid microcoded `vexpandpd` from `_mm512_permutex2var_pd`.
        while u + 8 <= u1 {
            if u + 40 <= u1 {
                let pf_off = (u + 32) * 2;
                let pf_pa = pa.add((u + 32) * 4);
                _mm_prefetch::<_MM_HINT_T0>(p_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(p_l.add(pf_off + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(z_l.add(pf_off + 8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(8).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(16).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(pf_pa.add(24).cast::<i8>());
            }
            let off0 = u * 2;
            let off1 = off0 + 8;
            let new_p0 = _mm512_fmadd_pd(bv512, _mm512_loadu_pd(p_l.add(off0)), _mm512_loadu_pd(z_l.add(off0)));
            let new_p1 = _mm512_fmadd_pd(bv512, _mm512_loadu_pd(p_l.add(off1)), _mm512_loadu_pd(z_l.add(off1)));
            _mm512_storeu_pd(p_l.add(off0), new_p0);
            _mm512_storeu_pd(p_l.add(off1), new_p1);
            let pa_u = pa.add(u * 4);
            _mm256_storeu_pd(pa_u, _mm256_zextpd128_pd256(_mm512_castpd512_pd128(new_p0)));
            _mm256_storeu_pd(pa_u.add(4), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(new_p0)));
            _mm256_storeu_pd(pa_u.add(8), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(new_p0)));
            _mm256_storeu_pd(pa_u.add(12), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(new_p0)));
            _mm256_storeu_pd(pa_u.add(16), _mm256_zextpd128_pd256(_mm512_castpd512_pd128(new_p1)));
            _mm256_storeu_pd(pa_u.add(20), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(new_p1)));
            _mm256_storeu_pd(pa_u.add(24), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(new_p1)));
            _mm256_storeu_pd(pa_u.add(28), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(new_p1)));
            u += 8;
        }
        while u + 4 <= u1 {
            let off = u * 2;
            let new_p = _mm512_fmadd_pd(bv512, _mm512_loadu_pd(p_l.add(off)), _mm512_loadu_pd(z_l.add(off)));
            _mm512_storeu_pd(p_l.add(off), new_p);
            let pa_u = pa.add(u * 4);
            _mm256_storeu_pd(pa_u, _mm256_zextpd128_pd256(_mm512_castpd512_pd128(new_p)));
            _mm256_storeu_pd(pa_u.add(4), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<1>(new_p)));
            _mm256_storeu_pd(pa_u.add(8), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<2>(new_p)));
            _mm256_storeu_pd(pa_u.add(12), _mm256_zextpd128_pd256(_mm512_extractf64x2_pd::<3>(new_p)));
            u += 4;
        }
        let z2 = _mm_setzero_pd();
        while u < u1 {
            let off = u * 2;
            let new_p = _mm_fmadd_pd(bv, _mm_loadu_pd(p_l.add(off)), _mm_loadu_pd(z_l.add(off)));
            _mm_storeu_pd(p_l.add(off), new_p);
            let pa_u = pa.add(u * 4);
            _mm_storeu_pd(pa_u, new_p);
            _mm_storeu_pd(pa_u.add(2), z2);
            u += 1;
        }
    }
}

#[inline(always)]
fn factb_thread_slice(start: usize, end: usize, tid: usize, nt: usize) -> std::ops::Range<usize> {
    let count = end - start;
    (start + (tid * count) / nt)..(start + ((tid + 1) * count) / nt)
}

#[repr(align(64))]
struct FactBShared {
    alpha: [f64; 4],
    beta: [f64; 4],
    done: [bool; 4],
    rho: [f64; 4],
    xb_s: [f64; 4],
    xr_s: [f64; 4],
    rz_s: [f64; 4],
    iters: [usize; 4],
    ring: [[f64; WINDOW]; 4],
    init_done: bool,
    hit_max: bool,
    all_done: AtomicBool,
    stop_wave: AtomicBool,
}

#[allow(clippy::too_many_arguments)]
fn solve_factb_with_r<const R: usize>(
    ks: usize,
    ks_pad: usize,
    nl_keep: usize,
    m_keep: usize,
    n_segs_b: usize,
    s_ss_keep: Vec<f64>,
    s_ls_pad: Vec<f64>,
    n_mover_l: Vec<f64>,
    inv_diag: Vec<f64>,
    b_off: Vec<u32>,
    b_entries: Vec<u32>,
    b_inv_k: Vec<f64>,
    rhs_keep: &[f64],
    ss1: &[f64],
    ss0: &[f64],
    spec: &Spec,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<(usize, Vec<f64>)>, RfError> {
    let dense_s = if ks > 0 {
        let red = vec![false; ks];
        Some(Dense::factor(&s_ss_keep, ks, &red, pool)?)
    } else {
        None
    };

    let mut x = par::take_f64_zeroed(m_keep * R, pool)?;
    if nl_keep == 0 {
        if let Some(d) = &dense_s {
            d.apply(rhs_keep, &mut x, ks, R, pool);
        }
        let mut r_fin = vec![0.0f64; ks * R];
        for ai in 0..ks {
            for j in 0..R {
                let mut ax = 0.0f64;
                for bi in 0..ks {
                    ax += s_ss_keep[ai * ks + bi] * x[bi * R + j];
                }
                r_fin[ai * R + j] = rhs_keep[ai * R + j] - ax;
            }
        }
        let q = cg::sym_quad_cols(&x, rhs_keep, Some(&r_fin), R, R, m_keep, pool);
        par::recycle_f64(x);
        par::recycle_f64(s_ls_pad);
        par::recycle_f64(n_mover_l);
        par::recycle_f64(inv_diag);
        par::recycle_u32(b_off);
        par::recycle_u32(b_entries);
        par::recycle_f64(b_inv_k);
        return Ok(Some((1, q)));
    }

    const FACTB_K: usize = 8;
    const FACTB_WAVE: usize = 32;
    let k_chunks: usize = if nl_keep >= 256 && n_segs_b >= 1_024 { FACTB_K } else { 1 };
    let row_blk: usize = if nl_keep >= 8_192 { 1_024 } else { nl_keep.div_ceil(FACTB_K).max(64) };
    let n_rb = nl_keep.div_ceil(row_blk);
    let maxiter = spec.maxiter.min(200);
    let tol2 = spec.tol * spec.tol;
    let chunk_s: Vec<(usize, usize)> = (0..k_chunks)
        .map(|k| ((k * n_segs_b) / k_chunks, ((k + 1) * n_segs_b) / k_chunks))
        .collect();

    let mut floor = [0.0f64; R];
    let mut ss1_arr = [0.0f64; R];
    for j in 0..R {
        floor[j] = 1e-26 * ss0[j];
        ss1_arr[j] = ss1[j];
    }

    let nt = if k_chunks > 1 && pool.threads() > 1 {
        pool.threads().min(k_chunks).min(n_rb.max(1)).max(1)
    } else {
        1
    };

    #[cfg(target_arch = "x86_64")]
    let use_avx512_r2 = R == 2 && par::has_avx512();
    let use_avx2_r2 = R == 2 && par::has_avx2_fma();
    #[cfg(target_arch = "x86_64")]
    let chunk_buckets: Option<Vec<FactBChunkBuckets>> = if use_avx2_r2 && k_chunks == 8 {
        if nt > 1 {
            Some(par::par_map_strided(pool, chunk_s.len(), |ci| {
                let (s0, s1) = chunk_s[ci];
                build_factb_chunk_bucket(s0, s1, &b_off, &b_entries, &b_inv_k)
            }))
        } else {
            Some(
                chunk_s
                    .iter()
                    .map(|&(s0, s1)| build_factb_chunk_bucket(s0, s1, &b_off, &b_entries, &b_inv_k))
                    .collect(),
            )
        }
    } else {
        None
    };
    #[cfg(target_arch = "x86_64")]
    let use_pa_tree = nt == 1 && chunk_buckets.is_some();
    #[cfg(not(target_arch = "x86_64"))]
    let use_pa_tree = false;

    let r_u = par::take_f64_uninit(m_keep * R)?;
    let z_u = par::take_f64_uninit(m_keep * R)?;
    let p_u = par::take_f64_uninit(m_keep * R)?;
    let q_u = par::take_f64_uninit(m_keep * R)?;
    let mut acc_bufs: Vec<Vec<f64>> = if use_pa_tree {
        Vec::new()
    } else {
        let mut ab = Vec::with_capacity(k_chunks);
        for _ in 0..k_chunks {
            ab.push(par::take_f64_zeroed(nl_keep * R, pool)?);
        }
        ab
    };
    let mut pa_vec = if use_pa_tree {
        Some(par::take_f64_zeroed(nl_keep * 4 + 8, pool)?)
    } else {
        None
    };
    let mut t0_vec = if use_pa_tree {
        Some(par::take_f64_zeroed(nl_keep * 2 + 8, pool)?)
    } else {
        None
    };
    let mut t1_vec = if use_pa_tree {
        Some(par::take_f64_zeroed(nl_keep * 2 + 8, pool)?)
    } else {
        None
    };
    let mut t2_vec = if use_pa_tree {
        Some(par::take_f64_zeroed(nl_keep * 2 + 8, pool)?)
    } else {
        None
    };
    // SAFETY: `r` initialized below; `x` zeroed above; `z, p, q` initialized before reads.
    let mut r_vec = unsafe { par::assume_init(r_u) };
    r_vec[..m_keep * R].copy_from_slice(&rhs_keep[..m_keep * R]);
    let mut z_vec = unsafe { par::assume_init(z_u) };
    let mut p_vec = unsafe { par::assume_init(p_u) };
    let mut q_vec = unsafe { par::assume_init(q_u) };

    let mut blk_qs = vec![[0.0f64; 64]; n_rb];
    let mut blk_pq = vec![[0.0f64; 4]; n_rb];
    let mut blk_dots = vec![[0.0f64; 12]; n_rb];

    #[cfg(target_arch = "x86_64")]
    let (n4_ks, has_tail2_ks) = {
        debug_assert!(ks <= 16);
        (ks_pad / 4, (ks_pad & 2) != 0)
    };
    let inv_diag_s = &inv_diag[ks..];

    let mut shared = FactBShared {
        alpha: [0.0; 4],
        beta: [0.0; 4],
        done: [false; 4],
        rho: [0.0; 4],
        xb_s: [0.0; 4],
        xr_s: [0.0; 4],
        rz_s: [0.0; 4],
        iters: [0; 4],
        ring: [[0.0; WINDOW]; 4],
        init_done: false,
        hit_max: false,
        all_done: AtomicBool::new(false),
        stop_wave: AtomicBool::new(false),
    };

    let x_p = SyncMutF64Ptr(x.as_mut_ptr());
    let r_p = SyncMutF64Ptr(r_vec.as_mut_ptr());
    let z_p = SyncMutF64Ptr(z_vec.as_mut_ptr());
    let p_p = SyncMutF64Ptr(p_vec.as_mut_ptr());
    let q_p = SyncMutF64Ptr(q_vec.as_mut_ptr());
    let acc_mut_ptrs: Vec<SyncMutF64Ptr> = acc_bufs.iter_mut().map(|v| SyncMutF64Ptr(v.as_mut_ptr())).collect();
    let align64 = |v: Option<&mut [f64]>| -> *mut f64 {
        v.map_or(std::ptr::null_mut(), |v| {
            let p = v.as_mut_ptr();
            let rem = (p as usize) & 63;
            let off = if rem == 0 { 0 } else { (64 - rem) / std::mem::size_of::<f64>() };
            // SAFETY: non-null `pa_vec`/`t*_vec` allocate `+ 8` f64 padding and `f64` pointers are 8B-aligned.
            unsafe { p.add(off) }
        })
    };
    let pa_p = SyncMutF64Ptr(align64(pa_vec.as_deref_mut()));
    let t0_p = SyncMutF64Ptr(align64(t0_vec.as_deref_mut()));
    let t1_p = SyncMutF64Ptr(align64(t1_vec.as_deref_mut()));
    let t2_p = SyncMutF64Ptr(align64(t2_vec.as_deref_mut()));
    let blk_qs_ptr = blk_qs.as_mut_ptr() as usize;
    let blk_pq_ptr = blk_pq.as_mut_ptr() as usize;
    let blk_dots_ptr = blk_dots.as_mut_ptr() as usize;

    let run_wave = |tid: usize, wave_len: usize, bar: Option<&SpinBarrier>, sh_raw: *mut FactBShared, use_pa: bool| {
        let _ = (&x_p, &r_p, &z_p, &p_p, &q_p, &acc_mut_ptrs, &pa_p, &t0_p, &t1_p, &t2_p);
        let x_mut = x_p.0;
        let r_mut = r_p.0;
        let z_mut = z_p.0;
        let p_mut = p_p.0;
        let q_mut = q_p.0;
        let blk_qs_m = blk_qs_ptr as *mut [f64; 64];
        let blk_pq_m = blk_pq_ptr as *mut [f64; 4];
        let blk_dots_m = blk_dots_ptr as *mut [f64; 12];
        let x_l = unsafe { x_mut.add(ks * R) };
        let r_l = unsafe { r_mut.add(ks * R) };
        let z_l = unsafe { z_mut.add(ks * R) };
        let p_l = unsafe { p_mut.add(ks * R) };
        let q_l = unsafe { q_mut.add(ks * R) };
        let rhs_l = unsafe { rhs_keep.as_ptr().add(ks * R) };
        let p_l_sl = unsafe { std::slice::from_raw_parts(p_l, nl_keep * R) };
        let p_s_sl = unsafe { std::slice::from_raw_parts(p_mut, ks * R) };

        if !unsafe { (&*sh_raw).init_done } {
            for rb in factb_thread_slice(0, n_rb, tid, nt) {
                let u0 = rb * row_blk;
                let u1 = (u0 + row_blk).min(nl_keep);
                let mut rz_loc = [0.0f64; 4];
                unsafe {
                    for u in u0..u1 {
                        let d = *inv_diag_s.get_unchecked(u);
                        let off = u * R;
                        for j in 0..R {
                            let rv = *r_l.add(off + j);
                            let zv = d * rv;
                            *z_l.add(off + j) = zv;
                            *p_l.add(off + j) = zv;
                            rz_loc[j] += rv * zv;
                        }
                    }
                    let dst = (*blk_dots_m.add(rb)).as_mut_ptr().add(8);
                    for j in 0..R {
                        *dst.add(j) = rz_loc[j];
                    }
                }
            }
            if tid == 0 {
                let sh = unsafe { &mut *sh_raw };
                if let Some(d) = &dense_s {
                    let rs_sl = unsafe { std::slice::from_raw_parts(r_mut, ks * R) };
                    let zs_sl = unsafe { std::slice::from_raw_parts_mut(z_mut, ks * R) };
                    d.apply(rs_sl, zs_sl, ks, R, &Pool::serial());
                    for ai in 0..ks * R {
                        unsafe { *p_mut.add(ai) = *z_mut.add(ai) };
                    }
                    let mut rz_s = [0.0f64; 4];
                    for ai in 0..ks {
                        for j in 0..R {
                            unsafe { rz_s[j] += *r_mut.add(ai * R + j) * *z_mut.add(ai * R + j) };
                        }
                    }
                    sh.rz_s = rz_s;
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
            if tid == 0 {
                let sh = unsafe { &mut *sh_raw };
                let mut rho = sh.rz_s;
                for rb in 0..n_rb {
                    let dp = unsafe { (*blk_dots_m.add(rb)).as_ptr().add(8) };
                    for j in 0..R {
                        rho[j] += unsafe { *dp.add(j) };
                    }
                }
                sh.rho = rho;
                let mut all_done = true;
                for j in 0..R {
                    if rho[j] <= floor[j] || !(rho[j] > 0.0) || !rho[j].is_finite() {
                        sh.done[j] = true;
                    } else {
                        all_done = false;
                    }
                }
                sh.init_done = true;
                if all_done {
                    sh.all_done.store(true, Ordering::Release);
                    sh.stop_wave.store(true, Ordering::Release);
                } else if sh.done[..R].iter().any(|&d| d) && ks > 0 {
                    for ai in 0..ks {
                        for j in 0..R {
                            if sh.done[j] {
                                unsafe { *p_mut.add(ai * R + j) = 0.0 };
                            }
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
            let sh = unsafe { &*sh_raw };
            if sh.all_done.load(Ordering::Acquire) {
                return;
            }
            if sh.done[..R].iter().any(|&d| d) {
                for rb in factb_thread_slice(0, n_rb, tid, nt) {
                    let u0 = rb * row_blk;
                    let u1 = (u0 + row_blk).min(nl_keep);
                    for u in u0..u1 {
                        for j in 0..R {
                            if sh.done[j] {
                                unsafe { *p_l.add(u * R + j) = 0.0 };
                            }
                        }
                    }
                }
                if nt > 1 {
                    bar.expect("bar").wait();
                }
            }
            #[cfg(target_arch = "x86_64")]
            if use_pa && tid == 0 {
                // SAFETY: `use_pa` verifies `nt == 1`, `R == 2`, valid `pa_p`, and AVX2/AVX-512 support.
                unsafe {
                    let pa_sl = std::slice::from_raw_parts_mut(pa_p.0, nl_keep * 4);
                    if use_avx512_r2 {
                        factb_pack_pa_r2_avx512(nl_keep, p_l_sl, pa_sl);
                    } else {
                        factb_pack_pa_r2_avx2(nl_keep, p_l_sl, pa_sl);
                    }
                }
            }
        }

        for step_idx in 0..wave_len {
            // 1. Fused 1-pass B gather + B^T scatter.
            #[cfg(target_arch = "x86_64")]
            if use_pa {
                // SAFETY: `use_pa` ensures `nt == 1`, AVX2+FMA verified, `k_chunks == 8`, valid buffers `pa/t0/t1/t2`, `chunk_buckets.is_some()`.
                unsafe {
                    let cbs = chunk_buckets.as_ref().expect("checked");
                    let pa_sl = std::slice::from_raw_parts_mut(pa_p.0, nl_keep * 4);
                    let t0_sl = std::slice::from_raw_parts_mut(t0_p.0, nl_keep * 2);
                    let t1_sl = std::slice::from_raw_parts_mut(t1_p.0, nl_keep * 2);
                    let t2_sl = std::slice::from_raw_parts_mut(t2_p.0, nl_keep * 2);
                    match (use_avx512_r2, nl_keep >= 32_768) {
                        (true, true) => factb_pa_step_r2::<true, true>(cbs, nl_keep, pa_sl, t0_sl, t1_sl, t2_sl),
                        (true, false) => factb_pa_step_r2::<true, false>(cbs, nl_keep, pa_sl, t0_sl, t1_sl, t2_sl),
                        (false, true) => factb_pa_step_r2::<false, true>(cbs, nl_keep, pa_sl, t0_sl, t1_sl, t2_sl),
                        (false, false) => factb_pa_step_r2::<false, false>(cbs, nl_keep, pa_sl, t0_sl, t1_sl, t2_sl),
                    }
                }
            } else {
                for k in factb_thread_slice(0, k_chunks, tid, nt) {
                    let acc_out = unsafe { std::slice::from_raw_parts_mut(acc_mut_ptrs[k].0, nl_keep * R) };
                    if use_avx2_r2 {
                        if let Some(ref cbs) = chunk_buckets {
                            // SAFETY: `use_avx2_r2` checks AVX2+FMA, `R == 2`, `k` uniquely owned by `tid`, `cbs.len() == k_chunks == 8`.
                            unsafe {
                                match (use_avx512_r2, nl_keep >= 16_384) {
                                    (true, true) => factb_run_chunk_sep_r2_avx512::<true>(&cbs[k], p_l_sl, acc_out),
                                    (true, false) => factb_run_chunk_sep_r2_avx512::<false>(&cbs[k], p_l_sl, acc_out),
                                    (false, true) => factb_run_chunk_sep_r2_avx2::<true>(&cbs[k], p_l_sl, acc_out),
                                    (false, false) => factb_run_chunk_sep_r2_avx2::<false>(&cbs[k], p_l_sl, acc_out),
                                }
                            }
                            continue;
                        }
                        let (s0, s1) = chunk_s[k];
                        // SAFETY: `use_avx2_r2` checks `has_avx2_fma()` and `R == 2`, `k` is uniquely owned by `tid`, and `b_entries` has 16 trailing zero sentinels.
                        unsafe { factb_onepass_r2_avx2(s0, s1, &b_off, &b_entries, &b_inv_k, p_l_sl, acc_out) };
                        continue;
                    }
                    let (s0, s1) = chunk_s[k];
                    for s in s0..s1 {
                        let e0 = b_off[s] as usize;
                        let e1 = b_off[s + 1] as usize;
                        let mut acc = [0.0f64; R];
                        for &e in &b_entries[e0..e1] {
                            let u = (e >> 4) as usize;
                            let m = FACTB_M_LUT[(e & 0xF) as usize];
                            for j in 0..R {
                                acc[j] += m * p_l_sl[u * R + j];
                            }
                        }
                        let ik = b_inv_k[s];
                        let mut tv = [0.0f64; R];
                        for j in 0..R {
                            tv[j] = acc[j] * ik;
                        }
                        for &e in &b_entries[e0..e1] {
                            let u = (e >> 4) as usize;
                            let m = FACTB_M_LUT[(e & 0xF) as usize];
                            for j in 0..R {
                                acc_out[u * R + j] += m * tv[j];
                            }
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = use_pa;
                let _ = use_avx2_r2;
                for k in factb_thread_slice(0, k_chunks, tid, nt) {
                    let (s0, s1) = chunk_s[k];
                    let acc_out = unsafe { std::slice::from_raw_parts_mut(acc_mut_ptrs[k].0, nl_keep * R) };
                    for s in s0..s1 {
                        let e0 = b_off[s] as usize;
                        let e1 = b_off[s + 1] as usize;
                        let mut acc = [0.0f64; R];
                        for &e in &b_entries[e0..e1] {
                            let u = (e >> 4) as usize;
                            let m = FACTB_M_LUT[(e & 0xF) as usize];
                            for j in 0..R {
                                acc[j] += m * p_l_sl[u * R + j];
                            }
                        }
                        let ik = b_inv_k[s];
                        let mut tv = [0.0f64; R];
                        for j in 0..R {
                            tv[j] = acc[j] * ik;
                        }
                        for &e in &b_entries[e0..e1] {
                            let u = (e >> 4) as usize;
                            let m = FACTB_M_LUT[(e & 0xF) as usize];
                            for j in 0..R {
                                acc_out[u * R + j] += m * tv[j];
                            }
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 2. Finalize q_l = n_mover * p_l - sum_k acc_bufs[k] + S_ls * p_s, zeroing `acc_bufs` on read, plus blk_qs & blk_pq.
            for rb in factb_thread_slice(0, n_rb, tid, nt) {
                let u0 = rb * row_blk;
                let u1 = (u0 + row_blk).min(nl_keep);
                let q_chunk = unsafe { std::slice::from_raw_parts_mut(q_l.add(u0 * R), (u1 - u0) * R) };
                let qs_blk = unsafe { &mut *blk_qs_m.add(rb) };
                let pq_blk = unsafe { &mut *blk_pq_m.add(rb) };
                #[cfg(target_arch = "x86_64")]
                if use_pa {
                    *qs_blk = [0.0; 64];
                    *pq_blk = [0.0; 4];
                    // SAFETY: `use_pa` checks `nt == 1`, `has_avx2_fma()`, `R == 2`, `ks <= 16`, and valid `pa/t0/t1/t2`.
                    unsafe {
                        let pa_sl = std::slice::from_raw_parts(pa_p.0, nl_keep * 4);
                        let t0_sl = std::slice::from_raw_parts(t0_p.0, nl_keep * 2);
                        let t1_sl = std::slice::from_raw_parts(t1_p.0, nl_keep * 2);
                        let t2_sl = std::slice::from_raw_parts(t2_p.0, nl_keep * 2);
                        if use_avx512_r2 {
                            match (n4_ks, has_tail2_ks) {
                                (0, false) => factb_finalize_q_pa_r2_avx512::<0, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (0, true) => factb_finalize_q_pa_r2_avx512::<0, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, false) => factb_finalize_q_pa_r2_avx512::<1, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, true) => factb_finalize_q_pa_r2_avx512::<1, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, false) => factb_finalize_q_pa_r2_avx512::<2, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, true) => factb_finalize_q_pa_r2_avx512::<2, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, false) => factb_finalize_q_pa_r2_avx512::<3, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, true) => factb_finalize_q_pa_r2_avx512::<3, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                _ => factb_finalize_q_pa_r2_avx512::<4, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                            }
                        } else {
                            match (n4_ks, has_tail2_ks) {
                                (0, false) => factb_finalize_q_pa_r2_avx2::<0, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (0, true) => factb_finalize_q_pa_r2_avx2::<0, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, false) => factb_finalize_q_pa_r2_avx2::<1, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, true) => factb_finalize_q_pa_r2_avx2::<1, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, false) => factb_finalize_q_pa_r2_avx2::<2, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, true) => factb_finalize_q_pa_r2_avx2::<2, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, false) => factb_finalize_q_pa_r2_avx2::<3, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, true) => factb_finalize_q_pa_r2_avx2::<3, true>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                _ => factb_finalize_q_pa_r2_avx2::<4, false>(u0, u1, ks, ks_pad, &n_mover_l, t0_sl, t1_sl, t2_sl, pa_sl, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                            }
                        }
                    }
                    continue;
                } else if use_avx2_r2 {
                    *qs_blk = [0.0; 64];
                    *pq_blk = [0.0; 4];
                    // SAFETY: `use_avx2_r2` checks `has_avx2_fma()`, `R == 2`, `ks <= 16`.
                    unsafe {
                        if use_avx512_r2 {
                            match (n4_ks, has_tail2_ks) {
                                (0, false) => factb_finalize_q_r2_avx512::<0, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (0, true) => factb_finalize_q_r2_avx512::<0, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, false) => factb_finalize_q_r2_avx512::<1, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, true) => factb_finalize_q_r2_avx512::<1, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, false) => factb_finalize_q_r2_avx512::<2, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, true) => factb_finalize_q_r2_avx512::<2, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, false) => factb_finalize_q_r2_avx512::<3, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, true) => factb_finalize_q_r2_avx512::<3, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                _ => factb_finalize_q_r2_avx512::<4, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                            }
                        } else {
                            match (n4_ks, has_tail2_ks) {
                                (0, false) => factb_finalize_q_r2_avx2::<0, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (0, true) => factb_finalize_q_r2_avx2::<0, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, false) => factb_finalize_q_r2_avx2::<1, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (1, true) => factb_finalize_q_r2_avx2::<1, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, false) => factb_finalize_q_r2_avx2::<2, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (2, true) => factb_finalize_q_r2_avx2::<2, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, false) => factb_finalize_q_r2_avx2::<3, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                (3, true) => factb_finalize_q_r2_avx2::<3, true>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                                _ => factb_finalize_q_r2_avx2::<4, false>(u0, u1, ks, ks_pad, &n_mover_l, &acc_mut_ptrs, &s_ls_pad, p_s_sl, p_l_sl, q_chunk, qs_blk, pq_blk),
                            }
                        }
                    }
                    continue;
                }
                *qs_blk = [0.0; 64];
                *pq_blk = [0.0; 4];
                for u in u0..u1 {
                    let nm = n_mover_l[u];
                    let mut qv = [0.0f64; R];
                    for j in 0..R {
                        qv[j] = nm * p_l_sl[u * R + j];
                    }
                    if k_chunks == 8 {
                        for j in 0..R {
                            let off = u * R + j;
                            // SAFETY: `k_chunks == 8` verifies 8 distinct `acc_mut_ptrs` and disjoint `u in u0..u1`.
                            unsafe {
                                let p0 = acc_mut_ptrs.get_unchecked(0).0.add(off);
                                let p1 = acc_mut_ptrs.get_unchecked(1).0.add(off);
                                let p2 = acc_mut_ptrs.get_unchecked(2).0.add(off);
                                let p3 = acc_mut_ptrs.get_unchecked(3).0.add(off);
                                let p4 = acc_mut_ptrs.get_unchecked(4).0.add(off);
                                let p5 = acc_mut_ptrs.get_unchecked(5).0.add(off);
                                let p6 = acc_mut_ptrs.get_unchecked(6).0.add(off);
                                let p7 = acc_mut_ptrs.get_unchecked(7).0.add(off);
                                let s01 = *p0 + *p1;
                                let s23 = *p2 + *p3;
                                let s45 = *p4 + *p5;
                                let s67 = *p6 + *p7;
                                *p0 = 0.0;
                                *p1 = 0.0;
                                *p2 = 0.0;
                                *p3 = 0.0;
                                *p4 = 0.0;
                                *p5 = 0.0;
                                *p6 = 0.0;
                                *p7 = 0.0;
                                qv[j] -= (s01 + s23) + (s45 + s67);
                            }
                        }
                    } else {
                        for j in 0..R {
                            let off = u * R + j;
                            let mut s = 0.0;
                            for ap in &acc_mut_ptrs {
                                // SAFETY: disjoint `u in u0..u1`.
                                unsafe {
                                    let p = ap.0.add(off);
                                    s += *p;
                                    *p = 0.0;
                                }
                            }
                            qv[j] -= s;
                        }
                    }
                    if ks > 0 {
                        let sls_u = &s_ls_pad[u * ks_pad..u * ks_pad + ks];
                        for ai in 0..ks {
                            let s_val = sls_u[ai];
                            for j in 0..R {
                                qv[j] += s_val * p_s_sl[ai * R + j];
                                qs_blk[ai * R + j] += s_val * p_l_sl[u * R + j];
                            }
                        }
                    }
                    let loc = u - u0;
                    for j in 0..R {
                        q_chunk[loc * R + j] = qv[j];
                        pq_blk[j] += p_l_sl[u * R + j] * qv[j];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 3. Tid 0: reduce q_s & pq, compute alpha, update small (x_s, r_s, z_s) + dots.
            if tid == 0 {
                let sh = unsafe { &mut *sh_raw };
                let mut pq = [0.0f64; 4];
                for rb in 0..n_rb {
                    let pb = unsafe { &*blk_pq_m.add(rb) };
                    for j in 0..R {
                        pq[j] += pb[j];
                    }
                }
                if ks > 0 {
                    for ai in 0..ks {
                        let mut row = [0.0f64; R];
                        for bi in 0..ks {
                            let s = s_ss_keep[ai * ks + bi];
                            for j in 0..R {
                                row[j] += s * unsafe { *p_mut.add(bi * R + j) };
                            }
                        }
                        for j in 0..R {
                            unsafe { *q_mut.add(ai * R + j) = row[j] };
                        }
                    }
                    for rb in 0..n_rb {
                        let qb = unsafe { &*blk_qs_m.add(rb) };
                        for i in 0..ks * R {
                            unsafe { *q_mut.add(i) += qb[i] };
                        }
                    }
                    for ai in 0..ks {
                        for j in 0..R {
                            let off = ai * R + j;
                            pq[j] += unsafe { *p_mut.add(off) * *q_mut.add(off) };
                        }
                    }
                }
                let mut alpha = [0.0f64; 4];
                for j in 0..R {
                    if sh.done[j] || sh.hit_max {
                        alpha[j] = 0.0;
                    } else if !(pq[j] > 0.0) || !pq[j].is_finite() {
                        sh.done[j] = true;
                        alpha[j] = 0.0;
                    } else if sh.iters[j] >= maxiter {
                        sh.hit_max = true;
                        alpha[j] = 0.0;
                    } else {
                        alpha[j] = sh.rho[j] / pq[j];
                    }
                }
                sh.alpha = alpha;

                if ks > 0 {
                    let mut xbs = [0.0f64; 4];
                    let mut xrs = [0.0f64; 4];
                    let mut rzs = [0.0f64; 4];
                    for ai in 0..ks {
                        for j in 0..R {
                            let off = ai * R + j;
                            unsafe {
                                let xv = *x_mut.add(off) + alpha[j] * *p_mut.add(off);
                                let rv = *r_mut.add(off) - alpha[j] * *q_mut.add(off);
                                *x_mut.add(off) = xv;
                                *r_mut.add(off) = rv;
                                xbs[j] += xv * rhs_keep[off];
                                xrs[j] += xv * rv;
                            }
                        }
                    }
                    if let Some(d) = &dense_s {
                        let rs_sl = unsafe { std::slice::from_raw_parts(r_mut, ks * R) };
                        let zs_sl = unsafe { std::slice::from_raw_parts_mut(z_mut, ks * R) };
                        d.apply(rs_sl, zs_sl, ks, R, &Pool::serial());
                        for ai in 0..ks {
                            for j in 0..R {
                                let off = ai * R + j;
                                rzs[j] += unsafe { *r_mut.add(off) * *z_mut.add(off) };
                            }
                        }
                    }
                    sh.xb_s = xbs;
                    sh.xr_s = xrs;
                    sh.rz_s = rzs;
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 4. Fused large vector update (x, r), Jacobi precond (z), and (xb, xr, rz_new).
            let alpha = unsafe { (*sh_raw).alpha };
            for rb in factb_thread_slice(0, n_rb, tid, nt) {
                let u0 = rb * row_blk;
                let u1 = (u0 + row_blk).min(nl_keep);
                let dots = unsafe { &mut *blk_dots_m.add(rb) };
                #[cfg(target_arch = "x86_64")]
                if use_avx512_r2 {
                    let a2 = [alpha[0], alpha[1]];
                    *dots = [0.0; 12];
                    // SAFETY: `use_avx512_r2` checks `has_avx512()` and `R == 2`.
                    unsafe {
                        factb_vec_upd_r2_avx512(u0, u1, x_l, r_l, z_l, rhs_l, p_l, q_l, inv_diag_s.as_ptr(), &a2, dots);
                    }
                    continue;
                } else if use_avx2_r2 {
                    let a2 = [alpha[0], alpha[1]];
                    *dots = [0.0; 12];
                    // SAFETY: `use_avx2_r2` checks `has_avx2_fma()` and `R == 2`.
                    unsafe {
                        factb_vec_upd_r2_avx2(u0, u1, x_l, r_l, z_l, rhs_l, p_l, q_l, inv_diag_s.as_ptr(), &a2, dots);
                    }
                    continue;
                }
                let mut d_arr = [0.0f64; 12];
                for u in u0..u1 {
                    let invd = inv_diag_s[u];
                    let off = u * R;
                    for j in 0..R {
                        unsafe {
                            let xv = *x_l.add(off + j) + alpha[j] * *p_l.add(off + j);
                            let rv = *r_l.add(off + j) - alpha[j] * *q_l.add(off + j);
                            let zv = invd * rv;
                            *x_l.add(off + j) = xv;
                            *r_l.add(off + j) = rv;
                            *z_l.add(off + j) = zv;
                            d_arr[j] += xv * *rhs_l.add(off + j);
                            d_arr[4 + j] += xv * rv;
                            d_arr[8 + j] += rv * zv;
                        }
                    }
                }
                *dots = d_arr;
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 5. Tid 0: reduce dots, check convergence & maxiter, update p_s, set beta.
            if tid == 0 {
                let sh = unsafe { &mut *sh_raw };
                let mut xb = sh.xb_s;
                let mut xr = sh.xr_s;
                let mut rz_new = sh.rz_s;
                for rb in 0..n_rb {
                    let d = unsafe { &*blk_dots_m.add(rb) };
                    for j in 0..R {
                        xb[j] += d[j];
                        xr[j] += d[4 + j];
                        rz_new[j] += d[8 + j];
                    }
                }
                for j in 0..R {
                    if sh.done[j] || sh.hit_max {
                        sh.beta[j] = 0.0;
                        continue;
                    }
                    sh.iters[j] += 1;
                    let it = sh.iters[j];
                    sh.ring[j][(it - 1) % WINDOW] = sh.alpha[j] * sh.rho[j];
                    let ssk = ss1_arr[j] - (xb[j] + xr[j]);
                    let thr = (tol2 * ssk).max(floor[j]);
                    let rn = rz_new[j];
                    let xi1 = sh.ring[j][(it - 1) % WINDOW];
                    let xi2 = sh.ring[j][(it + WINDOW - 2) % WINDOW];
                    let xi3 = sh.ring[j][(it + WINDOW - 3) % WINDOW];
                    let fast_done = it >= 2
                        && xi1 <= 0.25 * thr
                        && xi1 <= 0.25 * xi2
                        && rn <= 0.25 * sh.rho[j]
                        && sh.alpha[j] * rn <= 0.05 * thr;
                    let geo_done = if it >= 3 && xi2 > 0.0 && xi3 > 0.0 && sh.rho[j] > 0.0 {
                        let q = (xi1 / xi2).max(xi2 / xi3).max(rn / sh.rho[j]);
                        if q <= 0.85 {
                            let inv_1mq = 1.0 / (1.0 - q);
                            xi1 * (q * inv_1mq) <= 0.50 * thr && sh.alpha[j] * rn * inv_1mq <= 0.50 * thr
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    let converged = (it >= WINDOW && sh.ring[j].iter().sum::<f64>() <= thr)
                        || fast_done
                        || geo_done
                        || rn <= floor[j]
                        || !(rn > 0.0);
                    if converged {
                        sh.done[j] = true;
                        sh.beta[j] = 0.0;
                    } else {
                        sh.beta[j] = rn / sh.rho[j];
                        sh.rho[j] = rn;
                    }
                }
                let all_done = sh.done[..R].iter().all(|&d| d) || sh.hit_max;
                if all_done {
                    sh.all_done.store(true, Ordering::Release);
                    sh.stop_wave.store(true, Ordering::Release);
                } else {
                    if ks > 0 {
                        let beta = sh.beta;
                        for ai in 0..ks {
                            for j in 0..R {
                                let off = ai * R + j;
                                unsafe {
                                    *p_mut.add(off) = if sh.done[j] {
                                        0.0
                                    } else {
                                        *z_mut.add(off) + beta[j] * *p_mut.add(off)
                                    };
                                }
                            }
                        }
                    }
                    if step_idx + 1 == wave_len {
                        sh.stop_wave.store(true, Ordering::Release);
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            let sh = unsafe { &*sh_raw };
            if sh.all_done.load(Ordering::Acquire) {
                break;
            }
            let beta = sh.beta;
            for rb in factb_thread_slice(0, n_rb, tid, nt) {
                let u0 = rb * row_blk;
                let u1 = (u0 + row_blk).min(nl_keep);
                #[cfg(target_arch = "x86_64")]
                if use_pa {
                    let b2 = [beta[0], beta[1]];
                    // SAFETY: `use_pa` checks `nt == 1`, `R == 2`, valid `pa_p`, and AVX2+FMA / AVX-512 support.
                    unsafe {
                        let pa_sl = std::slice::from_raw_parts_mut(pa_p.0, nl_keep * 4);
                        if use_avx512_r2 {
                            factb_update_p_and_pack_pa_r2_avx512(u0, u1, p_l, z_l, &b2, pa_sl.as_mut_ptr());
                        } else {
                            factb_update_p_and_pack_pa_r2_avx2(u0, u1, p_l, z_l, &b2, pa_sl.as_mut_ptr());
                        }
                    }
                    continue;
                } else if use_avx512_r2 {
                    let b2 = [beta[0], beta[1]];
                    // SAFETY: `use_avx512_r2` checks `has_avx512()` and `R == 2`.
                    unsafe { factb_update_p_r2_avx512(u0, u1, p_l, z_l, &b2) };
                    continue;
                } else if use_avx2_r2 {
                    let b2 = [beta[0], beta[1]];
                    // SAFETY: `use_avx2_r2` checks `has_avx2_fma()` and `R == 2`.
                    unsafe { factb_update_p_r2_avx2(u0, u1, p_l, z_l, &b2) };
                    continue;
                }
                for u in u0..u1 {
                    let off = u * R;
                    for j in 0..R {
                        unsafe { *p_l.add(off + j) = *z_l.add(off + j) + beta[j] * *p_l.add(off + j) };
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
        }
    };

    while !shared.all_done.load(Ordering::Acquire) {
        ctx.check()?;
        shared.stop_wave.store(false, Ordering::Relaxed);
        let sh_ptr = &mut shared as *mut FactBShared as usize;
        if nt <= 1 {
            run_wave(0, FACTB_WAVE, None, sh_ptr as *mut FactBShared, use_pa_tree);
        } else if let Some(rp) = pool.rayon() {
            let bar = SpinBarrier::new(nt);
            let mismatched = AtomicBool::new(false);
            rp.broadcast(|bctx| {
                if bctx.num_threads() < nt {
                    if bctx.index() == 0 {
                        mismatched.store(true, Ordering::Relaxed);
                    }
                    return;
                }
                let tid = bctx.index();
                if tid < nt {
                    run_wave(tid, FACTB_WAVE, Some(&bar), sh_ptr as *mut FactBShared, false);
                }
            });
            if mismatched.load(Ordering::Relaxed) {
                run_wave(0, FACTB_WAVE, None, sh_ptr as *mut FactBShared, false);
            }
        } else {
            run_wave(0, FACTB_WAVE, None, sh_ptr as *mut FactBShared, false);
        }
    }

    let hit_max = shared.hit_max;
    let iters = shared.iters[..R].iter().copied().max().unwrap_or(0);
    par::recycle_f64(z_vec);
    par::recycle_f64(p_vec);
    par::recycle_f64(q_vec);
    for a in acc_bufs {
        par::recycle_f64(a);
    }
    if let Some(v) = pa_vec {
        par::recycle_f64(v);
    }
    if let Some(v) = t0_vec {
        par::recycle_f64(v);
    }
    if let Some(v) = t1_vec {
        par::recycle_f64(v);
    }
    if let Some(v) = t2_vec {
        par::recycle_f64(v);
    }
    par::recycle_f64(s_ls_pad);
    par::recycle_f64(n_mover_l);
    par::recycle_f64(inv_diag);
    par::recycle_u32(b_off);
    par::recycle_u32(b_entries);
    par::recycle_f64(b_inv_k);

    let out = if hit_max {
        None
    } else {
        Some((iters, cg::sym_quad_cols(&x, rhs_keep, Some(&r_vec), R, R, m_keep, pool)))
    };
    par::recycle_f64(r_vec);
    par::recycle_f64(x);
    Ok(out)
}

/// Fused 1-pass compressed factorized-B PCG OLS solver for high-mobility 3-FE panels (`akm_interaction_2`).
/// Returns `Ok(None)` if any structural, convergence, or sparsity check requests fallback to the general solver.
#[allow(clippy::too_many_arguments)]
pub fn solve_panel_factorized_b(
    n_total: usize,
    seg_off: Vec<u32>,
    fu_s: Vec<u8>,
    fu_l1: Vec<u32>,
    cnt_s: Vec<u32>,
    cnt_l1: Vec<u32>,
    has_seg0_sing: bool,
    model: Vec<f64>,
    r: usize,
    term_roles: &[PanelRole],
    drop_singletons: bool,
    spec: &Spec,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    solve_panel_factorized_b_with_xor(
        n_total,
        seg_off,
        fu_s,
        fu_l1,
        cnt_s,
        cnt_l1,
        None,
        None,
        has_seg0_sing,
        model,
        r,
        term_roles,
        drop_singletons,
        spec,
        pool,
        ctx,
    )
}

/// Like [`solve_panel_factorized_b`], accepting precomputed per-level observation-index XOR accumulators
/// (`xor_s`, `xor_l1`) for O(1) singleton peeling.
#[allow(clippy::too_many_arguments)]
pub fn solve_panel_factorized_b_with_xor(
    n_total: usize,
    seg_off: Vec<u32>,
    fu_s: Vec<u8>,
    fu_l1: Vec<u32>,
    mut cnt_s: Vec<u32>,
    mut cnt_l1: Vec<u32>,
    xor_s: Option<[u32; 64]>,
    xor_l1: Option<Vec<u32>>,
    has_seg0_sing: bool,
    model: Vec<f64>,
    r: usize,
    term_roles: &[PanelRole],
    drop_singletons: bool,
    spec: &Spec,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    let mut bufs = RawBufs {
        fu_s: Some(fu_s),
        fu_l1: Some(fu_l1),
        fu_l2: None,
        model: Some(model),
    };
    let nfac = term_roles.len();
    let Some(prep) = prepare_panel_maps(
        n_total,
        &seg_off,
        &bufs,
        &mut cnt_s,
        &mut cnt_l1,
        None,
        xor_s,
        xor_l1,
        None,
        has_seg0_sing,
        r,
        nfac,
        drop_singletons,
        spec,
        pool,
        true,
    )?
    else {
        par::recycle_u32(seg_off);
        par::recycle_u32(cnt_l1);
        return Ok(None);
    };
    let PanelPrepared {
        n_seg0_tot,
        seg_cnt,
        dropped_0based,
        alive,
        n_kept,
        num_singletons,
        c0,
        g0,
        g_s,
        g_l1,
        g_l2: _,
        map_s,
        raw_cnt_s,
        map_l1,
        map_l2: _,
        raw_cnt_l: raw_cnt_l1,
    } = prep;

    if g_s > 16 || g_l1 > 65_536 {
        par::recycle_u32(seg_off);
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(map_l1);
        par::recycle_u32(raw_cnt_l1);
        par::recycle_u32(cnt_l1);
        return Ok(None);
    }

    let Some(pass_out) = run_factb_pass_dispatch(
        r,
        n_seg0_tot,
        &seg_off,
        &seg_cnt,
        alive.as_deref(),
        bufs.fu_s.as_deref().expect("fu_s"),
        bufs.fu_l1.as_deref().expect("fu_l1"),
        &map_s,
        &map_l1,
        bufs.model.as_deref().expect("model"),
        &c0,
        g_s,
        g_l1,
        &raw_cnt_l1,
        pool,
    )?
    else {
        par::recycle_u32(seg_off);
        par::recycle_u32(seg_cnt);
        if let Some(al) = alive {
            par::recycle_u8(al);
        }
        par::recycle_u32(map_l1);
        par::recycle_u32(raw_cnt_l1);
        par::recycle_u32(cnt_l1);
        return Ok(None);
    };
    let need_sl_dof = (spec.dof.pairwise || spec.dof.firstpair) && g_s > 1;
    let mask_l1: Option<Vec<u64>> = if need_sl_dof
        && g_l1 > 1
        && !small_large_connected_from_factb(g_s, g_l1, &pass_out.nodes, pass_out.bkt_shift, r)
    {
        Some(build_exact_small_large_masks(
            alive.as_deref(),
            bufs.fu_s.as_deref().expect("fu_s"),
            bufs.fu_l1.as_deref().expect("fu_l1"),
            &map_s,
            &map_l1,
            g_l1,
        ))
    } else {
        None
    };

    RawBufs::recycle_u8(&mut bufs.fu_s);
    RawBufs::recycle_u32(&mut bufs.fu_l1);
    RawBufs::recycle_f64(&mut bufs.model);
    par::recycle_u32(seg_off);
    par::recycle_u32(seg_cnt);
    par::recycle_u32(map_l1);
    if let Some(al) = alive {
        par::recycle_u8(al);
    }
    par::recycle_u32(cnt_l1);

    finish_panel_factb_from_pass(
        pass_out,
        FactBTailArgs {
            n_kept,
            num_singletons,
            dropped_0based,
            c0,
            g0,
            g_s,
            g_l1,
            active_l1: g_l1,
            raw_cnt_s,
            raw_cnt_l1,
            r,
            nfac,
            term_roles,
            spec,
            log_prefix: "fixreg: panel-factb",
            mask_l1,
        },
        pool,
        ctx,
    )
}

struct FactBTailArgs<'a> {
    n_kept: usize,
    num_singletons: u64,
    dropped_0based: Vec<u32>,
    c0: [f64; 4],
    g0: usize,
    g_s: usize,
    g_l1: usize,
    active_l1: usize,
    raw_cnt_s: Vec<u32>,
    raw_cnt_l1: Vec<u32>,
    r: usize,
    nfac: usize,
    term_roles: &'a [PanelRole],
    spec: &'a Spec,
    log_prefix: &'a str,
    mask_l1: Option<Vec<u64>>,
}

fn finish_panel_factb_from_pass(
    pass_out: FactBPassOut,
    args: FactBTailArgs<'_>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<PanelOlsOut>, RfError> {
    let FactBTailArgs {
        n_kept,
        num_singletons,
        dropped_0based,
        c0,
        g0,
        g_s,
        g_l1,
        active_l1,
        raw_cnt_s,
        raw_cnt_l1,
        r,
        nfac,
        term_roles,
        spec,
        log_prefix,
        mask_l1,
    } = args;
    let FactBPassOut {
        mut tot_small,
        nodes,
        mut b_entries,
        b_lens,
        b_inv_k,
        n_bkt,
        bkt_shift,
    } = pass_out;

    let n_segs_b = b_lens.len();
    if n_segs_b >= (1 << 28) {
        par::recycle_u32(raw_cnt_l1);
        par::recycle_u32(b_entries);
        par::recycle_f64(b_inv_k);
        return Ok(None);
    }

    if tot_small.bal_s_cnt > 0 {
        let b = tot_small.bal_s_cnt as f64;
        let inv_gs = 1.0 / (g_s as f64);
        let diag_add = b * (1.0 - inv_gs);
        let off_add = -b * inv_gs;
        for a in 0..g_s {
            tot_small.s_ss[a * g_s + a] += diag_add;
            for c in (a + 1)..g_s {
                tot_small.s_ss[a * g_s + c] += off_add;
                tot_small.s_ss[c * g_s + a] += off_add;
            }
        }
    }

    let mut small_keep_raw = Vec::with_capacity(g_s);
    for a in 0..g_s {
        if raw_cnt_s[a] > 0 && tot_small.s_ss[a * g_s + a] > REDUNDANT * f64::from(raw_cnt_s[a]) {
            small_keep_raw.push(a as u32);
        }
    }
    let ks = small_keep_raw.len();
    let ks_pad = if ks == 0 {
        0
    } else if ks <= 16 {
        (ks + 1) & !1
    } else {
        (ks + 3) & !3
    };
    let nl_keep = nodes.nl_keep();
    let m_keep = ks + nl_keep;

    let mut s_ss_keep = vec![0.0f64; ks * ks];
    for (ai, &araw) in small_keep_raw.iter().enumerate() {
        let ar = araw as usize;
        for (bi, &braw) in small_keep_raw.iter().enumerate() {
            s_ss_keep[ai * ks + bi] = tot_small.s_ss[ar * g_s + braw as usize];
        }
    }
    let mut rhs_keep_u = par::take_f64_uninit(m_keep * r)?;
    for (ai, &araw) in small_keep_raw.iter().enumerate() {
        let ar = araw as usize;
        let src = &tot_small.rhs_s[ar * r..(ar + 1) * r];
        for j in 0..r {
            rhs_keep_u[ai * r + j].write(src[j]);
        }
    }

    let mut inv_diag_u = par::take_f64_uninit(m_keep)?;
    for d in &mut inv_diag_u[..ks] {
        d.write(0.0);
    }

    let nnz_b = b_entries.len();
    let (inv_diag, s_ls_pad, rhs_keep, n_mover_l, b_off) = match nodes {
        FactBNodesOut::Packed64 {
            raw,
            ptr_off,
            len,
            unbal_ls,
            nl_keep: _,
        } => {
            debug_assert_eq!(len, g_l1);
            debug_assert_eq!(r, 2);
            let mut s_ls_pad_u = par::take_f64_uninit(nl_keep * ks_pad)?;
            let mut n_mover_u = par::take_f64_uninit(nl_keep)?;
            if nl_keep == 0 {
                par::recycle_f64(raw);
                par::recycle_u32(raw_cnt_l1);
                let mut b_off_u = par::take_u32_uninit(n_segs_b + 1)?;
                for slot in &mut b_off_u {
                    slot.write(0);
                }
                par::recycle_u8(b_lens);
                // SAFETY: all slices fully written before assume_init.
                unsafe {
                    (
                        par::assume_init(inv_diag_u),
                        par::assume_init(s_ls_pad_u),
                        par::assume_init(rhs_keep_u),
                        par::assume_init(n_mover_u),
                        par::assume_init(b_off_u),
                    )
                }
            } else {
                let mut keep_id_u = par::take_u32_uninit(g_l1)?;
                // SAFETY: `raw` + `ptr_off` holds `len == g_l1` aligned `FactBNode64` elements.
                let nodes_sl = unsafe { std::slice::from_raw_parts((raw.as_ptr() as usize + ptr_off) as *const FactBNode64, len) };
                let inv_gs = if g_s > 0 { 1.0 / (g_s as f64) } else { 0.0 };
                let full_small = ks == g_s;
                let has_avx512 = par::has_avx512();
                let has_avx2 = par::has_avx2_fma();
                let use_simd_compact = ks > 0 && full_small && g_s <= 16 && (has_avx512 || has_avx2);
                let _ = (use_simd_compact, has_avx512, has_avx2);
                let inv_d_l = &mut inv_diag_u[ks..];
                let rhs_l = &mut rhs_keep_u[ks * r..];
                if pool.threads() > 1 && g_l1 >= 16_384 {
                    let nc = pool.threads().min(16).min(g_l1);
                    let cnts = par::par_map_strided(pool, nc, |c| {
                        let g0 = (c * g_l1) / nc;
                        let g1 = ((c + 1) * g_l1) / nc;
                        let mut k = 0usize;
                        for g in g0..g1 {
                            let rc = raw_cnt_l1[g];
                            if rc > 0 && nodes_sl[g].diag > REDUNDANT * f64::from(rc) {
                                k += 1;
                            }
                        }
                        k
                    });
                    let mut chunk_base = Vec::with_capacity(nc + 1);
                    chunk_base.push(0usize);
                    let mut acc_k = 0usize;
                    for &c_cnt in &cnts {
                        acc_k += c_cnt;
                        chunk_base.push(acc_k);
                    }
                    debug_assert_eq!(acc_k, nl_keep);
                    let keep_p = SyncMutPtr(keep_id_u.as_mut_ptr());
                    let inv_p = SyncMutPtr(inv_d_l.as_mut_ptr());
                    let rhs_p = SyncMutPtr(rhs_l.as_mut_ptr());
                    let nm_p = SyncMutPtr(n_mover_u.as_mut_ptr());
                    let sls_p = SyncMutPtr(s_ls_pad_u.as_mut_ptr());
                    par::par_for_strided(pool, nc, |c| {
                        let _ = (&keep_p, &inv_p, &rhs_p, &nm_p, &sls_p);
                        let g0 = (c * g_l1) / nc;
                        let g1 = ((c + 1) * g_l1) / nc;
                        #[cfg(target_arch = "x86_64")]
                        let cur_keep = if use_simd_compact && has_avx512 {
                            // SAFETY: chunk `[g0..g1]` and `[chunk_base[c]..chunk_base[c + 1])` are disjoint, `has_avx512` verified, `g_s <= 16`.
                            unsafe {
                                compact_factb_packed64_avx512(
                                    nodes_sl.as_ptr(),
                                    raw_cnt_l1.as_ptr(),
                                    g0,
                                    g1,
                                    chunk_base[c],
                                    REDUNDANT,
                                    g_s,
                                    ks_pad,
                                    inv_gs,
                                    keep_p.0,
                                    inv_p.0,
                                    rhs_p.0,
                                    nm_p.0,
                                    sls_p.0,
                                )
                            }
                        } else if use_simd_compact && has_avx2 {
                            // SAFETY: chunk `[g0..g1]` and `[chunk_base[c]..chunk_base[c + 1])` are disjoint, `has_avx2` verified, `g_s <= 16`.
                            unsafe {
                                compact_factb_packed64_avx2(
                                    nodes_sl.as_ptr(),
                                    raw_cnt_l1.as_ptr(),
                                    g0,
                                    g1,
                                    chunk_base[c],
                                    REDUNDANT,
                                    g_s,
                                    ks_pad,
                                    inv_gs,
                                    keep_p.0,
                                    inv_p.0,
                                    rhs_p.0,
                                    nm_p.0,
                                    sls_p.0,
                                )
                            }
                        } else {
                            let mut cur_keep = chunk_base[c];
                            for g in g0..g1 {
                                let node = &nodes_sl[g];
                                let rc = raw_cnt_l1[g];
                                if rc == 0 || !(node.diag > REDUNDANT * f64::from(rc)) {
                                    // SAFETY: disjoint `g in g0..g1` within `0..g_l1`.
                                    unsafe { (*keep_p.0.add(g)).write(u32::MAX) };
                                    continue;
                                }
                                let ii = cur_keep;
                                cur_keep += 1;
                                // SAFETY: `g` is unique to `g0..g1` and `ii` is unique to `[chunk_base[c]..chunk_base[c + 1])`.
                                unsafe {
                                    (*keep_p.0.add(g)).write(ii as u32);
                                    (*inv_p.0.add(ii)).write(1.0 / node.diag);
                                    (*rhs_p.0.add(ii * 2)).write(node.rhs[0]);
                                    (*rhs_p.0.add(ii * 2 + 1)).write(node.rhs[1]);
                                    (*nm_p.0.add(ii)).write(f64::from(node.n_mover));
                                }
                                if ks > 0 {
                                    let mut tot_b = 0u32;
                                    for a in 0..g_s {
                                        tot_b += u32::from(node.bal_cnt[a]);
                                    }
                                    let row_off = ii * ks_pad;
                                    if tot_b > 0 {
                                        let bias = f64::from(tot_b) * inv_gs;
                                        if full_small {
                                            for ai in 0..g_s {
                                                // SAFETY: disjoint `row_off + ai`.
                                                unsafe { (*sls_p.0.add(row_off + ai)).write(f64::from(node.bal_cnt[ai]) - bias) };
                                            }
                                        } else {
                                            for (ai, &araw) in small_keep_raw.iter().enumerate() {
                                                // SAFETY: disjoint `row_off + ai`.
                                                unsafe { (*sls_p.0.add(row_off + ai)).write(f64::from(node.bal_cnt[araw as usize]) - bias) };
                                            }
                                        }
                                    } else {
                                        for ai in 0..ks {
                                            // SAFETY: disjoint `row_off + ai`.
                                            unsafe { (*sls_p.0.add(row_off + ai)).write(0.0) };
                                        }
                                    }
                                    for ai in ks..ks_pad {
                                        // SAFETY: disjoint `row_off + ai`.
                                        unsafe { (*sls_p.0.add(row_off + ai)).write(0.0) };
                                    }
                                }
                            }
                            cur_keep
                        };
                        #[cfg(not(target_arch = "x86_64"))]
                        let cur_keep = {
                            let mut cur_keep = chunk_base[c];
                            for g in g0..g1 {
                                let node = &nodes_sl[g];
                                let rc = raw_cnt_l1[g];
                                if rc == 0 || !(node.diag > REDUNDANT * f64::from(rc)) {
                                    // SAFETY: disjoint `g in g0..g1` within `0..g_l1`.
                                    unsafe { (*keep_p.0.add(g)).write(u32::MAX) };
                                    continue;
                                }
                                let ii = cur_keep;
                                cur_keep += 1;
                                // SAFETY: `g` is unique to `g0..g1` and `ii` is unique to `[chunk_base[c]..chunk_base[c + 1])`.
                                unsafe {
                                    (*keep_p.0.add(g)).write(ii as u32);
                                    (*inv_p.0.add(ii)).write(1.0 / node.diag);
                                    (*rhs_p.0.add(ii * 2)).write(node.rhs[0]);
                                    (*rhs_p.0.add(ii * 2 + 1)).write(node.rhs[1]);
                                    (*nm_p.0.add(ii)).write(f64::from(node.n_mover));
                                }
                                if ks > 0 {
                                    let mut tot_b = 0u32;
                                    for a in 0..g_s {
                                        tot_b += u32::from(node.bal_cnt[a]);
                                    }
                                    let row_off = ii * ks_pad;
                                    if tot_b > 0 {
                                        let bias = f64::from(tot_b) * inv_gs;
                                        if full_small {
                                            for ai in 0..g_s {
                                                // SAFETY: disjoint `row_off + ai`.
                                                unsafe { (*sls_p.0.add(row_off + ai)).write(f64::from(node.bal_cnt[ai]) - bias) };
                                            }
                                        } else {
                                            for (ai, &araw) in small_keep_raw.iter().enumerate() {
                                                // SAFETY: disjoint `row_off + ai`.
                                                unsafe { (*sls_p.0.add(row_off + ai)).write(f64::from(node.bal_cnt[araw as usize]) - bias) };
                                            }
                                        }
                                    } else {
                                        for ai in 0..ks {
                                            // SAFETY: disjoint `row_off + ai`.
                                            unsafe { (*sls_p.0.add(row_off + ai)).write(0.0) };
                                        }
                                    }
                                    for ai in ks..ks_pad {
                                        // SAFETY: disjoint `row_off + ai`.
                                        unsafe { (*sls_p.0.add(row_off + ai)).write(0.0) };
                                    }
                                }
                            }
                            cur_keep
                        };
                        debug_assert_eq!(cur_keep, chunk_base[c + 1]);
                    });
                } else {
                    #[cfg(target_arch = "x86_64")]
                    let cur_keep = if use_simd_compact && has_avx512 {
                        // SAFETY: all slices have full `g_l1`/`nl_keep` capacity, `has_avx512` verified, `g_s <= 16`.
                        unsafe {
                            compact_factb_packed64_avx512(
                                nodes_sl.as_ptr(),
                                raw_cnt_l1.as_ptr(),
                                0,
                                g_l1,
                                0,
                                REDUNDANT,
                                g_s,
                                ks_pad,
                                inv_gs,
                                keep_id_u.as_mut_ptr(),
                                inv_d_l.as_mut_ptr(),
                                rhs_l.as_mut_ptr(),
                                n_mover_u.as_mut_ptr(),
                                s_ls_pad_u.as_mut_ptr(),
                            )
                        }
                    } else if use_simd_compact && has_avx2 {
                        // SAFETY: all slices have full `g_l1`/`nl_keep` capacity, `has_avx2` verified, `g_s <= 16`.
                        unsafe {
                            compact_factb_packed64_avx2(
                                nodes_sl.as_ptr(),
                                raw_cnt_l1.as_ptr(),
                                0,
                                g_l1,
                                0,
                                REDUNDANT,
                                g_s,
                                ks_pad,
                                inv_gs,
                                keep_id_u.as_mut_ptr(),
                                inv_d_l.as_mut_ptr(),
                                rhs_l.as_mut_ptr(),
                                n_mover_u.as_mut_ptr(),
                                s_ls_pad_u.as_mut_ptr(),
                            )
                        }
                    } else {
                        let mut cur_keep = 0usize;
                        for g in 0..g_l1 {
                            let node = &nodes_sl[g];
                            let rc = raw_cnt_l1[g];
                            if rc == 0 || !(node.diag > REDUNDANT * f64::from(rc)) {
                                keep_id_u[g].write(u32::MAX);
                                continue;
                            }
                            let ii = cur_keep;
                            cur_keep += 1;
                            keep_id_u[g].write(ii as u32);
                            inv_d_l[ii].write(1.0 / node.diag);
                            rhs_l[ii * 2].write(node.rhs[0]);
                            rhs_l[ii * 2 + 1].write(node.rhs[1]);
                            n_mover_u[ii].write(f64::from(node.n_mover));
                            if ks > 0 {
                                let mut tot_b = 0u32;
                                for a in 0..g_s {
                                    tot_b += u32::from(node.bal_cnt[a]);
                                }
                                let row_off = ii * ks_pad;
                                if tot_b > 0 {
                                    let bias = f64::from(tot_b) * inv_gs;
                                    if full_small {
                                        for ai in 0..g_s {
                                            s_ls_pad_u[row_off + ai].write(f64::from(node.bal_cnt[ai]) - bias);
                                        }
                                    } else {
                                        for (ai, &araw) in small_keep_raw.iter().enumerate() {
                                            s_ls_pad_u[row_off + ai].write(f64::from(node.bal_cnt[araw as usize]) - bias);
                                        }
                                    }
                                } else {
                                    for ai in 0..ks {
                                        s_ls_pad_u[row_off + ai].write(0.0);
                                    }
                                }
                                for ai in ks..ks_pad {
                                    s_ls_pad_u[row_off + ai].write(0.0);
                                }
                            }
                        }
                        cur_keep
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let cur_keep = {
                        let mut cur_keep = 0usize;
                        for g in 0..g_l1 {
                            let node = &nodes_sl[g];
                            let rc = raw_cnt_l1[g];
                            if rc == 0 || !(node.diag > REDUNDANT * f64::from(rc)) {
                                keep_id_u[g].write(u32::MAX);
                                continue;
                            }
                            let ii = cur_keep;
                            cur_keep += 1;
                            keep_id_u[g].write(ii as u32);
                            inv_d_l[ii].write(1.0 / node.diag);
                            rhs_l[ii * 2].write(node.rhs[0]);
                            rhs_l[ii * 2 + 1].write(node.rhs[1]);
                            n_mover_u[ii].write(f64::from(node.n_mover));
                            if ks > 0 {
                                let mut tot_b = 0u32;
                                for a in 0..g_s {
                                    tot_b += u32::from(node.bal_cnt[a]);
                                }
                                let row_off = ii * ks_pad;
                                if tot_b > 0 {
                                    let bias = f64::from(tot_b) * inv_gs;
                                    if full_small {
                                        for ai in 0..g_s {
                                            s_ls_pad_u[row_off + ai].write(f64::from(node.bal_cnt[ai]) - bias);
                                        }
                                    } else {
                                        for (ai, &araw) in small_keep_raw.iter().enumerate() {
                                            s_ls_pad_u[row_off + ai].write(f64::from(node.bal_cnt[araw as usize]) - bias);
                                        }
                                    }
                                } else {
                                    for ai in 0..ks {
                                        s_ls_pad_u[row_off + ai].write(0.0);
                                    }
                                }
                                for ai in ks..ks_pad {
                                    s_ls_pad_u[row_off + ai].write(0.0);
                                }
                            }
                        }
                        cur_keep
                    };
                    debug_assert_eq!(cur_keep, nl_keep);
                }
                par::recycle_f64(raw);
                par::recycle_u32(raw_cnt_l1);
                // SAFETY: all elements in `0..g_l1`, `0..nl_keep`, `0..m_keep` initialized above.
                let keep_id = unsafe { par::assume_init(keep_id_u) };
                let inv_diag = unsafe { par::assume_init(inv_diag_u) };
                let rhs_keep = unsafe { par::assume_init(rhs_keep_u) };
                let mut s_ls_pad = unsafe { par::assume_init(s_ls_pad_u) };
                let n_mover_l = unsafe { par::assume_init(n_mover_u) };

                // Match `Generic` (`reduce_bkt` + `fill_bkt`): sum unbalanced contributions from 0.0 first,
                // then add onto balanced `s_ls_pad` entries for exact bitwise determinism (`db == 0`).
                if !unbal_ls.is_empty() && ks > 0 {
                    let mut pos_s = [u8::MAX; 64];
                    for (ai, &araw) in small_keep_raw.iter().enumerate() {
                        pos_s[araw as usize] = ai as u8;
                    }
                    if unbal_ls.len().saturating_mul(4) < nl_keep.saturating_mul(ks_pad) {
                        let mut unbal_ls = unbal_ls;
                        unbal_ls.sort_unstable_by_key(|&(k, _)| k);
                        let n_u = unbal_ls.len();
                        let mut idx = 0usize;
                        while idx < n_u {
                            let key = unbal_ls[idx].0;
                            let mut acc = 0.0f64;
                            while idx < n_u && unbal_ls[idx].0 == key {
                                acc += unbal_ls[idx].1;
                                idx += 1;
                            }
                            let uk = keep_id[(key >> 8) as usize];
                            let ai = pos_s[(key & 0xFF) as usize];
                            if uk != u32::MAX && ai != u8::MAX {
                                s_ls_pad[(uk as usize) * ks_pad + (ai as usize)] += acc;
                            }
                        }
                    } else {
                        let mut uls = par::take_f64_zeroed(nl_keep * ks_pad, pool)?;
                        for (key, val) in unbal_ls {
                            let uk = keep_id[(key >> 8) as usize];
                            let ai = pos_s[(key & 0xFF) as usize];
                            if uk != u32::MAX && ai != u8::MAX {
                                uls[(uk as usize) * ks_pad + (ai as usize)] += val;
                            }
                        }
                        for i in 0..nl_keep * ks_pad {
                            s_ls_pad[i] += uls[i];
                        }
                        par::recycle_f64(uls);
                    }
                }

                let mut b_off_u = par::take_u32_uninit(n_segs_b + 1)?;
                b_off_u[0].write(0);
                let mut b_acc = 0u32;
                for (i, &l) in b_lens.iter().enumerate() {
                    b_acc += u32::from(l);
                    b_off_u[i + 1].write(b_acc);
                }
                // SAFETY: every slot `0..=n_segs_b` was written above.
                let b_off = unsafe { par::assume_init(b_off_u) };
                par::recycle_u8(b_lens);

                if nl_keep != g_l1 {
                    let bad = if pool.threads() > 1 && b_entries.len() >= 65_536 {
                        let nnz = b_entries.len();
                        let nc = pool.threads().min(16).min(nnz);
                        let be_p = SyncMutU32Ptr(b_entries.as_mut_ptr());
                        let bad_flag = AtomicBool::new(false);
                        par::par_for_strided(pool, nc, |c| {
                            let _ = &be_p;
                            let r0 = (c * nnz) / nc;
                            let r1 = ((c + 1) * nnz) / nc;
                            for i in r0..r1 {
                                // SAFETY: disjoint `i in r0..r1` within `0..b_entries.len()`.
                                let e = unsafe { *be_p.0.add(i) };
                                let uk = keep_id[(e >> 4) as usize];
                                if uk == u32::MAX {
                                    bad_flag.store(true, Ordering::Relaxed);
                                    return;
                                }
                                // SAFETY: disjoint `i in r0..r1` within `0..b_entries.len()`.
                                unsafe { *be_p.0.add(i) = (uk << 4) | (e & 0xF) };
                            }
                        });
                        bad_flag.load(Ordering::Relaxed)
                    } else {
                        let mut bad_seq = false;
                        for e in &mut b_entries {
                            let uk = keep_id[(*e >> 4) as usize];
                            if uk == u32::MAX {
                                bad_seq = true;
                                break;
                            }
                            *e = (uk << 4) | (*e & 0xF);
                        }
                        bad_seq
                    };
                    if bad {
                        par::recycle_u32(keep_id);
                        par::recycle_f64(inv_diag);
                        par::recycle_f64(s_ls_pad);
                        par::recycle_f64(rhs_keep);
                        par::recycle_f64(n_mover_l);
                        par::recycle_u32(b_off);
                        par::recycle_u32(b_entries);
                        par::recycle_f64(b_inv_k);
                        return Ok(None);
                    }
                }
                par::recycle_u32(keep_id);
                b_entries.resize(nnz_b + 16, 0);
                (inv_diag, s_ls_pad, rhs_keep, n_mover_l, b_off)
            }
        }
        FactBNodesOut::Generic(nodes) => {
            let mut keep_id_u = par::take_u32_uninit(g_l1)?;
            par::par_fill_uninit(&mut keep_id_u, u32::MAX, 262_144, pool);
            // SAFETY: every slot of `0..g_l1` initialized to `u32::MAX`.
            let mut keep_id: Vec<u32> = unsafe { par::assume_init(keep_id_u) };
            let mut s_ls_pad = par::take_f64_zeroed(nl_keep * ks_pad, pool)?;

            if nl_keep > 0 {
                let bkt_fb = BktLayout::uniform(g_l1, bkt_shift);
                let node_views = nodes.views(&bkt_fb, r, g_s);
                let mut bkt_keep_off = Vec::with_capacity(n_bkt + 1);
                bkt_keep_off.push(0usize);
                let mut cur_keep = 0usize;
                for (bk, bn) in node_views.iter().enumerate() {
                    let row0 = bk << bkt_shift;
                    match bn {
                        NodeView::Generic { diag_bk, .. } => {
                            for (loc, &d) in diag_bk.iter().enumerate() {
                                let g = row0 + loc;
                                let rc = raw_cnt_l1[g];
                                if rc > 0 && d > REDUNDANT * f64::from(rc) {
                                    keep_id[g] = cur_keep as u32;
                                    cur_keep += 1;
                                }
                            }
                        }
                        NodeView::Packed64 { nodes, .. } => {
                            for (loc, n) in nodes.iter().enumerate() {
                                let g = row0 + loc;
                                let rc = raw_cnt_l1[g];
                                if rc > 0 && n.diag > REDUNDANT * f64::from(rc) {
                                    keep_id[g] = cur_keep as u32;
                                    cur_keep += 1;
                                }
                            }
                        }
                    }
                    bkt_keep_off.push(cur_keep);
                }
                debug_assert_eq!(cur_keep, nl_keep);
                par::recycle_u32(raw_cnt_l1);

                let bkt_s_off: Vec<usize> = bkt_keep_off.iter().map(|&o| o * ks_pad).collect();
                let bkt_r_off: Vec<usize> = bkt_keep_off.iter().map(|&o| o * r).collect();
                let bkt_keep_off_ref = &bkt_keep_off;
                let bkt_s_off_ref = &bkt_s_off;
                let bkt_r_off_ref = &bkt_r_off;
                // SAFETY: `inv_diag_u` covers `(ks + nl_keep)` and `rhs_keep_u` covers `(ks + nl_keep) * r`.
                let d_base_p = SyncMutPtr(unsafe { inv_diag_u.as_mut_ptr().add(ks) });
                let s_base_p = SyncMutPtr(if ks > 0 { s_ls_pad.as_mut_ptr() } else { std::ptr::null_mut() });
                // SAFETY: as above.
                let r_base_p = SyncMutPtr(unsafe { rhs_keep_u.as_mut_ptr().add(ks * r) });

                let keep_id_ref = &keep_id;
                let small_keep_raw_ref = &small_keep_raw;
                let inv_gs = if g_s > 0 { 1.0 / (g_s as f64) } else { 0.0 };
                let full_small = ks == g_s;
                let all_kept = nl_keep == g_l1;

                let fill_bkt = |bk: usize, node: &NodeView<'_>, d_out: &mut [MaybeUninit<f64>], s_out: &mut [f64], r_out: &mut [MaybeUninit<f64>]| {
                    let row0 = bk << bkt_shift;
                    let mut ii_loc = 0usize;
                    match node {
                        NodeView::Generic { diag_bk, rhs_bk, bal_cnt_bk, unbal_s_ls, nr_keep: _ } => {
                            for (loc, &d) in diag_bk.iter().enumerate() {
                                if !all_kept && keep_id_ref[row0 + loc] == u32::MAX {
                                    continue;
                                }
                                d_out[ii_loc].write(1.0 / d);
                                let r_src = &rhs_bk[loc * r..(loc + 1) * r];
                                for j in 0..r {
                                    r_out[ii_loc * r + j].write(r_src[j]);
                                }
                                if ks > 0 {
                                    let s_row = &mut s_out[ii_loc * ks_pad..ii_loc * ks_pad + ks];
                                    let bal_row = &bal_cnt_bk[loc * g_s..(loc + 1) * g_s];
                                    let tot_b: u32 = bal_row.iter().sum();
                                    if full_small {
                                        if tot_b > 0 {
                                            let bias = f64::from(tot_b) * inv_gs;
                                            for ai in 0..g_s {
                                                s_row[ai] = f64::from(bal_row[ai]) - bias;
                                            }
                                        }
                                        if let Some(uls) = unbal_s_ls {
                                            let u_row = &uls[loc * g_s..(loc + 1) * g_s];
                                            for ai in 0..g_s {
                                                s_row[ai] += u_row[ai];
                                            }
                                        }
                                    } else {
                                        let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                        for (ai, &araw) in small_keep_raw_ref.iter().enumerate() {
                                            let ar = araw as usize;
                                            let mut v = if tot_b > 0 { f64::from(bal_row[ar]) - bias } else { 0.0 };
                                            if let Some(uls) = unbal_s_ls {
                                                v += uls[loc * g_s + ar];
                                            }
                                            s_row[ai] = v;
                                        }
                                    }
                                }
                                ii_loc += 1;
                            }
                        }
                        NodeView::Packed64 { nodes, unbal_s_ls, nr_keep: _ } => {
                            for (loc, n) in nodes.iter().enumerate() {
                                if !all_kept && keep_id_ref[row0 + loc] == u32::MAX {
                                    continue;
                                }
                                d_out[ii_loc].write(1.0 / n.diag);
                                r_out[ii_loc * r].write(n.rhs[0]);
                                if r >= 2 {
                                    r_out[ii_loc * r + 1].write(n.rhs[1]);
                                }
                                if ks > 0 {
                                    let s_row = &mut s_out[ii_loc * ks_pad..ii_loc * ks_pad + ks];
                                    let tot_b: u32 = n.bal_cnt[..g_s].iter().map(|&c| u32::from(c)).sum();
                                    if full_small {
                                        if tot_b > 0 {
                                            let bias = f64::from(tot_b) * inv_gs;
                                            for ai in 0..g_s {
                                                s_row[ai] = f64::from(u32::from(n.bal_cnt[ai])) - bias;
                                            }
                                        }
                                        if let Some(uls) = unbal_s_ls {
                                            let u_row = &uls[loc * g_s..(loc + 1) * g_s];
                                            for ai in 0..g_s {
                                                s_row[ai] += u_row[ai];
                                            }
                                        }
                                    } else {
                                        let bias = if tot_b > 0 { f64::from(tot_b) * inv_gs } else { 0.0 };
                                        for (ai, &araw) in small_keep_raw_ref.iter().enumerate() {
                                            let ar = araw as usize;
                                            let mut v = if tot_b > 0 { f64::from(u32::from(n.bal_cnt[ar])) - bias } else { 0.0 };
                                            if let Some(uls) = unbal_s_ls {
                                                v += uls[loc * g_s + ar];
                                            }
                                            s_row[ai] = v;
                                        }
                                    }
                                }
                                ii_loc += 1;
                            }
                        }
                    }
                    debug_assert_eq!(ii_loc, node.nr_keep());
                };

                let node_views_ref = &node_views;
                par::par_for_strided(pool, n_bkt, |bk| {
                    let _ = (&d_base_p, &s_base_p, &r_base_p);
                    let d0 = bkt_keep_off_ref[bk];
                    let d1 = bkt_keep_off_ref[bk + 1];
                    let s0 = bkt_s_off_ref[bk];
                    let s1 = bkt_s_off_ref[bk + 1];
                    let r0 = bkt_r_off_ref[bk];
                    let r1 = bkt_r_off_ref[bk + 1];
                    // SAFETY: bucket `bk` owns disjoint `[d0..d1]`, `[s0..s1]`, `[r0..r1]`.
                    unsafe {
                        let d_o = std::slice::from_raw_parts_mut(d_base_p.0.add(d0), d1 - d0);
                        let s_o = if ks > 0 {
                            std::slice::from_raw_parts_mut(s_base_p.0.add(s0), s1 - s0)
                        } else {
                            &mut [][..]
                        };
                        let r_o = std::slice::from_raw_parts_mut(r_base_p.0.add(r0), r1 - r0);
                        fill_bkt(bk, &node_views_ref[bk], d_o, s_o, r_o);
                    }
                });
            } else {
                par::recycle_u32(raw_cnt_l1);
            }
            drop(nodes);
            // SAFETY: all kept slots in `inv_diag_u` and `rhs_keep_u` were initialized above.
            let inv_diag = unsafe { par::assume_init(inv_diag_u) };
            let rhs_keep = unsafe { par::assume_init(rhs_keep_u) };

            let mut b_off_u = par::take_u32_uninit(n_segs_b + 1)?;
            b_off_u[0].write(0);
            let mut b_acc = 0u32;
            for (i, &l) in b_lens.iter().enumerate() {
                b_acc += u32::from(l);
                b_off_u[i + 1].write(b_acc);
            }
            // SAFETY: every slot `0..=n_segs_b` was written above.
            let b_off = unsafe { par::assume_init(b_off_u) };
            par::recycle_u8(b_lens);

            if nl_keep != g_l1 {
                if pool.threads() > 1 && nnz_b >= 16_384 {
                    let invalid = AtomicBool::new(false);
                    let keep_ref = &keep_id;
                    let be_p = SyncMutU32Ptr(b_entries.as_mut_ptr());
                    let be_len = b_entries.len();
                    let n_ch = be_len.div_ceil(16_384);
                    par::par_for_strided(pool, n_ch, |ci| {
                        let _ = &be_p;
                        let s = ci * 16_384;
                        let e_end = (s + 16_384).min(be_len);
                        // SAFETY: `[s..e_end]` is disjoint across chunks `0..n_ch`.
                        let chunk = unsafe { std::slice::from_raw_parts_mut(be_p.0.add(s), e_end - s) };
                        for e in chunk {
                            let uk = keep_ref[(*e >> 4) as usize];
                            if uk == u32::MAX {
                                invalid.store(true, Ordering::Relaxed);
                                return;
                            }
                            *e = (uk << 4) | (*e & 0xF);
                        }
                    });
                    if invalid.load(Ordering::Relaxed) {
                        par::recycle_u32(keep_id);
                        par::recycle_f64(inv_diag);
                        par::recycle_f64(s_ls_pad);
                        par::recycle_f64(rhs_keep);
                        par::recycle_u32(b_off);
                        par::recycle_u32(b_entries);
                        par::recycle_f64(b_inv_k);
                        return Ok(None);
                    }
                } else {
                    for e in &mut b_entries {
                        let uk = keep_id[(*e >> 4) as usize];
                        if uk == u32::MAX {
                            par::recycle_u32(keep_id);
                            par::recycle_f64(inv_diag);
                            par::recycle_f64(s_ls_pad);
                            par::recycle_f64(rhs_keep);
                            par::recycle_u32(b_off);
                            par::recycle_u32(b_entries);
                            par::recycle_f64(b_inv_k);
                            return Ok(None);
                        }
                        *e = (uk << 4) | (*e & 0xF);
                    }
                }
            }
            par::recycle_u32(keep_id);

            let n_mover_l: Vec<f64> = if nl_keep == 0 {
                Vec::new()
            } else if pool.threads() > 1 && nnz_b >= 131_072 {
                let nt_b = pool.threads().min(8);
                let mut nm_chunks_u = par::take_u32_uninit_batch(nt_b, nl_keep)?;
                let b_ent_ref = &b_entries[..nnz_b];
                let nm_u_ptrs: Vec<SyncMutPtr<MaybeUninit<u32>>> = nm_chunks_u.iter_mut().map(|v| SyncMutPtr(v.as_mut_ptr())).collect();
                par::par_for_strided(pool, nt_b, |t| {
                    let p = nm_u_ptrs[t].0;
                    // SAFETY: `p` owns disjoint `0..nl_keep` buffer for `t`, zeroed via `write_bytes` before reads.
                    unsafe {
                        std::ptr::write_bytes(p, 0, nl_keep);
                        let e0 = (t * nnz_b) / nt_b;
                        let e1 = ((t + 1) * nnz_b) / nt_b;
                        let nm = std::slice::from_raw_parts_mut(p as *mut u32, nl_keep);
                        for &e in &b_ent_ref[e0..e1] {
                            nm[(e >> 4) as usize] += e & 0xF;
                        }
                    }
                });
                // SAFETY: each chunk in `0..nt_b` was zero-initialized and accumulated above.
                let nm_chunks: Vec<Vec<u32>> = nm_chunks_u.into_iter().map(|v| unsafe { par::assume_init(v) }).collect();
                let mut n_mover_u = par::take_f64_uninit(nl_keep)?;
                let n_strips = nt_b.min(nl_keep.div_ceil(1_024)).max(1);
                let nm_ptrs: Vec<usize> = nm_chunks.iter().map(|v| v.as_ptr() as usize).collect();
                let mv_p = SyncMutF64Ptr(n_mover_u.as_mut_ptr() as *mut f64);
                let nm_ptrs_ref = &nm_ptrs;
                par::par_for_strided(pool, n_strips, |c| {
                    let _ = &mv_p;
                    let u0 = (c * nl_keep) / n_strips;
                    let u1 = ((c + 1) * nl_keep) / n_strips;
                    for u in u0..u1 {
                        let mut m_sum = 0u32;
                        for &ptr in nm_ptrs_ref {
                            // SAFETY: disjoint strip `u in u0..u1`, `ptr` valid for `nl_keep`.
                            m_sum += unsafe { *(ptr as *const u32).add(u) };
                        }
                        // SAFETY: disjoint `u in u0..u1`.
                        unsafe { *mv_p.0.add(u) = f64::from(m_sum) };
                    }
                });
                par::recycle_u32_batch(nm_chunks);
                // SAFETY: all `0..nl_keep` initialized above.
                unsafe { par::assume_init(n_mover_u) }
            } else {
                let nm = {
                    let mut nm = par::take_u32_zeroed(nl_keep, pool)?;
                    for &e in &b_entries[..nnz_b] {
                        nm[(e >> 4) as usize] += e & 0xF;
                    }
                    nm
                };
                let mut out_u = par::take_f64_uninit(nl_keep)?;
                for i in 0..nl_keep {
                    out_u[i].write(f64::from(nm[i]));
                }
                par::recycle_u32(nm);
                // SAFETY: every slot of `0..nl_keep` was initialized above.
                unsafe { par::assume_init(out_u) }
            };
            if nl_keep > 0 {
                b_entries.resize(nnz_b + 16, 0);
            }

            (inv_diag, s_ls_pad, rhs_keep, n_mover_l, b_off)
        }
    };

    // Exact DoF matching `dof::estimate_dof` in original `term_roles` absorb order.
    let role_g = |role: PanelRole| -> usize {
        match role {
            PanelRole::Fe0 => g0,
            PanelRole::Small => g_s,
            PanelRole::Large1 => active_l1,
            PanelRole::Large2 => 0,
        }
    };
    let mut slots: Vec<DofSlot> = term_roles
        .iter()
        .enumerate()
        .map(|(q, &role)| DofSlot {
            k: role_g(role) as u64,
            m: if q == 0 { 0 } else { 1 },
            exact: q == 0,
            nested: false,
        })
        .collect();
    if spec.dof.pairwise || spec.dof.firstpair {
        let mut pairs = Vec::new();
        'outer: for a in 0..nfac {
            for b in a + 1..nfac {
                pairs.push((a, b));
                if spec.dof.firstpair {
                    break 'outer;
                }
            }
        }
        let comp_fe0_small = |stop_at: usize| -> u64 {
            let stop_at = stop_at.max(1);
            if g_s <= stop_at {
                return g_s as u64;
            }
            let mut parent = [0u32; 64];
            for a in 0..g_s {
                parent[a] = a as u32;
            }
            let mut comps = g_s;
            for a in 0..g_s {
                for b in a + 1..g_s {
                    if tot_small.s_ss[a * g_s + b] < 0.0 && uf_union_stop(&mut parent[..g_s], a as u32, b as u32, &mut comps, stop_at) {
                        return stop_at as u64;
                    }
                }
            }
            comps as u64
        };
        let comp_fe0_l1 = |stop_at: usize| -> u64 {
            let stop_at = stop_at.max(1);
            if active_l1 <= stop_at {
                return active_l1 as u64;
            }
            let stayers = active_l1 - nl_keep;
            let stop_movers = if stop_at > stayers { stop_at - stayers } else { 1 };
            if nl_keep == 0 {
                return active_l1 as u64;
            }
            if nl_keep <= stop_movers {
                return (nl_keep + stayers).max(stop_at) as u64;
            }
            assert!(b_off.len() > n_segs_b && (b_off[n_segs_b] as usize) <= b_entries.len());
            let nnz_b_uf = b_off[n_segs_b] as usize;
            let do_pf_uf = nl_keep >= 8_192;
            #[inline(always)]
            unsafe fn uf_comp_fe0_l1_range<const PREF: bool>(
                s0: usize,
                s1: usize,
                nnz_b_uf: usize,
                nl_keep: usize,
                stop_at_comps: usize,
                bo_p: *const u32,
                be_p: *const u32,
                p_ptr: *mut u32,
            ) -> usize {
                let mut comps = nl_keep;
                // SAFETY: caller verified `s0 <= s1 <= n_segs_b`, `b_off`/`b_entries` bounds up to `nnz_b_uf`, vertices `< nl_keep`.
                unsafe {
                    let mut p0 = if s0 < s1 { *bo_p.add(s0) as usize } else { 0 };
                    'seg_loop: for s in s0..s1 {
                        let p1 = *bo_p.add(s + 1) as usize;
                        #[cfg(target_arch = "x86_64")]
                        if PREF && p0 + 25 < nnz_b_uf {
                            let pu0 = (*be_p.add(p0 + 24) >> 4) as usize;
                            let pu1 = (*be_p.add(p0 + 25) >> 4) as usize;
                            std::arch::x86_64::_mm_prefetch(p_ptr.add(pu0).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(p_ptr.add(pu1).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                        if p1 - p0 < 2 {
                            p0 = p1;
                            continue;
                        }
                        let u0 = *be_p.add(p0) >> 4;
                        let mut r0 = uf_find_fast(p_ptr, u0);
                        for idx in (p0 + 1)..p1 {
                            let v = *be_p.add(idx) >> 4;
                            debug_assert!((v as usize) < nl_keep);
                            if *p_ptr.add(v as usize) == r0 {
                                continue;
                            }
                            let rv = uf_find_fast(p_ptr, v);
                            if rv != r0 {
                                if r0 < rv {
                                    *p_ptr.add(rv as usize) = r0;
                                    *p_ptr.add(v as usize) = r0;
                                } else {
                                    *p_ptr.add(r0 as usize) = rv;
                                    *p_ptr.add(u0 as usize) = rv;
                                    r0 = rv;
                                }
                                comps -= 1;
                                if comps <= stop_at_comps {
                                    break 'seg_loop;
                                }
                            }
                        }
                        p0 = p1;
                    }
                }
                let _ = nnz_b_uf;
                comps
            }
            if pool.threads() > 1 && nl_keep >= 16_384 && n_segs_b >= 32_768 {
                let nt_u = pool.threads().min(4);
                let mut parts: Vec<(Vec<u32>, usize)> = par::par_map_strided(pool, nt_u, |t| {
                    let s0 = (t * n_segs_b) / nt_u;
                    let s1 = ((t + 1) * n_segs_b) / nt_u;
                    let mut p: Vec<u32> = match par::take_u32_uninit(nl_keep) {
                        Ok(mut v) => {
                            for (idx, slot) in v.iter_mut().enumerate() {
                                slot.write(idx as u32);
                            }
                            // SAFETY: every slot of `0..nl_keep` initialized above.
                            unsafe { par::assume_init(v) }
                        }
                        Err(_) => (0..nl_keep as u32).collect(),
                    };
                    // SAFETY: `s0 <= s1 <= n_segs_b`, `b_off`/`b_entries` bounds asserted above, vertices `< nl_keep == p.len()`.
                    let comps = unsafe {
                        uf_comp_fe0_l1_range::<true>(s0, s1, nnz_b_uf, nl_keep, 1, b_off.as_ptr(), b_entries.as_ptr(), p.as_mut_ptr())
                    };
                    (p, comps)
                });
                let min_idx = parts
                    .iter()
                    .enumerate()
                    .min_by_key(|&(_, (_, c))| *c)
                    .map_or(0, |(idx, _)| idx);
                let (mut parent, mut comps_movers) = parts.swap_remove(min_idx);
                if comps_movers <= stop_movers {
                    for (p_t, _) in parts {
                        par::recycle_u32(p_t);
                    }
                    par::recycle_u32(parent);
                    return (comps_movers + stayers).max(stop_at) as u64;
                }
                let mut stopped = false;
                for (p_t, _) in parts {
                    if !stopped {
                        for (u, &root) in p_t.iter().enumerate() {
                            if root != u as u32 && uf_union_stop(&mut parent, u as u32, root, &mut comps_movers, stop_movers) {
                                stopped = true;
                                break;
                            }
                        }
                    }
                    par::recycle_u32(p_t);
                }
                par::recycle_u32(parent);
                (comps_movers + stayers) as u64
            } else {
                let mut parent: Vec<u32> = match par::take_u32_uninit(nl_keep) {
                    Ok(mut v) => {
                        for (idx, slot) in v.iter_mut().enumerate() {
                            slot.write(idx as u32);
                        }
                        // SAFETY: every slot of `0..nl_keep` initialized above.
                        unsafe { par::assume_init(v) }
                    }
                    Err(_) => (0..nl_keep as u32).collect(),
                };
                // SAFETY: `b_off`/`b_entries` bounds asserted above, vertices `< nl_keep == parent.len()`.
                let comps_movers = unsafe {
                    if do_pf_uf {
                        uf_comp_fe0_l1_range::<true>(0, n_segs_b, nnz_b_uf, nl_keep, stop_movers, b_off.as_ptr(), b_entries.as_ptr(), parent.as_mut_ptr())
                    } else {
                        uf_comp_fe0_l1_range::<false>(0, n_segs_b, nnz_b_uf, nl_keep, stop_movers, b_off.as_ptr(), b_entries.as_ptr(), parent.as_mut_ptr())
                    }
                };
                par::recycle_u32(parent);
                (comps_movers + stayers).max(stop_at) as u64
            }
        };

        for (pair_idx, &(qa, qb)) in pairs.iter().enumerate() {
            let stop_at = if pair_idx > 0 {
                let mb = slots[qb].m.max(1);
                if (role_g(term_roles[qa]).min(role_g(term_roles[qb])) as u64) <= mb {
                    continue;
                }
                mb as usize
            } else {
                1usize
            };
            let ra = term_roles[qa];
            let rb = term_roles[qb];
            let (r_lo, r_hi) = match (ra, rb) {
                (PanelRole::Fe0, x) | (x, PanelRole::Fe0) => (PanelRole::Fe0, x),
                (PanelRole::Small, x) | (x, PanelRole::Small) => (PanelRole::Small, x),
                _ => unreachable!("invalid 3-FE role pair"),
            };
            let m_val = match (r_lo, r_hi) {
                (PanelRole::Fe0, PanelRole::Large1) => comp_fe0_l1(stop_at),
                (PanelRole::Fe0, PanelRole::Small) => comp_fe0_small(stop_at),
                (PanelRole::Small, PanelRole::Large1) => match mask_l1 {
                    Some(ref m) => components_small_large(g_s, m, stop_at),
                    None => connected_small_large_dof(g_s, active_l1, stop_at),
                },
                _ => unreachable!("duplicate panel roles"),
            };
            slots[qb].m = slots[qb].m.max(m_val);
            if pair_idx == 0 {
                slots[qb].exact = true;
            }
        }
    }

    let df_a_initial: u64 = slots.iter().map(|s| s.k).sum();
    let df_a_redundant: u64 = slots.iter().map(|s| s.m).sum();
    let dof = Dof {
        slots,
        df_a: df_a_initial - df_a_redundant,
        df_a_initial,
        df_a_redundant,
        df_a_nested: 0,
        groupvar: None,
    };

    let Some(cs) = build_col_stats_shifted(n_kept, r, &c0, &tot_small.sum_d, &tot_small.sum_d2, &tot_small.sum_raw2) else {
        par::recycle_u32(b_off);
        par::recycle_u32(b_entries);
        par::recycle_f64(b_inv_k);
        par::recycle_f64(n_mover_l);
        par::recycle_f64(s_ls_pad);
        par::recycle_f64(inv_diag);
        par::recycle_f64(rhs_keep);
        return Ok(None);
    };
    symmetrize_upper_in_place(&mut tot_small.g_xx, r);
    symmetrize_upper_in_place(&mut tot_small.b1_gram, r);

    let t_solve = Instant::now();
    let mut ss0 = Vec::with_capacity(r);
    let mut ss1 = Vec::with_capacity(r);
    for j in 0..r {
        let s0 = if cs.wss[j] > 1e-15 * tot_small.sum_raw2[j] { cs.wss[j] } else { 0.0 };
        ss0.push(s0);
        ss1.push((tot_small.g_xx[j * r + j] - tot_small.b1_gram[j * r + j]).max(0.0));
    }

    let solve_res = match r {
        1 => solve_factb_with_r::<1>(ks, ks_pad, nl_keep, m_keep, n_segs_b, s_ss_keep, s_ls_pad, n_mover_l, inv_diag, b_off, b_entries, b_inv_k, &rhs_keep, &ss1, &ss0, spec, pool, ctx),
        2 => solve_factb_with_r::<2>(ks, ks_pad, nl_keep, m_keep, n_segs_b, s_ss_keep, s_ls_pad, n_mover_l, inv_diag, b_off, b_entries, b_inv_k, &rhs_keep, &ss1, &ss0, spec, pool, ctx),
        3 => solve_factb_with_r::<3>(ks, ks_pad, nl_keep, m_keep, n_segs_b, s_ss_keep, s_ls_pad, n_mover_l, inv_diag, b_off, b_entries, b_inv_k, &rhs_keep, &ss1, &ss0, spec, pool, ctx),
        4 => solve_factb_with_r::<4>(ks, ks_pad, nl_keep, m_keep, n_segs_b, s_ss_keep, s_ls_pad, n_mover_l, inv_diag, b_off, b_entries, b_inv_k, &rhs_keep, &ss1, &ss0, spec, pool, ctx),
        _ => unreachable!("ols_panel only handles 1 <= r <= 4"),
    };
    par::recycle_f64(rhs_keep);
    let Some((iters, q_sym)) = solve_res? else {
        return Ok(None);
    };

    let Some((gram_s, ss_s)) = solve::compute_schur_gram(&tot_small.g_xx, &tot_small.b1_gram, &q_sym, Some(&ss0), r) else {
        return Ok(None);
    };
    let Some(res) = ols::finish_unadjusted_from_gram(
        n_kept,
        r - 1,
        num_singletons,
        true,
        spec,
        &dof,
        &cs,
        gram_s,
        &ss_s,
        iters.max(1),
    )?
    else {
        return Ok(None);
    };
    if ctx.verbose >= 2 {
        ctx.log(&format!(
            "{log_prefix} (n={n_kept}, sing={num_singletons}, nl={nl_keep}, b_segs={n_segs_b}, nnz_b={nnz_b}, ks={ks}, iters={iters}) in {:.4}s",
            t_solve.elapsed().as_secs_f64()
        ));
    }
    Ok(Some(PanelOlsOut {
        n_kept,
        num_singletons,
        dropped_0based,
        res,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::AbsorberKind;
    use crate::api::{AbsorbTerm, DofOptions, Family, FactorValues, Layout, Prep, Vce, WeightKind};
    use crate::par::with_pool;
    use crate::rng::SplitMix64;
    use crate::session::Session;

    fn mat_data<'a>(res: &'a EstResult, name: &str) -> &'a [f64] {
        &res.matrices.iter().find(|m| m.name == name).unwrap().data
    }

    fn scalar_val(res: &EstResult, name: &str) -> f64 {
        res.scalars.iter().find(|(k, _)| k == name).unwrap().1
    }

    #[allow(clippy::type_complexity)]
    fn gen_panel(
        n_workers: usize,
        g_firm: usize,
        g_occ: Option<usize>,
        r: usize,
        const_col: bool,
        seed: u64,
    ) -> (Vec<u32>, Vec<u8>, Vec<u32>, Option<Vec<u32>>, Vec<f64>, usize, usize, usize, usize, usize) {
        let mut rng = SplitMix64::new(seed);
        let g_year = 6usize;
        let has_l2 = g_occ.is_some();
        let g_occ_val = g_occ.unwrap_or(0);
        let g_firm_main = g_firm - 3;
        let mut fu0 = Vec::new();
        let mut fu_s = Vec::new();
        let mut fu_l1 = Vec::new();
        let mut fu_l2 = if has_l2 { Some(Vec::new()) } else { None };
        let mut model = Vec::new();

        for w in 0..n_workers {
            // Worker 0: 1 row (fe0 singleton), Worker 1: 2 rows with one unique-firm row -> cascades!
            let t_len = if w == 0 {
                1usize
            } else if w == 1 {
                2usize
            } else {
                4 + (rng.next_u64() as usize % 5)
            };
            let is_stayer = w >= 2 && (w % 3 == 0);
            let stayer_firm = 2 + (w % (g_firm_main - 2).max(1));
            let isolated_comp = w >= n_workers - 6; // second disconnected component using firm g_firm-1 / g_firm-2
            for t in 0..t_len {
                fu0.push(w as u32);
                let yr = ((w + t) % g_year) as u8;
                fu_s.push(yr);
                let firm = if w == 0 {
                    0u32
                } else if w == 1 && t == 0 {
                    1u32 // singleton firm 1 -> cascading drop of w == 1!
                } else if isolated_comp {
                    (g_firm - 2 + ((w + t) & 1)) as u32
                } else if is_stayer {
                    stayer_firm as u32
                } else {
                    (2 + (rng.next_u64() as usize % (g_firm_main - 2).max(1))) as u32
                };
                fu_l1.push(firm);
                if let Some(ref mut fl2) = fu_l2 {
                    let occ = if isolated_comp {
                        (g_occ_val - 2 + ((w + t) & 1)) as u32
                    } else if is_stayer {
                        ((w * 3) % (g_occ_val - 2).max(1)) as u32
                    } else {
                        (rng.next_u64() as usize % (g_occ_val - 2).max(1)) as u32
                    };
                    fl2.push(occ);
                }
                let w_eff = (w as f64) * 0.01;
                let f_eff = (firm as f64) * 0.02;
                let y_eff = (yr as f64) * 0.1;
                let o_eff = fu_l2.as_ref().map_or(0.0, |v| (*v.last().unwrap() as f64) * 0.05);
                let mut x_vals = [0.0f64; 3];
                for j in 0..(r - 1) {
                    x_vals[j] = if const_col && j + 1 == r - 1 {
                        3.5
                    } else {
                        ((rng.next_u64() % 1000) as f64) * 0.01 + 0.1 * ((j + 1) as f64) * (yr as f64)
                    };
                }
                let eps = ((rng.next_u64() % 1000) as f64 - 499.5) * 0.004;
                let y = 1.0 + w_eff + f_eff + y_eff + o_eff + 0.7 * x_vals[0] - 0.3 * x_vals[1] + 0.2 * x_vals[2] + eps;
                model.push(y);
                for j in 0..(r - 1) {
                    model.push(x_vals[j]);
                }
            }
        }
        let n = fu0.len();
        (fu0, fu_s, fu_l1, fu_l2, model, n, g_year, g_firm, g_occ_val, n_workers)
    }

    fn verify_panel_case(has_l2: bool, small_first: bool, r: usize, const_col: bool, dof_opts: DofOptions, expect_some: bool) {
        let g_occ = if has_l2 { Some(18) } else { None };
        verify_panel_case_with(260, 40, g_occ, small_first, r, const_col, dof_opts, expect_some);
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_panel_case_with(
        n_workers: usize,
        g_firm: usize,
        g_occ: Option<usize>,
        small_first: bool,
        r: usize,
        const_col: bool,
        dof_opts: DofOptions,
        expect_some: bool,
    ) {
        let has_l2 = g_occ.is_some();
        let (fu0, fu_s, fu_l1, fu_l2, model, n, g_year, g_firm, g_occ_v, _nw) = gen_panel(n_workers, g_firm, g_occ, r, const_col, 0x9988_7766_5544_3322 + r as u64);

        // Reference `Session::prepare + ols` in exact matching absorb order.
        let mut cnt_s = vec![0u32; g_year];
        for &c in &fu_s {
            cnt_s[c as usize] += 1;
        }
        let mut cnt_l1 = vec![0u32; g_firm];
        for &c in &fu_l1 {
            cnt_l1[c as usize] += 1;
        }
        let cnt_l2 = fu_l2.as_ref().map(|v| {
            let mut c2 = vec![0u32; g_occ_v];
            for &x in v {
                c2[x as usize] += 1;
            }
            c2
        });
        let f0_f64: Vec<f64> = fu0.iter().map(|&v| v as f64).collect();
        let fs_f64: Vec<f64> = fu_s.iter().map(|&v| v as f64).collect();
        let fl1_f64: Vec<f64> = fu_l1.iter().map(|&v| v as f64).collect();
        let fl2_f64 = fu_l2.as_ref().map(|v| v.iter().map(|&x| x as f64).collect::<Vec<f64>>());

        let (roles, fac_f64): (Vec<PanelRole>, Vec<&[f64]>) = match (has_l2, small_first) {
            (false, false) => (vec![PanelRole::Fe0, PanelRole::Large1, PanelRole::Small], vec![&f0_f64, &fl1_f64, &fs_f64]),
            (false, true) => (vec![PanelRole::Fe0, PanelRole::Small, PanelRole::Large1], vec![&f0_f64, &fs_f64, &fl1_f64]),
            (true, false) => (
                vec![PanelRole::Fe0, PanelRole::Large1, PanelRole::Small, PanelRole::Large2],
                vec![&f0_f64, &fl1_f64, &fs_f64, fl2_f64.as_deref().unwrap()],
            ),
            (true, true) => (
                vec![PanelRole::Fe0, PanelRole::Small, PanelRole::Large1, PanelRole::Large2],
                vec![&f0_f64, &fs_f64, &fl1_f64, fl2_f64.as_deref().unwrap()],
            ),
        };
        let nfac = roles.len();
        let absorb: Vec<AbsorbTerm> = (0..nfac)
            .map(|i| AbsorbTerm {
                factors: vec![i],
                intercept: true,
                slopes: Vec::new(),
                save: false,
            })
            .collect();
        let spec = Spec {
            dof: dof_opts,
            tol: 1e-10,
            maxiter: 500,
            ..Spec::default()
        };
        let prep = Prep {
            n,
            factors: fac_f64.into_iter().map(FactorValues::Num).collect(),
            absorb,
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let ctx1 = Ctx::quiet(1);
        let mut sess = Session::prepare_with(prep, &ctx1, AbsorberKind::Fast).unwrap();
        let kept_idx: Vec<usize> = sess.kept_index().iter().map(|&i| i as usize).collect();
        let cols_ref: Vec<Vec<f64>> = (0..r).map(|j| kept_idx.iter().map(|&i| model[i * r + j]).collect()).collect();
        let col_slices: Vec<&[f64]> = cols_ref.iter().map(Vec::as_slice).collect();
        let kept_rows = sess.gather(&col_slices, &ctx1).unwrap();
        let dropped_ref: Vec<u32> = sess.keep().iter().enumerate().filter(|&(_, &k)| !k).map(|(i, _)| i as u32).collect();
        let res_ref = sess.ols(kept_rows, &Layout::ols(r - 1), &spec, &ctx1).unwrap();

        let mut seg_off = Vec::new();
        if n > 0 {
            seg_off.push(0u32);
            for i in 1..n {
                if fu0[i] != fu0[i - 1] {
                    seg_off.push(i as u32);
                }
            }
            seg_off.push(n as u32);
        }
        let has_sing0 = (0..n).any(|i| (i == 0 || fu0[i] != fu0[i - 1]) && (i + 1 == n || fu0[i] != fu0[i + 1]));

        let mut det = Vec::new();
        for &th in &[1usize, 4, 8, 16] {
            let ctx = Ctx::quiet(th);
            let res_opt = with_pool(th, |pool| {
                solve_panel_eisenstat(
                    n,
                    seg_off.clone(),
                    fu_s.clone(),
                    fu_l1.clone(),
                    fu_l2.clone(),
                    cnt_s.clone(),
                    cnt_l1.clone(),
                    cnt_l2.clone(),
                    has_sing0,
                    model.clone(),
                    r,
                    &roles,
                    true,
                    &spec,
                    0,
                    pool,
                    &ctx,
                )
            })
            .unwrap()
            .unwrap();
            if !expect_some {
                assert!(res_opt.is_none(), "expected fallback None for T={th} has_l2={has_l2} r={r}");
                return;
            }
            let out = res_opt.expect("panel solve succeeds");

            assert_eq!(out.n_kept, sess.n(), "n_kept mismatch");
            assert_eq!(out.num_singletons, sess.num_singletons(), "singletons mismatch");
            assert_eq!(out.dropped_0based, dropped_ref, "dropped_0based mismatch");
            assert_eq!(mat_data(&out.res, "dof_table"), mat_data(&res_ref, "dof_table"), "dof_table mismatch");
            assert_eq!(out.res.status, res_ref.status, "status mismatch");

            for mname in ["b", "V"] {
                let err = mat_data(&out.res, mname)
                    .iter()
                    .zip(mat_data(&res_ref, mname))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(err < 1e-10, "T={th} has_l2={has_l2} r={r} {mname} err={err:e}");
            }
            for sname in ["N", "df_a", "df_r", "tss", "rss", "r2", "r2_within", "F"] {
                let rv = scalar_val(&res_ref, sname);
                let pv = scalar_val(&out.res, sname);
                if rv.is_nan() && pv.is_nan() {
                    continue;
                }
                let err = (pv - rv).abs();
                let tol = 1e-10 * rv.abs().max(1.0);
                assert!(err <= tol, "T={th} has_l2={has_l2} r={r} {sname}: {pv} vs {rv}");
            }
            det.push(out.res);
        }
        for t in 1..det.len() {
            assert_eq!(mat_data(&det[0], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>(), mat_data(&det[t], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(mat_data(&det[0], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>(), mat_data(&det[t], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            for (k, v) in &det[0].scalars {
                let ov = scalar_val(&det[t], k);
                if v.is_nan() && ov.is_nan() {
                    continue;
                }
                assert_eq!(v.to_bits(), ov.to_bits(), "det scalar {k}");
            }
        }
    }

    #[test]
    fn ols_panel_parity_and_determinism_3fe_and_4fe() {
        for small_first in [false, true] {
            for r in [1usize, 2, 4] {
                verify_panel_case(false, small_first, r, false, DofOptions::default(), true);
                verify_panel_case(true, small_first, r, false, DofOptions::default(), true);
            }
        }
        verify_panel_case(true, false, 2, true, DofOptions::default(), true);
        verify_panel_case(true, false, 4, true, DofOptions::default(), false);
        verify_panel_case(true, false, 2, false, DofOptions { clusters: true, continuous: true, pairwise: false, firstpair: true }, true);
        verify_panel_case(true, false, 2, false, DofOptions { clusters: true, continuous: true, pairwise: false, firstpair: false }, true);
    }

    fn verify_4fe_regime_case(n_workers: usize, g_firm: usize, g_occ: usize, seed: u64) {
        let mut rng = SplitMix64::new(seed);
        let g_year = 6usize;
        let r = 2usize;
        let mut fu0 = Vec::with_capacity(n_workers * g_year);
        let mut fu_s = Vec::with_capacity(n_workers * g_year);
        let mut fu_l1 = Vec::with_capacity(n_workers * g_year);
        let mut fu_l2 = Vec::with_capacity(n_workers * g_year);
        let mut model = Vec::with_capacity(n_workers * g_year * r);

        for w in 0..n_workers {
            let f0 = w % g_firm;
            let o0 = w % g_occ;
            let is_stayer = w % 3 == 0;
            let f1 = if is_stayer { f0 } else { (f0 + 1 + (rng.next_u64() as usize % (g_firm - 1))) % g_firm };
            let o1 = if is_stayer { o0 } else { (o0 + 1 + (rng.next_u64() as usize % (g_occ - 1))) % g_occ };
            for t in 0..g_year {
                let yr = ((w + t) % g_year) as u8;
                let (firm, occ) = if t < 3 { (f0, o0) } else { (f1, o1) };
                fu0.push(w as u32);
                fu_s.push(yr);
                fu_l1.push(firm as u32);
                fu_l2.push(occ as u32);
                let x = ((rng.next_u64() % 1000) as f64) * 0.01 + 0.1 * (yr as f64);
                let eps = ((rng.next_u64() % 1000) as f64 - 499.5) * 0.004;
                let y = 1.0 + (w as f64) * 0.01 + (firm as f64) * 0.02 + (yr as f64) * 0.1 + (occ as f64) * 0.05 + 0.7 * x + eps;
                model.push(y);
                model.push(x);
            }
        }
        let n = fu0.len();
        let mut cnt_s = vec![0u32; g_year];
        for &c in &fu_s {
            cnt_s[c as usize] += 1;
        }
        let mut cnt_l1 = vec![0u32; g_firm];
        for &c in &fu_l1 {
            cnt_l1[c as usize] += 1;
        }
        let mut cnt_l2 = vec![0u32; g_occ];
        for &c in &fu_l2 {
            cnt_l2[c as usize] += 1;
        }
        let f0_f64: Vec<f64> = fu0.iter().map(|&v| v as f64).collect();
        let fs_f64: Vec<f64> = fu_s.iter().map(|&v| v as f64).collect();
        let fl1_f64: Vec<f64> = fu_l1.iter().map(|&v| v as f64).collect();
        let fl2_f64: Vec<f64> = fu_l2.iter().map(|&v| v as f64).collect();
        let roles = vec![PanelRole::Fe0, PanelRole::Large1, PanelRole::Small, PanelRole::Large2];
        let absorb: Vec<AbsorbTerm> = (0..4)
            .map(|i| AbsorbTerm {
                factors: vec![i],
                intercept: true,
                slopes: Vec::new(),
                save: false,
            })
            .collect();
        let spec = Spec {
            dof: DofOptions::default(),
            tol: 1e-10,
            maxiter: 500,
            ..Spec::default()
        };
        let prep = Prep {
            n,
            factors: vec![FactorValues::Num(&f0_f64), FactorValues::Num(&fl1_f64), FactorValues::Num(&fs_f64), FactorValues::Num(&fl2_f64)],
            absorb,
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let ctx1 = Ctx::quiet(1);
        let mut sess = Session::prepare_with(prep, &ctx1, AbsorberKind::Fast).unwrap();
        let kept_idx: Vec<usize> = sess.kept_index().iter().map(|&i| i as usize).collect();
        let cols_ref: Vec<Vec<f64>> = (0..r).map(|j| kept_idx.iter().map(|&i| model[i * r + j]).collect()).collect();
        let col_slices: Vec<&[f64]> = cols_ref.iter().map(Vec::as_slice).collect();
        let kept_rows = sess.gather(&col_slices, &ctx1).unwrap();
        let res_ref = sess.ols(kept_rows, &Layout::ols(r - 1), &spec, &ctx1).unwrap();

        let mut seg_off = Vec::with_capacity(n_workers + 1);
        seg_off.push(0u32);
        for i in 1..n {
            if fu0[i] != fu0[i - 1] {
                seg_off.push(i as u32);
            }
        }
        seg_off.push(n as u32);

        let mut det = Vec::new();
        for &th in &[1usize, 4, 8, 16] {
            let ctx = Ctx::quiet(th);
            let out = with_pool(th, |pool| {
                solve_panel_eisenstat(
                    n,
                    seg_off.clone(),
                    fu_s.clone(),
                    fu_l1.clone(),
                    Some(fu_l2.clone()),
                    cnt_s.clone(),
                    cnt_l1.clone(),
                    Some(cnt_l2.clone()),
                    false,
                    model.clone(),
                    r,
                    &roles,
                    true,
                    &spec,
                    0,
                    pool,
                    &ctx,
                )
            })
            .unwrap()
            .unwrap()
            .expect("4-FE L2 regime panel solve succeeds");
            assert_eq!(out.n_kept, sess.n());
            assert_eq!(mat_data(&out.res, "dof_table"), mat_data(&res_ref, "dof_table"));
            for mname in ["b", "V"] {
                let err = mat_data(&out.res, mname)
                    .iter()
                    .zip(mat_data(&res_ref, mname))
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f64, f64::max);
                assert!(err < 1e-10, "T={th} g_occ={g_occ} {mname} err={err:e}");
            }
            for sname in ["N", "df_a", "df_r", "tss", "rss", "r2", "r2_within", "F"] {
                let rv = scalar_val(&res_ref, sname);
                let pv = scalar_val(&out.res, sname);
                if rv.is_nan() && pv.is_nan() {
                    continue;
                }
                let err = (pv - rv).abs();
                let tol = 1e-10 * rv.abs().max(1.0);
                assert!(err <= tol, "T={th} g_occ={g_occ} {sname}: {pv} vs {rv}");
            }
            det.push(out.res);
        }
        for t in 1..det.len() {
            assert_eq!(
                mat_data(&det[0], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mat_data(&det[t], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                mat_data(&det[0], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mat_data(&det[t], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            for (k, v) in &det[0].scalars {
                let ov = scalar_val(&det[t], k);
                if v.is_nan() && ov.is_nan() {
                    continue;
                }
                assert_eq!(v.to_bits(), ov.to_bits(), "det scalar {k}");
            }
        }
    }

    #[test]
    fn ols_panel_4fe_l2_regimes_parity_and_determinism() {
        // Exercises all three L2 storage/merge regimes in `BktLayout::new`:
        // g_l2 <= 256 (`direct_l2_pairs`), 256 < g_l2 <= 1024 (`direct_l2_nodes`), and g_l2 > 1024 (bucketed L2).
        verify_panel_case(true, false, 2, false, DofOptions::default(), true);
        verify_4fe_regime_case(1_600, 60, 120, 0x1122_3344_5566_7788);
        verify_4fe_regime_case(2_400, 60, 320, 0x2233_4455_6677_8899);
        verify_4fe_regime_case(4_000, 60, 1_100, 0x3344_5566_7788_99AA);
    }

    #[test]
    fn ols_panel_factorized_b_parity_and_determinism() {
        for small_first in [false, true] {
            for r in [1usize, 2, 4] {
                let mut rng = SplitMix64::new(0x5152_6364_7576_8788 + r as u64 + if small_first { 99 } else { 0 });
                let nw = 2_400usize;
                let g_year = 10usize;
                let g_core_firm = 360usize;
                let n_sing_firms = 60usize;
                let g_firm = g_core_firm + n_sing_firms;
                let mut fu0 = Vec::with_capacity(nw * g_year);
                let mut fu_s = Vec::with_capacity(nw * g_year);
                let mut fu_l1 = Vec::with_capacity(nw * g_year);
                let mut model = Vec::with_capacity(nw * g_year * r);

                // Leave firm 0 as a pure stayer firm (occupied exclusively by stayers in worker 0..10),
                // and make remaining workers high-mobility across firms 1..g_core_firm (plus singleton firms
                // at t == 0 to exercise consecutive `!full_seg` segments in the FactB fallback path).
                let pure_stayer_workers = 10usize;
                for w in 0..nw {
                    let base_f = 1 + (w % (g_core_firm - 1));
                    let f1 = 1 + ((w * 7 + 3) % (g_core_firm - 1));
                    let f2 = 1 + ((w * 13 + 11) % (g_core_firm - 1));
                    // Mix balanced (0..10) and multiple unbalanced (< 10) spells hitting the same firms.
                    let t_range = if w < pure_stayer_workers || w % 5 < 3 {
                        0..g_year
                    } else if w % 5 == 3 {
                        0..7
                    } else {
                        2..9
                    };
                    for t in t_range {
                        let f = if w < pure_stayer_workers {
                            0
                        } else if w >= 100 && w < 100 + n_sing_firms && t == 0 {
                            g_core_firm + (w - 100)
                        } else if w % 25 == 0 {
                            base_f
                        } else if t < 3 {
                            base_f
                        } else if t < 7 {
                            f1
                        } else {
                            f2
                        };
                        fu0.push(w as u32);
                        fu_s.push(t as u8);
                        fu_l1.push(f as u32);
                        let wf = ((w as f64) * 0.013).sin();
                        let sf = ((t as f64) * 0.37).cos();
                        let ff = ((f as f64) * 0.19).sin();
                        if r == 1 {
                            model.push(0.4 * wf - 0.25 * sf + 0.35 * ff + 0.15 * (rng.next_f64() - 0.5));
                        } else {
                            let mut xs = [0.0f64; 3];
                            for j in 0..(r - 1) {
                                xs[j] = 0.3 * (rng.next_f64() - 0.5) + 0.2 * sf + 0.25 * ff + 0.1 * ((j + 1) as f64) * wf;
                            }
                            let y = 0.7 * wf - 0.35 * sf + 0.5 * ff + (0..r - 1).map(|j| (0.4 + 0.1 * j as f64) * xs[j]).sum::<f64>() + 0.2 * (rng.next_f64() - 0.5);
                            model.push(y);
                            for &xv in &xs[..r - 1] {
                                model.push(xv);
                            }
                        }
                    }
                }
                let n = fu0.len();
                let mut cnt_s = vec![0u32; g_year];
                for &c in &fu_s {
                    cnt_s[c as usize] += 1;
                }
                let mut cnt_l1 = vec![0u32; g_firm];
                for &c in &fu_l1 {
                    cnt_l1[c as usize] += 1;
                }
                let f0_f64: Vec<f64> = fu0.iter().map(|&v| v as f64).collect();
                let fs_f64: Vec<f64> = fu_s.iter().map(|&v| v as f64).collect();
                let fl1_f64: Vec<f64> = fu_l1.iter().map(|&v| v as f64).collect();
                let (roles, fac_f64): (Vec<PanelRole>, Vec<&[f64]>) = if small_first {
                    (vec![PanelRole::Fe0, PanelRole::Small, PanelRole::Large1], vec![&f0_f64, &fs_f64, &fl1_f64])
                } else {
                    (vec![PanelRole::Fe0, PanelRole::Large1, PanelRole::Small], vec![&f0_f64, &fl1_f64, &fs_f64])
                };
                let absorb: Vec<AbsorbTerm> = (0..3)
                    .map(|i| AbsorbTerm {
                        factors: vec![i],
                        intercept: true,
                        slopes: Vec::new(),
                        save: false,
                    })
                    .collect();
                let spec = Spec {
                    dof: DofOptions::default(),
                    tol: 1e-10,
                    maxiter: 500,
                    ..Spec::default()
                };
                let prep = Prep {
                    n,
                    factors: fac_f64.into_iter().map(FactorValues::Num).collect(),
                    absorb,
                    slope_vars: Vec::new(),
                    weights: None,
                    weight_kind: WeightKind::None,
                    vce: Vce::Unadjusted,
                    drop_singletons: true,
                    family: Family::Gaussian,
                    y_for_sep: None,
                    sep_fe: false,
                };
                let ctx1 = Ctx::quiet(1);
                let mut sess = Session::prepare_with(prep, &ctx1, AbsorberKind::Fast).unwrap();
                let kept_idx: Vec<usize> = sess.kept_index().iter().map(|&i| i as usize).collect();
                let cols_ref: Vec<Vec<f64>> = (0..r).map(|j| kept_idx.iter().map(|&i| model[i * r + j]).collect()).collect();
                let col_slices: Vec<&[f64]> = cols_ref.iter().map(Vec::as_slice).collect();
                let kept_rows = sess.gather(&col_slices, &ctx1).unwrap();
                let dropped_ref: Vec<u32> = sess.keep().iter().enumerate().filter(|&(_, &k)| !k).map(|(i, _)| i as u32).collect();
                let res_ref = sess.ols(kept_rows, &Layout::ols(r - 1), &spec, &ctx1).unwrap();

                let mut seg_off = Vec::with_capacity(nw + 1);
                seg_off.push(0u32);
                for i in 1..n {
                    if fu0[i] != fu0[i - 1] {
                        seg_off.push(i as u32);
                    }
                }
                seg_off.push(n as u32);
                let has_sing0 = false;

                let mut det = Vec::new();
                for &th in &[1usize, 4, 8, 16] {
                    let ctx = Ctx::quiet(th);
                    let out = with_pool(th, |pool| {
                        solve_panel_factorized_b(
                            n,
                            seg_off.clone(),
                            fu_s.clone(),
                            fu_l1.clone(),
                            cnt_s.clone(),
                            cnt_l1.clone(),
                            has_sing0,
                            model.clone(),
                            r,
                            &roles,
                            true,
                            &spec,
                            pool,
                            &ctx,
                        )
                    })
                    .unwrap()
                    .unwrap()
                    .expect("factorized-B panel solve succeeds");
                    assert_eq!(out.n_kept, sess.n());
                    assert_eq!(out.num_singletons, sess.num_singletons());
                    assert_eq!(out.dropped_0based, dropped_ref);
                    assert_eq!(mat_data(&out.res, "dof_table"), mat_data(&res_ref, "dof_table"));
                    for mname in ["b", "V"] {
                        let err = mat_data(&out.res, mname)
                            .iter()
                            .zip(mat_data(&res_ref, mname))
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f64, f64::max);
                        assert!(err < 1e-10, "T={th} small_first={small_first} r={r} {mname} err={err:e}");
                    }
                    for sname in ["N", "df_a", "df_r", "tss", "rss", "r2", "r2_within", "F"] {
                        let rv = scalar_val(&res_ref, sname);
                        let pv = scalar_val(&out.res, sname);
                        if rv.is_nan() && pv.is_nan() {
                            continue;
                        }
                        let err = (pv - rv).abs();
                        let tol = 1e-10 * rv.abs().max(1.0);
                        assert!(err <= tol, "T={th} small_first={small_first} r={r} {sname}: {pv} vs {rv}");
                    }
                    det.push(out.res);
                }
                for t in 1..det.len() {
                    assert_eq!(
                        mat_data(&det[0], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        mat_data(&det[t], "b").iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                    assert_eq!(
                        mat_data(&det[0], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        mat_data(&det[t], "V").iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    );
                    for (k, v) in &det[0].scalars {
                        let ov = scalar_val(&det[t], k);
                        if v.is_nan() && ov.is_nan() {
                            continue;
                        }
                        assert_eq!(v.to_bits(), ov.to_bits(), "det scalar {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_panel_node64_u16_saturation_fallback() {
        let n_workers = 66_000usize;
        let g_s = 4usize;
        let g_l1 = 6usize;
        let r = 2usize;
        let n = n_workers * g_s;
        let mut rng = SplitMix64::new(0x5A70_6416);

        let mut fu0 = Vec::with_capacity(n);
        let mut fu_s = Vec::with_capacity(n);
        let mut fu_l1 = Vec::with_capacity(n);
        let mut model = Vec::with_capacity(n * r);
        let mut seg_off = Vec::with_capacity(n_workers + 1);
        seg_off.push(0u32);
        let mut cnt_s = vec![0u32; g_s];
        let mut cnt_l1 = vec![0u32; g_l1];

        for w in 0..n_workers {
            for t in 0..g_s {
                let yr = t as u8;
                // Firm 0 receives 66,000 balanced mover observations in year 0 -> saturates `bal_cnt[0]: u16`,
                // while remaining <= `max_p64_raw = 65_535 * 2 = 131_070` so `PanelNode64` runs and triggers fallback.
                let firm = if t == 0 { 0u32 } else { (1 + ((w + t) % (g_l1 - 1))) as u32 };
                fu0.push(w as u32);
                fu_s.push(yr);
                fu_l1.push(firm);
                cnt_s[yr as usize] += 1;
                cnt_l1[firm as usize] += 1;
                let x = ((rng.next_u64() % 1000) as f64) * 0.01 + 0.25 * (t as f64);
                let eps = ((rng.next_u64() % 1000) as f64 - 499.5) * 0.002;
                let y = 1.0 + (w as f64) * 1e-4 + (firm as f64) * 0.15 + (yr as f64) * 0.3 + 0.8 * x + eps;
                model.push(y);
                model.push(x);
            }
            seg_off.push(((w + 1) * g_s) as u32);
        }

        let f0_f64: Vec<f64> = fu0.iter().map(|&v| v as f64).collect();
        let fs_f64: Vec<f64> = fu_s.iter().map(|&v| v as f64).collect();
        let fl1_f64: Vec<f64> = fu_l1.iter().map(|&v| v as f64).collect();
        let roles = [PanelRole::Fe0, PanelRole::Large1, PanelRole::Small];
        let spec = Spec {
            dof: DofOptions {
                pairwise: true,
                firstpair: false,
                ..DofOptions::default()
            },
            tol: 1e-10,
            maxiter: 500,
            ..Spec::default()
        };
        let prep = Prep {
            n,
            factors: vec![FactorValues::Num(&f0_f64), FactorValues::Num(&fl1_f64), FactorValues::Num(&fs_f64)],
            absorb: (0..3)
                .map(|i| AbsorbTerm {
                    factors: vec![i],
                    intercept: true,
                    slopes: Vec::new(),
                    save: false,
                })
                .collect(),
            slope_vars: Vec::new(),
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let ctx1 = Ctx::quiet(1);
        let mut sess = Session::prepare_with(prep, &ctx1, AbsorberKind::Fast).unwrap();
        let cols_ref: Vec<Vec<f64>> = (0..r)
            .map(|j| sess.kept_index().iter().map(|&i| model[(i as usize) * r + j]).collect())
            .collect();
        let col_slices: Vec<&[f64]> = cols_ref.iter().map(Vec::as_slice).collect();
        let kept_rows = sess.gather(&col_slices, &ctx1).unwrap();
        let res_ref = sess.ols(kept_rows, &Layout::ols(r - 1), &spec, &ctx1).unwrap();

        for use_factb in [false, true] {
            let mut det = Vec::new();
            for &th in &[1usize, 4] {
                let ctx = Ctx::quiet(th);
                let out = with_pool(th, |pool| {
                    if use_factb {
                        solve_panel_factorized_b(
                            n,
                            seg_off.clone(),
                            fu_s.clone(),
                            fu_l1.clone(),
                            cnt_s.clone(),
                            cnt_l1.clone(),
                            false,
                            model.clone(),
                            r,
                            &roles,
                            true,
                            &spec,
                            pool,
                            &ctx,
                        )
                    } else {
                        solve_panel_eisenstat(
                            n,
                            seg_off.clone(),
                            fu_s.clone(),
                            fu_l1.clone(),
                            None,
                            cnt_s.clone(),
                            cnt_l1.clone(),
                            None,
                            false,
                            model.clone(),
                            r,
                            &roles,
                            true,
                            &spec,
                            0,
                            pool,
                            &ctx,
                        )
                    }
                })
                .unwrap()
                .unwrap()
                .expect("saturation fallback panel solve succeeds");
                assert_eq!(out.n_kept, sess.n());
                assert_eq!(mat_data(&out.res, "dof_table"), mat_data(&res_ref, "dof_table"));
                for mname in ["b", "V"] {
                    let err = mat_data(&out.res, mname)
                        .iter()
                        .zip(mat_data(&res_ref, mname))
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f64, f64::max);
                    assert!(err < 1e-10, "use_factb={use_factb} T={th} {mname} err={err:e}");
                }
                det.push(out.res);
            }
            for mname in ["b", "V"] {
                assert_eq!(
                    mat_data(&det[0], mname).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    mat_data(&det[1], mname).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "use_factb={use_factb} det {mname}"
                );
            }
        }
    }

    #[test]
    fn panel_xor_cascading_4fe_singleton_peeling_parity() {
        let r = 2usize;
        let g_s = 6usize;
        let g_l1 = 12usize;
        let g_l2 = 12usize;

        let mut fu_s = Vec::new();
        let mut fu_l1 = Vec::new();
        let mut fu_l2 = Vec::new();
        let mut obs_fe0 = Vec::new();
        let mut add_obs = |fe0: u32, s: u8, l1: u32, l2: u32| {
            obs_fe0.push(fe0);
            fu_s.push(s);
            fu_l1.push(l1);
            fu_l2.push(l2);
        };

        // Dense 2-core component over fe0 in 0..24, s in 0..4, l1 in 0..8, l2 in 0..8.
        for fe0 in 0..24u32 {
            for t in 0..3u32 {
                let s = ((fe0 + t) % 4) as u8;
                let l1 = (fe0 + t) % 8;
                let l2 = (fe0 * 3 + t) % 8;
                add_obs(fe0, s, l1, l2);
            }
        }
        // Cascading singleton chain crossing fe0 -> l1 -> l2 -> s -> fe0 over multiple waves:
        add_obs(24, 5, 8, 10);
        add_obs(25, 5, 8, 8);
        add_obs(25, 4, 9, 9);
        add_obs(26, 4, 9, 9);
        add_obs(26, 0, 0, 8);
        add_obs(27, 4, 10, 10);
        add_obs(27, 5, 11, 0);
        add_obs(28, 5, 10, 11);
        add_obs(28, 1, 11, 11);

        let mut order: Vec<usize> = (0..obs_fe0.len()).collect();
        order.sort_by_key(|&i| obs_fe0[i]);
        let n = order.len();
        let fu_s: Vec<u8> = order.iter().map(|&i| fu_s[i]).collect();
        let fu_l1: Vec<u32> = order.iter().map(|&i| fu_l1[i]).collect();
        let fu_l2: Vec<u32> = order.iter().map(|&i| fu_l2[i]).collect();
        let obs_fe0: Vec<u32> = order.iter().map(|&i| obs_fe0[i]).collect();
        let mut seg_off = Vec::new();
        seg_off.push(0);
        for i in 1..n {
            if obs_fe0[i] != obs_fe0[i - 1] {
                seg_off.push(i as u32);
            }
        }
        seg_off.push(n as u32);

        let mut model = Vec::with_capacity(n * r);
        let mut cnt_s = vec![0u32; g_s];
        let mut cnt_l1 = vec![0u32; g_l1];
        let mut cnt_l2 = vec![0u32; g_l2];
        let mut xor_s = [0u32; 64];
        let mut xor_l1 = vec![0u32; g_l1];
        let mut xor_l2 = vec![0u32; g_l2];
        for i in 0..n {
            let iu = i as u32;
            cnt_s[fu_s[i] as usize] += 1;
            xor_s[fu_s[i] as usize] ^= iu;
            cnt_l1[fu_l1[i] as usize] += 1;
            xor_l1[fu_l1[i] as usize] ^= iu;
            cnt_l2[fu_l2[i] as usize] += 1;
            xor_l2[fu_l2[i] as usize] ^= iu;
            let x = ((i * 7 + 3) % 19) as f64 * 0.25 - 1.5;
            let y = 1.25 * x + (((i * 11 + 5) % 13) as f64 - 6.0) * 0.1 + 0.05 * f64::from(fu_s[i]);
            model.push(y);
            model.push(x);
        }

        let roles = [PanelRole::Fe0, PanelRole::Small, PanelRole::Large1, PanelRole::Large2];
        let spec = Spec {
            tol: 1e-12,
            maxiter: 500,
            ..Spec::default()
        };
        let bufs = RawBufs {
            fu_s: Some(fu_s.clone()),
            fu_l1: Some(fu_l1.clone()),
            fu_l2: Some(fu_l2.clone()),
            model: Some(model.clone()),
        };

        let mut prep_ref: Option<(Vec<u32>, usize)> = None;
        let mut det = Vec::new();
        for &th in &[1usize, 4] {
            let ctx = Ctx::quiet(th);
            with_pool(th, |pool| {
                let mut cs_a = cnt_s.clone();
                let mut cl1_a = cnt_l1.clone();
                let mut cl2_a = cnt_l2.clone();
                let pa = prepare_panel_maps(
                    n,
                    &seg_off,
                    &bufs,
                    &mut cs_a,
                    &mut cl1_a,
                    Some(&mut cl2_a),
                    None,
                    None,
                    None,
                    true,
                    r,
                    4,
                    true,
                    &spec,
                    pool,
                    false,
                )
                .unwrap()
                .expect("prepare_panel_maps without xor");

                let mut cs_b = cnt_s.clone();
                let mut cl1_b = cnt_l1.clone();
                let mut cl2_b = cnt_l2.clone();
                let pb = prepare_panel_maps(
                    n,
                    &seg_off,
                    &bufs,
                    &mut cs_b,
                    &mut cl1_b,
                    Some(&mut cl2_b),
                    Some(xor_s),
                    Some(xor_l1.clone()),
                    Some(xor_l2.clone()),
                    true,
                    r,
                    4,
                    true,
                    &spec,
                    pool,
                    false,
                )
                .unwrap()
                .expect("prepare_panel_maps with xor");

                assert_eq!(pa.n_kept, pb.n_kept);
                assert_eq!(pa.num_singletons, pb.num_singletons);
                assert!(pa.num_singletons >= 6, "expected multi-wave cascade, got {}", pa.num_singletons);
                assert_eq!(pa.dropped_0based, pb.dropped_0based);
                assert_eq!(pa.alive, pb.alive);
                assert_eq!(cs_a, cs_b);
                assert_eq!(cl1_a, cl1_b);
                assert_eq!(cl2_a, cl2_b);
                if let Some((d_prev, n_prev)) = &prep_ref {
                    assert_eq!(&pa.dropped_0based, d_prev);
                    assert_eq!(pa.n_kept, *n_prev);
                } else {
                    prep_ref = Some((pa.dropped_0based.clone(), pa.n_kept));
                }

                let out_ref = solve_panel_eisenstat(
                    n,
                    seg_off.clone(),
                    fu_s.clone(),
                    fu_l1.clone(),
                    Some(fu_l2.clone()),
                    cnt_s.clone(),
                    cnt_l1.clone(),
                    Some(cnt_l2.clone()),
                    true,
                    model.clone(),
                    r,
                    &roles,
                    true,
                    &spec,
                    0,
                    pool,
                    &ctx,
                )
                .unwrap()
                .expect("panel solve without xor");

                let out_xor = solve_panel_eisenstat_with_xor(
                    n,
                    seg_off.clone(),
                    fu_s.clone(),
                    fu_l1.clone(),
                    Some(fu_l2.clone()),
                    cnt_s.clone(),
                    cnt_l1.clone(),
                    Some(cnt_l2.clone()),
                    Some(xor_s),
                    Some(xor_l1.clone()),
                    Some(xor_l2.clone()),
                    true,
                    model.clone(),
                    r,
                    &roles,
                    true,
                    &spec,
                    0,
                    pool,
                    &ctx,
                )
                .unwrap()
                .expect("panel solve with xor");

                assert_eq!(out_ref.n_kept, out_xor.n_kept);
                assert_eq!(mat_data(&out_ref.res, "dof_table"), mat_data(&out_xor.res, "dof_table"));
                for mname in ["b", "V"] {
                    let a = mat_data(&out_ref.res, mname);
                    let b = mat_data(&out_xor.res, mname);
                    assert_eq!(
                        a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "T={th} xor vs ref {mname}"
                    );
                }
                det.push(out_xor.res);
            })
            .unwrap();
        }
        for mname in ["b", "V"] {
            assert_eq!(
                mat_data(&det[0], mname).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                mat_data(&det[1], mname).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "xor T=1 vs T=4 det {mname}"
            );
        }
    }

}
