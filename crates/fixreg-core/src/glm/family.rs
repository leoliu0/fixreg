//! GLM families: inverse link, IRLS weight and working response, deviance and log-likelihood
//! pieces for Poisson (log link) and logit.

use std::sync::OnceLock;

use crate::api::Family;

/// Mata `epsilon(1)`.
pub(crate) const EPS1: f64 = f64::EPSILON;

/// Lower bound of mu (Mata `epsilon(100)`, ppmlhdfe `_vector_scalar_max(mu, epsilon(100))`);
/// logit also caps mu at 1 - `MU_MIN`.
pub(crate) const MU_MIN: f64 = 100.0 * f64::EPSILON;

// Elementary functions of the row passes: plain arithmetic without branches, tables or library
// calls, so the loops over the rows vectorize, and a row gets the same bits whichever
// instruction set runs its loop (nothing is contracted or reordered) and on every platform.

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = f64::from_bits(0x3ff7_1547_652b_82fe);
/// 1.5 * 2^52: adding and subtracting it rounds to the nearest integer, whose two's complement
/// is in the low bits of the sum.
const ROUND: f64 = 6_755_399_441_055_744.0;

/// e^x with an error below 1 ulp (fdlibm `__ieee754_exp`): 0 below about -745.13, inf above
/// about 709.78.
#[inline(always)]
pub(crate) fn exp(x: f64) -> f64 {
    const P: [f64; 5] =
        [1.666_666_666_666_660_190_37e-01, -2.777_777_777_701_559_338_42e-03, 6.613_756_321_437_934_361_17e-05, -1.653_390_220_546_525_153_90e-06, 4.138_136_797_057_238_460_39e-08];
    // Beyond these bounds the result is 0 or inf and k below stays within 11 bits; NaN passes.
    let x = if x > 750.0 {
        750.0
    } else if x < -750.0 {
        -750.0
    } else {
        x
    };
    // x = k ln 2 + r with |r| <= ln(2) / 2; e^r from r = hi - lo.
    let kd = x * INV_LN2 + ROUND;
    let k = kd - ROUND;
    let hi = x - k * LN2_HI;
    let lo = k * LN2_LO;
    let r = hi - lo;
    let t = r * r;
    let c = r - t * (P[0] + t * (P[1] + t * (P[2] + t * (P[3] + t * P[4]))));
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    // y * 2^k in two exact steps (2^k itself can be out of range): k + 2048, split in halves.
    let biased = (kd.to_bits() & ((1 << 52) - 1)).wrapping_sub(1 << 51).wrapping_add(2048);
    let half = biased >> 1;
    y * f64::from_bits(half.wrapping_sub(1) << 52) * f64::from_bits(biased.wrapping_sub(half).wrapping_sub(1) << 52)
}

// 60-digit Chebyshev minimax polynomial for (exp(r) - 1 - r) / r^2 on |r| <= ln(2)/2 (degree-11 exp(r)):
// max relative math error 1.45e-17 (< 0.14 ulp); evaluated with FMA yields <= 1 ulp vs IEEE exp on all normal f64
// while cutting 6 FMAs per 8 lanes vs degree-13 Taylor.
#[cfg(target_arch = "x86_64")]
const EXP_C2: f64 = f64::from_bits(0x3fe0_0000_0000_0001);
#[cfg(target_arch = "x86_64")]
const EXP_C3: f64 = f64::from_bits(0x3fc5_5555_5555_5511);
#[cfg(target_arch = "x86_64")]
const EXP_C4: f64 = f64::from_bits(0x3fa5_5555_5555_3d68);
#[cfg(target_arch = "x86_64")]
const EXP_C5: f64 = f64::from_bits(0x3f81_1111_1112_e445);
#[cfg(target_arch = "x86_64")]
const EXP_C6: f64 = f64::from_bits(0x3f56_c16c_1788_9ed4);
#[cfg(target_arch = "x86_64")]
const EXP_C7: f64 = f64::from_bits(0x3f2a_01a0_0c98_4feb);
#[cfg(target_arch = "x86_64")]
const EXP_C8: f64 = f64::from_bits(0x3efa_019b_914a_04f1);
#[cfg(target_arch = "x86_64")]
const EXP_C9: f64 = f64::from_bits(0x3ec7_1e07_674a_dce1);
#[cfg(target_arch = "x86_64")]
const EXP_C10: f64 = f64::from_bits(0x3e92_8917_c835_7e3a);
#[cfg(target_arch = "x86_64")]
const EXP_C11: f64 = f64::from_bits(0x3e5a_ac38_e23c_81fd);

/// Vectorized 8-lane division-free `exp(x)` matching [`exp_pd_avx2`] bit-for-bit on AVX-512F+DQ+VL CPUs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
pub(crate) unsafe fn exp_pd_avx512(x: std::arch::x86_64::__m512d) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let nan_mask = _mm512_cmp_pd_mask::<_CMP_UNORD_Q>(x, x);
    let lo_bound = _mm512_set1_pd(-750.0);
    let hi_bound = _mm512_set1_pd(750.0);
    let v = _mm512_min_pd(_mm512_max_pd(x, lo_bound), hi_bound);
    let kd = _mm512_fmadd_pd(v, _mm512_set1_pd(INV_LN2), _mm512_set1_pd(ROUND));
    let k = _mm512_sub_pd(kd, _mm512_set1_pd(ROUND));
    let r = _mm512_fnmadd_pd(k, _mm512_set1_pd(LN2_LO), _mm512_fnmadd_pd(k, _mm512_set1_pd(LN2_HI), v));
    let r2 = _mm512_mul_pd(r, r);
    // Degree-11 Chebyshev minimax polynomial: 1 + r + r^2 * (pe(r^2) + r * po(r^2)).
    let mut pe = _mm512_fmadd_pd(r2, _mm512_set1_pd(EXP_C10), _mm512_set1_pd(EXP_C8));
    pe = _mm512_fmadd_pd(r2, pe, _mm512_set1_pd(EXP_C6));
    pe = _mm512_fmadd_pd(r2, pe, _mm512_set1_pd(EXP_C4));
    pe = _mm512_fmadd_pd(r2, pe, _mm512_set1_pd(EXP_C2));

    let mut po = _mm512_fmadd_pd(r2, _mm512_set1_pd(EXP_C11), _mm512_set1_pd(EXP_C9));
    po = _mm512_fmadd_pd(r2, po, _mm512_set1_pd(EXP_C7));
    po = _mm512_fmadd_pd(r2, po, _mm512_set1_pd(EXP_C5));
    po = _mm512_fmadd_pd(r2, po, _mm512_set1_pd(EXP_C3));

    let q = _mm512_fmadd_pd(r, po, pe);
    let y = _mm512_fmadd_pd(r2, q, _mm512_add_pd(r, _mm512_set1_pd(1.0)));

    let kd_i = _mm512_castpd_si512(kd);
    let biased = _mm512_sub_epi64(kd_i, _mm512_set1_epi64(ROUND.to_bits().wrapping_sub(2046) as i64));
    let half = _mm512_srli_epi64::<1>(biased);
    let s1 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(half));
    let s2 = _mm512_castsi512_pd(_mm512_slli_epi64::<52>(_mm512_sub_epi64(biased, half)));
    let res = _mm512_mul_pd(_mm512_mul_pd(y, s1), s2);
    _mm512_mask_blend_pd(nan_mask, res, x)
}

/// 4-wide AVX2+FMA `exp` using the 64-entry L1-resident table (`|r| <= ln(2)/128`, degree-5
/// polynomial, max relative error `<= 2.5e-16` / `~1.1 ULP`, zero gathers).
/// Bit-identical per lane to [`exp_tbl64_x2_unchecked_avx2`].
///
/// # Safety
/// Caller must ensure AVX2+FMA is available AND every lane of `x` is finite with `|x| < 700.0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp_tbl64_x1_unchecked_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;

    let tbl = EXP_TBL64_MANT.0.as_ptr().cast::<f64>();
    let inv_ln2_64 = _mm256_set1_pd(INV_LN2 * 64.0);
    let v_round = _mm256_set1_pd(ROUND);
    let ln2_64_hi = _mm256_set1_pd(LN2_HI / 64.0);
    let ln2_64_lo = _mm256_set1_pd(LN2_LO / 64.0);
    let mask63 = _mm256_set1_epi64x(63);
    let bias_sh6 = _mm256_set1_epi64x(1023 << 6);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let one = _mm256_set1_pd(1.0);

    let kd = _mm256_fmadd_pd(x, inv_ln2_64, v_round);
    let k = _mm256_sub_pd(kd, v_round);
    let r = _mm256_fnmadd_pd(k, ln2_64_lo, _mm256_fnmadd_pd(k, ln2_64_hi, x));

    let ki = _mm256_castpd_si256(kd);
    let idx = _mm256_and_si256(ki, mask63);
    let sh = _mm256_slli_epi64::<52>(_mm256_srli_epi64::<6>(_mm256_add_epi64(ki, bias_sh6)));

    let r2 = _mm256_mul_pd(r, r);
    let p = _mm256_fmadd_pd(r, c5, c4);
    let q = _mm256_fmadd_pd(r, c3, c2);
    let poly = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r2, p, q), _mm256_add_pd(r, one));

    // SAFETY: `idx` lanes are masked by `63`, so every offset is strictly within `0..64`.
    let t = unsafe {
        let lo = _mm256_castsi256_si128(idx);
        let hi = _mm256_extracti128_si256::<1>(idx);
        _mm256_set_m128d(
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(hi) as usize), *tbl.add(_mm_cvtsi128_si64(hi) as usize)),
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(lo) as usize), *tbl.add(_mm_cvtsi128_si64(lo) as usize)),
        )
    };
    let s = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(t), sh));
    _mm256_mul_pd(poly, s)
}

/// 4-wide AVX2+FMA `exp` matching [`exp`] within <= 1.1 ulp on normal f64 (<= 2 ulp including subnormals).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn exp_pd_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let sign_bit = _mm256_set1_pd(-0.0);
    let lim = _mm256_set1_pd(700.0);
    if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, x), lim)) == 0xF {
        // SAFETY: verified AVX2+FMA and all 4 lanes finite with `|x| < 700.0`.
        return unsafe { exp_tbl64_x1_unchecked_avx2(x) };
    }
    let nan_mask = _mm256_cmp_pd::<_CMP_UNORD_Q>(x, x);
    let lo_bound = _mm256_set1_pd(-750.0);
    let hi_bound = _mm256_set1_pd(750.0);
    let v = _mm256_min_pd(_mm256_max_pd(x, lo_bound), hi_bound);
    let kd = _mm256_fmadd_pd(v, _mm256_set1_pd(INV_LN2), _mm256_set1_pd(ROUND));
    let k = _mm256_sub_pd(kd, _mm256_set1_pd(ROUND));
    let r = _mm256_fnmadd_pd(k, _mm256_set1_pd(LN2_LO), _mm256_fnmadd_pd(k, _mm256_set1_pd(LN2_HI), v));
    let r2 = _mm256_mul_pd(r, r);
    // Degree-11 Chebyshev minimax polynomial: 1 + r + r^2 * (pe(r^2) + r * po(r^2)).
    let mut pe = _mm256_fmadd_pd(r2, _mm256_set1_pd(EXP_C10), _mm256_set1_pd(EXP_C8));
    pe = _mm256_fmadd_pd(r2, pe, _mm256_set1_pd(EXP_C6));
    pe = _mm256_fmadd_pd(r2, pe, _mm256_set1_pd(EXP_C4));
    pe = _mm256_fmadd_pd(r2, pe, _mm256_set1_pd(EXP_C2));

    let mut po = _mm256_fmadd_pd(r2, _mm256_set1_pd(EXP_C11), _mm256_set1_pd(EXP_C9));
    po = _mm256_fmadd_pd(r2, po, _mm256_set1_pd(EXP_C7));
    po = _mm256_fmadd_pd(r2, po, _mm256_set1_pd(EXP_C5));
    po = _mm256_fmadd_pd(r2, po, _mm256_set1_pd(EXP_C3));

    let q = _mm256_fmadd_pd(r, po, pe);
    let y = _mm256_fmadd_pd(r2, q, _mm256_add_pd(r, _mm256_set1_pd(1.0)));

    let kd_i = _mm256_castpd_si256(kd);
    let biased = _mm256_sub_epi64(kd_i, _mm256_set1_epi64x(ROUND.to_bits().wrapping_sub(2046) as i64));
    let half = _mm256_srli_epi64::<1>(biased);
    let s1 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(half));
    let s2 = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_sub_epi64(biased, half)));
    let res = _mm256_mul_pd(_mm256_mul_pd(y, s1), s2);
    _mm256_blendv_pd(res, x, nan_mask)
}

/// Paired 2x4-wide AVX2+FMA `exp` matching [`exp_pd_avx2`] bit-for-bit on all finite `|x| < 700`
/// (and via [`exp_pd_avx2`] fallback outside `|x| < 700`). Returns `(exp(x0), exp(x1), all_normal)`
/// where `all_normal` guarantees all 8 inputs are finite with `|x| < 700` (so outputs are normal and finite).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn exp_pd_avx2_x2_fast(
    x0: std::arch::x86_64::__m256d,
    x1: std::arch::x86_64::__m256d,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d, bool) {
    use std::arch::x86_64::*;
    let sign_bit = _mm256_set1_pd(-0.0);
    let lim = _mm256_set1_pd(700.0);
    let ok0 = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, x0), lim);
    let ok1 = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, x1), lim);
    if _mm256_movemask_pd(_mm256_and_pd(ok0, ok1)) == 0xF {
        // SAFETY: verified AVX2+FMA and all 8 lanes finite with `|x| < 700.0`.
        let (e0, e1) = unsafe { exp_tbl64_x2_unchecked_avx2(x0, x1) };
        return (e0, e1, true);
    }
    // SAFETY: caller guarantees AVX2+FMA.
    unsafe { (exp_pd_avx2(x0), exp_pd_avx2(x1), false) }
}

/// Mantissa bits of `2^(j/64)` for `j = 0..64` (exponent `1023` stripped so adding `(q + 1023) << 52`
/// yields `2^(q + j/64)` directly in one integer add, with zero gathers).
#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct ExpTbl64([u64; 64]);

#[cfg(target_arch = "x86_64")]
static EXP_TBL64_MANT: ExpTbl64 = ExpTbl64([
    0x0000000000000000, 0x00002c9a3e778061, 0x000059b0d3158574, 0x0000874518759bc8,
    0x0000b5586cf9890f, 0x0000e3ec32d3d1a2, 0x00011301d0125b51, 0x0001429aaea92de0,
    0x000172b83c7d517b, 0x0001a35beb6fcb75, 0x0001d4873168b9aa, 0x0002063b88628cd6,
    0x0002387a6e756238, 0x00026b4565e27cdd, 0x00029e9df51fdee1, 0x0002d285a6e4030b,
    0x000306fe0a31b715, 0x00033c08b26416ff, 0x000371a7373aa9cb, 0x0003a7db34e59ff7,
    0x0003dea64c123422, 0x0004160a21f72e2a, 0x00044e086061892d, 0x000486a2b5c13cd0,
    0x0004bfdad5362a27, 0x0004f9b2769d2ca7, 0x0005342b569d4f82, 0x00056f4736b527da,
    0x0005ab07dd485429, 0x0005e76f15ad2148, 0x0006247eb03a5585, 0x0006623882552225,
    0x0006a09e667f3bcd, 0x0006dfb23c651a2f, 0x00071f75e8ec5f74, 0x00075feb564267c9,
    0x0007a11473eb0187, 0x0007e2f336cf4e62, 0x00082589994cce13, 0x000868d99b4492ed,
    0x0008ace5422aa0db, 0x0008f1ae99157736, 0x00093737b0cdc5e5, 0x00097d829fde4e50,
    0x0009c49182a3f090, 0x000a0c667b5de565, 0x000a5503b23e255d, 0x000a9e6b5579fdbf,
    0x000ae89f995ad3ad, 0x000b33a2b84f15fb, 0x000b7f76f2fb5e47, 0x000bcc1e904bc1d2,
    0x000c199bdd85529c, 0x000c67f12e57d14b, 0x000cb720dcef9069, 0x000d072d4a07897c,
    0x000d5818dcfba487, 0x000da9e603db3285, 0x000dfc97337b9b5f, 0x000e502ee78b3ff6,
    0x000ea4afa2a490da, 0x000efa1bee615a27, 0x000f50765b6e4540, 0x000fa7c1819e90d8,
]);

/// Paired 2x4 AVX2+FMA `exp` using the 64-entry L1-resident table (`|r| <= ln(2)/128`, degree-5
/// polynomial, max relative error `<= 2.5e-16` / `~1.1 ULP`, zero gathers).
///
/// # Safety
/// Caller must ensure AVX2+FMA is available AND every lane of `x0` and `x1` is finite with `|x| < 700.0`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn exp_tbl64_x2_unchecked_avx2(
    x0: std::arch::x86_64::__m256d,
    x1: std::arch::x86_64::__m256d,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;

    let tbl = EXP_TBL64_MANT.0.as_ptr().cast::<f64>();
    let inv_ln2_64 = _mm256_set1_pd(INV_LN2 * 64.0);
    let v_round = _mm256_set1_pd(ROUND);
    let ln2_64_hi = _mm256_set1_pd(LN2_HI / 64.0);
    let ln2_64_lo = _mm256_set1_pd(LN2_LO / 64.0);
    let mask63 = _mm256_set1_epi64x(63);
    let bias_sh6 = _mm256_set1_epi64x(1023 << 6);
    let c2 = _mm256_set1_pd(EXP_C2);
    let c3 = _mm256_set1_pd(EXP_C3);
    let c4 = _mm256_set1_pd(EXP_C4);
    let c5 = _mm256_set1_pd(EXP_C5);
    let one = _mm256_set1_pd(1.0);

    let kd0 = _mm256_fmadd_pd(x0, inv_ln2_64, v_round);
    let kd1 = _mm256_fmadd_pd(x1, inv_ln2_64, v_round);
    let k0 = _mm256_sub_pd(kd0, v_round);
    let k1 = _mm256_sub_pd(kd1, v_round);
    let r0 = _mm256_fnmadd_pd(k0, ln2_64_lo, _mm256_fnmadd_pd(k0, ln2_64_hi, x0));
    let r1 = _mm256_fnmadd_pd(k1, ln2_64_lo, _mm256_fnmadd_pd(k1, ln2_64_hi, x1));

    let ki0 = _mm256_castpd_si256(kd0);
    let ki1 = _mm256_castpd_si256(kd1);
    let idx0 = _mm256_and_si256(ki0, mask63);
    let idx1 = _mm256_and_si256(ki1, mask63);
    let sh0 = _mm256_slli_epi64::<52>(_mm256_srli_epi64::<6>(_mm256_add_epi64(ki0, bias_sh6)));
    let sh1 = _mm256_slli_epi64::<52>(_mm256_srli_epi64::<6>(_mm256_add_epi64(ki1, bias_sh6)));

    let r2_0 = _mm256_mul_pd(r0, r0);
    let r2_1 = _mm256_mul_pd(r1, r1);
    let p0 = _mm256_fmadd_pd(r0, c5, c4);
    let p1 = _mm256_fmadd_pd(r1, c5, c4);
    let q0 = _mm256_fmadd_pd(r0, c3, c2);
    let q1 = _mm256_fmadd_pd(r1, c3, c2);
    let poly0 = _mm256_fmadd_pd(r2_0, _mm256_fmadd_pd(r2_0, p0, q0), _mm256_add_pd(r0, one));
    let poly1 = _mm256_fmadd_pd(r2_1, _mm256_fmadd_pd(r2_1, p1, q1), _mm256_add_pd(r1, one));

    // SAFETY: `idx0`/`idx1` lanes are masked by `63`, so every offset is strictly within `0..64`.
    let (t0, t1) = unsafe {
        let lo0 = _mm256_castsi256_si128(idx0);
        let hi0 = _mm256_extracti128_si256::<1>(idx0);
        let t0 = _mm256_set_m128d(
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(hi0) as usize), *tbl.add(_mm_cvtsi128_si64(hi0) as usize)),
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(lo0) as usize), *tbl.add(_mm_cvtsi128_si64(lo0) as usize)),
        );
        let lo1 = _mm256_castsi256_si128(idx1);
        let hi1 = _mm256_extracti128_si256::<1>(idx1);
        let t1 = _mm256_set_m128d(
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(hi1) as usize), *tbl.add(_mm_cvtsi128_si64(hi1) as usize)),
            _mm_set_pd(*tbl.add(_mm_extract_epi64::<1>(lo1) as usize), *tbl.add(_mm_cvtsi128_si64(lo1) as usize)),
        );
        (t0, t1)
    };
    let s0 = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(t0), sh0));
    let s1 = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(t1), sh1));
    (_mm256_mul_pd(poly0, s0), _mm256_mul_pd(poly1, s1))
}

const LN1P_L: [f64; 7] = [
    6.666_666_666_666_735_130e-01,
    3.999_999_999_940_941_908e-01,
    2.857_142_874_366_239_149e-01,
    2.222_219_843_214_978_396e-01,
    1.818_357_216_161_805_012e-01,
    1.531_383_769_920_937_332e-01,
    1.479_819_860_511_658_591e-01,
];

/// ln(1 + x) for 0 <= x <= 1 with an error below 1 ulp (fdlibm `log1p`).
#[inline(always)]
fn ln_1p_unit(x: f64) -> f64 {
    // 1 + x = 2^k (1 + f) with sqrt(2)/2 < 1 + f < sqrt(2): k = 0 and f = x below sqrt(2) - 1,
    // else k = 1, with the rounding error of 1 + x in c.
    let u = 1.0 + x;
    let high = x >= f64::from_bits(0x3fda_827a_0000_0000);
    let f = if high { 0.5 * u - 1.0 } else { x };
    let c = if high { (x - (u - 1.0)) / u } else { 0.0 };
    let k = if high { 1.0 } else { 0.0 };
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let r = z * (LN1P_L[0] + z * (LN1P_L[1] + z * (LN1P_L[2] + z * (LN1P_L[3] + z * (LN1P_L[4] + z * (LN1P_L[5] + z * LN1P_L[6]))))));
    k * LN2_HI - ((hfsq - (s * (hfsq + r) + (k * LN2_LO + c))) - f)
}

/// 4-wide AVX2+FMA `ln` matching IEEE `f64::ln` within <= 2 ulp on positive normals, with a
/// lane-by-lane scalar fallback for subnormals, zeros, negatives, infinities, or NaNs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn ln_pd_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let xi = _mm256_castpd_si256(x);
    let gt_lo = _mm256_cmpgt_epi64(xi, _mm256_set1_epi64x(0x000f_ffff_ffff_ffff));
    let lt_hi = _mm256_cmpgt_epi64(_mm256_set1_epi64x(0x7ff0_0000_0000_0000), xi);
    if _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(gt_lo, lt_hi))) != 0xF {
        let mut arr = [0.0f64; 4];
        // SAFETY: `arr` is a stack `[f64; 4]` valid for 32-byte unaligned store/load.
        unsafe {
            _mm256_storeu_pd(arr.as_mut_ptr(), x);
            for v in &mut arr {
                *v = v.ln();
            }
            return _mm256_loadu_pd(arr.as_ptr());
        }
    }

    let xi_adj = _mm256_add_epi64(xi, _mm256_set1_epi64x(0x0009_5f61_9980_c433));
    let e_adj = _mm256_srli_epi64::<52>(xi_adj);
    let k = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(e_adj, _mm256_set1_epi64x(0x4330_0000_0000_0000))),
        _mm256_set1_pd(f64::from_bits(0x4330_0000_0000_03ff)),
    );
    let m = _mm256_castsi256_pd(_mm256_add_epi64(
        _mm256_and_si256(xi_adj, _mm256_set1_epi64x(0x000f_ffff_ffff_ffff)),
        _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd),
    ));
    let one = _mm256_set1_pd(1.0);
    let f = _mm256_sub_pd(m, one);
    let s = _mm256_div_pd(f, _mm256_add_pd(m, one));
    let z = _mm256_mul_pd(s, s);
    let w = _mm256_mul_pd(z, z);

    let mut p1 = _mm256_fmadd_pd(w, _mm256_set1_pd(LN1P_L[5]), _mm256_set1_pd(LN1P_L[3]));
    p1 = _mm256_fmadd_pd(w, p1, _mm256_set1_pd(LN1P_L[1]));
    let t1 = _mm256_mul_pd(w, p1);

    let mut p2 = _mm256_fmadd_pd(w, _mm256_set1_pd(LN1P_L[6]), _mm256_set1_pd(LN1P_L[4]));
    p2 = _mm256_fmadd_pd(w, p2, _mm256_set1_pd(LN1P_L[2]));
    p2 = _mm256_fmadd_pd(w, p2, _mm256_set1_pd(LN1P_L[0]));
    let t2 = _mm256_mul_pd(z, p2);
    let r = _mm256_add_pd(t1, t2);

    let hfsq = _mm256_mul_pd(_mm256_set1_pd(0.5), _mm256_mul_pd(f, f));
    let t_lo = _mm256_fmadd_pd(k, _mm256_set1_pd(LN2_LO), _mm256_mul_pd(s, _mm256_add_pd(hfsq, r)));
    let sub = _mm256_sub_pd(_mm256_sub_pd(hfsq, t_lo), f);
    _mm256_fmsub_pd(k, _mm256_set1_pd(LN2_HI), sub)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[cold]
#[inline(never)]
unsafe fn ln_pd_avx2_x2_slow(
    x0: std::arch::x86_64::__m256d,
    x1: std::arch::x86_64::__m256d,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    // SAFETY: AVX2+FMA enabled by target_feature.
    unsafe { (ln_pd_avx2(x0), ln_pd_avx2(x1)) }
}

/// Paired interleaved 2x4 AVX2 natural log (`ln_pd_avx2(x0)`, `ln_pd_avx2(x1)`).
/// Bit-identical to calling `ln_pd_avx2` twice, while overlapping both `vdivpd`s and
/// saturating both 256-bit FMA pipes with a single combined normal-range check.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub(crate) unsafe fn ln_pd_avx2_x2(
    x0: std::arch::x86_64::__m256d,
    x1: std::arch::x86_64::__m256d,
) -> (std::arch::x86_64::__m256d, std::arch::x86_64::__m256d) {
    use std::arch::x86_64::*;
    let xi0 = _mm256_castpd_si256(x0);
    let xi1 = _mm256_castpd_si256(x1);
    let lo_b = _mm256_set1_epi64x(0x000f_ffff_ffff_ffff);
    let hi_b = _mm256_set1_epi64x(0x7ff0_0000_0000_0000);
    let ok0 = _mm256_and_si256(_mm256_cmpgt_epi64(xi0, lo_b), _mm256_cmpgt_epi64(hi_b, xi0));
    let ok1 = _mm256_and_si256(_mm256_cmpgt_epi64(xi1, lo_b), _mm256_cmpgt_epi64(hi_b, xi1));
    if _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_and_si256(ok0, ok1))) != 0xF {
        // SAFETY: AVX2+FMA enabled by target_feature.
        return unsafe { ln_pd_avx2_x2_slow(x0, x1) };
    }

    let adj_c = _mm256_set1_epi64x(0x0009_5f61_9980_c433);
    let xi0_adj = _mm256_add_epi64(xi0, adj_c);
    let xi1_adj = _mm256_add_epi64(xi1, adj_c);
    let e0_adj = _mm256_srli_epi64::<52>(xi0_adj);
    let e1_adj = _mm256_srli_epi64::<52>(xi1_adj);
    let bias_or = _mm256_set1_epi64x(0x4330_0000_0000_0000);
    let bias_sub = _mm256_set1_pd(f64::from_bits(0x4330_0000_0000_03ff));
    let k0 = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(e0_adj, bias_or)), bias_sub);
    let k1 = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(e1_adj, bias_or)), bias_sub);

    let mant_add = _mm256_set1_epi64x(0x3fe6_a09e_667f_3bcd);
    let m0 = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_and_si256(xi0_adj, lo_b), mant_add));
    let m1 = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_and_si256(xi1_adj, lo_b), mant_add));
    let one = _mm256_set1_pd(1.0);
    let f0 = _mm256_sub_pd(m0, one);
    let f1 = _mm256_sub_pd(m1, one);
    let s0 = _mm256_div_pd(f0, _mm256_add_pd(m0, one));
    let s1 = _mm256_div_pd(f1, _mm256_add_pd(m1, one));
    let z0 = _mm256_mul_pd(s0, s0);
    let z1 = _mm256_mul_pd(s1, s1);
    let w0 = _mm256_mul_pd(z0, z0);
    let w1 = _mm256_mul_pd(z1, z1);

    let c5 = _mm256_set1_pd(LN1P_L[5]);
    let c3 = _mm256_set1_pd(LN1P_L[3]);
    let c1 = _mm256_set1_pd(LN1P_L[1]);
    let mut p1_0 = _mm256_fmadd_pd(w0, c5, c3);
    let mut p1_1 = _mm256_fmadd_pd(w1, c5, c3);
    p1_0 = _mm256_fmadd_pd(w0, p1_0, c1);
    p1_1 = _mm256_fmadd_pd(w1, p1_1, c1);
    let t1_0 = _mm256_mul_pd(w0, p1_0);
    let t1_1 = _mm256_mul_pd(w1, p1_1);

    let c6 = _mm256_set1_pd(LN1P_L[6]);
    let c4 = _mm256_set1_pd(LN1P_L[4]);
    let c2 = _mm256_set1_pd(LN1P_L[2]);
    let c0 = _mm256_set1_pd(LN1P_L[0]);
    let mut p2_0 = _mm256_fmadd_pd(w0, c6, c4);
    let mut p2_1 = _mm256_fmadd_pd(w1, c6, c4);
    p2_0 = _mm256_fmadd_pd(w0, p2_0, c2);
    p2_1 = _mm256_fmadd_pd(w1, p2_1, c2);
    p2_0 = _mm256_fmadd_pd(w0, p2_0, c0);
    p2_1 = _mm256_fmadd_pd(w1, p2_1, c0);
    let r0 = _mm256_add_pd(t1_0, _mm256_mul_pd(z0, p2_0));
    let r1 = _mm256_add_pd(t1_1, _mm256_mul_pd(z1, p2_1));

    let half = _mm256_set1_pd(0.5);
    let hfsq0 = _mm256_mul_pd(half, _mm256_mul_pd(f0, f0));
    let hfsq1 = _mm256_mul_pd(half, _mm256_mul_pd(f1, f1));
    let ln2_lo = _mm256_set1_pd(LN2_LO);
    let t_lo0 = _mm256_fmadd_pd(k0, ln2_lo, _mm256_mul_pd(s0, _mm256_add_pd(hfsq0, r0)));
    let t_lo1 = _mm256_fmadd_pd(k1, ln2_lo, _mm256_mul_pd(s1, _mm256_add_pd(hfsq1, r1)));
    let sub0 = _mm256_sub_pd(_mm256_sub_pd(hfsq0, t_lo0), f0);
    let sub1 = _mm256_sub_pd(_mm256_sub_pd(hfsq1, t_lo1), f1);
    let ln2_hi = _mm256_set1_pd(LN2_HI);
    (_mm256_fmsub_pd(k0, ln2_hi, sub0), _mm256_fmsub_pd(k1, ln2_hi, sub1))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn y_lny_term_avx2(yv: std::arch::x86_64::__m256d, zero: std::arch::x86_64::__m256d, one: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let y_pos = _mm256_cmp_pd::<_CMP_GT_OQ>(yv, zero);
    let y_safe = _mm256_blendv_pd(one, yv, y_pos);
    // SAFETY: caller ensures AVX2+FMA is enabled.
    let lny = unsafe { ln_pd_avx2(y_safe) };
    _mm256_and_pd(_mm256_mul_pd(yv, lny), y_pos)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn poisson_eta_lny_avx2(mu: &[f64], eta: &mut [f64], y: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = mu.len().min(eta.len()).min(y.len());
    let mp = mu.as_ptr();
    let ep = eta.as_mut_ptr();
    let yp = y.as_ptr();
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    // SAFETY: `i + 4 <= n` and `n <= mu.len(), eta.len(), y.len()`.
    unsafe {
        while i + 4 <= n {
            let mv = _mm256_loadu_pd(mp.add(i));
            _mm256_storeu_pd(ep.add(i), ln_pd_avx2(mv));
            let yv = _mm256_loadu_pd(yp.add(i));
            acc = _mm256_add_pd(acc, y_lny_term_avx2(yv, zero, one));
            i += 4;
        }
    }
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` is 4 `f64`s, and tail `i < n` stays in bounds of `mp`/`ep`/`yp`.
    unsafe {
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
        let mut csum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while i < n {
            let yi = *yp.add(i);
            *ep.add(i) = (*mp.add(i)).ln();
            if yi > 0.0 {
                csum += yi * yi.ln();
            }
            i += 1;
        }
        csum
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
pub(crate) unsafe fn ln_pd_avx512(x: std::arch::x86_64::__m512d) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let xi = _mm512_castpd_si512(x);
    let gt_lo = _mm512_cmpgt_epi64_mask(xi, _mm512_set1_epi64(0x000f_ffff_ffff_ffff));
    let lt_hi = _mm512_cmpgt_epi64_mask(_mm512_set1_epi64(0x7ff0_0000_0000_0000), xi);
    if (gt_lo & lt_hi) != 0xFF {
        let mut arr = [0.0f64; 8];
        // SAFETY: `arr` is a stack `[f64; 8]` valid for 64-byte unaligned store/load.
        unsafe {
            _mm512_storeu_pd(arr.as_mut_ptr(), x);
            for v in &mut arr {
                *v = v.ln();
            }
            return _mm512_loadu_pd(arr.as_ptr());
        }
    }

    let xi_adj = _mm512_add_epi64(xi, _mm512_set1_epi64(0x0009_5f61_9980_c433));
    let e_adj = _mm512_srli_epi64::<52>(xi_adj);
    let k = _mm512_sub_pd(
        _mm512_castsi512_pd(_mm512_or_si512(e_adj, _mm512_set1_epi64(0x4330_0000_0000_0000))),
        _mm512_set1_pd(f64::from_bits(0x4330_0000_0000_03ff)),
    );
    let m = _mm512_castsi512_pd(_mm512_add_epi64(
        _mm512_and_si512(xi_adj, _mm512_set1_epi64(0x000f_ffff_ffff_ffff)),
        _mm512_set1_epi64(0x3fe6_a09e_667f_3bcd),
    ));
    let one = _mm512_set1_pd(1.0);
    let f = _mm512_sub_pd(m, one);
    let s = _mm512_div_pd(f, _mm512_add_pd(m, one));
    let z = _mm512_mul_pd(s, s);
    let w = _mm512_mul_pd(z, z);

    let mut p1 = _mm512_fmadd_pd(w, _mm512_set1_pd(LN1P_L[5]), _mm512_set1_pd(LN1P_L[3]));
    p1 = _mm512_fmadd_pd(w, p1, _mm512_set1_pd(LN1P_L[1]));
    let t1 = _mm512_mul_pd(w, p1);

    let mut p2 = _mm512_fmadd_pd(w, _mm512_set1_pd(LN1P_L[6]), _mm512_set1_pd(LN1P_L[4]));
    p2 = _mm512_fmadd_pd(w, p2, _mm512_set1_pd(LN1P_L[2]));
    p2 = _mm512_fmadd_pd(w, p2, _mm512_set1_pd(LN1P_L[0]));
    let t2 = _mm512_mul_pd(z, p2);
    let r = _mm512_add_pd(t1, t2);

    let hfsq = _mm512_mul_pd(_mm512_set1_pd(0.5), _mm512_mul_pd(f, f));
    let t_lo = _mm512_fmadd_pd(k, _mm512_set1_pd(LN2_LO), _mm512_mul_pd(s, _mm512_add_pd(hfsq, r)));
    let sub = _mm512_sub_pd(_mm512_sub_pd(hfsq, t_lo), f);
    _mm512_fmsub_pd(k, _mm512_set1_pd(LN2_HI), sub)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
unsafe fn y_lny_term_avx512(yv: std::arch::x86_64::__m512d, zero: std::arch::x86_64::__m512d, one: std::arch::x86_64::__m512d) -> std::arch::x86_64::__m512d {
    use std::arch::x86_64::*;
    let y_pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(yv, zero);
    let y_safe = _mm512_mask_mov_pd(one, y_pos, yv);
    // SAFETY: caller ensures AVX-512F+DQ+VL+AVX2+FMA is enabled.
    let lny = unsafe { ln_pd_avx512(y_safe) };
    _mm512_maskz_mul_pd(y_pos, yv, lny)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn poisson_eta_lny_avx512(mu: &[f64], eta: &mut [f64], y: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = mu.len().min(eta.len()).min(y.len());
    let mp = mu.as_ptr();
    let ep = eta.as_mut_ptr();
    let yp = y.as_ptr();
    let zero512 = _mm512_setzero_pd();
    let one512 = _mm512_set1_pd(1.0);
    let mut acc512 = _mm512_setzero_pd();
    let mut i = 0usize;
    // SAFETY: `i + 8 <= n` and `n <= mu.len(), eta.len(), y.len()`.
    unsafe {
        while i + 8 <= n {
            let mv = _mm512_loadu_pd(mp.add(i));
            _mm512_storeu_pd(ep.add(i), ln_pd_avx512(mv));
            let yv = _mm512_loadu_pd(yp.add(i));
            acc512 = _mm512_add_pd(acc512, y_lny_term_avx512(yv, zero512, one512));
            i += 8;
        }
    }
    let mut acc = _mm256_add_pd(_mm512_castpd512_pd256(acc512), _mm512_extractf64x4_pd::<1>(acc512));
    // SAFETY: `i + 4 <= n` and `n <= mu.len(), eta.len(), y.len()`; tail `i < n` stays in bounds.
    unsafe {
        if i + 4 <= n {
            let mv = _mm256_loadu_pd(mp.add(i));
            _mm256_storeu_pd(ep.add(i), ln_pd_avx2(mv));
            let yv = _mm256_loadu_pd(yp.add(i));
            acc = _mm256_add_pd(acc, y_lny_term_avx2(yv, _mm256_setzero_pd(), _mm256_set1_pd(1.0)));
            i += 4;
        }
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
        let mut csum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while i < n {
            let yi = *yp.add(i);
            *ep.add(i) = (*mp.add(i)).ln();
            if yi > 0.0 {
                csum += yi * yi.ln();
            }
            i += 1;
        }
        csum
    }
}

/// Writes `eta[i] = ln(mu[i])` and returns `sum_{y[i] > 0} y[i] * ln(y[i])`.
#[inline]
pub(crate) fn poisson_eta_lny_slice(mu: &[f64], eta: &mut [f64], y: &[f64], avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        if crate::par::has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA CPU support.
            return unsafe { poisson_eta_lny_avx512(mu, eta, y) };
        }
        // SAFETY: `avx2` verified AVX2+FMA CPU support.
        return unsafe { poisson_eta_lny_avx2(mu, eta, y) };
    }
    let _ = avx2;
    let mut csum = 0.0f64;
    for ((&m, e), &yi) in mu.iter().zip(eta.iter_mut()).zip(y.iter()) {
        *e = m.ln();
        if yi > 0.0 {
            csum += yi * yi.ln();
        }
    }
    csum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn poisson_init_chunk_no_lny_avx2(mu: &mut [f64], eta: &mut [f64], y: &[f64], ybar: Option<f64>) -> f64 {
    use std::arch::x86_64::*;
    let n = mu.len().min(eta.len()).min(y.len());
    let mp = mu.as_mut_ptr();
    let ep = eta.as_mut_ptr();
    let yp = y.as_ptr();
    let zero = _mm256_setzero_pd();
    let one = _mm256_set1_pd(1.0);
    let half = _mm256_set1_pd(0.5);
    let c05 = _mm256_set1_pd(0.05);
    let c1e3 = _mm256_set1_pd(1e-3);
    let mut acc = _mm256_setzero_pd();
    let mut i = 0usize;
    // SAFETY: `i + 4 <= n` and `n <= mu.len(), eta.len(), y.len()`; tail `i < n` stays in bounds.
    unsafe {
        if let Some(yb) = ybar {
            let ybv = _mm256_set1_pd(yb);
            while i + 4 <= n {
                let yv = _mm256_loadu_pd(yp.add(i));
                let floor = _mm256_max_pd(_mm256_mul_pd(c05, yv), c1e3);
                let guess = _mm256_mul_pd(half, _mm256_add_pd(yv, ybv));
                let mv = _mm256_max_pd(guess, floor);
                _mm256_storeu_pd(mp.add(i), mv);
                _mm256_storeu_pd(ep.add(i), ln_pd_avx2(mv));
                acc = _mm256_add_pd(acc, y_lny_term_avx2(yv, zero, one));
                i += 4;
            }
        } else {
            while i + 4 <= n {
                let yv = _mm256_loadu_pd(yp.add(i));
                let floor = _mm256_max_pd(_mm256_mul_pd(c05, yv), c1e3);
                let mv = _mm256_max_pd(_mm256_loadu_pd(mp.add(i)), floor);
                _mm256_storeu_pd(mp.add(i), mv);
                _mm256_storeu_pd(ep.add(i), ln_pd_avx2(mv));
                acc = _mm256_add_pd(acc, y_lny_term_avx2(yv, zero, one));
                i += 4;
            }
        }
        let mut lanes = [0.0f64; 4];
        _mm256_storeu_pd(lanes.as_mut_ptr(), acc);
        let mut csum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
        while i < n {
            let yi = *yp.add(i);
            let floor = (0.05 * yi).max(1e-3);
            let mut m = if let Some(yb) = ybar { 0.5 * (yi + yb) } else { *mp.add(i) };
            if m < floor {
                m = floor;
            }
            *mp.add(i) = m;
            *ep.add(i) = m.ln();
            if yi > 0.0 {
                csum += yi * yi.ln();
            }
            i += 1;
        }
        csum
    }
}

/// Censored Poisson initialization (`max(mu, 0.05 * y, 1e-3)`), optionally initializing `mu` from
/// `0.5 * (y + ybar)` first, writing `eta = ln(mu)` and returning `sum_{y > 0} y * ln(y)`.
#[inline]
pub(crate) fn poisson_init_chunk_no_lny(mu: &mut [f64], eta: &mut [f64], y: &[f64], ybar: Option<f64>, avx2: bool) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` verified AVX2+FMA CPU support.
        return unsafe { poisson_init_chunk_no_lny_avx2(mu, eta, y, ybar) };
    }
    let _ = avx2;
    let mut csum = 0.0f64;
    for ((m_slot, e_slot), &yi) in mu.iter_mut().zip(eta.iter_mut()).zip(y.iter()) {
        let floor = (0.05 * yi).max(1e-3);
        let mut m = if let Some(yb) = ybar { 0.5 * (yi + yb) } else { *m_slot };
        if m < floor {
            m = floor;
        }
        *m_slot = m;
        *e_slot = m.ln();
        if yi > 0.0 {
            csum += yi * yi.ln();
        }
    }
    csum
}

/// Inverse logit and ln(1 + e^x), neither overflowing, from one exponential.
#[inline(always)]
pub(crate) fn invlogit_softplus(x: f64) -> (f64, f64) {
    let e = exp(-x.abs());
    let l = ln_1p_unit(e);
    ((if x >= 0.0 { 1.0 } else { e }) / (1.0 + e), if x > 0.0 { x + l } else { l })
}

/// Numerically stable inverse logit.
#[inline]
pub(crate) fn invlogit(x: f64) -> f64 {
    invlogit_softplus(x).0
}

/// ln(1 + e^x) without overflow.
#[inline]
pub(crate) fn softplus(x: f64) -> f64 {
    invlogit_softplus(x).1
}

/// mu from the linear predictor eta (offset included), clamped as ppmlhdfe does.
#[inline(always)]
pub(crate) fn mean(f: Family, eta: f64) -> f64 {
    match f {
        Family::Logit => invlogit(eta).clamp(MU_MIN, 1.0 - MU_MIN),
        _ => {
            // `max` without the library call (a NaN gives the bound too).
            let m = exp(eta);
            if m >= MU_MIN { m } else { MU_MIN }
        }
    }
}

/// Whether the fitted mean `mu` is at (or below) a bound of [`mean`], so that the true one is another.
#[inline(always)]
pub(crate) fn at_bound(f: Family, mu: f64) -> bool {
    mu <= MU_MIN || f == Family::Logit && mu >= 1.0 - MU_MIN
}

/// [`irls_weight`] at the true mean of the linear predictor `eta`.
pub(crate) fn true_weight(f: Family, eta: f64) -> f64 {
    match f {
        Family::Logit => invlogit(eta) * invlogit(-eta),
        _ => exp(eta),
    }
}

/// y less its fitted mean `mu`, or, where `mu` is at a bound of [`mean`], less the true one at `eta`.
#[inline]
pub(crate) fn residual(f: Family, y: f64, mu: f64, eta: f64) -> f64 {
    if mu <= MU_MIN {
        y - if f == Family::Logit { invlogit(eta) } else { exp(eta) }
    } else if f == Family::Logit && mu >= 1.0 - MU_MIN {
        (y - 1.0) + invlogit(-eta)
    } else {
        y - mu
    }
}

/// Link function eta = g(mu).
#[inline]
pub(crate) fn link(f: Family, mu: f64) -> f64 {
    match f {
        Family::Logit => (mu / (1.0 - mu)).ln(),
        _ => mu.ln(),
    }
}

/// IRLS weight per unit of true weight: mu (Poisson) or mu(1 - mu) (logit).
#[inline]
pub(crate) fn irls_weight(f: Family, mu: f64) -> f64 {
    match f {
        Family::Logit => mu * (1.0 - mu),
        _ => mu,
    }
}

/// Working response without the offset: eta - 1 + y/mu (Poisson, ppmlhdfe) or
/// eta + (y - mu)/(mu(1 - mu)) (logit: eta + 1/mu for y = 1 and eta - 1/(1 - mu) for y = 0,
/// written with one division and no branch on y).
#[inline]
pub(crate) fn working(f: Family, eta: f64, y: f64, mu: f64) -> f64 {
    match f {
        Family::Logit => eta + 1.0 / if y > 0.0 { mu } else { mu - 1.0 },
        _ => eta - 1.0 + y / mu,
    }
}

/// Logit log-likelihood contribution y*eta - ln(1 + e^eta) (eta without clamping).
#[inline]
pub(crate) fn logit_ll(y: f64, eta: f64) -> f64 {
    y * eta - softplus(eta)
}

/// ln Gamma(x) for x > 0 (Lanczos, g = 7, n = 9; relative error ~= 1e-15).
pub(crate) fn ln_gamma(x: f64) -> f64 {
    const G: f64 = 7.0;
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection: Gamma(x)Gamma(1 - x) = pi / sin(pi x).
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).abs().ln() - ln_gamma(1.0 - x);
    }
    if x == 1.0 || x == 2.0 {
        return 0.0;
    }
    let x = x - 1.0;
    let mut a = C[0];
    let t = x + G + 0.5;
    for (i, c) in C.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

/// Precomputed `ln_gamma(i + 1.0)` table for integers `0 <= i < 4096`.
#[inline]
pub(crate) fn ln_gamma_plus1_table() -> &'static [f64] {
    const LIMIT: usize = 4096;
    static TABLE: OnceLock<Vec<f64>> = OnceLock::new();
    TABLE.get_or_init(|| (0..LIMIT).map(|i| ln_gamma(i as f64 + 1.0)).collect())
}

/// Precomputed interleaved `(i * ln(i), ln_gamma(i + 1.0))` table for integers `0 <= i < 4096`
/// (with `(0.0, 0.0)` at `i = 0, 1`), used by fused GLM split+scale kernels to precompute both
/// Poisson deviance `const_lny` and log-likelihood `sum_lg` in one pass over unscaled `y`.
#[inline]
pub fn poisson_ylny_lg_pair_table() -> &'static [(f64, f64); 4096] {
    static TABLE: OnceLock<Box<[(f64, f64); 4096]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let lg = ln_gamma_plus1_table();
        let mut v = Vec::with_capacity(4096);
        for (i, &lgi) in lg.iter().enumerate() {
            let ylny = if i >= 2 {
                let fi = i as f64;
                fi * fi.ln()
            } else {
                0.0
            };
            v.push((ylny, lgi));
        }
        v.into_boxed_slice().try_into().expect("4096 entries")
    })
}

/// Cold fallback for [`ln_gamma_plus1_with_table`] (large integers via Stirling or general `ln_gamma`).
#[cold]
#[inline(never)]
fn ln_gamma_plus1_slow(y: f64) -> f64 {
    if y > 4095.0 {
        let z = y + 1.0;
        let inv = 1.0 / z;
        return (z - 0.5) * z.ln() - z + 0.5 * (2.0 * std::f64::consts::PI).ln() + inv * (1.0 / 12.0 - (inv * inv) / 360.0);
    }
    ln_gamma(y + 1.0)
}

/// `ln_gamma(y + 1.0)` using a caller-hoisted [`ln_gamma_plus1_table`] slice on the fast integer
/// path (`0 <= y <= 4095`) and outlining Stirling / general `ln_gamma` into [`ln_gamma_plus1_slow`].
#[inline(always)]
pub(crate) fn ln_gamma_plus1_with_table(y: f64, table: &[f64]) -> f64 {
    let kf = y.round();
    if (0.0..=4095.0).contains(&kf) && (y - kf).abs() <= 1e-14 * y.max(1.0) {
        if let Some(&v) = table.get(kf as usize) {
            return v;
        }
    }
    ln_gamma_plus1_slow(y)
}

/// `ln_gamma(y + 1.0)` using a 4096-entry L1-resident table for integers `0 <= y <= 4095`
/// (with rounding tolerance for `sd_y`-rescaled integers) and Stirling asymptotic expansion
/// above 4095 (`<= 1e-15` relative error).
#[inline]
pub fn ln_gamma_plus1(y: f64) -> f64 {
    ln_gamma_plus1_with_table(y, ln_gamma_plus1_table())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ln_gamma_matches_factorials() {
        let mut lf = 0.0f64;
        for k in 1..60u32 {
            lf += f64::from(k).ln();
            let got = ln_gamma(f64::from(k) + 1.0);
            assert!((got - lf).abs() <= 1e-13 * lf.max(1.0), "k={k}: {got} vs {lf}");
        }
        // Gamma(1/2) = sqrt pi
        assert!((ln_gamma(0.5) - 0.5 * std::f64::consts::PI.ln()).abs() < 1e-14);
    }

    /// Units in the last place between two finite values of one sign. The functions below and
    /// the library's are each within 1 ulp of the exact value, so they differ by at most 2.
    fn ulps(a: f64, b: f64) -> u64 {
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_agrees_with_the_library() {
        let mut rng = crate::rng::SplitMix64::new(11);
        for i in 0..2_000_000 {
            let u = rng.next_f64();
            // The whole range, the usual one, and the subnormal results.
            let x = match i % 3 {
                0 => (u - 0.5) * 1418.0,
                1 => (u - 0.5) * 40.0,
                _ => -708.0 - 37.0 * u,
            };
            assert!(ulps(exp(x), x.exp()) <= 2, "exp({x:e}) = {:e}, library {:e}", exp(x), x.exp());
        }
        for x in [0.0, -0.0, 5e-324, -1e-300, 1e-20] {
            assert_eq!(exp(x), 1.0, "{x:e}");
        }
        for x in [709.782_712_893_385, 750.0, 1e300, f64::INFINITY] {
            assert_eq!(exp(x), f64::INFINITY, "{x:e}");
        }
        for x in [-745.133_219_101_941_2, -750.0, -1e300, f64::NEG_INFINITY] {
            assert_eq!(exp(x), 0.0, "{x:e}");
        }
        assert_eq!(exp(-745.133_219_101_941_1), 5e-324);
        assert!(exp(709.782_712_893_384).is_finite() && exp(f64::NAN).is_nan());
    }

    #[test]
    fn ln_1p_unit_agrees_with_the_library() {
        let mut rng = crate::rng::SplitMix64::new(12);
        let split = f64::from_bits(0x3fda_827a_0000_0000);
        for i in 0..2_000_000 {
            let u = rng.next_f64();
            // [0, 1], small values, both sides of the split, and e^-|eta|.
            let x = match i % 4 {
                0 => u,
                1 => 1e-3 * u,
                2 => split + 1e-9 * (u - 0.5),
                _ => (-745.0 * u).exp(),
            };
            assert!(ulps(ln_1p_unit(x), x.ln_1p()) <= 2, "ln_1p({x:e}) = {:e}, library {:e}", ln_1p_unit(x), x.ln_1p());
        }
        assert_eq!(ln_1p_unit(0.0), 0.0);
        assert_eq!(ln_1p_unit(5e-324), 5e-324);
        assert_eq!(ln_1p_unit(1.0), std::f64::consts::LN_2);
        assert!(ln_1p_unit(f64::NAN).is_nan());
    }

    #[test]
    fn logit_pieces() {
        assert!((invlogit(0.3) - 1.0 / (1.0 + (-0.3f64).exp())).abs() < 4e-16);
        assert_eq!(invlogit(0.0), 0.5);
        assert_eq!((invlogit(800.0), invlogit(-800.0)), (1.0, 0.0));
        assert!((softplus(800.0) - 800.0).abs() < 1e-12);
        assert!(softplus(-800.0) >= 0.0);
        assert!(invlogit(f64::NAN).is_nan() && softplus(f64::NAN).is_nan());
        let mu = 0.3;
        assert!((working(Family::Logit, 0.1, 1.0, mu) - (0.1 + (1.0 - mu) / (mu * (1.0 - mu)))).abs() < 1e-14);
        assert!((working(Family::Logit, 0.1, 0.0, mu) - (0.1 - mu / (mu * (1.0 - mu)))).abs() < 1e-14);
        // The same bits as the two-division form.
        assert_eq!(working(Family::Logit, 0.1, 0.0, mu), 0.1 - 1.0 / (1.0 - mu));
        assert_eq!(mean(Family::Poisson, f64::NAN), MU_MIN);
        // Without the bound.
        let close = |a: f64, b: f64| assert!((a - b).abs() <= 1e-15 * b.abs(), "{a} vs {b}");
        close(residual(Family::Poisson, 0.0, MU_MIN, -50.0), -(-50.0f64).exp());
        close(residual(Family::Logit, 0.0, MU_MIN, -50.0), -(-50.0f64).exp());
        close(residual(Family::Logit, 1.0, 1.0 - MU_MIN, 50.0), (-50.0f64).exp());
        assert_eq!(residual(Family::Poisson, 3.0, 2.5, 2.5f64.ln()), 0.5);
        assert_eq!(residual(Family::Logit, 1.0, 0.25, 0.0), 0.75);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_pd_avx2_matches_exp() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval4(xs: [f64; 4]) -> [f64; 4] {
            let v = unsafe { crate::par::loadu_pd256(xs.as_ptr()) };
            let r = unsafe { exp_pd_avx2(v) };
            let mut out = [0.0f64; 4];
            unsafe { crate::par::storeu_pd256(out.as_mut_ptr(), r) };
            out
        }
        let mut rng = crate::rng::SplitMix64::new(11);
        for b in 0..500_000 {
            let mut xs = [0.0f64; 4];
            for j in 0..4 {
                let i = b * 4 + j;
                let u = rng.next_f64();
                xs[j] = match i % 3 {
                    0 => (u - 0.5) * 1418.0,
                    1 => (u - 0.5) * 40.0,
                    _ => -708.0 - 37.0 * u,
                };
            }
            let got = unsafe { eval4(xs) };
            for j in 0..4 {
                assert!(ulps(got[j], xs[j].exp()) <= 2, "exp_pd_avx2({:e}) = {:e}, lib {:e}", xs[j], got[j], xs[j].exp());
            }
        }
        let edge = [0.0, -0.0, 709.782_712_893_385, -745.133_219_101_941_2];
        let edge_got = unsafe { eval4(edge) };
        assert_eq!(edge_got[0], 1.0);
        assert_eq!(edge_got[1], 1.0);
        assert_eq!(edge_got[2], f64::INFINITY);
        assert_eq!(edge_got[3], 0.0);

        let ext = [750.0, -750.0, f64::INFINITY, f64::NAN];
        let ext_got = unsafe { eval4(ext) };
        assert_eq!(ext_got[0], f64::INFINITY);
        assert_eq!(ext_got[1], 0.0);
        assert_eq!(ext_got[2], f64::INFINITY);
        assert!(ext_got[3].is_nan());

        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval8(x0: [f64; 4], x1: [f64; 4]) -> ([f64; 4], [f64; 4], bool) {
            let v0 = unsafe { crate::par::loadu_pd256(x0.as_ptr()) };
            let v1 = unsafe { crate::par::loadu_pd256(x1.as_ptr()) };
            let (r0, r1, normal) = unsafe { exp_pd_avx2_x2_fast(v0, v1) };
            let mut o0 = [0.0f64; 4];
            let mut o1 = [0.0f64; 4];
            unsafe {
                crate::par::storeu_pd256(o0.as_mut_ptr(), r0);
                crate::par::storeu_pd256(o1.as_mut_ptr(), r1);
            }
            (o0, o1, normal)
        }
        let mut rng2 = crate::rng::SplitMix64::new(97);
        for _ in 0..50_000 {
            let mut a = [0.0f64; 4];
            let mut b = [0.0f64; 4];
            for j in 0..4 {
                a[j] = (rng2.next_f64() - 0.5) * 1398.0;
                b[j] = (rng2.next_f64() - 0.5) * 1398.0;
            }
            let (ra, rb, normal) = unsafe { eval8(a, b) };
            assert!(normal);
            let ea = unsafe { eval4(a) };
            let eb = unsafe { eval4(b) };
            for j in 0..4 {
                assert_eq!(ra[j].to_bits(), ea[j].to_bits(), "bit mismatch on a={}", a[j]);
                assert_eq!(rb[j].to_bits(), eb[j].to_bits(), "bit mismatch on b={}", b[j]);
            }
        }
        let (ra, rb, normal) = unsafe { eval8([0.0, -700.0, 1.0, 2.0], [3.0, f64::NAN, 709.5, -740.0]) };
        assert!(!normal);
        let ea = unsafe { eval4([0.0, -700.0, 1.0, 2.0]) };
        let eb = unsafe { eval4([3.0, f64::NAN, 709.5, -740.0]) };
        for j in 0..4 {
            assert_eq!(ra[j].to_bits(), ea[j].to_bits());
            if eb[j].is_nan() {
                assert!(rb[j].is_nan());
            } else {
                assert_eq!(rb[j].to_bits(), eb[j].to_bits());
            }
        }

        let ext2 = [f64::NEG_INFINITY, -1e300, 1e300, f64::NAN];
        let ext2_got = unsafe { eval4(ext2) };
        assert_eq!(ext2_got[0], 0.0);
        assert_eq!(ext2_got[1], 0.0);
        assert_eq!(ext2_got[2], f64::INFINITY);
        assert!(ext2_got[3].is_nan());

        let ext3 = [f64::NAN, 0.0, f64::NEG_INFINITY, f64::INFINITY];
        let ext3_got = unsafe { eval4(ext3) };
        assert!(ext3_got[0].is_nan());
        assert_eq!(ext3_got[1], 1.0);
        assert_eq!(ext3_got[2], 0.0);
        assert_eq!(ext3_got[3], f64::INFINITY);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn exp_pd_avx512_matches_exp() {
        if !crate::par::has_avx512() {
            return;
        }
        #[target_feature(enable = "avx512f,avx512dq,avx512vl")]
        unsafe fn eval8(xs: [f64; 8]) -> [f64; 8] {
            use std::arch::x86_64::*;
            let v = unsafe { _mm512_loadu_pd(xs.as_ptr()) };
            let r = unsafe { exp_pd_avx512(v) };
            let mut out = [0.0f64; 8];
            unsafe { _mm512_storeu_pd(out.as_mut_ptr(), r) };
            out
        }
        #[target_feature(enable = "avx2,fma")]
        unsafe fn eval4(xs: [f64; 4]) -> [f64; 4] {
            let v = unsafe { crate::par::loadu_pd256(xs.as_ptr()) };
            let r = unsafe { exp_pd_avx2(v) };
            let mut out = [0.0f64; 4];
            unsafe { crate::par::storeu_pd256(out.as_mut_ptr(), r) };
            out
        }
        let mut rng = crate::rng::SplitMix64::new(11);
        for b in 0..250_000 {
            let mut xs = [0.0f64; 8];
            for j in 0..8 {
                let i = b * 8 + j;
                let u = rng.next_f64();
                xs[j] = match i % 3 {
                    0 => (u - 0.5) * 1418.0,
                    1 => (u - 0.5) * 40.0,
                    _ => -708.0 - 37.0 * u,
                };
            }
            let got = unsafe { eval8(xs) };
            let ref_lo = unsafe { eval4([xs[0], xs[1], xs[2], xs[3]]) };
            let ref_hi = unsafe { eval4([xs[4], xs[5], xs[6], xs[7]]) };
            for j in 0..8 {
                let r_avx2 = if j < 4 { ref_lo[j] } else { ref_hi[j - 4] };
                assert_eq!(got[j].to_bits(), r_avx2.to_bits(), "avx512 vs avx2 bit mismatch at x={:e}", xs[j]);
                assert!(ulps(got[j], xs[j].exp()) <= 2, "exp_pd_avx512({:e}) = {:e}, lib {:e}", xs[j], got[j], xs[j].exp());
            }
        }
        let edge = [
            0.0,
            -0.0,
            709.782_712_893_385,
            -745.133_219_101_941_2,
            750.0,
            -750.0,
            f64::INFINITY,
            f64::NAN,
        ];
        let edge_got = unsafe { eval8(edge) };
        assert_eq!(edge_got[0], 1.0);
        assert_eq!(edge_got[1], 1.0);
        assert_eq!(edge_got[2], f64::INFINITY);
        assert_eq!(edge_got[3], 0.0);
        assert_eq!(edge_got[4], f64::INFINITY);
        assert_eq!(edge_got[5], 0.0);
        assert_eq!(edge_got[6], f64::INFINITY);
        assert!(edge_got[7].is_nan());

        let ext2 = [f64::NEG_INFINITY, -1e300, 1e300, f64::NAN, f64::NAN, 0.0, f64::NEG_INFINITY, f64::INFINITY];
        let ext2_got = unsafe { eval8(ext2) };
        assert_eq!(ext2_got[0], 0.0);
        assert_eq!(ext2_got[1], 0.0);
        assert_eq!(ext2_got[2], f64::INFINITY);
        assert!(ext2_got[3].is_nan());
        assert!(ext2_got[4].is_nan());
        assert_eq!(ext2_got[5], 1.0);
        assert_eq!(ext2_got[6], 0.0);
        assert_eq!(ext2_got[7], f64::INFINITY);
    }

    #[test]
    fn ln_gamma_plus1_table_and_stirling() {
        for k in 0..=5000 {
            let y = f64::from(k);
            let want = ln_gamma(y + 1.0);
            let got = ln_gamma_plus1(y);
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "k={k}: {got} vs {want}");
            // Rescaled integer (k / sd_y) * sd_y perturbation
            let sd_y = 123.456_789_012_3;
            let yp = (y / sd_y) * sd_y;
            let gotp = ln_gamma_plus1(yp);
            assert!((gotp - want).abs() <= 1e-12 * want.abs().max(1.0), "scaled k={k}: {gotp} vs {want}");
        }
        for &y in &[12.34, 4095.5, 4096.25, 1e4, 1e6] {
            let want = ln_gamma(y + 1.0);
            let got = ln_gamma_plus1(y);
            assert!((got - want).abs() <= 1e-12 * want.abs().max(1.0), "y={y}: {got} vs {want}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ln_pd_avx2_matches_ln() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        use std::arch::x86_64::*;
        let mut rng = crate::rng::SplitMix64::new(37);
        let mut xs = [0.0f64; 4];
        let mut got = [0.0f64; 4];
        for batch in 0..500_000usize {
            for j in 0..4 {
                let u = rng.next_f64();
                xs[j] = match (batch + j) % 4 {
                    0 => {
                        let exp_dec = (u - 0.5) * 600.0;
                        10.0f64.powf(exp_dec).clamp(f64::MIN_POSITIVE, f64::MAX)
                    }
                    1 => 0.5 + 1.5 * u,
                    2 => 1.0 + 1e-11 * (u - 0.5),
                    _ => {
                        let e = ((rng.next_u64() % 2046) + 1) as i32 - 1023;
                        let s = if (rng.next_u64() & 1) == 0 { 1.0 } else { 1.0 + u };
                        (2.0f64.powi(e) * s).clamp(f64::MIN_POSITIVE, f64::MAX)
                    }
                };
            }
            unsafe {
                let vx = _mm256_loadu_pd(xs.as_ptr());
                _mm256_storeu_pd(got.as_mut_ptr(), ln_pd_avx2(vx));
                let vx1 = _mm256_set_pd(xs[0], xs[3], xs[2], xs[1]);
                let (p0, p1) = ln_pd_avx2_x2(vx, vx1);
                let mut g0 = [0.0f64; 4];
                let mut g1 = [0.0f64; 4];
                _mm256_storeu_pd(g0.as_mut_ptr(), p0);
                _mm256_storeu_pd(g1.as_mut_ptr(), p1);
                for j in 0..4 {
                    assert_eq!(g0[j].to_bits(), got[j].to_bits());
                }
                assert_eq!(g1[0].to_bits(), got[1].to_bits());
                assert_eq!(g1[1].to_bits(), got[2].to_bits());
                assert_eq!(g1[2].to_bits(), got[3].to_bits());
                assert_eq!(g1[3].to_bits(), got[0].to_bits());
            }
            for j in 0..4 {
                let want = xs[j].ln();
                assert!(ulps(got[j], want) <= 2, "x={:e} got={:e} want={:e} ulps={}", xs[j], got[j], want, ulps(got[j], want));
            }
        }
        let edges = [
            1.0,
            std::f64::consts::SQRT_2 * 0.5,
            std::f64::consts::SQRT_2,
            0.5,
            2.0,
            4.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            5e-324,
            1e-315,
            0.0,
            -0.0,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        for chunk in edges.chunks_exact(4) {
            let mut eg = [0.0f64; 4];
            unsafe {
                _mm256_storeu_pd(eg.as_mut_ptr(), ln_pd_avx2(_mm256_loadu_pd(chunk.as_ptr())));
            }
            for j in 0..4 {
                let want = chunk[j].ln();
                if want.is_nan() {
                    assert!(eg[j].is_nan(), "x={}", chunk[j]);
                } else {
                    assert!(ulps(eg[j], want) <= 2, "edge x={:e} got={:e} want={:e}", chunk[j], eg[j], want);
                }
            }
        }
        // Mixed normal + non-normal lane triggers fallback cleanly.
        let mixed = [2.5, 0.0, f64::MIN_POSITIVE, -2.0];
        let mut mg = [0.0f64; 4];
        unsafe {
            _mm256_storeu_pd(mg.as_mut_ptr(), ln_pd_avx2(_mm256_loadu_pd(mixed.as_ptr())));
        }
        assert!(ulps(mg[0], 2.5f64.ln()) <= 2);
        assert_eq!(mg[1], f64::NEG_INFINITY);
        assert!(ulps(mg[2], f64::MIN_POSITIVE.ln()) <= 2);
        assert!(mg[3].is_nan());
    }

    #[test]
    fn poisson_eta_lny_and_init_chunk_match_scalar() {
        let mut rng = crate::rng::SplitMix64::new(99);
        let n = 259; // tests vector body + tail of 3
        let y: Vec<f64> = (0..n)
            .map(|i| match i % 5 {
                0 | 1 => 0.0,
                2 => 1e-4 * rng.next_f64(),
                3 => 1.0 + (i % 7) as f64,
                _ => 50.0 * rng.next_f64() + 1e-2,
            })
            .collect();
        let mu_base: Vec<f64> = y.iter().enumerate().map(|(i, &yi)| if i % 4 == 0 { 1e-5 } else { 0.5 * yi + 0.25 }).collect();

        let mut eta_sc = vec![0.0; n];
        let mut eta_av = vec![0.0; n];
        let sum_sc = poisson_eta_lny_slice(&mu_base, &mut eta_sc, &y, false);
        let sum_av = poisson_eta_lny_slice(&mu_base, &mut eta_av, &y, crate::par::has_avx2_fma());
        assert!((sum_sc - sum_av).abs() <= 1e-13 * sum_sc.abs().max(1.0));
        for i in 0..n {
            assert!((eta_sc[i] - eta_av[i]).abs() <= 1e-14 * eta_sc[i].abs().max(1.0));
        }

        for ybar in [None, Some(0.75)] {
            let mut m_sc = mu_base.clone();
            let mut m_av = mu_base.clone();
            let mut e_sc = vec![0.0; n];
            let mut e_av = vec![0.0; n];
            let s_sc = poisson_init_chunk_no_lny(&mut m_sc, &mut e_sc, &y, ybar, false);
            let s_av = poisson_init_chunk_no_lny(&mut m_av, &mut e_av, &y, ybar, crate::par::has_avx2_fma());
            assert!((s_sc - s_av).abs() <= 1e-13 * s_sc.abs().max(1.0));
            for i in 0..n {
                assert_eq!(m_sc[i].to_bits(), m_av[i].to_bits(), "i={i} ybar={ybar:?}");
                assert!((e_sc[i] - e_av[i]).abs() <= 1e-14 * e_sc[i].abs().max(1.0), "i={i}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn ln_pd_avx512_matches_avx2_and_poisson_eta_lny_avx512_matches_scalar() {
        if !crate::par::has_avx512() {
            return;
        }
        use std::arch::x86_64::*;
        let xs = [1e-12, 1e-3, 0.25, 0.75, 1.0, 2.0, 42.5, 1e12, 0.0, -1.0, f64::MIN_POSITIVE, f64::NAN];
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        unsafe fn check_vec8(vals: &[f64; 8]) {
            // SAFETY: caller verified AVX-512F+DQ+VL+AVX2+FMA and slice length.
            unsafe {
                let v8 = _mm512_loadu_pd(vals.as_ptr());
                let g8 = ln_pd_avx512(v8);
                let mut got = [0.0f64; 8];
                _mm512_storeu_pd(got.as_mut_ptr(), g8);
                let g_lo = ln_pd_avx2(_mm256_loadu_pd(vals.as_ptr()));
                let g_hi = ln_pd_avx2(_mm256_loadu_pd(vals.as_ptr().add(4)));
                let mut ref8 = [0.0f64; 8];
                _mm256_storeu_pd(ref8.as_mut_ptr(), g_lo);
                _mm256_storeu_pd(ref8.as_mut_ptr().add(4), g_hi);
                for j in 0..8 {
                    if vals[j].is_nan() {
                        assert!(got[j].is_nan());
                    } else {
                        assert_eq!(got[j].to_bits(), ref8[j].to_bits(), "avx512 vs avx2 bit mismatch at x={:e}", vals[j]);
                    }
                }
            }
        }
        // SAFETY: `has_avx512()` verified above.
        unsafe {
            check_vec8(&xs[0..8].try_into().unwrap());
            check_vec8(&xs[4..12].try_into().unwrap());
        }
        let mut rng = crate::rng::SplitMix64::new(2026);
        let n = 263;
        let y: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 25.0 * rng.next_f64() + 1e-3 }).collect();
        let mu: Vec<f64> = y.iter().map(|&yi| 0.5 * yi + 0.1).collect();
        let mut eta_sc = vec![0.0; n];
        let mut eta_512 = vec![0.0; n];
        let sum_sc = poisson_eta_lny_slice(&mu, &mut eta_sc, &y, false);
        // SAFETY: `has_avx512()` verified above.
        let sum_512 = unsafe { poisson_eta_lny_avx512(&mu, &mut eta_512, &y) };
        assert!((sum_sc - sum_512).abs() <= 1e-13 * sum_sc.abs().max(1.0));
        for i in 0..n {
            assert!((eta_sc[i] - eta_512[i]).abs() <= 1e-14 * eta_sc[i].abs().max(1.0), "i={i}");
        }
    }
}
