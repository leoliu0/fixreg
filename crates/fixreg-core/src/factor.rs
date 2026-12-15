//! Factor encoding (plan sec. 1.2): dense codes 0..n in ascending value order.
//!
//! Numeric factors take a direct-table path when every value is an integer and the value range
//! is at most max(2n, 2^20); otherwise values are mapped to order-preserving u64 keys, sorted,
//! deduplicated and looked up by binary search. Every path is deterministic (the codes are a
//! function of the values only), whatever the thread count.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use rayon::prelude::*;

use crate::api::FactorValues;
use crate::fit::FactorCol;
use crate::error::RfError;
use crate::par::{CHUNK, Pool, alloc_vec, assume_init, chunk_range, has_avx2_fma, map_chunks};

/// Dense level codes of one factor (or interaction) over some set of observations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Codes {
    pub codes: Vec<u32>,
    /// Number of levels; every code is `< n`.
    pub n: u32,
}

/// Order-preserving u64 key of a finite f64; -0.0 and 0.0 share a key.
pub fn f64_key(x: f64) -> u64 {
    let x = if x == 0.0 { 0.0 } else { x };
    let bits = x.to_bits();
    if bits >> 63 == 1 { !bits } else { bits | (1 << 63) }
}

/// Largest value range handled by a direct table for `n` observations.
fn table_limit(n: usize) -> u64 {
    (2 * n as u64).max(1 << 20)
}

/// Encodes a factor. Numeric codes follow numeric order; strings follow byte-lexicographic order.
pub fn factorize(v: &FactorValues, pool: &Pool) -> Result<Codes, RfError> {
    Ok(factorize_with_sorted(v, pool)?.0)
}

/// Like [`factorize`], also reporting whether the produced codes are known non-decreasing.
pub fn factorize_with_sorted(v: &FactorValues, pool: &Pool) -> Result<(Codes, bool), RfError> {
    match *v {
        FactorValues::Num(x) => factorize_num_with_sorted(x, pool),
        FactorValues::Str { bytes, offsets } => Ok((factorize_str(bytes, offsets, pool)?, false)),
    }
}

#[derive(Clone, Copy)]
struct Scan {
    min: f64,
    max: f64,
    nan: bool,
    int: bool,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn speculative_direct_chunk_avx2(
    xs: &[f64],
    cs: &mut [std::mem::MaybeUninit<u32>],
    words: &mut [u64],
    base: f64,
    upper: f64,
) -> bool {
    use std::arch::x86_64::*;
    assert!(xs.len() == cs.len() && words.len() == 1024);
    let vbase = _mm256_set1_pd(base);
    let vupper = _mm256_set1_pd(upper);
    let n = xs.len();
    let xs_ptr = xs.as_ptr();
    let cs_ptr = cs.as_mut_ptr().cast::<u32>();
    let mut k = 0usize;
    while k + 4 <= n {
        // SAFETY: `k + 4 <= n == xs.len() == cs.len()`, and `loadu`/`storeu` handle arbitrary alignment.
        let v = unsafe { _mm256_loadu_pd(xs_ptr.add(k)) };
        let tr = _mm256_round_pd::<11>(v);
        let eq = _mm256_cmp_pd::<_CMP_EQ_OQ>(v, tr);
        let ge = _mm256_cmp_pd::<_CMP_GE_OQ>(v, vbase);
        let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(v, vupper);
        let ok = _mm256_and_pd(eq, _mm256_and_pd(ge, lt));
        if _mm256_movemask_pd(ok) != 0xF {
            return false;
        }
        let idx4 = _mm256_cvttpd_epi32(_mm256_sub_pd(v, vbase));
        // SAFETY: `k + 4 <= cs.len()`.
        unsafe { _mm_storeu_si128(cs_ptr.add(k).cast::<__m128i>(), idx4) };
        let lo64 = _mm_cvtsi128_si64(idx4) as u64;
        let hi64 = _mm_extract_epi64::<1>(idx4) as u64;
        let i0 = ((lo64 as u32) as usize) & 0xFFFF;
        let i1 = (((lo64 >> 32) as u32) as usize) & 0xFFFF;
        let i2 = ((hi64 as u32) as usize) & 0xFFFF;
        let i3 = (((hi64 >> 32) as u32) as usize) & 0xFFFF;
        words[i0 >> 6] |= 1u64 << (i0 & 63);
        words[i1 >> 6] |= 1u64 << (i1 & 63);
        words[i2 >> 6] |= 1u64 << (i2 & 63);
        words[i3 >> 6] |= 1u64 << (i3 & 63);
        k += 4;
    }
    while k < n {
        let v = xs[k];
        if !(v == v.trunc() && v >= base && v < upper) {
            return false;
        }
        let idx = ((v - base) as i64 as usize) & 0xFFFF;
        words[idx >> 6] |= 1u64 << (idx & 63);
        cs[k].write(idx as u32);
        k += 1;
    }
    true
}

fn speculative_direct_chunk(
    xs: &[f64],
    cs: &mut [std::mem::MaybeUninit<u32>],
    words: &mut [u64],
    base: f64,
    upper: f64,
    avx2: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: caller verified `has_avx2_fma()`.
        return unsafe { speculative_direct_chunk_avx2(xs, cs, words, base, upper) };
    }
    let _ = avx2;
    for (c, &v) in cs.iter_mut().zip(xs) {
        if !(v == v.trunc() && v >= base && v < upper) {
            return false;
        }
        let idx = (v - base) as i64 as usize;
        words[idx >> 6] |= 1u64 << (idx & 63);
        c.write(idx as u32);
    }
    true
}

enum RankPlan {
    Empty,
    Identity { nlevels: u32 },
    Shift { shift: u32, nlevels: u32 },
    Map { map: Vec<u32>, nlevels: u32 },
}

fn bitset_ranks_trimmed(words: &[u64]) -> Result<RankPlan, RfError> {
    let mut first_word = None;
    let mut last_word = 0usize;
    let mut present = 0usize;
    for (wi, &w) in words.iter().enumerate() {
        if w != 0 {
            if first_word.is_none() {
                first_word = Some(wi);
            }
            last_word = wi;
            present += w.count_ones() as usize;
        }
    }
    let Some(fw) = first_word else {
        return Ok(RankPlan::Empty);
    };
    let first_idx = fw * 64 + words[fw].trailing_zeros() as usize;
    let last_idx = last_word * 64 + (63 - words[last_word].leading_zeros() as usize);
    let span = last_idx - first_idx + 1;
    if present == span {
        if first_idx == 0 {
            return Ok(RankPlan::Identity { nlevels: present as u32 });
        }
        return Ok(RankPlan::Shift { shift: first_idx as u32, nlevels: present as u32 });
    }
    let range = last_idx + 1;
    let mut map = alloc_vec(range, 0u32)?;
    let mut next = 0u32;
    for (wi, &word) in words.iter().enumerate().take(last_word + 1).skip(fw) {
        let mut w = word;
        let base = wi * 64;
        if w == u64::MAX && base + 64 <= range {
            for b in 0..64 {
                map[base + b] = next + b as u32;
            }
            next += 64;
        } else {
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                map[base + b] = next;
                next += 1;
                w &= w - 1;
            }
        }
    }
    Ok(RankPlan::Map { map, nlevels: next })
}

fn speculative_direct_table_num(x: &[f64], pool: &Pool) -> Result<Option<Codes>, RfError> {
    const CAP: usize = 65_536;
    const NWORDS: usize = CAP / 64;
    let n = x.len();
    if n < 1024 {
        return Ok(None);
    }
    let mut smin = f64::INFINITY;
    let mut smax = f64::NEG_INFINITY;
    for t in 0..16 {
        let idx = if t == 15 { n - 1 } else { (t * (n - 1)) / 15 };
        let v = x[idx];
        if !(v.is_finite() && v == v.trunc() && v.abs() < 9.0e15) {
            return Ok(None);
        }
        smin = smin.min(v);
        smax = smax.max(v);
    }
    if !(smax - smin < CAP as f64) {
        return Ok(None);
    }
    let base = if smin >= 1.0 && smax <= CAP as f64 {
        1.0
    } else if smin >= 0.0 && smax < CAP as f64 {
        0.0
    } else {
        let headroom = ((CAP as f64 - 1.0 - (smax - smin)) * 0.25).floor().max(0.0);
        smin - headroom
    };
    let upper = base + CAP as f64;
    if base.abs() >= 9.0e15 || upper.abs() >= 9.0e15 {
        return Ok(None);
    }
    let avx2 = has_avx2_fma();
    let mut codes = crate::par::take_u32_uninit(n)?;
    let single = pool.threads() <= 1 || n <= CHUNK;
    let words: Vec<u64> = if single {
        let mut w = vec![0u64; NWORDS];
        if !speculative_direct_chunk(x, &mut codes, &mut w, base, upper, avx2) {
            drop(codes);
            return Ok(None);
        }
        w
    } else {
        let aborted = AtomicBool::new(false);
        let words = pool.install(|| {
            codes
                .par_chunks_mut(CHUNK)
                .zip(x.par_chunks(CHUNK))
                .fold(
                    || vec![0u64; NWORDS],
                    |mut local, (cs, xs)| {
                        if aborted.load(Ordering::Relaxed) {
                            return local;
                        }
                        if !speculative_direct_chunk(xs, cs, &mut local, base, upper, avx2) {
                            aborted.store(true, Ordering::Relaxed);
                        }
                        local
                    },
                )
                .reduce(
                    || vec![0u64; NWORDS],
                    |mut a, b| {
                        if !aborted.load(Ordering::Relaxed) {
                            for (dst, &src) in a.iter_mut().zip(&b) {
                                *dst |= src;
                            }
                        }
                        a
                    },
                )
        });
        if aborted.load(Ordering::Relaxed) {
            drop(codes);
            return Ok(None);
        }
        words
    };
    // SAFETY: every slot of `0..n` was written above without aborting.
    let mut codes = unsafe { assume_init(codes) };
    let nlevels = match bitset_ranks_trimmed(&words)? {
        RankPlan::Empty => 0,
        RankPlan::Identity { nlevels } => nlevels,
        RankPlan::Shift { shift, nlevels } => {
            if single {
                for c in &mut codes {
                    *c -= shift;
                }
            } else {
                pool.install(|| {
                    codes.par_chunks_mut(CHUNK).for_each(|cs| {
                        for c in cs {
                            *c -= shift;
                        }
                    })
                });
            }
            nlevels
        }
        RankPlan::Map { map, nlevels } => {
            if single {
                for c in &mut codes {
                    *c = map[*c as usize];
                }
            } else {
                pool.install(|| {
                    codes.par_chunks_mut(CHUNK).for_each(|cs| {
                        for c in cs {
                            *c = map[*c as usize];
                        }
                    })
                });
            }
            nlevels
        }
    };
    Ok(Some(Codes { codes, n: nlevels }))
}

fn factorize_num_with_sorted(x: &[f64], pool: &Pool) -> Result<(Codes, bool), RfError> {
    let n = x.len();
    if n == 0 {
        return Ok((Codes { codes: Vec::new(), n: 0 }, true));
    }
    if let Some(c) = ascending_runs(x, pool)? {
        return Ok((c, true));
    }
    if let Some(c) = speculative_direct_table_num(x, pool)? {
        return Ok((c, false));
    }
    let parts = map_chunks(pool, n, CHUNK, |_, r| scan(&x[r]));
    let s = parts.iter().fold(Scan { min: f64::INFINITY, max: f64::NEG_INFINITY, nan: false, int: true }, |a, b| Scan {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
        nan: a.nan | b.nan,
        int: a.int & b.int,
    });
    if s.nan {
        return Err(RfError::InvalidInput("missing values in factor".into()));
    }
    if s.int && s.max - s.min < table_limit(n) as f64 {
        return Ok((direct_table_num(x, s.min, (s.max - s.min) as usize + 1, pool)?, false));
    }
    let keys: Vec<u64> = pool.install(|| x.par_iter().map(|&v| f64_key(v)).collect());
    Ok((sort_encode(&keys, pool)?, false))
}

/// Range, NaN and integrality of `x`. Four independent branch-free lanes, so the loop
/// vectorizes; NaN fails every comparison (it is not an integer), so it is only searched for
/// when some value is not an integer.
fn scan(x: &[f64]) -> Scan {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            // SAFETY: CPU feature flag confirmed AVX2 availability.
            return unsafe { scan_avx2(x) };
        }
    }
    scan_scalar(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_avx2(x: &[f64]) -> Scan {
    use std::arch::x86_64::*;
    let mut vmin = _mm256_set1_pd(f64::INFINITY);
    let mut vmax = _mm256_set1_pd(f64::NEG_INFINITY);
    let abs_mask = _mm256_set1_pd(f64::from_bits(0x7FFF_FFFF_FFFF_FFFF));
    let lim = _mm256_set1_pd(9.0e15);
    let all_ones = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    let mut bad = _mm256_setzero_pd();
    let quads = x.chunks_exact(4);
    let rest = quads.remainder();
    for q in quads {
        let v = unsafe { _mm256_loadu_pd(q.as_ptr()) };
        vmin = _mm256_min_pd(vmin, v);
        vmax = _mm256_max_pd(vmax, v);
        // _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC = 11: truncate without setting precision flags.
        let tr = _mm256_round_pd::<11>(v);
        let eq = _mm256_cmp_pd::<_CMP_EQ_OQ>(v, tr);
        let lt = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_and_pd(v, abs_mask), lim);
        let ok = _mm256_and_pd(eq, lt);
        bad = _mm256_or_pd(bad, _mm256_andnot_pd(ok, all_ones));
    }
    let mut lo_arr = [0.0f64; 4];
    let mut hi_arr = [0.0f64; 4];
    unsafe {
        _mm256_storeu_pd(lo_arr.as_mut_ptr(), vmin);
        _mm256_storeu_pd(hi_arr.as_mut_ptr(), vmax);
    }
    let mut min = lo_arr[0].min(lo_arr[1]).min(lo_arr[2]).min(lo_arr[3]);
    let mut max = hi_arr[0].max(hi_arr[1]).max(hi_arr[2]).max(hi_arr[3]);
    let mut int = _mm256_movemask_pd(bad) == 0;
    for &v in rest {
        min = min.min(v);
        max = max.max(v);
        int &= (v == v.trunc()) & (v.abs() < 9.0e15);
    }
    Scan { min, max, nan: !int && x.iter().any(|v| v.is_nan()), int }
}

fn scan_scalar(x: &[f64]) -> Scan {
    let (mut min, mut max, mut bad) = ([f64::INFINITY; 4], [f64::NEG_INFINITY; 4], [0u64; 4]);
    let quads = x.chunks_exact(4);
    let rest = quads.remainder();
    for q in quads {
        for k in 0..4 {
            let v = q[k];
            min[k] = if v < min[k] { v } else { min[k] };
            max[k] = if v > max[k] { v } else { max[k] };
            bad[k] |= u64::from(!((v == v.trunc()) & (v.abs() < 9.0e15)));
        }
    }
    for &v in rest {
        min[0] = if v < min[0] { v } else { min[0] };
        max[0] = if v > max[0] { v } else { max[0] };
        bad[0] |= u64::from(!((v == v.trunc()) & (v.abs() < 9.0e15)));
    }
    let int = bad.iter().all(|b| *b == 0);
    Scan {
        min: min.iter().fold(f64::INFINITY, |a, &b| a.min(b)),
        max: max.iter().fold(f64::NEG_INFINITY, |a, &b| a.max(b)),
        nan: !int && x.iter().any(|v| v.is_nan()),
        int,
    }
}

#[inline(always)]
fn mark_bit(present: &[AtomicU64], idx: usize) {
    let mask = 1u64 << (idx & 63);
    let cell = &present[idx >> 6];
    if (cell.load(Ordering::Relaxed) & mask) == 0 {
        cell.fetch_or(mask, Ordering::Relaxed);
    }
}

/// Counts present bits in a bitset word slice; returns the dense rank map only when gaps exist.
fn bitset_ranks(words: &[u64], range: usize) -> Result<(Option<Vec<u32>>, u32), RfError> {
    let present: usize = words.iter().map(|w| w.count_ones() as usize).sum();
    if present == range {
        return Ok((None, range as u32));
    }
    let mut map = alloc_vec(range, 0u32)?;
    let mut next = 0u32;
    for (wi, &word) in words.iter().enumerate() {
        let mut w = word;
        let base = wi * 64;
        if w == u64::MAX && base + 64 <= range {
            for b in 0..64 {
                map[base + b] = next + b as u32;
            }
            next += 64;
        } else {
            while w != 0 {
                let b = w.trailing_zeros() as usize;
                map[base + b] = next;
                next += 1;
                w &= w - 1;
            }
        }
    }
    Ok((Some(map), next))
}

/// [`direct_table`] for integer values `lo..lo + range` (slice loops; x - lo is an exact
/// nonnegative integer, so the cheap i64 conversion applies).
fn direct_table_num(x: &[f64], lo: f64, range: usize, pool: &Pool) -> Result<Codes, RfError> {
    let single = pool.threads() <= 1 || x.len() <= CHUNK;
    let nwords = range.div_ceil(64);
    let mut codes = crate::par::take_u32_uninit(x.len())?;
    let words: Vec<u64> = if single {
        let mut w = vec![0u64; nwords];
        for (c, &v) in codes.iter_mut().zip(x) {
            let idx = (v - lo) as i64 as usize;
            w[idx >> 6] |= 1u64 << (idx & 63);
            c.write(idx as u32);
        }
        w
    } else if nwords <= 4096 {
        pool.install(|| {
            codes
                .par_chunks_mut(CHUNK)
                .zip(x.par_chunks(CHUNK))
                .fold(
                    || vec![0u64; nwords],
                    |mut local, (cs, xs)| {
                        for (c, &v) in cs.iter_mut().zip(xs) {
                            let idx = (v - lo) as i64 as usize;
                            local[idx >> 6] |= 1u64 << (idx & 63);
                            c.write(idx as u32);
                        }
                        local
                    },
                )
                .reduce(
                    || vec![0u64; nwords],
                    |mut a, b| {
                        for (dst, &src) in a.iter_mut().zip(&b) {
                            *dst |= src;
                        }
                        a
                    },
                )
        })
    } else {
        let present: Vec<AtomicU64> = (0..nwords).map(|_| AtomicU64::new(0)).collect();
        pool.install(|| {
            codes.par_chunks_mut(CHUNK).zip(x.par_chunks(CHUNK)).for_each(|(cs, xs)| {
                for (c, &v) in cs.iter_mut().zip(xs) {
                    let idx = (v - lo) as i64 as usize;
                    mark_bit(&present, idx);
                    c.write(idx as u32);
                }
            })
        });
        present.into_iter().map(AtomicU64::into_inner).collect()
    };
    // SAFETY: every chunk wrote each of its elements above.
    let mut codes = unsafe { assume_init(codes) };
    let (map, n) = bitset_ranks(&words, range)?;
    drop(words);
    if let Some(map) = map {
        if single {
            for c in &mut codes {
                *c = map[*c as usize];
            }
        } else {
            pool.install(|| {
                codes.par_chunks_mut(CHUNK).for_each(|cs| {
                    for c in cs {
                        *c = map[*c as usize];
                    }
                })
            });
        }
    }
    Ok(Codes { codes, n })
}

#[cfg(target_arch = "x86_64")]
const fn make_step_lut() -> [[u32; 4]; 16] {
    let mut lut = [[0u32; 4]; 16];
    let mut m = 0usize;
    while m < 16 {
        let b0 = (m & 1) as u32;
        let b1 = ((m >> 1) & 1) as u32;
        let b2 = ((m >> 2) & 1) as u32;
        let b3 = ((m >> 3) & 1) as u32;
        lut[m] = [b0, b0 + b1, b0 + b1 + b2, b0 + b1 + b2 + b3];
        m += 1;
    }
    lut
}

#[cfg(target_arch = "x86_64")]
static STEP_LUT: [[u32; 4]; 16] = make_step_lut();

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ascending_runs_chunk_avx2(xs: &[f64], cs: &mut [std::mem::MaybeUninit<u32>]) -> Option<u32> {
    use std::arch::x86_64::*;
    let len = xs.len();
    if len == 0 {
        return Some(0);
    }
    if xs[0].is_nan() {
        return None;
    }
    cs[0].write(0);
    let mut k = 0u32;
    let mut i = 1usize;
    let x_ptr = xs.as_ptr();
    let c_ptr = cs.as_mut_ptr().cast::<u32>();
    while i < len {
        let block_end = (i + 256).min(len);
        // SAFETY: `1 <= i` and `i + 4 <= len`, so both unaligned loads stay within `xs[0..len]` and `c_ptr[i..i+4]` within `cs`.
        unsafe {
            while i + 4 <= block_end {
                let v_prev = _mm256_loadu_pd(x_ptr.add(i - 1));
                let v_cur = _mm256_loadu_pd(x_ptr.add(i));
                if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(v_cur, v_prev)) != 0xF {
                    return None;
                }
                let neq = _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NEQ_OQ>(v_cur, v_prev)) as usize;
                let step = _mm_loadu_si128(STEP_LUT[neq].as_ptr().cast());
                let vc = _mm_add_epi32(_mm_set1_epi32(k as i32), step);
                _mm_storeu_si128(c_ptr.add(i).cast(), vc);
                k += STEP_LUT[neq][3];
                i += 4;
            }
        }
        let mut prev = xs[i - 1];
        while i < block_end {
            let v = xs[i];
            let step = v != prev;
            if (step & !(v > prev)) || v.is_nan() {
                return None;
            }
            k += u32::from(step);
            prev = v;
            cs[i].write(k);
            i += 1;
        }
    }
    Some(k)
}

/// Codes of ascending values (data sorted by this factor): the runs of equal values numbered in
/// one pass. `None` as soon as a value descends or is NaN. Each part numbers its runs from 0 and
/// is shifted afterwards, so the codes do not depend on the number of parts.
fn ascending_runs(x: &[f64], pool: &Pool) -> Result<Option<Codes>, RfError> {
    // Unsorted data almost always shows within its first values.
    if !x[..x.len().min(256)].is_sorted_by(|a, b| a <= b) {
        return Ok(None);
    }
    let n = x.len();
    let mut codes = crate::par::take_u32_uninit(n)?;
    let avx2 = crate::par::has_avx2_fma();
    if pool.threads() <= 1 || n <= CHUNK {
        #[cfg(target_arch = "x86_64")]
        if avx2 && n >= 16 {
            // SAFETY: AVX2 verified; `codes` has length `n == x.len()`.
            let Some(k) = (unsafe { ascending_runs_chunk_avx2(x, &mut codes) }) else {
                return Ok(None);
            };
            // SAFETY: `ascending_runs_chunk_avx2` wrote every element of `0..n`.
            return Ok(Some(Codes { codes: unsafe { assume_init(codes) }, n: k + 1 }));
        }
        let mut prev = x[0];
        let mut k = 0u32;
        for (cb, xb) in codes.chunks_mut(256).zip(x.chunks(256)) {
            let mut bad = prev.is_nan();
            for (c, &v) in cb.iter_mut().zip(xb) {
                let step = v != prev;
                bad |= step & !(v > prev);
                k += u32::from(step);
                prev = v;
                c.write(k);
            }
            if bad {
                return Ok(None);
            }
        }
        // SAFETY: the loop wrote every element of `0..n`.
        return Ok(Some(Codes { codes: unsafe { assume_init(codes) }, n: k + 1 }));
    }
    let size = n.div_ceil(pool.threads().min(n.div_ceil(CHUNK)).max(1));
    let last: Vec<Option<u32>> = pool.install(|| {
        codes
            .par_chunks_mut(size)
            .enumerate()
            .map(|(j, cs)| {
                let xs = &x[j * size..j * size + cs.len()];
                #[cfg(target_arch = "x86_64")]
                if avx2 && xs.len() >= 16 {
                    // SAFETY: AVX2 verified; `xs.len() == cs.len()`.
                    return unsafe { ascending_runs_chunk_avx2(xs, cs) };
                }
                let mut prev = xs[0];
                let mut k = 0u32;
                // Blocks of 256, branch free inside, so unsorted data stops after one block.
                for (cb, xb) in cs.chunks_mut(256).zip(xs.chunks(256)) {
                    let mut bad = prev.is_nan();
                    for (c, &v) in cb.iter_mut().zip(xb) {
                        let step = v != prev;
                        bad |= step & !(v > prev);
                        k += u32::from(step);
                        prev = v;
                        c.write(k);
                    }
                    if bad {
                        return None;
                    }
                }
                Some(k)
            })
            .collect()
    });
    let mut base = Vec::with_capacity(last.len());
    let mut next = 0u32;
    for (j, l) in last.iter().enumerate() {
        let Some(l) = *l else { return Ok(None) };
        if j > 0 {
            let (a, b) = (x[j * size - 1], x[j * size]);
            if b < a {
                return Ok(None);
            }
            next += u32::from(b != a);
        }
        base.push(next);
        next += l;
    }
    // SAFETY: every part ran to completion, writing each of its elements.
    let mut codes = unsafe { assume_init(codes) };
    if base.iter().any(|&b| b > 0) {
        pool.install(|| {
            codes.par_chunks_mut(size).zip(&base).for_each(|(cs, &b)| cs.iter_mut().for_each(|c| *c += b));
        });
    }
    Ok(Some(Codes { codes, n: next + 1 }))
}

/// Codes via a presence table over `0..range` (`slot(i)` is observation i's table index).
fn direct_table(n: usize, range: usize, slot: impl Fn(usize) -> usize + Sync, pool: &Pool) -> Result<Codes, RfError> {
    let single = pool.threads() <= 1 || n <= CHUNK;
    let nwords = range.div_ceil(64);
    let words: Vec<u64> = if single {
        let mut w = vec![0u64; nwords];
        for i in 0..n {
            let idx = slot(i);
            w[idx >> 6] |= 1u64 << (idx & 63);
        }
        w
    } else {
        let present: Vec<AtomicU64> = (0..nwords).map(|_| AtomicU64::new(0)).collect();
        pool.install(|| (0..n.div_ceil(CHUNK)).into_par_iter().for_each(|c| chunk_range(c, n, CHUNK).for_each(|i| mark_bit(&present, slot(i)))));
        present.into_iter().map(AtomicU64::into_inner).collect()
    };
    let (map, next) = bitset_ranks(&words, range)?;
    drop(words);
    let mut codes = crate::par::take_u32_uninit(n)?;
    match map {
        None => {
            if single {
                for (i, c) in codes.iter_mut().enumerate() {
                    c.write(slot(i) as u32);
                }
            } else {
                pool.install(|| {
                    codes.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, cs)| {
                        for (k, c) in cs.iter_mut().enumerate() {
                            c.write(slot(ci * CHUNK + k) as u32);
                        }
                    })
                });
            }
        }
        Some(map) => {
            if single {
                for (i, c) in codes.iter_mut().enumerate() {
                    c.write(map[slot(i)]);
                }
            } else {
                pool.install(|| {
                    codes.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, cs)| {
                        for (k, c) in cs.iter_mut().enumerate() {
                            c.write(map[slot(ci * CHUNK + k)]);
                        }
                    })
                });
            }
        }
    }
    // SAFETY: every chunk wrote each of its elements.
    Ok(Codes { codes: unsafe { assume_init(codes) }, n: next })
}

fn sort_encode(keys: &[u64], pool: &Pool) -> Result<Codes, RfError> {
    let mut uniq = alloc_vec(0, 0u64)?;
    uniq.try_reserve_exact(keys.len()).map_err(|_| RfError::OutOfMemory)?;
    uniq.extend_from_slice(keys);
    pool.install(|| uniq.par_sort_unstable());
    uniq.dedup();
    let codes = pool.install(|| {
        keys.par_iter().with_min_len(4096).map(|k| uniq.binary_search(k).expect("level present") as u32).collect()
    });
    Ok(Codes { codes, n: uniq.len() as u32 })
}

fn factorize_str(bytes: &[u8], offsets: &[u32], pool: &Pool) -> Result<Codes, RfError> {
    let n = offsets.len().saturating_sub(1);
    let get = |i: usize| &bytes[offsets[i] as usize..offsets[i + 1] as usize];
    let mut uniq: Vec<&[u8]> = pool.install(|| (0..n).into_par_iter().map(get).collect());
    pool.install(|| uniq.par_sort_unstable());
    uniq.dedup();
    let codes = pool.install(|| {
        (0..n).into_par_iter().with_min_len(1024).map(|i| uniq.binary_search(&get(i)).expect("level present") as u32).collect()
    });
    Ok(Codes { codes, n: uniq.len() as u32 })
}

/// Interaction of several factors (`a#b#c`): codes follow lexicographic order of (a, b, c)
/// over the combinations that occur.
pub fn combine(parts: &[&Codes], pool: &Pool) -> Result<Codes, RfError> {
    match parts {
        [] => Err(RfError::Internal("combine: no factors".into())),
        [one] => {
            let n = one.codes.len();
            if n <= CHUNK || pool.threads() <= 1 {
                Ok((*one).clone())
            } else {
                let mut out = crate::par::take_u32_uninit(n)?;
                let csz = n.div_ceil(pool.threads()).max(CHUNK);
                let src = one.codes.as_slice();
                pool.install(|| {
                    out.par_chunks_mut(csz).zip(src.par_chunks(csz)).for_each(|(dst, s)| {
                        // SAFETY: `dst` and `s` are valid, non-overlapping, and share length `s.len()`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(s.as_ptr(), dst.as_mut_ptr().cast::<u32>(), s.len());
                        }
                    });
                });
                // SAFETY: every element in `0..n` was written by `copy_nonoverlapping`.
                let codes = unsafe { assume_init(out) };
                Ok(Codes { codes, n: one.n })
            }
        }
        _ => {
            let mut radix: u128 = 1;
            for p in parts {
                radix *= u128::from(p.n.max(1));
                if radix >= 1u128 << 63 {
                    return Err(RfError::InvalidInput("interaction has too many levels".into()));
                }
            }
            let n = parts[0].codes.len();
            let key = |i: usize| parts.iter().fold(0u64, |acc, p| acc * u64::from(p.n) + u64::from(p.codes[i]));
            if radix as u64 <= table_limit(n) {
                direct_table(n, (radix as usize).max(1), |i| key(i) as usize, pool)
            } else {
                let keys: Vec<u64> = pool.install(|| (0..n).into_par_iter().with_min_len(4096).map(key).collect());
                sort_encode(&keys, pool)
            }
        }
    }
}

/// Gathers `codes.codes[kept[j]]` into `dst[j]` while marking seen levels in `local`.
/// Uses contiguous run copies (skipping bitset writes once all `range <= 64` levels are seen).
#[inline]
fn restrict_chunk_bitset(src: &[u32], ks: &[u32], dst: &mut [std::mem::MaybeUninit<u32>], local: &mut [u64], range: usize) {
    debug_assert_eq!(ks.len(), dst.len());
    let len = ks.len();
    if len == 0 {
        return;
    }
    let src_len = src.len();
    let src_p = src.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<u32>();
    let ks_p = ks.as_ptr();
    if local.len() == 1 && range <= 64 {
        let full_mask = if range == 64 { u64::MAX } else { (1u64 << range) - 1 };
        let mut w0 = local[0];
        let mut j = 0usize;
        while j < len {
            if w0 == full_mask {
                while j + 8 <= len {
                    // SAFETY: `j + 7 < len == ks.len()`.
                    let i0 = unsafe { *ks_p.add(j) as usize };
                    let i7 = unsafe { *ks_p.add(j + 7) as usize };
                    if i7 == i0 + 7 {
                        let mut run = 8usize;
                        while j + run + 8 <= len && unsafe { *ks_p.add(j + run + 7) as usize } == i0 + run + 7 {
                            run += 8;
                        }
                        if i0 + run <= src_len {
                            // SAFETY: `i0 + run <= src_len`, `j + run <= len == dst.len()`, buffers are disjoint.
                            unsafe {
                                std::ptr::copy_nonoverlapping(src_p.add(i0), dst_p.add(j), run);
                            }
                            j += run;
                            continue;
                        }
                    }
                    dst[j].write(src[i0]);
                    j += 1;
                }
                while j < len {
                    dst[j].write(src[ks[j] as usize]);
                    j += 1;
                }
                break;
            }
            let c = src[ks[j] as usize];
            dst[j].write(c);
            w0 |= 1u64 << (c & 63);
            j += 1;
        }
        local[0] = w0;
        return;
    }
    let nwords = local.len();
    let loc_p = local.as_mut_ptr();
    let mut j = 0usize;
    while j + 8 <= len {
        // SAFETY: `j + 7 < len == ks.len()`.
        let i0 = unsafe { *ks_p.add(j) as usize };
        let i7 = unsafe { *ks_p.add(j + 7) as usize };
        if i7 == i0 + 7 && i0 + 8 <= src_len {
            let mut run = 8usize;
            while j + run + 8 <= len && i0 + run + 8 <= src_len && unsafe { *ks_p.add(j + run + 7) as usize } == i0 + run + 7 {
                run += 8;
            }
            // SAFETY: `i0 + run <= src_len`, `j + run <= len == dst.len()`, buffers are disjoint, and `wi < nwords` checked below.
            unsafe {
                std::ptr::copy_nonoverlapping(src_p.add(i0), dst_p.add(j), run);
                let sp = src_p.add(i0);
                let mut t = 0usize;
                while t + 4 <= run {
                    let c0 = *sp.add(t) as usize;
                    let c1 = *sp.add(t + 1) as usize;
                    let c2 = *sp.add(t + 2) as usize;
                    let c3 = *sp.add(t + 3) as usize;
                    let w0 = c0 >> 6;
                    let w1 = c1 >> 6;
                    let w2 = c2 >> 6;
                    let w3 = c3 >> 6;
                    if (w0 | w1 | w2 | w3) < nwords {
                        *loc_p.add(w0) |= 1u64 << (c0 & 63);
                        *loc_p.add(w1) |= 1u64 << (c1 & 63);
                        *loc_p.add(w2) |= 1u64 << (c2 & 63);
                        *loc_p.add(w3) |= 1u64 << (c3 & 63);
                    } else {
                        for &(c, wi) in &[(c0, w0), (c1, w1), (c2, w2), (c3, w3)] {
                            if wi < nwords {
                                *loc_p.add(wi) |= 1u64 << (c & 63);
                            }
                        }
                    }
                    t += 4;
                }
            }
            j += run;
        } else {
            let c = src[i0];
            dst[j].write(c);
            local[(c as usize) >> 6] |= 1u64 << (c & 63);
            j += 1;
        }
    }
    while j < len {
        let c = src[ks[j] as usize];
        dst[j].write(c);
        local[(c as usize) >> 6] |= 1u64 << (c & 63);
        j += 1;
    }
}

/// [`compact`] given the ascending indices of the kept observations (parallel): the kept codes
/// are gathered, then renumbered only if some level vanished.
pub fn restrict(codes: &Codes, kept: &[u32], pool: &Pool) -> Result<Codes, RfError> {
    let single = pool.threads() <= 1 || kept.len() <= CHUNK;
    let range = codes.n as usize;
    let nwords = range.div_ceil(64);
    let mut out = crate::par::take_u32_uninit(kept.len())?;
    let words: Vec<u64> = if single {
        let mut w = vec![0u64; nwords];
        restrict_chunk_bitset(&codes.codes, kept, &mut out, &mut w, range);
        w
    } else if nwords <= 4096 {
        let ch = crate::par::chunk_for(kept.len(), pool.threads(), CHUNK);
        pool.install(|| {
            out.par_chunks_mut(ch)
                .zip(kept.par_chunks(ch))
                .fold(
                    || vec![0u64; nwords],
                    |mut local, (o, ks)| {
                        restrict_chunk_bitset(&codes.codes, ks, o, &mut local, range);
                        local
                    },
                )
                .reduce(
                    || vec![0u64; nwords],
                    |mut a, b| {
                        for (dst, &src) in a.iter_mut().zip(&b) {
                            *dst |= src;
                        }
                        a
                    },
                )
        })
    } else {
        let present: Vec<AtomicU64> = (0..nwords).map(|_| AtomicU64::new(0)).collect();
        let ch = crate::par::chunk_for(kept.len(), pool.threads(), CHUNK);
        pool.install(|| {
            out.par_chunks_mut(ch).zip(kept.par_chunks(ch)).for_each(|(o, ks)| {
                for (x, &i) in o.iter_mut().zip(ks) {
                    let c = codes.codes[i as usize];
                    x.write(c);
                    mark_bit(&present, c as usize);
                }
            })
        });
        present.into_iter().map(AtomicU64::into_inner).collect()
    };
    // SAFETY: every chunk wrote each of its elements.
    let mut out = unsafe { assume_init(out) };
    let (new_id, next) = bitset_ranks(&words, range)?;
    if let Some(new_id) = new_id {
        if single {
            out.iter_mut().for_each(|c| *c = new_id[*c as usize]);
        } else {
            let ch = crate::par::chunk_for(out.len(), pool.threads(), CHUNK);
            pool.install(|| out.par_chunks_mut(ch).for_each(|o| o.iter_mut().for_each(|c| *c = new_id[*c as usize])));
        }
    }
    Ok(Codes { codes: out, n: next })
}

#[inline]
fn restrict_chunk_dense(src: &[u32], ks: &[u32], dst: &mut [std::mem::MaybeUninit<u32>]) {
    debug_assert_eq!(ks.len(), dst.len());
    let len = ks.len();
    if len == 0 {
        return;
    }
    let src_len = src.len();
    let src_p = src.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<u32>();
    let ks_p = ks.as_ptr();
    let mut j = 0usize;
    while j + 8 <= len {
        // SAFETY: `j + 7 < len == ks.len()`.
        let i0 = unsafe { *ks_p.add(j) as usize };
        let i7 = unsafe { *ks_p.add(j + 7) as usize };
        if i7 == i0 + 7 && i0 + 8 <= src_len {
            let mut run = 8usize;
            while j + run + 64 <= len && i0 + run + 64 <= src_len && unsafe { *ks_p.add(j + run + 63) as usize } == i0 + run + 63 {
                run += 64;
            }
            while j + run + 8 <= len && i0 + run + 8 <= src_len && unsafe { *ks_p.add(j + run + 7) as usize } == i0 + run + 7 {
                run += 8;
            }
            // SAFETY: `i0 + run <= src_len`, `j + run <= len == dst.len()`, disjoint buffers.
            unsafe {
                std::ptr::copy_nonoverlapping(src_p.add(i0), dst_p.add(j), run);
            }
            j += run;
        } else {
            dst[j].write(src[i0]);
            j += 1;
        }
    }
    while j < len {
        dst[j].write(src[ks[j] as usize]);
        j += 1;
    }
}

/// [`restrict`] when the caller has already proven that all `0..codes.n` levels remain present
/// in `kept`: pure contiguous-run gather with zero bitset updates or remapping.
pub fn restrict_known_dense(codes: &Codes, kept: &[u32], pool: &Pool) -> Result<Codes, RfError> {
    let single = pool.threads() <= 1 || kept.len() <= CHUNK;
    let mut out = crate::par::take_u32_uninit(kept.len())?;
    if single {
        restrict_chunk_dense(&codes.codes, kept, &mut out);
    } else {
        let ch = crate::par::chunk_for(kept.len(), pool.threads(), CHUNK);
        pool.install(|| {
            out.par_chunks_mut(ch).zip(kept.par_chunks(ch)).for_each(|(o, ks)| {
                restrict_chunk_dense(&codes.codes, ks, o);
            });
        });
    }
    // SAFETY: every chunk wrote each of its elements.
    let out = unsafe { assume_init(out) };
    Ok(Codes { codes: out, n: codes.n })
}

/// [`restrict`] for already non-decreasing `codes` and strictly ascending `kept`: computes dense
/// ranks in linear time with zero bitset or remap table.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn restrict_sorted_chunk_avx512(src: &[u32], kc: &[u32], dst: &mut [std::mem::MaybeUninit<u32>]) -> (u32, u32, u32) {
    use std::arch::x86_64::*;

    let len = kc.len();
    assert_eq!(dst.len(), len);
    let src_len = src.len();
    let first = src[kc[0] as usize];
    let mut prev = first;
    let mut k = 0u32;
    dst[0].write(0);
    let src_p = src.as_ptr();
    let kc_p = kc.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<u32>();
    // SAFETY: bounds checked before each SIMD access and AVX-512F+DQ+VL verified by caller.
    unsafe {
        let not_one = _mm512_set1_epi32(!1i32);
        let mut j = 1usize;
        while j < len {
            let i0 = *kc_p.add(j) as usize;
            if j + 16 <= len && i0 > 0 && i0 + 16 <= src_len && *kc_p.add(j + 15) as usize == i0 + 15 && *src_p.add(i0 - 1) == prev {
                let off = k.wrapping_sub(prev);
                let v_off = _mm512_set1_epi32(off as i32);
                let mut cur = i0;
                let cur0 = i0;
                while j + 16 <= len && cur + 16 <= src_len && *kc_p.add(j + 15) as usize == cur + 15 {
                    let v = _mm512_loadu_si512(src_p.add(cur).cast());
                    let vp = _mm512_loadu_si512(src_p.add(cur - 1).cast());
                    let diff = _mm512_sub_epi32(v, vp);
                    if _mm512_test_epi32_mask(diff, not_one) != 0 {
                        break;
                    }
                    _mm512_storeu_si512(dst_p.add(j).cast(), _mm512_add_epi32(v, v_off));
                    cur += 16;
                    j += 16;
                }
                if cur > cur0 {
                    prev = *src_p.add(cur - 1);
                    k = prev.wrapping_add(off);
                    continue;
                }
            }
            let c = src[i0];
            k += u32::from(c != prev);
            prev = c;
            dst[j].write(k);
            j += 1;
        }
    }
    (first, prev, k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn restrict_sorted_chunk_avx2(src: &[u32], kc: &[u32], dst: &mut [std::mem::MaybeUninit<u32>]) -> (u32, u32, u32) {
    use std::arch::x86_64::*;

    let len = kc.len();
    assert_eq!(dst.len(), len);
    let src_len = src.len();
    let first = src[kc[0] as usize];
    let mut prev = first;
    let mut k = 0u32;
    dst[0].write(0);
    let src_p = src.as_ptr();
    let kc_p = kc.as_ptr();
    let dst_p = dst.as_mut_ptr().cast::<u32>();
    // SAFETY: bounds checked before each SIMD access and AVX2+FMA verified by caller.
    unsafe {
        let not_one = _mm256_set1_epi32(!1i32);
        let mut j = 1usize;
        while j < len {
            let i0 = *kc_p.add(j) as usize;
            if j + 8 <= len && i0 > 0 && i0 + 8 <= src_len && *kc_p.add(j + 7) as usize == i0 + 7 && *src_p.add(i0 - 1) == prev {
                let off = k.wrapping_sub(prev);
                let v_off = _mm256_set1_epi32(off as i32);
                let mut cur = i0;
                let cur0 = i0;
                while j + 8 <= len && cur + 8 <= src_len && *kc_p.add(j + 7) as usize == cur + 7 {
                    let v = _mm256_loadu_si256(src_p.add(cur).cast());
                    let vp = _mm256_loadu_si256(src_p.add(cur - 1).cast());
                    let diff = _mm256_sub_epi32(v, vp);
                    if _mm256_testz_si256(diff, not_one) == 0 {
                        break;
                    }
                    _mm256_storeu_si256(dst_p.add(j).cast(), _mm256_add_epi32(v, v_off));
                    cur += 8;
                    j += 8;
                }
                if cur > cur0 {
                    prev = *src_p.add(cur - 1);
                    k = prev.wrapping_add(off);
                    continue;
                }
            }
            let c = src[i0];
            k += u32::from(c != prev);
            prev = c;
            dst[j].write(k);
            j += 1;
        }
    }
    (first, prev, k)
}

#[inline]
fn restrict_sorted_chunk(src: &[u32], kc: &[u32], dst: &mut [std::mem::MaybeUninit<u32>]) -> (u32, u32, u32) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::par::has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA.
            return unsafe { restrict_sorted_chunk_avx512(src, kc, dst) };
        }
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA.
            return unsafe { restrict_sorted_chunk_avx2(src, kc, dst) };
        }
    }
    let first = src[kc[0] as usize];
    let mut prev = first;
    let mut k = 0u32;
    for (d, &idx) in dst.iter_mut().zip(kc) {
        let c = src[idx as usize];
        k += u32::from(c != prev);
        prev = c;
        d.write(k);
    }
    (first, prev, k)
}

pub(crate) fn restrict_sorted(codes: &Codes, kept: &[u32], pool: &Pool) -> Result<Codes, RfError> {
    debug_assert!(kept.windows(2).all(|w| w[0] < w[1]));
    debug_assert!(codes.codes.windows(2).all(|w| w[0] <= w[1]));
    if kept.is_empty() {
        return Ok(Codes { codes: Vec::new(), n: 0 });
    }
    let single = pool.threads() <= 1 || kept.len() <= CHUNK;
    let mut out = crate::par::take_u32_uninit(kept.len())?;
    if single {
        let (_, _, k) = restrict_sorted_chunk(&codes.codes, kept, &mut out);
        // SAFETY: every slot of `0..kept.len()` was written above.
        return Ok(Codes { codes: unsafe { assume_init(out) }, n: k + 1 });
    }
    let ch = crate::par::chunk_for(kept.len(), pool.threads(), CHUNK);
    let chunk_info: Vec<(u32, u32, u32)> = pool.install(|| {
        out.par_chunks_mut(ch)
            .zip(kept.par_chunks(ch))
            .map(|(dst, kc)| restrict_sorted_chunk(&codes.codes, kc, dst))
            .collect()
    });
    // SAFETY: every chunk wrote all of its elements above.
    let mut out = unsafe { assume_init(out) };
    let mut bases = Vec::with_capacity(chunk_info.len());
    let mut base = 0u32;
    for (ci, &(first, _last, _local_max)) in chunk_info.iter().enumerate() {
        if ci > 0 {
            let (_, prev_last, prev_max) = chunk_info[ci - 1];
            base += prev_max + u32::from(first != prev_last);
        }
        bases.push(base);
    }
    let total_n = base + chunk_info.last().map_or(0, |x| x.2) + 1;
    if bases.iter().any(|&b| b > 0) {
        pool.install(|| {
            out.par_chunks_mut(ch).zip(bases.par_iter()).for_each(|(dst, &b)| {
                if b > 0 {
                    for c in dst {
                        *c += b;
                    }
                }
            })
        });
    }
    Ok(Codes { codes: out, n: total_n })
}

/// Encodes a host factor column of the `fit` layer over all its rows. Missing entries (non-finite
/// values, the integer NA sentinels, out-of-range codes) share one extra level; callers drop
/// those rows and [`restrict`] the codes to the estimation sample. Without missing entries the
/// codes are dense: numeric levels in ascending order, pre-coded levels in the host's order
/// (unused levels removed).
pub fn factorize_col(col: &FactorCol, pool: &Pool) -> Result<Codes, RfError> {
    match *col {
        FactorCol::F64(x) => {
            let finite = |v: f64| v.is_finite();
            let all_fin = if pool.threads() <= 1 || x.len() <= CHUNK {
                x.iter().all(|&v| finite(v))
            } else {
                let ch = crate::par::chunk_for(x.len(), pool.threads(), CHUNK);
                pool.install(|| x.par_chunks(ch).all(|c| c.iter().all(|&v| finite(v))))
            };
            if all_fin {
                return Ok(factorize_num_with_sorted(x, pool)?.0);
            }
            let ch = crate::par::chunk_for(x.len(), pool.threads(), CHUNK);
            let parts = map_chunks(pool, x.len(), ch, |_, r| {
                x[r].iter().filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY, true), |(lo, hi, int), &v| {
                    (lo.min(v), hi.max(v), int && v == v.trunc() && v.abs() < 9.0e15)
                })
            });
            let (lo, hi, int) = parts.iter().fold((f64::INFINITY, f64::NEG_INFINITY, true), |a, b| (a.0.min(b.0), a.1.max(b.1), a.2 && b.2));
            if lo > hi {
                return direct_table(x.len(), 1, |_| 0, pool);
            }
            if int && hi - lo < table_limit(x.len()) as f64 {
                let slot = |i: usize| if x[i].is_finite() { (x[i] - lo) as i64 as usize + 1 } else { 0 };
                return direct_table(x.len(), (hi - lo) as usize + 2, slot, pool);
            }
            // Key 0 is the NaN bit pattern with every bit set, never the key of a finite value.
            let keys: Vec<u64> = if pool.threads() <= 1 || x.len() <= CHUNK {
                x.iter().map(|&v| if v.is_finite() { f64_key(v) } else { 0 }).collect()
            } else {
                pool.install(|| x.par_iter().map(|&v| if v.is_finite() { f64_key(v) } else { 0 }).collect())
            };
            sort_encode(&keys, pool)
        }
        FactorCol::I32(x) => factorize_int(x.len(), |i| (x[i] != i32::MIN).then(|| i64::from(x[i])), pool),
        FactorCol::I64(x) => factorize_int(x.len(), |i| (x[i] != i64::MIN).then_some(x[i]), pool),
        FactorCol::Codes { codes, nlevels, base } => {
            let slot = |i: usize| {
                let l = i64::from(codes[i]) - i64::from(base);
                if (0..i64::from(nlevels)).contains(&l) { l as usize + 1 } else { 0 }
            };
            direct_table(codes.len(), nlevels as usize + 1, slot, pool)
        }
    }
}

/// [`factorize_col`] for integer values (`None` = missing): a direct table over the value range
/// when it is small, else sorted order-preserving keys (missing = key 0, which no value maps to
/// because the i64 sentinel `i64::MIN` is itself missing).
fn factorize_int(n: usize, value: impl Fn(usize) -> Option<i64> + Sync, pool: &Pool) -> Result<Codes, RfError> {
    let parts = map_chunks(pool, n, CHUNK, |_, r| r.filter_map(&value).fold((i64::MAX, i64::MIN), |(lo, hi), v| (lo.min(v), hi.max(v))));
    let (lo, hi) = parts.iter().fold((i64::MAX, i64::MIN), |a, b| (a.0.min(b.0), a.1.max(b.1)));
    if lo > hi {
        return direct_table(n, 1, |_| 0, pool);
    }
    let range = i128::from(hi) - i128::from(lo);
    if range < i128::from(table_limit(n)) {
        return direct_table(n, range as usize + 2, |i| value(i).map_or(0, |v| (v - lo) as usize + 1), pool);
    }
    let keys: Vec<u64> = pool.install(|| (0..n).into_par_iter().with_min_len(4096).map(|i| value(i).map_or(0, |v| (v ^ i64::MIN) as u64)).collect());
    sort_encode(&keys, pool)
}

/// Restricts `codes` to the observations with `keep[i]` and renumbers the surviving levels
/// densely, preserving their order.
pub fn compact(codes: &Codes, keep: &[bool]) -> Codes {
    // Nothing dropped: dense codes stay dense (every level occurs), so the codes are unchanged.
    if keep.len() == codes.codes.len() && keep.iter().all(|k| *k) {
        return codes.clone();
    }
    let mut new_id = vec![u32::MAX; codes.n as usize];
    for (&c, &k) in codes.codes.iter().zip(keep) {
        if k {
            new_id[c as usize] = 0;
        }
    }
    let mut next = 0u32;
    for id in new_id.iter_mut() {
        if *id == 0 {
            *id = next;
            next += 1;
        }
    }
    let kept = codes.codes.iter().zip(keep).filter(|(_, k)| **k).map(|(&c, _)| new_id[c as usize]).collect();
    Codes { codes: kept, n: next }
}

/// Renumbers a non-decreasing raw `u32` code vector in place into dense `0..g`, returning `g`.
/// Returns `g` with zero writes when the input is already dense (`0..g`).
pub fn renumber_sorted_u32_in_place(codes: &mut [u32], pool: &Pool) -> u32 {
    let n = codes.len();
    if n == 0 {
        return 0;
    }
    debug_assert!(codes.windows(2).all(|w| w[0] <= w[1]));
    let ch = crate::par::chunk_for(n, pool.threads(), CHUNK);
    let nc = n.div_ceil(ch);
    let already_dense = codes[0] == 0
        && if nc <= 1 || pool.threads() <= 1 {
            codes.windows(2).all(|w| w[1] - w[0] <= 1)
        } else {
            pool.install(|| {
                (0..nc).into_par_iter().all(|c| {
                    let r = chunk_range(c, n, ch);
                    let start = r.start.max(1);
                    (start..r.end).all(|i| codes[i] - codes[i - 1] <= 1)
                })
            })
        };
    if already_dense {
        return codes[n - 1] + 1;
    }
    if nc <= 1 || pool.threads() <= 1 {
        let mut id = 0u32;
        let mut prev = codes[0];
        for x in codes.iter_mut() {
            if *x != prev {
                id += 1;
                prev = *x;
            }
            *x = id;
        }
        return id + 1;
    }
    let prev_vals: Vec<u32> = (0..nc)
        .map(|c| {
            let s = c * ch;
            if s == 0 { codes[0] } else { codes[s - 1] }
        })
        .collect();
    let jumps: Vec<u32> = pool.install(|| {
        (0..nc)
            .into_par_iter()
            .map(|c| {
                let r = chunk_range(c, n, ch);
                let mut cnt = 0u32;
                let mut prev = prev_vals[c];
                for &v in &codes[r] {
                    if v != prev {
                        cnt += 1;
                        prev = v;
                    }
                }
                cnt
            })
            .collect()
    });
    let mut bases = Vec::with_capacity(nc);
    let mut acc = 0u32;
    for &j in &jumps {
        bases.push(acc);
        acc += j;
    }
    let total = acc + 1;
    pool.install(|| {
        codes.par_chunks_mut(ch).enumerate().for_each(|(c, dst)| {
            let mut id = bases[c];
            let mut prev = prev_vals[c];
            for x in dst {
                if *x != prev {
                    id += 1;
                    prev = *x;
                }
                *x = id;
            }
        });
    });
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;

    fn simple(keys: &[u64]) -> Codes {
        let mut u = keys.to_vec();
        u.sort_unstable();
        u.dedup();
        Codes { codes: keys.iter().map(|k| u.binary_search(k).unwrap() as u32).collect(), n: u.len() as u32 }
    }

    #[test]
    fn numeric_paths_agree_with_sorting() {
        with_pool(4, |pool| {
            let mut s = crate::rng::SplitMix64::new(3);
            let small: Vec<f64> = (0..50_000).map(|_| (s.next_u64() % 97) as f64 - 40.0).collect();
            let wide: Vec<f64> = (0..50_000).map(|_| (s.next_u64() % 1000) as f64 * 1e9).collect();
            let frac: Vec<f64> = (0..50_000).map(|_| (s.next_u64() % 300) as f64 * 0.25 - 7.0).collect();
            for x in [&small, &wide, &frac] {
                let got = factorize(&FactorValues::Num(x), pool).unwrap();
                let want = simple(&x.iter().map(|&v| f64_key(v)).collect::<Vec<_>>());
                assert_eq!(got, want);
            }
            let a = factorize(&FactorValues::Num(&small), pool).unwrap();
            let b = factorize(&FactorValues::Num(&frac), pool).unwrap();
            let got = combine(&[&a, &b], pool).unwrap();
            let want = simple(&(0..a.codes.len()).map(|i| u64::from(a.codes[i]) * 1000 + u64::from(b.codes[i])).collect::<Vec<_>>());
            assert_eq!(got, want);
            let nan = [1.0, f64::NAN];
            assert!(factorize(&FactorValues::Num(&nan), pool).is_err());
            let bytes = b"bbaab";
            let offsets = [0u32, 1, 2, 3, 4, 5];
            let s = factorize(&FactorValues::Str { bytes, offsets: &offsets }, pool).unwrap();
            assert_eq!(s, Codes { codes: vec![1, 1, 0, 0, 1], n: 2 });
        })
        .unwrap();
    }

    #[test]
    fn fast_paths_agree_with_sorting_for_any_threads() {
        let mut s = crate::rng::SplitMix64::new(5);
        let n = 100_000;
        let mut sorted: Vec<f64> = (0..n).map(|_| (s.next_u64() % 5000) as f64).collect();
        sorted.sort_by(f64::total_cmp);
        let mut late_descent = sorted.clone();
        late_descent[n - 1] = -1.0;
        let mut sorted_frac: Vec<f64> = (0..n).map(|_| (s.next_u64() % 700) as f64 * 0.3 - 9.0).collect();
        sorted_frac.sort_by(f64::total_cmp);
        let zeros = vec![-1.0, -0.0, 0.0, -0.0, 0.0, 2.5, 2.5, 7.0];
        // Table edges: x[0] at the top / bottom of a range just below the table limit.
        let lim = table_limit(n) as f64;
        let mut top: Vec<f64> = (0..n).map(|_| 5e6 - (s.next_u64() % lim as u64) as f64).collect();
        top[0] = 5e6;
        top[1] = 5e6 - lim + 1.0;
        let bottom: Vec<f64> = top.iter().map(|v| -v).collect();
        let mut over = top.clone();
        over[2] = 5e6 - lim;
        for x in [&sorted, &late_descent, &sorted_frac, &zeros, &top, &bottom, &over] {
            let want = simple(&x.iter().map(|&v| f64_key(v)).collect::<Vec<_>>());
            for threads in [1, 3, 8] {
                let got = with_pool(threads, |pool| factorize(&FactorValues::Num(x), pool).unwrap()).unwrap();
                assert_eq!(got, want);
            }
        }
        let mut nan_end = sorted.clone();
        nan_end[n - 1] = f64::NAN;
        for threads in [1, 3] {
            assert!(with_pool(threads, |pool| factorize(&FactorValues::Num(&nan_end), pool).is_err()).unwrap());
        }
        // restrict == compact.
        let c = Codes { codes: (0..n).map(|_| (s.next_u64() % 3000) as u32).collect(), n: 3000 };
        let keep: Vec<bool> = (0..n).map(|_| s.next_u64() % 7 != 0).collect();
        let kept: Vec<u32> = (0..n as u32).filter(|&i| keep[i as usize]).collect();
        for threads in [1, 4] {
            assert_eq!(with_pool(threads, |pool| restrict(&c, &kept, pool).unwrap()).unwrap(), compact(&c, &keep));
        }
    }

    #[test]
    fn direct_table_num_fused_dense_and_gapped_determinism() {
        let mut s = crate::rng::SplitMix64::new(202612);
        let n = 150_000usize;
        // Dense covers every integer in 100..2500 (`map == None`); gapped omits every 3rd (`map == Some(...)`).
        let mut dense: Vec<f64> = (0..n).map(|i| 100.0 + ((i + (s.next_u64() as usize)) % 2400) as f64).collect();
        for i in 0..2400 {
            dense[i] = 100.0 + i as f64;
        }
        let gapped: Vec<f64> = (0..n).map(|_| 100.0 + ((s.next_u64() % 800) * 3) as f64).collect();
        for (tag, x) in [("dense", &dense), ("gapped", &gapped)] {
            let want = simple(&x.iter().map(|&v| f64_key(v)).collect::<Vec<_>>());
            let mut det = Vec::new();
            for threads in [1usize, 4usize] {
                let got = with_pool(threads, |pool| factorize(&FactorValues::Num(x), pool).unwrap()).unwrap();
                assert_eq!(got, want, "{tag} threads={threads}");
                det.push(got);
            }
            assert_eq!(det[0], det[1], "{tag} determinism");
        }
    }

    #[test]
    fn speculative_direct_table_and_restrict_sorted_determinism() {
        let mut s = crate::rng::SplitMix64::new(0xFA_C702_28);
        let n = 150_000usize;

        // 1. Speculative hits:
        //    - 1-based dense (identity, zero remap)
        //    - 0-based dense (identity, zero remap)
        //    - shifted dense (in-place shift, no map alloc)
        //    - shifted gapped (trimmed map alloc)
        let one_based: Vec<f64> = (0..n).map(|i| ((i % 2000) + 1) as f64).collect();
        let base0: Vec<f64> = (0..n).map(|_| (s.next_u64() % 2000) as f64).collect();
        let shifted_dense: Vec<f64> = (0..n).map(|i| (10 + (i % 500)) as f64).collect();
        let years: Vec<f64> = (0..n).map(|_| 1990.0 + (s.next_u64() % 35) as f64).collect();
        let gapped: Vec<f64> = (0..n).map(|_| 100.0 + ((s.next_u64() % 300) * 3) as f64).collect();

        // 2. Speculative aborts: `0.0` late when `base = 1.0`, late out-of-range, late non-integer, wide range.
        let mut abort_zero_after_base1 = one_based.clone();
        abort_zero_after_base1[n - 17] = 0.0;
        let mut abort_oor = years.clone();
        abort_oor[n - 17] = 1990.0 + 100_000.0;
        let mut abort_frac = base0.clone();
        abort_frac[n / 2 + 17] = 3.25;
        let wide: Vec<f64> = (0..n).map(|i| (i * 5) as f64).collect();
        let mut wide_unsorted = wide;
        wide_unsorted.swap(0, n - 1);

        for (tag, vals) in [
            ("one_based", &one_based),
            ("base0", &base0),
            ("shifted_dense", &shifted_dense),
            ("years", &years),
            ("gapped", &gapped),
            ("abort_zero_after_base1", &abort_zero_after_base1),
            ("abort_oor", &abort_oor),
            ("abort_frac", &abort_frac),
            ("wide_unsorted", &wide_unsorted),
        ] {
            let want = simple(&vals.iter().map(|&v| f64_key(v)).collect::<Vec<_>>());
            let mut det = Vec::new();
            for th in [1usize, 4, 8, 16] {
                let (c, sorted) = with_pool(th, |pool| factorize_with_sorted(&FactorValues::Num(vals), pool).unwrap()).unwrap();
                assert!(!sorted, "{tag}: expected unsorted flag");
                assert_eq!(c, want, "{tag} T={th}");
                det.push(c);
            }
            assert!(det.windows(2).all(|w| w[0] == w[1]), "{tag} determinism");
        }

        // Late NaN abort must return Err cleanly.
        let mut abort_nan = years;
        abort_nan[n - 17] = f64::NAN;
        for th in [1usize, 4] {
            assert!(with_pool(th, |pool| factorize(&FactorValues::Num(&abort_nan), pool).is_err()).unwrap());
        }

        // restrict_sorted with sorted runs spanning CHUNK boundaries + empty kept.
        let mut sorted_vals: Vec<f64> = Vec::with_capacity(n);
        let mut g = 0usize;
        while sorted_vals.len() < n {
            let run = (s.next_u64() % 11) as usize + 1;
            for _ in 0..run.min(n - sorted_vals.len()) {
                sorted_vals.push(g as f64);
            }
            g += 1;
        }
        let (sc, is_sorted) = with_pool(4, |pool| factorize_with_sorted(&FactorValues::Num(&sorted_vals), pool).unwrap()).unwrap();
        assert!(is_sorted);
        assert_eq!(with_pool(1, |pool| restrict_sorted(&sc, &[], pool).unwrap()).unwrap(), Codes { codes: Vec::new(), n: 0 });
        for keep_mod in [3u64, 7u64, 100u64] {
            let kept: Vec<u32> = (0..n as u32).filter(|&_i| s.next_u64() % keep_mod == 0).collect();
            let want = with_pool(1, |pool| restrict(&sc, &kept, pool).unwrap()).unwrap();
            for th in [1usize, 4, 8, 16] {
                let got = with_pool(th, |pool| restrict_sorted(&sc, &kept, pool).unwrap()).unwrap();
                assert_eq!(got, want, "restrict_sorted mod={keep_mod} T={th}");
            }
        }
    }

    #[test]
    fn ascending_runs_avx2_edge_lengths_and_faults() {
        for len in 1..=515usize {
            let mut vals = Vec::with_capacity(len);
            let mut cur = -50.0;
            for i in 0..len {
                if i % 3 == 0 {
                    cur += 1.0;
                }
                vals.push(cur);
            }
            let (c1, s1) = with_pool(1, |pool| factorize_with_sorted(&FactorValues::Num(&vals), pool).unwrap()).unwrap();
            let (c4, s4) = with_pool(4, |pool| factorize_with_sorted(&FactorValues::Num(&vals), pool).unwrap()).unwrap();
            assert!(s1 && s4, "len={len} should detect sorted");
            assert_eq!(c1, c4, "len={len} T=1 vs T=4 mismatch");
        }
        let base_sorted: Vec<f64> = (0..600).map(|i| (i / 2) as f64).collect();
        for off in [0usize, 1, 3, 4, 255, 256, 300] {
            let mut desc = base_sorted.clone();
            desc[off] = if off == 0 { 100.0 } else { desc[off - 1] - 1.0 };
            for th in [1usize, 4] {
                let (codes, sorted) = with_pool(th, |pool| factorize_with_sorted(&FactorValues::Num(&desc), pool).unwrap()).unwrap();
                assert!(!sorted, "desc off={off} T={th} must report unsorted");
                assert_eq!(codes.codes.len(), desc.len());
            }
        }
        for nan_pos in [0usize, 3, 4, 15, 255, 260] {
            let mut nan_vals = base_sorted.clone();
            nan_vals[nan_pos] = f64::NAN;
            for th in [1usize, 4] {
                let res = with_pool(th, |pool| factorize(&FactorValues::Num(&nan_vals), pool)).unwrap();
                assert!(res.is_err(), "nan_pos={nan_pos} T={th} must error");
            }
        }
    }

    #[test]
    fn renumber_sorted_u32_in_place_handles_dense_shifted_gapped_and_single() {
        with_pool(1, |p| assert_eq!(renumber_sorted_u32_in_place(&mut [], p), 0)).unwrap();
        let n = CHUNK * 2 + 137;
        // 1. Already dense 0..g (zero-write fast path).
        let dense: Vec<u32> = (0..n as u32).map(|i| i / 5).collect();
        // 2. Shifted non-zero start.
        let shifted: Vec<u32> = dense.iter().map(|&c| c + 7).collect();
        // 3. Gapped across chunk boundaries and equal runs crossing CHUNK.
        let gapped: Vec<u32> = (0..n as u32).map(|i| (i / 17) * 5 + 3).collect();
        // 4. Single constant value.
        let single = vec![42u32; n];
        for (name, raw) in [("dense", dense), ("shifted", shifted), ("gapped", gapped), ("single", single)] {
            let mut expected = raw.clone();
            let mut g_ref = 1u32;
            let mut prev = expected[0];
            for x in &mut expected {
                if *x != prev {
                    g_ref += 1;
                    prev = *x;
                }
                *x = g_ref - 1;
            }
            for th in [1usize, 4] {
                let mut got = raw.clone();
                let g_got = with_pool(th, |pool| renumber_sorted_u32_in_place(&mut got, pool)).unwrap();
                assert_eq!(g_got, g_ref, "{name} T={th} level count");
                assert_eq!(got, expected, "{name} T={th} codes");
            }
        }
    }
}
