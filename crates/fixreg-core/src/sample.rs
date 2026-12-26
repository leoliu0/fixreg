//! Estimation sample (plan sec. 1.3): reghdfe's cyclic singleton removal, extended with the GLM
//! `fe` separation rule.
//!
//! Each pass counts the level sizes of one term over the current sample and drops the
//! observations of offending levels. Without frequency weights the counts are exact integers
//! (per-part histograms, parallel); with fweights, or Poisson depvars with negative values, the
//! serial f64 path keeps the exact weighted-sum semantics. Both give the same sample.

use std::ops::Range;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::api::Family;
use crate::par::{CHUNK, Pool};

/// GLM `fe` separation: Poisson drops FE groups with sum y = 0; logit also drops groups with sum y = count.
#[derive(Clone, Copy, Debug)]
pub struct SepRule<'a> {
    /// Depvar over the same observations as the codes (logit: any nonzero value counts as 1).
    pub y: &'a [f64],
    pub family: Family,
}

/// Separation outcome input for [`drop_singletons_with_sep_input`]: either full depvar values or
/// pre-encoded 1-byte sign flags (`0` zero, `1` positive, `2` negative). Pre-encoded flags require
/// `fw.is_none()` and no `2` when `family == Family::Poisson`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum SepInput<'a> {
    Values(SepRule<'a>),
    Flags { flags: &'a [u8], family: Family },
}

/// Optional summary of term pass 1 computed during fused reading/factorization on all-alive data.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Pass1State {
    /// Every observation in pass 1 survives (0 singletons and 0 fe-separated).
    Clean,
    /// Precomputed pass-1 per-level verdict (`0` keep, `1` singleton, `2` fe-separated).
    Verdict(Vec<u8>),
    /// Full-sample per-level counts (`count[0..g]`, and `pos[0..g]` when separation is active).
    /// Enables exact incremental dead-observation subtraction across cyclic passes.
    Counts { count: Vec<u32>, pos: Vec<u32> },
    /// Pass 1 has drops, and the term must be scanned to attribute exact counts.
    HasDrop,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropCounts {
    /// Observations dropped because their FE group had count 1.
    pub singletons: u64,
    /// Observations dropped by the `fe` separation rule.
    pub fe_separated: u64,
}

/// One absorbed term: codes over all observations and its number of levels.
#[derive(Clone, Copy, Debug)]
pub struct TermCodes<'a> {
    pub codes: &'a [u32],
    pub g: usize,
}

/// Iteratively drops singleton observations (when `singletons`) and `fe`-separated observations
/// (when `sep` is given) until no term changes, cycling over terms in absorb order exactly as
/// reghdfe does. `alive` is the current sample and is updated in place. With fweights, group
/// counts are weight sums.
pub fn drop_singletons(
    terms: &[TermCodes],
    alive: &mut [bool],
    fw: Option<&[f64]>,
    sep: Option<SepRule>,
    singletons: bool,
    pool: &Pool,
) -> DropCounts {
    drop_singletons_fast(terms, None, alive, fw, sep, singletons, pool)
}

/// Faster [`drop_singletons`] accepting optional `sorted_hints` (one bool per term) and packing
/// nonzero indicators into a compact bitset fused with negative-`y` scanning.
pub(crate) fn drop_singletons_fast(
    terms: &[TermCodes],
    sorted_hints: Option<&[bool]>,
    alive: &mut [bool],
    fw: Option<&[f64]>,
    sep: Option<SepRule>,
    singletons: bool,
    pool: &Pool,
) -> DropCounts {
    drop_singletons_with_sep_input(terms, sorted_hints, alive, fw, sep.map(SepInput::Values), singletons, pool).0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_flags_nz_avx2(flags: &[u8], out: &mut [u64]) {
    use std::arch::x86_64::*;

    let n = flags.len();
    let full = n / 64;
    debug_assert!(out.len() >= n.div_ceil(64));
    let fp = flags.as_ptr();
    let op = out.as_mut_ptr();
    // SAFETY: `full * 64 <= n == flags.len()` and `out.len() >= n.div_ceil(64)`.
    unsafe {
        let z = _mm256_setzero_si256();
        for wi in 0..full {
            let p = fp.add(wi * 64);
            let v0 = _mm256_loadu_si256(p.cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(32).cast::<__m256i>());
            let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v0, z)) as u32);
            let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(v1, z)) as u32);
            *op.add(wi) = u64::from(m0) | (u64::from(m1) << 32);
        }
        let rem = n - full * 64;
        if rem > 0 {
            let mut w = 0u64;
            for b in 0..rem {
                w |= u64::from(*fp.add(full * 64 + b) != 0) << b;
            }
            *op.add(full) = w;
        }
    }
}

fn build_sep_state<'a>(
    fw: Option<&[f64]>,
    sep: Option<SepInput<'a>>,
    pool: &Pool,
) -> (bool, Option<(Family, Vec<u64>)>, Option<SepRule<'a>>) {
    match (fw, sep) {
        (Some(_), Some(SepInput::Flags { .. })) => unreachable!("SepInput::Flags requires fw.is_none()"),
        (Some(_), Some(SepInput::Values(rule))) => (true, None, Some(rule)),
        (Some(_), None) => (true, None, None),
        (None, None) => (false, None, None),
        (None, Some(SepInput::Flags { flags, family })) => {
            if family == Family::Poisson {
                debug_assert!(!flags.contains(&2));
            }
            let n = flags.len();
            let nwords = n.div_ceil(64);
            let mut y_nz = vec![0u64; nwords];
            debug_assert_eq!(CHUNK % 64, 0);
            if n > 0 {
                #[cfg(target_arch = "x86_64")]
                let avx2 = crate::par::has_avx2_fma();
                if n <= CHUNK || pool.threads() <= 1 {
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: AVX2 verified and `y_nz.len() == n.div_ceil(64)`.
                        unsafe { pack_flags_nz_avx2(flags, &mut y_nz) };
                    } else {
                        for (wi, fc) in flags.chunks(64).enumerate() {
                            let mut w = 0u64;
                            for (b, &f) in fc.iter().enumerate() {
                                w |= u64::from(f != 0) << b;
                            }
                            y_nz[wi] = w;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for (wi, fc) in flags.chunks(64).enumerate() {
                        let mut w = 0u64;
                        for (b, &f) in fc.iter().enumerate() {
                            w |= u64::from(f != 0) << b;
                        }
                        y_nz[wi] = w;
                    }
                } else {
                    let words_per_chunk = CHUNK / 64;
                    pool.install(|| {
                        flags
                            .par_chunks(CHUNK)
                            .zip(y_nz.par_chunks_mut(words_per_chunk))
                            .for_each(|(fc, wc)| {
                                #[cfg(target_arch = "x86_64")]
                                if avx2 {
                                    // SAFETY: AVX2 verified and `wc.len() >= fc.len().div_ceil(64)`.
                                    unsafe { pack_flags_nz_avx2(fc, wc) };
                                    return;
                                }
                                for (wi, sub) in fc.chunks(64).enumerate() {
                                    let mut w = 0u64;
                                    for (b, &f) in sub.iter().enumerate() {
                                        w |= u64::from(f != 0) << b;
                                    }
                                    wc[wi] = w;
                                }
                            });
                    });
                }
            }
            (false, Some((family, y_nz)), None)
        }
        (None, Some(SepInput::Values(rule))) => {
            let n = rule.y.len();
            let nwords = n.div_ceil(64);
            let mut y_nz = vec![0u64; nwords];
            debug_assert_eq!(CHUNK % 64, 0);
            let check_neg = rule.family == Family::Poisson;
            let any_neg = if n == 0 {
                false
            } else if n <= CHUNK || pool.threads() <= 1 {
                let mut neg = false;
                for (wi, yc) in rule.y.chunks(64).enumerate() {
                    let mut w = 0u64;
                    for (b, &v) in yc.iter().enumerate() {
                        if check_neg {
                            neg |= !(v >= 0.0);
                        }
                        w |= u64::from(v != 0.0) << b;
                    }
                    y_nz[wi] = w;
                }
                neg
            } else {
                let words_per_chunk = CHUNK / 64;
                pool.install(|| {
                    rule.y
                        .par_chunks(CHUNK)
                        .zip(y_nz.par_chunks_mut(words_per_chunk))
                        .map(|(yc, wc)| {
                            let mut neg = false;
                            for (wi, sub) in yc.chunks(64).enumerate() {
                                let mut w = 0u64;
                                for (b, &v) in sub.iter().enumerate() {
                                    if check_neg {
                                        neg |= !(v >= 0.0);
                                    }
                                    w |= u64::from(v != 0.0) << b;
                                }
                                wc[wi] = w;
                            }
                            neg
                        })
                        .reduce(|| false, |a, b| a | b)
                })
            };
            if check_neg && any_neg {
                (true, None, Some(rule))
            } else {
                (false, Some((rule.family, y_nz)), None)
            }
        }
    }
}

/// [`drop_singletons_fast`] generalized over [`SepInput`] so unweighted callers can pass 1-byte
/// `y_sep` flags directly without materializing an `f64` depvar slice. Also returns
/// `levels_intact[q] == true` when term `q` was scanned after the final drop and every level
/// `0..terms[q].g` still has count > 0.
pub(crate) fn drop_singletons_with_sep_input(
    terms: &[TermCodes],
    sorted_hints: Option<&[bool]>,
    alive: &mut [bool],
    fw: Option<&[f64]>,
    sep: Option<SepInput>,
    singletons: bool,
    pool: &Pool,
) -> (DropCounts, Vec<bool>) {
    let mut out = DropCounts::default();
    let nterms = terms.len();
    let mut levels_intact = vec![false; nterms];
    if nterms == 0 || (!singletons && sep.is_none()) {
        return (out, levels_intact);
    }
    let (serial, sep_bits, sep_serial) = build_sep_state(fw, sep, pool);
    let sorted_flags: Vec<bool> = match sorted_hints {
        Some(h) => {
            debug_assert_eq!(h.len(), nterms);
            for (idx, t) in terms.iter().enumerate() {
                debug_assert!(!h[idx] || is_non_decreasing(t.codes, pool));
            }
            h.to_vec()
        }
        None => terms.iter().map(|t| is_non_decreasing(t.codes, pool)).collect(),
    };
    let sep_ref = sep_bits.as_ref().map(|(fam, bits)| (*fam, bits.as_slice()));
    let mut remaining = nterms;
    let mut i = 0usize;
    while remaining > 0 {
        let idx = i % nterms;
        let t = terms[idx];
        i += 1;
        let (s, f, intact) = if serial {
            let (s, f) = pass_serial(t, alive, fw, sep_serial, singletons);
            (s, f, false)
        } else {
            pass_parallel(t, sorted_flags[idx], alive, sep_ref, singletons, pool)
        };
        out.singletons += s;
        out.fe_separated += f;
        if s + f > 0 {
            levels_intact.fill(false);
            remaining = nterms - 1;
        } else {
            levels_intact[idx] = intact;
            remaining -= 1;
        }
    }
    (out, levels_intact)
}

/// [`drop_singletons_with_sep_input`] for terms of which some have only slopes. The `fe` rule holds for the
/// others: without an intercept, outcomes that are all zero separate no observation by themselves.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drop_by_terms(
    terms: &[TermCodes],
    intercept: &[bool],
    sorted_hints: &[bool],
    alive: &mut [bool],
    fw: Option<&[f64]>,
    sep: Option<SepInput>,
    singletons: bool,
    pool: &Pool,
) -> (DropCounts, Vec<bool>) {
    if sep.is_none() || intercept.iter().all(|&i| i) {
        return drop_singletons_with_sep_input(terms, Some(sorted_hints), alive, fw, sep, singletons, pool);
    }
    let own = || (0..terms.len()).filter(|&q| intercept[q]);
    let (with, hints): (Vec<TermCodes>, Vec<bool>) = own().map(|q| (terms[q], sorted_hints[q])).unzip();
    let mut out = DropCounts::default();
    loop {
        let (a, _) = drop_singletons_with_sep_input(&with, Some(&hints), alive, fw, sep, singletons, pool);
        let (b, levels_intact) = drop_singletons_with_sep_input(terms, Some(sorted_hints), alive, fw, None, singletons, pool);
        out.singletons += a.singletons + b.singletons;
        out.fe_separated += a.fe_separated;
        if b.singletons == 0 {
            return (out, levels_intact);
        }
    }
}

/// Like [`drop_singletons_with_sep_input`], skipping `alive` allocation when every term's
/// precomputed pass-1 state is [`Pass1State::Clean`]. Once any term drops observations,
/// subsequent terms run normal parallel/cascading passes so drop attribution matches `reghdfe`.
/// Also returns `levels_intact[q] == true` whenever term `q` was verified dense after the last drop.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drop_singletons_preencoded(
    terms: &[TermCodes],
    sorted_hints: &[bool],
    pass1: &mut [Option<Pass1State>],
    n: usize,
    fw: Option<&[f64]>,
    sep: Option<SepInput>,
    singletons: bool,
    pool: &Pool,
) -> (DropCounts, Option<Vec<bool>>, Vec<bool>) {
    let nterms = terms.len();
    debug_assert_eq!(sorted_hints.len(), nterms);
    debug_assert_eq!(pass1.len(), nterms);
    let mut levels_intact = vec![false; nterms];
    if nterms == 0 || (!singletons && sep.is_none()) {
        return (DropCounts::default(), None, levels_intact);
    }
    let (serial, sep_bits, sep_serial) = build_sep_state(fw, sep, pool);
    if serial {
        let mut alive = vec![true; n];
        let mut out = DropCounts::default();
        let mut remaining = nterms;
        let mut i = 0usize;
        while remaining > 0 {
            let idx = i % nterms;
            let (s, f) = pass_serial(terms[idx], &mut alive, fw, sep_serial, singletons);
            i += 1;
            out.singletons += s;
            out.fe_separated += f;
            remaining = if s + f > 0 { nterms - 1 } else { remaining - 1 };
        }
        let dropped = (out.singletons + out.fe_separated > 0).then_some(alive);
        return (out, dropped, levels_intact);
    }
    for (idx, t) in terms.iter().enumerate() {
        debug_assert!(!sorted_hints[idx] || is_non_decreasing(t.codes, pool));
    }
    let sep_ref = sep_bits.as_ref().map(|(fam, bits)| (*fam, bits.as_slice()));
    let max_dead = n / 4;
    let mut dead_valid = n <= u32::MAX as usize;
    let mut dead_runs: Vec<(u32, u32)> = Vec::new();
    let mut n_dead = 0usize;
    let mut term_hist: Vec<Option<(Vec<u32>, Vec<u32>, usize)>> = vec![None; nterms];
    let mut alive_opt: Option<Vec<bool>> = None;
    let mut out = DropCounts::default();
    let mut first_drop_at = None;
    for q in 0..nterms {
        match pass1[q].take() {
            Some(Pass1State::Clean) => continue,
            Some(Pass1State::Verdict(verdict)) => {
                if verdict.iter().all(|&v| v == 0) {
                    continue;
                }
                let al = alive_opt.get_or_insert_with(|| vec![true; n]);
                let collect = dead_valid;
                let (s, f, runs) = apply_verdict_collect(terms[q].codes, &verdict, al, collect, max_dead, pool);
                out.singletons += s;
                out.fe_separated += f;
                if s + f > 0 {
                    append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (s + f) as usize, runs, max_dead);
                    first_drop_at = Some(q);
                    break;
                }
            }
            Some(Pass1State::Counts { mut count, mut pos }) => {
                let valid_hist = count.len() == terms[q].g && (sep_ref.is_none() || pos.len() == terms[q].g);
                if !valid_hist {
                    let al = alive_opt.get_or_insert_with(|| vec![true; n]);
                    let (s, f, _, runs) = pass_parallel_collect(terms[q], sorted_hints[q], al, true, sep_ref, singletons, dead_valid, max_dead, pool);
                    out.singletons += s;
                    out.fe_separated += f;
                    if s + f > 0 {
                        append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (s + f) as usize, runs, max_dead);
                        first_drop_at = Some(q);
                        break;
                    }
                    continue;
                }
                let (verdict, _all_present, any_drop) = verdict_from_counts(&count, &pos, sep_ref.map(|(f, _)| f), singletons);
                if !any_drop {
                    term_hist[q] = Some((count, pos, 0));
                    continue;
                }
                let al = alive_opt.get_or_insert_with(|| vec![true; n]);
                let (s, f, runs) = apply_verdict_collect(terms[q].codes, &verdict, al, dead_valid, max_dead, pool);
                out.singletons += s;
                out.fe_separated += f;
                if s + f > 0 {
                    append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (s + f) as usize, runs, max_dead);
                    zero_dropped_counts(&mut count, &mut pos, &verdict);
                    term_hist[q] = Some((count, pos, dead_runs.len()));
                    first_drop_at = Some(q);
                    break;
                }
                term_hist[q] = Some((count, pos, 0));
            }
            Some(Pass1State::HasDrop) | None => {
                let al = alive_opt.get_or_insert_with(|| vec![true; n]);
                let (s, f, _, runs) = pass_parallel_collect(terms[q], sorted_hints[q], al, true, sep_ref, singletons, dead_valid, max_dead, pool);
                out.singletons += s;
                out.fe_separated += f;
                if s + f > 0 {
                    append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (s + f) as usize, runs, max_dead);
                    first_drop_at = Some(q);
                    break;
                }
            }
        }
    }
    let Some(q0) = first_drop_at else {
        return (DropCounts::default(), None, levels_intact);
    };
    for q in (q0 + 1)..nterms {
        if let Some(Pass1State::Counts { count, pos }) = pass1[q].take() {
            if count.len() == terms[q].g && (sep_ref.is_none() || pos.len() == terms[q].g) {
                term_hist[q] = Some((count, pos, 0));
            }
        }
    }
    let mut alive = alive_opt.expect("allocated on first drop");
    let mut remaining = nterms - 1;
    let mut i = q0 + 1;
    while remaining > 0 {
        let idx = i % nterms;
        i += 1;
        let has_other_hist = term_hist.iter().enumerate().any(|(q, h)| q != idx && h.is_some());
        let (s, f, intact) = if dead_valid && term_hist[idx].is_some() {
            let (count, pos, cursor) = term_hist[idx].as_mut().expect("checked");
            if *cursor < dead_runs.len() {
                subtract_dead_runs(terms[idx].codes, sep_ref.map(|(_, b)| b), &dead_runs[*cursor..], count, pos);
                *cursor = dead_runs.len();
            }
            let (verdict, all_present, any_drop) = verdict_from_counts(count, pos, sep_ref.map(|(fam, _)| fam), singletons);
            if !any_drop {
                (0, 0, all_present)
            } else {
                let collect = dead_valid && has_other_hist;
                let (sd, fd, runs) = apply_verdict_collect(terms[idx].codes, &verdict, &mut alive, collect, max_dead, pool);
                if sd + fd > 0 {
                    append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (sd + fd) as usize, runs, max_dead);
                    zero_dropped_counts(count, pos, &verdict);
                    *cursor = dead_runs.len();
                }
                (sd, fd, false)
            }
        } else {
            let collect = dead_valid && has_other_hist;
            let (sd, fd, intact, runs) =
                pass_parallel_collect(terms[idx], sorted_hints[idx], &mut alive, false, sep_ref, singletons, collect, max_dead, pool);
            if sd + fd > 0 && collect {
                append_dead_runs(&mut dead_runs, &mut n_dead, &mut dead_valid, (sd + fd) as usize, runs, max_dead);
            } else if sd + fd > 0 {
                dead_valid = false;
            }
            (sd, fd, intact)
        };
        out.singletons += s;
        out.fe_separated += f;
        if s + f > 0 {
            levels_intact.fill(false);
            remaining = nterms - 1;
        } else {
            levels_intact[idx] = intact;
            remaining -= 1;
        }
    }
    (out, Some(alive), levels_intact)
}

#[inline]
fn append_dead_runs(
    dead_runs: &mut Vec<(u32, u32)>,
    n_dead: &mut usize,
    dead_valid: &mut bool,
    added: usize,
    runs: Option<Vec<(u32, u32)>>,
    max_dead: usize,
) {
    *n_dead += added;
    if !*dead_valid || *n_dead > max_dead {
        *dead_valid = false;
        dead_runs.clear();
        return;
    }
    if let Some(rs) = runs {
        dead_runs.extend(rs);
    } else {
        *dead_valid = false;
        dead_runs.clear();
    }
}

fn verdict_from_counts(count: &[u32], pos: &[u32], family: Option<Family>, singletons: bool) -> (Vec<u8>, bool, bool) {
    let mut all_present = true;
    let mut any_drop = false;
    let verdict: Vec<u8> = if let Some(fam) = family {
        count
            .iter()
            .zip(pos)
            .map(|(&k, &p)| {
                if k == 0 {
                    all_present = false;
                    0
                } else if singletons && k == 1 {
                    any_drop = true;
                    1
                } else if separated(fam, f64::from(p), f64::from(k)) {
                    any_drop = true;
                    2
                } else {
                    0
                }
            })
            .collect()
    } else {
        count
            .iter()
            .map(|&k| {
                if k == 0 {
                    all_present = false;
                    0
                } else if singletons && k == 1 {
                    any_drop = true;
                    1
                } else {
                    0
                }
            })
            .collect()
    };
    (verdict, all_present, any_drop)
}

fn zero_dropped_counts(count: &mut [u32], pos: &mut [u32], verdict: &[u8]) {
    if pos.is_empty() {
        for (c, &v) in count.iter_mut().zip(verdict) {
            if v != 0 {
                *c = 0;
            }
        }
    } else {
        for ((c, p), &v) in count.iter_mut().zip(pos.iter_mut()).zip(verdict) {
            if v != 0 {
                *c = 0;
                *p = 0;
            }
        }
    }
}

fn subtract_dead_runs(codes: &[u32], y_nz: Option<&[u64]>, runs: &[(u32, u32)], count: &mut [u32], pos: &mut [u32]) {
    if let Some(ynz) = y_nz {
        for &(lo, hi) in runs {
            for i in lo as usize..hi as usize {
                let c = codes[i] as usize;
                count[c] -= 1;
                pos[c] -= ((ynz[i >> 6] >> (i & 63)) & 1) as u32;
            }
        }
    } else {
        for &(lo, hi) in runs {
            for i in lo as usize..hi as usize {
                let c = codes[i] as usize;
                count[c] -= 1;
            }
        }
    }
}

fn separated(family: Family, ysum: f64, count: f64) -> bool {
    match family {
        Family::Poisson => ysum == 0.0,
        Family::Logit => ysum == 0.0 || ysum == count,
        Family::Gaussian => false,
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn count_range_avx2(h: &mut [u32], t: TermCodes, alive: &[bool], sep_bits: Option<(Family, &[u64])>, r: Range<usize>) {
    use std::arch::x86_64::*;

    let r_start = r.start;
    let codes = &t.codes[r.clone()];
    let al = &alive[r];
    let len = codes.len();
    let g = t.g;
    let c_ptr = codes.as_ptr();
    let al_ptr = al.as_ptr();
    let h_ptr = h.as_mut_ptr();
    let do_pref = g >= 65_536;
    let vg = _mm256_set1_epi32(g as u32 as i32);

    macro_rules! codes_lt_g_64 {
        ($p:expr) => {{
            let p = ($p).cast::<__m256i>();
            let m0 = _mm256_max_epu32(_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
            let m1 = _mm256_max_epu32(_mm256_loadu_si256(p.add(2)), _mm256_loadu_si256(p.add(3)));
            let m2 = _mm256_max_epu32(_mm256_loadu_si256(p.add(4)), _mm256_loadu_si256(p.add(5)));
            let m3 = _mm256_max_epu32(_mm256_loadu_si256(p.add(6)), _mm256_loadu_si256(p.add(7)));
            let mx = _mm256_max_epu32(_mm256_max_epu32(m0, m1), _mm256_max_epu32(m2, m3));
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(mx, vg), mx))) == 0
        }};
    }
    macro_rules! codes_lt_g_16 {
        ($p:expr) => {{
            let p = ($p).cast::<__m256i>();
            let mx = _mm256_max_epu32(_mm256_loadu_si256(p), _mm256_loadu_si256(p.add(1)));
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_max_epu32(mx, vg), mx))) == 0
        }};
    }

    // SAFETY: `codes.len() == al.len() == len`, `g <= u32::MAX`, and slice bounds are asserted per branch.
    unsafe {
        match sep_bits {
            None => {
                assert!(h.len() >= g);
                let mut k = 0usize;
                while k + 64 <= len {
                    let ap = al_ptr.add(k).cast::<u64>();
                    let w0 = ap.read_unaligned();
                    let w1 = ap.add(1).read_unaligned();
                    let w2 = ap.add(2).read_unaligned();
                    let w3 = ap.add(3).read_unaligned();
                    let w4 = ap.add(4).read_unaligned();
                    let w5 = ap.add(5).read_unaligned();
                    let w6 = ap.add(6).read_unaligned();
                    let w7 = ap.add(7).read_unaligned();
                    let all_alive = (w0 & w1 & w2 & w3 & w4 & w5 & w6 & w7) == 0x0101_0101_0101_0101u64;
                    let any_alive = (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0;
                    if all_alive {
                        assert!(codes_lt_g_64!(c_ptr.add(k)));
                        if do_pref && k + 80 <= len && codes_lt_g_16!(c_ptr.add(k + 64)) {
                            let mut b = 0usize;
                            while b < 64 {
                                let idx = k + b;
                                _mm_prefetch::<_MM_HINT_T0>(h_ptr.add(*c_ptr.add(idx + 12) as usize).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(h_ptr.add(*c_ptr.add(idx + 13) as usize).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(h_ptr.add(*c_ptr.add(idx + 14) as usize).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(h_ptr.add(*c_ptr.add(idx + 15) as usize).cast::<i8>());
                                *h_ptr.add(*c_ptr.add(idx) as usize) += 1;
                                *h_ptr.add(*c_ptr.add(idx + 1) as usize) += 1;
                                *h_ptr.add(*c_ptr.add(idx + 2) as usize) += 1;
                                *h_ptr.add(*c_ptr.add(idx + 3) as usize) += 1;
                                b += 4;
                            }
                        } else {
                            for b in 0..64 {
                                *h_ptr.add(*c_ptr.add(k + b) as usize) += 1;
                            }
                        }
                    } else if any_alive {
                        for b in 0..64 {
                            let idx = k + b;
                            if *al_ptr.add(idx) {
                                let c = *c_ptr.add(idx) as usize;
                                assert!(c < g);
                                *h_ptr.add(c) += 1;
                            }
                        }
                    }
                    k += 64;
                }
                while k < len {
                    if *al_ptr.add(k) {
                        let c = *c_ptr.add(k) as usize;
                        assert!(c < g);
                        *h_ptr.add(c) += 1;
                    }
                    k += 1;
                }
            }
            Some((_, y_nz)) => {
                assert!(h.len() >= 2 * g);
                assert!(((r_start + len - 1) >> 6) < y_nz.len());
                let y_ptr = y_nz.as_ptr();
                let h_aligned = (h_ptr as usize) & 7 == 0;
                let h64_ptr = h_ptr.cast::<u64>();
                let mut k = 0usize;

                macro_rules! bump_pair_checked {
                    ($c:expr, $bit:expr) => {{
                        let cc: usize = $c;
                        assert!(cc < g);
                        let p = h_ptr.add(cc * 2).cast::<u64>();
                        let inc = 1u64 | (($bit as u64) << 32);
                        p.write_unaligned(p.read_unaligned().wrapping_add(inc));
                    }};
                }

                let head_rem = (64 - (r_start & 63)) & 63;
                let head_end = head_rem.min(len);
                if head_end > 0 {
                    let yw = *y_ptr.add(r_start >> 6);
                    while k < head_end {
                        if *al_ptr.add(k) {
                            let c = *c_ptr.add(k) as usize;
                            let bit = (yw >> ((r_start + k) & 63)) & 1;
                            bump_pair_checked!(c, bit);
                        }
                        k += 1;
                    }
                }

                while k + 64 <= len {
                    let yw = *y_ptr.add((r_start + k) >> 6);
                    let ap = al_ptr.add(k).cast::<u64>();
                    let w0 = ap.read_unaligned();
                    let w1 = ap.add(1).read_unaligned();
                    let w2 = ap.add(2).read_unaligned();
                    let w3 = ap.add(3).read_unaligned();
                    let w4 = ap.add(4).read_unaligned();
                    let w5 = ap.add(5).read_unaligned();
                    let w6 = ap.add(6).read_unaligned();
                    let w7 = ap.add(7).read_unaligned();
                    let all_alive = (w0 & w1 & w2 & w3 & w4 & w5 & w6 & w7) == 0x0101_0101_0101_0101u64;
                    let any_alive = (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0;
                    if all_alive {
                        assert!(codes_lt_g_64!(c_ptr.add(k)));
                        if yw == 0 {
                            if do_pref && k + 80 <= len && codes_lt_g_16!(c_ptr.add(k + 64)) {
                                let mut b = 0usize;
                                while b < 64 {
                                    let idx = k + b;
                                    _mm_prefetch::<_MM_HINT_T0>(h_ptr.add((*c_ptr.add(idx + 12) as usize) * 2).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(h_ptr.add((*c_ptr.add(idx + 13) as usize) * 2).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(h_ptr.add((*c_ptr.add(idx + 14) as usize) * 2).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(h_ptr.add((*c_ptr.add(idx + 15) as usize) * 2).cast::<i8>());
                                    *h_ptr.add((*c_ptr.add(idx) as usize) * 2) += 1;
                                    *h_ptr.add((*c_ptr.add(idx + 1) as usize) * 2) += 1;
                                    *h_ptr.add((*c_ptr.add(idx + 2) as usize) * 2) += 1;
                                    *h_ptr.add((*c_ptr.add(idx + 3) as usize) * 2) += 1;
                                    b += 4;
                                }
                            } else {
                                for b in 0..64 {
                                    *h_ptr.add((*c_ptr.add(k + b) as usize) * 2) += 1;
                                }
                            }
                        } else {
                            let mut bits = yw;
                            let pref_safe = do_pref && k + 80 <= len && codes_lt_g_16!(c_ptr.add(k + 64));
                            if h_aligned {
                                if pref_safe {
                                    let mut b = 0usize;
                                    while b < 64 {
                                        let idx = k + b;
                                        _mm_prefetch::<_MM_HINT_T0>(h64_ptr.add(*c_ptr.add(idx + 12) as usize).cast::<i8>());
                                        _mm_prefetch::<_MM_HINT_T0>(h64_ptr.add(*c_ptr.add(idx + 13) as usize).cast::<i8>());
                                        _mm_prefetch::<_MM_HINT_T0>(h64_ptr.add(*c_ptr.add(idx + 14) as usize).cast::<i8>());
                                        _mm_prefetch::<_MM_HINT_T0>(h64_ptr.add(*c_ptr.add(idx + 15) as usize).cast::<i8>());
                                        let c0 = *c_ptr.add(idx) as usize;
                                        *h64_ptr.add(c0) = (*h64_ptr.add(c0)).wrapping_add(1u64 + ((bits & 1) << 32));
                                        bits >>= 1;
                                        let c1 = *c_ptr.add(idx + 1) as usize;
                                        *h64_ptr.add(c1) = (*h64_ptr.add(c1)).wrapping_add(1u64 + ((bits & 1) << 32));
                                        bits >>= 1;
                                        let c2 = *c_ptr.add(idx + 2) as usize;
                                        *h64_ptr.add(c2) = (*h64_ptr.add(c2)).wrapping_add(1u64 + ((bits & 1) << 32));
                                        bits >>= 1;
                                        let c3 = *c_ptr.add(idx + 3) as usize;
                                        *h64_ptr.add(c3) = (*h64_ptr.add(c3)).wrapping_add(1u64 + ((bits & 1) << 32));
                                        bits >>= 1;
                                        b += 4;
                                    }
                                } else {
                                    for b in 0..64 {
                                        let c = *c_ptr.add(k + b) as usize;
                                        *h64_ptr.add(c) = (*h64_ptr.add(c)).wrapping_add(1u64 + ((bits & 1) << 32));
                                        bits >>= 1;
                                    }
                                }
                            } else {
                                for b in 0..64 {
                                    let p = h_ptr.add((*c_ptr.add(k + b) as usize) * 2).cast::<u64>();
                                    p.write_unaligned(p.read_unaligned().wrapping_add(1u64 + ((bits & 1) << 32)));
                                    bits >>= 1;
                                }
                            }
                        }
                    } else if any_alive {
                        let mut bits = yw;
                        for b in 0..64 {
                            let idx = k + b;
                            if *al_ptr.add(idx) {
                                let c = *c_ptr.add(idx) as usize;
                                bump_pair_checked!(c, bits & 1);
                            }
                            bits >>= 1;
                        }
                    }
                    k += 64;
                }

                if k < len {
                    let yw = *y_ptr.add((r_start + k) >> 6);
                    while k < len {
                        if *al_ptr.add(k) {
                            let c = *c_ptr.add(k) as usize;
                            let bit = (yw >> ((r_start + k) & 63)) & 1;
                            bump_pair_checked!(c, bit);
                        }
                        k += 1;
                    }
                }
            }
        }
    }
}

/// Adds the alive observations of `r` (and, with `sep_bits`, those with a nonzero outcome bitset
/// at `t.g + level`) into `h`.
fn count_range(h: &mut [u32], t: TermCodes, alive: &[bool], sep_bits: Option<(Family, &[u64])>, r: Range<usize>) {
    let r_start = r.start;
    let codes = &t.codes[r.clone()];
    let al = &alive[r.clone()];
    let len = codes.len();
    if len == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if len >= 64 && t.g <= u32::MAX as usize && crate::par::has_avx2_fma() {
        // SAFETY: AVX2 verified, `len >= 64`, `t.g <= u32::MAX`, and `r` bounds checked above.
        unsafe { count_range_avx2(h, t, alive, sep_bits, r) };
        return;
    }
    let g = t.g;
    let c_ptr = codes.as_ptr();
    let al_ptr = al.as_ptr();
    let h_ptr = h.as_mut_ptr();
    let do_pref = g >= 65_536;
    match sep_bits {
        None => {
            assert!(h.len() >= g);
            let mut k = 0usize;
            while k + 64 <= len {
                // SAFETY: `k + 64 <= len == al.len() == codes.len()`, `bool` is `0u8 | 1u8`.
                let (all_alive, any_alive) = unsafe {
                    let ap = al_ptr.add(k).cast::<u64>();
                    let w0 = ap.read_unaligned();
                    let w1 = ap.add(1).read_unaligned();
                    let w2 = ap.add(2).read_unaligned();
                    let w3 = ap.add(3).read_unaligned();
                    let w4 = ap.add(4).read_unaligned();
                    let w5 = ap.add(5).read_unaligned();
                    let w6 = ap.add(6).read_unaligned();
                    let w7 = ap.add(7).read_unaligned();
                    (
                        (w0 & w1 & w2 & w3 & w4 & w5 & w6 & w7) == 0x0101_0101_0101_0101u64,
                        (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0,
                    )
                };
                if all_alive {
                    for b in 0..64 {
                        let idx = k + b;
                        #[cfg(target_arch = "x86_64")]
                        if do_pref && idx + 12 < len {
                            // SAFETY: `idx + 12 < len`, `cn < g <= h.len()` checked.
                            unsafe {
                                let cn = *c_ptr.add(idx + 12) as usize;
                                if cn < g {
                                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                        h_ptr.add(cn).cast::<i8>(),
                                    );
                                }
                            }
                        }
                        let c = unsafe { *c_ptr.add(idx) as usize };
                        assert!(c < g);
                        // SAFETY: `c < g <= h.len()`.
                        unsafe { *h_ptr.add(c) += 1 };
                    }
                } else if any_alive {
                    for b in 0..64 {
                        let idx = k + b;
                        // SAFETY: `idx < len`.
                        if unsafe { *al_ptr.add(idx) } {
                            let c = unsafe { *c_ptr.add(idx) as usize };
                            assert!(c < g);
                            unsafe { *h_ptr.add(c) += 1 };
                        }
                    }
                }
                k += 64;
            }
            while k < len {
                if al[k] {
                    h[codes[k] as usize] += 1;
                }
                k += 1;
            }
        }
        Some((_, y_nz)) => {
            // Interleaved `[count_0, pos_0, count_1, pos_1, ...]` so count and pos share one 8-byte slot / cache line.
            assert!(h.len() >= 2 * g);
            assert!(((r_start + len - 1) >> 6) < y_nz.len());
            let y_ptr = y_nz.as_ptr();
            let mut k = 0usize;

            macro_rules! bump_pair {
                ($c:expr, $bit:expr) => {{
                    let cc: usize = $c;
                    assert!(cc < g);
                    // SAFETY: `cc < g` => `2 * cc + 1 < 2 * g <= h.len()`.
                    unsafe {
                        #[cfg(target_endian = "little")]
                        {
                            let p = h_ptr.add(cc * 2).cast::<u64>();
                            let inc = 1u64 | (($bit as u64) << 32);
                            p.write_unaligned(p.read_unaligned().wrapping_add(inc));
                        }
                        #[cfg(not(target_endian = "little"))]
                        {
                            *h_ptr.add(cc * 2) += 1;
                            *h_ptr.add(cc * 2 + 1) += $bit as u32;
                        }
                    }
                }};
            }

            // Unaligned head up to the first 64-obs word boundary.
            let head_rem = (64 - (r_start & 63)) & 63;
            let head_end = head_rem.min(len);
            if head_end > 0 {
                // SAFETY: `(r_start >> 6) < y_nz.len()`.
                let yw = unsafe { *y_ptr.add(r_start >> 6) };
                while k < head_end {
                    if unsafe { *al_ptr.add(k) } {
                        let c = unsafe { *c_ptr.add(k) as usize };
                        let bit = (yw >> ((r_start + k) & 63)) & 1;
                        bump_pair!(c, bit);
                    }
                    k += 1;
                }
            }

            // Aligned 64-obs words: load `y_nz` once per 64 obs, fast-path all-alive / all-dead chunks.
            while k + 64 <= len {
                let w_idx = (r_start + k) >> 6;
                // SAFETY: `w_idx <= ((r_start + len - 1) >> 6) < y_nz.len()`.
                let yw = unsafe { *y_ptr.add(w_idx) };
                let (all_alive, any_alive) = unsafe {
                    let ap = al_ptr.add(k).cast::<u64>();
                    let w0 = ap.read_unaligned();
                    let w1 = ap.add(1).read_unaligned();
                    let w2 = ap.add(2).read_unaligned();
                    let w3 = ap.add(3).read_unaligned();
                    let w4 = ap.add(4).read_unaligned();
                    let w5 = ap.add(5).read_unaligned();
                    let w6 = ap.add(6).read_unaligned();
                    let w7 = ap.add(7).read_unaligned();
                    (
                        (w0 & w1 & w2 & w3 & w4 & w5 & w6 & w7) == 0x0101_0101_0101_0101u64,
                        (w0 | w1 | w2 | w3 | w4 | w5 | w6 | w7) != 0,
                    )
                };
                if all_alive {
                    if yw == 0 {
                        for b in 0..64 {
                            let idx = k + b;
                            #[cfg(target_arch = "x86_64")]
                            if do_pref && idx + 12 < len {
                                unsafe {
                                    let cn = *c_ptr.add(idx + 12) as usize;
                                    if cn < g {
                                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(
                                            h_ptr.add(cn * 2).cast::<i8>(),
                                        );
                                    }
                                }
                            }
                            let c = unsafe { *c_ptr.add(idx) as usize };
                            assert!(c < g);
                            unsafe { *h_ptr.add(c * 2) += 1 };
                        }
                    } else {
                        let mut bits = yw;
                        #[cfg(target_arch = "x86_64")]
                        if do_pref && k + 76 <= len {
                            let mut b = 0usize;
                            while b < 64 {
                                let idx = k + b;
                                // SAFETY: `idx + 15 < len`, `cn < g <= h.len() / 2` checked before prefetch.
                                unsafe {
                                    let p0 = *c_ptr.add(idx + 12) as usize;
                                    let p1 = *c_ptr.add(idx + 13) as usize;
                                    let p2 = *c_ptr.add(idx + 14) as usize;
                                    let p3 = *c_ptr.add(idx + 15) as usize;
                                    if p0 < g {
                                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(h_ptr.add(p0 * 2).cast::<i8>());
                                    }
                                    if p1 < g {
                                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(h_ptr.add(p1 * 2).cast::<i8>());
                                    }
                                    if p2 < g {
                                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(h_ptr.add(p2 * 2).cast::<i8>());
                                    }
                                    if p3 < g {
                                        std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(h_ptr.add(p3 * 2).cast::<i8>());
                                    }
                                }
                                let c0 = unsafe { *c_ptr.add(idx) as usize };
                                bump_pair!(c0, bits & 1);
                                bits >>= 1;
                                let c1 = unsafe { *c_ptr.add(idx + 1) as usize };
                                bump_pair!(c1, bits & 1);
                                bits >>= 1;
                                let c2 = unsafe { *c_ptr.add(idx + 2) as usize };
                                bump_pair!(c2, bits & 1);
                                bits >>= 1;
                                let c3 = unsafe { *c_ptr.add(idx + 3) as usize };
                                bump_pair!(c3, bits & 1);
                                bits >>= 1;
                                b += 4;
                            }
                        } else {
                            for b in 0..64 {
                                let idx = k + b;
                                let c = unsafe { *c_ptr.add(idx) as usize };
                                bump_pair!(c, bits & 1);
                                bits >>= 1;
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for b in 0..64 {
                            let idx = k + b;
                            let c = unsafe { *c_ptr.add(idx) as usize };
                            bump_pair!(c, bits & 1);
                            bits >>= 1;
                        }
                    }
                } else if any_alive {
                    let mut bits = yw;
                    for b in 0..64 {
                        let idx = k + b;
                        if unsafe { *al_ptr.add(idx) } {
                            let c = unsafe { *c_ptr.add(idx) as usize };
                            bump_pair!(c, bits & 1);
                        }
                        bits >>= 1;
                    }
                }
                k += 64;
            }

            // Final tail (< 64 obs, all in the last `y_nz` word).
            if k < len {
                let yw = unsafe { *y_ptr.add((r_start + k) >> 6) };
                while k < len {
                    if unsafe { *al_ptr.add(k) } {
                        let c = unsafe { *c_ptr.add(k) as usize };
                        let bit = (yw >> ((r_start + k) & 63)) & 1;
                        bump_pair!(c, bit);
                    }
                    k += 1;
                }
            }
        }
    }
}

/// Per-level counts of alive observations and of those with a nonzero outcome. Either a single
/// flat pooled buffer (`count` in `..g`, optional `pos` in `g..width`) or separate vectors from
/// the atomic fallback.
enum HistBuf {
    Pooled(Vec<u32>),
    Separate(Vec<u32>, Vec<u32>),
}

/// Per-level counts of alive observations and of those with a nonzero outcome. The counts are
/// exact integers, so any split gives the same result: one histogram per part (a part per
/// thread while the histograms stay within 2n counters), summed; atomic counters when that
/// would leave most threads idle.
fn level_counts(t: TermCodes, alive: &[bool], sep_bits: Option<(Family, &[u64])>, pool: &Pool) -> HistBuf {
    let n = t.codes.len();
    let with_y = sep_bits.is_some();
    let width = if with_y { 2 * t.g } else { t.g };
    let nt = pool.threads().min(n.div_ceil(CHUNK)).max(1);
    let parts = nt.min(2 * n / width.max(1)).max(1);
    if 2 * parts >= nt {
        let mut h = match crate::par::take_u32_uninit(parts * width) {
            Ok(mut raw) => {
                if parts * width > CHUNK && pool.threads() > 1 {
                    let ch = crate::par::chunk_for(parts * width, pool.threads(), CHUNK);
                    pool.install(|| raw.par_chunks_mut(ch).for_each(|c| c.fill(std::mem::MaybeUninit::new(0))));
                } else {
                    raw.fill(std::mem::MaybeUninit::new(0));
                }
                // SAFETY: every element of `0..parts * width` was zeroed above.
                unsafe { crate::par::assume_init(raw) }
            }
            Err(_) => vec![0u32; parts * width],
        };
        if parts == 1 {
            count_range(&mut h, t, alive, sep_bits, 0..n);
        } else {
            pool.install(|| {
                h.par_chunks_mut(width).enumerate().for_each(|(j, h)| count_range(h, t, alive, sep_bits, j * n / parts..(j + 1) * n / parts))
            });
            let (first, rest) = h.split_at_mut(width);
            const KC: usize = 4096;
            if width <= KC || pool.threads() <= 1 {
                for j in 0..parts - 1 {
                    let src = &rest[j * width..][..width];
                    first.iter_mut().zip(src).for_each(|(x, y)| *x += y);
                }
            } else {
                let kc = crate::par::chunk_for(width, pool.threads(), KC);
                pool.install(|| {
                    first.par_chunks_mut(kc).enumerate().for_each(|(r, o)| {
                        for j in 0..parts - 1 {
                            let src = &rest[j * width + r * kc..][..o.len()];
                            o.iter_mut().zip(src).for_each(|(x, y)| *x += y);
                        }
                    })
                });
            }
            h.truncate(width);
        }
        return HistBuf::Pooled(h);
    }
    let count: Vec<AtomicU32> = (0..t.g).map(|_| AtomicU32::new(0)).collect();
    let pos: Vec<AtomicU32> = if with_y { (0..t.g).map(|_| AtomicU32::new(0)).collect() } else { Vec::new() };
    let y_nz = sep_bits.map_or(&[][..], |(_, bits)| bits);
    if pool.threads() <= 1 || t.codes.len() <= CHUNK {
        for (obs, (&c, &a)) in t.codes.iter().zip(alive).enumerate() {
            if a {
                count[c as usize].fetch_add(1, Ordering::Relaxed);
                if with_y && ((y_nz[obs >> 6] >> (obs & 63)) & 1) != 0 {
                    pos[c as usize].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    } else {
        let ch = crate::par::chunk_for(t.codes.len(), pool.threads(), CHUNK);
        pool.install(|| {
            t.codes.par_chunks(ch).zip(alive.par_chunks(ch)).enumerate().for_each(|(ci, (codes, al))| {
                let base = ci * ch;
                for (k, (&c, &a)) in codes.iter().zip(al).enumerate() {
                    if a {
                        count[c as usize].fetch_add(1, Ordering::Relaxed);
                        if with_y {
                            let obs = base + k;
                            if ((y_nz[obs >> 6] >> (obs & 63)) & 1) != 0 {
                                pos[c as usize].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
            })
        });
    }
    HistBuf::Separate(count.into_iter().map(AtomicU32::into_inner).collect(), pos.into_iter().map(AtomicU32::into_inner).collect())
}

pub(crate) fn is_non_decreasing(codes: &[u32], pool: &Pool) -> bool {
    if codes.len() <= 1 {
        return true;
    }
    if !codes[..codes.len().min(256)].windows(2).all(|w| w[0] <= w[1]) {
        return false;
    }
    if codes.len() <= CHUNK || pool.threads() <= 1 {
        return codes[255.min(codes.len() - 1)..].windows(2).all(|w| w[0] <= w[1]);
    }
    let ch = crate::par::chunk_for(codes.len(), pool.threads(), CHUNK);
    let nc = crate::par::n_chunks(codes.len(), ch);
    pool.install(|| {
        (0..nc).into_par_iter().all(|c| {
            let r = crate::par::chunk_range(c, codes.len(), ch);
            (r.start == 0 || codes[r.start - 1] <= codes[r.start]) && codes[r].windows(2).all(|w| w[0] <= w[1])
        })
    })
}

fn split_ranges<'a>(mut s: &'a mut [bool], bounds: &[usize]) -> Vec<(Range<usize>, &'a mut [bool])> {
    let mut out = Vec::with_capacity(bounds.len().saturating_sub(1));
    for w in bounds.windows(2) {
        let (head, tail) = s.split_at_mut(w[1] - w[0]);
        s = tail;
        out.push((w[0]..w[1], head));
    }
    out
}

fn pass_parallel(t: TermCodes, is_sorted: bool, alive: &mut [bool], sep_bits: Option<(Family, &[u64])>, singletons: bool, pool: &Pool) -> (u64, u64, bool) {
    let (s, f, intact, _) = pass_parallel_collect(t, is_sorted, alive, false, sep_bits, singletons, false, 0, pool);
    (s, f, intact)
}

#[inline]
fn push_dead_run(runs: &mut Vec<(u32, u32)>, lo: usize, hi: usize) {
    let lo = lo as u32;
    let hi = hi as u32;
    if let Some(last) = runs.last_mut() {
        if last.1 == lo {
            last.1 = hi;
            return;
        }
    }
    runs.push((lo, hi));
}

#[allow(clippy::too_many_arguments)]
fn pass_parallel_collect(
    t: TermCodes,
    is_sorted: bool,
    alive: &mut [bool],
    all_alive_init: bool,
    sep_bits: Option<(Family, &[u64])>,
    singletons: bool,
    collect_dead: bool,
    max_dead: usize,
    pool: &Pool,
) -> (u64, u64, bool, Option<Vec<(u32, u32)>>) {
    let n = t.codes.len();
    if n == 0 {
        return (0, 0, false, collect_dead.then(Vec::new));
    }
    if is_sorted {
        let p = if n <= CHUNK || pool.threads() <= 1 { 1 } else { pool.threads().min(n.div_ceil(CHUNK)).max(1) };
        let mut bounds = Vec::with_capacity(p + 1);
        bounds.push(0usize);
        for i in 1..p {
            let prev = *bounds.last().expect("bounds seeded with 0");
            let mut cut = (i * n / p).max(prev);
            while cut > 0 && cut < n && t.codes[cut] == t.codes[cut - 1] {
                cut += 1;
            }
            if cut > prev && cut < n {
                bounds.push(cut);
            }
        }
        if *bounds.last().expect("bounds seeded with 0") < n {
            bounds.push(n);
        }
        let run_chunk = |(r, al): (Range<usize>, &mut [bool])| -> (u64, u64, Option<Vec<(u32, u32)>>) {
            let r_start = r.start;
            let codes = &t.codes[r];
            let len = codes.len();
            let mut s_drop = 0u64;
            let mut f_drop = 0u64;
            let mut dead_ok = collect_dead;
            let mut dead: Vec<(u32, u32)> = Vec::new();
            let mut idx = 0usize;
            let codes_p = codes.as_ptr();
            let al_p = al.as_mut_ptr();
            match sep_bits {
                None => {
                    if !singletons {
                        return (0, 0, dead_ok.then_some(dead));
                    }
                    while idx < len {
                        // SAFETY: `idx < len == codes.len() == al.len()`, `codes` is sorted non-decreasing.
                        let (start, end) = unsafe {
                            let c = *codes_p.add(idx);
                            if idx + 10 <= len && *codes_p.add(idx + 9) == c && (idx + 10 == len || *codes_p.add(idx + 10) != c) {
                                if all_alive_init || (*al_p.add(idx) && *al_p.add(idx + 1)) {
                                    idx += 10;
                                    continue;
                                }
                                (idx, idx + 10)
                            } else {
                                let mut e = idx + 1;
                                while e < len && *codes_p.add(e) == c {
                                    e += 1;
                                }
                                (idx, e)
                            }
                        };
                        idx = end;
                        if all_alive_init {
                            if end - start == 1 {
                                al[start] = false;
                                s_drop += 1;
                                if dead_ok {
                                    if (s_drop + f_drop) as usize > max_dead {
                                        dead_ok = false;
                                        dead.clear();
                                    } else {
                                        push_dead_run(&mut dead, r_start + start, r_start + end);
                                    }
                                }
                            }
                            continue;
                        }
                        let mut cnt = 0u32;
                        let mut first_alive = 0usize;
                        for (k, &a) in al[start..end].iter().enumerate() {
                            if a {
                                cnt += 1;
                                if cnt == 1 {
                                    first_alive = start + k;
                                } else {
                                    break;
                                }
                            }
                        }
                        if cnt == 1 {
                            al[first_alive] = false;
                            s_drop += 1;
                            if dead_ok {
                                if (s_drop + f_drop) as usize > max_dead {
                                    dead_ok = false;
                                    dead.clear();
                                } else {
                                    push_dead_run(&mut dead, r_start + first_alive, r_start + first_alive + 1);
                                }
                            }
                        }
                    }
                }
                Some((family, y_nz)) => {
                    if len > 0 {
                        assert!(((r_start + len - 1) >> 6) < y_nz.len());
                    }
                    let y_ptr = y_nz.as_ptr();
                    while idx < len {
                        // SAFETY: `idx < len == codes.len() == al.len()`, `codes` is sorted non-decreasing,
                        // and `((r_start + len - 1) >> 6) < y_nz.len()` asserted above.
                        let (start, end) = unsafe {
                            let c = *codes_p.add(idx);
                            if idx + 10 <= len && *codes_p.add(idx + 9) == c && (idx + 10 == len || *codes_p.add(idx + 10) != c) {
                                let all10 = all_alive_init
                                    || (al_p.add(idx).cast::<u64>().read_unaligned() == 0x0101_0101_0101_0101u64
                                        && al_p.add(idx + 8).cast::<u16>().read_unaligned() == 0x0101u16);
                                if all10 {
                                    let obs0 = r_start + idx;
                                    let w0 = obs0 >> 6;
                                    let sh = obs0 & 63;
                                    let mask10 = if sh <= 54 {
                                        (*y_ptr.add(w0) >> sh) & 0x3FF
                                    } else {
                                        ((*y_ptr.add(w0) >> sh) | (*y_ptr.add(w0 + 1) << (64 - sh))) & 0x3FF
                                    };
                                    let is_sep = match family {
                                        Family::Poisson => mask10 == 0,
                                        Family::Logit => mask10 == 0 || mask10 == 0x3FF,
                                        Family::Gaussian => false,
                                    };
                                    if is_sep {
                                        al[idx..idx + 10].fill(false);
                                        f_drop += 10;
                                        if dead_ok {
                                            if (s_drop + f_drop) as usize > max_dead {
                                                dead_ok = false;
                                                dead.clear();
                                            } else {
                                                push_dead_run(&mut dead, obs0, obs0 + 10);
                                            }
                                        }
                                    }
                                    idx += 10;
                                    continue;
                                }
                                (idx, idx + 10)
                            } else {
                                let mut e = idx + 1;
                                while e < len && *codes_p.add(e) == c {
                                    e += 1;
                                }
                                (idx, e)
                            }
                        };
                        idx = end;
                        let run_len = end - start;
                        if run_len >= 2 && run_len <= 64 {
                            // SAFETY: `start < end <= len == al.len()` and `run_len <= 64`.
                            let all_al = if all_alive_init {
                                true
                            } else {
                                unsafe {
                                    let mut m = start;
                                    let mut ok = true;
                                    while m + 8 <= end {
                                        if al_p.add(m).cast::<u64>().read_unaligned() != 0x0101_0101_0101_0101u64 {
                                            ok = false;
                                            break;
                                        }
                                        m += 8;
                                    }
                                    if ok {
                                        while m < end {
                                            if !*al_p.add(m) {
                                                ok = false;
                                                break;
                                            }
                                            m += 1;
                                        }
                                    }
                                    ok
                                }
                            };
                            if all_al {
                                let obs0 = r_start + start;
                                let w0 = obs0 >> 6;
                                let sh = obs0 & 63;
                                let full_mask = if run_len == 64 { u64::MAX } else { (1u64 << run_len) - 1 };
                                // SAFETY: `obs0 + run_len - 1 < r_start + len`, so `w0` (and `w0 + 1` when `sh + run_len > 64`) < `y_nz.len()`.
                                let bits = unsafe {
                                    if sh + run_len <= 64 {
                                        (*y_ptr.add(w0) >> sh) & full_mask
                                    } else {
                                        ((*y_ptr.add(w0) >> sh) | (*y_ptr.add(w0 + 1) << (64 - sh))) & full_mask
                                    }
                                };
                                let is_sep = match family {
                                    Family::Poisson => bits == 0,
                                    Family::Logit => bits == 0 || bits == full_mask,
                                    Family::Gaussian => false,
                                };
                                if is_sep {
                                    al[start..end].fill(false);
                                    f_drop += run_len as u64;
                                    if dead_ok {
                                        if (s_drop + f_drop) as usize > max_dead {
                                            dead_ok = false;
                                            dead.clear();
                                        } else {
                                            push_dead_run(&mut dead, obs0, obs0 + run_len);
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                        let mut cnt = 0u32;
                        let mut pos = 0u32;
                        for (m, &a) in (start..end).zip(&al[start..end]) {
                            if a {
                                cnt += 1;
                                let obs = r_start + m;
                                // SAFETY: `obs < r_start + len` so `(obs >> 6) < y_nz.len()`.
                                pos += ((unsafe { *y_ptr.add(obs >> 6) } >> (obs & 63)) & 1) as u32;
                            }
                        }
                        if cnt > 0 {
                            if singletons && cnt == 1 {
                                for (off_m, a) in al[start..end].iter_mut().enumerate() {
                                    if *a {
                                        *a = false;
                                        s_drop += 1;
                                        if dead_ok {
                                            if (s_drop + f_drop) as usize > max_dead {
                                                dead_ok = false;
                                                dead.clear();
                                            } else {
                                                let obs = r_start + start + off_m;
                                                push_dead_run(&mut dead, obs, obs + 1);
                                            }
                                        }
                                    }
                                }
                            } else if separated(family, f64::from(pos), f64::from(cnt)) {
                                for (off_m, a) in al[start..end].iter_mut().enumerate() {
                                    if *a {
                                        *a = false;
                                        f_drop += 1;
                                        if dead_ok {
                                            if (s_drop + f_drop) as usize > max_dead {
                                                dead_ok = false;
                                                dead.clear();
                                            } else {
                                                let obs = r_start + start + off_m;
                                                push_dead_run(&mut dead, obs, obs + 1);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (s_drop, f_drop, dead_ok.then_some(dead))
        };
        let pieces = split_ranges(alive, &bounds);
        let parts: Vec<(u64, u64, Option<Vec<(u32, u32)>>)> = if bounds.len() <= 2 || pool.threads() <= 1 {
            pieces.into_iter().map(run_chunk).collect()
        } else {
            pool.install(|| pieces.into_par_iter().map(run_chunk).collect())
        };
        let mut sd = 0u64;
        let mut fd = 0u64;
        let mut all_dead_ok = collect_dead;
        let mut merged_dead: Vec<(u32, u32)> = Vec::new();
        for (s, f, d_opt) in parts {
            sd += s;
            fd += f;
            if all_dead_ok {
                if (sd + fd) as usize > max_dead {
                    all_dead_ok = false;
                    merged_dead.clear();
                } else if let Some(d) = d_opt {
                    merged_dead.extend(d);
                } else {
                    all_dead_ok = false;
                    merged_dead.clear();
                }
            }
        }
        return (sd, fd, false, all_dead_ok.then_some(merged_dead));
    }

    let hist = level_counts(t, alive, sep_bits, pool);
    // Verdict per level: 0 keep, 1 singleton, 2 separated. Also track whether all `0..t.g` levels survive.
    let mut all_present = true;
    let verdict: Vec<u8> = match &hist {
        HistBuf::Pooled(h) => {
            if let Some((family, _)) = sep_bits {
                (0..t.g)
                    .map(|g| {
                        let k = h[g * 2];
                        if k == 0 {
                            all_present = false;
                            0
                        } else if singletons && k == 1 {
                            1
                        } else if separated(family, f64::from(h[g * 2 + 1]), f64::from(k)) {
                            2
                        } else {
                            0
                        }
                    })
                    .collect()
            } else {
                (0..t.g)
                    .map(|g| {
                        let k = h[g];
                        if k == 0 {
                            all_present = false;
                            0
                        } else if singletons && k == 1 {
                            1
                        } else {
                            0
                        }
                    })
                    .collect()
            }
        }
        HistBuf::Separate(count, pos) => (0..t.g)
            .map(|g| {
                let k = count[g];
                if k == 0 {
                    all_present = false;
                    0
                } else if singletons && k == 1 {
                    1
                } else if sep_bits.is_some_and(|(family, _)| separated(family, f64::from(pos[g]), f64::from(k))) {
                    2
                } else {
                    0
                }
            })
            .collect(),
    };
    if let HistBuf::Pooled(h) = hist {
        crate::par::recycle_u32(h);
    }
    if verdict.iter().all(|v| *v == 0) {
        return (0, 0, all_present, collect_dead.then(Vec::new));
    }
    let (sd, fd, runs) = apply_verdict_collect(t.codes, &verdict, alive, collect_dead, max_dead, pool);
    (sd, fd, false, runs)
}

fn apply_verdict_collect(
    codes: &[u32],
    verdict: &[u8],
    alive: &mut [bool],
    collect_dead: bool,
    max_dead: usize,
    pool: &Pool,
) -> (u64, u64, Option<Vec<(u32, u32)>>) {
    if alive.len() <= CHUNK || pool.threads() <= 1 {
        let (mut s, mut f) = (0u64, 0u64);
        let mut dead_ok = collect_dead;
        let mut dead: Vec<(u32, u32)> = Vec::new();
        for (obs, (a, &c)) in alive.iter_mut().zip(codes).enumerate() {
            if *a {
                match verdict[c as usize] {
                    1 => {
                        *a = false;
                        s += 1;
                        if dead_ok {
                            if (s + f) as usize > max_dead {
                                dead_ok = false;
                                dead.clear();
                            } else {
                                push_dead_run(&mut dead, obs, obs + 1);
                            }
                        }
                    }
                    2 => {
                        *a = false;
                        f += 1;
                        if dead_ok {
                            if (s + f) as usize > max_dead {
                                dead_ok = false;
                                dead.clear();
                            } else {
                                push_dead_run(&mut dead, obs, obs + 1);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        return (s, f, dead_ok.then_some(dead));
    }
    let parts: Vec<(u64, u64, Option<Vec<(u32, u32)>>)> = pool.install(|| {
        alive
            .par_chunks_mut(CHUNK)
            .zip(codes.par_chunks(CHUNK))
            .enumerate()
            .map(|(ci, (al, codes))| {
                let base = ci * CHUNK;
                let (mut s, mut f) = (0u64, 0u64);
                let mut dead_ok = collect_dead;
                let mut dead: Vec<(u32, u32)> = Vec::new();
                for (off, (a, &c)) in al.iter_mut().zip(codes).enumerate() {
                    if *a {
                        match verdict[c as usize] {
                            1 => {
                                *a = false;
                                s += 1;
                                if dead_ok {
                                    if (s + f) as usize > max_dead {
                                        dead_ok = false;
                                        dead.clear();
                                    } else {
                                        push_dead_run(&mut dead, base + off, base + off + 1);
                                    }
                                }
                            }
                            2 => {
                                *a = false;
                                f += 1;
                                if dead_ok {
                                    if (s + f) as usize > max_dead {
                                        dead_ok = false;
                                        dead.clear();
                                    } else {
                                        push_dead_run(&mut dead, base + off, base + off + 1);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                (s, f, dead_ok.then_some(dead))
            })
            .collect()
    });
    let mut sd = 0u64;
    let mut fd = 0u64;
    let mut all_dead_ok = collect_dead;
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for (s, f, d_opt) in parts {
        sd += s;
        fd += f;
        if all_dead_ok {
            if (sd + fd) as usize > max_dead {
                all_dead_ok = false;
                merged.clear();
            } else if let Some(d) = d_opt {
                merged.extend(d);
            } else {
                all_dead_ok = false;
                merged.clear();
            }
        }
    }
    (sd, fd, all_dead_ok.then_some(merged))
}

fn pass_serial(t: TermCodes, alive: &mut [bool], fw: Option<&[f64]>, sep: Option<SepRule>, singletons: bool) -> (u64, u64) {
    let mut count = vec![0.0; t.g];
    let mut ysum = if sep.is_some() { vec![0.0; t.g] } else { Vec::new() };
    for (obs, &c) in t.codes.iter().enumerate() {
        if alive[obs] {
            let w = fw.map_or(1.0, |w| w[obs]);
            count[c as usize] += w;
            if let Some(rule) = sep {
                let y = match rule.family {
                    Family::Logit => f64::from(u8::from(rule.y[obs] != 0.0)),
                    _ => rule.y[obs],
                };
                ysum[c as usize] += w * y;
            }
        }
    }
    let (mut s, mut f) = (0u64, 0u64);
    for (obs, &c) in t.codes.iter().enumerate() {
        if !alive[obs] {
            continue;
        }
        let k = count[c as usize];
        if singletons && k == 1.0 {
            alive[obs] = false;
            s += 1;
        } else if sep.is_some_and(|rule| separated(rule.family, ysum[c as usize], k)) {
            alive[obs] = false;
            f += 1;
        }
    }
    (s, f)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    #[test]
    fn parallel_pass_matches_serial_weighted_pass() {
        let mut rng = SplitMix64::new(9);
        let n = 60_000;
        let a: Vec<u32> = (0..n).map(|_| (rng.next_u64() % 30_000) as u32).collect();
        let b: Vec<u32> = (0..n).map(|_| (rng.next_u64() % 50) as u32).collect();
        let y: Vec<f64> = (0..n).map(|_| if rng.next_f64() < 0.3 { 0.0 } else { 1.0 }).collect();
        let ones = vec![1.0; n];
        let terms = [TermCodes { codes: &a, g: 30_000 }, TermCodes { codes: &b, g: 50 }];
        with_pool(4, |pool| {
            for sep in [None, Some(Family::Poisson), Some(Family::Logit)] {
                for singletons in [true, false] {
                    let rule = sep.map(|family| SepRule { y: &y, family });
                    let mut par = vec![true; n];
                    let mut ser = vec![true; n];
                    let cp = drop_singletons(&terms, &mut par, None, rule, singletons, pool);
                    let cs = drop_singletons(&terms, &mut ser, Some(&ones), rule, singletons, pool);
                    assert_eq!(cp, cs);
                    assert!(par == ser);
                }
            }
        })
        .unwrap();
    }

    #[test]
    fn drop_singletons_fast_sorted_hints_and_ynz_bitset_matches_serial() {
        let mut rng = SplitMix64::new(0x5A_491E_28);
        let n = 140_000usize; // > 2 * CHUNK to exercise parallel boundaries
        let mut sorted_a = Vec::with_capacity(n);
        let mut g_a = 0u32;
        while sorted_a.len() < n {
            let run = (rng.next_u64() % 5) as usize + 1;
            for _ in 0..run.min(n - sorted_a.len()) {
                sorted_a.push(g_a);
            }
            g_a += 1;
        }
        let g_b = 4_000usize;
        let b: Vec<u32> = (0..n).map(|_| (rng.next_u64() % g_b as u64) as u32).collect();
        let y_nonneg: Vec<f64> = (0..n).map(|i| if i % 7 == 0 { 0.0 } else { ((rng.next_u64() % 4) + 1) as f64 }).collect();
        let mut y_neg = y_nonneg.clone();
        y_neg[n - 101] = -0.5;
        let ones = vec![1.0; n];
        let terms = [TermCodes { codes: &sorted_a, g: g_a as usize }, TermCodes { codes: &b, g: g_b }];

        for (y_tag, y_ref) in [("nonneg", &y_nonneg), ("neg", &y_neg)] {
            for sep_fam in [None, Some(Family::Poisson), Some(Family::Logit)] {
                for singletons in [true, false] {
                    let rule = sep_fam.map(|family| SepRule { y: y_ref, family });
                    let mut al_ser = vec![true; n];
                    let cnt_ser = with_pool(1, |pool| drop_singletons(&terms, &mut al_ser, Some(&ones), rule, singletons, pool)).unwrap();

                    let mut det_cnt = Vec::new();
                    let mut det_al = Vec::new();
                    for th in [1usize, 4, 8, 16] {
                        let mut al = vec![true; n];
                        let cnt = with_pool(th, |pool| drop_singletons_fast(&terms, Some(&[true, false]), &mut al, None, rule, singletons, pool)).unwrap();
                        assert_eq!(cnt, cnt_ser, "{y_tag}/{sep_fam:?}/sing={singletons} T={th} count");
                        assert_eq!(al, al_ser, "{y_tag}/{sep_fam:?}/sing={singletons} T={th} alive");
                        det_cnt.push(cnt);
                        det_al.push(al);
                    }
                    assert!(det_cnt.windows(2).all(|w| w[0] == w[1]));
                    assert!(det_al.windows(2).all(|w| w[0] == w[1]));
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pack_flags_nz_avx2_matches_scalar_all_lengths() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        let mut rng = SplitMix64::new(0x144_CAFE_BABE);
        for len in [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 513] {
            let flags: Vec<u8> = (0..len).map(|_| match rng.next_u64() % 4 { 0 => 0, 1 => 1, 2 => 2, _ => 255 }).collect();
            let mut got = vec![0u64; len.div_ceil(64)];
            let mut exp = vec![0u64; len.div_ceil(64)];
            for (wi, fc) in flags.chunks(64).enumerate() {
                let mut w = 0u64;
                for (b, &f) in fc.iter().enumerate() {
                    w |= u64::from(f != 0) << b;
                }
                exp[wi] = w;
            }
            unsafe { pack_flags_nz_avx2(&flags, &mut got) };
            assert_eq!(got, exp, "pack_flags_nz_avx2 mismatch at len={len}");
        }
    }

    #[test]
    fn p149_levels_intact_and_restrict_known_dense_exact() {
        let mut rng = SplitMix64::new(0x149_BEEF_CAFE);
        let n = 20_000usize;
        let g0 = 2_000usize;
        let g1 = 10usize;
        let g2 = 200usize;
        let c0: Vec<u32> = (0..n).map(|i| (i / 10) as u32).collect();
        let c1: Vec<u32> = (0..n).map(|i| (i % g1) as u32).collect();
        let mut c2: Vec<u32> = (0..n).map(|_| (rng.next_u64() % g2 as u64) as u32).collect();
        let mut y: Vec<f64> = (0..n).map(|i| if i < 100 || i % 9 == 0 { 0.0 } else { 1.0 + (i % 5) as f64 }).collect();
        for drop_c2_level in [false, true] {
            if drop_c2_level {
                for i in 100..n {
                    if c2[i] == (g2 - 1) as u32 {
                        c2[i] = 0;
                    }
                }
                c2[0] = (g2 - 1) as u32;
                y[0] = 0.0;
            }
            let terms = [
                TermCodes { codes: &c0, g: g0 },
                TermCodes { codes: &c1, g: g1 },
                TermCodes { codes: &c2, g: g2 },
            ];
            for th in [1usize, 4usize] {
                let mut alive = vec![true; n];
                let (cnt, intact) = with_pool(th, |pool| {
                    drop_singletons_with_sep_input(
                        &terms,
                        Some(&[true, false, false]),
                        &mut alive,
                        None,
                        Some(SepInput::Values(SepRule { y: &y, family: Family::Poisson })),
                        true,
                        pool,
                    )
                })
                .unwrap();
                assert!(cnt.fe_separated >= 100);
                assert!(!intact[0], "sorted term 0 dropped levels");
                assert!(intact[1], "all 10 levels of term 1 survive");
                assert_eq!(intact[2], !drop_c2_level, "intact[2] drop_c2_level={drop_c2_level}");
                let kept: Vec<u32> = alive.iter().enumerate().filter_map(|(i, &a)| a.then_some(i as u32)).collect();
                with_pool(th, |pool| {
                    let ref_c1 = crate::factor::restrict(&crate::factor::Codes { codes: c1.clone(), n: g1 as u32 }, &kept, pool).unwrap();
                    let fast_c1 = crate::factor::restrict_known_dense(&crate::factor::Codes { codes: c1.clone(), n: g1 as u32 }, &kept, pool).unwrap();
                    assert_eq!(fast_c1, ref_c1);
                    if intact[2] {
                        let ref_c2 = crate::factor::restrict(&crate::factor::Codes { codes: c2.clone(), n: g2 as u32 }, &kept, pool).unwrap();
                        let fast_c2 = crate::factor::restrict_known_dense(&crate::factor::Codes { codes: c2.clone(), n: g2 as u32 }, &kept, pool).unwrap();
                        assert_eq!(fast_c2, ref_c2);
                    }
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn p160_count_range_and_sorted_mono_exact_parity() {
        let mut rng = SplitMix64::new(0x160_CAFE_D00D);
        // Mixed run lengths on sorted term 0 (1, 2, 9, 10, 11, 63, 64, 65) + large-g term 1 (>= 16_384).
        let run_lens = [1usize, 2, 9, 10, 10, 10, 11, 10, 63, 64, 65, 10, 10, 3, 10, 7, 10, 10];
        let mut c0 = Vec::new();
        let mut g0 = 0u32;
        while c0.len() < 25_000 {
            let rl = run_lens[(g0 as usize) % run_lens.len()];
            c0.extend(std::iter::repeat_n(g0, rl));
            g0 += 1;
        }
        let n = c0.len();
        let g1 = 18_000usize;
        let c1: Vec<u32> = (0..n).map(|_| (rng.next_u64() % g1 as u64) as u32).collect();
        let terms = [TermCodes { codes: &c0, g: g0 as usize }, TermCodes { codes: &c1, g: g1 }];
        let ones = vec![1.0f64; n];
        let y_pois: Vec<f64> = (0..n)
            .map(|i| if (i / 10) % 7 == 0 { 0.0 } else if rng.next_u64() % 5 == 0 { 0.0 } else { 1.0 + (rng.next_u64() % 4) as f64 })
            .collect();
        let y_logit: Vec<f64> = (0..n)
            .map(|i| match (i / 10) % 9 { 0 => 0.0, 1 => 1.0, _ => (rng.next_u64() & 1) as f64 })
            .collect();
        for (fam, y) in [(None, &y_pois), (Some(Family::Poisson), &y_pois), (Some(Family::Logit), &y_logit), (Some(Family::Gaussian), &y_pois)] {
            let rule = fam.map(|family| SepRule { y: y.as_slice(), family });
            for singletons in [false, true] {
                let mut al_ref = vec![true; n];
                for i in (0..n).step_by(37) {
                    al_ref[i] = false;
                }
                let init_al = al_ref.clone();
                let ref_cnt = with_pool(1, |pool| drop_singletons(&terms, &mut al_ref, Some(&ones), rule, singletons, pool)).unwrap();
                for th in [1usize, 4usize] {
                    let mut al_got = init_al.clone();
                    let got_cnt = with_pool(th, |pool| {
                        drop_singletons_fast(&terms, Some(&[true, false]), &mut al_got, None, rule, singletons, pool)
                    })
                    .unwrap();
                    assert_eq!(got_cnt, ref_cnt, "fam={fam:?} sing={singletons} th={th}");
                    assert_eq!(al_got, al_ref, "alive mismatch fam={fam:?} sing={singletons} th={th}");
                }
            }
        }
    }

    #[test]
    fn p163_preencoded_counts_incremental_exact_parity() {
        let mut rng = SplitMix64::new(0x163_DEAD_BEEF);
        // 3 terms: sorted term 0 (mixed runs + separated), small term 1 (g=10), medium term 2 (g=2500 with cascading drops).
        let run_lens = [10usize, 10, 10, 2, 10, 1, 10, 10, 5, 10];
        let mut c0 = Vec::new();
        let mut g0 = 0u32;
        while c0.len() < 30_000 {
            let rl = run_lens[(g0 as usize) % run_lens.len()];
            c0.extend(std::iter::repeat_n(g0, rl));
            g0 += 1;
        }
        let n = c0.len();
        let g1 = 10usize;
        let g2 = 2_500usize;
        let c1: Vec<u32> = (0..n).map(|i| (i % g1) as u32).collect();
        let c2: Vec<u32> = (0..n).map(|i| if i < 20 { (g2 - 1) as u32 } else { (rng.next_u64() % (g2 - 1) as u64) as u32 }).collect();
        let terms = [TermCodes { codes: &c0, g: g0 as usize }, TermCodes { codes: &c1, g: g1 }, TermCodes { codes: &c2, g: g2 }];
        let y_pois: Vec<f64> = (0..n)
            .map(|i| if (i / 10) % 19 == 0 { 0.0 } else if rng.next_u64() % 3 == 0 { 0.0 } else { 1.0 + (rng.next_u64() % 5) as f64 })
            .collect();
        let y_logit: Vec<f64> = (0..n)
            .map(|i| match (i / 10) % 23 { 0 => 0.0, 1 => 1.0, _ => (rng.next_u64() & 1) as f64 })
            .collect();
        for (fam, y) in [(None, &y_pois), (Some(Family::Poisson), &y_pois), (Some(Family::Logit), &y_logit)] {
            let rule = fam.map(|family| SepRule { y: y.as_slice(), family });
            let mut cnt1 = vec![0u32; g1];
            let mut pos1 = if fam.is_some() { vec![0u32; g1] } else { Vec::new() };
            let mut cnt2 = vec![0u32; g2];
            let mut pos2 = if fam.is_some() { vec![0u32; g2] } else { Vec::new() };
            for i in 0..n {
                cnt1[c1[i] as usize] += 1;
                cnt2[c2[i] as usize] += 1;
                if fam.is_some() && y[i] != 0.0 {
                    pos1[c1[i] as usize] += 1;
                    pos2[c2[i] as usize] += 1;
                }
            }
            for singletons in [false, true] {
                let mut al_ref = vec![true; n];
                let (ref_cnt, ref_intact) = with_pool(1, |pool| {
                    drop_singletons_with_sep_input(&terms, Some(&[true, false, false]), &mut al_ref, None, rule.map(SepInput::Values), singletons, pool)
                })
                .unwrap();
                for th in [1usize, 4usize] {
                    let mut p1 = vec![
                        Some(Pass1State::HasDrop),
                        Some(Pass1State::Counts { count: cnt1.clone(), pos: pos1.clone() }),
                        Some(Pass1State::Counts { count: cnt2.clone(), pos: pos2.clone() }),
                    ];
                    let (got_cnt, got_al, got_intact) = with_pool(th, |pool| {
                        drop_singletons_preencoded(&terms, &[true, false, false], &mut p1, n, None, rule.map(SepInput::Values), singletons, pool)
                    })
                    .unwrap();
                    assert_eq!(got_cnt, ref_cnt, "counts mismatch fam={fam:?} sing={singletons} th={th}");
                    let got_al_vec = got_al.unwrap_or_else(|| vec![true; n]);
                    assert_eq!(got_al_vec, al_ref, "alive mismatch fam={fam:?} sing={singletons} th={th}");
                    assert_eq!(got_intact, ref_intact, "intact mismatch fam={fam:?} sing={singletons} th={th}");
                }
            }
        }
    }
}
