//! Degrees of freedom absorbed by the fixed effects: reghdfe 6.13.1 `estimate_dof`
//! (reghdfe.mata l.4187-4440; plan Phase 3.5).
//!
//! Slots ("extended absvars"): one per term intercept, then one per slope, in absorb order;
//! a slot has K = number of levels of its term. Under `noabsorb` there is one slot `_cons`
//! with K = 1 (reghdfe absorbs a one-level `_cons` factor).

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::api::DofOptions;
use crate::par::{CHUNK, Pool, find_atomic, union_atomic, union_atomic_counted};
use crate::session::{ClusterDim, Term};
use crate::stats::stdev_and_finite;

/// One row of `e(dof_table)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DofSlot {
    /// Categories (levels of the term).
    pub k: u64,
    /// Redundant coefficients.
    pub m: u64,
    pub exact: bool,
    pub nested: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Dof {
    pub slots: Vec<DofSlot>,
    pub df_a: u64,
    pub df_a_initial: u64,
    pub df_a_redundant: u64,
    pub df_a_nested: u64,
    /// Mobility group (1-based) of each kept observation for the first pair of remaining intercept
    /// terms, when requested and such a pair exists.
    pub groupvar: Option<Vec<u32>>,
}

impl Dof {
    /// `e(dof_table)` rows: (K, M, K-M, inexact, nested), row-major n_slotsx5.
    pub fn table(&self) -> Vec<f64> {
        self.slots
            .iter()
            .flat_map(|s| [s.k as f64, s.m as f64, (s.k - s.m) as f64, f64::from(u8::from(!s.exact)), f64::from(u8::from(s.nested))])
            .collect()
    }
}

/// Term view used by the dof rules (owned codes for the virtual `_cons` term).
struct DofTerm<'a> {
    codes: std::borrow::Cow<'a, [u32]>,
    g: usize,
    intercept: bool,
    slopes: &'a [Vec<f64>],
}

/// reghdfe `estimate_dof`. `clusters` are the cluster dimensions of a cluster VCE (empty
/// otherwise); `n` is the number of kept observations. With `reghdfe5` (ppmlhdfe 2.3.3, which
/// runs reghdfe5's `estimate_dof`), the "first remaining intercept is exact" flag goes to the
/// slot whose position equals that term's position (reghdfe5.mata l.1446 indexes the extended
/// list with the absvar index), which differs from the term's intercept slot when slope slots
/// precede it; only the `e(dof_table)` flags change.
pub fn estimate_dof(terms: &[Term], clusters: &[ClusterDim], n: usize, opts: &DofOptions, want_groupvar: bool, reghdfe5: bool, pool: &Pool) -> Dof {
    estimate_dof_with_sorted(terms, None, clusters, n, opts, want_groupvar, reghdfe5, pool)
}

#[allow(clippy::too_many_arguments)]
pub fn estimate_dof_with_sorted(
    terms: &[Term],
    known_sorted: Option<&[bool]>,
    clusters: &[ClusterDim],
    n: usize,
    opts: &DofOptions,
    want_groupvar: bool,
    reghdfe5: bool,
    pool: &Pool,
) -> Dof {
    let dterms: Vec<DofTerm> = if terms.is_empty() {
        vec![DofTerm { codes: std::borrow::Cow::Owned(vec![0; n]), g: 1, intercept: true, slopes: &[] }]
    } else {
        terms
            .iter()
            .map(|t| DofTerm { codes: std::borrow::Cow::Borrowed(&t.codes), g: t.g, intercept: t.intercept, slopes: &t.slopes })
            .collect()
    };

    // Slots and the intercept index (term of each intercept slot, None for slope slots).
    let mut slots = Vec::new();
    let mut intercept_index: Vec<Option<usize>> = Vec::new();
    let mut slope_slot_of: Vec<Option<usize>> = Vec::new(); // first slope slot of each term
    for (q, t) in dterms.iter().enumerate() {
        if t.intercept {
            slots.push(DofSlot { k: t.g as u64, m: 0, exact: false, nested: false });
            intercept_index.push(Some(q));
        }
        slope_slot_of.push((!t.slopes.is_empty()).then_some(slots.len()));
        for _ in t.slopes {
            slots.push(DofSlot { k: t.g as u64, m: 0, exact: false, nested: false });
            intercept_index.push(None);
        }
    }
    let mut df_a_nested = 0u64;

    // (a) Intercept terms that are cluster variables or nested within one (dof_update_nested).
    // reghdfe first matches absvar names against clustervar names, then tests nesting per
    // cluster dimension; equal partitions are nested, so a single nesting test per pair gives
    // the same set.
    if !clusters.is_empty() && opts.clusters {
        for c in clusters {
            if intercept_index.iter().all(Option::is_none) {
                break;
            }
            for (i, slot) in slots.iter_mut().enumerate() {
                let Some(q) = intercept_index[i] else { continue };
                if slot.exact {
                    continue;
                }
                if (!terms.is_empty() && terms[q].factors == c.factors)
                    || nested_within_in(&dterms[q].codes, dterms[q].g, &c.codes, pool)
                {
                    slot.m = slot.k;
                    slot.exact = true;
                    slot.nested = true;
                    df_a_nested += slot.k;
                    intercept_index[i] = None;
                }
            }
        }
    }

    // (b) Every remaining intercept but the first has at least one redundant coefficient
    // (including the first when some FE is nested within a cluster).
    let remaining = intercept_index.iter().filter(|x| x.is_some()).count();
    if remaining > 1 || (remaining > 0 && df_a_nested > 0) {
        let mut skip_next = df_a_nested == 0;
        for (i, slot) in slots.iter_mut().enumerate() {
            if intercept_index[i].is_none() {
                continue;
            }
            if skip_next {
                skip_next = false;
                continue;
            }
            slot.m = 1;
        }
    }

    // (c) The first remaining intercept is exact.
    if let Some(i) = intercept_index.iter().position(Option::is_some) {
        let at = if reghdfe5 { intercept_index[i].expect("intercept slot") } else { i };
        slots[at].exact = true;
    }

    // (d) Mobility groups between pairs of remaining intercepts.
    let mut groupvar = None;
    if opts.pairwise || opts.firstpair {
        let idx: Vec<(usize, usize)> = intercept_index.iter().enumerate().filter_map(|(i, q)| q.map(|q| (i, q))).collect();
        let mut pairs = Vec::new();
        'outer: for a in 0..idx.len() {
            for b in a + 1..idx.len() {
                pairs.push((idx[a].1, idx[b].0, idx[b].1));
                if opts.firstpair {
                    break 'outer;
                }
            }
        }
        for (pair_idx, &(qa, j, qb)) in pairs.iter().enumerate() {
            let save = pair_idx == 0 && want_groupvar;
            let stop_at = if pair_idx > 0 && !save {
                let min_bound = slots[j].m.max(1);
                if !dterms[qa].codes.is_empty() && (dterms[qa].g.min(dterms[qb].g) as u64) <= min_bound {
                    continue;
                }
                min_bound as usize
            } else {
                1usize
            };
            let qa_sorted = known_sorted.and_then(|v| v.get(qa).copied()).unwrap_or(false);
            let qb_sorted = known_sorted.and_then(|v| v.get(qb).copied()).unwrap_or(false);
            let (m, gv) = mobility_groups_inner_sorted_stop(
                &dterms[qa].codes,
                dterms[qa].g,
                &dterms[qb].codes,
                dterms[qb].g,
                save,
                true,
                qa_sorted,
                qb_sorted,
                stop_at,
                pool,
            );
            if save {
                groupvar = gv;
            }
            slots[j].m = slots[j].m.max(m);
            if pair_idx == 0 {
                slots[j].exact = true;
            }
        }
    }

    // (e) Slopes that are constant (term with intercept) or zero (term without) within a level.
    if opts.continuous {
        for (q, t) in dterms.iter().enumerate() {
            let Some(first) = slope_slot_of[q] else { continue };
            for (s, x) in t.slopes.iter().enumerate() {
                let cnt = redundant_slope_levels(&t.codes, t.g, x, t.intercept);
                if cnt > 0 {
                    slots[first + s].m = cnt;
                }
            }
        }
    }

    let df_a_initial: u64 = slots.iter().map(|s| s.k).sum();
    let df_a_redundant: u64 = slots.iter().map(|s| s.m).sum();
    Dof { slots, df_a: df_a_initial - df_a_redundant, df_a_initial, df_a_redundant, df_a_nested, groupvar }
}

/// ftools `Factor::nested_within`: every level of the term maps to a single cluster value.
pub(crate) fn nested_within(codes: &[u32], g: usize, cluster: &[u32]) -> bool {
    let mut map = vec![u32::MAX; g];
    for (&c, &k) in codes.iter().zip(cluster) {
        let slot = &mut map[c as usize];
        if *slot == u32::MAX {
            *slot = k;
        } else if *slot != k {
            return false;
        }
    }
    true
}

/// [`nested_within`] over fixed chunks of the observations in parallel: the first cluster value
/// seen for a level is kept, whichever chunk sees it first, and every other must equal it.
fn nested_within_in(codes: &[u32], g: usize, cluster: &[u32], pool: &Pool) -> bool {
    if codes.len() <= CHUNK || pool.threads() <= 1 {
        return nested_within(codes, g, cluster);
    }
    let map: Vec<AtomicU32> = (0..g).map(|_| AtomicU32::new(u32::MAX)).collect();
    let same = |c: u32, k: u32| {
        let slot = &map[c as usize];
        match slot.load(Ordering::Relaxed) {
            v if v == k => true,
            u32::MAX => slot.compare_exchange(u32::MAX, k, Ordering::Relaxed, Ordering::Relaxed).map_or_else(|seen| seen == k, |_| true),
            _ => false,
        }
    };
    pool.install(|| codes.par_chunks(CHUNK).zip(cluster.par_chunks(CHUNK)).all(|(cc, kc)| cc.iter().zip(kc).all(|(&c, &k)| same(c, k))))
}

/// Connected components of the bipartite graph between the levels of two terms (reghdfe
/// `BipartiteGraph::init_zigzag`), by a lock-free union-find over the observations. With `save`,
/// also returns the component of each observation numbered 1.. in order of the smallest
/// first-term level of each component (the order in which reghdfe's zigzag search discovers
/// them). The components and their numbers are properties of the graph, so neither depends on
/// the threads. (One thread took 0.036 s for the three pairs of the 10^7-row benchmark panel,
/// of a 0.25 s `fixreg` call.)
#[inline(always)]
fn find_seq(parent: &mut [u32], mut x: u32) -> u32 {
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

fn find_seq_ro(parent: &[u32], mut x: u32) -> u32 {
    while parent[x as usize] != x {
        x = parent[x as usize];
    }
    x
}

#[cfg(test)]
pub(crate) fn mobility_groups(a: &[u32], ga: usize, b: &[u32], gb: usize, save: bool, pool: &Pool) -> (u64, Option<Vec<u32>>) {
    mobility_groups_inner_sorted(a, ga, b, gb, save, false, false, false, pool)
}

#[cfg(test)]
fn mobility_groups_inner(a: &[u32], ga: usize, b: &[u32], gb: usize, save: bool, compact: bool, pool: &Pool) -> (u64, Option<Vec<u32>>) {
    mobility_groups_inner_sorted(a, ga, b, gb, save, compact, false, false, pool)
}

fn probe_small_connected(big: &[u32], small: &[u32], g_small: usize, big_sorted: bool, stop_at: usize) -> bool {
    let mut parent_s: Vec<u32> = (0..g_small as u32).collect();
    let mut s_comps = g_small;
    if s_comps <= stop_at {
        return true;
    }
    let probe_n = if !big_sorted && g_small <= 64 {
        big.len().min((g_small * 32).max(4096))
    } else {
        big.len().min((g_small * 16).max(65_536))
    };
    let (mut prev_x, mut run_y, mut last_y) = (big[0], small[0], small[0]);
    let mut union_pair = |a: u32, b: u32| -> bool {
        let ra = find_seq(&mut parent_s, a);
        let rb = find_seq(&mut parent_s, b);
        if ra != rb {
            if ra < rb {
                parent_s[rb as usize] = ra;
            } else {
                parent_s[ra as usize] = rb;
            }
            s_comps -= 1;
            if s_comps <= stop_at {
                return true;
            }
        }
        false
    };
    if big_sorted {
        for (&x, &y) in big[1..probe_n].iter().zip(&small[1..probe_n]) {
            if x == prev_x {
                if y != last_y && y != run_y {
                    last_y = y;
                    if union_pair(run_y, y) {
                        return true;
                    }
                }
            } else {
                prev_x = x;
                run_y = y;
                last_y = y;
            }
        }
        return false;
    }
    macro_rules! scan_seen {
        ($seen:expr, $shr:expr) => {{
            $seen[((prev_x.wrapping_mul(0x9e37_79b1)) >> $shr) as usize] = (prev_x, run_y);
            for (&x, &y) in big[1..probe_n].iter().zip(&small[1..probe_n]) {
                if x == prev_x {
                    if y != last_y && y != run_y {
                        last_y = y;
                        if union_pair(run_y, y) {
                            return true;
                        }
                    }
                } else {
                    prev_x = x;
                    run_y = y;
                    last_y = y;
                    let h = ((x.wrapping_mul(0x9e37_79b1)) >> $shr) as usize;
                    let slot = &mut $seen[h];
                    if slot.0 == x {
                        let other_y = slot.1;
                        if other_y != y && union_pair(other_y, y) {
                            return true;
                        }
                    } else {
                        *slot = (x, y);
                    }
                }
            }
        }};
    }
    if g_small <= 64 {
        let mut seen = [(u32::MAX, 0u32); 256];
        scan_seen!(seen, 24);
    } else {
        let mut seen = [(u32::MAX, 0u32); 4096];
        scan_seen!(seen, 20);
    }
    false
}

#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn mobility_groups_inner_sorted(
    a: &[u32],
    ga: usize,
    b: &[u32],
    gb: usize,
    save: bool,
    compact: bool,
    a_sorted: bool,
    b_sorted: bool,
    pool: &Pool,
) -> (u64, Option<Vec<u32>>) {
    mobility_groups_inner_sorted_stop(a, ga, b, gb, save, compact, a_sorted, b_sorted, 1, pool)
}

#[allow(clippy::too_many_arguments)]
fn mobility_groups_inner_sorted_stop(
    a: &[u32],
    ga: usize,
    b: &[u32],
    gb: usize,
    save: bool,
    compact: bool,
    a_sorted: bool,
    b_sorted: bool,
    stop_at: usize,
    pool: &Pool,
) -> (u64, Option<Vec<u32>>) {
    let stop_at = stop_at.max(1);
    if compact && !save {
        if a.is_empty() {
            return (ga as u64, None);
        }
        if ga <= 1 || gb <= 1 {
            return (1, None);
        }
        let (big, g_big, big_sorted, small, g_small) = if gb <= ga { (a, ga, a_sorted, b, gb) } else { (b, gb, b_sorted, a, ga) };
        if g_small <= stop_at {
            return (g_small as u64, None);
        }
        if big_sorted {
            debug_assert!(big.windows(2).all(|w| w[0] <= w[1]));
        }
        let serial = a.len() <= CHUNK || pool.threads() <= 1;
        if serial {
            #[inline(always)]
            fn prefetch_u32(slice: &[u32], idx: usize) {
                #[cfg(target_arch = "x86_64")]
                if idx < slice.len() {
                    // SAFETY: `idx < slice.len()`, so `slice.as_ptr().add(idx)` is in-bounds.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(
                            slice.as_ptr().add(idx).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                let _ = (slice, idx);
            }
            #[inline(always)]
            fn scan_big_sorted<const PF: bool>(big: &[u32], small: &[u32], g_small: usize, stop_at: usize) -> u64 {
                let n = big.len();
                if n == 0 {
                    return g_small as u64;
                }
                let mut parent_s: Vec<u32> = (0..g_small as u32).collect();
                let mut s_comps = g_small;
                if s_comps <= stop_at {
                    return stop_at as u64;
                }
                let (mut prev_x, mut run_y, mut last_y) = (big[0], small[0], small[0]);
                let mut run_root: u32 = u32::MAX;
                for i in 1..n {
                    if PF && i + 16 < n {
                        prefetch_u32(&parent_s, small[i + 16] as usize);
                    }
                    let (x, y) = (big[i], small[i]);
                    if x == prev_x {
                        if y == last_y || y == run_y {
                            continue;
                        }
                        last_y = y;
                        let ra = if run_root != u32::MAX {
                            debug_assert_eq!(parent_s[run_root as usize], run_root);
                            run_root
                        } else {
                            find_seq(&mut parent_s, run_y)
                        };
                        if parent_s[y as usize] == ra {
                            run_root = ra;
                            continue;
                        }
                        let rb = find_seq(&mut parent_s, y);
                        if ra != rb {
                            let rmin = if ra < rb {
                                parent_s[rb as usize] = ra;
                                ra
                            } else {
                                parent_s[ra as usize] = rb;
                                rb
                            };
                            run_root = rmin;
                            s_comps -= 1;
                            if s_comps <= stop_at {
                                return stop_at as u64;
                            }
                        } else {
                            run_root = ra;
                        }
                    } else {
                        prev_x = x;
                        run_y = y;
                        last_y = y;
                        run_root = u32::MAX;
                    }
                }
                s_comps as u64
            }
            #[inline(always)]
            fn scan_unsorted<const PF_BIG: bool, const PF_SMALL: bool>(big: &[u32], small: &[u32], g_big: usize, g_small: usize, stop_at: usize) -> u64 {
                let n = big.len();
                let mut parent_s: Vec<u32> = (0..g_small as u32).collect();
                let mut s_comps = g_small;
                if s_comps <= stop_at {
                    return stop_at as u64;
                }
                let mut first_s = vec![u32::MAX; g_big];
                let (mut prev_x, mut run_y, mut last_y) = (u32::MAX, u32::MAX, u32::MAX);
                for i in 0..n {
                    if (PF_BIG || PF_SMALL) && i + 16 < n {
                        if PF_BIG {
                            prefetch_u32(&first_s, big[i + 16] as usize);
                        }
                        if PF_SMALL {
                            prefetch_u32(&parent_s, small[i + 16] as usize);
                        }
                    }
                    let (x, y) = (big[i], small[i]);
                    let other_y = if x == prev_x {
                        if y == last_y || y == run_y {
                            continue;
                        }
                        last_y = y;
                        run_y
                    } else {
                        prev_x = x;
                        run_y = y;
                        last_y = y;
                        let slot = &mut first_s[x as usize];
                        if *slot == u32::MAX {
                            *slot = y;
                            continue;
                        }
                        *slot
                    };
                    if other_y != y && parent_s[other_y as usize] != parent_s[y as usize] {
                        let ra = find_seq(&mut parent_s, other_y);
                        let rb = find_seq(&mut parent_s, y);
                        if ra != rb {
                            if ra < rb {
                                parent_s[rb as usize] = ra;
                            } else {
                                parent_s[ra as usize] = rb;
                            }
                            s_comps -= 1;
                            if s_comps <= stop_at {
                                return stop_at as u64;
                            }
                        }
                    }
                }
                s_comps as u64
            }
            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2")]
            #[inline(never)]
            unsafe fn scan_unsorted_u8_16_avx2(big: &[u32], small: &[u32], g_big: usize, g_small: usize, stop_at: usize) -> u64 {
                use std::arch::x86_64::*;
                debug_assert!(g_small >= 1 && g_small <= 16 && g_big >= 1 && big.len() == small.len());
                let n = big.len();
                let mut s_comps = g_small;
                if s_comps <= stop_at {
                    return stop_at as u64;
                }
                let mut root_p1 = [0u8; 16];
                for y in 0..g_small {
                    root_p1[y] = (y + 1) as u8;
                }
                let mut first_s = vec![0xFFu8; g_big];
                let first_p = first_s.as_mut_ptr();
                let big_p = big.as_ptr();
                let small_p = small.as_ptr();
                let gb_u32 = g_big as u32;
                let gs_u32 = g_small as u32;
                // SAFETY: AVX2 enabled by caller; `root_p1` is 16 bytes; all index bounds asserted per 8-row block.
                unsafe {
                    let vgb_m1 = _mm256_set1_epi32((gb_u32 - 1) as i32);
                    let vgs_m1 = _mm256_set1_epi32((gs_u32 - 1) as i32);
                    let mut vroot16 = _mm_loadu_si128(root_p1.as_ptr().cast());
                    let mut i = 0usize;
                    while i + 8 <= n {
                        let vx = _mm256_loadu_si256(big_p.add(i).cast());
                        let vy = _mm256_loadu_si256(small_p.add(i).cast());
                        let ok = _mm256_and_si256(
                            _mm256_cmpeq_epi32(_mm256_min_epu32(vx, vgb_m1), vx),
                            _mm256_cmpeq_epi32(_mm256_min_epu32(vy, vgs_m1), vy),
                        );
                        assert!(_mm256_movemask_epi8(ok) == -1i32);
                        let x0 = *big_p.add(i) as usize;
                        let x1 = *big_p.add(i + 1) as usize;
                        let x2 = *big_p.add(i + 2) as usize;
                        let x3 = *big_p.add(i + 3) as usize;
                        let x4 = *big_p.add(i + 4) as usize;
                        let x5 = *big_p.add(i + 5) as usize;
                        let x6 = *big_p.add(i + 6) as usize;
                        let x7 = *big_p.add(i + 7) as usize;
                        let f64_pack = u64::from(*first_p.add(x0))
                            | (u64::from(*first_p.add(x1)) << 8)
                            | (u64::from(*first_p.add(x2)) << 16)
                            | (u64::from(*first_p.add(x3)) << 24)
                            | (u64::from(*first_p.add(x4)) << 32)
                            | (u64::from(*first_p.add(x5)) << 40)
                            | (u64::from(*first_p.add(x6)) << 48)
                            | (u64::from(*first_p.add(x7)) << 56);
                        let vf8 = _mm_cvtsi64_si128(f64_pack as i64);
                        let y16 = _mm_packus_epi32(_mm256_castsi256_si128(vy), _mm256_extracti128_si256::<1>(vy));
                        let vy8 = _mm_packus_epi16(y16, y16);
                        let rf = _mm_shuffle_epi8(vroot16, vf8);
                        let ry = _mm_shuffle_epi8(vroot16, vy8);
                        if (_mm_movemask_epi8(_mm_cmpeq_epi8(rf, ry)) & 0xFF) != 0xFF {
                            let mut changed = false;
                            for k in 0..8usize {
                                let x = *big_p.add(i + k) as usize;
                                let y = *small_p.add(i + k) as usize;
                                let fx = *first_p.add(x);
                                if fx == 0xFF {
                                    *first_p.add(x) = y as u8;
                                } else {
                                    let ra = root_p1[fx as usize];
                                    let rb = root_p1[y];
                                    if ra != rb {
                                        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                                        for r in &mut root_p1[..g_small] {
                                            if *r == hi {
                                                *r = lo;
                                            }
                                        }
                                        changed = true;
                                        s_comps -= 1;
                                        if s_comps <= stop_at {
                                            return stop_at as u64;
                                        }
                                    }
                                }
                            }
                            if changed {
                                vroot16 = _mm_loadu_si128(root_p1.as_ptr().cast());
                            }
                        }
                        i += 8;
                    }
                    while i < n {
                        let x = *big_p.add(i);
                        let y = *small_p.add(i);
                        assert!(x < gb_u32 && y < gs_u32);
                        let fx = *first_p.add(x as usize);
                        if fx == 0xFF {
                            *first_p.add(x as usize) = y as u8;
                        } else {
                            let ra = root_p1[fx as usize];
                            let rb = root_p1[y as usize];
                            if ra != rb {
                                let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                                for r in &mut root_p1[..g_small] {
                                    if *r == hi {
                                        *r = lo;
                                    }
                                }
                                s_comps -= 1;
                                if s_comps <= stop_at {
                                    return stop_at as u64;
                                }
                            }
                        }
                        i += 1;
                    }
                }
                s_comps as u64
            }
            #[inline(never)]
            fn scan_unsorted_u8(big: &[u32], small: &[u32], g_big: usize, g_small: usize, stop_at: usize) -> u64 {
                debug_assert!(g_small <= 64 && big.len() == small.len());
                let n = big.len();
                let mut s_comps = g_small;
                if s_comps <= stop_at {
                    return stop_at as u64;
                }
                let mut root_lut = [0xFFu8; 256];
                for y in 0..g_small {
                    root_lut[y] = y as u8;
                }
                let mut first_s = vec![0xFFu8; g_big];
                let first_p = first_s.as_mut_ptr();
                let root_p = root_lut.as_ptr();
                let big_p = big.as_ptr();
                let small_p = small.as_ptr();
                let gb_u32 = g_big as u32;
                let gs_u32 = g_small as u32;
                let mut i = 0usize;
                while i + 4 <= n {
                    // SAFETY: `i + 4 <= n == big.len() == small.len()`.
                    let (x0, x1, x2, x3, y0, y1, y2, y3) = unsafe {
                        (
                            *big_p.add(i),
                            *big_p.add(i + 1),
                            *big_p.add(i + 2),
                            *big_p.add(i + 3),
                            *small_p.add(i),
                            *small_p.add(i + 1),
                            *small_p.add(i + 2),
                            *small_p.add(i + 3),
                        )
                    };
                    assert!(x0.max(x1).max(x2).max(x3) < gb_u32 && y0.max(y1).max(y2).max(y3) < gs_u32);
                    // SAFETY: `x0..x3 < g_big == first_s.len()`, `y0..y3 < g_small < 256 == root_lut.len()`, `first_s` bytes are `< 256`.
                    let diff = unsafe {
                        (*root_p.add(*first_p.add(x0 as usize) as usize) ^ *root_p.add(y0 as usize))
                            | (*root_p.add(*first_p.add(x1 as usize) as usize) ^ *root_p.add(y1 as usize))
                            | (*root_p.add(*first_p.add(x2 as usize) as usize) ^ *root_p.add(y2 as usize))
                            | (*root_p.add(*first_p.add(x3 as usize) as usize) ^ *root_p.add(y3 as usize))
                    };
                    if diff != 0 {
                        for (x, y) in [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] {
                            // SAFETY: `x < g_big` and `y < g_small < 256`.
                            let fx = unsafe { *first_p.add(x as usize) };
                            if fx == 0xFF {
                                unsafe { *first_p.add(x as usize) = y as u8 };
                            } else {
                                let ra = root_lut[fx as usize];
                                let rb = root_lut[y as usize];
                                if ra != rb {
                                    let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                                    for r in &mut root_lut[..g_small] {
                                        if *r == hi {
                                            *r = lo;
                                        }
                                    }
                                    s_comps -= 1;
                                    if s_comps <= stop_at {
                                        return stop_at as u64;
                                    }
                                }
                            }
                        }
                    }
                    i += 4;
                }
                while i < n {
                    let x = big[i];
                    let y = small[i];
                    assert!(x < gb_u32 && y < gs_u32);
                    // SAFETY: `x < g_big` and `y < g_small < 256`.
                    let fx = unsafe { *first_p.add(x as usize) };
                    if fx == 0xFF {
                        unsafe { *first_p.add(x as usize) = y as u8 };
                    } else {
                        let ra = root_lut[fx as usize];
                        let rb = root_lut[y as usize];
                        if ra != rb {
                            let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
                            for r in &mut root_lut[..g_small] {
                                if *r == hi {
                                    *r = lo;
                                }
                            }
                            s_comps -= 1;
                            if s_comps <= stop_at {
                                return stop_at as u64;
                            }
                        }
                    }
                    i += 1;
                }
                s_comps as u64
            }
            let n = big.len().min(small.len());
            let big = &big[..n];
            let small = &small[..n];
            if big_sorted {
                let comps = if g_small > 16_384 {
                    scan_big_sorted::<true>(big, small, g_small, stop_at)
                } else {
                    scan_big_sorted::<false>(big, small, g_small, stop_at)
                };
                return (comps, None);
            }
            if g_small <= 8192 && probe_small_connected(big, small, g_small, false, stop_at) {
                return (stop_at as u64, None);
            }
            if g_small <= 64 {
                #[cfg(target_arch = "x86_64")]
                if g_small <= 16 && g_big >= 1 && crate::par::has_avx2_fma() {
                    // SAFETY: `has_avx2_fma()` verified AVX2 support, `1 <= g_small <= 16`, `g_big >= 1`, `big.len() == small.len()`.
                    return (unsafe { scan_unsorted_u8_16_avx2(big, small, g_big, g_small, stop_at) }, None);
                }
                return (scan_unsorted_u8(big, small, g_big, g_small, stop_at), None);
            }
            let comps = match (g_big > 65_536, g_small > 65_536) {
                (true, true) => scan_unsorted::<true, true>(big, small, g_big, g_small, stop_at),
                (true, false) => scan_unsorted::<true, false>(big, small, g_big, g_small, stop_at),
                (false, true) => scan_unsorted::<false, true>(big, small, g_big, g_small, stop_at),
                (false, false) => scan_unsorted::<false, false>(big, small, g_big, g_small, stop_at),
            };
            return (comps, None);
        }
        if g_small <= 8192 && probe_small_connected(big, small, g_small, big_sorted, stop_at) {
            return (stop_at as u64, None);
        }
        let parent_s: Vec<AtomicU32> = if g_small > CHUNK {
            let init_csz = crate::par::chunk_for(g_small, pool.threads(), CHUNK);
            let mut v = crate::par::alloc_uninit::<AtomicU32>(g_small).expect("mobility parent_s alloc");
            pool.install(|| {
                v.par_chunks_mut(init_csz).enumerate().for_each(|(c, ch)| {
                    let base = c * init_csz;
                    for (i, slot) in ch.iter_mut().enumerate() {
                        slot.write(AtomicU32::new((base + i) as u32));
                    }
                });
            });
            // SAFETY: every `0..g_small` slot was initialized with `AtomicU32::new`.
            unsafe { crate::par::assume_init(v) }
        } else {
            (0..g_small as u32).map(AtomicU32::new).collect()
        };
        if big_sorted {
            let n = big.len();
            let nt = pool.threads().min(n.div_ceil(CHUNK)).max(1);
            let mut bounds = Vec::with_capacity(nt + 1);
            bounds.push(0usize);
            for t in 1..nt {
                let raw = (t * n) / nt;
                let prev = *bounds.last().expect("nonempty");
                if raw <= prev || raw >= n {
                    continue;
                }
                let target = big[raw - 1];
                let skip = big[raw..].partition_point(|&v| v == target);
                let cut = raw + skip;
                if cut < n && cut > prev {
                    bounds.push(cut);
                }
            }
            bounds.push(n);
            let merges_total = AtomicUsize::new(0);
            let done = AtomicBool::new(false);
            pool.install(|| {
                bounds.windows(2).collect::<Vec<_>>().into_par_iter().for_each(|w| {
                    let (xs, ys) = (&big[w[0]..w[1]], &small[w[0]..w[1]]);
                    let (mut prev_x, mut run_y, mut last_y) = (xs[0], ys[0], ys[0]);
                    let mut run_root = u32::MAX;
                    let mut local_merges = 0usize;
                    let mut step = 0u32;
                    for (&x, &y) in xs[1..].iter().zip(&ys[1..]) {
                        step = step.wrapping_add(1);
                        if (step & 4095) == 0 && done.load(Ordering::Relaxed) {
                            break;
                        }
                        if x == prev_x {
                            if y != last_y && y != run_y {
                                last_y = y;
                                if run_root != u32::MAX && parent_s[y as usize].load(Ordering::Relaxed) == run_root {
                                    continue;
                                }
                                let ra = if run_root != u32::MAX {
                                    run_root
                                } else {
                                    find_atomic(&parent_s, run_y)
                                };
                                if parent_s[y as usize].load(Ordering::Relaxed) == ra {
                                    run_root = ra;
                                    continue;
                                }
                                let (nr, merged) = union_atomic_counted(&parent_s, ra, y);
                                run_root = nr;
                                if merged {
                                    local_merges += 1;
                                    if local_merges >= 128 {
                                        if merges_total.fetch_add(local_merges, Ordering::Relaxed) + local_merges + stop_at >= g_small {
                                            done.store(true, Ordering::Relaxed);
                                            local_merges = 0;
                                            break;
                                        }
                                        local_merges = 0;
                                    }
                                }
                            }
                        } else {
                            prev_x = x;
                            run_y = y;
                            last_y = y;
                            run_root = u32::MAX;
                        }
                    }
                    if local_merges > 0 && merges_total.fetch_add(local_merges, Ordering::Relaxed) + local_merges + stop_at >= g_small {
                        done.store(true, Ordering::Relaxed);
                    }
                });
            });
            if done.load(Ordering::Relaxed) {
                return (stop_at as u64, None);
            }
            let count = if g_small > CHUNK {
                let count_csz = crate::par::chunk_for(g_small, pool.threads(), CHUNK);
                pool.install(|| (0..g_small).into_par_iter().with_min_len(count_csz).filter(|&l| parent_s[l].load(Ordering::Relaxed) == l as u32).count())
            } else {
                (0..g_small).filter(|&l| parent_s[l].load(Ordering::Relaxed) == l as u32).count()
            };
            return (count as u64, None);
        }
        if g_small <= 64 {
            let first_s: Vec<AtomicU8> = if g_big > CHUNK {
                let first_csz = crate::par::chunk_for(g_big, pool.threads(), CHUNK);
                let mut v = crate::par::alloc_uninit::<AtomicU8>(g_big).expect("mobility first_s u8 alloc");
                pool.install(|| {
                    v.par_chunks_mut(first_csz).for_each(|ch| {
                        for slot in ch.iter_mut() {
                            slot.write(AtomicU8::new(0xFF));
                        }
                    });
                });
                // SAFETY: every `0..g_big` slot was initialized with `AtomicU8::new(0xFF)`.
                unsafe { crate::par::assume_init(v) }
            } else {
                (0..g_big).map(|_| AtomicU8::new(0xFF)).collect()
            };
            let obs_csz = crate::par::chunk_for(big.len(), pool.threads(), CHUNK);
            let merges_total = AtomicUsize::new(0);
            let done = AtomicBool::new(false);
            let gb_u32 = g_big as u32;
            let gs_u32 = g_small as u32;
            pool.install(|| {
                big.par_chunks(obs_csz).zip(small.par_chunks(obs_csz)).for_each(|(xs, ys)| {
                    let mut root_lut = [0xFFu8; 256];
                    for y in 0..g_small {
                        root_lut[y] = find_atomic(&parent_s, y as u32) as u8;
                    }
                    let sync_roots = |lut: &mut [u8; 256]| {
                        for y in 0..g_small {
                            lut[y] = find_atomic(&parent_s, y as u32) as u8;
                        }
                    };
                    let handle_pair = |x: u32, y: u32, lut: &mut [u8; 256]| -> bool {
                        let slot = &first_s[x as usize];
                        let mut fx = slot.load(Ordering::Relaxed);
                        if fx == 0xFF {
                            match slot.compare_exchange(0xFF, y as u8, Ordering::Relaxed, Ordering::Relaxed) {
                                Ok(_) => return false,
                                Err(seen) => fx = seen,
                            }
                        }
                        if lut[fx as usize] != lut[y as usize] {
                            let (_, merged) = union_atomic_counted(&parent_s, u32::from(fx), y);
                            sync_roots(lut);
                            if merged && merges_total.fetch_add(1, Ordering::Relaxed) + 1 + stop_at >= g_small {
                                done.store(true, Ordering::Relaxed);
                                return true;
                            }
                        }
                        false
                    };
                    let m = xs.len().min(ys.len());
                    let xp = xs.as_ptr();
                    let yp = ys.as_ptr();
                    let fp = first_s.as_ptr();
                    let mut i = 0usize;
                    let mut step = 0u32;
                    while i + 4 <= m {
                        step = step.wrapping_add(1);
                        if (step & 1023) == 0 && done.load(Ordering::Relaxed) {
                            return;
                        }
                        // SAFETY: `i + 4 <= m <= xs.len(), ys.len()`.
                        let (x0, x1, x2, x3, y0, y1, y2, y3) = unsafe {
                            (
                                *xp.add(i),
                                *xp.add(i + 1),
                                *xp.add(i + 2),
                                *xp.add(i + 3),
                                *yp.add(i),
                                *yp.add(i + 1),
                                *yp.add(i + 2),
                                *yp.add(i + 3),
                            )
                        };
                        assert!(x0.max(x1).max(x2).max(x3) < gb_u32 && y0.max(y1).max(y2).max(y3) < gs_u32);
                        // SAFETY: `x0..x3 < g_big == first_s.len()` and `y0..y3 < g_small < 256`.
                        let diff = unsafe {
                            let f0 = (*fp.add(x0 as usize)).load(Ordering::Relaxed) as usize;
                            let f1 = (*fp.add(x1 as usize)).load(Ordering::Relaxed) as usize;
                            let f2 = (*fp.add(x2 as usize)).load(Ordering::Relaxed) as usize;
                            let f3 = (*fp.add(x3 as usize)).load(Ordering::Relaxed) as usize;
                            (root_lut[f0] ^ root_lut[y0 as usize])
                                | (root_lut[f1] ^ root_lut[y1 as usize])
                                | (root_lut[f2] ^ root_lut[y2 as usize])
                                | (root_lut[f3] ^ root_lut[y3 as usize])
                        };
                        if diff != 0 {
                            for (x, y) in [(x0, y0), (x1, y1), (x2, y2), (x3, y3)] {
                                if handle_pair(x, y, &mut root_lut) {
                                    return;
                                }
                            }
                        }
                        i += 4;
                    }
                    while i < m {
                        let x = xs[i];
                        let y = ys[i];
                        assert!(x < gb_u32 && y < gs_u32);
                        if handle_pair(x, y, &mut root_lut) {
                            return;
                        }
                        i += 1;
                    }
                });
            });
            if done.load(Ordering::Relaxed) {
                return (stop_at as u64, None);
            }
            let count = (0..g_small).filter(|&l| parent_s[l].load(Ordering::Relaxed) == l as u32).count();
            return (count as u64, None);
        }
        let first_s: Vec<AtomicU32> = if g_big > CHUNK {
            let first_csz = crate::par::chunk_for(g_big, pool.threads(), CHUNK);
            let mut v = crate::par::alloc_uninit::<AtomicU32>(g_big).expect("mobility first_s alloc");
            pool.install(|| {
                v.par_chunks_mut(first_csz).for_each(|ch| {
                    for slot in ch.iter_mut() {
                        slot.write(AtomicU32::new(u32::MAX));
                    }
                });
            });
            // SAFETY: every `0..g_big` slot was initialized with `AtomicU32::new(u32::MAX)`.
            unsafe { crate::par::assume_init(v) }
        } else {
            (0..g_big).map(|_| AtomicU32::new(u32::MAX)).collect()
        };
        let obs_csz = crate::par::chunk_for(big.len(), pool.threads(), CHUNK);
        let merges_total = AtomicUsize::new(0);
        let done = AtomicBool::new(false);
        pool.install(|| {
            big.par_chunks(obs_csz).zip(small.par_chunks(obs_csz)).for_each(|(xs, ys)| {
                let (mut prev_x, mut run_y, mut last_y) = (u32::MAX, u32::MAX, u32::MAX);
                let mut local_merges = 0usize;
                let mut step = 0u32;
                for (&x, &y) in xs.iter().zip(ys) {
                    step = step.wrapping_add(1);
                    if (step & 4095) == 0 && done.load(Ordering::Relaxed) {
                        break;
                    }
                    let other_y = if x == prev_x {
                        if y == last_y || y == run_y {
                            continue;
                        }
                        last_y = y;
                        run_y
                    } else {
                        prev_x = x;
                        run_y = y;
                        last_y = y;
                        let slot = &first_s[x as usize];
                        let cur = slot.load(Ordering::Relaxed);
                        if cur == y {
                            continue;
                        }
                        if cur == u32::MAX {
                            if let Err(seen) = slot.compare_exchange(u32::MAX, y, Ordering::Relaxed, Ordering::Relaxed) {
                                seen
                            } else {
                                continue;
                            }
                        } else {
                            cur
                        }
                    };
                    if other_y != y
                        && parent_s[other_y as usize].load(Ordering::Relaxed) != parent_s[y as usize].load(Ordering::Relaxed)
                    {
                        let (_, merged) = union_atomic_counted(&parent_s, other_y, y);
                        if merged {
                            local_merges += 1;
                            if local_merges >= 128 {
                                if merges_total.fetch_add(local_merges, Ordering::Relaxed) + local_merges + stop_at >= g_small {
                                    done.store(true, Ordering::Relaxed);
                                    local_merges = 0;
                                    break;
                                }
                                local_merges = 0;
                            }
                        }
                    }
                }
                if local_merges > 0 && merges_total.fetch_add(local_merges, Ordering::Relaxed) + local_merges + stop_at >= g_small {
                    done.store(true, Ordering::Relaxed);
                }
            });
        });
        if done.load(Ordering::Relaxed) {
            return (stop_at as u64, None);
        }
        let count = if g_small > CHUNK {
            let count_csz = crate::par::chunk_for(g_small, pool.threads(), CHUNK);
            pool.install(|| (0..g_small).into_par_iter().with_min_len(count_csz).filter(|&l| parent_s[l].load(Ordering::Relaxed) == l as u32).count())
        } else {
            (0..g_small).filter(|&l| parent_s[l].load(Ordering::Relaxed) == l as u32).count()
        };
        return (count as u64, None);
    }
    let serial = a.len() <= CHUNK || pool.threads() <= 1;
    if serial {
        let mut parent: Vec<u32> = (0..(ga + gb) as u32).collect();
        for (&x, &y) in a.iter().zip(b) {
            let ra = find_seq(&mut parent, x);
            let rb = find_seq(&mut parent, ga as u32 + y);
            if ra != rb {
                if ra < rb {
                    parent[rb as usize] = ra;
                } else {
                    parent[ra as usize] = rb;
                }
            }
        }
        if !save {
            let count = (0..ga).filter(|&l| parent[l] == l as u32).count();
            return (count as u64, None);
        }
        let mut id = vec![0u32; ga];
        let mut next = 0u32;
        for (l, v) in id.iter_mut().enumerate() {
            if parent[l] == l as u32 {
                next += 1;
                *v = next;
            }
        }
        let gv = a.iter().map(|&x| id[find_seq_ro(&parent, x) as usize]).collect();
        return (u64::from(next), Some(gv));
    }
    let parent: Vec<AtomicU32> = (0..(ga + gb) as u32).map(AtomicU32::new).collect();
    let link = |xs: &[u32], ys: &[u32]| xs.iter().zip(ys).for_each(|(&x, &y)| union_atomic(&parent, x, ga as u32 + y));
    pool.install(|| a.par_chunks(CHUNK).zip(b.par_chunks(CHUNK)).for_each(|(xs, ys)| link(xs, ys)));
    // The root of a component is its smallest vertex, a first-term level: the roots in ascending
    // order number the components.
    let is_root = |l: usize| parent[l].load(Ordering::Relaxed) == l as u32;
    if !save {
        let count = pool.install(|| (0..ga).into_par_iter().with_min_len(CHUNK).filter(|&l| is_root(l)).count());
        return (count as u64, None);
    }
    let mut id = vec![0u32; ga];
    let mut next = 0u32;
    for (l, v) in id.iter_mut().enumerate() {
        if is_root(l) {
            next += 1;
            *v = next;
        }
    }
    let group = |x: u32| id[find_atomic(&parent, x) as usize];
    let gv = pool.install(|| a.par_iter().with_min_len(CHUNK).map(|&x| group(x)).collect());
    (u64::from(next), Some(gv))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn redundant_slope_minmax_avx2(codes: &[u32], x: &[f64], neg_lo_hi: &mut [[f64; 2]]) {
    use std::arch::x86_64::*;

    let n = codes.len().min(x.len());
    if n == 0 {
        return;
    }
    let g = neg_lo_hi.len();
    let cp = codes.as_ptr();
    let xp = x.as_ptr();
    // SAFETY: `n <= codes.len(), x.len()`; pre-check every code `< g` in 8-wide AVX2 so the scatter loop needs zero bounds checks.
    unsafe {
        let mut vmax0 = _mm256_setzero_si256();
        let mut vmax1 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 16 <= n {
            vmax0 = _mm256_max_epu32(vmax0, _mm256_loadu_si256(cp.add(i).cast::<__m256i>()));
            vmax1 = _mm256_max_epu32(vmax1, _mm256_loadu_si256(cp.add(i + 8).cast::<__m256i>()));
            i += 16;
        }
        vmax0 = _mm256_max_epu32(vmax0, vmax1);
        while i + 8 <= n {
            vmax0 = _mm256_max_epu32(vmax0, _mm256_loadu_si256(cp.add(i).cast::<__m256i>()));
            i += 8;
        }
        let v128 = _mm_max_epu32(_mm256_castsi256_si128(vmax0), _mm256_extracti128_si256::<1>(vmax0));
        let v64 = _mm_max_epu32(v128, _mm_srli_si128::<8>(v128));
        let v32 = _mm_max_epu32(v64, _mm_srli_si128::<4>(v64));
        let mut max_c = _mm_cvtsi128_si32(v32) as u32;
        while i < n {
            let c = *cp.add(i);
            if c > max_c {
                max_c = c;
            }
            i += 1;
        }
        assert!((max_c as usize) < g);

        let lhp = neg_lo_hi.as_mut_ptr().cast::<f64>();
        let sign_lo = _mm_set_pd(0.0, -0.0);
        macro_rules! upd_one {
            ($idx:expr) => {{
                let c = *cp.add($idx) as usize;
                let vv = _mm_xor_pd(_mm_load1_pd(xp.add($idx)), sign_lo);
                let p = lhp.add(c * 2);
                _mm_storeu_pd(p, _mm_max_pd(vv, _mm_loadu_pd(p)));
            }};
        }
        if g >= 4_096 {
            let n_pref = n.saturating_sub(16);
            let mut k = 0usize;
            while k + 4 <= n_pref {
                _mm_prefetch::<_MM_HINT_T0>(lhp.add(*cp.add(k + 16) as usize * 2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(lhp.add(*cp.add(k + 17) as usize * 2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(lhp.add(*cp.add(k + 18) as usize * 2).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(lhp.add(*cp.add(k + 19) as usize * 2).cast::<i8>());
                upd_one!(k);
                upd_one!(k + 1);
                upd_one!(k + 2);
                upd_one!(k + 3);
                k += 4;
            }
            while k < n {
                upd_one!(k);
                k += 1;
            }
        } else {
            let mut k = 0usize;
            while k + 4 <= n {
                upd_one!(k);
                upd_one!(k + 1);
                upd_one!(k + 2);
                upd_one!(k + 3);
                k += 4;
            }
            while k < n {
                upd_one!(k);
                k += 1;
            }
        }
    }
}

/// reghdfe `dof_update_cvars` for one slope: the variable is standardized (reghdfe
/// `standardize_data`), then a level is redundant when max - min <= 1e-6 (term with intercept) or
/// |min| + |max| <= 1e-6 (term without; reghdfe sums `abs(colminmax())`, not sum|x| as the plan says).
pub(crate) fn redundant_slope_levels(codes: &[u32], g: usize, x: &[f64], intercept: bool) -> u64 {
    let (sd, all_finite) = stdev_and_finite(x);
    if all_finite && sd > 0.0 && sd.is_finite() {
        let mut neg_lo_hi = vec![[f64::NEG_INFINITY, f64::NEG_INFINITY]; g];
        #[cfg(target_arch = "x86_64")]
        let used_avx2 = if crate::par::has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 support; `all_finite` guarantees all `x` values are non-NaN.
            unsafe { redundant_slope_minmax_avx2(codes, x, &mut neg_lo_hi) };
            true
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let used_avx2 = false;
        if !used_avx2 {
            for (&c, &v) in codes.iter().zip(x) {
                let slot = &mut neg_lo_hi[c as usize];
                let nv = -v;
                if nv > slot[0] {
                    slot[0] = nv;
                }
                if v > slot[1] {
                    slot[1] = v;
                }
            }
        }
        let inv_sd = 1.0 / sd;
        neg_lo_hi
            .iter()
            .filter(|&&[nl, h]| {
                let (l, h) = ((-nl) * inv_sd, h * inv_sd);
                if intercept { h - l <= 1e-6 } else { l.abs() + h.abs() <= 1e-6 }
            })
            .count() as u64
    } else {
        let mut lo = vec![f64::INFINITY; g];
        let mut hi = vec![f64::NEG_INFINITY; g];
        if sd > 0.0 && sd.is_finite() {
            for (&c, &v) in codes.iter().zip(x) {
                let c = c as usize;
                lo[c] = lo[c].min(v);
                hi[c] = hi[c].max(v);
            }
            lo.iter()
                .zip(&hi)
                .filter(|&(l, h)| {
                    let (l, h) = (*l / sd, *h / sd);
                    if intercept { h - l <= 1e-6 } else { l.abs() + h.abs() <= 1e-6 }
                })
                .count() as u64
        } else {
            for (&c, &v) in codes.iter().zip(x) {
                let v = v / sd;
                let c = c as usize;
                lo[c] = lo[c].min(v);
                hi[c] = hi[c].max(v);
            }
            lo.iter()
                .zip(&hi)
                .filter(|(l, h)| if intercept { *h - *l <= 1e-6 } else { l.abs() + h.abs() <= 1e-6 })
                .count() as u64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    /// Components by plain search from every first-term level in ascending order.
    fn reference_groups(a: &[u32], ga: usize, b: &[u32], gb: usize) -> (u64, Vec<u32>) {
        let mut of_a = vec![Vec::new(); ga];
        let mut of_b = vec![Vec::new(); gb];
        for (&x, &y) in a.iter().zip(b) {
            of_a[x as usize].push(y);
            of_b[y as usize].push(x);
        }
        let mut id = vec![0u32; ga];
        let mut seen_b = vec![false; gb];
        let mut next = 0;
        for l in 0..ga {
            if id[l] != 0 {
                continue;
            }
            next += 1;
            id[l] = next;
            let mut stack = vec![l as u32];
            while let Some(x) = stack.pop() {
                for &y in &of_a[x as usize] {
                    if !std::mem::replace(&mut seen_b[y as usize], true) {
                        for &x2 in &of_b[y as usize] {
                            if id[x2 as usize] == 0 {
                                id[x2 as usize] = next;
                                stack.push(x2);
                            }
                        }
                    }
                }
            }
        }
        (u64::from(next), a.iter().map(|&x| id[x as usize]).collect())
    }

    /// Sparse graphs with many components (and levels without observations), below and above
    /// one chunk, on 1 and 4 threads.
    #[test]
    fn mobility_groups_are_the_components_in_order_of_their_first_level() {
        let mut rng = SplitMix64::new(11);
        for (n, ga, gb) in [(50, 40, 30), (3 * CHUNK + 17, 40_000, 9_000), (2 * CHUNK, 7, 5), (2 * CHUNK + 1, 60_000, 60_000)] {
            let a: Vec<u32> = (0..n).map(|_| (rng.next_u64() % ga as u64) as u32).collect();
            // Mostly within a band around the first-term level, so several components survive.
            let b: Vec<u32> = a.iter().map(|&x| ((u64::from(x) * gb as u64 / ga as u64 + rng.next_u64() % 2) % gb as u64) as u32).collect();
            let (count, groups) = reference_groups(&a, ga, &b, gb);
            // Levels of the first term without observations are components of their own.
            assert!(count > 1 || ga <= 7, "one component: n {n}");
            for threads in [1, 4] {
                with_pool(threads, |pool| {
                    assert_eq!(mobility_groups(&a, ga, &b, gb, true, pool), (count, Some(groups.clone())), "n {n}, {threads} threads");
                    assert_eq!(mobility_groups(&a, ga, &b, gb, false, pool), (count, None), "n {n}, {threads} threads");
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn mobility_groups_compact_matches_reference() {
        let mut rng = SplitMix64::new(99);
        for (n, ga, gb, comps) in [
            (200, 30, 8, 3),
            (3 * CHUNK + 19, 12_000, 12, 1),
            (3 * CHUNK + 23, 12_000, 900, 4),
            (3 * CHUNK + 31, 45, 50_000, 2),
        ] {
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            for c in 0..comps {
                let a0 = c * ga / comps;
                let a1 = ((c + 1) * ga / comps).max(a0 + 1);
                let b0 = c * gb / comps;
                let b1 = ((c + 1) * gb / comps).max(b0 + 1);
                for l in a0..a1 {
                    a.push(l as u32);
                    b.push((b0 + (rng.next_u64() as usize) % (b1 - b0)) as u32);
                }
                for l in b0..b1 {
                    a.push((a0 + (rng.next_u64() as usize) % (a1 - a0)) as u32);
                    b.push(l as u32);
                }
            }
            while a.len() < n {
                let c = (rng.next_u64() as usize) % comps;
                let a0 = c * ga / comps;
                let a1 = ((c + 1) * ga / comps).max(a0 + 1);
                let b0 = c * gb / comps;
                let b1 = ((c + 1) * gb / comps).max(b0 + 1);
                a.push((a0 + (rng.next_u64() as usize) % (a1 - a0)) as u32);
                b.push((b0 + (rng.next_u64() as usize) % (b1 - b0)) as u32);
            }
            let (expected, _) = reference_groups(&a, ga, &b, gb);
            for threads in [1, 4] {
                with_pool(threads, |pool| {
                    assert_eq!(mobility_groups_inner(&a, ga, &b, gb, false, true, pool), (expected, None), "compact n {n}, {threads}t");
                    assert_eq!(mobility_groups_inner(&b, gb, &a, ga, false, true, pool), (expected, None), "compact swapped n {n}, {threads}t");
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn nesting_does_not_depend_on_the_threads() {
        let n = 3 * CHUNK + 5;
        let codes: Vec<u32> = (0..n).map(|i| (i % 5000) as u32).collect();
        let nested: Vec<u32> = codes.iter().map(|c| c / 7).collect();
        let mut broken = nested.clone();
        broken[n - 3] += 1;
        with_pool(4, |pool| {
            assert!(nested_within_in(&codes, 5000, &nested, pool));
            assert!(!nested_within_in(&codes, 5000, &broken, pool));
        })
        .unwrap();
        assert!(nested_within(&codes, 5000, &nested) && !nested_within(&codes, 5000, &broken));
    }

    #[test]
    fn compact_mobility_matches_across_components_and_interleaving() {
        let mut rng = SplitMix64::new(0x9e37_79b9_7f4a_7c15);
        for &(ga, gb, comps) in &[
            (25_000usize, 500usize, 1usize),
            (25_000usize, 500usize, 7usize),
            (30_000usize, 5_000usize, 11usize),
            (80_000usize, 4_000usize, 19usize),
        ] {
            let n = (2 * CHUNK + 137).max(ga + gb + 4096);
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            // Seed every level on both sides within its assigned component so `compact = true` holds strictly.
            for c in 0..comps {
                let a0 = c * ga / comps;
                let a1 = ((c + 1) * ga / comps).max(a0 + 1);
                let b0 = c * gb / comps;
                let b1 = ((c + 1) * gb / comps).max(b0 + 1);
                for l in a0..a1 {
                    a.push(l as u32);
                    b.push((b0 + (rng.next_u64() as usize) % (b1 - b0)) as u32);
                }
                for l in b0..b1 {
                    a.push((a0 + (rng.next_u64() as usize) % (a1 - a0)) as u32);
                    b.push(l as u32);
                }
            }
            // Mix repeated-x runs and interleaved random-component rows up to `n`.
            let mut step = 0usize;
            while a.len() < n {
                let c = step % comps;
                let a0 = c * ga / comps;
                let a1 = ((c + 1) * ga / comps).max(a0 + 1);
                let b0 = c * gb / comps;
                let b1 = ((c + 1) * gb / comps).max(b0 + 1);
                let ax = (a0 + (rng.next_u64() as usize) % (a1 - a0)) as u32;
                let run_len = if step % 3 == 0 { (n - a.len()).min(4) } else { 1 };
                for _ in 0..run_len {
                    a.push(ax);
                    b.push((b0 + (rng.next_u64() as usize) % (b1 - b0)) as u32);
                }
                step += 1;
            }
            for threads in [1, 4] {
                with_pool(threads, |pool| {
                    let expected = mobility_groups_inner(&a, ga, &b, gb, false, false, pool);
                    assert_eq!(mobility_groups_inner(&a, ga, &b, gb, false, true, pool), expected);
                    assert_eq!(mobility_groups_inner(&b, gb, &a, ga, false, true, pool), expected);
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn mobility_groups_big_sorted_matches_unsorted_and_determinism() {
        let mut rng = SplitMix64::new(0xDEAD_BEEF_1234_5678);
        for &(n, ga, gb, giant) in &[(1_500usize, 400usize, 40usize, false), (200_000, 20_000, 600, false), (150_000, 12_000, 250, true)] {
            let mut a = Vec::with_capacity(n);
            let mut b = Vec::with_capacity(n);
            if giant {
                // Single run straddling chunk boundary CHUNK=65536 plus normal ascending runs.
                for _ in 0..90_000 {
                    a.push(0u32);
                    b.push((rng.next_u64() % 50) as u32);
                }
                for i in 90_000..n {
                    let g = 1 + ((i - 90_000) / 5);
                    a.push(g.min(ga - 1) as u32);
                    b.push((50 + (rng.next_u64() as usize) % (gb - 50)) as u32);
                }
            } else {
                let comps = 7usize;
                for l in 0..ga {
                    let c = (l * comps) / ga;
                    let b0 = c * gb / comps;
                    let b1 = ((c + 1) * gb / comps).max(b0 + 1);
                    let reps = if l == 0 && n > ga { n - ga + 1 } else { 1 };
                    for _ in 0..reps {
                        if a.len() < n {
                            a.push(l as u32);
                            b.push((b0 + (rng.next_u64() as usize) % (b1 - b0)) as u32);
                        }
                    }
                }
            }
            let n_act = a.len();
            // Ensure b covers 0..gb densely on prefix/rows for compact=true.
            let mut seen_b = vec![false; gb];
            for &v in &b {
                seen_b[v as usize] = true;
            }
            if !seen_b.iter().all(|&s| s) {
                for (i, miss) in (0..gb).filter(|&k| !seen_b[k]).enumerate() {
                    b[n_act - 1 - i] = miss as u32;
                }
            }
            let want = with_pool(1, |pool| mobility_groups_inner_sorted(&a, ga, &b, gb, false, false, false, false, pool)).unwrap();
            for threads in [1usize, 4] {
                with_pool(threads, |pool| {
                    assert_eq!(mobility_groups_inner_sorted(&a, ga, &b, gb, false, true, false, false, pool), want);
                    assert_eq!(mobility_groups_inner_sorted(&a, ga, &b, gb, false, true, true, false, pool), want);
                    assert_eq!(mobility_groups_inner_sorted(&b, gb, &a, ga, false, true, false, true, pool), want);
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn probe_small_connected_unsorted_connected_and_disconnected() {
        let n = 80_000usize; // > CHUNK=65536 so both serial and parallel paths exercise `probe_small_connected`.
        let ga = 10_000usize;
        let gb = 12usize;
        // 1. Connected unsorted (a, b): adjacent rows vary in `a`, avoiding `x == prev_x` runs.
        let mut a_conn = Vec::with_capacity(n);
        let mut b_conn = Vec::with_capacity(n);
        for i in 0..n {
            let x = ((i * 7919) % ga) as u32;
            let y = ((x as usize + i / ga) % gb) as u32;
            a_conn.push(x);
            b_conn.push(y);
        }
        // 2. Strictly 3 disconnected components with unsorted `a`.
        let mut a_disc = Vec::with_capacity(n);
        let mut b_disc = Vec::with_capacity(n);
        for i in 0..n {
            let comp = i % 3;
            let x = (comp * (ga / 3) + ((i * 101) % (ga / 3))) as u32;
            let y = (comp * 4 + ((i * 3 + x as usize) % 4)) as u32;
            a_disc.push(x.min((ga - 1) as u32));
            b_disc.push(y);
        }
        for threads in [1usize, 4] {
            with_pool(threads, |pool| {
                let (c1, _) = mobility_groups_inner_sorted(&a_conn, ga, &b_conn, gb, false, true, false, false, pool);
                assert_eq!(c1, 1);
                let (c3, _) = mobility_groups_inner_sorted(&a_disc, ga, &b_disc, gb, false, true, false, false, pool);
                assert_eq!(c3, 3);
            })
            .unwrap();
        }
    }

    #[test]
    fn parallel_pairwise_dof_matches_serial() {
        let mut rng = crate::rng::SplitMix64::new(350);
        let n = 40_000usize;
        let term = |codes: Vec<u32>, g: usize| Term { factors: vec![0], codes: codes.into(), g, intercept: true, slopes: vec![], slope_vars: vec![], save: false };
        let t0 = term((0..n).map(|_| (rng.next_u64() % 200) as u32).collect(), 200);
        let t1 = term((0..n).map(|_| (rng.next_u64() % 150) as u32).collect(), 150);
        let t2 = term((0..n).map(|_| (rng.next_u64() % 80) as u32).collect(), 80);
        let t3 = term((0..n).map(|_| (rng.next_u64() % 25) as u32).collect(), 25);
        let terms = vec![t0, t1, t2, t3];
        let opts = DofOptions::default();
        let d1 = crate::par::with_pool(1, |pool| estimate_dof(&terms, &[], n, &opts, false, false, pool)).unwrap();
        let d4 = crate::par::with_pool(4, |pool| estimate_dof(&terms, &[], n, &opts, false, false, pool)).unwrap();
        assert_eq!(d1, d4);
    }

    fn reference_estimate_dof(terms: &[Term], opts: &DofOptions, pool: &Pool) -> Dof {
        let mut slots: Vec<DofSlot> = terms.iter().map(|t| DofSlot { k: t.g as u64, m: 0, exact: false, nested: false }).collect();
        if terms.len() > 1 {
            for slot in slots.iter_mut().skip(1) {
                slot.m = 1;
            }
        }
        if !slots.is_empty() {
            slots[0].exact = true;
        }
        for a in 0..terms.len() {
            for b in a + 1..terms.len() {
                if !opts.pairwise && (a > 0 || b > 1) {
                    continue;
                }
                let (m, _) = mobility_groups_inner_sorted(&terms[a].codes, terms[a].g, &terms[b].codes, terms[b].g, false, true, false, false, pool);
                slots[b].m = slots[b].m.max(m);
                if a == 0 && b == 1 {
                    slots[b].exact = true;
                }
            }
        }
        let df_a_initial: u64 = slots.iter().map(|s| s.k).sum();
        let df_a_redundant: u64 = slots.iter().map(|s| s.m).sum();
        Dof { slots, df_a: df_a_initial - df_a_redundant, df_a_initial, df_a_redundant, df_a_nested: 0, groupvar: None }
    }

    #[test]
    fn estimate_dof_early_exit_matches_exact_multi_component() {
        let mut rng = crate::rng::SplitMix64::new(0x51a7_c0de_u64);
        let term = |codes: Vec<u32>, g: usize| Term { factors: vec![0], codes: codes.into(), g, intercept: true, slopes: vec![], slope_vars: vec![], save: false };
        let opts = DofOptions::default();

        for &target_m in &[1usize, 2, 8, 50] {
            for &n in &[20_000usize, 150_000] {
                let g0 = 4_000usize;
                let g1 = 1_200usize;
                let g2 = 10usize;
                let g3 = 400usize;
                let mut c0 = Vec::with_capacity(n);
                let mut c1 = Vec::with_capacity(n);
                let mut c2 = Vec::with_capacity(n);
                let mut c3 = Vec::with_capacity(n);
                // Seed every level in compact range and maintain `target_m` disconnected components in (t0, t1),
                // `min(target_m, g2)` or 2 components in (t0, t2) and `target_m` / fewer in (t0, t3)/(t1, t3).
                let c_12 = target_m.min(g2);
                let c_03 = (target_m / 2).max(1).min(g3);
                for i in 0..n {
                    let comp = i % target_m;
                    let a0 = (comp * g0) / target_m;
                    let a1 = ((comp + 1) * g0) / target_m;
                    let v0 = if i < g0 { i } else { a0 + ((rng.next_u64() as usize) % (a1 - a0).max(1)) };
                    let my_comp = ((v0 * target_m) / g0).min(target_m - 1);
                    let b0 = (my_comp * g1) / target_m;
                    let b1 = ((my_comp + 1) * g1) / target_m;
                    let v1 = if i >= g0 && i < g0 + g1 {
                        i - g0
                    } else {
                        let k1 = ((i % g1) * target_m) / g1;
                        let r0 = (k1 * g0) / target_m;
                        let r1 = ((k1 + 1) * g0) / target_m;
                        let _ = (r0, r1);
                        b0 + ((rng.next_u64() as usize) % (b1 - b0).max(1))
                    };
                    let v2 = if i < g2 { i } else { (my_comp % c_12) * (g2 / c_12) + ((rng.next_u64() as usize) % (g2 / c_12).max(1)) }.min(g2 - 1);
                    let v3 = if i < g3 { i } else { (my_comp % c_03) * (g3 / c_03) + ((rng.next_u64() as usize) % (g3 / c_03).max(1)) }.min(g3 - 1);
                    c0.push(v0 as u32);
                    c1.push(v1 as u32);
                    c2.push(v2 as u32);
                    c3.push(v3 as u32);
                }
                // Force every level of t1 into the matching comp of t0 cleanly
                for l in 0..g1 {
                    let my_comp = (l * target_m) / g1;
                    let a0 = (my_comp * g0) / target_m;
                    let b0 = (my_comp * g1) / target_m;
                    let _ = b0;
                    c0[l] = a0 as u32;
                    c1[l] = l as u32;
                }
                for l in 0..g0 {
                    let my_comp = (l * target_m) / g0;
                    let b0 = (my_comp * g1) / target_m;
                    c0[g1 + l] = l as u32;
                    c1[g1 + l] = b0 as u32;
                    c2[g1 + l] = (my_comp % c_12) as u32;
                    c3[g1 + l] = (my_comp % c_03) as u32;
                }
                for l in 0..g2 {
                    let my_comp = l % c_12;
                    let a0 = (my_comp * g0) / target_m;
                    let b0 = (my_comp * g1) / target_m;
                    let idx = g1 + g0 + l;
                    c0[idx] = a0 as u32;
                    c1[idx] = b0 as u32;
                    c2[idx] = l as u32;
                    c3[idx] = (my_comp % c_03) as u32;
                }
                for l in 0..g3 {
                    let my_comp = l % c_03;
                    let a0 = (my_comp * g0) / target_m;
                    let b0 = (my_comp * g1) / target_m;
                    let idx = g1 + g0 + g2 + l;
                    c0[idx] = a0 as u32;
                    c1[idx] = b0 as u32;
                    c2[idx] = (my_comp % c_12) as u32;
                    c3[idx] = l as u32;
                }
                let terms3 = vec![term(c0.clone(), g0), term(c1.clone(), g1), term(c2.clone(), g2)];
                let terms4 = vec![term(c0, g0), term(c1, g1), term(c2, g2), term(c3, g3)];
                let expected3 = with_pool(1, |pool| reference_estimate_dof(&terms3, &opts, pool)).unwrap();
                let expected4 = with_pool(1, |pool| reference_estimate_dof(&terms4, &opts, pool)).unwrap();
                for threads in [1, 4] {
                    with_pool(threads, |pool| {
                        assert_eq!(estimate_dof(&terms3, &[], n, &opts, false, false, pool), expected3, "3fe m={target_m} n={n} t={threads}");
                        assert_eq!(estimate_dof(&terms4, &[], n, &opts, false, false, pool), expected4, "4fe m={target_m} n={n} t={threads}");
                    })
                    .unwrap();
                }
            }
        }
    }
}
