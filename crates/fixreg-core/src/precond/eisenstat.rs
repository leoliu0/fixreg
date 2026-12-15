//! Unit-scaled Multi-Color Eisenstat SSOR preconditioned conjugate gradient and depth-3
//! graph expander detector.
//!
//! When an absorbed graph is an expander (AKM labor networks, AKM+occupation bipartite-like graphs),
//! sparse Cholesky suffers severe fill-in (millions of entries in the Schur complement) and
//! approximate Cholesky spends high setup cost per solve, while diagonally unit-scaled
//! multi-color Eisenstat SSOR-CG:
//!
//! - requires zero factorization cost (`U_bar` and `L_bar` are the unit-scaled upper and lower
//!   triangles of `S` reordered by graph coloring),
//! - splits backward/forward triangular sweeps into independent color levels executed in parallel
//!   with gather-only CSR kernels (`u_*` and `l_*`) and zero barriers across small tail colors,
//! - fuses up to `W = 4` RHS columns per sweep with contiguous per-vertex lane layout (`nk x W`),
//! - matches `cg::pcg`'s Hestenes-Stiefel sliding-window stopping rule, and
//! - reduces per-subchunk (`MC_CHUNK = 2048`) partial sums in fixed index order, guaranteeing
//!   exact bitwise invariance across thread counts.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use rayon::prelude::*;

use crate::api::Ctx;
use crate::cg::WINDOW;
use crate::error::RfError;
use crate::operator::Csr;
use crate::par::{Pool, has_avx2_fma};
use crate::structure::Structure;

/// Wave size between interrupt checks in [`EisenstatSsor::solve_columns`].
const WAVE: usize = 64;
/// Stall check iteration when `allow_stall_abort` is set (mirrors 40-iter single-large-block cap).
const STALL_FROM: usize = 30;
const STALL_AT: usize = 40;
/// Cap on distinct visited vertices per BFS seed in [`is_expander`].
const EXPANDER_BFS_CAP: usize = 600;
/// Median-of-8 distinct depth-2+3 neighborhood size above which a graph is classified as an expander.
const EXPANDER_THRESHOLD: usize = 250;
/// Fixed vector chunk size in PCG dot/update passes (thread-count deterministic).
const VEC_CHUNK: usize = 2048;
/// Padded reduction stride (64 bytes = 1 cache line) preventing false sharing across threads (`W <= 4 <= 8`).
const REDUCE_STRIDE: usize = 8;

#[inline(always)]
fn thread_slice(start: usize, end: usize, tid: usize, nt: usize) -> std::ops::Range<usize> {
    let count = end - start;
    (start + (tid * count) / nt)..(start + ((tid + 1) * count) / nt)
}

/// Detects whether a symmetric block Laplacian/adjacency CSR graph is an expander with rapid
/// multi-hop expansion (as opposed to low-dimensional bands, grids, or meshes even with sparse
/// global hubs, where nested dissection / AMD yields low fill-in).
pub fn is_expander(csr: &Csr) -> bool {
    let n = csr.n;
    if n < 2_000 {
        return false;
    }
    let avg_deg = csr.val.len().saturating_sub(n) as f64 / n as f64;
    if avg_deg < 3.0 {
        return false;
    }
    let max_deg = (n / 20).max(200);
    let deg_lo = avg_deg.floor().max(2.0) as usize;
    let deg_hi = (3.0 * avg_deg).max(12.0) as usize;

    let deg_of = |v: usize| -> usize { (csr.ptr[v + 1] - csr.ptr[v]).saturating_sub(1) as usize };

    let mut cands: Vec<usize> = (0..n)
        .filter(|&v| {
            let d = deg_of(v);
            d >= deg_lo && d <= deg_hi
        })
        .collect();
    if cands.len() < 8 {
        cands = (0..n).collect();
    }
    let nc = cands.len();
    let seeds: [usize; 8] = std::array::from_fn(|i| cands[(2 * i + 1) * nc / 16]);

    let mut stamp = vec![0u32; n];
    let mut cur_stamp = 1u32;
    let mut frontier1 = Vec::with_capacity(64);
    let mut frontier2 = Vec::with_capacity(256);
    let mut b23_counts = [0usize; 8];

    for (si, &seed) in seeds.iter().enumerate() {
        cur_stamp += 1;
        stamp[seed] = cur_stamp;
        let mut total_vis = 1usize;
        frontier1.clear();
        frontier2.clear();

        for &nb in &csr.col[csr.ptr[seed] as usize..csr.ptr[seed + 1] as usize] {
            let u = nb as usize;
            if stamp[u] != cur_stamp && deg_of(u) <= max_deg {
                stamp[u] = cur_stamp;
                total_vis += 1;
                frontier1.push(u);
                if total_vis >= EXPANDER_BFS_CAP {
                    break;
                }
            }
        }
        if total_vis < EXPANDER_BFS_CAP {
            'hop2: for &u in &frontier1 {
                for &nb in &csr.col[csr.ptr[u] as usize..csr.ptr[u + 1] as usize] {
                    let v = nb as usize;
                    if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                        stamp[v] = cur_stamp;
                        total_vis += 1;
                        frontier2.push(v);
                        if total_vis >= EXPANDER_BFS_CAP {
                            break 'hop2;
                        }
                    }
                }
            }
        }
        if total_vis < EXPANDER_BFS_CAP {
            'hop3: for &u in &frontier2 {
                for &nb in &csr.col[csr.ptr[u] as usize..csr.ptr[u + 1] as usize] {
                    let v = nb as usize;
                    if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                        stamp[v] = cur_stamp;
                        total_vis += 1;
                        if total_vis >= EXPANDER_BFS_CAP {
                            break 'hop3;
                        }
                    }
                }
            }
        }
        b23_counts[si] = total_vis.saturating_sub(1 + frontier1.len());
    }

    b23_counts.sort_unstable();
    let mid_b23 = (b23_counts[3] + b23_counts[4]) / 2;
    mid_b23 >= EXPANDER_THRESHOLD
}

/// Strictly-upper variant of [`is_expander`] (takes strictly upper CSR `u_col[e] > row`) so the
/// expander test runs without materializing the symmetric full CSR first.
pub fn is_expander_upper(u_ptr: &[u32], u_col: &[u32]) -> bool {
    is_expander_upper_with_adj(u_ptr, u_col).0
}

/// Like [`is_expander_upper`], also returning full vertex degrees `(u_deg + l_deg)` when classified
/// as an expander so callers can seed [`EisenstatSsor::from_joint_large_upper_with_deg`] without a
/// duplicate degree-counting pass.
pub fn is_expander_upper_with_deg(u_ptr: &[u32], u_col: &[u32]) -> (bool, Option<Vec<u32>>) {
    match is_expander_upper_with_adj(u_ptr, u_col) {
        (true, Some((deg, _l_ptr, l_col))) => {
            crate::par::recycle_u32(l_col);
            (true, Some(deg))
        }
        _ => (false, None),
    }
}

/// Builds total vertex degrees `deg`, strictly lower CSR adjacency `(l_ptr, l_col)`, and the
/// matching upper CSR edge indices `l_pos` (indexing into `u_col` / `u_val`) so symmetric
/// lookups during 2-core peeling take O(1) time.
fn build_upper_adj_inner(u_ptr: &[u32], u_col: &[u32], want_pos: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = u_ptr.len().saturating_sub(1);
    if n == 0 {
        return (Vec::new(), vec![0u32], Vec::new(), Vec::new());
    }
    let m_u = u_ptr[n] as usize;
    assert!(u_ptr.len() > n && u_col.len() >= m_u);
    assert!(u_ptr[..=n].windows(2).all(|w| w[0] <= w[1]));
    let mut deg = vec![0u32; n];
    let pf = n > 131_072;
    let deg_p = deg.as_mut_ptr();
    let uc_p = u_col.as_ptr();
    for e in 0..m_u {
        // SAFETY: `e < m_u <= u_col.len()`.
        let cu = unsafe { *uc_p.add(e) } as usize;
        assert!(cu < n);
        #[cfg(target_arch = "x86_64")]
        if pf && e + 4 < m_u {
            // SAFETY: `e + 4 < m_u <= u_col.len()`, and `nc < n == deg.len()` is checked below.
            unsafe {
                let nc = *uc_p.add(e + 4) as usize;
                if nc < n {
                    std::arch::x86_64::_mm_prefetch(deg_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                }
            }
        }
        // SAFETY: `cu < n == deg.len()` was asserted above.
        unsafe { *deg_p.add(cu) += 1 };
    }
    let mut l_ptr = Vec::with_capacity(n + 1);
    l_ptr.push(0u32);
    let mut tot = 0u32;
    for v in 0..n {
        tot += deg[v];
        l_ptr.push(tot);
        deg[v] += u_ptr[v + 1] - u_ptr[v];
    }
    assert_eq!(tot as usize, m_u);
    let mut l_cur = take_copy_u32_local(&l_ptr[..n]);
    let mut l_col_u = crate::par::take_u32_uninit(tot as usize)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tot as usize]);
    let mut l_pos_u = if want_pos {
        crate::par::take_u32_uninit(tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tot as usize])
    } else {
        Vec::new()
    };
    let l_cur_p = l_cur.as_mut_ptr();
    let l_col_p = l_col_u.as_mut_ptr().cast::<u32>();
    let l_pos_p = if want_pos { l_pos_u.as_mut_ptr().cast::<u32>() } else { std::ptr::null_mut() };
    // SAFETY: `u_ptr[..=n]` monotonic, every `u_col[e] < n == deg.len()` was asserted in Phase 1 counting,
    // and `l_cur` partitions `0..tot` identically to `m_u`.
    unsafe {
        for i in 0..n {
            let p0 = *u_ptr.get_unchecked(i) as usize;
            let p1 = *u_ptr.get_unchecked(i + 1) as usize;
            let i_u = i as u32;
            if want_pos {
                for e in p0..p1 {
                    #[cfg(target_arch = "x86_64")]
                    if pf && e + 4 < p1 {
                        let nc = *uc_p.add(e + 4) as usize;
                        std::arch::x86_64::_mm_prefetch(l_cur_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                    let cu = *uc_p.add(e) as usize;
                    let cp = l_cur_p.add(cu);
                    let pos = *cp as usize;
                    *cp = (pos + 1) as u32;
                    *l_col_p.add(pos) = i_u;
                    *l_pos_p.add(pos) = e as u32;
                }
            } else {
                for e in p0..p1 {
                    #[cfg(target_arch = "x86_64")]
                    if pf && e + 4 < p1 {
                        let nc = *uc_p.add(e + 4) as usize;
                        std::arch::x86_64::_mm_prefetch(l_cur_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                    let cu = *uc_p.add(e) as usize;
                    let cp = l_cur_p.add(cu);
                    let pos = *cp as usize;
                    *cp = (pos + 1) as u32;
                    *l_col_p.add(pos) = i_u;
                }
            }
        }
    }
    crate::par::recycle_u32(l_cur);
    // SAFETY: every slot of `0..tot` was initialized above.
    let l_col = unsafe { crate::par::assume_init(l_col_u) };
    let l_pos = if want_pos { unsafe { crate::par::assume_init(l_pos_u) } } else { Vec::new() };
    (deg, l_ptr, l_col, l_pos)
}

/// Like [`is_expander_upper_with_deg`], also returning the transient strictly-lower adjacency
/// `(l_ptr, l_col)` built during BFS so downstream DAG coloring and 2-core peeling avoid a
/// second transpose pass over `u_ptr`/`u_col`.
/// Builds total vertex degrees `deg` and the strictly lower CSR adjacency `(l_ptr, l_col)`
/// corresponding to a strictly upper CSR pattern `(u_ptr, u_col)`.
pub fn build_upper_adj(u_ptr: &[u32], u_col: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (deg, l_ptr, l_col, _) = build_upper_adj_inner(u_ptr, u_col, false);
    (deg, l_ptr, l_col)
}

pub(crate) fn build_upper_adj_with_pos(u_ptr: &[u32], u_col: &[u32]) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    build_upper_adj_inner(u_ptr, u_col, true)
}

fn build_upper_adj_par_inner(u_ptr: &[u32], u_col: &[u32], pool: &Pool, want_pos: bool) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let n = u_ptr.len().saturating_sub(1);
    let m_u = if n == 0 { 0 } else { u_ptr[n] as usize };
    if m_u < 65_536 || n > 262_144 || pool.threads() <= 1 {
        return build_upper_adj_inner(u_ptr, u_col, want_pos);
    }
    let max_nt = if m_u < 100_000 {
        4
    } else if m_u < 300_000 {
        8
    } else {
        12
    };
    let nt_b = max_nt.min(n.div_ceil(1024).max(1));
    let mut vb = Vec::with_capacity(nt_b + 1);
    vb.push(0usize);
    for t in 1..nt_b {
        let target = (t * m_u) / nt_b;
        vb.push(u_ptr[..n].partition_point(|&p| (p as usize) < target).min(n));
    }
    vb.push(n);
    let n_parts = vb.len() - 1;
    let mut l_degs: Vec<Vec<u32>> = crate::par::par_map_strided(pool, n_parts, |t| {
        let mut l_d = take_zeroed_u32_local(n);
        let e0 = u_ptr[vb[t]] as usize;
        let e1 = u_ptr[vb[t + 1]] as usize;
        for &c in &u_col[e0..e1] {
            l_d[c as usize] += 1;
        }
        l_d
    });
    let (l_ptr, tot) = prefix_sum_parts(&mut l_degs, n, pool);
    debug_assert_eq!(tot as usize, m_u);
    let mut deg = Vec::with_capacity(n);
    for v in 0..n {
        deg.push((l_ptr[v + 1] - l_ptr[v]) + (u_ptr[v + 1] - u_ptr[v]));
    }
    let mut l_col_u = crate::par::take_u32_uninit(tot as usize)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tot as usize]);
    let mut l_pos_u = if want_pos {
        crate::par::take_u32_uninit(tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tot as usize])
    } else {
        Vec::new()
    };
    let l_col_p = SyncMutU32Ptr(l_col_u.as_mut_ptr().cast::<u32>());
    let l_pos_p = SyncMutU32Ptr(if want_pos { l_pos_u.as_mut_ptr().cast::<u32>() } else { std::ptr::null_mut() });
    let cur_ptrs: Vec<SyncMutU32Ptr> = l_degs.iter_mut().map(|v| SyncMutU32Ptr(v.as_mut_ptr())).collect();
    crate::par::par_for_strided(pool, n_parts, |t| {
        let _ = (&l_col_p, &l_pos_p, &cur_ptrs);
        let l_cur_p = cur_ptrs[t].0;
        for i in vb[t]..vb[t + 1] {
            let p0 = u_ptr[i] as usize;
            let p1 = u_ptr[i + 1] as usize;
            let i_u = i as u32;
            if want_pos {
                for e in p0..p1 {
                    let cu = u_col[e] as usize;
                    // SAFETY: `cu < n`, `l_cur_p` belongs exclusively to partition `t`, and `pos` is disjoint in `0..tot`.
                    unsafe {
                        let pos = *l_cur_p.add(cu) as usize;
                        *l_cur_p.add(cu) = (pos + 1) as u32;
                        *l_col_p.0.add(pos) = i_u;
                        *l_pos_p.0.add(pos) = e as u32;
                    }
                }
            } else {
                for &c in &u_col[p0..p1] {
                    let cu = c as usize;
                    // SAFETY: `cu < n`, `l_cur_p` belongs exclusively to partition `t`, and `pos` is disjoint in `0..tot`.
                    unsafe {
                        let pos = *l_cur_p.add(cu) as usize;
                        *l_cur_p.add(cu) = (pos + 1) as u32;
                        *l_col_p.0.add(pos) = i_u;
                    }
                }
            }
        }
    });
    for p in l_degs {
        crate::par::recycle_u32(p);
    }
    // SAFETY: every slot of `0..tot` was initialized across the `n_parts` disjoint partitions.
    let l_col = unsafe { crate::par::assume_init(l_col_u) };
    let l_pos = if want_pos { unsafe { crate::par::assume_init(l_pos_u) } } else { Vec::new() };
    (deg, l_ptr, l_col, l_pos)
}

/// Parallel variant of [`build_upper_adj`], bit-identical to serial `build_upper_adj`.
pub fn build_upper_adj_par(u_ptr: &[u32], u_col: &[u32], pool: &Pool) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let (deg, l_ptr, l_col, _) = build_upper_adj_par_inner(u_ptr, u_col, pool, false);
    (deg, l_ptr, l_col)
}

pub(crate) fn build_upper_adj_with_pos_par(u_ptr: &[u32], u_col: &[u32], pool: &Pool) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    build_upper_adj_par_inner(u_ptr, u_col, pool, true)
}

pub fn is_expander_upper_with_adj(u_ptr: &[u32], u_col: &[u32]) -> (bool, Option<(Vec<u32>, Vec<u32>, Vec<u32>)>) {
    match is_expander_upper_with_adj_impl(u_ptr, u_col, None, false) {
        (true, Some((d, lp, lc, _))) => (true, Some((d, lp, lc))),
        _ => (false, None),
    }
}

/// Parallel variant of [`is_expander_upper_with_adj`] using [`build_upper_adj_par`].
pub fn is_expander_upper_with_adj_par(u_ptr: &[u32], u_col: &[u32], pool: &Pool) -> (bool, Option<(Vec<u32>, Vec<u32>, Vec<u32>)>) {
    match is_expander_upper_with_adj_impl(u_ptr, u_col, Some(pool), false) {
        (true, Some((d, lp, lc, _))) => (true, Some((d, lp, lc))),
        _ => (false, None),
    }
}

pub(crate) fn is_expander_upper_with_adj_pos_par(
    u_ptr: &[u32],
    u_col: &[u32],
    pool: &Pool,
) -> (bool, Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)>) {
    is_expander_upper_with_adj_impl(u_ptr, u_col, Some(pool), true)
}

fn is_expander_upper_with_adj_impl(
    u_ptr: &[u32],
    u_col: &[u32],
    pool_opt: Option<&Pool>,
    want_pos: bool,
) -> (bool, Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)>) {
    let n = u_ptr.len().saturating_sub(1);
    if n < 2_000 {
        return (false, None);
    }
    let avg_deg = (2 * u_col.len()) as f64 / n as f64;
    if avg_deg < 3.0 {
        return (false, None);
    }
    let max_deg = (n / 20).max(200);
    let deg_lo = avg_deg.floor().max(2.0) as usize;
    let deg_hi = (3.0 * avg_deg).max(12.0) as usize;

    let (deg, l_ptr, l_col, l_pos) = match pool_opt {
        Some(pool) => build_upper_adj_par_inner(u_ptr, u_col, pool, want_pos),
        None => build_upper_adj_inner(u_ptr, u_col, want_pos),
    };

    let deg_of = |v: usize| -> usize { deg[v] as usize };

    let mut cands: Vec<usize> = (0..n)
        .filter(|&v| {
            let d = deg_of(v);
            d >= deg_lo && d <= deg_hi
        })
        .collect();
    if cands.len() < 8 {
        cands = (0..n).collect();
    }
    let nc = cands.len();
    let seeds: [usize; 8] = std::array::from_fn(|i| cands[(2 * i + 1) * nc / 16]);

    let mut stamp = vec![0u32; n];
    let mut cur_stamp = 1u32;
    let mut frontier1 = Vec::with_capacity(64);
    let mut frontier2 = Vec::with_capacity(256);
    let mut b23_counts = [0usize; 8];

    for (si, &seed) in seeds.iter().enumerate() {
        cur_stamp += 1;
        stamp[seed] = cur_stamp;
        let mut total_vis = 1usize;
        frontier1.clear();
        frontier2.clear();

        let visit_nbrs = |u: usize, stamp: &mut [u32], total_vis: &mut usize, push_next: &mut Vec<usize>| -> bool {
            for &nb in &l_col[l_ptr[u] as usize..l_ptr[u + 1] as usize] {
                let v = nb as usize;
                if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                    stamp[v] = cur_stamp;
                    *total_vis += 1;
                    push_next.push(v);
                    if *total_vis >= EXPANDER_BFS_CAP {
                        return true;
                    }
                }
            }
            for &nb in &u_col[u_ptr[u] as usize..u_ptr[u + 1] as usize] {
                let v = nb as usize;
                if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                    stamp[v] = cur_stamp;
                    *total_vis += 1;
                    push_next.push(v);
                    if *total_vis >= EXPANDER_BFS_CAP {
                        return true;
                    }
                }
            }
            false
        };

        let _ = visit_nbrs(seed, &mut stamp, &mut total_vis, &mut frontier1);
        if total_vis < EXPANDER_BFS_CAP {
            for &u in &frontier1 {
                if visit_nbrs(u, &mut stamp, &mut total_vis, &mut frontier2) {
                    break;
                }
            }
        }
        if total_vis < EXPANDER_BFS_CAP {
            'hop3: for &u in &frontier2 {
                for &nb in &l_col[l_ptr[u] as usize..l_ptr[u + 1] as usize] {
                    let v = nb as usize;
                    if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                        stamp[v] = cur_stamp;
                        total_vis += 1;
                        if total_vis >= EXPANDER_BFS_CAP {
                            break 'hop3;
                        }
                    }
                }
                for &nb in &u_col[u_ptr[u] as usize..u_ptr[u + 1] as usize] {
                    let v = nb as usize;
                    if stamp[v] != cur_stamp && deg_of(v) <= max_deg {
                        stamp[v] = cur_stamp;
                        total_vis += 1;
                        if total_vis >= EXPANDER_BFS_CAP {
                            break 'hop3;
                        }
                    }
                }
            }
        }
        b23_counts[si] = total_vis.saturating_sub(1 + frontier1.len());
    }

    b23_counts.sort_unstable();
    let mid_b23 = (b23_counts[3] + b23_counts[4]) / 2;
    let is_exp = mid_b23 >= EXPANDER_THRESHOLD;
    if is_exp {
        (true, Some((deg, l_ptr, l_col, l_pos)))
    } else {
        crate::par::recycle_u32(deg);
        crate::par::recycle_u32(l_ptr);
        crate::par::recycle_u32(l_col);
        if !l_pos.is_empty() {
            crate::par::recycle_u32(l_pos);
        }
        (false, None)
    }
}

/// Output from [`EisenstatSsor::solve_columns`].
pub struct EisenstatOut {
    pub iters: usize,
    pub stalled: bool,
    pub q_computed: bool,
}

#[derive(Clone, Copy)]
enum WaveStage {
    Parallel { sc0: u32, sc1: u32 },
    Serial { sc: u32 },
    /// Monotonic tail whose prefix edges (`col < a0`) run in parallel over `pre_sc0..pre_sc1`
    /// before `tid == 0` sweeps internal tail edges (`col >= a0`) in `sub_bounds[sc]`.
    SplitSerial { sc: u32, pre_sc0: u32, pre_sc1: u32 },
}

#[derive(Clone, Copy)]
struct PeelStep {
    u_global: u32,
    /// Slot in `0..(P + nl_core)`: `0..P` if `v` is peeled later, else `P + colored_core_idx`.
    v_slot: u32,
    inv_d: f64,
    a_uv: f64,
    l_uv: f64,
}

/// Diagonally unit-scaled multi-color Eisenstat SSOR(`omega = 1`) preconditioner and direct
/// parallel PCG solver over `[Large (colored), Small]` kept coordinates (optionally wrapped in
struct Ic0Data {
    l_ic_val: Vec<f32>,
    u_ic_val: Vec<f32>,
    isq_ic: Vec<f32>,
    s_ss_bar: Vec<f64>,
    dense_s: Option<crate::precond::dense::Dense>,
    spmv_bounds: Vec<u32>,
}

/// Multi-color Eisenstat SSOR-CG solver with fused single-pass residual recurrence,
/// exact sequential degree-1 2-core tree peeling, and optional mixed-precision shifted `IC(0)`
/// preconditioning for strongly coupled non-M-matrix panels.
pub struct EisenstatSsor {
    peel_steps: Vec<PeelStep>,
    /// Flattened `peel_steps.len() * ks` small-block rows `s_u[0..ks]` captured during peeling.
    peel_s_ls: Vec<f64>,
    small_keep: Vec<u32>,
    /// Global kept coordinates of large core blocks in color-permuted order (`nl`).
    large_keep: Vec<u32>,
    /// Deterministic execution stages collapsing consecutive serial colors.
    stages: Vec<WaveStage>,
    /// Sub-chunk vertex boundaries (`total_sub + 1`).
    sub_bounds: Vec<u32>,
    /// Strictly upper unit-scaled CSR of `S_LL` in color-permuted order (`u_col[e] > j`).
    u_ptr: Vec<u32>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    /// Strictly lower unit-scaled CSR of `S_LL` in color-permuted order (`l_col[e] < j`).
    l_ptr: Vec<u32>,
    l_col: Vec<u32>,
    l_val: Vec<f64>,
    /// Split index inside `l_ptr[j]..l_ptr[j+1]` partitioning prefix edges (`col < a0`) from
    /// internal tail edges (`col >= a0`) when a [`WaveStage::SplitSerial`] stage exists (`nl` else empty).
    l_split: Vec<u32>,
    /// Vertex boundaries for parallel prefix chunks (`pre_sc0..pre_sc1`) when [`Self::l_split`] is non-empty.
    pre_bounds: Vec<u32>,
    /// Unit-scaled cross block `S_LS` (`nl x ks_pad` row-major, zero-padded to a multiple of 4, in color-permuted large order).
    s_ls_bar: Vec<f64>,
    /// Row stride of [`Self::s_ls_bar`] (`ks` rounded up to a multiple of 4, or 0 when `ks == 0`).
    ks_pad: usize,
    /// Strictly-lower unit-scaled small block `S_SS` (`ks x ks` row-major, `a > b`).
    l_ss_bar: Vec<f64>,
    /// `D_tilde^{-1/2}` stacked `[large_permuted (nl); small (ks)]`.
    inv_sqrt_d: Vec<f64>,
    /// Per-row Eisenstat middle diagonal `1 / d_i - 2` for large M-matrix rows (`empty` => `-1.0`).
    c_mid: Vec<f64>,
    /// Optional color-parallel `f32` shifted `IC(0)` + small-block Schur preconditioner.
    ic0: Option<Ic0Data>,
}

impl Drop for EisenstatSsor {
    fn drop(&mut self) {
        for v in [
            std::mem::take(&mut self.u_ptr),
            std::mem::take(&mut self.l_ptr),
            std::mem::take(&mut self.large_keep),
            std::mem::take(&mut self.l_split),
            std::mem::take(&mut self.u_col),
            std::mem::take(&mut self.l_col),
        ] {
            if !v.is_empty() {
                crate::par::recycle_u32(v);
            }
        }
        for v in [
            std::mem::take(&mut self.peel_s_ls),
            std::mem::take(&mut self.u_val),
            std::mem::take(&mut self.l_val),
            std::mem::take(&mut self.s_ls_bar),
            std::mem::take(&mut self.c_mid),
            std::mem::take(&mut self.inv_sqrt_d),
        ] {
            if !v.is_empty() {
                crate::par::recycle_f64(v);
            }
        }
        if let Some(mut ic) = self.ic0.take() {
            for v in [
                std::mem::take(&mut ic.l_ic_val),
                std::mem::take(&mut ic.u_ic_val),
                std::mem::take(&mut ic.isq_ic),
            ] {
                if !v.is_empty() {
                    crate::par::recycle_f32(v);
                }
            }
            if !ic.s_ss_bar.is_empty() {
                crate::par::recycle_f64(std::mem::take(&mut ic.s_ss_bar));
            }
        }
    }
}

impl EisenstatSsor {
    /// Constructs from single-large-block pieces (`s_ss` over `small_keep`, `s_ls` over
    /// `large_keep_local x small_keep`, symmetric CSR `s_ll` over `0..large_keep_local.len()`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_block1(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep_local: &[u32],
        off_l: usize,
        s_ss: &[f64],
        s_ls: &[f64],
        s_ll: &Csr,
        pool: &Pool,
    ) -> Self {
        let nl = large_keep_local.len();
        let ks = small_keep.len();
        debug_assert_eq!(s_ll.n, nl);

        let mut inv_sqrt_d = vec![0.0f64; nl + ks];
        for j in 0..nl {
            let a0 = s_ll.ptr[j] as usize;
            let a1 = s_ll.ptr[j + 1] as usize;
            let mut diag = 0.0f64;
            for (&c, &v) in s_ll.col[a0..a1].iter().zip(&s_ll.val[a0..a1]) {
                if c as usize == j {
                    diag = v;
                    break;
                }
            }
            if diag > 0.0 && diag.is_finite() {
                inv_sqrt_d[j] = 1.0 / diag.sqrt();
            }
        }
        for a in 0..ks {
            let d = s_ss[a * ks + a];
            if d > 0.0 && d.is_finite() {
                inv_sqrt_d[nl + a] = 1.0 / d.sqrt();
            }
        }

        let (raw_u_ptr, raw_u_col, raw_u_val) = if nl >= 4096 && pool.threads() > 1 {
            let u_deg: Vec<u32> = pool.install(|| {
                (0..nl)
                    .into_par_iter()
                    .map(|j| {
                        if inv_sqrt_d[j] == 0.0 {
                            return 0;
                        }
                        let a0 = s_ll.ptr[j] as usize;
                        let a1 = s_ll.ptr[j + 1] as usize;
                        let mut cnt = 0u32;
                        for &c in &s_ll.col[a0..a1] {
                            let cu = c as usize;
                            if cu > j && inv_sqrt_d[cu] > 0.0 {
                                cnt += 1;
                            }
                        }
                        cnt
                    })
                    .collect()
            });
            let mut raw_u_ptr = Vec::with_capacity(nl + 1);
            raw_u_ptr.push(0u32);
            let mut tot = 0u32;
            for &d in &u_deg {
                tot += d;
                raw_u_ptr.push(tot);
            }
            let tot_u = tot as usize;
            let mut raw_u_col_u = vec![std::mem::MaybeUninit::<u32>::uninit(); tot_u];
            let mut raw_u_val_u = vec![std::mem::MaybeUninit::<f64>::uninit(); tot_u];
            let step = 512usize;
            let chunks: Vec<usize> = (0..=nl.div_ceil(step)).map(|c| (c * step).min(nl)).collect();
            let ebounds: Vec<usize> = chunks.iter().map(|&j| raw_u_ptr[j] as usize).collect();
            let cp = crate::structure::split_bounds(&mut raw_u_col_u, &ebounds);
            let vp = crate::structure::split_bounds(&mut raw_u_val_u, &ebounds);
            pool.install(|| {
                cp.into_par_iter().zip(vp).enumerate().for_each(|(ci, (co, vo))| {
                    let base = ebounds[ci];
                    for j in chunks[ci]..chunks[ci + 1] {
                        if inv_sqrt_d[j] == 0.0 {
                            continue;
                        }
                        let mut pos = raw_u_ptr[j] as usize - base;
                        let a0 = s_ll.ptr[j] as usize;
                        let a1 = s_ll.ptr[j + 1] as usize;
                        for (&c, &v) in s_ll.col[a0..a1].iter().zip(&s_ll.val[a0..a1]) {
                            let cu = c as usize;
                            if cu > j && inv_sqrt_d[cu] > 0.0 {
                                co[pos].write(c);
                                vo[pos].write(v);
                                pos += 1;
                            }
                        }
                    }
                });
            });
            // SAFETY: every slot `0..tot_u` was initialized in parallel row chunks above.
            let raw_u_col = unsafe { crate::par::assume_init(raw_u_col_u) };
            let raw_u_val = unsafe { crate::par::assume_init(raw_u_val_u) };
            (raw_u_ptr, raw_u_col, raw_u_val)
        } else {
            let mut upper_nnz = 0usize;
            for j in 0..nl {
                let dj = inv_sqrt_d[j];
                if dj == 0.0 {
                    continue;
                }
                let a0 = s_ll.ptr[j] as usize;
                let a1 = s_ll.ptr[j + 1] as usize;
                for &c in &s_ll.col[a0..a1] {
                    let cu = c as usize;
                    if cu > j && inv_sqrt_d[cu] > 0.0 {
                        upper_nnz += 1;
                    }
                }
            }
            let mut raw_u_ptr = Vec::with_capacity(nl + 1);
            let mut raw_u_col = Vec::with_capacity(upper_nnz);
            let mut raw_u_val = Vec::with_capacity(upper_nnz);
            raw_u_ptr.push(0u32);
            for j in 0..nl {
                let dj = inv_sqrt_d[j];
                if dj > 0.0 {
                    let a0 = s_ll.ptr[j] as usize;
                    let a1 = s_ll.ptr[j + 1] as usize;
                    for (&c, &v) in s_ll.col[a0..a1].iter().zip(&s_ll.val[a0..a1]) {
                        let cu = c as usize;
                        if cu > j && inv_sqrt_d[cu] > 0.0 {
                            raw_u_col.push(c);
                            raw_u_val.push(v);
                        }
                    }
                }
                raw_u_ptr.push(raw_u_col.len() as u32);
            }
            (raw_u_ptr, raw_u_col, raw_u_val)
        };

        let raw_large_keep: Vec<u32> = large_keep_local.iter().map(|&lk| off_l as u32 + lk).collect();
        build_colored_with_perm(small_keep, raw_large_keep, s_ss, s_ls, &raw_u_ptr, &raw_u_col, &raw_u_val, inv_sqrt_d, None, None, false, pool).0
    }

    /// Constructs from pre-built strictly-upper joint-large CSR `(u_ptr, u_col, u_val)` and
    /// `diag_l` over `large_keep`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_joint_large_upper(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        pool: &Pool,
    ) -> Self {
        Self::from_joint_large_upper_with_adj(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, None, pool)
    }

    /// Like [`Self::from_joint_large_upper`], optionally reusing precomputed total vertex degrees
    /// `precomputed_deg` (length `large_keep.len()`) when `(u_ptr, u_col)` is strictly upper.
    #[allow(clippy::too_many_arguments)]
    pub fn from_joint_large_upper_with_deg(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        precomputed_deg: Option<Vec<u32>>,
        pool: &Pool,
    ) -> Self {
        build_joint_upper(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, precomputed_deg, None, None, true, false, pool)
    }

    /// Like [`Self::from_joint_large_upper_with_deg`], also reusing transient `(l_ptr, l_col)`
    /// from [`is_expander_upper_with_adj`] to avoid duplicate transpose work.
    #[allow(clippy::too_many_arguments)]
    pub fn from_joint_large_upper_with_adj(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        precomputed_adj: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        pool: &Pool,
    ) -> Self {
        let (deg_opt, l_opt) = match precomputed_adj {
            Some((deg, lp, lc)) => (Some(deg), Some((lp, lc))),
            None => (None, None),
        };
        build_joint_upper(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, deg_opt, l_opt, None, true, false, pool)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_joint_large_upper_with_adj_pos(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        precomputed_adj: Option<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>)>,
        pool: &Pool,
    ) -> Self {
        let (deg_opt, l_opt, pos_opt) = match precomputed_adj {
            Some((deg, lp, lc, lpos)) => (Some(deg), Some((lp, lc)), (!lpos.is_empty()).then_some(lpos)),
            None => (None, None, None),
        };
        build_joint_upper(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, deg_opt, l_opt, pos_opt, true, false, pool)
    }

    /// Like [`Self::from_joint_large_upper_with_adj`], skipping 2-core degree-1 peeling when
    /// the caller expects a dense multi-FE graph (`peeled == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_joint_large_upper_no_peel_with_adj(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        precomputed_adj: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        pool: &Pool,
    ) -> Self {
        let (deg_opt, l_opt) = match precomputed_adj {
            Some((deg, lp, lc)) => (Some(deg), Some((lp, lc))),
            None => (None, None),
        };
        build_joint_upper(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, deg_opt, l_opt, None, false, true, pool)
    }

    /// Like [`Self::from_joint_large_upper_no_peel_with_adj`], also disabling IC(0) for
    /// 3-FE expander panels where SSOR converges faster without IC(0) setup cost.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_joint_large_upper_no_peel_no_ic0_with_adj(
        _m: usize,
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        s_ss: &[f64],
        s_ls: &[f64],
        u_ptr: Vec<u32>,
        u_col: Vec<u32>,
        u_val: Vec<f64>,
        diag_l: &[f64],
        precomputed_adj: Option<(Vec<u32>, Vec<u32>, Vec<u32>)>,
        pool: &Pool,
    ) -> Self {
        let (deg_opt, l_opt) = match precomputed_adj {
            Some((deg, lp, lc)) => (Some(deg), Some((lp, lc))),
            None => (None, None),
        };
        build_joint_upper(_m, small_keep, large_keep, s_ss, s_ls, u_ptr, u_col, u_val, diag_l, deg_opt, l_opt, None, false, false, pool)
    }

    pub fn nnz_l(&self) -> usize {
        self.l_val.len()
    }

    pub fn has_ic0(&self) -> bool {
        self.ic0.is_some()
    }

    pub fn large_len(&self) -> usize {
        self.large_keep.len()
    }

    pub fn peeled_len(&self) -> usize {
        self.peel_steps.len()
    }

    pub fn small_len(&self) -> usize {
        self.small_keep.len()
    }

    /// Computes `q = S_tilde p` and returns `dot(p, q)` sequentially (used by scalar callers/tests).
    #[cfg(test)]
    fn mv_col(&self, p: &[f64], t: &mut [f64], q: &mut [f64]) -> f64 {
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        let mut u = vec![0.0f64; nl];
        for a in (0..ks).rev() {
            let mut s = p[nl + a];
            for b in (a + 1)..ks {
                s -= self.l_ss_bar[b * ks + a] * t[nl + b];
            }
            t[nl + a] = s;
        }
        let n_sub = self.sub_bounds.len() - 1;
        for j in (0..nl).rev() {
            let mut s = p[j];
            if ks > 0 {
                let row = &self.s_ls_bar[j * self.ks_pad..j * self.ks_pad + ks];
                let mut ds = 0.0f64;
                for a in 0..ks {
                    ds += row[a] * t[nl + a];
                }
                s -= ds;
            }
            let p0 = self.u_ptr[j] as usize;
            let p1 = self.u_ptr[j + 1] as usize;
            for (&c, &v) in self.u_col[p0..p1].iter().zip(&self.u_val[p0..p1]) {
                s -= v * t[c as usize];
            }
            t[j] = s;
        }
        let mut pq = 0.0f64;
        let mut us_arr = [0.0f64; 64];
        let mut us_vec = Vec::new();
        let us: &mut [f64] = if ks <= 64 {
            &mut us_arr[..ks]
        } else {
            us_vec.resize(ks, 0.0);
            &mut us_vec
        };
        for a in 0..ks {
            us[a] = p[nl + a] - t[nl + a];
        }
        for sc in 0..n_sub {
            let a0 = self.sub_bounds[sc] as usize;
            let a1 = self.sub_bounds[sc + 1] as usize;
            let mut pq_sc = 0.0f64;
            for j in a0..a1 {
                let mut s = if !self.c_mid.is_empty() { p[j] + self.c_mid[j] * t[j] } else { p[j] - t[j] };
                let p0 = self.l_ptr[j] as usize;
                let p1 = self.l_ptr[j + 1] as usize;
                for (&c, &v) in self.l_col[p0..p1].iter().zip(&self.l_val[p0..p1]) {
                    s -= v * u[c as usize];
                }
                u[j] = s;
                let qj = t[j] + s;
                q[j] = qj;
                pq_sc += p[j] * qj;
                if ks > 0 {
                    let row = &self.s_ls_bar[j * self.ks_pad..j * self.ks_pad + ks];
                    for a in 0..ks {
                        us[a] -= row[a] * s;
                    }
                }
            }
            pq += pq_sc;
        }
        for a in 0..ks {
            let mut s = us[a];
            for b in 0..a {
                s -= self.l_ss_bar[a * ks + b] * us[b];
            }
            us[a] = s;
            let qa = t[nl + a] + s;
            q[nl + a] = qa;
            pq += p[nl + a] * qa;
        }
        pq
    }

    /// Applies `z = M^{-1} r` for `w` columns (SSOR-D-ILU or shifted `IC(0)`+Schur when enabled).
    pub fn apply(&self, m: usize, r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
        if m == 0 || w == 0 {
            return;
        }
        let p_len = self.peel_steps.len();
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        let nk = nl + ks;
        if p_len + nk < m {
            z[..m * w].fill(0.0);
        }
        let in_pool = pool.rayon().is_some_and(|rp| rp.current_thread_index().is_some());
        if let Some(ic0) = self.ic0.as_ref() {
            let solve_ic0_col = |col: usize| -> Vec<f64> {
                let mut buf = vec![0.0f64; nk];
                for (i, &gl) in self.large_keep.iter().enumerate() {
                    buf[i] = r[gl as usize * w + col] * self.inv_sqrt_d[i] * f64::from(ic0.isq_ic[i]);
                }
                for j in 0..nl {
                    let mut s = buf[j];
                    let p0 = self.l_ptr[j] as usize;
                    let p1 = self.l_ptr[j + 1] as usize;
                    for (&c, &v) in self.l_col[p0..p1].iter().zip(&ic0.l_ic_val[p0..p1]) {
                        s -= f64::from(v) * buf[c as usize];
                    }
                    buf[j] = s;
                }
                for j in (0..nl).rev() {
                    let mut s = buf[j];
                    let p0 = self.u_ptr[j] as usize;
                    let p1 = self.u_ptr[j + 1] as usize;
                    for (&c, &v) in self.u_col[p0..p1].iter().zip(&ic0.u_ic_val[p0..p1]) {
                        s -= f64::from(v) * buf[c as usize];
                    }
                    buf[j] = s;
                }
                for i in 0..nl {
                    buf[i] *= f64::from(ic0.isq_ic[i]) * self.inv_sqrt_d[i];
                }
                if ks > 0 {
                    let mut rs = vec![0.0f64; ks];
                    for (a, &gs) in self.small_keep.iter().enumerate() {
                        rs[a] = r[gs as usize * w + col] * self.inv_sqrt_d[nl + a];
                    }
                    if let Some(ref d) = ic0.dense_s {
                        d.apply(&rs, &mut buf[nl..nl + ks], ks, 1, &Pool::serial());
                    }
                    for a in 0..ks {
                        buf[nl + a] *= self.inv_sqrt_d[nl + a];
                    }
                }
                buf
            };
            let sols: Vec<Vec<f64>> = if w <= 1 || pool.threads() <= 1 || in_pool {
                (0..w).map(solve_ic0_col).collect()
            } else {
                pool.install(|| (0..w).into_par_iter().map(solve_ic0_col).collect())
            };
            for (col, sol) in sols.iter().enumerate() {
                for (i, &gl) in self.large_keep.iter().enumerate() {
                    z[gl as usize * w + col] = sol[i];
                }
                for (a, &gs) in self.small_keep.iter().enumerate() {
                    z[gs as usize * w + col] = sol[nl + a];
                }
            }
            return;
        }
        let solve_col = |col: usize| -> Vec<f64> {
            if p_len == 0 {
                let mut u = vec![0.0f64; nk];
                self.forward_solve_rhs_strided(r, w, col, &mut u);
                let mut x = vec![0.0f64; nk];
                self.backward_solve_sol(&u, &mut x);
                return x;
            }
            let mut buf = vec![0.0f64; p_len + nk];
            for (k, st) in self.peel_steps.iter().enumerate() {
                buf[k] = r[st.u_global as usize * w + col];
            }
            for (i, &gl) in self.large_keep.iter().enumerate() {
                buf[p_len + i] = r[gl as usize * w + col];
            }
            for (a, &gs) in self.small_keep.iter().enumerate() {
                buf[p_len + nl + a] = r[gs as usize * w + col];
            }
            for (k, st) in self.peel_steps.iter().enumerate() {
                let ru = buf[k];
                buf[st.v_slot as usize] -= st.l_uv * ru;
                if ks > 0 {
                    let scaled = ru * st.inv_d;
                    let su = &self.peel_s_ls[k * ks..(k + 1) * ks];
                    for a in 0..ks {
                        buf[p_len + nl + a] -= su[a] * scaled;
                    }
                }
            }
            if nk > 0 {
                let mut u = vec![0.0f64; nk];
                for j in 0..nk {
                    u[j] = buf[p_len + j] * self.inv_sqrt_d[j];
                }
                self.forward_solve_core(&mut u);
                self.backward_solve_sol(&u, &mut buf[p_len..]);
            }
            for k in (0..p_len).rev() {
                let st = &self.peel_steps[k];
                let mut val = buf[k] - st.a_uv * buf[st.v_slot as usize];
                if ks > 0 {
                    let su = &self.peel_s_ls[k * ks..(k + 1) * ks];
                    let mut ds = 0.0f64;
                    for a in 0..ks {
                        ds += su[a] * buf[p_len + nl + a];
                    }
                    val -= ds;
                }
                buf[k] = val * st.inv_d;
            }
            buf
        };
        let sols: Vec<Vec<f64>> = if w <= 1 || pool.threads() <= 1 || in_pool {
            (0..w).map(solve_col).collect()
        } else {
            pool.install(|| (0..w).into_par_iter().map(solve_col).collect())
        };
        for (col, sol) in sols.iter().enumerate() {
            for (k, st) in self.peel_steps.iter().enumerate() {
                z[st.u_global as usize * w + col] = sol[k];
            }
            for (i, &gl) in self.large_keep.iter().enumerate() {
                z[gl as usize * w + col] = sol[p_len + i];
            }
            for (a, &gs) in self.small_keep.iter().enumerate() {
                z[gs as usize * w + col] = sol[p_len + nl + a];
            }
        }
    }

    /// Solves `(I + L_bar) out = D^{-1/2} r[:, col]` from global `r` (`m x stride`).
    fn forward_solve_rhs_strided(&self, r: &[f64], stride: usize, col: usize, out: &mut [f64]) {
        let nl = self.large_keep.len();
        for (i, &gl) in self.large_keep.iter().enumerate() {
            out[i] = r[gl as usize * stride + col] * self.inv_sqrt_d[i];
        }
        for (a, &gs) in self.small_keep.iter().enumerate() {
            out[nl + a] = r[gs as usize * stride + col] * self.inv_sqrt_d[nl + a];
        }
        self.forward_solve_core(out);
    }

    /// In-place forward triangular solve `(I + L_bar)^{-1}` on core vector `[large (nl); small (ks)]`.
    fn forward_solve_core(&self, out: &mut [f64]) {
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        for j in 0..nl {
            let mut s = out[j];
            let p0 = self.l_ptr[j] as usize;
            let p1 = self.l_ptr[j + 1] as usize;
            for (&c, &v) in self.l_col[p0..p1].iter().zip(&self.l_val[p0..p1]) {
                s -= v * out[c as usize];
            }
            out[j] = s;
        }
        for j in 0..nl {
            let u = out[j];
            if ks > 0 {
                let row = &self.s_ls_bar[j * self.ks_pad..j * self.ks_pad + ks];
                for a in 0..ks {
                    out[nl + a] -= row[a] * u;
                }
            }
        }
        for a in 0..ks {
            let mut s = out[nl + a];
            let row = &self.l_ss_bar[a * ks..a * ks + a];
            for b in 0..a {
                s -= row[b] * out[nl + b];
            }
            out[nl + a] = s;
        }
    }

    /// Computes `dx_out = D^{-1/2} (I + L_bar^T)^{-1} x_tilde`.
    fn backward_solve_sol(&self, x_tilde: &[f64], dx_out: &mut [f64]) {
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        for a in (0..ks).rev() {
            let mut s = x_tilde[nl + a];
            for b in (a + 1)..ks {
                s -= self.l_ss_bar[b * ks + a] * dx_out[nl + b];
            }
            dx_out[nl + a] = s;
        }
        for j in (0..nl).rev() {
            let mut s = x_tilde[j];
            if ks > 0 {
                let row = &self.s_ls_bar[j * self.ks_pad..j * self.ks_pad + ks];
                let mut ds = 0.0f64;
                for a in 0..ks {
                    ds += row[a] * dx_out[nl + a];
                }
                s -= ds;
            }
            let p0 = self.u_ptr[j] as usize;
            let p1 = self.u_ptr[j + 1] as usize;
            for (&c, &v) in self.u_col[p0..p1].iter().zip(&self.u_val[p0..p1]) {
                s -= v * dx_out[c as usize];
            }
            dx_out[j] = s;
        }
        for (d, &iv) in dx_out.iter_mut().zip(&self.inv_sqrt_d) {
            *d *= iv;
        }
    }

    /// Runs unit-scaled multi-color Eisenstat SSOR-CG directly on all active columns of `r = rhs - S x`,
    /// updating `x += dx`. Matches `cg::pcg`'s Hestenes-Stiefel stopping rule exactly and produces
    /// bit-identical results across thread counts.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_columns(
        &self,
        m: usize,
        r: &[f64],
        x: &mut [f64],
        active: &[bool],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        total_so_far: usize,
        total_maxiter: usize,
        allow_stall_abort: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<EisenstatOut, RfError> {
        self.solve_columns_with_q(
            m,
            r,
            x,
            active,
            base_xbr,
            ss1,
            ss0,
            tol,
            maxiter_rem,
            total_so_far,
            total_maxiter,
            allow_stall_abort,
            None,
            pool,
            ctx,
        )
    }

    /// Solves `S dx = r` on active columns and optionally computes exact symmetric
    /// `out_q_sym = 0.5 * (dx^T (r_in + r_final) + (r_in + r_final)^T dx)` (`w x w`) in-place
    /// when all active columns run in a single batch (`1 | 2 | 4`) and inactive columns have `ss0 == 0.0`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_columns_with_q(
        &self,
        m: usize,
        r: &[f64],
        x: &mut [f64],
        active: &[bool],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        _total_so_far: usize,
        total_maxiter: usize,
        allow_stall_abort: bool,
        mut out_q_sym: Option<&mut [f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<EisenstatOut, RfError> {
        let w = active.len();
        if w == 0 || m == 0 {
            let can_zero = (0..w).all(|j| active[j] || ss0[j] == 0.0);
            let q_computed = if let (Some(q_out), true) = (out_q_sym.as_mut(), can_zero) {
                q_out.fill(0.0);
                true
            } else {
                false
            };
            return Ok(EisenstatOut { iters: 0, stalled: false, q_computed });
        }
        let active_cols: Vec<usize> = (0..w).filter(|&j| active[j]).collect();
        if active_cols.is_empty() {
            let can_zero = ss0.iter().all(|&s| s == 0.0);
            let q_computed = if let (Some(q_out), true) = (out_q_sym.as_mut(), can_zero) {
                q_out.fill(0.0);
                true
            } else {
                false
            };
            return Ok(EisenstatOut { iters: 0, stalled: false, q_computed });
        }

        let nl = self.large_keep.len();
        let max_w = if nl >= 100_000 { 16 } else { 8 };
        let rp_opt = pool.rayon().filter(|rp| rp.current_thread_index().is_none());
        let nt = match rp_opt {
            Some(rp) if nl >= 1024 && pool.threads() > 1 => rp.current_num_threads().min(max_w).min((nl / 512).max(1)),
            _ => 1,
        };

        let single_batch_q = out_q_sym.is_some()
            && matches!(active_cols.len(), 1 | 2 | 4)
            && (0..w).all(|j| active[j] || ss0[j] == 0.0);
        let mut q_arr = [0.0f64; 16];
        let mut q_ok = false;

        let mut max_iters = 0usize;
        let mut any_stalled = false;
        let mut idx = 0usize;
        while idx < active_cols.len() {
            let rem = active_cols.len() - idx;
            let batch_w = if rem >= 4 {
                4
            } else if rem >= 2 {
                2
            } else {
                1
            };
            let cols = &active_cols[idx..idx + batch_w];
            let q_slice = if single_batch_q { Some(&mut q_arr[..batch_w * batch_w]) } else { None };
            let out = match batch_w {
                4 => self.solve_batch::<4>(cols, w, r, x, base_xbr, ss1, ss0, tol, maxiter_rem, total_maxiter, allow_stall_abort, nt, q_slice, pool, ctx)?,
                2 => self.solve_batch::<2>(cols, w, r, x, base_xbr, ss1, ss0, tol, maxiter_rem, total_maxiter, allow_stall_abort, nt, q_slice, pool, ctx)?,
                1 => self.solve_batch::<1>(cols, w, r, x, base_xbr, ss1, ss0, tol, maxiter_rem, total_maxiter, allow_stall_abort, nt, q_slice, pool, ctx)?,
                _ => unreachable!(),
            };
            max_iters = max_iters.max(out.iters);
            any_stalled |= out.stalled;
            if any_stalled && allow_stall_abort {
                return Ok(EisenstatOut { iters: max_iters, stalled: true, q_computed: false });
            }
            if single_batch_q && out.q_computed {
                q_ok = true;
            }
            idx += batch_w;
        }
        if q_ok {
            if let Some(q_out) = out_q_sym {
                let bw = active_cols.len();
                q_out.fill(0.0);
                for (a, &ca) in active_cols.iter().enumerate() {
                    for (b, &cb) in active_cols.iter().enumerate() {
                        q_out[ca * w + cb] = q_arr[a * bw + b];
                    }
                }
            }
        }
        Ok(EisenstatOut { iters: max_iters, stalled: any_stalled, q_computed: q_ok })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_batch<const W: usize>(
        &self,
        cols: &[usize],
        stride: usize,
        r: &[f64],
        x: &mut [f64],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        total_maxiter: usize,
        allow_stall_abort: bool,
        nt: usize,
        out_q_batch: Option<&mut [f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<EisenstatOut, RfError> {
        if let Some(ic0) = self.ic0.as_ref() {
            return self.solve_batch_ic0::<W>(
                ic0,
                cols,
                stride,
                r,
                x,
                base_xbr,
                ss1,
                ss0,
                tol,
                maxiter_rem,
                total_maxiter,
                allow_stall_abort,
                nt,
                out_q_batch,
                pool,
                ctx,
            );
        }
        self.solve_batch_f64::<W>(
            cols,
            stride,
            r,
            x,
            base_xbr,
            ss1,
            ss0,
            tol,
            maxiter_rem,
            total_maxiter,
            allow_stall_abort,
            nt,
            out_q_batch,
            pool,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_batch_ic0<const W: usize>(
        &self,
        ic0: &Ic0Data,
        cols: &[usize],
        stride: usize,
        r: &[f64],
        x: &mut [f64],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        total_maxiter: usize,
        allow_stall_abort: bool,
        nt: usize,
        mut out_q_batch: Option<&mut [f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<EisenstatOut, RfError> {
        debug_assert_eq!(cols.len(), W);
        debug_assert!(self.peel_steps.is_empty());
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        let nk = nl + ks;
        if nk == 0 {
            if let Some(q_dst) = out_q_batch.as_mut() {
                q_dst.fill(0.0);
            }
            return Ok(EisenstatOut { iters: 0, stalled: false, q_computed: out_q_batch.is_some() });
        }

        let n_spmv = ic0.spmv_bounds.len() - 1;
        let n_vc_large = nl.div_ceil(VEC_CHUNK);
        let vec_len = nk * W;

        let mut b_bar = PoolF64Buf::new(vec_len);
        let mut x_bar = PoolF64Buf::new(vec_len);
        let mut r_bar = PoolF64Buf::new(vec_len);
        let mut z_bar = PoolF64Buf::new(vec_len);
        let mut z_f32_buf = PoolF32Buf::new(nl * W);
        let mut p_bar = PoolF64Buf::new(vec_len);
        let mut q_bar = PoolF64Buf::new(vec_len);

        let mut vc_pq = vec![0.0f64; n_spmv * REDUCE_STRIDE];
        let mut vc_qs = vec![0.0f64; n_spmv * ks * W];
        let mut vc_txbr = vec![0.0f64; n_vc_large * REDUCE_STRIDE];
        let mut vc_rho = vec![0.0f64; n_vc_large * REDUCE_STRIDE];

        let mut cols_arr = [0usize; W];
        cols_arr.copy_from_slice(cols);
        let mut floor_arr = [0.0f64; W];
        let mut bx_arr = [0.0f64; W];
        let mut ss1_arr = [0.0f64; W];
        for lane in 0..W {
            let c = cols[lane];
            floor_arr[lane] = 1e-26 * ss0[c];
            bx_arr[lane] = base_xbr[c];
            ss1_arr[lane] = ss1[c];
        }

        let mut ic0_shared = Ic0Shared {
            wave: WaveShared::<W> {
                gamma: [0.0f64; W],
                beta: [0.0f64; W],
                init_done: AtomicBool::new(false),
                stop_wave: AtomicBool::new(false),
                all_finished: AtomicBool::new(false),
                rho: [0.0f64; W],
                done: [false; W],
                stalled: [false; W],
                hit_max: [false; W],
                iters: [0usize; W],
                rho_30: [f64::NAN; W],
                ring: [[0.0f64; WINDOW]; W],
            },
            txbr_s: [0.0f64; W],
            rz_s: [0.0f64; W],
            zf32: SyncMutF32Ptr(z_f32_buf.ptr()),
        };

        let pt = BatchPtrs {
            nk,
            nl,
            ks,
            n_sub: n_spmv,
            n_vc: n_vc_large,
            n_vc_large,
            stride,
            r_ptr: r.as_ptr() as usize,
            r_is_core_packed: false,
            cols: cols_arr,
            xt: SyncMutPtr(x_bar.ptr()),
            rt: SyncMutPtr(r_bar.ptr()),
            bt: SyncMutPtr(b_bar.ptr()),
            p: SyncMutPtr(p_bar.ptr()),
            t: SyncMutPtr(z_bar.ptr()),
            u: SyncMutPtr(std::ptr::null_mut()),
            q: SyncMutPtr(q_bar.ptr()),
            sub_pq: SyncMutPtr(vc_pq.as_mut_ptr()),
            sub_us: SyncMutPtr(vc_qs.as_mut_ptr()),
            sub_us_init: SyncMutPtr(std::ptr::null_mut()),
            vc_txbr: SyncMutPtr(vc_txbr.as_mut_ptr()),
            vc_rho: SyncMutPtr(vc_rho.as_mut_ptr()),
            vc_rho_init: SyncMutPtr(std::ptr::null_mut()),
            floor: floor_arr,
            bx: bx_arr,
            ss1: ss1_arr,
            tol2: tol * tol,
            maxiter_rem,
            allow_stall_abort,
        };

        let mark_all_init = |b: &mut PoolF64Buf,
                             x_: &mut PoolF64Buf,
                             r_: &mut PoolF64Buf,
                             z_: &mut PoolF64Buf,
                             z32_: &mut PoolF32Buf,
                             p_: &mut PoolF64Buf,
                             q_: &mut PoolF64Buf| {
            b.mark_initialized();
            x_.mark_initialized();
            r_.mark_initialized();
            z_.mark_initialized();
            z32_.mark_initialized();
            p_.mark_initialized();
            q_.mark_initialized();
        };

        let mut first_wave = true;
        let mut any_running = true;
        while any_running {
            ctx.check()?;
            let wave_len = if allow_stall_abort && first_wave { STALL_AT } else { WAVE };
            first_wave = false;
            ic0_shared.wave.stop_wave.store(false, Ordering::Relaxed);
            ic0_shared.wave.all_finished.store(false, Ordering::Relaxed);
            let sh_ptr = &mut ic0_shared as *mut Ic0Shared<W> as usize;
            if nt <= 1 {
                let res = self.run_ic0_session::<W>(ic0, &pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                if ic0_shared.wave.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_bar, &mut x_bar, &mut r_bar, &mut z_bar, &mut z_f32_buf, &mut p_bar, &mut q_bar);
                }
                res?;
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
                        let _ = self.run_ic0_session::<W>(ic0, &pt, sh_ptr, wave_len, nt, Some(&bar), tid, None);
                    }
                });
                if mismatched.load(Ordering::Relaxed) {
                    let res = self.run_ic0_session::<W>(ic0, &pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                    if ic0_shared.wave.init_done.load(Ordering::Acquire) {
                        mark_all_init(&mut b_bar, &mut x_bar, &mut r_bar, &mut z_bar, &mut z_f32_buf, &mut p_bar, &mut q_bar);
                    }
                    res?;
                } else if ic0_shared.wave.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_bar, &mut x_bar, &mut r_bar, &mut z_bar, &mut z_f32_buf, &mut p_bar, &mut q_bar);
                }
            } else {
                let res = self.run_ic0_session::<W>(ic0, &pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                if ic0_shared.wave.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_bar, &mut x_bar, &mut r_bar, &mut z_bar, &mut z_f32_buf, &mut p_bar, &mut q_bar);
                }
                res?;
            }

            any_running = !ic0_shared.wave.all_finished.load(Ordering::Acquire);
            if allow_stall_abort && ic0_shared.wave.stalled.iter().any(|&s| s) {
                break;
            }
        }

        if ic0_shared.wave.hit_max.iter().any(|&h| h) {
            return Err(RfError::Convergence(total_maxiter));
        }
        let any_stalled = ic0_shared.wave.stalled.iter().any(|&s| s);
        let max_iters = ic0_shared.wave.iters.iter().copied().max().unwrap_or(0);
        if any_stalled && allow_stall_abort {
            return Ok(EisenstatOut { iters: max_iters, stalled: true, q_computed: false });
        }

        let mut q_computed = false;
        if !any_stalled {
            if let Some(q_dst) = out_q_batch.as_mut() {
                debug_assert_eq!(q_dst.len(), W * W);
                if ic0_shared.wave.init_done.load(Ordering::Acquire) {
                    // SAFETY: `init_done == true` guarantees `b_bar`, `x_bar`, and `r_bar` were filled on `0..nk * W`.
                    let (xb_sl, bb_sl, rb_sl) = unsafe {
                        (
                            std::slice::from_raw_parts(pt.xt.0 as *const f64, nk * W),
                            std::slice::from_raw_parts(pt.bt.0 as *const f64, nk * W),
                            std::slice::from_raw_parts(pt.rt.0 as *const f64, nk * W),
                        )
                    };
                    let raw_q = crate::par::sum_chunks(pool, nk, VEC_CHUNK, W * W, |range, acc| {
                        for j in range {
                            let off = j * W;
                            let xr = &xb_sl[off..off + W];
                            let br = &bb_sl[off..off + W];
                            let rr = &rb_sl[off..off + W];
                            for a in 0..W {
                                let xa = xr[a];
                                for b in 0..W {
                                    acc[a * W + b] += xa * (br[b] + rr[b]);
                                }
                            }
                        }
                    });
                    for a in 0..W {
                        for b in a..W {
                            let v = 0.5 * (raw_q[a * W + b] + raw_q[b * W + a]);
                            q_dst[a * W + b] = v;
                            q_dst[b * W + a] = v;
                        }
                    }
                } else {
                    q_dst.fill(0.0);
                }
                q_computed = true;
            }
        }

        if ic0_shared.wave.iters.iter().any(|&it| it > 0) {
            let x_ptr = pt.xt.0 as *const f64;
            for lane in 0..W {
                if ic0_shared.wave.iters[lane] == 0 {
                    continue;
                }
                let col = cols[lane];
                // SAFETY: `large_keep` and `small_keep` are in-bounds indices into `x[:, col]`, `x_bar` filled on `0..nk * W`.
                unsafe {
                    for (i, &gl) in self.large_keep.iter().enumerate() {
                        x[gl as usize * stride + col] += *x_ptr.add(i * W + lane) * *self.inv_sqrt_d.get_unchecked(i);
                    }
                    for (a, &gs) in self.small_keep.iter().enumerate() {
                        x[gs as usize * stride + col] += *x_ptr.add((nl + a) * W + lane) * *self.inv_sqrt_d.get_unchecked(nl + a);
                    }
                }
            }
        }

        Ok(EisenstatOut { iters: max_iters, stalled: false, q_computed })
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_batch_f64<const W: usize>(
        &self,
        cols: &[usize],
        stride: usize,
        r: &[f64],
        x: &mut [f64],
        base_xbr: &[f64],
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter_rem: usize,
        total_maxiter: usize,
        allow_stall_abort: bool,
        nt: usize,
        mut out_q_batch: Option<&mut [f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<EisenstatOut, RfError> {
        debug_assert_eq!(cols.len(), W);
        let p_len = self.peel_steps.len();
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        let nk = nl + ks;

        let mut peel_energy = [0.0f64; W];
        let mut q_peel = [0.0f64; 16];
        let mut r_buf = if p_len > 0 {
            let mut buf = vec![0.0f64; (p_len + nk) * W];
            for (k, st) in self.peel_steps.iter().enumerate() {
                let src = st.u_global as usize * stride;
                let dst = k * W;
                for lane in 0..W {
                    buf[dst + lane] = r[src + cols[lane]];
                }
            }
            for (i, &gl) in self.large_keep.iter().enumerate() {
                let src = gl as usize * stride;
                let dst = (p_len + i) * W;
                for lane in 0..W {
                    buf[dst + lane] = r[src + cols[lane]];
                }
            }
            for (a, &gs) in self.small_keep.iter().enumerate() {
                let src = gs as usize * stride;
                let dst = (p_len + nl + a) * W;
                for lane in 0..W {
                    buf[dst + lane] = r[src + cols[lane]];
                }
            }
            for (k, st) in self.peel_steps.iter().enumerate() {
                let u_off = k * W;
                let v_off = st.v_slot as usize * W;
                let mut ru = [0.0f64; W];
                for lane in 0..W {
                    ru[lane] = buf[u_off + lane];
                    let scaled = ru[lane] * st.inv_d;
                    peel_energy[lane] += ru[lane] * scaled;
                    buf[v_off + lane] -= st.l_uv * ru[lane];
                }
                for a in 0..W {
                    let s = ru[a] * st.inv_d;
                    for b in 0..W {
                        q_peel[a * W + b] += s * ru[b];
                    }
                }
                if ks > 0 {
                    let su = &self.peel_s_ls[k * ks..(k + 1) * ks];
                    let mut scaled = [0.0f64; W];
                    for lane in 0..W {
                        scaled[lane] = ru[lane] * st.inv_d;
                    }
                    for a in 0..ks {
                        let sa = su[a];
                        if sa != 0.0 {
                            let dst = (p_len + nl + a) * W;
                            for lane in 0..W {
                                buf[dst + lane] -= sa * scaled[lane];
                            }
                        }
                    }
                }
            }
            buf
        } else {
            Vec::new()
        };

        if nk == 0 {
            if let Some(q_dst) = out_q_batch.as_mut() {
                if p_len > 0 {
                    for a in 0..W {
                        for b in 0..W {
                            q_dst[a * W + b] = q_peel[a * W + b];
                        }
                    }
                } else {
                    q_dst.fill(0.0);
                }
            }
            if p_len > 0 {
                for k in (0..p_len).rev() {
                    let st = &self.peel_steps[k];
                    let u_off = k * W;
                    let v_off = st.v_slot as usize * W;
                    for lane in 0..W {
                        let dx_u = (r_buf[u_off + lane] - st.a_uv * r_buf[v_off + lane]) * st.inv_d;
                        r_buf[u_off + lane] = dx_u;
                        x[st.u_global as usize * stride + cols[lane]] += dx_u;
                    }
                }
            }
            return Ok(EisenstatOut { iters: 0, stalled: false, q_computed: out_q_batch.is_some() });
        }
        let n_sub = self.sub_bounds.len() - 1;
        let n_vc = nk.div_ceil(VEC_CHUNK);
        let n_vc_large = nl.div_ceil(VEC_CHUNK);
        let vec_len = nk * W;

        let mut b_tilde = PoolF64Buf::new(vec_len);
        let mut x_tilde = PoolF64Buf::new(vec_len);
        let mut r_tilde = PoolF64Buf::new(vec_len);
        let mut p = PoolF64Buf::new(vec_len);
        let mut t = PoolF64Buf::new(vec_len);
        let mut u = PoolF64Buf::new(vec_len);
        let mut q = PoolF64Buf::new(vec_len);

        let mut sub_pq = vec![0.0f64; n_sub * REDUCE_STRIDE];
        let mut sub_us = vec![0.0f64; n_sub * ks * W];
        let mut sub_us_init = vec![0.0f64; n_sub * ks * W];
        let mut vc_txbr = vec![0.0f64; n_vc * REDUCE_STRIDE];
        let mut vc_rho = vec![0.0f64; n_vc * REDUCE_STRIDE];
        let mut vc_rho_init = vec![0.0f64; n_vc * W];

        let mut cols_arr = [0usize; W];
        cols_arr.copy_from_slice(cols);
        let mut floor_arr = [0.0f64; W];
        let mut bx_arr = [0.0f64; W];
        let mut ss1_arr = [0.0f64; W];
        for lane in 0..W {
            let c = cols[lane];
            floor_arr[lane] = 1e-26 * ss0[c];
            bx_arr[lane] = base_xbr[c] + peel_energy[lane];
            ss1_arr[lane] = ss1[c];
        }

        let mut shared = WaveShared::<W> {
            gamma: [0.0f64; W],
            beta: [0.0f64; W],
            init_done: AtomicBool::new(false),
            stop_wave: AtomicBool::new(false),
            all_finished: AtomicBool::new(false),
            rho: [0.0f64; W],
            done: [false; W],
            stalled: [false; W],
            hit_max: [false; W],
            iters: [0usize; W],
            rho_30: [f64::NAN; W],
            ring: [[0.0f64; WINDOW]; W],
        };

        let tol2 = tol * tol;
        let mut first_wave = true;
        let mut any_running = true;

        let (r_ptr_use, r_is_core_packed) = if p_len > 0 {
            (r_buf[p_len * W..].as_ptr() as usize, true)
        } else {
            (r.as_ptr() as usize, false)
        };

        let pt = BatchPtrs {
            nk,
            nl,
            ks,
            n_sub,
            n_vc,
            n_vc_large,
            stride,
            r_ptr: r_ptr_use,
            r_is_core_packed,
            cols: cols_arr,
            xt: SyncMutPtr(x_tilde.ptr()),
            rt: SyncMutPtr(r_tilde.ptr()),
            bt: SyncMutPtr(b_tilde.ptr()),
            p: SyncMutPtr(p.ptr()),
            t: SyncMutPtr(t.ptr()),
            u: SyncMutPtr(u.ptr()),
            q: SyncMutPtr(q.ptr()),
            sub_pq: SyncMutPtr(sub_pq.as_mut_ptr()),
            sub_us: SyncMutPtr(sub_us.as_mut_ptr()),
            sub_us_init: SyncMutPtr(sub_us_init.as_mut_ptr()),
            vc_txbr: SyncMutPtr(vc_txbr.as_mut_ptr()),
            vc_rho: SyncMutPtr(vc_rho.as_mut_ptr()),
            vc_rho_init: SyncMutPtr(vc_rho_init.as_mut_ptr()),
            floor: floor_arr,
            bx: bx_arr,
            ss1: ss1_arr,
            tol2,
            maxiter_rem,
            allow_stall_abort,
        };

        let mark_all_init = |b_tilde: &mut PoolF64Buf,
                             x_tilde: &mut PoolF64Buf,
                             r_tilde: &mut PoolF64Buf,
                             p: &mut PoolF64Buf,
                             t: &mut PoolF64Buf,
                             u: &mut PoolF64Buf,
                             q: &mut PoolF64Buf| {
            b_tilde.mark_initialized();
            x_tilde.mark_initialized();
            r_tilde.mark_initialized();
            p.mark_initialized();
            t.mark_initialized();
            u.mark_initialized();
            q.mark_initialized();
        };

        while any_running {
            ctx.check()?;
            let wave_len = if allow_stall_abort && first_wave { STALL_AT } else { WAVE };
            first_wave = false;
            shared.stop_wave.store(false, Ordering::Relaxed);
            shared.all_finished.store(false, Ordering::Relaxed);

            if nt <= 1 {
                let sh_ptr = &mut shared as *mut WaveShared<W> as usize;
                let res = self.run_session::<W>(&pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                if shared.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_tilde, &mut x_tilde, &mut r_tilde, &mut p, &mut t, &mut u, &mut q);
                }
                res?;
            } else if let Some(rp) = pool.rayon() {
                // Fused single-broadcast session: init + forward RHS + wave + optional backward recover.
                let sh_ptr = &mut shared as *mut WaveShared<W> as usize;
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
                        let _ = self.run_session::<W>(&pt, sh_ptr, wave_len, nt, Some(&bar), tid, None);
                    }
                });
                if mismatched.load(Ordering::Relaxed) {
                    let sh_ptr = &mut shared as *mut WaveShared<W> as usize;
                    let res = self.run_session::<W>(&pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                    if shared.init_done.load(Ordering::Acquire) {
                        mark_all_init(&mut b_tilde, &mut x_tilde, &mut r_tilde, &mut p, &mut t, &mut u, &mut q);
                    }
                    res?;
                } else if shared.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_tilde, &mut x_tilde, &mut r_tilde, &mut p, &mut t, &mut u, &mut q);
                }
            } else {
                let sh_ptr = &mut shared as *mut WaveShared<W> as usize;
                let res = self.run_session::<W>(&pt, sh_ptr, wave_len, 1, None, 0, Some(ctx));
                if shared.init_done.load(Ordering::Acquire) {
                    mark_all_init(&mut b_tilde, &mut x_tilde, &mut r_tilde, &mut p, &mut t, &mut u, &mut q);
                }
                res?;
            }

            any_running = !shared.all_finished.load(Ordering::Acquire);
            if allow_stall_abort && shared.stalled.iter().any(|&s| s) {
                break;
            }
        }

        if shared.hit_max.iter().any(|&h| h) {
            return Err(RfError::Convergence(total_maxiter));
        }

        let any_stalled = shared.stalled.iter().any(|&s| s);
        let max_iters = shared.iters.iter().copied().max().unwrap_or(0);
        if any_stalled && allow_stall_abort {
            return Ok(EisenstatOut { iters: max_iters, stalled: true, q_computed: false });
        }

        let mut q_computed = false;
        if !any_stalled {
            if let Some(q_dst) = out_q_batch.as_mut() {
                debug_assert_eq!(q_dst.len(), W * W);
                if shared.init_done.load(Ordering::Acquire) {
                    // SAFETY: `init_done == true` guarantees `b_tilde`, `x_tilde`, and `r_tilde` were fully written on `0..nk * W`.
                    let (xt_sl, bt_sl, rt_sl) = unsafe {
                        (
                            std::slice::from_raw_parts(pt.xt.0 as *const f64, nk * W),
                            std::slice::from_raw_parts(pt.bt.0 as *const f64, nk * W),
                            std::slice::from_raw_parts(pt.rt.0 as *const f64, nk * W),
                        )
                    };
                    let raw_q = crate::par::sum_chunks(pool, nk, VEC_CHUNK, W * W, |range, acc| {
                        for j in range {
                            let off = j * W;
                            let xr = &xt_sl[off..off + W];
                            let br = &bt_sl[off..off + W];
                            let rr = &rt_sl[off..off + W];
                            for a in 0..W {
                                let xa = xr[a];
                                for b in 0..W {
                                    acc[a * W + b] += xa * (br[b] + rr[b]);
                                }
                            }
                        }
                    });
                    for a in 0..W {
                        for b in a..W {
                            let v = 0.5 * (raw_q[a * W + b] + raw_q[b * W + a]);
                            let qp = if p_len > 0 { 0.5 * (q_peel[a * W + b] + q_peel[b * W + a]) } else { 0.0 };
                            q_dst[a * W + b] = v + qp;
                            q_dst[b * W + a] = v + qp;
                        }
                    }
                } else if p_len > 0 {
                    for a in 0..W {
                        for b in a..W {
                            let qp = 0.5 * (q_peel[a * W + b] + q_peel[b * W + a]);
                            q_dst[a * W + b] = qp;
                            q_dst[b * W + a] = qp;
                        }
                    }
                } else {
                    q_dst.fill(0.0);
                }
                q_computed = true;
            }
        }

        // Scatter dx * inv_sqrt_d into global x (`t` already holds backward-recovered dx).
        let any_core_iters = shared.iters.iter().any(|&it| it > 0);
        if p_len == 0 {
            if any_core_iters {
                let dx_ptr = pt.t.0 as *const f64;
                for lane in 0..W {
                    if shared.iters[lane] == 0 {
                        continue;
                    }
                    let col = cols[lane];
                    unsafe {
                        for (i, &gl) in self.large_keep.iter().enumerate() {
                            x[gl as usize * stride + col] += *dx_ptr.add(i * W + lane) * *self.inv_sqrt_d.get_unchecked(i);
                        }
                        for (a, &gs) in self.small_keep.iter().enumerate() {
                            x[gs as usize * stride + col] += *dx_ptr.add((nl + a) * W + lane) * *self.inv_sqrt_d.get_unchecked(nl + a);
                        }
                    }
                }
            }
        } else {
            let core_base = p_len * W;
            if any_core_iters {
                let dx_ptr = pt.t.0 as *const f64;
                unsafe {
                    for i in 0..nl {
                        let gl = *self.large_keep.get_unchecked(i) as usize;
                        let iv = *self.inv_sqrt_d.get_unchecked(i);
                        let src = dx_ptr.add(i * W);
                        let dst_row = core_base + i * W;
                        let x_row = gl * stride;
                        for lane in 0..W {
                            let dx = if shared.iters[lane] == 0 { 0.0 } else { *src.add(lane) * iv };
                            r_buf[dst_row + lane] = dx;
                            if dx != 0.0 {
                                x[x_row + cols[lane]] += dx;
                            }
                        }
                    }
                    for a in 0..ks {
                        let gs = *self.small_keep.get_unchecked(a) as usize;
                        let iv = *self.inv_sqrt_d.get_unchecked(nl + a);
                        let src = dx_ptr.add((nl + a) * W);
                        let dst_row = core_base + (nl + a) * W;
                        let x_row = gs * stride;
                        for lane in 0..W {
                            let dx = if shared.iters[lane] == 0 { 0.0 } else { *src.add(lane) * iv };
                            r_buf[dst_row + lane] = dx;
                            if dx != 0.0 {
                                x[x_row + cols[lane]] += dx;
                            }
                        }
                    }
                }
            } else {
                r_buf[core_base..core_base + nk * W].fill(0.0);
            }
            for k in (0..p_len).rev() {
                let st = &self.peel_steps[k];
                let u_off = k * W;
                let v_off = st.v_slot as usize * W;
                let mut val = [0.0f64; W];
                for lane in 0..W {
                    val[lane] = r_buf[u_off + lane] - st.a_uv * r_buf[v_off + lane];
                }
                if ks > 0 {
                    let su = &self.peel_s_ls[k * ks..(k + 1) * ks];
                    for a in 0..ks {
                        let sa = su[a];
                        if sa != 0.0 {
                            let s_off = core_base + (nl + a) * W;
                            for lane in 0..W {
                                val[lane] -= sa * r_buf[s_off + lane];
                            }
                        }
                    }
                }
                let x_row = st.u_global as usize * stride;
                for lane in 0..W {
                    let dx_u = val[lane] * st.inv_d;
                    r_buf[u_off + lane] = dx_u;
                    x[x_row + cols[lane]] += dx_u;
                }
            }
        }

        Ok(EisenstatOut { iters: max_iters, stalled: false, q_computed })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_session<const W: usize>(
        &self,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        #[cfg(target_arch = "x86_64")]
        if crate::par::has_avx512() {
            // SAFETY: `crate::par::has_avx512()` verified AVX-512F/DQ/VL support on this CPU.
            return unsafe { self.run_session_avx512::<W>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt) };
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            return unsafe { self.run_session_avx2::<W>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt) };
        }
        self.run_session_inner::<W, false, false>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_session_avx512<const W: usize>(
        &self,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        self.run_session_inner::<W, true, true>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_session_avx2<const W: usize>(
        &self,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        self.run_session_inner::<W, true, false>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_session_inner<const W: usize, const AVX2: bool, const AVX512: bool>(
        &self,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        let sh_raw = sh_ptr as *mut WaveShared<W>;
        let init_done = unsafe { (&*sh_raw).init_done.load(Ordering::Acquire) };
        if !init_done {
            let bt_mut = pt.bt.0;
            let xt_mut = pt.xt.0;
            let rt_mut = pt.rt.0;
            let p_mut = pt.p.0;
            let t_mut = pt.t.0;
            let u_mut = pt.u.0;
            let q_mut = pt.q.0;
            let r_const = pt.r_ptr as *const f64;
            for vc in thread_slice(0, pt.n_vc, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nk);
                let l_end = v1.min(pt.nl);
                unsafe {
                    if pt.r_is_core_packed {
                        for i in v0..v1 {
                            let iv = *self.inv_sqrt_d.get_unchecked(i);
                            let off = i * W;
                            let src = r_const.add(off);
                            let dst = bt_mut.add(off);
                            for lane in 0..W {
                                *dst.add(lane) = *src.add(lane) * iv;
                            }
                        }
                    } else {
                        for i in v0..l_end {
                            let gl = *self.large_keep.get_unchecked(i) as usize;
                            let iv = *self.inv_sqrt_d.get_unchecked(i);
                            let src = r_const.add(gl * pt.stride);
                            let off = i * W;
                            for lane in 0..W {
                                *bt_mut.add(off + lane) = *src.add(pt.cols[lane]) * iv;
                            }
                        }
                        if v1 > pt.nl {
                            let s0 = v0.max(pt.nl);
                            for j in s0..v1 {
                                let a = j - pt.nl;
                                let gs = *self.small_keep.get_unchecked(a) as usize;
                                let iv = *self.inv_sqrt_d.get_unchecked(j);
                                let src = r_const.add(gs * pt.stride);
                                let off = j * W;
                                for lane in 0..W {
                                    *bt_mut.add(off + lane) = *src.add(pt.cols[lane]) * iv;
                                }
                            }
                        }
                    }
                    let b0 = v0 * W;
                    let cnt = (v1 - v0) * W;
                    std::ptr::write_bytes(xt_mut.add(b0), 0, cnt);
                    std::ptr::write_bytes(t_mut.add(b0), 0, cnt);
                    std::ptr::write_bytes(u_mut.add(b0), 0, cnt);
                    std::ptr::write_bytes(q_mut.add(b0), 0, cnt);
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            let mut dirty_tid0 = false;
            for &st in &self.stages {
                match st {
                    WaveStage::Parallel { sc0, sc1 } => {
                        if nt > 1 && dirty_tid0 {
                            bar.expect("bar").wait();
                            dirty_tid0 = false;
                        }
                        for sc in thread_slice(sc0 as usize, sc1 as usize, tid, nt) {
                            unsafe {
                                self.fwd_rhs_sub::<W>(sc, bt_mut, pt.sub_us_init.0);
                            }
                        }
                        if nt > 1 {
                            bar.expect("bar").wait();
                        }
                    }
                    WaveStage::Serial { sc } | WaveStage::SplitSerial { sc, .. } => {
                        if tid == 0 {
                            unsafe {
                                self.fwd_rhs_sub::<W>(sc as usize, bt_mut, pt.sub_us_init.0);
                            }
                        }
                        dirty_tid0 = true;
                    }
                }
            }
            let _ = dirty_tid0;
            if tid == 0 && pt.ks > 0 {
                unsafe {
                    for sc in 0..pt.n_sub {
                        let off = sc * pt.ks * W;
                        let src = pt.sub_us_init.0.add(off);
                        for a in 0..pt.ks {
                            let dst = bt_mut.add((pt.nl + a) * W);
                            let srow = src.add(a * W);
                            for lane in 0..W {
                                *dst.add(lane) -= *srow.add(lane);
                            }
                        }
                    }
                    for a in 0..pt.ks {
                        let dst = bt_mut.add((pt.nl + a) * W);
                        for b in 0..a {
                            let v = *self.l_ss_bar.get_unchecked(a * pt.ks + b);
                            let src = bt_mut.add((pt.nl + b) * W);
                            for lane in 0..W {
                                *dst.add(lane) -= v * *src.add(lane);
                            }
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            let bt_const = bt_mut as *const f64;
            for vc in thread_slice(0, pt.n_vc, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nk);
                let mut sum = [0.0f64; W];
                unsafe {
                    for j in v0..v1 {
                        let off = j * W;
                        for lane in 0..W {
                            let bv = *bt_const.add(off + lane);
                            *rt_mut.add(off + lane) = bv;
                            *p_mut.add(off + lane) = bv;
                            sum[lane] += bv * bv;
                        }
                    }
                    let dst = pt.vc_rho_init.0.add(vc * W);
                    for lane in 0..W {
                        *dst.add(lane) = sum[lane];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            if tid == 0 {
                let sh = unsafe { &mut *sh_raw };
                let mut rho = [0.0f64; W];
                unsafe {
                    for vc in 0..pt.n_vc {
                        let src = pt.vc_rho_init.0.add(vc * W);
                        for lane in 0..W {
                            rho[lane] += *src.add(lane);
                        }
                    }
                }
                sh.rho = rho;
                let mut any_done = false;
                for lane in 0..W {
                    let rho0 = rho[lane];
                    if rho0 <= pt.floor[lane] || !(rho0 > 0.0) || !rho0.is_finite() {
                        sh.done[lane] = true;
                        any_done = true;
                    }
                }
                let all_done = sh.done.iter().all(|&d| d);
                if all_done {
                    sh.all_finished.store(true, Ordering::Release);
                } else {
                    if any_done {
                        unsafe {
                            for j in 0..pt.nk {
                                let off = j * W;
                                for lane in 0..W {
                                    if sh.done[lane] {
                                        *p_mut.add(off + lane) = 0.0;
                                    }
                                }
                            }
                        }
                    }
                    if pt.ks > 0 {
                        unsafe {
                            self.bwd_small::<W>(p_mut as *const f64, t_mut);
                        }
                    }
                }
                sh.init_done.store(true, Ordering::Release);
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
            if unsafe { (&*sh_raw).all_finished.load(Ordering::Acquire) } {
                return Ok(());
            }
        }

        self.run_wave_inner::<W, AVX2, AVX512>(pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)?;

        let finished = unsafe { (&*sh_raw).all_finished.load(Ordering::Acquire) };
        if finished {
            let should_recover = unsafe {
                let sh = &*sh_raw;
                let any_iters = sh.iters.iter().any(|&it| it > 0);
                let any_stalled = pt.allow_stall_abort && sh.stalled.iter().any(|&s| s);
                let any_hit = sh.hit_max.iter().any(|&h| h);
                any_iters && !any_stalled && !any_hit
            };
            if should_recover {
                let xt_ptr = pt.xt.0 as *const f64;
                let dx_ptr = pt.t.0;
                let mut dirty_tid0 = false;
                if pt.ks > 0 {
                    if tid == 0 {
                        unsafe {
                            self.bwd_small::<W>(xt_ptr, dx_ptr);
                        }
                    }
                    dirty_tid0 = true;
                }
                for &st in self.stages.iter().rev() {
                    match st {
                        WaveStage::Parallel { sc0, sc1 } => {
                            if nt > 1 && dirty_tid0 {
                                bar.expect("bar").wait();
                                dirty_tid0 = false;
                            }
                            for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.bwd_sub_inner::<W, false, AVX2, AVX512, false>(sc, xt_ptr as *mut f64, xt_ptr, &[0.0; W], dx_ptr, pt.ks > 0);
                                }
                            }
                            if nt > 1 {
                                bar.expect("bar").wait();
                            }
                        }
                        WaveStage::Serial { sc } | WaveStage::SplitSerial { sc, .. } => {
                            if tid == 0 {
                                unsafe {
                                    self.bwd_sub_inner::<W, true, AVX2, AVX512, false>(sc as usize, xt_ptr as *mut f64, xt_ptr, &[0.0; W], dx_ptr, pt.ks > 0);
                                }
                            }
                            dirty_tid0 = true;
                        }
                    }
                }
                let _ = dirty_tid0;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_wave_inner<const W: usize, const AVX2: bool, const AVX512: bool>(
        &self,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        let p_mut = pt.p.0;
        let p_const = pt.p.0 as *const f64;
        let rt_const = pt.rt.0 as *const f64;
        let bt_const = pt.bt.0 as *const f64;
        let sh_raw = sh_ptr as *mut WaveShared<W>;
        let has_dilu = !self.c_mid.is_empty();
        let serial_tail_sc = match self.stages.last() {
            Some(WaveStage::Serial { sc } | WaveStage::SplitSerial { sc, .. }) => Some(*sc as usize),
            _ => None,
        };
        let fuse_c0_range = match self.stages.first() {
            Some(&WaveStage::Parallel { sc0, sc1 }) => {
                let a0 = self.sub_bounds[sc0 as usize] as usize;
                let a1 = self.sub_bounds[sc1 as usize] as usize;
                if self.l_ptr[a1] == self.l_ptr[a0] {
                    Some((sc0 as usize, sc1 as usize))
                } else {
                    None
                }
            }
            _ => None,
        };
        let mut fused_p = false;
        let mut fused_beta = [0.0f64; W];
        for step_idx in 0..wave_len {
            if nt == 1 {
                if let Some(ctx) = ctx_opt {
                    if (step_idx & 7) == 7 {
                        ctx.check()?;
                    }
                }
                // SAFETY: `nt == 1` has exclusive access to `WaveShared`.
                let sh = unsafe { &*sh_raw };
                if sh.done.iter().zip(&sh.stalled).zip(&sh.hit_max).all(|((&d, &s), &h)| d || s || h) {
                    sh.all_finished.store(true, Ordering::Release);
                    break;
                }
            }

            // 1-2. Large backward sweep across stages in reverse (`t[nl..]` already holds small solution).
            // When `fused_p` is true, also computes `p[j] = rt[j] + fused_beta * p[j]` in-place (the
            // tail stage, if any, was already updated in Step 6 before the barrier).
            let mut dirty_tid0 = false;
            let skip_tail_rev = fused_p && serial_tail_sc.is_some();
            let rev_end = if skip_tail_rev { self.stages.len() - 1 } else { self.stages.len() };
            let bwd_slice = if fuse_c0_range.is_some() { &self.stages[1..rev_end] } else { &self.stages[..rev_end] };
            for &st in bwd_slice.iter().rev() {
                match st {
                    WaveStage::Parallel { sc0, sc1 } => {
                        if nt > 1 && dirty_tid0 {
                            bar.expect("bar").wait();
                            dirty_tid0 = false;
                        }
                        if fused_p {
                            for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.bwd_sub_inner::<W, false, AVX2, AVX512, true>(sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.ks > 0);
                                }
                            }
                        } else {
                            for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.bwd_sub_inner::<W, false, AVX2, AVX512, false>(sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.ks > 0);
                                }
                            }
                        }
                        if nt > 1 {
                            bar.expect("bar").wait();
                        }
                    }
                    WaveStage::Serial { sc } | WaveStage::SplitSerial { sc, .. } => {
                        if tid == 0 {
                            if fused_p {
                                unsafe {
                                    self.bwd_sub_inner::<W, true, AVX2, AVX512, true>(sc as usize, p_mut, rt_const, &fused_beta, pt.t.0, pt.ks > 0);
                                }
                            } else {
                                unsafe {
                                    self.bwd_sub_inner::<W, true, AVX2, AVX512, false>(sc as usize, p_mut, rt_const, &fused_beta, pt.t.0, pt.ks > 0);
                                }
                            }
                        }
                        dirty_tid0 = true;
                    }
                }
            }

            if let Some((c0_sc0, c0_sc1)) = fuse_c0_range {
                if nt > 1 && dirty_tid0 {
                    bar.expect("bar").wait();
                    dirty_tid0 = false;
                }
                match (has_dilu, fused_p) {
                    (true, true) => {
                        for sc in (c0_sc0 + tid..c0_sc1).step_by(nt) {
                            unsafe {
                                self.bwd_fwd_c0_inner::<W, true, AVX2, AVX512, true>(
                                    sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0, pt.ks > 0,
                                );
                            }
                        }
                    }
                    (true, false) => {
                        for sc in (c0_sc0 + tid..c0_sc1).step_by(nt) {
                            unsafe {
                                self.bwd_fwd_c0_inner::<W, true, AVX2, AVX512, false>(
                                    sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0, pt.ks > 0,
                                );
                            }
                        }
                    }
                    (false, true) => {
                        for sc in (c0_sc0 + tid..c0_sc1).step_by(nt) {
                            unsafe {
                                self.bwd_fwd_c0_inner::<W, false, AVX2, AVX512, true>(
                                    sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0, pt.ks > 0,
                                );
                            }
                        }
                    }
                    (false, false) => {
                        for sc in (c0_sc0 + tid..c0_sc1).step_by(nt) {
                            unsafe {
                                self.bwd_fwd_c0_inner::<W, false, AVX2, AVX512, false>(
                                    sc, p_mut, rt_const, &fused_beta, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0, pt.ks > 0,
                                );
                            }
                        }
                    }
                }
                if nt > 1 {
                    bar.expect("bar").wait();
                }
            }

            // 3. Large forward sweep `(I + L_bar) u = p + c_mid * t`, setting `q = t + u` and accumulating `sub_pq`, `sub_us`.
            let fwd_slice = if fuse_c0_range.is_some() { &self.stages[1..] } else { &self.stages[..] };
            for &st in fwd_slice {
                match st {
                    WaveStage::Parallel { sc0, sc1 } => {
                        if nt > 1 && dirty_tid0 {
                            bar.expect("bar").wait();
                            dirty_tid0 = false;
                        }
                        if has_dilu {
                            for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.fwd_sub_inner::<W, true, false, AVX2, AVX512>(sc, p_const, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0);
                                }
                            }
                        } else {
                            for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.fwd_sub_inner::<W, false, false, AVX2, AVX512>(sc, p_const, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0);
                                }
                            }
                        }
                        if nt > 1 {
                            bar.expect("bar").wait();
                        }
                    }
                    WaveStage::Serial { sc } => {
                        if tid == 0 {
                            if has_dilu {
                                unsafe {
                                    self.fwd_sub_inner::<W, true, false, AVX2, AVX512>(sc as usize, p_const, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0);
                                }
                            } else {
                                unsafe {
                                    self.fwd_sub_inner::<W, false, false, AVX2, AVX512>(sc as usize, p_const, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0);
                                }
                            }
                        }
                        dirty_tid0 = true;
                    }
                    WaveStage::SplitSerial { sc, pre_sc0, pre_sc1 } => {
                        if nt > 1 && dirty_tid0 {
                            bar.expect("bar").wait();
                        }
                        // Both `nt == 1` and `nt > 1` execute the exact two-pass prefix/internal split
                        // so floating-point accumulation order stays bit-identical across thread counts.
                        if has_dilu {
                            for psc in (pre_sc0 as usize + tid..pre_sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.fwd_sub_prefix_inner::<W, true, AVX2, AVX512>(psc, p_const, pt.t.0 as *const f64, pt.u.0);
                                }
                            }
                        } else {
                            for psc in (pre_sc0 as usize + tid..pre_sc1 as usize).step_by(nt) {
                                unsafe {
                                    self.fwd_sub_prefix_inner::<W, false, AVX2, AVX512>(psc, p_const, pt.t.0 as *const f64, pt.u.0);
                                }
                            }
                        }
                        if nt > 1 {
                            bar.expect("bar").wait();
                        }
                        if tid == 0 {
                            unsafe {
                                self.fwd_sub_inner::<W, false, true, AVX2, AVX512>(sc as usize, p_const, pt.t.0, pt.u.0, pt.q.0, pt.sub_pq.0, pt.sub_us.0);
                            }
                        }
                        dirty_tid0 = true;
                    }
                }
            }

            // 4. Thread 0 reduces `sub_pq`/`sub_us`, finishes small forward `u_s`, `q[nl..]`, `pq`, and computes `gamma`.
            if tid == 0 {
                // SAFETY: only tid 0 accesses `WaveShared` fields between barriers.
                unsafe {
                    self.finish_pq_gamma::<W>(pt, &mut *sh_raw);
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 5. Parallel vector update `x_tilde += gamma p`, `r_tilde -= gamma q`, accumulate `vc_txbr`, `vc_rho`.
            // SAFETY: all threads finished barrier after step 4 wrote `gamma`.
            let gamma = unsafe { (*sh_raw).gamma };
            for vc in thread_slice(0, pt.n_vc, tid, nt) {
                unsafe {
                    vec_update_dot_chunk_inner::<W, AVX2>(vc, pt.nk, pt.xt.0, pt.rt.0, bt_const, p_const, pt.q.0, &gamma, pt.vc_txbr.0, pt.vc_rho.0);
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 6. Thread 0 reduces `vc_txbr` and `vc_rho`, checks convergence & stall, computes `beta`,
            // updates `p[nl..]` + `bwd_small`, and on continuing intra-wave steps fuses tail `bwd_sub` before barrier.
            if tid == 0 {
                // SAFETY: only tid 0 accesses `WaveShared` fields between barriers.
                unsafe {
                    self.check_converge_beta::<W>(pt, &mut *sh_raw, step_idx + 1 == wave_len);
                    let sh = &*sh_raw;
                    let finished = sh.all_finished.load(Ordering::Relaxed);
                    if !finished {
                        let beta = sh.beta;
                        if pt.ks > 0 {
                            for j in pt.nl..pt.nk {
                                let off = j * W;
                                for l in 0..W {
                                    let pv = if AVX2 {
                                        beta[l].mul_add(*p_mut.add(off + l), *rt_const.add(off + l))
                                    } else {
                                        *rt_const.add(off + l) + beta[l] * *p_mut.add(off + l)
                                    };
                                    *p_mut.add(off + l) = pv;
                                }
                            }
                            self.bwd_small::<W>(p_const, pt.t.0);
                        }
                        if !sh.stop_wave.load(Ordering::Relaxed) {
                            if let Some(tail_sc) = serial_tail_sc {
                                self.bwd_sub_inner::<W, true, AVX2, AVX512, true>(tail_sc, p_mut, rt_const, &beta, pt.t.0, pt.ks > 0);
                            }
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // SAFETY: atomic reads after Step 6 barrier.
            let sh = unsafe { &*sh_raw };
            if sh.all_finished.load(Ordering::Acquire) {
                break;
            }
            if sh.stop_wave.load(Ordering::Acquire) {
                // 7. End of wave: update remaining large `p = r_tilde + beta * p` before yielding to caller.
                let beta = sh.beta;
                for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                    unsafe {
                        update_p_chunk_inner::<W, AVX2>(vc, pt.nl, p_mut, rt_const, &beta);
                    }
                }
                if nt > 1 {
                    bar.expect("bar").wait();
                }
                break;
            }
            fused_p = true;
            fused_beta = sh.beta;
        }
        Ok(())
    }

    #[inline(always)]
    unsafe fn fwd_rhs_sub<const W: usize>(&self, sc: usize, b_ptr: *mut f64, sub_us_ptr: *mut f64) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            unsafe {
                self.fwd_rhs_sub_avx2::<W>(sc, b_ptr, sub_us_ptr);
            }
            return;
        }
        unsafe {
            self.fwd_rhs_sub_inner::<W>(sc, b_ptr, sub_us_ptr);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn fwd_rhs_sub_avx2<const W: usize>(&self, sc: usize, b_ptr: *mut f64, sub_us_ptr: *mut f64) {
        unsafe {
            self.fwd_rhs_sub_inner::<W>(sc, b_ptr, sub_us_ptr);
        }
    }

    #[inline(always)]
    unsafe fn fwd_rhs_sub_inner<const W: usize>(&self, sc: usize, b_ptr: *mut f64, sub_us_ptr: *mut f64) {
        debug_assert!(W <= 4);
        let (a0, a1) = unsafe { (*self.sub_bounds.get_unchecked(sc) as usize, *self.sub_bounds.get_unchecked(sc + 1) as usize) };
        let ks = self.small_keep.len();
        let mut us_arr = [std::mem::MaybeUninit::<f64>::uninit(); 64 * 4];
        let mut us_vec = if ks > 64 { vec![0.0f64; ks * W] } else { Vec::new() };
        if ks > 0 && ks <= 64 {
            us_arr[..ks * W].fill(std::mem::MaybeUninit::new(0.0));
        }
        unsafe {
            for j in a0..a1 {
                let mut s = [0.0f64; W];
                let bj = b_ptr.add(j * W);
                for l in 0..W {
                    s[l] = *bj.add(l);
                }
                let p0 = *self.l_ptr.get_unchecked(j) as usize;
                let p1 = *self.l_ptr.get_unchecked(j + 1) as usize;
                for e in p0..p1 {
                    let col = *self.l_col.get_unchecked(e) as usize;
                    let v = *self.l_val.get_unchecked(e);
                    let bc = b_ptr.add(col * W);
                    for l in 0..W {
                        s[l] -= v * *bc.add(l);
                    }
                }
                for l in 0..W {
                    *bj.add(l) = s[l];
                }
                if ks > 0 {
                    let row = self.s_ls_bar.as_ptr().add(j * self.ks_pad);
                    if ks <= 64 {
                        let us_ptr = us_arr.as_mut_ptr().cast::<f64>();
                        for a in 0..ks {
                            let va = *row.add(a);
                            let urow = us_ptr.add(a * W);
                            for l in 0..W {
                                *urow.add(l) += va * s[l];
                            }
                        }
                    } else {
                        for a in 0..ks {
                            let va = *row.add(a);
                            let off = a * W;
                            for l in 0..W {
                                us_vec[off + l] += va * s[l];
                            }
                        }
                    }
                }
            }
            if ks > 0 {
                let dst = sub_us_ptr.add(sc * ks * W);
                if ks <= 64 {
                    std::ptr::copy_nonoverlapping(us_arr.as_ptr().cast::<f64>(), dst, ks * W);
                } else {
                    std::ptr::copy_nonoverlapping(us_vec.as_ptr(), dst, ks * W);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn bwd_small<const W: usize>(&self, rhs_ptr: *const f64, t_ptr: *mut f64) {
        let nl = self.large_keep.len();
        let ks = self.small_keep.len();
        unsafe {
            for a in (0..ks).rev() {
                let mut s = [0.0f64; W];
                let pa = rhs_ptr.add((nl + a) * W);
                for l in 0..W {
                    s[l] = *pa.add(l);
                }
                for b in (a + 1)..ks {
                    let v = self.l_ss_bar[b * ks + a];
                    let tb = t_ptr.add((nl + b) * W);
                    for l in 0..W {
                        s[l] -= v * *tb.add(l);
                    }
                }
                let ta = t_ptr.add((nl + a) * W);
                for l in 0..W {
                    *ta.add(l) = s[l];
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_sub_avx2_w2_inner<const REV: bool, const V4: usize, const TAIL2: bool, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `t_ptr` up to `(nl + ks) * 2`,
        // and `s_ls_bar` rows zero-padded in `ks..ks_pad`.
        unsafe {
            let mut ts0 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let mut ts1 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let ts0_p = ts0.as_mut_ptr().cast::<f64>();
            let ts1_p = ts1.as_mut_ptr().cast::<f64>();
            if V4 >= 1 || TAIL2 {
                if ks > 0 {
                    let ts = t_ptr.add(nl * 2);
                    for a in 0..ks {
                        *ts0_p.add(a) = *ts.add(a * 2);
                        *ts1_p.add(a) = *ts.add(a * 2 + 1);
                    }
                }
                for a in ks..ks_pad {
                    *ts0_p.add(a) = 0.0;
                    *ts1_p.add(a) = 0.0;
                }
            }
            let mut ts0_v = [_mm256_setzero_pd(); 4];
            let mut ts1_v = [_mm256_setzero_pd(); 4];
            if V4 >= 1 && V4 <= 4 {
                for v in 0..V4 {
                    ts0_v[v] = _mm256_load_pd(ts0_p.add(v * 4));
                    ts1_v[v] = _mm256_load_pd(ts1_p.add(v * 4));
                }
            }
            let ts0_t2 = if TAIL2 && V4 <= 4 { _mm_loadu_pd(ts0_p.add(V4 * 4)) } else { _mm_setzero_pd() };
            let ts1_t2 = if TAIL2 && V4 <= 4 { _mm_loadu_pd(ts1_p.add(V4 * 4)) } else { _mm_setzero_pd() };
            let beta_v = if FUSE_P { _mm_loadu_pd(beta.as_ptr()) } else { _mm_setzero_pd() };
            let mut p0_carry = if !REV && a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            macro_rules! bwd_row_w2 {
                ($j:expr) => {{
                    let j = $j;
                    if (V4 >= 1 || TAIL2) && j + 4 < a1 {
                        _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                    }
                    let mut s = if FUSE_P {
                        let pj = _mm_fmadd_pd(beta_v, _mm_loadu_pd(rhs_ptr.add(j * 2)), _mm_loadu_pd(rt_ptr.add(j * 2)));
                        _mm_storeu_pd(rhs_ptr.add(j * 2), pj);
                        pj
                    } else {
                        _mm_loadu_pd(rhs_ptr.add(j * 2))
                    };
                    if V4 >= 1 && V4 <= 4 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let rv0 = crate::par::loadu_pd256(row);
                        let mut d0 = _mm256_mul_pd(rv0, ts0_v[0]);
                        let mut d1 = _mm256_mul_pd(rv0, ts1_v[0]);
                        for v in 1..V4 {
                            let rv = crate::par::loadu_pd256(row.add(v * 4));
                            d0 = _mm256_fmadd_pd(rv, ts0_v[v], d0);
                            d1 = _mm256_fmadd_pd(rv, ts1_v[v], d1);
                        }
                        let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
                        let mut sum = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
                        if TAIL2 {
                            let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                            let t0 = _mm_mul_pd(rv2, ts0_t2);
                            let t1 = _mm_mul_pd(rv2, ts1_t2);
                            sum = _mm_add_pd(sum, _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1)));
                        }
                        s = _mm_sub_pd(s, sum);
                    } else if V4 == 0 && TAIL2 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let rv2 = _mm_loadu_pd(row);
                        let t0 = _mm_mul_pd(rv2, ts0_t2);
                        let t1 = _mm_mul_pd(rv2, ts1_t2);
                        s = _mm_sub_pd(s, _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1)));
                    } else if V4 == 5 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let mut d0 = _mm256_setzero_pd();
                        let mut d1 = _mm256_setzero_pd();
                        let mut a = 0usize;
                        while a < ks_pad {
                            let rv = crate::par::loadu_pd256(row.add(a));
                            d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(a)), d0);
                            d1 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts1_p.add(a)), d1);
                            a += 4;
                        }
                        let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
                        let sum = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
                        s = _mm_sub_pd(s, sum);
                    }
                    let (p0, p1) = if !REV {
                        let p0 = p0_carry;
                        let p1 = *u_ptr.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*u_ptr.add(j) as usize, *u_ptr.add(j + 1) as usize)
                    };
                    let len = p1 - p0;
                    if len < 4 {
                        if !REV && nl > 32_768 {
                            _mm_prefetch(t_ptr.add((*u_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            if len >= 2 {
                                _mm_prefetch(t_ptr.add((*u_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                        if len == 1 {
                            let c0 = *u_col.add(p0) as usize;
                            s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                        } else if len >= 2 {
                            let c0 = *u_col.add(p0) as usize;
                            let c1 = *u_col.add(p0 + 1) as usize;
                            let s0 = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                            let s1 = _mm_mul_pd(_mm_loaddup_pd(u_val.add(p0 + 1)), _mm_loadu_pd(t_ptr.add(c1 * 2)));
                            s = _mm_sub_pd(s0, s1);
                            if len == 3 {
                                let c2 = *u_col.add(p0 + 2) as usize;
                                s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0 + 2)), _mm_loadu_pd(t_ptr.add(c2 * 2)), s);
                            }
                        }
                    } else {
                        let mut s0 = s;
                        let mut s1 = _mm_setzero_pd();
                        let mut s2 = _mm_setzero_pd();
                        let mut s3 = _mm_setzero_pd();
                        let mut e = p0;
                        while e + 4 <= p1 {
                            if nl > 32_768 && (!REV || e + 10 < p1) {
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                            let c0 = *u_col.add(e) as usize;
                            let c1 = *u_col.add(e + 1) as usize;
                            let c2 = *u_col.add(e + 2) as usize;
                            let c3 = *u_col.add(e + 3) as usize;
                            let v0 = _mm_loaddup_pd(u_val.add(e));
                            let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                            let v2 = _mm_loaddup_pd(u_val.add(e + 2));
                            let v3 = _mm_loaddup_pd(u_val.add(e + 3));
                            let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                            let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                            let tc2 = _mm_loadu_pd(t_ptr.add(c2 * 2));
                            let tc3 = _mm_loadu_pd(t_ptr.add(c3 * 2));
                            s0 = _mm_fnmadd_pd(v0, tc0, s0);
                            s1 = _mm_fnmadd_pd(v1, tc1, s1);
                            s2 = _mm_fnmadd_pd(v2, tc2, s2);
                            s3 = _mm_fnmadd_pd(v3, tc3, s3);
                            e += 4;
                        }
                        while e + 2 <= p1 {
                            if nl > 32_768 && (!REV || e + 8 < p1) {
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                            let c0 = *u_col.add(e) as usize;
                            let c1 = *u_col.add(e + 1) as usize;
                            let v0 = _mm_loaddup_pd(u_val.add(e));
                            let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                            let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                            let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                            s0 = _mm_fnmadd_pd(v0, tc0, s0);
                            s1 = _mm_fnmadd_pd(v1, tc1, s1);
                            e += 2;
                        }
                        s = _mm_add_pd(_mm_add_pd(s0, s1), _mm_add_pd(s2, s3));
                        if e < p1 {
                            let c = *u_col.add(e) as usize;
                            let v = _mm_loaddup_pd(u_val.add(e));
                            let tc = _mm_loadu_pd(t_ptr.add(c * 2));
                            s = _mm_fnmadd_pd(v, tc, s);
                        }
                    }
                    _mm_storeu_pd(t_ptr.add(j * 2), s);
                }};
            }
            if REV {
                for j in (a0..a1).rev() {
                    bwd_row_w2!(j);
                }
            } else {
                for j in a0..a1 {
                    bwd_row_w2!(j);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_sub_avx2_w2<const REV: bool, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::bwd_sub_avx2_w2_inner::<REV, $v4, $t2, FUSE_P>(
                        s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_sub_avx512_w2_inner<const REV: bool, const KS_MODE: u8, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks >= 1 && ks <= 16 && ks <= ks_pad && (KS_MODE != 2 || ks_pad >= 10));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `t_ptr` up to `(nl + ks) * 2`, and `1 <= ks <= 16`.
        unsafe {
            let mut ts_arr = [0.0f64; 32];
            let ts = t_ptr.add(nl * 2);
            for a in 0..ks {
                ts_arr[a * 2] = *ts.add(a * 2);
                ts_arr[a * 2 + 1] = *ts.add(a * 2 + 1);
            }
            let mut te0 = [0.0f64; 8];
            let mut to0 = [0.0f64; 8];
            for i in 0..4 {
                te0[i * 2] = ts_arr[i * 4];
                te0[i * 2 + 1] = ts_arr[i * 4 + 1];
                to0[i * 2] = ts_arr[i * 4 + 2];
                to0[i * 2 + 1] = ts_arr[i * 4 + 3];
            }
            let ts_even0 = _mm512_loadu_pd(te0.as_ptr());
            let ts_odd0 = _mm512_loadu_pd(to0.as_ptr());
            let ts_8 = if KS_MODE == 2 { _mm_loadu_pd(ts_arr.as_ptr().add(16)) } else { _mm_setzero_pd() };
            let ts_9 = if KS_MODE == 2 { _mm_loadu_pd(ts_arr.as_ptr().add(18)) } else { _mm_setzero_pd() };
            let mut te1 = [0.0f64; 8];
            let mut to1 = [0.0f64; 8];
            if KS_MODE == 3 {
                for i in 0..4 {
                    te1[i * 2] = ts_arr[16 + i * 4];
                    te1[i * 2 + 1] = ts_arr[16 + i * 4 + 1];
                    to1[i * 2] = ts_arr[16 + i * 4 + 2];
                    to1[i * 2 + 1] = ts_arr[16 + i * 4 + 3];
                }
            }
            let ts_even1 = if KS_MODE == 3 { _mm512_loadu_pd(te1.as_ptr()) } else { _mm512_setzero_pd() };
            let ts_odd1 = if KS_MODE == 3 { _mm512_loadu_pd(to1.as_ptr()) } else { _mm512_setzero_pd() };
            let k0: u8 = if KS_MODE == 1 { ((1u16 << ks) - 1) as u8 } else { 0xFF };
            let k1: u8 = if KS_MODE == 3 { ((1u16 << (ks - 8)) - 1) as u8 } else { 0 };
            let beta_v = if FUSE_P { _mm_loadu_pd(beta.as_ptr()) } else { _mm_setzero_pd() };
            let mut p0_carry = if !REV && a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            macro_rules! bwd_row_w2_512 {
                ($j:expr) => {{
                    let j = $j;
                    if j + 4 < a1 {
                        _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                    }
                    let mut s = if FUSE_P {
                        let pj = _mm_fmadd_pd(beta_v, _mm_loadu_pd(rhs_ptr.add(j * 2)), _mm_loadu_pd(rt_ptr.add(j * 2)));
                        _mm_storeu_pd(rhs_ptr.add(j * 2), pj);
                        pj
                    } else {
                        _mm_loadu_pd(rhs_ptr.add(j * 2))
                    };
                    let row = s_ls_bar.add(j * ks_pad);
                    let rv0 = if KS_MODE == 1 { _mm512_maskz_loadu_pd(k0, row) } else { _mm512_loadu_pd(row) };
                    let rv0_e = _mm512_movedup_pd(rv0);
                    let rv0_o = _mm512_unpackhi_pd(rv0, rv0);
                    let mut acc = _mm512_fmadd_pd(rv0_o, ts_odd0, _mm512_mul_pd(rv0_e, ts_even0));
                    let s89 = if KS_MODE == 2 {
                        let rv89 = _mm_loadu_pd(row.add(8));
                        _mm_fmadd_pd(_mm_unpackhi_pd(rv89, rv89), ts_9, _mm_mul_pd(_mm_movedup_pd(rv89), ts_8))
                    } else {
                        if KS_MODE == 3 {
                            let rv1 = _mm512_maskz_loadu_pd(k1, row.add(8));
                            let rv1_e = _mm512_movedup_pd(rv1);
                            let rv1_o = _mm512_unpackhi_pd(rv1, rv1);
                            acc = _mm512_fmadd_pd(rv1_e, ts_even1, acc);
                            acc = _mm512_fmadd_pd(rv1_o, ts_odd1, acc);
                        }
                        _mm_setzero_pd()
                    };
                    let a256 = _mm256_add_pd(_mm512_castpd512_pd256(acc), _mm512_extractf64x4_pd::<1>(acc));
                    let mut sum = _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd::<1>(a256));
                    if KS_MODE == 2 {
                        sum = _mm_add_pd(sum, s89);
                    }
                    s = _mm_sub_pd(s, sum);

                    let (p0, p1) = if !REV {
                        let p0 = p0_carry;
                        let p1 = *u_ptr.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*u_ptr.add(j) as usize, *u_ptr.add(j + 1) as usize)
                    };
                    let len = p1 - p0;
                    if len < 4 {
                        if !REV && nl > 32_768 {
                            _mm_prefetch(t_ptr.add((*u_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            if len >= 2 {
                                _mm_prefetch(t_ptr.add((*u_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                        if len == 1 {
                            let c0 = *u_col.add(p0) as usize;
                            s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                        } else if len >= 2 {
                            let c0 = *u_col.add(p0) as usize;
                            let c1 = *u_col.add(p0 + 1) as usize;
                            let s0 = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                            let s1 = _mm_mul_pd(_mm_loaddup_pd(u_val.add(p0 + 1)), _mm_loadu_pd(t_ptr.add(c1 * 2)));
                            s = _mm_sub_pd(s0, s1);
                            if len == 3 {
                                let c2 = *u_col.add(p0 + 2) as usize;
                                s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0 + 2)), _mm_loadu_pd(t_ptr.add(c2 * 2)), s);
                            }
                        }
                    } else {
                        let mut s0 = s;
                        let mut s1 = _mm_setzero_pd();
                        let mut s2 = _mm_setzero_pd();
                        let mut s3 = _mm_setzero_pd();
                        let mut e = p0;
                        while e + 4 <= p1 {
                            if nl > 32_768 && (!REV || e + 10 < p1) {
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                            let c0 = *u_col.add(e) as usize;
                            let c1 = *u_col.add(e + 1) as usize;
                            let c2 = *u_col.add(e + 2) as usize;
                            let c3 = *u_col.add(e + 3) as usize;
                            let v0 = _mm_loaddup_pd(u_val.add(e));
                            let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                            let v2 = _mm_loaddup_pd(u_val.add(e + 2));
                            let v3 = _mm_loaddup_pd(u_val.add(e + 3));
                            let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                            let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                            let tc2 = _mm_loadu_pd(t_ptr.add(c2 * 2));
                            let tc3 = _mm_loadu_pd(t_ptr.add(c3 * 2));
                            s0 = _mm_fnmadd_pd(v0, tc0, s0);
                            s1 = _mm_fnmadd_pd(v1, tc1, s1);
                            s2 = _mm_fnmadd_pd(v2, tc2, s2);
                            s3 = _mm_fnmadd_pd(v3, tc3, s3);
                            e += 4;
                        }
                        while e + 2 <= p1 {
                            if nl > 32_768 && (!REV || e + 8 < p1) {
                                _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                            let c0 = *u_col.add(e) as usize;
                            let c1 = *u_col.add(e + 1) as usize;
                            let v0 = _mm_loaddup_pd(u_val.add(e));
                            let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                            let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                            let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                            s0 = _mm_fnmadd_pd(v0, tc0, s0);
                            s1 = _mm_fnmadd_pd(v1, tc1, s1);
                            e += 2;
                        }
                        s = _mm_add_pd(_mm_add_pd(s0, s1), _mm_add_pd(s2, s3));
                        if e < p1 {
                            let c = *u_col.add(e) as usize;
                            let v = _mm_loaddup_pd(u_val.add(e));
                            let tc = _mm_loadu_pd(t_ptr.add(c * 2));
                            s = _mm_fnmadd_pd(v, tc, s);
                        }
                    }
                    _mm_storeu_pd(t_ptr.add(j * 2), s);
                }};
            }
            if REV {
                for j in (a0..a1).rev() {
                    bwd_row_w2_512!(j);
                }
            } else {
                for j in a0..a1 {
                    bwd_row_w2_512!(j);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_sub_avx512_w2<const REV: bool, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        if ks >= 1 && ks <= 8 {
            unsafe {
                Self::bwd_sub_avx512_w2_inner::<REV, 1, FUSE_P>(
                    s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                );
            }
        } else if ks <= 10 {
            unsafe {
                Self::bwd_sub_avx512_w2_inner::<REV, 2, FUSE_P>(
                    s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                );
            }
        } else if ks <= 16 {
            unsafe {
                Self::bwd_sub_avx512_w2_inner::<REV, 3, FUSE_P>(
                    s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                );
            }
        } else {
            unsafe {
                Self::bwd_sub_avx2_w2::<REV, FUSE_P>(
                    s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_sub_avx2_w1_inner<const REV: bool, const V4: usize, const TAIL2: bool, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 1],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `t_ptr` up to `nl + ks`,
        // and `s_ls_bar` rows zero-padded in `ks..ks_pad`.
        unsafe {
            let mut ts0 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let ts0_p = ts0.as_mut_ptr().cast::<f64>();
            if V4 >= 1 || TAIL2 {
                if ks > 0 {
                    let ts = t_ptr.add(nl);
                    std::ptr::copy_nonoverlapping(ts, ts0_p, ks);
                }
                for a in ks..ks_pad {
                    *ts0_p.add(a) = 0.0;
                }
            }
            let mut ts0_v = [_mm256_setzero_pd(); 4];
            if V4 >= 1 && V4 <= 4 {
                for v in 0..V4 {
                    ts0_v[v] = _mm256_load_pd(ts0_p.add(v * 4));
                }
            }
            let ts0_t2 = if TAIL2 && V4 <= 4 { _mm_loadu_pd(ts0_p.add(V4 * 4)) } else { _mm_setzero_pd() };
            let beta0 = beta[0];
            let mut p0_carry = if !REV && a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            macro_rules! bwd_row_w1 {
                ($j:expr) => {{
                    let j = $j;
                    let mut s = if FUSE_P {
                        let pj = beta0.mul_add(*rhs_ptr.add(j), *rt_ptr.add(j));
                        *rhs_ptr.add(j) = pj;
                        pj
                    } else {
                        *rhs_ptr.add(j)
                    };
                    if V4 >= 1 && V4 <= 4 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let mut d0 = _mm256_setzero_pd();
                        for v in 0..V4 {
                            let rv = crate::par::loadu_pd256(row.add(v * 4));
                            d0 = _mm256_fmadd_pd(rv, ts0_v[v], d0);
                        }
                        let mut h128 = _mm_add_pd(_mm256_castpd256_pd128(d0), _mm256_extractf128_pd::<1>(d0));
                        if TAIL2 {
                            let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                            h128 = _mm_fmadd_pd(rv2, ts0_t2, h128);
                        }
                        let sum128 = _mm_add_sd(h128, _mm_unpackhi_pd(h128, h128));
                        s -= _mm_cvtsd_f64(sum128);
                    } else if V4 == 0 && TAIL2 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let prod = _mm_mul_pd(_mm_loadu_pd(row), ts0_t2);
                        let sum128 = _mm_add_sd(prod, _mm_unpackhi_pd(prod, prod));
                        s -= _mm_cvtsd_f64(sum128);
                    } else if V4 == 5 {
                        let row = s_ls_bar.add(j * ks_pad);
                        let mut d0 = _mm256_setzero_pd();
                        let mut a = 0usize;
                        while a < ks_pad {
                            let rv = crate::par::loadu_pd256(row.add(a));
                            d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(a)), d0);
                            a += 4;
                        }
                        let h128 = _mm_add_pd(_mm256_castpd256_pd128(d0), _mm256_extractf128_pd::<1>(d0));
                        let sum128 = _mm_add_sd(h128, _mm_unpackhi_pd(h128, h128));
                        s -= _mm_cvtsd_f64(sum128);
                    }
                    let (p0, p1) = if !REV {
                        let p0 = p0_carry;
                        let p1 = *u_ptr.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*u_ptr.add(j) as usize, *u_ptr.add(j + 1) as usize)
                    };
                    let mut s0 = s;
                    let mut s1 = 0.0f64;
                    let mut e = p0;
                    while e + 2 <= p1 {
                        std::arch::x86_64::_mm_prefetch(
                            t_ptr.add(*u_col.add(e + 8) as usize).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                        let c0 = *u_col.add(e) as usize;
                        let c1 = *u_col.add(e + 1) as usize;
                        s0 -= *u_val.add(e) * *t_ptr.add(c0);
                        s1 -= *u_val.add(e + 1) * *t_ptr.add(c1);
                        e += 2;
                    }
                    if !REV && p1 - p0 < 2 {
                        std::arch::x86_64::_mm_prefetch(
                            t_ptr.add(*u_col.add(p0 + 8) as usize).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    s = s0 + s1;
                    if e < p1 {
                        let c = *u_col.add(e) as usize;
                        s -= *u_val.add(e) * *t_ptr.add(c);
                    }
                    *t_ptr.add(j) = s;
                }};
            }
            if REV {
                for j in (a0..a1).rev() {
                    bwd_row_w1!(j);
                }
            } else {
                for j in a0..a1 {
                    bwd_row_w1!(j);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_sub_avx2_w1<const REV: bool, const FUSE_P: bool>(
        s_ls_bar: *const f64,
        ks: usize,
        ks_pad: usize,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 1],
        t_ptr: *mut f64,
        nl: usize,
        a0: usize,
        a1: usize,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::bwd_sub_avx2_w1_inner::<REV, $v4, $t2, FUSE_P>(
                        s_ls_bar, ks, ks_pad, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, nl, a0, a1,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_avx2_w2_inner<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool, const V4: usize, const TAIL2: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `ks_pad <= 64`,
        // and valid `sub_pq_ptr` / `sub_us_ptr` slices for color sub-chunk `sc`.
        unsafe {
            let mut pq_sc = _mm_setzero_pd();
            let mut us0 = [_mm256_setzero_pd(); 4];
            let mut us1 = [_mm256_setzero_pd(); 4];
            let mut us0_t2 = _mm_setzero_pd();
            let mut us1_t2 = _mm_setzero_pd();
            let mut us0_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let mut us1_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let us0_buf_p = us0_buf.as_mut_ptr().cast::<f64>();
            let us1_buf_p = us1_buf.as_mut_ptr().cast::<f64>();
            if V4 == 5 {
                std::ptr::write_bytes(us0_buf_p, 0, ks_pad);
                std::ptr::write_bytes(us1_buf_p, 0, ks_pad);
            }
            let mut p0_carry = if !FROM_U && HAS_L && a0 < a1 { *l_start.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                let pj = _mm_loadu_pd(p_ptr.add(j * 2));
                let tj = _mm_loadu_pd(t_ptr.add(j * 2));
                let mut uj = if FROM_U {
                    _mm_loadu_pd(u_ptr_vec.add(j * 2))
                } else if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                if HAS_L {
                    let (p0, p1) = if !FROM_U {
                        let p0 = p0_carry;
                        let p1 = *l_start.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*l_start.add(j) as usize, *l_end.add(j) as usize)
                    };
                    let len = p1 - p0;
                    if len < 4 {
                        if !FROM_U && nl > 32_768 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            if len >= 2 {
                                _mm_prefetch(u_ptr_vec.add((*l_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                        if len == 1 {
                            let c0 = *l_col.add(p0) as usize;
                            uj = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0)), _mm_loadu_pd(u_ptr_vec.add(c0 * 2)), uj);
                        } else if len >= 2 {
                            let c0 = *l_col.add(p0) as usize;
                            let c1 = *l_col.add(p0 + 1) as usize;
                            let u0_s = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0)), _mm_loadu_pd(u_ptr_vec.add(c0 * 2)), uj);
                            let u1_s = _mm_mul_pd(_mm_loaddup_pd(l_val.add(p0 + 1)), _mm_loadu_pd(u_ptr_vec.add(c1 * 2)));
                            uj = _mm_sub_pd(u0_s, u1_s);
                            if len == 3 {
                                let c2 = *l_col.add(p0 + 2) as usize;
                                uj = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0 + 2)), _mm_loadu_pd(u_ptr_vec.add(c2 * 2)), uj);
                            }
                        }
                    } else {
                        let mut u0_s = uj;
                        let mut u1_s = _mm_setzero_pd();
                        let mut u2_s = _mm_setzero_pd();
                        let mut u3_s = _mm_setzero_pd();
                        let mut e = p0;
                        while e + 4 <= p1 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            let c0 = *l_col.add(e) as usize;
                            let c1 = *l_col.add(e + 1) as usize;
                            let c2 = *l_col.add(e + 2) as usize;
                            let c3 = *l_col.add(e + 3) as usize;
                            let v0 = _mm_loaddup_pd(l_val.add(e));
                            let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                            let v2 = _mm_loaddup_pd(l_val.add(e + 2));
                            let v3 = _mm_loaddup_pd(l_val.add(e + 3));
                            let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                            let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                            let uc2 = _mm_loadu_pd(u_ptr_vec.add(c2 * 2));
                            let uc3 = _mm_loadu_pd(u_ptr_vec.add(c3 * 2));
                            u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                            u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                            u2_s = _mm_fnmadd_pd(v2, uc2, u2_s);
                            u3_s = _mm_fnmadd_pd(v3, uc3, u3_s);
                            e += 4;
                        }
                        while e + 2 <= p1 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            let c0 = *l_col.add(e) as usize;
                            let c1 = *l_col.add(e + 1) as usize;
                            let v0 = _mm_loaddup_pd(l_val.add(e));
                            let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                            let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                            let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                            u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                            u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                            e += 2;
                        }
                        uj = _mm_add_pd(_mm_add_pd(u0_s, u1_s), _mm_add_pd(u2_s, u3_s));
                        if e < p1 {
                            let c = *l_col.add(e) as usize;
                            let v = _mm_loaddup_pd(l_val.add(e));
                            let uc = _mm_loadu_pd(u_ptr_vec.add(c * 2));
                            uj = _mm_fnmadd_pd(v, uc, uj);
                        }
                    }
                }
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
                let qv = _mm_add_pd(tj, uj);
                _mm_storeu_pd(q_ptr.add(j * 2), qv);
                pq_sc = _mm_fmadd_pd(pj, qv, pq_sc);
                if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                    let row = s_ls_bar.add(j * ks_pad);
                    let uy = _mm256_castpd128_pd256(uj);
                    let u0 = _mm256_permute4x64_pd::<0x00>(uy);
                    let u1 = _mm256_permute4x64_pd::<0x55>(uy);
                    for v in 0..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        us0[v] = _mm256_fmadd_pd(rv, u0, us0[v]);
                        us1[v] = _mm256_fmadd_pd(rv, u1, us1[v]);
                    }
                    if TAIL2 {
                        let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                        us0_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u0), us0_t2);
                        us1_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u1), us1_t2);
                    }
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let uy = _mm256_castpd128_pd256(uj);
                    let u0 = _mm256_permute4x64_pd::<0x00>(uy);
                    let u1 = _mm256_permute4x64_pd::<0x55>(uy);
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        let p0 = us0_buf_p.add(a);
                        let p1 = us1_buf_p.add(a);
                        _mm256_store_pd(p0, _mm256_fmadd_pd(rv, u0, _mm256_load_pd(p0)));
                        _mm256_store_pd(p1, _mm256_fmadd_pd(rv, u1, _mm256_load_pd(p1)));
                        a += 4;
                    }
                }
            }
            _mm_storeu_pd(sub_pq_ptr.add(sc * REDUCE_STRIDE), pq_sc);
            if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                let mut u0_arr = crate::par::Align32([0.0f64; 16]);
                let mut u1_arr = crate::par::Align32([0.0f64; 16]);
                for v in 0..V4 {
                    _mm256_store_pd(u0_arr.0.as_mut_ptr().add(v * 4), us0[v]);
                    _mm256_store_pd(u1_arr.0.as_mut_ptr().add(v * 4), us1[v]);
                }
                if TAIL2 {
                    _mm_storeu_pd(u0_arr.0.as_mut_ptr().add(V4 * 4), us0_t2);
                    _mm_storeu_pd(u1_arr.0.as_mut_ptr().add(V4 * 4), us1_t2);
                }
                let dst = sub_us_ptr.add(sc * ks * 2);
                for a in 0..ks {
                    *dst.add(a * 2) = u0_arr.0[a];
                    *dst.add(a * 2 + 1) = u1_arr.0[a];
                }
            } else if V4 == 5 {
                let dst = sub_us_ptr.add(sc * ks * 2);
                for a in 0..ks {
                    *dst.add(a * 2) = *us0_buf_p.add(a);
                    *dst.add(a * 2 + 1) = *us1_buf_p.add(a);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn fwd_sub_avx2_w2<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::fwd_sub_avx2_w2_inner::<HAS_DILU, FROM_U, HAS_L, $v4, $t2>(
                        sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                        sub_us_ptr,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_avx512_w2_inner<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool, const KS_MODE: u8>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks >= 1 && ks <= 16 && ks <= ks_pad && (KS_MODE != 2 || ks_pad >= 10));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `1 <= ks <= 16`, and valid `sub_pq`/`sub_us`.
        unsafe {
            let k0: u8 = if KS_MODE == 1 { ((1u16 << ks) - 1) as u8 } else { 0xFF };
            let k1: u8 = if KS_MODE == 3 { ((1u16 << (ks - 8)) - 1) as u8 } else { 0 };
            let mut pq_sc = _mm_setzero_pd();
            let mut us0_0 = _mm512_setzero_pd();
            let mut us1_0 = _mm512_setzero_pd();
            let mut us0_89 = _mm_setzero_pd();
            let mut us1_89 = _mm_setzero_pd();
            let mut us0_1 = _mm512_setzero_pd();
            let mut us1_1 = _mm512_setzero_pd();
            let mut p0_carry = if !FROM_U && HAS_L && a0 < a1 { *l_start.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                if j + 4 < a1 {
                    _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                }
                let pj = _mm_loadu_pd(p_ptr.add(j * 2));
                let tj = _mm_loadu_pd(t_ptr.add(j * 2));
                let mut uj = if FROM_U {
                    _mm_loadu_pd(u_ptr_vec.add(j * 2))
                } else if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                if HAS_L {
                    let (p0, p1) = if !FROM_U {
                        let p0 = p0_carry;
                        let p1 = *l_start.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*l_start.add(j) as usize, *l_end.add(j) as usize)
                    };
                    let len = p1 - p0;
                    if len < 4 {
                        if !FROM_U && nl > 32_768 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            if len >= 2 {
                                _mm_prefetch(u_ptr_vec.add((*l_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            }
                        }
                        if len == 1 {
                            let c0 = *l_col.add(p0) as usize;
                            uj = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0)), _mm_loadu_pd(u_ptr_vec.add(c0 * 2)), uj);
                        } else if len >= 2 {
                            let c0 = *l_col.add(p0) as usize;
                            let c1 = *l_col.add(p0 + 1) as usize;
                            let u0_s = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0)), _mm_loadu_pd(u_ptr_vec.add(c0 * 2)), uj);
                            let u1_s = _mm_mul_pd(_mm_loaddup_pd(l_val.add(p0 + 1)), _mm_loadu_pd(u_ptr_vec.add(c1 * 2)));
                            uj = _mm_sub_pd(u0_s, u1_s);
                            if len == 3 {
                                let c2 = *l_col.add(p0 + 2) as usize;
                                uj = _mm_fnmadd_pd(_mm_loaddup_pd(l_val.add(p0 + 2)), _mm_loadu_pd(u_ptr_vec.add(c2 * 2)), uj);
                            }
                        }
                    } else {
                        let mut u0_s = uj;
                        let mut u1_s = _mm_setzero_pd();
                        let mut u2_s = _mm_setzero_pd();
                        let mut u3_s = _mm_setzero_pd();
                        let mut e = p0;
                        while e + 4 <= p1 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            let c0 = *l_col.add(e) as usize;
                            let c1 = *l_col.add(e + 1) as usize;
                            let c2 = *l_col.add(e + 2) as usize;
                            let c3 = *l_col.add(e + 3) as usize;
                            let v0 = _mm_loaddup_pd(l_val.add(e));
                            let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                            let v2 = _mm_loaddup_pd(l_val.add(e + 2));
                            let v3 = _mm_loaddup_pd(l_val.add(e + 3));
                            let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                            let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                            let uc2 = _mm_loadu_pd(u_ptr_vec.add(c2 * 2));
                            let uc3 = _mm_loadu_pd(u_ptr_vec.add(c3 * 2));
                            u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                            u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                            u2_s = _mm_fnmadd_pd(v2, uc2, u2_s);
                            u3_s = _mm_fnmadd_pd(v3, uc3, u3_s);
                            e += 4;
                        }
                        while e + 2 <= p1 {
                            _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                            let c0 = *l_col.add(e) as usize;
                            let c1 = *l_col.add(e + 1) as usize;
                            let v0 = _mm_loaddup_pd(l_val.add(e));
                            let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                            let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                            let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                            u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                            u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                            e += 2;
                        }
                        uj = _mm_add_pd(_mm_add_pd(u0_s, u1_s), _mm_add_pd(u2_s, u3_s));
                        if e < p1 {
                            let c = *l_col.add(e) as usize;
                            let v = _mm_loaddup_pd(l_val.add(e));
                            let uc = _mm_loadu_pd(u_ptr_vec.add(c * 2));
                            uj = _mm_fnmadd_pd(v, uc, uj);
                        }
                    }
                }
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
                let qv = _mm_add_pd(tj, uj);
                _mm_storeu_pd(q_ptr.add(j * 2), qv);
                pq_sc = _mm_fmadd_pd(pj, qv, pq_sc);

                let row = s_ls_bar.add(j * ks_pad);
                let u0 = _mm512_broadcastsd_pd(uj);
                let u1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(uj, uj));
                let rv0 = if KS_MODE == 1 { _mm512_maskz_loadu_pd(k0, row) } else { _mm512_loadu_pd(row) };
                us0_0 = _mm512_fmadd_pd(rv0, u0, us0_0);
                us1_0 = _mm512_fmadd_pd(rv0, u1, us1_0);
                if KS_MODE == 2 {
                    let rv89 = _mm_loadu_pd(row.add(8));
                    us0_89 = _mm_fmadd_pd(rv89, _mm_movedup_pd(uj), us0_89);
                    us1_89 = _mm_fmadd_pd(rv89, _mm_unpackhi_pd(uj, uj), us1_89);
                } else if KS_MODE == 3 {
                    let rv1 = _mm512_maskz_loadu_pd(k1, row.add(8));
                    us0_1 = _mm512_fmadd_pd(rv1, u0, us0_1);
                    us1_1 = _mm512_fmadd_pd(rv1, u1, us1_1);
                }
            }
            _mm_storeu_pd(sub_pq_ptr.add(sc * REDUCE_STRIDE), pq_sc);
            let mut u0_arr = [0.0f64; 16];
            let mut u1_arr = [0.0f64; 16];
            _mm512_storeu_pd(u0_arr.as_mut_ptr(), us0_0);
            _mm512_storeu_pd(u1_arr.as_mut_ptr(), us1_0);
            if KS_MODE == 2 {
                _mm_storeu_pd(u0_arr.as_mut_ptr().add(8), us0_89);
                _mm_storeu_pd(u1_arr.as_mut_ptr().add(8), us1_89);
            } else if KS_MODE == 3 {
                _mm512_mask_storeu_pd(u0_arr.as_mut_ptr().add(8), k1, us0_1);
                _mm512_mask_storeu_pd(u1_arr.as_mut_ptr().add(8), k1, us1_1);
            }
            let dst = sub_us_ptr.add(sc * ks * 2);
            for a in 0..ks {
                *dst.add(a * 2) = u0_arr[a];
                *dst.add(a * 2 + 1) = u1_arr[a];
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn fwd_sub_avx512_w2<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        if ks >= 1 && ks <= 8 {
            unsafe {
                Self::fwd_sub_avx512_w2_inner::<HAS_DILU, FROM_U, HAS_L, 1>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                    sub_us_ptr,
                );
            }
        } else if ks <= 10 {
            unsafe {
                Self::fwd_sub_avx512_w2_inner::<HAS_DILU, FROM_U, HAS_L, 2>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                    sub_us_ptr,
                );
            }
        } else if ks <= 16 {
            unsafe {
                Self::fwd_sub_avx512_w2_inner::<HAS_DILU, FROM_U, HAS_L, 3>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                    sub_us_ptr,
                );
            }
        } else {
            unsafe {
                Self::fwd_sub_avx2_w2::<HAS_DILU, FROM_U, HAS_L>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                    sub_us_ptr,
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_avx2_w1_inner<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool, const V4: usize, const TAIL2: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1`, `ks_pad <= 64`,
        // and valid `sub_pq_ptr` / `sub_us_ptr` slices for color sub-chunk `sc`.
        unsafe {
            let mut pq_sc = 0.0f64;
            let mut us0 = [_mm256_setzero_pd(); 4];
            let mut us0_t2 = _mm_setzero_pd();
            let mut us0_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let us0_buf_p = us0_buf.as_mut_ptr().cast::<f64>();
            if V4 == 5 {
                std::ptr::write_bytes(us0_buf_p, 0, ks_pad);
            }
            let mut p0_carry = if !FROM_U && HAS_L && a0 < a1 { *l_start.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                let pj = *p_ptr.add(j);
                let tj = *t_ptr.add(j);
                let mut uj = if FROM_U {
                    *u_ptr_vec.add(j)
                } else if HAS_DILU {
                    pj + *c_mid.add(j) * tj
                } else {
                    pj - tj
                };
                if HAS_L {
                    let (p0, p1) = if !FROM_U {
                        let p0 = p0_carry;
                        let p1 = *l_start.add(j + 1) as usize;
                        p0_carry = p1;
                        (p0, p1)
                    } else {
                        (*l_start.add(j) as usize, *l_end.add(j) as usize)
                    };
                    let mut u0_s = uj;
                    let mut u1_s = 0.0f64;
                    let mut e = p0;
                    while e + 2 <= p1 {
                        std::arch::x86_64::_mm_prefetch(
                            u_ptr_vec.add(*l_col.add(e + 8) as usize).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                        let c0 = *l_col.add(e) as usize;
                        let c1 = *l_col.add(e + 1) as usize;
                        u0_s -= *l_val.add(e) * *u_ptr_vec.add(c0);
                        u1_s -= *l_val.add(e + 1) * *u_ptr_vec.add(c1);
                        e += 2;
                    }
                    if !FROM_U && p1 - p0 < 2 {
                        std::arch::x86_64::_mm_prefetch(
                            u_ptr_vec.add(*l_col.add(p0 + 8) as usize).cast::<i8>(),
                            std::arch::x86_64::_MM_HINT_T0,
                        );
                    }
                    uj = u0_s + u1_s;
                    if e < p1 {
                        let c = *l_col.add(e) as usize;
                        uj -= *l_val.add(e) * *u_ptr_vec.add(c);
                    }
                }
                *u_ptr_vec.add(j) = uj;
                let qv = tj + uj;
                *q_ptr.add(j) = qv;
                pq_sc += pj * qv;
                if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                    let row = s_ls_bar.add(j * ks_pad);
                    let u0 = _mm256_set1_pd(uj);
                    for v in 0..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        us0[v] = _mm256_fmadd_pd(rv, u0, us0[v]);
                    }
                    if TAIL2 {
                        let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                        us0_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u0), us0_t2);
                    }
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let u0 = _mm256_set1_pd(uj);
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        let p0 = us0_buf_p.add(a);
                        _mm256_store_pd(p0, _mm256_fmadd_pd(rv, u0, _mm256_load_pd(p0)));
                        a += 4;
                    }
                }
            }
            *sub_pq_ptr.add(sc * REDUCE_STRIDE) = pq_sc;
            if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                let mut u0_arr = crate::par::Align32([0.0f64; 16]);
                for v in 0..V4 {
                    _mm256_store_pd(u0_arr.0.as_mut_ptr().add(v * 4), us0[v]);
                }
                if TAIL2 {
                    _mm_storeu_pd(u0_arr.0.as_mut_ptr().add(V4 * 4), us0_t2);
                }
                std::ptr::copy_nonoverlapping(u0_arr.0.as_ptr(), sub_us_ptr.add(sc * ks), ks);
            } else if V4 == 5 {
                std::ptr::copy_nonoverlapping(us0_buf_p, sub_us_ptr.add(sc * ks), ks);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn fwd_sub_avx2_w1<const HAS_DILU: bool, const FROM_U: bool, const HAS_L: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        l_start: *const u32,
        l_end: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::fwd_sub_avx2_w1_inner::<HAS_DILU, FROM_U, HAS_L, $v4, $t2>(
                        sc, a0, a1, ks, ks_pad, s_ls_bar, c_mid, l_start, l_end, l_col, l_val, p_ptr, t_ptr, u_ptr_vec, q_ptr, sub_pq_ptr,
                        sub_us_ptr,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_prefix_avx512_w2<const HAS_DILU: bool, const PREF: bool>(
        a0: usize,
        a1: usize,
        c_mid: *const f64,
        l_ptr: *const u32,
        l_split: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
    ) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees valid bounds over `a0..a1` and disjoint `a0..a1` output slots in `u_ptr_vec`, plus 16-sentinel padding on `l_col`.
        unsafe {
            for j in a0..a1 {
                let pj = _mm_loadu_pd(p_ptr.add(j * 2));
                let tj = _mm_loadu_pd(t_ptr.add(j * 2));
                let mut uj = if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                let p0 = *l_ptr.add(j) as usize;
                let p1 = *l_split.add(j) as usize;
                let mut s0 = uj;
                let mut s1 = _mm_setzero_pd();
                let mut s2 = _mm_setzero_pd();
                let mut s3 = _mm_setzero_pd();
                let mut e = p0;
                while e + 4 <= p1 {
                    if PREF {
                        _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                    let c0 = *l_col.add(e) as usize;
                    let c1 = *l_col.add(e + 1) as usize;
                    let c2 = *l_col.add(e + 2) as usize;
                    let c3 = *l_col.add(e + 3) as usize;
                    let v0 = _mm_loaddup_pd(l_val.add(e));
                    let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                    let v2 = _mm_loaddup_pd(l_val.add(e + 2));
                    let v3 = _mm_loaddup_pd(l_val.add(e + 3));
                    let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                    let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                    let uc2 = _mm_loadu_pd(u_ptr_vec.add(c2 * 2));
                    let uc3 = _mm_loadu_pd(u_ptr_vec.add(c3 * 2));
                    s0 = _mm_fnmadd_pd(v0, uc0, s0);
                    s1 = _mm_fnmadd_pd(v1, uc1, s1);
                    s2 = _mm_fnmadd_pd(v2, uc2, s2);
                    s3 = _mm_fnmadd_pd(v3, uc3, s3);
                    e += 4;
                }
                while e + 2 <= p1 {
                    if PREF {
                        _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                    let c0 = *l_col.add(e) as usize;
                    let c1 = *l_col.add(e + 1) as usize;
                    let v0 = _mm_loaddup_pd(l_val.add(e));
                    let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                    let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                    let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                    s0 = _mm_fnmadd_pd(v0, uc0, s0);
                    s1 = _mm_fnmadd_pd(v1, uc1, s1);
                    e += 2;
                }
                uj = _mm_add_pd(_mm_add_pd(s0, s1), _mm_add_pd(s2, s3));
                if e < p1 {
                    let c = *l_col.add(e) as usize;
                    let v = _mm_loaddup_pd(l_val.add(e));
                    let uc = _mm_loadu_pd(u_ptr_vec.add(c * 2));
                    uj = _mm_fnmadd_pd(v, uc, uj);
                }
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_prefix_avx2_w2<const HAS_DILU: bool>(
        a0: usize,
        a1: usize,
        c_mid: *const f64,
        l_ptr: *const u32,
        l_split: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
    ) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees valid bounds over `a0..a1` and disjoint `a0..a1` output slots in `u_ptr_vec`.
        unsafe {
            for j in a0..a1 {
                let pj = _mm_loadu_pd(p_ptr.add(j * 2));
                let tj = _mm_loadu_pd(t_ptr.add(j * 2));
                let mut uj = if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                let p0 = *l_ptr.add(j) as usize;
                let p1 = *l_split.add(j) as usize;
                let mut u0_s = uj;
                let mut u1_s = _mm_setzero_pd();
                let mut u2_s = _mm_setzero_pd();
                let mut u3_s = _mm_setzero_pd();
                let mut e = p0;
                while e + 4 <= p1 {
                    _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    let c0 = *l_col.add(e) as usize;
                    let c1 = *l_col.add(e + 1) as usize;
                    let c2 = *l_col.add(e + 2) as usize;
                    let c3 = *l_col.add(e + 3) as usize;
                    let v0 = _mm_loaddup_pd(l_val.add(e));
                    let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                    let v2 = _mm_loaddup_pd(l_val.add(e + 2));
                    let v3 = _mm_loaddup_pd(l_val.add(e + 3));
                    let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                    let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                    let uc2 = _mm_loadu_pd(u_ptr_vec.add(c2 * 2));
                    let uc3 = _mm_loadu_pd(u_ptr_vec.add(c3 * 2));
                    u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                    u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                    u2_s = _mm_fnmadd_pd(v2, uc2, u2_s);
                    u3_s = _mm_fnmadd_pd(v3, uc3, u3_s);
                    e += 4;
                }
                while e + 2 <= p1 {
                    _mm_prefetch(u_ptr_vec.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    let c0 = *l_col.add(e) as usize;
                    let c1 = *l_col.add(e + 1) as usize;
                    let v0 = _mm_loaddup_pd(l_val.add(e));
                    let v1 = _mm_loaddup_pd(l_val.add(e + 1));
                    let uc0 = _mm_loadu_pd(u_ptr_vec.add(c0 * 2));
                    let uc1 = _mm_loadu_pd(u_ptr_vec.add(c1 * 2));
                    u0_s = _mm_fnmadd_pd(v0, uc0, u0_s);
                    u1_s = _mm_fnmadd_pd(v1, uc1, u1_s);
                    e += 2;
                }
                uj = _mm_add_pd(_mm_add_pd(u0_s, u1_s), _mm_add_pd(u2_s, u3_s));
                if e < p1 {
                    let c = *l_col.add(e) as usize;
                    let v = _mm_loaddup_pd(l_val.add(e));
                    let uc = _mm_loadu_pd(u_ptr_vec.add(c * 2));
                    uj = _mm_fnmadd_pd(v, uc, uj);
                }
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn fwd_sub_prefix_avx2_w1<const HAS_DILU: bool>(
        a0: usize,
        a1: usize,
        c_mid: *const f64,
        l_ptr: *const u32,
        l_split: *const u32,
        l_col: *const u32,
        l_val: *const f64,
        p_ptr: *const f64,
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
    ) {
        // SAFETY: caller guarantees valid bounds over `a0..a1` and disjoint `a0..a1` output slots in `u_ptr_vec`.
        unsafe {
            for j in a0..a1 {
                let pj = *p_ptr.add(j);
                let tj = *t_ptr.add(j);
                let mut uj = if HAS_DILU { pj + *c_mid.add(j) * tj } else { pj - tj };
                let p0 = *l_ptr.add(j) as usize;
                let p1 = *l_split.add(j) as usize;
                let mut u0_s = uj;
                let mut u1_s = 0.0f64;
                let mut e = p0;
                while e + 2 <= p1 {
                    std::arch::x86_64::_mm_prefetch(
                        u_ptr_vec.add(*l_col.add(e + 8) as usize).cast::<i8>(),
                        std::arch::x86_64::_MM_HINT_T0,
                    );
                    let c0 = *l_col.add(e) as usize;
                    let c1 = *l_col.add(e + 1) as usize;
                    u0_s -= *l_val.add(e) * *u_ptr_vec.add(c0);
                    u1_s -= *l_val.add(e + 1) * *u_ptr_vec.add(c1);
                    e += 2;
                }
                uj = u0_s + u1_s;
                if e < p1 {
                    let c = *l_col.add(e) as usize;
                    uj -= *l_val.add(e) * *u_ptr_vec.add(c);
                }
                *u_ptr_vec.add(j) = uj;
            }
        }
    }

    #[inline(always)]
    unsafe fn bwd_sub_inner<const W: usize, const REV: bool, const AVX2: bool, const AVX512: bool, const FUSE_P: bool>(
        &self,
        sc: usize,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; W],
        t_ptr: *mut f64,
        has_small: bool,
    ) {
        let nl = self.large_keep.len();
        let ks = if has_small { self.small_keep.len() } else { 0 };
        let ks_pad = if ks > 0 { self.ks_pad } else { 0 };
        #[cfg(target_arch = "x86_64")]
        if AVX2 && ks_pad <= 64 && (W == 2 || W == 1) {
            unsafe {
                let a0 = *self.sub_bounds.get_unchecked(sc) as usize;
                let a1 = *self.sub_bounds.get_unchecked(sc + 1) as usize;
                if W == 2 {
                    if AVX512 && ks >= 1 && ks <= 16 {
                        Self::bwd_sub_avx512_w2::<REV, FUSE_P>(
                            self.s_ls_bar.as_ptr(),
                            ks,
                            ks_pad,
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            rhs_ptr,
                            rt_ptr,
                            &*(beta.as_ptr().cast::<[f64; 2]>()),
                            t_ptr,
                            nl,
                            a0,
                            a1,
                        );
                    } else {
                        Self::bwd_sub_avx2_w2::<REV, FUSE_P>(
                            self.s_ls_bar.as_ptr(),
                            ks,
                            ks_pad,
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            rhs_ptr,
                            rt_ptr,
                            &*(beta.as_ptr().cast::<[f64; 2]>()),
                            t_ptr,
                            nl,
                            a0,
                            a1,
                        );
                    }
                } else {
                    Self::bwd_sub_avx2_w1::<REV, FUSE_P>(
                        self.s_ls_bar.as_ptr(),
                        ks,
                        ks_pad,
                        self.u_ptr.as_ptr(),
                        self.u_col.as_ptr(),
                        self.u_val.as_ptr(),
                        rhs_ptr,
                        rt_ptr,
                        &*(beta.as_ptr().cast::<[f64; 1]>()),
                        t_ptr,
                        nl,
                        a0,
                        a1,
                    );
                }
            }
            return;
        }
        unsafe {
            let a0 = *self.sub_bounds.get_unchecked(sc) as usize;
            let a1 = *self.sub_bounds.get_unchecked(sc + 1) as usize;
            let ts = t_ptr.add(nl * W);
            macro_rules! bwd_row {
                ($j:expr) => {{
                    let j = $j;
                    let mut s = [0.0f64; W];
                    let pj = rhs_ptr.add(j * W);
                    if FUSE_P {
                        let rj = rt_ptr.add(j * W);
                        for l in 0..W {
                            let pv = *rj.add(l) + beta[l] * *pj.add(l);
                            *pj.add(l) = pv;
                            s[l] = pv;
                        }
                    } else {
                        for l in 0..W {
                            s[l] = *pj.add(l);
                        }
                    }
                    if ks > 0 {
                        let row = self.s_ls_bar.as_ptr().add(j * self.ks_pad);
                        let mut ds = [0.0f64; W];
                        for a in 0..ks {
                            let va = *row.add(a);
                            let tsa = ts.add(a * W);
                            for l in 0..W {
                                ds[l] += va * *tsa.add(l);
                            }
                        }
                        for l in 0..W {
                            s[l] -= ds[l];
                        }
                    }
                    let p0 = *self.u_ptr.get_unchecked(j) as usize;
                    let p1 = *self.u_ptr.get_unchecked(j + 1) as usize;
                    for e in p0..p1 {
                        let col = *self.u_col.get_unchecked(e) as usize;
                        let v = *self.u_val.get_unchecked(e);
                        let tc = t_ptr.add(col * W);
                        for l in 0..W {
                            s[l] -= v * *tc.add(l);
                        }
                    }
                    let tj = t_ptr.add(j * W);
                    for l in 0..W {
                        *tj.add(l) = s[l];
                    }
                }};
            }
            if REV {
                for j in (a0..a1).rev() {
                    bwd_row!(j);
                }
            } else {
                for j in a0..a1 {
                    bwd_row!(j);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn fwd_sub_prefix_inner<const W: usize, const HAS_DILU: bool, const AVX2: bool, const AVX512: bool>(
        &self,
        psc: usize,
        p_ptr: *const f64,
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
    ) {
        debug_assert!(W <= 4);
        let (a0, a1) = unsafe { (*self.pre_bounds.get_unchecked(psc) as usize, *self.pre_bounds.get_unchecked(psc + 1) as usize) };
        #[cfg(target_arch = "x86_64")]
        if AVX2 && self.ks_pad <= 64 && (W == 2 || W == 1) {
            unsafe {
                if W == 2 {
                    if AVX512 {
                        if self.large_keep.len() > 32_768 {
                            Self::fwd_sub_prefix_avx512_w2::<HAS_DILU, true>(
                                a0,
                                a1,
                                self.c_mid.as_ptr(),
                                self.l_ptr.as_ptr(),
                                self.l_split.as_ptr(),
                                self.l_col.as_ptr(),
                                self.l_val.as_ptr(),
                                p_ptr,
                                t_ptr,
                                u_ptr_vec,
                            );
                        } else {
                            Self::fwd_sub_prefix_avx512_w2::<HAS_DILU, false>(
                                a0,
                                a1,
                                self.c_mid.as_ptr(),
                                self.l_ptr.as_ptr(),
                                self.l_split.as_ptr(),
                                self.l_col.as_ptr(),
                                self.l_val.as_ptr(),
                                p_ptr,
                                t_ptr,
                                u_ptr_vec,
                            );
                        }
                    } else {
                        Self::fwd_sub_prefix_avx2_w2::<HAS_DILU>(
                            a0,
                            a1,
                            self.c_mid.as_ptr(),
                            self.l_ptr.as_ptr(),
                            self.l_split.as_ptr(),
                            self.l_col.as_ptr(),
                            self.l_val.as_ptr(),
                            p_ptr,
                            t_ptr,
                            u_ptr_vec,
                        );
                    }
                } else {
                    Self::fwd_sub_prefix_avx2_w1::<HAS_DILU>(
                        a0,
                        a1,
                        self.c_mid.as_ptr(),
                        self.l_ptr.as_ptr(),
                        self.l_split.as_ptr(),
                        self.l_col.as_ptr(),
                        self.l_val.as_ptr(),
                        p_ptr,
                        t_ptr,
                        u_ptr_vec,
                    );
                }
            }
            return;
        }
        unsafe {
            for j in a0..a1 {
                let mut uj = [0.0f64; W];
                let p_j = p_ptr.add(j * W);
                let t_j = t_ptr.add(j * W);
                if HAS_DILU {
                    let cj = *self.c_mid.get_unchecked(j);
                    for l in 0..W {
                        uj[l] = *p_j.add(l) + cj * *t_j.add(l);
                    }
                } else {
                    for l in 0..W {
                        uj[l] = *p_j.add(l) - *t_j.add(l);
                    }
                }
                let p0 = *self.l_ptr.get_unchecked(j) as usize;
                let p1 = *self.l_split.get_unchecked(j) as usize;
                for e in p0..p1 {
                    let col = *self.l_col.get_unchecked(e) as usize;
                    let v = *self.l_val.get_unchecked(e);
                    let uc = u_ptr_vec.add(col * W);
                    for l in 0..W {
                        uj[l] -= v * *uc.add(l);
                    }
                }
                let u_j = u_ptr_vec.add(j * W);
                for l in 0..W {
                    *u_j.add(l) = uj[l];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn fwd_sub_inner<const W: usize, const HAS_DILU: bool, const FROM_U: bool, const AVX2: bool, const AVX512: bool>(
        &self,
        sc: usize,
        p_ptr: *const f64,
        t_ptr: *mut f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        debug_assert!(W <= 4);
        let (a0, a1) = unsafe { (*self.sub_bounds.get_unchecked(sc) as usize, *self.sub_bounds.get_unchecked(sc + 1) as usize) };
        let ks = self.small_keep.len();
        let nl = self.large_keep.len();
        #[cfg(target_arch = "x86_64")]
        if AVX2 && self.ks_pad <= 64 && (W == 2 || W == 1) {
            unsafe {
                let l_start = if FROM_U { self.l_split.as_ptr() } else { self.l_ptr.as_ptr() };
                let l_end = self.l_ptr.as_ptr().add(1);
                let has_l = FROM_U || *l_start.add(a1) > *l_start.add(a0);
                if W == 2 {
                    if AVX512 && ks >= 1 && ks <= 16 {
                        if has_l {
                            Self::fwd_sub_avx512_w2::<HAS_DILU, FROM_U, true>(
                                sc,
                                a0,
                                a1,
                                nl,
                                ks,
                                self.ks_pad,
                                self.s_ls_bar.as_ptr(),
                                self.c_mid.as_ptr(),
                                l_start,
                                l_end,
                                self.l_col.as_ptr(),
                                self.l_val.as_ptr(),
                                p_ptr,
                                t_ptr,
                                u_ptr_vec,
                                q_ptr,
                                sub_pq_ptr,
                                sub_us_ptr,
                            );
                        } else {
                            Self::fwd_sub_avx512_w2::<HAS_DILU, FROM_U, false>(
                                sc,
                                a0,
                                a1,
                                nl,
                                ks,
                                self.ks_pad,
                                self.s_ls_bar.as_ptr(),
                                self.c_mid.as_ptr(),
                                l_start,
                                l_end,
                                self.l_col.as_ptr(),
                                self.l_val.as_ptr(),
                                p_ptr,
                                t_ptr,
                                u_ptr_vec,
                                q_ptr,
                                sub_pq_ptr,
                                sub_us_ptr,
                            );
                        }
                    } else if has_l {
                        Self::fwd_sub_avx2_w2::<HAS_DILU, FROM_U, true>(
                            sc,
                            a0,
                            a1,
                            nl,
                            ks,
                            self.ks_pad,
                            self.s_ls_bar.as_ptr(),
                            self.c_mid.as_ptr(),
                            l_start,
                            l_end,
                            self.l_col.as_ptr(),
                            self.l_val.as_ptr(),
                            p_ptr,
                            t_ptr,
                            u_ptr_vec,
                            q_ptr,
                            sub_pq_ptr,
                            sub_us_ptr,
                        );
                    } else {
                        Self::fwd_sub_avx2_w2::<HAS_DILU, FROM_U, false>(
                            sc,
                            a0,
                            a1,
                            nl,
                            ks,
                            self.ks_pad,
                            self.s_ls_bar.as_ptr(),
                            self.c_mid.as_ptr(),
                            l_start,
                            l_end,
                            self.l_col.as_ptr(),
                            self.l_val.as_ptr(),
                            p_ptr,
                            t_ptr,
                            u_ptr_vec,
                            q_ptr,
                            sub_pq_ptr,
                            sub_us_ptr,
                        );
                    }
                } else if has_l {
                    Self::fwd_sub_avx2_w1::<HAS_DILU, FROM_U, true>(
                        sc,
                        a0,
                        a1,
                        ks,
                        self.ks_pad,
                        self.s_ls_bar.as_ptr(),
                        self.c_mid.as_ptr(),
                        l_start,
                        l_end,
                        self.l_col.as_ptr(),
                        self.l_val.as_ptr(),
                        p_ptr,
                        t_ptr,
                        u_ptr_vec,
                        q_ptr,
                        sub_pq_ptr,
                        sub_us_ptr,
                    );
                } else {
                    Self::fwd_sub_avx2_w1::<HAS_DILU, FROM_U, false>(
                        sc,
                        a0,
                        a1,
                        ks,
                        self.ks_pad,
                        self.s_ls_bar.as_ptr(),
                        self.c_mid.as_ptr(),
                        l_start,
                        l_end,
                        self.l_col.as_ptr(),
                        self.l_val.as_ptr(),
                        p_ptr,
                        t_ptr,
                        u_ptr_vec,
                        q_ptr,
                        sub_pq_ptr,
                        sub_us_ptr,
                    );
                }
            }
            return;
        }
        let mut pq_sc = [0.0f64; W];
        let mut us_arr = [std::mem::MaybeUninit::<f64>::uninit(); 64 * 4];
        let mut us_vec = if ks > 64 { vec![0.0f64; ks * W] } else { Vec::new() };
        if ks > 0 && ks <= 64 {
            us_arr[..ks * W].fill(std::mem::MaybeUninit::new(0.0));
        }

        unsafe {
            for j in a0..a1 {
                let mut uj = [0.0f64; W];
                let mut tj = [0.0f64; W];
                let mut pj = [0.0f64; W];
                let p_j = p_ptr.add(j * W);
                let t_j = t_ptr.add(j * W);
                if FROM_U {
                    let u_j = u_ptr_vec.add(j * W);
                    for l in 0..W {
                        pj[l] = *p_j.add(l);
                        tj[l] = *t_j.add(l);
                        uj[l] = *u_j.add(l);
                    }
                } else if HAS_DILU {
                    let cj = *self.c_mid.get_unchecked(j);
                    for l in 0..W {
                        pj[l] = *p_j.add(l);
                        tj[l] = *t_j.add(l);
                        uj[l] = pj[l] + cj * tj[l];
                    }
                } else {
                    for l in 0..W {
                        pj[l] = *p_j.add(l);
                        tj[l] = *t_j.add(l);
                        uj[l] = pj[l] - tj[l];
                    }
                }
                let (p0, p1) = if FROM_U {
                    (*self.l_split.get_unchecked(j) as usize, *self.l_ptr.get_unchecked(j + 1) as usize)
                } else {
                    (*self.l_ptr.get_unchecked(j) as usize, *self.l_ptr.get_unchecked(j + 1) as usize)
                };
                for e in p0..p1 {
                    let col = *self.l_col.get_unchecked(e) as usize;
                    let v = *self.l_val.get_unchecked(e);
                    let uc = u_ptr_vec.add(col * W);
                    for l in 0..W {
                        uj[l] -= v * *uc.add(l);
                    }
                }
                let u_j = u_ptr_vec.add(j * W);
                let q_j = q_ptr.add(j * W);
                for l in 0..W {
                    *u_j.add(l) = uj[l];
                    let qv = tj[l] + uj[l];
                    *q_j.add(l) = qv;
                    pq_sc[l] += pj[l] * qv;
                }
                if ks > 0 {
                    let row = self.s_ls_bar.as_ptr().add(j * self.ks_pad);
                    if ks <= 64 {
                        let us_ptr = us_arr.as_mut_ptr().cast::<f64>();
                        for a in 0..ks {
                            let va = *row.add(a);
                            let urow = us_ptr.add(a * W);
                            for l in 0..W {
                                *urow.add(l) += va * uj[l];
                            }
                        }
                    } else {
                        for a in 0..ks {
                            let va = *row.add(a);
                            let off = a * W;
                            for l in 0..W {
                                us_vec[off + l] += va * uj[l];
                            }
                        }
                    }
                }
            }
            let pq_dst = sub_pq_ptr.add(sc * REDUCE_STRIDE);
            for l in 0..W {
                *pq_dst.add(l) = pq_sc[l];
            }
            if ks > 0 {
                let dst = sub_us_ptr.add(sc * ks * W);
                if ks <= 64 {
                    std::ptr::copy_nonoverlapping(us_arr.as_ptr().cast::<f64>(), dst, ks * W);
                } else {
                    std::ptr::copy_nonoverlapping(us_vec.as_ptr(), dst, ks * W);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_fwd_c0_avx2_w2_inner<const HAS_DILU: bool, const FUSE_P: bool, const V4: usize, const TAIL2: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1` in stage 0 (`l_ptr[a0] == l_ptr[a1]`),
        // `t_ptr` valid up to `(nl + ks) * 2`, `s_ls_bar` zero-padded in `ks..ks_pad`, and valid `sub_pq`/`sub_us` slots.
        unsafe {
            let mut ts0 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let mut ts1 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let ts0_p = ts0.as_mut_ptr().cast::<f64>();
            let ts1_p = ts1.as_mut_ptr().cast::<f64>();
            if V4 >= 1 || TAIL2 {
                if ks > 0 {
                    let ts = t_ptr.add(nl * 2);
                    for a in 0..ks {
                        *ts0_p.add(a) = *ts.add(a * 2);
                        *ts1_p.add(a) = *ts.add(a * 2 + 1);
                    }
                }
                for a in ks..ks_pad {
                    *ts0_p.add(a) = 0.0;
                    *ts1_p.add(a) = 0.0;
                }
            }
            let beta_v = if FUSE_P { _mm_loadu_pd(beta.as_ptr()) } else { _mm_setzero_pd() };
            let mut pq_sc = _mm_setzero_pd();
            let mut us0 = [_mm256_setzero_pd(); 4];
            let mut us1 = [_mm256_setzero_pd(); 4];
            let mut us0_t2 = _mm_setzero_pd();
            let mut us1_t2 = _mm_setzero_pd();
            let mut us0_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let mut us1_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let us0_buf_p = us0_buf.as_mut_ptr().cast::<f64>();
            let us1_buf_p = us1_buf.as_mut_ptr().cast::<f64>();
            if V4 == 5 {
                std::ptr::write_bytes(us0_buf_p, 0, ks_pad);
                std::ptr::write_bytes(us1_buf_p, 0, ks_pad);
            }
            let mut p0_carry = if a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                if (V4 >= 1 || TAIL2) && j + 4 < a1 {
                    _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                }
                let pj = if FUSE_P {
                    let pv = _mm_fmadd_pd(beta_v, _mm_loadu_pd(rhs_ptr.add(j * 2)), _mm_loadu_pd(rt_ptr.add(j * 2)));
                    _mm_storeu_pd(rhs_ptr.add(j * 2), pv);
                    pv
                } else {
                    _mm_loadu_pd(rhs_ptr.add(j * 2))
                };
                let mut s = pj;
                if V4 >= 1 && V4 <= 4 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let rv0 = crate::par::loadu_pd256(row);
                    let mut d0 = _mm256_mul_pd(rv0, _mm256_load_pd(ts0_p));
                    let mut d1 = _mm256_mul_pd(rv0, _mm256_load_pd(ts1_p));
                    for v in 1..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(v * 4)), d0);
                        d1 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts1_p.add(v * 4)), d1);
                    }
                    let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
                    let mut sum = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
                    if TAIL2 {
                        let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                        let t0 = _mm_mul_pd(rv2, _mm_loadu_pd(ts0_p.add(V4 * 4)));
                        let t1 = _mm_mul_pd(rv2, _mm_loadu_pd(ts1_p.add(V4 * 4)));
                        sum = _mm_add_pd(sum, _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1)));
                    }
                    s = _mm_sub_pd(s, sum);
                } else if V4 == 0 && TAIL2 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let rv2 = _mm_loadu_pd(row);
                    let t0 = _mm_mul_pd(rv2, _mm_loadu_pd(ts0_p));
                    let t1 = _mm_mul_pd(rv2, _mm_loadu_pd(ts1_p));
                    s = _mm_sub_pd(s, _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1)));
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let mut d0 = _mm256_setzero_pd();
                    let mut d1 = _mm256_setzero_pd();
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(a)), d0);
                        d1 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts1_p.add(a)), d1);
                        a += 4;
                    }
                    let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
                    let sum = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
                    s = _mm_sub_pd(s, sum);
                }
                let p0 = p0_carry;
                let p1 = *u_ptr.add(j + 1) as usize;
                p0_carry = p1;
                let len = p1 - p0;
                if len < 4 {
                    if nl > 32_768 {
                        _mm_prefetch(t_ptr.add((*u_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        if len >= 2 {
                            _mm_prefetch(t_ptr.add((*u_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                    if len == 1 {
                        let c0 = *u_col.add(p0) as usize;
                        s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                    } else if len >= 2 {
                        let c0 = *u_col.add(p0) as usize;
                        let c1 = *u_col.add(p0 + 1) as usize;
                        let s0 = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                        let s1 = _mm_mul_pd(_mm_loaddup_pd(u_val.add(p0 + 1)), _mm_loadu_pd(t_ptr.add(c1 * 2)));
                        s = _mm_sub_pd(s0, s1);
                        if len == 3 {
                            let c2 = *u_col.add(p0 + 2) as usize;
                            s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0 + 2)), _mm_loadu_pd(t_ptr.add(c2 * 2)), s);
                        }
                    }
                } else {
                    let mut s0 = s;
                    let mut s1 = _mm_setzero_pd();
                    let mut s2 = _mm_setzero_pd();
                    let mut s3 = _mm_setzero_pd();
                    let mut e = p0;
                    while e + 4 <= p1 {
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        let c0 = *u_col.add(e) as usize;
                        let c1 = *u_col.add(e + 1) as usize;
                        let c2 = *u_col.add(e + 2) as usize;
                        let c3 = *u_col.add(e + 3) as usize;
                        let v0 = _mm_loaddup_pd(u_val.add(e));
                        let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                        let v2 = _mm_loaddup_pd(u_val.add(e + 2));
                        let v3 = _mm_loaddup_pd(u_val.add(e + 3));
                        let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                        let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                        let tc2 = _mm_loadu_pd(t_ptr.add(c2 * 2));
                        let tc3 = _mm_loadu_pd(t_ptr.add(c3 * 2));
                        s0 = _mm_fnmadd_pd(v0, tc0, s0);
                        s1 = _mm_fnmadd_pd(v1, tc1, s1);
                        s2 = _mm_fnmadd_pd(v2, tc2, s2);
                        s3 = _mm_fnmadd_pd(v3, tc3, s3);
                        e += 4;
                    }
                    while e + 2 <= p1 {
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        let c0 = *u_col.add(e) as usize;
                        let c1 = *u_col.add(e + 1) as usize;
                        let v0 = _mm_loaddup_pd(u_val.add(e));
                        let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                        let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                        let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                        s0 = _mm_fnmadd_pd(v0, tc0, s0);
                        s1 = _mm_fnmadd_pd(v1, tc1, s1);
                        e += 2;
                    }
                    s = _mm_add_pd(_mm_add_pd(s0, s1), _mm_add_pd(s2, s3));
                    if e < p1 {
                        let c = *u_col.add(e) as usize;
                        let v = _mm_loaddup_pd(u_val.add(e));
                        let tc = _mm_loadu_pd(t_ptr.add(c * 2));
                        s = _mm_fnmadd_pd(v, tc, s);
                    }
                }
                let tj = s;
                let uj = if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
                let qv = _mm_add_pd(tj, uj);
                _mm_storeu_pd(q_ptr.add(j * 2), qv);
                pq_sc = _mm_fmadd_pd(pj, qv, pq_sc);
                if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                    let row = s_ls_bar.add(j * ks_pad);
                    let uy = _mm256_castpd128_pd256(uj);
                    let u0 = _mm256_permute4x64_pd::<0x00>(uy);
                    let u1 = _mm256_permute4x64_pd::<0x55>(uy);
                    for v in 0..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        us0[v] = _mm256_fmadd_pd(rv, u0, us0[v]);
                        us1[v] = _mm256_fmadd_pd(rv, u1, us1[v]);
                    }
                    if TAIL2 {
                        let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                        us0_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u0), us0_t2);
                        us1_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u1), us1_t2);
                    }
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let uy = _mm256_castpd128_pd256(uj);
                    let u0 = _mm256_permute4x64_pd::<0x00>(uy);
                    let u1 = _mm256_permute4x64_pd::<0x55>(uy);
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        let p0 = us0_buf_p.add(a);
                        let p1 = us1_buf_p.add(a);
                        _mm256_store_pd(p0, _mm256_fmadd_pd(rv, u0, _mm256_load_pd(p0)));
                        _mm256_store_pd(p1, _mm256_fmadd_pd(rv, u1, _mm256_load_pd(p1)));
                        a += 4;
                    }
                }
            }
            _mm_storeu_pd(sub_pq_ptr.add(sc * REDUCE_STRIDE), pq_sc);
            if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                let mut u0_arr = crate::par::Align32([0.0f64; 16]);
                let mut u1_arr = crate::par::Align32([0.0f64; 16]);
                for v in 0..V4 {
                    _mm256_store_pd(u0_arr.0.as_mut_ptr().add(v * 4), us0[v]);
                    _mm256_store_pd(u1_arr.0.as_mut_ptr().add(v * 4), us1[v]);
                }
                if TAIL2 {
                    _mm_storeu_pd(u0_arr.0.as_mut_ptr().add(V4 * 4), us0_t2);
                    _mm_storeu_pd(u1_arr.0.as_mut_ptr().add(V4 * 4), us1_t2);
                }
                let dst = sub_us_ptr.add(sc * ks * 2);
                for a in 0..ks {
                    *dst.add(a * 2) = u0_arr.0[a];
                    *dst.add(a * 2 + 1) = u1_arr.0[a];
                }
            } else if V4 == 5 {
                let dst = sub_us_ptr.add(sc * ks * 2);
                for a in 0..ks {
                    *dst.add(a * 2) = *us0_buf_p.add(a);
                    *dst.add(a * 2 + 1) = *us1_buf_p.add(a);
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_fwd_c0_avx2_w2<const HAS_DILU: bool, const FUSE_P: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::bwd_fwd_c0_avx2_w2_inner::<HAS_DILU, FUSE_P, $v4, $t2>(
                        sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                        sub_pq_ptr, sub_us_ptr,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_fwd_c0_avx512_w2_inner<const HAS_DILU: bool, const FUSE_P: bool, const KS_MODE: u8>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks >= 1 && ks <= 16 && ks <= ks_pad && (KS_MODE != 2 || ks_pad >= 10));
        // SAFETY: caller guarantees valid bounds over `a0..a1` in stage 0, `t_ptr` up to `(nl + ks) * 2`, `1 <= ks <= 16`.
        unsafe {
            let mut ts_arr = [0.0f64; 32];
            let ts = t_ptr.add(nl * 2);
            for a in 0..ks {
                ts_arr[a * 2] = *ts.add(a * 2);
                ts_arr[a * 2 + 1] = *ts.add(a * 2 + 1);
            }
            let mut te0 = [0.0f64; 8];
            let mut to0 = [0.0f64; 8];
            for i in 0..4 {
                te0[i * 2] = ts_arr[i * 4];
                te0[i * 2 + 1] = ts_arr[i * 4 + 1];
                to0[i * 2] = ts_arr[i * 4 + 2];
                to0[i * 2 + 1] = ts_arr[i * 4 + 3];
            }
            let ts_even0 = _mm512_loadu_pd(te0.as_ptr());
            let ts_odd0 = _mm512_loadu_pd(to0.as_ptr());
            let ts_8 = if KS_MODE == 2 { _mm_loadu_pd(ts_arr.as_ptr().add(16)) } else { _mm_setzero_pd() };
            let ts_9 = if KS_MODE == 2 { _mm_loadu_pd(ts_arr.as_ptr().add(18)) } else { _mm_setzero_pd() };
            let mut te1 = [0.0f64; 8];
            let mut to1 = [0.0f64; 8];
            if KS_MODE == 3 {
                for i in 0..4 {
                    te1[i * 2] = ts_arr[16 + i * 4];
                    te1[i * 2 + 1] = ts_arr[16 + i * 4 + 1];
                    to1[i * 2] = ts_arr[16 + i * 4 + 2];
                    to1[i * 2 + 1] = ts_arr[16 + i * 4 + 3];
                }
            }
            let ts_even1 = if KS_MODE == 3 { _mm512_loadu_pd(te1.as_ptr()) } else { _mm512_setzero_pd() };
            let ts_odd1 = if KS_MODE == 3 { _mm512_loadu_pd(to1.as_ptr()) } else { _mm512_setzero_pd() };
            let k0: u8 = if KS_MODE == 1 { ((1u16 << ks) - 1) as u8 } else { 0xFF };
            let k1: u8 = if KS_MODE == 3 { ((1u16 << (ks - 8)) - 1) as u8 } else { 0 };
            let beta_v = if FUSE_P { _mm_loadu_pd(beta.as_ptr()) } else { _mm_setzero_pd() };
            let mut pq_sc = _mm_setzero_pd();
            let mut us0_0 = _mm512_setzero_pd();
            let mut us1_0 = _mm512_setzero_pd();
            let mut us0_89 = _mm_setzero_pd();
            let mut us1_89 = _mm_setzero_pd();
            let mut us0_1 = _mm512_setzero_pd();
            let mut us1_1 = _mm512_setzero_pd();
            let mut p0_carry = if a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                if j + 4 < a1 {
                    _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                }
                let pj = if FUSE_P {
                    let pv = _mm_fmadd_pd(beta_v, _mm_loadu_pd(rhs_ptr.add(j * 2)), _mm_loadu_pd(rt_ptr.add(j * 2)));
                    _mm_storeu_pd(rhs_ptr.add(j * 2), pv);
                    pv
                } else {
                    _mm_loadu_pd(rhs_ptr.add(j * 2))
                };
                let row = s_ls_bar.add(j * ks_pad);
                let rv0 = if KS_MODE == 1 { _mm512_maskz_loadu_pd(k0, row) } else { _mm512_loadu_pd(row) };
                let rv0_e = _mm512_movedup_pd(rv0);
                let rv0_o = _mm512_unpackhi_pd(rv0, rv0);
                let mut acc = _mm512_fmadd_pd(rv0_o, ts_odd0, _mm512_mul_pd(rv0_e, ts_even0));
                let mut rv89 = _mm_setzero_pd();
                let mut rv1 = _mm512_setzero_pd();
                let s89 = if KS_MODE == 2 {
                    rv89 = _mm_loadu_pd(row.add(8));
                    _mm_fmadd_pd(_mm_unpackhi_pd(rv89, rv89), ts_9, _mm_mul_pd(_mm_movedup_pd(rv89), ts_8))
                } else {
                    if KS_MODE == 3 {
                        rv1 = _mm512_maskz_loadu_pd(k1, row.add(8));
                        let rv1_e = _mm512_movedup_pd(rv1);
                        let rv1_o = _mm512_unpackhi_pd(rv1, rv1);
                        acc = _mm512_fmadd_pd(rv1_e, ts_even1, acc);
                        acc = _mm512_fmadd_pd(rv1_o, ts_odd1, acc);
                    }
                    _mm_setzero_pd()
                };
                let a256 = _mm256_add_pd(_mm512_castpd512_pd256(acc), _mm512_extractf64x4_pd::<1>(acc));
                let mut sum = _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd::<1>(a256));
                if KS_MODE == 2 {
                    sum = _mm_add_pd(sum, s89);
                }
                let mut s = _mm_sub_pd(pj, sum);

                let p0 = p0_carry;
                let p1 = *u_ptr.add(j + 1) as usize;
                p0_carry = p1;
                let len = p1 - p0;
                if len < 4 {
                    if nl > 32_768 {
                        _mm_prefetch(t_ptr.add((*u_col.add(p0 + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        if len >= 2 {
                            _mm_prefetch(t_ptr.add((*u_col.add(p0 + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        }
                    }
                    if len == 1 {
                        let c0 = *u_col.add(p0) as usize;
                        s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                    } else if len >= 2 {
                        let c0 = *u_col.add(p0) as usize;
                        let c1 = *u_col.add(p0 + 1) as usize;
                        let s0 = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0)), _mm_loadu_pd(t_ptr.add(c0 * 2)), s);
                        let s1 = _mm_mul_pd(_mm_loaddup_pd(u_val.add(p0 + 1)), _mm_loadu_pd(t_ptr.add(c1 * 2)));
                        s = _mm_sub_pd(s0, s1);
                        if len == 3 {
                            let c2 = *u_col.add(p0 + 2) as usize;
                            s = _mm_fnmadd_pd(_mm_loaddup_pd(u_val.add(p0 + 2)), _mm_loadu_pd(t_ptr.add(c2 * 2)), s);
                        }
                    }
                } else {
                    let mut s0 = s;
                    let mut s1 = _mm_setzero_pd();
                    let mut s2 = _mm_setzero_pd();
                    let mut s3 = _mm_setzero_pd();
                    let mut e = p0;
                    while e + 4 <= p1 {
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 10) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        let c0 = *u_col.add(e) as usize;
                        let c1 = *u_col.add(e + 1) as usize;
                        let c2 = *u_col.add(e + 2) as usize;
                        let c3 = *u_col.add(e + 3) as usize;
                        let v0 = _mm_loaddup_pd(u_val.add(e));
                        let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                        let v2 = _mm_loaddup_pd(u_val.add(e + 2));
                        let v3 = _mm_loaddup_pd(u_val.add(e + 3));
                        let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                        let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                        let tc2 = _mm_loadu_pd(t_ptr.add(c2 * 2));
                        let tc3 = _mm_loadu_pd(t_ptr.add(c3 * 2));
                        s0 = _mm_fnmadd_pd(v0, tc0, s0);
                        s1 = _mm_fnmadd_pd(v1, tc1, s1);
                        s2 = _mm_fnmadd_pd(v2, tc2, s2);
                        s3 = _mm_fnmadd_pd(v3, tc3, s3);
                        e += 4;
                    }
                    while e + 2 <= p1 {
                        _mm_prefetch(t_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                        let c0 = *u_col.add(e) as usize;
                        let c1 = *u_col.add(e + 1) as usize;
                        let v0 = _mm_loaddup_pd(u_val.add(e));
                        let v1 = _mm_loaddup_pd(u_val.add(e + 1));
                        let tc0 = _mm_loadu_pd(t_ptr.add(c0 * 2));
                        let tc1 = _mm_loadu_pd(t_ptr.add(c1 * 2));
                        s0 = _mm_fnmadd_pd(v0, tc0, s0);
                        s1 = _mm_fnmadd_pd(v1, tc1, s1);
                        e += 2;
                    }
                    s = _mm_add_pd(_mm_add_pd(s0, s1), _mm_add_pd(s2, s3));
                    if e < p1 {
                        let c = *u_col.add(e) as usize;
                        let v = _mm_loaddup_pd(u_val.add(e));
                        let tc = _mm_loadu_pd(t_ptr.add(c * 2));
                        s = _mm_fnmadd_pd(v, tc, s);
                    }
                }
                let tj = s;
                let uj = if HAS_DILU {
                    _mm_fmadd_pd(_mm_set1_pd(*c_mid.add(j)), tj, pj)
                } else {
                    _mm_sub_pd(pj, tj)
                };
                _mm_storeu_pd(u_ptr_vec.add(j * 2), uj);
                let qv = _mm_add_pd(tj, uj);
                _mm_storeu_pd(q_ptr.add(j * 2), qv);
                pq_sc = _mm_fmadd_pd(pj, qv, pq_sc);
                let u0 = _mm512_broadcastsd_pd(uj);
                let u1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(uj, uj));
                us0_0 = _mm512_fmadd_pd(rv0, u0, us0_0);
                us1_0 = _mm512_fmadd_pd(rv0, u1, us1_0);
                if KS_MODE == 2 {
                    us0_89 = _mm_fmadd_pd(rv89, _mm_movedup_pd(uj), us0_89);
                    us1_89 = _mm_fmadd_pd(rv89, _mm_unpackhi_pd(uj, uj), us1_89);
                } else if KS_MODE == 3 {
                    us0_1 = _mm512_fmadd_pd(rv1, u0, us0_1);
                    us1_1 = _mm512_fmadd_pd(rv1, u1, us1_1);
                }
            }
            _mm_storeu_pd(sub_pq_ptr.add(sc * REDUCE_STRIDE), pq_sc);
            let mut u0_arr = [0.0f64; 16];
            let mut u1_arr = [0.0f64; 16];
            _mm512_storeu_pd(u0_arr.as_mut_ptr(), us0_0);
            _mm512_storeu_pd(u1_arr.as_mut_ptr(), us1_0);
            if KS_MODE == 2 {
                _mm_storeu_pd(u0_arr.as_mut_ptr().add(8), us0_89);
                _mm_storeu_pd(u1_arr.as_mut_ptr().add(8), us1_89);
            } else if KS_MODE == 3 {
                _mm512_mask_storeu_pd(u0_arr.as_mut_ptr().add(8), k1, us0_1);
                _mm512_mask_storeu_pd(u1_arr.as_mut_ptr().add(8), k1, us1_1);
            }
            let dst = sub_us_ptr.add(sc * ks * 2);
            for a in 0..ks {
                *dst.add(a * 2) = u0_arr[a];
                *dst.add(a * 2 + 1) = u1_arr[a];
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_fwd_c0_avx512_w2<const HAS_DILU: bool, const FUSE_P: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 2],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        if ks >= 1 && ks <= 8 {
            unsafe {
                Self::bwd_fwd_c0_avx512_w2_inner::<HAS_DILU, FUSE_P, 1>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                    sub_pq_ptr, sub_us_ptr,
                );
            }
        } else if ks <= 10 {
            unsafe {
                Self::bwd_fwd_c0_avx512_w2_inner::<HAS_DILU, FUSE_P, 2>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                    sub_pq_ptr, sub_us_ptr,
                );
            }
        } else if ks <= 16 {
            unsafe {
                Self::bwd_fwd_c0_avx512_w2_inner::<HAS_DILU, FUSE_P, 3>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                    sub_pq_ptr, sub_us_ptr,
                );
            }
        } else {
            unsafe {
                Self::bwd_fwd_c0_avx2_w2::<HAS_DILU, FUSE_P>(
                    sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                    sub_pq_ptr, sub_us_ptr,
                );
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    unsafe fn bwd_fwd_c0_avx2_w1_inner<const HAS_DILU: bool, const FUSE_P: bool, const V4: usize, const TAIL2: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 1],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        use std::arch::x86_64::*;
        debug_assert!(ks <= ks_pad && ks_pad <= 64 && ((ks <= 16 && (ks_pad & 1) == 0) || (ks > 16 && (ks_pad & 3) == 0)));
        // SAFETY: caller guarantees valid bounds over `a0..a1` in stage 0, `t_ptr` valid up to `nl + ks`,
        // `s_ls_bar` zero-padded in `ks..ks_pad`, and valid `sub_pq`/`sub_us` slots.
        unsafe {
            let mut ts0 = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let ts0_p = ts0.as_mut_ptr().cast::<f64>();
            if V4 >= 1 || TAIL2 {
                if ks > 0 {
                    std::ptr::copy_nonoverlapping(t_ptr.add(nl), ts0_p, ks);
                }
                for a in ks..ks_pad {
                    *ts0_p.add(a) = 0.0;
                }
            }
            let beta0 = beta[0];
            let mut pq_sc = 0.0f64;
            let mut us0 = [_mm256_setzero_pd(); 4];
            let mut us0_t2 = _mm_setzero_pd();
            let mut us0_buf = std::mem::MaybeUninit::<crate::par::Align32<64>>::uninit();
            let us0_buf_p = us0_buf.as_mut_ptr().cast::<f64>();
            if V4 == 5 {
                std::ptr::write_bytes(us0_buf_p, 0, ks_pad);
            }
            let mut p0_carry = if a0 < a1 { *u_ptr.add(a0) as usize } else { 0 };
            for j in a0..a1 {
                if (V4 >= 1 || TAIL2) && j + 4 < a1 {
                    _mm_prefetch(s_ls_bar.add((j + 4) * ks_pad).cast::<i8>(), _MM_HINT_T0);
                }
                let pj = if FUSE_P {
                    let pv = beta0.mul_add(*rhs_ptr.add(j), *rt_ptr.add(j));
                    *rhs_ptr.add(j) = pv;
                    pv
                } else {
                    *rhs_ptr.add(j)
                };
                let mut s = pj;
                if V4 >= 1 && V4 <= 4 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let mut d0 = _mm256_mul_pd(crate::par::loadu_pd256(row), _mm256_load_pd(ts0_p));
                    for v in 1..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(v * 4)), d0);
                    }
                    let mut h128 = _mm_add_pd(_mm256_castpd256_pd128(d0), _mm256_extractf128_pd::<1>(d0));
                    if TAIL2 {
                        h128 = _mm_fmadd_pd(_mm_loadu_pd(row.add(V4 * 4)), _mm_loadu_pd(ts0_p.add(V4 * 4)), h128);
                    }
                    let sum128 = _mm_add_sd(h128, _mm_unpackhi_pd(h128, h128));
                    s -= _mm_cvtsd_f64(sum128);
                } else if V4 == 0 && TAIL2 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let prod = _mm_mul_pd(_mm_loadu_pd(row), _mm_loadu_pd(ts0_p));
                    let sum128 = _mm_add_sd(prod, _mm_unpackhi_pd(prod, prod));
                    s -= _mm_cvtsd_f64(sum128);
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let mut d0 = _mm256_setzero_pd();
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        d0 = _mm256_fmadd_pd(rv, _mm256_load_pd(ts0_p.add(a)), d0);
                        a += 4;
                    }
                    let h128 = _mm_add_pd(_mm256_castpd256_pd128(d0), _mm256_extractf128_pd::<1>(d0));
                    let sum128 = _mm_add_sd(h128, _mm_unpackhi_pd(h128, h128));
                    s -= _mm_cvtsd_f64(sum128);
                }
                let p0 = p0_carry;
                let p1 = *u_ptr.add(j + 1) as usize;
                p0_carry = p1;
                let mut s0 = s;
                let mut s1 = 0.0f64;
                let mut e = p0;
                while e + 2 <= p1 {
                    _mm_prefetch(t_ptr.add(*u_col.add(e + 8) as usize).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(t_ptr.add(*u_col.add(e + 9) as usize).cast::<i8>(), _MM_HINT_T0);
                    let c0 = *u_col.add(e) as usize;
                    let c1 = *u_col.add(e + 1) as usize;
                    s0 -= *u_val.add(e) * *t_ptr.add(c0);
                    s1 -= *u_val.add(e + 1) * *t_ptr.add(c1);
                    e += 2;
                }
                if p1 - p0 < 2 {
                    _mm_prefetch(t_ptr.add(*u_col.add(p0 + 8) as usize).cast::<i8>(), _MM_HINT_T0);
                }
                s = s0 + s1;
                if e < p1 {
                    let c = *u_col.add(e) as usize;
                    s -= *u_val.add(e) * *t_ptr.add(c);
                }
                let tj = s;
                let uj = if HAS_DILU { pj + *c_mid.add(j) * tj } else { pj - tj };
                *u_ptr_vec.add(j) = uj;
                let qv = tj + uj;
                *q_ptr.add(j) = qv;
                pq_sc += pj * qv;
                if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                    let row = s_ls_bar.add(j * ks_pad);
                    let u0 = _mm256_set1_pd(uj);
                    for v in 0..V4 {
                        let rv = crate::par::loadu_pd256(row.add(v * 4));
                        us0[v] = _mm256_fmadd_pd(rv, u0, us0[v]);
                    }
                    if TAIL2 {
                        let rv2 = _mm_loadu_pd(row.add(V4 * 4));
                        us0_t2 = _mm_fmadd_pd(rv2, _mm256_castpd256_pd128(u0), us0_t2);
                    }
                } else if V4 == 5 {
                    let row = s_ls_bar.add(j * ks_pad);
                    let u0 = _mm256_set1_pd(uj);
                    let mut a = 0usize;
                    while a < ks_pad {
                        let rv = crate::par::loadu_pd256(row.add(a));
                        let p0 = us0_buf_p.add(a);
                        _mm256_store_pd(p0, _mm256_fmadd_pd(rv, u0, _mm256_load_pd(p0)));
                        a += 4;
                    }
                }
            }
            *sub_pq_ptr.add(sc * REDUCE_STRIDE) = pq_sc;
            if (V4 >= 1 && V4 <= 4) || (TAIL2 && V4 <= 4) {
                let mut u0_arr = crate::par::Align32([0.0f64; 16]);
                for v in 0..V4 {
                    _mm256_store_pd(u0_arr.0.as_mut_ptr().add(v * 4), us0[v]);
                }
                if TAIL2 {
                    _mm_storeu_pd(u0_arr.0.as_mut_ptr().add(V4 * 4), us0_t2);
                }
                std::ptr::copy_nonoverlapping(u0_arr.0.as_ptr(), sub_us_ptr.add(sc * ks), ks);
            } else if V4 == 5 {
                std::ptr::copy_nonoverlapping(us0_buf_p, sub_us_ptr.add(sc * ks), ks);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn bwd_fwd_c0_avx2_w1<const HAS_DILU: bool, const FUSE_P: bool>(
        sc: usize,
        a0: usize,
        a1: usize,
        nl: usize,
        ks: usize,
        ks_pad: usize,
        s_ls_bar: *const f64,
        c_mid: *const f64,
        u_ptr: *const u32,
        u_col: *const u32,
        u_val: *const f64,
        rhs_ptr: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; 1],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
    ) {
        macro_rules! go {
            ($v4:expr, $t2:expr) => {
                unsafe {
                    Self::bwd_fwd_c0_avx2_w1_inner::<HAS_DILU, FUSE_P, $v4, $t2>(
                        sc, a0, a1, nl, ks, ks_pad, s_ls_bar, c_mid, u_ptr, u_col, u_val, rhs_ptr, rt_ptr, beta, t_ptr, u_ptr_vec, q_ptr,
                        sub_pq_ptr, sub_us_ptr,
                    );
                }
            };
        }
        match ks_pad {
            0 => go!(0, false),
            2 => go!(0, true),
            4 => go!(1, false),
            6 => go!(1, true),
            8 => go!(2, false),
            10 => go!(2, true),
            12 => go!(3, false),
            14 => go!(3, true),
            16 => go!(4, false),
            _ => go!(5, false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn bwd_fwd_c0_inner<const W: usize, const HAS_DILU: bool, const AVX2: bool, const AVX512: bool, const FUSE_P: bool>(
        &self,
        sc: usize,
        p_mut: *mut f64,
        rt_ptr: *const f64,
        beta: &[f64; W],
        t_ptr: *const f64,
        u_ptr_vec: *mut f64,
        q_ptr: *mut f64,
        sub_pq_ptr: *mut f64,
        sub_us_ptr: *mut f64,
        has_small: bool,
    ) {
        debug_assert!(W <= 4);
        let nl = self.large_keep.len();
        let ks = if has_small { self.small_keep.len() } else { 0 };
        let ks_pad = if ks > 0 { self.ks_pad } else { 0 };
        let (a0, a1) = unsafe { (*self.sub_bounds.get_unchecked(sc) as usize, *self.sub_bounds.get_unchecked(sc + 1) as usize) };
        #[cfg(target_arch = "x86_64")]
        if AVX2 && ks_pad <= 64 && (W == 2 || W == 1) {
            unsafe {
                if W == 2 {
                    if AVX512 && ks >= 1 && ks <= 16 {
                        Self::bwd_fwd_c0_avx512_w2::<HAS_DILU, FUSE_P>(
                            sc,
                            a0,
                            a1,
                            nl,
                            ks,
                            ks_pad,
                            self.s_ls_bar.as_ptr(),
                            self.c_mid.as_ptr(),
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            p_mut,
                            rt_ptr,
                            &*(beta.as_ptr().cast::<[f64; 2]>()),
                            t_ptr,
                            u_ptr_vec,
                            q_ptr,
                            sub_pq_ptr,
                            sub_us_ptr,
                        );
                    } else {
                        Self::bwd_fwd_c0_avx2_w2::<HAS_DILU, FUSE_P>(
                            sc,
                            a0,
                            a1,
                            nl,
                            ks,
                            ks_pad,
                            self.s_ls_bar.as_ptr(),
                            self.c_mid.as_ptr(),
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            p_mut,
                            rt_ptr,
                            &*(beta.as_ptr().cast::<[f64; 2]>()),
                            t_ptr,
                            u_ptr_vec,
                            q_ptr,
                            sub_pq_ptr,
                            sub_us_ptr,
                        );
                    }
                } else {
                    Self::bwd_fwd_c0_avx2_w1::<HAS_DILU, FUSE_P>(
                        sc,
                        a0,
                        a1,
                        nl,
                        ks,
                        ks_pad,
                        self.s_ls_bar.as_ptr(),
                        self.c_mid.as_ptr(),
                        self.u_ptr.as_ptr(),
                        self.u_col.as_ptr(),
                        self.u_val.as_ptr(),
                        p_mut,
                        rt_ptr,
                        &*(beta.as_ptr().cast::<[f64; 1]>()),
                        t_ptr,
                        u_ptr_vec,
                        q_ptr,
                        sub_pq_ptr,
                        sub_us_ptr,
                    );
                }
            }
            return;
        }
        let mut pq_sc = [0.0f64; W];
        let mut us_arr = [std::mem::MaybeUninit::<f64>::uninit(); 64 * 4];
        let mut us_vec = if ks > 64 { vec![0.0f64; ks * W] } else { Vec::new() };
        if ks > 0 && ks <= 64 {
            us_arr[..ks * W].fill(std::mem::MaybeUninit::new(0.0));
        }
        unsafe {
            let ts = t_ptr.add(nl * W);
            for j in a0..a1 {
                let mut pj = [0.0f64; W];
                let p_j = p_mut.add(j * W);
                if FUSE_P {
                    let r_j = rt_ptr.add(j * W);
                    for l in 0..W {
                        let pv = *r_j.add(l) + beta[l] * *p_j.add(l);
                        *p_j.add(l) = pv;
                        pj[l] = pv;
                    }
                } else {
                    for l in 0..W {
                        pj[l] = *p_j.add(l);
                    }
                }
                let mut tj = pj;
                if ks > 0 {
                    let row = self.s_ls_bar.as_ptr().add(j * self.ks_pad);
                    let mut ds = [0.0f64; W];
                    for a in 0..ks {
                        let va = *row.add(a);
                        let tsa = ts.add(a * W);
                        for l in 0..W {
                            ds[l] += va * *tsa.add(l);
                        }
                    }
                    for l in 0..W {
                        tj[l] -= ds[l];
                    }
                }
                let p0 = *self.u_ptr.get_unchecked(j) as usize;
                let p1 = *self.u_ptr.get_unchecked(j + 1) as usize;
                for e in p0..p1 {
                    let col = *self.u_col.get_unchecked(e) as usize;
                    let v = *self.u_val.get_unchecked(e);
                    let tc = t_ptr.add(col * W);
                    for l in 0..W {
                        tj[l] -= v * *tc.add(l);
                    }
                }
                let mut uj = [0.0f64; W];
                if HAS_DILU {
                    let cj = *self.c_mid.get_unchecked(j);
                    for l in 0..W {
                        uj[l] = pj[l] + cj * tj[l];
                    }
                } else {
                    for l in 0..W {
                        uj[l] = pj[l] - tj[l];
                    }
                }
                let u_j = u_ptr_vec.add(j * W);
                let q_j = q_ptr.add(j * W);
                for l in 0..W {
                    *u_j.add(l) = uj[l];
                    let qv = tj[l] + uj[l];
                    *q_j.add(l) = qv;
                    pq_sc[l] += pj[l] * qv;
                }
                if ks > 0 {
                    let row = self.s_ls_bar.as_ptr().add(j * self.ks_pad);
                    if ks <= 64 {
                        let us_ptr = us_arr.as_mut_ptr().cast::<f64>();
                        for a in 0..ks {
                            let va = *row.add(a);
                            let urow = us_ptr.add(a * W);
                            for l in 0..W {
                                *urow.add(l) += va * uj[l];
                            }
                        }
                    } else {
                        for a in 0..ks {
                            let va = *row.add(a);
                            let off = a * W;
                            for l in 0..W {
                                us_vec[off + l] += va * uj[l];
                            }
                        }
                    }
                }
            }
            let pq_dst = sub_pq_ptr.add(sc * REDUCE_STRIDE);
            for l in 0..W {
                *pq_dst.add(l) = pq_sc[l];
            }
            if ks > 0 {
                let dst = sub_us_ptr.add(sc * ks * W);
                if ks <= 64 {
                    std::ptr::copy_nonoverlapping(us_arr.as_ptr().cast::<f64>(), dst, ks * W);
                } else {
                    std::ptr::copy_nonoverlapping(us_vec.as_ptr(), dst, ks * W);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn finish_pq_gamma<const W: usize>(&self, pt: &BatchPtrs<W>, sh: &mut WaveShared<W>) {
        let p_ptr = pt.p.0 as *const f64;
        let t_ptr = pt.t.0 as *const f64;
        let q_ptr = pt.q.0;
        let mut pq = [0.0f64; W];
        unsafe {
            for sc in 0..pt.n_sub {
                let src = pt.sub_pq.0.add(sc * REDUCE_STRIDE);
                for l in 0..W {
                    pq[l] += *src.add(l);
                }
            }
            if pt.ks > 0 {
                let mut us_arr = [0.0f64; 64 * 4];
                let mut us_vec = Vec::new();
                let us: &mut [f64] = if pt.ks <= 64 {
                    &mut us_arr[..pt.ks * W]
                } else {
                    us_vec.resize(pt.ks * W, 0.0);
                    &mut us_vec
                };
                for a in 0..pt.ks {
                    for l in 0..W {
                        us[a * W + l] = *p_ptr.add((pt.nl + a) * W + l) - *t_ptr.add((pt.nl + a) * W + l);
                    }
                }
                for sc in 0..pt.n_sub {
                    let src = pt.sub_us.0.add(sc * pt.ks * W);
                    for a in 0..pt.ks {
                        for l in 0..W {
                            us[a * W + l] -= *src.add(a * W + l);
                        }
                    }
                }
                for a in 0..pt.ks {
                    let mut s = [0.0f64; W];
                    for l in 0..W {
                        s[l] = us[a * W + l];
                    }
                    for b in 0..a {
                        let v = self.l_ss_bar[a * pt.ks + b];
                        for l in 0..W {
                            s[l] -= v * us[b * W + l];
                        }
                    }
                    for l in 0..W {
                        us[a * W + l] = s[l];
                        let qa = *t_ptr.add((pt.nl + a) * W + l) + s[l];
                        *q_ptr.add((pt.nl + a) * W + l) = qa;
                        pq[l] += *p_ptr.add((pt.nl + a) * W + l) * qa;
                    }
                }
            }
        }
        for l in 0..W {
            if sh.done[l] || sh.stalled[l] || sh.hit_max[l] {
                sh.gamma[l] = 0.0;
            } else if !(pq[l] > 0.0) || !pq[l].is_finite() {
                sh.done[l] = true;
                sh.gamma[l] = 0.0;
            } else if sh.iters[l] >= pt.maxiter_rem {
                sh.hit_max[l] = true;
                sh.gamma[l] = 0.0;
            } else {
                sh.gamma[l] = sh.rho[l] / pq[l];
            }
        }
    }

    #[inline(always)]
    unsafe fn check_converge_beta<const W: usize>(&self, pt: &BatchPtrs<W>, sh: &mut WaveShared<W>, last_of_wave: bool) {
        let mut txbr = [0.0f64; W];
        let mut rho_new = [0.0f64; W];
        unsafe {
            for vc in 0..pt.n_vc {
                let tb_src = pt.vc_txbr.0.add(vc * REDUCE_STRIDE);
                let rn_src = pt.vc_rho.0.add(vc * REDUCE_STRIDE);
                for l in 0..W {
                    txbr[l] += *tb_src.add(l);
                    rho_new[l] += *rn_src.add(l);
                }
            }
        }
        converge_beta_reduce(sh, txbr, rho_new, pt, last_of_wave);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ic0_session<const W: usize>(
        &self,
        ic0: &Ic0Data,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        #[cfg(target_arch = "x86_64")]
        if crate::par::has_avx512() {
            // SAFETY: `crate::par::has_avx512()` verified AVX-512F/DQ/VL + AVX2 + FMA support.
            return unsafe { self.run_ic0_session_avx512::<W>(ic0, pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt) };
        }
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support.
            return unsafe { self.run_ic0_session_avx2::<W>(ic0, pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt) };
        }
        self.run_ic0_session_inner::<W, false, false>(ic0, pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_ic0_session_avx512<const W: usize>(
        &self,
        ic0: &Ic0Data,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        self.run_ic0_session_inner::<W, true, true>(ic0, pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_ic0_session_avx2<const W: usize>(
        &self,
        ic0: &Ic0Data,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        self.run_ic0_session_inner::<W, true, false>(ic0, pt, sh_ptr, wave_len, nt, bar, tid, ctx_opt)
    }

    #[inline(always)]
    unsafe fn ic0_fwd_bwd_solve<const W: usize, const AVX2: bool, const AVX512: bool>(
        &self,
        ic0: &Ic0Data,
        z_f32: *mut f32,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
    ) {
        let lp = &self.l_ptr;
        let lc = &self.l_col;
        let liv = &ic0.l_ic_val;
        let up = &self.u_ptr;
        let uc = &self.u_col;
        let uiv = &ic0.u_ic_val;
        let pref_z = self.large_keep.len() >= 65_536;
        let mut dirty_tid0 = false;

        let run_fwd = |a0: usize, a1: usize, use_split_prefix: bool, is_split_suffix: bool| unsafe {
            #[cfg(target_arch = "x86_64")]
            if AVX512 && W == 2 {
                if pref_z {
                    if use_split_prefix {
                        ic0_fwd_range_w2_f32_avx512::<true, false, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    } else if is_split_suffix {
                        ic0_fwd_range_w2_f32_avx512::<false, true, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    } else {
                        ic0_fwd_range_w2_f32_avx512::<false, false, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    }
                } else if use_split_prefix {
                    ic0_fwd_range_w2_f32_avx512::<true, false, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                } else if is_split_suffix {
                    ic0_fwd_range_w2_f32_avx512::<false, true, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                } else {
                    ic0_fwd_range_w2_f32_avx512::<false, false, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if AVX2 && W == 2 {
                if pref_z {
                    if use_split_prefix {
                        ic0_fwd_range_w2_f32_avx2::<true, false, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    } else if is_split_suffix {
                        ic0_fwd_range_w2_f32_avx2::<false, true, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    } else {
                        ic0_fwd_range_w2_f32_avx2::<false, false, true>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                    }
                } else if use_split_prefix {
                    ic0_fwd_range_w2_f32_avx2::<true, false, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                } else if is_split_suffix {
                    ic0_fwd_range_w2_f32_avx2::<false, true, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                } else {
                    ic0_fwd_range_w2_f32_avx2::<false, false, false>(a0, a1, lp.as_ptr(), self.l_split.as_ptr(), lc.as_ptr(), liv.as_ptr(), z_f32);
                }
                return;
            }
            let _ = (AVX2, use_split_prefix, is_split_suffix);
            for j in a0..a1 {
                let p0 = if is_split_suffix { *self.l_split.get_unchecked(j) as usize } else { *lp.get_unchecked(j) as usize };
                let p1 = if use_split_prefix { *self.l_split.get_unchecked(j) as usize } else { *lp.get_unchecked(j + 1) as usize };
                let mut s = [0.0f32; W];
                for l in 0..W {
                    s[l] = *z_f32.add(j * W + l);
                }
                for e in p0..p1 {
                    let c = *lc.get_unchecked(e) as usize;
                    let v = *liv.get_unchecked(e);
                    for l in 0..W {
                        s[l] -= v * *z_f32.add(c * W + l);
                    }
                }
                for l in 0..W {
                    *z_f32.add(j * W + l) = s[l];
                }
            }
        };

        let skip_c0_fwd = matches!(
            self.stages.first(),
            Some(&WaveStage::Parallel { sc0, sc1 })
                if self.l_ptr[self.sub_bounds[sc1 as usize] as usize]
                    == self.l_ptr[self.sub_bounds[sc0 as usize] as usize]
        );
        let fwd_stages = if skip_c0_fwd { &self.stages[1..] } else { &self.stages[..] };
        for &st in fwd_stages {
            match st {
                WaveStage::Parallel { sc0, sc1 } => {
                    if nt > 1 && dirty_tid0 {
                        bar.expect("bar").wait();
                        dirty_tid0 = false;
                    }
                    for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                        run_fwd(self.sub_bounds[sc] as usize, self.sub_bounds[sc + 1] as usize, false, false);
                    }
                    if nt > 1 {
                        bar.expect("bar").wait();
                    }
                }
                WaveStage::Serial { sc } => {
                    if tid == 0 {
                        run_fwd(self.sub_bounds[sc as usize] as usize, self.sub_bounds[sc as usize + 1] as usize, false, false);
                    }
                    dirty_tid0 = true;
                }
                WaveStage::SplitSerial { sc, pre_sc0, pre_sc1 } => {
                    if nt > 1 && dirty_tid0 {
                        bar.expect("bar").wait();
                    }
                    for psc in (pre_sc0 as usize + tid..pre_sc1 as usize).step_by(nt) {
                        run_fwd(self.pre_bounds[psc] as usize, self.pre_bounds[psc + 1] as usize, true, false);
                    }
                    if nt > 1 {
                        bar.expect("bar").wait();
                    }
                    if tid == 0 {
                        run_fwd(self.sub_bounds[sc as usize] as usize, self.sub_bounds[sc as usize + 1] as usize, false, true);
                    }
                    dirty_tid0 = true;
                }
            }
        }

        let run_bwd = |a0: usize, a1: usize| unsafe {
            #[cfg(target_arch = "x86_64")]
            if AVX512 && W == 2 {
                if pref_z {
                    ic0_bwd_range_w2_f32_avx512::<true>(a0, a1, up.as_ptr(), uc.as_ptr(), uiv.as_ptr(), z_f32);
                } else {
                    ic0_bwd_range_w2_f32_avx512::<false>(a0, a1, up.as_ptr(), uc.as_ptr(), uiv.as_ptr(), z_f32);
                }
                return;
            }
            #[cfg(target_arch = "x86_64")]
            if AVX2 && W == 2 {
                if pref_z {
                    ic0_bwd_range_w2_f32_avx2::<true>(a0, a1, up.as_ptr(), uc.as_ptr(), uiv.as_ptr(), z_f32);
                } else {
                    ic0_bwd_range_w2_f32_avx2::<false>(a0, a1, up.as_ptr(), uc.as_ptr(), uiv.as_ptr(), z_f32);
                }
                return;
            }
            for j in (a0..a1).rev() {
                let p0 = *up.get_unchecked(j) as usize;
                let p1 = *up.get_unchecked(j + 1) as usize;
                let mut s = [0.0f32; W];
                for l in 0..W {
                    s[l] = *z_f32.add(j * W + l);
                }
                for e in p0..p1 {
                    let c = *uc.get_unchecked(e) as usize;
                    let v = *uiv.get_unchecked(e);
                    for l in 0..W {
                        s[l] -= v * *z_f32.add(c * W + l);
                    }
                }
                for l in 0..W {
                    *z_f32.add(j * W + l) = s[l];
                }
            }
        };

        for &st in self.stages.iter().rev() {
            match st {
                WaveStage::Parallel { sc0, sc1 } => {
                    if nt > 1 && dirty_tid0 {
                        bar.expect("bar").wait();
                        dirty_tid0 = false;
                    }
                    for sc in (sc0 as usize + tid..sc1 as usize).step_by(nt) {
                        run_bwd(self.sub_bounds[sc] as usize, self.sub_bounds[sc + 1] as usize);
                    }
                    if nt > 1 {
                        bar.expect("bar").wait();
                    }
                }
                WaveStage::Serial { sc } | WaveStage::SplitSerial { sc, .. } => {
                    if tid == 0 {
                        run_bwd(self.sub_bounds[sc as usize] as usize, self.sub_bounds[sc as usize + 1] as usize);
                    }
                    dirty_tid0 = true;
                }
            }
        }
        if nt > 1 && dirty_tid0 {
            bar.expect("bar").wait();
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn run_ic0_session_inner<const W: usize, const AVX2: bool, const AVX512: bool>(
        &self,
        ic0: &Ic0Data,
        pt: &BatchPtrs<W>,
        sh_ptr: usize,
        wave_len: usize,
        nt: usize,
        bar: Option<&SpinBarrier>,
        tid: usize,
        ctx_opt: Option<&Ctx>,
    ) -> Result<(), RfError> {
        let sh_raw = sh_ptr as *mut Ic0Shared<W>;
        let bt_mut = pt.bt.0;
        let bt_const = pt.bt.0 as *const f64;
        let xt_mut = pt.xt.0;
        let rt_mut = pt.rt.0;
        let zt_mut = pt.t.0;
        let zt_const = pt.t.0 as *const f64;
        let zf32_mut = unsafe { (*sh_raw).zf32.0 };
        let p_mut = pt.p.0;
        let p_const = pt.p.0 as *const f64;
        let q_mut = pt.q.0;
        let r_const = pt.r_ptr as *const f64;
        let isq = &ic0.isq_ic;
        let iv_d = &self.inv_sqrt_d;

        if !unsafe { (&*sh_raw).wave.init_done.load(Ordering::Acquire) } {
            for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                // SAFETY: disjoint `[v0..v1)` within `0..nl`, valid slices.
                unsafe {
                    for i in v0..v1 {
                        let gl = *self.large_keep.get_unchecked(i) as usize;
                        let iv = *iv_d.get_unchecked(i);
                        let si = f64::from(*isq.get_unchecked(i));
                        let src = r_const.add(gl * pt.stride);
                        let off = i * W;
                        for l in 0..W {
                            let b = *src.add(pt.cols[l]) * iv;
                            *bt_mut.add(off + l) = b;
                            *xt_mut.add(off + l) = 0.0;
                            *rt_mut.add(off + l) = b;
                            *zf32_mut.add(off + l) = (b * si) as f32;
                        }
                    }
                }
            }
            if tid == 0 && pt.ks > 0 {
                unsafe {
                    for a in 0..pt.ks {
                        let gs = *self.small_keep.get_unchecked(a) as usize;
                        let iv = *iv_d.get_unchecked(pt.nl + a);
                        let src = r_const.add(gs * pt.stride);
                        let off = (pt.nl + a) * W;
                        for l in 0..W {
                            let b = *src.add(pt.cols[l]) * iv;
                            *bt_mut.add(off + l) = b;
                            *xt_mut.add(off + l) = 0.0;
                            *rt_mut.add(off + l) = b;
                        }
                    }
                    let rs = std::slice::from_raw_parts(rt_mut.add(pt.nl * W), pt.ks * W);
                    let zs = std::slice::from_raw_parts_mut(zt_mut.add(pt.nl * W), pt.ks * W);
                    if let Some(ref d) = ic0.dense_s {
                        d.apply(rs, zs, pt.ks, W, &Pool::serial());
                    } else {
                        zs.fill(0.0);
                    }
                    let ps = std::slice::from_raw_parts_mut(p_mut.add(pt.nl * W), pt.ks * W);
                    ps.copy_from_slice(zs);
                    let mut rz_s = [0.0f64; W];
                    for a in 0..pt.ks {
                        for l in 0..W {
                            rz_s[l] += rs[a * W + l] * zs[a * W + l];
                        }
                    }
                    (*sh_raw).rz_s = rz_s;
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            unsafe {
                self.ic0_fwd_bwd_solve::<W, AVX2, AVX512>(ic0, zf32_mut, nt, bar, tid);
            }

            for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                let mut sum = [0.0f64; W];
                unsafe {
                    for i in v0..v1 {
                        let si = f64::from(*isq.get_unchecked(i));
                        let off = i * W;
                        for l in 0..W {
                            let zv = f64::from(*zf32_mut.add(off + l)) * si;
                            *zt_mut.add(off + l) = zv;
                            *p_mut.add(off + l) = zv;
                            sum[l] += *rt_mut.add(off + l) * zv;
                        }
                    }
                    let dst = pt.vc_rho.0.add(vc * REDUCE_STRIDE);
                    for l in 0..W {
                        *dst.add(l) = sum[l];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            if tid == 0 {
                let ic_sh = unsafe { &mut *sh_raw };
                let mut rho = if pt.ks > 0 { ic_sh.rz_s } else { [0.0f64; W] };
                unsafe {
                    for vc in 0..pt.n_vc_large {
                        let src = pt.vc_rho.0.add(vc * REDUCE_STRIDE);
                        for l in 0..W {
                            rho[l] += *src.add(l);
                        }
                    }
                }
                ic_sh.wave.rho = rho;
                let mut any_done = false;
                for l in 0..W {
                    let rho0 = rho[l];
                    if rho0 <= pt.floor[l] || !(rho0 > 0.0) || !rho0.is_finite() {
                        ic_sh.wave.done[l] = true;
                        any_done = true;
                    }
                }
                let all_done = ic_sh.wave.done.iter().all(|&d| d);
                if all_done {
                    ic_sh.wave.all_finished.store(true, Ordering::Release);
                } else if any_done {
                    unsafe {
                        for j in pt.nl..pt.nk {
                            for l in 0..W {
                                if ic_sh.wave.done[l] {
                                    *p_mut.add(j * W + l) = 0.0;
                                }
                            }
                        }
                    }
                }
                ic_sh.wave.init_done.store(true, Ordering::Release);
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
            let ic_sh = unsafe { &*sh_raw };
            if ic_sh.wave.all_finished.load(Ordering::Acquire) {
                return Ok(());
            }
            if ic_sh.wave.done.iter().any(|&d| d) {
                for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                    let v0 = vc * VEC_CHUNK;
                    let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                    unsafe {
                        for i in v0..v1 {
                            for l in 0..W {
                                if ic_sh.wave.done[l] {
                                    *p_mut.add(i * W + l) = 0.0;
                                }
                            }
                        }
                    }
                }
                if nt > 1 {
                    bar.expect("bar").wait();
                }
            }
        }

        let ps_ptr = unsafe { p_const.add(pt.nl * W) };
        for step_idx in 0..wave_len {
            if nt == 1 {
                if let Some(ctx) = ctx_opt {
                    if (step_idx & 7) == 7 {
                        ctx.check()?;
                    }
                }
                let sh = unsafe { &(&*sh_raw).wave };
                if sh.done.iter().zip(&sh.stalled).zip(&sh.hit_max).all(|((&d, &s), &h)| d || s || h) {
                    sh.all_finished.store(true, Ordering::Release);
                    break;
                }
            }

            // 1. Edge-balanced parallel SpMV `q_l = A_LL_bar p_l + S_LS_bar p_s`, accumulating `vc_pq` and `vc_qs`.
            for sc in (tid..pt.n_sub).step_by(nt) {
                let v0 = ic0.spmv_bounds[sc] as usize;
                let v1 = ic0.spmv_bounds[sc + 1] as usize;
                let pq_dst = unsafe { pt.sub_pq.0.add(sc * REDUCE_STRIDE) };
                let qs_dst = unsafe { pt.sub_us.0.add(sc * pt.ks * W) };
                #[cfg(target_arch = "x86_64")]
                if AVX512 && W == 2 && pt.ks >= 1 && pt.ks <= 16 {
                    unsafe {
                        ic0_spmv_chunk_w2_avx512(
                            v0,
                            v1,
                            pt.ks,
                            self.ks_pad,
                            self.large_keep.len(),
                            self.l_ptr.as_ptr(),
                            self.l_col.as_ptr(),
                            self.l_val.as_ptr(),
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            self.s_ls_bar.as_ptr(),
                            p_const,
                            ps_ptr,
                            q_mut,
                            qs_dst,
                            pq_dst,
                        );
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if AVX2 && W == 2 {
                    unsafe {
                        ic0_spmv_chunk_w2_avx2(
                            v0,
                            v1,
                            pt.ks,
                            self.ks_pad,
                            self.large_keep.len(),
                            self.l_ptr.as_ptr(),
                            self.l_col.as_ptr(),
                            self.l_val.as_ptr(),
                            self.u_ptr.as_ptr(),
                            self.u_col.as_ptr(),
                            self.u_val.as_ptr(),
                            self.s_ls_bar.as_ptr(),
                            p_const,
                            ps_ptr,
                            q_mut,
                            qs_dst,
                            pq_dst,
                        );
                    }
                    continue;
                }
                unsafe {
                    let mut pq_loc = [0.0f64; W];
                    if pt.ks > 0 {
                        std::ptr::write_bytes(qs_dst, 0, pt.ks * W);
                    }
                    for i in v0..v1 {
                        let off = i * W;
                        let mut qv = [0.0f64; W];
                        for l in 0..W {
                            qv[l] = *p_const.add(off + l);
                        }
                        let lp0 = *self.l_ptr.get_unchecked(i) as usize;
                        let lp1 = *self.l_ptr.get_unchecked(i + 1) as usize;
                        for e in lp0..lp1 {
                            let c = *self.l_col.get_unchecked(e) as usize;
                            let v = *self.l_val.get_unchecked(e);
                            for l in 0..W {
                                qv[l] += v * *p_const.add(c * W + l);
                            }
                        }
                        let up0 = *self.u_ptr.get_unchecked(i) as usize;
                        let up1 = *self.u_ptr.get_unchecked(i + 1) as usize;
                        for e in up0..up1 {
                            let c = *self.u_col.get_unchecked(e) as usize;
                            let v = *self.u_val.get_unchecked(e);
                            for l in 0..W {
                                qv[l] += v * *p_const.add(c * W + l);
                            }
                        }
                        if pt.ks > 0 {
                            let s_row = self.s_ls_bar.as_ptr().add(i * self.ks_pad);
                            for a in 0..pt.ks {
                                let sv = *s_row.add(a);
                                for l in 0..W {
                                    qv[l] += sv * *ps_ptr.add(a * W + l);
                                    *qs_dst.add(a * W + l) += sv * *p_const.add(off + l);
                                }
                            }
                        }
                        for l in 0..W {
                            *q_mut.add(off + l) = qv[l];
                            pq_loc[l] += *p_const.add(off + l) * qv[l];
                        }
                    }
                    for l in 0..W {
                        *pq_dst.add(l) = pq_loc[l];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 2. Tid 0: reduce `q_s` & `pq`, compute `gamma`, update small `(x_s, r_s, z_s)`.
            if tid == 0 {
                let ic_sh = unsafe { &mut *sh_raw };
                let mut pq = [0.0f64; W];
                unsafe {
                    for sc in 0..pt.n_sub {
                        let src = pt.sub_pq.0.add(sc * REDUCE_STRIDE);
                        for l in 0..W {
                            pq[l] += *src.add(l);
                        }
                    }
                    if pt.ks > 0 {
                        let s_base = pt.nl * W;
                        let qs_out = q_mut.add(s_base);
                        for a in 0..pt.ks {
                            let mut row = [0.0f64; W];
                            for b in 0..pt.ks {
                                let sv = ic0.s_ss_bar[a * pt.ks + b];
                                for l in 0..W {
                                    row[l] += sv * *ps_ptr.add(b * W + l);
                                }
                            }
                            for l in 0..W {
                                *qs_out.add(a * W + l) = row[l];
                            }
                        }
                        for sc in 0..pt.n_sub {
                            let src = pt.sub_us.0.add(sc * pt.ks * W);
                            for idx in 0..pt.ks * W {
                                *qs_out.add(idx) += *src.add(idx);
                            }
                        }
                        for a in 0..pt.ks {
                            for l in 0..W {
                                pq[l] += *ps_ptr.add(a * W + l) * *qs_out.add(a * W + l);
                            }
                        }
                    }
                }
                for l in 0..W {
                    if ic_sh.wave.done[l] || ic_sh.wave.stalled[l] || ic_sh.wave.hit_max[l] {
                        ic_sh.wave.gamma[l] = 0.0;
                    } else if !(pq[l] > 0.0) || !pq[l].is_finite() {
                        ic_sh.wave.done[l] = true;
                        ic_sh.wave.gamma[l] = 0.0;
                    } else if ic_sh.wave.iters[l] >= pt.maxiter_rem {
                        ic_sh.wave.hit_max[l] = true;
                        ic_sh.wave.gamma[l] = 0.0;
                    } else {
                        ic_sh.wave.gamma[l] = ic_sh.wave.rho[l] / pq[l];
                    }
                }
                if pt.ks > 0 {
                    let g = ic_sh.wave.gamma;
                    let s_base = pt.nl * W;
                    let mut xrs = [0.0f64; W];
                    let mut rzs = [0.0f64; W];
                    unsafe {
                        for a in 0..pt.ks {
                            let off = s_base + a * W;
                            for l in 0..W {
                                let xv = *xt_mut.add(off + l) + g[l] * *p_const.add(off + l);
                                let rv = *rt_mut.add(off + l) - g[l] * *q_mut.add(off + l);
                                *xt_mut.add(off + l) = xv;
                                *rt_mut.add(off + l) = rv;
                                xrs[l] += xv * (*bt_const.add(off + l) + rv);
                            }
                        }
                        let rs = std::slice::from_raw_parts(rt_mut.add(s_base), pt.ks * W);
                        let zs = std::slice::from_raw_parts_mut(zt_mut.add(s_base), pt.ks * W);
                        if let Some(ref d) = ic0.dense_s {
                            d.apply(rs, zs, pt.ks, W, &Pool::serial());
                        } else {
                            zs.fill(0.0);
                        }
                        for a in 0..pt.ks {
                            for l in 0..W {
                                rzs[l] += rs[a * W + l] * zs[a * W + l];
                            }
                        }
                    }
                    ic_sh.txbr_s = xrs;
                    ic_sh.rz_s = rzs;
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 3. Parallel large update `(x_l, r_l)`, `vc_txbr`, and pre-scale `z_f32 = isq_ic * r_l`.
            let gamma = unsafe { (&*sh_raw).wave.gamma };
            for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                let tb_dst = unsafe { pt.vc_txbr.0.add(vc * REDUCE_STRIDE) };
                #[cfg(target_arch = "x86_64")]
                if AVX512 && W == 2 {
                    unsafe {
                        let g2 = [gamma[0], gamma[1]];
                        ic0_vec_upd_prescale_w2_avx512(v0, v1, xt_mut, rt_mut, zf32_mut, bt_const, p_const, q_mut, isq.as_ptr(), &g2, tb_dst);
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if AVX2 && W == 2 {
                    unsafe {
                        let g2 = [gamma[0], gamma[1]];
                        ic0_vec_upd_prescale_w2_avx2(v0, v1, xt_mut, rt_mut, zf32_mut, bt_const, p_const, q_mut, isq.as_ptr(), &g2, tb_dst);
                    }
                    continue;
                }
                let mut tb_loc = [0.0f64; W];
                unsafe {
                    for i in v0..v1 {
                        let si = f64::from(*isq.get_unchecked(i));
                        let off = i * W;
                        for l in 0..W {
                            let xv = *xt_mut.add(off + l) + gamma[l] * *p_const.add(off + l);
                            let rv = *rt_mut.add(off + l) - gamma[l] * *q_mut.add(off + l);
                            *xt_mut.add(off + l) = xv;
                            *rt_mut.add(off + l) = rv;
                            *zf32_mut.add(off + l) = (rv * si) as f32;
                            tb_loc[l] += xv * (*bt_const.add(off + l) + rv);
                        }
                    }
                    for l in 0..W {
                        *tb_dst.add(l) = tb_loc[l];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 4-5. Color-parallel `f32` forward and backward IC(0) substitution on `z_f32`.
            unsafe {
                self.ic0_fwd_bwd_solve::<W, AVX2, AVX512>(ic0, zf32_mut, nt, bar, tid);
            }

            // 6. Parallel post-scale `z_l = isq_ic * z_f32` and accumulate `vc_rho`.
            for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                let rn_dst = unsafe { pt.vc_rho.0.add(vc * REDUCE_STRIDE) };
                #[cfg(target_arch = "x86_64")]
                if AVX512 && W == 2 {
                    unsafe {
                        ic0_postscale_dot_w2_avx512(v0, v1, zf32_mut, zt_mut, rt_mut, isq.as_ptr(), rn_dst);
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if AVX2 && W == 2 {
                    unsafe {
                        ic0_postscale_dot_w2_avx2(v0, v1, zf32_mut, zt_mut, rt_mut, isq.as_ptr(), rn_dst);
                    }
                    continue;
                }
                let mut rn_loc = [0.0f64; W];
                unsafe {
                    for i in v0..v1 {
                        let si = f64::from(*isq.get_unchecked(i));
                        let off = i * W;
                        for l in 0..W {
                            let zv = f64::from(*zf32_mut.add(off + l)) * si;
                            *zt_mut.add(off + l) = zv;
                            rn_loc[l] += *rt_mut.add(off + l) * zv;
                        }
                    }
                    for l in 0..W {
                        *rn_dst.add(l) = rn_loc[l];
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            // 7. Tid 0: reduce `vc_txbr` & `vc_rho`, check convergence & stall, compute `beta`, update `p_s`.
            if tid == 0 {
                let ic_sh = unsafe { &mut *sh_raw };
                let mut txbr = if pt.ks > 0 { ic_sh.txbr_s } else { [0.0f64; W] };
                let mut rho_new = if pt.ks > 0 { ic_sh.rz_s } else { [0.0f64; W] };
                unsafe {
                    for vc in 0..pt.n_vc_large {
                        let tb_src = pt.vc_txbr.0.add(vc * REDUCE_STRIDE);
                        let rn_src = pt.vc_rho.0.add(vc * REDUCE_STRIDE);
                        for l in 0..W {
                            txbr[l] += *tb_src.add(l);
                            rho_new[l] += *rn_src.add(l);
                        }
                    }
                }
                converge_beta_reduce(&mut ic_sh.wave, txbr, rho_new, pt, step_idx + 1 == wave_len);
                if !ic_sh.wave.all_finished.load(Ordering::Relaxed) && pt.ks > 0 {
                    let beta = ic_sh.wave.beta;
                    let s_base = pt.nl * W;
                    for a in 0..pt.ks {
                        let off = s_base + a * W;
                        for l in 0..W {
                            unsafe {
                                *p_mut.add(off + l) = *zt_const.add(off + l) + beta[l] * *p_const.add(off + l);
                            }
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }

            let ic_sh = unsafe { &*sh_raw };
            if ic_sh.wave.all_finished.load(Ordering::Acquire) {
                break;
            }

            // 8. Parallel `p_l = z_l + beta * p_l`.
            let beta = ic_sh.wave.beta;
            for vc in thread_slice(0, pt.n_vc_large, tid, nt) {
                let v0 = vc * VEC_CHUNK;
                let v1 = (v0 + VEC_CHUNK).min(pt.nl);
                #[cfg(target_arch = "x86_64")]
                if AVX512 && W == 2 {
                    unsafe {
                        let b2 = [beta[0], beta[1]];
                        ic0_upd_p_w2_avx512(v0, v1, p_mut, zt_const, &b2);
                    }
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if AVX2 && W == 2 {
                    unsafe {
                        let b2 = [beta[0], beta[1]];
                        ic0_upd_p_w2_avx2(v0, v1, p_mut, zt_const, &b2);
                    }
                    continue;
                }
                unsafe {
                    for i in v0..v1 {
                        let off = i * W;
                        for l in 0..W {
                            *p_mut.add(off + l) = *zt_const.add(off + l) + beta[l] * *p_const.add(off + l);
                        }
                    }
                }
            }
            if nt > 1 {
                bar.expect("bar").wait();
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

#[derive(Clone, Copy)]
struct SyncMutU32Ptr(*mut u32);
unsafe impl Send for SyncMutU32Ptr {}
unsafe impl Sync for SyncMutU32Ptr {}

#[derive(Clone, Copy)]
struct SyncMutF32Ptr(*mut f32);
unsafe impl Send for SyncMutF32Ptr {}
unsafe impl Sync for SyncMutF32Ptr {}

#[inline(always)]
fn converge_beta_reduce<const W: usize>(
    sh: &mut WaveShared<W>,
    txbr: [f64; W],
    rho_new: [f64; W],
    pt: &BatchPtrs<W>,
    last_of_wave: bool,
) {
    for l in 0..W {
        if sh.done[l] || sh.stalled[l] || sh.hit_max[l] {
            sh.beta[l] = 0.0;
            continue;
        }
        sh.iters[l] += 1;
        let it = sh.iters[l];
        sh.ring[l][(it - 1) % WINDOW] = sh.gamma[l] * sh.rho[l];
        let xb_plus_xr = pt.bx[l] + txbr[l];
        let (ssk, tol2_l) = if pt.ss1[l] < 0.0 {
            (xb_plus_xr.max(0.0), pt.tol2 * pt.ss1[l] * pt.ss1[l])
        } else {
            (pt.ss1[l] - xb_plus_xr, pt.tol2)
        };
        let thr = (tol2_l * ssk).max(pt.floor[l]);
        let rn = rho_new[l];
        let xi1 = sh.ring[l][(it - 1) % WINDOW];
        let xi2 = sh.ring[l][(it + WINDOW - 2) % WINDOW];
        let xi3 = sh.ring[l][(it + WINDOW - 3) % WINDOW];
        let fast_done = it >= 2
            && xi1 <= 0.25 * thr
            && xi1 <= 0.25 * xi2
            && rn <= 0.25 * sh.rho[l]
            && sh.gamma[l] * rn <= 0.05 * thr;
        let geo_done = if it >= 3 && xi2 > 0.0 && xi3 > 0.0 && sh.rho[l] > 0.0 {
            let q = (xi1 / xi2).max(xi2 / xi3).max(rn / sh.rho[l]);
            if q <= 0.85 {
                let inv_1mq = 1.0 / (1.0 - q);
                xi1 * (q * inv_1mq) <= 0.50 * thr && sh.gamma[l] * rn * inv_1mq <= 0.50 * thr
            } else {
                false
            }
        } else {
            false
        };
        let converged = (it >= WINDOW && sh.ring[l].iter().sum::<f64>() <= thr)
            || fast_done
            || geo_done
            || rn <= pt.floor[l]
            || !(rn > 0.0);
        if converged {
            sh.done[l] = true;
            sh.beta[l] = 0.0;
            continue;
        }
        if pt.allow_stall_abort {
            if it == STALL_FROM {
                sh.rho_30[l] = rn;
            } else if it == STALL_AT && sh.rho_30[l] > 0.0 {
                let span = (STALL_AT - STALL_FROM) as f64;
                let rh = (rn / sh.rho_30[l]).powf(1.0 / span);
                if rh > 0.92 {
                    let rem = if rh < 1.0 { (rn / thr).ln().max(0.0) / (1.0 / rh).ln() } else { 1e9 };
                    if rem > 150.0 {
                        sh.stalled[l] = true;
                        sh.beta[l] = 0.0;
                        continue;
                    }
                }
            }
        }
        sh.beta[l] = rn / sh.rho[l];
        sh.rho[l] = rn;
    }
    let all_done = sh.done.iter().zip(&sh.stalled).zip(&sh.hit_max).all(|((&d, &s), &h)| d || s || h);
    let any_stalled = pt.allow_stall_abort && sh.stalled.iter().any(|&s| s);
    let any_hit = sh.hit_max.iter().any(|&h| h);
    if all_done || any_stalled || any_hit {
        sh.all_finished.store(true, Ordering::Release);
        sh.stop_wave.store(true, Ordering::Release);
    } else if last_of_wave {
        sh.stop_wave.store(true, Ordering::Release);
    }
}

struct Ic0Shared<const W: usize> {
    wave: WaveShared<W>,
    txbr_s: [f64; W],
    rz_s: [f64; W],
    zf32: SyncMutF32Ptr,
}

#[cfg(target_arch = "x86_64")]
#[repr(align(64))]
struct Ic0Align64I64([i64; 8]);

#[cfg(target_arch = "x86_64")]
static IC0_PS_EVEN: Ic0Align64I64 = Ic0Align64I64([0, 1, 4, 5, 8, 9, 12, 13]);
#[cfg(target_arch = "x86_64")]
static IC0_PS_ODD: Ic0Align64I64 = Ic0Align64I64([2, 3, 6, 7, 10, 11, 14, 15]);
#[cfg(target_arch = "x86_64")]
static IC0_QS_ILO: Ic0Align64I64 = Ic0Align64I64([0, 8, 1, 9, 2, 10, 3, 11]);
#[cfg(target_arch = "x86_64")]
static IC0_QS_IHI: Ic0Align64I64 = Ic0Align64I64([4, 12, 5, 13, 6, 14, 7, 15]);

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn ic0_spmv_chunk_w2_avx512_inner<const KS_MODE: u8, const PREF_P: bool>(
    v0: usize,
    v1: usize,
    ks: usize,
    ks_pad: usize,
    l_ptr: *const u32,
    l_col: *const u32,
    l_val: *const f64,
    u_ptr: *const u32,
    u_col: *const u32,
    u_val: *const f64,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    ps_ptr: *const f64,
    q_ptr: *mut f64,
    qs_dst: *mut f64,
    pq_dst: *mut f64,
) {
    use std::arch::x86_64::*;
    debug_assert!(ks >= 1 && ks <= 16 && ks <= ks_pad && (KS_MODE != 2 || ks_pad >= 10));
    // SAFETY: caller ensures valid bounds over `v0..v1`, 16-sentinel padding on `l_col`/`u_col`, `ks_pad`-aligned `s_ls_bar`, `1 <= ks <= 16`.
    unsafe {
        let idx_even = _mm512_load_epi64(IC0_PS_EVEN.0.as_ptr().cast());
        let idx_odd = _mm512_load_epi64(IC0_PS_ODD.0.as_ptr().cast());
        let lo0 = ks.min(4);
        let hi0 = ks.min(8).saturating_sub(4);
        let m_lo0 = ((1u16 << (lo0 * 2)) - 1) as u8;
        let m_hi0 = ((1u16 << (hi0 * 2)) - 1) as u8;
        let (a0, b0) = if KS_MODE == 1 {
            (
                _mm512_maskz_loadu_pd(m_lo0, ps_ptr),
                if hi0 > 0 { _mm512_maskz_loadu_pd(m_hi0, ps_ptr.add(8)) } else { _mm512_setzero_pd() },
            )
        } else {
            (_mm512_loadu_pd(ps_ptr), _mm512_loadu_pd(ps_ptr.add(8)))
        };
        let ps_even0 = _mm512_permutex2var_pd(a0, idx_even, b0);
        let ps_odd0 = _mm512_permutex2var_pd(a0, idx_odd, b0);
        let ps_8 = if KS_MODE == 2 { _mm_loadu_pd(ps_ptr.add(16)) } else { _mm_setzero_pd() };
        let ps_9 = if KS_MODE == 2 && ks >= 10 {
            _mm_loadu_pd(ps_ptr.add(18))
        } else {
            _mm_setzero_pd()
        };
        let (ps_even1, ps_odd1, m_lo1, m_hi1, hi1) = if KS_MODE == 3 {
            let rem = ks.saturating_sub(8);
            let l1 = rem.min(4);
            let h1 = rem.saturating_sub(4);
            let ml1 = ((1u16 << (l1 * 2)) - 1) as u8;
            let mh1 = ((1u16 << (h1 * 2)) - 1) as u8;
            let a1 = _mm512_maskz_loadu_pd(ml1, ps_ptr.add(16));
            let b1 = if h1 > 0 {
                _mm512_maskz_loadu_pd(mh1, ps_ptr.add(24))
            } else {
                _mm512_setzero_pd()
            };
            (
                _mm512_permutex2var_pd(a1, idx_even, b1),
                _mm512_permutex2var_pd(a1, idx_odd, b1),
                ml1,
                mh1,
                h1,
            )
        } else {
            (_mm512_setzero_pd(), _mm512_setzero_pd(), 0u8, 0u8, 0usize)
        };
        let k0: u8 = if KS_MODE == 1 { ((1u16 << ks) - 1) as u8 } else { 0xFF };
        let k1: u8 = if KS_MODE == 3 { ((1u16 << (ks - 8)) - 1) as u8 } else { 0 };
        let mut pq_v = _mm_setzero_pd();
        let mut qs0_0 = _mm512_setzero_pd();
        let mut qs1_0 = _mm512_setzero_pd();
        let mut qs0_89 = _mm_setzero_pd();
        let mut qs1_89 = _mm_setzero_pd();
        let mut qs0_1 = _mm512_setzero_pd();
        let mut qs1_1 = _mm512_setzero_pd();

        macro_rules! spmv_4edges_xmm {
            ($col_ptr:expr, $val_ptr:expr, $e:expr, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                let c0 = *$col_ptr.add($e) as usize;
                let c1 = *$col_ptr.add($e + 1) as usize;
                let c2 = *$col_ptr.add($e + 2) as usize;
                let c3 = *$col_ptr.add($e + 3) as usize;
                $a0 = _mm_fmadd_pd(_mm_loaddup_pd($val_ptr.add($e)), _mm_loadu_pd(p_ptr.add(c0 * 2)), $a0);
                $a1 = _mm_fmadd_pd(_mm_loaddup_pd($val_ptr.add($e + 1)), _mm_loadu_pd(p_ptr.add(c1 * 2)), $a1);
                $a2 = _mm_fmadd_pd(_mm_loaddup_pd($val_ptr.add($e + 2)), _mm_loadu_pd(p_ptr.add(c2 * 2)), $a2);
                $a3 = _mm_fmadd_pd(_mm_loaddup_pd($val_ptr.add($e + 3)), _mm_loadu_pd(p_ptr.add(c3 * 2)), $a3);
            }};
        }

        for i in v0..v1 {
            let pi = _mm_loadu_pd(p_ptr.add(i * 2));
            let mut sa0 = pi;
            let mut sa1 = _mm_setzero_pd();
            let mut sa2 = _mm_setzero_pd();
            let mut sa3 = _mm_setzero_pd();
            let lp0 = *l_ptr.add(i) as usize;
            let lp1 = *l_ptr.add(i + 1) as usize;
            let mut e = lp0;
            while e + 8 <= lp1 {
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*l_col.add(e + 16 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(l_col, l_val, e, sa0, sa1, sa2, sa3);
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*l_col.add(e + 20 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(l_col, l_val, e + 4, sa0, sa1, sa2, sa3);
                e += 8;
            }
            if e + 4 <= lp1 {
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*l_col.add(e + 8 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(l_col, l_val, e, sa0, sa1, sa2, sa3);
                e += 4;
            }
            if e + 2 <= lp1 {
                if PREF_P {
                    _mm_prefetch(p_ptr.add((*l_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p_ptr.add((*l_col.add(e + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                }
                let c0 = *l_col.add(e) as usize;
                let c1 = *l_col.add(e + 1) as usize;
                sa0 = _mm_fmadd_pd(_mm_loaddup_pd(l_val.add(e)), _mm_loadu_pd(p_ptr.add(c0 * 2)), sa0);
                sa1 = _mm_fmadd_pd(_mm_loaddup_pd(l_val.add(e + 1)), _mm_loadu_pd(p_ptr.add(c1 * 2)), sa1);
                e += 2;
            }
            if e < lp1 {
                let c = *l_col.add(e) as usize;
                sa0 = _mm_fmadd_pd(_mm_loaddup_pd(l_val.add(e)), _mm_loadu_pd(p_ptr.add(c * 2)), sa0);
            }
            let up0 = *u_ptr.add(i) as usize;
            let up1 = *u_ptr.add(i + 1) as usize;
            e = up0;
            while e + 8 <= up1 {
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*u_col.add(e + 16 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(u_col, u_val, e, sa0, sa1, sa2, sa3);
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*u_col.add(e + 20 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(u_col, u_val, e + 4, sa0, sa1, sa2, sa3);
                e += 8;
            }
            if e + 4 <= up1 {
                if PREF_P {
                    for k in 0..4 {
                        _mm_prefetch(p_ptr.add((*u_col.add(e + 8 + k) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    }
                }
                spmv_4edges_xmm!(u_col, u_val, e, sa0, sa1, sa2, sa3);
                e += 4;
            }
            if e + 2 <= up1 {
                if PREF_P {
                    _mm_prefetch(p_ptr.add((*u_col.add(e + 8) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p_ptr.add((*u_col.add(e + 9) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                }
                let c0 = *u_col.add(e) as usize;
                let c1 = *u_col.add(e + 1) as usize;
                sa0 = _mm_fmadd_pd(_mm_loaddup_pd(u_val.add(e)), _mm_loadu_pd(p_ptr.add(c0 * 2)), sa0);
                sa1 = _mm_fmadd_pd(_mm_loaddup_pd(u_val.add(e + 1)), _mm_loadu_pd(p_ptr.add(c1 * 2)), sa1);
                e += 2;
            }
            if e < up1 {
                let c = *u_col.add(e) as usize;
                sa0 = _mm_fmadd_pd(_mm_loaddup_pd(u_val.add(e)), _mm_loadu_pd(p_ptr.add(c * 2)), sa0);
            }
            let spmv_sum = _mm_add_pd(_mm_add_pd(sa0, sa1), _mm_add_pd(sa2, sa3));
            let row = s_ls_bar.add(i * ks_pad);
            let rv0 = if KS_MODE == 1 { _mm512_maskz_loadu_pd(k0, row) } else { _mm512_loadu_pd(row) };
            let mut acc = _mm512_fmadd_pd(
                _mm512_unpackhi_pd(rv0, rv0),
                ps_odd0,
                _mm512_mul_pd(_mm512_movedup_pd(rv0), ps_even0),
            );
            let pi0 = _mm512_broadcastsd_pd(pi);
            let pi1 = _mm512_broadcastsd_pd(_mm_unpackhi_pd(pi, pi));
            let s89 = if KS_MODE == 2 {
                let rv89 = _mm_loadu_pd(row.add(8));
                qs0_89 = _mm_fmadd_pd(rv89, _mm512_castpd512_pd128(pi0), qs0_89);
                qs1_89 = _mm_fmadd_pd(rv89, _mm512_castpd512_pd128(pi1), qs1_89);
                _mm_fmadd_pd(_mm_unpackhi_pd(rv89, rv89), ps_9, _mm_mul_pd(_mm_movedup_pd(rv89), ps_8))
            } else {
                if KS_MODE == 3 {
                    let rv1 = _mm512_maskz_loadu_pd(k1, row.add(8));
                    qs0_1 = _mm512_fmadd_pd(rv1, pi0, qs0_1);
                    qs1_1 = _mm512_fmadd_pd(rv1, pi1, qs1_1);
                    acc = _mm512_fmadd_pd(_mm512_movedup_pd(rv1), ps_even1, acc);
                    acc = _mm512_fmadd_pd(_mm512_unpackhi_pd(rv1, rv1), ps_odd1, acc);
                }
                _mm_setzero_pd()
            };
            let a256 = _mm256_add_pd(_mm512_castpd512_pd256(acc), _mm512_extractf64x4_pd::<1>(acc));
            let mut sum = _mm_add_pd(_mm256_castpd256_pd128(a256), _mm256_extractf128_pd::<1>(a256));
            if KS_MODE == 2 {
                sum = _mm_add_pd(sum, s89);
            }
            let qv = _mm_add_pd(spmv_sum, sum);
            _mm_storeu_pd(q_ptr.add(i * 2), qv);
            pq_v = _mm_fmadd_pd(pi, qv, pq_v);

            qs0_0 = _mm512_fmadd_pd(rv0, pi0, qs0_0);
            qs1_0 = _mm512_fmadd_pd(rv0, pi1, qs1_0);
        }
        _mm_storeu_pd(pq_dst, pq_v);
        let idx_ilo = _mm512_load_epi64(IC0_QS_ILO.0.as_ptr().cast());
        let idx_ihi = _mm512_load_epi64(IC0_QS_IHI.0.as_ptr().cast());
        if KS_MODE == 1 {
            _mm512_mask_storeu_pd(qs_dst, m_lo0, _mm512_permutex2var_pd(qs0_0, idx_ilo, qs1_0));
            if hi0 > 0 {
                _mm512_mask_storeu_pd(qs_dst.add(8), m_hi0, _mm512_permutex2var_pd(qs0_0, idx_ihi, qs1_0));
            }
        } else {
            _mm512_storeu_pd(qs_dst, _mm512_permutex2var_pd(qs0_0, idx_ilo, qs1_0));
            _mm512_storeu_pd(qs_dst.add(8), _mm512_permutex2var_pd(qs0_0, idx_ihi, qs1_0));
            if KS_MODE == 2 {
                _mm_storeu_pd(qs_dst.add(16), _mm_unpacklo_pd(qs0_89, qs1_89));
                if ks >= 10 {
                    _mm_storeu_pd(qs_dst.add(18), _mm_unpackhi_pd(qs0_89, qs1_89));
                }
            } else if KS_MODE == 3 {
                _mm512_mask_storeu_pd(qs_dst.add(16), m_lo1, _mm512_permutex2var_pd(qs0_1, idx_ilo, qs1_1));
                if hi1 > 0 {
                    _mm512_mask_storeu_pd(qs_dst.add(24), m_hi1, _mm512_permutex2var_pd(qs0_1, idx_ihi, qs1_1));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn ic0_spmv_chunk_w2_avx512(
    v0: usize,
    v1: usize,
    ks: usize,
    ks_pad: usize,
    nl: usize,
    l_ptr: *const u32,
    l_col: *const u32,
    l_val: *const f64,
    u_ptr: *const u32,
    u_col: *const u32,
    u_val: *const f64,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    ps_ptr: *const f64,
    q_ptr: *mut f64,
    qs_dst: *mut f64,
    pq_dst: *mut f64,
) {
    // SAFETY: caller guarantees `1 <= ks <= 16`.
    unsafe {
        if nl >= 24_576 {
            if ks <= 8 {
                ic0_spmv_chunk_w2_avx512_inner::<1, true>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            } else if ks_pad == 10 {
                ic0_spmv_chunk_w2_avx512_inner::<2, true>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            } else {
                ic0_spmv_chunk_w2_avx512_inner::<3, true>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            }
        } else if ks <= 8 {
            ic0_spmv_chunk_w2_avx512_inner::<1, false>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        } else if ks_pad == 10 {
            ic0_spmv_chunk_w2_avx512_inner::<2, false>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        } else {
            ic0_spmv_chunk_w2_avx512_inner::<3, false>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct Ic0Ks1State {
    qs0: [f64; 12],
    qs1: [f64; 12],
    pq: [f64; 4],
}

#[cfg(target_arch = "x86_64")]
struct Ic0LuCtx {
    l_ptr: *const u32,
    l_col: *const u32,
    l_val: *const f64,
    u_ptr: *const u32,
    u_col: *const u32,
    u_val: *const f64,
    p_ptr: *const f64,
    q_ptr: *mut f64,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn ic0_spmv_lu_tile_w2_avx2<const PREF_P: bool, const ACC_PQ: bool>(
    t0: usize,
    t1: usize,
    ctx: &Ic0LuCtx,
    pq_dst: *mut f64,
) {
    use std::arch::x86_64::*;

    let l_ptr = ctx.l_ptr;
    let l_col = ctx.l_col;
    let l_val = ctx.l_val;
    let u_ptr = ctx.u_ptr;
    let u_col = ctx.u_col;
    let u_val = ctx.u_val;
    let p_ptr = ctx.p_ptr;
    let q_ptr = ctx.q_ptr;

    // SAFETY: caller guarantees valid bounds over `t0..t1`, 16-sentinel padding on `l_col`/`u_col`.
    unsafe {
        let mut pq_v = _mm_setzero_pd();
        macro_rules! spmv_4edges_avx2 {
            ($col:expr, $val:expr, $e:expr, $sa0:ident, $sa1:ident) => {
                if PREF_P {
                    _mm_prefetch(p_ptr.add((*$col.add($e + 16) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p_ptr.add((*$col.add($e + 17) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p_ptr.add((*$col.add($e + 18) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p_ptr.add((*$col.add($e + 19) as usize) * 2).cast::<i8>(), _MM_HINT_T0);
                }
                let c0 = *$col.add($e) as usize;
                let c1 = *$col.add($e + 1) as usize;
                let c2 = *$col.add($e + 2) as usize;
                let c3 = *$col.add($e + 3) as usize;
                let vv = _mm256_loadu_pd($val.add($e));
                let v01 = _mm256_permute4x64_pd::<0x50>(vv);
                let v23 = _mm256_permute4x64_pd::<0xfa>(vv);
                let p01 = _mm256_set_m128d(_mm_loadu_pd(p_ptr.add(c1 * 2)), _mm_loadu_pd(p_ptr.add(c0 * 2)));
                let p23 = _mm256_set_m128d(_mm_loadu_pd(p_ptr.add(c3 * 2)), _mm_loadu_pd(p_ptr.add(c2 * 2)));
                $sa0 = _mm256_fmadd_pd(v01, p01, $sa0);
                $sa1 = _mm256_fmadd_pd(v23, p23, $sa1);
            };
        }

        for i in t0..t1 {
            let pi = _mm_loadu_pd(p_ptr.add(i * 2));
            let mut s0 = _mm256_set_m128d(_mm_setzero_pd(), pi);
            let mut s1 = _mm256_setzero_pd();
            let lp0 = *l_ptr.add(i) as usize;
            let lp1 = *l_ptr.add(i + 1) as usize;
            let mut e = lp0;
            while e + 8 <= lp1 {
                spmv_4edges_avx2!(l_col, l_val, e, s0, s1);
                spmv_4edges_avx2!(l_col, l_val, e + 4, s0, s1);
                e += 8;
            }
            if e + 4 <= lp1 {
                spmv_4edges_avx2!(l_col, l_val, e, s0, s1);
                e += 4;
            }
            if e + 2 <= lp1 {
                let c0 = *l_col.add(e) as usize;
                let c1 = *l_col.add(e + 1) as usize;
                let v2 = _mm_loadu_pd(l_val.add(e));
                let v01 = _mm256_set_m128d(_mm_unpackhi_pd(v2, v2), _mm_unpacklo_pd(v2, v2));
                let p01 = _mm256_set_m128d(_mm_loadu_pd(p_ptr.add(c1 * 2)), _mm_loadu_pd(p_ptr.add(c0 * 2)));
                s0 = _mm256_fmadd_pd(v01, p01, s0);
                e += 2;
            }
            let mut q_rem = _mm_setzero_pd();
            if e < lp1 {
                let c = *l_col.add(e) as usize;
                q_rem = _mm_fmadd_pd(_mm_loaddup_pd(l_val.add(e)), _mm_loadu_pd(p_ptr.add(c * 2)), q_rem);
            }
            let up0 = *u_ptr.add(i) as usize;
            let up1 = *u_ptr.add(i + 1) as usize;
            e = up0;
            while e + 8 <= up1 {
                spmv_4edges_avx2!(u_col, u_val, e, s0, s1);
                spmv_4edges_avx2!(u_col, u_val, e + 4, s0, s1);
                e += 8;
            }
            if e + 4 <= up1 {
                spmv_4edges_avx2!(u_col, u_val, e, s0, s1);
                e += 4;
            }
            if e + 2 <= up1 {
                let c0 = *u_col.add(e) as usize;
                let c1 = *u_col.add(e + 1) as usize;
                let v2 = _mm_loadu_pd(u_val.add(e));
                let v01 = _mm256_set_m128d(_mm_unpackhi_pd(v2, v2), _mm_unpacklo_pd(v2, v2));
                let p01 = _mm256_set_m128d(_mm_loadu_pd(p_ptr.add(c1 * 2)), _mm_loadu_pd(p_ptr.add(c0 * 2)));
                s1 = _mm256_fmadd_pd(v01, p01, s1);
                e += 2;
            }
            if e < up1 {
                let c = *u_col.add(e) as usize;
                q_rem = _mm_fmadd_pd(_mm_loaddup_pd(u_val.add(e)), _mm_loadu_pd(p_ptr.add(c * 2)), q_rem);
            }
            let s01 = _mm256_add_pd(s0, s1);
            let qv = _mm_add_pd(_mm_add_pd(_mm256_castpd256_pd128(s01), _mm256_extractf128_pd::<1>(s01)), q_rem);
            _mm_storeu_pd(q_ptr.add(i * 2), qv);
            if ACC_PQ {
                pq_v = _mm_fmadd_pd(pi, qv, pq_v);
            }
        }
        if ACC_PQ {
            _mm_storeu_pd(pq_dst, pq_v);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn ic0_spmv_ks1_tile_w2_avx2(
    t0: usize,
    t1: usize,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    q_ptr: *mut f64,
    ps0_p: *const f64,
    ps1_p: *const f64,
    st: &mut Ic0Ks1State,
) {
    use std::arch::x86_64::*;

    // SAFETY: caller guarantees valid bounds over `t0..t1`, stride-10 `s_ls_bar`, 12-elem `ps0_p`/`ps1_p`.
    unsafe {
        let mut qs0_0 = _mm256_load_pd(st.qs0.as_ptr());
        let mut qs0_1 = _mm256_load_pd(st.qs0.as_ptr().add(4));
        let mut qs0_89 = _mm_load_pd(st.qs0.as_ptr().add(8));
        let mut qs1_0 = _mm256_load_pd(st.qs1.as_ptr());
        let mut qs1_1 = _mm256_load_pd(st.qs1.as_ptr().add(4));
        let mut qs1_89 = _mm_load_pd(st.qs1.as_ptr().add(8));
        let mut pq_v = _mm_load_pd(st.pq.as_ptr());

        for i in t0..t1 {
            if i + 4 < t1 {
                let prow = s_ls_bar.add((i + 4) * 10);
                _mm_prefetch(prow.cast::<i8>(), _MM_HINT_T0);
                _mm_prefetch(prow.add(8).cast::<i8>(), _MM_HINT_T0);
            }
            let pi = _mm_loadu_pd(p_ptr.add(i * 2));
            let pi0 = _mm256_broadcast_sd(&*p_ptr.add(i * 2));
            let pi1 = _mm256_broadcast_sd(&*p_ptr.add(i * 2 + 1));
            let row = s_ls_bar.add(i * 10);
            let sv0 = _mm256_loadu_pd(row);
            let sv1 = _mm256_loadu_pd(row.add(4));
            let sv2 = _mm_loadu_pd(row.add(8));
            let d0 = _mm256_fmadd_pd(sv1, _mm256_loadu_pd(ps0_p.add(4)), _mm256_mul_pd(sv0, _mm256_loadu_pd(ps0_p)));
            let d1 = _mm256_fmadd_pd(sv1, _mm256_loadu_pd(ps1_p.add(4)), _mm256_mul_pd(sv0, _mm256_loadu_pd(ps1_p)));
            qs0_0 = _mm256_fmadd_pd(sv0, pi0, qs0_0);
            qs1_0 = _mm256_fmadd_pd(sv0, pi1, qs1_0);
            qs0_1 = _mm256_fmadd_pd(sv1, pi0, qs0_1);
            qs1_1 = _mm256_fmadd_pd(sv1, pi1, qs1_1);
            qs0_89 = _mm_fmadd_pd(sv2, _mm256_castpd256_pd128(pi0), qs0_89);
            qs1_89 = _mm_fmadd_pd(sv2, _mm256_castpd256_pd128(pi1), qs1_89);
            let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
            let h128 = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
            let t0_v = _mm_mul_pd(sv2, _mm_loadu_pd(ps0_p.add(8)));
            let t1_v = _mm_mul_pd(sv2, _mm_loadu_pd(ps1_p.add(8)));
            let t128 = _mm_add_pd(_mm_unpacklo_pd(t0_v, t1_v), _mm_unpackhi_pd(t0_v, t1_v));
            let qp = q_ptr.add(i * 2);
            let qv = _mm_add_pd(_mm_loadu_pd(qp), _mm_add_pd(h128, t128));
            _mm_storeu_pd(qp, qv);
            pq_v = _mm_fmadd_pd(pi, qv, pq_v);
        }

        _mm256_store_pd(st.qs0.as_mut_ptr(), qs0_0);
        _mm256_store_pd(st.qs0.as_mut_ptr().add(4), qs0_1);
        _mm_store_pd(st.qs0.as_mut_ptr().add(8), qs0_89);
        _mm256_store_pd(st.qs1.as_mut_ptr(), qs1_0);
        _mm256_store_pd(st.qs1.as_mut_ptr().add(4), qs1_1);
        _mm_store_pd(st.qs1.as_mut_ptr().add(8), qs1_89);
        _mm_store_pd(st.pq.as_mut_ptr(), pq_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn ic0_spmv_ks2_tile_w2_avx2(
    t0: usize,
    t1: usize,
    ks_pad: usize,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    q_ptr: *mut f64,
    ps0_p: *const f64,
    ps1_p: *const f64,
    qs0_p: *mut f64,
    qs1_p: *mut f64,
    pq_p: *mut f64,
) {
    use std::arch::x86_64::*;

    // SAFETY: caller guarantees valid bounds over `t0..t1`, `ks_pad`-strided `s_ls_bar`, valid `ps`/`qs`/`pq` buffers.
    unsafe {
        let mut pq_v = _mm_loadu_pd(pq_p);
        for i in t0..t1 {
            if i + 4 < t1 {
                let prow = s_ls_bar.add((i + 4) * ks_pad);
                _mm_prefetch(prow.cast::<i8>(), _MM_HINT_T0);
                if ks_pad > 8 {
                    _mm_prefetch(prow.add(8).cast::<i8>(), _MM_HINT_T0);
                }
            }
            let pi = _mm_loadu_pd(p_ptr.add(i * 2));
            let qp = q_ptr.add(i * 2);
            let mut qv = _mm_loadu_pd(qp);
            let row = s_ls_bar.add(i * ks_pad);
            let pi0 = _mm256_broadcast_sd(&*p_ptr.add(i * 2));
            let pi1 = _mm256_broadcast_sd(&*p_ptr.add(i * 2 + 1));
            let mut d0 = _mm256_setzero_pd();
            let mut d1 = _mm256_setzero_pd();
            let mut a = 0usize;
            while a + 4 <= ks_pad {
                let sv = _mm256_loadu_pd(row.add(a));
                d0 = _mm256_fmadd_pd(sv, _mm256_loadu_pd(ps0_p.add(a)), d0);
                d1 = _mm256_fmadd_pd(sv, _mm256_loadu_pd(ps1_p.add(a)), d1);
                let q0_p = qs0_p.add(a);
                let q1_p = qs1_p.add(a);
                _mm256_storeu_pd(q0_p, _mm256_fmadd_pd(sv, pi0, _mm256_loadu_pd(q0_p)));
                _mm256_storeu_pd(q1_p, _mm256_fmadd_pd(sv, pi1, _mm256_loadu_pd(q1_p)));
                a += 4;
            }
            if a > 0 {
                let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
                qv = _mm_add_pd(qv, _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h)));
            }
            if a + 2 <= ks_pad {
                let sv2 = _mm_loadu_pd(row.add(a));
                let t0_v = _mm_mul_pd(sv2, _mm_loadu_pd(ps0_p.add(a)));
                let t1_v = _mm_mul_pd(sv2, _mm_loadu_pd(ps1_p.add(a)));
                qv = _mm_add_pd(qv, _mm_add_pd(_mm_unpacklo_pd(t0_v, t1_v), _mm_unpackhi_pd(t0_v, t1_v)));
                let q0_p = qs0_p.add(a);
                let q1_p = qs1_p.add(a);
                _mm_storeu_pd(q0_p, _mm_fmadd_pd(sv2, _mm256_castpd256_pd128(pi0), _mm_loadu_pd(q0_p)));
                _mm_storeu_pd(q1_p, _mm_fmadd_pd(sv2, _mm256_castpd256_pd128(pi1), _mm_loadu_pd(q1_p)));
            }
            _mm_storeu_pd(qp, qv);
            pq_v = _mm_fmadd_pd(pi, qv, pq_v);
        }
        _mm_storeu_pd(pq_p, pq_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
unsafe fn ic0_spmv_chunk_w2_avx2_inner<const KS_MODE: usize, const PREF_P: bool, const P_N: usize, const Q_N: usize>(
    v0: usize,
    v1: usize,
    ks: usize,
    ks_pad: usize,
    l_ptr: *const u32,
    l_col: *const u32,
    l_val: *const f64,
    u_ptr: *const u32,
    u_col: *const u32,
    u_val: *const f64,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    ps_ptr: *const f64,
    q_ptr: *mut f64,
    qs_dst: *mut f64,
    pq_dst: *mut f64,
) {
    // SAFETY: caller ensures valid bounds over `v0..v1`, 16-sentinel padding on `l_col`/`u_col`, `ks_pad`-aligned `s_ls_bar`.
    unsafe {
        let lu_ctx = Ic0LuCtx { l_ptr, l_col, l_val, u_ptr, u_col, u_val, p_ptr, q_ptr };
        if KS_MODE == 0 {
            ic0_spmv_lu_tile_w2_avx2::<PREF_P, true>(v0, v1, &lu_ctx, pq_dst);
            return;
        }
        let mut ps0_arr = [0.0f64; P_N];
        let mut ps1_arr = [0.0f64; P_N];
        for a in 0..ks {
            *ps0_arr.get_unchecked_mut(a) = *ps_ptr.add(a * 2);
            *ps1_arr.get_unchecked_mut(a) = *ps_ptr.add(a * 2 + 1);
        }
        const TILE: usize = 128;
        if KS_MODE == 1 {
            let mut st = Ic0Ks1State { qs0: [0.0; 12], qs1: [0.0; 12], pq: [0.0; 4] };
            let mut t = v0;
            while t < v1 {
                let te = (t + TILE).min(v1);
                ic0_spmv_lu_tile_w2_avx2::<PREF_P, false>(t, te, &lu_ctx, std::ptr::null_mut());
                ic0_spmv_ks1_tile_w2_avx2(t, te, s_ls_bar, p_ptr, q_ptr, ps0_arr.as_ptr(), ps1_arr.as_ptr(), &mut st);
                t = te;
            }
            *pq_dst = st.pq[0];
            *pq_dst.add(1) = st.pq[1];
            for a in 0..ks {
                *qs_dst.add(a * 2) = *st.qs0.get_unchecked(a);
                *qs_dst.add(a * 2 + 1) = *st.qs1.get_unchecked(a);
            }
        } else {
            let mut qs0_arr = [0.0f64; Q_N];
            let mut qs1_arr = [0.0f64; Q_N];
            let mut pq_arr = [0.0f64; 2];
            let mut t = v0;
            while t < v1 {
                let te = (t + TILE).min(v1);
                ic0_spmv_lu_tile_w2_avx2::<PREF_P, false>(t, te, &lu_ctx, std::ptr::null_mut());
                ic0_spmv_ks2_tile_w2_avx2(
                    t, te, ks_pad, s_ls_bar, p_ptr, q_ptr, ps0_arr.as_ptr(), ps1_arr.as_ptr(),
                    qs0_arr.as_mut_ptr(), qs1_arr.as_mut_ptr(), pq_arr.as_mut_ptr(),
                );
                t = te;
            }
            *pq_dst = pq_arr[0];
            *pq_dst.add(1) = pq_arr[1];
            for a in 0..ks {
                *qs_dst.add(a * 2) = *qs0_arr.get_unchecked(a);
                *qs_dst.add(a * 2 + 1) = *qs1_arr.get_unchecked(a);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn ic0_spmv_chunk_w2_avx2(
    v0: usize,
    v1: usize,
    ks: usize,
    ks_pad: usize,
    nl: usize,
    l_ptr: *const u32,
    l_col: *const u32,
    l_val: *const f64,
    u_ptr: *const u32,
    u_col: *const u32,
    u_val: *const f64,
    s_ls_bar: *const f64,
    p_ptr: *const f64,
    ps_ptr: *const f64,
    q_ptr: *mut f64,
    qs_dst: *mut f64,
    pq_dst: *mut f64,
) {
    // SAFETY: caller ensures valid bounds matching `ic0_spmv_chunk_w2_avx2_inner`.
    unsafe {
        if nl >= 65_536 {
            if ks == 0 {
                ic0_spmv_chunk_w2_avx2_inner::<0, true, 1, 1>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            } else if ks_pad == 10 && ks <= 10 {
                ic0_spmv_chunk_w2_avx2_inner::<1, true, 12, 1>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            } else {
                ic0_spmv_chunk_w2_avx2_inner::<2, true, 64, 64>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
            }
        } else if ks == 0 {
            ic0_spmv_chunk_w2_avx2_inner::<0, false, 1, 1>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        } else if ks_pad == 10 && ks <= 10 {
            ic0_spmv_chunk_w2_avx2_inner::<1, false, 12, 1>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        } else {
            ic0_spmv_chunk_w2_avx2_inner::<2, false, 64, 64>(v0, v1, ks, ks_pad, l_ptr, l_col, l_val, u_ptr, u_col, u_val, s_ls_bar, p_ptr, ps_ptr, q_ptr, qs_dst, pq_dst);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn ic0_vec_upd_prescale_w2_avx512(
    v0: usize,
    v1: usize,
    x_ptr: *mut f64,
    r_ptr: *mut f64,
    z_f32: *mut f32,
    b_ptr: *const f64,
    p_ptr: *const f64,
    q_ptr: *const f64,
    isq_ptr: *const f32,
    gamma: &[f64; 2],
    tb_dst: *mut f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let gv2 = _mm_loadu_pd(gamma.as_ptr());
        let gv8 = _mm512_broadcast_f64x2(gv2);
        let dup_lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        let dup_hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
        let mut tb512_0 = _mm512_setzero_pd();
        let mut tb512_1 = _mm512_setzero_pd();
        let mut i = v0;
        while i + 8 <= v1 {
            let off0 = i * 2;
            let off1 = off0 + 8;
            let xv0 = _mm512_fmadd_pd(gv8, _mm512_loadu_pd(p_ptr.add(off0)), _mm512_loadu_pd(x_ptr.add(off0)));
            let xv1 = _mm512_fmadd_pd(gv8, _mm512_loadu_pd(p_ptr.add(off1)), _mm512_loadu_pd(x_ptr.add(off1)));
            let rv0 = _mm512_fnmadd_pd(gv8, _mm512_loadu_pd(q_ptr.add(off0)), _mm512_loadu_pd(r_ptr.add(off0)));
            let rv1 = _mm512_fnmadd_pd(gv8, _mm512_loadu_pd(q_ptr.add(off1)), _mm512_loadu_pd(r_ptr.add(off1)));
            let si8_raw = _mm256_loadu_ps(isq_ptr.add(i));
            let si0 = _mm512_cvtps_pd(_mm256_permutexvar_ps(dup_lo, si8_raw));
            let si1 = _mm512_cvtps_pd(_mm256_permutexvar_ps(dup_hi, si8_raw));
            let zv0 = _mm512_mul_pd(rv0, si0);
            let zv1 = _mm512_mul_pd(rv1, si1);
            let br0 = _mm512_add_pd(_mm512_loadu_pd(b_ptr.add(off0)), rv0);
            let br1 = _mm512_add_pd(_mm512_loadu_pd(b_ptr.add(off1)), rv1);
            _mm512_storeu_pd(x_ptr.add(off0), xv0);
            _mm512_storeu_pd(x_ptr.add(off1), xv1);
            _mm512_storeu_pd(r_ptr.add(off0), rv0);
            _mm512_storeu_pd(r_ptr.add(off1), rv1);
            let zf_lo = _mm512_cvtpd_ps(zv0);
            let zf_hi = _mm512_cvtpd_ps(zv1);
            _mm512_storeu_ps(z_f32.add(off0), _mm512_insertf32x8::<1>(_mm512_castps256_ps512(zf_lo), zf_hi));
            tb512_0 = _mm512_fmadd_pd(xv0, br0, tb512_0);
            tb512_1 = _mm512_fmadd_pd(xv1, br1, tb512_1);
            i += 8;
        }
        let mut tb512 = _mm512_add_pd(tb512_0, tb512_1);
        while i + 4 <= v1 {
            let off = i * 2;
            let xv = _mm512_fmadd_pd(gv8, _mm512_loadu_pd(p_ptr.add(off)), _mm512_loadu_pd(x_ptr.add(off)));
            let rv = _mm512_fnmadd_pd(gv8, _mm512_loadu_pd(q_ptr.add(off)), _mm512_loadu_pd(r_ptr.add(off)));
            let si4 = _mm_loadu_ps(isq_ptr.add(i));
            let si8_f = _mm256_permutexvar_ps(dup_lo, _mm256_castps128_ps256(si4));
            let si8 = _mm512_cvtps_pd(si8_f);
            let zv = _mm512_mul_pd(rv, si8);
            let br = _mm512_add_pd(_mm512_loadu_pd(b_ptr.add(off)), rv);
            _mm512_storeu_pd(x_ptr.add(off), xv);
            _mm512_storeu_pd(r_ptr.add(off), rv);
            _mm256_storeu_ps(z_f32.add(off), _mm512_cvtpd_ps(zv));
            tb512 = _mm512_fmadd_pd(xv, br, tb512);
            i += 4;
        }
        let tb256 = _mm256_add_pd(_mm512_castpd512_pd256(tb512), _mm512_extractf64x4_pd::<1>(tb512));
        let mut tb_v = _mm_add_pd(_mm256_castpd256_pd128(tb256), _mm256_extractf128_pd::<1>(tb256));
        while i < v1 {
            let off = i * 2;
            let xv = _mm_fmadd_pd(gv2, _mm_loadu_pd(p_ptr.add(off)), _mm_loadu_pd(x_ptr.add(off)));
            let rv = _mm_fnmadd_pd(gv2, _mm_loadu_pd(q_ptr.add(off)), _mm_loadu_pd(r_ptr.add(off)));
            let si = _mm_set1_pd(f64::from(*isq_ptr.add(i)));
            let zv = _mm_mul_pd(rv, si);
            let br = _mm_add_pd(_mm_loadu_pd(b_ptr.add(off)), rv);
            _mm_storeu_pd(x_ptr.add(off), xv);
            _mm_storeu_pd(r_ptr.add(off), rv);
            let zv32 = _mm_cvtpd_ps(zv);
            z_f32.add(off).cast::<f64>().write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(zv32)));
            tb_v = _mm_fmadd_pd(xv, br, tb_v);
            i += 1;
        }
        _mm_storeu_pd(tb_dst, tb_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn ic0_postscale_dot_w2_avx512(
    v0: usize,
    v1: usize,
    z_f32: *const f32,
    z_ptr: *mut f64,
    r_ptr: *const f64,
    isq_ptr: *const f32,
    rn_dst: *mut f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let dup_lo = _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3);
        let dup_hi = _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7);
        let mut rn512_0 = _mm512_setzero_pd();
        let mut rn512_1 = _mm512_setzero_pd();
        let mut i = v0;
        while i + 8 <= v1 {
            let off0 = i * 2;
            let off1 = off0 + 8;
            let si8_raw = _mm256_loadu_ps(isq_ptr.add(i));
            let si0 = _mm512_cvtps_pd(_mm256_permutexvar_ps(dup_lo, si8_raw));
            let si1 = _mm512_cvtps_pd(_mm256_permutexvar_ps(dup_hi, si8_raw));
            let zf16 = _mm512_loadu_ps(z_f32.add(off0));
            let zv0 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(zf16)), si0);
            let zv1 = _mm512_mul_pd(_mm512_cvtps_pd(_mm512_extractf32x8_ps::<1>(zf16)), si1);
            let rv0 = _mm512_loadu_pd(r_ptr.add(off0));
            let rv1 = _mm512_loadu_pd(r_ptr.add(off1));
            _mm512_storeu_pd(z_ptr.add(off0), zv0);
            _mm512_storeu_pd(z_ptr.add(off1), zv1);
            rn512_0 = _mm512_fmadd_pd(rv0, zv0, rn512_0);
            rn512_1 = _mm512_fmadd_pd(rv1, zv1, rn512_1);
            i += 8;
        }
        let mut rn512 = _mm512_add_pd(rn512_0, rn512_1);
        while i + 4 <= v1 {
            let off = i * 2;
            let si4 = _mm_loadu_ps(isq_ptr.add(i));
            let si8 = _mm512_cvtps_pd(_mm256_permutexvar_ps(dup_lo, _mm256_castps128_ps256(si4)));
            let zf8 = _mm256_loadu_ps(z_f32.add(off));
            let zv = _mm512_mul_pd(_mm512_cvtps_pd(zf8), si8);
            let rv = _mm512_loadu_pd(r_ptr.add(off));
            _mm512_storeu_pd(z_ptr.add(off), zv);
            rn512 = _mm512_fmadd_pd(rv, zv, rn512);
            i += 4;
        }
        let rn256 = _mm256_add_pd(_mm512_castpd512_pd256(rn512), _mm512_extractf64x4_pd::<1>(rn512));
        let mut rn_v = _mm_add_pd(_mm256_castpd256_pd128(rn256), _mm256_extractf128_pd::<1>(rn256));
        while i < v1 {
            let off = i * 2;
            let si = _mm_set1_pd(f64::from(*isq_ptr.add(i)));
            let zf = _mm_castpd_ps(_mm_set_sd(z_f32.add(off).cast::<f64>().read_unaligned()));
            let zv = _mm_mul_pd(_mm_cvtps_pd(zf), si);
            let rv = _mm_loadu_pd(r_ptr.add(off));
            _mm_storeu_pd(z_ptr.add(off), zv);
            rn_v = _mm_fmadd_pd(rv, zv, rn_v);
            i += 1;
        }
        _mm_storeu_pd(rn_dst, rn_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn ic0_upd_p_w2_avx512(v0: usize, v1: usize, p_ptr: *mut f64, z_ptr: *const f64, beta: &[f64; 2]) {
    use std::arch::x86_64::*;
    unsafe {
        let bv2 = _mm_loadu_pd(beta.as_ptr());
        let bv8 = _mm512_broadcast_f64x2(bv2);
        let mut i = v0;
        while i + 16 <= v1 {
            let off0 = i * 2;
            let pv0 = _mm512_fmadd_pd(bv8, _mm512_loadu_pd(p_ptr.add(off0)), _mm512_loadu_pd(z_ptr.add(off0)));
            let pv1 = _mm512_fmadd_pd(bv8, _mm512_loadu_pd(p_ptr.add(off0 + 8)), _mm512_loadu_pd(z_ptr.add(off0 + 8)));
            let pv2 = _mm512_fmadd_pd(bv8, _mm512_loadu_pd(p_ptr.add(off0 + 16)), _mm512_loadu_pd(z_ptr.add(off0 + 16)));
            let pv3 = _mm512_fmadd_pd(bv8, _mm512_loadu_pd(p_ptr.add(off0 + 24)), _mm512_loadu_pd(z_ptr.add(off0 + 24)));
            _mm512_storeu_pd(p_ptr.add(off0), pv0);
            _mm512_storeu_pd(p_ptr.add(off0 + 8), pv1);
            _mm512_storeu_pd(p_ptr.add(off0 + 16), pv2);
            _mm512_storeu_pd(p_ptr.add(off0 + 24), pv3);
            i += 16;
        }
        while i + 4 <= v1 {
            let off = i * 2;
            let pv = _mm512_fmadd_pd(bv8, _mm512_loadu_pd(p_ptr.add(off)), _mm512_loadu_pd(z_ptr.add(off)));
            _mm512_storeu_pd(p_ptr.add(off), pv);
            i += 4;
        }
        while i < v1 {
            let off = i * 2;
            let pv = _mm_fmadd_pd(bv2, _mm_loadu_pd(p_ptr.add(off)), _mm_loadu_pd(z_ptr.add(off)));
            _mm_storeu_pd(p_ptr.add(off), pv);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
unsafe fn ic0_fwd_range_w2_f32_avx512<const SPLIT_PRE: bool, const SPLIT_SUF: bool, const PREF_Z: bool>(
    a0: usize,
    a1: usize,
    l_ptr: *const u32,
    l_split: *const u32,
    l_col: *const u32,
    l_ic_val: *const f32,
    z_f32: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let z_f64 = z_f32.cast::<f64>();
        let mut p0_carry = if !SPLIT_PRE && !SPLIT_SUF && a0 < a1 { *l_ptr.add(a0) as usize } else { 0 };
        for j in a0..a1 {
            let (p0, p1) = if !SPLIT_PRE && !SPLIT_SUF {
                let p0 = p0_carry;
                let p1 = *l_ptr.add(j + 1) as usize;
                p0_carry = p1;
                (p0, p1)
            } else {
                (
                    if SPLIT_SUF { *l_split.add(j) as usize } else { *l_ptr.add(j) as usize },
                    if SPLIT_PRE { *l_split.add(j) as usize } else { *l_ptr.add(j + 1) as usize },
                )
            };
            let deg = p1 - p0;
            if deg <= 4 {
                if deg == 0 {
                    continue;
                }
                let s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
                let out = if deg == 1 {
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(p0)), z0, s0)
                } else if deg == 2 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, s0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                } else if deg == 3 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v01, z01, s0);
                    let t0_sum = _mm_add_ps(t0, _mm_movehl_ps(t0, t0));
                    let z2 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(p0 + 2) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(p0 + 2)), z2, t0_sum)
                } else {
                    let vf = _mm_loadu_ps(l_ic_val.add(p0));
                    let v01 = _mm_unpacklo_ps(vf, vf);
                    let v23 = _mm_unpackhi_ps(vf, vf);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v01, z01, s0);
                    let z23 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 3) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0 + 2) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v23, z23, t0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                };
                z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
                continue;
            }
            let mut s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
            let mut s1 = _mm_setzero_ps();
            let mut s2 = _mm_setzero_ps();
            let mut s3 = _mm_setzero_ps();
            let mut e = p0;
            if e + 8 <= p1 {
                let mut s0_256 = _mm256_setzero_ps();
                let mut s1_256 = _mm256_setzero_ps();
                while e + 8 <= p1 {
                    if PREF_Z {
                        _mm_prefetch(z_f64.add(*l_col.add(e + 12) as usize).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(z_f64.add(*l_col.add(e + 14) as usize).cast::<i8>(), _MM_HINT_T0);
                    }
                    let vf = _mm256_loadu_ps(l_ic_val.add(e));
                    let v0 = _mm256_unpacklo_ps(vf, vf);
                    let v1 = _mm256_unpackhi_ps(vf, vf);
                    let z01 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                    );
                    let z45 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 5) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 4) as usize).read_unaligned(),
                    );
                    s0_256 = _mm256_fnmadd_ps(v0, _mm256_castpd_ps(_mm256_set_m128d(z45, z01)), s0_256);
                    let z23 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 3) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 2) as usize).read_unaligned(),
                    );
                    let z67 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 7) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 6) as usize).read_unaligned(),
                    );
                    s1_256 = _mm256_fnmadd_ps(v1, _mm256_castpd_ps(_mm256_set_m128d(z67, z23)), s1_256);
                    e += 8;
                }
                let s_256 = _mm256_add_ps(s0_256, s1_256);
                s0 = _mm_add_ps(s0, _mm_add_ps(_mm256_castps256_ps128(s_256), _mm256_extractf128_ps::<1>(s_256)));
            }
            if e + 4 <= p1 {
                if PREF_Z {
                    _mm_prefetch(z_f64.add(*l_col.add(e + 8) as usize).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(z_f64.add(*l_col.add(e + 10) as usize).cast::<i8>(), _MM_HINT_T0);
                }
                let vf = _mm_loadu_ps(l_ic_val.add(e));
                let v01 = _mm_unpacklo_ps(vf, vf);
                let v23 = _mm_unpackhi_ps(vf, vf);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                ));
                let z23 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 3) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e + 2) as usize).read_unaligned(),
                ));
                s0 = _mm_fnmadd_ps(v01, z01, s0);
                s1 = _mm_fnmadd_ps(v23, z23, s1);
                e += 4;
            }
            if e + 2 <= p1 {
                let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(e).cast::<f64>().read_unaligned()));
                let v01 = _mm_unpacklo_ps(vf2, vf2);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                ));
                s2 = _mm_fnmadd_ps(v01, z01, s2);
                e += 2;
            }
            if e < p1 {
                let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(e) as usize).read_unaligned()));
                s3 = _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(e)), z0, s3);
            }
            let s = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
            let out = _mm_add_ps(s, _mm_movehl_ps(s, s));
            z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
unsafe fn ic0_bwd_range_w2_f32_avx512<const PREF_Z: bool>(
    a0: usize,
    a1: usize,
    u_ptr: *const u32,
    u_col: *const u32,
    u_ic_val: *const f32,
    z_f32: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let z_f64 = z_f32.cast::<f64>();
        let mut p1_next = if a0 < a1 { *u_ptr.add(a1) as usize } else { 0 };
        for j in (a0..a1).rev() {
            let p0 = *u_ptr.add(j) as usize;
            let p1 = p1_next;
            p1_next = p0;
            let deg = p1 - p0;
            if deg <= 4 {
                if deg == 0 {
                    continue;
                }
                let s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
                let out = if deg == 1 {
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, s0)
                } else if deg == 2 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, s0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                } else if deg == 3 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(p0 + 1).cast::<f64>().read_unaligned()));
                    let v12 = _mm_unpacklo_ps(vf2, vf2);
                    let z12 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 2) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v12, z12, s0);
                    let t0_sum = _mm_add_ps(t0, _mm_movehl_ps(t0, t0));
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, t0_sum)
                } else {
                    let vf = _mm_loadu_ps(u_ic_val.add(p0));
                    let v23 = _mm_unpackhi_ps(vf, vf);
                    let v01 = _mm_unpacklo_ps(vf, vf);
                    let z23 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 3) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0 + 2) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v23, z23, s0);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, t0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                };
                z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
                continue;
            }
            // Walk edges backwards (p1 down to p0) so the smallest column (closest to the just-written row j+1) is loaded LAST.
            let mut s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
            let mut s1 = _mm_setzero_ps();
            let mut s2 = _mm_setzero_ps();
            let mut s3 = _mm_setzero_ps();
            let mut e = p1;
            if e >= p0 + 8 {
                let mut s0_256 = _mm256_setzero_ps();
                let mut s1_256 = _mm256_setzero_ps();
                while e >= p0 + 8 {
                    e -= 8;
                    if PREF_Z && e >= p0 + 8 {
                        _mm_prefetch(z_f64.add(*u_col.add(e - 4) as usize).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(z_f64.add(*u_col.add(e - 6) as usize).cast::<i8>(), _MM_HINT_T0);
                    }
                    let vf = _mm256_loadu_ps(u_ic_val.add(e));
                    let v1 = _mm256_unpackhi_ps(vf, vf);
                    let v0 = _mm256_unpacklo_ps(vf, vf);
                    let z67 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 7) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 6) as usize).read_unaligned(),
                    );
                    let z23 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 3) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 2) as usize).read_unaligned(),
                    );
                    s0_256 = _mm256_fnmadd_ps(v1, _mm256_castpd_ps(_mm256_set_m128d(z67, z23)), s0_256);
                    let z45 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 5) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 4) as usize).read_unaligned(),
                    );
                    let z01 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                    );
                    s1_256 = _mm256_fnmadd_ps(v0, _mm256_castpd_ps(_mm256_set_m128d(z45, z01)), s1_256);
                }
                let s_256 = _mm256_add_ps(s0_256, s1_256);
                s0 = _mm_add_ps(s0, _mm_add_ps(_mm256_castps256_ps128(s_256), _mm256_extractf128_ps::<1>(s_256)));
            }
            if e >= p0 + 4 {
                e -= 4;
                let vf = _mm_loadu_ps(u_ic_val.add(e));
                let v01 = _mm_unpacklo_ps(vf, vf);
                let v23 = _mm_unpackhi_ps(vf, vf);
                let z23 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 3) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e + 2) as usize).read_unaligned(),
                ));
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                ));
                s0 = _mm_fnmadd_ps(v23, z23, s0);
                s1 = _mm_fnmadd_ps(v01, z01, s1);
            }
            if e >= p0 + 2 {
                e -= 2;
                let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(e).cast::<f64>().read_unaligned()));
                let v01 = _mm_unpacklo_ps(vf2, vf2);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                ));
                s2 = _mm_fnmadd_ps(v01, z01, s2);
            }
            if e > p0 {
                let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                s3 = _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, s3);
            }
            let s = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
            let out = _mm_add_ps(s, _mm_movehl_ps(s, s));
            z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ic0_vec_upd_prescale_w2_avx2(
    v0: usize,
    v1: usize,
    x_ptr: *mut f64,
    r_ptr: *mut f64,
    z_f32: *mut f32,
    b_ptr: *const f64,
    p_ptr: *const f64,
    q_ptr: *const f64,
    isq_ptr: *const f32,
    gamma: &[f64; 2],
    tb_dst: *mut f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let gv = _mm_loadu_pd(gamma.as_ptr());
        let gv4 = _mm256_set_m128d(gv, gv);
        let mut tb256_0 = _mm256_setzero_pd();
        let mut tb256_1 = _mm256_setzero_pd();
        let mut i = v0;
        while i + 4 <= v1 {
            let off0 = i * 2;
            let off1 = off0 + 4;
            let xv0 = _mm256_fmadd_pd(gv4, _mm256_loadu_pd(p_ptr.add(off0)), _mm256_loadu_pd(x_ptr.add(off0)));
            let xv1 = _mm256_fmadd_pd(gv4, _mm256_loadu_pd(p_ptr.add(off1)), _mm256_loadu_pd(x_ptr.add(off1)));
            let rv0 = _mm256_fnmadd_pd(gv4, _mm256_loadu_pd(q_ptr.add(off0)), _mm256_loadu_pd(r_ptr.add(off0)));
            let rv1 = _mm256_fnmadd_pd(gv4, _mm256_loadu_pd(q_ptr.add(off1)), _mm256_loadu_pd(r_ptr.add(off1)));
            let si4 = _mm_loadu_ps(isq_ptr.add(i));
            let si0 = _mm256_cvtps_pd(_mm_unpacklo_ps(si4, si4));
            let si1 = _mm256_cvtps_pd(_mm_unpackhi_ps(si4, si4));
            let zv0 = _mm256_mul_pd(rv0, si0);
            let zv1 = _mm256_mul_pd(rv1, si1);
            let br0 = _mm256_add_pd(_mm256_loadu_pd(b_ptr.add(off0)), rv0);
            let br1 = _mm256_add_pd(_mm256_loadu_pd(b_ptr.add(off1)), rv1);
            _mm256_storeu_pd(x_ptr.add(off0), xv0);
            _mm256_storeu_pd(x_ptr.add(off1), xv1);
            _mm256_storeu_pd(r_ptr.add(off0), rv0);
            _mm256_storeu_pd(r_ptr.add(off1), rv1);
            let zf_lo = _mm256_cvtpd_ps(zv0);
            let zf_hi = _mm256_cvtpd_ps(zv1);
            _mm256_storeu_ps(z_f32.add(off0), _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(zf_lo), zf_hi));
            tb256_0 = _mm256_fmadd_pd(xv0, br0, tb256_0);
            tb256_1 = _mm256_fmadd_pd(xv1, br1, tb256_1);
            i += 4;
        }
        let tb256 = _mm256_add_pd(tb256_0, tb256_1);
        let mut tb_v = _mm_add_pd(_mm256_castpd256_pd128(tb256), _mm256_extractf128_pd::<1>(tb256));
        while i < v1 {
            let off = i * 2;
            let xv = _mm_fmadd_pd(gv, _mm_loadu_pd(p_ptr.add(off)), _mm_loadu_pd(x_ptr.add(off)));
            let rv = _mm_fnmadd_pd(gv, _mm_loadu_pd(q_ptr.add(off)), _mm_loadu_pd(r_ptr.add(off)));
            let si = _mm_set1_pd(f64::from(*isq_ptr.add(i)));
            let zv = _mm_mul_pd(rv, si);
            let br = _mm_add_pd(_mm_loadu_pd(b_ptr.add(off)), rv);
            _mm_storeu_pd(x_ptr.add(off), xv);
            _mm_storeu_pd(r_ptr.add(off), rv);
            let zv32 = _mm_cvtpd_ps(zv);
            z_f32.add(off).cast::<f64>().write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(zv32)));
            tb_v = _mm_fmadd_pd(xv, br, tb_v);
            i += 1;
        }
        _mm_storeu_pd(tb_dst, tb_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ic0_postscale_dot_w2_avx2(
    v0: usize,
    v1: usize,
    z_f32: *const f32,
    z_ptr: *mut f64,
    r_ptr: *const f64,
    isq_ptr: *const f32,
    rn_dst: *mut f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut rn256_0 = _mm256_setzero_pd();
        let mut rn256_1 = _mm256_setzero_pd();
        let mut i = v0;
        while i + 4 <= v1 {
            let off0 = i * 2;
            let off1 = off0 + 4;
            let si4 = _mm_loadu_ps(isq_ptr.add(i));
            let si0 = _mm256_cvtps_pd(_mm_unpacklo_ps(si4, si4));
            let si1 = _mm256_cvtps_pd(_mm_unpackhi_ps(si4, si4));
            let zf8 = _mm256_loadu_ps(z_f32.add(off0));
            let zv0 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(zf8)), si0);
            let zv1 = _mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps::<1>(zf8)), si1);
            let rv0 = _mm256_loadu_pd(r_ptr.add(off0));
            let rv1 = _mm256_loadu_pd(r_ptr.add(off1));
            _mm256_storeu_pd(z_ptr.add(off0), zv0);
            _mm256_storeu_pd(z_ptr.add(off1), zv1);
            rn256_0 = _mm256_fmadd_pd(rv0, zv0, rn256_0);
            rn256_1 = _mm256_fmadd_pd(rv1, zv1, rn256_1);
            i += 4;
        }
        let rn256 = _mm256_add_pd(rn256_0, rn256_1);
        let mut rn_v = _mm_add_pd(_mm256_castpd256_pd128(rn256), _mm256_extractf128_pd::<1>(rn256));
        while i < v1 {
            let off = i * 2;
            let si = _mm_set1_pd(f64::from(*isq_ptr.add(i)));
            let zf = _mm_castpd_ps(_mm_set_sd(z_f32.add(off).cast::<f64>().read_unaligned()));
            let zv = _mm_mul_pd(_mm_cvtps_pd(zf), si);
            let rv = _mm_loadu_pd(r_ptr.add(off));
            _mm_storeu_pd(z_ptr.add(off), zv);
            rn_v = _mm_fmadd_pd(rv, zv, rn_v);
            i += 1;
        }
        _mm_storeu_pd(rn_dst, rn_v);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ic0_upd_p_w2_avx2(v0: usize, v1: usize, p_ptr: *mut f64, z_ptr: *const f64, beta: &[f64; 2]) {
    use std::arch::x86_64::*;
    unsafe {
        let bv = _mm_loadu_pd(beta.as_ptr());
        let bv4 = _mm256_set_m128d(bv, bv);
        let mut i = v0;
        while i + 8 <= v1 {
            let off0 = i * 2;
            let pv0 = _mm256_fmadd_pd(bv4, _mm256_loadu_pd(p_ptr.add(off0)), _mm256_loadu_pd(z_ptr.add(off0)));
            let pv1 = _mm256_fmadd_pd(bv4, _mm256_loadu_pd(p_ptr.add(off0 + 4)), _mm256_loadu_pd(z_ptr.add(off0 + 4)));
            let pv2 = _mm256_fmadd_pd(bv4, _mm256_loadu_pd(p_ptr.add(off0 + 8)), _mm256_loadu_pd(z_ptr.add(off0 + 8)));
            let pv3 = _mm256_fmadd_pd(bv4, _mm256_loadu_pd(p_ptr.add(off0 + 12)), _mm256_loadu_pd(z_ptr.add(off0 + 12)));
            _mm256_storeu_pd(p_ptr.add(off0), pv0);
            _mm256_storeu_pd(p_ptr.add(off0 + 4), pv1);
            _mm256_storeu_pd(p_ptr.add(off0 + 8), pv2);
            _mm256_storeu_pd(p_ptr.add(off0 + 12), pv3);
            i += 8;
        }
        while i + 2 <= v1 {
            let off = i * 2;
            let pv = _mm256_fmadd_pd(bv4, _mm256_loadu_pd(p_ptr.add(off)), _mm256_loadu_pd(z_ptr.add(off)));
            _mm256_storeu_pd(p_ptr.add(off), pv);
            i += 2;
        }
        while i < v1 {
            let off = i * 2;
            let pv = _mm_fmadd_pd(bv, _mm_loadu_pd(p_ptr.add(off)), _mm_loadu_pd(z_ptr.add(off)));
            _mm_storeu_pd(p_ptr.add(off), pv);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn ic0_fwd_range_w2_f32_avx2<const SPLIT_PRE: bool, const SPLIT_SUF: bool, const PREF_Z: bool>(
    a0: usize,
    a1: usize,
    l_ptr: *const u32,
    l_split: *const u32,
    l_col: *const u32,
    l_ic_val: *const f32,
    z_f32: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let z_f64 = z_f32.cast::<f64>();
        let mut p0_carry = if !SPLIT_PRE && !SPLIT_SUF && a0 < a1 { *l_ptr.add(a0) as usize } else { 0 };
        for j in a0..a1 {
            let (p0, p1) = if !SPLIT_PRE && !SPLIT_SUF {
                let p0 = p0_carry;
                let p1 = *l_ptr.add(j + 1) as usize;
                p0_carry = p1;
                (p0, p1)
            } else {
                (
                    if SPLIT_SUF { *l_split.add(j) as usize } else { *l_ptr.add(j) as usize },
                    if SPLIT_PRE { *l_split.add(j) as usize } else { *l_ptr.add(j + 1) as usize },
                )
            };
            let deg = p1 - p0;
            if deg <= 4 {
                if deg == 0 {
                    continue;
                }
                let s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
                let out = if deg == 1 {
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(p0)), z0, s0)
                } else if deg == 2 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, s0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                } else if deg == 3 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v01, z01, s0);
                    let t0_sum = _mm_add_ps(t0, _mm_movehl_ps(t0, t0));
                    let z2 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(p0 + 2) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(p0 + 2)), z2, t0_sum)
                } else {
                    let vf = _mm_loadu_ps(l_ic_val.add(p0));
                    let v01 = _mm_unpacklo_ps(vf, vf);
                    let v23 = _mm_unpackhi_ps(vf, vf);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v01, z01, s0);
                    let z23 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*l_col.add(p0 + 3) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(p0 + 2) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v23, z23, t0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                };
                z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
                continue;
            }
            let mut s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
            let mut s1 = _mm_setzero_ps();
            let mut s2 = _mm_setzero_ps();
            let mut s3 = _mm_setzero_ps();
            let mut e = p0;
            if e + 8 <= p1 {
                let mut s0_256 = _mm256_setzero_ps();
                let mut s1_256 = _mm256_setzero_ps();
                while e + 8 <= p1 {
                    if PREF_Z {
                        _mm_prefetch(z_f64.add(*l_col.add(e + 12) as usize).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(z_f64.add(*l_col.add(e + 14) as usize).cast::<i8>(), _MM_HINT_T0);
                    }
                    let vf = _mm256_loadu_ps(l_ic_val.add(e));
                    let v0 = _mm256_unpacklo_ps(vf, vf);
                    let v1 = _mm256_unpackhi_ps(vf, vf);
                    let z01 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                    );
                    let z45 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 5) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 4) as usize).read_unaligned(),
                    );
                    s0_256 = _mm256_fnmadd_ps(v0, _mm256_castpd_ps(_mm256_set_m128d(z45, z01)), s0_256);
                    let z23 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 3) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 2) as usize).read_unaligned(),
                    );
                    let z67 = _mm_set_pd(
                        z_f64.add(*l_col.add(e + 7) as usize).read_unaligned(),
                        z_f64.add(*l_col.add(e + 6) as usize).read_unaligned(),
                    );
                    s1_256 = _mm256_fnmadd_ps(v1, _mm256_castpd_ps(_mm256_set_m128d(z67, z23)), s1_256);
                    e += 8;
                }
                let s_256 = _mm256_add_ps(s0_256, s1_256);
                s0 = _mm_add_ps(s0, _mm_add_ps(_mm256_castps256_ps128(s_256), _mm256_extractf128_ps::<1>(s_256)));
            }
            if e + 4 <= p1 {
                if PREF_Z {
                    _mm_prefetch(z_f64.add(*l_col.add(e + 8) as usize).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(z_f64.add(*l_col.add(e + 10) as usize).cast::<i8>(), _MM_HINT_T0);
                }
                let vf = _mm_loadu_ps(l_ic_val.add(e));
                let v01 = _mm_unpacklo_ps(vf, vf);
                let v23 = _mm_unpackhi_ps(vf, vf);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                ));
                let z23 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 3) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e + 2) as usize).read_unaligned(),
                ));
                s0 = _mm_fnmadd_ps(v01, z01, s0);
                s1 = _mm_fnmadd_ps(v23, z23, s1);
                e += 4;
            }
            if e + 2 <= p1 {
                let vf2 = _mm_castpd_ps(_mm_set_sd(l_ic_val.add(e).cast::<f64>().read_unaligned()));
                let v01 = _mm_unpacklo_ps(vf2, vf2);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*l_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*l_col.add(e) as usize).read_unaligned(),
                ));
                s2 = _mm_fnmadd_ps(v01, z01, s2);
                e += 2;
            }
            if e < p1 {
                let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*l_col.add(e) as usize).read_unaligned()));
                s3 = _mm_fnmadd_ps(_mm_set1_ps(*l_ic_val.add(e)), z0, s3);
            }
            let s = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
            let out = _mm_add_ps(s, _mm_movehl_ps(s, s));
            z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn ic0_bwd_range_w2_f32_avx2<const PREF_Z: bool>(
    a0: usize,
    a1: usize,
    u_ptr: *const u32,
    u_col: *const u32,
    u_ic_val: *const f32,
    z_f32: *mut f32,
) {
    use std::arch::x86_64::*;
    unsafe {
        let z_f64 = z_f32.cast::<f64>();
        let mut p1_next = if a0 < a1 { *u_ptr.add(a1) as usize } else { 0 };
        for j in (a0..a1).rev() {
            let p0 = *u_ptr.add(j) as usize;
            let p1 = p1_next;
            p1_next = p0;
            let deg = p1 - p0;
            if deg <= 4 {
                if deg == 0 {
                    continue;
                }
                let s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
                let out = if deg == 1 {
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, s0)
                } else if deg == 2 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(p0).cast::<f64>().read_unaligned()));
                    let v01 = _mm_unpacklo_ps(vf2, vf2);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, s0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                } else if deg == 3 {
                    let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(p0 + 1).cast::<f64>().read_unaligned()));
                    let v12 = _mm_unpacklo_ps(vf2, vf2);
                    let z12 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 2) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v12, z12, s0);
                    let t0_sum = _mm_add_ps(t0, _mm_movehl_ps(t0, t0));
                    let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                    _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, t0_sum)
                } else {
                    let vf = _mm_loadu_ps(u_ic_val.add(p0));
                    let v23 = _mm_unpackhi_ps(vf, vf);
                    let v01 = _mm_unpacklo_ps(vf, vf);
                    let z23 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 3) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0 + 2) as usize).read_unaligned(),
                    ));
                    let t0 = _mm_fnmadd_ps(v23, z23, s0);
                    let z01 = _mm_castpd_ps(_mm_set_pd(
                        z_f64.add(*u_col.add(p0 + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(p0) as usize).read_unaligned(),
                    ));
                    let s = _mm_fnmadd_ps(v01, z01, t0);
                    _mm_add_ps(s, _mm_movehl_ps(s, s))
                };
                z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
                continue;
            }
            // Walk edges backwards (p1 down to p0) so the smallest column (closest to the just-written row j+1) is loaded LAST.
            let mut s0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(j).read_unaligned()));
            let mut s1 = _mm_setzero_ps();
            let mut s2 = _mm_setzero_ps();
            let mut s3 = _mm_setzero_ps();
            let mut e = p1;
            if e >= p0 + 8 {
                let mut s0_256 = _mm256_setzero_ps();
                let mut s1_256 = _mm256_setzero_ps();
                while e >= p0 + 8 {
                    e -= 8;
                    if PREF_Z && e >= p0 + 8 {
                        _mm_prefetch(z_f64.add(*u_col.add(e - 4) as usize).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(z_f64.add(*u_col.add(e - 6) as usize).cast::<i8>(), _MM_HINT_T0);
                    }
                    let vf = _mm256_loadu_ps(u_ic_val.add(e));
                    let v1 = _mm256_unpackhi_ps(vf, vf);
                    let v0 = _mm256_unpacklo_ps(vf, vf);
                    let z67 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 7) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 6) as usize).read_unaligned(),
                    );
                    let z23 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 3) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 2) as usize).read_unaligned(),
                    );
                    s0_256 = _mm256_fnmadd_ps(v1, _mm256_castpd_ps(_mm256_set_m128d(z67, z23)), s0_256);
                    let z45 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 5) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e + 4) as usize).read_unaligned(),
                    );
                    let z01 = _mm_set_pd(
                        z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                        z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                    );
                    s1_256 = _mm256_fnmadd_ps(v0, _mm256_castpd_ps(_mm256_set_m128d(z45, z01)), s1_256);
                }
                let s_256 = _mm256_add_ps(s0_256, s1_256);
                s0 = _mm_add_ps(s0, _mm_add_ps(_mm256_castps256_ps128(s_256), _mm256_extractf128_ps::<1>(s_256)));
            }
            if e >= p0 + 4 {
                e -= 4;
                let vf = _mm_loadu_ps(u_ic_val.add(e));
                let v01 = _mm_unpacklo_ps(vf, vf);
                let v23 = _mm_unpackhi_ps(vf, vf);
                let z23 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 3) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e + 2) as usize).read_unaligned(),
                ));
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                ));
                s0 = _mm_fnmadd_ps(v23, z23, s0);
                s1 = _mm_fnmadd_ps(v01, z01, s1);
            }
            if e >= p0 + 2 {
                e -= 2;
                let vf2 = _mm_castpd_ps(_mm_set_sd(u_ic_val.add(e).cast::<f64>().read_unaligned()));
                let v01 = _mm_unpacklo_ps(vf2, vf2);
                let z01 = _mm_castpd_ps(_mm_set_pd(
                    z_f64.add(*u_col.add(e + 1) as usize).read_unaligned(),
                    z_f64.add(*u_col.add(e) as usize).read_unaligned(),
                ));
                s2 = _mm_fnmadd_ps(v01, z01, s2);
            }
            if e > p0 {
                let z0 = _mm_castpd_ps(_mm_set_sd(z_f64.add(*u_col.add(p0) as usize).read_unaligned()));
                s3 = _mm_fnmadd_ps(_mm_set1_ps(*u_ic_val.add(p0)), z0, s3);
            }
            let s = _mm_add_ps(_mm_add_ps(s0, s1), _mm_add_ps(s2, s3));
            let out = _mm_add_ps(s, _mm_movehl_ps(s, s));
            z_f64.add(j).write_unaligned(_mm_cvtsd_f64(_mm_castps_pd(out)));
        }
    }
}

pub(crate) use crate::par::SpinBarrier;

struct PoolF64Buf {
    buf: Vec<std::mem::MaybeUninit<f64>>,
    initialized: bool,
}

impl PoolF64Buf {
    fn new(len: usize) -> Self {
        let buf = crate::par::take_f64_uninit(len).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); len]);
        Self { buf, initialized: false }
    }

    #[inline(always)]
    fn ptr(&mut self) -> *mut f64 {
        self.buf.as_mut_ptr().cast::<f64>()
    }

    #[inline(always)]
    fn mark_initialized(&mut self) {
        self.initialized = true;
    }
}

impl Drop for PoolF64Buf {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if self.initialized && !buf.is_empty() {
            // SAFETY: marked initialized only after every slot in `0..buf.len()` was written.
            let v = unsafe { crate::par::assume_init(buf) };
            crate::par::recycle_f64(v);
        }
    }
}

struct PoolF32Buf {
    buf: Vec<std::mem::MaybeUninit<f32>>,
    initialized: bool,
}

impl PoolF32Buf {
    fn new(len: usize) -> Self {
        let buf = crate::par::take_f32_uninit(len).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); len]);
        Self { buf, initialized: false }
    }

    #[inline(always)]
    fn ptr(&mut self) -> *mut f32 {
        self.buf.as_mut_ptr().cast::<f32>()
    }

    #[inline(always)]
    fn mark_initialized(&mut self) {
        self.initialized = true;
    }
}

impl Drop for PoolF32Buf {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        if self.initialized && !buf.is_empty() {
            // SAFETY: marked initialized only after every slot in `0..buf.len()` was written.
            let v = unsafe { crate::par::assume_init(buf) };
            crate::par::recycle_f32(v);
        }
    }
}

struct BatchPtrs<const W: usize> {
    nk: usize,
    nl: usize,
    ks: usize,
    n_sub: usize,
    n_vc: usize,
    n_vc_large: usize,
    stride: usize,
    r_ptr: usize,
    r_is_core_packed: bool,
    cols: [usize; W],
    xt: SyncMutPtr,
    rt: SyncMutPtr,
    bt: SyncMutPtr,
    p: SyncMutPtr,
    t: SyncMutPtr,
    u: SyncMutPtr,
    q: SyncMutPtr,
    sub_pq: SyncMutPtr,
    sub_us: SyncMutPtr,
    sub_us_init: SyncMutPtr,
    vc_txbr: SyncMutPtr,
    vc_rho: SyncMutPtr,
    vc_rho_init: SyncMutPtr,
    floor: [f64; W],
    bx: [f64; W],
    ss1: [f64; W],
    tol2: f64,
    maxiter_rem: usize,
    allow_stall_abort: bool,
}

struct WaveShared<const W: usize> {
    gamma: [f64; W],
    beta: [f64; W],
    init_done: AtomicBool,
    stop_wave: AtomicBool,
    all_finished: AtomicBool,
    rho: [f64; W],
    done: [bool; W],
    stalled: [bool; W],
    hit_max: [bool; W],
    iters: [usize; W],
    rho_30: [f64; W],
    ring: [[f64; WINDOW]; W],
}

fn take_zeroed_u32_local(len: usize) -> Vec<u32> {
    if let Ok(mut v) = crate::par::take_u32_uninit(len) {
        v.fill(std::mem::MaybeUninit::new(0u32));
        // SAFETY: every slot of `0..len` was filled with `0u32`.
        unsafe { crate::par::assume_init(v) }
    } else {
        vec![0u32; len]
    }
}

fn take_copy_u32_local(src: &[u32]) -> Vec<u32> {
    let len = src.len();
    if let Ok(mut v) = crate::par::take_u32_uninit(len) {
        // SAFETY: `v` has length `len == src.len()`; copying initialized `u32` values before `assume_init`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr(), v.as_mut_ptr().cast::<u32>(), len);
            crate::par::assume_init(v)
        }
    } else {
        src.to_vec()
    }
}

fn prefix_sum_parts(parts: &mut [Vec<u32>], nl: usize, pool: &Pool) -> (Vec<u32>, u32) {
    let mut ptr = vec![0u32; nl + 1];
    if nl == 0 || parts.is_empty() {
        return (ptr, 0);
    }
    if nl < 131_072 || pool.threads() <= 1 {
        let mut tot = 0u32;
        for row in 0..nl {
            let mut d = tot;
            for part in parts.iter_mut() {
                let c = part[row];
                part[row] = d;
                d += c;
            }
            tot = d;
            ptr[row + 1] = tot;
        }
        return (ptr, tot);
    }
    let n_chunks = pool.threads().min(nl / 4096).max(2);
    let csz = nl.div_ceil(n_chunks);
    let chunks: Vec<(usize, usize)> = (0..nl).step_by(csz).map(|r0| (r0, (r0 + csz).min(nl))).collect();
    let ptr_p = SyncMutU32Ptr(ptr.as_mut_ptr());
    let part_ptrs: Vec<SyncMutU32Ptr> = parts.iter_mut().map(|v| SyncMutU32Ptr(v.as_mut_ptr())).collect();
    let chunk_tots: Vec<u32> = crate::par::par_map_strided(pool, chunks.len(), |ci| {
        let _ = (&ptr_p, &part_ptrs);
        let (r0, r1) = chunks[ci];
        let mut tot = 0u32;
        for row in r0..r1 {
            let mut d = tot;
            for pp in &part_ptrs {
                // SAFETY: `[r0..r1]` is disjoint across parallel tasks, and `parts[t]` has length `nl`.
                let p = unsafe { pp.0.add(row) };
                let c = unsafe { *p };
                unsafe { *p = d };
                d += c;
            }
            tot = d;
            // SAFETY: `row + 1` in `1..=nl` is disjoint across parallel tasks.
            unsafe { *ptr_p.0.add(row + 1) = tot };
        }
        tot
    });
    let mut acc = 0u32;
    let mut bases = Vec::with_capacity(chunks.len());
    for ct in chunk_tots {
        bases.push(acc);
        acc += ct;
    }
    if acc > 0 && chunks.len() > 1 {
        crate::par::par_for_strided(pool, chunks.len() - 1, |i| {
            let ci = i + 1;
            let base = bases[ci];
            if base == 0 {
                return;
            }
            let _ = (&ptr_p, &part_ptrs);
            let (r0, r1) = chunks[ci];
            for row in r0..r1 {
                // SAFETY: `[r0..r1]` is disjoint across parallel tasks.
                unsafe { *ptr_p.0.add(row + 1) += base };
                for pp in &part_ptrs {
                    // SAFETY: `[r0..r1]` is disjoint across parallel tasks.
                    unsafe { *pp.0.add(row) += base };
                }
            }
        });
    }
    (ptr, acc)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn broadcast_prefix_sum_parts(
    t: usize,
    nt: usize,
    nl: usize,
    part_ptrs: &[SyncMutU32Ptr],
    ptr_p: SyncMutU32Ptr,
    chunk_tots: &[AtomicU32; 32],
    bar: &SpinBarrier,
    tot_out: &AtomicUsize,
) {
    let r_sl = thread_slice(0, nl, t, nt);
    let mut local_tot = 0u32;
    // SAFETY: each thread `t` owns disjoint rows `r_sl` in `0..nl` across `part_ptrs` and `1..=nl` in `ptr_p`.
    unsafe {
        for row in r_sl.clone() {
            let mut d = local_tot;
            for pp in part_ptrs {
                let p = pp.0.add(row);
                let c = *p;
                *p = d;
                d += c;
            }
            local_tot = d;
            *ptr_p.0.add(row + 1) = local_tot;
        }
    }
    chunk_tots[t].store(local_tot, Ordering::Relaxed);
    if nt > 1 {
        bar.wait();
    }
    let mut base = 0u32;
    for ck in chunk_tots.iter().take(t) {
        base += ck.load(Ordering::Relaxed);
    }
    if base != 0 {
        // SAFETY: disjoint rows `r_sl` per thread across `part_ptrs` and `ptr_p`.
        unsafe {
            for row in r_sl {
                *ptr_p.0.add(row + 1) += base;
                for pp in part_ptrs {
                    *pp.0.add(row) += base;
                }
            }
        }
    }
    if t + 1 == nt {
        tot_out.store((base + local_tot) as usize, Ordering::Relaxed);
    }
    if nt > 1 {
        bar.wait();
    }
}

#[inline(never)]
fn build_prev_dag_serial(
    nl: usize,
    all_pos_d: bool,
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_inv_sqrt_d: &[f64],
    rank: &[u32],
    n_edges: usize,
) -> (Vec<u32>, Vec<u32>) {
    assert!(raw_u_ptr.len() > nl && rank.len() >= nl && raw_inv_sqrt_d.len() >= nl);
    let m_u = raw_u_ptr[nl] as usize;
    assert!(raw_u_col.len() >= m_u);
    let mut prev_deg = vec![0u32; nl];
    if all_pos_d {
        for j in 0..nl {
            let rj = rank[j];
            let p0 = raw_u_ptr[j] as usize;
            let p1 = raw_u_ptr[j + 1] as usize;
            assert!(p0 <= p1 && p1 <= m_u);
            for &nb in &raw_u_col[p0..p1] {
                let cu = nb as usize;
                if cu > j {
                    assert!(cu < nl);
                    if rank[cu] > rj {
                        prev_deg[cu] += 1;
                    } else {
                        prev_deg[j] += 1;
                    }
                }
            }
        }
    } else {
        for j in 0..nl {
            let p0 = raw_u_ptr[j] as usize;
            let p1 = raw_u_ptr[j + 1] as usize;
            assert!(p0 <= p1 && p1 <= m_u);
            if raw_inv_sqrt_d[j] == 0.0 {
                continue;
            }
            let rj = rank[j];
            for &nb in &raw_u_col[p0..p1] {
                let cu = nb as usize;
                if cu > j {
                    assert!(cu < nl);
                    if raw_inv_sqrt_d[cu] > 0.0 {
                        if rank[cu] > rj {
                            prev_deg[cu] += 1;
                        } else {
                            prev_deg[j] += 1;
                        }
                    }
                }
            }
        }
    }
    let mut prev_ptr = Vec::with_capacity(nl + 1);
    prev_ptr.push(0u32);
    let mut p_tot = 0u32;
    for &d in &prev_deg {
        p_tot += d;
        prev_ptr.push(p_tot);
    }
    assert_eq!(p_tot as usize, n_edges);
    let mut prev_col_u = crate::par::take_u32_uninit(n_edges)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); n_edges]);
    let mut prev_cur = prev_ptr[..nl].to_vec();
    let dst_p = prev_col_u.as_mut_ptr().cast::<u32>();
    // SAFETY: count pass verified `p0 <= p1 <= m_u`, `cu < nl`, and `p_tot == n_edges`,
    // so every cursor `pos` lies within `0..n_edges`.
    unsafe {
        if all_pos_d {
            for j in 0..nl {
                let rj = *rank.get_unchecked(j);
                let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                for e in p0..p1 {
                    let cu = *raw_u_col.get_unchecked(e) as usize;
                    if cu > j {
                        let (dst, src) = if *rank.get_unchecked(cu) > rj { (cu, j as u32) } else { (j, cu as u32) };
                        let pos = *prev_cur.get_unchecked(dst) as usize;
                        *prev_cur.get_unchecked_mut(dst) = (pos + 1) as u32;
                        *dst_p.add(pos) = src;
                    }
                }
            }
        } else {
            for j in 0..nl {
                if *raw_inv_sqrt_d.get_unchecked(j) == 0.0 {
                    continue;
                }
                let rj = *rank.get_unchecked(j);
                let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                for e in p0..p1 {
                    let cu = *raw_u_col.get_unchecked(e) as usize;
                    if cu > j && *raw_inv_sqrt_d.get_unchecked(cu) > 0.0 {
                        let (dst, src) = if *rank.get_unchecked(cu) > rj { (cu, j as u32) } else { (j, cu as u32) };
                        let pos = *prev_cur.get_unchecked(dst) as usize;
                        *prev_cur.get_unchecked_mut(dst) = (pos + 1) as u32;
                        *dst_p.add(pos) = src;
                    }
                }
            }
        }
    }
    // SAFETY: every slot in `0..n_edges` was initialized above.
    (prev_ptr, unsafe { crate::par::assume_init(prev_col_u) })
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn count_l_csr_serial<const ALL_POS: bool, const PREF: bool>(
    nl: usize,
    m_u: usize,
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_inv_sqrt_d: &[f64],
    inv_perm: &[u32],
    l_deg: &mut [u32],
    u_deg: &mut [u32],
) {
    let raw_u_ptr_p = raw_u_ptr.as_ptr();
    let raw_u_col_p = raw_u_col.as_ptr();
    let isd_p = raw_inv_sqrt_d.as_ptr();
    let inv_perm_p = inv_perm.as_ptr();
    let l_deg_p = l_deg.as_mut_ptr();
    let u_deg_p = u_deg.as_mut_ptr();
    // SAFETY: caller verified `raw_u_ptr.len() > nl`, monotonic `raw_u_ptr[..=nl]` with `raw_u_ptr[nl] == m_u`,
    // `raw_inv_sqrt_d.len() >= nl`, `inv_perm.len() >= nl` with `inv_perm[..nl] < nl`, `raw_u_col.len() >= m_u`
    // with `raw_u_col[..m_u] < nl`, and `l_deg/u_deg.len() >= nl`.
    unsafe {
        let mut p0 = if nl > 0 { *raw_u_ptr_p as usize } else { 0 };
        for j in 0..nl {
            let p1 = *raw_u_ptr_p.add(j + 1) as usize;
            if !ALL_POS && *isd_p.add(j) == 0.0 {
                p0 = p1;
                continue;
            }
            let j_new = *inv_perm_p.add(j) as usize;
            for e in p0..p1 {
                #[cfg(target_arch = "x86_64")]
                if PREF {
                    if e + 24 < m_u {
                        let nc24 = *raw_u_col_p.add(e + 24) as usize;
                        debug_assert!(nc24 < nl);
                        std::arch::x86_64::_mm_prefetch(inv_perm_p.add(nc24).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        if !ALL_POS {
                            std::arch::x86_64::_mm_prefetch(isd_p.add(nc24).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                    if e + 12 < m_u {
                        let nc12 = *raw_u_col_p.add(e + 12) as usize;
                        debug_assert!(nc12 < nl);
                        let c_pf = *inv_perm_p.add(nc12) as usize;
                        std::arch::x86_64::_mm_prefetch(l_deg_p.add(c_pf).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(u_deg_p.add(c_pf).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let cu = *raw_u_col_p.add(e) as usize;
                debug_assert!(cu < nl);
                if cu > j && (ALL_POS || *isd_p.add(cu) > 0.0) {
                    let c_new = *inv_perm_p.add(cu) as usize;
                    let (lo, hi) = if j_new < c_new { (j_new, c_new) } else { (c_new, j_new) };
                    *l_deg_p.add(hi) += 1;
                    *u_deg_p.add(lo) += 1;
                }
            }
            p0 = p1;
        }
    }
    let _ = m_u;
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_l_csr_serial<const ALL_POS: bool, const PREF: bool>(
    nl: usize,
    m_u: usize,
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_u_val: &[f64],
    raw_inv_sqrt_d: &[f64],
    inv_perm: &[u32],
    l_cur: &mut [u32],
    l_col_p: *mut u32,
    l_val_p: *mut f64,
) -> (bool, f64, f64) {
    let raw_u_ptr_p = raw_u_ptr.as_ptr();
    let raw_u_col_p = raw_u_col.as_ptr();
    let raw_u_val_p = raw_u_val.as_ptr();
    let isd_p = raw_inv_sqrt_d.as_ptr();
    let inv_perm_p = inv_perm.as_ptr();
    let l_cur_p = l_cur.as_mut_ptr();
    let mut local_m = true;
    let mut pos_v2 = 0.0f64;
    let mut tot_v2 = 0.0f64;
    // SAFETY: count pass verified all `p0..p1 <= m_u`, `cu < nl`, `inv_perm[..nl] < nl`, and exact `l_tot`.
    unsafe {
        let mut p0 = if nl > 0 { *raw_u_ptr_p as usize } else { 0 };
        for j in 0..nl {
            let dj = *isd_p.add(j);
            let p1 = *raw_u_ptr_p.add(j + 1) as usize;
            if !ALL_POS && dj == 0.0 {
                for e in p0..p1 {
                    if *raw_u_val_p.add(e) > 0.0 {
                        local_m = false;
                        break;
                    }
                }
                p0 = p1;
                continue;
            }
            let j_new = *inv_perm_p.add(j) as usize;
            for e in p0..p1 {
                #[cfg(target_arch = "x86_64")]
                if PREF && e + 16 < m_u {
                    let nc16 = *raw_u_col_p.add(e + 16) as usize;
                    debug_assert!(nc16 < nl);
                    std::arch::x86_64::_mm_prefetch(inv_perm_p.add(nc16).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    std::arch::x86_64::_mm_prefetch(isd_p.add(nc16).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                }
                let v = *raw_u_val_p.add(e);
                let cu = *raw_u_col_p.add(e) as usize;
                if cu > j {
                    let dc = *isd_p.add(cu);
                    if ALL_POS || dc > 0.0 {
                        let c_new = *inv_perm_p.add(cu) as usize;
                        let w_scaled = v * dj * dc;
                        let w2 = w_scaled * w_scaled;
                        tot_v2 += w2;
                        if v > 0.0 {
                            local_m = false;
                            pos_v2 += w2;
                        }
                        let (lo, hi) = if j_new < c_new { (j_new, c_new) } else { (c_new, j_new) };
                        let dl_p = l_cur_p.add(hi);
                        let dl = *dl_p as usize;
                        *dl_p = (dl + 1) as u32;
                        *l_col_p.add(dl) = lo as u32;
                        *l_val_p.add(dl) = w_scaled;
                    } else if v > 0.0 {
                        local_m = false;
                    }
                } else if v > 0.0 {
                    local_m = false;
                }
            }
            p0 = p1;
        }
    }
    let _ = m_u;
    (local_m, pos_v2, tot_v2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_l_csr_serial_avx2<const ALL_POS: bool, const PREF: bool>(
    nl: usize,
    m_u: usize,
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_u_val: &[f64],
    raw_inv_sqrt_d: &[f64],
    inv_perm: &[u32],
    l_cur: &mut [u32],
    l_col_p: *mut u32,
    l_val_p: *mut f64,
) -> (bool, f64, f64) {
    fill_l_csr_serial::<ALL_POS, PREF>(nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, l_cur, l_col_p, l_val_p)
}

#[inline(never)]
fn build_l_csr_serial(
    nl: usize,
    all_pos_d: bool,
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_u_val: &[f64],
    raw_inv_sqrt_d: &[f64],
    inv_perm: &[u32],
) -> (bool, f64, f64, Vec<u32>, Vec<u32>, Vec<f64>, Vec<u32>) {
    assert!(raw_u_ptr.len() > nl && raw_inv_sqrt_d.len() >= nl && inv_perm.len() >= nl);
    let m_u = raw_u_ptr[nl] as usize;
    assert!(raw_u_col.len() >= m_u && raw_u_val.len() >= m_u);
    assert!(raw_u_ptr[..=nl].windows(2).all(|w| w[0] <= w[1]));
    assert!(inv_perm[..nl].iter().all(|&x| (x as usize) < nl));
    let mut l_deg = take_zeroed_u32_local(nl);
    let mut u_deg = take_zeroed_u32_local(nl);
    let pf_l = m_u >= 65_536;
    match (all_pos_d, pf_l) {
        (true, true) => count_l_csr_serial::<true, true>(nl, m_u, raw_u_ptr, raw_u_col, raw_inv_sqrt_d, inv_perm, &mut l_deg, &mut u_deg),
        (true, false) => count_l_csr_serial::<true, false>(nl, m_u, raw_u_ptr, raw_u_col, raw_inv_sqrt_d, inv_perm, &mut l_deg, &mut u_deg),
        (false, true) => count_l_csr_serial::<false, true>(nl, m_u, raw_u_ptr, raw_u_col, raw_inv_sqrt_d, inv_perm, &mut l_deg, &mut u_deg),
        (false, false) => count_l_csr_serial::<false, false>(nl, m_u, raw_u_ptr, raw_u_col, raw_inv_sqrt_d, inv_perm, &mut l_deg, &mut u_deg),
    }
    let mut l_ptr = Vec::with_capacity(nl + 1);
    l_ptr.push(0u32);
    let mut l_tot = 0u32;
    for &d in &l_deg {
        l_tot += d;
        l_ptr.push(l_tot);
    }
    crate::par::recycle_u32(l_deg);
    let mut l_cur = take_copy_u32_local(&l_ptr[..nl]);
    let mut l_col_u = crate::par::take_u32_uninit(l_tot as usize)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); l_tot as usize]);
    let mut l_val_u = crate::par::take_f64_uninit(l_tot as usize)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); l_tot as usize]);
    let l_col_p = l_col_u.as_mut_ptr().cast::<u32>();
    let l_val_p = l_val_u.as_mut_ptr().cast::<f64>();
    #[cfg(target_arch = "x86_64")]
    let (local_m, pos_v2, tot_v2) = if crate::par::has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2+FMA support.
        unsafe {
            match (all_pos_d, pf_l) {
                (true, true) => fill_l_csr_serial_avx2::<true, true>(
                    nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
                ),
                (true, false) => fill_l_csr_serial_avx2::<true, false>(
                    nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
                ),
                (false, true) => fill_l_csr_serial_avx2::<false, true>(
                    nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
                ),
                (false, false) => fill_l_csr_serial_avx2::<false, false>(
                    nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
                ),
            }
        }
    } else {
        match (all_pos_d, pf_l) {
            (true, true) => fill_l_csr_serial::<true, true>(
                nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
            ),
            (true, false) => fill_l_csr_serial::<true, false>(
                nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
            ),
            (false, true) => fill_l_csr_serial::<false, true>(
                nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
            ),
            (false, false) => fill_l_csr_serial::<false, false>(
                nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
            ),
        }
    };
    #[cfg(not(target_arch = "x86_64"))]
    let (local_m, pos_v2, tot_v2) = match (all_pos_d, pf_l) {
        (true, true) => fill_l_csr_serial::<true, true>(
            nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
        ),
        (true, false) => fill_l_csr_serial::<true, false>(
            nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
        ),
        (false, true) => fill_l_csr_serial::<false, true>(
            nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
        ),
        (false, false) => fill_l_csr_serial::<false, false>(
            nl, m_u, raw_u_ptr, raw_u_col, raw_u_val, raw_inv_sqrt_d, inv_perm, &mut l_cur, l_col_p, l_val_p,
        ),
    };
    crate::par::recycle_u32(l_cur);
    // SAFETY: every slot in `0..l_tot` was written above.
    (
        local_m,
        pos_v2,
        tot_v2,
        l_ptr,
        unsafe { crate::par::assume_init(l_col_u) },
        unsafe { crate::par::assume_init(l_val_u) },
        u_deg,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TransposePos {
    None,
    DstToSrc,
    SrcToDst,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scatter_transpose_serial<const POS_MODE: u8, const PREF: bool>(
    nl: usize,
    nnz: usize,
    src_ptr: &[u32],
    src_col: &[u32],
    src_val: &[f64],
    dst_cur: &mut [u32],
    dst_col_p: *mut u32,
    dst_val_p: *mut f64,
    dst_pos_p: *mut u32,
) {
    let src_ptr_p = src_ptr.as_ptr();
    let src_col_p = src_col.as_ptr();
    let src_val_p = src_val.as_ptr();
    let dst_cur_p = dst_cur.as_mut_ptr();
    // SAFETY: caller verified `src_ptr.len() > nl`, monotonic `src_ptr[..=nl]`, `src_col`/`src_val.len() >= nnz`,
    // `dst_cur.len() >= nl`, and internal callers guarantee `src_col[..nnz] < nl` with exact `dst_cur` capacities summing to `nnz`.
    unsafe {
        let mut p0 = if nl > 0 { *src_ptr_p as usize } else { 0 };
        for hi in 0..nl {
            let p1 = *src_ptr_p.add(hi + 1) as usize;
            let hi_u = hi as u32;
            for e in p0..p1 {
                #[cfg(target_arch = "x86_64")]
                if PREF {
                    if e + 32 < nnz {
                        let nc32 = *src_col_p.add(e + 32) as usize;
                        debug_assert!(nc32 < nl);
                        std::arch::x86_64::_mm_prefetch(dst_cur_p.add(nc32).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                    if e + 16 < nnz {
                        let nc16 = *src_col_p.add(e + 16) as usize;
                        debug_assert!(nc16 < nl);
                        let du_pf = *dst_cur_p.add(nc16) as usize;
                        std::arch::x86_64::_mm_prefetch(dst_col_p.add(du_pf).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(dst_val_p.add(du_pf).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        if POS_MODE == 1 {
                            std::arch::x86_64::_mm_prefetch(dst_pos_p.add(du_pf).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                    }
                }
                let lo = *src_col_p.add(e) as usize;
                debug_assert!(lo < nl);
                let v = *src_val_p.add(e);
                let cur_p = dst_cur_p.add(lo);
                let du = *cur_p as usize;
                debug_assert!(du < nnz);
                *cur_p = (du + 1) as u32;
                *dst_col_p.add(du) = hi_u;
                *dst_val_p.add(du) = v;
                if POS_MODE == 1 {
                    *dst_pos_p.add(du) = e as u32;
                } else if POS_MODE == 2 {
                    *dst_pos_p.add(e) = du as u32;
                }
            }
            p0 = p1;
        }
    }
    let _ = nnz;
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn transpose_csr_serial(
    nl: usize,
    src_ptr: &[u32],
    src_col: &[u32],
    src_val: &[f64],
    pos_mode: TransposePos,
    precomputed_dst_deg: Option<&[u32]>,
    precomputed_dst_ptr: Option<&[u32]>,
) -> (Vec<u32>, Vec<u32>, Vec<f64>, Option<Vec<u32>>) {
    assert!(src_ptr.len() > nl && (nl == 0 || src_ptr[0] == 0));
    assert!(src_ptr[..=nl].windows(2).all(|w| w[0] <= w[1]));
    let nnz = src_ptr[nl] as usize;
    assert!(src_col.len() >= nnz && src_val.len() >= nnz);
    let (dst_ptr, mut dst_cur) = if let Some(p) = precomputed_dst_ptr {
        assert!(p.len() > nl && (nl == 0 || p[0] == 0) && p[nl] as usize == nnz);
        assert!(p[..=nl].windows(2).all(|w| w[0] <= w[1]));
        (Vec::new(), take_copy_u32_local(&p[..nl]))
    } else {
        let mut owned_deg = Vec::new();
        let dst_deg: &[u32] = match precomputed_dst_deg {
            Some(d) if d.len() == nl => d,
            _ => {
                owned_deg = take_zeroed_u32_local(nl);
                for &c in &src_col[..nnz] {
                    let cu = c as usize;
                    assert!(cu < nl);
                    owned_deg[cu] += 1;
                }
                &owned_deg
            }
        };
        let mut dst_ptr = Vec::with_capacity(nl + 1);
        dst_ptr.push(0u32);
        let mut dst_tot = 0u32;
        for &d in dst_deg {
            dst_tot += d;
            dst_ptr.push(dst_tot);
        }
        if !owned_deg.is_empty() {
            crate::par::recycle_u32(owned_deg);
        }
        assert_eq!(dst_tot as usize, nnz);
        let dst_cur = take_copy_u32_local(&dst_ptr[..nl]);
        (dst_ptr, dst_cur)
    };
    let mut dst_col_u = crate::par::take_u32_uninit(nnz)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz]);
    let mut dst_val_u = crate::par::take_f64_uninit(nnz)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nnz]);
    let mut dst_pos_u = (pos_mode != TransposePos::None).then(|| {
        crate::par::take_u32_uninit(nnz)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz])
    });
    let dst_col_p = dst_col_u.as_mut_ptr().cast::<u32>();
    let dst_val_p = dst_val_u.as_mut_ptr().cast::<f64>();
    let dst_pos_p = dst_pos_u.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast::<u32>());
    let pf_t = nnz >= 65_536;
    match (pos_mode, pf_t) {
        (TransposePos::DstToSrc, true) => scatter_transpose_serial::<1, true>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
        (TransposePos::DstToSrc, false) => scatter_transpose_serial::<1, false>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
        (TransposePos::SrcToDst, true) => scatter_transpose_serial::<2, true>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
        (TransposePos::SrcToDst, false) => scatter_transpose_serial::<2, false>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
        (TransposePos::None, true) => scatter_transpose_serial::<0, true>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
        (TransposePos::None, false) => scatter_transpose_serial::<0, false>(
            nl, nnz, src_ptr, src_col, src_val, &mut dst_cur, dst_col_p, dst_val_p, dst_pos_p,
        ),
    }
    crate::par::recycle_u32(dst_cur);
    // SAFETY: every slot in `0..nnz` was written above (`hi` strictly ascending => sorted `dst_col` rows).
    let dst_pos = dst_pos_u.map(|v| unsafe { crate::par::assume_init(v) });
    (
        dst_ptr,
        unsafe { crate::par::assume_init(dst_col_u) },
        unsafe { crate::par::assume_init(dst_val_u) },
        dst_pos,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn transpose_csr_with_opt_pos(
    nl: usize,
    src_ptr: &[u32],
    src_col: &[u32],
    src_val: &[f64],
    pos_mode: TransposePos,
    precomputed_dst_deg: Option<&[u32]>,
    pool: &Pool,
) -> (Vec<u32>, Vec<u32>, Vec<f64>, Option<Vec<u32>>) {
    let nnz = src_ptr[nl] as usize;
    if nnz >= 32_768 && nl <= 262_144 && pool.threads() > 1 {
        let max_nt = pool.threads().min(if nnz < 100_000 {
            4
        } else if nl < 100_000 || nnz < 300_000 {
            8
        } else {
            12
        });
        let nt_t = max_nt.min(nl.div_ceil(1024).max(1));
        let mut vb = Vec::with_capacity(nt_t + 1);
        vb.push(0usize);
        for t in 1..nt_t {
            let target = (t * nnz) / nt_t;
            vb.push(src_ptr[..nl].partition_point(|&p| (p as usize) < target).min(nl));
        }
        vb.push(nl);
        let n_parts = vb.len() - 1;
        if nl < 131_072 && pool.rayon().is_some_and(|rp| rp.current_num_threads() >= n_parts) {
            assert!(src_ptr.len() > nl && (nl == 0 || src_ptr[0] == 0) && src_col.len() >= nnz && src_val.len() >= nnz);
            assert!(src_ptr[..=nl].windows(2).all(|w| w[0] <= w[1]));
            let pf_t = nl > 131_072;
            let mut dst_degs_u = crate::par::take_u32_uninit_batch(n_parts, nl)
                .unwrap_or_else(|_| (0..n_parts).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
            let dst_deg_ptrs: Vec<SyncMutU32Ptr> = dst_degs_u
                .iter_mut()
                .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                .collect();
            let mut dst_ptr = vec![0u32; nl + 1];
            let dst_ptr_p = SyncMutU32Ptr(dst_ptr.as_mut_ptr());
            let mut dst_col_u = crate::par::take_u32_uninit(nnz)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz]);
            let mut dst_val_u = crate::par::take_f64_uninit(nnz)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nnz]);
            let mut dst_pos_u = (pos_mode != TransposePos::None).then(|| {
                crate::par::take_u32_uninit(nnz)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz])
            });
            let dst_col_p = SyncMutU32Ptr(dst_col_u.as_mut_ptr().cast::<u32>());
            let dst_val_p = SyncMutPtr(dst_val_u.as_mut_ptr().cast::<f64>());
            let dst_pos_p = SyncMutU32Ptr(dst_pos_u.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast::<u32>()));
            let dst_tot_chk = AtomicUsize::new(0);
            let bad_col = AtomicBool::new(false);
            let chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
            let bar = SpinBarrier::new(n_parts);
            let rp = pool.rayon().expect("checked");
            rp.broadcast(|bctx| {
                let t = bctx.index();
                if t < n_parts {
                    let _ = (&dst_deg_ptrs, &dst_ptr_p, &dst_col_p, &dst_val_p, &dst_pos_p);
                    // SAFETY: `t < n_parts`, `dst_deg_ptrs[t]` points to unique `nl`-element zeroed vector,
                    // `src_ptr[..=nl]` is monotonic within `nnz <= src_col.len()`, and `cu < nl` is checked before scatter.
                    unsafe {
                        let dst_d_p = dst_deg_ptrs[t].0;
                        std::ptr::write_bytes(dst_d_p, 0, nl);
                        let sc_p = src_col.as_ptr();
                        let e0 = *src_ptr.get_unchecked(vb[t]) as usize;
                        let e1 = *src_ptr.get_unchecked(vb[t + 1]) as usize;
                        for e in e0..e1 {
                            let cu = *sc_p.add(e) as usize;
                            if cu >= nl {
                                bad_col.store(true, Ordering::Relaxed);
                                break;
                            }
                            #[cfg(target_arch = "x86_64")]
                            if pf_t && e + 4 < e1 {
                                let nc = *sc_p.add(e + 4) as usize;
                                if nc < nl {
                                    std::arch::x86_64::_mm_prefetch(
                                        dst_d_p.add(nc).cast::<i8>(),
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                            }
                            *dst_d_p.add(cu) += 1;
                        }
                    }
                    if n_parts > 1 {
                        bar.wait();
                    }
                    if bad_col.load(Ordering::Relaxed) {
                        return;
                    }
                    // SAFETY: all threads completed `dst_deg_ptrs` Phase 1 counts and verified `cu < nl` before `bar.wait()`; `n_parts <= 12 <= 32`.
                    unsafe {
                        broadcast_prefix_sum_parts(t, n_parts, nl, &dst_deg_ptrs, dst_ptr_p, &chunk_tots, &bar, &dst_tot_chk);
                    }
                    // SAFETY: `dst_deg_ptrs[t]` belongs exclusively to `t`, Phase 2 wrote disjoint cursor slots,
                    // `src_ptr`/`src_col`/`src_val` bounds and `< nl` were verified in Phase 1.
                    unsafe {
                        let dst_cur_p = dst_deg_ptrs[t].0;
                        let sc_p = src_col.as_ptr();
                        let sv_p = src_val.as_ptr();
                        for hi in vb[t]..vb[t + 1] {
                            let hi_u = hi as u32;
                            let p0 = *src_ptr.get_unchecked(hi) as usize;
                            let p1 = *src_ptr.get_unchecked(hi + 1) as usize;
                            for e in p0..p1 {
                                #[cfg(target_arch = "x86_64")]
                                if pf_t && e + 4 < p1 {
                                    std::arch::x86_64::_mm_prefetch(
                                        dst_cur_p.add(*sc_p.add(e + 4) as usize).cast::<i8>(),
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                                let lo = *sc_p.add(e) as usize;
                                let v = *sv_p.add(e);
                                let cp = dst_cur_p.add(lo);
                                let du = *cp as usize;
                                *cp = (du + 1) as u32;
                                *dst_col_p.0.add(du) = hi_u;
                                *dst_val_p.0.add(du) = v;
                                match pos_mode {
                                    TransposePos::DstToSrc => *dst_pos_p.0.add(du) = e as u32,
                                    TransposePos::SrcToDst => *dst_pos_p.0.add(e) = du as u32,
                                    TransposePos::None => {}
                                }
                            }
                        }
                    }
                }
            });
            assert!(!bad_col.load(Ordering::Relaxed), "transpose_csr column index out of bounds");
            debug_assert_eq!(dst_tot_chk.load(Ordering::Relaxed), nnz);
            // SAFETY: every worker `0..n_parts` zeroed all `nl` entries of `dst_degs_u[t]`.
            let dst_degs: Vec<Vec<u32>> = dst_degs_u
                .into_iter()
                .map(|v| unsafe { crate::par::assume_init(v) })
                .collect();
            crate::par::recycle_u32_batch(dst_degs);
            let dst_pos = dst_pos_u.map(|v| unsafe { crate::par::assume_init(v) });
            // SAFETY: every slot in `0..nnz` was written across the `n_parts` disjoint cursor partitions.
            return (
                dst_ptr,
                unsafe { crate::par::assume_init(dst_col_u) },
                unsafe { crate::par::assume_init(dst_val_u) },
                dst_pos,
            );
        }
        let mut dst_degs: Vec<Vec<u32>> = crate::par::par_map_strided(pool, n_parts, |t| {
            let mut d = take_zeroed_u32_local(nl);
            let e0 = src_ptr[vb[t]] as usize;
            let e1 = src_ptr[vb[t + 1]] as usize;
            for &lo in &src_col[e0..e1] {
                d[lo as usize] += 1;
            }
            d
        });
        let (dst_ptr, dst_tot) = prefix_sum_parts(&mut dst_degs, nl, pool);
        debug_assert_eq!(dst_tot as usize, nnz);
        let mut dst_col_u = crate::par::take_u32_uninit(dst_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); dst_tot as usize]);
        let mut dst_val_u = crate::par::take_f64_uninit(dst_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); dst_tot as usize]);
        let mut dst_pos_u = (pos_mode != TransposePos::None).then(|| {
            crate::par::take_u32_uninit(dst_tot as usize)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); dst_tot as usize])
        });
        let dst_col_p = SyncMutU32Ptr(dst_col_u.as_mut_ptr().cast::<u32>());
        let dst_val_p = SyncMutPtr(dst_val_u.as_mut_ptr().cast::<f64>());
        let dst_pos_p = SyncMutU32Ptr(dst_pos_u.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr().cast::<u32>()));
        let dst_ptrs: Vec<SyncMutU32Ptr> = dst_degs.iter_mut().map(|v| SyncMutU32Ptr(v.as_mut_ptr())).collect();
        crate::par::par_for_strided(pool, n_parts, |t| {
            let _ = (&dst_ptrs, &dst_col_p, &dst_val_p, &dst_pos_p);
            // SAFETY: `dst_ptrs[t]` points exclusively to `dst_degs[t]` of length `nl`.
            let dst_cur = unsafe { std::slice::from_raw_parts_mut(dst_ptrs[t].0, nl) };
            for hi in vb[t]..vb[t + 1] {
                let hi_u = hi as u32;
                let p0 = src_ptr[hi] as usize;
                let p1 = src_ptr[hi + 1] as usize;
                for e in p0..p1 {
                    let lo = src_col[e];
                    let v = src_val[e];
                    let du = dst_cur[lo as usize] as usize;
                    dst_cur[lo as usize] = (du + 1) as u32;
                    // SAFETY: task `t` owns disjoint slot ranges within `0..dst_tot`.
                    unsafe {
                        *dst_col_p.0.add(du) = hi_u;
                        *dst_val_p.0.add(du) = v;
                        match pos_mode {
                            TransposePos::DstToSrc => *dst_pos_p.0.add(du) = e as u32,
                            TransposePos::SrcToDst => *dst_pos_p.0.add(e) = du as u32,
                            TransposePos::None => {}
                        }
                    }
                }
            }
        });
        for v in dst_degs {
            crate::par::recycle_u32(v);
        }
        let dst_pos = dst_pos_u.map(|v| unsafe { crate::par::assume_init(v) });
        // SAFETY: every slot in `0..dst_tot` was written across the `n_parts` disjoint cursor partitions.
        return (
            dst_ptr,
            unsafe { crate::par::assume_init(dst_col_u) },
            unsafe { crate::par::assume_init(dst_val_u) },
            dst_pos,
        );
    }
    transpose_csr_serial(nl, src_ptr, src_col, src_val, pos_mode, precomputed_dst_deg, None)
}

#[allow(clippy::too_many_arguments)]
fn build_joint_upper(
    _m: usize,
    small_keep: Vec<u32>,
    large_keep: Vec<u32>,
    s_ss: &[f64],
    s_ls: &[f64],
    u_ptr: Vec<u32>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    diag_l: &[f64],
    precomputed_deg: Option<Vec<u32>>,
    precomputed_l: Option<(Vec<u32>, Vec<u32>)>,
    precomputed_l_pos: Option<Vec<u32>>,
    try_peel: bool,
    allow_ic0: bool,
    pool: &Pool,
) -> EisenstatSsor {
    let nl = large_keep.len();
    let ks = small_keep.len();
    debug_assert_eq!(u_ptr.len(), nl + 1);
    debug_assert_eq!(diag_l.len(), nl);
    debug_assert!(
        precomputed_deg.is_none()
            || u_ptr
                .windows(2)
                .enumerate()
                .all(|(r, w)| u_col[w[0] as usize..w[1] as usize].iter().all(|&c| (c as usize) > r))
    );

    let can_peel = try_peel
        && nl >= 2048
        && ks <= 64
        && diag_l.iter().all(|&d| d > 0.0 && d.is_finite())
        && (0..ks).all(|a| s_ss[a * ks + a] >= 0.0 && s_ss[a * ks + a].is_finite());

    if can_peel {
        let deg = match precomputed_deg {
            Some(d) if d.len() == nl => d,
            _ => {
                let mut d = vec![0u32; nl];
                if let Some((ref lp, _)) = precomputed_l {
                    for v in 0..nl {
                        d[v] = (u_ptr[v + 1] - u_ptr[v]) + (lp[v + 1] - lp[v]);
                    }
                } else {
                    for j in 0..nl {
                        let p0 = u_ptr[j] as usize;
                        let p1 = u_ptr[j + 1] as usize;
                        d[j] += (p1 - p0) as u32;
                        for &c in &u_col[p0..p1] {
                            d[c as usize] += 1;
                        }
                    }
                }
                d
            }
        };
        let deg1_cnt = deg.iter().filter(|&&d| d == 1).count();
        if deg1_cnt >= nl / 20 {
            return peel_2core_and_build(
                small_keep,
                large_keep,
                s_ss,
                s_ls,
                u_ptr,
                u_col,
                u_val,
                diag_l,
                deg,
                precomputed_l,
                precomputed_l_pos,
                pool,
            );
        }
        if let Some(lpos) = precomputed_l_pos {
            crate::par::recycle_u32(lpos);
        }
        let mut inv_sqrt_d_u = crate::par::take_f64_uninit(nl + ks)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f64); nl + ks]);
        for j in 0..nl {
            inv_sqrt_d_u[j].write(1.0 / diag_l[j].sqrt());
        }
        for a in 0..ks {
            let d = s_ss[a * ks + a];
            inv_sqrt_d_u[nl + a].write(if d > 0.0 { 1.0 / d.sqrt() } else { 0.0 });
        }
        // SAFETY: every slot `0..nl + ks` written above.
        let inv_sqrt_d = unsafe { crate::par::assume_init(inv_sqrt_d_u) };
        let es = build_colored_with_perm(small_keep, large_keep, s_ss, s_ls, &u_ptr, &u_col, &u_val, inv_sqrt_d, Some(deg), precomputed_l, false, pool).0;
        crate::par::recycle_u32(u_ptr);
        crate::par::recycle_u32(u_col);
        crate::par::recycle_f64(u_val);
        return es;
    }

    if let Some(lpos) = precomputed_l_pos {
        crate::par::recycle_u32(lpos);
    }
    let mut inv_sqrt_d_u = crate::par::take_f64_uninit(nl + ks)
        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f64); nl + ks]);
    for j in 0..nl {
        let d = diag_l[j];
        inv_sqrt_d_u[j].write(if d > 0.0 && d.is_finite() { 1.0 / d.sqrt() } else { 0.0 });
    }
    for a in 0..ks {
        let d = s_ss[a * ks + a];
        inv_sqrt_d_u[nl + a].write(if d > 0.0 && d.is_finite() { 1.0 / d.sqrt() } else { 0.0 });
    }
    // SAFETY: every slot `0..nl + ks` written above.
    let inv_sqrt_d = unsafe { crate::par::assume_init(inv_sqrt_d_u) };
    let es = build_colored_with_perm(small_keep, large_keep, s_ss, s_ls, &u_ptr, &u_col, &u_val, inv_sqrt_d, precomputed_deg, precomputed_l, allow_ic0, pool).0;
    crate::par::recycle_u32(u_ptr);
    crate::par::recycle_u32(u_col);
    crate::par::recycle_f64(u_val);
    es
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl")]
#[inline]
unsafe fn peel_rank1_avx512_ks10(l_uv: f64, inv_d: f64, su: *const f64, sv: *mut f64, s_ss: *mut f64) {
    use std::arch::x86_64::*;
    // No FMA here so `- *` stays bitwise-identical to scalar IEEE-754.
    // SAFETY: caller guarantees `u != v`, `0..10` readable on `su`/`sv`, and `0..100` writable on `s_ss`.
    unsafe {
        let su0 = _mm512_loadu_pd(su);
        let su1 = _mm_loadu_pd(su.add(8));
        let luv_z = _mm512_set1_pd(l_uv);
        let luv_x = _mm512_castpd512_pd128(luv_z);
        _mm512_storeu_pd(sv, _mm512_sub_pd(_mm512_loadu_pd(sv), _mm512_mul_pd(luv_z, su0)));
        _mm_storeu_pd(sv.add(8), _mm_sub_pd(_mm_loadu_pd(sv.add(8)), _mm_mul_pd(luv_x, su1)));
        for a in 0..8usize {
            let sua = *su.add(a);
            if sua != 0.0 {
                let fv = _mm512_set1_pd(inv_d * sua);
                let mask = ((1u16 << (a + 1)) - 1) as u8;
                let row = s_ss.add(a * 10);
                let cur = _mm512_maskz_loadu_pd(mask, row);
                let sub = _mm512_mul_pd(fv, su0);
                _mm512_mask_storeu_pd(row, mask, _mm512_sub_pd(cur, sub));
            }
        }
        for a in 8..10usize {
            let sua = *su.add(a);
            if sua != 0.0 {
                let factor = inv_d * sua;
                let fv_z = _mm512_set1_pd(factor);
                let row = s_ss.add(a * 10);
                _mm512_storeu_pd(row, _mm512_sub_pd(_mm512_loadu_pd(row), _mm512_mul_pd(fv_z, su0)));
                if a == 8 {
                    *row.add(8) -= factor * *su.add(8);
                } else {
                    let fv_x = _mm512_castpd512_pd128(fv_z);
                    _mm_storeu_pd(row.add(8), _mm_sub_pd(_mm_loadu_pd(row.add(8)), _mm_mul_pd(fv_x, su1)));
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn peel_rank1_avx2(ks: usize, l_uv: f64, inv_d: f64, su: *const f64, sv: *mut f64, s_ss: *mut f64) {
    use std::arch::x86_64::*;
    // No FMA here so `- *` stays bitwise-identical to scalar IEEE-754.
    // SAFETY: caller guarantees `u != v`, `0..ks` readable on `su`/`sv`, and `0..ks*ks` writable on `s_ss`.
    unsafe {
        let luv_v = _mm256_set1_pd(l_uv);
        let mut a = 0usize;
        while a + 4 <= ks {
            let subv = _mm256_mul_pd(luv_v, _mm256_loadu_pd(su.add(a)));
            _mm256_storeu_pd(sv.add(a), _mm256_sub_pd(_mm256_loadu_pd(sv.add(a)), subv));
            a += 4;
        }
        while a < ks {
            *sv.add(a) -= l_uv * *su.add(a);
            a += 1;
        }
        for a in 0..ks {
            let sua = *su.add(a);
            if sua != 0.0 {
                let factor = inv_d * sua;
                let fv = _mm256_set1_pd(factor);
                let row = s_ss.add(a * ks);
                let mut b = 0usize;
                while b + 4 <= a + 1 {
                    let subv = _mm256_mul_pd(fv, _mm256_loadu_pd(su.add(b)));
                    _mm256_storeu_pd(row.add(b), _mm256_sub_pd(_mm256_loadu_pd(row.add(b)), subv));
                    b += 4;
                }
                while b <= a {
                    *row.add(b) -= factor * *su.add(b);
                    b += 1;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn peel_2core_and_build(
    small_keep: Vec<u32>,
    large_keep: Vec<u32>,
    s_ss: &[f64],
    s_ls: &[f64],
    u_ptr: Vec<u32>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    diag_l: &[f64],
    deg: Vec<u32>,
    precomputed_l: Option<(Vec<u32>, Vec<u32>)>,
    precomputed_l_pos: Option<Vec<u32>>,
    pool: &Pool,
) -> EisenstatSsor {
    let nl = large_keep.len();
    let ks = small_keep.len();
    let (l_ptr, l_col, l_pos_opt) = match precomputed_l {
        Some((lp, lc)) => (lp, lc, precomputed_l_pos),
        None => {
            if let Some(p) = precomputed_l_pos {
                crate::par::recycle_u32(p);
            }
            let (deg_b, lp, lc, lpos) = if pool.threads() > 1 && u_col.len() >= 32_768 {
                build_upper_adj_with_pos_par(&u_ptr, &u_col, pool)
            } else {
                build_upper_adj_with_pos(&u_ptr, &u_col)
            };
            crate::par::recycle_u32(deg_b);
            (lp, lc, Some(lpos))
        }
    };

    let mut diag_u = crate::par::take_f64_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl]);
    if pool.threads() > 1 && nl >= 262_144 {
        crate::par::par_copy_uninit(&mut diag_u, diag_l, pool);
    } else {
        // SAFETY: `diag_u` and `diag_l` are disjoint slices of length `nl`.
        unsafe { std::ptr::copy_nonoverlapping(diag_l.as_ptr(), diag_u.as_mut_ptr().cast::<f64>(), nl) };
    }
    // SAFETY: every slot of `0..nl` was written above.
    let mut diag = unsafe { crate::par::assume_init(diag_u) };

    let mut s_ls_work = if ks > 0 {
        let mut sl_u = crate::par::take_f64_uninit(nl * ks).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl * ks]);
        if pool.threads() > 1 && nl * ks >= 65_536 {
            crate::par::par_copy_uninit(&mut sl_u, s_ls, pool);
        } else {
            // SAFETY: `sl_u` and `s_ls` are disjoint slices of length `nl * ks`.
            unsafe { std::ptr::copy_nonoverlapping(s_ls.as_ptr(), sl_u.as_mut_ptr().cast::<f64>(), nl * ks) };
        }
        // SAFETY: every slot of `0..nl * ks` was written above.
        unsafe { crate::par::assume_init(sl_u) }
    } else {
        Vec::new()
    };
    let mut s_ss_work = s_ss.to_vec();
    let mut cur_deg = deg;
    let mut peeled_u = crate::par::take_u8_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u8); nl]);
    // SAFETY: all-zero bytes represent `0u8`.
    unsafe { crate::par::par_zero_uninit(&mut peeled_u, 524_287, pool) };
    // SAFETY: every slot of `0..nl` was written to 0 above.
    let mut peeled: Vec<u8> = unsafe { crate::par::assume_init(peeled_u) };
    let mut queue: Vec<u32> = Vec::with_capacity(nl);
    for u in 0..nl {
        if cur_deg[u] == 1 {
            queue.push(u as u32);
        }
    }
    let mut ss_thresh_arr = [0.0f64; 16];
    let mut ss_thresh_vec = Vec::new();
    let ss_thresh: &[f64] = if ks <= 16 {
        for a in 0..ks {
            let b = s_ss[a * ks + a];
            ss_thresh_arr[a] = if b > 0.0 { 1e-10 * b } else { -1.0 };
        }
        &ss_thresh_arr[..ks]
    } else {
        ss_thresh_vec.reserve_exact(ks);
        for a in 0..ks {
            let b = s_ss[a * ks + a];
            ss_thresh_vec.push(if b > 0.0 { 1e-10 * b } else { -1.0 });
        }
        &ss_thresh_vec
    };
    let mut raw_steps: Vec<(usize, usize, f64, f64, f64)> = Vec::with_capacity(nl / 3);
    let mut peel_s_ls: Vec<f64> = Vec::with_capacity(if ks > 0 { (nl / 3) * ks } else { 0 });
    let mut q_head = 0usize;
    while q_head < queue.len() {
        let u_u32 = queue[q_head];
        q_head += 1;
        let u = u_u32 as usize;
        if peeled[u] != 0 || cur_deg[u] != 1 {
            continue;
        }
        let mut found: Option<(usize, f64)> = None;
        let lp0 = l_ptr[u] as usize;
        let lp1 = l_ptr[u + 1] as usize;
        if let Some(ref lpos) = l_pos_opt {
            for e in lp0..lp1 {
                let nu = l_col[e] as usize;
                if peeled[nu] == 0 {
                    found = Some((nu, u_val[lpos[e] as usize]));
                    break;
                }
            }
        } else {
            for &nb in &l_col[lp0..lp1] {
                let nu = nb as usize;
                if peeled[nu] == 0 {
                    let p0 = u_ptr[nu] as usize;
                    let p1 = u_ptr[nu + 1] as usize;
                    let val = u_col[p0..p1]
                        .iter()
                        .zip(&u_val[p0..p1])
                        .find(|&(&c, _)| c == u_u32)
                        .map(|(_, &v)| v)
                        .expect("symmetric upper entry for lower edge");
                    found = Some((nu, val));
                    break;
                }
            }
        }
        if found.is_none() {
            for (&nb, &val) in u_col[u_ptr[u] as usize..u_ptr[u + 1] as usize]
                .iter()
                .zip(&u_val[u_ptr[u] as usize..u_ptr[u + 1] as usize])
            {
                let nu = nb as usize;
                if peeled[nu] == 0 {
                    found = Some((nu, val));
                    break;
                }
            }
        }
        let Some((v, a_uv)) = found else {
            continue;
        };
        let d_u = diag[u];
        if !(d_u > 0.0 && d_u.is_finite()) {
            continue;
        }
        let inv_d = 1.0 / d_u;
        let l_uv = a_uv * inv_d;
        let d_v_new = diag[v] - a_uv * l_uv;
        if !(d_v_new > 1e-10 * diag_l[v] && d_v_new.is_finite()) {
            continue;
        }
        if ks > 0 {
            let su = &s_ls_work[u * ks..(u + 1) * ks];
            let mut ss_ok = true;
            for a in 0..ks {
                let th = ss_thresh[a];
                if th >= 0.0 {
                    let new_d = s_ss_work[a * ks + a] - su[a] * su[a] * inv_d;
                    if !(new_d > th && new_d.is_finite()) {
                        ss_ok = false;
                        break;
                    }
                }
            }
            if !ss_ok {
                continue;
            }
        }
        peeled[u] = 1;
        cur_deg[u] = 0;
        diag[v] = d_v_new;
        if ks > 0 {
            let su_off = u * ks;
            let sv_off = v * ks;
            peel_s_ls.extend_from_slice(&s_ls_work[su_off..su_off + ks]);
            #[cfg(target_arch = "x86_64")]
            if ks == 10 && crate::par::has_avx512() {
                // SAFETY: `u != v`, disjoint 10-element slices in `s_ls_work`, `10*10` in `s_ss_work`, AVX-512F+DQ+VL verified.
                unsafe {
                    peel_rank1_avx512_ks10(l_uv, inv_d, s_ls_work.as_ptr().add(su_off), s_ls_work.as_mut_ptr().add(sv_off), s_ss_work.as_mut_ptr());
                }
            } else if ks >= 4 && ks <= 16 && crate::par::has_avx2_fma() {
                // SAFETY: `u != v`, disjoint `ks`-element slices in `s_ls_work`, `ks*ks` in `s_ss_work`.
                unsafe {
                    peel_rank1_avx2(ks, l_uv, inv_d, s_ls_work.as_ptr().add(su_off), s_ls_work.as_mut_ptr().add(sv_off), s_ss_work.as_mut_ptr());
                }
            } else {
                for a in 0..ks {
                    let sua = s_ls_work[su_off + a];
                    s_ls_work[sv_off + a] -= l_uv * sua;
                    if sua != 0.0 {
                        let factor = inv_d * sua;
                        for b in 0..=a {
                            s_ss_work[a * ks + b] -= factor * s_ls_work[su_off + b];
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for a in 0..ks {
                let sua = s_ls_work[su_off + a];
                s_ls_work[sv_off + a] -= l_uv * sua;
                if sua != 0.0 {
                    let factor = inv_d * sua;
                    for b in 0..=a {
                        s_ss_work[a * ks + b] -= factor * s_ls_work[su_off + b];
                    }
                }
            }
        }
        raw_steps.push((u, v, inv_d, a_uv, l_uv));
        cur_deg[v] -= 1;
        if cur_deg[v] == 1 {
            queue.push(v as u32);
        }
    }

    if raw_steps.is_empty() {
        if let Some(lpos) = l_pos_opt {
            crate::par::recycle_u32(lpos);
        }
        crate::par::recycle_u8(peeled);
        crate::par::recycle_f64(diag);
        if !s_ls_work.is_empty() {
            crate::par::recycle_f64(s_ls_work);
        }
        let mut inv_sqrt_d = vec![0.0f64; nl + ks];
        for j in 0..nl {
            inv_sqrt_d[j] = 1.0 / diag_l[j].sqrt();
        }
        for a in 0..ks {
            let d = s_ss[a * ks + a];
            if d > 0.0 {
                inv_sqrt_d[nl + a] = 1.0 / d.sqrt();
            }
        }
        let es = build_colored_with_perm(small_keep, large_keep, s_ss, s_ls, &u_ptr, &u_col, &u_val, inv_sqrt_d, Some(cur_deg), Some((l_ptr, l_col)), false, pool).0;
        crate::par::recycle_u32(u_ptr);
        crate::par::recycle_u32(u_col);
        crate::par::recycle_f64(u_val);
        return es;
    }

    for a in 0..ks {
        for b in (a + 1)..ks {
            s_ss_work[a * ks + b] = s_ss_work[b * ks + a];
        }
    }
    if let Some(lpos) = l_pos_opt {
        crate::par::recycle_u32(lpos);
    }
    crate::par::recycle_u32(l_ptr);
    crate::par::recycle_u32(l_col);
    let p_len = raw_steps.len();
    let mut peel_idx = vec![u32::MAX; nl];
    for (k, &(u, _, _, _, _)) in raw_steps.iter().enumerate() {
        peel_idx[u] = k as u32;
    }
    let nl_core = nl - p_len;

    let (core_id, core_large_keep, core_s_ls, core_deg, core_inv_sqrt_d, core_u_ptr, core_u_col, core_u_val) =
        if pool.threads() > 1 && (nl >= 8_192 || u_col.len() >= 32_768) && nl_core > 0 {
        let nt_c = pool.threads().min(8).min(nl / 2048).max(2);
        let vb_c: Vec<usize> = (0..=nt_c).map(|t| (t * nl) / nt_c).collect();
        let chunk_cnts: Vec<usize> =
            crate::par::par_map_strided(pool, nt_c, |t| (vb_c[t]..vb_c[t + 1]).filter(|&old| peeled[old] == 0).count());
        let mut cid_base = Vec::with_capacity(nt_c + 1);
        let mut cur_cid = 0usize;
        for &cnt in &chunk_cnts {
            cid_base.push(cur_cid);
            cur_cid += cnt;
        }
        cid_base.push(cur_cid);
        debug_assert_eq!(cur_cid, nl_core);

        let mut core_id_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(u32::MAX); nl]);
        let mut core_lk_u = crate::par::take_u32_uninit(nl_core).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); nl_core]);
        let mut core_deg_u = crate::par::take_u32_uninit(nl_core).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); nl_core]);
        let mut core_udeg_u = crate::par::take_u32_uninit(nl_core).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); nl_core]);
        let mut core_isd_u = crate::par::take_f64_uninit(nl_core + ks).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl_core + ks]);
        let mut core_sls_u = if ks > 0 {
            crate::par::take_f64_uninit(nl_core * ks).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl_core * ks])
        } else {
            Vec::new()
        };
        let cid_p = SyncMutU32Ptr(core_id_u.as_mut_ptr().cast::<u32>());
        let lk_p = SyncMutU32Ptr(core_lk_u.as_mut_ptr().cast::<u32>());
        let cd_p = SyncMutU32Ptr(core_deg_u.as_mut_ptr().cast::<u32>());
        let ud_p = SyncMutU32Ptr(core_udeg_u.as_mut_ptr().cast::<u32>());
        let isd_p = SyncMutPtr(core_isd_u.as_mut_ptr().cast::<f64>());
        let csls_p = SyncMutPtr(core_sls_u.as_mut_ptr().cast::<f64>());
        crate::par::par_for_strided(pool, nt_c, |t| {
            let _ = (&cid_p, &lk_p, &cd_p, &ud_p, &isd_p, &csls_p);
            let mut cid = cid_base[t];
            for old in vb_c[t]..vb_c[t + 1] {
                if peeled[old] != 0 {
                    // SAFETY: disjoint `old` index inside `0..nl`.
                    unsafe { *cid_p.0.add(old) = u32::MAX };
                    continue;
                }
                let p0 = u_ptr[old] as usize;
                let p1 = u_ptr[old + 1] as usize;
                let mut u_cnt = 0u32;
                for &c in &u_col[p0..p1] {
                    if peeled[c as usize] == 0 {
                        u_cnt += 1;
                    }
                }
                // SAFETY: `cid` uniquely belongs to `[cid_base[t]..cid_base[t+1])`.
                unsafe {
                    *cid_p.0.add(old) = cid as u32;
                    *lk_p.0.add(cid) = large_keep[old];
                    *isd_p.0.add(cid) = 1.0 / diag[old].sqrt();
                    *cd_p.0.add(cid) = cur_deg[old];
                    *ud_p.0.add(cid) = u_cnt;
                    if ks > 0 {
                        std::ptr::copy_nonoverlapping(s_ls_work.as_ptr().add(old * ks), csls_p.0.add(cid * ks), ks);
                    }
                }
                cid += 1;
            }
            debug_assert_eq!(cid, cid_base[t + 1]);
        });
        for a in 0..ks {
            let d = s_ss_work[a * ks + a];
            core_isd_u[nl_core + a].write(if d > 0.0 && d.is_finite() { 1.0 / d.sqrt() } else { 0.0 });
        }
        crate::par::recycle_f64(diag);
        if !s_ls_work.is_empty() {
            crate::par::recycle_f64(s_ls_work);
        }
        // SAFETY: all slices of `0..nl` and `0..nl_core` were written above.
        let core_id = unsafe { crate::par::assume_init(core_id_u) };
        let core_large_keep = unsafe { crate::par::assume_init(core_lk_u) };
        let core_deg = unsafe { crate::par::assume_init(core_deg_u) };
        let core_u_deg = unsafe { crate::par::assume_init(core_udeg_u) };
        let core_inv_sqrt_d = unsafe { crate::par::assume_init(core_isd_u) };
        let core_s_ls = if ks > 0 { unsafe { crate::par::assume_init(core_sls_u) } } else { Vec::new() };

        let mut core_u_ptr_u = crate::par::take_u32_uninit(nl_core + 1).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); nl_core + 1]);
        core_u_ptr_u[0].write(0);
        let mut tot_cu = 0u32;
        for i in 0..nl_core {
            tot_cu += core_u_deg[i];
            core_u_ptr_u[i + 1].write(tot_cu);
        }
        crate::par::recycle_u32(core_u_deg);
        // SAFETY: all `0..=nl_core` slots written above.
        let core_u_ptr = unsafe { crate::par::assume_init(core_u_ptr_u) };

        let mut core_u_col_u = crate::par::take_u32_uninit(tot_cu as usize).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); tot_cu as usize]);
        let mut core_u_val_u = crate::par::take_f64_uninit(tot_cu as usize).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); tot_cu as usize]);
        let cuc_p = SyncMutU32Ptr(core_u_col_u.as_mut_ptr().cast::<u32>());
        let cuv_p = SyncMutPtr(core_u_val_u.as_mut_ptr().cast::<f64>());
        crate::par::par_for_strided(pool, nt_c, |t| {
            let _ = (&cuc_p, &cuv_p);
            for old in vb_c[t]..vb_c[t + 1] {
                if peeled[old] != 0 {
                    continue;
                }
                let ci = core_id[old] as usize;
                let mut pos = core_u_ptr[ci] as usize;
                let p0 = u_ptr[old] as usize;
                let p1 = u_ptr[old + 1] as usize;
                for (&c, &v) in u_col[p0..p1].iter().zip(&u_val[p0..p1]) {
                    let cu = c as usize;
                    if peeled[cu] == 0 {
                        // SAFETY: `pos` stays inside `[core_u_ptr[ci]..core_u_ptr[ci + 1])`.
                        unsafe {
                            *cuc_p.0.add(pos) = core_id[cu];
                            *cuv_p.0.add(pos) = v;
                        }
                        pos += 1;
                    }
                }
                debug_assert_eq!(pos, core_u_ptr[ci + 1] as usize);
            }
        });
        // SAFETY: all `0..tot_cu` slots written above.
        (
            core_id,
            core_large_keep,
            core_s_ls,
            core_deg,
            core_inv_sqrt_d,
            core_u_ptr,
            unsafe { crate::par::assume_init(core_u_col_u) },
            unsafe { crate::par::assume_init(core_u_val_u) },
        )
    } else {
        let mut core_id = vec![u32::MAX; nl];
        let mut core_large_keep = Vec::with_capacity(nl_core);
        let mut core_s_ls = if ks > 0 { Vec::with_capacity(nl_core * ks) } else { Vec::new() };
        let mut core_deg = Vec::with_capacity(nl_core);
        let mut core_inv_sqrt_d = vec![0.0f64; nl_core + ks];
        let mut est_u = 0usize;
        for old in 0..nl {
            if peeled[old] == 0 {
                let cid = core_large_keep.len();
                core_id[old] = cid as u32;
                core_large_keep.push(large_keep[old]);
                core_inv_sqrt_d[cid] = 1.0 / diag[old].sqrt();
                core_deg.push(cur_deg[old]);
                est_u += (u_ptr[old + 1] - u_ptr[old]) as usize;
                if ks > 0 {
                    core_s_ls.extend_from_slice(&s_ls_work[old * ks..(old + 1) * ks]);
                }
            }
        }
        for a in 0..ks {
            let d = s_ss_work[a * ks + a];
            if d > 0.0 && d.is_finite() {
                core_inv_sqrt_d[nl_core + a] = 1.0 / d.sqrt();
            }
        }
        crate::par::recycle_f64(diag);
        if !s_ls_work.is_empty() {
            crate::par::recycle_f64(s_ls_work);
        }
        let mut core_u_ptr = Vec::with_capacity(nl_core + 1);
        core_u_ptr.push(0u32);
        let mut core_u_col = Vec::with_capacity(est_u);
        let mut core_u_val = Vec::with_capacity(est_u);
        for old in 0..nl {
            if peeled[old] != 0 {
                continue;
            }
            let p0 = u_ptr[old] as usize;
            let p1 = u_ptr[old + 1] as usize;
            for (&c, &v) in u_col[p0..p1].iter().zip(&u_val[p0..p1]) {
                let cu = c as usize;
                if peeled[cu] == 0 {
                    core_u_col.push(core_id[cu]);
                    core_u_val.push(v);
                }
            }
            core_u_ptr.push(core_u_col.len() as u32);
        }
        (core_id, core_large_keep, core_s_ls, core_deg, core_inv_sqrt_d, core_u_ptr, core_u_col, core_u_val)
    };
    crate::par::recycle_u8(peeled);
    crate::par::recycle_u32(cur_deg);
    crate::par::recycle_u32(u_ptr);
    crate::par::recycle_u32(u_col);
    crate::par::recycle_f64(u_val);

    let need_core_l = !(pool.threads() > 1 && core_u_col.len() >= 65_536 && nl_core <= 262_144);
    let core_l_opt = if need_core_l {
        let mut core_l_ptr_u = crate::par::take_u32_uninit(nl_core + 1).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0); nl_core + 1]);
        core_l_ptr_u[0].write(0);
        let mut cl_tot = 0u32;
        for i in 0..nl_core {
            cl_tot += core_deg[i] - (core_u_ptr[i + 1] - core_u_ptr[i]);
            core_l_ptr_u[i + 1].write(cl_tot);
        }
        assert_eq!(cl_tot as usize, core_u_col.len());
        // SAFETY: all `0..=nl_core` slots written above.
        let core_l_ptr = unsafe { crate::par::assume_init(core_l_ptr_u) };
        let mut core_l_cur = core_l_ptr[..nl_core].to_vec();
        let mut core_l_col_u = crate::par::take_u32_uninit(cl_tot as usize).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); cl_tot as usize]);
        for i in 0..nl_core {
            let p0 = core_u_ptr[i] as usize;
            let p1 = core_u_ptr[i + 1] as usize;
            for &c in &core_u_col[p0..p1] {
                let cu = c as usize;
                let pos = core_l_cur[cu] as usize;
                core_l_cur[cu] += 1;
                core_l_col_u[pos].write(i as u32);
            }
        }
        // SAFETY: every slot `0..cl_tot` was written above.
        let core_l_col = unsafe { crate::par::assume_init(core_l_col_u) };
        Some((core_l_ptr, core_l_col))
    } else {
        None
    };

    let (mut es, inv_perm) = build_colored_with_perm(
        small_keep,
        core_large_keep,
        &s_ss_work,
        &core_s_ls,
        &core_u_ptr,
        &core_u_col,
        &core_u_val,
        core_inv_sqrt_d,
        Some(core_deg),
        core_l_opt,
        false,
        pool,
    );
    if !core_s_ls.is_empty() {
        crate::par::recycle_f64(core_s_ls);
    }
    crate::par::recycle_u32(core_u_ptr);
    crate::par::recycle_u32(core_u_col);
    crate::par::recycle_f64(core_u_val);

    let mut peel_steps = Vec::with_capacity(p_len);
    for (k, &(u_raw, v_raw, inv_d, a_uv, l_uv)) in raw_steps.iter().enumerate() {
        let u_global = large_keep[u_raw];
        let v_slot = if peel_idx[v_raw] != u32::MAX {
            let pv = peel_idx[v_raw];
            debug_assert!((pv as usize) > k);
            pv
        } else {
            let cid = core_id[v_raw] as usize;
            (p_len + inv_perm[cid] as usize) as u32
        };
        peel_steps.push(PeelStep { u_global, v_slot, inv_d, a_uv, l_uv });
    }
    crate::par::recycle_u32(large_keep);
    crate::par::recycle_u32(core_id);
    crate::par::recycle_u32(peel_idx);
    crate::par::recycle_u32(inv_perm);
    es.peel_steps = peel_steps;
    es.peel_s_ls = peel_s_ls;
    es
}

#[allow(clippy::too_many_arguments)]
fn build_colored_with_perm(
    small_keep: Vec<u32>,
    raw_large_keep: Vec<u32>,
    s_ss: &[f64],
    raw_s_ls: &[f64],
    raw_u_ptr: &[u32],
    raw_u_col: &[u32],
    raw_u_val: &[f64],
    raw_inv_sqrt_d: Vec<f64>,
    precomputed_deg: Option<Vec<u32>>,
    precomputed_l: Option<(Vec<u32>, Vec<u32>)>,
    allow_ic0: bool,
    pool: &Pool,
) -> (EisenstatSsor, Vec<u32>) {
    let nl = raw_large_keep.len();
    let ks = small_keep.len();
    let mut l_ss_bar = vec![0.0f64; ks * ks];
    for a in 0..ks {
        let da = raw_inv_sqrt_d[nl + a];
        for b in 0..a {
            l_ss_bar[a * ks + b] = s_ss[a * ks + b] * da * raw_inv_sqrt_d[nl + b];
        }
    }
    if nl == 0 {
        if let Some((lp, lc)) = precomputed_l {
            crate::par::recycle_u32(lp);
            crate::par::recycle_u32(lc);
        }
        crate::par::recycle_u32(raw_large_keep);
        return (
            EisenstatSsor {
                peel_steps: Vec::new(),
                peel_s_ls: Vec::new(),
                small_keep,
                large_keep: Vec::new(),
                stages: Vec::new(),
                sub_bounds: vec![0],
                u_ptr: vec![0],
                u_col: Vec::new(),
                u_val: Vec::new(),
                l_ptr: vec![0],
                l_col: Vec::new(),
                l_val: Vec::new(),
                l_split: Vec::new(),
                pre_bounds: Vec::new(),
                s_ls_bar: Vec::new(),
                ks_pad: 0,
                l_ss_bar,
                inv_sqrt_d: raw_inv_sqrt_d,
                c_mid: Vec::new(),
                ic0: None,
            },
            Vec::new(),
        );
    }

    // Deterministic smallest-degree-first (SDF) greedy graph coloring via a transient earlier-neighbor DAG
    // (or directly via `(raw_l_ptr, raw_l_col)` when precomputed).
    let mut color_u = crate::par::take_u8_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(255u8); nl]);
    crate::par::par_fill_uninit(&mut color_u, 255u8, 524_287, pool);
    // SAFETY: every slot of `0..nl` was written to 255 above.
    let mut color: Vec<u8> = unsafe { crate::par::assume_init(color_u) };
    let mut hi_color: Vec<u32> = Vec::new();
    let mut hi_used = Vec::<u32>::new();
    #[inline(always)]
    fn get_color(color: &[u8], hi_color: &[u32], v: usize) -> u32 {
        let c = color[v];
        if c < 254 {
            u32::from(c)
        } else if c == 255 {
            u32::MAX
        } else {
            hi_color[v]
        }
    }
    #[inline(never)]
    fn pick_high_color(hi_used: &mut Vec<u32>, tag: u32, nbs: impl Iterator<Item = u32>) -> u32 {
        for c in nbs {
            if c != u32::MAX && c >= 64 {
                let hi = (c - 64) as usize;
                if hi >= hi_used.len() {
                    hi_used.resize(hi + 1, 0);
                }
                hi_used[hi] = tag;
            }
        }
        let mut k = 0usize;
        while k < hi_used.len() && hi_used[k] == tag {
            k += 1;
        }
        64 + k as u32
    }
    let all_pos_d = raw_inv_sqrt_d[..nl].iter().all(|&d| d > 0.0);
    let make_vb = |thresh: usize| -> Option<Vec<usize>> {
        if raw_u_col.len() < thresh || nl > 262_144 || pool.threads() <= 1 {
            return None;
        }
        let max_nt = pool.threads().min(if raw_u_col.len() < 100_000 {
            4
        } else if raw_u_col.len() < 150_000 {
            8
        } else {
            12
        });
        let nt_b = max_nt.min(nl.div_ceil(1024).max(1));
        let total_e = raw_u_col.len();
        let mut vb = Vec::with_capacity(nt_b + 1);
        vb.push(0usize);
        for t in 1..nt_b {
            let target = (t * total_e) / nt_b;
            vb.push(raw_u_ptr[..nl].partition_point(|&p| (p as usize) < target).min(nl));
        }
        vb.push(nl);
        Some(vb)
    };
    let par_dag_vb = make_vb(65_536);
    let par_vb = make_vb(32_768);

    let mut precomputed_l = precomputed_l;
    let mut max_c = 0u32;
    let order = {
        let order_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
        let mut raw_l_opt: Option<(Vec<u32>, Vec<u32>)> = None;
        let (deg, n_edges) = if all_pos_d && precomputed_deg.as_ref().is_some_and(|d| d.len() == nl) {
            if let Some(pl) = precomputed_l.take() {
                if pl.0.len() == nl + 1 {
                    raw_l_opt = Some(pl);
                } else {
                    crate::par::recycle_u32(pl.0);
                    crate::par::recycle_u32(pl.1);
                }
            }
            (precomputed_deg.expect("checked"), raw_u_col.len())
        } else if all_pos_d && precomputed_l.as_ref().is_some_and(|(lp, _)| lp.len() == nl + 1) {
            let (lp, lc) = precomputed_l.take().expect("checked");
            let mut deg_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
            for v in 0..nl {
                deg_u[v].write((raw_u_ptr[v + 1] - raw_u_ptr[v]) + (lp[v + 1] - lp[v]));
            }
            raw_l_opt = Some((lp, lc));
            // SAFETY: every slot `0..nl` written above.
            (unsafe { crate::par::assume_init(deg_u) }, raw_u_col.len())
        } else if all_pos_d
            && precomputed_l.is_none()
            && par_dag_vb.as_ref().is_some_and(|vb| {
                nl < 131_072 && pool.rayon().is_some_and(|rp| rp.current_num_threads() >= vb.len() - 1)
            })
        {
            let vb = par_dag_vb.as_ref().expect("checked");
            let nt_b = vb.len() - 1;
            let m_u = raw_u_col.len();
            assert!(raw_u_ptr.len() > nl && raw_u_ptr[nl] as usize <= m_u);
            assert!(raw_u_ptr[..=nl].windows(2).all(|w| w[0] <= w[1]));
            let pf_b = nl > 131_072;
            let mut deg_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
            let mut l_degs_u = crate::par::take_u32_uninit_batch(nt_b, nl)
                .unwrap_or_else(|_| (0..nt_b).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
            let l_deg_ptrs: Vec<SyncMutU32Ptr> = l_degs_u
                .iter_mut()
                .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                .collect();
            let mut raw_l_ptr = vec![0u32; nl + 1];
            let mut raw_l_col_u = crate::par::take_u32_uninit(raw_u_col.len())
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); raw_u_col.len()]);
            let deg_p = SyncMutU32Ptr(deg_u.as_mut_ptr().cast::<u32>());
            let raw_lp_p = SyncMutU32Ptr(raw_l_ptr.as_mut_ptr());
            let raw_lc_p = SyncMutU32Ptr(raw_l_col_u.as_mut_ptr().cast::<u32>());
            let bar = SpinBarrier::new(nt_b);
            let l_tot_chk = AtomicUsize::new(0);
            let bad_col = AtomicBool::new(false);
            let chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
            let rp = pool.rayon().expect("checked");
            rp.broadcast(|bctx| {
                let t = bctx.index();
                if t < nt_b {
                    let _ = (&deg_p, &l_deg_ptrs, &raw_lp_p, &raw_lc_p);
                    // SAFETY: `t < nt_b`, `l_deg_ptrs[t]` points to unique `nl`-element zeroed vector,
                    // `raw_u_ptr`/`raw_u_col` length bounds were asserted above and `cu < nl` is checked here.
                    unsafe {
                        let l_d_p = l_deg_ptrs[t].0;
                        std::ptr::write_bytes(l_d_p, 0, nl);
                        let rc_p = raw_u_col.as_ptr();
                        for j in vb[t]..vb[t + 1] {
                            let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                            let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                            let mut uc = 0u32;
                            let mut bad = false;
                            for e in p0..p1 {
                                let cu = *rc_p.add(e) as usize;
                                if cu >= nl {
                                    bad = true;
                                    break;
                                }
                                #[cfg(target_arch = "x86_64")]
                                if pf_b && e + 4 < p1 {
                                    let nc = *rc_p.add(e + 4) as usize;
                                    if nc < nl {
                                        std::arch::x86_64::_mm_prefetch(l_d_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                    }
                                }
                                if cu > j {
                                    *l_d_p.add(cu) += 1;
                                    uc += 1;
                                }
                            }
                            if bad {
                                bad_col.store(true, Ordering::Relaxed);
                                break;
                            }
                            *deg_p.0.add(j) = uc;
                        }
                    }
                    if nt_b > 1 {
                        bar.wait();
                    }
                    if bad_col.load(Ordering::Relaxed) {
                        return;
                    }
                    // SAFETY: Phase 1 completed `l_deg_ptrs` and upper `deg_p`; `nt_b <= 12 <= 32`.
                    unsafe {
                        broadcast_prefix_sum_parts(t, nt_b, nl, &l_deg_ptrs, raw_lp_p, &chunk_tots, &bar, &l_tot_chk);
                    }
                    let r_sl = thread_slice(0, nl, t, nt_b);
                    // SAFETY: `r_sl` is disjoint across `t`; `broadcast_prefix_sum_parts` finalized `raw_l_ptr` and synced upper `deg_p`,
                    // and `raw_u_ptr`/`raw_u_col` bounds and `cu < nl` were verified in Phase 1.
                    unsafe {
                        for v in r_sl {
                            let ld = *raw_lp_p.0.add(v + 1) - *raw_lp_p.0.add(v);
                            *deg_p.0.add(v) += ld;
                        }
                        let l_cur_p = l_deg_ptrs[t].0;
                        let rc_p = raw_u_col.as_ptr();
                        for j in vb[t]..vb[t + 1] {
                            let j_u32 = j as u32;
                            let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                            let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                            for e in p0..p1 {
                                #[cfg(target_arch = "x86_64")]
                                if pf_b && e + 4 < p1 {
                                    let nc = *rc_p.add(e + 4) as usize;
                                    std::arch::x86_64::_mm_prefetch(l_cur_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                }
                                let cu = *rc_p.add(e) as usize;
                                if cu > j {
                                    let cp = l_cur_p.add(cu);
                                    let pos = *cp as usize;
                                    *cp = (pos + 1) as u32;
                                    *raw_lc_p.0.add(pos) = j_u32;
                                }
                            }
                        }
                    }
                }
            });
            assert!(!bad_col.load(Ordering::Relaxed), "raw_u_col column index out of bounds");
            // SAFETY: every worker `0..nt_b` zeroed all `nl` entries of `l_degs_u[t]`.
            let l_degs: Vec<Vec<u32>> = l_degs_u
                .into_iter()
                .map(|v| unsafe { crate::par::assume_init(v) })
                .collect();
            crate::par::recycle_u32_batch(l_degs);
            let l_tot = l_tot_chk.load(Ordering::Relaxed);
            raw_l_col_u.truncate(l_tot);
            // SAFETY: every slot `0..nl` in `deg_u` and `0..l_tot` in `raw_l_col_u` was written above.
            let deg = unsafe { crate::par::assume_init(deg_u) };
            let raw_l_col = unsafe { crate::par::assume_init(raw_l_col_u) };
            raw_l_opt = Some((raw_l_ptr, raw_l_col));
            (deg, l_tot)
        } else if let Some(ref vb) = par_dag_vb {
            let nt_b = vb.len() - 1;
            let parts: Vec<(Vec<u32>, usize)> = crate::par::par_map_strided(pool, nt_b, |t| {
                let mut d = take_zeroed_u32_local(nl);
                let mut ne = 0usize;
                if all_pos_d {
                    for j in vb[t]..vb[t + 1] {
                        let p0 = raw_u_ptr[j] as usize;
                        let p1 = raw_u_ptr[j + 1] as usize;
                        for &nb in &raw_u_col[p0..p1] {
                            let cu = nb as usize;
                            if cu > j {
                                d[j] += 1;
                                d[cu] += 1;
                                ne += 1;
                            }
                        }
                    }
                } else {
                    for j in vb[t]..vb[t + 1] {
                        if raw_inv_sqrt_d[j] == 0.0 {
                            continue;
                        }
                        let p0 = raw_u_ptr[j] as usize;
                        let p1 = raw_u_ptr[j + 1] as usize;
                        for &nb in &raw_u_col[p0..p1] {
                            let cu = nb as usize;
                            if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                                d[j] += 1;
                                d[cu] += 1;
                                ne += 1;
                            }
                        }
                    }
                }
                (d, ne)
            });
            let n_edges: usize = parts.iter().map(|p| p.1).sum();
            let mut it = parts.into_iter();
            let (mut deg, _) = it.next().expect("nonempty parts");
            let rest: Vec<Vec<u32>> = it.map(|p| p.0).collect();
            if nl >= 131_072 && rest.len() >= 2 && pool.threads() > 1 {
                let csz = nl.div_ceil(pool.threads()).max(4096);
                let nc = nl.div_ceil(csz);
                let deg_p = SyncMutU32Ptr(deg.as_mut_ptr());
                crate::par::par_for_strided(pool, nc, |ci| {
                    let _ = &deg_p;
                    let base = ci * csz;
                    let n_loc = (base + csz).min(nl) - base;
                    // SAFETY: `[base..base + n_loc]` is disjoint across `ci in 0..nc`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(deg_p.0.add(base), n_loc) };
                    for p in &rest {
                        for (d, &b) in dst.iter_mut().zip(&p[base..base + n_loc]) {
                            *d += b;
                        }
                    }
                });
            } else {
                for p in &rest {
                    for (a, &b) in deg.iter_mut().zip(p) {
                        *a += b;
                    }
                }
            }
            for p in rest {
                crate::par::recycle_u32(p);
            }
            (deg, n_edges)
        } else {
            let mut deg = vec![0u32; nl];
            let mut n_edges = 0usize;
            if all_pos_d {
                for j in 0..nl {
                    let p0 = raw_u_ptr[j] as usize;
                    let p1 = raw_u_ptr[j + 1] as usize;
                    for &nb in &raw_u_col[p0..p1] {
                        let cu = nb as usize;
                        if cu > j {
                            deg[j] += 1;
                            deg[cu] += 1;
                            n_edges += 1;
                        }
                    }
                }
            } else {
                for j in 0..nl {
                    if raw_inv_sqrt_d[j] == 0.0 {
                        continue;
                    }
                    let p0 = raw_u_ptr[j] as usize;
                    let p1 = raw_u_ptr[j + 1] as usize;
                    for &nb in &raw_u_col[p0..p1] {
                        let cu = nb as usize;
                        if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                            deg[j] += 1;
                            deg[cu] += 1;
                            n_edges += 1;
                        }
                    }
                }
            }
            (deg, n_edges)
        };
        let max_deg = deg.iter().copied().max().unwrap_or(0) as usize;
        let mut cnt = vec![0u32; max_deg + 1];
        for &d in &deg {
            cnt[d as usize] += 1;
        }
        let mut off = Vec::with_capacity(max_deg + 1);
        let mut sum_d = 0u32;
        for &c in &cnt {
            off.push(sum_d);
            sum_d += c;
        }
        let mut order_u = order_u;
        if let Some((raw_l_ptr, raw_l_col)) = raw_l_opt {
            for v in 0..nl {
                let d = deg[v] as usize;
                let pos = off[d] as usize;
                off[d] += 1;
                order_u[pos].write(v as u32);
            }
            crate::par::recycle_u32(deg);
            // SAFETY: every slot `0..nl` written above.
            let order = unsafe { crate::par::assume_init(order_u) };
            let ord_len = order.len();
            let pf_color = nl > 131_072;
            assert!((raw_l_ptr[nl] as usize) <= raw_l_col.len() && (raw_u_ptr[nl] as usize) <= raw_u_col.len());
            debug_assert!(raw_l_col[..raw_l_ptr[nl] as usize].iter().all(|&c| (c as usize) < nl));
            debug_assert!(raw_u_col[..raw_u_ptr[nl] as usize].iter().all(|&c| (c as usize) < nl));
            for (oi, &v_u32) in order.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if pf_color && oi + 4 < ord_len {
                    let vn = order[oi + 4] as usize;
                    // SAFETY: `vn < nl`, `raw_l_ptr` and `raw_u_ptr` have len `nl + 1`.
                    unsafe {
                        std::arch::x86_64::_mm_prefetch(raw_l_ptr.as_ptr().add(vn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(raw_u_ptr.as_ptr().add(vn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                }
                let v = v_u32 as usize;
                let mut mask = 0u64;
                let lp0 = raw_l_ptr[v] as usize;
                let lp1 = raw_l_ptr[v + 1] as usize;
                let up0 = raw_u_ptr[v] as usize;
                let up1 = raw_u_ptr[v + 1] as usize;
                macro_rules! scan_nb {
                    ($col_slice:expr, $p0:expr, $p1:expr) => {{
                        let ptr = $col_slice.as_ptr();
                        let mut e = $p0;
                        while e + 4 <= $p1 {
                            #[cfg(target_arch = "x86_64")]
                            if pf_color && e + 8 <= $p1 {
                                let nc0 = *ptr.add(e + 4) as usize;
                                let nc1 = *ptr.add(e + 5) as usize;
                                let nc2 = *ptr.add(e + 6) as usize;
                                let nc3 = *ptr.add(e + 7) as usize;
                                std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc0).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc1).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc2).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc3).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            }
                            let c0 = *color.get_unchecked(*ptr.add(e) as usize);
                            let c1 = *color.get_unchecked(*ptr.add(e + 1) as usize);
                            let c2 = *color.get_unchecked(*ptr.add(e + 2) as usize);
                            let c3 = *color.get_unchecked(*ptr.add(e + 3) as usize);
                            mask |= (1u64.wrapping_shl(u32::from(c0)) & u64::from(c0 < 64).wrapping_neg())
                                | (1u64.wrapping_shl(u32::from(c1)) & u64::from(c1 < 64).wrapping_neg())
                                | (1u64.wrapping_shl(u32::from(c2)) & u64::from(c2 < 64).wrapping_neg())
                                | (1u64.wrapping_shl(u32::from(c3)) & u64::from(c3 < 64).wrapping_neg());
                            e += 4;
                        }
                        while e < $p1 {
                            #[cfg(target_arch = "x86_64")]
                            if pf_color && e + 4 < $p1 {
                                let nc = *ptr.add(e + 4) as usize;
                                std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            }
                            let c = *color.get_unchecked(*ptr.add(e) as usize);
                            mask |= 1u64.wrapping_shl(u32::from(c)) & u64::from(c < 64).wrapping_neg();
                            e += 1;
                        }
                    }};
                }
                // SAFETY: `lp0 <= lp1 <= raw_l_col.len()`, `up0 <= up1 <= raw_u_col.len()`, and all neighbor indices checked `< nl == color.len()` above.
                unsafe {
                    scan_nb!(raw_l_col, lp0, lp1);
                    scan_nb!(raw_u_col, up0, up1);
                }
                let assigned = if mask != u64::MAX {
                    (!mask).trailing_zeros()
                } else {
                    pick_high_color(
                        &mut hi_used,
                        v as u32 + 1,
                        raw_l_col[lp0..lp1]
                            .iter()
                            .chain(&raw_u_col[up0..up1])
                            .map(|&nb| get_color(&color, &hi_color, nb as usize)),
                    )
                };
                if assigned < 254 {
                    color[v] = assigned as u8;
                } else {
                    if hi_color.is_empty() {
                        hi_color.resize(nl, u32::MAX);
                    }
                    color[v] = 254;
                    hi_color[v] = assigned;
                }
                max_c = max_c.max(assigned);
            }
            crate::par::recycle_u32(raw_l_ptr);
            crate::par::recycle_u32(raw_l_col);
            order
        } else {
            if let Some((lp, lc)) = precomputed_l {
                crate::par::recycle_u32(lp);
                crate::par::recycle_u32(lc);
            }
            let mut rank = vec![0u32; nl];
            for v in 0..nl {
                let d = deg[v] as usize;
                let pos = off[d] as usize;
                off[d] += 1;
                order_u[pos].write(v as u32);
                rank[v] = pos as u32;
            }
            crate::par::recycle_u32(deg);
            // SAFETY: every slot `0..nl` written above.
            let order = unsafe { crate::par::assume_init(order_u) };
            let (prev_ptr, prev_col) = if let Some(ref vb) = par_dag_vb {
                let nt_b = vb.len() - 1;
                if nl < 131_072 && pool.rayon().is_some_and(|rp| rp.current_num_threads() >= nt_b) {
                    let mut prev_parts_u = crate::par::take_u32_uninit_batch(nt_b, nl)
                        .unwrap_or_else(|_| (0..nt_b).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
                    let part_ptrs: Vec<SyncMutU32Ptr> = prev_parts_u
                        .iter_mut()
                        .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                        .collect();
                    let mut prev_ptr = vec![0u32; nl + 1];
                    let ptr_p = SyncMutU32Ptr(prev_ptr.as_mut_ptr());
                    let mut prev_col_u = crate::par::take_u32_uninit(n_edges)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); n_edges]);
                    let prev_col_p = SyncMutU32Ptr(prev_col_u.as_mut_ptr().cast::<u32>());
                    let bar = SpinBarrier::new(nt_b);
                    let p_tot_chk = AtomicUsize::new(0);
                    let chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
                    let rp = pool.rayon().expect("checked");
                    rp.broadcast(|bctx| {
                        let t = bctx.index();
                        if t < nt_b {
                            let _ = (&part_ptrs, &ptr_p, &prev_col_p);
                            // SAFETY: `t < nt_b`, `part_ptrs[t]` points to unique `nl`-element buffer.
                            let pd = unsafe {
                                std::ptr::write_bytes(part_ptrs[t].0, 0, nl);
                                std::slice::from_raw_parts_mut(part_ptrs[t].0, nl)
                            };
                            if all_pos_d {
                                for j in vb[t]..vb[t + 1] {
                                    let rj = rank[j];
                                    let p0 = raw_u_ptr[j] as usize;
                                    let p1 = raw_u_ptr[j + 1] as usize;
                                    for &nb in &raw_u_col[p0..p1] {
                                        let cu = nb as usize;
                                        if cu > j {
                                            if rank[cu] > rj {
                                                pd[cu] += 1;
                                            } else {
                                                pd[j] += 1;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for j in vb[t]..vb[t + 1] {
                                    if raw_inv_sqrt_d[j] == 0.0 {
                                        continue;
                                    }
                                    let rj = rank[j];
                                    let p0 = raw_u_ptr[j] as usize;
                                    let p1 = raw_u_ptr[j + 1] as usize;
                                    for &nb in &raw_u_col[p0..p1] {
                                        let cu = nb as usize;
                                        if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                                            if rank[cu] > rj {
                                                pd[cu] += 1;
                                            } else {
                                                pd[j] += 1;
                                            }
                                        }
                                    }
                                }
                            }
                            if nt_b > 1 {
                                bar.wait();
                            }
                            // SAFETY: Phase 1 completed `part_ptrs`; `nt_b <= 12 <= 32`.
                            unsafe {
                                broadcast_prefix_sum_parts(t, nt_b, nl, &part_ptrs, ptr_p, &chunk_tots, &bar, &p_tot_chk);
                            }
                            // SAFETY: `part_ptrs[t]` belongs exclusively to `t`, and Phase 2 wrote disjoint cursor slots.
                            let p_cur = unsafe { std::slice::from_raw_parts_mut(part_ptrs[t].0, nl) };
                            if all_pos_d {
                                for j in vb[t]..vb[t + 1] {
                                    let rj = rank[j];
                                    let p0 = raw_u_ptr[j] as usize;
                                    let p1 = raw_u_ptr[j + 1] as usize;
                                    for &nb in &raw_u_col[p0..p1] {
                                        let cu = nb as usize;
                                        if cu > j {
                                            let (dst, src) = if rank[cu] > rj { (cu, j as u32) } else { (j, cu as u32) };
                                            let pos = p_cur[dst] as usize;
                                            p_cur[dst] += 1;
                                            // SAFETY: task `t` owns disjoint slot ranges in `0..n_edges` per `dst`.
                                            unsafe { *prev_col_p.0.add(pos) = src };
                                        }
                                    }
                                }
                            } else {
                                for j in vb[t]..vb[t + 1] {
                                    if raw_inv_sqrt_d[j] == 0.0 {
                                        continue;
                                    }
                                    let rj = rank[j];
                                    let p0 = raw_u_ptr[j] as usize;
                                    let p1 = raw_u_ptr[j + 1] as usize;
                                    for &nb in &raw_u_col[p0..p1] {
                                        let cu = nb as usize;
                                        if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                                            let (dst, src) = if rank[cu] > rj { (cu, j as u32) } else { (j, cu as u32) };
                                            let pos = p_cur[dst] as usize;
                                            p_cur[dst] += 1;
                                            // SAFETY: task `t` owns disjoint slot ranges in `0..n_edges` per `dst`.
                                            unsafe { *prev_col_p.0.add(pos) = src };
                                        }
                                    }
                                }
                            }
                        }
                    });
                    debug_assert_eq!(p_tot_chk.load(Ordering::Relaxed), n_edges);
                    // SAFETY: every worker `0..nt_b` zeroed all `nl` entries of `prev_parts_u[t]`.
                    let prev_parts: Vec<Vec<u32>> = prev_parts_u
                        .into_iter()
                        .map(|v| unsafe { crate::par::assume_init(v) })
                        .collect();
                    crate::par::recycle_u32_batch(prev_parts);
                    // SAFETY: every slot in `0..n_edges` was initialized across the `nt_b` disjoint cursor partitions.
                    (prev_ptr, unsafe { crate::par::assume_init(prev_col_u) })
                } else {
                    let mut prev_parts: Vec<Vec<u32>> = crate::par::par_map_strided(pool, nt_b, |t| {
                        let mut pd = take_zeroed_u32_local(nl);
                        if all_pos_d {
                            for j in vb[t]..vb[t + 1] {
                                let rj = rank[j];
                                let p0 = raw_u_ptr[j] as usize;
                                let p1 = raw_u_ptr[j + 1] as usize;
                                for &nb in &raw_u_col[p0..p1] {
                                    let cu = nb as usize;
                                    if cu > j {
                                        if rank[cu] > rj {
                                            pd[cu] += 1;
                                        } else {
                                            pd[j] += 1;
                                        }
                                    }
                                }
                            }
                        } else {
                            for j in vb[t]..vb[t + 1] {
                                if raw_inv_sqrt_d[j] == 0.0 {
                                    continue;
                                }
                                let rj = rank[j];
                                let p0 = raw_u_ptr[j] as usize;
                                let p1 = raw_u_ptr[j + 1] as usize;
                                for &nb in &raw_u_col[p0..p1] {
                                    let cu = nb as usize;
                                    if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                                        if rank[cu] > rj {
                                            pd[cu] += 1;
                                        } else {
                                            pd[j] += 1;
                                        }
                                    }
                                }
                            }
                        }
                        pd
                    });
                    let (prev_ptr, p_tot) = prefix_sum_parts(&mut prev_parts, nl, pool);
                    debug_assert_eq!(p_tot as usize, n_edges);
                    let mut prev_col_u = crate::par::take_u32_uninit(n_edges)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); n_edges]);
                    let prev_col_p = SyncMutU32Ptr(prev_col_u.as_mut_ptr().cast::<u32>());
                    let prev_ptrs: Vec<SyncMutU32Ptr> = prev_parts.iter_mut().map(|v| SyncMutU32Ptr(v.as_mut_ptr())).collect();
                    crate::par::par_for_strided(pool, nt_b, |t| {
                        let _ = (&prev_ptrs, &prev_col_p);
                        // SAFETY: `prev_ptrs[t]` points exclusively to `prev_parts[t]` of length `nl`.
                        let p_cur = unsafe { std::slice::from_raw_parts_mut(prev_ptrs[t].0, nl) };
                        if all_pos_d {
                            for j in vb[t]..vb[t + 1] {
                                let rj = rank[j];
                                let p0 = raw_u_ptr[j] as usize;
                                let p1 = raw_u_ptr[j + 1] as usize;
                                for &nb in &raw_u_col[p0..p1] {
                                    let cu = nb as usize;
                                    if cu > j {
                                        let (dst, src) = if rank[cu] > rj { (cu, j as u32) } else { (j, cu as u32) };
                                        let pos = p_cur[dst] as usize;
                                        p_cur[dst] += 1;
                                        // SAFETY: task `t` owns disjoint slot ranges in `0..n_edges` per `dst`.
                                        unsafe { *prev_col_p.0.add(pos) = src };
                                    }
                                }
                            }
                        } else {
                            for j in vb[t]..vb[t + 1] {
                                if raw_inv_sqrt_d[j] == 0.0 {
                                    continue;
                                }
                                let rj = rank[j];
                                let p0 = raw_u_ptr[j] as usize;
                                let p1 = raw_u_ptr[j + 1] as usize;
                                for &nb in &raw_u_col[p0..p1] {
                                    let cu = nb as usize;
                                    if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                                        let (dst, src) = if rank[cu] > rj { (cu, j as u32) } else { (j, cu as u32) };
                                        let pos = p_cur[dst] as usize;
                                        p_cur[dst] += 1;
                                        // SAFETY: task `t` owns disjoint slot ranges in `0..n_edges` per `dst`.
                                        unsafe { *prev_col_p.0.add(pos) = src };
                                    }
                                }
                            }
                        }
                    });
                    for p in prev_parts {
                        crate::par::recycle_u32(p);
                    }
                    // SAFETY: every slot in `0..n_edges` was initialized across the `nt_b` disjoint cursor partitions.
                    (prev_ptr, unsafe { crate::par::assume_init(prev_col_u) })
                }
            } else {
                build_prev_dag_serial(nl, all_pos_d, raw_u_ptr, raw_u_col, &raw_inv_sqrt_d, &rank, n_edges)
            };
            let ord_len = order.len();
            let pf_color = nl > 131_072;
            debug_assert!(prev_col[..prev_ptr[nl] as usize].iter().all(|&c| (c as usize) < nl));
            for (oi, &v_u32) in order.iter().enumerate() {
                #[cfg(target_arch = "x86_64")]
                if pf_color && oi + 4 < ord_len {
                    let vn = order[oi + 4] as usize;
                    // SAFETY: `vn < nl`, `prev_ptr` has len `nl + 1`.
                    unsafe { std::arch::x86_64::_mm_prefetch(prev_ptr.as_ptr().add(vn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0); }
                }
                let v = v_u32 as usize;
                if !all_pos_d && raw_inv_sqrt_d[v] == 0.0 {
                    color[v] = 0;
                    continue;
                }
                let mut mask = 0u64;
                let p0 = prev_ptr[v] as usize;
                let p1 = prev_ptr[v + 1] as usize;
                for e in p0..p1 {
                    #[cfg(target_arch = "x86_64")]
                    if pf_color && e + 4 < p1 {
                        let nc = prev_col[e + 4] as usize;
                        // SAFETY: `nc < nl == color.len()`.
                        unsafe { std::arch::x86_64::_mm_prefetch(color.as_ptr().add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0); }
                    }
                    // SAFETY: `e < prev_col.len()` and neighbor indices `< nl == color.len()`.
                    let c = unsafe { *color.get_unchecked(*prev_col.get_unchecked(e) as usize) };
                    if c < 64 {
                        mask |= 1u64 << c;
                    }
                }
                let assigned = if mask != u64::MAX {
                    (!mask).trailing_zeros()
                } else {
                    pick_high_color(&mut hi_used, v as u32 + 1, prev_col[p0..p1].iter().map(|&nb| get_color(&color, &hi_color, nb as usize)))
                };
                if assigned < 254 {
                    color[v] = assigned as u8;
                } else {
                    if hi_color.is_empty() {
                        hi_color.resize(nl, u32::MAX);
                    }
                    color[v] = 254;
                    hi_color[v] = assigned;
                }
                max_c = max_c.max(assigned);
            }
            crate::par::recycle_u32(prev_col);
            order
        }
    };

    let mut inv_perm_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
    let ncolors = max_c as usize + 1;
    let mut counts = vec![0u32; ncolors];
    if hi_color.is_empty() {
        for &c in &color {
            counts[c as usize] += 1;
        }
    } else {
        for v in 0..nl {
            counts[get_color(&color, &hi_color, v) as usize] += 1;
        }
    }
    let mut col_off = Vec::with_capacity(ncolors + 1);
    col_off.push(0u32);
    let mut acc = 0u32;
    for &cnt in &counts {
        acc += cnt;
        col_off.push(acc);
    }
    let mut cur = col_off[..ncolors].to_vec();
    let mut perm_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
    if hi_color.is_empty() {
        for &old_u32 in &order {
            let old = old_u32 as usize;
            let c = color[old] as usize;
            let new_idx = cur[c] as usize;
            cur[c] += 1;
            perm_u[new_idx].write(old as u32);
            inv_perm_u[old].write(new_idx as u32);
        }
    } else {
        for &old_u32 in &order {
            let old = old_u32 as usize;
            let c = get_color(&color, &hi_color, old) as usize;
            let new_idx = cur[c] as usize;
            cur[c] += 1;
            perm_u[new_idx].write(old as u32);
            inv_perm_u[old].write(new_idx as u32);
        }
    }
    crate::par::recycle_u8(color);
    crate::par::recycle_u32(order);
    // SAFETY: every slot `0..nl` in `perm_u` and `inv_perm_u` was written above.
    let perm = unsafe { crate::par::assume_init(perm_u) };
    let inv_perm = unsafe { crate::par::assume_init(inv_perm_u) };

    // Reorder large coordinates, inv_sqrt_d, and build lower (`l_*`) CSR in permuted order (fusing `is_m_matrix` & `pos_frac` scan).
    let mut lk_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
    let mut isd_u = crate::par::take_f64_uninit(nl + ks).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl + ks]);
    for (a, &v) in raw_inv_sqrt_d[nl..nl + ks].iter().enumerate() {
        isd_u[nl + a].write(v);
    }

    let ks_pad = if ks == 0 {
        0
    } else if ks <= 16 {
        (ks + 1) & !1
    } else {
        (ks + 3) & !3
    };

    let mut lk_isd_filled = false;
    let (used_atomic_csr, is_m_matrix, fused_v2, l_ptr, mut l_col, mut l_val, mut u_deg_serial, fused_work_lu) =
        if let Some(ref vb) = par_vb {
            let nt_b = vb.len() - 1;
            if all_pos_d && nl < 131_072 && pool.rayon().is_some_and(|rp| rp.current_num_threads() >= nt_b) {
                let l_cap = raw_u_col.len();
                assert!(
                    raw_u_ptr.len() > nl
                        && (raw_u_ptr[nl] as usize) <= l_cap
                        && raw_u_val.len() >= l_cap
                        && raw_inv_sqrt_d.len() >= nl
                        && inv_perm.len() >= nl
                        && perm.len() >= nl
                        && raw_large_keep.len() >= nl
                );
                assert!(raw_u_ptr[..=nl].windows(2).all(|w| w[0] <= w[1]));
                let pf_b = nl > 131_072;
                let mut l_degs_u = crate::par::take_u32_uninit_batch(nt_b, nl)
                    .unwrap_or_else(|_| (0..nt_b).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
                let l_deg_ptrs: Vec<SyncMutU32Ptr> = l_degs_u
                    .iter_mut()
                    .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                    .collect();
                let mut l_ptr = vec![0u32; nl + 1];
                let l_ptr_p = SyncMutU32Ptr(l_ptr.as_mut_ptr());
                let mut l_col_u = crate::par::take_u32_uninit(l_cap)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); l_cap]);
                let mut l_val_u = crate::par::take_f64_uninit(l_cap)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); l_cap]);
                let l_col_p = SyncMutU32Ptr(l_col_u.as_mut_ptr().cast::<u32>());
                let l_val_p = SyncMutPtr(l_val_u.as_mut_ptr().cast::<f64>());
                let lk_p = SyncMutU32Ptr(lk_u.as_mut_ptr().cast::<u32>());
                let isd_p = SyncMutPtr(isd_u.as_mut_ptr().cast::<f64>());
                let is_m_atomic = AtomicBool::new(true);
                let bad_idx = AtomicBool::new(false);
                let l_tot_out = AtomicUsize::new(0);
                let chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
                let v2_pos: [std::sync::atomic::AtomicU64; 32] = std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0));
                let v2_tot: [std::sync::atomic::AtomicU64; 32] = std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0));
                let work_lu_t: [std::sync::atomic::AtomicU64; 32] = std::array::from_fn(|_| std::sync::atomic::AtomicU64::new(0));
                let bar = SpinBarrier::new(nt_b);
                let rp = pool.rayon().expect("checked");
                rp.broadcast(|bctx| {
                    let t = bctx.index();
                    if t < nt_b {
                        let _ = (&l_deg_ptrs, &l_ptr_p, &l_col_p, &l_val_p, &lk_p, &isd_p);
                        // SAFETY: `thread_slice(0, nl, t, nt_b)` gives disjoint indices across threads,
                        // slice lengths `>= nl` / `>= l_cap` were asserted above, and `perm[i]`, `inv_perm[*]`,
                        // and `raw_u_col[e]` bounds `< nl` are verified here before `bar.wait()`.
                        unsafe {
                            let l_d_p = l_deg_ptrs[t].0;
                            std::ptr::write_bytes(l_d_p, 0, nl);
                            let mut bad = false;
                            for i in thread_slice(0, nl, t, nt_b) {
                                let old = *perm.get_unchecked(i) as usize;
                                if old >= nl {
                                    bad = true;
                                    break;
                                }
                                *lk_p.0.add(i) = *raw_large_keep.get_unchecked(old);
                                *isd_p.0.add(i) = *raw_inv_sqrt_d.get_unchecked(old);
                            }
                            let ip_p = inv_perm.as_ptr();
                            let rc_p = raw_u_col.as_ptr();
                            if !bad {
                                for j in vb[t]..vb[t + 1] {
                                    let j_new = *ip_p.add(j) as usize;
                                    if j_new >= nl {
                                        bad = true;
                                        break;
                                    }
                                    let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                                    let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                                    for e in p0..p1 {
                                        let cu = *rc_p.add(e) as usize;
                                        if cu >= nl {
                                            bad = true;
                                            break;
                                        }
                                        #[cfg(target_arch = "x86_64")]
                                        if pf_b && e + 4 < p1 {
                                            let nc = *rc_p.add(e + 4) as usize;
                                            if nc < nl {
                                                std::arch::x86_64::_mm_prefetch(ip_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                            }
                                        }
                                        if cu > j {
                                            let c_new = *ip_p.add(cu) as usize;
                                            if c_new >= nl {
                                                bad = true;
                                                break;
                                            }
                                            let hi = if j_new < c_new { c_new } else { j_new };
                                            *l_d_p.add(hi) += 1;
                                        }
                                    }
                                    if bad {
                                        break;
                                    }
                                }
                            }
                            if bad {
                                bad_idx.store(true, Ordering::Relaxed);
                            }
                        }
                        if nt_b > 1 {
                            bar.wait();
                        }
                        if bad_idx.load(Ordering::Relaxed) {
                            return;
                        }
                        // SAFETY: Phase 1 completed `l_deg_ptrs`; `nt_b <= 12 <= 32`.
                        unsafe {
                            broadcast_prefix_sum_parts(t, nt_b, nl, &l_deg_ptrs, l_ptr_p, &chunk_tots, &bar, &l_tot_out);
                        }
                        let mut local_m = true;
                        let mut pos_v2 = 0.0f64;
                        let mut tot_v2 = 0.0f64;
                        let mut local_work_lu = 0u64;
                        // SAFETY: `l_deg_ptrs[t]` belongs exclusively to `t`, Phase 2 wrote disjoint cursor slots and finalized `l_ptr_p`,
                        // and bounds for `raw_u_ptr`/`raw_u_col`/`raw_u_val`/`inv_perm`/`raw_inv_sqrt_d` were verified in Phase 1.
                        unsafe {
                            let l_cur_p = l_deg_ptrs[t].0;
                            let ip_p = inv_perm.as_ptr();
                            let rc_p = raw_u_col.as_ptr();
                            let rv_p = raw_u_val.as_ptr();
                            let risd_p = raw_inv_sqrt_d.as_ptr();
                            for j in vb[t]..vb[t + 1] {
                                let dj = *risd_p.add(j);
                                let p0 = *raw_u_ptr.get_unchecked(j) as usize;
                                let p1 = *raw_u_ptr.get_unchecked(j + 1) as usize;
                                let j_new = *ip_p.add(j) as usize;
                                for e in p0..p1 {
                                    #[cfg(target_arch = "x86_64")]
                                    if pf_b && e + 4 < p1 {
                                        let nc = *rc_p.add(e + 4) as usize;
                                        std::arch::x86_64::_mm_prefetch(ip_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                        std::arch::x86_64::_mm_prefetch(risd_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                    }
                                    let v = *rv_p.add(e);
                                    if v > 0.0 {
                                        local_m = false;
                                    }
                                    let cu = *rc_p.add(e) as usize;
                                    if cu > j {
                                        let dc = *risd_p.add(cu);
                                        let c_new = *ip_p.add(cu) as usize;
                                        let w_scaled = v * dj * dc;
                                        let w2 = w_scaled * w_scaled;
                                        tot_v2 += w2;
                                        if w_scaled > 0.0 {
                                            pos_v2 += w2;
                                        }
                                        let (lo, hi) = if j_new < c_new { (j_new, c_new) } else { (c_new, j_new) };
                                        let cp = l_cur_p.add(hi);
                                        let dl = *cp as usize;
                                        *cp = (dl + 1) as u32;
                                        *l_col_p.0.add(dl) = lo as u32;
                                        *l_val_p.0.add(dl) = w_scaled;
                                        local_work_lu += (*l_ptr_p.0.add(lo + 1) - *l_ptr_p.0.add(lo)) as u64;
                                    }
                                }
                            }
                        }
                        if !local_m {
                            is_m_atomic.store(false, Ordering::Relaxed);
                        }
                        v2_pos[t].store(pos_v2.to_bits(), Ordering::Relaxed);
                        v2_tot[t].store(tot_v2.to_bits(), Ordering::Relaxed);
                        work_lu_t[t].store(local_work_lu, Ordering::Relaxed);
                    }
                });
                assert!(!bad_idx.load(Ordering::Relaxed), "perm/inv_perm/raw_u_col index out of bounds");
                lk_isd_filled = true;
                // SAFETY: every worker `0..nt_b` zeroed all `nl` entries of `l_degs_u[t]`.
                let l_degs: Vec<Vec<u32>> = l_degs_u
                    .into_iter()
                    .map(|v| unsafe { crate::par::assume_init(v) })
                    .collect();
                crate::par::recycle_u32_batch(l_degs);
                let l_tot = l_tot_out.load(Ordering::Relaxed);
                if l_tot < l_cap {
                    l_col_u.truncate(l_tot);
                    l_val_u.truncate(l_tot);
                }
                let mut sum_pos_v2 = 0.0f64;
                let mut sum_tot_v2 = 0.0f64;
                let mut sum_work_lu = 0u64;
                for t in 0..nt_b {
                    sum_pos_v2 += f64::from_bits(v2_pos[t].load(Ordering::Relaxed));
                    sum_tot_v2 += f64::from_bits(v2_tot[t].load(Ordering::Relaxed));
                    sum_work_lu += work_lu_t[t].load(Ordering::Relaxed);
                }
                // SAFETY: every slot in `0..l_tot` was written across the `nt_b` disjoint cursor partitions.
                let l_col = unsafe { crate::par::assume_init(l_col_u) };
                let l_val = unsafe { crate::par::assume_init(l_val_u) };
                (false, is_m_atomic.load(Ordering::Relaxed), Some((sum_pos_v2, sum_tot_v2)), l_ptr, l_col, l_val, None, Some(sum_work_lu))
            } else {
            let mut l_degs: Vec<Vec<u32>> = crate::par::par_map_strided(pool, nt_b, |t| {
                let mut l_d = take_zeroed_u32_local(nl);
                for j in vb[t]..vb[t + 1] {
                    if !all_pos_d && raw_inv_sqrt_d[j] == 0.0 {
                        continue;
                    }
                    let j_new = inv_perm[j] as usize;
                    let p0 = raw_u_ptr[j] as usize;
                    let p1 = raw_u_ptr[j + 1] as usize;
                    for &c in &raw_u_col[p0..p1] {
                        let cu = c as usize;
                        if cu > j && (all_pos_d || raw_inv_sqrt_d[cu] > 0.0) {
                            let c_new = inv_perm[cu] as usize;
                            let hi = if j_new < c_new { c_new } else { j_new };
                            l_d[hi] += 1;
                        }
                    }
                }
                l_d
            });
            let (l_ptr, l_tot) = prefix_sum_parts(&mut l_degs, nl, pool);
            let mut l_col_u = crate::par::take_u32_uninit(l_tot as usize)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); l_tot as usize]);
            let mut l_val_u = crate::par::take_f64_uninit(l_tot as usize)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); l_tot as usize]);
            let l_col_p = SyncMutU32Ptr(l_col_u.as_mut_ptr().cast::<u32>());
            let l_val_p = SyncMutPtr(l_val_u.as_mut_ptr().cast::<f64>());
            let l_deg_ptrs: Vec<SyncMutU32Ptr> = l_degs.iter_mut().map(|v| SyncMutU32Ptr(v.as_mut_ptr())).collect();
            let parts_res: Vec<(bool, f64, f64)> = crate::par::par_map_strided(pool, nt_b, |t| {
                let _ = (&l_deg_ptrs, &l_col_p, &l_val_p);
                // SAFETY: `l_deg_ptrs[t]` points exclusively to `l_degs[t]` of length `nl`.
                let l_cur = unsafe { std::slice::from_raw_parts_mut(l_deg_ptrs[t].0, nl) };
                let mut local_m = true;
                let mut pos_v2 = 0.0f64;
                let mut tot_v2 = 0.0f64;
                for j in vb[t]..vb[t + 1] {
                    let dj = raw_inv_sqrt_d[j];
                    let p0 = raw_u_ptr[j] as usize;
                    let p1 = raw_u_ptr[j + 1] as usize;
                    if !all_pos_d && dj == 0.0 {
                        if raw_u_val[p0..p1].iter().any(|&v| v > 0.0) {
                            local_m = false;
                        }
                        continue;
                    }
                    let j_new = inv_perm[j] as usize;
                    for (&c, &v) in raw_u_col[p0..p1].iter().zip(&raw_u_val[p0..p1]) {
                        if v > 0.0 {
                            local_m = false;
                        }
                        let cu = c as usize;
                        if cu > j {
                            let dc = raw_inv_sqrt_d[cu];
                            if all_pos_d || dc > 0.0 {
                                let c_new = inv_perm[cu] as usize;
                                let w_scaled = v * dj * dc;
                                let w2 = w_scaled * w_scaled;
                                tot_v2 += w2;
                                if w_scaled > 0.0 {
                                    pos_v2 += w2;
                                }
                                let (lo, hi) = if j_new < c_new { (j_new, c_new) } else { (c_new, j_new) };
                                let dl = l_cur[hi] as usize;
                                l_cur[hi] += 1;
                                // SAFETY: task `t` owns disjoint slot ranges `[l_off[t][hi]..l_off[t+1][hi]]` within `0..l_tot`.
                                unsafe {
                                    *l_col_p.0.add(dl) = lo as u32;
                                    *l_val_p.0.add(dl) = w_scaled;
                                }
                            }
                        }
                    }
                }
                (local_m, pos_v2, tot_v2)
            });
            for v in l_degs {
                crate::par::recycle_u32(v);
            }
            let is_m = parts_res.iter().all(|x| x.0);
            let sum_pos_v2: f64 = parts_res.iter().map(|x| x.1).sum();
            let sum_tot_v2: f64 = parts_res.iter().map(|x| x.2).sum();
            // SAFETY: every slot in `0..l_tot` was written across the `nt_b` disjoint cursor partitions.
            let l_col = unsafe { crate::par::assume_init(l_col_u) };
            let l_val = unsafe { crate::par::assume_init(l_val_u) };
            (false, is_m, Some((sum_pos_v2, sum_tot_v2)), l_ptr, l_col, l_val, None, None)
        }
    } else if raw_u_col.len() >= 32_768 && pool.threads() > 1 {
        let chunk_v = nl.div_ceil(pool.threads()).max(1024);
        let l_deg: Vec<AtomicU32> = (0..nl).map(|_| AtomicU32::new(0)).collect();
        let nv_chunks = nl.div_ceil(chunk_v);
        crate::par::par_for_strided(pool, nv_chunks, |ci| {
            let j0 = ci * chunk_v;
            let j1 = (j0 + chunk_v).min(nl);
            for j in j0..j1 {
                let dj = raw_inv_sqrt_d[j];
                if dj == 0.0 {
                    continue;
                }
                let j_new = inv_perm[j] as usize;
                let p0 = raw_u_ptr[j] as usize;
                let p1 = raw_u_ptr[j + 1] as usize;
                for &c in &raw_u_col[p0..p1] {
                    let cu = c as usize;
                    if cu > j && raw_inv_sqrt_d[cu] > 0.0 {
                        let c_new = inv_perm[cu] as usize;
                        let hi = if j_new < c_new { c_new } else { j_new };
                        l_deg[hi].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        });
        let mut l_ptr = Vec::with_capacity(nl + 1);
        l_ptr.push(0u32);
        let mut l_tot = 0u32;
        for d in &l_deg {
            l_tot += d.load(Ordering::Relaxed);
            l_ptr.push(l_tot);
        }
        let l_cur: Vec<AtomicU32> = l_ptr[..nl].iter().map(|&p| AtomicU32::new(p)).collect();
        let mut l_col_u = crate::par::take_u32_uninit(l_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); l_tot as usize]);
        let mut l_val_u = crate::par::take_f64_uninit(l_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); l_tot as usize]);
        let l_col_p = SyncMutU32Ptr(l_col_u.as_mut_ptr().cast::<u32>());
        let l_val_p = SyncMutPtr(l_val_u.as_mut_ptr().cast::<f64>());
        let m_flags = crate::par::par_map_strided(pool, nv_chunks, |ci| {
            let _ = (&l_col_p, &l_val_p);
            let mut local_m = true;
            let j0 = ci * chunk_v;
            let j1 = (j0 + chunk_v).min(nl);
                    for j in j0..j1 {
                        let dj = raw_inv_sqrt_d[j];
                        let p0 = raw_u_ptr[j] as usize;
                        let p1 = raw_u_ptr[j + 1] as usize;
                        if dj == 0.0 {
                            if raw_u_val[p0..p1].iter().any(|&v| v > 0.0) {
                                local_m = false;
                            }
                            continue;
                        }
                        let j_new = inv_perm[j] as usize;
                        for (&c, &v) in raw_u_col[p0..p1].iter().zip(&raw_u_val[p0..p1]) {
                            if v > 0.0 {
                                local_m = false;
                            }
                            let cu = c as usize;
                            if cu > j {
                                let dc = raw_inv_sqrt_d[cu];
                                if dc > 0.0 {
                                    let c_new = inv_perm[cu] as usize;
                                    let w_scaled = v * dj * dc;
                                    let (lo, hi) = if j_new < c_new { (j_new, c_new) } else { (c_new, j_new) };
                                    let dl = l_cur[hi].fetch_add(1, Ordering::Relaxed) as usize;
                                    // SAFETY: unique edge `(lo, hi)` claimed one unique slot `dl`.
                                    unsafe {
                                        *l_col_p.0.add(dl) = lo as u32;
                                        *l_val_p.0.add(dl) = w_scaled;
                                    }
                                }
                            }
                        }
                    }
            local_m
        });
        let is_m = m_flags.into_iter().all(|x| x);
        // SAFETY: every slot in `0..l_tot` was filled via `fetch_add` matching `l_deg`.
        let l_col = unsafe { crate::par::assume_init(l_col_u) };
        let l_val = unsafe { crate::par::assume_init(l_val_u) };
        (true, is_m, None, l_ptr, l_col, l_val, None, None)
    } else {
        let (is_m, pos_v2, tot_v2, l_ptr, l_col, l_val, u_deg) =
            build_l_csr_serial(nl, all_pos_d, raw_u_ptr, raw_u_col, raw_u_val, &raw_inv_sqrt_d, &inv_perm);
        (false, is_m, Some((pos_v2, tot_v2)), l_ptr, l_col, l_val, Some(u_deg), None)
    };

    if !lk_isd_filled {
        if pool.threads() > 1 && nl >= 16_384 {
            let ch = crate::par::chunk_for(nl, pool.threads(), crate::par::CHUNK);
            let nc = nl.div_ceil(ch);
            let lk_p = SyncMutU32Ptr(lk_u.as_mut_ptr().cast::<u32>());
            let isd_p = SyncMutPtr(isd_u.as_mut_ptr().cast::<f64>());
            crate::par::par_for_strided(pool, nc, |ci| {
                let _ = (&lk_p, &isd_p);
                let i0 = ci * ch;
                let i1 = (i0 + ch).min(nl);
                for i in i0..i1 {
                    let o = perm[i] as usize;
                    // SAFETY: disjoint `i in i0..i1` within `0..nl` and `o < nl`.
                    unsafe {
                        *lk_p.0.add(i) = *raw_large_keep.get_unchecked(o);
                        *isd_p.0.add(i) = *raw_inv_sqrt_d.get_unchecked(o);
                    }
                }
            });
        } else {
            for (i, &old) in perm.iter().enumerate() {
                lk_u[i].write(raw_large_keep[old as usize]);
                isd_u[i].write(raw_inv_sqrt_d[old as usize]);
            }
        }
    }
    crate::par::recycle_u32(raw_large_keep);
    // SAFETY: every slot `0..nl` and `0..nl + ks` was initialized above.
    let large_keep = unsafe { crate::par::assume_init(lk_u) };
    let mut inv_sqrt_d = unsafe { crate::par::assume_init(isd_u) };

    // Sort columns ascending within each row of `u_*` / `l_*` in edge-balanced parallel chunks.
    let sort_rows = |ptr: &[u32],
                     cs: &mut [u32],
                     vs: &mut [f64],
                     r0: usize,
                     r1: usize,
                     base: usize,
                     pair_buf: &mut Vec<(u32, f64)>| {
        for j in r0..r1 {
            let a = ptr[j] as usize - base;
            let b = ptr[j + 1] as usize - base;
            let len = b - a;
            if len <= 1 {
                continue;
            }
            if len <= 24 {
                assert!(b <= cs.len() && cs.len() == vs.len());
                // SAFETY: `a < b <= cs.len() == vs.len()` verified immediately above.
                unsafe {
                    for i in (a + 1)..b {
                        let kc = *cs.get_unchecked(i);
                        let kv = *vs.get_unchecked(i);
                        let mut p = i;
                        while p > a && *cs.get_unchecked(p - 1) > kc {
                            *cs.get_unchecked_mut(p) = *cs.get_unchecked(p - 1);
                            *vs.get_unchecked_mut(p) = *vs.get_unchecked(p - 1);
                            p -= 1;
                        }
                        *cs.get_unchecked_mut(p) = kc;
                        *vs.get_unchecked_mut(p) = kv;
                    }
                }
            } else {
                pair_buf.clear();
                for e in a..b {
                    pair_buf.push((cs[e], vs[e]));
                }
                pair_buf.sort_unstable_by_key(|&(c, _)| c);
                for (k, &(c, v)) in pair_buf.iter().enumerate() {
                    cs[a + k] = c;
                    vs[a + k] = v;
                }
            }
        }
    };
    let sort_csr = |ptr: &[u32], col: &mut [u32], val: &mut [f64]| {
        if pool.threads() <= 1 || ptr[nl] < 8192 {
            let mut pair_buf = Vec::<(u32, f64)>::new();
            sort_rows(ptr, col, val, 0, nl, 0, &mut pair_buf);
        } else {
            let tot = ptr[nl] as usize;
            let target = (tot / 64).max(4096);
            let mut rbounds = vec![0usize];
            let mut ebounds = vec![0usize];
            let mut cur_e = 0usize;
            let mut cur_r = 0usize;
            for j in 0..nl {
                cur_e += (ptr[j + 1] - ptr[j]) as usize;
                cur_r += 1;
                if cur_e >= target || cur_r >= 512 || j + 1 == nl {
                    rbounds.push(j + 1);
                    ebounds.push(ptr[j + 1] as usize);
                    cur_e = 0;
                    cur_r = 0;
                }
            }
            let col_p = SyncMutU32Ptr(col.as_mut_ptr());
            let val_p = SyncMutPtr(val.as_mut_ptr());
            let nb = rbounds.len() - 1;
            crate::par::par_for_strided(pool, nb, |ci| {
                let _ = (&col_p, &val_p);
                let base = ebounds[ci];
                let len_c = ebounds[ci + 1] - base;
                // SAFETY: `ebounds[ci]..ebounds[ci + 1]` is disjoint across `ci in 0..nb`.
                let cs = unsafe { std::slice::from_raw_parts_mut(col_p.0.add(base), len_c) };
                // SAFETY: `ebounds[ci]..ebounds[ci + 1]` is disjoint across `ci in 0..nb`.
                let vs = unsafe { std::slice::from_raw_parts_mut(val_p.0.add(base), len_c) };
                let mut pair_buf = Vec::<(u32, f64)>::new();
                sort_rows(ptr, cs, vs, rbounds[ci], rbounds[ci + 1], base, &mut pair_buf);
            });
        }
    };
    if used_atomic_csr {
        sort_csr(&l_ptr, &mut l_col, &mut l_val);
    }
    crate::par::recycle_f64(raw_inv_sqrt_d);

    // Color-parallel D-ILU(0) diagonal rescaling + single-pass S_ls_bar construction using final `inv_sqrt_d`.
    let build_s_ls_bar = |inv_sqrt_d: &[f64], use_par: bool| -> Vec<f64> {
        if ks == 0 {
            return Vec::new();
        }
        let mut s_ls_u = crate::par::take_f64_uninit(nl * ks_pad)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl * ks_pad]);
        let small_iv = &inv_sqrt_d[nl..nl + ks];
        if use_par {
            let csz = nl.div_ceil(pool.threads()).max(1024);
            let nc = nl.div_ceil(csz);
            let sls_p = SyncMutPtr(s_ls_u.as_mut_ptr().cast::<f64>());
            crate::par::par_for_strided(pool, nc, |ci| {
                let _ = &sls_p;
                let r0 = ci * csz;
                let r1 = (r0 + csz).min(nl);
                for new_i in r0..r1 {
                    let old_i = perm[new_i] as usize;
                    let di = inv_sqrt_d[new_i];
                    let src = &raw_s_ls[old_i * ks..(old_i + 1) * ks];
                    let off = new_i * ks_pad;
                    for a in 0..ks {
                        // SAFETY: disjoint `new_i in r0..r1` within `0..nl`.
                        unsafe { *sls_p.0.add(off + a) = src[a] * di * small_iv[a] };
                    }
                    for a in ks..ks_pad {
                        // SAFETY: disjoint `new_i in r0..r1` within `0..nl`.
                        unsafe { *sls_p.0.add(off + a) = 0.0 };
                    }
                }
            });
        } else {
            for (new_i, &old_i_u32) in perm.iter().enumerate() {
                let old_i = old_i_u32 as usize;
                let di = inv_sqrt_d[new_i];
                let src = &raw_s_ls[old_i * ks..(old_i + 1) * ks];
                let dst = &mut s_ls_u[new_i * ks_pad..(new_i + 1) * ks_pad];
                for a in 0..ks {
                    dst[a].write(src[a] * di * small_iv[a]);
                }
                for slot in &mut dst[ks..ks_pad] {
                    slot.write(0.0);
                }
            }
        }
        // SAFETY: every slot of `0..nl * ks_pad` was written above.
        unsafe { crate::par::assume_init(s_ls_u) }
    };

    let mut pre_u_opt: Option<(Vec<u32>, Vec<u32>, Vec<f64>, Vec<u32>)> = None;
    let mut u_ic_val_pre: Option<Vec<f32>> = None;
    let mut pre_u_dilu_opt: Option<(Vec<u32>, Vec<u32>, Vec<f64>)> = None;
    let (c_mid, s_ls_bar, mut l_ic_val, ic0_meta, dilu_split, a0_dilu_tail) = if nl > 0 && !l_val.is_empty() {
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn dilu_row<const SPLIT: bool>(
            i: usize,
            l_ptr: &[u32],
            l_col: &[u32],
            lv_p: *mut f64,
            id_p: *mut f64,
            isq_p: *mut f64,
            cm_p: *mut f64,
            iv_p: *mut f64,
            alpha_neg: f64,
            alpha_pos: f64,
            d_min: f64,
            omega: f64,
        ) {
            let p0 = l_ptr[i] as usize;
            let p1 = l_ptr[i + 1] as usize;
            // SAFETY: caller guarantees `col < i` in color order already initialized and `i < nl`, `e < l_col.len()`.
            unsafe {
                let inv_d = if SPLIT {
                    let mut s_neg = 0.0f64;
                    let mut s_pos = 0.0f64;
                    for e in p0..p1 {
                        let col = l_col[e] as usize;
                        let v = *lv_p.add(e);
                        let term = (v * v) * *id_p.add(col);
                        if v < 0.0 {
                            s_neg += term;
                        } else {
                            s_pos += term;
                        }
                    }
                    omega / (1.0 - alpha_neg * s_neg - alpha_pos * s_pos).max(d_min)
                } else {
                    let mut s = 0.0f64;
                    for e in p0..p1 {
                        let col = l_col[e] as usize;
                        let v = *lv_p.add(e);
                        s += (v * v) * *id_p.add(col);
                    }
                    omega / (1.0 - alpha_neg * s).max(d_min)
                };
                let si = inv_d.sqrt();
                *id_p.add(i) = inv_d;
                *isq_p.add(i) = si;
                *cm_p.add(i) = inv_d - 2.0;
                *iv_p.add(i) *= si;
                for e in p0..p1 {
                    let col = l_col[e] as usize;
                    *lv_p.add(e) *= si * *isq_p.add(col);
                }
            }
        }

        #[inline(always)]
        unsafe fn ic0_dot4(
            q0: usize,
            q1: usize,
            lc_p: *const u32,
            lic_p: *const f32,
            acc_p: *const f32,
            col_bias: usize,
        ) -> f32 {
            if q0 >= q1 {
                return 0.0;
            }
            // SAFETY: caller guarantees `q0 <= q1 <= l_col.len()`, all indices >= col_bias, and mapped slots < acc capacity.
            unsafe {
                let mut d0 = 0.0f32;
                let mut d1 = 0.0f32;
                let mut d2 = 0.0f32;
                let mut d3 = 0.0f32;
                let mut q = q0;
                while q + 4 <= q1 {
                    let k0 = *lc_p.add(q) as usize - col_bias;
                    let k1 = *lc_p.add(q + 1) as usize - col_bias;
                    let k2 = *lc_p.add(q + 2) as usize - col_bias;
                    let k3 = *lc_p.add(q + 3) as usize - col_bias;
                    d0 += *lic_p.add(q) * *acc_p.add(k0);
                    d1 += *lic_p.add(q + 1) * *acc_p.add(k1);
                    d2 += *lic_p.add(q + 2) * *acc_p.add(k2);
                    d3 += *lic_p.add(q + 3) * *acc_p.add(k3);
                    q += 4;
                }
                let mut dot = (d0 + d1) + (d2 + d3);
                while q < q1 {
                    let k = *lc_p.add(q) as usize - col_bias;
                    dot += *lic_p.add(q) * *acc_p.add(k);
                    q += 1;
                }
                dot
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        unsafe fn ic0_dot_avx512(
            q0: usize,
            q1: usize,
            lc_p: *const u32,
            lic_p: *const f32,
            acc_p: *const f32,
        ) -> f32 {
            if q0 >= q1 {
                return 0.0;
            }
            // SAFETY: caller guarantees valid row/column bounds within `lc_p`, `lic_p`, and `acc_p`, and AVX-512+FMA.
            unsafe {
                let len = q1 - q0;
                if len < 4 {
                    let mut dot = *lic_p.add(q0) * *acc_p.add(*lc_p.add(q0) as usize);
                    if len >= 2 {
                        dot = (*lic_p.add(q0 + 1)).mul_add(*acc_p.add(*lc_p.add(q0 + 1) as usize), dot);
                        if len == 3 {
                            dot = (*lic_p.add(q0 + 2)).mul_add(*acc_p.add(*lc_p.add(q0 + 2) as usize), dot);
                        }
                    }
                    return dot;
                }
                // Tree-pack 4 random `acc_p` L2 loads via parallel depth-2 shuffles (`vunpcklps` + `vmovlhps`)
                // and fold contiguous 128-bit `lic_p` into `vfmadd231ps` (0 `vgatherdps`, 0 `vinsertps`, 0 `vblendps`).
                use std::arch::x86_64::*;
                macro_rules! load_tree4 {
                    ($q:expr) => {{
                        let k0 = *lc_p.add($q) as usize;
                        let k1 = *lc_p.add($q + 1) as usize;
                        let k2 = *lc_p.add($q + 2) as usize;
                        let k3 = *lc_p.add($q + 3) as usize;
                        let a01 = _mm_unpacklo_ps(_mm_load_ss(acc_p.add(k0)), _mm_load_ss(acc_p.add(k1)));
                        let a23 = _mm_unpacklo_ps(_mm_load_ss(acc_p.add(k2)), _mm_load_ss(acc_p.add(k3)));
                        _mm_movelh_ps(a01, a23)
                    }};
                }
                let mut q = q0;
                let mut v0 = _mm_mul_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q));
                let mut v1 = _mm_setzero_ps();
                q += 4;
                while q + 8 <= q1 {
                    v0 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q), v0);
                    v1 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q + 4)), load_tree4!(q + 4), v1);
                    q += 8;
                }
                if q + 4 <= q1 {
                    v1 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q), v1);
                    q += 4;
                }
                let v = _mm_add_ps(v0, v1);
                let s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
                let mut dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2)));
                while q < q1 {
                    dot = (*lic_p.add(q)).mul_add(*acc_p.add(*lc_p.add(q) as usize), dot);
                    q += 1;
                }
                dot
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        #[inline(never)]
        unsafe fn ic0_dot_avx512_outline(
            q0: usize,
            q1: usize,
            lc_p: *const u32,
            lic_p: *const f32,
            acc_p: *const f32,
        ) -> f32 {
            // SAFETY: caller guarantees valid row/column bounds within `lc_p`, `lic_p`, and `acc_p`, and AVX-512+FMA.
            unsafe { ic0_dot_avx512(q0, q1, lc_p, lic_p, acc_p) }
        }

        #[cfg(target_arch = "x86_64")]
        macro_rules! ic0_trim_range_avx2_m {
            ($q0:expr, $q1:expr, $first_col:expr, $last_col:expr, $lc_p:expr) => {{
                let mut qs = $q0;
                let mut qe = $q1;
                let fc = $first_col;
                let last_c = $last_col;
                let lc = $lc_p;
                let sign_flip = std::arch::x86_64::_mm256_set1_epi32(i32::MIN);
                if qe - qs >= 64 {
                    if *lc.add(qs) < fc {
                        let row_c = std::slice::from_raw_parts(lc.add(qs), qe - qs);
                        qs += row_c.partition_point(|&c| c < fc);
                    }
                } else {
                    while qs + 8 <= qe && *lc.add(qs + 7) < fc {
                        qs += 8;
                    }
                    if qs < qe && *lc.add(qs) < fc {
                        if qs + 8 <= qe {
                            let v = std::arch::x86_64::_mm256_xor_si256(
                                std::arch::x86_64::_mm256_loadu_si256(lc.add(qs).cast()),
                                sign_flip,
                            );
                            let vfc = std::arch::x86_64::_mm256_set1_epi32((fc ^ 0x8000_0000) as i32);
                            let lt = std::arch::x86_64::_mm256_movemask_ps(std::arch::x86_64::_mm256_castsi256_ps(
                                std::arch::x86_64::_mm256_cmpgt_epi32(vfc, v),
                            )) as u32;
                            let ge = (!lt) & 0xFF;
                            qs += if ge != 0 { ge.trailing_zeros() as usize } else { 8 };
                        } else {
                            while qs < qe && *lc.add(qs) < fc {
                                qs += 1;
                            }
                        }
                    }
                }
                if qs < qe && *lc.add(qe - 1) > last_c {
                    if qe - qs >= 64 {
                        let tail_c = std::slice::from_raw_parts(lc.add(qs), qe - qs);
                        qe = qs + tail_c.partition_point(|&c| c <= last_c);
                    } else {
                        while qe - qs > 8 && *lc.add(qe - 8) > last_c {
                            qe -= 8;
                        }
                        if qe - qs >= 8 {
                            let blk_start = qe - 8;
                            let v = std::arch::x86_64::_mm256_xor_si256(
                                std::arch::x86_64::_mm256_loadu_si256(lc.add(blk_start).cast()),
                                sign_flip,
                            );
                            let vlc = std::arch::x86_64::_mm256_set1_epi32((last_c ^ 0x8000_0000) as i32);
                            let gt = std::arch::x86_64::_mm256_movemask_ps(std::arch::x86_64::_mm256_castsi256_ps(
                                std::arch::x86_64::_mm256_cmpgt_epi32(v, vlc),
                            )) as u32;
                            let le = (!gt) & 0xFF;
                            qe = if le != 0 { blk_start + (32 - le.leading_zeros() as usize) } else { blk_start };
                        } else {
                            while qe > qs && *lc.add(qe - 1) > last_c {
                                qe -= 1;
                            }
                        }
                    }
                }
                (qs, qe)
            }};
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(always)]
        unsafe fn ic0_dot_avx2(
            q0: usize,
            q1: usize,
            lc_p: *const u32,
            lic_p: *const f32,
            acc_p: *const f32,
            col_bias: usize,
        ) -> f32 {
            if q0 >= q1 {
                return 0.0;
            }
            // SAFETY: caller guarantees valid row/column bounds within `lc_p`, `lic_p`, and `acc_p`, and AVX2+FMA.
            unsafe {
                let len = q1 - q0;
                if len < 4 {
                    let mut dot = *lic_p.add(q0) * *acc_p.add(*lc_p.add(q0) as usize - col_bias);
                    if len >= 2 {
                        dot = (*lic_p.add(q0 + 1)).mul_add(*acc_p.add(*lc_p.add(q0 + 1) as usize - col_bias), dot);
                        if len == 3 {
                            dot = (*lic_p.add(q0 + 2)).mul_add(*acc_p.add(*lc_p.add(q0 + 2) as usize - col_bias), dot);
                        }
                    }
                    return dot;
                }
                // Tree-pack 4 random `acc_p` L2 loads via parallel depth-2 shuffles (`vunpcklps` + `vmovlhps`)
                // and fold contiguous 128-bit `lic_p` into `vfmadd231ps` (0 `vinsertps`, 0 `vblendps`).
                use std::arch::x86_64::*;
                macro_rules! load_tree4 {
                    ($q:expr) => {{
                        let k0 = *lc_p.add($q) as usize - col_bias;
                        let k1 = *lc_p.add($q + 1) as usize - col_bias;
                        let k2 = *lc_p.add($q + 2) as usize - col_bias;
                        let k3 = *lc_p.add($q + 3) as usize - col_bias;
                        let a01 = _mm_unpacklo_ps(_mm_load_ss(acc_p.add(k0)), _mm_load_ss(acc_p.add(k1)));
                        let a23 = _mm_unpacklo_ps(_mm_load_ss(acc_p.add(k2)), _mm_load_ss(acc_p.add(k3)));
                        _mm_movelh_ps(a01, a23)
                    }};
                }
                let mut q = q0;
                let mut v0 = _mm_mul_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q));
                let mut v1 = _mm_setzero_ps();
                q += 4;
                while q + 8 <= q1 {
                    v0 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q), v0);
                    v1 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q + 4)), load_tree4!(q + 4), v1);
                    q += 8;
                }
                if q + 4 <= q1 {
                    v1 = _mm_fmadd_ps(_mm_loadu_ps(lic_p.add(q)), load_tree4!(q), v1);
                    q += 4;
                }
                let v = _mm_add_ps(v0, v1);
                let s2 = _mm_add_ps(v, _mm_movehl_ps(v, v));
                let mut dot = _mm_cvtss_f32(_mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2)));
                while q < q1 {
                    dot = (*lic_p.add(q)).mul_add(*acc_p.add(*lc_p.add(q) as usize - col_bias), dot);
                    q += 1;
                }
                dot
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_factor_row_prefix_avx2(
            p0: usize,
            pm: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) -> f32 {
            // SAFETY: caller guarantees `p0 <= pm <= l_ptr[nl]`, `l_col[p0..pm]` ascending and finalized.
            unsafe {
                let mut s_diag = 0.0f32;
                if p0 >= pm {
                    return 0.0;
                }
                let first_col = *lc_p.add(p0);
                {
                    let j0 = first_col as usize;
                    let val0 = *lv_p.add(p0) as f32;
                    *lic_p.add(p0) = val0;
                    let vs0 = val0 * *id_p.add(j0);
                    *acc_p.add(j0) = vs0;
                    s_diag += val0 * vs0;
                }
                if p0 + 1 < pm {
                    let j1 = *lc_p.add(p0 + 1) as usize;
                    let q0 = *lp_p.add(j1) as usize;
                    let q1 = *lp_p.add(j1 + 1) as usize;
                    let dot1 = if q0 < q1 && *lc_p.add(q0) <= first_col && *lc_p.add(q1 - 1) >= first_col {
                        let row_c = std::slice::from_raw_parts(lc_p.add(q0), q1 - q0);
                        if let Ok(off) = row_c.binary_search(&first_col) {
                            *lic_p.add(q0 + off) * *acc_p.add(first_col as usize)
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let val1 = (*lv_p.add(p0 + 1) as f32) - dot1;
                    *lic_p.add(p0 + 1) = val1;
                    let vs1 = val1 * *id_p.add(j1);
                    *acc_p.add(j1) = vs1;
                    s_diag += val1 * vs1;
                }
                for e in (p0 + 2)..pm {
                    if e + 2 < pm {
                        let jn = *lc_p.add(e + 2) as usize;
                        let qn = *lp_p.add(jn) as usize;
                        std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(lic_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(acc_p.add(jn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                    let j = *lc_p.add(e) as usize;
                    let q0 = *lp_p.add(j) as usize;
                    let q1 = *lp_p.add(j + 1) as usize;
                    let prev_col = *lc_p.add(e - 1);
                    let dot = if q0 == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(q0) > prev_col {
                        0.0
                    } else {
                        let (qs, qe) = ic0_trim_range_avx2_m!(q0, q1, first_col, prev_col, lc_p);
                        ic0_dot_avx2(qs, qe, lc_p, lic_p, acc_p, 0)
                    };
                    let val = (*lv_p.add(e) as f32) - dot;
                    *lic_p.add(e) = val;
                    let v_scaled = val * *id_p.add(j);
                    *acc_p.add(j) = v_scaled;
                    s_diag += val * v_scaled;
                }
                for e in p0..pm {
                    *acc_p.add(*lc_p.add(e) as usize) = 0.0;
                }
                s_diag
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_p2b_row_avx2(
            ti: usize,
            a0_tail: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            ls_p: *const u32,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) {
            let i = a0_tail + ti;
            // SAFETY: caller guarantees valid bounds for row `i` and disjoint tail output slots in `lic_p`.
            unsafe {
                let p0 = *lp_p.add(i) as usize;
                let pm = *ls_p.add(ti) as usize;
                let p1 = *lp_p.add(i + 1) as usize;
                if pm == p1 {
                    return;
                }
                if p0 < pm {
                    let first_col = *lc_p.add(p0);
                    let last_col = *lc_p.add(pm - 1);
                    for e in p0..pm {
                        let k = *lc_p.add(e) as usize;
                        *acc_p.add(k) = *lic_p.add(e) * *id_p.add(k);
                    }
                    for e in pm..p1 {
                        if e + 2 < p1 {
                            let jn = *lc_p.add(e + 2) as usize;
                            let qn = *lp_p.add(jn) as usize;
                            std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(lic_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                        let j = *lc_p.add(e) as usize;
                        let tj = j - a0_tail;
                        let q0 = *lp_p.add(j) as usize;
                        let qm = *ls_p.add(tj) as usize;
                        let dot = if q0 == qm || *lc_p.add(qm - 1) < first_col || *lc_p.add(q0) > last_col {
                            0.0
                        } else {
                            let (qs, qe) = ic0_trim_range_avx2_m!(q0, qm, first_col, last_col, lc_p);
                            ic0_dot_avx2(qs, qe, lc_p, lic_p, acc_p, 0)
                        };
                        *lic_p.add(e) = (*lv_p.add(e) as f32) - dot;
                    }
                    for e in p0..pm {
                        *acc_p.add(*lc_p.add(e) as usize) = 0.0;
                    }
                } else {
                    for e in pm..p1 {
                        *lic_p.add(e) = *lv_p.add(e) as f32;
                    }
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_stage3_avx2(
            tail_nv: usize,
            a0_tail: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            ls_p: *const u32,
            lic_p: *mut f32,
            id_p: *mut f32,
            isq_p: *mut f32,
            sdp_p: *const f32,
            acc_p: *mut f32,
        ) {
            const SHIFT: f32 = 0.01;
            const D_MIN: f32 = 0.005;
            // SAFETY: caller guarantees valid bounds for all `ti in 0..tail_nv` and zeroed `acc_p[0..tail_nv]`.
            unsafe {
                for ti in 0..tail_nv {
                    let i = a0_tail + ti;
                    let pm = *ls_p.add(ti) as usize;
                    let p1 = *lp_p.add(i + 1) as usize;
                    let mut s_diag = *sdp_p.add(ti);
                    let first_col = if pm < p1 { *lc_p.add(pm) } else { 0 };
                    for e in pm..p1 {
                        if e + 2 < p1 {
                            let jn = *lc_p.add(e + 2) as usize;
                            let qn = *ls_p.add(jn - a0_tail) as usize;
                            std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(lic_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                        let j = *lc_p.add(e) as usize;
                        let dot = if e == pm {
                            0.0
                        } else {
                            let tj = j - a0_tail;
                            let qm = *ls_p.add(tj) as usize;
                            let q1 = *lp_p.add(j + 1) as usize;
                            let last_col = *lc_p.add(e - 1);
                            if qm == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(qm) > last_col {
                                0.0
                            } else {
                                let (qs, qe) = ic0_trim_range_avx2_m!(qm, q1, first_col, last_col, lc_p);
                                ic0_dot_avx2(qs, qe, lc_p, lic_p, acc_p, a0_tail)
                            }
                        };
                        let val = *lic_p.add(e) - dot;
                        *lic_p.add(e) = val;
                        let kb = j - a0_tail;
                        let vs = val * *id_p.add(j);
                        *acc_p.add(kb) = vs;
                        s_diag += val * vs;
                    }
                    for e in pm..p1 {
                        *acc_p.add(*lc_p.add(e) as usize - a0_tail) = 0.0;
                    }
                    let di = ((1.0f32 + SHIFT) - s_diag).max(D_MIN);
                    let id = 1.0f32 / di;
                    *id_p.add(i) = id;
                    *isq_p.add(i) = id.sqrt();
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        macro_rules! ic0_trim_range_avx512_m {
            ($q0:expr, $q1:expr, $first_col:expr, $last_col:expr, $lc_p:expr) => {{
                let mut qs = $q0;
                let mut qe = $q1;
                let fc = $first_col;
                let last_c = $last_col;
                let lc = $lc_p;
                if qe - qs >= 64 {
                    if *lc.add(qs) < fc {
                        let row_c = std::slice::from_raw_parts(lc.add(qs), qe - qs);
                        qs += row_c.partition_point(|&c| c < fc);
                    }
                } else {
                    while qs + 16 <= qe && *lc.add(qs + 15) < fc {
                        qs += 16;
                    }
                    if qs < qe && *lc.add(qs) < fc {
                        let rem = (qe - qs).min(16);
                        let km: u16 = if rem == 16 { 0xFFFF } else { (1u16 << rem) - 1 };
                        let v = _mm512_maskz_loadu_epi32(km, lc.add(qs).cast::<i32>());
                        let ge_m = _mm512_mask_cmpge_epu32_mask(km, v, _mm512_set1_epi32(fc as i32));
                        if ge_m != 0 {
                            qs += ge_m.trailing_zeros() as usize;
                        } else {
                            qs = qe;
                        }
                    }
                }
                if qs < qe && *lc.add(qe - 1) > last_c {
                    if qe - qs >= 64 {
                        let tail_c = std::slice::from_raw_parts(lc.add(qs), qe - qs);
                        qe = qs + tail_c.partition_point(|&c| c <= last_c);
                    } else {
                        while qe - qs > 16 && *lc.add(qe - 16) > last_c {
                            qe -= 16;
                        }
                        let blk_len = (qe - qs).min(16);
                        let blk_start = qe - blk_len;
                        let km: u16 = if blk_len == 16 { 0xFFFF } else { (1u16 << blk_len) - 1 };
                        let v = _mm512_maskz_loadu_epi32(km, lc.add(blk_start).cast::<i32>());
                        let le_m = _mm512_mask_cmple_epu32_mask(km, v, _mm512_set1_epi32(last_c as i32));
                        if le_m != 0 {
                            qe = blk_start + (16 - le_m.leading_zeros() as usize);
                        } else {
                            qe = blk_start;
                        }
                    }
                }
                (qs, qe)
            }};
        }

        #[cfg(target_arch = "x86_64")]
        macro_rules! ic0_dot_zmm_direct_m {
            ($qs:expr, $qe:expr, $lc_p:expr, $lic_p:expr, $cur_c:expr, $cur_v:expr, $n_cur:expr) => {{
                let qs_v = $qs;
                let qe_v = $qe;
                let lc = $lc_p;
                let lic = $lic_p;
                let cur_c_p = $cur_c;
                let cur_v_p = $cur_v;
                let n_c = $n_cur;
                let len_q = qe_v - qs_v;
                let kq: u16 = if len_q == 16 { 0xFFFF } else { (1u16 << len_q) - 1 };
                let vq = _mm512_maskz_loadu_epi32(kq, lc.add(qs_v).cast::<i32>());
                let mut any_m: u16 = 0;
                let mut v_matched = _mm512_setzero_ps();
                for t in 0..n_c {
                    let m = _mm512_mask_cmpeq_epi32_mask(kq, vq, _mm512_set1_epi32(*cur_c_p.add(t) as i32));
                    any_m |= m;
                    v_matched = _mm512_mask_mov_ps(v_matched, m, _mm512_set1_ps(*cur_v_p.add(t)));
                }
                if any_m == 0 {
                    0.0f32
                } else {
                    let vl = _mm512_maskz_loadu_ps(any_m, lic.add(qs_v));
                    let vp = _mm512_mul_ps(vl, v_matched);
                    let s256 = _mm256_add_ps(_mm512_castps512_ps256(vp), _mm512_extractf32x8_ps::<1>(vp));
                    let s128 = _mm_add_ps(_mm256_castps256_ps128(s256), _mm256_extractf128_ps::<1>(s256));
                    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
                    _mm_cvtss_f32(_mm_add_ss(s64, _mm_movehdup_ps(s64)))
                }
            }};
        }

        #[inline(never)]
        unsafe fn ic0_scatter_acc_scalar(acc_p: *mut f32, cols: *const u32, vals: *const f32, len: usize) {
            // SAFETY: caller guarantees `cols`/`vals` cover `len` entries and every `cols[t] < nl` for `acc_p`.
            unsafe {
                for t in 0..len {
                    *acc_p.add(*cols.add(t) as usize) = *vals.add(t);
                }
            }
        }

        #[inline(never)]
        unsafe fn ic0_zero_acc_scalar(acc_p: *mut f32, cols: *const u32, len: usize) {
            // SAFETY: caller guarantees `cols` covers `len` entries and every `cols[t] < nl` for `acc_p`.
            unsafe {
                for t in 0..len {
                    *acc_p.add(*cols.add(t) as usize) = 0.0;
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_factor_row_prefix_wide_avx512(
            p0: usize,
            pm: usize,
            first_col: u32,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) -> f32 {
            use std::arch::x86_64::*;
            // SAFETY: caller guarantees `p0 < pm <= l_ptr[nl]`, `l_col[p0..pm]` ascending and finalized,
            // `first_col == *lc_p.add(p0)`, and AVX-512+FMA.
            unsafe {
                let j0 = first_col as usize;
                let val0 = *lv_p.add(p0) as f32;
                *lic_p.add(p0) = val0;
                let vs0 = val0 * *id_p.add(j0);
                *acc_p.add(j0) = vs0;
                let mut s_diag = val0 * vs0;
                if p0 + 1 < pm {
                    let j1 = *lc_p.add(p0 + 1) as usize;
                    let q0 = *lp_p.add(j1) as usize;
                    let q1 = *lp_p.add(j1 + 1) as usize;
                    let dot1 = if q0 < q1 && *lc_p.add(q0) <= first_col && *lc_p.add(q1 - 1) >= first_col {
                        let len_q = q1 - q0;
                        if len_q <= 16 {
                            let kq: u16 = if len_q == 16 { 0xFFFF } else { (1u16 << len_q) - 1 };
                            let vq = _mm512_maskz_loadu_epi32(kq, lc_p.add(q0).cast::<i32>());
                            let m = _mm512_mask_cmpeq_epi32_mask(kq, vq, _mm512_set1_epi32(first_col as i32));
                            if m != 0 {
                                *lic_p.add(q0 + m.trailing_zeros() as usize) * vs0
                            } else {
                                0.0
                            }
                        } else {
                            let row_c = std::slice::from_raw_parts(lc_p.add(q0), len_q);
                            if let Ok(off) = row_c.binary_search(&first_col) {
                                *lic_p.add(q0 + off) * vs0
                            } else {
                                0.0
                            }
                        }
                    } else {
                        0.0
                    };
                    let val1 = (*lv_p.add(p0 + 1) as f32) - dot1;
                    *lic_p.add(p0 + 1) = val1;
                    let vs1 = val1 * *id_p.add(j1);
                    *acc_p.add(j1) = vs1;
                    s_diag += val1 * vs1;
                }
                for e in (p0 + 2)..pm {
                    if e + 2 < pm {
                        let jn = *lc_p.add(e + 2) as usize;
                        let qn = *lp_p.add(jn) as usize;
                        _mm_prefetch(lc_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(lic_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(acc_p.add(jn).cast::<i8>(), _MM_HINT_T0);
                    }
                    let j = *lc_p.add(e) as usize;
                    let q0 = *lp_p.add(j) as usize;
                    let q1 = *lp_p.add(j + 1) as usize;
                    let prev_col = *lc_p.add(e - 1);
                    let dot = if q0 == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(q0) > prev_col {
                        0.0
                    } else {
                        let (qs, qe) = ic0_trim_range_avx512_m!(q0, q1, first_col, prev_col, lc_p);
                        ic0_dot_avx512(qs, qe, lc_p, lic_p, acc_p)
                    };
                    let val = (*lv_p.add(e) as f32) - dot;
                    *lic_p.add(e) = val;
                    let v_scaled = val * *id_p.add(j);
                    *acc_p.add(j) = v_scaled;
                    s_diag += val * v_scaled;
                }
                ic0_zero_acc_scalar(acc_p, lc_p.add(p0), pm - p0);
                s_diag
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_p2b_row_wide_avx512(
            p0: usize,
            pm: usize,
            p1: usize,
            a0_tail: usize,
            first_col: u32,
            last_col: u32,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            ls_p: *const u32,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) {
            use std::arch::x86_64::*;
            // SAFETY: caller guarantees valid bounds for row `i`, `p0 < pm < p1`, exclusive `acc_p` scratch, and AVX-512+FMA.
            unsafe {
                for e in p0..pm {
                    let k = *lc_p.add(e) as usize;
                    *acc_p.add(k) = *lic_p.add(e) * *id_p.add(k);
                }
                for e in pm..p1 {
                    if e + 2 < p1 {
                        let jn = *lc_p.add(e + 2) as usize;
                        let qn = *lp_p.add(jn) as usize;
                        _mm_prefetch(lc_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                        _mm_prefetch(lic_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                    }
                    let j = *lc_p.add(e) as usize;
                    let tj = j - a0_tail;
                    let q0 = *lp_p.add(j) as usize;
                    let qm = *ls_p.add(tj) as usize;
                    let dot = if q0 == qm || *lc_p.add(qm - 1) < first_col || *lc_p.add(q0) > last_col {
                        0.0
                    } else {
                        let (qs, qe) = ic0_trim_range_avx512_m!(q0, qm, first_col, last_col, lc_p);
                        ic0_dot_avx512(qs, qe, lc_p, lic_p, acc_p)
                    };
                    *lic_p.add(e) = (*lv_p.add(e) as f32) - dot;
                }
                ic0_zero_acc_scalar(acc_p, lc_p.add(p0), pm - p0);
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_factor_row_prefix_avx512(
            p0: usize,
            pm: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) -> f32 {
            use std::arch::x86_64::*;
            // SAFETY: caller guarantees `p0 <= pm <= l_ptr[nl]`, `l_col[p0..pm]` ascending and finalized.
            unsafe {
                let row_len = pm - p0;
                if row_len == 0 {
                    return 0.0;
                }
                let first_col = *lc_p.add(p0);
                if row_len == 1 {
                    let j0 = first_col as usize;
                    let val0 = *lv_p.add(p0) as f32;
                    *lic_p.add(p0) = val0;
                    return val0 * (val0 * *id_p.add(j0));
                }
                if row_len == 2 {
                    let j0 = first_col as usize;
                    let val0 = *lv_p.add(p0) as f32;
                    *lic_p.add(p0) = val0;
                    let vs0 = val0 * *id_p.add(j0);
                    let j1 = *lc_p.add(p0 + 1) as usize;
                    let q0 = *lp_p.add(j1) as usize;
                    let q1 = *lp_p.add(j1 + 1) as usize;
                    let dot1 = if q0 < q1 && *lc_p.add(q0) <= first_col && *lc_p.add(q1 - 1) >= first_col {
                        let len_q = q1 - q0;
                        if len_q <= 16 {
                            let kq: u16 = if len_q == 16 { 0xFFFF } else { (1u16 << len_q) - 1 };
                            let vq = _mm512_maskz_loadu_epi32(kq, lc_p.add(q0).cast::<i32>());
                            let m = _mm512_mask_cmpeq_epi32_mask(kq, vq, _mm512_set1_epi32(first_col as i32));
                            if m != 0 {
                                *lic_p.add(q0 + m.trailing_zeros() as usize) * vs0
                            } else {
                                0.0
                            }
                        } else {
                            let row_c = std::slice::from_raw_parts(lc_p.add(q0), len_q);
                            if let Ok(off) = row_c.binary_search(&first_col) {
                                *lic_p.add(q0 + off) * vs0
                            } else {
                                0.0
                            }
                        }
                    } else {
                        0.0
                    };
                    let val1 = (*lv_p.add(p0 + 1) as f32) - dot1;
                    *lic_p.add(p0 + 1) = val1;
                    return val0 * vs0 + val1 * (val1 * *id_p.add(j1));
                }
                let mut s_diag = 0.0f32;
                if row_len <= 16 {
                    let mut cur_c = std::mem::MaybeUninit::<[u32; 16]>::uninit();
                    let mut cur_v = std::mem::MaybeUninit::<[f32; 16]>::uninit();
                    let cur_c_p = cur_c.as_mut_ptr().cast::<u32>();
                    let cur_v_p = cur_v.as_mut_ptr().cast::<f32>();
                    let mut acc_dirty = false;
                    for e in p0..pm {
                        if e + 2 < pm {
                            let jn = *lc_p.add(e + 2) as usize;
                            let qn = *lp_p.add(jn) as usize;
                            _mm_prefetch(lc_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                            _mm_prefetch(lic_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                        }
                        let idx = e - p0;
                        let j = *lc_p.add(e) as usize;
                        let dot = if idx == 0 {
                            0.0
                        } else if idx == 1 {
                            let q0 = *lp_p.add(j) as usize;
                            let q1 = *lp_p.add(j + 1) as usize;
                            if q0 < q1 && *lc_p.add(q0) <= first_col && *lc_p.add(q1 - 1) >= first_col {
                                let len_q = q1 - q0;
                                if len_q <= 16 {
                                    let kq: u16 = if len_q == 16 { 0xFFFF } else { (1u16 << len_q) - 1 };
                                    let vq = _mm512_maskz_loadu_epi32(kq, lc_p.add(q0).cast::<i32>());
                                    let m = _mm512_mask_cmpeq_epi32_mask(kq, vq, _mm512_set1_epi32(first_col as i32));
                                    if m != 0 {
                                        *lic_p.add(q0 + m.trailing_zeros() as usize) * *cur_v_p
                                    } else {
                                        0.0
                                    }
                                } else {
                                    let row_c = std::slice::from_raw_parts(lc_p.add(q0), len_q);
                                    if let Ok(off) = row_c.binary_search(&first_col) {
                                        *lic_p.add(q0 + off) * *cur_v_p
                                    } else {
                                        0.0
                                    }
                                }
                            } else {
                                0.0
                            }
                        } else {
                            let q0 = *lp_p.add(j) as usize;
                            let q1 = *lp_p.add(j + 1) as usize;
                            let prev_col = *lc_p.add(e - 1);
                            if q0 == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(q0) > prev_col {
                                0.0
                            } else {
                                let (qs, qe) = ic0_trim_range_avx512_m!(q0, q1, first_col, prev_col, lc_p);
                                if qs >= qe {
                                    0.0
                                } else {
                                    let len_q = qe - qs;
                                    if !acc_dirty && idx <= 4 && len_q <= 16 {
                                        ic0_dot_zmm_direct_m!(qs, qe, lc_p, lic_p, cur_c_p, cur_v_p, idx)
                                    } else if !acc_dirty && len_q <= 4 {
                                        ic0_dot_zmm_direct_m!(0, idx, cur_c_p, cur_v_p, lc_p.add(qs), lic_p.add(qs), len_q)
                                    } else {
                                        if !acc_dirty {
                                            ic0_scatter_acc_scalar(acc_p, cur_c_p, cur_v_p, idx);
                                            acc_dirty = true;
                                        }
                                        ic0_dot_avx512_outline(qs, qe, lc_p, lic_p, acc_p)
                                    }
                                }
                            }
                        };
                        let val = (*lv_p.add(e) as f32) - dot;
                        *lic_p.add(e) = val;
                        let v_scaled = val * *id_p.add(j);
                        *cur_c_p.add(idx) = j as u32;
                        *cur_v_p.add(idx) = v_scaled;
                        if acc_dirty {
                            *acc_p.add(j) = v_scaled;
                        }
                        s_diag += val * v_scaled;
                    }
                    if acc_dirty {
                        ic0_zero_acc_scalar(acc_p, lc_p.add(p0), pm - p0);
                    }
                    s_diag
                } else {
                    ic0_factor_row_prefix_wide_avx512(p0, pm, first_col, lp_p, lc_p, lv_p, lic_p, id_p, acc_p)
                }
            }
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
        #[inline(never)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_p2b_row_avx512(
            ti: usize,
            a0_tail: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            ls_p: *const u32,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) {
            use std::arch::x86_64::*;
            let i = a0_tail + ti;
            // SAFETY: caller guarantees valid bounds for row `i` and disjoint tail output slots in `lic_p`.
            unsafe {
                let p0 = *lp_p.add(i) as usize;
                let pm = *ls_p.add(ti) as usize;
                let p1 = *lp_p.add(i + 1) as usize;
                if pm == p1 {
                    return;
                }
                if p0 < pm {
                    let first_col = *lc_p.add(p0);
                    let last_col = *lc_p.add(pm - 1);
                    let n_cur = pm - p0;
                    if n_cur <= 4 {
                        let mut cur_v = std::mem::MaybeUninit::<[f32; 4]>::uninit();
                        let cur_c_p = lc_p.add(p0);
                        let cur_v_p = cur_v.as_mut_ptr().cast::<f32>();
                        macro_rules! init_cur_v {
                            ($t:expr) => {
                                *cur_v_p.add($t) = *lic_p.add(p0 + $t) * *id_p.add(*cur_c_p.add($t) as usize);
                            };
                        }
                        match n_cur {
                            1 => {
                                init_cur_v!(0);
                            }
                            2 => {
                                init_cur_v!(0);
                                init_cur_v!(1);
                            }
                            3 => {
                                init_cur_v!(0);
                                init_cur_v!(1);
                                init_cur_v!(2);
                            }
                            _ => {
                                init_cur_v!(0);
                                init_cur_v!(1);
                                init_cur_v!(2);
                                init_cur_v!(3);
                            }
                        }
                        let mut acc_dirty = false;
                        for e in pm..p1 {
                            if e + 2 < p1 {
                                let jn = *lc_p.add(e + 2) as usize;
                                let qn = *lp_p.add(jn) as usize;
                                _mm_prefetch(lc_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                                _mm_prefetch(lic_p.add(qn).cast::<i8>(), _MM_HINT_T0);
                            }
                            let j = *lc_p.add(e) as usize;
                            let tj = j - a0_tail;
                            let q0 = *lp_p.add(j) as usize;
                            let qm = *ls_p.add(tj) as usize;
                            let dot = if q0 == qm || *lc_p.add(qm - 1) < first_col || *lc_p.add(q0) > last_col {
                                0.0
                            } else {
                                let (qs, qe) = ic0_trim_range_avx512_m!(q0, qm, first_col, last_col, lc_p);
                                if qs >= qe {
                                    0.0
                                } else if !acc_dirty && qe - qs <= 16 {
                                    ic0_dot_zmm_direct_m!(qs, qe, lc_p, lic_p, cur_c_p, cur_v_p, n_cur)
                                } else {
                                    if !acc_dirty {
                                        for t in 0..n_cur {
                                            *acc_p.add(*cur_c_p.add(t) as usize) = *cur_v_p.add(t);
                                        }
                                        acc_dirty = true;
                                    }
                                    ic0_dot_avx512_outline(qs, qe, lc_p, lic_p, acc_p)
                                }
                            };
                            *lic_p.add(e) = (*lv_p.add(e) as f32) - dot;
                        }
                        if acc_dirty {
                            for e in p0..pm {
                                *acc_p.add(*lc_p.add(e) as usize) = 0.0;
                            }
                        }
                    } else {
                        ic0_p2b_row_wide_avx512(
                            p0, pm, p1, a0_tail, first_col, last_col, lp_p, lc_p, lv_p, ls_p, lic_p, id_p, acc_p,
                        );
                    }
                } else {
                    for e in pm..p1 {
                        *lic_p.add(e) = *lv_p.add(e) as f32;
                    }
                }
            }
        }

        #[cold]
        #[inline(never)]
        fn dilu_reserve_cold<T>(v: &mut Vec<T>, need: usize) {
            let cap = v.capacity();
            if cap < need {
                v.reserve(need - v.len());
            }
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn dilu_stage2a_row<const SPLIT: bool>(
            ti: usize,
            a0_dilu_tail: usize,
            l_ptr: &[u32],
            lc_p: *mut u32,
            lv_p: *mut f64,
            id_p: *const f64,
            ds_p: *mut u32,
            snp_p: *mut f64,
            spp_p: *mut f64,
            suf_c: &mut Vec<u32>,
            suf_v: &mut Vec<f64>,
        ) {
            let i = a0_dilu_tail + ti;
            // SAFETY: caller ensures valid row slice `p0..p1` for `i < nl`, `col < a0_dilu_tail` complete,
            // and `suf_c/suf_v` reserve at least `p1 - p0` elements when needed.
            unsafe {
                let p0 = *l_ptr.get_unchecked(i) as usize;
                let p1 = *l_ptr.get_unchecked(i + 1) as usize;
                let max_deg = p1 - p0;
                if suf_c.capacity() < max_deg {
                    dilu_reserve_cold(suf_c, max_deg);
                }
                if suf_v.capacity() < max_deg {
                    dilu_reserve_cold(suf_v, max_deg);
                }
                let sc_p = suf_c.as_mut_ptr();
                let sv_p = suf_v.as_mut_ptr();
                let mut suf_len = 0usize;
                let mut w = p0;
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for e in p0..p1 {
                    let col = *lc_p.add(e) as usize;
                    let v = *lv_p.add(e);
                    if col < a0_dilu_tail {
                        *lc_p.add(w) = col as u32;
                        *lv_p.add(w) = v;
                        w += 1;
                        let term = (v * v) * *id_p.add(col);
                        if SPLIT {
                            if v < 0.0 {
                                s0 += term;
                            } else {
                                s1 += term;
                            }
                        } else {
                            s0 += term;
                        }
                    } else {
                        *sc_p.add(suf_len) = col as u32;
                        *sv_p.add(suf_len) = v;
                        suf_len += 1;
                    }
                }
                std::ptr::copy_nonoverlapping(sc_p, lc_p.add(w), suf_len);
                std::ptr::copy_nonoverlapping(sv_p, lv_p.add(w), suf_len);
                *ds_p.add(ti) = w as u32;
                *snp_p.add(ti) = s0;
                if SPLIT {
                    *spp_p.add(ti) = s1;
                }
            }
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_factor_row_prefix(
            p0: usize,
            pm: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) -> f32 {
            // SAFETY: `p0 <= pm <= l_ptr[nl]`, `l_col[p0..pm]` ascending and already finalized.
            unsafe {
                let mut s_diag = 0.0f32;
                let first_col = if p0 < pm { *lc_p.add(p0) } else { 0 };
                for e in p0..pm {
                    #[cfg(target_arch = "x86_64")]
                    if e + 2 < pm {
                        let jn = *lc_p.add(e + 2) as usize;
                        let qn = *lp_p.add(jn) as usize;
                        std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(lic_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        std::arch::x86_64::_mm_prefetch(acc_p.add(jn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                    }
                    let j = *lc_p.add(e) as usize;
                    let dot = if e == p0 {
                        0.0
                    } else if e == p0 + 1 {
                        let q0 = *lp_p.add(j) as usize;
                        let q1 = *lp_p.add(j + 1) as usize;
                        if q0 < q1 && *lc_p.add(q0) <= first_col && *lc_p.add(q1 - 1) >= first_col {
                            let row_c = std::slice::from_raw_parts(lc_p.add(q0), q1 - q0);
                            if let Ok(off) = row_c.binary_search(&first_col) {
                                *lic_p.add(q0 + off) * *acc_p.add(first_col as usize)
                            } else {
                                0.0
                            }
                        } else {
                            0.0
                        }
                    } else {
                        let q0 = *lp_p.add(j) as usize;
                        let q1 = *lp_p.add(j + 1) as usize;
                        let prev_col = *lc_p.add(e - 1);
                        if q0 == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(q0) > prev_col {
                            0.0
                        } else {
                            let mut qs = q0;
                            let mut qe = q1;
                            if qe - qs >= 16 {
                                if *lc_p.add(qs) < first_col {
                                    let row_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                    qs += row_c.partition_point(|&c| c < first_col);
                                }
                                if qs < qe && *lc_p.add(qe - 1) > prev_col {
                                    let tail_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                    qe = qs + tail_c.partition_point(|&c| c <= prev_col);
                                }
                            }
                            ic0_dot4(qs, qe, lc_p, lic_p, acc_p, 0)
                        }
                    };
                    let val = (*lv_p.add(e) as f32) - dot;
                    *lic_p.add(e) = val;
                    let v_scaled = val * *id_p.add(j);
                    *acc_p.add(j) = v_scaled;
                    s_diag += val * v_scaled;
                }
                for e in p0..pm {
                    *acc_p.add(*lc_p.add(e) as usize) = 0.0;
                }
                s_diag
            }
        }

        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        unsafe fn ic0_p2b_row(
            ti: usize,
            a0_tail: usize,
            lp_p: *const u32,
            lc_p: *const u32,
            lv_p: *const f64,
            ls_p: *const u32,
            lic_p: *mut f32,
            id_p: *const f32,
            acc_p: *mut f32,
        ) {
            let i = a0_tail + ti;
            // SAFETY: caller guarantees valid bounds for row `i` and disjoint tail row `i` output slots in `lic_p`.
            unsafe {
                let p0 = *lp_p.add(i) as usize;
                let pm = *ls_p.add(ti) as usize;
                let p1 = *lp_p.add(i + 1) as usize;
                if pm == p1 {
                    return;
                }
                if p0 < pm {
                    let first_col = *lc_p.add(p0);
                    let last_col = *lc_p.add(pm - 1);
                    for e in p0..pm {
                        let k = *lc_p.add(e) as usize;
                        *acc_p.add(k) = *lic_p.add(e) * *id_p.add(k);
                    }
                    for e in pm..p1 {
                        #[cfg(target_arch = "x86_64")]
                        if e + 2 < p1 {
                            let jn = *lc_p.add(e + 2) as usize;
                            let qn = *lp_p.add(jn) as usize;
                            std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                            std::arch::x86_64::_mm_prefetch(lic_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                        }
                        let j = *lc_p.add(e) as usize;
                        let tj = j - a0_tail;
                        let q0 = *lp_p.add(j) as usize;
                        let qm = *ls_p.add(tj) as usize;
                        let dot = if q0 == qm || *lc_p.add(qm - 1) < first_col || *lc_p.add(q0) > last_col {
                            0.0
                        } else {
                            let mut qs = q0;
                            let mut qe = qm;
                            if qe - qs >= 16 {
                                if *lc_p.add(qs) < first_col {
                                    let row_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                    qs += row_c.partition_point(|&c| c < first_col);
                                }
                                if qs < qe && *lc_p.add(qe - 1) > last_col {
                                    let tail_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                    qe = qs + tail_c.partition_point(|&c| c <= last_col);
                                }
                            }
                            ic0_dot4(qs, qe, lc_p, lic_p, acc_p, 0)
                        };
                        *lic_p.add(e) = (*lv_p.add(e) as f32) - dot;
                    }
                    for e in p0..pm {
                        *acc_p.add(*lc_p.add(e) as usize) = 0.0;
                    }
                } else {
                    for e in pm..p1 {
                        *lic_p.add(e) = *lv_p.add(e) as f32;
                    }
                }
            }
        }

        let pos_frac = if is_m_matrix {
            0.0
        } else {
            let sum_chunks_pos = || {
                let raw = crate::par::sum_chunks(pool, l_val.len(), 4096, 2, |range, acc| {
                    for &v in &l_val[range] {
                        let v2 = v * v;
                        acc[1] += v2;
                        if v > 0.0 {
                            acc[0] += v2;
                        }
                    }
                });
                raw[0] / raw[1].max(1e-30)
            };
            if let Some((pv2, tv2)) = fused_v2 {
                let pf = pv2 / tv2.max(1e-30);
                if (pf - 0.05).abs() >= 1e-8 && (pf - 0.25).abs() >= 1e-8 {
                    pf
                } else {
                    sum_chunks_pos()
                }
            } else {
                sum_chunks_pos()
            }
        };
        let try_ic0 = allow_ic0 && all_pos_d && !is_m_matrix && pos_frac >= 0.25 && (4_096..=262_144).contains(&nl) && l_val.len() <= 1_000_000;
        let use_ic0 = if try_ic0 {
            let work_lu: u64 = if let Some(wl) = fused_work_lu {
                wl
            } else if let Some(ref ud) = u_deg_serial {
                (0..nl).map(|j| ((l_ptr[j + 1] - l_ptr[j]) as u64) * (ud[j] as u64)).sum()
            } else if pool.threads() > 1 && l_col.len() >= 65_536 {
                let nc = l_col.len().div_ceil(32_768);
                let parts = crate::par::par_map_strided(pool, nc, |ci| {
                    let e0 = ci * 32_768;
                    let e1 = (e0 + 32_768).min(l_col.len());
                    let mut s = 0u64;
                    for &c in &l_col[e0..e1] {
                        let cu = c as usize;
                        s += (l_ptr[cu + 1] - l_ptr[cu]) as u64;
                    }
                    s
                });
                parts.into_iter().sum::<u64>()
            } else {
                let mut s = 0u64;
                for &c in &l_col {
                    let cu = c as usize;
                    s += (l_ptr[cu + 1] - l_ptr[cu]) as u64;
                }
                s
            };
            work_lu <= 30_000_000
        } else {
            false
        };

        if use_ic0 {
            let mut ic0_par_c = 0usize;
            while ic0_par_c < ncolors && (col_off[ic0_par_c + 1] - col_off[ic0_par_c]) >= 16 {
                ic0_par_c += 1;
            }
            let a0_tail = col_off[ic0_par_c] as usize;
            let tail_nv = nl - a0_tail;
            let use_par = pool.threads() > 1 && nl >= 4096;
            let nnz_l = l_col.len();

            let ic0_lsplit = if !used_atomic_csr && pool.threads() <= 1 {
                let (u_ptr_ic, u_col_ic, u_val_ic, _) = transpose_csr_serial(
                    nl,
                    &l_ptr,
                    &l_col,
                    &l_val,
                    TransposePos::None,
                    u_deg_serial.as_deref(),
                    None,
                );
                if let Some(ud) = u_deg_serial.take() {
                    crate::par::recycle_u32(ud);
                }
                let (_l_ptr_s, l_col_s, l_val_s, u_to_l_opt) = transpose_csr_serial(
                    nl,
                    &u_ptr_ic,
                    &u_col_ic,
                    &u_val_ic,
                    TransposePos::SrcToDst,
                    None,
                    Some(&l_ptr),
                );
                crate::par::recycle_u32(l_col);
                crate::par::recycle_f64(l_val);
                l_col = l_col_s;
                l_val = l_val_s;
                pre_u_opt = Some((u_ptr_ic, u_col_ic, u_val_ic, u_to_l_opt.expect("SrcToDst")));
                None
            } else if !used_atomic_csr && pool.threads() > 1 && nl < 131_072 && nnz_l >= 32_768 && {
                let max_nt_t = pool.threads().min(if nnz_l < 100_000 { 4 } else if nl < 100_000 || nnz_l < 300_000 { 8 } else { 12 });
                let nt_t = max_nt_t.min(nl.div_ceil(1024).max(1));
                pool.rayon().is_some_and(|rp| rp.current_num_threads() >= nt_t)
            } {
                let max_nt_t = pool.threads().min(if nnz_l < 100_000 { 4 } else if nl < 100_000 || nnz_l < 300_000 { 8 } else { 12 });
                let nt_t = max_nt_t.min(nl.div_ceil(1024).max(1));
                assert!(
                    l_ptr.len() > nl
                        && (nl == 0 || l_ptr[0] == 0)
                        && l_col.len() >= nnz_l
                        && l_val.len() >= nnz_l
                        && l_ptr[..=nl].windows(2).all(|w| w[0] <= w[1])
                );
                let mut vb_l = Vec::with_capacity(nt_t + 1);
                vb_l.push(0usize);
                for t in 1..nt_t {
                    let target = (t * nnz_l) / nt_t;
                    vb_l.push(l_ptr[..nl].partition_point(|&p| (p as usize) < target).min(nl));
                }
                vb_l.push(nl);

                let mut deg_bufs_u = crate::par::take_u32_uninit_batch(nt_t, nl)
                    .unwrap_or_else(|_| (0..nt_t).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
                let deg_ptrs: Vec<SyncMutU32Ptr> = deg_bufs_u
                    .iter_mut()
                    .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                    .collect();
                let mut u_ptr = vec![0u32; nl + 1];
                let mut l_ptr_chk = vec![0u32; nl + 1];
                let mut u_col_u = crate::par::take_u32_uninit(nnz_l)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz_l]);
                let mut u_val_u = crate::par::take_f64_uninit(nnz_l)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nnz_l]);
                let mut l_col_s_u = crate::par::take_u32_uninit(nnz_l)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz_l]);
                let mut l_val_s_u = crate::par::take_f64_uninit(nnz_l)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nnz_l]);
                let mut u_to_l_pos_u = crate::par::take_u32_uninit(nnz_l)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz_l]);
                let mut ic0_lsplit_u = crate::par::take_u32_uninit(tail_nv)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tail_nv]);

                let u_ptr_p = SyncMutU32Ptr(u_ptr.as_mut_ptr());
                let l_ptr_chk_p = SyncMutU32Ptr(l_ptr_chk.as_mut_ptr());
                let u_col_p = SyncMutU32Ptr(u_col_u.as_mut_ptr().cast::<u32>());
                let u_val_p = SyncMutPtr(u_val_u.as_mut_ptr().cast::<f64>());
                let l_col_s_p = SyncMutU32Ptr(l_col_s_u.as_mut_ptr().cast::<u32>());
                let l_val_s_p = SyncMutPtr(l_val_s_u.as_mut_ptr().cast::<f64>());
                let u_to_l_pos_p = SyncMutU32Ptr(u_to_l_pos_u.as_mut_ptr().cast::<u32>());
                let ic0_ls_p = SyncMutU32Ptr(ic0_lsplit_u.as_mut_ptr().cast::<u32>());

                let bar = SpinBarrier::new(nt_t);
                let tot_chk1 = AtomicUsize::new(0);
                let tot_chk2 = AtomicUsize::new(0);
                let bad_col = AtomicBool::new(false);
                let chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
                let vb_u_arr: [AtomicUsize; 33] = std::array::from_fn(|_| AtomicUsize::new(0));
                let rp = pool.rayon().expect("checked");
                rp.broadcast(|bctx| {
                    let t = bctx.index();
                    if t < nt_t {
                        let _ = (&deg_ptrs, &u_ptr_p, &l_ptr_chk_p, &u_col_p, &u_val_p, &l_col_s_p, &l_val_s_p, &u_to_l_pos_p, &ic0_ls_p);
                        // SAFETY: `t < nt_t <= 12 <= 32`, `deg_ptrs[t]` owns `nl` u32s, `l_ptr`/`l_col`/`l_val` bounds verified above,
                        // and each pass verifies `< nl` before barrier-synchronized prefix sum and disjoint cursor scatter.
                        unsafe {
                            let d_p = deg_ptrs[t].0;
                            std::ptr::write_bytes(d_p, 0, nl);
                            let lc_p = l_col.as_ptr();
                            let lv_p = l_val.as_ptr();
                            let e0 = *l_ptr.get_unchecked(vb_l[t]) as usize;
                            let e1 = *l_ptr.get_unchecked(vb_l[t + 1]) as usize;
                            for e in e0..e1 {
                                let cu = *lc_p.add(e) as usize;
                                if cu >= nl {
                                    bad_col.store(true, Ordering::Relaxed);
                                    break;
                                }
                                *d_p.add(cu) += 1;
                            }
                            if nt_t > 1 {
                                bar.wait();
                            }
                            if bad_col.load(Ordering::Relaxed) {
                                return;
                            }
                            broadcast_prefix_sum_parts(t, nt_t, nl, &deg_ptrs, u_ptr_p, &chunk_tots, &bar, &tot_chk1);
                            for hi in vb_l[t]..vb_l[t + 1] {
                                let hi_u = hi as u32;
                                let p0 = *l_ptr.get_unchecked(hi) as usize;
                                let p1 = *l_ptr.get_unchecked(hi + 1) as usize;
                                for e in p0..p1 {
                                    let lo = *lc_p.add(e) as usize;
                                    let cp = d_p.add(lo);
                                    let du = *cp as usize;
                                    *cp = (du + 1) as u32;
                                    *u_col_p.0.add(du) = hi_u;
                                    *u_val_p.0.add(du) = *lv_p.add(e);
                                }
                            }
                            if nt_t > 1 {
                                bar.wait();
                            }
                            if t == 0 {
                                let up = std::slice::from_raw_parts(u_ptr_p.0, nl);
                                vb_u_arr[0].store(0, Ordering::Relaxed);
                                for k in 1..nt_t {
                                    let target = (k * nnz_l) / nt_t;
                                    vb_u_arr[k].store(up.partition_point(|&p| (p as usize) < target).min(nl), Ordering::Relaxed);
                                }
                                vb_u_arr[nt_t].store(nl, Ordering::Relaxed);
                            }
                            if nt_t > 1 {
                                bar.wait();
                            }
                            let vu0 = vb_u_arr[t].load(Ordering::Relaxed);
                            let vu1 = vb_u_arr[t + 1].load(Ordering::Relaxed);
                            std::ptr::write_bytes(d_p, 0, nl);
                            let ue0 = *u_ptr_p.0.add(vu0) as usize;
                            let ue1 = *u_ptr_p.0.add(vu1) as usize;
                            for e in ue0..ue1 {
                                let lo = *u_col_p.0.add(e) as usize;
                                *d_p.add(lo) += 1;
                            }
                            if nt_t > 1 {
                                bar.wait();
                            }
                            broadcast_prefix_sum_parts(t, nt_t, nl, &deg_ptrs, l_ptr_chk_p, &chunk_tots, &bar, &tot_chk2);
                            for lo in vu0..vu1 {
                                let lo_u = lo as u32;
                                let p0 = *u_ptr_p.0.add(lo) as usize;
                                let p1 = *u_ptr_p.0.add(lo + 1) as usize;
                                for e in p0..p1 {
                                    let hi = *u_col_p.0.add(e) as usize;
                                    let cp = d_p.add(hi);
                                    let dl = *cp as usize;
                                    *cp = (dl + 1) as u32;
                                    *l_col_s_p.0.add(dl) = lo_u;
                                    *l_val_s_p.0.add(dl) = *u_val_p.0.add(e);
                                    *u_to_l_pos_p.0.add(e) = dl as u32;
                                }
                            }
                            if tail_nv > 0 {
                                if nt_t > 1 {
                                    bar.wait();
                                }
                                let l_col_s_sl = std::slice::from_raw_parts(l_col_s_p.0, nnz_l);
                                for ti in thread_slice(0, tail_nv, t, nt_t) {
                                    let i = a0_tail + ti;
                                    let p0 = *l_ptr.get_unchecked(i) as usize;
                                    let p1 = *l_ptr.get_unchecked(i + 1) as usize;
                                    *ic0_ls_p.0.add(ti) = (p0 + l_col_s_sl[p0..p1].partition_point(|&col| (col as usize) < a0_tail)) as u32;
                                }
                            }
                        }
                    }
                });
                assert!(!bad_col.load(Ordering::Relaxed), "ic0 fused transpose column index out of bounds");
                debug_assert_eq!(tot_chk1.load(Ordering::Relaxed), nnz_l);
                debug_assert_eq!(tot_chk2.load(Ordering::Relaxed), nnz_l);
                // SAFETY: every worker `0..nt_t` zeroed all `nl` entries of `deg_bufs_u[t]`.
                let deg_bufs: Vec<Vec<u32>> = deg_bufs_u
                    .into_iter()
                    .map(|v| unsafe { crate::par::assume_init(v) })
                    .collect();
                crate::par::recycle_u32_batch(deg_bufs);
                crate::par::recycle_u32(l_col);
                crate::par::recycle_f64(l_val);
                if let Some(ud) = u_deg_serial.take() {
                    crate::par::recycle_u32(ud);
                }
                // SAFETY: Pass 1/2/3 wrote all `0..nnz_l` and `0..tail_nv` slots cleanly before `rp.broadcast` joined.
                unsafe {
                    l_col = crate::par::assume_init(l_col_s_u);
                    l_val = crate::par::assume_init(l_val_s_u);
                    pre_u_opt = Some((
                        u_ptr,
                        crate::par::assume_init(u_col_u),
                        crate::par::assume_init(u_val_u),
                        crate::par::assume_init(u_to_l_pos_u),
                    ));
                    Some(crate::par::assume_init(ic0_lsplit_u))
                }
            } else {
                if !used_atomic_csr {
                    sort_csr(&l_ptr, &mut l_col, &mut l_val);
                }
                let (u_ptr_ic, u_col_ic, u_val_ic, u_to_l_opt) =
                    transpose_csr_with_opt_pos(nl, &l_ptr, &l_col, &l_val, TransposePos::DstToSrc, u_deg_serial.as_deref(), pool);
                if let Some(ud) = u_deg_serial.take() {
                    crate::par::recycle_u32(ud);
                }
                pre_u_opt = Some((u_ptr_ic, u_col_ic, u_val_ic, u_to_l_opt.expect("DstToSrc")));
                None
            };
            let l_ic_val_u = crate::par::take_f32_uninit(nnz_l).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nnz_l]);
            let inv_d_ic_u = crate::par::take_f32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nl]);
            let isq_ic_u = crate::par::take_f32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nl]);
            // SAFETY: every element read in Stage 3 / rescale / return is written first by Stage 0/1/2A/2B.
            let mut l_ic_val = unsafe { crate::par::assume_init(l_ic_val_u) };
            let mut inv_d_ic = unsafe { crate::par::assume_init(inv_d_ic_u) };
            let mut isq_ic = unsafe { crate::par::assume_init(isq_ic_u) };

            let ic0_lsplit: Vec<u32> = if let Some(v) = ic0_lsplit {
                v
            } else {
                let mut ic0_lsplit_u = crate::par::take_u32_uninit(tail_nv)
                    .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tail_nv]);
                if tail_nv >= 1024 && use_par {
                    let nc = pool.threads().min(tail_nv).max(1);
                    let ls_p = SyncMutU32Ptr(ic0_lsplit_u.as_mut_ptr().cast::<u32>());
                    crate::par::par_for_strided(pool, nc, |c| {
                        let _ = &ls_p;
                        let t0 = (c * tail_nv) / nc;
                        let t1 = ((c + 1) * tail_nv) / nc;
                        for ti in t0..t1 {
                            let i = a0_tail + ti;
                            let p0 = l_ptr[i] as usize;
                            let p1 = l_ptr[i + 1] as usize;
                            // SAFETY: disjoint `ti in t0..t1` within `0..tail_nv`.
                            unsafe { *ls_p.0.add(ti) = (p0 + l_col[p0..p1].partition_point(|&col| (col as usize) < a0_tail)) as u32 };
                        }
                    });
                } else {
                    for (ti, dst) in ic0_lsplit_u.iter_mut().enumerate() {
                        let i = a0_tail + ti;
                        let p0 = l_ptr[i] as usize;
                        let p1 = l_ptr[i + 1] as usize;
                        dst.write((p0 + l_col[p0..p1].partition_point(|&col| (col as usize) < a0_tail)) as u32);
                    }
                }
                // SAFETY: every slot of `0..tail_nv` was written above.
                unsafe { crate::par::assume_init(ic0_lsplit_u) }
            };
            let c0_empty = ic0_par_c > 0 && l_ptr[col_off[1] as usize] == 0;
            let c_start = usize::from(c0_empty);
            let mut s_diag_pre = if tail_nv > 0 {
                let u = crate::par::take_f32_uninit(tail_nv).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); tail_nv]);
                // SAFETY: all `0..tail_nv` written in Stage 2A before reading in Stage 3.
                unsafe { crate::par::assume_init(u) }
            } else {
                Vec::new()
            };
            let next_p1: Vec<AtomicUsize> = (0..ic0_par_c).map(|_| AtomicUsize::new(0)).collect();
            let next_p2a = AtomicUsize::new(0);
            let next_p2b = AtomicUsize::new(0);

            let nt_ic0 = if use_par {
                pool.threads().min(if nl >= 100_000 { 16 } else { 8 }).max(1)
            } else {
                1
            };
            let acc_all_u = crate::par::take_f32_uninit(nt_ic0 * nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nt_ic0 * nl]);
            // SAFETY: each worker zeros its own disjoint `nl`-element slice via `write_bytes` before first use.
            let mut acc_all: Vec<f32> = unsafe { crate::par::assume_init(acc_all_u) };
            let acc_base_p = SyncMutF32Ptr(acc_all.as_mut_ptr());
            let lic_p = SyncMutF32Ptr(l_ic_val.as_mut_ptr());
            let id_p = SyncMutF32Ptr(inv_d_ic.as_mut_ptr());
            let isq_p = SyncMutF32Ptr(isq_ic.as_mut_ptr());
            let sdp_p = SyncMutF32Ptr(s_diag_pre.as_mut_ptr());

            #[inline(always)]
            #[allow(clippy::too_many_arguments)]
            fn run_ic0_worker_inner<const SIMD_MODE: u8>(
                tid: usize,
                nt: usize,
                bar: Option<&SpinBarrier>,
                nl: usize,
                c_start: usize,
                ic0_par_c: usize,
                c0_empty: bool,
                a0_tail: usize,
                tail_nv: usize,
                col_off: &[u32],
                l_ptr: &[u32],
                l_col: &[u32],
                l_val: &[f64],
                ic0_lsplit: &[u32],
                next_p1: &[AtomicUsize],
                next_p2a: &AtomicUsize,
                next_p2b: &AtomicUsize,
                acc_base_p: SyncMutF32Ptr,
                lic_p: SyncMutF32Ptr,
                id_p: SyncMutF32Ptr,
                isq_p: SyncMutF32Ptr,
                sdp_p: SyncMutF32Ptr,
            ) {
                const SHIFT: f32 = 0.01;
                const D_MIN: f32 = 0.005;
                let _ = (&lic_p, &id_p, &isq_p, &sdp_p, &acc_base_p);
                assert!(col_off.len() > ic0_par_c && next_p1.len() >= ic0_par_c);
                assert!(l_ptr.len() > nl && (l_ptr[nl] as usize) <= l_col.len() && l_col.len() == l_val.len());
                assert!(ic0_lsplit.len() >= tail_nv);
                let lp_p = l_ptr.as_ptr();
                let lc_p = l_col.as_ptr();
                let lv_p = l_val.as_ptr();
                let ls_p = ic0_lsplit.as_ptr();
                // SAFETY: `tid < nt` and `acc_base_p` covers `nt * nl` floats; zeroing before use.
                let acc_p: *mut f32 = unsafe {
                    let p = acc_base_p.0.add(tid * nl);
                    std::ptr::write_bytes(p, 0, nl);
                    p
                };
                let id0 = 1.0f32 / (1.0f32 + SHIFT);
                let sq0 = id0.sqrt();
                if c0_empty {
                    let c0_end = unsafe { *col_off.get_unchecked(1) as usize };
                    for i in thread_slice(0, c0_end, tid, nt) {
                        unsafe {
                            *id_p.0.add(i) = id0;
                            *isq_p.0.add(i) = sq0;
                        }
                    }
                    if nt > 1 {
                        if let Some(b) = bar {
                            b.wait();
                        }
                    }
                }
                for c in c_start..ic0_par_c {
                    // SAFETY: `c < ic0_par_c < col_off.len() - 1`.
                    let (a0, a1) = unsafe { (*col_off.get_unchecked(c) as usize, *col_off.get_unchecked(c + 1) as usize) };
                    let nv = a1 - a0;
                    if nt <= 1 {
                        for i in a0..a1 {
                            unsafe {
                                let p0 = *lp_p.add(i) as usize;
                                let p1 = *lp_p.add(i + 1) as usize;
                                if p0 == p1 {
                                    *id_p.0.add(i) = id0;
                                    *isq_p.0.add(i) = sq0;
                                } else {
                                    #[cfg(target_arch = "x86_64")]
                                    let s_diag = if SIMD_MODE == 2 {
                                        ic0_factor_row_prefix_avx512(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else if SIMD_MODE == 1 {
                                        ic0_factor_row_prefix_avx2(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else {
                                        ic0_factor_row_prefix(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    };
                                    #[cfg(not(target_arch = "x86_64"))]
                                    let s_diag = ic0_factor_row_prefix(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p);
                                    let di = ((1.0f32 + SHIFT) - s_diag).max(D_MIN);
                                    let id = 1.0f32 / di;
                                    *id_p.0.add(i) = id;
                                    *isq_p.0.add(i) = id.sqrt();
                                }
                            }
                        }
                    } else {
                        let batch = if nv >= 256 { 16 } else { 2 };
                        let np_c = unsafe { next_p1.get_unchecked(c) };
                        loop {
                            let k = np_c.fetch_add(batch, Ordering::Relaxed);
                            if k >= nv {
                                break;
                            }
                            let b0 = a0 + k;
                            let b1 = (b0 + batch).min(a1);
                            for i in b0..b1 {
                                unsafe {
                                    let p0 = *lp_p.add(i) as usize;
                                    let p1 = *lp_p.add(i + 1) as usize;
                                    if p0 == p1 {
                                        *id_p.0.add(i) = id0;
                                        *isq_p.0.add(i) = sq0;
                                    } else {
                                        #[cfg(target_arch = "x86_64")]
                                        let s_diag = if SIMD_MODE == 2 {
                                            ic0_factor_row_prefix_avx512(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                        } else if SIMD_MODE == 1 {
                                            ic0_factor_row_prefix_avx2(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                        } else {
                                            ic0_factor_row_prefix(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                        };
                                        #[cfg(not(target_arch = "x86_64"))]
                                        let s_diag = ic0_factor_row_prefix(p0, p1, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p);
                                        let di = ((1.0f32 + SHIFT) - s_diag).max(D_MIN);
                                        let id = 1.0f32 / di;
                                        *id_p.0.add(i) = id;
                                        *isq_p.0.add(i) = id.sqrt();
                                    }
                                }
                            }
                        }
                        if let Some(b) = bar {
                            b.wait();
                        }
                    }
                }
                if tail_nv > 0 {
                    // Stage 2A: parallel prefix factorization (`j < a0_tail`) over all tail rows in LPT reverse order.
                    if nt <= 1 {
                        for ti in (0..tail_nv).rev() {
                            let i = a0_tail + ti;
                            unsafe {
                                let p0 = *lp_p.add(i) as usize;
                                let pm = *ls_p.add(ti) as usize;
                                let s_diag = if p0 < pm {
                                    #[cfg(target_arch = "x86_64")]
                                    if SIMD_MODE == 2 {
                                        ic0_factor_row_prefix_avx512(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else if SIMD_MODE == 1 {
                                        ic0_factor_row_prefix_avx2(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else {
                                        ic0_factor_row_prefix(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    ic0_factor_row_prefix(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                } else {
                                    0.0
                                };
                                *sdp_p.0.add(ti) = s_diag;
                            }
                        }
                    } else {
                        loop {
                            let k = next_p2a.fetch_add(1, Ordering::Relaxed);
                            if k >= tail_nv {
                                break;
                            }
                            let ti = tail_nv - 1 - k;
                            let i = a0_tail + ti;
                            unsafe {
                                let p0 = *lp_p.add(i) as usize;
                                let pm = *ls_p.add(ti) as usize;
                                let s_diag = if p0 < pm {
                                    #[cfg(target_arch = "x86_64")]
                                    if SIMD_MODE == 2 {
                                        ic0_factor_row_prefix_avx512(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else if SIMD_MODE == 1 {
                                        ic0_factor_row_prefix_avx2(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    } else {
                                        ic0_factor_row_prefix(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    ic0_factor_row_prefix(p0, pm, lp_p, lc_p, lv_p, lic_p.0, id_p.0, acc_p)
                                } else {
                                    0.0
                                };
                                *sdp_p.0.add(ti) = s_diag;
                            }
                        }
                        if let Some(b) = bar {
                            b.wait();
                        }
                    }

                    // Stage 2B: parallel prefix-dot (`k < a0_tail`) of all tail-tail suffix edges `e in pm..p1`.
                    if nt <= 1 {
                        for ti in (0..tail_nv).rev() {
                            #[cfg(target_arch = "x86_64")]
                            if SIMD_MODE == 2 {
                                unsafe { ic0_p2b_row_avx512(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            } else if SIMD_MODE == 1 {
                                unsafe { ic0_p2b_row_avx2(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            } else {
                                unsafe { ic0_p2b_row(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            unsafe { ic0_p2b_row(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                        }
                    } else {
                        loop {
                            let k = next_p2b.fetch_add(1, Ordering::Relaxed);
                            if k >= tail_nv {
                                break;
                            }
                            let ti = tail_nv - 1 - k;
                            #[cfg(target_arch = "x86_64")]
                            if SIMD_MODE == 2 {
                                unsafe { ic0_p2b_row_avx512(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            } else if SIMD_MODE == 1 {
                                unsafe { ic0_p2b_row_avx2(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            } else {
                                unsafe { ic0_p2b_row(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            unsafe { ic0_p2b_row(ti, a0_tail, lp_p, lc_p, lv_p, ls_p, lic_p.0, id_p.0, acc_p) };
                        }
                        if let Some(b) = bar {
                            b.wait();
                        }
                    }

                    // Stage 3: tiny serial suffix over `a0_tail..nl` using `acc[0..tail_nv]` (`col_bias = a0_tail`).
                    if tid == 0 {
                        #[cfg(target_arch = "x86_64")]
                        if SIMD_MODE >= 1 {
                            unsafe { ic0_stage3_avx2(tail_nv, a0_tail, lp_p, lc_p, ls_p, lic_p.0, id_p.0, isq_p.0, sdp_p.0, acc_p) };
                        } else {
                            unsafe {
                                for ti in 0..tail_nv {
                                    let i = a0_tail + ti;
                                    let pm = *ls_p.add(ti) as usize;
                                    let p1 = *lp_p.add(i + 1) as usize;
                                    let mut s_diag = *sdp_p.0.add(ti);
                                    let first_col = if pm < p1 { *lc_p.add(pm) } else { 0 };
                                    for e in pm..p1 {
                                        if e + 2 < p1 {
                                            let jn = *lc_p.add(e + 2) as usize;
                                            let qn = *ls_p.add(jn - a0_tail) as usize;
                                            std::arch::x86_64::_mm_prefetch(lc_p.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                            std::arch::x86_64::_mm_prefetch(lic_p.0.add(qn).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                        }
                                        let j = *lc_p.add(e) as usize;
                                        let dot = if e == pm {
                                            0.0
                                        } else {
                                            let tj = j - a0_tail;
                                            let qm = *ls_p.add(tj) as usize;
                                            let q1 = *lp_p.add(j + 1) as usize;
                                            let last_col = *lc_p.add(e - 1);
                                            if qm == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(qm) > last_col {
                                                0.0
                                            } else {
                                                let mut qs = qm;
                                                let mut qe = q1;
                                                if qe - qs >= 16 {
                                                    if *lc_p.add(qs) < first_col {
                                                        let row_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                                        qs += row_c.partition_point(|&c| c < first_col);
                                                    }
                                                    if qs < qe && *lc_p.add(qe - 1) > last_col {
                                                        let tail_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                                        qe = qs + tail_c.partition_point(|&c| c <= last_col);
                                                    }
                                                }
                                                ic0_dot4(qs, qe, lc_p, lic_p.0, acc_p, a0_tail)
                                            }
                                        };
                                        let val = *lic_p.0.add(e) - dot;
                                        *lic_p.0.add(e) = val;
                                        let kb = j - a0_tail;
                                        let vs = val * *id_p.0.add(j);
                                        *acc_p.add(kb) = vs;
                                        s_diag += val * vs;
                                    }
                                    for e in pm..p1 {
                                        *acc_p.add(*lc_p.add(e) as usize - a0_tail) = 0.0;
                                    }
                                    let di = ((1.0f32 + SHIFT) - s_diag).max(D_MIN);
                                    let id = 1.0f32 / di;
                                    *id_p.0.add(i) = id;
                                    *isq_p.0.add(i) = id.sqrt();
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        unsafe {
                            for ti in 0..tail_nv {
                                let i = a0_tail + ti;
                                let pm = *ls_p.add(ti) as usize;
                                let p1 = *lp_p.add(i + 1) as usize;
                                let mut s_diag = *sdp_p.0.add(ti);
                                let first_col = if pm < p1 { *lc_p.add(pm) } else { 0 };
                                for e in pm..p1 {
                                    let j = *lc_p.add(e) as usize;
                                    let dot = if e == pm {
                                        0.0
                                    } else {
                                        let tj = j - a0_tail;
                                        let qm = *ls_p.add(tj) as usize;
                                        let q1 = *lp_p.add(j + 1) as usize;
                                        let last_col = *lc_p.add(e - 1);
                                        if qm == q1 || *lc_p.add(q1 - 1) < first_col || *lc_p.add(qm) > last_col {
                                            0.0
                                        } else {
                                            let mut qs = qm;
                                            let mut qe = q1;
                                            if qe - qs >= 16 {
                                                if *lc_p.add(qs) < first_col {
                                                    let row_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                                    qs += row_c.partition_point(|&c| c < first_col);
                                                }
                                                if qs < qe && *lc_p.add(qe - 1) > last_col {
                                                    let tail_c = std::slice::from_raw_parts(lc_p.add(qs), qe - qs);
                                                    qe = qs + tail_c.partition_point(|&c| c <= last_col);
                                                }
                                            }
                                            ic0_dot4(qs, qe, lc_p, lic_p.0, acc_p, a0_tail)
                                        }
                                    };
                                    let val = *lic_p.0.add(e) - dot;
                                    *lic_p.0.add(e) = val;
                                    let kb = j - a0_tail;
                                    let vs = val * *id_p.0.add(j);
                                    *acc_p.add(kb) = vs;
                                    s_diag += val * vs;
                                }
                                for e in pm..p1 {
                                    *acc_p.add(*lc_p.add(e) as usize - a0_tail) = 0.0;
                                }
                                let di = ((1.0f32 + SHIFT) - s_diag).max(D_MIN);
                                let id = 1.0f32 / di;
                                *id_p.0.add(i) = id;
                                *isq_p.0.add(i) = id.sqrt();
                            }
                        }
                    }
                    if nt > 1 {
                        if let Some(b) = bar {
                            b.wait();
                        }
                    }
                }
                let vr = thread_slice(0, nl, tid, nt);
                unsafe {
                    for i in vr {
                        let si = *isq_p.0.add(i);
                        let p0 = *lp_p.add(i) as usize;
                        let p1 = *lp_p.add(i + 1) as usize;
                        for e in p0..p1 {
                            let col = *lc_p.add(e) as usize;
                            *lic_p.0.add(e) *= si * *isq_p.0.add(col);
                        }
                    }
                }
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn run_ic0_worker_avx512(
                tid: usize,
                nt: usize,
                bar: Option<&SpinBarrier>,
                nl: usize,
                c_start: usize,
                ic0_par_c: usize,
                c0_empty: bool,
                a0_tail: usize,
                tail_nv: usize,
                col_off: &[u32],
                l_ptr: &[u32],
                l_col: &[u32],
                l_val: &[f64],
                ic0_lsplit: &[u32],
                next_p1: &[AtomicUsize],
                next_p2a: &AtomicUsize,
                next_p2b: &AtomicUsize,
                acc_base_p: SyncMutF32Ptr,
                lic_p: SyncMutF32Ptr,
                id_p: SyncMutF32Ptr,
                isq_p: SyncMutF32Ptr,
                sdp_p: SyncMutF32Ptr,
            ) {
                run_ic0_worker_inner::<2>(
                    tid, nt, bar, nl, c_start, ic0_par_c, c0_empty, a0_tail, tail_nv, col_off, l_ptr, l_col, l_val, ic0_lsplit,
                    next_p1, next_p2a, next_p2b, acc_base_p, lic_p, id_p, isq_p, sdp_p,
                );
            }

            #[cfg(target_arch = "x86_64")]
            #[target_feature(enable = "avx2,fma")]
            #[allow(clippy::too_many_arguments)]
            unsafe fn run_ic0_worker_avx2(
                tid: usize,
                nt: usize,
                bar: Option<&SpinBarrier>,
                nl: usize,
                c_start: usize,
                ic0_par_c: usize,
                c0_empty: bool,
                a0_tail: usize,
                tail_nv: usize,
                col_off: &[u32],
                l_ptr: &[u32],
                l_col: &[u32],
                l_val: &[f64],
                ic0_lsplit: &[u32],
                next_p1: &[AtomicUsize],
                next_p2a: &AtomicUsize,
                next_p2b: &AtomicUsize,
                acc_base_p: SyncMutF32Ptr,
                lic_p: SyncMutF32Ptr,
                id_p: SyncMutF32Ptr,
                isq_p: SyncMutF32Ptr,
                sdp_p: SyncMutF32Ptr,
            ) {
                run_ic0_worker_inner::<1>(
                    tid, nt, bar, nl, c_start, ic0_par_c, c0_empty, a0_tail, tail_nv, col_off, l_ptr, l_col, l_val, ic0_lsplit,
                    next_p1, next_p2a, next_p2b, acc_base_p, lic_p, id_p, isq_p, sdp_p,
                );
            }

            let avx512 = crate::par::has_avx512();
            let avx2_fma = crate::par::has_avx2_fma();
            let call_worker = |tid: usize, nt: usize, bar: Option<&SpinBarrier>| {
                #[cfg(target_arch = "x86_64")]
                if avx512 {
                    // SAFETY: `avx512` verified AVX-512F/DQ/VL + AVX2 + FMA support on this CPU.
                    unsafe {
                        run_ic0_worker_avx512(
                            tid, nt, bar, nl, c_start, ic0_par_c, c0_empty, a0_tail, tail_nv, &col_off, &l_ptr, &l_col, &l_val, &ic0_lsplit,
                            &next_p1, &next_p2a, &next_p2b, acc_base_p, lic_p, id_p, isq_p, sdp_p,
                        );
                    }
                    return;
                } else if avx2_fma {
                    // SAFETY: `avx2_fma` verified AVX2+FMA support on this CPU.
                    unsafe {
                        run_ic0_worker_avx2(
                            tid, nt, bar, nl, c_start, ic0_par_c, c0_empty, a0_tail, tail_nv, &col_off, &l_ptr, &l_col, &l_val, &ic0_lsplit,
                            &next_p1, &next_p2a, &next_p2b, acc_base_p, lic_p, id_p, isq_p, sdp_p,
                        );
                    }
                    return;
                }
                let _ = (avx512, avx2_fma);
                run_ic0_worker_inner::<0>(
                    tid, nt, bar, nl, c_start, ic0_par_c, c0_empty, a0_tail, tail_nv, &col_off, &l_ptr, &l_col, &l_val, &ic0_lsplit,
                    &next_p1, &next_p2a, &next_p2b, acc_base_p, lic_p, id_p, isq_p, sdp_p,
                );
            };
            let s_ls_bar = if use_par {
                let u2l_slice: &[u32] = pre_u_opt.as_ref().map_or(&[], |x| &x.3);
                let mut u_ic_u = if !u2l_slice.is_empty() {
                    assert_eq!(u2l_slice.len(), nnz_l);
                    Some(
                        crate::par::take_f32_uninit(nnz_l)
                            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nnz_l]),
                    )
                } else {
                    None
                };
                let mut s_ls_u = if ks > 0 {
                    crate::par::take_f64_uninit(nl * ks_pad)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl * ks_pad])
                } else {
                    Vec::new()
                };
                let u_ic_p_opt = u_ic_u.as_mut().map(|v| SyncMutF32Ptr(v.as_mut_ptr().cast::<f32>()));
                let sl_p = SyncMutPtr(s_ls_u.as_mut_ptr().cast::<f64>());
                let small_iv_slice = &inv_sqrt_d[nl..nl + ks];
                let bar = SpinBarrier::new(nt_ic0);
                let run_ic0_and_gather = |tid: usize| {
                    call_worker(tid, nt_ic0, Some(&bar));
                    let need_tail = u_ic_p_opt.is_some() || ks > 0;
                    if need_tail {
                        if nt_ic0 > 1 {
                            bar.wait();
                        }
                        if let Some(u_ic_p) = u_ic_p_opt {
                            let _ = (&u_ic_p, &lic_p);
                            for e in thread_slice(0, nnz_l, tid, nt_ic0) {
                                // SAFETY: `e < nnz_l` and `u2l_slice[e]` is a bijection over `0..nnz_l`.
                                unsafe { *u_ic_p.0.add(e) = *lic_p.0.add(*u2l_slice.get_unchecked(e) as usize) };
                            }
                        }
                        if ks > 0 {
                            let _ = &sl_p;
                            let small_iv = small_iv_slice.as_ptr();
                            let raw_sl = raw_s_ls.as_ptr();
                            for i in thread_slice(0, nl, tid, nt_ic0) {
                                let old_i = perm[i] as usize;
                                let di = inv_sqrt_d[i];
                                // SAFETY: `old_i < nl`, `i < nl`, disjoint rows across `tid`.
                                unsafe {
                                    let src = raw_sl.add(old_i * ks);
                                    let dst = sl_p.0.add(i * ks_pad);
                                    for a in 0..ks {
                                        *dst.add(a) = *src.add(a) * di * *small_iv.add(a);
                                    }
                                    for a in ks..ks_pad {
                                        *dst.add(a) = 0.0;
                                    }
                                }
                            }
                        }
                    }
                };
                if let Some(rp) = pool.rayon().filter(|rp| rp.current_num_threads() >= nt_ic0) {
                    rp.broadcast(|bctx| {
                        let tid = bctx.index();
                        if tid < nt_ic0 {
                            run_ic0_and_gather(tid);
                        }
                    });
                } else {
                    crate::par::par_for_strided(pool, nt_ic0, run_ic0_and_gather);
                }
                if let Some(u) = u_ic_u {
                    // SAFETY: every slot `0..nnz_l` initialized after `bar.wait()`.
                    u_ic_val_pre = Some(unsafe { crate::par::assume_init(u) });
                }
                if ks > 0 {
                    // SAFETY: every slot `0..nl * ks_pad` initialized above.
                    unsafe { crate::par::assume_init(s_ls_u) }
                } else {
                    Vec::new()
                }
            } else {
                call_worker(0, 1, None);
                if pool.threads() > 1 && ks > 0 && nl * ks >= 32_768 {
                    build_s_ls_bar(&inv_sqrt_d, true)
                } else {
                    build_s_ls_bar(&inv_sqrt_d, false)
                }
            };
            crate::par::recycle_f32(acc_all);
            if !s_diag_pre.is_empty() {
                crate::par::recycle_f32(s_diag_pre);
            }
            crate::par::recycle_f32(inv_d_ic);
            let mut s_ss_bar = vec![0.0f64; ks * ks];
            for a in 0..ks {
                let da = inv_sqrt_d[nl + a];
                for b in 0..ks {
                    s_ss_bar[a * ks + b] = s_ss[a * ks + b] * da * inv_sqrt_d[nl + b];
                }
            }
            let dense_s = if ks > 0 {
                let red: Vec<bool> = (0..ks).map(|a| inv_sqrt_d[nl + a] == 0.0).collect();
                crate::precond::dense::Dense::factor(&s_ss_bar, ks, &red, pool).ok()
            } else {
                None
            };
            (Vec::new(), s_ls_bar, Some(l_ic_val), Some((isq_ic, s_ss_bar, dense_s)), ic0_lsplit, a0_tail)
        } else {
            let (alpha_neg, alpha_pos, d_min, omega, split_sign): (f64, f64, f64, f64, bool) = if is_m_matrix {
                (1.02, 1.02, 0.05, 0.99, false)
            } else if pos_frac < 0.05 {
                (0.95, 0.25, 0.25, 0.98, true)
            } else {
                (0.48, 0.48, 0.38, 0.96, false)
            };
            let mut dilu_par_c = 0usize;
            while dilu_par_c < ncolors && (col_off[dilu_par_c + 1] - col_off[dilu_par_c]) >= 16 {
                dilu_par_c += 1;
            }
            let a0_dilu_tail = col_off[dilu_par_c] as usize;
            let tail_nv = nl - a0_dilu_tail;
            let split_dilu = a0_dilu_tail > 0 && tail_nv > 0 && nl >= 4096;
            let mut dilu_split = if split_dilu {
                let u = crate::par::take_u32_uninit(tail_nv).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); tail_nv]);
                // SAFETY: initialized for all `0..tail_nv` by Stage 2A below.
                unsafe { crate::par::assume_init(u) }
            } else {
                Vec::new()
            };
            let mut s_neg_pre = if split_dilu {
                let u = crate::par::take_f64_uninit(tail_nv).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); tail_nv]);
                // SAFETY: initialized for all `0..tail_nv` by Stage 2A below.
                unsafe { crate::par::assume_init(u) }
            } else {
                Vec::new()
            };
            let mut s_pos_pre = if split_dilu && split_sign {
                let u = crate::par::take_f64_uninit(tail_nv).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); tail_nv]);
                // SAFETY: initialized for all `0..tail_nv` by Stage 2A below.
                unsafe { crate::par::assume_init(u) }
            } else {
                Vec::new()
            };

            let use_par = pool.threads() > 1 && nl >= 4096;
            let mut inv_d_u = crate::par::take_f64_uninit(nl)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl]);
            let mut isq_u = crate::par::take_f64_uninit(nl)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl]);
            let mut cm_u = crate::par::take_f64_uninit(nl)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl]);
            debug_assert_eq!(l_ptr[nl] as usize, l_val.len());
            let (c_mid, s_ls_bar) = if use_par {
                let mut s_ls_u = if ks > 0 {
                    crate::par::take_f64_uninit(nl * ks_pad)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nl * ks_pad])
                } else {
                    Vec::new()
                };
                let nt = pool.threads().min(if nl < 100_000 { 8 } else { 16 }).max(1);
                let nnz_l = l_col.len();
                let max_nt_t = pool
                    .threads()
                    .min(if nnz_l < 100_000 { 4 } else if nl < 100_000 || nnz_l < 300_000 { 8 } else { 12 })
                    .min(nt);
                let nt_t = max_nt_t.min(nl.div_ceil(1024).max(1));
                let fuse_u_transpose =
                    !l_val.is_empty() && nnz_l >= 32_768 && nl < 131_072 && pool.rayon().is_some_and(|rp| rp.current_num_threads() >= nt);
                let mut u_vb = Vec::new();
                let mut u_degs_u = Vec::new();
                let mut u_ptr = Vec::new();
                let mut u_col_u = Vec::new();
                let mut u_val_u = Vec::new();
                if fuse_u_transpose {
                    assert!(
                        l_ptr.len() > nl
                            && (nl == 0 || l_ptr[0] == 0)
                            && l_col.len() >= nnz_l
                            && l_val.len() >= nnz_l
                            && l_ptr[..=nl].windows(2).all(|w| w[0] <= w[1])
                    );
                    u_vb = Vec::with_capacity(nt_t + 1);
                    u_vb.push(0usize);
                    for t in 1..nt_t {
                        let target = (t * nnz_l) / nt_t;
                        u_vb.push(l_ptr[..nl].partition_point(|&p| (p as usize) < target).min(nl));
                    }
                    u_vb.push(nl);
                    let np = u_vb.len() - 1;
                    u_degs_u = crate::par::take_u32_uninit_batch(np, nl)
                        .unwrap_or_else(|_| (0..np).map(|_| vec![std::mem::MaybeUninit::new(0u32); nl]).collect());
                    u_ptr = vec![0u32; nl + 1];
                    u_col_u = crate::par::take_u32_uninit(nnz_l)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nnz_l]);
                    u_val_u = crate::par::take_f64_uninit(nnz_l)
                        .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); nnz_l]);
                }
                let u_n_parts = if fuse_u_transpose { u_vb.len() - 1 } else { 0 };
                let u_deg_ptrs: Vec<SyncMutU32Ptr> = u_degs_u
                    .iter_mut()
                    .map(|v| SyncMutU32Ptr(v.as_mut_ptr().cast::<u32>()))
                    .collect();
                let u_ptr_p = SyncMutU32Ptr(u_ptr.as_mut_ptr());
                let u_col_p = SyncMutU32Ptr(u_col_u.as_mut_ptr().cast::<u32>());
                let u_val_p = SyncMutPtr(u_val_u.as_mut_ptr().cast::<f64>());
                let bar_t = SpinBarrier::new(u_n_parts.max(1));
                let u_tot_chk = AtomicUsize::new(0);
                let u_chunk_tots: [AtomicU32; 32] = std::array::from_fn(|_| AtomicU32::new(0));
                let pf_t = nl > 131_072;
                let bar = SpinBarrier::new(nt);
                let id_p = SyncMutPtr(inv_d_u.as_mut_ptr().cast::<f64>());
                let isq_p = SyncMutPtr(isq_u.as_mut_ptr().cast::<f64>());
                let cm_p = SyncMutPtr(cm_u.as_mut_ptr().cast::<f64>());
                let iv_ptr_base = inv_sqrt_d.as_mut_ptr();
                let iv_p = SyncMutPtr(iv_ptr_base);
                // SAFETY: `inv_sqrt_d` has length `nl + ks`, disjoint from `0..nl` mutated via `iv_p`.
                let small_iv_ptr = unsafe { (iv_ptr_base as *const f64).add(nl) } as usize;
                let lc_p = SyncMutU32Ptr(l_col.as_mut_ptr());
                let lv_p = SyncMutPtr(l_val.as_mut_ptr());
                let sl_p = SyncMutPtr(s_ls_u.as_mut_ptr().cast::<f64>());
                let ds_p = SyncMutU32Ptr(dilu_split.as_mut_ptr());
                let snp_p = SyncMutPtr(s_neg_pre.as_mut_ptr());
                let spp_p = SyncMutPtr(s_pos_pre.as_mut_ptr());
                let raw_s_ls_ptr = raw_s_ls.as_ptr() as usize;
                let omega_sqrt = omega.sqrt();
                let cm_zero = omega - 2.0;
                let c0_empty = dilu_par_c > 0 && l_ptr[col_off[1] as usize] == 0;
                let c_start = usize::from(c0_empty);
                let next_p1: Vec<AtomicUsize> = (0..dilu_par_c).map(|_| AtomicUsize::new(0)).collect();
                let next_p2a = AtomicUsize::new(0);
                let next_p2c = AtomicUsize::new(0);
                let run_dilu_worker = |tid: usize| {
                    let _ = (&id_p, &isq_p, &cm_p, &iv_p, &lc_p, &lv_p, &sl_p, &ds_p, &snp_p, &spp_p);
                    if c0_empty {
                        let c0_end = col_off[1] as usize;
                        for i in thread_slice(0, c0_end, tid, nt) {
                            // SAFETY: disjoint vertex slices in `0..c0_end <= nl`.
                            unsafe {
                                *id_p.0.add(i) = omega;
                                *isq_p.0.add(i) = omega_sqrt;
                                *cm_p.0.add(i) = cm_zero;
                                *iv_p.0.add(i) *= omega_sqrt;
                            }
                        }
                        if dilu_par_c > 1 || tail_nv > 0 {
                            bar.wait();
                        }
                    }
                    let mut dirty_tid0 = false;
                    // Stage 1: color-by-color parallel D-ILU(0) over prefix colors `c_start..dilu_par_c`.
                    for c in c_start..dilu_par_c {
                        let a0 = col_off[c] as usize;
                        let a1 = col_off[c + 1] as usize;
                        let nv = a1 - a0;
                        if nv == 0 {
                            continue;
                        }
                        let e0 = l_ptr[a0] as usize;
                        let e1 = l_ptr[a1] as usize;
                        let work_c = nv + (e1 - e0);
                        if work_c >= 2048 {
                            if dirty_tid0 {
                                bar.wait();
                                dirty_tid0 = false;
                            }
                            if e1 == e0 {
                                // SAFETY: disjoint vertex slices inside `a0..a1`.
                                unsafe {
                                    for i in thread_slice(a0, a1, tid, nt) {
                                        *id_p.0.add(i) = omega;
                                        *isq_p.0.add(i) = omega_sqrt;
                                        *cm_p.0.add(i) = cm_zero;
                                        *iv_p.0.add(i) *= omega_sqrt;
                                    }
                                }
                            } else if nv >= 64 && (e1 - e0) >= 8192 {
                                let batch = if nv >= 512 { 16 } else { 4 };
                                loop {
                                    let k = next_p1[c].fetch_add(batch, Ordering::Relaxed);
                                    if k >= nv {
                                        break;
                                    }
                                    let b0 = a0 + k;
                                    let b1 = (b0 + batch).min(a1);
                                    // SAFETY: `col < a0` finalized before barrier; `[b0..b1)` claimed uniquely.
                                    unsafe {
                                        if split_sign {
                                            for i in b0..b1 {
                                                dilu_row::<true>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                            }
                                        } else {
                                            for i in b0..b1 {
                                                dilu_row::<false>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                            }
                                        }
                                    }
                                }
                            } else {
                                let r = thread_slice(a0, a1, tid, nt);
                                // SAFETY: `col < a0` finalized before barrier; `r` disjoint across threads.
                                unsafe {
                                    if split_sign {
                                        for i in r {
                                            dilu_row::<true>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                        }
                                    } else {
                                        for i in r {
                                            dilu_row::<false>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                        }
                                    }
                                }
                            }
                            bar.wait();
                        } else {
                            if tid == 0 {
                                // SAFETY: only `tid == 0` runs collapsed small colors before next barrier.
                                unsafe {
                                    if e1 == e0 {
                                        for i in a0..a1 {
                                            *id_p.0.add(i) = omega;
                                            *isq_p.0.add(i) = omega_sqrt;
                                            *cm_p.0.add(i) = cm_zero;
                                            *iv_p.0.add(i) *= omega_sqrt;
                                        }
                                    } else if split_sign {
                                        for i in a0..a1 {
                                            dilu_row::<true>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                        }
                                    } else {
                                        for i in a0..a1 {
                                            dilu_row::<false>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                        }
                                    }
                                }
                            }
                            dirty_tid0 = true;
                        }
                    }
                    if split_dilu {
                        if dirty_tid0 {
                            bar.wait();
                        }
                        // Stage 2A: LPT-reverse dynamic partition + prefix (`col < a0_dilu_tail`) accumulation.
                        let mut suf_c = Vec::<u32>::with_capacity(64);
                        let mut suf_v = Vec::<f64>::with_capacity(64);
                        assert!(l_ptr.len() > nl);
                        loop {
                            let k = next_p2a.fetch_add(1, Ordering::Relaxed);
                            if k >= tail_nv {
                                break;
                            }
                            let ti = tail_nv - 1 - k;
                            // SAFETY: `ti < tail_nv`, `l_ptr.len() > nl`, and disjoint rows `a0_dilu_tail + ti`.
                            unsafe {
                                if split_sign {
                                    dilu_stage2a_row::<true>(
                                        ti,
                                        a0_dilu_tail,
                                        &l_ptr,
                                        lc_p.0,
                                        lv_p.0,
                                        id_p.0,
                                        ds_p.0,
                                        snp_p.0,
                                        spp_p.0,
                                        &mut suf_c,
                                        &mut suf_v,
                                    );
                                } else {
                                    dilu_stage2a_row::<false>(
                                        ti,
                                        a0_dilu_tail,
                                        &l_ptr,
                                        lc_p.0,
                                        lv_p.0,
                                        id_p.0,
                                        ds_p.0,
                                        snp_p.0,
                                        std::ptr::null_mut(),
                                        &mut suf_c,
                                        &mut suf_v,
                                    );
                                }
                            }
                        }
                        bar.wait();

                        // Stage 2B: serial suffix (`col >= a0_dilu_tail`) completion on `tid == 0`.
                        if tid == 0 {
                            // SAFETY: `id_p` for `0..a0_dilu_tail` complete; `ds_p`, `snp_p`, `spp_p` written above; `col < i`.
                            unsafe {
                                for ti in 0..tail_nv {
                                    let i = a0_dilu_tail + ti;
                                    let pm = *ds_p.0.add(ti) as usize;
                                    let p1 = l_ptr[i + 1] as usize;
                                    let mut s0 = *snp_p.0.add(ti);
                                    let mut s1 = if split_sign { *spp_p.0.add(ti) } else { 0.0 };
                                    if split_sign {
                                        for e in pm..p1 {
                                            let col = *lc_p.0.add(e) as usize;
                                            let v = *lv_p.0.add(e);
                                            let term = (v * v) * *id_p.0.add(col);
                                            if v < 0.0 {
                                                s0 += term;
                                            } else {
                                                s1 += term;
                                            }
                                        }
                                    } else {
                                        for e in pm..p1 {
                                            let col = *lc_p.0.add(e) as usize;
                                            let v = *lv_p.0.add(e);
                                            s0 += (v * v) * *id_p.0.add(col);
                                        }
                                    }
                                    let inv_d = if split_sign {
                                        omega / (1.0 - alpha_neg * s0 - alpha_pos * s1).max(d_min)
                                    } else {
                                        omega / (1.0 - alpha_neg * s0).max(d_min)
                                    };
                                    let si = inv_d.sqrt();
                                    *id_p.0.add(i) = inv_d;
                                    *isq_p.0.add(i) = si;
                                    *cm_p.0.add(i) = inv_d - 2.0;
                                    *iv_p.0.add(i) *= si;
                                }
                            }
                        }
                        bar.wait();

                        // Stage 2C: parallel tail edge rescaling `l_val[e] *= isq[i] * isq[col]`.
                        loop {
                            let k = next_p2c.fetch_add(1, Ordering::Relaxed);
                            if k >= tail_nv {
                                break;
                            }
                            let ti = tail_nv - 1 - k;
                            let i = a0_dilu_tail + ti;
                            let p0 = l_ptr[i] as usize;
                            let p1 = l_ptr[i + 1] as usize;
                            // SAFETY: all `0..nl` entries of `isq_p` completed before barrier; disjoint rows `i`.
                            unsafe {
                                let si = *isq_p.0.add(i);
                                for e in p0..p1 {
                                    let col = *lc_p.0.add(e) as usize;
                                    *lv_p.0.add(e) *= si * *isq_p.0.add(col);
                                }
                            }
                        }
                        if fuse_u_transpose {
                            bar.wait();
                        }
                    } else if tail_nv > 0 {
                        if dirty_tid0 {
                            bar.wait();
                        }
                        if tid == 0 {
                            // SAFETY: `a0_dilu_tail..nl` strictly color/row ordered after prior colors.
                            unsafe {
                                if split_sign {
                                    for i in a0_dilu_tail..nl {
                                        dilu_row::<true>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                    }
                                } else {
                                    for i in a0_dilu_tail..nl {
                                        dilu_row::<false>(i, &l_ptr, &l_col, lv_p.0, id_p.0, isq_p.0, cm_p.0, iv_p.0, alpha_neg, alpha_pos, d_min, omega);
                                    }
                                }
                            }
                        }
                        if ks > 0 || fuse_u_transpose {
                            bar.wait();
                        }
                    } else if (ks > 0 || fuse_u_transpose) && dirty_tid0 {
                        bar.wait();
                    }

                    if ks > 0 {
                        // Phase B: build `s_ls_bar` in disjoint row slices within the same barrier team.
                        let vr = thread_slice(0, nl, tid, nt);
                        let small_iv = small_iv_ptr as *const f64;
                        let raw_sl = raw_s_ls_ptr as *const f64;
                        // SAFETY: all `0..nl` entries of `inv_sqrt_d` are complete; each thread owns disjoint rows `vr`.
                        unsafe {
                            for i in vr {
                                let old_i = perm[i] as usize;
                                let di = *iv_p.0.add(i);
                                let src = raw_sl.add(old_i * ks);
                                let dst = sl_p.0.add(i * ks_pad);
                                for a in 0..ks {
                                    *dst.add(a) = *src.add(a) * di * *small_iv.add(a);
                                }
                                for a in ks..ks_pad {
                                    *dst.add(a) = 0.0;
                                }
                            }
                        }
                    }
                    if fuse_u_transpose && tid < u_n_parts {
                        let _ = (&u_deg_ptrs, &u_ptr_p, &u_col_p, &u_val_p);
                        // SAFETY: Stage 1/2C finished modifying `lv_p` and synchronized via `bar.wait()`;
                        // `tid < u_n_parts <= 12 <= 32`, `l_col[e] < nl` was verified when building `L`.
                        unsafe {
                            let u_d_p = u_deg_ptrs[tid].0;
                            std::ptr::write_bytes(u_d_p, 0, nl);
                            let e0 = *l_ptr.get_unchecked(u_vb[tid]) as usize;
                            let e1 = *l_ptr.get_unchecked(u_vb[tid + 1]) as usize;
                            for e in e0..e1 {
                                let cu = *lc_p.0.add(e) as usize;
                                #[cfg(target_arch = "x86_64")]
                                if pf_t && e + 4 < e1 {
                                    let nc = *lc_p.0.add(e + 4) as usize;
                                    if nc < nl {
                                        std::arch::x86_64::_mm_prefetch(u_d_p.add(nc).cast::<i8>(), std::arch::x86_64::_MM_HINT_T0);
                                    }
                                }
                                *u_d_p.add(cu) += 1;
                            }
                            if u_n_parts > 1 {
                                bar_t.wait();
                            }
                            broadcast_prefix_sum_parts(tid, u_n_parts, nl, &u_deg_ptrs, u_ptr_p, &u_chunk_tots, &bar_t, &u_tot_chk);
                            let u_cur_p = u_deg_ptrs[tid].0;
                            for hi in u_vb[tid]..u_vb[tid + 1] {
                                let hi_u = hi as u32;
                                let p0 = *l_ptr.get_unchecked(hi) as usize;
                                let p1 = *l_ptr.get_unchecked(hi + 1) as usize;
                                for e in p0..p1 {
                                    #[cfg(target_arch = "x86_64")]
                                    if pf_t && e + 4 < p1 {
                                        std::arch::x86_64::_mm_prefetch(
                                            u_cur_p.add(*lc_p.0.add(e + 4) as usize).cast::<i8>(),
                                            std::arch::x86_64::_MM_HINT_T0,
                                        );
                                    }
                                    let lo = *lc_p.0.add(e) as usize;
                                    let v = *lv_p.0.add(e);
                                    let cp = u_cur_p.add(lo);
                                    let du = *cp as usize;
                                    *cp = (du + 1) as u32;
                                    *u_col_p.0.add(du) = hi_u;
                                    *u_val_p.0.add(du) = v;
                                }
                            }
                        }
                    }
                };
                if let Some(rp) = pool.rayon().filter(|rp| rp.current_num_threads() >= nt) {
                    rp.broadcast(|bctx| {
                        let tid = bctx.index();
                        if tid < nt {
                            run_dilu_worker(tid);
                        }
                    });
                } else {
                    crate::par::par_for_strided(pool, nt, run_dilu_worker);
                }
                if fuse_u_transpose {
                    debug_assert_eq!(u_tot_chk.load(Ordering::Relaxed), nnz_l);
                    // SAFETY: every worker `0..u_n_parts` zeroed all `nl` entries of `u_degs_u[t]`.
                    let u_degs: Vec<Vec<u32>> = u_degs_u
                        .into_iter()
                        .map(|v| unsafe { crate::par::assume_init(v) })
                        .collect();
                    crate::par::recycle_u32_batch(u_degs);
                    // SAFETY: all `0..nnz_l` elements of `u_col_u`/`u_val_u` were initialized by disjoint partitions.
                    pre_u_dilu_opt = Some((u_ptr, unsafe { crate::par::assume_init(u_col_u) }, unsafe {
                        crate::par::assume_init(u_val_u)
                    }));
                }
                // SAFETY: every element of `0..nl`, `0..l_val.len()`, and `0..nl * ks_pad` was initialized above.
                crate::par::recycle_f64(unsafe { crate::par::assume_init(inv_d_u) });
                crate::par::recycle_f64(unsafe { crate::par::assume_init(isq_u) });
                let c_mid = unsafe { crate::par::assume_init(cm_u) };
                let s_ls_bar = if ks > 0 { unsafe { crate::par::assume_init(s_ls_u) } } else { Vec::new() };
                (c_mid, s_ls_bar)
            } else {
                let omega_sqrt = omega.sqrt();
                let cm_zero = omega - 2.0;
                let id_ptr = inv_d_u.as_mut_ptr().cast::<f64>();
                let isq_ptr = isq_u.as_mut_ptr().cast::<f64>();
                let cm_ptr = cm_u.as_mut_ptr().cast::<f64>();
                let iv_ptr = inv_sqrt_d.as_mut_ptr();
                let lv_ptr = l_val.as_mut_ptr();
                let end_color = if split_dilu { dilu_par_c } else { ncolors };
                for c in 0..end_color {
                    let a0 = col_off[c] as usize;
                    let a1 = col_off[c + 1] as usize;
                    if a1 <= a0 {
                        continue;
                    }
                    let e1 = l_ptr[a1] as usize;
                    let e0 = l_ptr[a0] as usize;
                    if e1 == e0 {
                        for i in a0..a1 {
                            inv_d_u[i].write(omega);
                            isq_u[i].write(omega_sqrt);
                            cm_u[i].write(cm_zero);
                            inv_sqrt_d[i] *= omega_sqrt;
                        }
                    } else if split_sign {
                        // SAFETY: `col < a0` already initialized in color order; `a0..a1 < nl`.
                        unsafe {
                            for i in a0..a1 {
                                dilu_row::<true>(i, &l_ptr, &l_col, lv_ptr, id_ptr, isq_ptr, cm_ptr, iv_ptr, alpha_neg, alpha_pos, d_min, omega);
                            }
                        }
                    } else {
                        // SAFETY: `col < a0` already initialized in color order; `a0..a1 < nl`.
                        unsafe {
                            for i in a0..a1 {
                                dilu_row::<false>(i, &l_ptr, &l_col, lv_ptr, id_ptr, isq_ptr, cm_ptr, iv_ptr, alpha_neg, alpha_pos, d_min, omega);
                            }
                        }
                    }
                }
                if split_dilu {
                    let mut suf_c = Vec::<u32>::with_capacity(64);
                    let mut suf_v = Vec::<f64>::with_capacity(64);
                    assert!(l_ptr.len() > nl);
                    let lc_ptr = l_col.as_mut_ptr();
                    let ds_ptr = dilu_split.as_mut_ptr();
                    let snp_ptr = s_neg_pre.as_mut_ptr();
                    let spp_ptr = s_pos_pre.as_mut_ptr();
                    // Stage 2A (serial): identical prefix/suffix edge split and prefix accumulation.
                    for ti in 0..tail_nv {
                        // SAFETY: `ti < tail_nv`, `l_ptr.len() > nl`, and `col < a0_dilu_tail` complete.
                        unsafe {
                            if split_sign {
                                dilu_stage2a_row::<true>(
                                    ti,
                                    a0_dilu_tail,
                                    &l_ptr,
                                    lc_ptr,
                                    lv_ptr,
                                    id_ptr,
                                    ds_ptr,
                                    snp_ptr,
                                    spp_ptr,
                                    &mut suf_c,
                                    &mut suf_v,
                                );
                            } else {
                                dilu_stage2a_row::<false>(
                                    ti,
                                    a0_dilu_tail,
                                    &l_ptr,
                                    lc_ptr,
                                    lv_ptr,
                                    id_ptr,
                                    ds_ptr,
                                    snp_ptr,
                                    std::ptr::null_mut(),
                                    &mut suf_c,
                                    &mut suf_v,
                                );
                            }
                        }
                    }
                    // Stage 2B + 2C: identical suffix completion and rescaling order as parallel path.
                    // SAFETY: `ds_p`, `snp_p`, `spp_p` populated; `col < i` finalized in ascending `ti`.
                    unsafe {
                        for ti in 0..tail_nv {
                            let i = a0_dilu_tail + ti;
                            let pm = dilu_split[ti] as usize;
                            let p1 = l_ptr[i + 1] as usize;
                            let mut s0 = s_neg_pre[ti];
                            let mut s1 = if split_sign { s_pos_pre[ti] } else { 0.0 };
                            if split_sign {
                                for e in pm..p1 {
                                    let col = l_col[e] as usize;
                                    let v = *lv_ptr.add(e);
                                    let term = (v * v) * *id_ptr.add(col);
                                    if v < 0.0 {
                                        s0 += term;
                                    } else {
                                        s1 += term;
                                    }
                                }
                            } else {
                                for e in pm..p1 {
                                    let col = l_col[e] as usize;
                                    let v = *lv_ptr.add(e);
                                    s0 += (v * v) * *id_ptr.add(col);
                                }
                            }
                            let inv_d = if split_sign {
                                omega / (1.0 - alpha_neg * s0 - alpha_pos * s1).max(d_min)
                            } else {
                                omega / (1.0 - alpha_neg * s0).max(d_min)
                            };
                            let si = inv_d.sqrt();
                            *id_ptr.add(i) = inv_d;
                            *isq_ptr.add(i) = si;
                            *cm_ptr.add(i) = inv_d - 2.0;
                            *iv_ptr.add(i) *= si;
                        }
                        for ti in 0..tail_nv {
                            let i = a0_dilu_tail + ti;
                            let p0 = l_ptr[i] as usize;
                            let p1 = l_ptr[i + 1] as usize;
                            let si = *isq_ptr.add(i);
                            for e in p0..p1 {
                                let col = l_col[e] as usize;
                                *lv_ptr.add(e) *= si * *isq_ptr.add(col);
                            }
                        }
                    }
                }
                // SAFETY: every element in `0..nl` and `0..l_val.len()` was written above.
                let inv_d_dilu = unsafe { crate::par::assume_init(inv_d_u) };
                let isq = unsafe { crate::par::assume_init(isq_u) };
                let c_mid = unsafe { crate::par::assume_init(cm_u) };
                let s_ls_bar = build_s_ls_bar(&inv_sqrt_d, false);
                crate::par::recycle_f64(inv_d_dilu);
                crate::par::recycle_f64(isq);
                (c_mid, s_ls_bar)
            };
            if !s_neg_pre.is_empty() {
                crate::par::recycle_f64(s_neg_pre);
            }
            if !s_pos_pre.is_empty() {
                crate::par::recycle_f64(s_pos_pre);
            }
            (c_mid, s_ls_bar, None, None, dilu_split, a0_dilu_tail)
        }
    } else {
        let s_ls_bar = if pool.threads() > 1 && ks > 0 && nl * ks >= 1_048_576 {
            build_s_ls_bar(&inv_sqrt_d, true)
        } else {
            build_s_ls_bar(&inv_sqrt_d, false)
        };
        (Vec::new(), s_ls_bar, None, None, Vec::new(), 0usize)
    };
    crate::par::recycle_u32(perm);

    // Transpose final D-ILU(0)-rescaled `L -> U` (or reuse `pre_u_opt` from IC(0) single transpose via `u_to_l_pos` gather).
    let (u_ptr, u_col, u_val, u_ic_val) = if l_val.is_empty() {
        (vec![0u32; nl + 1], Vec::new(), Vec::new(), None)
    } else if let Some((u_ptr, u_col, u_val, u_to_l_pos)) = pre_u_opt {
        if let Some(u_ic_val) = u_ic_val_pre {
            if !u_to_l_pos.is_empty() {
                crate::par::recycle_u32(u_to_l_pos);
            }
            (u_ptr, u_col, u_val, Some(u_ic_val))
        } else {
            let lic = l_ic_val.as_deref().expect("IC(0) u_ic_val requires l_ic_val");
            let nnz_l = lic.len();
            assert_eq!(u_to_l_pos.len(), nnz_l);
            let mut u_ic_u = crate::par::take_f32_uninit(nnz_l)
                .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0f32); nnz_l]);
            if nnz_l >= 32_768 && pool.threads() > 1 {
                let nt = pool.threads().min(12);
                let u_ic_p = SyncMutF32Ptr(u_ic_u.as_mut_ptr().cast::<f32>());
                let gather = |t: usize, n_t: usize| {
                    let _ = &u_ic_p;
                    for e in thread_slice(0, nnz_l, t, n_t) {
                        // SAFETY: `e < nnz_l` and `u_to_l_pos[e]` is a bijection over `0..nnz_l`.
                        unsafe { *u_ic_p.0.add(e) = *lic.get_unchecked(*u_to_l_pos.get_unchecked(e) as usize) };
                    }
                };
                if let Some(rp) = pool.rayon().filter(|rp| rp.current_num_threads() >= nt) {
                    rp.broadcast(|bctx| {
                        let t = bctx.index();
                        if t < nt {
                            gather(t, nt);
                        }
                    });
                } else {
                    crate::par::par_for_strided(pool, nt, |t| gather(t, nt));
                }
            } else {
                let u_ic_p = u_ic_u.as_mut_ptr().cast::<f32>();
                // SAFETY: `u_to_l_pos[e] < nnz_l` maps every `e in 0..nnz_l`.
                unsafe {
                    for e in 0..nnz_l {
                        *u_ic_p.add(e) = *lic.get_unchecked(*u_to_l_pos.get_unchecked(e) as usize);
                    }
                }
            }
            crate::par::recycle_u32(u_to_l_pos);
            // SAFETY: every slot `0..nnz_l` was written sequentially via `u_to_l_pos`.
            (u_ptr, u_col, u_val, Some(unsafe { crate::par::assume_init(u_ic_u) }))
        }
    } else if let Some((u_ptr, u_col, u_val)) = pre_u_dilu_opt {
        (u_ptr, u_col, u_val, None)
    } else if l_col.len() >= 32_768 && nl <= 262_144 && pool.threads() > 1 {
        let (u_ptr, u_col, u_val, _) = transpose_csr_with_opt_pos(nl, &l_ptr, &l_col, &l_val, TransposePos::None, None, pool);
        (u_ptr, u_col, u_val, None)
    } else if l_col.len() >= 32_768 && pool.threads() > 1 {
        let nnz_l = l_col.len();
        let u_deg: Vec<AtomicU32> = (0..nl).map(|_| AtomicU32::new(0)).collect();
        let nc_e = nnz_l.div_ceil(crate::par::CHUNK);
        crate::par::par_for_strided(pool, nc_e, |ci| {
            let e0 = ci * crate::par::CHUNK;
            let e1 = (e0 + crate::par::CHUNK).min(nnz_l);
            for &lo in &l_col[e0..e1] {
                u_deg[lo as usize].fetch_add(1, Ordering::Relaxed);
            }
        });
        let mut u_ptr = Vec::with_capacity(nl + 1);
        u_ptr.push(0u32);
        let mut u_tot = 0u32;
        for d in &u_deg {
            u_tot += d.load(Ordering::Relaxed);
            u_ptr.push(u_tot);
        }
        debug_assert_eq!(u_tot as usize, nnz_l);
        let u_cur: Vec<AtomicU32> = u_ptr[..nl].iter().map(|&p| AtomicU32::new(p)).collect();
        let mut u_col_u = crate::par::take_u32_uninit(u_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); u_tot as usize]);
        let mut u_val_u = crate::par::take_f64_uninit(u_tot as usize)
            .unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0.0); u_tot as usize]);
        let u_col_p = SyncMutU32Ptr(u_col_u.as_mut_ptr().cast::<u32>());
        let u_val_p = SyncMutPtr(u_val_u.as_mut_ptr().cast::<f64>());
        let chunk_v = nl.div_ceil(pool.threads()).max(1024);
        crate::par::par_for_strided(pool, nl.div_ceil(chunk_v), |ci| {
            let _ = (&u_col_p, &u_val_p);
            let hi0 = ci * chunk_v;
            let hi1 = (hi0 + chunk_v).min(nl);
            for hi in hi0..hi1 {
                let hi_u = hi as u32;
                let p0 = l_ptr[hi] as usize;
                let p1 = l_ptr[hi + 1] as usize;
                for (&lo, &v) in l_col[p0..p1].iter().zip(&l_val[p0..p1]) {
                    let du = u_cur[lo as usize].fetch_add(1, Ordering::Relaxed) as usize;
                    // SAFETY: every edge in `0..nnz_l` claims one unique slot `du`.
                    unsafe {
                        *u_col_p.0.add(du) = hi_u;
                        *u_val_p.0.add(du) = v;
                    }
                }
            }
        });
        // SAFETY: every slot in `0..u_tot` was written via `fetch_add` matching `u_deg`.
        let mut u_col = unsafe { crate::par::assume_init(u_col_u) };
        let mut u_val = unsafe { crate::par::assume_init(u_val_u) };
        sort_csr(&u_ptr, &mut u_col, &mut u_val);
        (u_ptr, u_col, u_val, None)
    } else {
        let (u_ptr, u_col, u_val, _) = transpose_csr_serial(nl, &l_ptr, &l_col, &l_val, TransposePos::None, u_deg_serial.as_deref(), None);
        if let Some(ud) = u_deg_serial.take() {
            crate::par::recycle_u32(ud);
        }
        (u_ptr, u_col, u_val, None)
    };

    // Build deterministic monotonic stages: parallel early colors, collapsing any remaining
    // tail colors into one serial (or prefix-split serial) tail stage.
    let max_chunks = if nl >= 100_000 { 16usize } else { 8usize };
    let is_par_color = |c: usize| -> bool {
        let a0 = col_off[c] as usize;
        let a1 = col_off[c + 1] as usize;
        let nv = a1 - a0;
        if nv < 16 {
            return false;
        }
        let color_edges = (u_ptr[a1] - u_ptr[a0] + l_ptr[a1] - l_ptr[a0]) as usize;
        let color_work = color_edges + nv * ks;
        nv >= 128 || color_work >= 2_500
    };
    let mut stages = Vec::new();
    let mut sub_bounds = Vec::new();
    let mut l_split = Vec::new();
    let mut pre_bounds = Vec::new();
    sub_bounds.push(0u32);
    let mut c = 0usize;
    while c < ncolors && is_par_color(c) {
        let a0 = col_off[c] as usize;
        let a1 = col_off[c + 1] as usize;
        let sc0 = (sub_bounds.len() - 1) as u32;
        let nv = a1 - a0;
        let n_ch = max_chunks.min(nv).max(1);
        let ks_w = ks.max(1);
        let tot_w = (u_ptr[a1] - u_ptr[a0] + l_ptr[a1] - l_ptr[a0]) as usize + nv * ks_w;
        let mut ch_done = 0usize;
        let mut acc_w = 0usize;
        for j in a0..a1 {
            acc_w += (u_ptr[j + 1] - u_ptr[j] + l_ptr[j + 1] - l_ptr[j]) as usize + ks_w;
            let next = j + 1;
            if ch_done + 1 < n_ch && (acc_w >= ((ch_done + 1) * tot_w) / n_ch || (a1 - next) == (n_ch - ch_done - 1)) {
                sub_bounds.push(next as u32);
                ch_done += 1;
            }
        }
        if *sub_bounds.last().unwrap() as usize != a1 {
            sub_bounds.push(a1 as u32);
        }
        let sc1 = (sub_bounds.len() - 1) as u32;
        stages.push(WaveStage::Parallel { sc0, sc1 });
        c += 1;
    }
    if c < ncolors {
        let a0 = col_off[c] as usize;
        let sc = (sub_bounds.len() - 1) as u32;
        sub_bounds.push(nl as u32);
        let reuse_dilu_split = !dilu_split.is_empty() && a0 == a0_dilu_tail;
        let prefix_edges: usize = if reuse_dilu_split {
            (a0..nl).enumerate().map(|(ti, j)| (dilu_split[ti] - l_ptr[j]) as usize).sum()
        } else {
            (a0..nl)
                .map(|j| {
                    let p0 = l_ptr[j] as usize;
                    let p1 = l_ptr[j + 1] as usize;
                    l_col[p0..p1].iter().filter(|&&col| (col as usize) < a0).count()
                })
                .sum()
        };
        if a0 > 0 && prefix_edges >= 4096 {
            let mut l_split_u = crate::par::take_u32_uninit(nl).unwrap_or_else(|_| vec![std::mem::MaybeUninit::new(0u32); nl]);
            for x in &mut l_split_u[..a0] {
                x.write(0);
            }
            // SAFETY: `0..a0` written above; `a0..nl` written immediately below.
            l_split = unsafe { crate::par::assume_init(l_split_u) };
            if reuse_dilu_split {
                l_split[a0..nl].copy_from_slice(&dilu_split);
            } else if l_ic_val.is_some() {
                for j in a0..nl {
                    let p0 = l_ptr[j] as usize;
                    let p1 = l_ptr[j + 1] as usize;
                    l_split[j] = (p0 + l_col[p0..p1].partition_point(|&col| (col as usize) < a0)) as u32;
                }
            } else if pool.threads() > 1 && prefix_edges >= 32_768 && (nl - a0) >= 512 {
                let lc_p = SyncMutU32Ptr(l_col.as_mut_ptr());
                let lv_p = SyncMutPtr(l_val.as_mut_ptr());
                let lic_p = SyncMutF32Ptr(l_ic_val.as_mut().map_or(std::ptr::null_mut(), |v| v.as_mut_ptr()));
                let ls_p = SyncMutU32Ptr(l_split.as_mut_ptr());
                let has_lic = l_ic_val.is_some();
                let nv_t = nl - a0;
                let nt_s = pool.threads().min(8).min(nv_t).max(1);
                let next_j = AtomicUsize::new(0);
                crate::par::par_for_strided(pool, nt_s, |_| {
                    let _ = (&lc_p, &lv_p, &lic_p, &ls_p);
                    let mut tmp_c = Vec::<u32>::new();
                    let mut tmp_v = Vec::<f64>::new();
                    let mut tmp_ic = Vec::<f32>::new();
                    loop {
                        let k = next_j.fetch_add(1, Ordering::Relaxed);
                        if k >= nv_t {
                            break;
                        }
                        let j = nl - 1 - k;
                        let p0 = l_ptr[j] as usize;
                        let p1 = l_ptr[j + 1] as usize;
                        let mut w = p0;
                        tmp_c.clear();
                        tmp_v.clear();
                        if has_lic {
                            tmp_ic.clear();
                            // SAFETY: disjoint rows `j` own disjoint slices `[p0..p1)` in `l_col`, `l_val`, `l_ic_val`, and slot `j` in `l_split`.
                            unsafe {
                                for e in p0..p1 {
                                    let col = *lc_p.0.add(e);
                                    let val = *lv_p.0.add(e);
                                    let vic = *lic_p.0.add(e);
                                    if (col as usize) < a0 {
                                        *lc_p.0.add(w) = col;
                                        *lv_p.0.add(w) = val;
                                        *lic_p.0.add(w) = vic;
                                        w += 1;
                                    } else {
                                        tmp_c.push(col);
                                        tmp_v.push(val);
                                        tmp_ic.push(vic);
                                    }
                                }
                                std::ptr::copy_nonoverlapping(tmp_c.as_ptr(), lc_p.0.add(w), tmp_c.len());
                                std::ptr::copy_nonoverlapping(tmp_v.as_ptr(), lv_p.0.add(w), tmp_v.len());
                                std::ptr::copy_nonoverlapping(tmp_ic.as_ptr(), lic_p.0.add(w), tmp_ic.len());
                                *ls_p.0.add(j) = w as u32;
                            }
                        } else {
                            // SAFETY: disjoint rows `j` own disjoint slices `[p0..p1)` in `l_col`, `l_val`, and slot `j` in `l_split`.
                            unsafe {
                                for e in p0..p1 {
                                    let col = *lc_p.0.add(e);
                                    let val = *lv_p.0.add(e);
                                    if (col as usize) < a0 {
                                        *lc_p.0.add(w) = col;
                                        *lv_p.0.add(w) = val;
                                        w += 1;
                                    } else {
                                        tmp_c.push(col);
                                        tmp_v.push(val);
                                    }
                                }
                                std::ptr::copy_nonoverlapping(tmp_c.as_ptr(), lc_p.0.add(w), tmp_c.len());
                                std::ptr::copy_nonoverlapping(tmp_v.as_ptr(), lv_p.0.add(w), tmp_v.len());
                                *ls_p.0.add(j) = w as u32;
                            }
                        }
                    }
                });
            } else {
                let mut tmp_c = Vec::<u32>::new();
                let mut tmp_v = Vec::<f64>::new();
                let mut tmp_ic = Vec::<f32>::new();
                for j in a0..nl {
                    let p0 = l_ptr[j] as usize;
                    let p1 = l_ptr[j + 1] as usize;
                    let mut w = p0;
                    tmp_c.clear();
                    tmp_v.clear();
                    if let Some(lic) = l_ic_val.as_mut() {
                        tmp_ic.clear();
                        for e in p0..p1 {
                            let col = l_col[e];
                            let val = l_val[e];
                            let vic = lic[e];
                            if (col as usize) < a0 {
                                l_col[w] = col;
                                l_val[w] = val;
                                lic[w] = vic;
                                w += 1;
                            } else {
                                tmp_c.push(col);
                                tmp_v.push(val);
                                tmp_ic.push(vic);
                            }
                        }
                        let mid = w;
                        l_col[mid..p1].copy_from_slice(&tmp_c);
                        l_val[mid..p1].copy_from_slice(&tmp_v);
                        lic[mid..p1].copy_from_slice(&tmp_ic);
                        l_split[j] = mid as u32;
                    } else {
                        for e in p0..p1 {
                            let col = l_col[e];
                            let val = l_val[e];
                            if (col as usize) < a0 {
                                l_col[w] = col;
                                l_val[w] = val;
                                w += 1;
                            } else {
                                tmp_c.push(col);
                                tmp_v.push(val);
                            }
                        }
                        let mid = w;
                        l_col[mid..p1].copy_from_slice(&tmp_c);
                        l_val[mid..p1].copy_from_slice(&tmp_v);
                        l_split[j] = mid as u32;
                    }
                }
            }
            pre_bounds.push(a0 as u32);
            let nv_tail = nl - a0;
            let n_ch = max_chunks.min(nv_tail).max(1);
            let tot_pre_w = nv_tail * 4 + prefix_edges;
            let mut ch_done = 0usize;
            let mut acc_w = 0usize;
            for j in a0..nl {
                acc_w += 4 + (l_split[j] - l_ptr[j]) as usize;
                let next = j + 1;
                if ch_done + 1 < n_ch && (acc_w >= ((ch_done + 1) * tot_pre_w) / n_ch || (nl - next) == (n_ch - ch_done - 1)) {
                    pre_bounds.push(next as u32);
                    ch_done += 1;
                }
            }
            if *pre_bounds.last().unwrap() as usize != nl {
                pre_bounds.push(nl as u32);
            }
            stages.push(WaveStage::SplitSerial { sc, pre_sc0: 0, pre_sc1: (pre_bounds.len() - 1) as u32 });
        } else {
            stages.push(WaveStage::Serial { sc });
        }
    }
    crate::par::recycle_u32(dilu_split);

    assert_eq!(col_off[ncolors] as usize, nl);
    assert_eq!(u_ptr.len(), nl + 1);
    assert_eq!(l_ptr.len(), nl + 1);
    assert_eq!(u_ptr[nl] as usize, u_col.len());
    assert_eq!(u_col.len(), u_val.len());
    assert_eq!(l_ptr[nl] as usize, l_col.len());
    assert_eq!(l_col.len(), l_val.len());
    debug_assert!(u_col.iter().all(|&c| (c as usize) < nl));
    debug_assert!(l_col.iter().all(|&c| (c as usize) < nl));
    assert_eq!(s_ls_bar.len(), nl * ks_pad);
    assert_eq!(l_ss_bar.len(), ks * ks);
    assert_eq!(inv_sqrt_d.len(), nl + ks);
    assert!(c_mid.is_empty() || c_mid.len() == nl);
    assert_eq!(*sub_bounds.last().unwrap() as usize, nl);

    // Pad column indices with 24 trailing zero sentinels (`0 < nl`) so AVX-512 `+12..+19` lookahead prefetches never read out of bounds.
    let mut u_col = u_col;
    let mut l_col = l_col;
    u_col.extend_from_slice(&[0u32; 24]);
    l_col.extend_from_slice(&[0u32; 24]);

    let ic0 = match (l_ic_val, u_ic_val, ic0_meta) {
        (Some(l_ic_val), Some(u_ic_val), Some((isq_ic, s_ss_bar, dense_s))) => {
            let n_spmv = if nl >= 1024 { 16usize.min(nl) } else { 1usize };
            let mut spmv_bounds = Vec::with_capacity(n_spmv + 1);
            spmv_bounds.push(0u32);
            if n_spmv <= 1 {
                spmv_bounds.push(nl as u32);
            } else {
                let ks_w = ks.max(1);
                let tot_w: usize = (0..nl)
                    .map(|j| (l_ptr[j + 1] - l_ptr[j] + u_ptr[j + 1] - u_ptr[j]) as usize + ks_w)
                    .sum();
                let mut ch_done = 0usize;
                let mut acc_w = 0usize;
                for j in 0..nl {
                    acc_w += (l_ptr[j + 1] - l_ptr[j] + u_ptr[j + 1] - u_ptr[j]) as usize + ks_w;
                    let next = j + 1;
                    if ch_done + 1 < n_spmv && (acc_w >= ((ch_done + 1) * tot_w) / n_spmv || (nl - next) == (n_spmv - ch_done - 1)) {
                        spmv_bounds.push(next as u32);
                        ch_done += 1;
                    }
                }
                if *spmv_bounds.last().unwrap() as usize != nl {
                    spmv_bounds.push(nl as u32);
                }
            }
            Some(Ic0Data {
                l_ic_val,
                u_ic_val,
                isq_ic,
                s_ss_bar,
                dense_s,
                spmv_bounds,
            })
        }
        _ => None,
    };

    (
        EisenstatSsor {
            peel_steps: Vec::new(),
            peel_s_ls: Vec::new(),
            small_keep,
            large_keep,
            stages,
            sub_bounds,
            u_ptr,
            u_col,
            u_val,
            l_ptr,
            l_col,
            l_val,
            l_split,
            pre_bounds,
            s_ls_bar,
            ks_pad,
            l_ss_bar,
            inv_sqrt_d,
            c_mid,
            ic0,
        },
        inv_perm,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn vec_update_dot_chunk_avx2_w1(
    v0: usize,
    v1: usize,
    x_ptr: *mut f64,
    r_ptr: *mut f64,
    b_ptr: *const f64,
    p_ptr: *const f64,
    q_ptr: *const f64,
    g: f64,
) -> (f64, f64) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid `v0..v1` ranges.
    unsafe {
        let gv = _mm256_set1_pd(g);
        let mut tb_v = _mm256_setzero_pd();
        let mut rn_v = _mm256_setzero_pd();
        let mut j = v0;
        while j + 4 <= v1 {
            let x = _mm256_loadu_pd(x_ptr.add(j));
            let p = _mm256_loadu_pd(p_ptr.add(j));
            let r = _mm256_loadu_pd(r_ptr.add(j));
            let q = _mm256_loadu_pd(q_ptr.add(j));
            let b = _mm256_loadu_pd(b_ptr.add(j));
            let xn = _mm256_fmadd_pd(gv, p, x);
            let rn = _mm256_fnmadd_pd(gv, q, r);
            _mm256_storeu_pd(x_ptr.add(j), xn);
            _mm256_storeu_pd(r_ptr.add(j), rn);
            tb_v = _mm256_fmadd_pd(xn, _mm256_add_pd(b, rn), tb_v);
            rn_v = _mm256_fmadd_pd(rn, rn, rn_v);
            j += 4;
        }
        let h_tb = _mm_add_pd(_mm256_castpd256_pd128(tb_v), _mm256_extractf128_pd::<1>(tb_v));
        let mut tb = _mm_cvtsd_f64(_mm_add_sd(h_tb, _mm_unpackhi_pd(h_tb, h_tb)));
        let h_rn = _mm_add_pd(_mm256_castpd256_pd128(rn_v), _mm256_extractf128_pd::<1>(rn_v));
        let mut rn_s = _mm_cvtsd_f64(_mm_add_sd(h_rn, _mm_unpackhi_pd(h_rn, h_rn)));
        while j < v1 {
            let xi = g.mul_add(*p_ptr.add(j), *x_ptr.add(j));
            let ri = (-g).mul_add(*q_ptr.add(j), *r_ptr.add(j));
            *x_ptr.add(j) = xi;
            *r_ptr.add(j) = ri;
            tb = xi.mul_add(*b_ptr.add(j) + ri, tb);
            rn_s = ri.mul_add(ri, rn_s);
            j += 1;
        }
        (tb, rn_s)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn vec_update_dot_chunk_avx2_w2(
    v0: usize,
    v1: usize,
    x_ptr: *mut f64,
    r_ptr: *mut f64,
    b_ptr: *const f64,
    p_ptr: *const f64,
    q_ptr: *const f64,
    gamma: &[f64; 2],
) -> ([f64; 2], [f64; 2]) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid `v0..v1` ranges with stride 2.
    unsafe {
        let gv = _mm256_broadcast_pd(&*(gamma.as_ptr().cast::<__m128d>()));
        let mut tb_v = _mm256_setzero_pd();
        let mut rn_v = _mm256_setzero_pd();
        let mut j = v0;
        while j + 2 <= v1 {
            let off = j * 2;
            let x = _mm256_loadu_pd(x_ptr.add(off));
            let p = _mm256_loadu_pd(p_ptr.add(off));
            let r = _mm256_loadu_pd(r_ptr.add(off));
            let q = _mm256_loadu_pd(q_ptr.add(off));
            let b = _mm256_loadu_pd(b_ptr.add(off));
            let xn = _mm256_fmadd_pd(gv, p, x);
            let rn = _mm256_fnmadd_pd(gv, q, r);
            _mm256_storeu_pd(x_ptr.add(off), xn);
            _mm256_storeu_pd(r_ptr.add(off), rn);
            tb_v = _mm256_fmadd_pd(xn, _mm256_add_pd(b, rn), tb_v);
            rn_v = _mm256_fmadd_pd(rn, rn, rn_v);
            j += 2;
        }
        let mut tb_128 = _mm_add_pd(_mm256_castpd256_pd128(tb_v), _mm256_extractf128_pd::<1>(tb_v));
        let mut rn_128 = _mm_add_pd(_mm256_castpd256_pd128(rn_v), _mm256_extractf128_pd::<1>(rn_v));
        if j < v1 {
            let off = j * 2;
            let g128 = _mm256_castpd256_pd128(gv);
            let x = _mm_loadu_pd(x_ptr.add(off));
            let p = _mm_loadu_pd(p_ptr.add(off));
            let r = _mm_loadu_pd(r_ptr.add(off));
            let q = _mm_loadu_pd(q_ptr.add(off));
            let b = _mm_loadu_pd(b_ptr.add(off));
            let xn = _mm_fmadd_pd(g128, p, x);
            let rn = _mm_fnmadd_pd(g128, q, r);
            _mm_storeu_pd(x_ptr.add(off), xn);
            _mm_storeu_pd(r_ptr.add(off), rn);
            tb_128 = _mm_fmadd_pd(xn, _mm_add_pd(b, rn), tb_128);
            rn_128 = _mm_fmadd_pd(rn, rn, rn_128);
        }
        let mut tb = [0.0f64; 2];
        let mut rn = [0.0f64; 2];
        _mm_storeu_pd(tb.as_mut_ptr(), tb_128);
        _mm_storeu_pd(rn.as_mut_ptr(), rn_128);
        (tb, rn)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn update_p_chunk_avx2_w1(v0: usize, v1: usize, p_ptr: *mut f64, r_ptr: *const f64, b: f64) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid `v0..v1` ranges.
    unsafe {
        let bv = _mm256_set1_pd(b);
        let mut j = v0;
        while j + 4 <= v1 {
            let pv = _mm256_fmadd_pd(bv, _mm256_loadu_pd(p_ptr.add(j)), _mm256_loadu_pd(r_ptr.add(j)));
            _mm256_storeu_pd(p_ptr.add(j), pv);
            j += 4;
        }
        while j < v1 {
            *p_ptr.add(j) = b.mul_add(*p_ptr.add(j), *r_ptr.add(j));
            j += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn update_p_chunk_avx2_w2(v0: usize, v1: usize, p_ptr: *mut f64, r_ptr: *const f64, beta: &[f64; 2]) {
    use std::arch::x86_64::*;
    // SAFETY: caller guarantees valid `v0..v1` ranges with stride 2.
    unsafe {
        let bv = _mm256_broadcast_pd(&*(beta.as_ptr().cast::<__m128d>()));
        let mut j = v0;
        while j + 2 <= v1 {
            let off = j * 2;
            let pv = _mm256_fmadd_pd(bv, _mm256_loadu_pd(p_ptr.add(off)), _mm256_loadu_pd(r_ptr.add(off)));
            _mm256_storeu_pd(p_ptr.add(off), pv);
            j += 2;
        }
        if j < v1 {
            let off = j * 2;
            let b128 = _mm256_castpd256_pd128(bv);
            let pv = _mm_fmadd_pd(b128, _mm_loadu_pd(p_ptr.add(off)), _mm_loadu_pd(r_ptr.add(off)));
            _mm_storeu_pd(p_ptr.add(off), pv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn vec_update_dot_chunk_inner<const W: usize, const AVX2: bool>(
    vc: usize,
    nk: usize,
    x_ptr: *mut f64,
    r_ptr: *mut f64,
    b_ptr: *const f64,
    p_ptr: *const f64,
    q_ptr: *const f64,
    gamma: &[f64; W],
    vc_txbr_ptr: *mut f64,
    vc_rho_ptr: *mut f64,
) {
    let v0 = vc * VEC_CHUNK;
    let v1 = (v0 + VEC_CHUNK).min(nk);
    #[cfg(target_arch = "x86_64")]
    if AVX2 && W == 1 {
        unsafe {
            let (tb, rn) = vec_update_dot_chunk_avx2_w1(v0, v1, x_ptr, r_ptr, b_ptr, p_ptr, q_ptr, gamma[0]);
            *vc_txbr_ptr.add(vc * REDUCE_STRIDE) = tb;
            *vc_rho_ptr.add(vc * REDUCE_STRIDE) = rn;
        }
        return;
    } else if AVX2 && W == 2 {
        unsafe {
            let (tb, rn) = vec_update_dot_chunk_avx2_w2(
                v0,
                v1,
                x_ptr,
                r_ptr,
                b_ptr,
                p_ptr,
                q_ptr,
                &*(gamma.as_ptr().cast::<[f64; 2]>()),
            );
            *vc_txbr_ptr.add(vc * REDUCE_STRIDE) = tb[0];
            *vc_txbr_ptr.add(vc * REDUCE_STRIDE + 1) = tb[1];
            *vc_rho_ptr.add(vc * REDUCE_STRIDE) = rn[0];
            *vc_rho_ptr.add(vc * REDUCE_STRIDE + 1) = rn[1];
        }
        return;
    }
    let mut txbr = [0.0f64; W];
    let mut rho_new = [0.0f64; W];
    unsafe {
        for j in v0..v1 {
            let off = j * W;
            for l in 0..W {
                let g = gamma[l];
                let xi = *x_ptr.add(off + l) + g * *p_ptr.add(off + l);
                let ri = *r_ptr.add(off + l) - g * *q_ptr.add(off + l);
                *x_ptr.add(off + l) = xi;
                *r_ptr.add(off + l) = ri;
                txbr[l] += xi * (*b_ptr.add(off + l) + ri);
                rho_new[l] += ri * ri;
            }
        }
        for l in 0..W {
            *vc_txbr_ptr.add(vc * REDUCE_STRIDE + l) = txbr[l];
            *vc_rho_ptr.add(vc * REDUCE_STRIDE + l) = rho_new[l];
        }
    }
}

#[inline(always)]
unsafe fn update_p_chunk_inner<const W: usize, const AVX2: bool>(vc: usize, nk: usize, p_ptr: *mut f64, r_ptr: *const f64, beta: &[f64; W]) {
    let v0 = vc * VEC_CHUNK;
    let v1 = (v0 + VEC_CHUNK).min(nk);
    #[cfg(target_arch = "x86_64")]
    if AVX2 && W == 1 {
        unsafe {
            update_p_chunk_avx2_w1(v0, v1, p_ptr, r_ptr, beta[0]);
        }
        return;
    } else if AVX2 && W == 2 {
        unsafe {
            update_p_chunk_avx2_w2(v0, v1, p_ptr, r_ptr, &*(beta.as_ptr().cast::<[f64; 2]>()));
        }
        return;
    }
    unsafe {
        for j in v0..v1 {
            let off = j * W;
            for l in 0..W {
                *p_ptr.add(off + l) = *r_ptr.add(off + l) + beta[l] * *p_ptr.add(off + l);
            }
        }
    }
}

/// Marker kept for internal doc links to [`super::coupled::compute_small_block_columns_direct`].
pub(crate) fn _marker(_st: &Structure) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::{Ops, Scratch, weight_state};
    use crate::par::with_pool;
    use crate::precond::coupled::compute_small_block_columns;
    use crate::rng::SplitMix64;
    use crate::session::Term;
    use crate::solve::{FeSolver, SolverConfig};

    fn symmetric_csr(n: usize, edges: &[(usize, usize)]) -> Csr {
        let mut adj = vec![Vec::<usize>::new(); n];
        for i in 0..n {
            adj[i].push(i);
        }
        for &(u, v) in edges {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let mut ptr = Vec::with_capacity(n + 1);
        ptr.push(0u32);
        let mut col = Vec::new();
        let mut val = Vec::new();
        for (i, nbrs) in adj.iter_mut().enumerate() {
            nbrs.sort_unstable();
            nbrs.dedup();
            let deg = nbrs.len().saturating_sub(1) as f64;
            for &j in nbrs.iter() {
                col.push(j as u32);
                val.push(if j == i { deg + 1.0 } else { -1.0 });
            }
            ptr.push(col.len() as u32);
        }
        Csr { n, ptr, col, val }
    }

    #[test]
    fn is_expander_distinguishes_band_grid_and_expander() {
        // 1. Small graph (< 2000) -> false.
        let small = symmetric_csr(500, &[]);
        assert!(!is_expander(&small));
        assert!(!is_expander_upper(&[], &[]));

        let upper_from_sym = |c: &Csr| -> (Vec<u32>, Vec<u32>) {
            let mut up = vec![0u32];
            let mut uc = Vec::new();
            for i in 0..c.n {
                for &j in &c.col[c.ptr[i] as usize..c.ptr[i + 1] as usize] {
                    if j as usize > i {
                        uc.push(j);
                    }
                }
                up.push(uc.len() as u32);
            }
            (up, uc)
        };

        // 2. Band graph on 4000 nodes, width 8 -> false.
        let n = 4000;
        let mut band_edges = Vec::new();
        for i in 0..n {
            for d in 1..=8 {
                band_edges.push((i, (i + d) % n));
            }
        }
        let band = symmetric_csr(n, &band_edges);
        assert!(!is_expander(&band));
        let (up, uc) = upper_from_sym(&band);
        assert!(!is_expander_upper(&up, &uc));

        // 3. 2D 70x70 grid (4900 nodes, deg 4) -> false.
        let g = 70;
        let mut grid_edges = Vec::new();
        for y in 0..g {
            for x in 0..g {
                let u = y * g + x;
                if x + 1 < g {
                    grid_edges.push((u, u + 1));
                }
                if y + 1 < g {
                    grid_edges.push((u, u + g));
                }
            }
        }
        let grid = symmetric_csr(g * g, &grid_edges);
        assert!(!is_expander(&grid));
        let (up, uc) = upper_from_sym(&grid);
        assert!(!is_expander_upper(&up, &uc));

        // 4. 2D 70x70 grid + 10 global hubs -> still false (hubs are skipped).
        let mut grid_hub_edges = grid_edges;
        for h in 0..10 {
            for v in (h..g * g).step_by(10) {
                grid_hub_edges.push((h, v));
            }
        }
        let grid_hub = symmetric_csr(g * g, &grid_hub_edges);
        assert!(!is_expander(&grid_hub));
        let (up, uc) = upper_from_sym(&grid_hub);
        assert!(!is_expander_upper(&up, &uc));

        // 5. 3D 16x16x16 grid (4096 nodes, deg 6) -> false.
        let g3 = 16;
        let mut g3_edges = Vec::new();
        for x in 0..g3 {
            for y in 0..g3 {
                for z in 0..g3 {
                    let u = (x * g3 + y) * g3 + z;
                    if x + 1 < g3 {
                        g3_edges.push((u, u + g3 * g3));
                    }
                    if y + 1 < g3 {
                        g3_edges.push((u, u + g3));
                    }
                    if z + 1 < g3 {
                        g3_edges.push((u, u + 1));
                    }
                }
            }
        }
        let grid3 = symmetric_csr(g3 * g3 * g3, &g3_edges);
        assert!(!is_expander(&grid3));
        let (up, uc) = upper_from_sym(&grid3);
        assert!(!is_expander_upper(&up, &uc));

        // 6. Random 20-regular expander on 5000 nodes -> true.
        let m_exp = 5000;
        let mut rng = SplitMix64::new(12345);
        let mut exp_edges = Vec::with_capacity(m_exp * 10);
        for i in 0..m_exp {
            for _ in 0..10 {
                let j = (rng.next_u64() as usize) % m_exp;
                exp_edges.push((i, j));
            }
        }
        let exp = symmetric_csr(m_exp, &exp_edges);
        assert!(is_expander(&exp));
        let (up, uc) = upper_from_sym(&exp);
        assert!(is_expander_upper(&up, &uc));
    }

    #[test]
    fn eisenstat_apply_and_solve_match_exact_and_determinism() {
        // 4FE bipartite-like panel (nl~4200, T=1/4/8 exercises parallel SpinBarrier at nt=4,8).
        let g1_n = 2400;
        let per = 8;
        let n = g1_n * per;
        let mut rng = SplitMix64::new(77);
        let (mut g1, mut g2, mut g3, mut g4) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut w = Vec::with_capacity(n);
        for i in 0..g1_n as u32 {
            for t in 0..per as u32 {
                g1.push(i);
                g2.push((i + t) % 5);
                g3.push((i * 7 + t * 13 + (rng.next_u64() % 23) as u32) % 3000);
                g4.push((i * 3 + t * 5 + (rng.next_u64() % 11) as u32) % 1200);
                w.push(0.5 + rng.next_f64());
            }
        }
        let terms = vec![
            Term { factors: vec![0], codes: g1.into(), g: g1_n, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: g2.into(), g: 5, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: g3.into(), g: 3000, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![3], codes: g4.into(), g: 1200, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];

        let cols_w = 5usize;
        let mut outs = Vec::new();
        for threads in [1usize, 4, 8] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let fe = FeSolver::new(&terms, Some(&w), n, SolverConfig { small_limit: 8, ..SolverConfig::default() }, pool, &ctx).unwrap();
                let st = fe.structure();
                let ws = weight_state(st, Some(w.clone()), pool).unwrap();
                let ops = Ops { st, ws: &ws };
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let large_keep: Vec<u32> = (st.m_small..st.m).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let mut scratch = Scratch::default();

                let agg = ops.joint_seg_agg(pool).unwrap();
                let jc = ops.joint_cells(pool).unwrap();
                let (u_ptr, u_col, u_val, diag_l) = ops.assemble_joint_large_upper(&agg, &jc, &large_keep, pool).unwrap();

                let ks = small_keep.len();
                let nl = large_keep.len();
                let mut e_s = vec![0.0; st.m * ks];
                for (a, &gk) in small_keep.iter().enumerate() {
                    e_s[gk as usize * ks + a] = 1.0;
                }
                let mut out_es = vec![0.0; st.m * ks];
                ops.apply(&e_s, ks, &mut out_es, &mut scratch, pool).unwrap();
                let mut s_ss = vec![0.0; ks * ks];
                for (a, &gk) in small_keep.iter().enumerate() {
                    s_ss[a * ks..(a + 1) * ks].copy_from_slice(&out_es[gk as usize * ks..(gk as usize + 1) * ks]);
                }
                let mut s_ls = vec![0.0; nl * ks];
                for (i, &gl) in large_keep.iter().enumerate() {
                    s_ls[i * ks..(i + 1) * ks].copy_from_slice(&out_es[gl as usize * ks..(gl as usize + 1) * ks]);
                }
                let es = EisenstatSsor::from_joint_large_upper(st.m, small_keep, large_keep, &s_ss, &s_ls, u_ptr, u_col, u_val, &diag_l, pool);

                // RHS in range(S): test w = 5 columns (exercises W=4 batch + W=1 tail).
                let mut x_true = vec![0.0; st.m * cols_w];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        x_true[i * cols_w + c] = (((i * (c + 3)) % 13) as f64 - 6.0) * 0.1;
                    }
                }
                let mut rhs = vec![0.0; st.m * cols_w];
                ops.apply(&x_true, cols_w, &mut rhs, &mut scratch, pool).unwrap();

                let mut x = vec![0.0; st.m * cols_w];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        x[i * cols_w + c] = 0.03 * ((c + 1) as f64) * if c % 2 == 0 { 1.0 } else { -1.0 };
                    }
                }
                let mut sx0 = vec![0.0; st.m * cols_w];
                ops.apply(&x, cols_w, &mut sx0, &mut scratch, pool).unwrap();
                let r0: Vec<f64> = rhs.iter().zip(&sx0).map(|(a, b)| a - b).collect();
                let mut xb_xr = [0.0f64; 5];
                let mut ss1 = [0.0f64; 5];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        xb_xr[c] += x[i * cols_w + c] * (rhs[i * cols_w + c] + r0[i * cols_w + c]);
                        ss1[c] += x_true[i * cols_w + c] * rhs[i * cols_w + c];
                    }
                }
                let ss0 = ss1;
                ss1.iter_mut().for_each(|v| *v *= 2.0);
                let out = es
                    .solve_columns(st.m, &r0, &mut x, &[true; 5], &xb_xr, &ss1, &ss0, 1e-10, 500, 0, 500, false, pool, &ctx)
                    .unwrap();
                assert!(!out.stalled && out.iters > 0 && out.iters < 250);

                let mut sx = vec![0.0; st.m * cols_w];
                ops.apply(&x, cols_w, &mut sx, &mut scratch, pool).unwrap();
                let err: f64 = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
                assert!(err < 1e-8, "Eisenstat S x mismatch: {err:e}");

                // Verify mv_col consistency & apply symmetry.
                let mut z_out = vec![0.0; st.m * 2];
                let rhs2: Vec<f64> = rhs.chunks_exact(cols_w).flat_map(|row| [row[0], row[1]]).collect();
                es.apply(st.m, &rhs2, &mut z_out, 2, pool);
                let mut s12 = 0.0;
                let mut s21 = 0.0;
                for i in 0..st.m {
                    s12 += rhs2[i * 2] * z_out[i * 2 + 1];
                    s21 += rhs2[i * 2 + 1] * z_out[i * 2];
                }
                assert!((s12 - s21).abs() <= 1e-12 * s12.abs().max(1.0));
                let p_test = vec![0.25f64; nl + ks];
                let mut t_tmp = vec![0.0; nl + ks];
                let mut q_tmp = vec![0.0; nl + ks];
                let pq_mv = es.mv_col(&p_test, &mut t_tmp, &mut q_tmp);
                assert!(pq_mv > 0.0 && pq_mv.is_finite());

                outs.push((x, z_out));
            })
            .unwrap();
        }
        let _ = compute_small_block_columns;
        for t in 1..outs.len() {
            assert!(outs[0].0.iter().zip(&outs[t].0).all(|(a, b)| a.to_bits() == b.to_bits()), "non-deterministic solve_columns");
            assert!(outs[0].1.iter().zip(&outs[t].1).all(|(a, b)| a.to_bits() == b.to_bits()), "non-deterministic apply");
        }
    }

    #[test]
    fn from_joint_large_upper_parallel_colored_determinism() {
        // Construct upper CSR with nl=4096 and > 36_000 off-diagonal edges (>= 32_768 threshold)
        // to exercise parallel AtomicU32 degree-count & scatter inside `build_colored`.
        let nl = 4096usize;
        let ks = 4usize;
        let m = ks + nl;
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..m as u32).collect();
        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            s_ss[a * ks + a] = 24.0;
        }
        let mut s_ls = vec![0.0f64; nl * ks];
        for i in 0..nl {
            for a in 0..ks {
                s_ls[i * ks + a] = (((i + a) % 5) as f64 - 2.0) * 0.02;
            }
        }
        let mut u_ptr = Vec::with_capacity(nl + 1);
        let mut u_col = Vec::with_capacity(nl * 9);
        let mut u_val = Vec::with_capacity(nl * 9);
        let diag_l = vec![32.0f64; nl];
        u_ptr.push(0u32);
        let offsets = [1usize, 2, 3, 5, 7, 11, 13, 17, 19];
        for u in 0..nl {
            for &d in &offsets {
                let v = u + d;
                if v < nl {
                    u_col.push(v as u32);
                    u_val.push(-0.5 / ((d % 3 + 1) as f64));
                }
            }
            u_ptr.push(u_col.len() as u32);
        }
        assert!(u_col.len() >= 32_768);

        let mut rhs = vec![0.0f64; m * 2];
        for i in 0..m {
            rhs[i * 2] = ((i % 13) as f64 - 6.0) * 0.25;
            rhs[i * 2 + 1] = ((i % 7) as f64 - 3.0) * 0.5;
        }

        let mut outs = Vec::new();
        for threads in [1usize, 4usize] {
            with_pool(threads, |pool| {
                let es = EisenstatSsor::from_joint_large_upper(
                    m,
                    small_keep.clone(),
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr.clone(),
                    u_col.clone(),
                    u_val.clone(),
                    &diag_l,
                    pool,
                );
                let mut z = vec![0.0f64; m * 2];
                es.apply(m, &rhs, &mut z, 2, pool);
                let mut s12 = 0.0f64;
                let mut s21 = 0.0f64;
                for i in 0..m {
                    s12 += rhs[i * 2] * z[i * 2 + 1];
                    s21 += rhs[i * 2 + 1] * z[i * 2];
                }
                assert!((s12 - s21).abs() < 1e-11 * s12.abs().max(1.0));
                outs.push((
                    es.u_ptr.clone(),
                    es.u_col.clone(),
                    es.u_val.clone(),
                    es.l_ptr.clone(),
                    es.l_col.clone(),
                    es.l_val.clone(),
                    z,
                ));
            })
            .unwrap();
        }
        assert_eq!(outs[0].0, outs[1].0);
        assert_eq!(outs[0].1, outs[1].1);
        assert_eq!(outs[0].3, outs[1].3);
        assert_eq!(outs[0].4, outs[1].4);
        assert!(outs[0].2.iter().zip(&outs[1].2).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(outs[0].5.iter().zip(&outs[1].5).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(outs[0].6.iter().zip(&outs[1].6).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn eisenstat_dilu_single_block_matches_exact_and_determinism() {
        // Case A: single large block + small block (M-matrix => c_mid non-empty).
        let g1_n = 2200usize;
        let per = 6usize;
        let n = g1_n * per;
        let mut rng = SplitMix64::new(4242);
        let (mut g1, mut g2, mut g3) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut w = Vec::with_capacity(n);
        for i in 0..g1_n as u32 {
            for t in 0..per as u32 {
                let idx = (i as usize) * per + (t as usize);
                g1.push(i);
                g2.push((i + t) % 5);
                let g3_val = if idx < 2400 {
                    idx as u32
                } else {
                    (i * 7 + t * 13 + (rng.next_u64() as u32 % 97)) % 2400
                };
                g3.push(g3_val);
                w.push(0.4 + rng.next_f64());
            }
        }
        let terms_single = vec![
            Term { factors: vec![0], codes: g1.clone().into(), g: g1_n, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: g2.clone().into(), g: 5, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: g3.clone().into(), g: 2400, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let cols_w = 3usize;
        let mut det = Vec::new();
        for threads in [1usize, 4usize] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let fe = FeSolver::new(&terms_single, Some(&w), n, SolverConfig { small_limit: 8, ..SolverConfig::default() }, pool, &ctx).unwrap();
                let st = fe.structure();
                let ws = weight_state(st, Some(w.clone()), pool).unwrap();
                let ops = Ops { st, ws: &ws };
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let large_keep: Vec<u32> = (st.m_small..st.m).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let (u_ptr, u_col, u_val, diag_l, s_ls, _, _) = ops
                    .assemble_large_upper_segment_major(&small_keep, &large_keep, u64::MAX, u64::MAX, pool)
                    .unwrap()
                    .unwrap();
                let s_ss = ops.extract_small_s(&small_keep, pool).unwrap();
                let es = EisenstatSsor::from_joint_large_upper(
                    st.m,
                    small_keep.clone(),
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr.clone(),
                    u_col.clone(),
                    u_val.clone(),
                    &diag_l,
                    pool,
                );
                assert_eq!(es.c_mid.len(), large_keep.len(), "single-block M-matrix must enable c_mid");

                let csr_full = Ops::mirror_joint_upper_to_csr(0, &[], &[], &u_ptr, &u_col, &u_val, &diag_l).unwrap();
                let large_local: Vec<u32> = large_keep.iter().map(|&gk| gk - st.m_small as u32).collect();
                let es_blk = EisenstatSsor::from_block1(st.m, small_keep, &large_local, st.m_small, &s_ss, &s_ls, &csr_full, pool);
                assert_eq!(es_blk.c_mid.len(), large_keep.len());
                assert!(es_blk.c_mid.iter().zip(&es.c_mid).all(|(a, b)| a.to_bits() == b.to_bits()));

                let mut scratch = Scratch::default();
                let mut x_true = vec![0.0; st.m * cols_w];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        x_true[i * cols_w + c] = (((i * (c + 5)) % 11) as f64 - 5.0) * 0.1;
                    }
                }
                let mut rhs = vec![0.0; st.m * cols_w];
                ops.apply(&x_true, cols_w, &mut rhs, &mut scratch, pool).unwrap();
                let mut ss0 = [0.0f64; 3];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        ss0[c] += x_true[i * cols_w + c] * rhs[i * cols_w + c];
                    }
                }
                let ss1: Vec<f64> = ss0.iter().map(|&v| v * 2.0).collect();
                let mut x = vec![0.0f64; st.m * cols_w];
                let out = es.solve_columns(st.m, &rhs, &mut x, &[true; 3], &[0.0; 3], &ss1, &ss0, 1e-10, 400, 0, 400, false, pool, &ctx).unwrap();
                assert!(!out.stalled && out.iters > 0);
                let mut sx = vec![0.0f64; st.m * cols_w];
                ops.apply(&x, cols_w, &mut sx, &mut scratch, pool).unwrap();
                let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-8, "Eisenstat D-ILU(0) solve residual={err:e}");

                let nk = es.large_len() + es.small_len();
                let p_test = vec![0.25f64; nk];
                let mut t_tmp = vec![0.0; nk];
                let mut q_tmp = vec![0.0; nk];
                let pq_mv = es.mv_col(&p_test, &mut t_tmp, &mut q_tmp);
                assert!(pq_mv > 0.0 && pq_mv.is_finite());

                let mut z = vec![0.0f64; st.m * 2];
                es.apply(st.m, &rhs[..st.m * 2], &mut z, 2, pool);
                det.push((
                    es.c_mid.clone(),
                    es.inv_sqrt_d.clone(),
                    es.u_val.clone(),
                    es.l_val.clone(),
                    x,
                    z,
                ));
            })
            .unwrap();
        }
        for k in 0..6 {
            let lhs = match k {
                0 => &det[0].0,
                1 => &det[0].1,
                2 => &det[0].2,
                3 => &det[0].3,
                4 => &det[0].4,
                _ => &det[0].5,
            };
            let rhs = match k {
                0 => &det[1].0,
                1 => &det[1].1,
                2 => &det[1].2,
                3 => &det[1].3,
                4 => &det[1].4,
                _ => &det[1].5,
            };
            assert!(lhs.iter().zip(rhs.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "field {k} non-deterministic");
        }

        // Case B: multi-block graph with positive cross-block entries below the IC(0) size threshold
        // (`nl < 512`) falls back to damped D-ILU(0) (`alpha=0.50, d_min=0.35`) deterministically.
        let g1_b = 200usize;
        let n_b = g1_b * per;
        let mut g1_vec_b = Vec::with_capacity(n_b);
        let mut g2_vec_b = Vec::with_capacity(n_b);
        let mut g3_vec_b = Vec::with_capacity(n_b);
        let mut g4_vec_b = Vec::with_capacity(n_b);
        let mut w_b = Vec::with_capacity(n_b);
        let mut rng_b = SplitMix64::new(9876);
        for i in 0..g1_b as u32 {
            for t in 0..per as u32 {
                g1_vec_b.push(i);
                g2_vec_b.push((i + t) % 5);
                g3_vec_b.push((i * 7 + t * 13 + (rng_b.next_u64() as u32 % 17)) % 180);
                g4_vec_b.push((i * 5 + (i % 5) * 11 + t * 3) % 40);
                w_b.push(0.4 + rng_b.next_f64());
            }
        }
        let terms_multi = vec![
            Term { factors: vec![0], codes: g1_vec_b.into(), g: g1_b, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: g2_vec_b.into(), g: 5, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: g3_vec_b.into(), g: 180, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![3], codes: g4_vec_b.into(), g: 40, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let mut det_b = Vec::new();
        for threads in [1usize, 4usize] {
            with_pool(threads, |pool| {
                let ctx = Ctx::quiet(threads);
                let fe = FeSolver::new(&terms_multi, Some(&w_b), n_b, SolverConfig { small_limit: 8, ..SolverConfig::default() }, pool, &ctx).unwrap();
                let st = fe.structure();
                let ws = weight_state(st, Some(w_b.clone()), pool).unwrap();
                let ops = Ops { st, ws: &ws };
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let large_keep: Vec<u32> = (st.m_small..st.m).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                assert!(large_keep.len() < 512);
                let agg = ops.joint_seg_agg(pool).unwrap();
                let jc = ops.joint_cells(pool).unwrap();
                let (u_ptr, u_col, u_val, diag_l, s_ls) = ops
                    .assemble_joint_large_upper_with_small(&agg, &jc, &small_keep, &large_keep, u64::MAX, pool)
                    .unwrap()
                    .unwrap();
                assert!(u_val.iter().any(|&v| v > 0.0), "expected positive cross-block entries");
                let s_ss = ops.extract_small_s(&small_keep, pool).unwrap();
                let es = EisenstatSsor::from_joint_large_upper(
                    st.m,
                    small_keep,
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr,
                    u_col,
                    u_val,
                    &diag_l,
                    pool,
                );
                assert_eq!(es.c_mid.len(), large_keep.len(), "multi-block must activate damped D-ILU(0)");
                let c_lo = 0.96 - 2.0 - 1e-12;
                let c_hi = 1.0 / 0.35 - 2.0 + 1e-12;
                assert!(es.c_mid.iter().all(|&v| v >= c_lo && v <= c_hi), "damped c_mid out of bounds");

                let mut scratch = Scratch::default();
                let mut x_true = vec![0.0; st.m * cols_w];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        x_true[i * cols_w + c] = (((i * (c + 7)) % 13) as f64 - 6.0) * 0.1;
                    }
                }
                let mut rhs = vec![0.0; st.m * cols_w];
                ops.apply(&x_true, cols_w, &mut rhs, &mut scratch, pool).unwrap();
                let mut ss0 = [0.0f64; 3];
                for i in 0..st.m {
                    for c in 0..cols_w {
                        ss0[c] += x_true[i * cols_w + c] * rhs[i * cols_w + c];
                    }
                }
                let ss1: Vec<f64> = ss0.iter().map(|&v| v * 2.0).collect();
                let mut x = vec![0.0f64; st.m * cols_w];
                let out = es.solve_columns(st.m, &rhs, &mut x, &[true; 3], &[0.0; 3], &ss1, &ss0, 1e-10, 400, 0, 400, false, pool, &ctx).unwrap();
                assert!(!out.stalled && out.iters > 0);
                let mut sx = vec![0.0f64; st.m * cols_w];
                ops.apply(&x, cols_w, &mut sx, &mut scratch, pool).unwrap();
                let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-8, "damped Eisenstat D-ILU(0) solve residual={err:e}");
                det_b.push((es.c_mid.clone(), es.inv_sqrt_d.clone(), es.u_val.clone(), es.l_val.clone(), x));
            })
            .unwrap();
        }
        for k in 0..5 {
            let (lhs, rhs) = match k {
                0 => (&det_b[0].0, &det_b[1].0),
                1 => (&det_b[0].1, &det_b[1].1),
                2 => (&det_b[0].2, &det_b[1].2),
                3 => (&det_b[0].3, &det_b[1].3),
                _ => (&det_b[0].4, &det_b[1].4),
            };
            assert!(lhs.iter().zip(rhs.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "case B field {k} non-deterministic");
        }
    }

    #[test]
    fn eisenstat_non_m_matrix_sdf_dilu_matches_exact_and_determinism() {
        // Explicit SPD non-M-matrix with `nl = 1200` (`>= 1024`), `ks = 6`, mixed-sign off-diagonals,
        // dense `S_LS`, and SPD `S_SS`, exercising SDF coloring, damped D-ILU(0), W=4+2+1 solves,
        // `es.apply`, and T=1 vs T=4 parallel SpinBarrier determinism.
        let nl = 1200usize;
        let ks = 6usize;
        let m = ks + nl;
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..m as u32).collect();

        let mut u_ptr = Vec::with_capacity(nl + 1);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        let mut off_row_abs = vec![0.0f64; nl];
        u_ptr.push(0u32);
        let offsets = [1usize, 3, 7, 17, 31];
        for i in 0..nl {
            for (oi, &d) in offsets.iter().enumerate() {
                let j = i + d;
                if j < nl {
                    let sign = if (i + oi) % 3 == 0 { 0.45 } else { -0.85 };
                    let w = sign / (1.0 + oi as f64);
                    u_col.push(j as u32);
                    u_val.push(w);
                    off_row_abs[i] += w.abs();
                    off_row_abs[j] += w.abs();
                }
            }
            u_ptr.push(u_col.len() as u32);
        }
        assert!(u_val.iter().any(|&v| v > 0.0));

        let mut s_ls = vec![0.0f64; nl * ks];
        let mut ls_row_abs = vec![0.0f64; nl];
        let mut ls_col_abs = vec![0.0f64; ks];
        for i in 0..nl {
            for a in 0..ks {
                let v = if ((i + 3 * a) % 11) < 3 {
                    let s = if (i + a) % 2 == 0 { 0.35 } else { -0.25 };
                    s / ((a + 1) as f64)
                } else {
                    0.0
                };
                s_ls[i * ks + a] = v;
                ls_row_abs[i] += v.abs();
                ls_col_abs[a] += v.abs();
            }
        }

        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            let mut off_abs = 0.0;
            for b in 0..ks {
                if a != b {
                    let v = if (a + b) % 2 == 0 { -0.4 } else { 0.25 };
                    s_ss[a * ks + b] = v;
                    off_abs += v.abs();
                }
            }
            s_ss[a * ks + a] = ls_col_abs[a] + off_abs + 4.0;
        }
        let diag_l: Vec<f64> = (0..nl).map(|i| off_row_abs[i] + ls_row_abs[i] + 1.5).collect();

        let matvec = |x: &[f64], w_cols: usize| -> Vec<f64> {
            let mut y = vec![0.0f64; m * w_cols];
            for a in 0..ks {
                for b in 0..ks {
                    let v = s_ss[a * ks + b];
                    for c in 0..w_cols {
                        y[a * w_cols + c] += v * x[b * w_cols + c];
                    }
                }
            }
            for i in 0..nl {
                let gi = ks + i;
                for c in 0..w_cols {
                    y[gi * w_cols + c] += diag_l[i] * x[gi * w_cols + c];
                }
                for a in 0..ks {
                    let v = s_ls[i * ks + a];
                    if v != 0.0 {
                        for c in 0..w_cols {
                            y[gi * w_cols + c] += v * x[a * w_cols + c];
                            y[a * w_cols + c] += v * x[gi * w_cols + c];
                        }
                    }
                }
                for (&ju, &v) in u_col[u_ptr[i] as usize..u_ptr[i + 1] as usize]
                    .iter()
                    .zip(&u_val[u_ptr[i] as usize..u_ptr[i + 1] as usize])
                {
                    let gj = ks + ju as usize;
                    for c in 0..w_cols {
                        y[gi * w_cols + c] += v * x[gj * w_cols + c];
                        y[gj * w_cols + c] += v * x[gi * w_cols + c];
                    }
                }
            }
            y
        };

        let w_cols = 7usize; // Exercises W=4 + W=2 + W=1 batches.
        let mut x_true = vec![0.0f64; m * w_cols];
        for i in 0..m {
            for c in 0..w_cols {
                x_true[i * w_cols + c] = (((i * 3 + c * 5) % 19) as f64 - 9.0) * 0.1;
            }
        }
        let rhs = matvec(&x_true, w_cols);

        let mut det = Vec::new();
        for threads in [1usize, 4usize] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let es = EisenstatSsor::from_joint_large_upper(
                    m,
                    small_keep.clone(),
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr.clone(),
                    u_col.clone(),
                    u_val.clone(),
                    &diag_l,
                    pool,
                );
                assert_eq!(es.c_mid.len(), nl, "non-M-matrix must activate damped D-ILU(0)");
                let c_lo = 0.96 - 2.0 - 1e-12;
                let c_hi = 0.96 / 0.38 - 2.0 + 1e-12;
                assert!(es.c_mid.iter().all(|&v| v >= c_lo && v <= c_hi), "damped c_mid out of bounds");

                let mut x = vec![0.0f64; m * w_cols];
                for i in 0..m {
                    for c in 0..w_cols {
                        x[i * w_cols + c] = 0.02 * ((c + 1) as f64) * if c % 2 == 0 { 1.0 } else { -1.0 };
                    }
                }
                let sx0 = matvec(&x, w_cols);
                let r0: Vec<f64> = rhs.iter().zip(&sx0).map(|(a, b)| a - b).collect();
                let mut xb_xr = [0.0f64; 7];
                let mut ss1 = [0.0f64; 7];
                for i in 0..m {
                    for c in 0..w_cols {
                        xb_xr[c] += x[i * w_cols + c] * (rhs[i * w_cols + c] + r0[i * w_cols + c]);
                        ss1[c] += x_true[i * w_cols + c] * rhs[i * w_cols + c];
                    }
                }
                let ss0 = ss1;
                ss1.iter_mut().for_each(|v| *v *= 2.0);
                let active = [true; 7];
                let out = es.solve_columns(m, &r0, &mut x, &active, &xb_xr, &ss1, &ss0, 1e-10, 400, 0, 400, false, pool, &ctx).unwrap();
                assert!(!out.stalled && out.iters > 0 && out.iters < 100, "unexpected iters={}", out.iters);
                let sx = matvec(&x, w_cols);
                let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-8, "SDF damped D-ILU(0) residual={err:e}");

                let mut z_out = vec![0.0f64; m * 2];
                let rhs2: Vec<f64> = rhs.chunks_exact(w_cols).flat_map(|row| [row[0], row[1]]).collect();
                es.apply(m, &rhs2, &mut z_out, 2, pool);
                let mut d0 = 0.0f64;
                let mut s12 = 0.0f64;
                let mut s21 = 0.0f64;
                for i in 0..m {
                    d0 += rhs2[i * 2] * z_out[i * 2];
                    s12 += rhs2[i * 2] * z_out[i * 2 + 1];
                    s21 += rhs2[i * 2 + 1] * z_out[i * 2];
                }
                assert!(d0 > 0.0 && d0.is_finite(), "apply must be positive definite");
                assert!((s12 - s21).abs() <= 1e-11 * s12.abs().max(1.0), "apply asymmetry");
                det.push((x, z_out));
            })
            .unwrap();
        }
        assert!(det[0].0.iter().zip(&det[1].0).all(|(a, b)| a.to_bits() == b.to_bits()), "SDF D-ILU(0) solve non-deterministic");
        assert!(det[0].1.iter().zip(&det[1].1).all(|(a, b)| a.to_bits() == b.to_bits()), "SDF D-ILU(0) apply non-deterministic");
    }

    #[test]
    fn fused_session_expander_determinism() {
        // Multi-color expander with >= 4200 kept large rows verifying fused single-broadcast
        // session and pooled buffers preserve residual accuracy and bitwise determinism across thread counts.
        let nl = 4600usize;
        let ks = 6usize;
        let m = ks + nl;
        let mut rng = SplitMix64::new(0x9E37_79B9_7F4A_7C15);
        let mut adj = vec![Vec::<usize>::new(); nl];
        for i in 0..nl {
            let deg = if i < 600 { 4 } else if i >= 4300 { 28 } else { 10 };
            for _ in 0..deg {
                let nb = (rng.next_u64() as usize) % nl;
                if nb != i {
                    adj[i].push(nb);
                    adj[nb].push(i);
                }
            }
        }
        let mut u_ptr = Vec::with_capacity(nl + 1);
        u_ptr.push(0u32);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        let mut diag_l = vec![0.0f64; nl];
        for i in 0..nl {
            adj[i].sort_unstable();
            adj[i].dedup();
            let deg = adj[i].len() as f64;
            diag_l[i] = deg + 2.5;
            for &nb in &adj[i] {
                if nb > i {
                    u_col.push(nb as u32);
                    u_val.push(-1.0);
                }
            }
            u_ptr.push(u_col.len() as u32);
        }
        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            s_ss[a * ks + a] = 20.0;
            if a + 1 < ks {
                s_ss[a * ks + a + 1] = -0.5;
                s_ss[(a + 1) * ks + a] = -0.5;
            }
        }
        let mut s_ls = vec![0.0f64; nl * ks];
        for i in 0..nl {
            let a = i % ks;
            s_ls[i * ks + a] = -0.25;
            diag_l[i] += 0.25;
        }
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..(ks + nl) as u32).collect();
        let matvec = |v: &[f64], w: usize| -> Vec<f64> {
            let mut y = vec![0.0f64; m * w];
            for a in 0..ks {
                for b in 0..ks {
                    let s = s_ss[a * ks + b];
                    for c in 0..w {
                        y[a * w + c] += s * v[b * w + c];
                    }
                }
                for i in 0..nl {
                    let s = s_ls[i * ks + a];
                    if s != 0.0 {
                        for c in 0..w {
                            y[a * w + c] += s * v[(ks + i) * w + c];
                            y[(ks + i) * w + c] += s * v[a * w + c];
                        }
                    }
                }
            }
            for i in 0..nl {
                let d = diag_l[i];
                for c in 0..w {
                    y[(ks + i) * w + c] += d * v[(ks + i) * w + c];
                }
                for e in u_ptr[i] as usize..u_ptr[i + 1] as usize {
                    let j = u_col[e] as usize;
                    let val = u_val[e];
                    for c in 0..w {
                        y[(ks + i) * w + c] += val * v[(ks + j) * w + c];
                        y[(ks + j) * w + c] += val * v[(ks + i) * w + c];
                    }
                }
            }
            y
        };
        let w_cols = 7usize;
        let mut x_true = vec![0.0f64; m * w_cols];
        for i in 0..m {
            for c in 0..w_cols {
                x_true[i * w_cols + c] = (((i * 7 + c * 11) % 29) as f64 - 14.0) * 0.05;
            }
        }
        let rhs = matvec(&x_true, w_cols);
        let mut det = Vec::new();
        for threads in [1usize, 4usize, 8usize, 16usize] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let es = EisenstatSsor::from_joint_large_upper(
                    m,
                    small_keep.clone(),
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr.clone(),
                    u_col.clone(),
                    u_val.clone(),
                    &diag_l,
                    pool,
                );
                let mut x = vec![0.0f64; m * w_cols];
                let mut ss1 = [0.0f64; 7];
                for i in 0..m {
                    for c in 0..w_cols {
                        ss1[c] += x_true[i * w_cols + c] * rhs[i * w_cols + c];
                    }
                }
                let ss0 = ss1;
                ss1.iter_mut().for_each(|v| *v *= 2.0);
                let out = es
                    .solve_columns(m, &rhs, &mut x, &[true; 7], &[0.0; 7], &ss1, &ss0, 1e-10, 300, 0, 300, false, pool, &ctx)
                    .unwrap();
                assert!(!out.stalled && out.iters > 0 && out.iters < 100, "unexpected iters={}", out.iters);
                let sx = matvec(&x, w_cols);
                let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-8, "TailSerial residual={err:e}");
                det.push(x);
            })
            .unwrap();
        }
        for t in 1..det.len() {
            assert!(det[0].iter().zip(&det[t]).all(|(a, b)| a.to_bits() == b.to_bits()), "TailSerial non-deterministic at idx={t}");
        }
    }

    #[test]
    fn eisenstat_q_sym_matches_direct_and_determinism() {
        let n = 12_000usize;
        let g1 = 4_000usize;
        let g2 = 600usize;
        let g3 = 8usize;
        let mut fe1 = Vec::with_capacity(n);
        let mut fe2 = Vec::with_capacity(n);
        let mut fe3 = Vec::with_capacity(n);
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for i in 0..n {
            h ^= h << 13;
            h ^= h >> 7;
            h ^= h << 17;
            fe1.push((i / 3) as u32 % g1 as u32);
            fe2.push((h as usize % g2) as u32);
            fe3.push(((h >> 16) as usize % g3) as u32);
        }
        let terms = vec![
            Term { factors: vec![0], codes: fe1.into(), g: g1, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: fe2.into(), g: g2, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: fe3.into(), g: g3, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let fe = with_pool(1, |pool| FeSolver::new(&terms, None, n, SolverConfig { small_limit: 16, ..SolverConfig::default() }, pool, &Ctx::quiet(1)).unwrap())
            .unwrap();
        let st = fe.structure();
        let ws = with_pool(1, |pool| weight_state(st, None, pool).unwrap()).unwrap();
        let m = st.m;
        let ops = Ops { st, ws: &ws };
        let small_keep: Vec<u32> = (0..st.m_small).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
        let large_keep: Vec<u32> = (st.m_small..m).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
        let (u_ptr, u_col, u_val, diag_l, s_ls, _, _) = with_pool(1, |pool| {
            ops.assemble_large_upper_segment_major(&small_keep, &large_keep, u64::MAX, u64::MAX, pool).unwrap().unwrap()
        })
        .unwrap();
        let s_ss = with_pool(1, |pool| ops.extract_small_s(&small_keep, pool).unwrap()).unwrap();
        let es = with_pool(1, |pool| EisenstatSsor::from_joint_large_upper(m, small_keep, large_keep, &s_ss, &s_ls, u_ptr, u_col, u_val, &diag_l, pool))
            .unwrap();

        let matvec = |v: &[f64], w: usize, pool: &Pool| {
            let mut y = vec![0.0; m * w];
            let mut sc = Scratch::default();
            ops.apply(v, w, &mut y, &mut sc, pool).unwrap();
            y
        };

        for w_cols in [1usize, 2, 4] {
            let mut x_true = vec![0.0; m * w_cols];
            for i in 0..m {
                if !ws.redundant[i] {
                    for c in 0..w_cols {
                        x_true[i * w_cols + c] = (((i * (c + 5)) % 17) as f64 - 8.0) * 0.05;
                    }
                }
            }
            let rhs = with_pool(1, |pool| matvec(&x_true, w_cols, pool)).unwrap();
            let ss1: Vec<f64> = (0..w_cols)
                .map(|c| {
                    let s: f64 = (0..m).map(|i| x_true[i * w_cols + c] * rhs[i * w_cols + c]).sum();
                    2.0 * s
                })
                .collect();
            let ss0: Vec<f64> = ss1.iter().map(|&v| 0.5 * v).collect();

            // Zero start + nonzero start det across T = 1, 4, 8, 16.
            let mut det_q = Vec::new();
            for &threads in &[1usize, 4, 8, 16] {
                let (q_zero, q_warm) = with_pool(threads, |pool| {
                    let ctx = Ctx::quiet(threads);
                    let active = vec![true; w_cols];
                    let mut x = vec![0.0; m * w_cols];
                    let mut qz = vec![0.0; w_cols * w_cols];
                    let out = es
                        .solve_columns_with_q(m, &rhs, &mut x, &active, &vec![0.0; w_cols], &ss1, &ss0, 1e-10, 400, 0, 400, false, Some(&mut qz), pool, &ctx)
                        .unwrap();
                    assert!(out.q_computed && !out.stalled);
                    let sx = matvec(&x, w_cols, pool);
                    let r_fin: Vec<f64> = rhs.iter().zip(&sx).map(|(a, b)| a - b).collect();
                    let q_ref = crate::cg::sym_quad_cols(&x, &rhs, Some(&r_fin), w_cols, w_cols, m, pool);
                    let max_err = qz.iter().zip(&q_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(max_err < 1e-11, "x0=0 Q err={max_err:e} (w={w_cols})");

                    // Nonzero x0 warm start: base_q + delta_q == Q(x_final).
                    let mut x0 = vec![0.0; m * w_cols];
                    for i in 0..m {
                        if !ws.redundant[i] {
                            for c in 0..w_cols {
                                x0[i * w_cols + c] = 0.25 * x_true[i * w_cols + c];
                            }
                        }
                    }
                    let sx0 = matvec(&x0, w_cols, pool);
                    let r0: Vec<f64> = rhs.iter().zip(&sx0).map(|(a, b)| a - b).collect();
                    let base_q = crate::cg::sym_quad_cols(&x0, &rhs, Some(&r0), w_cols, w_cols, m, pool);
                    let base_xbr: Vec<f64> = (0..w_cols).map(|c| base_q[c * w_cols + c]).collect();
                    let mut dq = vec![0.0; w_cols * w_cols];
                    let mut x_fin = x0;
                    let out2 = es
                        .solve_columns_with_q(m, &r0, &mut x_fin, &active, &base_xbr, &ss1, &ss0, 1e-10, 400, 0, 400, false, Some(&mut dq), pool, &ctx)
                        .unwrap();
                    assert!(out2.q_computed && !out2.stalled);
                    let qw: Vec<f64> = base_q.iter().zip(&dq).map(|(a, b)| a + b).collect();
                    let sxw = matvec(&x_fin, w_cols, pool);
                    let rf_w: Vec<f64> = rhs.iter().zip(&sxw).map(|(a, b)| a - b).collect();
                    let q_ref_w = crate::cg::sym_quad_cols(&x_fin, &rhs, Some(&rf_w), w_cols, w_cols, m, pool);
                    let max_err_w = qw.iter().zip(&q_ref_w).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(max_err_w < 1e-11, "x0!=0 Q err={max_err_w:e} (w={w_cols})");
                    (qz, qw)
                })
                .unwrap();
                det_q.push((q_zero, q_warm));
            }
            for t in 1..det_q.len() {
                assert!(det_q[0].0.iter().zip(&det_q[t].0).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(det_q[0].1.iter().zip(&det_q[t].1).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn split_serial_expander_determinism() {
        // Bipartite/hub-heavy graph: low-degree vertices color first into Parallel stages,
        // while hubs land in the tail with >4096 prefix edges -> triggers `WaveStage::SplitSerial`.
        let n_low = 2_940usize;
        let n_hub = 60usize;
        let nl = n_low + n_hub;
        let ks = 4usize;
        let m = ks + nl;
        let mut rng = SplitMix64::new(0x517E_AA55_1234_9876);
        let mut adj = vec![Vec::<usize>::new(); nl];
        for i in 0..n_low {
            for _ in 0..3 {
                let nb = (rng.next_u64() as usize) % n_low;
                if nb != i {
                    adj[i].push(nb);
                    adj[nb].push(i);
                }
            }
        }
        for h_off in 0..n_hub {
            let h = n_low + h_off;
            for k in 0..160 {
                let target = (h_off * 47 + k * 19 + (rng.next_u64() as usize)) % n_low;
                adj[h].push(target);
                adj[target].push(h);
            }
            if h_off + 1 < n_hub {
                adj[h].push(h + 1);
                adj[h + 1].push(h);
            }
        }
        let mut u_ptr = Vec::with_capacity(nl + 1);
        u_ptr.push(0u32);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        let mut diag_l = vec![0.0f64; nl];
        for i in 0..nl {
            adj[i].sort_unstable();
            adj[i].dedup();
            diag_l[i] = adj[i].len() as f64 + 3.0;
            for &nb in &adj[i] {
                if nb > i {
                    u_col.push(nb as u32);
                    u_val.push(-0.5);
                }
            }
            u_ptr.push(u_col.len() as u32);
        }
        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            s_ss[a * ks + a] = 40.0;
        }
        let mut s_ls = vec![0.0f64; nl * ks];
        for i in 0..nl {
            let a = i % ks;
            s_ls[i * ks + a] = -0.2;
            diag_l[i] += 0.2;
        }
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..(ks + nl) as u32).collect();
        let matvec = |v: &[f64], w: usize| -> Vec<f64> {
            let mut y = vec![0.0f64; m * w];
            for a in 0..ks {
                for c in 0..w {
                    y[a * w + c] += s_ss[a * ks + a] * v[a * w + c];
                }
                for i in 0..nl {
                    let s = s_ls[i * ks + a];
                    if s != 0.0 {
                        for c in 0..w {
                            y[a * w + c] += s * v[(ks + i) * w + c];
                            y[(ks + i) * w + c] += s * v[a * w + c];
                        }
                    }
                }
            }
            for i in 0..nl {
                let d = diag_l[i];
                for c in 0..w {
                    y[(ks + i) * w + c] += d * v[(ks + i) * w + c];
                }
                for e in u_ptr[i] as usize..u_ptr[i + 1] as usize {
                    let j = u_col[e] as usize;
                    let val = u_val[e];
                    for c in 0..w {
                        y[(ks + i) * w + c] += val * v[(ks + j) * w + c];
                        y[(ks + j) * w + c] += val * v[(ks + i) * w + c];
                    }
                }
            }
            y
        };
        let w_cols = 7usize;
        let mut x_true = vec![0.0f64; m * w_cols];
        for i in 0..m {
            for c in 0..w_cols {
                x_true[i * w_cols + c] = (((i * 5 + c * 13) % 23) as f64 - 11.0) * 0.05;
            }
        }
        let rhs = matvec(&x_true, w_cols);
        let mut ss1 = [0.0f64; 7];
        for i in 0..m {
            for c in 0..w_cols {
                ss1[c] += x_true[i * w_cols + c] * rhs[i * w_cols + c];
            }
        }
        let ss0 = ss1;
        ss1.iter_mut().for_each(|v| *v *= 2.0);
        let mut det = Vec::new();
        for threads in [1usize, 4, 8] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let es = EisenstatSsor::from_joint_large_upper(
                    m,
                    small_keep.clone(),
                    large_keep.clone(),
                    &s_ss,
                    &s_ls,
                    u_ptr.clone(),
                    u_col.clone(),
                    u_val.clone(),
                    &diag_l,
                    pool,
                );
                assert!(
                    es.stages.iter().any(|st| matches!(st, WaveStage::SplitSerial { .. })),
                    "expected WaveStage::SplitSerial to trigger"
                );
                let mut x = vec![0.0f64; m * w_cols];
                let out = es
                    .solve_columns(m, &rhs, &mut x, &[true; 7], &[0.0; 7], &ss1, &ss0, 1e-10, 300, 0, 300, false, pool, &ctx)
                    .unwrap();
                assert!(!out.stalled && out.iters > 0 && out.iters < 100, "unexpected iters={}", out.iters);
                let sx = matvec(&x, w_cols);
                let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                assert!(err < 1e-8, "SplitSerial residual={err:e}");
                det.push(x);
            })
            .unwrap();
        }
        for t in 1..det.len() {
            assert!(
                det[0].iter().zip(&det[t]).all(|(a, b)| a.to_bits() == b.to_bits()),
                "SplitSerial non-deterministic at idx={t}"
            );
        }
    }

    #[test]
    fn eisenstat_compact_kspad_color0_and_fused_step7_determinism() {
        let nl = 1200usize;
        for &ks in &[0usize, 1, 2, 5, 9, 10, 14, 16, 20] {
            let m = ks + nl;
            let small_keep: Vec<u32> = (0..ks as u32).collect();
            let large_keep: Vec<u32> = (ks as u32..m as u32).collect();
            let mut u_ptr = Vec::with_capacity(nl + 1);
            let mut u_col = Vec::<u32>::new();
            let mut u_val = Vec::<f64>::new();
            let mut diag_l = vec![0.0f64; nl];
            let mut row_deg = vec![0.0f64; nl];
            let mut rng = SplitMix64::new(0x00A1_B2C3_D4E5_F607 ^ (ks as u64));
            let mut raw_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nl];
            for i in 0..nl {
                for step in [1usize, 7, 29, 97, 211] {
                    let j = (i + step) % nl;
                    if j > i {
                        let sign = if (i + j) % 5 == 0 { 0.12 } else { -0.45 };
                        raw_edges[i].push((j, sign));
                        row_deg[i] += sign.abs();
                        row_deg[j] += sign.abs();
                    }
                }
            }
            u_ptr.push(0u32);
            for i in 0..nl {
                diag_l[i] = 10.0 + row_deg[i] * 2.0;
                for &(j, v) in &raw_edges[i] {
                    u_col.push(j as u32);
                    u_val.push(v);
                }
                u_ptr.push(u_col.len() as u32);
            }
            let mut s_ls = vec![0.0f64; nl * ks];
            for i in 0..nl {
                for a in 0..ks {
                    s_ls[i * ks + a] = ((rng.next_f64() - 0.5) * 0.08).round() + 0.01;
                }
            }
            let mut s_ss = vec![0.0f64; ks * ks];
            for a in 0..ks {
                s_ss[a * ks + a] = 20.0;
                for b in 0..a {
                    let v = 0.05;
                    s_ss[a * ks + b] = v;
                    s_ss[b * ks + a] = v;
                }
            }
            let matvec = |x: &[f64], w: usize| -> Vec<f64> {
                let mut y = vec![0.0f64; m * w];
                for a in 0..ks {
                    for c in 0..w {
                        let mut acc = 0.0;
                        for b in 0..ks {
                            acc += s_ss[a * ks + b] * x[b * w + c];
                        }
                        for i in 0..nl {
                            acc += s_ls[i * ks + a] * x[(ks + i) * w + c];
                        }
                        y[a * w + c] = acc;
                    }
                }
                for i in 0..nl {
                    for c in 0..w {
                        let mut acc = diag_l[i] * x[(ks + i) * w + c];
                        for a in 0..ks {
                            acc += s_ls[i * ks + a] * x[a * w + c];
                        }
                        for e in u_ptr[i] as usize..u_ptr[i + 1] as usize {
                            let j = u_col[e] as usize;
                            let v = u_val[e];
                            acc += v * x[(ks + j) * w + c];
                            y[(ks + j) * w + c] += v * x[(ks + i) * w + c];
                        }
                        y[(ks + i) * w + c] += acc;
                    }
                }
                y
            };
            // Test W = 1, 2, 4 in one 7-column batch (w = 7 splits into 4 + 2 + 1) and cross wave boundary (maxiter 150).
            let w_cols = 7usize;
            let mut x_true = vec![0.0f64; m * w_cols];
            for i in 0..m {
                for c in 0..w_cols {
                    x_true[i * w_cols + c] = (((i * 3 + c * 7) % 19) as f64 - 9.0) * 0.04;
                }
            }
            let rhs = matvec(&x_true, w_cols);
            let mut ss1 = [0.0f64; 7];
            for i in 0..m {
                for c in 0..w_cols {
                    ss1[c] += x_true[i * w_cols + c] * rhs[i * w_cols + c];
                }
            }
            let ss0 = ss1;
            ss1.iter_mut().for_each(|v| *v *= 2.0);
            let mut det = Vec::new();
            for threads in [1usize, 4] {
                let ctx = Ctx::quiet(threads);
                with_pool(threads, |pool| {
                    let es = EisenstatSsor::from_joint_large_upper(
                        m,
                        small_keep.clone(),
                        large_keep.clone(),
                        &s_ss,
                        &s_ls,
                        u_ptr.clone(),
                        u_col.clone(),
                        u_val.clone(),
                        &diag_l,
                        pool,
                    );
                    let want_pad = if ks == 0 {
                        0
                    } else if ks <= 16 {
                        (ks + 1) & !1
                    } else {
                        (ks + 3) & !3
                    };
                    assert_eq!(es.ks_pad, want_pad, "ks={ks} compact pad");
                    let mut x = vec![0.0f64; m * w_cols];
                    let out = es
                        .solve_columns(m, &rhs, &mut x, &[true; 7], &[0.0; 7], &ss1, &ss0, 1e-11, 200, 0, 200, false, pool, &ctx)
                        .unwrap();
                    assert!(!out.stalled && out.iters > 0);
                    let sx = matvec(&x, w_cols);
                    let err = sx.iter().zip(&rhs).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(err < 1e-8, "ks={ks} T={threads} residual={err:e}");
                    det.push(x);
                })
                .unwrap();
            }
            assert!(det[0].iter().zip(&det[1]).all(|(a, b)| a.to_bits() == b.to_bits()), "ks={ks} T=1 vs T=4 mismatch");
        }
    }

    #[test]
    fn expander_deg_reuse_large_parallel_prefix_sum_and_m_matrix_determinism() {
        // nl = 9000 (>= 8192) exercises `is_expander_upper_with_deg`, `from_joint_large_upper_with_deg`,
        // parallel `prefix_sum_parts` / `prefix_sum_parts_pair`, and fused `is_m_matrix` scan.
        let nl = 9_000usize;
        let ks = 6usize;
        let m = nl + ks;
        let mut rng = SplitMix64::new(0xA1B2_C3D4_5566_7788);
        let mut adj = vec![Vec::<usize>::new(); nl];
        for i in 0..nl {
            for _ in 0..4 {
                let nb = (rng.next_u64() as usize) % nl;
                if nb != i {
                    adj[i].push(nb);
                    adj[nb].push(i);
                }
            }
        }
        let mut u_ptr = Vec::with_capacity(nl + 1);
        u_ptr.push(0u32);
        let mut u_col = Vec::new();
        let mut u_val_neg = Vec::new();
        let mut diag_l = vec![0.0f64; nl];
        for i in 0..nl {
            adj[i].sort_unstable();
            adj[i].dedup();
            diag_l[i] = adj[i].len() as f64 + 6.0;
            for &nb in &adj[i] {
                if nb > i {
                    u_col.push(nb as u32);
                    u_val_neg.push(-0.4);
                }
            }
            u_ptr.push(u_col.len() as u32);
        }
        let (is_exp, deg_opt) = is_expander_upper_with_deg(&u_ptr, &u_col);
        assert!(is_exp && deg_opt.as_ref().is_some_and(|d| d.len() == nl));

        let mut u_val_pos = u_val_neg.clone();
        if !u_val_pos.is_empty() {
            let mid = u_val_pos.len() / 2;
            u_val_pos[mid] = 0.05;
        }
        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            s_ss[a * ks + a] = 50.0;
        }
        let mut s_ls = vec![0.0f64; nl * ks];
        for i in 0..nl {
            s_ls[i * ks + (i % ks)] = -0.15;
        }
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..(ks + nl) as u32).collect();
        let mut x_true = vec![0.0f64; m];
        for i in 0..m {
            x_true[i] = (((i * 7 + 3) % 23) as f64 - 11.0) * 0.05;
        }

        for (tag, u_val) in [("m_matrix", &u_val_neg), ("non_m_matrix", &u_val_pos)] {
            let mut rhs = vec![0.0f64; m];
            for a in 0..ks {
                rhs[a] += s_ss[a * ks + a] * x_true[a];
                for i in 0..nl {
                    rhs[a] += s_ls[i * ks + a] * x_true[ks + i];
                    rhs[ks + i] += s_ls[i * ks + a] * x_true[a];
                }
            }
            for i in 0..nl {
                rhs[ks + i] += diag_l[i] * x_true[ks + i];
                for e in u_ptr[i] as usize..u_ptr[i + 1] as usize {
                    let j = u_col[e] as usize;
                    let v = u_val[e];
                    rhs[ks + i] += v * x_true[ks + j];
                    rhs[ks + j] += v * x_true[ks + i];
                }
            }
            let ss0 = [rhs.iter().zip(&x_true).map(|(a, b)| a * b).sum::<f64>()];
            let ss1 = [2.0 * ss0[0]];

            let mut sols = Vec::new();
            let mut structs = Vec::new();
            for (threads, deg_arg) in [(1usize, None), (4usize, None), (4usize, deg_opt.clone())] {
                let ctx = Ctx::quiet(threads);
                with_pool(threads, |pool| {
                    let es = EisenstatSsor::from_joint_large_upper_with_deg(
                        m,
                        small_keep.clone(),
                        large_keep.clone(),
                        &s_ss,
                        &s_ls,
                        u_ptr.clone(),
                        u_col.clone(),
                        u_val.clone(),
                        &diag_l,
                        deg_arg,
                        pool,
                    );
                    let mut x = vec![0.0f64; m];
                    let out = es.solve_columns(m, &rhs, &mut x, &[true], &[0.0], &ss1, &ss0, 1e-11, 200, 0, 200, false, pool, &ctx).unwrap();
                    assert!(!out.stalled && out.iters > 0);
                    let max_err = x.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(max_err < 1e-9, "{tag} T={threads} err={max_err:e}");
                    structs.push((es.u_ptr.clone(), es.u_col.clone(), es.u_val.clone(), es.l_ptr.clone(), es.l_col.clone(), es.l_val.clone(), es.c_mid.clone(), es.s_ls_bar.clone()));
                    sols.push(x);
                })
                .unwrap();
            }
            for idx in 1..sols.len() {
                assert_eq!(structs[0].0, structs[idx].0);
                assert_eq!(structs[0].1, structs[idx].1);
                assert_eq!(structs[0].3, structs[idx].3);
                assert_eq!(structs[0].4, structs[idx].4);
                assert!(structs[0].2.iter().zip(&structs[idx].2).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(structs[0].5.iter().zip(&structs[idx].5).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(structs[0].6.iter().zip(&structs[idx].6).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(structs[0].7.iter().zip(&structs[idx].7).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(sols[0].iter().zip(&sols[idx]).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn eisenstat_2core_peeling_matches_exact_and_determinism() {
        let n_core = 2_000usize;
        let n_chains = 200usize; // 200 chains * 3 vertices = 600 degree-1 tree vertices (>20% of 2600).
        let n_tree = n_chains * 3;
        let nl = n_core + n_tree;
        let mut rng = SplitMix64::new(0x2C08_EED1_9988_7766);
        let mut adj = vec![Vec::<(usize, f64)>::new(); nl];
        for i in 0..n_core {
            for _ in 0..4 {
                let nb = (rng.next_u64() as usize) % n_core;
                if nb != i {
                    let w = -0.35;
                    adj[i].push((nb, w));
                    adj[nb].push((i, w));
                }
            }
        }
        for c in 0..n_chains {
            let root = (c * 10) % n_core;
            let n1 = n_core + c * 3;
            let n2 = n1 + 1;
            let n3 = n1 + 2;
            let w1 = -0.45;
            let w2 = -0.40;
            let w3 = -0.35;
            adj[root].push((n1, w1));
            adj[n1].push((root, w1));
            adj[n1].push((n2, w2));
            adj[n2].push((n1, w2));
            adj[n2].push((n3, w3));
            adj[n3].push((n2, w3));
        }

        let mut u_ptr = Vec::with_capacity(nl + 1);
        u_ptr.push(0u32);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        let mut diag_l = vec![0.0f64; nl];
        for i in 0..nl {
            adj[i].sort_unstable_by_key(|&(nb, _)| nb);
            adj[i].dedup_by_key(|pair| pair.0);
            let off_sum: f64 = adj[i].iter().map(|&(_, v)| v.abs()).sum();
            diag_l[i] = off_sum + if i < n_core { 2.5 } else { 1.2 };
            for &(nb, v) in &adj[i] {
                if nb > i {
                    u_col.push(nb as u32);
                    u_val.push(v);
                }
            }
            u_ptr.push(u_col.len() as u32);
        }

        let (is_exp, adj_opt) = is_expander_upper_with_adj(&u_ptr, &u_col);
        assert!(is_exp && adj_opt.is_some());

        let apply_s = |s_ss: &[f64], s_ls: &[f64], ks: usize, x: &[f64], w: usize| -> Vec<f64> {
            let m = ks + nl;
            let mut y = vec![0.0f64; m * w];
            for a in 0..ks {
                for b in 0..ks {
                    let v = s_ss[a * ks + b];
                    if v != 0.0 {
                        for c in 0..w {
                            y[a * w + c] += v * x[b * w + c];
                        }
                    }
                }
                for i in 0..nl {
                    let v = s_ls[i * ks + a];
                    if v != 0.0 {
                        for c in 0..w {
                            y[a * w + c] += v * x[(ks + i) * w + c];
                            y[(ks + i) * w + c] += v * x[a * w + c];
                        }
                    }
                }
            }
            for i in 0..nl {
                let d = diag_l[i];
                for c in 0..w {
                    y[(ks + i) * w + c] += d * x[(ks + i) * w + c];
                }
                for e in u_ptr[i] as usize..u_ptr[i + 1] as usize {
                    let j = u_col[e] as usize;
                    let v = u_val[e];
                    for c in 0..w {
                        y[(ks + i) * w + c] += v * x[(ks + j) * w + c];
                        y[(ks + j) * w + c] += v * x[(ks + i) * w + c];
                    }
                }
            }
            y
        };

        for ks in [0usize, 10usize] {
            let m = ks + nl;
            let mut s_ss = vec![0.0f64; ks * ks];
            for a in 0..ks {
                s_ss[a * ks + a] = 40.0 + a as f64;
                if a + 1 < ks {
                    s_ss[a * ks + (a + 1)] = -2.0;
                    s_ss[(a + 1) * ks + a] = -2.0;
                }
            }
            let mut s_ls = vec![0.0f64; nl * ks];
            for i in 0..nl {
                if ks > 0 {
                    s_ls[i * ks + (i % ks)] = -0.2;
                    s_ls[i * ks + ((i + 3) % ks)] -= 0.1;
                }
            }
            let small_keep: Vec<u32> = (0..ks as u32).collect();
            let large_keep: Vec<u32> = (ks as u32..(ks + nl) as u32).collect();

            for &w in &[1usize, 2, 4] {
                let mut x_true = vec![0.0f64; m * w];
                for i in 0..m {
                    for c in 0..w {
                        x_true[i * w + c] = (((i * (c + 3) + 5) % 29) as f64 - 14.0) * 0.05;
                    }
                }
                let rhs = apply_s(&s_ss, &s_ls, ks, &x_true, w);
                let ss1: Vec<f64> = (0..w)
                    .map(|c| 2.0 * (0..m).map(|i| x_true[i * w + c] * rhs[i * w + c]).sum::<f64>())
                    .collect();
                let ss0: Vec<f64> = ss1.iter().map(|&v| 0.5 * v).collect();

                let mut det = Vec::new();
                for (use_adj, threads) in [(true, 1usize), (false, 1usize), (true, 4usize), (true, 8usize), (true, 16usize)] {
                    let ctx = Ctx::quiet(threads);
                    with_pool(threads, |pool| {
                        let es = if use_adj {
                            let (ok, aopt) = is_expander_upper_with_adj(&u_ptr, &u_col);
                            assert!(ok);
                            EisenstatSsor::from_joint_large_upper_with_adj(
                                m,
                                small_keep.clone(),
                                large_keep.clone(),
                                &s_ss,
                                &s_ls,
                                u_ptr.clone(),
                                u_col.clone(),
                                u_val.clone(),
                                &diag_l,
                                aopt,
                                pool,
                            )
                        } else {
                            EisenstatSsor::from_joint_large_upper(
                                m,
                                small_keep.clone(),
                                large_keep.clone(),
                                &s_ss,
                                &s_ls,
                                u_ptr.clone(),
                                u_col.clone(),
                                u_val.clone(),
                                &diag_l,
                                pool,
                            )
                        };
                        assert_eq!(es.peeled_len(), n_tree, "ks={ks} expected full 2-core tree peel");

                        // 1. x0 = 0 solve + Q_sym
                        let mut x = vec![0.0f64; m * w];
                        let mut qz = vec![0.0f64; w * w];
                        let active = vec![true; w];
                        let out = es
                            .solve_columns_with_q(m, &rhs, &mut x, &active, &vec![0.0; w], &ss1, &ss0, 1e-11, 200, 0, 200, false, Some(&mut qz), pool, &ctx)
                            .unwrap();
                        assert!(!out.stalled && out.q_computed);
                        let err_x = x.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        assert!(err_x < 1e-8, "ks={ks} w={w} T={threads} x err={err_x:e}");
                        let sx = apply_s(&s_ss, &s_ls, ks, &x, w);
                        let r_fin: Vec<f64> = rhs.iter().zip(&sx).map(|(a, b)| a - b).collect();
                        let q_ref = crate::cg::sym_quad_cols(&x, &rhs, Some(&r_fin), w, w, m, pool);
                        let err_q = qz.iter().zip(&q_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        assert!(err_q < 1e-9, "ks={ks} w={w} T={threads} Q0 err={err_q:e}");

                        // 2. Warm start x0 != 0
                        let mut x0: Vec<f64> = x_true.iter().map(|&v| 0.3 * v).collect();
                        let sx0 = apply_s(&s_ss, &s_ls, ks, &x0, w);
                        let r0: Vec<f64> = rhs.iter().zip(&sx0).map(|(a, b)| a - b).collect();
                        let base_q = crate::cg::sym_quad_cols(&x0, &rhs, Some(&r0), w, w, m, pool);
                        let base_xbr: Vec<f64> = (0..w).map(|c| base_q[c * w + c]).collect();
                        let mut dq = vec![0.0f64; w * w];
                        let outw = es
                            .solve_columns_with_q(m, &r0, &mut x0, &active, &base_xbr, &ss1, &ss0, 1e-11, 200, 0, 200, false, Some(&mut dq), pool, &ctx)
                            .unwrap();
                        assert!(!outw.stalled && outw.q_computed);
                        let err_xw = x0.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        assert!(err_xw < 1e-8, "ks={ks} w={w} warm x err={err_xw:e}");
                        let q_warm: Vec<f64> = base_q.iter().zip(&dq).map(|(a, b)| a + b).collect();
                        let sxw = apply_s(&s_ss, &s_ls, ks, &x0, w);
                        let rfw: Vec<f64> = rhs.iter().zip(&sxw).map(|(a, b)| a - b).collect();
                        let q_ref_w = crate::cg::sym_quad_cols(&x0, &rhs, Some(&rfw), w, w, m, pool);
                        let err_qw = q_warm.iter().zip(&q_ref_w).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        assert!(err_qw < 1e-9, "ks={ks} w={w} warm Q err={err_qw:e}");

                        // 3. Zero-core-RHS check (`ks == 0`, only deepest leaf `n3` nonzero => core RHS reduced along tree; set x_leaf_only):
                        if ks == 0 && w == 1 {
                            let mut x_leaf = vec![0.0f64; m];
                            for c in 0..n_chains {
                                let idx = ks + n_core + c * 3 + 2;
                                // Compensate parent RHS so core RHS becomes 0? Simpler: check `apply` symmetry & SPD, plus solve exact zero rhs.
                                x_leaf[idx] = 0.25;
                            }
                            let rhs_l = apply_s(&s_ss, &s_ls, ks, &x_leaf, 1);
                            let mut xl_sol = vec![0.0f64; m];
                            let mut ql = vec![0.0f64; 1];
                            let outl = es.solve_columns_with_q(m, &rhs_l, &mut xl_sol, &[true], &[0.0], &[100.0], &[50.0], 1e-12, 200, 0, 200, false, Some(&mut ql), pool, &ctx).unwrap();
                            assert!(!outl.stalled && outl.q_computed);
                            assert!(xl_sol.iter().zip(&x_leaf).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max) < 1e-10);
                        }

                        // 4. `apply` M^{-1} symmetry and SPD check when w >= 2.
                        if w >= 2 {
                            let mut z = vec![0.0f64; m * w];
                            es.apply(m, &rhs, &mut z, w, pool);
                            let r0_t_z1: f64 = (0..m).map(|i| rhs[i * w] * z[i * w + 1]).sum();
                            let r1_t_z0: f64 = (0..m).map(|i| rhs[i * w + 1] * z[i * w]).sum();
                            assert!((r0_t_z1 - r1_t_z0).abs() < 1e-9 * (1.0 + r0_t_z1.abs()), "M^-1 symmetry failed");
                            let r0_t_z0: f64 = (0..m).map(|i| rhs[i * w] * z[i * w]).sum();
                            assert!(r0_t_z0 > 0.0, "M^-1 SPD failed");
                        }

                        det.push((x, qz, x0, q_warm));
                    })
                    .unwrap();
                }
                for idx in 1..det.len() {
                    assert!(det[0].0.iter().zip(&det[idx].0).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(det[0].1.iter().zip(&det[idx].1).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(det[0].2.iter().zip(&det[idx].2).all(|(a, b)| a.to_bits() == b.to_bits()));
                    assert!(det[0].3.iter().zip(&det[idx].3).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
        }

        // Verify pivot-collapse guard on an isolated 2-vertex singular pair when ks = 0.
        let nl_sing = nl + 2;
        let mut u_ptr_s = u_ptr.clone();
        let mut u_col_s = u_col.clone();
        let mut u_val_s = u_val.clone();
        u_col_s.push((nl + 1) as u32);
        u_val_s.push(-1.0);
        u_ptr_s.push(u_col_s.len() as u32);
        u_ptr_s.push(u_col_s.len() as u32);
        let mut diag_s = diag_l.clone();
        diag_s.push(1.0);
        diag_s.push(1.0);
        let large_s: Vec<u32> = (0..nl_sing as u32).collect();
        with_pool(1, |pool| {
            let es_s = EisenstatSsor::from_joint_large_upper(nl_sing, Vec::new(), large_s, &[], &[], u_ptr_s, u_col_s, u_val_s, &diag_s, pool);
            assert_eq!(es_s.peeled_len(), n_tree, "singular 2-vertex island must not collapse");

            // Pure zero-core-RHS check (`iters == 0`, exact peeled solution + Q_sym).
            let u_leaf = n_core + 2;
            let v_parent = n_core + 1;
            let a_uv = -0.35f64;
            let mut rhs_zc = vec![0.0f64; nl_sing];
            rhs_zc[u_leaf] = diag_s[u_leaf];
            rhs_zc[v_parent] = a_uv;
            let mut x_zc = vec![0.0f64; nl_sing];
            let mut q_zc = vec![0.0f64; 1];
            let out_zc = es_s
                .solve_columns_with_q(nl_sing, &rhs_zc, &mut x_zc, &[true], &[0.0], &[10.0], &[5.0], 1e-12, 50, 0, 50, false, Some(&mut q_zc), pool, &Ctx::quiet(1))
                .unwrap();
            assert_eq!(out_zc.iters, 0);
            assert!(out_zc.q_computed);
            assert!((x_zc[u_leaf] - 1.0).abs() < 1e-13);
            assert!(x_zc.iter().enumerate().all(|(i, &val)| if i == u_leaf { true } else { val.abs() < 1e-14 }));
            assert!((q_zc[0] - diag_s[u_leaf]).abs() < 1e-12);
        })
        .unwrap();
    }

    #[test]
    fn ic0_high_pos_frac_accuracy_and_determinism() {
        let nl = 4_200usize;
        let ks = 6usize;
        let m = nl + ks;
        // Coupled SPD system (`K4`-like clusters with positive off-diagonals `pos_frac > 0.35`).
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); nl];
        for i in 0..nl {
            let grp = i / 4;
            let base = grp * 4;
            for j in base..(base + 4).min(nl) {
                if j > i {
                    adj[i].push((j, 0.35));
                    adj[j].push((i, 0.35));
                }
            }
            if i + 4 < nl {
                adj[i].push((i + 4, -0.25));
                adj[i + 4].push((i, -0.25));
            }
            if i + 29 < nl && i % 5 == 0 {
                adj[i].push((i + 29, 0.2));
                adj[i + 29].push((i, 0.2));
            }
        }
        let mut diag_l = vec![0.0f64; nl];
        let mut u_ptr = Vec::with_capacity(nl + 1);
        let mut u_col = Vec::new();
        let mut u_val = Vec::new();
        u_ptr.push(0u32);
        for i in 0..nl {
            adj[i].sort_unstable_by_key(|&(c, _)| c);
            let mut sum_abs = 0.0f64;
            for &(c, v) in &adj[i] {
                sum_abs += v.abs();
                if c > i {
                    u_col.push(c as u32);
                    u_val.push(v);
                }
            }
            diag_l[i] = 1.5 + 1.05 * sum_abs;
            u_ptr.push(u_col.len() as u32);
        }
        let mut s_ss = vec![0.0f64; ks * ks];
        for a in 0..ks {
            s_ss[a * ks + a] = 200.0 + a as f64;
            if a + 1 < ks {
                s_ss[a * ks + a + 1] = -3.0;
                s_ss[(a + 1) * ks + a] = -3.0;
            }
        }
        let mut s_ls = vec![0.0f64; nl * ks];
        for i in 0..nl {
            s_ls[i * ks + (i % ks)] = -0.15;
        }
        let apply_full = |x: &[f64], w: usize| -> Vec<f64> {
            let mut y = vec![0.0f64; m * w];
            for i in 0..nl {
                for c in 0..w {
                    let mut v = diag_l[i] * x[(ks + i) * w + c];
                    for &(nb, weight) in &adj[i] {
                        v += weight * x[(ks + nb) * w + c];
                    }
                    for a in 0..ks {
                        v += s_ls[i * ks + a] * x[a * w + c];
                    }
                    y[(ks + i) * w + c] = v;
                }
            }
            for a in 0..ks {
                for c in 0..w {
                    let mut v = 0.0f64;
                    for b in 0..ks {
                        v += s_ss[a * ks + b] * x[b * w + c];
                    }
                    for i in 0..nl {
                        v += s_ls[i * ks + a] * x[(ks + i) * w + c];
                    }
                    y[a * w + c] = v;
                }
            }
            y
        };
        let small_keep: Vec<u32> = (0..ks as u32).collect();
        let large_keep: Vec<u32> = (ks as u32..m as u32).collect();
        for &w in &[1usize, 2, 4] {
            let mut x_true = vec![0.0f64; m * w];
            for i in 0..m {
                for c in 0..w {
                    x_true[i * w + c] = (((i * (c + 2) + 7) % 31) as f64 - 15.0) * 0.05;
                }
            }
            let rhs = apply_full(&x_true, w);
            let ss1: Vec<f64> = (0..w).map(|c| 2.0 * (0..m).map(|i| x_true[i * w + c] * rhs[i * w + c]).sum::<f64>()).collect();
            let ss0: Vec<f64> = ss1.iter().map(|&v| 0.5 * v).collect();
            let mut det = Vec::new();
            for &threads in &[1usize, 4, 8, 16] {
                let ctx = Ctx::quiet(threads);
                with_pool(threads, |pool| {
                    let es = EisenstatSsor::from_joint_large_upper_no_peel_with_adj(
                        m,
                        small_keep.clone(),
                        large_keep.clone(),
                        &s_ss,
                        &s_ls,
                        u_ptr.clone(),
                        u_col.clone(),
                        u_val.clone(),
                        &diag_l,
                        None,
                        pool,
                    );
                    assert!(es.has_ic0(), "expected IC(0) activation on high-pos_frac non-M-matrix graph");
                    let ic0 = es.ic0.as_ref().expect("ic0 present");
                    for row in 0..es.large_keep.len() {
                        let lp0 = es.l_ptr[row] as usize;
                        let lp1 = es.l_ptr[row + 1] as usize;
                        assert!(es.l_col[lp0..lp1].windows(2).all(|win| win[0] < win[1]), "L row {row} unsorted");
                        let up0 = es.u_ptr[row] as usize;
                        let up1 = es.u_ptr[row + 1] as usize;
                        assert!(es.u_col[up0..up1].windows(2).all(|win| win[0] < win[1]), "U row {row} unsorted");
                        for ue in up0..up1 {
                            let col = es.u_col[ue] as usize;
                            let cr0 = es.l_ptr[col] as usize;
                            let cr1 = es.l_ptr[col + 1] as usize;
                            let off = es.l_col[cr0..cr1].binary_search(&(row as u32)).expect("matching L edge");
                            assert_eq!(ic0.u_ic_val[ue].to_bits(), ic0.l_ic_val[cr0 + off].to_bits());
                        }
                    }
                    let mut x = vec![0.0f64; m * w];
                    let mut qz = vec![0.0f64; w * w];
                    let active = vec![true; w];
                    let out = es
                        .solve_columns_with_q(m, &rhs, &mut x, &active, &vec![0.0; w], &ss1, &ss0, 1e-11, 200, 0, 200, false, Some(&mut qz), pool, &ctx)
                        .unwrap();
                    assert!(!out.stalled && out.q_computed);
                    let err_x = x.iter().zip(&x_true).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(err_x < 1e-9, "IC(0) w={w} T={threads} err_x={err_x:e}");
                    let ax = apply_full(&x, w);
                    let r_fin: Vec<f64> = rhs.iter().zip(&ax).map(|(a, b)| a - b).collect();
                    let q_ref = crate::cg::sym_quad_cols(&x, &rhs, Some(&r_fin), w, w, m, pool);
                    let err_q = qz.iter().zip(&q_ref).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                    assert!(err_q < 1e-9, "IC(0) w={w} T={threads} err_q={err_q:e}");
                    if w >= 2 {
                        let mut z = vec![0.0f64; m * w];
                        es.apply(m, &rhs, &mut z, w, pool);
                        let r0_t_z1: f64 = (0..m).map(|i| rhs[i * w] * z[i * w + 1]).sum();
                        let r1_t_z0: f64 = (0..m).map(|i| rhs[i * w + 1] * z[i * w]).sum();
                        assert!((r0_t_z1 - r1_t_z0).abs() < 1e-9 * (1.0 + r0_t_z1.abs()));
                        let r0_t_z0: f64 = (0..m).map(|i| rhs[i * w] * z[i * w]).sum();
                        assert!(r0_t_z0 > 0.0);
                    }
                    det.push((x, qz));
                })
                .unwrap();
            }
            for idx in 1..det.len() {
                assert!(det[0].0.iter().zip(&det[idx].0).all(|(a, b)| a.to_bits() == b.to_bits()));
                assert!(det[0].1.iter().zip(&det[idx].1).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}
