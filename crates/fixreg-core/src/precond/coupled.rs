//! Coupled multi-block preconditioners and explicit CSR reduced operators for `S` (plan Phase 5).
//!
//! - [`ExplicitOp`]: explicit matrix-vector product `q = S p` when `S` (or its `S_{LL}` block plus
//!   dense `S_{SS}, S_{LS}`) has been assembled within budgets, bypassing cell/row walks when the
//!   graph is compact in cache.
//! - [`CoupledPrecond`]: symmetric PSD coupled preconditioners that eliminate cross-block
//!   coupling inside PCG:
//!   - `Woodbury`: exact Schur-complement coupling of one `SparseChol` large block with the small
//!     super-block (`k_s <= 32`).
//!   - `Sbgs1`: symmetric block Gauss-Seidel between `Small` and one `ApproxChol` (or larger
//!     `SparseChol`) block (`[Small, Large]`, solving `Large` only once per application).
//!   - `SbgsMulti`: symmetric block Gauss-Seidel across `Small` and `nl >= 2` large blocks sorted
//!     by ascending solve cost so the heaviest large block is solved only once per application.
//!
//! Every parallel reduction over rows/levels uses fixed chunk boundaries ([`CHUNK`] / fixed
//! 512-row slices), preserving exact bitwise thread-count invariance.

use std::ops::Range;
use std::time::Instant;

use faer::Mat;
use rayon::prelude::*;

use crate::api::Ctx;
use crate::error::RfError;
use crate::operator::{BandBlockRaw, Csr, Ops, Scratch};
use crate::par::{CHUNK, MAX_DISPATCH_WIDTH, Pool, has_avx2_fma, sum_chunks};
use crate::precond::approx_chol::ApproxChol;
use crate::precond::band_chol::BandBorderChol;
use crate::precond::dense::Dense;
use crate::precond::sparse_chol::{AnalyzeResult, SparseChol};
use crate::precond::{BlockPrecond, Precond, SOLVE_COLS};
use crate::solve::SolverConfig;
use crate::structure::{Structure, split_bounds};

const MAX_PAR_CHUNKS: usize = 16;

#[inline(always)]
fn coarse_chunk_rows(nl: usize) -> usize {
    nl.div_ceil(MAX_PAR_CHUNKS).max(4096)
}

/// Explicit representation of the exact reduced operator `S`.
pub enum ExplicitOp {
    Block1 {
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        large_is_id: bool,
        g_l: usize,
        off_l: usize,
        s_ss: Vec<f64>,
        s_ls: Vec<f64>,
        s_ll: Csr,
    },
    Band1 {
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        large_is_id: bool,
        g_l: usize,
        off_l: usize,
        s_ss: Vec<f64>,
        s_ls: Vec<f64>,
        bw: usize,
        nz_bw: usize,
        diag: Vec<f64>,
        band: Vec<f64>,
        out_u_off: Vec<u32>,
        out_u_lens: Vec<u32>,
        out_u_pairs: Vec<(u32, f64)>,
        out_l_ptr: Vec<u32>,
        out_l_col: Vec<u32>,
        out_l_val: Vec<f64>,
    },
    JointCsr {
        keep: Vec<u32>,
        is_id: bool,
        ptr: Vec<u32>,
        gcol: Vec<u32>,
        val: Vec<f64>,
    },
}

enum Block1Sll<'a> {
    Csr(&'a Csr),
    Band {
        nl: usize,
        bw: usize,
        nz_bw: usize,
        diag: &'a [f64],
        band: &'a [f64],
        out_u_off: &'a [u32],
        out_u_lens: &'a [u32],
        out_u_pairs: &'a [(u32, f64)],
        out_l_ptr: &'a [u32],
        out_l_col: &'a [u32],
        out_l_val: &'a [f64],
    },
}

#[allow(clippy::too_many_arguments)]
fn apply_block1_common(
    m: usize,
    small_keep: &[u32],
    large_keep: &[u32],
    large_is_id: bool,
    g_l: usize,
    off_l: usize,
    s_ss: &[f64],
    s_ls: &[f64],
    sll: Block1Sll<'_>,
    p: &[f64],
    q: &mut [f64],
    w: usize,
    pool: &Pool,
) {
    let ks = small_keep.len();
    let nl = large_keep.len();
    if ks + nl < m {
        q[..m * w].fill(0.0);
    }
    let mut ps_arr = [0.0f64; 256];
    let mut ps_vec = Vec::new();
    let p_s: &mut [f64] = if ks * w <= 256 {
        &mut ps_arr[..ks * w]
    } else {
        ps_vec.resize(ks * w, 0.0);
        &mut ps_vec
    };
    for (a, &gk) in small_keep.iter().enumerate() {
        let src = gk as usize * w;
        p_s[a * w..(a + 1) * w].copy_from_slice(&p[src..src + w]);
    }
    let p_l_owned: Vec<f64>;
    let p_l: &[f64] = if large_is_id {
        &p[off_l * w..(off_l + nl) * w]
    } else {
        let mut buf = vec![0.0; nl * w];
        for (i, &lk) in large_keep.iter().enumerate() {
            let src = (off_l + lk as usize) * w;
            buf[i * w..(i + 1) * w].copy_from_slice(&p[src..src + w]);
        }
        p_l_owned = buf;
        &p_l_owned
    };
    if ks > 0 {
        let mut ts_arr = [0.0f64; 256];
        let mut ts_vec = Vec::new();
        let t_s: &mut [f64] = if nl > 0 {
            ts_vec = sum_chunks(pool, nl, CHUNK, ks * w, |range, acc| {
                if w == 1 {
                    for i in range {
                        let pi = p_l[i];
                        let row = &s_ls[i * ks..(i + 1) * ks];
                        for a in 0..ks {
                            acc[a] += row[a] * pi;
                        }
                    }
                } else {
                    for i in range {
                        let row = &s_ls[i * ks..(i + 1) * ks];
                        let pi = &p_l[i * w..(i + 1) * w];
                        for a in 0..ks {
                            let sv = row[a];
                            for c in 0..w {
                                acc[a * w + c] += sv * pi[c];
                            }
                        }
                    }
                }
            });
            &mut ts_vec
        } else if ks * w <= 256 {
            &mut ts_arr[..ks * w]
        } else {
            ts_vec.resize(ks * w, 0.0);
            &mut ts_vec
        };
        for a in 0..ks {
            let dst = small_keep[a] as usize * w;
            let row = &s_ss[a * ks..(a + 1) * ks];
            for c in 0..w {
                let mut s = t_s[a * w + c];
                for b in 0..ks {
                    s += row[b] * p_s[b * w + c];
                }
                q[dst + c] = s;
            }
        }
    }
    if nl == 0 {
        return;
    }
    let cr = coarse_chunk_rows(nl);
    let nnz_est = match sll {
        Block1Sll::Csr(s_ll) => s_ll.val.len(),
        Block1Sll::Band { nl: bn, nz_bw, .. } => bn * (2 * nz_bw + 1),
    };
    let serial = nl <= 8192 || nnz_est <= 65_536 || pool.threads() <= 1 || cr >= nl;
    let nchunks = if serial { 1 } else { nl.div_ceil(cr) };
    let mut bounds = [0usize; MAX_PAR_CHUNKS + 1];
    for ci in 1..nchunks {
        bounds[ci] = large_keep[ci * cr] as usize * w;
    }
    bounds[nchunks] = g_l * w;
    let q_l_slice = &mut q[off_l * w..(off_l + g_l) * w];
    let eval_piece = |(ci, qp): (usize, &mut [f64])| {
        let i0 = ci * cr;
        let i1 = if ci + 1 == nchunks { nl } else { (i0 + cr).min(nl) };
        let base = bounds[ci];
        match sll {
            Block1Sll::Csr(s_ll) => {
                let ptr = &s_ll.ptr;
                let col = &s_ll.col;
                let val = &s_ll.val;
                if w == 1 {
                    for i in i0..i1 {
                        let mut sum = 0.0f64;
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                sum += row_ls[a] * p_s[a];
                            }
                        }
                        for e in ptr[i] as usize..ptr[i + 1] as usize {
                            sum += val[e] * p_l[col[e] as usize];
                        }
                        qp[large_keep[i] as usize - base] = sum;
                    }
                } else if w == 2 {
                    for i in i0..i1 {
                        let (mut s0, mut s1) = (0.0f64, 0.0f64);
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                let sv = row_ls[a];
                                s0 += sv * p_s[a * 2];
                                s1 += sv * p_s[a * 2 + 1];
                            }
                        }
                        for e in ptr[i] as usize..ptr[i + 1] as usize {
                            let v = val[e];
                            let at = col[e] as usize * 2;
                            s0 += v * p_l[at];
                            s1 += v * p_l[at + 1];
                        }
                        let dst = large_keep[i] as usize * 2 - base;
                        qp[dst] = s0;
                        qp[dst + 1] = s1;
                    }
                } else if w <= MAX_DISPATCH_WIDTH {
                    for i in i0..i1 {
                        let mut acc = [0.0f64; MAX_DISPATCH_WIDTH];
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                let sv = row_ls[a];
                                for c in 0..w {
                                    acc[c] += sv * p_s[a * w + c];
                                }
                            }
                        }
                        for e in ptr[i] as usize..ptr[i + 1] as usize {
                            let v = val[e];
                            let pv = &p_l[col[e] as usize * w..];
                            for c in 0..w {
                                acc[c] += v * pv[c];
                            }
                        }
                        let dst = large_keep[i] as usize * w - base;
                        qp[dst..dst + w].copy_from_slice(&acc[..w]);
                    }
                } else {
                    let mut acc = vec![0.0f64; w];
                    for i in i0..i1 {
                        acc.fill(0.0);
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                let sv = row_ls[a];
                                for c in 0..w {
                                    acc[c] += sv * p_s[a * w + c];
                                }
                            }
                        }
                        for e in ptr[i] as usize..ptr[i + 1] as usize {
                            let v = val[e];
                            let pv = &p_l[col[e] as usize * w..];
                            for c in 0..w {
                                acc[c] += v * pv[c];
                            }
                        }
                        let dst = large_keep[i] as usize * w - base;
                        qp[dst..dst + w].copy_from_slice(&acc);
                    }
                }
            }
            Block1Sll::Band {
                nl: bn,
                bw,
                nz_bw,
                diag,
                band,
                out_u_off,
                out_u_lens,
                out_u_pairs,
                out_l_ptr,
                out_l_col,
                out_l_val,
            } => {
                let has_u = !out_u_off.is_empty();
                let has_l = !out_l_ptr.is_empty();
                if w == 1 {
                    for i in i0..i1 {
                        let mut sum = diag[i] * p_l[i];
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                sum += row_ls[a] * p_s[a];
                            }
                        }
                        if has_l {
                            for e in out_l_ptr[i] as usize..out_l_ptr[i + 1] as usize {
                                sum += out_l_val[e] * p_l[out_l_col[e] as usize];
                            }
                        }
                        let max_lo = nz_bw.min(i);
                        for d in 1..=max_lo {
                            let v = band[(i - d) * bw + d - 1];
                            if v != 0.0 {
                                sum += v * p_l[i - d];
                            }
                        }
                        let max_hi = nz_bw.min(bn - 1 - i);
                        let rb = &band[i * bw..i * bw + max_hi];
                        for (d, &v) in rb.iter().enumerate() {
                            if v != 0.0 {
                                sum += v * p_l[i + 1 + d];
                            }
                        }
                        if has_u {
                            let o0 = out_u_off[i] as usize;
                            let ol = out_u_lens[i] as usize;
                            for &(hi, v) in &out_u_pairs[o0..o0 + ol] {
                                sum += v * p_l[hi as usize];
                            }
                        }
                        qp[large_keep[i] as usize - base] = sum;
                    }
                } else if w == 2 {
                    for i in i0..i1 {
                        let di = diag[i];
                        let mut s0 = di * p_l[i * 2];
                        let mut s1 = di * p_l[i * 2 + 1];
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                let sv = row_ls[a];
                                s0 += sv * p_s[a * 2];
                                s1 += sv * p_s[a * 2 + 1];
                            }
                        }
                        if has_l {
                            for e in out_l_ptr[i] as usize..out_l_ptr[i + 1] as usize {
                                let v = out_l_val[e];
                                let at = out_l_col[e] as usize * 2;
                                s0 += v * p_l[at];
                                s1 += v * p_l[at + 1];
                            }
                        }
                        let max_lo = nz_bw.min(i);
                        for d in 1..=max_lo {
                            let v = band[(i - d) * bw + d - 1];
                            if v != 0.0 {
                                let at = (i - d) * 2;
                                s0 += v * p_l[at];
                                s1 += v * p_l[at + 1];
                            }
                        }
                        let max_hi = nz_bw.min(bn - 1 - i);
                        let rb = &band[i * bw..i * bw + max_hi];
                        for (d, &v) in rb.iter().enumerate() {
                            if v != 0.0 {
                                let at = (i + 1 + d) * 2;
                                s0 += v * p_l[at];
                                s1 += v * p_l[at + 1];
                            }
                        }
                        if has_u {
                            let o0 = out_u_off[i] as usize;
                            let ol = out_u_lens[i] as usize;
                            for &(hi, v) in &out_u_pairs[o0..o0 + ol] {
                                let at = hi as usize * 2;
                                s0 += v * p_l[at];
                                s1 += v * p_l[at + 1];
                            }
                        }
                        let dst = large_keep[i] as usize * 2 - base;
                        qp[dst] = s0;
                        qp[dst + 1] = s1;
                    }
                } else {
                    let mut acc = vec![0.0f64; w];
                    for i in i0..i1 {
                        let di = diag[i];
                        let pi = &p_l[i * w..(i + 1) * w];
                        for c in 0..w {
                            acc[c] = di * pi[c];
                        }
                        if ks > 0 {
                            let row_ls = &s_ls[i * ks..(i + 1) * ks];
                            for a in 0..ks {
                                let sv = row_ls[a];
                                for c in 0..w {
                                    acc[c] += sv * p_s[a * w + c];
                                }
                            }
                        }
                        if has_l {
                            for e in out_l_ptr[i] as usize..out_l_ptr[i + 1] as usize {
                                let v = out_l_val[e];
                                let pv = &p_l[out_l_col[e] as usize * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                        }
                        let max_lo = nz_bw.min(i);
                        for d in 1..=max_lo {
                            let v = band[(i - d) * bw + d - 1];
                            if v != 0.0 {
                                let pv = &p_l[(i - d) * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                        }
                        let max_hi = nz_bw.min(bn - 1 - i);
                        let rb = &band[i * bw..i * bw + max_hi];
                        for (d, &v) in rb.iter().enumerate() {
                            if v != 0.0 {
                                let pv = &p_l[(i + 1 + d) * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                        }
                        if has_u {
                            let o0 = out_u_off[i] as usize;
                            let ol = out_u_lens[i] as usize;
                            for &(hi, v) in &out_u_pairs[o0..o0 + ol] {
                                let pv = &p_l[hi as usize * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                        }
                        let dst = large_keep[i] as usize * w - base;
                        qp[dst..dst + w].copy_from_slice(&acc);
                    }
                }
            }
        }
    };
    if nchunks == 1 {
        eval_piece((0, q_l_slice));
    } else {
        let pieces = split_bounds(q_l_slice, &bounds[..nchunks + 1]);
        pool.install(|| pieces.into_par_iter().enumerate().for_each(eval_piece));
    }
}

impl ExplicitOp {
    /// Constructs [`ExplicitOp::Band1`] directly from [`BandBlockRaw`] without allocating a CSR.
    pub fn from_band_raw(
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        g_l: usize,
        off_l: usize,
        s_ss: Vec<f64>,
        s_ls: Vec<f64>,
        raw: BandBlockRaw,
    ) -> Self {
        let BandBlockRaw {
            n: nl,
            bw,
            diag,
            band,
            out_off: out_u_off,
            out_lens: out_u_lens,
            out_pairs: out_u_pairs,
            ..
        } = raw;
        let large_is_id = large_keep.len() == g_l && large_keep.iter().enumerate().all(|(i, &k)| k as usize == i);
        let (out_l_ptr, out_l_col, out_l_val) = if out_u_off.is_empty() || nl == 0 {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut deg_l = vec![0u32; nl];
            for lo in 0..nl {
                let o0 = out_u_off[lo] as usize;
                let ol = out_u_lens[lo] as usize;
                for &(hi, _) in &out_u_pairs[o0..o0 + ol] {
                    deg_l[hi as usize] += 1;
                }
            }
            let mut ptr = vec![0u32; nl + 1];
            for i in 0..nl {
                ptr[i + 1] = ptr[i] + deg_l[i];
            }
            let tot = ptr[nl] as usize;
            let mut col = vec![0u32; tot];
            let mut val = vec![0.0f64; tot];
            let mut cur = ptr[..nl].to_vec();
            for lo in 0..nl {
                let o0 = out_u_off[lo] as usize;
                let ol = out_u_lens[lo] as usize;
                for &(hi, v) in &out_u_pairs[o0..o0 + ol] {
                    let p = cur[hi as usize] as usize;
                    cur[hi as usize] += 1;
                    col[p] = lo as u32;
                    val[p] = v;
                }
            }
            (ptr, col, val)
        };
        let mut nz_bw = 0usize;
        for lo in 0..nl {
            let max_d = (nl - 1 - lo).min(bw);
            let row_band = &band[lo * bw..lo * bw + max_d];
            for d in (nz_bw..max_d).rev() {
                if row_band[d] != 0.0 {
                    nz_bw = d + 1;
                    break;
                }
            }
        }
        ExplicitOp::Band1 {
            small_keep,
            large_keep,
            large_is_id,
            g_l,
            off_l,
            s_ss,
            s_ls,
            bw,
            nz_bw,
            diag,
            band,
            out_u_off,
            out_u_lens,
            out_u_pairs,
            out_l_ptr,
            out_l_col,
            out_l_val,
        }
    }

    /// Constructs [`ExplicitOp::JointCsr`] directly from an assembled joint CSR over `keep_idx`
    /// without duplicating `ptr` or `val`.
    pub fn from_joint_csr(m: usize, keep: Vec<u32>, mut csr: Csr) -> Self {
        let is_id = keep.len() == m && keep.iter().enumerate().all(|(i, &k)| k as usize == i);
        if !is_id {
            for c in &mut csr.col {
                *c = keep[*c as usize];
            }
        }
        ExplicitOp::JointCsr {
            keep,
            is_id,
            ptr: csr.ptr,
            gcol: csr.col,
            val: csr.val,
        }
    }

    /// Computes `q = S p` (row-major `m x w`).
    pub fn apply(&self, m: usize, p: &[f64], q: &mut [f64], w: usize, pool: &Pool) {
        if m == 0 || w == 0 {
            return;
        }
        match self {
            ExplicitOp::Block1 {
                small_keep,
                large_keep,
                large_is_id,
                g_l,
                off_l,
                s_ss,
                s_ls,
                s_ll,
            } => {
                apply_block1_common(
                    m,
                    small_keep,
                    large_keep,
                    *large_is_id,
                    *g_l,
                    *off_l,
                    s_ss,
                    s_ls,
                    Block1Sll::Csr(s_ll),
                    p,
                    q,
                    w,
                    pool,
                );
            }
            ExplicitOp::Band1 {
                small_keep,
                large_keep,
                large_is_id,
                g_l,
                off_l,
                s_ss,
                s_ls,
                bw,
                nz_bw,
                diag,
                band,
                out_u_off,
                out_u_lens,
                out_u_pairs,
                out_l_ptr,
                out_l_col,
                out_l_val,
            } => {
                apply_block1_common(
                    m,
                    small_keep,
                    large_keep,
                    *large_is_id,
                    *g_l,
                    *off_l,
                    s_ss,
                    s_ls,
                    Block1Sll::Band {
                        nl: large_keep.len(),
                        bw: *bw,
                        nz_bw: *nz_bw,
                        diag,
                        band,
                        out_u_off,
                        out_u_lens,
                        out_u_pairs,
                        out_l_ptr,
                        out_l_col,
                        out_l_val,
                    },
                    p,
                    q,
                    w,
                    pool,
                );
            }
            ExplicitOp::JointCsr { keep, is_id, ptr, gcol, val } => {
                if !*is_id {
                    q[..m * w].fill(0.0);
                }
                let nk = keep.len();
                if nk == 0 {
                    return;
                }
                let cr = coarse_chunk_rows(nk);
                let serial = nk <= 8192 || val.len() <= 65_536 || pool.threads() <= 1 || cr >= nk;
                let nchunks = if serial { 1 } else { nk.div_ceil(cr) };
                let mut bounds = [0usize; MAX_PAR_CHUNKS + 1];
                for ci in 1..nchunks {
                    bounds[ci] = keep[ci * cr] as usize * w;
                }
                bounds[nchunks] = m * w;
                let eval_piece = |(ci, qp): (usize, &mut [f64])| {
                    let i0 = ci * cr;
                    let i1 = if ci + 1 == nchunks { nk } else { (i0 + cr).min(nk) };
                    let base = bounds[ci];
                    if w == 1 {
                        for i in i0..i1 {
                            let mut sum = 0.0f64;
                            for e in ptr[i] as usize..ptr[i + 1] as usize {
                                sum += val[e] * p[gcol[e] as usize];
                            }
                            qp[keep[i] as usize - base] = sum;
                        }
                    } else if w == 2 {
                        for i in i0..i1 {
                            let (mut s0, mut s1) = (0.0f64, 0.0f64);
                            for e in ptr[i] as usize..ptr[i + 1] as usize {
                                let v = val[e];
                                let at = gcol[e] as usize * 2;
                                s0 += v * p[at];
                                s1 += v * p[at + 1];
                            }
                            let dst = keep[i] as usize * 2 - base;
                            qp[dst] = s0;
                            qp[dst + 1] = s1;
                        }
                    } else if w <= MAX_DISPATCH_WIDTH {
                        for i in i0..i1 {
                            let mut acc = [0.0f64; MAX_DISPATCH_WIDTH];
                            for e in ptr[i] as usize..ptr[i + 1] as usize {
                                let v = val[e];
                                let pv = &p[gcol[e] as usize * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                            let dst = keep[i] as usize * w - base;
                            qp[dst..dst + w].copy_from_slice(&acc[..w]);
                        }
                    } else {
                        let mut acc = vec![0.0f64; w];
                        for i in i0..i1 {
                            acc.fill(0.0);
                            for e in ptr[i] as usize..ptr[i + 1] as usize {
                                let v = val[e];
                                let pv = &p[gcol[e] as usize * w..];
                                for c in 0..w {
                                    acc[c] += v * pv[c];
                                }
                            }
                            let dst = keep[i] as usize * w - base;
                            qp[dst..dst + w].copy_from_slice(&acc);
                        }
                    }
                };
                if nchunks == 1 {
                    eval_piece((0, &mut q[..m * w]));
                } else {
                    let pieces = split_bounds(&mut q[..m * w], &bounds[..nchunks + 1]);
                    pool.install(|| pieces.into_par_iter().enumerate().for_each(eval_piece));
                }
            }
        }
    }
}

/// Off-diagonal coupling block with global column indices.
struct CrossCsr {
    n: usize,
    ptr: Vec<u32>,
    gcol: Vec<u32>,
    val: Vec<f64>,
}

impl CrossCsr {
    /// Computes `out[i, c] = r[global_rows[i], c] - (self * z)[i, c]` (row-major `n x w`).
    fn build_rhs_sub(&self, global_rows: &[u32], r: &[f64], z: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
        let mut out = vec![0.0; self.n * w];
        if self.n == 0 || w == 0 {
            return out;
        }
        let cr = coarse_chunk_rows(self.n);
        let run_chunk = |(ci, oc): (usize, &mut [f64])| {
            let i0 = ci * cr;
            if w == 1 {
                for (k, o) in oc.iter_mut().enumerate() {
                    let i = i0 + k;
                    let mut sum = r[global_rows[i] as usize];
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        sum -= self.val[e] * z[self.gcol[e] as usize];
                    }
                    *o = sum;
                }
            } else if w == 2 {
                for (k, o) in oc.chunks_exact_mut(2).enumerate() {
                    let i = i0 + k;
                    let rb = global_rows[i] as usize * 2;
                    let (mut s0, mut s1) = (r[rb], r[rb + 1]);
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        let v = self.val[e];
                        let zb = self.gcol[e] as usize * 2;
                        s0 -= v * z[zb];
                        s1 -= v * z[zb + 1];
                    }
                    o[0] = s0;
                    o[1] = s1;
                }
            } else {
                for (k, o) in oc.chunks_exact_mut(w).enumerate() {
                    let i = i0 + k;
                    let rb = global_rows[i] as usize * w;
                    o.copy_from_slice(&r[rb..rb + w]);
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        let v = self.val[e];
                        let zv = &z[self.gcol[e] as usize * w..];
                        for c in 0..w {
                            o[c] -= v * zv[c];
                        }
                    }
                }
            }
        };
        if self.n <= 8192 || pool.threads() <= 1 || cr >= self.n {
            run_chunk((0, &mut out));
        } else {
            pool.install(|| out.par_chunks_mut(cr * w).enumerate().for_each(run_chunk));
        }
        out
    }

    /// Computes `out[i, c] = (self * z)[i, c]` (row-major `n x w`).
    fn build_mul(&self, z: &[f64], w: usize, pool: &Pool) -> Vec<f64> {
        let mut out = vec![0.0; self.n * w];
        if self.n == 0 || w == 0 {
            return out;
        }
        let cr = coarse_chunk_rows(self.n);
        let run_chunk = |(ci, oc): (usize, &mut [f64])| {
            let i0 = ci * cr;
            if w == 1 {
                for (k, o) in oc.iter_mut().enumerate() {
                    let i = i0 + k;
                    let mut sum = 0.0;
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        sum += self.val[e] * z[self.gcol[e] as usize];
                    }
                    *o = sum;
                }
            } else if w == 2 {
                for (k, o) in oc.chunks_exact_mut(2).enumerate() {
                    let i = i0 + k;
                    let (mut s0, mut s1) = (0.0, 0.0);
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        let v = self.val[e];
                        let zb = self.gcol[e] as usize * 2;
                        s0 += v * z[zb];
                        s1 += v * z[zb + 1];
                    }
                    o[0] = s0;
                    o[1] = s1;
                }
            } else {
                for (k, o) in oc.chunks_exact_mut(w).enumerate() {
                    let i = i0 + k;
                    for e in self.ptr[i] as usize..self.ptr[i + 1] as usize {
                        let v = self.val[e];
                        let zv = &z[self.gcol[e] as usize * w..];
                        for c in 0..w {
                            o[c] += v * zv[c];
                        }
                    }
                }
            }
        };
        if self.n <= 8192 || pool.threads() <= 1 || cr >= self.n {
            run_chunk((0, &mut out));
        } else {
            pool.install(|| out.par_chunks_mut(cr * w).enumerate().for_each(run_chunk));
        }
        out
    }
}

enum StageKind {
    Small { m_small: usize, keep: Vec<u32> },
    Large { large_idx: usize },
}

pub struct SbgsStage {
    kind: StageKind,
    global_rows: Vec<u32>,
    cross_lo: CrossCsr,
    cross_hi: CrossCsr,
}

/// Coupled preconditioner across `Small` and `Large` blocks.
pub enum CoupledPrecond {
    Woodbury {
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        g_l: usize,
        off_l: usize,
        z: Vec<f64>,
        c_inv: Dense,
    },
    Sbgs1 {
        small_keep: Vec<u32>,
        large_keep: Vec<u32>,
        off_l: usize,
        s_ls: Vec<f64>,
    },
    SbgsMulti {
        total_kept: usize,
        stages: Vec<SbgsStage>,
    },
}

/// Underlying exact block factor supported by [`build_woodbury`] and [`CoupledPrecond::apply`].
pub(crate) enum BlockFactor<'a> {
    Sparse(&'a SparseChol),
    Band(&'a BandBorderChol),
}

impl CoupledPrecond {
    /// Applies a `Woodbury` preconditioner directly given the large block's `SparseChol` factor.
    pub(crate) fn apply_woodbury_direct(
        &self,
        m: usize,
        f: &SparseChol,
        r: &[f64],
        z_out: &mut [f64],
        w: usize,
        pool: &Pool,
    ) {
        if w == 0 || z_out.is_empty() {
            return;
        }
        let CoupledPrecond::Woodbury { small_keep, large_keep, g_l, off_l, z, c_inv } = self else {
            unreachable!("apply_woodbury_direct requires CoupledPrecond::Woodbury");
        };
        apply_woodbury(m, small_keep, large_keep, *g_l, *off_l, z, c_inv, BlockFactor::Sparse(f), r, z_out, w, pool);
    }

    /// Applies a `Woodbury` preconditioner directly given the large block's `BandBorderChol` factor.
    pub(crate) fn apply_woodbury_direct_band(
        &self,
        m: usize,
        f: &BandBorderChol,
        r: &[f64],
        z_out: &mut [f64],
        w: usize,
        pool: &Pool,
    ) {
        if w == 0 || z_out.is_empty() {
            return;
        }
        let CoupledPrecond::Woodbury { small_keep, large_keep, g_l, off_l, z, c_inv } = self else {
            unreachable!("apply_woodbury_direct_band requires CoupledPrecond::Woodbury");
        };
        apply_woodbury(m, small_keep, large_keep, *g_l, *off_l, z, c_inv, BlockFactor::Band(f), r, z_out, w, pool);
    }

    pub fn apply(&self, st: &Structure, pre: &Precond, r: &[f64], z_out: &mut [f64], w: usize, pool: &Pool) {
        if w == 0 || z_out.is_empty() {
            return;
        }
        let m = st.m;
        match self {
            CoupledPrecond::Woodbury { small_keep, large_keep, g_l, off_l, z, c_inv } => {
                let bf = match &pre.large[0] {
                    BlockPrecond::SparseChol { f, .. } => BlockFactor::Sparse(f),
                    BlockPrecond::BandChol { f, .. } => BlockFactor::Band(f),
                    _ => unreachable!("Woodbury requires SparseChol or BandChol on block 0"),
                };
                apply_woodbury(m, small_keep, large_keep, *g_l, *off_l, z, c_inv, bf, r, z_out, w, pool);
            }
            CoupledPrecond::Sbgs1 { small_keep, large_keep, off_l, s_ls } => {
                let Some(pre_small) = &pre.small else {
                    unreachable!("Sbgs1 requires small factor");
                };
                let ns = st.blocks.len() - pre.large.len();
                apply_sbgs1(
                    m,
                    st.m_small,
                    pre_small,
                    &pre.large[0],
                    &pre.inv_diag[st.blocks[ns].off..st.blocks[ns].off + st.blocks[ns].g],
                    small_keep,
                    large_keep,
                    *off_l,
                    s_ls,
                    r,
                    z_out,
                    w,
                    pool,
                );
            }
            CoupledPrecond::SbgsMulti { total_kept, stages } => {
                apply_sbgs_multi(m, *total_kept, stages, pre, r, z_out, w, pool);
            }
        }
    }
}

#[inline(always)]
fn accum_ls_one_block_inner(
    cells: std::ops::Range<usize>,
    cw_opt: Option<&[f64]>,
    st: &crate::structure::Structure,
    s2k: &[u16; 64],
    g2l: &[u32],
    off_l: usize,
    h_inv: &[f64; 64],
    ks: usize,
    s_ls_loc: &mut [f64],
) {
    match cw_opt {
        Some(cw) => {
            for c in cells {
                let wc = cw[c];
                let codes = st.codes(c);
                let a = s2k[codes[0] as usize];
                let l = g2l[off_l + codes[1] as usize];
                if l != u32::MAX {
                    let row = &mut s_ls_loc[l as usize * ks..(l as usize + 1) * ks];
                    if (a as usize) < ks {
                        row[a as usize] += wc;
                    }
                    for j in 0..ks {
                        row[j] -= wc * h_inv[j];
                    }
                }
            }
        }
        None => {
            for c in cells {
                let codes = st.codes(c);
                let a = s2k[codes[0] as usize];
                let l = g2l[off_l + codes[1] as usize];
                if l != u32::MAX {
                    let row = &mut s_ls_loc[l as usize * ks..(l as usize + 1) * ks];
                    if (a as usize) < ks {
                        row[a as usize] += 1.0;
                    }
                    for j in 0..ks {
                        row[j] -= h_inv[j];
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_ls_one_block_avx2(
    cells: std::ops::Range<usize>,
    cw_opt: Option<&[f64]>,
    st: &crate::structure::Structure,
    s2k: &[u16; 64],
    g2l: &[u32],
    off_l: usize,
    h_inv: &[f64; 64],
    ks: usize,
    s_ls_loc: &mut [f64],
) {
    accum_ls_one_block_inner(cells, cw_opt, st, s2k, g2l, off_l, h_inv, ks, s_ls_loc);
}

/// Computes `S_SS` (`ks x ks`) and `S_LS` (`large_keep.len() x ks`) directly from segment/cell
/// counts in [`Ops`] when possible (working for arbitrary `nl >= 1` large blocks with global
/// `large_keep`), falling back to [`Ops::apply`] on indicator columns otherwise.
pub fn compute_small_block_columns_direct(
    ops: &Ops,
    small_keep: &[u32],
    large_keep: &[u32],
    scratch: &mut Scratch,
    pool: &Pool,
) -> Result<(Vec<f64>, Vec<f64>), RfError> {
    let ks = small_keep.len();
    let nl = large_keep.len();
    let st = ops.st;
    let ws = ops.ws;
    if ks == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let ns = st.blocks.iter().filter(|b| b.small).count();
    let fast = ks <= 64
        && ns == 1
        && !st.blocks.is_empty()
        && st.blocks[0].small
        && st.blocks[0].off == 0
        && st.blocks[0].g == st.m_small
        && st.blocks[1..].iter().all(|b| !b.small)
        && nl * ks * 8 <= st.acc_bytes_max;

    if fast {
        let cached_ss = ws.small_s.as_deref().map(|full| {
            let ms = st.m_small;
            let mut ss = vec![0.0f64; ks * ks];
            for (a, &ga) in small_keep.iter().enumerate() {
                let src = &full[ga as usize * ms..(ga as usize + 1) * ms];
                let dst = &mut ss[a * ks..(a + 1) * ks];
                for (b, &gb) in small_keep.iter().enumerate() {
                    dst[b] = src[gb as usize];
                }
            }
            ss
        });
        let need_ss = cached_ss.is_none();
        let mut s2k = [u16::MAX; 64];
        for (a, &gk) in small_keep.iter().enumerate() {
            s2k[gk as usize] = a as u16;
        }
        let mut g2l = vec![u32::MAX; st.m];
        for (i, &gl) in large_keep.iter().enumerate() {
            g2l[gl as usize] = i as u32;
        }
        let offs: Vec<usize> = st.blocks[1..].iter().map(|b| b.off).collect();
        let cw_opt = ws.cell_w();
        let max_w = (64_000_000 / (nl * ks * 8).max(1)).clamp(1, 16);
        let nt = if st.g1 <= 4096 { 1 } else { max_w.min(st.g1 / 4096).max(1) };
        let step = st.g1.div_ceil(nt);
        let avx2 = crate::par::has_avx2_fma();

        let run_range = |seg0: usize, seg1: usize, s_ss_loc: &mut [f64], s_ls_loc: &mut [f64]| {
            if need_ss {
                s_ss_loc.fill(0.0);
            }
            s_ls_loc.fill(0.0);
            let mut h = [0.0f64; 64];
            let mut h_inv = [0.0f64; 64];
            let one_block = offs.len() == 1;
            let mut l_unif_sub = if one_block { vec![0.0f64; nl] } else { Vec::new() };
            let mut any_unif = false;
            for s in seg0..seg1 {
                let cells = st.cells_of(s);
                if one_block && !need_ss && !cells.is_empty() {
                    let first_l = st.codes(cells.start)[1];
                    let mut same_l = true;
                    for c in (cells.start + 1)..cells.end {
                        if st.codes(c)[1] != first_l {
                            same_l = false;
                            break;
                        }
                    }
                    if same_l {
                        continue;
                    }
                }
                h[..ks].fill(0.0);
                match cw_opt {
                    Some(cw) => {
                        for c in cells.clone() {
                            let a = s2k[st.codes(c)[0] as usize];
                            if (a as usize) < ks {
                                h[a as usize] += cw[c];
                            }
                        }
                    }
                    None => {
                        for c in cells.clone() {
                            let a = s2k[st.codes(c)[0] as usize];
                            if (a as usize) < ks {
                                h[a as usize] += 1.0;
                            }
                        }
                    }
                }
                let inv = 1.0 / ws.n1[s];
                for a in 0..ks {
                    h_inv[a] = h[a] * inv;
                }
                if need_ss {
                    for a in 0..ks {
                        let ha = h[a];
                        s_ss_loc[a * ks + a] += ha;
                        let row = &mut s_ss_loc[a * ks..(a + 1) * ks];
                        for b in 0..ks {
                            row[b] -= ha * h_inv[b];
                        }
                    }
                }
                if one_block {
                    let off_l = offs[0];
                    let h0 = h[0];
                    let unif = h[1..ks].iter().all(|&v| v == h0);
                    if unif {
                        let hi0 = h0 * inv;
                        if hi0 != 0.0 {
                            any_unif = true;
                        }
                        match cw_opt {
                            Some(cw) => {
                                for c in cells {
                                    let wc = cw[c];
                                    let codes = st.codes(c);
                                    let l = g2l[off_l + codes[1] as usize];
                                    if l != u32::MAX {
                                        let a = s2k[codes[0] as usize];
                                        if (a as usize) < ks {
                                            s_ls_loc[l as usize * ks + a as usize] += wc;
                                        }
                                        if hi0 != 0.0 {
                                            l_unif_sub[l as usize] += wc * hi0;
                                        }
                                    }
                                }
                            }
                            None => {
                                for c in cells {
                                    let codes = st.codes(c);
                                    let l = g2l[off_l + codes[1] as usize];
                                    if l != u32::MAX {
                                        let a = s2k[codes[0] as usize];
                                        if (a as usize) < ks {
                                            s_ls_loc[l as usize * ks + a as usize] += 1.0;
                                        }
                                        if hi0 != 0.0 {
                                            l_unif_sub[l as usize] += hi0;
                                        }
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        // SAFETY: `avx2` verified AVX2 and FMA support on this CPU.
                        unsafe {
                            accum_ls_one_block_avx2(cells, cw_opt, st, &s2k, &g2l, off_l, &h_inv, ks, s_ls_loc);
                        }
                        continue;
                    }
                    let _ = avx2;
                    accum_ls_one_block_inner(cells, cw_opt, st, &s2k, &g2l, off_l, &h_inv, ks, s_ls_loc);
                    continue;
                }
                match cw_opt {
                    Some(cw) => {
                        for c in cells {
                            let wc = cw[c];
                            let codes = st.codes(c);
                            let a = s2k[codes[0] as usize];
                            for (bi, &off) in offs.iter().enumerate() {
                                let l = g2l[off + codes[1 + bi] as usize];
                                if l != u32::MAX {
                                    let row = &mut s_ls_loc[l as usize * ks..(l as usize + 1) * ks];
                                    if (a as usize) < ks {
                                        row[a as usize] += wc;
                                    }
                                    for j in 0..ks {
                                        row[j] -= wc * h_inv[j];
                                    }
                                }
                            }
                        }
                    }
                    None => {
                        for c in cells {
                            let codes = st.codes(c);
                            let a = s2k[codes[0] as usize];
                            for (bi, &off) in offs.iter().enumerate() {
                                let l = g2l[off + codes[1 + bi] as usize];
                                if l != u32::MAX {
                                    let row = &mut s_ls_loc[l as usize * ks..(l as usize + 1) * ks];
                                    if (a as usize) < ks {
                                        row[a as usize] += 1.0;
                                    }
                                    for j in 0..ks {
                                        row[j] -= h_inv[j];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if any_unif {
                for l in 0..nl {
                    let sub = l_unif_sub[l];
                    if sub != 0.0 {
                        let row = &mut s_ls_loc[l * ks..(l + 1) * ks];
                        for j in 0..ks {
                            row[j] -= sub;
                        }
                    }
                }
            }
        };

        let len = nl * ks;
        let ss_len = if need_ss { ks * ks } else { 0 };
        let take_zero_ls = || -> Result<Vec<f64>, RfError> {
            let v_u = crate::par::take_f64_uninit(len)?;
            // SAFETY: overwritten by `.fill(0.0)` right below before any read.
            let mut v = unsafe { crate::par::assume_init(v_u) };
            v.fill(0.0);
            Ok(v)
        };
        if nt == 1 {
            let mut s_ss = cached_ss.unwrap_or_else(|| vec![0.0; ss_len]);
            let mut s_ls = take_zero_ls()?;
            run_range(0, st.g1, &mut s_ss, &mut s_ls);
            return Ok((s_ss, s_ls));
        } else if pool.threads() <= 1 {
            let mut s_ss = cached_ss.unwrap_or_else(|| vec![0.0; ss_len]);
            let mut s_ss_loc = vec![0.0; ss_len];
            let mut s_ls = take_zero_ls()?;
            let mut s_ls_loc = take_zero_ls()?;
            for t in 0..nt {
                let s0 = t * step;
                let s1 = ((t + 1) * step).min(st.g1);
                run_range(s0, s1, &mut s_ss_loc, &mut s_ls_loc);
                if need_ss {
                    for (d, &s) in s_ss.iter_mut().zip(&s_ss_loc) {
                        *d += s;
                    }
                }
                for (d, &s) in s_ls.iter_mut().zip(&s_ls_loc) {
                    *d += s;
                }
            }
            crate::par::recycle_f64(s_ls_loc);
            return Ok((s_ss, s_ls));
        } else {
            let mut bufs: Vec<(Vec<f64>, Vec<f64>)> = (0..nt)
                .map(|_| Ok((vec![0.0; ss_len], take_zero_ls()?)))
                .collect::<Result<_, RfError>>()?;
            pool.install(|| {
                bufs.par_iter_mut().enumerate().for_each(|(t, (s_ss_loc, s_ls_loc))| {
                    let s0 = t * step;
                    let s1 = ((t + 1) * step).min(st.g1);
                    run_range(s0, s1, s_ss_loc, s_ls_loc);
                });
            });
            let mut s_ss = cached_ss.unwrap_or_else(|| {
                let mut ss = vec![0.0; ks * ks];
                for (ps, _) in &bufs {
                    for (d, &s) in ss.iter_mut().zip(ps) {
                        *d += s;
                    }
                }
                ss
            });
            let _ = &mut s_ss;
            let (head, tail) = bufs.split_first_mut().expect("nt > 1");
            let mut s_ls = std::mem::take(&mut head.1);
            if len <= CHUNK {
                for (_, pl) in tail.iter() {
                    for (d, &s) in s_ls.iter_mut().zip(pl) {
                        *d += s;
                    }
                }
            } else {
                let csz = len.div_ceil(pool.threads()).clamp(512, 8192);
                pool.install(|| {
                    s_ls.par_chunks_mut(csz).enumerate().for_each(|(ci, dst)| {
                        let lo = ci * csz;
                        let hi = lo + dst.len();
                        for (_, pl) in tail.iter() {
                            for (d, &s) in dst.iter_mut().zip(&pl[lo..hi]) {
                                *d += s;
                            }
                        }
                    });
                });
            }
            for (_, pl) in tail.iter_mut() {
                crate::par::recycle_f64(std::mem::take(pl));
            }
            return Ok((s_ss, s_ls));
        }
    }

    let m = st.m;
    let mut e_s = vec![0.0; m * ks];
    for (a, &gk) in small_keep.iter().enumerate() {
        e_s[gk as usize * ks + a] = 1.0;
    }
    let mut out = vec![0.0; m * ks];
    ops.apply(&e_s, ks, &mut out, scratch, pool)?;
    let mut s_ss = vec![0.0; ks * ks];
    for (a, &gk) in small_keep.iter().enumerate() {
        s_ss[a * ks..(a + 1) * ks].copy_from_slice(&out[gk as usize * ks..(gk as usize + 1) * ks]);
    }
    let mut s_ls = vec![0.0; nl * ks];
    for (i, &gl) in large_keep.iter().enumerate() {
        let src = gl as usize * ks;
        s_ls[i * ks..(i + 1) * ks].copy_from_slice(&out[src..src + ks]);
    }
    Ok((s_ss, s_ls))
}

/// Computes `S_SS` (`k_s x k_s`) and `S_LS` (`n_l x k_s`) for `nl == 1 && k_s > 0` using a single
/// `ops.apply` call on indicator columns of `small_keep`.
pub fn compute_small_block_columns(
    ops: &Ops,
    small_keep: &[u32],
    large_keep: &[u32],
    off_l: usize,
    scratch: &mut Scratch,
    pool: &Pool,
) -> Result<(Vec<f64>, Vec<f64>), RfError> {
    let global_large: Vec<u32> = large_keep.iter().map(|&lk| off_l as u32 + lk).collect();
    compute_small_block_columns_direct(ops, small_keep, &global_large, scratch, pool)
}

/// Solves `f^+ rhs` (`n_l x w` row-major) into `out` (writing at `(off_l + large_keep[i]) * w + c`,
/// either overwriting or subtracting).
fn solve_sparse_chol_rows(
    f: &SparseChol,
    large_keep: &[u32],
    rhs_fn: impl Fn(usize, usize) -> f64 + Sync,
    out: &mut [f64],
    off_l: usize,
    w: usize,
    subtract: bool,
    pool: &Pool,
) {
    let nl = large_keep.len();
    if nl == 0 || w == 0 {
        return;
    }
    let groups: Vec<Range<usize>> = (0..w.div_ceil(SOLVE_COLS)).map(|c| c * SOLVE_COLS..((c + 1) * SOLVE_COLS).min(w)).collect();
    let solve_group = |cols: &Range<usize>| {
        let mut mat = Mat::<f64>::from_fn(nl, cols.len(), |i, j| rhs_fn(i, cols.start + j));
        f.solve(&mut mat);
        mat
    };
    let sols: Vec<Mat<f64>> = if groups.len() <= 1 || pool.threads() <= 1 {
        groups.iter().map(solve_group).collect()
    } else {
        pool.install(|| groups.par_iter().map(solve_group).collect())
    };
    for (cols, sol) in groups.iter().zip(&sols) {
        for (j, col) in cols.clone().enumerate() {
            let s = sol.col_as_slice(j);
            if subtract {
                for (&lk, &v) in large_keep.iter().zip(s) {
                    out[(off_l + lk as usize) * w + col] -= v;
                }
            } else {
                for (&lk, &v) in large_keep.iter().zip(s) {
                    out[(off_l + lk as usize) * w + col] = v;
                }
            }
        }
    }
}

/// Builds the exact Woodbury preconditioner for `nl == 1 && 0 < k_s <= 32` with `SparseChol`.
pub fn build_woodbury(
    small_keep: Vec<u32>,
    large_keep: Vec<u32>,
    g_l: usize,
    off_l: usize,
    s_ss: &[f64],
    s_ls: &[f64],
    f: &SparseChol,
    pool: &Pool,
) -> Result<CoupledPrecond, RfError> {
    build_woodbury_factor(small_keep, large_keep, g_l, off_l, s_ss, s_ls, BlockFactor::Sparse(f), pool)
}

/// Builds the exact Woodbury preconditioner for `nl == 1 && 0 < k_s <= 32` with `SparseChol` or `BandChol`.
pub(crate) fn build_woodbury_factor(
    small_keep: Vec<u32>,
    large_keep: Vec<u32>,
    g_l: usize,
    off_l: usize,
    s_ss: &[f64],
    s_ls: &[f64],
    f: BlockFactor<'_>,
    pool: &Pool,
) -> Result<CoupledPrecond, RfError> {
    let ks = small_keep.len();
    let nl = large_keep.len();
    // Compute Z = S_LL^+ S_LS (row-major nl x ks).
    let mut z = vec![0.0; nl * ks];
    if nl > 0 && ks > 0 {
        match f {
            BlockFactor::Sparse(sp) => {
                let groups: Vec<Range<usize>> = (0..ks.div_ceil(SOLVE_COLS)).map(|c| c * SOLVE_COLS..((c + 1) * SOLVE_COLS).min(ks)).collect();
                let solve_group = |cols: &Range<usize>| {
                    let mut mat = Mat::<f64>::from_fn(nl, cols.len(), |i, j| s_ls[i * ks + cols.start + j]);
                    sp.solve(&mut mat);
                    mat
                };
                let sols: Vec<Mat<f64>> = if groups.len() <= 1 || pool.threads() <= 1 {
                    groups.iter().map(solve_group).collect()
                } else {
                    pool.install(|| groups.par_iter().map(solve_group).collect())
                };
                for (cols, sol) in groups.iter().zip(&sols) {
                    for (j, col) in cols.clone().enumerate() {
                        let sc = sol.col_as_slice(j);
                        for i in 0..nl {
                            z[i * ks + col] = sc[i];
                        }
                    }
                }
            }
            BlockFactor::Band(bc) => {
                let id_keep: Vec<u32> = (0..nl as u32).collect();
                bc.solve_strided(&id_keep, s_ls, 0, ks, &mut z, 0, ks, ks, pool);
            }
        }
    }
    let prod = if nl > 0 && ks > 0 {
        let avx2 = ks == 10 && has_avx2_fma();
        sum_chunks(pool, nl, CHUNK, ks * ks, |range, acc| {
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // SAFETY: `ks == 10`, `range.end <= nl`, `s_ls.len() >= nl * 10`, `z.len() >= nl * 10`, `acc.len() >= 100`, AVX2+FMA verified.
                unsafe { woodbury_sls_t_z_k10_avx2(s_ls, &z, range, acc) };
                return;
            }
            for i in range {
                let ls_row = &s_ls[i * ks..(i + 1) * ks];
                let z_row = &z[i * ks..(i + 1) * ks];
                for a in 0..ks {
                    let lsa = ls_row[a];
                    for b in 0..ks {
                        acc[a * ks + b] += lsa * z_row[b];
                    }
                }
            }
        })
    } else {
        vec![0.0; ks * ks]
    };
    let mut c_mat = vec![0.0; ks * ks];
    for a in 0..ks {
        for b in a..ks {
            let v = 0.5 * ((s_ss[a * ks + b] - prod[a * ks + b]) + (s_ss[b * ks + a] - prod[b * ks + a]));
            c_mat[a * ks + b] = v;
            c_mat[b * ks + a] = v;
        }
        if c_mat[a * ks + a] <= 1e-13 * s_ss[a * ks + a] {
            c_mat[a * ks + a] = 0.0;
        }
    }
    let red = vec![false; ks];
    let c_inv = Dense::factor(&c_mat, ks, &red, pool)?;
    Ok(CoupledPrecond::Woodbury {
        small_keep,
        large_keep,
        g_l,
        off_l,
        z,
        c_inv,
    })
}

#[allow(clippy::too_many_arguments)]
fn apply_woodbury(
    m: usize,
    small_keep: &[u32],
    large_keep: &[u32],
    g_l: usize,
    off_l: usize,
    z_mat: &[f64],
    c_inv: &Dense,
    f: BlockFactor<'_>,
    r: &[f64],
    z_out: &mut [f64],
    w: usize,
    pool: &Pool,
) {
    let ks = small_keep.len();
    let nl = large_keep.len();
    if ks + nl < m {
        z_out[..m * w].fill(0.0);
    }
    // 1. u_L = S_LL^+ r_L
    match f {
        BlockFactor::Sparse(sp) => {
            solve_sparse_chol_rows(
                sp,
                large_keep,
                |i, col| r[(off_l + large_keep[i] as usize) * w + col],
                z_out,
                off_l,
                w,
                false,
                pool,
            );
        }
        BlockFactor::Band(bc) => {
            bc.solve_strided(large_keep, r, off_l, w, z_out, off_l, w, w, pool);
        }
    }
    if ks == 0 {
        return;
    }
    // 2. t_S = Z^T r_L
    let avx2_k10_w2 = ks == 10 && w == 2 && has_avx2_fma();
    let t_s = if nl > 0 {
        sum_chunks(pool, nl, CHUNK, ks * w, |range, acc| {
            #[cfg(target_arch = "x86_64")]
            if avx2_k10_w2 {
                // SAFETY: `ks == 10`, `w == 2`, bounds valid via `large_keep`, AVX2+FMA verified.
                unsafe { woodbury_zt_r_k10_w2_avx2(z_mat, r, large_keep, off_l, range, acc) };
                return;
            }
            if w == 1 {
                for i in range {
                    let rl = r[off_l + large_keep[i] as usize];
                    let zr = &z_mat[i * ks..(i + 1) * ks];
                    for a in 0..ks {
                        acc[a] += zr[a] * rl;
                    }
                }
            } else {
                for i in range {
                    let rl = &r[(off_l + large_keep[i] as usize) * w..];
                    let zr = &z_mat[i * ks..(i + 1) * ks];
                    for a in 0..ks {
                        let zv = zr[a];
                        for c in 0..w {
                            acc[a * w + c] += zv * rl[c];
                        }
                    }
                }
            }
        })
    } else {
        vec![0.0; ks * w]
    };
    // 3. y_S = r_S - t_S, z_S = C^+ y_S
    let mut ys_arr = [0.0f64; 256];
    let mut ys_vec = Vec::new();
    let y_s: &mut [f64] = if ks * w <= 256 {
        &mut ys_arr[..ks * w]
    } else {
        ys_vec.resize(ks * w, 0.0);
        &mut ys_vec
    };
    for (a, &gk) in small_keep.iter().enumerate() {
        let src = gk as usize * w;
        for c in 0..w {
            y_s[a * w + c] = r[src + c] - t_s[a * w + c];
        }
    }
    let mut zs_arr = [0.0f64; 256];
    let mut zs_vec = Vec::new();
    let z_s: &mut [f64] = if ks * w <= 256 {
        &mut zs_arr[..ks * w]
    } else {
        zs_vec.resize(ks * w, 0.0);
        &mut zs_vec
    };
    c_inv.apply(y_s, z_s, ks, w, pool);
    // 4. Write z_S and subtract Z * z_S from u_L
    for (a, &gk) in small_keep.iter().enumerate() {
        let dst = gk as usize * w;
        z_out[dst..dst + w].copy_from_slice(&z_s[a * w..(a + 1) * w]);
    }
    if nl == 0 {
        return;
    }
    let cr = coarse_chunk_rows(nl);
    let serial = nl <= 8192 || pool.threads() <= 1 || cr >= nl;
    let nchunks = if serial { 1 } else { nl.div_ceil(cr) };
    let mut bounds = [0usize; MAX_PAR_CHUNKS + 1];
    for ci in 1..nchunks {
        bounds[ci] = large_keep[ci * cr] as usize * w;
    }
    bounds[nchunks] = g_l * w;
    let z_l_slice = &mut z_out[off_l * w..(off_l + g_l) * w];
    let update_piece = |(ci, zp): (usize, &mut [f64])| {
        let i0 = ci * cr;
        let i1 = if ci + 1 == nchunks { nl } else { (i0 + cr).min(nl) };
        let base = bounds[ci];
        if w == 1 {
            for i in i0..i1 {
                let zr = &z_mat[i * ks..(i + 1) * ks];
                let mut sum = 0.0;
                for a in 0..ks {
                    sum += zr[a] * z_s[a];
                }
                zp[large_keep[i] as usize - base] -= sum;
            }
        } else if w == 2 {
            #[cfg(target_arch = "x86_64")]
            if avx2_k10_w2 {
                // SAFETY: `ks == 10`, `w == 2`, `i0..i1 <= nl`, `zp` covers `[base..]` for `large_keep[i0..i1]`.
                unsafe { woodbury_sub_z_zs_k10_w2_avx2(z_mat, z_s, large_keep, base, i0..i1, zp) };
                return;
            }
            for i in i0..i1 {
                let zr = &z_mat[i * ks..(i + 1) * ks];
                let dst = large_keep[i] as usize * 2 - base;
                let mut s0 = 0.0f64;
                let mut s1 = 0.0f64;
                for a in 0..ks {
                    let zv = zr[a];
                    s0 += zv * z_s[a * 2];
                    s1 += zv * z_s[a * 2 + 1];
                }
                zp[dst] -= s0;
                zp[dst + 1] -= s1;
            }
        } else {
            for i in i0..i1 {
                let zr = &z_mat[i * ks..(i + 1) * ks];
                let dst = large_keep[i] as usize * w - base;
                for a in 0..ks {
                    let zv = zr[a];
                    for c in 0..w {
                        zp[dst + c] -= zv * z_s[a * w + c];
                    }
                }
            }
        }
    };
    if nchunks == 1 {
        update_piece((0, z_l_slice));
    } else {
        let pieces = split_bounds(z_l_slice, &bounds[..nchunks + 1]);
        pool.install(|| pieces.into_par_iter().enumerate().for_each(update_piece));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn woodbury_sls_t_z_k10_avx2(s_ls: &[f64], z: &[f64], range: Range<usize>, acc: &mut [f64]) {
    use std::arch::x86_64::*;
    assert!(s_ls.len() >= range.end * 10 && z.len() >= range.end * 10 && acc.len() >= 100);
    let ls_p = s_ls.as_ptr();
    let z_p = z.as_ptr();
    let a_p = acc.as_mut_ptr();
    // SAFETY: bounds asserted above.
    unsafe {
        for i in range {
            let lr = ls_p.add(i * 10);
            let zr = z_p.add(i * 10);
            let z0 = _mm256_loadu_pd(zr);
            let z1 = _mm256_loadu_pd(zr.add(4));
            let z2 = _mm_loadu_pd(zr.add(8));
            for a in 0..10usize {
                let lv4 = _mm256_broadcast_sd(&*lr.add(a));
                let dst = a_p.add(a * 10);
                _mm256_storeu_pd(dst, _mm256_fmadd_pd(lv4, z0, _mm256_loadu_pd(dst)));
                _mm256_storeu_pd(dst.add(4), _mm256_fmadd_pd(lv4, z1, _mm256_loadu_pd(dst.add(4))));
                _mm_storeu_pd(dst.add(8), _mm_fmadd_pd(_mm256_castpd256_pd128(lv4), z2, _mm_loadu_pd(dst.add(8))));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn woodbury_zt_r_k10_w2_avx2(
    z_mat: &[f64],
    r: &[f64],
    large_keep: &[u32],
    off_l: usize,
    range: Range<usize>,
    acc: &mut [f64],
) {
    use std::arch::x86_64::*;
    assert!(z_mat.len() >= range.end * 10 && large_keep.len() >= range.end && acc.len() >= 20);
    let z_p = z_mat.as_ptr();
    let r_p = r.as_ptr();
    let lk_p = large_keep.as_ptr();
    // SAFETY: bounds asserted above; `large_keep[i]` within `[0..g_l)` verified by caller.
    unsafe {
        let mut a0_0 = _mm256_setzero_pd();
        let mut a0_1 = _mm256_setzero_pd();
        let mut a0_2 = _mm_setzero_pd();
        let mut a1_0 = _mm256_setzero_pd();
        let mut a1_1 = _mm256_setzero_pd();
        let mut a1_2 = _mm_setzero_pd();
        for i in range {
            let rl = r_p.add((off_l + *lk_p.add(i) as usize) * 2);
            let r0 = _mm256_broadcast_sd(&*rl);
            let r1 = _mm256_broadcast_sd(&*rl.add(1));
            let zr = z_p.add(i * 10);
            let z0 = _mm256_loadu_pd(zr);
            let z1 = _mm256_loadu_pd(zr.add(4));
            let z2 = _mm_loadu_pd(zr.add(8));
            a0_0 = _mm256_fmadd_pd(z0, r0, a0_0);
            a0_1 = _mm256_fmadd_pd(z1, r0, a0_1);
            a0_2 = _mm_fmadd_pd(z2, _mm256_castpd256_pd128(r0), a0_2);
            a1_0 = _mm256_fmadd_pd(z0, r1, a1_0);
            a1_1 = _mm256_fmadd_pd(z1, r1, a1_1);
            a1_2 = _mm_fmadd_pd(z2, _mm256_castpd256_pd128(r1), a1_2);
        }
        let mut c0 = [0.0f64; 10];
        let mut c1 = [0.0f64; 10];
        _mm256_storeu_pd(c0.as_mut_ptr(), a0_0);
        _mm256_storeu_pd(c0.as_mut_ptr().add(4), a0_1);
        _mm_storeu_pd(c0.as_mut_ptr().add(8), a0_2);
        _mm256_storeu_pd(c1.as_mut_ptr(), a1_0);
        _mm256_storeu_pd(c1.as_mut_ptr().add(4), a1_1);
        _mm_storeu_pd(c1.as_mut_ptr().add(8), a1_2);
        for a in 0..10usize {
            acc[a * 2] += c0[a];
            acc[a * 2 + 1] += c1[a];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
unsafe fn woodbury_sub_z_zs_k10_w2_avx2(
    z_mat: &[f64],
    z_s: &[f64],
    large_keep: &[u32],
    base: usize,
    range: Range<usize>,
    zp: &mut [f64],
) {
    use std::arch::x86_64::*;
    assert!(z_mat.len() >= range.end * 10 && z_s.len() >= 20 && large_keep.len() >= range.end);
    let z_p = z_mat.as_ptr();
    let lk_p = large_keep.as_ptr();
    let zp_p = zp.as_mut_ptr();
    let mut zs0 = [0.0f64; 10];
    let mut zs1 = [0.0f64; 10];
    for a in 0..10usize {
        zs0[a] = z_s[a * 2];
        zs1[a] = z_s[a * 2 + 1];
    }
    // SAFETY: bounds verified above and `large_keep[i] * 2 - base` covers `[0..zp.len())`.
    unsafe {
        let s0_0 = _mm256_loadu_pd(zs0.as_ptr());
        let s0_1 = _mm256_loadu_pd(zs0.as_ptr().add(4));
        let s0_2 = _mm_loadu_pd(zs0.as_ptr().add(8));
        let s1_0 = _mm256_loadu_pd(zs1.as_ptr());
        let s1_1 = _mm256_loadu_pd(zs1.as_ptr().add(4));
        let s1_2 = _mm_loadu_pd(zs1.as_ptr().add(8));
        for i in range {
            let zr = z_p.add(i * 10);
            let z0 = _mm256_loadu_pd(zr);
            let z1 = _mm256_loadu_pd(zr.add(4));
            let z2 = _mm_loadu_pd(zr.add(8));
            let d0 = _mm256_fmadd_pd(z1, s0_1, _mm256_mul_pd(z0, s0_0));
            let d1 = _mm256_fmadd_pd(z1, s1_1, _mm256_mul_pd(z0, s1_0));
            let h = _mm256_add_pd(_mm256_unpacklo_pd(d0, d1), _mm256_unpackhi_pd(d0, d1));
            let h128 = _mm_add_pd(_mm256_castpd256_pd128(h), _mm256_extractf128_pd::<1>(h));
            let t0 = _mm_mul_pd(z2, s0_2);
            let t1 = _mm_mul_pd(z2, s1_2);
            let t128 = _mm_add_pd(_mm_unpacklo_pd(t0, t1), _mm_unpackhi_pd(t0, t1));
            let sum = _mm_add_pd(h128, t128);
            let dst = zp_p.add((*lk_p.add(i) as usize) * 2 - base);
            _mm_storeu_pd(dst, _mm_sub_pd(_mm_loadu_pd(dst), sum));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sbgs1(
    m: usize,
    ms: usize,
    pre_small: &Dense,
    bp_large: &BlockPrecond,
    inv_diag_l: &[f64],
    small_keep: &[u32],
    large_keep: &[u32],
    off_l: usize,
    s_ls: &[f64],
    r: &[f64],
    z_out: &mut [f64],
    w: usize,
    pool: &Pool,
) {
    let ks = small_keep.len();
    let nl = large_keep.len();
    if ks + nl < m {
        z_out[..m * w].fill(0.0);
    }
    // Forward 1: z_S = M_S^+ r_S
    pre_small.apply(r, z_out, ms, w, pool);
    if nl == 0 {
        return;
    }
    let mut zs_arr = [0.0f64; 256];
    let mut zs_vec = Vec::new();
    let z_s: &mut [f64] = if ks * w <= 256 {
        &mut zs_arr[..ks * w]
    } else {
        zs_vec.resize(ks * w, 0.0);
        &mut zs_vec
    };
    for (a, &gk) in small_keep.iter().enumerate() {
        let src = gk as usize * w;
        z_s[a * w..(a + 1) * w].copy_from_slice(&z_out[src..src + w]);
    }
    // Forward 2: rhs_L = r_L - S_LS * z_S
    let cr = coarse_chunk_rows(nl);
    let mut rhs_l = vec![0.0; nl * w];
    let fill_rhs = |(ci, rc): (usize, &mut [f64])| {
        let i0 = ci * cr;
        if w == 1 {
            for (k, o) in rc.iter_mut().enumerate() {
                let i = i0 + k;
                let mut sum = r[off_l + large_keep[i] as usize];
                if ks > 0 {
                    let row = &s_ls[i * ks..(i + 1) * ks];
                    for a in 0..ks {
                        sum -= row[a] * z_s[a];
                    }
                }
                *o = sum;
            }
        } else {
            for (k, o) in rc.chunks_exact_mut(w).enumerate() {
                let i = i0 + k;
                let src = (off_l + large_keep[i] as usize) * w;
                o.copy_from_slice(&r[src..src + w]);
                if ks > 0 {
                    let row = &s_ls[i * ks..(i + 1) * ks];
                    for a in 0..ks {
                        let sv = row[a];
                        for c in 0..w {
                            o[c] -= sv * z_s[a * w + c];
                        }
                    }
                }
            }
        }
    };
    if nl <= 8192 || pool.threads() <= 1 || cr >= nl {
        fill_rhs((0, &mut rhs_l));
    } else {
        pool.install(|| rhs_l.par_chunks_mut(cr * w).enumerate().for_each(fill_rhs));
    }
    // Solve Large ONCE.
    match bp_large {
        BlockPrecond::ApproxChol { f, .. } => {
            solve_approx_rows(f, nl, &rhs_l, large_keep, off_l, z_out, w, false, pool);
        }
        BlockPrecond::SparseChol { f, .. } => {
            solve_sparse_chol_rows(f, large_keep, |i, col| rhs_l[i * w + col], z_out, off_l, w, false, pool);
        }
        BlockPrecond::BandChol { f, .. } => {
            let id_keep: Vec<u32> = (0..nl as u32).collect();
            let mut z_tmp = vec![0.0; nl * w];
            f.solve_strided(&id_keep, &rhs_l, 0, w, &mut z_tmp, 0, w, w, pool);
            for (i, &lk) in large_keep.iter().enumerate() {
                let dst = (off_l + lk as usize) * w;
                z_out[dst..dst + w].copy_from_slice(&z_tmp[i * w..(i + 1) * w]);
            }
        }
        BlockPrecond::Jacobi => {
            for (i, &lk) in large_keep.iter().enumerate() {
                let iv = inv_diag_l[lk as usize];
                let dst = (off_l + lk as usize) * w;
                for c in 0..w {
                    z_out[dst + c] = iv * rhs_l[i * w + c];
                }
            }
        }
    }
    if ks == 0 {
        return;
    }
    // Backward: corr_S = M_S^+ (S_LS^T z_L), z_S -= corr_S
    let t_s = sum_chunks(pool, nl, CHUNK, ks * w, |range, acc| {
        if w == 1 {
            for i in range {
                let zv = z_out[off_l + large_keep[i] as usize];
                let row = &s_ls[i * ks..(i + 1) * ks];
                for a in 0..ks {
                    acc[a] += row[a] * zv;
                }
            }
        } else {
            for i in range {
                let zv = &z_out[(off_l + large_keep[i] as usize) * w..];
                let row = &s_ls[i * ks..(i + 1) * ks];
                for a in 0..ks {
                    let sv = row[a];
                    for c in 0..w {
                        acc[a * w + c] += sv * zv[c];
                    }
                }
            }
        }
    });
    let mut tmp_s = vec![0.0; ms * w];
    for (a, &gk) in small_keep.iter().enumerate() {
        let dst = gk as usize * w;
        tmp_s[dst..dst + w].copy_from_slice(&t_s[a * w..(a + 1) * w]);
    }
    let mut corr_s = vec![0.0; ms * w];
    pre_small.apply(&tmp_s, &mut corr_s, ms, w, pool);
    for &gk in small_keep {
        let dst = gk as usize * w;
        for c in 0..w {
            z_out[dst + c] -= corr_s[dst + c];
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_approx_rows(
    f: &ApproxChol,
    nl: usize,
    rhs: &[f64],
    local_keep: &[u32],
    off: usize,
    z_out: &mut [f64],
    w: usize,
    subtract: bool,
    pool: &Pool,
) {
    if nl == 0 || w == 0 {
        return;
    }
    if w == 1 {
        let work = f.solve_into_pooled(rhs);
        if subtract {
            for (&lk, &v) in local_keep.iter().zip(&work[..nl]) {
                z_out[off + lk as usize] -= v;
            }
        } else {
            for (&lk, &v) in local_keep.iter().zip(&work[..nl]) {
                z_out[off + lk as usize] = v;
            }
        }
        f.push_buf(work);
        return;
    }
    let solve_col = |c: usize| -> Vec<f64> {
        let mut col = f.pop_buf(nl);
        for (i, dst) in col.iter_mut().enumerate() {
            *dst = rhs[i * w + c];
        }
        let work = f.solve_into_pooled(&col);
        f.push_buf(col);
        work
    };
    let sols: Vec<Vec<f64>> = if pool.threads() <= 1 {
        (0..w).map(solve_col).collect()
    } else {
        pool.install(|| (0..w).into_par_iter().map(solve_col).collect())
    };
    for (c, work) in sols.into_iter().enumerate() {
        if subtract {
            for (&lk, &v) in local_keep.iter().zip(&work[..nl]) {
                z_out[(off + lk as usize) * w + c] -= v;
            }
        } else {
            for (&lk, &v) in local_keep.iter().zip(&work[..nl]) {
                z_out[(off + lk as usize) * w + c] = v;
            }
        }
        f.push_buf(work);
    }
}

fn solve_stage_into(
    stage: &SbgsStage,
    pre: &Precond,
    rhs: &[f64],
    z_out: &mut [f64],
    w: usize,
    subtract: bool,
    pool: &Pool,
) {
    let n = stage.global_rows.len();
    if n == 0 || w == 0 {
        return;
    }
    match &stage.kind {
        StageKind::Small { m_small, keep } => {
            let mut tmp_r = vec![0.0; m_small * w];
            for (i, &gk) in keep.iter().enumerate() {
                let dst = gk as usize * w;
                tmp_r[dst..dst + w].copy_from_slice(&rhs[i * w..(i + 1) * w]);
            }
            let mut tmp_z = vec![0.0; m_small * w];
            if let Some(d) = &pre.small {
                d.apply(&tmp_r, &mut tmp_z, *m_small, w, pool);
            } else {
                for &gk in keep {
                    let g = gk as usize;
                    let iv = pre.inv_diag[g];
                    for c in 0..w {
                        tmp_z[g * w + c] = iv * tmp_r[g * w + c];
                    }
                }
            }
            for (i, &gk) in keep.iter().enumerate() {
                let src = gk as usize * w;
                let dst = stage.global_rows[i] as usize * w;
                if subtract {
                    for c in 0..w {
                        z_out[dst + c] -= tmp_z[src + c];
                    }
                } else {
                    z_out[dst..dst + w].copy_from_slice(&tmp_z[src..src + w]);
                }
            }
        }
        StageKind::Large { large_idx } => match &pre.large[*large_idx] {
            BlockPrecond::SparseChol { f, .. } => {
                // Convert `global_rows` to off=0 directly by passing `global_rows` as keep.
                solve_sparse_chol_rows(
                    f,
                    &stage.global_rows,
                    |i, col| rhs[i * w + col],
                    z_out,
                    0,
                    w,
                    subtract,
                    pool,
                );
            }
            BlockPrecond::BandChol { f, .. } => {
                let n_gr = stage.global_rows.len();
                let id_keep: Vec<u32> = (0..n_gr as u32).collect();
                let mut z_tmp = vec![0.0; n_gr * w];
                f.solve_strided(&id_keep, rhs, 0, w, &mut z_tmp, 0, w, w, pool);
                for (i, &gr) in stage.global_rows.iter().enumerate() {
                    let dst = gr as usize * w;
                    if subtract {
                        for c in 0..w {
                            z_out[dst + c] -= z_tmp[i * w + c];
                        }
                    } else {
                        z_out[dst..dst + w].copy_from_slice(&z_tmp[i * w..(i + 1) * w]);
                    }
                }
            }
            BlockPrecond::ApproxChol { f, .. } => {
                solve_approx_rows(f, n, rhs, &stage.global_rows, 0, z_out, w, subtract, pool);
            }
            BlockPrecond::Jacobi => {
                for (i, &gr) in stage.global_rows.iter().enumerate() {
                    let g = gr as usize;
                    let iv = pre.inv_diag[g];
                    let dst = g * w;
                    if subtract {
                        for c in 0..w {
                            z_out[dst + c] -= iv * rhs[i * w + c];
                        }
                    } else {
                        for c in 0..w {
                            z_out[dst + c] = iv * rhs[i * w + c];
                        }
                    }
                }
            }
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_sbgs_multi(m: usize, total_kept: usize, stages: &[SbgsStage], pre: &Precond, r: &[f64], z_out: &mut [f64], w: usize, pool: &Pool) {
    if total_kept < m {
        z_out[..m * w].fill(0.0);
    }
    if stages.is_empty() {
        return;
    }
    // Forward sweep: s = 0..stages.len()
    for s in 0..stages.len() {
        let stg = &stages[s];
        let rhs = if s == 0 {
            let n = stg.global_rows.len();
            let mut buf = vec![0.0; n * w];
            for (i, &gr) in stg.global_rows.iter().enumerate() {
                let src = gr as usize * w;
                buf[i * w..(i + 1) * w].copy_from_slice(&r[src..src + w]);
            }
            buf
        } else {
            stg.cross_lo.build_rhs_sub(&stg.global_rows, r, z_out, w, pool)
        };
        solve_stage_into(stg, pre, &rhs, z_out, w, false, pool);
    }
    // Backward sweep: s = (stages.len() - 2)..=0 (heaviest last stage skipped!).
    for s in (0..stages.len().saturating_sub(1)).rev() {
        let stg = &stages[s];
        let corr_rhs = stg.cross_hi.build_mul(z_out, w, pool);
        solve_stage_into(stg, pre, &corr_rhs, z_out, w, true, pool);
    }
}

/// Extracts diagonal Laplacian block `S_{bb}` from `csr` over rows `row_range` (`lo..hi` in `csr`),
/// clamping off-diagonals `<= 0.0` and setting diagonal `= sum(-off_diags)`.
pub fn extract_block_laplacian(csr: &Csr, row_range: Range<usize>) -> Csr {
    let lo = row_range.start;
    let hi = row_range.end;
    let nb = hi - lo;
    let mut ptr = Vec::with_capacity(nb + 1);
    ptr.push(0u32);
    let mut col = Vec::new();
    let mut val = Vec::new();
    for r in lo..hi {
        let me = (r - lo) as u32;
        let a0 = csr.ptr[r] as usize;
        let a1 = csr.ptr[r + 1] as usize;
        let mut neg_sum = 0.0f64;
        for e in a0..a1 {
            let c = csr.col[e] as usize;
            if c >= lo && c < hi && c != r {
                let v = csr.val[e];
                if v < 0.0 {
                    neg_sum -= v;
                }
            }
        }
        let mut placed_diag = false;
        for e in a0..a1 {
            let c = csr.col[e] as usize;
            if c < lo || c >= hi {
                continue;
            }
            let lc = (c - lo) as u32;
            if lc == me {
                continue;
            }
            let v = csr.val[e];
            if v < 0.0 {
                if !placed_diag && lc > me {
                    col.push(me);
                    val.push(neg_sum);
                    placed_diag = true;
                }
                col.push(lc);
                val.push(v);
            }
        }
        if !placed_diag {
            col.push(me);
            val.push(neg_sum);
        }
        ptr.push(col.len() as u32);
    }
    Csr { n: nb, ptr, col, val }
}

/// Builds `BlockPrecond`s (factored in parallel), [`CoupledPrecond::SbgsMulti`], and optional
/// [`ExplicitOp::JointCsr`] from an assembled joint `Csr` over `keep`.
#[allow(clippy::type_complexity)]
pub fn build_multi_sbgs(
    st: &Structure,
    csr: Csr,
    keep: Vec<u32>,
    cfg: &SolverConfig,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(Vec<BlockPrecond>, CoupledPrecond, Option<ExplicitOp>), RfError> {
    let t = Instant::now();
    let nk = keep.len();
    let sk = keep.partition_point(|&k| (k as usize) < st.m_small);
    let ns = st.blocks.iter().filter(|b| b.small).count();
    let nl = st.nb - ns;

    let mut block_ranges: Vec<(usize, Range<usize>)> = Vec::with_capacity(nl);
    let mut pos = sk;
    for b in 0..nl {
        let blk = &st.blocks[ns + b];
        let end_g = (blk.off + blk.g) as u32;
        let next = pos + keep[pos..].partition_point(|&k| k < end_g);
        block_ranges.push((b, pos..next));
        pos = next;
    }

    // Factor all large blocks in parallel using serial sub-pools (deterministic, no nested rayon).
    let factor_one = |(b, range): &(usize, Range<usize>)| -> Result<BlockPrecond, RfError> {
        let blk = &st.blocks[ns + *b];
        let local_keep: Vec<u32> = keep[range.clone()].iter().map(|&k| k - blk.off as u32).collect();
        let s_bb = extract_block_laplacian(&csr, range.clone());
        let nnz_i = s_bb.val.len() as u64;
        if cfg.sparse_chol {
            let ser = Pool::serial();
            if let AnalyzeResult::Ok(mut f, vals) = SparseChol::analyze_last_budget(
                &s_bb,
                0,
                crate::solve::MAX_JOINT_LEN,
                |len_lb, flops_lb| (len_lb as u64) <= 4 * nnz_i && flops_lb <= 2.0e8,
                &ser,
            ) {
                if f.factor(&vals, &ser)? {
                    let row_nnz = s_bb.ptr.windows(2).map(|w| w[1] - w[0]).collect();
                    let rebuild = 2.5e-8 * nnz_i as f64 + 3.5e-11 * f.flops() + 3.0e-9 * f.len_val() as f64;
                    return Ok(BlockPrecond::SparseChol { keep: local_keep, f: Box::new(f), rebuild, row_nnz });
                }
            }
        }
        match ApproxChol::factor(&s_bb) {
            Ok(f) => {
                let rebuild = 2.5e-8 * nnz_i as f64 + 7.0e-8 * nnz_i as f64;
                Ok(BlockPrecond::ApproxChol { keep: local_keep, f: Box::new(f), rebuild })
            }
            Err(_) => Ok(BlockPrecond::Jacobi),
        }
    };

    let pre_large: Vec<BlockPrecond> = if block_ranges.len() <= 1 || pool.threads() <= 1 {
        block_ranges.iter().map(factor_one).collect::<Result<Vec<_>, _>>()?
    } else {
        pool.install(|| block_ranges.par_iter().map(factor_one).collect::<Result<Vec<_>, _>>())?
    };

    // Build ordered stages: Small first (when m_small > 0 and sk > 0), then Large by ascending solve cost.
    let mut large_order: Vec<(usize, usize)> = (0..nl)
        .filter(|&b| !block_ranges[b].1.is_empty())
        .map(|b| {
            let cost = match &pre_large[b] {
                BlockPrecond::Jacobi => 0,
                BlockPrecond::ApproxChol { f, .. } => f.nnz(),
                BlockPrecond::SparseChol { f, .. } => f.len_val(),
                BlockPrecond::BandChol { f, .. } => f.len_val(),
            };
            (cost, b)
        })
        .collect();
    large_order.sort_by_key(|&(c, b)| (c, b));

    let mut stages_meta: Vec<(StageKind, Range<usize>, Vec<u32>)> = Vec::with_capacity(1 + large_order.len());
    if st.m_small > 0 && sk > 0 {
        let small_keep = keep[..sk].to_vec();
        stages_meta.push((
            StageKind::Small { m_small: st.m_small, keep: small_keep.clone() },
            0..sk,
            small_keep,
        ));
    }
    for (_, b) in &large_order {
        let range = block_ranges[*b].1.clone();
        let global_rows = keep[range.clone()].to_vec();
        stages_meta.push((StageKind::Large { large_idx: *b }, range, global_rows));
    }

    let nstages = stages_meta.len();
    let mut coord_stage = vec![u16::MAX; nk];
    for (s, (_, range, _)) in stages_meta.iter().enumerate() {
        coord_stage[range.clone()].fill(s as u16);
    }

    let mut stages = Vec::with_capacity(nstages);
    for (s, (kind, range, global_rows)) in stages_meta.into_iter().enumerate() {
        let ns_rows = range.len();
        let mut lo_ptr = Vec::with_capacity(ns_rows + 1);
        let mut hi_ptr = Vec::with_capacity(ns_rows + 1);
        lo_ptr.push(0u32);
        hi_ptr.push(0u32);
        let mut lo_col = Vec::new();
        let mut lo_val = Vec::new();
        let mut hi_col = Vec::new();
        let mut hi_val = Vec::new();
        for r in range {
            for e in csr.ptr[r] as usize..csr.ptr[r + 1] as usize {
                let c = csr.col[e] as usize;
                let stg_c = coord_stage[c] as usize;
                if stg_c < s {
                    lo_col.push(keep[c]);
                    lo_val.push(csr.val[e]);
                } else if stg_c > s {
                    hi_col.push(keep[c]);
                    hi_val.push(csr.val[e]);
                }
            }
            lo_ptr.push(lo_col.len() as u32);
            hi_ptr.push(hi_col.len() as u32);
        }
        stages.push(SbgsStage {
            kind,
            global_rows,
            cross_lo: CrossCsr { n: ns_rows, ptr: lo_ptr, gcol: lo_col, val: lo_val },
            cross_hi: CrossCsr { n: ns_rows, ptr: hi_ptr, gcol: hi_col, val: hi_val },
        });
    }

    let csr_nnz = csr.val.len();
    let explicit_op = if csr_nnz <= 3 * st.ncells {
        Some(ExplicitOp::from_joint_csr(st.m, keep, csr))
    } else {
        None
    };

    if ctx.verbose >= 2 {
        let names: Vec<String> = pre_large.iter().enumerate().map(|(i, b)| format!("{i}:{}", b.name())).collect();
        ctx.log(&format!(
            "fixreg: sbgs-multi: m={} nnz={} blocks=[{}] explicit_op={} in {:.4}s",
            nk,
            csr_nnz,
            names.join(" "),
            explicit_op.is_some(),
            t.elapsed().as_secs_f64()
        ));
    }

    Ok((pre_large, CoupledPrecond::SbgsMulti { total_kept: nk, stages }, explicit_op))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::absorber::{Absorber, SolveOpts};
    use crate::par::with_pool;
    use crate::session::Term;
    use crate::solve::{FeSolver, SolverConfig};

    fn make_3fe_panel() -> (Vec<Term>, Vec<f64>) {
        // 40 indiv (FE1), 6 years (small), 20 firms (large): connected + mildly imbalanced.
        let n = 200;
        let (mut g1, mut g2, mut g3) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut x = Vec::with_capacity(n);
        for i in 0..40u32 {
            for t in 0..5u32 {
                g1.push(i);
                g2.push((i + t) % 6);
                g3.push(((i * 3 + t * 7) % 20) as u32);
                x.push(((i * 5 + t * 11) % 13) as f64 - 6.0);
            }
        }
        let terms = vec![
            Term { factors: vec![0], codes: g1.into(), g: 40, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: g2.into(), g: 6, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: g3.into(), g: 20, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        (terms, x)
    }

    fn make_4fe_panel() -> (Vec<Term>, Vec<f64>) {
        let n = 1200;
        let (mut g1, mut g2, mut g3, mut g4) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut x = Vec::with_capacity(n);
        for i in 0..150u32 {
            for t in 0..8u32 {
                g1.push(i);
                g2.push((i + t) % 5);
                g3.push(((i * 3 + t * 7) % 40) as u32);
                g4.push(((i * 5 + t * 2) % 24) as u32);
                x.push(((i * 7 + t * 13) % 17) as f64 - 8.0);
            }
        }
        let terms = vec![
            Term { factors: vec![0], codes: g1.into(), g: 150, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: g2.into(), g: 5, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: g3.into(), g: 40, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![3], codes: g4.into(), g: 24, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        (terms, x)
    }

    #[test]
    fn explicit_op_block1_and_woodbury_match_ops_and_determinism() {
        let (terms, _) = make_3fe_panel();
        let n = terms[0].codes.len();
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let mut fe = FeSolver::new(
                    &terms,
                    None,
                    n,
                    SolverConfig { small_limit: 8, ..SolverConfig::default() },
                    pool,
                    &ctx,
                )
                .unwrap();
                let st = fe.structure();
                assert_eq!(st.m_small, 6);
                let ns = 1;
                let blk = &st.blocks[ns];
                let ws = crate::operator::weight_state(st, None, pool).unwrap();
                let ops = Ops { st, ws: &ws };
                let small_keep: Vec<u32> = (0..6).filter(|&i| !ws.redundant[i]).map(|i| i as u32).collect();
                let large_keep: Vec<u32> = (0..blk.g).filter(|&g| !ws.redundant[blk.off + g]).map(|g| g as u32).collect();
                let large_is_id = large_keep.len() == blk.g && large_keep.iter().enumerate().all(|(i, &k)| k as usize == i);
                let agg = ops.seg_agg(ns, pool).unwrap();
                let cs = st.cell_segments_cached(pool).unwrap();
                let row_nnz = ops.block_row_nnz(ns, &agg, cs, pool).unwrap();
                let s_ll = ops.assemble_block(ns, &agg, cs, &row_nnz, &large_keep, pool).unwrap();
                let sp = SparseChol::try_factor(&s_ll, pool).unwrap().unwrap();
                let mut scratch = Scratch::default();
                let (s_ss, s_ls) = compute_small_block_columns(&ops, &small_keep, &large_keep, blk.off, &mut scratch, pool).unwrap();
                let wb = build_woodbury(small_keep.clone(), large_keep.clone(), blk.g, blk.off, &s_ss, &s_ls, &sp, pool).unwrap();
                let exp = ExplicitOp::Block1 {
                    small_keep,
                    large_keep,
                    large_is_id,
                    g_l: blk.g,
                    off_l: blk.off,
                    s_ss,
                    s_ls,
                    s_ll,
                };

                let w = 2;
                let p: Vec<f64> = (0..st.m * w).map(|i| ((i * 7) % 19) as f64 - 9.0).collect();
                let mut q_ops = vec![0.0; st.m * w];
                let mut q_exp = vec![0.0; st.m * w];
                ops.apply(&p, w, &mut q_ops, &mut scratch, pool).unwrap();
                exp.apply(st.m, &p, &mut q_exp, w, pool);
                for i in 0..st.m * w {
                    assert!((q_ops[i] - q_exp[i]).abs() < 1e-11, "explicit Block1 mismatch at {i}: {} vs {}", q_ops[i], q_exp[i]);
                }

                // Symmetry of Woodbury M^-1: x^T M^-1 y == y^T M^-1 x, PSD: x^T M^-1 x >= 0.
                let inv_diag = crate::precond::jacobi::inverse_diagonal(&ws.diag, &ws.redundant);
                let pre = Precond {
                    small: None,
                    inv_diag,
                    large: vec![BlockPrecond::SparseChol {
                        keep: vec![],
                        f: Box::new(sp),
                        rebuild: 0.0,
                        row_nnz: vec![],
                    }],
                    joint: None,
                    coupled: None,
                    explicit_op: None,
                    eisenstat: None,
                };
                let rhs: Vec<f64> = (0..st.m * w).map(|i| ((i * 11) % 23) as f64 - 11.0).collect();
                let mut mx = vec![0.0; st.m * w];
                let mut my = vec![0.0; st.m * w];
                wb.apply(st, &pre, &p, &mut mx, w, pool);
                wb.apply(st, &pre, &rhs, &mut my, w, pool);
                for c in 0..w {
                    let xmy: f64 = (0..st.m).map(|r| p[r * w + c] * my[r * w + c]).sum();
                    let ymx: f64 = (0..st.m).map(|r| rhs[r * w + c] * mx[r * w + c]).sum();
                    let xmx: f64 = (0..st.m).map(|r| p[r * w + c] * mx[r * w + c]).sum();
                    assert!((xmy - ymx).abs() < 1e-11, "Woodbury symmetry col {c}: {xmy} vs {ymx}");
                    assert!(xmx >= -1e-12, "Woodbury PSD col {c}: {xmx}");
                }
                // Check exactness on range(S): S * M^-1 * (S p) == S p.
                let mut z_s = vec![0.0; st.m * w];
                let mut sz = vec![0.0; st.m * w];
                wb.apply(st, &pre, &q_exp, &mut z_s, w, pool);
                exp.apply(st.m, &z_s, &mut sz, w, pool);
                for i in 0..st.m * w {
                    assert!((sz[i] - q_exp[i]).abs() < 1e-10, "Woodbury exactness at {i}: {} vs {}", sz[i], q_exp[i]);
                }

                let mut bits = Vec::new();
                bits.extend(q_exp.iter().map(|v| v.to_bits()));
                bits.extend(mx.iter().map(|v| v.to_bits()));
                let mut z_dummy = vec![1.0; n];
                fe.residualize(&mut z_dummy, 1, &SolveOpts { tol: 1e-8, maxiter: 500, want_coefs: false }, None, pool, &ctx)
                    .unwrap();
                results.push(bits);
            })
            .unwrap();
        }
        assert_eq!(results[0], results[1], "Woodbury + Block1 must be bit-identical across threads");
    }

    #[test]
    fn explicit_joint_and_sbgs_multi_symmetry_psd_and_determinism() {
        let (terms, _) = make_4fe_panel();
        let n = terms[0].codes.len();
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            let ctx = Ctx::quiet(threads);
            with_pool(threads, |pool| {
                let st = crate::structure::build(&terms, n, 6, pool).unwrap();
                assert_eq!(st.m_small, 5);
                let ws = crate::operator::weight_state(&st, None, pool).unwrap();
                let ops = Ops { st: &st, ws: &ws };
                let keep: Vec<u32> = (0..st.m).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let agg = ops.joint_seg_agg(pool).unwrap();
                let jc = ops.joint_cells(pool).unwrap();
                let (row_nnz, _, _) = ops.joint_row_nnz(&agg, &jc, pool);
                let csr = ops.assemble_joint(&agg, &jc, &row_nnz, &keep, pool).unwrap();
                let s_ss = ops.assemble_small(pool).unwrap();
                let d_small = Dense::factor(&s_ss, st.m_small, &ws.redundant[..st.m_small], pool).unwrap();
                let cfg = SolverConfig::default();
                let (large, sbgs, exp_opt) = build_multi_sbgs(&st, csr, keep, &cfg, pool, &ctx).unwrap();
                let exp = exp_opt.expect("explicit JointCsr");

                let w = 2;
                let p: Vec<f64> = (0..st.m * w).map(|i| ((i * 7 + 3) % 19) as f64 - 9.0).collect();
                let q_src: Vec<f64> = (0..st.m * w).map(|i| ((i * 13 + 5) % 23) as f64 - 11.0).collect();
                let mut scratch = Scratch::default();
                let mut q_ops = vec![0.0; st.m * w];
                let mut q_exp = vec![0.0; st.m * w];
                ops.apply(&p, w, &mut q_ops, &mut scratch, pool).unwrap();
                exp.apply(st.m, &p, &mut q_exp, w, pool);
                for i in 0..st.m * w {
                    assert!((q_ops[i] - q_exp[i]).abs() < 1e-11, "JointCsr mismatch at {i}: {} vs {}", q_ops[i], q_exp[i]);
                }

                let inv_diag = crate::precond::jacobi::inverse_diagonal(&ws.diag, &ws.redundant);
                let pre = Precond {
                    small: Some(d_small),
                    inv_diag,
                    large,
                    joint: None,
                    coupled: None,
                    explicit_op: None,
                    eisenstat: None,
                };
                let mut mx = vec![0.0; st.m * w];
                let mut my = vec![0.0; st.m * w];
                sbgs.apply(&st, &pre, &p, &mut mx, w, pool);
                sbgs.apply(&st, &pre, &q_src, &mut my, w, pool);
                for c in 0..w {
                    let xmy: f64 = (0..st.m).map(|r| p[r * w + c] * my[r * w + c]).sum();
                    let ymx: f64 = (0..st.m).map(|r| q_src[r * w + c] * mx[r * w + c]).sum();
                    let xmx: f64 = (0..st.m).map(|r| p[r * w + c] * mx[r * w + c]).sum();
                    assert!((xmy - ymx).abs() < 1e-11, "SbgsMulti symmetry col {c}: {xmy} vs {ymx}");
                    assert!(xmx >= -1e-12, "SbgsMulti PSD col {c}: {xmx}");
                }
                assert!(mx.len() > 0);
                let mut bits = Vec::new();
                bits.extend(q_exp.iter().map(|v| v.to_bits()));
                bits.extend(mx.iter().map(|v| v.to_bits()));
                results.push(bits);
            })
            .unwrap();
        }
        assert_eq!(results[0], results[1], "SbgsMulti + JointCsr must be bit-identical across threads");
    }

    #[test]
    fn compute_small_block_columns_direct_matches_apply_and_determinism() {
        let (terms, _) = make_4fe_panel();
        let n = terms[0].codes.len();
        let w: Vec<f64> = (0..n).map(|i| 0.5 + ((i * 7) % 13) as f64 * 0.1).collect();
        let mut results = Vec::new();
        for threads in [1usize, 4] {
            with_pool(threads, |pool| {
                let st = crate::structure::build(&terms, n, 6, pool).unwrap();
                let ws = crate::operator::weight_state(&st, Some(w.clone()), pool).unwrap();
                let ops = Ops { st: &st, ws: &ws };
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let large_keep: Vec<u32> = (st.m_small..st.m).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let mut scratch = Scratch::default();
                let (s_ss_dir, s_ls_dir) = compute_small_block_columns_direct(&ops, &small_keep, &large_keep, &mut scratch, pool).unwrap();

                // Slow oracle via ops.apply on e_s:
                let ks = small_keep.len();
                let mut e_s = vec![0.0; st.m * ks];
                for (a, &gk) in small_keep.iter().enumerate() {
                    e_s[gk as usize * ks + a] = 1.0;
                }
                let mut out = vec![0.0; st.m * ks];
                ops.apply(&e_s, ks, &mut out, &mut scratch, pool).unwrap();
                for (a, &gk) in small_keep.iter().enumerate() {
                    for b in 0..ks {
                        let got = s_ss_dir[a * ks + b];
                        let want = out[gk as usize * ks + b];
                        assert!((got - want).abs() < 1e-12, "S_SS direct mismatch ({a},{b}): {got} vs {want}");
                    }
                }
                for (i, &gl) in large_keep.iter().enumerate() {
                    for a in 0..ks {
                        let got = s_ls_dir[i * ks + a];
                        let want = out[gl as usize * ks + a];
                        assert!((got - want).abs() < 1e-12, "S_LS direct mismatch ({i},{a}): {got} vs {want}");
                    }
                }
                let mut bits = Vec::new();
                bits.extend(s_ss_dir.iter().map(|v| v.to_bits()));
                bits.extend(s_ls_dir.iter().map(|v| v.to_bits()));
                results.push(bits);
            })
            .unwrap();
        }
        assert_eq!(results[0], results[1], "compute_small_block_columns_direct must be bit-identical across threads");
    }

    #[test]
    fn compute_small_block_columns_direct_uniform_h_single_firm_and_determinism() {
        // 4FE panel mixing:
        // - multi-cell balanced FE1 segments with uniform weight `h = 3.0` (`l_unif_sub`)
        // - single-firm FE1 segments hitting one large level (`same_l` skip)
        // - heterogeneous-weight FE1 segments
        let g1_n = 60usize;
        let (mut c1, mut c2, mut c3, mut c4, mut w) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for i in 0..g1_n {
            for t in 0..6usize {
                c1.push(i as u32);
                c2.push(((i + t) % 4) as u32);
                // First 20 FE1 segments stay in a single level of term 2 AND term 3 (`same_l`).
                let (l3, l4, wi) = if i < 20 {
                    (i % 18, i % 12, 3.0)
                } else if i < 40 {
                    // Uniform weight h = 3.0, distinct large levels -> `l_unif_sub` fast path.
                    ((i * 3 + t * 5) % 18, (i * 5 + t * 2) % 12, 3.0)
                } else {
                    // Mixed weights.
                    ((i * 7 + t * 3) % 18, (i * 2 + t * 11) % 12, 1.0 + ((t + i) % 5) as f64)
                };
                c3.push(l3 as u32);
                c4.push(l4 as u32);
                w.push(wi);
            }
        }
        let n = c1.len();
        let terms = vec![
            Term { factors: vec![0], codes: c1.into(), g: g1_n, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![1], codes: c2.into(), g: 4, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![2], codes: c3.into(), g: 18, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
            Term { factors: vec![3], codes: c4.into(), g: 12, intercept: true, slopes: vec![], slope_vars: vec![], save: false },
        ];
        let mut results = Vec::new();
        for threads in [1usize, 4usize] {
            with_pool(threads, |pool| {
                let st = crate::structure::build(&terms, n, 6, pool).unwrap();
                let ws = crate::operator::weight_state(&st, Some(w.clone()), pool).unwrap();
                let ops = Ops { st: &st, ws: &ws };
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let large_keep: Vec<u32> = (st.m_small..st.m).filter(|&k| !ws.redundant[k]).map(|k| k as u32).collect();
                let mut scratch = Scratch::default();
                let (s_ss_dir, s_ls_dir) = compute_small_block_columns_direct(&ops, &small_keep, &large_keep, &mut scratch, pool).unwrap();

                let ks = small_keep.len();
                let mut e_s = vec![0.0; st.m * ks];
                for (a, &gk) in small_keep.iter().enumerate() {
                    e_s[gk as usize * ks + a] = 1.0;
                }
                let mut out = vec![0.0; st.m * ks];
                ops.apply(&e_s, ks, &mut out, &mut scratch, pool).unwrap();
                for (a, &gk) in small_keep.iter().enumerate() {
                    for b in 0..ks {
                        let got = s_ss_dir[a * ks + b];
                        let want = out[gk as usize * ks + b];
                        assert!((got - want).abs() < 1e-12, "S_SS uniform/same_l mismatch ({a},{b}): {got} vs {want}");
                    }
                }
                for (i, &gl) in large_keep.iter().enumerate() {
                    for a in 0..ks {
                        let got = s_ls_dir[i * ks + a];
                        let want = out[gl as usize * ks + a];
                        assert!((got - want).abs() < 1e-12, "S_LS uniform/same_l mismatch ({i},{a}): {got} vs {want}");
                    }
                }
                let mut bits = Vec::new();
                bits.extend(s_ss_dir.iter().map(|v| v.to_bits()));
                bits.extend(s_ls_dir.iter().map(|v| v.to_bits()));
                results.push(bits);
            })
            .unwrap();
        }
        assert_eq!(results[0], results[1], "compute_small_block_columns_direct must stay bit-identical across threads");
    }
}
