//! Heterogeneous slopes `fe#c.x`, `fe##c.x`, `fe##c.(x z)` (plan Phase 7).
//!
//! [`SlopeSolver`] implements [`Absorber`] whenever some absorb term has slopes or no intercept.
//! It follows plan D5 on an observation-level structure: rows are sorted by the eliminated term
//! E (FE1 = [`fe1_index`]; without an intercept-only term, the term with the most levels) and
//! every row is its own "cell". Level g of a term with design row h_i = (1?, x_i...) of width b owns
//! b consecutive reduced coordinates.
//!
//! - **Slope variables** enter in the bases of [`crate::level_basis`], which rounding does not spoil.
//! - **Elimination.** E is eliminated exactly per level with a generalized inverse M_g^+ of
//!   M_g = sum_{i in g} w_i h_i h_i'. reghdfe convention: with an intercept, the centered slope block
//!   is inverted by a symmetric sweep that drops pivots <= [`LEVEL_TOL`]*sum w x^2, so a level whose
//!   slope has no within variation gets slope 0 and intercept = mean.
//! - **Reduced operator** (per segment g of E): u_i = sum_q h_{q,i}'P[q, g_q(i)],
//!   t = M_g^+ sum_i w_i h_{E,i} u_i', z_i = w_i (u_i - h_{E,i}'t), Y[q, g_q(i)] += h_{q,i} z_i'.
//!   The right-hand side is the same kernel with u_i := v_i; the residualization pass replaces
//!   v_i by d_i - h_{E,i}'t with d_i = v_i - u_i(x) and t the projection coefficients of d (alpha_E).
//! - **Preconditioner.** The exact dense factor of the small blocks (jointly <= `small_limit`
//!   coordinates, and only while the deterministic cost model of [`small_cost`] finds the dense
//!   factor cheap next to a few matvecs), per-level b x b block Jacobi on the large blocks,
//!   escalated once (the `cg` probe) to an exact sparse Cholesky of a large block when its
//!   assembly work sum_s d_s^2*b^2 and its nonzeros fit the [`SolverConfig`] budgets. approx-chol is
//!   never used here.
//! - **Kernels.** Row kernels work on column groups of compile-time width W <= [`MAX_W`]
//!   (`[f64; W]` rows: no per-row heap buffers or dynamic-length loops). Every row stores the
//!   first reduced coordinate of its level in each block (`coord`), so a row touches P and Y
//!   with one load/add per design slot. The level permutations of the large blocks (needed only
//!   by escalation and by the n x W scratch path) are built on first use.
//!
//! FeCoefs layout: p = m + G_E*b_E rows, `[x (m x R); alpha_E (G_E*b_E x R)]` (level-major, slots
//! intercept then slopes). Deterministic for any thread count: fixed task partitions, task-order
//! combines and level pulls, as the intercept-only solver; every cost-model decision depends on
//! the data only, never on the thread count.

use std::ops::Range;
use std::sync::OnceLock;
use std::time::Instant;

use faer::Mat;
use rayon::prelude::*;

use crate::absorber::{Absorber, FeCoefs, SolveInfo, SolveOpts, fe1_index};
use crate::api::Ctx;
use crate::cg::{self, CgSystem};
use crate::error::RfError;
use crate::level_basis::{InBases, LevelBasis, in_level_bases, to_raw};
use crate::operator::{BandBlockRaw, Csr, REDUNDANT};
#[cfg(target_arch = "x86_64")]
use crate::par::{loadu_pd256, storeu_pd256};
use crate::par::{self, CHUNK, Pool, alloc_uninit, alloc_vec, assume_init, has_avx2_fma, has_avx512, sum_chunks};
use crate::precond::band_chol::BandBorderChol;
use crate::precond::coupled::{self, BlockFactor, CoupledPrecond, ExplicitOp};
use crate::precond::dense::Dense;
use crate::precond::sparse_chol::SparseChol;
use crate::precond::{SOLVE_COLS, solve_tasks};
use crate::rng::SplitMix64;
use crate::session::Term;
use crate::solve::{SolverConfig, log_phase};
use crate::structure::{obs_groups, scatter_by_code, split_bounds};

/// Relative pivot tolerance of the per-level generalized inverses of the eliminated term.
pub const LEVEL_TOL: f64 = 1e-12;
/// Relative pivot tolerance of the block-Jacobi inverses (as the dense factor's grounding).
const JACOBI_TOL: f64 = 1e-10;
/// Added to the unit diagonal of factored blocks for [`SlopeSolver::ridged`].
const RIDGE: f64 = 1e-7;
/// Multiple of the tolerance up to which the fixed effects may still explain something of the residuals.
const LEFT_TOL: f64 = 3.0;
/// The same as a share of the size of the columns, for rounding errors: in the diagonal of S and in the
/// preconditioner.
const LEFT_ROUNDING: [f64; 2] = [1e-13, 1e-12];
/// Share of the residuals that may be left if it does not get less.
const LEFT_ENOUGH: f64 = 1e-10;
/// An error if more is left at the end: shares of the residuals and of the columns.
const LEFT_MOST: [f64; 2] = [1e-7, 1e-11];
/// Share of the residuals that rounding errors may have changed at the end. As these are random, they change an
/// estimate by about this share of its standard error.
const LOST_MOST: f64 = 3e-6;
/// A step is not taken if its rounding errors are a larger share than this of what it takes from the residuals. Its
/// rows then have next to no correct digits.
const FEW_DIGITS: f64 = 1e-4;
/// Rounds of solving for what is left by cross products.
const ROUNDS: usize = 3;
/// Iterations on the rows without progress after which only rounding errors may be left. With `m` coefficients in
/// exact arithmetic, all of them take no more than `m`.
const STALL: usize = 200;
/// Multiple of [`LEFT_MOST`] that is accepted then. It changes the estimates much less than its size: the regressors are
/// orthogonal to it, up to an error of the same kind.
const STALLED: f64 = 30.0;
/// Iterations on the rows after which what is left is looked at again if it was too much.
const CHECK_EVERY: usize = 20;
/// Widest column group of the row kernels; wider blocks run in groups of [`WIDE_GROUP`].
pub const MAX_W: usize = 12;
const WIDE_GROUP: usize = 8;

// Cost model of the small-block choice: single-thread seconds on the reference machine (Ryzen 9
// 9950X), fitted on the fixest benchmark panels. Independent of the thread count (plan D3).
/// Matvec cost per row and per (design slot + column).
const C_ROW: f64 = 1e-9;
/// Dense small-block assembly cost per unit of sum_s d_s^2 + n*b_s^2 (d_s: small coordinates of
/// segment s, b_s: small design slots per row).
const C_SMALL_ASM: f64 = 1e-9;
/// Dense factorization cost per multiply-add.
const C_FLOP: f64 = 1.2e-11;
/// The small set is factored densely while its cost is at most max(SMALL_FLOOR, SMALL_ITERS x
/// matvec): cheap in absolute terms, or cheaper than the few iterations exactness can save.
const SMALL_FLOOR: f64 = 1e-3;
const SMALL_ITERS: f64 = 8.0;

/// Column groups of an r-column block: one group up to [`MAX_W`] columns, else groups of
/// [`WIDE_GROUP`].
fn col_groups(r: usize) -> Vec<Range<usize>> {
    if r <= MAX_W { vec![0..r] } else { (0..r).step_by(WIDE_GROUP).map(|j| j..(j + WIDE_GROUP).min(r)).collect() }
}

/// Width of the widest column group of an r-column block.
pub fn group_width(r: usize) -> usize {
    if r <= MAX_W { r } else { WIDE_GROUP }
}

#[inline(always)]
fn at<const W: usize>(v: &[f64], c: usize) -> &[f64; W] {
    v[c..c + W].try_into().expect("W-wide slice")
}

#[inline(always)]
fn at_mut<const W: usize>(v: &mut [f64], c: usize) -> &mut [f64; W] {
    (&mut v[c..c + W]).try_into().expect("W-wide slice")
}

/// Generalized inverse of the symmetric PSD k x k row-major `a`, in place, by the symmetric sweep.
/// Pivot p is dropped (row and column p of the result are 0) unless its Schur complement given
/// the earlier kept pivots exceeds `tol*refd[p]`.
pub fn sweep_ginv(a: &mut [f64], k: usize, refd: &[f64], tol: f64) {
    for p in 0..k {
        let d = a[p * k + p];
        if !(d > tol * refd[p] && d > 0.0 && d.is_finite()) {
            for j in 0..k {
                a[p * k + j] = 0.0;
                a[j * k + p] = 0.0;
            }
            continue;
        }
        let inv = 1.0 / d;
        for j in 0..k {
            a[p * k + j] *= inv;
        }
        for i in 0..k {
            if i == p {
                continue;
            }
            let c = a[i * k + p];
            if c == 0.0 {
                continue;
            }
            for j in 0..k {
                a[i * k + j] -= c * a[p * k + j];
            }
            a[i * k + p] = -c * inv;
        }
        a[p * k + p] = inv;
    }
}

/// Design row (1?, x...) of a term.
#[inline]
fn design(icpt: bool, x: &[f64], out: &mut [f64]) {
    if icpt {
        out[0] = 1.0;
        out[1..].copy_from_slice(x);
    } else {
        out.copy_from_slice(x);
    }
}

/// One non-eliminated term.
#[derive(Clone, Debug)]
pub struct SBlock {
    /// Session term index.
    pub term: usize,
    /// Levels.
    pub g: usize,
    pub icpt: bool,
    /// Number of slopes.
    pub ns: usize,
    /// Coordinates per level (intercept + slopes).
    pub b: usize,
    /// First design slot of this block within a row of [`SlopeStructure::sc`]/`sv` (slots
    /// s0..s0+b: intercept, then slopes).
    pub s0: usize,
    /// Offset of level 0 in the reduced coordinate vector.
    pub off: usize,
    pub small: bool,
}

/// Level-sorted row lists of the large blocks and the E level of every row (built on first use:
/// escalation, diagonal blocks too large for accumulators, and the n x W scratch path).
pub struct LevelIndex {
    /// Level of E of every row.
    pub row_seg: Vec<u32>,
    /// Per large block: rows sorted by (level, row), and offsets per level (g + 1 entries).
    pub perm: Vec<Vec<u32>>,
    pub perm_off: Vec<Vec<u32>>,
}

pub struct SlopeStructure {
    pub n: usize,
    /// Kept-observation index of each row.
    pub pi: Vec<u32>,
    /// Session index of the eliminated term E, its levels, intercept and slope count, width.
    pub e: usize,
    pub ge: usize,
    pub e_icpt: bool,
    pub e_ns: usize,
    pub be: usize,
    /// Row offsets per level of E (ge + 1 entries).
    pub seg_off: Vec<u32>,
    /// Number of blocks.
    pub nb: usize,
    /// Design slots per row: every block of width b owns b consecutive slots (intercept, then
    /// slopes), small blocks first. Slot j of row i has reduced coordinate `sc[i*k + j]`
    /// (level coordinate off + g*b plus the slot within the level) and value `sv[i*k + j]` (1
    /// for intercepts). The small blocks own the first `nslots_small` slots.
    pub k: usize,
    pub sc: Vec<u32>,
    pub sv: Vec<f64>,
    pub nslots_small: usize,
    /// Slope values of E per row (n x e_ns).
    pub he: Vec<f64>,
    /// Small blocks first, then large ones, each in term order.
    pub blocks: Vec<SBlock>,
    pub nsmall: usize,
    /// Reduced dimension sum g*b and the small coordinates `0..m_small`.
    pub m: usize,
    pub m_small: usize,
    /// Rows of the longest segment of E.
    pub max_seg: usize,
    /// Fixed partition of the segments into parts of >~ [`CHUNK`] rows (boundaries).
    pub parts: Vec<u32>,
    /// Largest reduced vector (bytes, one column group) scattered entirely through accumulators.
    pub acc_bytes_max: usize,
    index: OnceLock<LevelIndex>,
}

impl SlopeStructure {
    #[inline]
    fn rows(&self, s: usize) -> Range<usize> {
        self.seg_off[s] as usize..self.seg_off[s + 1] as usize
    }

    #[inline]
    fn he_raw(&self, i: usize) -> &[f64] {
        &self.he[i * self.e_ns..(i + 1) * self.e_ns]
    }

    /// Slope values of block `blk` in row i.
    #[inline]
    fn hq_raw(&self, i: usize, blk: &SBlock) -> &[f64] {
        let base = i * self.k + blk.s0 + usize::from(blk.icpt);
        &self.sv[base..base + blk.ns]
    }

    /// First reduced coordinate (off + g*b) of row i's level in block q.
    #[inline]
    fn coord(&self, i: usize, q: usize) -> usize {
        self.sc[i * self.k + self.blocks[q].s0] as usize
    }

    /// Level of row i in block q.
    #[inline]
    pub fn code(&self, i: usize, q: usize) -> usize {
        let blk = &self.blocks[q];
        (self.coord(i, q) - blk.off) / blk.b
    }

    pub fn has_large(&self) -> bool {
        self.nsmall < self.nb
    }

    /// Groups the parts so that `ntasks x acc_len <= 2^22` (segment boundaries).
    fn tasks(&self, acc_len: usize) -> Vec<u32> {
        let np = self.parts.len() - 1;
        let per = if acc_len == 0 { 1 } else { (np * acc_len).div_ceil(1 << 22).max(1) };
        let mut t: Vec<u32> = (0..np).step_by(per).map(|k| self.parts[k]).collect();
        t.push(self.parts[np]);
        t
    }

    /// `k` tasks of nearly equal row counts (segment boundaries).
    fn even_tasks(&self, k: usize) -> Vec<u32> {
        let k = k.clamp(1, self.ge.max(1));
        let mut t = vec![0u32];
        for j in 1..k {
            let target = (self.n * j / k) as u32;
            let s = self.seg_off[..self.ge].partition_point(|&c| c < target) as u32;
            if s > *t.last().expect("nonempty") {
                t.push(s);
            }
        }
        t.push(self.ge as u32);
        t
    }

    /// Whether every block is scattered through per-task accumulators for `r` columns.
    fn accumulates_all(&self, r: usize) -> bool {
        !self.has_large() || self.m * group_width(r) * 8 <= self.acc_bytes_max
    }

    /// Whether the diagonal blocks of large block `q` are accumulated in row order.
    fn diag_in_row_order(&self, q: usize) -> bool {
        let blk = &self.blocks[q];
        blk.g * blk.b * blk.b * 8 <= self.acc_bytes_max
    }

    /// Row boundaries of the parts (times `scale`).
    fn part_rows(&self, scale: usize) -> Vec<usize> {
        self.parts.iter().map(|&s| self.seg_off[s as usize] as usize * scale).collect()
    }

    /// The level index, built on first use.
    pub fn index(&self, pool: &Pool) -> Result<&LevelIndex, RfError> {
        if let Some(ix) = self.index.get() {
            return Ok(ix);
        }
        let ix = build_index(self, pool)?;
        Ok(self.index.get_or_init(|| ix))
    }

    /// The level index; callers have built it with [`SlopeStructure::index`].
    fn built_index(&self) -> &LevelIndex {
        self.index.get().expect("level index built before use")
    }
}

/// Row offsets per level when `codes` is non-decreasing (rows already in level order), else
/// `None`.
pub(crate) fn sorted_offsets(codes: &[u32], g: usize, pool: &Pool) -> Result<Option<Vec<u32>>, RfError> {
    let n = codes.len();
    if pool.threads() <= 1 || n <= CHUNK {
        if codes.last().is_some_and(|&c| c as usize >= g) {
            return Ok(None);
        }
        let mut off = alloc_vec(g + 1, n as u32)?;
        if n > 0 {
            let mut prev = codes[0];
            let mut next = 0usize;
            while next <= prev as usize {
                off[next] = 0;
                next += 1;
            }
            for (i, &c) in codes.iter().enumerate().skip(1) {
                if c < prev {
                    return Ok(None);
                }
                if c != prev {
                    let cu = c as usize;
                    while next <= cu {
                        off[next] = i as u32;
                        next += 1;
                    }
                    prev = c;
                }
            }
        }
        return Ok(Some(off));
    }
    // Per chunk: sortedness (including the step into the next chunk) and level changes.
    let pieces: Vec<Option<Vec<u32>>> = pool.install(|| {
        (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| {
                let lo = c * CHUNK;
                let hi = (lo + CHUNK + 1).min(n);
                let mut starts = Vec::new();
                if lo == 0 {
                    starts.push(0);
                }
                for i in lo.max(1)..hi {
                    if codes[i] < codes[i - 1] {
                        return None;
                    }
                    if codes[i] != codes[i - 1] && i < lo + CHUNK {
                        starts.push(i as u32);
                    }
                }
                Some(starts)
            })
            .collect()
    });
    if pieces.iter().any(Option::is_none) || codes.last().is_some_and(|&c| c as usize >= g) {
        return Ok(None);
    }
    let mut off = alloc_vec(g + 1, n as u32)?;
    let mut next = 0usize;
    for &i in pieces.iter().flatten().flatten() {
        let c = codes[i as usize] as usize;
        while next <= c {
            off[next] = i;
            next += 1;
        }
    }
    Ok(Some(off))
}

/// Dense-factor cost of a small set with `ms` coordinates and `bs` design slots per row:
/// assembly sum_s min(rows_s*bs, ms)^2 + n*bs^2 plus the factorization.
fn small_cost(seg_off: &[u32], ms: usize, bs: usize) -> f64 {
    let n = *seg_off.last().expect("nonempty") as u64;
    let work: u64 = seg_off.windows(2).map(|w| (u64::from(w[1] - w[0]) * bs as u64).min(ms as u64).pow(2)).sum::<u64>() + n * (bs * bs) as u64;
    C_SMALL_ASM * work as f64 + C_FLOP * (ms as f64).powi(3) / 3.0
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_sc_sv_nb2_k2(
    i0: usize,
    identity: bool,
    pi: &[u32],
    c0_arr: &[u32],
    c1_arr: &[u32],
    x1_arr: &[f64],
    off0: usize,
    off1: usize,
    scc: &mut [std::mem::MaybeUninit<u32>],
    svc: &mut [std::mem::MaybeUninit<f64>],
) {
    assert!(scc.len() == svc.len() && scc.len().is_multiple_of(2));
    let nr = scc.len() / 2;
    if nr == 0 {
        return;
    }
    let lim = c0_arr.len().min(c1_arr.len()).min(x1_arr.len());
    let sc_p = scc.as_mut_ptr().cast::<u32>();
    let sv_p = svc.as_mut_ptr().cast::<f64>();
    let c0_p = c0_arr.as_ptr();
    let c1_p = c1_arr.as_ptr();
    let x1_p = x1_arr.as_ptr();
    if identity {
        assert!(i0 + nr <= lim);
        // SAFETY: `i0 + nr <= c0_arr, c1_arr, x1_arr` and `scc/svc` cover `nr * 2` elements.
        unsafe {
            for j in 0..nr {
                let o = i0 + j;
                let s_off = j * 2;
                *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
                *sc_p.add(s_off + 1) = (off1 + *c1_p.add(o) as usize) as u32;
                *sv_p.add(s_off) = 1.0;
                *sv_p.add(s_off + 1) = *x1_p.add(o);
            }
        }
        return;
    }
    assert!(i0 + nr <= pi.len());
    let mut in_bounds = true;
    for &o in &pi[i0..i0 + nr] {
        in_bounds &= (o as usize) < lim;
    }
    assert!(in_bounds);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 support and bounds for `pi`, `c0_arr`, `c1_arr`, `x1_arr`, `scc`, `svc` are checked above.
        unsafe { fill_sc_sv_nb2_k2_perm_avx2(nr, pi.as_ptr().add(i0), c0_p, c1_p, x1_p, off0, off1, sc_p, sv_p) };
        return;
    }
    // SAFETY: all `pi[i0..i0+nr] < lim` and `scc/svc` cover `nr * 2` elements.
    unsafe {
        let pi_p = pi.as_ptr().add(i0);
        for j in 0..nr {
            let o = *pi_p.add(j) as usize;
            let s_off = j * 2;
            *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
            *sc_p.add(s_off + 1) = (off1 + *c1_p.add(o) as usize) as u32;
            *sv_p.add(s_off) = 1.0;
            *sv_p.add(s_off + 1) = *x1_p.add(o);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_sc_sv_nb2_k2_perm_avx2(
    nr: usize,
    pi_p: *const u32,
    c0_p: *const u32,
    c1_p: *const u32,
    x1_p: *const f64,
    off0: usize,
    off1: usize,
    sc_p: *mut u32,
    sv_p: *mut f64,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller verified all `pi_p[0..nr]` are within bounds and `sc_p`/`sv_p` cover `nr * 2` slots.
    unsafe {
        for j in 0..nr {
            if j + 16 < nr {
                let o_pf = *pi_p.add(j + 16) as usize;
                _mm_prefetch::<_MM_HINT_T0>(c0_p.add(o_pf).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(c1_p.add(o_pf).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(x1_p.add(o_pf).cast::<i8>());
            }
            let o = *pi_p.add(j) as usize;
            let s_off = j * 2;
            *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
            *sc_p.add(s_off + 1) = (off1 + *c1_p.add(o) as usize) as u32;
            *sv_p.add(s_off) = 1.0;
            *sv_p.add(s_off + 1) = *x1_p.add(o);
        }
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn fill_sc_sv_nb2_k3(
    i0: usize,
    identity: bool,
    pi: &[u32],
    c0_arr: &[u32],
    c1_arr: &[u32],
    x1_arr: &[f64],
    off0: usize,
    off1: usize,
    scc: &mut [std::mem::MaybeUninit<u32>],
    svc: &mut [std::mem::MaybeUninit<f64>],
) {
    assert!(scc.len() == svc.len() && scc.len().is_multiple_of(3));
    let nr = scc.len() / 3;
    if nr == 0 {
        return;
    }
    let lim = c0_arr.len().min(c1_arr.len()).min(x1_arr.len());
    let sc_p = scc.as_mut_ptr().cast::<u32>();
    let sv_p = svc.as_mut_ptr().cast::<f64>();
    let c0_p = c0_arr.as_ptr();
    let c1_p = c1_arr.as_ptr();
    let x1_p = x1_arr.as_ptr();
    if identity {
        assert!(i0 + nr <= lim);
        // SAFETY: `i0 + nr <= c0_arr, c1_arr, x1_arr` and `scc/svc` cover `nr * 3` elements.
        unsafe {
            let mut j = 0usize;
            while j < nr {
                let o = i0 + j;
                let s_off = j * 3;
                *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
                let c1 = (off1 + *c1_p.add(o) as usize * 2) as u32;
                *sc_p.add(s_off + 1) = c1;
                *sc_p.add(s_off + 2) = c1 + 1;
                *sv_p.add(s_off) = 1.0;
                *sv_p.add(s_off + 1) = 1.0;
                *sv_p.add(s_off + 2) = *x1_p.add(o);
                j += 1;
            }
        }
        return;
    }
    assert!(i0 + nr <= pi.len());
    let mut in_bounds = true;
    for &o in &pi[i0..i0 + nr] {
        in_bounds &= (o as usize) < lim;
    }
    assert!(in_bounds);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: `has_avx2_fma()` verified AVX2 support and bounds for `pi`, `c0_arr`, `c1_arr`, `x1_arr`, `scc`, `svc` are checked above.
        unsafe { fill_sc_sv_nb2_k3_perm_avx2(nr, pi.as_ptr().add(i0), c0_p, c1_p, x1_p, off0, off1, sc_p, sv_p) };
        return;
    }
    // SAFETY: all `pi[i0..i0+nr] < lim` and `scc/svc` cover `nr * 3` elements.
    unsafe {
        let pi_p = pi.as_ptr().add(i0);
        for j in 0..nr {
            let o = *pi_p.add(j) as usize;
            let s_off = j * 3;
            *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
            let c1 = (off1 + *c1_p.add(o) as usize * 2) as u32;
            *sc_p.add(s_off + 1) = c1;
            *sc_p.add(s_off + 2) = c1 + 1;
            *sv_p.add(s_off) = 1.0;
            *sv_p.add(s_off + 1) = 1.0;
            *sv_p.add(s_off + 2) = *x1_p.add(o);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn fill_sc_sv_nb2_k3_perm_avx2(
    nr: usize,
    pi_p: *const u32,
    c0_p: *const u32,
    c1_p: *const u32,
    x1_p: *const f64,
    off0: usize,
    off1: usize,
    sc_p: *mut u32,
    sv_p: *mut f64,
) {
    use std::arch::x86_64::*;
    // SAFETY: caller verified all `pi_p[0..nr]` are within bounds and `sc_p`/`sv_p` cover `nr * 3` slots.
    unsafe {
        for j in 0..nr {
            if j + 16 < nr {
                let o_pf = *pi_p.add(j + 16) as usize;
                _mm_prefetch::<_MM_HINT_T0>(c0_p.add(o_pf).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(c1_p.add(o_pf).cast::<i8>());
                _mm_prefetch::<_MM_HINT_T0>(x1_p.add(o_pf).cast::<i8>());
            }
            let o = *pi_p.add(j) as usize;
            let s_off = j * 3;
            *sc_p.add(s_off) = (off0 + *c0_p.add(o) as usize) as u32;
            let c1 = (off1 + *c1_p.add(o) as usize * 2) as u32;
            *sc_p.add(s_off + 1) = c1;
            *sc_p.add(s_off + 2) = c1 + 1;
            *sv_p.add(s_off) = 1.0;
            *sv_p.add(s_off + 1) = 1.0;
            *sv_p.add(s_off + 2) = *x1_p.add(o);
        }
    }
}

/// Builds the observation-level structure.
pub fn build_structure(terms: &[Term], n: usize, small_limit: usize, pool: &Pool) -> Result<SlopeStructure, RfError> {
    if terms.is_empty() {
        return Err(RfError::Internal("slopes: no absorb terms".into()));
    }
    if terms.iter().any(|t| !t.intercept && t.slopes.is_empty()) {
        return Err(RfError::InvalidInput("absorb term without intercept or slopes".into()));
    }
    if terms.iter().any(|t| t.codes.len() != n || t.slopes.iter().any(|x| x.len() != n)) {
        return Err(RfError::InvalidInput("term length differs from the kept sample".into()));
    }
    let e = fe1_index(terms).unwrap_or_else(|| {
        let mut best = 0;
        for (q, t) in terms.iter().enumerate() {
            if t.g > terms[best].g {
                best = q;
            }
        }
        best
    });
    let te = &terms[e];
    let ge = te.g;
    let (e_icpt, e_ns) = (te.intercept, te.slopes.len());
    let be = usize::from(e_icpt) + e_ns;

    // Rows sorted by (level of E, observation): the identity when the data are already sorted.
    let (seg_off, pi, identity) = match sorted_offsets(&te.codes, ge, pool)? {
        Some(off) => {
            let pi: Vec<u32> = if pool.threads() <= 1 || n <= CHUNK {
                (0..n as u32).collect()
            } else {
                pool.install(|| (0..n as u32).into_par_iter().collect())
            };
            (off, pi, true)
        }
        None => {
            // Stable counting sort: ids ascend within each level.
            let (seg_off, pi) = scatter_by_code(&te.codes, ge, pool)?;
            (seg_off, pi, false)
        }
    };
    let parts = obs_groups(&seg_off);

    // Blocks: small (ascending coordinates while the total stays <= small_limit and the dense
    // factor stays cheap, see `small_cost`) first.
    let others: Vec<usize> = (0..terms.len()).filter(|&q| q != e).collect();
    let width = |q: usize| usize::from(terms[q].intercept) + terms[q].slopes.len();
    let slots = be + others.iter().map(|&q| width(q)).sum::<usize>();
    let matvec = C_ROW * n as f64 * (slots + 2) as f64;
    let mut by_size = others.clone();
    by_size.sort_by_key(|&q| (terms[q].g * width(q), q));
    let mut small_set = vec![false; terms.len()];
    let (mut total, mut bs) = (0usize, 0usize);
    for &q in &by_size {
        let c = terms[q].g * width(q);
        if total + c > small_limit || small_cost(&seg_off, total + c, bs + width(q)) > SMALL_FLOOR.max(SMALL_ITERS * matvec) {
            break;
        }
        total += c;
        bs += width(q);
        small_set[q] = true;
    }
    let mut order: Vec<usize> = others.iter().copied().filter(|&q| small_set[q]).collect();
    let nsmall = order.len();
    order.extend(others.iter().copied().filter(|&q| !small_set[q]));
    let mut blocks = Vec::with_capacity(order.len());
    let (mut off, mut s0) = (0usize, 0usize);
    for &q in &order {
        let t = &terms[q];
        let b = width(q);
        blocks.push(SBlock { term: q, g: t.g, icpt: t.intercept, ns: t.slopes.len(), b, s0, off, small: small_set[q] });
        off += t.g * b;
        s0 += b;
    }
    let m = off;
    if m > u32::MAX as usize {
        return Err(RfError::InvalidInput("too many fixed-effect coefficients".into()));
    }
    let m_small: usize = blocks[..nsmall].iter().map(|b| b.g * b.b).sum();
    let nb = blocks.len();
    let k = s0;
    let nslots_small = blocks[..nsmall].iter().map(|b| b.b).sum();

    // Slot coordinates and values, and E's slopes, in row order.
    let mut sc = alloc_uninit::<u32>(n * k)?;
    let mut sv = alloc_uninit::<f64>(n * k)?;
    let mut he = alloc_uninit::<f64>(n * e_ns)?;
    let obs = |i: usize| if identity { i } else { pi[i] as usize };
    let nb2_k3 = nb == 2
        && k == 3
        && blocks[0].b == 1
        && blocks[0].icpt
        && blocks[0].s0 == 0
        && blocks[1].b == 2
        && blocks[1].icpt
        && blocks[1].s0 == 1
        && terms[blocks[1].term].slopes.len() == 1;
    let nb2_k2 = nb == 2
        && k == 2
        && blocks[0].b == 1
        && blocks[0].icpt
        && blocks[0].s0 == 0
        && blocks[1].b == 1
        && !blocks[1].icpt
        && blocks[1].s0 == 1
        && terms[blocks[1].term].slopes.len() == 1;
    let nb2_k3_data = if nb2_k3 {
        Some((
            &terms[blocks[0].term].codes[..],
            &terms[blocks[1].term].codes[..],
            &terms[blocks[1].term].slopes[0][..],
            blocks[0].off,
            blocks[1].off,
        ))
    } else {
        None
    };
    let nb2_k2_data = if nb2_k2 {
        Some((
            &terms[blocks[0].term].codes[..],
            &terms[blocks[1].term].codes[..],
            &terms[blocks[1].term].slopes[0][..],
            blocks[0].off,
            blocks[1].off,
        ))
    } else {
        None
    };
    let fill_sc_sv = |i0: usize, scc: &mut [std::mem::MaybeUninit<u32>], svc: &mut [std::mem::MaybeUninit<f64>]| {
        if let Some((c0_arr, c1_arr, x1_arr, off0, off1)) = nb2_k3_data {
            fill_sc_sv_nb2_k3(i0, identity, &pi, c0_arr, c1_arr, x1_arr, off0, off1, scc, svc);
            return;
        }
        if let Some((c0_arr, c1_arr, x1_arr, off0, off1)) = nb2_k2_data {
            fill_sc_sv_nb2_k2(i0, identity, &pi, c0_arr, c1_arr, x1_arr, off0, off1, scc, svc);
            return;
        }
        for (j, (sr, vr)) in scc.chunks_exact_mut(k).zip(svc.chunks_exact_mut(k)).enumerate() {
            let o = obs(i0 + j);
            for blk in &blocks {
                let tb = &terms[blk.term];
                let c0 = (blk.off + tb.codes[o] as usize * blk.b) as u32;
                for d in 0..blk.b {
                    sr[blk.s0 + d].write(c0 + d as u32);
                }
                if blk.icpt {
                    vr[blk.s0].write(1.0);
                }
                let first = blk.s0 + usize::from(blk.icpt);
                for (s, x) in tb.slopes.iter().enumerate() {
                    vr[first + s].write(x[o]);
                }
            }
        }
    };
    let fill_he = |i0: usize, hc: &mut [std::mem::MaybeUninit<f64>]| {
        for (j, hr) in hc.chunks_exact_mut(e_ns).enumerate() {
            let o = obs(i0 + j);
            for (s, x) in te.slopes.iter().enumerate() {
                hr[s].write(x[o]);
            }
        }
    };
    if pool.threads() <= 1 || n <= CHUNK {
        if k > 0 {
            fill_sc_sv(0, &mut sc, &mut sv);
        }
        if e_ns > 0 {
            fill_he(0, &mut he);
        }
    } else {
        pool.install(|| {
            if k > 0 {
                sc.par_chunks_mut(CHUNK * k).zip(sv.par_chunks_mut(CHUNK * k)).enumerate().for_each(|(c, (scc, svc))| {
                    fill_sc_sv(c * CHUNK, scc, svc);
                });
            }
            if e_ns > 0 {
                he.par_chunks_mut(CHUNK * e_ns).enumerate().for_each(|(c, hc)| {
                    fill_he(c * CHUNK, hc);
                });
            }
        });
    }
    // SAFETY: the blocks partition `0..k` per row (`s0` advances by `b = icpt + slopes.len()`),
    // and `he` writes all `0..e_ns` per row.
    let (sc, sv, he) = unsafe { (assume_init(sc), assume_init(sv), assume_init(he)) };

    let max_seg = seg_off.windows(2).map(|w| (w[1] - w[0]) as usize).max().unwrap_or(0);
    Ok(SlopeStructure {
        n,
        pi,
        e,
        ge,
        e_icpt,
        e_ns,
        be,
        seg_off,
        nb,
        k,
        sc,
        sv,
        nslots_small,
        he,
        blocks,
        nsmall,
        m,
        m_small,
        max_seg,
        parts,
        acc_bytes_max: crate::operator::ACC_BYTES_MAX,
        index: OnceLock::new(),
    })
}

/// Builds the level index: the E level of every row and the level permutations of the large
/// blocks (rows sorted by (level, row)).
fn build_index(st: &SlopeStructure, pool: &Pool) -> Result<LevelIndex, RfError> {
    let mut row_seg = alloc_vec(st.n, 0u32)?;
    {
        let rb = st.part_rows(1);
        let rp = split_bounds(&mut row_seg, &rb);
        pool.install(|| {
            rp.into_par_iter().enumerate().for_each(|(k, rs)| {
                let base = rb[k];
                for s in st.parts[k] as usize..st.parts[k + 1] as usize {
                    rs[st.rows(s).start - base..st.rows(s).end - base].iter_mut().for_each(|v| *v = s as u32);
                }
            })
        });
    }
    let (mut perms, mut offs) = (Vec::new(), Vec::new());
    for q in st.nsmall..st.nb {
        let col: Vec<u32> = pool.install(|| (0..st.n).into_par_iter().map(|i| st.code(i, q) as u32).collect());
        let (poff, perm) = scatter_by_code(&col, st.blocks[q].g, pool)?;
        perms.push(perm);
        offs.push(poff);
    }
    Ok(LevelIndex { row_seg, perm: perms, perm_off: offs })
}

/// Weight-dependent quantities (refreshed by `set_weights`).
pub struct SlopeWeights {
    /// Row weights (`None` = all ones).
    pub w_rows: Option<Vec<f64>>,
    /// M_g^+ of every level of E (ge x be^2, row-major blocks).
    pub minv: Vec<f64>,
    /// Per block: the diagonal b x b blocks of S per level (g x b^2).
    pub dblk: Vec<Vec<f64>>,
    /// Per block: their generalized inverses (block Jacobi).
    pub jinv: Vec<Vec<f64>>,
    /// Redundant coordinates (no information beyond E).
    pub redundant: Vec<bool>,
    pub sw: f64,
}

impl SlopeWeights {
    #[inline]
    fn w(&self, i: usize) -> f64 {
        match &self.w_rows {
            Some(w) => w[i],
            None => 1.0,
        }
    }
}

/// Per-level generalized inverse of M_g (reghdfe convention, see the module docs).
fn level_minv(st: &SlopeStructure, ws_w: &Option<Vec<f64>>, s: usize, out: &mut [f64], sc: &mut Vec<f64>) {
    let (be, ns) = (st.be, st.e_ns);
    let w = |i: usize| ws_w.as_ref().map_or(1.0, |v| v[i]);
    let rows = st.rows(s);
    out.iter_mut().for_each(|v| *v = 0.0);
    sc.clear();
    sc.resize(ns * ns + 2 * ns, 0.0);
    let (g, rest) = sc.split_at_mut(ns * ns);
    let (xbar, refd) = rest.split_at_mut(ns);
    if st.e_icpt {
        let mut sw = 0.0;
        for i in rows.clone() {
            let wi = w(i);
            sw += wi;
            for (k, x) in st.he_raw(i).iter().enumerate() {
                xbar[k] += wi * x;
                refd[k] += wi * x * x;
            }
        }
        xbar.iter_mut().for_each(|v| *v /= sw);
        for i in rows {
            let wi = w(i);
            let x = st.he_raw(i);
            for k in 0..ns {
                let dk = wi * (x[k] - xbar[k]);
                for l in 0..=k {
                    g[k * ns + l] += dk * (x[l] - xbar[l]);
                }
            }
        }
        for k in 0..ns {
            for l in 0..k {
                g[l * ns + k] = g[k * ns + l];
            }
        }
        sweep_ginv(g, ns, refd, LEVEL_TOL);
        // [[1/W + xbar'G xbar, -(G xbar)'], [-G xbar, G]].
        let mut gx = vec![0.0; ns];
        for k in 0..ns {
            gx[k] = (0..ns).map(|l| g[k * ns + l] * xbar[l]).sum();
        }
        out[0] = 1.0 / sw + (0..ns).map(|k| xbar[k] * gx[k]).sum::<f64>();
        for k in 0..ns {
            out[1 + k] = -gx[k];
            out[(1 + k) * be] = -gx[k];
            for l in 0..ns {
                out[(1 + k) * be + 1 + l] = g[k * ns + l];
            }
        }
    } else {
        for i in rows {
            let wi = w(i);
            let x = st.he_raw(i);
            for k in 0..ns {
                for l in 0..=k {
                    g[k * ns + l] += wi * x[k] * x[l];
                }
            }
        }
        for k in 0..ns {
            refd[k] = g[k * ns + k];
            for l in 0..k {
                g[l * ns + k] = g[k * ns + l];
            }
        }
        sweep_ginv(g, ns, refd, LEVEL_TOL);
        out.copy_from_slice(g);
    }
}

/// Computes the weight state for row weights `w_rows` (row order).
pub fn slope_weights(st: &SlopeStructure, w_rows: Option<Vec<f64>>, pool: &Pool) -> Result<SlopeWeights, RfError> {
    let be2 = st.be * st.be;
    let sw = match &w_rows {
        Some(w) => sum_chunks(pool, st.n, CHUNK, 1, |r, acc| acc[0] += w[r].iter().sum::<f64>())[0],
        None => st.n as f64,
    };
    let mut minv = alloc_vec(st.ge * be2, 0.0)?;
    if st.e_icpt && st.be == 1 {
        // Intercept-only E: M_s^+ = 1/sum w.
        if pool.threads() <= 1 || st.ge <= 4096 {
            for (s, o) in minv.iter_mut().enumerate() {
                let rows = st.rows(s);
                let w = match &w_rows {
                    Some(w) => w[rows].iter().sum::<f64>(),
                    None => rows.len() as f64,
                };
                *o = 1.0 / w;
            }
        } else {
            pool.install(|| {
                minv.par_chunks_mut(4096).enumerate().for_each(|(c, out)| {
                    for (k, o) in out.iter_mut().enumerate() {
                        let rows = st.rows(c * 4096 + k);
                        let w = match &w_rows {
                            Some(w) => w[rows].iter().sum::<f64>(),
                            None => rows.len() as f64,
                        };
                        *o = 1.0 / w;
                    }
                })
            });
        }
    } else if pool.threads() <= 1 || st.ge <= 256 {
        let mut sc = Vec::new();
        for (s, out) in minv.chunks_exact_mut(be2).enumerate() {
            level_minv(st, &w_rows, s, out, &mut sc);
        }
    } else {
        pool.install(|| {
            minv.par_chunks_mut(be2).enumerate().with_min_len(256).for_each_init(Vec::new, |sc, (s, out)| level_minv(st, &w_rows, s, out, sc))
        });
    }
    // Diagonal blocks / block-Jacobi inverses of the large blocks. Small blocks get empty
    // entries; their redundancy flags are set from the assembled dense block (`ensure_basic`).
    let mut dblk = Vec::with_capacity(st.nb);
    let mut jinv = Vec::with_capacity(st.nb);
    let mut redundant = alloc_vec(st.m, false)?;
    for (q, blk) in st.blocks.iter().enumerate() {
        if blk.small {
            dblk.push(Vec::new());
            jinv.push(Vec::new());
            continue;
        }
        let b = blk.b;
        let b2 = b * b;
        let (gram, mut d) = if st.diag_in_row_order(q) { diag_rows(st, &w_rows, &minv, q, pool)? } else { diag_levels(st, &w_rows, &minv, q, pool)? };
        let mut j = alloc_vec(blk.g * b2, 0.0)?;
        let red = &mut redundant[blk.off..blk.off + blk.g * b];
        let fin_level = |refd: &mut [f64], dl: &mut [f64], jl: &mut [f64], rl: &mut [bool], gl: &[f64]| {
            // On input dl = sum_s C' M_s^+ C; the diagonal block is gram - dl.
            for (dv, gv) in dl.iter_mut().zip(gl) {
                *dv = gv - *dv;
            }
            for a in 0..b {
                rl[a] = !(dl[a * b + a] > REDUNDANT * gl[a * b + a]);
            }
            jl.copy_from_slice(dl);
            for a in 0..b {
                refd[a] = dl[a * b + a];
                if rl[a] {
                    for bb in 0..b {
                        jl[a * b + bb] = 0.0;
                        jl[bb * b + a] = 0.0;
                    }
                }
            }
            sweep_ginv(jl, b, refd, JACOBI_TOL);
        };
        if pool.threads() <= 1 || blk.g <= 256 {
            let mut refd = vec![0.0; b];
            for (((dl, jl), rl), gl) in d.chunks_exact_mut(b2).zip(j.chunks_exact_mut(b2)).zip(red.chunks_exact_mut(b)).zip(gram.chunks_exact(b2)) {
                fin_level(&mut refd, dl, jl, rl, gl);
            }
        } else {
            pool.install(|| {
                d.par_chunks_mut(b2).zip(j.par_chunks_mut(b2)).zip(red.par_chunks_mut(b)).zip(gram.par_chunks(b2)).with_min_len(64).for_each_init(
                    || vec![0.0; b],
                    |refd, (((dl, jl), rl), gl)| fin_level(refd, dl, jl, rl, gl),
                )
            });
        }
        dblk.push(d);
        jinv.push(j);
    }
    Ok(SlopeWeights { w_rows, minv, dblk, jinv, redundant, sw })
}

/// cmc += C' M^+ C for C (be x b) and M^+ (be x be).
#[inline]
fn add_cmc(c: &[f64], mv: &[f64], be: usize, b: usize, cmc: &mut [f64]) {
    for a in 0..b {
        for bb in 0..b {
            let mut acc = 0.0;
            for l in 0..be {
                let mut t = 0.0;
                for l2 in 0..be {
                    t += mv[l * be + l2] * c[l2 * b + bb];
                }
                acc += c[l * b + a] * t;
            }
            cmc[a * b + bb] += acc;
        }
    }
}

/// Per level of large block `q`: (sum w h h', sum_s C_s' M_s^+ C_s) (g x b^2 each), accumulated in row
/// order through per-task accumulators combined in task order. The task count depends on n and
/// the accumulator size only (>= 4 accumulator lengths of rows per task, <= 64 MiB in total).
fn diag_rows(st: &SlopeStructure, w_rows: &Option<Vec<f64>>, minv: &[f64], q: usize, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
    let blk = &st.blocks[q];
    let (be, b) = (st.be, blk.b);
    let (b2, be2) = (b * b, be * be);
    let len = blk.g * b2;
    let nt_want = (st.n / (4 * len).max(1)).min((1 << 23) / (2 * len).max(1)).clamp(1, 64);
    let tb = st.even_tasks(nt_want);
    let nt = tb.len() - 1;
    // Intercept-only E: h_E = 1, so C = sum w h_q.
    let simple_e = st.e_icpt && be == 1;
    let run_task = |t: usize| -> Vec<f64> {
        let mut acc = vec![0.0; 2 * len];
        let segs = tb[t] as usize..tb[t + 1] as usize;
        if simple_e && (1..=4).contains(&b) {
            let wr = w_rows.as_deref();
            match b {
                1 => diag_task_simple::<1>(st, blk, wr, minv, segs, &mut acc),
                2 => diag_task_simple::<2>(st, blk, wr, minv, segs, &mut acc),
                3 => diag_task_simple::<3>(st, blk, wr, minv, segs, &mut acc),
                _ => diag_task_simple::<4>(st, blk, wr, minv, segs, &mut acc),
            }
            return acc;
        }
        let (gram, cmc) = acc.split_at_mut(len);
        let mut items: Vec<(u32, u32)> = Vec::new();
        let (mut c, mut he) = (vec![0.0; be * b], vec![0.0; be]);
        for s in segs {
            items.clear();
            items.extend(st.rows(s).map(|i| (st.sc[i * st.k + blk.s0], i as u32)));
            items.sort_unstable();
            let mv = &minv[s * be2..(s + 1) * be2];
            let mut k = 0;
            while k < items.len() {
                let c0 = items[k].0;
                // g*b^2 = (c0 - off)*b.
                let gb2 = (c0 as usize - blk.off) * b;
                c.iter_mut().for_each(|v| *v = 0.0);
                let gl = &mut gram[gb2..gb2 + b2];
                while k < items.len() && items[k].0 == c0 {
                    let i = items[k].1 as usize;
                    let wi = w_rows.as_ref().map_or(1.0, |v| v[i]);
                    // The block's slot values are its design row (1?, x...).
                    let hq = &st.sv[i * st.k + blk.s0..i * st.k + blk.s0 + b];
                    for a in 0..b {
                        let wa = wi * hq[a];
                        for bb in 0..b {
                            gl[a * b + bb] += wa * hq[bb];
                        }
                    }
                    if simple_e {
                        for a in 0..b {
                            c[a] += wi * hq[a];
                        }
                    } else {
                        design(st.e_icpt, st.he_raw(i), &mut he);
                        for l in 0..be {
                            for a in 0..b {
                                c[l * b + a] += wi * he[l] * hq[a];
                            }
                        }
                    }
                    k += 1;
                }
                add_cmc(&c, mv, be, b, &mut cmc[gb2..gb2 + b2]);
            }
        }
        acc
    };
    if nt == 1 {
        let mut out = run_task(0);
        let cmc = out.split_off(len);
        return Ok((out, cmc));
    }
    let accs: Vec<Vec<f64>> = if pool.threads() <= 1 {
        (0..nt).map(run_task).collect()
    } else {
        pool.install(|| (0..nt).into_par_iter().map(run_task).collect())
    };
    let mut out = alloc_vec(2 * len, 0.0)?;
    if pool.threads() <= 1 || out.len() <= 4096 {
        for acc in &accs {
            for (v, a) in out.iter_mut().zip(acc) {
                *v += a;
            }
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(4096).enumerate().for_each(|(ci, o)| {
                let (base, len) = (ci * 4096, o.len());
                for acc in &accs {
                    for (v, a) in o.iter_mut().zip(&acc[base..base + len]) {
                        *v += a;
                    }
                }
            })
        });
    }
    let cmc = out.split_off(len);
    Ok((out, cmc))
}

/// [`diag_rows`] task for an intercept-only E (M_s^+ = 1/W_s) and a block of width `B`: the same
/// sums as the general loop, with the per-level vectors in registers. Rows of a level are
/// grouped by a quadratic scan in segments of <= 64 rows (no sort), by sorting otherwise; either
/// way a level's rows are summed in row order.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diag_task_simple<const B: usize>(st: &SlopeStructure, blk: &SBlock, wr: Option<&[f64]>, minv: &[f64], segs: Range<usize>, acc: &mut [f64]) {
    let unit = wr.is_none();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support on this CPU.
            unsafe {
                if unit {
                    diag_task_simple_avx512::<B, true>(st, blk, wr, minv, segs, acc);
                } else {
                    diag_task_simple_avx512::<B, false>(st, blk, wr, minv, segs, acc);
                }
            }
            return;
        }
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            unsafe {
                if unit {
                    diag_task_simple_avx2::<B, true>(st, blk, wr, minv, segs, acc);
                } else {
                    diag_task_simple_avx2::<B, false>(st, blk, wr, minv, segs, acc);
                }
            }
            return;
        }
    }
    if unit {
        diag_task_simple_inner::<B, true>(st, blk, wr, minv, segs, acc);
    } else {
        diag_task_simple_inner::<B, false>(st, blk, wr, minv, segs, acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn diag_task_simple_avx512<const B: usize, const UNIT: bool>(
    st: &SlopeStructure,
    blk: &SBlock,
    wr: Option<&[f64]>,
    minv: &[f64],
    segs: Range<usize>,
    acc: &mut [f64],
) {
    diag_task_simple_inner::<B, UNIT>(st, blk, wr, minv, segs, acc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn diag_task_simple_avx2<const B: usize, const UNIT: bool>(
    st: &SlopeStructure,
    blk: &SBlock,
    wr: Option<&[f64]>,
    minv: &[f64],
    segs: Range<usize>,
    acc: &mut [f64],
) {
    diag_task_simple_inner::<B, UNIT>(st, blk, wr, minv, segs, acc);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn diag_task_simple_inner<const B: usize, const UNIT: bool>(
    st: &SlopeStructure,
    blk: &SBlock,
    wr: Option<&[f64]>,
    minv: &[f64],
    segs: Range<usize>,
    acc: &mut [f64],
) {
    if segs.start >= segs.end {
        return;
    }
    let len = blk.g * B * B;
    let (gram, cmc) = acc.split_at_mut(len);
    let (k, s0, off) = (st.k, blk.s0, blk.off);
    assert!(
        k >= s0 + B
            && st.sc.len() == st.n * k
            && st.sv.len() == st.n * k
            && gram.len() == len
            && cmc.len() == len
            && minv.len() >= segs.end
            && st.seg_off.len() > segs.end
            && (st.seg_off[segs.end] as usize) <= st.n
            && (UNIT || wr.is_some_and(|w| w.len() >= st.n))
    );
    let sc_p = st.sc.as_ptr();
    let sv_p = st.sv.as_ptr();
    let sv = &st.sv[..];
    let wr_s: &[f64] = if UNIT { &[] } else { wr.expect("checked") };
    let mut items: Vec<(u32, u32)> = Vec::with_capacity(st.max_seg);
    // One level of a segment: gram += sum w h h', cmc += C C'/W_s with C = sum w h.
    macro_rules! accum_level {
        ($c0:expr, $rows:expr, $mv:expr) => {{
            let c0: u32 = $c0;
            let rows: &[usize] = $rows;
            let mv: f64 = $mv;
            let gb2 = (c0 as usize - off) * B;
            let gl: &mut [f64] = &mut gram[gb2..gb2 + B * B];
            let cl: &mut [f64] = &mut cmc[gb2..gb2 + B * B];
            if B == 2 && blk.icpt && UNIT {
                let nr = rows.len();
                if nr == 1 {
                    // SAFETY: `rows[0] < st.n`, `s0 + 1 < k`, `sv.len() == st.n * k`.
                    let x = unsafe { *sv_p.add(rows[0] * k + s0 + 1) };
                    let xx = x * x;
                    gl[0] += 1.0;
                    gl[1] += x;
                    gl[2] += x;
                    gl[3] += xx;
                    let mx = mv * x;
                    cl[0] += mv;
                    cl[1] += mx;
                    cl[2] += mx;
                    cl[3] += mx * x;
                } else {
                    let mut c1 = 0.0f64;
                    let mut x2 = 0.0f64;
                    for &i in rows {
                        // SAFETY: `i < st.n`, `s0 + 1 < k`, `sv.len() == st.n * k`.
                        let x = unsafe { *sv_p.add(i * k + s0 + 1) };
                        c1 += x;
                        x2 += x * x;
                    }
                    let c0_f = nr as f64;
                    gl[0] += c0_f;
                    gl[1] += c1;
                    gl[2] += c1;
                    gl[3] += x2;
                    let mc0 = mv * c0_f;
                    let mc1 = mv * c1;
                    cl[0] += c0_f * mc0;
                    cl[1] += c0_f * mc1;
                    cl[2] += c1 * mc0;
                    cl[3] += c1 * mc1;
                }
            } else if B == 1 && UNIT {
                if rows.len() == 1 {
                    // SAFETY: `rows[0] < st.n`, `s0 < k`, `sv.len() == st.n * k`.
                    let x = unsafe { *sv_p.add(rows[0] * k + s0) };
                    let xx = x * x;
                    gl[0] += xx;
                    cl[0] += mv * xx;
                } else {
                    let mut c0_s = 0.0f64;
                    let mut x2 = 0.0f64;
                    for &i in rows {
                        // SAFETY: `i < st.n`, `s0 < k`, `sv.len() == st.n * k`.
                        let x = unsafe { *sv_p.add(i * k + s0) };
                        c0_s += x;
                        x2 += x * x;
                    }
                    gl[0] += x2;
                    cl[0] += mv * (c0_s * c0_s);
                }
            } else {
                let mut c = [0.0; B];
                for &i in rows {
                    let wi = if UNIT { 1.0 } else { wr_s[i] };
                    let hq: &[f64; B] = sv[i * k + s0..i * k + s0 + B].try_into().expect("B slots");
                    for a in 0..B {
                        let wa = wi * hq[a];
                        for bb in 0..B {
                            gl[a * B + bb] += wa * hq[bb];
                        }
                        c[a] += wa;
                    }
                }
                // C' M_s^+ C as `add_cmc` with be = 1.
                for a in 0..B {
                    for bb in 0..B {
                        cl[a * B + bb] += c[a] * (mv * c[bb]);
                    }
                }
            }
        }};
    }
    let mut cc = [0u32; 64];
    let mut grp = [0usize; 64];
    let mut grows: Vec<usize> = Vec::with_capacity(st.max_seg);
    let do_pref = blk.g >= 4_096;
    let seg_end = segs.end;
    let seg_off_p = st.seg_off.as_ptr();
    let gram_p = gram.as_ptr();
    let cmc_p = cmc.as_ptr();
    for s in segs {
        #[cfg(target_arch = "x86_64")]
        if do_pref && s + 4 < seg_end {
            // SAFETY: `s + 4 < seg_end < st.seg_off.len()`, `r0_n <= r1_n <= st.n`, `sc < off + blk.g * B`.
            unsafe {
                let r0_n = *seg_off_p.add(s + 4) as usize;
                let r1_n = *seg_off_p.add(s + 5) as usize;
                if r0_n < r1_n {
                    let c_first = *sc_p.add(r0_n * k + s0) as usize - off;
                    let g_off0 = c_first * B;
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(gram_p.add(g_off0).cast::<i8>());
                    std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(cmc_p.add(g_off0).cast::<i8>());
                    if r1_n > r0_n + 1 {
                        let c_last = *sc_p.add((r1_n - 1) * k + s0) as usize - off;
                        if c_last != c_first {
                            let g_off1 = c_last * B;
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(gram_p.add(g_off1).cast::<i8>());
                            std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(cmc_p.add(g_off1).cast::<i8>());
                        }
                    }
                }
            }
        }
        let rows = st.rows(s);
        let mv = minv[s];
        let n = rows.len();
        if n <= 64 {
            let r0 = rows.start;
            let mut strictly_inc = true;
            let mut prev_c = 0u32;
            for kk in 0..n {
                // SAFETY: `r0 + kk < r1 <= st.n`, `s0 < k`, `st.sc.len() == st.n * k`.
                let c = unsafe { *sc_p.add((r0 + kk) * k + s0) };
                if kk > 0 && c <= prev_c {
                    strictly_inc = false;
                }
                prev_c = c;
                cc[kk] = c;
            }
            if B == 2 && blk.icpt && UNIT {
                if strictly_inc && n > 0 && (cc[0] as usize) >= off && (cc[n - 1] as usize - off) * 2 + 4 <= len {
                    let gp = gram.as_mut_ptr();
                    let cp = cmc.as_mut_ptr();
                    for kk in 0..n {
                        // SAFETY: `strictly_inc` implies `off <= cc[0] <= cc[kk] <= cc[n-1]`, and `(cc[n-1] - off)*2 + 4 <= len == gram.len() == cmc.len()`.
                        unsafe {
                            let x = *sv_p.add((r0 + kk) * k + s0 + 1);
                            let gb2 = (cc[kk] as usize - off) * 2;
                            let gl = gp.add(gb2);
                            let cl = cp.add(gb2);
                            let xx = x * x;
                            *gl += 1.0;
                            *gl.add(1) += x;
                            *gl.add(2) += x;
                            *gl.add(3) += xx;
                            let mx = mv * x;
                            *cl += mv;
                            *cl.add(1) += mx;
                            *cl.add(2) += mx;
                            *cl.add(3) += mx * x;
                        }
                    }
                    continue;
                }
                let mut done = 0u64;
                for a0 in 0..n {
                    if (done >> a0) & 1 != 0 {
                        continue;
                    }
                    let c0 = cc[a0];
                    let mut nr = 0usize;
                    let mut c1 = 0.0f64;
                    let mut x2 = 0.0f64;
                    for a1 in a0..n {
                        if cc[a1] == c0 {
                            done |= 1u64 << a1;
                            // SAFETY: `r0 + a1 < st.n`, `s0 + 1 < k`, `sv.len() == st.n * k`.
                            let x = unsafe { *sv_p.add((r0 + a1) * k + s0 + 1) };
                            c1 += x;
                            x2 += x * x;
                            nr += 1;
                        }
                    }
                    let gb2 = (c0 as usize - off) * 2;
                    let gl: &mut [f64] = &mut gram[gb2..gb2 + 4];
                    let cl: &mut [f64] = &mut cmc[gb2..gb2 + 4];
                    if nr == 1 {
                        gl[0] += 1.0;
                        gl[1] += c1;
                        gl[2] += c1;
                        gl[3] += x2;
                        let mx = mv * c1;
                        cl[0] += mv;
                        cl[1] += mx;
                        cl[2] += mx;
                        cl[3] += mx * c1;
                    } else {
                        let c0_f = nr as f64;
                        gl[0] += c0_f;
                        gl[1] += c1;
                        gl[2] += c1;
                        gl[3] += x2;
                        let mc0 = mv * c0_f;
                        let mc1 = mv * c1;
                        cl[0] += c0_f * mc0;
                        cl[1] += c0_f * mc1;
                        cl[2] += c1 * mc0;
                        cl[3] += c1 * mc1;
                    }
                }
                continue;
            }
            if B == 1 && UNIT {
                if strictly_inc {
                    for kk in 0..n {
                        // SAFETY: `r0 + kk < st.n`, `s0 < k`, `sv.len() == st.n * k`.
                        let x = unsafe { *sv_p.add((r0 + kk) * k + s0) };
                        let xx = x * x;
                        let gb = cc[kk] as usize - off;
                        gram[gb] += xx;
                        cmc[gb] += mv * xx;
                    }
                    continue;
                }
                let mut done = 0u64;
                for a0 in 0..n {
                    if (done >> a0) & 1 != 0 {
                        continue;
                    }
                    let c0 = cc[a0];
                    let mut c1 = 0.0f64;
                    let mut x2 = 0.0f64;
                    for a1 in a0..n {
                        if cc[a1] == c0 {
                            done |= 1u64 << a1;
                            // SAFETY: `r0 + a1 < st.n`, `s0 < k`, `sv.len() == st.n * k`.
                            let x = unsafe { *sv_p.add((r0 + a1) * k + s0) };
                            c1 += x;
                            x2 += x * x;
                        }
                    }
                    let gb = c0 as usize - off;
                    gram[gb] += x2;
                    cmc[gb] += mv * (c1 * c1);
                }
                continue;
            }
            let mut done = 0u64;
            for a0 in 0..n {
                if (done >> a0) & 1 != 0 {
                    continue;
                }
                let c0 = cc[a0];
                let mut m = 0usize;
                for a1 in a0..n {
                    if cc[a1] == c0 {
                        done |= 1u64 << a1;
                        grp[m] = r0 + a1;
                        m += 1;
                    }
                }
                accum_level!(c0, &grp[..m], mv);
            }
            continue;
        }
        items.clear();
        items.extend(rows.map(|i| (st.sc[i * k + s0], i as u32)));
        items.sort_unstable();
        let mut j = 0;
        while j < items.len() {
            let c0 = items[j].0;
            grows.clear();
            grows.extend(items[j..].iter().take_while(|it| it.0 == c0).map(|it| it.1 as usize));
            j += grows.len();
            accum_level!(c0, &grows, mv);
        }
    }
}

/// [`diag_rows`] by level pulls through the level index (blocks too large for accumulators).
fn diag_levels(st: &SlopeStructure, w_rows: &Option<Vec<f64>>, minv: &[f64], q: usize, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
    let ix = st.index(pool)?;
    let blk = &st.blocks[q];
    let (be, b) = (st.be, blk.b);
    let (b2, be2) = (b * b, be * be);
    let (perm, poff) = (&ix.perm[q - st.nsmall], &ix.perm_off[q - st.nsmall]);
    let mut gram = alloc_vec(blk.g * b2, 0.0)?;
    let mut cmc = alloc_vec(blk.g * b2, 0.0)?;
    pool.install(|| {
        gram.par_chunks_mut(b2).zip(cmc.par_chunks_mut(b2)).enumerate().with_min_len(64).for_each_init(
            || (vec![0.0; be * b], vec![0.0; be], vec![0.0; b]),
            |(c, he, hq), (g, (gl, dl))| {
                let rows = &perm[poff[g] as usize..poff[g + 1] as usize];
                let mut k = 0;
                while k < rows.len() {
                    let s = ix.row_seg[rows[k] as usize] as usize;
                    c.iter_mut().for_each(|v| *v = 0.0);
                    while k < rows.len() && ix.row_seg[rows[k] as usize] as usize == s {
                        let i = rows[k] as usize;
                        let wi = w_rows.as_ref().map_or(1.0, |v| v[i]);
                        design(st.e_icpt, st.he_raw(i), he);
                        design(blk.icpt, st.hq_raw(i, blk), hq);
                        for a in 0..b {
                            for bb in 0..b {
                                gl[a * b + bb] += wi * hq[a] * hq[bb];
                            }
                        }
                        for l in 0..be {
                            for a in 0..b {
                                c[l * b + a] += wi * he[l] * hq[a];
                            }
                        }
                        k += 1;
                    }
                    add_cmc(c, &minv[s * be2..(s + 1) * be2], be, b, dl);
                }
            },
        )
    });
    Ok((gram, cmc))
}

/// Per-segment aggregation of one block: for segment s, entries `off[s]..off[s+1]` hold the
/// distinct levels (ascending), C = sum w h_E h_q' (be x b) and M_s^+ C.
struct BlockAgg {
    off: Vec<u32>,
    codes: Vec<u32>,
    c: Vec<f64>,
    mc: Vec<f64>,
    /// sum_s d_s^2.
    work: u64,
}

/// Kernels bound to a structure and a weight state.
#[derive(Clone, Copy)]
pub struct SOps<'a> {
    pub st: &'a SlopeStructure,
    pub ws: &'a SlopeWeights,
}

/// Reusable buffers of the scatter passes: the per-task accumulators and the n x W scratch of
/// the level pulls (kept across the PCG iterations so no pass allocates or page-faults them).
#[derive(Default)]
pub struct PassScratch {
    acc: Vec<f64>,
    zbuf: Vec<f64>,
}

/// Grows `v` to at least `len` entries (fallible; contents unspecified).
fn grow(v: &mut Vec<f64>, len: usize) -> Result<(), RfError> {
    if v.len() < len {
        v.try_reserve_exact(len - v.len()).map_err(|_| RfError::OutOfMemory)?;
        v.resize(len, 0.0);
    }
    Ok(())
}

/// Per-task scratch of the segment kernels: the segment rows `d` (sized for the longest
/// segment, so the row loops contain no allocation call and keep their accumulators in
/// registers) and the E projection accumulators `a`, `t` (be x W).
struct Seg<const W: usize> {
    d: Vec<[f64; W]>,
    a: Vec<[f64; W]>,
    t: Vec<[f64; W]>,
}

impl<const W: usize> Seg<W> {
    fn new(st: &SlopeStructure) -> Self {
        Seg { d: vec![[0.0; W]; st.max_seg], a: vec![[0.0; W]; st.be], t: vec![[0.0; W]; st.be] }
    }
}

/// Read-only inputs of one scatter-pass task.
#[derive(Clone, Copy)]
struct TaskIn<'a> {
    src: &'a [f64],
    r: usize,
    j0: usize,
    sc: &'a [u32],
    sv: &'a [f64],
    seg_off: &'a [u32],
    minv: &'a [f64],
    wr: Option<&'a [f64]>,
    /// Slots scattered through the accumulators (all, or those of the small blocks).
    nk_acc: usize,
}

/// One task of [`SOps::scatter_pass`] over the segments `segs`: returns the per-column
/// [sum wv^2, sum wv, sum w*e^2] when `STATS`. A separate non-inlined function with the accumulator as its
/// own `&mut` argument, so the compiler knows the accumulator stores never touch the slot
/// arrays or the inputs (they stay in registers instead of being reloaded after every store).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn seg_task_w2_k2_unit_fused_fma<const APPLY: bool, const STATS: bool, const SLOT0_ICPT: bool>(
    st: &SlopeStructure,
    segs: Range<usize>,
    src: &[f64],
    r: usize,
    j0: usize,
    sc: &[u32],
    sv: &[f64],
    seg_off: &[u32],
    minv: &[f64],
    d_ptr: *mut f64,
    d_cap: usize,
    acc: &mut [f64],
) -> [[f64; 2]; 3] {
    use std::arch::x86_64::*;

    let mut ex = [[0.0f64; 2]; 3];
    if segs.start >= segs.end {
        return ex;
    }
    let row_end = seg_off[segs.end] as usize;
    assert!(
        st.k == 2
            && r >= j0 + 2
            && sc.len() == st.n * 2
            && sv.len() == st.n * 2
            && acc.len() >= st.m * 2
            && seg_off.len() > segs.end
            && minv.len() >= segs.end
            && row_end <= st.n
            && (if APPLY { src.len() >= st.m * r } else { src.len() >= st.n * r })
    );

    let src_p = src.as_ptr();
    let sc_p = sc.as_ptr();
    let sv_p = sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let acc_p = acc.as_mut_ptr();
    let do_pref = st.m >= 4_096;

    // SAFETY: bounds checked above; `SlopeStructure` builds all `sc` coordinates `< st.m`.
    unsafe {
        let mut ex0 = _mm_setzero_pd();
        let mut ex1 = _mm_setzero_pd();
        let mut ex2 = _mm_setzero_pd();

        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            assert!(len <= d_cap);

            let mut mv = _mm_setzero_pd();
            for kk in 0..len {
                let i = r0 + kk;
                let v = if APPLY {
                    if do_pref && i + 16 < row_end {
                        let c1_pf = *sc_p.add((i + 16) * 2 + 1) as usize * r + j0;
                        _mm_prefetch::<_MM_HINT_T0>(src_p.add(c1_pf).cast::<i8>());
                    }
                    let base = i * 2;
                    let c0 = *sc_p.add(base) as usize * r + j0;
                    let c1 = *sc_p.add(base + 1) as usize * r + j0;
                    let x1 = *sv_p.add(base + 1);
                    let u0 = if SLOT0_ICPT {
                        _mm_loadu_pd(src_p.add(c0))
                    } else {
                        _mm_mul_pd(_mm_loadu_pd(src_p.add(c0)), _mm_set1_pd(*sv_p.add(base)))
                    };
                    _mm_fmadd_pd(_mm_loadu_pd(src_p.add(c1)), _mm_set1_pd(x1), u0)
                } else {
                    _mm_loadu_pd(src_p.add(i * r + j0))
                };
                mv = _mm_add_pd(mv, v);
                if STATS {
                    ex0 = _mm_fmadd_pd(v, v, ex0);
                    ex1 = _mm_add_pd(ex1, v);
                }
                _mm_storeu_pd(d_ptr.add(kk * 2), v);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            for kk in 0..len {
                let i = r0 + kk;
                if do_pref && i + 16 < row_end {
                    let c1_pf = *sc_p.add((i + 16) * 2 + 1) as usize * 2;
                    _mm_prefetch::<_MM_HINT_T0>(acc_p.add(c1_pf).cast::<i8>());
                }
                let z = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                if STATS {
                    ex2 = _mm_fmadd_pd(z, z, ex2);
                }
                let base = i * 2;
                let c0 = *sc_p.add(base) as usize * 2;
                let c1 = *sc_p.add(base + 1) as usize * 2;
                let x1 = *sv_p.add(base + 1);
                let a0 = acc_p.add(c0);
                if SLOT0_ICPT {
                    _mm_storeu_pd(a0, _mm_add_pd(_mm_loadu_pd(a0), z));
                } else {
                    _mm_storeu_pd(a0, _mm_fmadd_pd(_mm_set1_pd(*sv_p.add(base)), z, _mm_loadu_pd(a0)));
                }
                let a1 = acc_p.add(c1);
                _mm_storeu_pd(a1, _mm_fmadd_pd(_mm_set1_pd(x1), z, _mm_loadu_pd(a1)));
            }
        }
        if STATS {
            _mm_storeu_pd(ex[0].as_mut_ptr(), ex0);
            _mm_storeu_pd(ex[1].as_mut_ptr(), ex1);
            _mm_storeu_pd(ex[2].as_mut_ptr(), ex2);
        }
    }
    ex
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn seg_task_w2_k3_unit_fused_avx512<const APPLY: bool, const STATS: bool, const K3_ICPT_PAIR: bool, const R_IS_2: bool>(
    st: &SlopeStructure,
    segs: Range<usize>,
    src: &[f64],
    r: usize,
    j0: usize,
    sc: &[u32],
    sv: &[f64],
    seg_off: &[u32],
    minv: &[f64],
    d_ptr: *mut f64,
    d_cap: usize,
    acc: &mut [f64],
) -> [[f64; 2]; 3] {
    use std::arch::x86_64::*;

    let mut ex = [[0.0f64; 2]; 3];
    if segs.start >= segs.end {
        return ex;
    }
    let row_end = seg_off[segs.end] as usize;
    assert!(
        st.k == 3
            && r >= j0 + 2
            && (!R_IS_2 || (r == 2 && j0 == 0))
            && sc.len() == st.n * 3
            && sv.len() == st.n * 3
            && acc.len() >= st.m * 2
            && seg_off.len() > segs.end
            && minv.len() >= segs.end
            && row_end <= st.n
            && (if APPLY { src.len() >= st.m * r } else { src.len() >= st.n * r })
    );

    let src_p = src.as_ptr();
    let sc_p = sc.as_ptr();
    let sv_p = sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let acc_p = acc.as_mut_ptr();
    let do_pref = st.m >= 4_096;
    let can_m10 = K3_ICPT_PAIR && R_IS_2 && st.blocks[0].g == 10 && st.blocks[0].off == 0 && st.m >= 20;
    let segs_end = segs.end;

    // SAFETY: bounds checked above; `SlopeStructure` builds all `sc` coordinates `< st.m`, and under `K3_ICPT_PAIR`
    // slot 0 has `sv == 1.0`, slot 1 has `sv == 1.0`, and slot 2 has `sc[base + 2] == sc[base + 1] + 1 < st.m`.
    unsafe {
        let mut ex0 = _mm_setzero_pd();
        let mut ex1 = _mm_setzero_pd();
        let mut ex2 = _mm_setzero_pd();
        let mut ex0_256 = _mm256_setzero_pd();
        let mut ex1_256 = _mm256_setzero_pd();
        let mut ex2_256 = _mm256_setzero_pd();

        let (ps01, ps23, ps45, ps67, ps89) = if can_m10 && APPLY {
            (
                _mm256_loadu_pd(src_p),
                _mm256_loadu_pd(src_p.add(4)),
                _mm256_loadu_pd(src_p.add(8)),
                _mm256_loadu_pd(src_p.add(12)),
                _mm256_loadu_pd(src_p.add(16)),
            )
        } else {
            let z = _mm256_setzero_pd();
            (z, z, z, z, z)
        };
        let mut as01 = _mm256_setzero_pd();
        let mut as23 = _mm256_setzero_pd();
        let mut as45 = _mm256_setzero_pd();
        let mut as67 = _mm256_setzero_pd();
        let mut as89 = _mm256_setzero_pd();
        let mut used_m10 = false;

        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            if can_m10 && len == 10 {
                let c1_0 = *sc_p.add(r0 * 3 + 1) as usize;
                let mut ok10 = c1_0 + 19 < st.m;
                if ok10 {
                    for kk in 0..10usize {
                        let b = (r0 + kk) * 3;
                        if *sc_p.add(b) != kk as u32 || *sc_p.add(b + 1) != (c1_0 + kk * 2) as u32 {
                            ok10 = false;
                            break;
                        }
                    }
                }
                if ok10 {
                    used_m10 = true;
                    if do_pref && s + 2 < segs_end {
                        let nr0 = *seg_off_p.add(s + 2) as usize;
                        if nr0 < row_end {
                            let nc1 = *sc_p.add(nr0 * 3 + 1) as usize * 2;
                            if nc1 + 40 <= st.m * 2 {
                                if APPLY {
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 8).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 16).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 24).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 32).cast::<i8>());
                                }
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 8).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 16).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 24).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 32).cast::<i8>());
                            }
                        }
                    }
                    let ones_128 = _mm_set1_pd(1.0);
                    let (v01, v23, v45, v67, v89) = if APPLY {
                        let sp = src_p.add(c1_0 * 2);
                        macro_rules! load_pair {
                            ($off:expr, $ps:expr, $ra:expr, $rb:expr) => {{
                                let xa = _mm_load1_pd(sv_p.add($ra * 3 + 2));
                                let xb = _mm_load1_pd(sv_p.add($rb * 3 + 2));
                                let xab = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(xa), xb);
                                let q = _mm512_loadu_pd(sp.add($off));
                                let shuf = _mm512_shuffle_f64x2::<0xD8>(q, q);
                                let icpt = _mm512_castpd512_pd256(shuf);
                                let slp = _mm512_extractf64x4_pd::<1>(shuf);
                                _mm256_fmadd_pd(slp, xab, _mm256_add_pd($ps, icpt))
                            }};
                        }
                        (
                            load_pair!(0, ps01, r0, r0 + 1),
                            load_pair!(8, ps23, r0 + 2, r0 + 3),
                            load_pair!(16, ps45, r0 + 4, r0 + 5),
                            load_pair!(24, ps67, r0 + 6, r0 + 7),
                            load_pair!(32, ps89, r0 + 8, r0 + 9),
                        )
                    } else {
                        let sp = src_p.add(r0 * 2);
                        (
                            _mm256_loadu_pd(sp),
                            _mm256_loadu_pd(sp.add(4)),
                            _mm256_loadu_pd(sp.add(8)),
                            _mm256_loadu_pd(sp.add(12)),
                            _mm256_loadu_pd(sp.add(16)),
                        )
                    };

                    if STATS {
                        ex0_256 = _mm256_fmadd_pd(v01, v01, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v23, v23, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v45, v45, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v67, v67, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v89, v89, ex0_256);
                        ex1_256 = _mm256_add_pd(ex1_256, _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(v01, v23), _mm256_add_pd(v45, v67)), v89));
                    }

                    let sum256 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(v01, v23), _mm256_add_pd(v45, v67)), v89);
                    let sum128 = _mm_add_pd(_mm256_castpd256_pd128(sum256), _mm256_extractf128_pd::<1>(sum256));
                    let mv128 = _mm_mul_pd(sum128, _mm_set1_pd(*minv_p.add(s)));
                    let mv256 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(mv128), mv128);

                    let z01 = _mm256_sub_pd(v01, mv256);
                    let z23 = _mm256_sub_pd(v23, mv256);
                    let z45 = _mm256_sub_pd(v45, mv256);
                    let z67 = _mm256_sub_pd(v67, mv256);
                    let z89 = _mm256_sub_pd(v89, mv256);

                    if STATS {
                        ex2_256 = _mm256_fmadd_pd(z01, z01, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z23, z23, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z45, z45, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z67, z67, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z89, z89, ex2_256);
                    }

                    as01 = _mm256_add_pd(as01, z01);
                    as23 = _mm256_add_pd(as23, z23);
                    as45 = _mm256_add_pd(as45, z45);
                    as67 = _mm256_add_pd(as67, z67);
                    as89 = _mm256_add_pd(as89, z89);

                    let ap = acc_p.add(c1_0 * 2);
                    macro_rules! scatter_pair {
                        ($off:expr, $zab:expr, $ra:expr, $rb:expr) => {{
                            let xa = _mm_load1_pd(sv_p.add($ra * 3 + 2));
                            let xb = _mm_load1_pd(sv_p.add($rb * 3 + 2));
                            let sc_lo = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(ones_128), xa);
                            let sc_hi = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(ones_128), xb);
                            let sc512 = _mm512_insertf64x4::<1>(_mm512_castpd256_pd512(sc_lo), sc_hi);
                            let z512 = _mm512_castpd256_pd512($zab);
                            let z_dup = _mm512_shuffle_f64x2::<0x50>(z512, z512);
                            let p = ap.add($off);
                            _mm512_storeu_pd(p, _mm512_fmadd_pd(sc512, z_dup, _mm512_loadu_pd(p)));
                        }};
                    }
                    scatter_pair!(0, z01, r0, r0 + 1);
                    scatter_pair!(8, z23, r0 + 2, r0 + 3);
                    scatter_pair!(16, z45, r0 + 4, r0 + 5);
                    scatter_pair!(24, z67, r0 + 6, r0 + 7);
                    scatter_pair!(32, z89, r0 + 8, r0 + 9);
                    continue;
                }
            }
            assert!(len <= d_cap);

            let mut mv = _mm_setzero_pd();
            let pref_ok = do_pref && r1 + 16 <= row_end;
            macro_rules! p1_body {
                ($use_pref:expr) => {
                    for kk in 0..len {
                        let i = r0 + kk;
                        let v = if APPLY {
                            if $use_pref {
                                let c1_pf = if R_IS_2 {
                                    *sc_p.add((i + 16) * 3 + 1) as usize * 2
                                } else {
                                    *sc_p.add((i + 16) * 3 + 1) as usize * r + j0
                                };
                                _mm_prefetch::<_MM_HINT_T0>(src_p.add(c1_pf).cast::<i8>());
                            }
                            let base = i * 3;
                            if K3_ICPT_PAIR {
                                let c0 = *sc_p.add(base) as usize;
                                let c1 = *sc_p.add(base + 1) as usize;
                                let x2 = *sv_p.add(base + 2);
                                if R_IS_2 {
                                    let p1 = src_p.add(c1 * 2);
                                    let u = _mm_add_pd(_mm_loadu_pd(src_p.add(c0 * 2)), _mm_loadu_pd(p1));
                                    _mm_fmadd_pd(_mm_loadu_pd(p1.add(2)), _mm_set1_pd(x2), u)
                                } else {
                                    let u = _mm_add_pd(_mm_loadu_pd(src_p.add(c0 * r + j0)), _mm_loadu_pd(src_p.add(c1 * r + j0)));
                                    _mm_fmadd_pd(_mm_loadu_pd(src_p.add((c1 + 1) * r + j0)), _mm_set1_pd(x2), u)
                                }
                            } else {
                                let c0 = if R_IS_2 { *sc_p.add(base) as usize * 2 } else { *sc_p.add(base) as usize * r + j0 };
                                let c1 = if R_IS_2 { *sc_p.add(base + 1) as usize * 2 } else { *sc_p.add(base + 1) as usize * r + j0 };
                                let c2 = if R_IS_2 { *sc_p.add(base + 2) as usize * 2 } else { *sc_p.add(base + 2) as usize * r + j0 };
                                let x0 = *sv_p.add(base);
                                let x1 = *sv_p.add(base + 1);
                                let x2 = *sv_p.add(base + 2);
                                let mut u = _mm_mul_pd(_mm_loadu_pd(src_p.add(c0)), _mm_set1_pd(x0));
                                u = _mm_fmadd_pd(_mm_loadu_pd(src_p.add(c1)), _mm_set1_pd(x1), u);
                                _mm_fmadd_pd(_mm_loadu_pd(src_p.add(c2)), _mm_set1_pd(x2), u)
                            }
                        } else if R_IS_2 {
                            _mm_loadu_pd(src_p.add(i * 2))
                        } else {
                            _mm_loadu_pd(src_p.add(i * r + j0))
                        };
                        mv = _mm_add_pd(mv, v);
                        if STATS {
                            ex0 = _mm_fmadd_pd(v, v, ex0);
                            ex1 = _mm_add_pd(ex1, v);
                        }
                        _mm_storeu_pd(d_ptr.add(kk * 2), v);
                    }
                };
            }
            if APPLY && pref_ok {
                p1_body!(true);
            } else {
                p1_body!(false);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            macro_rules! p2_body {
                ($use_pref:expr) => {
                    for kk in 0..len {
                        let i = r0 + kk;
                        if $use_pref {
                            let c1_pf = *sc_p.add((i + 16) * 3 + 1) as usize * 2;
                            _mm_prefetch::<_MM_HINT_T0>(acc_p.add(c1_pf).cast::<i8>());
                        }
                        let z = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                        if STATS {
                            ex2 = _mm_fmadd_pd(z, z, ex2);
                        }
                        let base = i * 3;
                        if K3_ICPT_PAIR {
                            let c0 = *sc_p.add(base) as usize * 2;
                            let c1 = *sc_p.add(base + 1) as usize * 2;
                            let x2 = *sv_p.add(base + 2);
                            let a0 = acc_p.add(c0);
                            _mm_storeu_pd(a0, _mm_add_pd(_mm_loadu_pd(a0), z));
                            let a1 = acc_p.add(c1);
                            _mm_storeu_pd(a1, _mm_add_pd(_mm_loadu_pd(a1), z));
                            let a2 = a1.add(2);
                            _mm_storeu_pd(a2, _mm_fmadd_pd(_mm_set1_pd(x2), z, _mm_loadu_pd(a2)));
                        } else {
                            let c0 = *sc_p.add(base) as usize * 2;
                            let c1 = *sc_p.add(base + 1) as usize * 2;
                            let c2 = *sc_p.add(base + 2) as usize * 2;
                            let x0 = *sv_p.add(base);
                            let x1 = *sv_p.add(base + 1);
                            let x2 = *sv_p.add(base + 2);
                            let a0 = acc_p.add(c0);
                            _mm_storeu_pd(a0, _mm_fmadd_pd(_mm_set1_pd(x0), z, _mm_loadu_pd(a0)));
                            let a1 = acc_p.add(c1);
                            _mm_storeu_pd(a1, _mm_fmadd_pd(_mm_set1_pd(x1), z, _mm_loadu_pd(a1)));
                            let a2 = acc_p.add(c2);
                            _mm_storeu_pd(a2, _mm_fmadd_pd(_mm_set1_pd(x2), z, _mm_loadu_pd(a2)));
                        }
                    }
                };
            }
            if pref_ok {
                p2_body!(true);
            } else {
                p2_body!(false);
            }
        }
        if used_m10 {
            _mm256_storeu_pd(acc_p, _mm256_add_pd(_mm256_loadu_pd(acc_p), as01));
            _mm256_storeu_pd(acc_p.add(4), _mm256_add_pd(_mm256_loadu_pd(acc_p.add(4)), as23));
            _mm256_storeu_pd(acc_p.add(8), _mm256_add_pd(_mm256_loadu_pd(acc_p.add(8)), as45));
            _mm256_storeu_pd(acc_p.add(12), _mm256_add_pd(_mm256_loadu_pd(acc_p.add(12)), as67));
            _mm256_storeu_pd(acc_p.add(16), _mm256_add_pd(_mm256_loadu_pd(acc_p.add(16)), as89));
            if STATS {
                ex0 = _mm_add_pd(ex0, _mm_add_pd(_mm256_castpd256_pd128(ex0_256), _mm256_extractf128_pd::<1>(ex0_256)));
                ex1 = _mm_add_pd(ex1, _mm_add_pd(_mm256_castpd256_pd128(ex1_256), _mm256_extractf128_pd::<1>(ex1_256)));
                ex2 = _mm_add_pd(ex2, _mm_add_pd(_mm256_castpd256_pd128(ex2_256), _mm256_extractf128_pd::<1>(ex2_256)));
            }
        }
        if STATS {
            _mm_storeu_pd(ex[0].as_mut_ptr(), ex0);
            _mm_storeu_pd(ex[1].as_mut_ptr(), ex1);
            _mm_storeu_pd(ex[2].as_mut_ptr(), ex2);
        }
    }
    ex
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn seg_task_w2_k3_unit_fused_avx2<const APPLY: bool, const STATS: bool, const K3_ICPT_PAIR: bool, const R_IS_2: bool>(
    st: &SlopeStructure,
    segs: Range<usize>,
    src: &[f64],
    r: usize,
    j0: usize,
    sc: &[u32],
    sv: &[f64],
    seg_off: &[u32],
    minv: &[f64],
    d_ptr: *mut f64,
    d_cap: usize,
    acc: &mut [f64],
) -> [[f64; 2]; 3] {
    use std::arch::x86_64::*;

    let mut ex = [[0.0f64; 2]; 3];
    if segs.start >= segs.end {
        return ex;
    }
    let row_end = seg_off[segs.end] as usize;
    assert!(
        st.k == 3
            && r >= j0 + 2
            && (!R_IS_2 || (r == 2 && j0 == 0))
            && sc.len() == st.n * 3
            && sv.len() == st.n * 3
            && acc.len() >= st.m * 2
            && seg_off.len() > segs.end
            && minv.len() >= segs.end
            && row_end <= st.n
            && (if APPLY { src.len() >= st.m * r } else { src.len() >= st.n * r })
    );

    let src_p = src.as_ptr();
    let sc_p = sc.as_ptr();
    let sv_p = sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let acc_p = acc.as_mut_ptr();
    let do_pref = st.m >= 4_096;
    let can_m10 = K3_ICPT_PAIR && R_IS_2 && st.blocks[0].g == 10 && st.blocks[0].off == 0 && st.m >= 20;
    let segs_end = segs.end;

    // SAFETY: bounds checked above; `SlopeStructure` builds all `sc` coordinates `< st.m`, and under `K3_ICPT_PAIR`
    // slot 0 has `sv == 1.0`, slot 1 has `sv == 1.0`, and slot 2 has `sc[base + 2] == sc[base + 1] + 1 < st.m`.
    unsafe {
        let mut ex0 = _mm_setzero_pd();
        let mut ex1 = _mm_setzero_pd();
        let mut ex2 = _mm_setzero_pd();
        let mut ex0_256 = _mm256_setzero_pd();
        let mut ex1_256 = _mm256_setzero_pd();
        let mut ex2_256 = _mm256_setzero_pd();
        let mut acc_small = [0.0f64; 20];
        let as_p = acc_small.as_mut_ptr();
        let mut used_m10 = false;

        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            if can_m10 && len == 10 {
                let c1_0 = *sc_p.add(r0 * 3 + 1) as usize;
                let mut ok10 = c1_0 + 19 < st.m;
                if ok10 {
                    for kk in 0..10usize {
                        let b = (r0 + kk) * 3;
                        if *sc_p.add(b) != kk as u32 || *sc_p.add(b + 1) != (c1_0 + kk * 2) as u32 {
                            ok10 = false;
                            break;
                        }
                    }
                }
                if ok10 {
                    used_m10 = true;
                    if do_pref && s + 2 < segs_end {
                        let nr0 = *seg_off_p.add(s + 2) as usize;
                        if nr0 < row_end {
                            let nc1 = *sc_p.add(nr0 * 3 + 1) as usize * 2;
                            if nc1 + 40 <= st.m * 2 {
                                if APPLY {
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 8).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 16).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 24).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(src_p.add(nc1 + 32).cast::<i8>());
                                }
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 8).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 16).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 24).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(acc_p.add(nc1 + 32).cast::<i8>());
                            }
                        }
                    }
                    let x0 = *sv_p.add(r0 * 3 + 2);
                    let x1 = *sv_p.add((r0 + 1) * 3 + 2);
                    let x2 = *sv_p.add((r0 + 2) * 3 + 2);
                    let x3 = *sv_p.add((r0 + 3) * 3 + 2);
                    let x4 = *sv_p.add((r0 + 4) * 3 + 2);
                    let x5 = *sv_p.add((r0 + 5) * 3 + 2);
                    let x6 = *sv_p.add((r0 + 6) * 3 + 2);
                    let x7 = *sv_p.add((r0 + 7) * 3 + 2);
                    let x8 = *sv_p.add((r0 + 8) * 3 + 2);
                    let x9 = *sv_p.add((r0 + 9) * 3 + 2);

                    let (v01, v23, v45, v67, v89) = if APPLY {
                        let sp = src_p.add(c1_0 * 2);
                        macro_rules! load_pair_avx2 {
                            ($ps_off:expr, $sp_off:expr, $xa:expr, $xb:expr) => {{
                                let ia = _mm_loadu_pd(sp.add($sp_off));
                                let sa = _mm_loadu_pd(sp.add($sp_off + 2));
                                let ib = _mm_loadu_pd(sp.add($sp_off + 4));
                                let sb = _mm_loadu_pd(sp.add($sp_off + 6));
                                let icpt = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(ia), ib);
                                let slp = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(sa), sb);
                                let ps = _mm256_loadu_pd(src_p.add($ps_off));
                                let xab = _mm256_set_pd($xb, $xb, $xa, $xa);
                                _mm256_fmadd_pd(slp, xab, _mm256_add_pd(ps, icpt))
                            }};
                        }
                        (
                            load_pair_avx2!(0, 0, x0, x1),
                            load_pair_avx2!(4, 8, x2, x3),
                            load_pair_avx2!(8, 16, x4, x5),
                            load_pair_avx2!(12, 24, x6, x7),
                            load_pair_avx2!(16, 32, x8, x9),
                        )
                    } else {
                        let sp = src_p.add(r0 * 2);
                        (
                            _mm256_loadu_pd(sp),
                            _mm256_loadu_pd(sp.add(4)),
                            _mm256_loadu_pd(sp.add(8)),
                            _mm256_loadu_pd(sp.add(12)),
                            _mm256_loadu_pd(sp.add(16)),
                        )
                    };

                    if STATS {
                        ex0_256 = _mm256_fmadd_pd(v01, v01, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v23, v23, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v45, v45, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v67, v67, ex0_256);
                        ex0_256 = _mm256_fmadd_pd(v89, v89, ex0_256);
                        ex1_256 = _mm256_add_pd(ex1_256, _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(v01, v23), _mm256_add_pd(v45, v67)), v89));
                    }

                    let sum256 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(v01, v23), _mm256_add_pd(v45, v67)), v89);
                    let sum128 = _mm_add_pd(_mm256_castpd256_pd128(sum256), _mm256_extractf128_pd::<1>(sum256));
                    let mv128 = _mm_mul_pd(sum128, _mm_set1_pd(*minv_p.add(s)));
                    let mv256 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(mv128), mv128);

                    let z01 = _mm256_sub_pd(v01, mv256);
                    let z23 = _mm256_sub_pd(v23, mv256);
                    let z45 = _mm256_sub_pd(v45, mv256);
                    let z67 = _mm256_sub_pd(v67, mv256);
                    let z89 = _mm256_sub_pd(v89, mv256);

                    if STATS {
                        ex2_256 = _mm256_fmadd_pd(z01, z01, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z23, z23, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z45, z45, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z67, z67, ex2_256);
                        ex2_256 = _mm256_fmadd_pd(z89, z89, ex2_256);
                    }

                    _mm256_storeu_pd(as_p, _mm256_add_pd(_mm256_loadu_pd(as_p), z01));
                    _mm256_storeu_pd(as_p.add(4), _mm256_add_pd(_mm256_loadu_pd(as_p.add(4)), z23));
                    _mm256_storeu_pd(as_p.add(8), _mm256_add_pd(_mm256_loadu_pd(as_p.add(8)), z45));
                    _mm256_storeu_pd(as_p.add(12), _mm256_add_pd(_mm256_loadu_pd(as_p.add(12)), z67));
                    _mm256_storeu_pd(as_p.add(16), _mm256_add_pd(_mm256_loadu_pd(as_p.add(16)), z89));

                    let ap = acc_p.add(c1_0 * 2);
                    macro_rules! scatter_pair_avx2 {
                        ($off:expr, $zab:expr, $xa:expr, $xb:expr) => {{
                            let za = _mm256_castpd256_pd128($zab);
                            let zb = _mm256_extractf128_pd::<1>($zab);
                            let p = ap.add($off);
                            _mm_storeu_pd(p, _mm_add_pd(_mm_loadu_pd(p), za));
                            _mm_storeu_pd(p.add(2), _mm_fmadd_pd(_mm_set1_pd($xa), za, _mm_loadu_pd(p.add(2))));
                            _mm_storeu_pd(p.add(4), _mm_add_pd(_mm_loadu_pd(p.add(4)), zb));
                            _mm_storeu_pd(p.add(6), _mm_fmadd_pd(_mm_set1_pd($xb), zb, _mm_loadu_pd(p.add(6))));
                        }};
                    }
                    scatter_pair_avx2!(0, z01, x0, x1);
                    scatter_pair_avx2!(8, z23, x2, x3);
                    scatter_pair_avx2!(16, z45, x4, x5);
                    scatter_pair_avx2!(24, z67, x6, x7);
                    scatter_pair_avx2!(32, z89, x8, x9);
                    continue;
                }
            }
            assert!(len <= d_cap);

            let mut mv = _mm_setzero_pd();
            let pref_ok = do_pref && r1 + 16 <= row_end;
            macro_rules! p1_body {
                ($use_pref:expr) => {
                    for kk in 0..len {
                        let i = r0 + kk;
                        let v = if APPLY {
                            if $use_pref {
                                let c1_pf = if R_IS_2 {
                                    *sc_p.add((i + 16) * 3 + 1) as usize * 2
                                } else {
                                    *sc_p.add((i + 16) * 3 + 1) as usize * r + j0
                                };
                                _mm_prefetch::<_MM_HINT_T0>(src_p.add(c1_pf).cast::<i8>());
                            }
                            let base = i * 3;
                            if K3_ICPT_PAIR {
                                let c0 = *sc_p.add(base) as usize;
                                let c1 = *sc_p.add(base + 1) as usize;
                                let x2 = *sv_p.add(base + 2);
                                if R_IS_2 {
                                    let p1 = src_p.add(c1 * 2);
                                    let u = _mm_add_pd(_mm_loadu_pd(src_p.add(c0 * 2)), _mm_loadu_pd(p1));
                                    _mm_fmadd_pd(_mm_loadu_pd(p1.add(2)), _mm_set1_pd(x2), u)
                                } else {
                                    let u = _mm_add_pd(_mm_loadu_pd(src_p.add(c0 * r + j0)), _mm_loadu_pd(src_p.add(c1 * r + j0)));
                                    _mm_fmadd_pd(_mm_loadu_pd(src_p.add((c1 + 1) * r + j0)), _mm_set1_pd(x2), u)
                                }
                            } else {
                                let c0 = if R_IS_2 { *sc_p.add(base) as usize * 2 } else { *sc_p.add(base) as usize * r + j0 };
                                let c1 = if R_IS_2 { *sc_p.add(base + 1) as usize * 2 } else { *sc_p.add(base + 1) as usize * r + j0 };
                                let c2 = if R_IS_2 { *sc_p.add(base + 2) as usize * 2 } else { *sc_p.add(base + 2) as usize * r + j0 };
                                let x0 = *sv_p.add(base);
                                let x1 = *sv_p.add(base + 1);
                                let x2 = *sv_p.add(base + 2);
                                let mut u = _mm_mul_pd(_mm_loadu_pd(src_p.add(c0)), _mm_set1_pd(x0));
                                u = _mm_fmadd_pd(_mm_loadu_pd(src_p.add(c1)), _mm_set1_pd(x1), u);
                                _mm_fmadd_pd(_mm_loadu_pd(src_p.add(c2)), _mm_set1_pd(x2), u)
                            }
                        } else if R_IS_2 {
                            _mm_loadu_pd(src_p.add(i * 2))
                        } else {
                            _mm_loadu_pd(src_p.add(i * r + j0))
                        };
                        mv = _mm_add_pd(mv, v);
                        if STATS {
                            ex0 = _mm_fmadd_pd(v, v, ex0);
                            ex1 = _mm_add_pd(ex1, v);
                        }
                        _mm_storeu_pd(d_ptr.add(kk * 2), v);
                    }
                };
            }
            if APPLY && pref_ok {
                p1_body!(true);
            } else {
                p1_body!(false);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            macro_rules! p2_body {
                ($use_pref:expr) => {
                    for kk in 0..len {
                        let i = r0 + kk;
                        if $use_pref {
                            let c1_pf = *sc_p.add((i + 16) * 3 + 1) as usize * 2;
                            _mm_prefetch::<_MM_HINT_T0>(acc_p.add(c1_pf).cast::<i8>());
                        }
                        let z = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                        if STATS {
                            ex2 = _mm_fmadd_pd(z, z, ex2);
                        }
                        let base = i * 3;
                        if K3_ICPT_PAIR {
                            let c0 = *sc_p.add(base) as usize * 2;
                            let c1 = *sc_p.add(base + 1) as usize * 2;
                            let x2 = *sv_p.add(base + 2);
                            let a0 = acc_p.add(c0);
                            _mm_storeu_pd(a0, _mm_add_pd(_mm_loadu_pd(a0), z));
                            let a1 = acc_p.add(c1);
                            _mm_storeu_pd(a1, _mm_add_pd(_mm_loadu_pd(a1), z));
                            let a2 = a1.add(2);
                            _mm_storeu_pd(a2, _mm_fmadd_pd(_mm_set1_pd(x2), z, _mm_loadu_pd(a2)));
                        } else {
                            let c0 = *sc_p.add(base) as usize * 2;
                            let c1 = *sc_p.add(base + 1) as usize * 2;
                            let c2 = *sc_p.add(base + 2) as usize * 2;
                            let x0 = *sv_p.add(base);
                            let x1 = *sv_p.add(base + 1);
                            let x2 = *sv_p.add(base + 2);
                            let a0 = acc_p.add(c0);
                            _mm_storeu_pd(a0, _mm_fmadd_pd(_mm_set1_pd(x0), z, _mm_loadu_pd(a0)));
                            let a1 = acc_p.add(c1);
                            _mm_storeu_pd(a1, _mm_fmadd_pd(_mm_set1_pd(x1), z, _mm_loadu_pd(a1)));
                            let a2 = acc_p.add(c2);
                            _mm_storeu_pd(a2, _mm_fmadd_pd(_mm_set1_pd(x2), z, _mm_loadu_pd(a2)));
                        }
                    }
                };
            }
            if pref_ok {
                p2_body!(true);
            } else {
                p2_body!(false);
            }
        }
        if used_m10 {
            for off in (0..20usize).step_by(4) {
                _mm256_storeu_pd(acc_p.add(off), _mm256_add_pd(_mm256_loadu_pd(acc_p.add(off)), _mm256_loadu_pd(as_p.add(off))));
            }
            if STATS {
                ex0 = _mm_add_pd(ex0, _mm_add_pd(_mm256_castpd256_pd128(ex0_256), _mm256_extractf128_pd::<1>(ex0_256)));
                ex1 = _mm_add_pd(ex1, _mm_add_pd(_mm256_castpd256_pd128(ex1_256), _mm256_extractf128_pd::<1>(ex1_256)));
                ex2 = _mm_add_pd(ex2, _mm_add_pd(_mm256_castpd256_pd128(ex2_256), _mm256_extractf128_pd::<1>(ex2_256)));
            }
        }
        if STATS {
            _mm_storeu_pd(ex[0].as_mut_ptr(), ex0);
            _mm_storeu_pd(ex[1].as_mut_ptr(), ex1);
            _mm_storeu_pd(ex[2].as_mut_ptr(), ex2);
        }
    }
    ex
}

#[inline(never)]
fn seg_task<const W: usize, const K: usize, const APPLY: bool, const STATS: bool>(
    ops: SOps,
    segs: Range<usize>,
    ins: &TaskIn,
    acc: &mut [f64],
    zp: Option<&mut [f64]>,
) -> [[f64; W]; 3] {
    let unit = ins.wr.is_none();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support on this CPU.
            return unsafe {
                if unit {
                    seg_task_avx512::<W, K, APPLY, STATS, true>(ops, segs, ins, acc, zp)
                } else {
                    seg_task_avx512::<W, K, APPLY, STATS, false>(ops, segs, ins, acc, zp)
                }
            };
        }
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            return unsafe {
                if unit {
                    seg_task_avx2::<W, K, APPLY, STATS, true>(ops, segs, ins, acc, zp)
                } else {
                    seg_task_avx2::<W, K, APPLY, STATS, false>(ops, segs, ins, acc, zp)
                }
            };
        }
    }
    if unit {
        seg_task_inner::<W, K, APPLY, STATS, true, false, false>(ops, segs, ins, acc, zp)
    } else {
        seg_task_inner::<W, K, APPLY, STATS, false, false, false>(ops, segs, ins, acc, zp)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
unsafe fn seg_task_avx512<const W: usize, const K: usize, const APPLY: bool, const STATS: bool, const UNIT: bool>(
    ops: SOps,
    segs: Range<usize>,
    ins: &TaskIn,
    acc: &mut [f64],
    zp: Option<&mut [f64]>,
) -> [[f64; W]; 3] {
    seg_task_inner::<W, K, APPLY, STATS, UNIT, true, true>(ops, segs, ins, acc, zp)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn seg_task_avx2<const W: usize, const K: usize, const APPLY: bool, const STATS: bool, const UNIT: bool>(
    ops: SOps,
    segs: Range<usize>,
    ins: &TaskIn,
    acc: &mut [f64],
    zp: Option<&mut [f64]>,
) -> [[f64; W]; 3] {
    seg_task_inner::<W, K, APPLY, STATS, UNIT, true, false>(ops, segs, ins, acc, zp)
}

#[inline(always)]
fn seg_task_inner<const W: usize, const K: usize, const APPLY: bool, const STATS: bool, const UNIT: bool, const FMA: bool, const AVX512: bool>(
    ops: SOps,
    segs: Range<usize>,
    ins: &TaskIn,
    acc: &mut [f64],
    mut zp: Option<&mut [f64]>,
) -> [[f64; W]; 3] {
    let TaskIn { src, r, j0, sc, sv, seg_off, minv, wr, nk_acc } = *ins;
    let st = ops.st;
    let k = st.k;
    let nk = nslots::<K>(st);
    let fused = st.e_icpt && st.be == 1;
    let row0 = seg_off[segs.start] as usize;
    let mut ex = [[0.0; W]; 3];
    let mut sg = Seg::<W>::new(st);
    #[cfg(target_arch = "x86_64")]
    if W == 2 && K == 3 && UNIT && FMA && fused && nk_acc == 3 && zp.is_none() {
        let d_cap = sg.d.len();
        let k3_icpt_pair = st.blocks.len() == 2
            && st.blocks[0].b == 1
            && st.blocks[0].icpt
            && st.blocks[0].s0 == 0
            && st.blocks[1].b == 2
            && st.blocks[1].icpt
            && st.blocks[1].s0 == 1;
        let r_is_2 = r == 2 && j0 == 0;
        // SAFETY: `AVX512` / `FMA` verified matching CPU features, `[f64; W]` with `W == 2` is layout-identical to `2 * f64` per element.
        let ex2 = unsafe {
            if AVX512 {
                match (k3_icpt_pair, r_is_2) {
                    (true, true) => seg_task_w2_k3_unit_fused_avx512::<APPLY, STATS, true, true>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (true, false) => seg_task_w2_k3_unit_fused_avx512::<APPLY, STATS, true, false>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (false, true) => seg_task_w2_k3_unit_fused_avx512::<APPLY, STATS, false, true>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (false, false) => seg_task_w2_k3_unit_fused_avx512::<APPLY, STATS, false, false>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                }
            } else {
                match (k3_icpt_pair, r_is_2) {
                    (true, true) => seg_task_w2_k3_unit_fused_avx2::<APPLY, STATS, true, true>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (true, false) => seg_task_w2_k3_unit_fused_avx2::<APPLY, STATS, true, false>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (false, true) => seg_task_w2_k3_unit_fused_avx2::<APPLY, STATS, false, true>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                    (false, false) => seg_task_w2_k3_unit_fused_avx2::<APPLY, STATS, false, false>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc),
                }
            }
        };
        if STATS {
            for r_i in 0..3 {
                ex[r_i][0] = ex2[r_i][0];
                ex[r_i][1] = ex2[r_i][1];
            }
        }
        return ex;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 2 && K == 2 && UNIT && FMA && fused && nk_acc == 2 && zp.is_none() {
        let d_cap = sg.d.len();
        let slot0_icpt = !st.blocks.is_empty() && st.blocks[0].icpt && st.blocks[0].s0 == 0;
        // SAFETY: `FMA` verified AVX2+FMA, `[f64; W]` with `W == 2` is layout-identical to `2 * f64` per element.
        let ex2 = unsafe {
            if slot0_icpt {
                seg_task_w2_k2_unit_fused_fma::<APPLY, STATS, true>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc)
            } else {
                seg_task_w2_k2_unit_fused_fma::<APPLY, STATS, false>(st, segs, src, r, j0, sc, sv, seg_off, minv, sg.d.as_mut_ptr().cast::<f64>(), d_cap, acc)
            }
        };
        if STATS {
            for r_i in 0..3 {
                ex[r_i][0] = ex2[r_i][0];
                ex[r_i][1] = ex2[r_i][1];
            }
        }
        return ex;
    }
    let _ = FMA;
    let Seg { d: dbuf, a, t } = &mut sg;
    let load = |i: usize| -> [f64; W] {
        if APPLY {
            let base = i * k;
            let mut u = [0.0; W];
            for (&c, &x) in sc[base..base + nk].iter().zip(&sv[base..base + nk]) {
                let pr = at::<W>(src, c as usize * r + j0);
                for j in 0..W {
                    u[j] += x * pr[j];
                }
            }
            u
        } else {
            *at::<W>(src, i * r + j0)
        }
    };
    let scatter = |i: usize, z: &[f64; W], acc: &mut [f64]| {
        let base = i * k;
        let mut put = |cnt: usize| {
            for (&c, &x) in sc[base..base + cnt].iter().zip(&sv[base..base + cnt]) {
                let a = at_mut::<W>(acc, c as usize * W);
                for j in 0..W {
                    a[j] += x * z[j];
                }
            }
        };
        // A compile-time slot count when every slot is accumulated.
        if nk_acc == nk { put(nk) } else { put(nk_acc) }
    };
    for s in segs {
        let rows = seg_off[s] as usize..seg_off[s + 1] as usize;
        let d = &mut dbuf[..rows.len()];
        if fused {
            let mut m = [0.0; W];
            for (kk, i) in rows.clone().enumerate() {
                let v = load(i);
                let w = wr.map_or(1.0, |w| w[i]);
                for j in 0..W {
                    m[j] += w * v[j];
                    if STATS {
                        ex[0][j] += w * v[j] * v[j];
                        ex[1][j] += w * v[j];
                    }
                }
                d[kk] = v;
            }
            let inv = minv[s];
            for v in m.iter_mut() {
                *v *= inv;
            }
            for (kk, i) in rows.enumerate() {
                let w = wr.map_or(1.0, |w| w[i]);
                let mut z = d[kk];
                for j in 0..W {
                    let e = z[j] - m[j];
                    if STATS {
                        ex[2][j] += w * e * e;
                    }
                    z[j] = w * e;
                }
                scatter(i, &z, acc);
                if let Some(zp) = zp.as_deref_mut() {
                    *at_mut::<W>(zp, (i - row0) * W) = z;
                }
            }
            continue;
        }
        for (kk, i) in rows.clone().enumerate() {
            let v = load(i);
            if STATS {
                let w = wr.map_or(1.0, |w| w[i]);
                for j in 0..W {
                    ex[0][j] += w * v[j] * v[j];
                    ex[1][j] += w * v[j];
                }
            }
            d[kk] = v;
        }
        ops.seg_project::<W>(s, rows.clone(), d, a, t);
        for (kk, i) in rows.enumerate() {
            let w = wr.map_or(1.0, |w| w[i]);
            let mut z = d[kk];
            for j in 0..W {
                if STATS {
                    ex[2][j] += w * z[j] * z[j];
                }
                z[j] *= w;
            }
            scatter(i, &z, acc);
            if let Some(zp) = zp.as_deref_mut() {
                *at_mut::<W>(zp, (i - row0) * W) = z;
            }
        }
    }
    ex
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn resid_task_w2_k2_unit_fused_fma<const SLOT0_ICPT: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    mut alpha: Option<&mut [f64]>,
    d_ptr: *mut f64,
    d_cap: usize,
) {
    use std::arch::x86_64::*;

    if segs.start >= segs.end {
        return;
    }
    let st = ops.st;
    let s0 = segs.start;
    let n_segs = segs.end - s0;
    let seg_off = &st.seg_off;
    let minv = &ops.ws.minv;
    assert!(seg_off.len() > segs.end && minv.len() >= segs.end);
    let row0 = seg_off[s0] as usize;
    let row_end = seg_off[segs.end] as usize;
    assert!(
        st.k == 2
            && r >= j0 + 2
            && st.sc.len() == st.n * 2
            && st.sv.len() == st.n * 2
            && x.len() >= st.m * r
            && row0 <= row_end
            && row_end <= st.n
            && vs.len() >= (row_end - row0) * r
    );
    let alpha_p: Option<*mut f64> = alpha.as_deref_mut().map(|a| {
        assert!(a.len() >= n_segs * r);
        a.as_mut_ptr()
    });
    let sc_p = st.sc.as_ptr();
    let sv_p = st.sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let x_p = x.as_ptr();
    let vs_p = vs.as_mut_ptr();
    let do_pref = st.m >= 4_096;

    // SAFETY: all slice bounds asserted above and `SlopeStructure` guarantees `sc < st.m`.
    unsafe {
        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            assert!(len <= d_cap);
            let mut mv = _mm_setzero_pd();
            for kk in 0..len {
                let i = r0 + kk;
                if do_pref && i + 16 < row_end {
                    let c1_pf = *sc_p.add((i + 16) * 2 + 1) as usize * r + j0;
                    _mm_prefetch::<_MM_HINT_T0>(x_p.add(c1_pf).cast::<i8>());
                }
                let base = i * 2;
                let c0 = *sc_p.add(base) as usize * r + j0;
                let c1 = *sc_p.add(base + 1) as usize * r + j0;
                let x1 = *sv_p.add(base + 1);
                let u0 = if SLOT0_ICPT {
                    _mm_loadu_pd(x_p.add(c0))
                } else {
                    _mm_mul_pd(_mm_loadu_pd(x_p.add(c0)), _mm_set1_pd(*sv_p.add(base)))
                };
                let u = _mm_fmadd_pd(_mm_loadu_pd(x_p.add(c1)), _mm_set1_pd(x1), u0);
                let dv = _mm_sub_pd(_mm_loadu_pd(vs_p.add((i - row0) * r + j0)), u);
                mv = _mm_add_pd(mv, dv);
                _mm_storeu_pd(d_ptr.add(kk * 2), dv);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            for kk in 0..len {
                let i = r0 + kk;
                let out = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                _mm_storeu_pd(vs_p.add((i - row0) * r + j0), out);
            }
            if let Some(ap) = alpha_p {
                _mm_storeu_pd(ap.add((s - s0) * r + j0), mv);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn resid_task_w2_k3_unit_fused_avx512<const K3_ICPT_PAIR: bool, const R_IS_2: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    mut alpha: Option<&mut [f64]>,
    d_ptr: *mut f64,
    d_cap: usize,
) {
    use std::arch::x86_64::*;

    if segs.start >= segs.end {
        return;
    }
    let st = ops.st;
    let s0 = segs.start;
    let segs_end = segs.end;
    let n_segs = segs_end - s0;
    let seg_off = &st.seg_off;
    let minv = &ops.ws.minv;
    assert!(seg_off.len() > segs_end && minv.len() >= segs_end);
    let row0 = seg_off[s0] as usize;
    let row_end = seg_off[segs_end] as usize;
    assert!(
        st.k == 3
            && r >= j0 + 2
            && (!R_IS_2 || (r == 2 && j0 == 0))
            && st.sc.len() == st.n * 3
            && st.sv.len() == st.n * 3
            && x.len() >= st.m * r
            && row0 <= row_end
            && row_end <= st.n
            && vs.len() >= (row_end - row0) * r
    );
    let alpha_p: Option<*mut f64> = alpha.as_deref_mut().map(|a| {
        assert!(a.len() >= n_segs * r);
        a.as_mut_ptr()
    });
    let sc_p = st.sc.as_ptr();
    let sv_p = st.sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let x_p = x.as_ptr();
    let vs_p = vs.as_mut_ptr();
    let do_pref = st.m >= 4_096;
    let can_m10 = K3_ICPT_PAIR && R_IS_2 && st.blocks[0].g == 10 && st.blocks[0].off == 0 && st.m >= 20;

    // SAFETY: all slice bounds asserted above and `SlopeStructure` guarantees `sc < st.m`.
    unsafe {
        let (ps01, ps23, ps45, ps67, ps89) = if can_m10 {
            (
                _mm256_loadu_pd(x_p),
                _mm256_loadu_pd(x_p.add(4)),
                _mm256_loadu_pd(x_p.add(8)),
                _mm256_loadu_pd(x_p.add(12)),
                _mm256_loadu_pd(x_p.add(16)),
            )
        } else {
            let z = _mm256_setzero_pd();
            (z, z, z, z, z)
        };

        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            if can_m10 && len == 10 {
                let c1_0 = *sc_p.add(r0 * 3 + 1) as usize;
                let mut ok10 = c1_0 + 19 < st.m;
                if ok10 {
                    for kk in 0..10usize {
                        let b = (r0 + kk) * 3;
                        if *sc_p.add(b) != kk as u32 || *sc_p.add(b + 1) != (c1_0 + kk * 2) as u32 {
                            ok10 = false;
                            break;
                        }
                    }
                }
                if ok10 {
                    if do_pref && s + 2 < segs_end {
                        let nr0 = *seg_off_p.add(s + 2) as usize;
                        if nr0 < row_end {
                            let nc1 = *sc_p.add(nr0 * 3 + 1) as usize * 2;
                            if nc1 + 40 <= st.m * 2 {
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 8).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 16).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 24).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 32).cast::<i8>());
                            }
                        }
                    }
                    let xp = x_p.add(c1_0 * 2);
                    let vp = vs_p.add((r0 - row0) * 2);
                    macro_rules! load_d_pair {
                        ($off:expr, $voff:expr, $ps:expr, $rowa:expr, $rowb:expr) => {{
                            let xa = *sv_p.add($rowa * 3 + 2);
                            let xb = *sv_p.add($rowb * 3 + 2);
                            let q = _mm512_loadu_pd(xp.add($off));
                            let shuf = _mm512_shuffle_f64x2::<0xD8>(q, q);
                            let icpt = _mm512_castpd512_pd256(shuf);
                            let slp = _mm512_extractf64x4_pd::<1>(shuf);
                            let u = _mm256_fmadd_pd(slp, _mm256_set_pd(xb, xb, xa, xa), _mm256_add_pd($ps, icpt));
                            _mm256_sub_pd(_mm256_loadu_pd(vp.add($voff)), u)
                        }};
                    }
                    let d01 = load_d_pair!(0, 0, ps01, r0, r0 + 1);
                    let d23 = load_d_pair!(8, 4, ps23, r0 + 2, r0 + 3);
                    let d45 = load_d_pair!(16, 8, ps45, r0 + 4, r0 + 5);
                    let d67 = load_d_pair!(24, 12, ps67, r0 + 6, r0 + 7);
                    let d89 = load_d_pair!(32, 16, ps89, r0 + 8, r0 + 9);

                    let sum256 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d01, d23), _mm256_add_pd(d45, d67)), d89);
                    let sum128 = _mm_add_pd(_mm256_castpd256_pd128(sum256), _mm256_extractf128_pd::<1>(sum256));
                    let mv128 = _mm_mul_pd(sum128, _mm_set1_pd(*minv_p.add(s)));
                    let mv256 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(mv128), mv128);

                    _mm256_storeu_pd(vp, _mm256_sub_pd(d01, mv256));
                    _mm256_storeu_pd(vp.add(4), _mm256_sub_pd(d23, mv256));
                    _mm256_storeu_pd(vp.add(8), _mm256_sub_pd(d45, mv256));
                    _mm256_storeu_pd(vp.add(12), _mm256_sub_pd(d67, mv256));
                    _mm256_storeu_pd(vp.add(16), _mm256_sub_pd(d89, mv256));
                    if let Some(ap) = alpha_p {
                        _mm_storeu_pd(ap.add((s - s0) * 2), mv128);
                    }
                    continue;
                }
            }
            assert!(len <= d_cap);
            let mut mv = _mm_setzero_pd();
            let pref_ok = do_pref && r1 + 16 <= row_end;
            for kk in 0..len {
                let i = r0 + kk;
                if pref_ok {
                    let c1_pf = if R_IS_2 {
                        *sc_p.add((i + 16) * 3 + 1) as usize * 2
                    } else {
                        *sc_p.add((i + 16) * 3 + 1) as usize * r + j0
                    };
                    _mm_prefetch::<_MM_HINT_T0>(x_p.add(c1_pf).cast::<i8>());
                }
                let base = i * 3;
                let u = if K3_ICPT_PAIR {
                    let c0 = *sc_p.add(base) as usize;
                    let c1 = *sc_p.add(base + 1) as usize;
                    let x2 = *sv_p.add(base + 2);
                    if R_IS_2 {
                        let p1 = x_p.add(c1 * 2);
                        let u01 = _mm_add_pd(_mm_loadu_pd(x_p.add(c0 * 2)), _mm_loadu_pd(p1));
                        _mm_fmadd_pd(_mm_loadu_pd(p1.add(2)), _mm_set1_pd(x2), u01)
                    } else {
                        let u01 = _mm_add_pd(_mm_loadu_pd(x_p.add(c0 * r + j0)), _mm_loadu_pd(x_p.add(c1 * r + j0)));
                        _mm_fmadd_pd(_mm_loadu_pd(x_p.add((c1 + 1) * r + j0)), _mm_set1_pd(x2), u01)
                    }
                } else {
                    let c0 = if R_IS_2 { *sc_p.add(base) as usize * 2 } else { *sc_p.add(base) as usize * r + j0 };
                    let c1 = if R_IS_2 { *sc_p.add(base + 1) as usize * 2 } else { *sc_p.add(base + 1) as usize * r + j0 };
                    let c2 = if R_IS_2 { *sc_p.add(base + 2) as usize * 2 } else { *sc_p.add(base + 2) as usize * r + j0 };
                    let x0 = *sv_p.add(base);
                    let x1 = *sv_p.add(base + 1);
                    let x2 = *sv_p.add(base + 2);
                    let mut u0 = _mm_mul_pd(_mm_loadu_pd(x_p.add(c0)), _mm_set1_pd(x0));
                    u0 = _mm_fmadd_pd(_mm_loadu_pd(x_p.add(c1)), _mm_set1_pd(x1), u0);
                    _mm_fmadd_pd(_mm_loadu_pd(x_p.add(c2)), _mm_set1_pd(x2), u0)
                };
                let voff = if R_IS_2 { (i - row0) * 2 } else { (i - row0) * r + j0 };
                let dv = _mm_sub_pd(_mm_loadu_pd(vs_p.add(voff)), u);
                mv = _mm_add_pd(mv, dv);
                _mm_storeu_pd(d_ptr.add(kk * 2), dv);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            for kk in 0..len {
                let i = r0 + kk;
                let voff = if R_IS_2 { (i - row0) * 2 } else { (i - row0) * r + j0 };
                let out = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                _mm_storeu_pd(vs_p.add(voff), out);
            }
            if let Some(ap) = alpha_p {
                let aoff = if R_IS_2 { (s - s0) * 2 } else { (s - s0) * r + j0 };
                _mm_storeu_pd(ap.add(aoff), mv);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn resid_task_w2_k3_unit_fused_avx2<const K3_ICPT_PAIR: bool, const R_IS_2: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    mut alpha: Option<&mut [f64]>,
    d_ptr: *mut f64,
    d_cap: usize,
) {
    use std::arch::x86_64::*;

    if segs.start >= segs.end {
        return;
    }
    let st = ops.st;
    let s0 = segs.start;
    let segs_end = segs.end;
    let n_segs = segs_end - s0;
    let seg_off = &st.seg_off;
    let minv = &ops.ws.minv;
    assert!(seg_off.len() > segs_end && minv.len() >= segs_end);
    let row0 = seg_off[s0] as usize;
    let row_end = seg_off[segs_end] as usize;
    assert!(
        st.k == 3
            && r >= j0 + 2
            && (!R_IS_2 || (r == 2 && j0 == 0))
            && st.sc.len() == st.n * 3
            && st.sv.len() == st.n * 3
            && x.len() >= st.m * r
            && row0 <= row_end
            && row_end <= st.n
            && vs.len() >= (row_end - row0) * r
    );
    let alpha_p: Option<*mut f64> = alpha.as_deref_mut().map(|a| {
        assert!(a.len() >= n_segs * r);
        a.as_mut_ptr()
    });
    let sc_p = st.sc.as_ptr();
    let sv_p = st.sv.as_ptr();
    let seg_off_p = seg_off.as_ptr();
    let minv_p = minv.as_ptr();
    let x_p = x.as_ptr();
    let vs_p = vs.as_mut_ptr();
    let do_pref = st.m >= 4_096;
    let can_m10 = K3_ICPT_PAIR && R_IS_2 && st.blocks[0].g == 10 && st.blocks[0].off == 0 && st.m >= 20;

    // SAFETY: all slice bounds asserted above and `SlopeStructure` guarantees `sc < st.m`.
    unsafe {
        for s in segs {
            let r0 = *seg_off_p.add(s) as usize;
            let r1 = *seg_off_p.add(s + 1) as usize;
            let len = r1 - r0;
            if len == 0 {
                continue;
            }
            if can_m10 && len == 10 {
                let c1_0 = *sc_p.add(r0 * 3 + 1) as usize;
                let mut ok10 = c1_0 + 19 < st.m;
                if ok10 {
                    for kk in 0..10usize {
                        let b = (r0 + kk) * 3;
                        if *sc_p.add(b) != kk as u32 || *sc_p.add(b + 1) != (c1_0 + kk * 2) as u32 {
                            ok10 = false;
                            break;
                        }
                    }
                }
                if ok10 {
                    if do_pref && s + 2 < segs_end {
                        let nr0 = *seg_off_p.add(s + 2) as usize;
                        if nr0 < row_end {
                            let nc1 = *sc_p.add(nr0 * 3 + 1) as usize * 2;
                            if nc1 + 40 <= st.m * 2 {
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 8).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 16).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 24).cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(x_p.add(nc1 + 32).cast::<i8>());
                            }
                        }
                    }
                    let xp = x_p.add(c1_0 * 2);
                    let vp = vs_p.add((r0 - row0) * 2);
                    macro_rules! load_d_pair_avx2 {
                        ($ps_off:expr, $xoff:expr, $rowa:expr, $rowb:expr) => {{
                            let xa = *sv_p.add($rowa * 3 + 2);
                            let xb = *sv_p.add($rowb * 3 + 2);
                            let ia = _mm_loadu_pd(xp.add($xoff));
                            let sa = _mm_loadu_pd(xp.add($xoff + 2));
                            let ib = _mm_loadu_pd(xp.add($xoff + 4));
                            let sb = _mm_loadu_pd(xp.add($xoff + 6));
                            let icpt = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(ia), ib);
                            let slp = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(sa), sb);
                            let ps = _mm256_loadu_pd(x_p.add($ps_off));
                            let u = _mm256_fmadd_pd(slp, _mm256_set_pd(xb, xb, xa, xa), _mm256_add_pd(ps, icpt));
                            _mm256_sub_pd(_mm256_loadu_pd(vp.add($ps_off)), u)
                        }};
                    }
                    let d01 = load_d_pair_avx2!(0, 0, r0, r0 + 1);
                    let d23 = load_d_pair_avx2!(4, 8, r0 + 2, r0 + 3);
                    let d45 = load_d_pair_avx2!(8, 16, r0 + 4, r0 + 5);
                    let d67 = load_d_pair_avx2!(12, 24, r0 + 6, r0 + 7);
                    let d89 = load_d_pair_avx2!(16, 32, r0 + 8, r0 + 9);

                    let sum256 = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(d01, d23), _mm256_add_pd(d45, d67)), d89);
                    let sum128 = _mm_add_pd(_mm256_castpd256_pd128(sum256), _mm256_extractf128_pd::<1>(sum256));
                    let mv128 = _mm_mul_pd(sum128, _mm_set1_pd(*minv_p.add(s)));
                    let mv256 = _mm256_insertf128_pd::<1>(_mm256_castpd128_pd256(mv128), mv128);

                    _mm256_storeu_pd(vp, _mm256_sub_pd(d01, mv256));
                    _mm256_storeu_pd(vp.add(4), _mm256_sub_pd(d23, mv256));
                    _mm256_storeu_pd(vp.add(8), _mm256_sub_pd(d45, mv256));
                    _mm256_storeu_pd(vp.add(12), _mm256_sub_pd(d67, mv256));
                    _mm256_storeu_pd(vp.add(16), _mm256_sub_pd(d89, mv256));
                    if let Some(ap) = alpha_p {
                        _mm_storeu_pd(ap.add((s - s0) * 2), mv128);
                    }
                    continue;
                }
            }
            assert!(len <= d_cap);
            let mut mv = _mm_setzero_pd();
            let pref_ok = do_pref && r1 + 16 <= row_end;
            for kk in 0..len {
                let i = r0 + kk;
                if pref_ok {
                    let c1_pf = if R_IS_2 {
                        *sc_p.add((i + 16) * 3 + 1) as usize * 2
                    } else {
                        *sc_p.add((i + 16) * 3 + 1) as usize * r + j0
                    };
                    _mm_prefetch::<_MM_HINT_T0>(x_p.add(c1_pf).cast::<i8>());
                }
                let base = i * 3;
                let u = if K3_ICPT_PAIR {
                    let c0 = *sc_p.add(base) as usize;
                    let c1 = *sc_p.add(base + 1) as usize;
                    let x2 = *sv_p.add(base + 2);
                    if R_IS_2 {
                        let p1 = x_p.add(c1 * 2);
                        let u01 = _mm_add_pd(_mm_loadu_pd(x_p.add(c0 * 2)), _mm_loadu_pd(p1));
                        _mm_fmadd_pd(_mm_loadu_pd(p1.add(2)), _mm_set1_pd(x2), u01)
                    } else {
                        let u01 = _mm_add_pd(_mm_loadu_pd(x_p.add(c0 * r + j0)), _mm_loadu_pd(x_p.add(c1 * r + j0)));
                        _mm_fmadd_pd(_mm_loadu_pd(x_p.add((c1 + 1) * r + j0)), _mm_set1_pd(x2), u01)
                    }
                } else {
                    let c0 = if R_IS_2 { *sc_p.add(base) as usize * 2 } else { *sc_p.add(base) as usize * r + j0 };
                    let c1 = if R_IS_2 { *sc_p.add(base + 1) as usize * 2 } else { *sc_p.add(base + 1) as usize * r + j0 };
                    let c2 = if R_IS_2 { *sc_p.add(base + 2) as usize * 2 } else { *sc_p.add(base + 2) as usize * r + j0 };
                    let x0 = *sv_p.add(base);
                    let x1 = *sv_p.add(base + 1);
                    let x2 = *sv_p.add(base + 2);
                    let mut u0 = _mm_mul_pd(_mm_loadu_pd(x_p.add(c0)), _mm_set1_pd(x0));
                    u0 = _mm_fmadd_pd(_mm_loadu_pd(x_p.add(c1)), _mm_set1_pd(x1), u0);
                    _mm_fmadd_pd(_mm_loadu_pd(x_p.add(c2)), _mm_set1_pd(x2), u0)
                };
                let voff = if R_IS_2 { (i - row0) * 2 } else { (i - row0) * r + j0 };
                let dv = _mm_sub_pd(_mm_loadu_pd(vs_p.add(voff)), u);
                mv = _mm_add_pd(mv, dv);
                _mm_storeu_pd(d_ptr.add(kk * 2), dv);
            }
            mv = _mm_mul_pd(mv, _mm_set1_pd(*minv_p.add(s)));
            for kk in 0..len {
                let i = r0 + kk;
                let voff = if R_IS_2 { (i - row0) * 2 } else { (i - row0) * r + j0 };
                let out = _mm_sub_pd(_mm_loadu_pd(d_ptr.add(kk * 2)), mv);
                _mm_storeu_pd(vs_p.add(voff), out);
            }
            if let Some(ap) = alpha_p {
                let aoff = if R_IS_2 { (s - s0) * 2 } else { (s - s0) * r + j0 };
                _mm_storeu_pd(ap.add(aoff), mv);
            }
        }
    }
}

/// One task of [`SOps::residualize_rows`] over the segments `segs` (rows of `vs`, columns
/// j0..j0+W of r): v_i <- d_i - h_{E,i}'t with d = v - u(x); writes alpha_E into `alpha` (segment
/// rows of be x r) when given. Not inlined, for the same aliasing reason as [`seg_task`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn resid_task<const W: usize, const K: usize>(ops: SOps, segs: Range<usize>, vs: &mut [f64], r: usize, j0: usize, x: &[f64], alpha: Option<&mut [f64]>) {
    let unit = ops.ws.w_rows.is_none();
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512() {
            // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support on this CPU.
            unsafe {
                if unit {
                    resid_task_avx512::<W, K, true>(ops, segs, vs, r, j0, x, alpha);
                } else {
                    resid_task_avx512::<W, K, false>(ops, segs, vs, r, j0, x, alpha);
                }
            }
            return;
        }
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2 and FMA support on this CPU.
            unsafe {
                if unit {
                    resid_task_avx2::<W, K, true>(ops, segs, vs, r, j0, x, alpha);
                } else {
                    resid_task_avx2::<W, K, false>(ops, segs, vs, r, j0, x, alpha);
                }
            }
            return;
        }
    }
    if unit {
        resid_task_inner::<W, K, true, false, false>(ops, segs, vs, r, j0, x, alpha);
    } else {
        resid_task_inner::<W, K, false, false, false>(ops, segs, vs, r, j0, x, alpha);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn resid_task_avx512<const W: usize, const K: usize, const UNIT: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    alpha: Option<&mut [f64]>,
) {
    resid_task_inner::<W, K, UNIT, true, true>(ops, segs, vs, r, j0, x, alpha);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn resid_task_avx2<const W: usize, const K: usize, const UNIT: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    alpha: Option<&mut [f64]>,
) {
    resid_task_inner::<W, K, UNIT, true, false>(ops, segs, vs, r, j0, x, alpha);
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn resid_task_inner<const W: usize, const K: usize, const UNIT: bool, const FMA: bool, const AVX512: bool>(
    ops: SOps,
    segs: Range<usize>,
    vs: &mut [f64],
    r: usize,
    j0: usize,
    x: &[f64],
    mut alpha: Option<&mut [f64]>,
) {
    let st = ops.st;
    let (sc, sv, seg_off, minv) = (&st.sc[..], &st.sv[..], &st.seg_off[..], &ops.ws.minv[..]);
    let (k, be) = (st.k, st.be);
    let nk = nslots::<K>(st);
    let wr = ops.ws.w_rows.as_deref();
    let fused = st.e_icpt && be == 1;
    let mut sg = Seg::<W>::new(st);
    #[cfg(target_arch = "x86_64")]
    if W == 2 && K == 3 && UNIT && FMA && fused {
        let d_cap = sg.d.len();
        let k3_icpt_pair = st.blocks.len() == 2
            && st.blocks[0].b == 1
            && st.blocks[0].icpt
            && st.blocks[0].s0 == 0
            && st.blocks[1].b == 2
            && st.blocks[1].icpt
            && st.blocks[1].s0 == 1;
        let r_is_2 = r == 2 && j0 == 0;
        // SAFETY: `AVX512` / `FMA` verified matching CPU features, `[f64; W]` with `W == 2` is layout-identical to `2 * f64` per element.
        unsafe {
            if AVX512 {
                match (k3_icpt_pair, r_is_2) {
                    (true, true) => resid_task_w2_k3_unit_fused_avx512::<true, true>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (true, false) => resid_task_w2_k3_unit_fused_avx512::<true, false>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (false, true) => resid_task_w2_k3_unit_fused_avx512::<false, true>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (false, false) => resid_task_w2_k3_unit_fused_avx512::<false, false>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                }
            } else {
                match (k3_icpt_pair, r_is_2) {
                    (true, true) => resid_task_w2_k3_unit_fused_avx2::<true, true>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (true, false) => resid_task_w2_k3_unit_fused_avx2::<true, false>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (false, true) => resid_task_w2_k3_unit_fused_avx2::<false, true>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                    (false, false) => resid_task_w2_k3_unit_fused_avx2::<false, false>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap),
                }
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if W == 2 && K == 2 && UNIT && FMA && fused {
        let d_cap = sg.d.len();
        let slot0_icpt = !st.blocks.is_empty() && st.blocks[0].icpt && st.blocks[0].s0 == 0;
        // SAFETY: `FMA` verified AVX2+FMA, `[f64; W]` with `W == 2` is layout-identical to `2 * f64` per element.
        unsafe {
            if slot0_icpt {
                resid_task_w2_k2_unit_fused_fma::<true>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap);
            } else {
                resid_task_w2_k2_unit_fused_fma::<false>(ops, segs, vs, r, j0, x, alpha, sg.d.as_mut_ptr().cast::<f64>(), d_cap);
            }
        }
        return;
    }
    let _ = FMA;
    let (s0, row0) = (segs.start, seg_off[segs.start] as usize);
    let load = |vs: &[f64], i: usize| -> [f64; W] {
        let mut d = *at::<W>(vs, (i - row0) * r + j0);
        let base = i * k;
        let mut u = [0.0; W];
        for (&c, &h) in sc[base..base + nk].iter().zip(&sv[base..base + nk]) {
            let pr = at::<W>(x, c as usize * r + j0);
            for j in 0..W {
                u[j] += h * pr[j];
            }
        }
        for j in 0..W {
            d[j] -= u[j];
        }
        d
    };
    let Seg { d: dbuf, a: pa, t } = &mut sg;
    for s in segs {
        let rows = seg_off[s] as usize..seg_off[s + 1] as usize;
        let d = &mut dbuf[..rows.len()];
        if fused {
            // Intercept-only E: t = sum w d / sum w.
            let mut m = [0.0; W];
            for (kk, i) in rows.clone().enumerate() {
                let dv = load(vs, i);
                let w = wr.map_or(1.0, |w| w[i]);
                for j in 0..W {
                    m[j] += w * dv[j];
                }
                d[kk] = dv;
            }
            let inv = minv[s];
            for v in m.iter_mut() {
                *v *= inv;
            }
            for (kk, i) in rows.enumerate() {
                let out = at_mut::<W>(vs, (i - row0) * r + j0);
                for j in 0..W {
                    out[j] = d[kk][j] - m[j];
                }
            }
            t[0] = m;
        } else {
            for (kk, i) in rows.clone().enumerate() {
                d[kk] = load(vs, i);
            }
            ops.seg_project::<W>(s, rows.clone(), d, pa, t);
            for (kk, i) in rows.enumerate() {
                *at_mut::<W>(vs, (i - row0) * r + j0) = d[kk];
            }
        }
        if let Some(a) = alpha.as_deref_mut() {
            for (l, tl) in t.iter().enumerate() {
                let at0 = ((s - s0) * be + l) * r + j0;
                a[at0..at0 + W].copy_from_slice(tl);
            }
        }
    }
}

/// Calls `$s.$f::<W, K>(args)` with the column-group width W = `$w` in 1..=[`MAX_W`] as a
/// compile-time constant (the per-row loops unroll into registers).
macro_rules! by_width {
    ($w:expr, $k:tt, $s:ident . $f:ident ( $($a:expr),* )) => {
        match $w {
            1 => $s.$f::<1, $k>($($a),*),
            2 => $s.$f::<2, $k>($($a),*),
            3 => $s.$f::<3, $k>($($a),*),
            4 => $s.$f::<4, $k>($($a),*),
            5 => $s.$f::<5, $k>($($a),*),
            6 => $s.$f::<6, $k>($($a),*),
            7 => $s.$f::<7, $k>($($a),*),
            8 => $s.$f::<8, $k>($($a),*),
            9 => $s.$f::<9, $k>($($a),*),
            10 => $s.$f::<10, $k>($($a),*),
            11 => $s.$f::<11, $k>($($a),*),
            12 => $s.$f::<12, $k>($($a),*),
            w => unreachable!("column group of width {w}"),
        }
    };
}

/// [`by_width`] with K = `$k` design slots as a compile-time constant for 1 <= K <= 4 (K = 0:
/// the slot count is read at run time).
macro_rules! by_shape {
    ($w:expr, $k:expr, $s:ident . $f:ident ( $($a:expr),* )) => {
        match $k {
            1 => by_width!($w, 1, $s.$f($($a),*)),
            2 => by_width!($w, 2, $s.$f($($a),*)),
            3 => by_width!($w, 3, $s.$f($($a),*)),
            4 => by_width!($w, 4, $s.$f($($a),*)),
            _ => by_width!($w, 0, $s.$f($($a),*)),
        }
    };
}

/// The slot count of a kernel instance for `K` (0 = all slots, read at run time).
#[inline(always)]
fn nslots<const K: usize>(st: &SlopeStructure) -> usize {
    if K == 0 { st.k } else { K }
}

impl SOps<'_> {
    #[inline(always)]
    fn w_at(&self, i: usize) -> f64 {
        match &self.ws.w_rows {
            Some(w) => w[i],
            None => 1.0,
        }
    }

    /// u = sum_q h_{q,i}'P[q, g_q(i)] for the columns j0..j0+W of the m x r block `p`.
    #[inline(always)]
    fn u_row<const W: usize, const K: usize>(&self, i: usize, p: &[f64], r: usize, j0: usize) -> [f64; W] {
        let st = self.st;
        let nk = nslots::<K>(st);
        let (cs, vs) = (&st.sc[i * st.k..i * st.k + nk], &st.sv[i * st.k..i * st.k + nk]);
        let mut u = [0.0; W];
        for (&c, &x) in cs.iter().zip(vs) {
            let pr = at::<W>(p, c as usize * r + j0);
            for j in 0..W {
                u[j] += x * pr[j];
            }
        }
        u
    }

    /// Projects E out of the rows `d` of segment s: t = M_s^+ sum_i w_i h_{E,i} d_i' (be x W, in
    /// `t`) and d_i -= h_{E,i}'t. `a` is scratch (be x W).
    #[inline(always)]
    fn seg_project<const W: usize>(&self, s: usize, rows: Range<usize>, d: &mut [[f64; W]], a: &mut [[f64; W]], t: &mut [[f64; W]]) {
        let (st, ws) = (self.st, self.ws);
        let be = st.be;
        if st.e_icpt && be == 1 {
            // Intercept-only E: t = sum w d / sum w, d_i -= t.
            let mut m = [0.0; W];
            match &ws.w_rows {
                None => {
                    for dr in d.iter() {
                        for j in 0..W {
                            m[j] += dr[j];
                        }
                    }
                }
                Some(w) => {
                    for (dr, &wi) in d.iter().zip(&w[rows]) {
                        for j in 0..W {
                            m[j] += wi * dr[j];
                        }
                    }
                }
            }
            let inv = ws.minv[s];
            for v in m.iter_mut() {
                *v *= inv;
            }
            for dr in d.iter_mut() {
                for j in 0..W {
                    dr[j] -= m[j];
                }
            }
            t[0] = m;
            return;
        }
        a.iter_mut().for_each(|v| *v = [0.0; W]);
        let l0 = usize::from(st.e_icpt);
        for (dr, i) in d.iter().zip(rows.clone()) {
            let w = self.w_at(i);
            if st.e_icpt {
                for j in 0..W {
                    a[0][j] += w * dr[j];
                }
            }
            for (k, &x) in st.he_raw(i).iter().enumerate() {
                let c = w * x;
                for j in 0..W {
                    a[l0 + k][j] += c * dr[j];
                }
            }
        }
        let mv = &ws.minv[s * be * be..(s + 1) * be * be];
        for l in 0..be {
            let mut tr = [0.0; W];
            for l2 in 0..be {
                let c = mv[l * be + l2];
                if c != 0.0 {
                    for j in 0..W {
                        tr[j] += c * a[l2][j];
                    }
                }
            }
            t[l] = tr;
        }
        for (dr, i) in d.iter_mut().zip(rows) {
            if st.e_icpt {
                for j in 0..W {
                    dr[j] -= t[0][j];
                }
            }
            for (k, &x) in st.he_raw(i).iter().enumerate() {
                for j in 0..W {
                    dr[j] -= x * t[l0 + k][j];
                }
            }
        }
    }

    /// Fused pass over the columns j0..j0+W: per segment, row i is loaded (APPLY: u_i from the
    /// m x r block P = `src`; else row i of the n x r block `src`), E is projected out and
    /// z_i = w_i d_i is scattered into those columns of `y` (m x r; fully overwritten there).
    /// With `STATS`, returns [sum wv^2 (W), sum wv (W), sum w*e^2 (W)] of the loaded values v and the
    /// E-residuals e.
    #[allow(clippy::too_many_arguments)]
    fn scatter_pass<const W: usize, const K: usize, const APPLY: bool, const STATS: bool>(
        &self,
        r: usize,
        j0: usize,
        src: &[f64],
        y: &mut [f64],
        sc: &mut PassScratch,
        pool: &Pool,
    ) -> Result<Vec<f64>, RfError> {
        let st = self.st;
        let all = st.accumulates_all(r);
        let macc = if all { st.m } else { st.m_small };
        let nk_acc = if all { st.k } else { st.nslots_small };
        let acc_len = macc * W;
        let tb = st.tasks(acc_len);
        let nt = tb.len() - 1;
        grow(&mut sc.acc, nt * acc_len)?;
        let accs: Vec<&mut [f64]> = if acc_len == 0 { (0..nt).map(|_| &mut [][..]).collect() } else { sc.acc[..nt * acc_len].chunks_mut(acc_len).collect() };
        let zp: Vec<Option<&mut [f64]>> = if all {
            (0..nt).map(|_| None).collect()
        } else {
            grow(&mut sc.zbuf, st.n * W)?;
            let rb: Vec<usize> = tb.iter().map(|&s| st.seg_off[s as usize] as usize * W).collect();
            split_bounds(&mut sc.zbuf[..st.n * W], &rb).into_iter().map(Some).collect()
        };
        let ws = self.ws;
        let run_one = |(t, (acc, zp)): (usize, (&mut [f64], Option<&mut [f64]>))| {
            acc.iter_mut().for_each(|v| *v = 0.0);
            let segs = tb[t] as usize..tb[t + 1] as usize;
            let ins = TaskIn { src, r, j0, sc: &st.sc, sv: &st.sv, seg_off: &st.seg_off, minv: &ws.minv, wr: ws.w_rows.as_deref(), nk_acc };
            seg_task::<W, K, APPLY, STATS>(*self, segs, &ins, acc, zp)
        };
        let extras: Vec<[[f64; W]; 3]> = if pool.threads() <= 1 || nt <= 1 {
            accs.into_iter().zip(zp).enumerate().map(run_one).collect()
        } else {
            pool.install(|| accs.into_par_iter().zip(zp).enumerate().map(run_one).collect())
        };
        // Task-order combine into the columns j0..j0+W of the accumulated coordinates.
        const CB: usize = 1024;
        let accs = &sc.acc[..nt * acc_len];
        if pool.threads() <= 1 || macc <= CB {
            if r == W && j0 == 0 {
                let dst = &mut y[..macc * W];
                dst.fill(0.0);
                for t in 0..nt {
                    for (o, &v) in dst.iter_mut().zip(&accs[t * acc_len..(t + 1) * acc_len]) {
                        *o += v;
                    }
                }
            } else {
                let mut sum = vec![0.0; CB * W];
                for (ci, out) in y[..macc * r].chunks_mut(CB * r).enumerate() {
                    let len = out.len() / r * W;
                    let base = ci * CB * W;
                    let sl = &mut sum[..len];
                    sl.fill(0.0);
                    for t in 0..nt {
                        for (o, &v) in sl.iter_mut().zip(&accs[t * acc_len + base..t * acc_len + base + len]) {
                            *o += v;
                        }
                    }
                    for (orow, srow) in out.chunks_exact_mut(r).zip(sl.chunks_exact(W)) {
                        orow[j0..j0 + W].copy_from_slice(srow);
                    }
                }
            }
        } else {
            pool.install(|| {
                y[..macc * r].par_chunks_mut(CB * r).enumerate().for_each_init(
                    || vec![0.0; CB * W],
                    |sum, (ci, out)| {
                        let len = out.len() / r * W;
                        let base = ci * CB * W;
                        let sl = &mut sum[..len];
                        sl.fill(0.0);
                        for t in 0..nt {
                            for (o, &v) in sl.iter_mut().zip(&accs[t * acc_len + base..t * acc_len + base + len]) {
                                *o += v;
                            }
                        }
                        for (orow, srow) in out.chunks_exact_mut(r).zip(sl.chunks_exact(W)) {
                            orow[j0..j0 + W].copy_from_slice(srow);
                        }
                    },
                )
            });
        }
        if !all {
            self.pull_large::<W>(&sc.zbuf, r, j0, y, pool);
        }
        let mut extra = vec![0.0; if STATS { 3 * W } else { 0 }];
        if STATS {
            for ex in &extras {
                for (k, e) in ex.iter().enumerate() {
                    for j in 0..W {
                        extra[k * W + j] += e[j];
                    }
                }
            }
        }
        Ok(extra)
    }

    /// Y[q, g] = sum_{i in rows of g} h_{q,i} z_i (columns j0..j0+W) for every large block, by
    /// level pulls from the n x W scratch.
    fn pull_large<const W: usize>(&self, zbuf: &[f64], r: usize, j0: usize, y: &mut [f64], pool: &Pool) {
        let st = self.st;
        let ix = st.built_index();
        for (k, blk) in st.blocks[st.nsmall..].iter().enumerate() {
            let (perm, poff) = (&ix.perm[k], &ix.perm_off[k]);
            let ys = &mut y[blk.off * r..(blk.off + blk.g * blk.b) * r];
            pool.install(|| {
                ys.par_chunks_mut(blk.b * r).enumerate().with_min_len(64).for_each(|(g, out)| {
                    let rows = &perm[poff[g] as usize..poff[g + 1] as usize];
                    let mut slot = 0;
                    if blk.icpt {
                        let mut sm = [0.0; W];
                        for &i in rows {
                            let z = at::<W>(zbuf, i as usize * W);
                            for j in 0..W {
                                sm[j] += z[j];
                            }
                        }
                        out[j0..j0 + W].copy_from_slice(&sm);
                        slot = 1;
                    }
                    for sl in 0..blk.ns {
                        let mut sm = [0.0; W];
                        for &i in rows {
                            let i = i as usize;
                            let x = st.sv[i * st.k + blk.s0 + slot + sl];
                            let z = at::<W>(zbuf, i * W);
                            for j in 0..W {
                                sm[j] += x * z[j];
                            }
                        }
                        out[(slot + sl) * r + j0..(slot + sl) * r + j0 + W].copy_from_slice(&sm);
                    }
                })
            });
        }
    }

    /// Y = S*P (m x r row-major).
    pub fn apply(&self, p: &[f64], r: usize, y: &mut [f64], sc: &mut PassScratch, pool: &Pool) -> Result<(), RfError> {
        if !self.st.accumulates_all(r) {
            self.st.index(pool)?;
        }
        for g in col_groups(r) {
            by_shape!(g.len(), self.st.k, self.apply_n(p, r, g.start, y, sc, pool))?;
        }
        Ok(())
    }

    fn apply_n<const W: usize, const K: usize>(&self, p: &[f64], r: usize, j0: usize, y: &mut [f64], sc: &mut PassScratch, pool: &Pool) -> Result<Vec<f64>, RfError> {
        self.scatter_pass::<W, K, true, false>(r, j0, p, y, sc, pool)
    }

    /// Reduced right-hand side of the row block `v` (n x r): (rhs, [sum wv^2, sum wv, sum w e^2] per column)
    /// with e the residual after E alone.
    pub fn rhs(&self, v: &[f64], r: usize, sc: &mut PassScratch, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
        if !self.st.accumulates_all(r) {
            self.st.index(pool)?;
        }
        let mut y = alloc_vec(self.st.m * r, 0.0)?;
        let mut ex = vec![0.0; 3 * r];
        for g in col_groups(r) {
            let w = g.len();
            let e = by_shape!(w, self.st.k, self.rhs_n(v, r, g.start, &mut y, sc, pool))?;
            for k in 0..3 {
                ex[k * r + g.start..k * r + g.end].copy_from_slice(&e[k * w..(k + 1) * w]);
            }
        }
        Ok((y, ex))
    }

    fn rhs_n<const W: usize, const K: usize>(&self, v: &[f64], r: usize, j0: usize, y: &mut [f64], sc: &mut PassScratch, pool: &Pool) -> Result<Vec<f64>, RfError> {
        self.scatter_pass::<W, K, false, true>(r, j0, v, y, sc, pool)
    }

    /// In place: v_i <- d_i - h_{E,i}'t with d = v - u(x); writes alpha_E (ge*be x r) when given.
    pub fn residualize_rows(&self, v: &mut [f64], r: usize, x: &[f64], mut alpha: Option<&mut [f64]>, pool: &Pool) {
        for g in col_groups(r) {
            by_shape!(g.len(), self.st.k, self.residualize_rows_n(v, r, g.start, x, alpha.as_deref_mut(), pool));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn residualize_rows_n<const W: usize, const K: usize>(&self, v: &mut [f64], r: usize, j0: usize, x: &[f64], alpha: Option<&mut [f64]>, pool: &Pool) {
        let st = self.st;
        let be = st.be;
        let rb = st.part_rows(r);
        let vp = split_bounds(v, &rb);
        let ap: Vec<Option<&mut [f64]>> = match alpha {
            Some(a) => {
                let ab: Vec<usize> = st.parts.iter().map(|&s| s as usize * be * r).collect();
                split_bounds(a, &ab).into_iter().map(Some).collect()
            }
            None => (0..vp.len()).map(|_| None).collect(),
        };
        if pool.threads() <= 1 || vp.len() <= 1 {
            for (k, (vs, a)) in vp.into_iter().zip(ap).enumerate() {
                resid_task::<W, K>(*self, st.parts[k] as usize..st.parts[k + 1] as usize, vs, r, j0, x, a);
            }
        } else {
            pool.install(|| {
                vp.into_par_iter().zip(ap).enumerate().for_each(|(k, (vs, a))| {
                    resid_task::<W, K>(*self, st.parts[k] as usize..st.parts[k + 1] as usize, vs, r, j0, x, a);
                })
            });
        }
    }

    /// FE fit per row for one coefficient column (x: m, alpha: ge*be).
    pub fn fit_rows(&self, x: &[f64], alpha: &[f64], pool: &Pool) -> Vec<f64> {
        let st = self.st;
        let be = st.be;
        let mut out = vec![0.0; st.n];
        let rb = st.part_rows(1);
        let op = split_bounds(&mut out, &rb);
        pool.install(|| {
            op.into_par_iter().enumerate().for_each(|(k, o)| {
                let row0 = rb[k];
                let mut he = vec![0.0; be];
                for s in st.parts[k] as usize..st.parts[k + 1] as usize {
                    for i in st.rows(s) {
                        design(st.e_icpt, st.he_raw(i), &mut he);
                        let f: f64 = (0..be).map(|l| he[l] * alpha[s * be + l]).sum();
                        o[i - row0] = if st.m > 0 { f + self.u_row::<1, 0>(i, x, 1, 0)[0] } else { f };
                    }
                }
            })
        });
        out
    }

    /// Fast path for [`Self::assemble_small`] when `be == 1`, `e_icpt`, `nslots_small == 1`,
    /// `0 < m_small <= 64`. Uses a `u64` touched mask per segment and fixed `32 Ki`-row deterministic tasks.
    fn assemble_small_1x1<const UNIT_W: bool, const UNIT_V: bool>(&self, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
        let (st, ws) = (self.st, self.ws);
        let ms = st.m_small;
        let st_k = st.k;
        let sc = &st.sc;
        let sv = &st.sv;
        let wr: &[f64] = ws.w_rows.as_deref().unwrap_or(&[]);
        let minv = &ws.minv;
        let nt_want = (st.n / 32_768).clamp(1, 64);
        let tb = st.even_tasks(nt_want);
        let nt = tb.len() - 1;

        let run_range = |s0: usize, s1: usize, acc: &mut [f64], gd: &mut [f64]| {
            let mut cs = [0.0f64; 64];
            let mut bal_cnt = 0usize;
            let full_mask: u64 = if ms == 64 { u64::MAX } else { (1u64 << ms) - 1 };
            for s in s0..s1 {
                let r0 = st.seg_off[s] as usize;
                let r1 = st.seg_off[s + 1] as usize;
                if r0 == r1 {
                    continue;
                }
                if r1 - r0 == 1 {
                    let i = r0;
                    let c = sc[i * st_k] as usize;
                    if UNIT_W && UNIT_V {
                        gd[c] += 1.0;
                    } else {
                        let v = if UNIT_V { 1.0 } else { sv[i * st_k] };
                        let w = if UNIT_W { 1.0 } else { wr[i] };
                        let wv = w * v;
                        let wv2 = wv * v;
                        gd[c] += wv2;
                        acc[c * ms + c] += wv2;
                        let mc0 = minv[s] * wv;
                        acc[c * ms + c] -= mc0 * wv;
                    }
                    continue;
                }
                if UNIT_W && UNIT_V && r1 - r0 == ms {
                    let mut mask = 0u64;
                    for i in r0..r1 {
                        mask |= 1u64 << (sc[i * st_k] as usize);
                    }
                    if mask == full_mask {
                        bal_cnt += 1;
                        continue;
                    }
                }
                let mut mask = 0u64;
                for i in r0..r1 {
                    let c = sc[i * st_k] as usize;
                    let bit = 1u64 << c;
                    let first = (mask & bit) == 0;
                    mask |= bit;
                    if UNIT_W && UNIT_V {
                        cs[c] = if first { 1.0 } else { cs[c] + 1.0 };
                        acc[c * ms + c] += 1.0;
                        gd[c] += 1.0;
                    } else {
                        let v = if UNIT_V { 1.0 } else { sv[i * st_k] };
                        let w = if UNIT_W { 1.0 } else { wr[i] };
                        let wv = w * v;
                        let wv2 = wv * v;
                        cs[c] = if first { wv } else { cs[c] + wv };
                        acc[c * ms + c] += wv2;
                        gd[c] += wv2;
                    }
                }
                let mv0 = minv[s];
                if mask.count_ones() == 1 {
                    let c = mask.trailing_zeros() as usize;
                    let cc = cs[c];
                    acc[c * ms + c] -= (mv0 * cc) * cc;
                } else {
                    let mut m1 = mask;
                    while m1 != 0 {
                        let c = m1.trailing_zeros() as usize;
                        m1 &= m1 - 1;
                        let mc0 = mv0 * cs[c];
                        let row = &mut acc[c * ms..(c + 1) * ms];
                        let mut m2 = mask & (u64::MAX >> (63 - c));
                        while m2 != 0 {
                            let c2 = m2.trailing_zeros() as usize;
                            m2 &= m2 - 1;
                            row[c2] -= mc0 * cs[c2];
                        }
                    }
                }
            }
            if UNIT_W && UNIT_V && bal_cnt > 0 {
                let bc = bal_cnt as f64;
                let sub = bc / (ms as f64);
                for c in 0..ms {
                    gd[c] += bc;
                    let row = &mut acc[c * ms..(c + 1) * ms];
                    row[c] += bc;
                    for c2 in 0..=c {
                        row[c2] -= sub;
                    }
                }
            }
        };

        let mut full = alloc_vec(ms * ms, 0.0)?;
        let mut gram = alloc_vec(ms, 0.0)?;
        if nt <= 1 {
            run_range(tb[0] as usize, tb[1] as usize, &mut full, &mut gram);
        } else {
            let run_task = |t: usize| -> (Vec<f64>, Vec<f64>) {
                let mut acc = vec![0.0; ms * ms];
                let mut gd = vec![0.0; ms];
                run_range(tb[t] as usize, tb[t + 1] as usize, &mut acc, &mut gd);
                (acc, gd)
            };
            let accs: Vec<(Vec<f64>, Vec<f64>)> = if pool.threads() <= 1 {
                (0..nt).map(run_task).collect()
            } else {
                pool.install(|| (0..nt).into_par_iter().map(run_task).collect())
            };
            for (acc, gd) in &accs {
                for (o, &v) in full.iter_mut().zip(acc) {
                    *o += v;
                }
                for (o, &v) in gram.iter_mut().zip(gd) {
                    *o += v;
                }
            }
        }
        for k in 0..ms {
            for l in 0..k {
                full[l * ms + k] = full[k * ms + l];
            }
        }
        Ok((full, gram))
    }

    /// Dense S restricted to the small coordinates (m_s x m_s, row-major) and the diagonal of
    /// the level Gram sum w h_c^2 of every small coordinate (the redundancy reference).
    pub fn assemble_small(&self, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
        let st = self.st;
        if st.ge > 0 && st.be == 1 && st.e_icpt && st.nslots_small == 1 && st.m_small > 0 && st.m_small <= 64 && st.parts.len() >= 2 {
            let unit_v = st.nsmall == 1 && st.blocks[0].s0 == 0 && st.blocks[0].icpt && st.blocks[0].ns == 0;
            return match (self.ws.w_rows.is_none(), unit_v) {
                (true, true) => self.assemble_small_1x1::<true, true>(pool),
                (true, false) => self.assemble_small_1x1::<true, false>(pool),
                (false, true) => self.assemble_small_1x1::<false, true>(pool),
                (false, false) => self.assemble_small_1x1::<false, false>(pool),
            };
        }
        self.assemble_small_general(pool)
    }

    fn assemble_small_general(&self, pool: &Pool) -> Result<(Vec<f64>, Vec<f64>), RfError> {
        let (st, ws) = (self.st, self.ws);
        let ms = st.m_small;
        let be = st.be;
        let small = &st.blocks[..st.nsmall];
        let bsmall: usize = small.iter().map(|b| b.b).sum();
        let nrb = (ms * ms).div_ceil(1 << 21).max(1);
        let rows_per = ms.div_ceil(nrb);
        let work: u64 = (0..st.ge).map(|s| ((st.rows(s).len() * bsmall).min(ms) as u64).pow(2)).sum::<u64>() + (st.n * bsmall * bsmall) as u64;
        let nt_want = (work / (4 * (rows_per * ms) as u64).max(1)).clamp(1, 64) as usize;
        let tb = st.even_tasks(nt_want);
        let nt = tb.len() - 1;
        let jobs: Vec<(usize, usize)> = (0..nrb).flat_map(|rbk| (0..nt).map(move |t| (rbk, t))).collect();
        let accs: Vec<(Vec<f64>, Vec<f64>)> = pool.install(|| {
            jobs.par_iter()
                .map(|&(rbk, t)| {
                    let k0 = rbk * rows_per;
                    let k1 = ((rbk + 1) * rows_per).min(ms);
                    let mut acc = vec![0.0; (k1 - k0) * ms];
                    let mut gd = vec![0.0; k1 - k0];
                    // Per segment: C = sum w h_E h_c (be values per touched small coordinate c),
                    // in a dense scratch reset on first touch (marked by the segment index).
                    let mut cs = vec![0.0; ms * be];
                    let mut mark = vec![u32::MAX; ms];
                    let mut touched: Vec<u32> = Vec::with_capacity(ms);
                    let nss = st.nslots_small;
                    let mut mc = vec![0.0; be];
                    let l0 = usize::from(st.e_icpt);
                    for s in tb[t] as usize..tb[t + 1] as usize {
                        touched.clear();
                        for i in st.rows(s) {
                            let w = self.w_at(i);
                            let xe = st.he_raw(i);
                            let base = i * st.k;
                            let (rcs, rvs) = (&st.sc[base..base + nss], &st.sv[base..base + nss]);
                            for (&c, &v) in rcs.iter().zip(rvs) {
                                let cu = c as usize;
                                let cc = &mut cs[cu * be..(cu + 1) * be];
                                let wv = w * v;
                                // First touch in this segment: assign, else accumulate.
                                let first = mark[cu] != s as u32;
                                if first {
                                    mark[cu] = s as u32;
                                    touched.push(c);
                                }
                                if st.e_icpt {
                                    cc[0] = if first { wv } else { cc[0] + wv };
                                }
                                for (k, &x) in xe.iter().enumerate() {
                                    cc[l0 + k] = if first { wv * x } else { cc[l0 + k] + wv * x };
                                }
                                if cu >= k0 && cu < k1 {
                                    let row = &mut acc[(cu - k0) * ms..(cu - k0 + 1) * ms];
                                    for (&c2, &v2) in rcs.iter().zip(rvs) {
                                        if c2 <= c {
                                            row[c2 as usize] += wv * v2;
                                        }
                                    }
                                    gd[cu - k0] += wv * v;
                                }
                            }
                        }
                        // Subtract C' M_s^+ C.
                        let mv = &ws.minv[s * be * be..(s + 1) * be * be];
                        for &c in &touched {
                            let cu = c as usize;
                            if cu < k0 || cu >= k1 {
                                continue;
                            }
                            let row = &mut acc[(cu - k0) * ms..(cu - k0 + 1) * ms];
                            if be == 1 {
                                let mc0 = mv[0] * cs[cu];
                                for &c2 in &touched {
                                    if c2 <= c {
                                        row[c2 as usize] -= mc0 * cs[c2 as usize];
                                    }
                                }
                                continue;
                            }
                            for l in 0..be {
                                mc[l] = (0..be).map(|l2| mv[l * be + l2] * cs[cu * be + l2]).sum();
                            }
                            for &c2 in &touched {
                                if c2 <= c {
                                    let c2 = c2 as usize;
                                    let v: f64 = mc.iter().zip(&cs[c2 * be..(c2 + 1) * be]).map(|(p, q)| p * q).sum();
                                    row[c2] -= v;
                                }
                            }
                        }
                    }
                    (acc, gd)
                })
                .collect()
        });
        let mut full = alloc_vec(ms * ms, 0.0)?;
        let mut gram = alloc_vec(ms, 0.0)?;
        pool.install(|| {
            full.par_chunks_mut(ms.max(1)).zip(gram.par_iter_mut()).enumerate().for_each(|(k, (row, gk))| {
                let rbk = k / rows_per;
                let k0 = rbk * rows_per;
                for (job, (acc, gd)) in jobs.iter().zip(&accs) {
                    if job.0 == rbk {
                        for (o, v) in row.iter_mut().zip(&acc[(k - k0) * ms..(k - k0 + 1) * ms]) {
                            *o += v;
                        }
                        *gk += gd[k - k0];
                    }
                }
            })
        });
        for k in 0..ms {
            for l in 0..k {
                full[l * ms + k] = full[k * ms + l];
            }
        }
        Ok((full, gram))
    }

    /// Per-segment aggregation of block `q`.
    fn block_agg(&self, q: usize, pool: &Pool) -> Result<BlockAgg, RfError> {
        let (st, ws) = (self.st, self.ws);
        let blk = &st.blocks[q];
        let (be, b) = (st.be, blk.b);
        let eb = be * b;
        let fast_1x2 = be == 1 && b == 2 && st.e_icpt && blk.icpt;
        let blk_s0 = blk.s0;
        let np = st.parts.len() - 1;
        type Piece = (Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>);
        let pieces: Vec<Piece> = pool.install(|| {
            (0..np)
                .into_par_iter()
                .map(|k| {
                    let mut counts = Vec::with_capacity(st.parts[k + 1] as usize - st.parts[k] as usize);
                    let mut codes = Vec::new();
                    let mut cv = Vec::new();
                    let mut mcv = Vec::new();
                    let mut items: Vec<(u32, u32)> = Vec::new();
                    if fast_1x2 {
                        let sv = &st.sv;
                        let st_k = st.k;
                        for s in st.parts[k] as usize..st.parts[k + 1] as usize {
                            items.clear();
                            items.extend(st.rows(s).map(|i| (st.code(i, q) as u32, i as u32)));
                            items.sort_unstable();
                            let before = codes.len();
                            let mv0 = ws.minv[s];
                            let mut a = 0;
                            while a < items.len() {
                                let g = items[a].0;
                                let mut c0 = 0.0f64;
                                let mut c1 = 0.0f64;
                                while a < items.len() && items[a].0 == g {
                                    let i = items[a].1 as usize;
                                    let w = ws.w(i);
                                    c0 += w;
                                    c1 += w * sv[i * st_k + blk_s0 + 1];
                                    a += 1;
                                }
                                codes.push(g);
                                cv.push(c0);
                                cv.push(c1);
                                mcv.push(mv0 * c0);
                                mcv.push(mv0 * c1);
                            }
                            counts.push((codes.len() - before) as u32);
                        }
                    } else {
                        let (mut he, mut hq) = (vec![0.0; be], vec![0.0; b]);
                        for s in st.parts[k] as usize..st.parts[k + 1] as usize {
                            items.clear();
                            items.extend(st.rows(s).map(|i| (st.code(i, q) as u32, i as u32)));
                            items.sort_unstable();
                            let before = codes.len();
                            let mut a = 0;
                            while a < items.len() {
                                let g = items[a].0;
                                let at = cv.len();
                                cv.resize(at + eb, 0.0);
                                while a < items.len() && items[a].0 == g {
                                    let i = items[a].1 as usize;
                                    let w = ws.w(i);
                                    design(st.e_icpt, st.he_raw(i), &mut he);
                                    design(blk.icpt, st.hq_raw(i, blk), &mut hq);
                                    for l in 0..be {
                                        for c in 0..b {
                                            cv[at + l * b + c] += w * he[l] * hq[c];
                                        }
                                    }
                                    a += 1;
                                }
                                codes.push(g);
                                let mv = &ws.minv[s * be * be..(s + 1) * be * be];
                                for l in 0..be {
                                    for c in 0..b {
                                        let v: f64 = (0..be).map(|l2| mv[l * be + l2] * cv[at + l2 * b + c]).sum();
                                        mcv.push(v);
                                    }
                                }
                            }
                            counts.push((codes.len() - before) as u32);
                        }
                    }
                    (counts, codes, cv, mcv)
                })
                .collect()
        });
        let mut off = alloc_vec(st.ge + 1, 0u32)?;
        let mut pbounds = Vec::with_capacity(np + 1);
        pbounds.push(0usize);
        let mut s = 0;
        let mut work = 0u64;
        for (counts, _, _, _) in &pieces {
            for &d in counts {
                off[s + 1] = off[s] + d;
                work += u64::from(d) * u64::from(d);
                s += 1;
            }
            pbounds.push(off[s] as usize);
        }
        let total = off[st.ge] as usize;
        let mut codes_u = alloc_uninit::<u32>(total)?;
        let mut c_u = alloc_uninit::<f64>(total * eb)?;
        let mut mc_u = alloc_uninit::<f64>(total * eb)?;
        let vbounds: Vec<usize> = pbounds.iter().map(|&p| p * eb).collect();
        let write_piece = |dst_cd: &mut [std::mem::MaybeUninit<u32>],
                           dst_c: &mut [std::mem::MaybeUninit<f64>],
                           dst_mc: &mut [std::mem::MaybeUninit<f64>],
                           (_, cd, cv, mcv): &Piece| {
            for (d, &v) in dst_cd.iter_mut().zip(cd) {
                d.write(v);
            }
            for (d, &v) in dst_c.iter_mut().zip(cv) {
                d.write(v);
            }
            for (d, &v) in dst_mc.iter_mut().zip(mcv) {
                d.write(v);
            }
        };
        if total >= 16_384 && pool.threads() > 1 {
            let dp_cd = split_bounds(&mut codes_u, &pbounds);
            let dp_c = split_bounds(&mut c_u, &vbounds);
            let dp_mc = split_bounds(&mut mc_u, &vbounds);
            pool.install(|| {
                dp_cd.into_par_iter().zip(dp_c).zip(dp_mc).zip(&pieces).for_each(|(((dcd, dc), dmc), piece)| {
                    write_piece(dcd, dc, dmc, piece);
                });
            });
        } else {
            for (k, piece) in pieces.iter().enumerate() {
                let (p0, p1) = (pbounds[k], pbounds[k + 1]);
                let (v0, v1) = (vbounds[k], vbounds[k + 1]);
                write_piece(&mut codes_u[p0..p1], &mut c_u[v0..v1], &mut mc_u[v0..v1], piece);
            }
        }
        // SAFETY: every slot in `0..total` and `0..total * eb` was written across all `np` pieces.
        let codes = unsafe { assume_init(codes_u) };
        let c = unsafe { assume_init(c_u) };
        let mc = unsafe { assume_init(mc_u) };
        Ok(BlockAgg { off, codes, c, mc, work })
    }

    /// Level neighbours of every level of block `q` (sharing a segment), including itself.
    fn level_degrees(&self, q: usize, agg: &BlockAgg, lvl_ptr: &[u32], lvl_seg: &[u32], pool: &Pool) -> Vec<u32> {
        let st = self.st;
        let blk = &st.blocks[q];
        pool.install(|| {
            (0..blk.g)
                .into_par_iter()
                .with_min_len(256)
                .map_init(
                    || vec![u32::MAX; blk.g],
                    |mark, g| {
                        let stamp = g as u32;
                        mark[g] = stamp;
                        let mut cnt = 1u32;
                        for &s in &lvl_seg[lvl_ptr[g] as usize..lvl_ptr[g + 1] as usize] {
                            for &g2 in &agg.codes[agg.off[s as usize] as usize..agg.off[s as usize + 1] as usize] {
                                if mark[g2 as usize] != stamp {
                                    mark[g2 as usize] = stamp;
                                    cnt += 1;
                                }
                            }
                        }
                        cnt
                    },
                )
                .collect()
        })
    }

    /// Exact S_qq of large block `q` over its non-redundant coordinates (full symmetric CSR) and
    /// the kept coordinates (relative to the block); `None` when the assembly work or the
    /// nonzeros exceed the budgets.
    fn assemble_block(&self, q: usize, cfg: &SolverConfig, pool: &Pool) -> Result<Option<(Csr, Vec<u32>)>, RfError> {
        let (st, ws) = (self.st, self.ws);
        let blk = &st.blocks[q];
        let (be, b) = (st.be, blk.b);
        let (b2, eb) = (b * b, be * b);
        let agg = self.block_agg(q, pool)?;
        if agg.work.saturating_mul(b2 as u64) > cfg.max_assembly_work {
            return Ok(None);
        }
        // Build direct inverted index `(lvl_ptr, lvl_seg, lvl_pos)` over `agg` in segment order.
        let mut deg_lvl = alloc_vec(blk.g, 0u32)?;
        for &g in &agg.codes {
            deg_lvl[g as usize] += 1;
        }
        let mut lvl_ptr = alloc_vec(blk.g + 1, 0u32)?;
        for g in 0..blk.g {
            lvl_ptr[g + 1] = lvl_ptr[g] + deg_lvl[g];
        }
        let tot_e = lvl_ptr[blk.g] as usize;
        let mut cur_lvl = lvl_ptr[..blk.g].to_vec();
        let mut lvl_seg_u = alloc_uninit::<u32>(tot_e)?;
        let mut lvl_pos_u = alloc_uninit::<u32>(tot_e)?;
        for s in 0..st.ge {
            for e in agg.off[s] as usize..agg.off[s + 1] as usize {
                let g = agg.codes[e] as usize;
                let at = cur_lvl[g] as usize;
                cur_lvl[g] += 1;
                lvl_seg_u[at].write(s as u32);
                lvl_pos_u[at].write(e as u32);
            }
        }
        // SAFETY: every slot in `0..tot_e` was written once in segment order.
        let lvl_seg = unsafe { assume_init(lvl_seg_u) };
        let lvl_pos = unsafe { assume_init(lvl_pos_u) };

        let deg = self.level_degrees(q, &agg, &lvl_ptr, &lvl_seg, pool);
        let nnz_levels: u64 = deg.iter().map(|&d| u64::from(d)).sum();
        if nnz_levels.saturating_mul(b2 as u64) > cfg.max_block_nnz {
            return Ok(None);
        }
        let mut lptr = alloc_vec(blk.g + 1, 0usize)?;
        for g in 0..blk.g {
            lptr[g + 1] = lptr[g] + deg[g] as usize;
        }
        let nnz = lptr[blk.g];
        let mut nbr = alloc_uninit::<u32>(nnz)?;
        let mut vals = alloc_uninit::<f64>(nnz * b2)?;
        let chunks: Vec<usize> = (0..=blk.g.div_ceil(64)).map(|k| (k * 64).min(blk.g)).collect();
        let nb_b: Vec<usize> = chunks.iter().map(|&g| lptr[g]).collect();
        let vb: Vec<usize> = nb_b.iter().map(|&p| p * b2).collect();
        let np = split_bounds(&mut nbr, &nb_b);
        let vp = split_bounds(&mut vals, &vb);
        let dq = &ws.dblk[q];
        let spec_1x2 = be == 1 && b == 2;
        pool.install(|| {
            np.into_par_iter().zip(vp).enumerate().for_each_init(
                || (vec![u32::MAX; blk.g], vec![0.0; blk.g * b2], Vec::<u32>::new()),
                |(mark, acc, touched), (k, (nbs, vs))| {
                    let base = lptr[chunks[k]];
                    for g in chunks[k]..chunks[k + 1] {
                        let stamp = g as u32;
                        touched.clear();
                        touched.push(g as u32);
                        mark[g] = stamp;
                        acc[g * b2..(g + 1) * b2].copy_from_slice(&dq[g * b2..(g + 1) * b2]);
                        for idx in lvl_ptr[g] as usize..lvl_ptr[g + 1] as usize {
                            let s = lvl_seg[idx] as usize;
                            let me = lvl_pos[idx] as usize;
                            let r = agg.off[s] as usize..agg.off[s + 1] as usize;
                            let mcg = &agg.mc[me * eb..(me + 1) * eb];
                            for e2 in r {
                                let g2 = agg.codes[e2] as usize;
                                if g2 == g {
                                    continue;
                                }
                                if mark[g2] != stamp {
                                    mark[g2] = stamp;
                                    touched.push(g2 as u32);
                                    acc[g2 * b2..(g2 + 1) * b2].iter_mut().for_each(|v| *v = 0.0);
                                }
                                let c2 = &agg.c[e2 * eb..(e2 + 1) * eb];
                                let out = &mut acc[g2 * b2..(g2 + 1) * b2];
                                if spec_1x2 {
                                    let (m0, m1) = (mcg[0], mcg[1]);
                                    let (c0, c1) = (c2[0], c2[1]);
                                    out[0] -= m0 * c0;
                                    out[1] -= m0 * c1;
                                    out[2] -= m1 * c0;
                                    out[3] -= m1 * c1;
                                } else {
                                    for a in 0..b {
                                        for bb in 0..b {
                                            let mut v = 0.0;
                                            for l in 0..be {
                                                v += mcg[l * b + a] * c2[l * b + bb];
                                            }
                                            out[a * b + bb] -= v;
                                        }
                                    }
                                }
                            }
                        }
                        touched.sort_unstable();
                        let at = lptr[g] - base;
                        for (j, &g2) in touched.iter().enumerate() {
                            nbs[at + j].write(g2);
                            let dst = &mut vs[(at + j) * b2..(at + j + 1) * b2];
                            let src = &acc[g2 as usize * b2..(g2 as usize + 1) * b2];
                            for (d, &s) in dst.iter_mut().zip(src) {
                                d.write(s);
                            }
                        }
                    }
                },
            )
        });
        // SAFETY: for every `g`, `touched.len() == deg[g]`, so every element of `nbr` (`0..nnz`)
        // and `vals` (`0..nnz * b2`) was initialized above.
        let nbr = unsafe { assume_init(nbr) };
        let vals = unsafe { assume_init(vals) };
        // Coordinate CSR over the kept coordinates.
        let red = &ws.redundant[blk.off..blk.off + blk.g * b];
        let mut newid = vec![u32::MAX; blk.g * b];
        let mut keep = Vec::with_capacity(blk.g * b);
        for (c, &rd) in red.iter().enumerate() {
            if !rd {
                newid[c] = keep.len() as u32;
                keep.push(c as u32);
            }
        }
        let nk = keep.len();
        let all_kept = nk == blk.g * b;
        let mut ptr = alloc_vec(nk + 1, 0u32)?;
        if all_kept {
            for (k, &c) in keep.iter().enumerate() {
                let g = c as usize / b;
                ptr[k + 1] = ptr[k] + ((lptr[g + 1] - lptr[g]) * b) as u32;
            }
        } else {
            for (k, &c) in keep.iter().enumerate() {
                let g = c as usize / b;
                let mut cnt = 0u32;
                for &g2 in &nbr[lptr[g]..lptr[g + 1]] {
                    for bb in 0..b {
                        if newid[g2 as usize * b + bb] != u32::MAX {
                            cnt += 1;
                        }
                    }
                }
                ptr[k + 1] = ptr[k] + cnt;
            }
        }
        let total = ptr[nk] as usize;
        let mut col = alloc_uninit::<u32>(total)?;
        let mut val = alloc_uninit::<f64>(total)?;
        let fill_range = |k0: usize, k1: usize, base: usize, co: &mut [ std::mem::MaybeUninit<u32> ], vo: &mut [ std::mem::MaybeUninit<f64> ]| {
            for k in k0..k1 {
                let c = keep[k] as usize;
                let (g, a) = (c / b, c % b);
                let mut at = ptr[k] as usize - base;
                if all_kept {
                    for e in lptr[g]..lptr[g + 1] {
                        let c0 = nbr[e] * b as u32;
                        let v0 = e * b2 + a * b;
                        for bb in 0..b {
                            co[at + bb].write(c0 + bb as u32);
                            vo[at + bb].write(vals[v0 + bb]);
                        }
                        at += b;
                    }
                } else {
                    for e in lptr[g]..lptr[g + 1] {
                        let g2 = nbr[e] as usize;
                        let v0 = e * b2 + a * b;
                        for bb in 0..b {
                            let id = newid[g2 * b + bb];
                            if id != u32::MAX {
                                co[at].write(id);
                                vo[at].write(vals[v0 + bb]);
                                at += 1;
                            }
                        }
                    }
                }
            }
        };
        if total <= CHUNK || pool.threads() <= 1 || nk < 512 {
            fill_range(0, nk, 0, &mut col, &mut val);
        } else {
            let step = 512;
            let kchunks: Vec<usize> = (0..=nk.div_ceil(step)).map(|c| (c * step).min(nk)).collect();
            let bounds: Vec<usize> = kchunks.iter().map(|&k| ptr[k] as usize).collect();
            let cp = split_bounds(&mut col, &bounds);
            let vp = split_bounds(&mut val, &bounds);
            pool.install(|| {
                cp.into_par_iter().zip(vp).enumerate().for_each(|(ci, (co, vo))| {
                    fill_range(kchunks[ci], kchunks[ci + 1], bounds[ci], co, vo);
                })
            });
        }
        // SAFETY: `ptr` counts the exact entries written for each kept coordinate `k` in `0..nk`.
        Ok(Some((Csr { n: nk, ptr, col: unsafe { assume_init(col) }, val: unsafe { assume_init(val) } }, keep)))
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn band_1x2_contig10_unit_avx512<const BW: usize>(
        r0: usize,
        mv0: f64,
        x0: f64,
        x1: f64,
        x2: f64,
        x3: f64,
        x4: f64,
        x5: f64,
        x6: f64,
        x7: f64,
        x8: f64,
        x9: f64,
        bal_c1_ptr: *mut f64,
        band_ptr: *mut f64,
    ) {
        use std::arch::x86_64::{
            _mm256_fnmadd_pd, _mm256_set_pd, _mm512_add_pd, _mm512_castpd512_pd256, _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_set_pd, _mm512_storeu_pd,
            _mm_add_pd, _mm_loadu_pd, _mm_set_pd, _mm_storeu_pd,
        };
        debug_assert!(BW >= 9);
        let row_stride = BW * 4;
        // SAFETY: `avx512f+dq+vl+avx2+fma` enabled; caller verified `r0 + 9 < blk_g`, `BW >= 9`, `bal_c1.len() >= blk_g`, `band.len() >= blk_g * row_stride`.
        unsafe {
            // Update `bal_c1[r0..r0+10]` directly from registers — zero stack STLF stalls.
            let bc1 = bal_c1_ptr.add(r0);
            let vx07 = _mm512_set_pd(x7, x6, x5, x4, x3, x2, x1, x0);
            _mm512_storeu_pd(bc1, _mm512_add_pd(_mm512_loadu_pd(bc1), vx07));
            let vx89 = _mm_set_pd(x9, x8);
            _mm_storeu_pd(bc1.add(8), _mm_add_pd(_mm_loadu_pd(bc1.add(8)), vx89));

            // Pure register-resident packed [1, x_j, 1, x_j, 1, x_{j+1}, 1, x_{j+1}] pairs — zero stack STLF stalls.
            let z12 = _mm512_set_pd(x2, 1.0, x2, 1.0, x1, 1.0, x1, 1.0);
            let z34 = _mm512_set_pd(x4, 1.0, x4, 1.0, x3, 1.0, x3, 1.0);
            let z56 = _mm512_set_pd(x6, 1.0, x6, 1.0, x5, 1.0, x5, 1.0);
            let z78 = _mm512_set_pd(x8, 1.0, x8, 1.0, x7, 1.0, x7, 1.0);
            let z23 = _mm512_set_pd(x3, 1.0, x3, 1.0, x2, 1.0, x2, 1.0);
            let z45 = _mm512_set_pd(x5, 1.0, x5, 1.0, x4, 1.0, x4, 1.0);
            let z67 = _mm512_set_pd(x7, 1.0, x7, 1.0, x6, 1.0, x6, 1.0);
            let z89 = _mm512_set_pd(x9, 1.0, x9, 1.0, x8, 1.0, x8, 1.0);
            let y9 = _mm256_set_pd(x9, 1.0, x9, 1.0);
            let base = band_ptr.add(r0 * row_stride);

            macro_rules! fma8 {
                ($p:expr, $m:expr, $cv:expr) => {{
                    let ptr = $p;
                    _mm512_storeu_pd(ptr, _mm512_fnmadd_pd($m, $cv, _mm512_loadu_pd(ptr)));
                }};
            }
            macro_rules! fma4 {
                ($p:expr, $m:expr, $cv:expr) => {{
                    let ptr = $p;
                    storeu_pd256(ptr, _mm256_fnmadd_pd($m, $cv, loadu_pd256(ptr)));
                }};
            }

            // Row 0: 9 blocks (z12, z34, z56, z78, y9)
            let m0 = _mm512_set_pd(mv0 * x0, mv0 * x0, mv0, mv0, mv0 * x0, mv0 * x0, mv0, mv0);
            fma8!(base, m0, z12);
            fma8!(base.add(8), m0, z34);
            fma8!(base.add(16), m0, z56);
            fma8!(base.add(24), m0, z78);
            fma4!(base.add(32), _mm512_castpd512_pd256(m0), y9);

            // Row 1: 8 blocks (z23, z45, z67, z89)
            let p1 = base.add(row_stride);
            let m1 = _mm512_set_pd(mv0 * x1, mv0 * x1, mv0, mv0, mv0 * x1, mv0 * x1, mv0, mv0);
            fma8!(p1, m1, z23);
            fma8!(p1.add(8), m1, z45);
            fma8!(p1.add(16), m1, z67);
            fma8!(p1.add(24), m1, z89);

            // Row 2: 7 blocks (z34, z56, z78, y9)
            let p2 = base.add(2 * row_stride);
            let m2 = _mm512_set_pd(mv0 * x2, mv0 * x2, mv0, mv0, mv0 * x2, mv0 * x2, mv0, mv0);
            fma8!(p2, m2, z34);
            fma8!(p2.add(8), m2, z56);
            fma8!(p2.add(16), m2, z78);
            fma4!(p2.add(24), _mm512_castpd512_pd256(m2), y9);

            // Row 3: 6 blocks (z45, z67, z89)
            let p3 = base.add(3 * row_stride);
            let m3 = _mm512_set_pd(mv0 * x3, mv0 * x3, mv0, mv0, mv0 * x3, mv0 * x3, mv0, mv0);
            fma8!(p3, m3, z45);
            fma8!(p3.add(8), m3, z67);
            fma8!(p3.add(16), m3, z89);

            // Row 4: 5 blocks (z56, z78, y9)
            let p4 = base.add(4 * row_stride);
            let m4 = _mm512_set_pd(mv0 * x4, mv0 * x4, mv0, mv0, mv0 * x4, mv0 * x4, mv0, mv0);
            fma8!(p4, m4, z56);
            fma8!(p4.add(8), m4, z78);
            fma4!(p4.add(16), _mm512_castpd512_pd256(m4), y9);

            // Row 5: 4 blocks (z67, z89)
            let p5 = base.add(5 * row_stride);
            let m5 = _mm512_set_pd(mv0 * x5, mv0 * x5, mv0, mv0, mv0 * x5, mv0 * x5, mv0, mv0);
            fma8!(p5, m5, z67);
            fma8!(p5.add(8), m5, z89);

            // Row 6: 3 blocks (z78, y9)
            let p6 = base.add(6 * row_stride);
            let m6 = _mm512_set_pd(mv0 * x6, mv0 * x6, mv0, mv0, mv0 * x6, mv0 * x6, mv0, mv0);
            fma8!(p6, m6, z78);
            fma4!(p6.add(8), _mm512_castpd512_pd256(m6), y9);

            // Row 7: 2 blocks (z89)
            let p7 = base.add(7 * row_stride);
            let m7 = _mm512_set_pd(mv0 * x7, mv0 * x7, mv0, mv0, mv0 * x7, mv0 * x7, mv0, mv0);
            fma8!(p7, m7, z89);

            // Row 8: 1 block (y9)
            let p8 = base.add(8 * row_stride);
            let m8 = _mm256_set_pd(mv0 * x8, mv0 * x8, mv0, mv0);
            fma4!(p8, m8, y9);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn band_1x2_contig10_unit_avx2<const BW: usize>(
        r0: usize,
        mv0: f64,
        x0: f64,
        x1: f64,
        x2: f64,
        x3: f64,
        x4: f64,
        x5: f64,
        x6: f64,
        x7: f64,
        x8: f64,
        x9: f64,
        bal_c1_ptr: *mut f64,
        band_ptr: *mut f64,
    ) {
        use std::arch::x86_64::{_mm256_add_pd, _mm256_fnmadd_pd, _mm256_set_pd, _mm_add_pd, _mm_loadu_pd, _mm_set_pd, _mm_storeu_pd};
        debug_assert!(BW >= 9);
        let row_stride = BW * 4;
        // SAFETY: `avx2,fma` enabled; caller verified `r0 + 9 < blk_g`, `BW >= 9`, `bal_c1.len() >= blk_g`, `band.len() >= blk_g * row_stride`.
        unsafe {
            let bc1 = bal_c1_ptr.add(r0);
            let vx03 = _mm256_set_pd(x3, x2, x1, x0);
            storeu_pd256(bc1, _mm256_add_pd(loadu_pd256(bc1), vx03));
            let vx47 = _mm256_set_pd(x7, x6, x5, x4);
            storeu_pd256(bc1.add(4), _mm256_add_pd(loadu_pd256(bc1.add(4)), vx47));
            let vx89 = _mm_set_pd(x9, x8);
            _mm_storeu_pd(bc1.add(8), _mm_add_pd(_mm_loadu_pd(bc1.add(8)), vx89));

            let y1 = _mm256_set_pd(x1, 1.0, x1, 1.0);
            let y2 = _mm256_set_pd(x2, 1.0, x2, 1.0);
            let y3 = _mm256_set_pd(x3, 1.0, x3, 1.0);
            let y4 = _mm256_set_pd(x4, 1.0, x4, 1.0);
            let y5 = _mm256_set_pd(x5, 1.0, x5, 1.0);
            let y6 = _mm256_set_pd(x6, 1.0, x6, 1.0);
            let y7 = _mm256_set_pd(x7, 1.0, x7, 1.0);
            let y8 = _mm256_set_pd(x8, 1.0, x8, 1.0);
            let y9 = _mm256_set_pd(x9, 1.0, x9, 1.0);
            let base = band_ptr.add(r0 * row_stride);

            macro_rules! fma4 {
                ($p:expr, $m:expr, $cv:expr) => {{
                    let ptr = $p;
                    storeu_pd256(ptr, _mm256_fnmadd_pd($m, $cv, loadu_pd256(ptr)));
                }};
            }

            let m0 = _mm256_set_pd(mv0 * x0, mv0 * x0, mv0, mv0);
            fma4!(base, m0, y1); fma4!(base.add(4), m0, y2); fma4!(base.add(8), m0, y3);
            fma4!(base.add(12), m0, y4); fma4!(base.add(16), m0, y5); fma4!(base.add(20), m0, y6);
            fma4!(base.add(24), m0, y7); fma4!(base.add(28), m0, y8); fma4!(base.add(32), m0, y9);

            let p1 = base.add(row_stride);
            let m1 = _mm256_set_pd(mv0 * x1, mv0 * x1, mv0, mv0);
            fma4!(p1, m1, y2); fma4!(p1.add(4), m1, y3); fma4!(p1.add(8), m1, y4);
            fma4!(p1.add(12), m1, y5); fma4!(p1.add(16), m1, y6); fma4!(p1.add(20), m1, y7);
            fma4!(p1.add(24), m1, y8); fma4!(p1.add(28), m1, y9);

            let p2 = base.add(2 * row_stride);
            let m2 = _mm256_set_pd(mv0 * x2, mv0 * x2, mv0, mv0);
            fma4!(p2, m2, y3); fma4!(p2.add(4), m2, y4); fma4!(p2.add(8), m2, y5);
            fma4!(p2.add(12), m2, y6); fma4!(p2.add(16), m2, y7); fma4!(p2.add(20), m2, y8);
            fma4!(p2.add(24), m2, y9);

            let p3 = base.add(3 * row_stride);
            let m3 = _mm256_set_pd(mv0 * x3, mv0 * x3, mv0, mv0);
            fma4!(p3, m3, y4); fma4!(p3.add(4), m3, y5); fma4!(p3.add(8), m3, y6);
            fma4!(p3.add(12), m3, y7); fma4!(p3.add(16), m3, y8); fma4!(p3.add(20), m3, y9);

            let p4 = base.add(4 * row_stride);
            let m4 = _mm256_set_pd(mv0 * x4, mv0 * x4, mv0, mv0);
            fma4!(p4, m4, y5); fma4!(p4.add(4), m4, y6); fma4!(p4.add(8), m4, y7);
            fma4!(p4.add(12), m4, y8); fma4!(p4.add(16), m4, y9);

            let p5 = base.add(5 * row_stride);
            let m5 = _mm256_set_pd(mv0 * x5, mv0 * x5, mv0, mv0);
            fma4!(p5, m5, y6); fma4!(p5.add(4), m5, y7); fma4!(p5.add(8), m5, y8);
            fma4!(p5.add(12), m5, y9);

            let p6 = base.add(6 * row_stride);
            let m6 = _mm256_set_pd(mv0 * x6, mv0 * x6, mv0, mv0);
            fma4!(p6, m6, y7); fma4!(p6.add(4), m6, y8); fma4!(p6.add(8), m6, y9);

            let p7 = base.add(7 * row_stride);
            let m7 = _mm256_set_pd(mv0 * x7, mv0 * x7, mv0, mv0);
            fma4!(p7, m7, y8); fma4!(p7.add(4), m7, y9);

            let p8 = base.add(8 * row_stride);
            let m8 = _mm256_set_pd(mv0 * x8, mv0 * x8, mv0, mv0);
            fma4!(p8, m8, y9);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline]
    unsafe fn band_1x2_sub4_packed_avx512(dst_ptr: *mut f64, m0: f64, m1: f64, cv_ptr: *const f64, n: usize) {
        use std::arch::x86_64::{_mm256_fnmadd_pd, _mm512_castpd512_pd256, _mm512_fnmadd_pd, _mm512_loadu_pd, _mm512_set_pd, _mm512_storeu_pd};
        // SAFETY: `avx512f+dq+vl+avx2+fma` enabled; caller verified `dst_ptr` and `cv_ptr` cover `n * 4` `f64`s.
        unsafe {
            let m_vec512 = _mm512_set_pd(m1, m1, m0, m0, m1, m1, m0, m0);
            let mut j = 0usize;
            while j + 2 <= n {
                let cv = _mm512_loadu_pd(cv_ptr.add(j * 4));
                let p = dst_ptr.add(j * 4);
                _mm512_storeu_pd(p, _mm512_fnmadd_pd(m_vec512, cv, _mm512_loadu_pd(p)));
                j += 2;
            }
            if j < n {
                let m_vec = _mm512_castpd512_pd256(m_vec512);
                let cv = loadu_pd256(cv_ptr.add(j * 4));
                let p = dst_ptr.add(j * 4);
                storeu_pd256(p, _mm256_fnmadd_pd(m_vec, cv, loadu_pd256(p)));
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn band_1x2_sub4_packed_avx2(dst_ptr: *mut f64, m0: f64, m1: f64, cv_ptr: *const f64, n: usize) {
        use std::arch::x86_64::{_mm256_fnmadd_pd, _mm256_set_pd};
        // SAFETY: `avx2,fma` enabled; caller verified `dst_ptr` and `cv_ptr` cover `n * 4` `f64`s.
        unsafe {
            let m_vec = _mm256_set_pd(m1, m1, m0, m0);
            for j in 0..n {
                let cv = loadu_pd256(cv_ptr.add(j * 4));
                let p = dst_ptr.add(j * 4);
                storeu_pd256(p, _mm256_fnmadd_pd(m_vec, cv, loadu_pd256(p)));
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_band_1x2_task_avx512<const BW: usize, const FUSE_SMALL: bool, const UNIT: bool>(
        st: &SlopeStructure,
        ws: &SlopeWeights,
        q: usize,
        small_id: &[u32],
        ks: usize,
        seg0: usize,
        seg1: usize,
        task_outlier_limit: u64,
        band: &mut [f64],
        s_ls_full: &mut [f64],
        s_ss_acc: &mut [f64],
        outliers: &mut Vec<(u64, [f64; 4])>,
    ) -> (bool, u64) {
        Self::run_band_1x2_task_inner::<BW, FUSE_SMALL, UNIT, true, true>(
            st,
            ws,
            q,
            small_id,
            ks,
            seg0,
            seg1,
            task_outlier_limit,
            band,
            s_ls_full,
            s_ss_acc,
            outliers,
        )
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_band_1x2_task_avx2<const BW: usize, const FUSE_SMALL: bool, const UNIT: bool>(
        st: &SlopeStructure,
        ws: &SlopeWeights,
        q: usize,
        small_id: &[u32],
        ks: usize,
        seg0: usize,
        seg1: usize,
        task_outlier_limit: u64,
        band: &mut [f64],
        s_ls_full: &mut [f64],
        s_ss_acc: &mut [f64],
        outliers: &mut Vec<(u64, [f64; 4])>,
    ) -> (bool, u64) {
        Self::run_band_1x2_task_inner::<BW, FUSE_SMALL, UNIT, true, false>(
            st,
            ws,
            q,
            small_id,
            ks,
            seg0,
            seg1,
            task_outlier_limit,
            band,
            s_ls_full,
            s_ss_acc,
            outliers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_band_1x2_task<const BW: usize, const FUSE_SMALL: bool, const UNIT: bool>(
        st: &SlopeStructure,
        ws: &SlopeWeights,
        q: usize,
        small_id: &[u32],
        ks: usize,
        seg0: usize,
        seg1: usize,
        task_outlier_limit: u64,
        band: &mut [f64],
        s_ls_full: &mut [f64],
        s_ss_acc: &mut [f64],
        outliers: &mut Vec<(u64, [f64; 4])>,
    ) -> (bool, u64) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512() {
                // SAFETY: `has_avx512()` verified AVX-512F+DQ+VL+AVX2+FMA support.
                return unsafe {
                    Self::run_band_1x2_task_avx512::<BW, FUSE_SMALL, UNIT>(
                        st,
                        ws,
                        q,
                        small_id,
                        ks,
                        seg0,
                        seg1,
                        task_outlier_limit,
                        band,
                        s_ls_full,
                        s_ss_acc,
                        outliers,
                    )
                };
            }
            if has_avx2_fma() {
                // SAFETY: `has_avx2_fma()` verified AVX2+FMA support.
                return unsafe {
                    Self::run_band_1x2_task_avx2::<BW, FUSE_SMALL, UNIT>(
                        st,
                        ws,
                        q,
                        small_id,
                        ks,
                        seg0,
                        seg1,
                        task_outlier_limit,
                        band,
                        s_ls_full,
                        s_ss_acc,
                        outliers,
                    )
                };
            }
        }
        Self::run_band_1x2_task_inner::<BW, FUSE_SMALL, UNIT, false, false>(
            st,
            ws,
            q,
            small_id,
            ks,
            seg0,
            seg1,
            task_outlier_limit,
            band,
            s_ls_full,
            s_ss_acc,
            outliers,
        )
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn run_band_1x2_task_inner<const BW: usize, const FUSE_SMALL: bool, const UNIT: bool, const AVX2: bool, const AVX512: bool>(
        st: &SlopeStructure,
        ws: &SlopeWeights,
        q: usize,
        small_id: &[u32],
        ks: usize,
        seg0: usize,
        seg1: usize,
        task_outlier_limit: u64,
        band: &mut [f64],
        s_ls_full: &mut [f64],
        s_ss_acc: &mut [f64],
        outliers: &mut Vec<(u64, [f64; 4])>,
    ) -> (bool, u64) {
        let row_stride = BW * 4;
        let blk = &st.blocks[q];
        let (blk_off, blk_s0, st_k, nss) = (blk.off, blk.s0, st.k, st.nslots_small);
        let blk_g = blk.g;
        let w_rows = if UNIT { &[][..] } else { ws.w_rows.as_deref().expect("non-unit w_rows") };
        assert!(seg0 <= seg1 && seg1 <= st.ge && st.seg_off.len() > seg1 && ws.minv.len() >= seg1);
        let n_seg_rows = st.seg_off[seg1] as usize;
        assert!(
            n_seg_rows <= st.n
                && st.sc.len() >= n_seg_rows * st_k
                && st.sv.len() >= n_seg_rows * st_k
                && (UNIT || w_rows.len() >= n_seg_rows)
                && blk_s0 + 1 < st_k
                && blk.b == 2
                && band.len() >= blk_g * BW * 4
                && (!FUSE_SMALL || (ks > 0 && ks <= 32 && small_id.len() >= st.m_small && nss <= blk_s0 && s_ss_acc.len() >= ks * ks && s_ls_full.len() >= blk_g * 2 * ks))
        );
        let sc_ptr = st.sc.as_ptr();
        let sv_ptr = st.sv.as_ptr();
        let seg_off_ptr = st.seg_off.as_ptr();
        let minv_ptr = ws.minv.as_ptr();
        let wr_ptr = if UNIT { std::ptr::null() } else { w_rows.as_ptr() };
        let small_id_ptr = small_id.as_ptr();
        let band_ptr = band.as_mut_ptr();
        let s_ls_ptr = s_ls_full.as_mut_ptr();
        let s_ss_ptr = s_ss_acc.as_mut_ptr();
        let mut tmp_s = [(0u32, 0.0f64, 0.0f64); 32];
        let mut hs_s = [0u32; 32];
        let mut c0_s = [0.0f64; 32];
        let mut c1_s = [0.0f64; 32];
        let mut tmp: Vec<(u32, f64, f64)> = Vec::new();
        let mut hs: Vec<u32> = Vec::new();
        let mut c0s: Vec<f64> = Vec::new();
        let mut c1s: Vec<f64> = Vec::new();
        let mut small_sum = [0.0f64; 32];
        let mut seg_work = 0u64;
        let can_bal_defer = FUSE_SMALL
            && UNIT
            && nss == 1
            && ks > 0
            && ks <= 32
            && st.blocks[0].icpt
            && st.blocks[0].b == 1
            && st.blocks[0].s0 == 0;
        let full_mask = if FUSE_SMALL { ((1u64 << ks) - 1) as u32 } else { 0 };
        let inv_ks = if can_bal_defer { 1.0 / (ks as f64) } else { 0.0 };
        let can_id_small = can_bal_defer && st.m_small >= ks && (0..ks).all(|j| small_id[j] == j as u32);
        let can_contig10 = can_id_small && ks == 10 && BW >= 9 && st_k == 3 && blk_s0 == 1;
        let do_pref_band = blk_g >= 2_048;
        let mut bal_ss_cnt = 0u64;
        let mut bal_ss_diag_cnt = 0u64;
        let mut bal_c0 = if can_bal_defer { vec![0.0f64; blk_g] } else { Vec::new() };
        let mut bal_c1 = if can_bal_defer { vec![0.0f64; blk_g] } else { Vec::new() };
        let mut contig10_cnt = if can_contig10 { vec![0u32; blk_g] } else { Vec::new() };
        let bal_c0_ptr = bal_c0.as_mut_ptr();
        let bal_c1_ptr = bal_c1.as_mut_ptr();
        let contig10_ptr = contig10_cnt.as_mut_ptr();

        macro_rules! process_1x2_hs {
            ($hs_sl:expr, $c0_sl:expr, $c1_sl:expr, $mv0:expr, $small_mask:expr, $nc_seg:expr) => {{
                let hs_ref: &[u32] = $hs_sl;
                let c0_ref: &[f64] = $c0_sl;
                let c1_ref: &[f64] = $c1_sl;
                let mv0 = $mv0;
                let sm = $small_mask;
                let nc_seg = $nc_seg;
                let hlen = hs_ref.len();
                let k_seg = hlen.max(1) as u64;
                seg_work += k_seg * k_seg;
                if FUSE_SMALL && sm != 0 {
                    if can_bal_defer && nc_seg == ks && sm == full_mask && mv0 == inv_ks {
                        bal_ss_cnt += 1;
                        for ((&gl, &c0), &c1) in hs_ref.iter().zip(c0_ref).zip(c1_ref) {
                            // SAFETY: `gl < blk_g == bal_c0.len() == bal_c1.len()`.
                            unsafe {
                                *bal_c0_ptr.add(gl as usize) += c0;
                                *bal_c1_ptr.add(gl as usize) += c1;
                            }
                        }
                    } else {
                        let mut m1 = sm;
                        while m1 != 0 {
                            let a = m1.trailing_zeros() as usize;
                            m1 &= m1 - 1;
                            let sa = mv0 * small_sum[a];
                            let le_mask = sm & ((1u32 << a) | ((1u32 << a) - 1));
                            let mut m2 = le_mask;
                            while m2 != 0 {
                                let a2 = m2.trailing_zeros() as usize;
                                m2 &= m2 - 1;
                                // SAFETY: `a, a2 < ks` (`sm` mask only sets bits `< ks`) and `s_ss_acc.len() >= ks * ks`.
                                unsafe { *s_ss_ptr.add(a * ks + a2) -= sa * small_sum[a2] };
                            }
                        }
                        if sm == full_mask {
                            for ((&gl, &c0), &c1) in hs_ref.iter().zip(c0_ref).zip(c1_ref) {
                                let m0 = mv0 * c0;
                                let m1 = mv0 * c1;
                                let r0 = (gl as usize * 2) * ks;
                                // SAFETY: `gl < blk_g` and `s_ls_full.len() >= blk_g * 2 * ks`.
                                let (row0, row1) = unsafe {
                                    (
                                        std::slice::from_raw_parts_mut(s_ls_ptr.add(r0), ks),
                                        std::slice::from_raw_parts_mut(s_ls_ptr.add(r0 + ks), ks),
                                    )
                                };
                                crate::operator::Ops::axpy_slice_fast::<true, AVX2, AVX512>(row0, m0, &small_sum[..ks]);
                                crate::operator::Ops::axpy_slice_fast::<true, AVX2, AVX512>(row1, m1, &small_sum[..ks]);
                            }
                        } else {
                            for ((&gl, &c0), &c1) in hs_ref.iter().zip(c0_ref).zip(c1_ref) {
                                let m0 = mv0 * c0;
                                let m1 = mv0 * c1;
                                let r0 = (gl as usize * 2) * ks;
                                let mut m = sm;
                                while m != 0 {
                                    let a = m.trailing_zeros() as usize;
                                    m &= m - 1;
                                    let sv = small_sum[a];
                                    // SAFETY: `gl < blk_g`, `a < ks`, and `s_ls_full.len() >= blk_g * 2 * ks`.
                                    unsafe {
                                        *s_ls_ptr.add(r0 + a) -= m0 * sv;
                                        *s_ls_ptr.add(r0 + ks + a) -= m1 * sv;
                                    }
                                }
                            }
                        }
                    }
                }
                if hlen >= 2 {
                    if hs_ref[hlen - 1] - hs_ref[0] == (hlen - 1) as u32 && hlen - 1 <= BW {
                        #[cfg(target_arch = "x86_64")]
                        if AVX512 || AVX2 {
                            let mut cv_buf = [0.0f64; 17 * 4];
                            let cv_p = cv_buf.as_mut_ptr();
                            for j in 1..hlen {
                                let c0j = c0_ref[j];
                                let c1j = c1_ref[j];
                                // SAFETY: `hlen - 1 <= BW <= 16`, so `j < hlen <= 17`, `j * 4 + 3 < 68`.
                                unsafe {
                                    let p = cv_p.add(j * 4);
                                    *p = c0j;
                                    *p.add(1) = c1j;
                                    *p.add(2) = c0j;
                                    *p.add(3) = c1j;
                                }
                            }
                            for i in 0..hlen - 1 {
                                let lo = hs_ref[i] as usize;
                                let m0 = mv0 * c0_ref[i];
                                let m1 = mv0 * c1_ref[i];
                                let rem = hlen - 1 - i;
                                // SAFETY: `lo < blk_g`, `rem <= BW`, `band.len() >= blk_g * row_stride`, `cv_p + (i+1+rem)*4 <= cv_buf.len()`.
                                unsafe {
                                    let dst_p = band_ptr.add(lo * row_stride);
                                    let src_cv = cv_p.add((i + 1) * 4);
                                    if AVX512 {
                                        Self::band_1x2_sub4_packed_avx512(dst_p, m0, m1, src_cv, rem);
                                    } else {
                                        Self::band_1x2_sub4_packed_avx2(dst_p, m0, m1, src_cv, rem);
                                    }
                                }
                            }
                        } else {
                            for i in 0..hlen - 1 {
                                let lo = hs_ref[i] as usize;
                                let m0 = mv0 * c0_ref[i];
                                let m1 = mv0 * c1_ref[i];
                                let rem = hlen - 1 - i;
                                // SAFETY: `lo < blk_g`, `rem <= BW`, and `band.len() >= blk_g * row_stride`.
                                let band_row = unsafe { std::slice::from_raw_parts_mut(band_ptr.add(lo * row_stride), rem * 4) };
                                for ((dst, &c0h), &c1h) in band_row.chunks_exact_mut(4).zip(&c0_ref[i + 1..]).zip(&c1_ref[i + 1..]) {
                                    dst[0] -= m0 * c0h;
                                    dst[1] -= m0 * c1h;
                                    dst[2] -= m1 * c0h;
                                    dst[3] -= m1 * c1h;
                                }
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for i in 0..hlen - 1 {
                            let lo = hs_ref[i] as usize;
                            let m0 = mv0 * c0_ref[i];
                            let m1 = mv0 * c1_ref[i];
                            let rem = hlen - 1 - i;
                            // SAFETY: `lo < blk_g`, `rem <= BW`, and `band.len() >= blk_g * row_stride`.
                            let band_row = unsafe { std::slice::from_raw_parts_mut(band_ptr.add(lo * row_stride), rem * 4) };
                            for ((dst, &c0h), &c1h) in band_row.chunks_exact_mut(4).zip(&c0_ref[i + 1..]).zip(&c1_ref[i + 1..]) {
                                dst[0] -= m0 * c0h;
                                dst[1] -= m0 * c1h;
                                dst[2] -= m1 * c0h;
                                dst[3] -= m1 * c1h;
                            }
                        }
                    } else {
                        for i in 0..hlen - 1 {
                            let lo_u32 = hs_ref[i];
                            let lo = lo_u32 as usize;
                            let m0 = mv0 * c0_ref[i];
                            let m1 = mv0 * c1_ref[i];
                            // SAFETY: `lo < blk_g` and `band.len() >= blk_g * row_stride`.
                            let row_ptr = unsafe { band_ptr.add(lo * row_stride) };
                            for ((&hi, &c0h), &c1h) in hs_ref[i + 1..].iter().zip(&c0_ref[i + 1..]).zip(&c1_ref[i + 1..]) {
                                let diff = (hi - lo_u32) as usize;
                                let v00 = -m0 * c0h;
                                let v01 = -m0 * c1h;
                                let v10 = -m1 * c0h;
                                let v11 = -m1 * c1h;
                                if diff <= BW {
                                    // SAFETY: `1 <= diff <= BW`, so `(diff - 1) * 4 + 3 < row_stride`.
                                    unsafe {
                                        let dp = row_ptr.add((diff - 1) * 4);
                                        *dp += v00;
                                        *dp.add(1) += v01;
                                        *dp.add(2) += v10;
                                        *dp.add(3) += v11;
                                    }
                                } else {
                                    outliers.push(((u64::from(lo_u32) << 32) | u64::from(hi), [v00, v01, v10, v11]));
                                    if outliers.len() as u64 > task_outlier_limit {
                                        return (false, seg_work);
                                    }
                                }
                            }
                        }
                    }
                }
            }};
        }

        for s in seg0..seg1 {
            // SAFETY: `s < seg1 < st.seg_off.len()` and `seg_off[s]..seg_off[s+1] <= n_seg_rows`.
            let (r_start, r_end) = unsafe { (*seg_off_ptr.add(s) as usize, *seg_off_ptr.add(s + 1) as usize) };
            let nc = r_end - r_start;
            if nc < 2 {
                if nc == 1 {
                    seg_work += 1;
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if do_pref_band && (AVX512 || AVX2) && s + 4 < seg1 {
                use std::arch::x86_64::*;
                // SAFETY: `s + 4 < seg1 < st.seg_off.len() - 1`, `n0 <= n1 <= n_seg_rows`, `g < blk_g`.
                unsafe {
                    let n0 = *seg_off_ptr.add(s + 4) as usize;
                    let n1 = *seg_off_ptr.add(s + 5) as usize;
                    if n0 + 1 < n1 {
                        let g_first = (*sc_ptr.add(n0 * st_k + blk_s0) as usize - blk_off) >> 1;
                        let g_last = (*sc_ptr.add((n1 - 1) * st_k + blk_s0) as usize - blk_off) >> 1;
                        if g_last > g_first && (g_last - g_first) <= BW {
                            for id in g_first..g_last {
                                let bp = band_ptr.add(id * row_stride);
                                let rem4 = (g_last - id) * 4;
                                let mut off = 0usize;
                                while off < rem4 {
                                    _mm_prefetch::<_MM_HINT_T0>(bp.add(off).cast::<i8>());
                                    off += 8;
                                }
                            }
                            if FUSE_SMALL {
                                if can_contig10 && g_last - g_first == 9 {
                                    // `contig10` defers `s_ls` intercept writes and only touches the 10 slope-row diagonals + `bal_c1`.
                                    let sl_pf = s_ls_ptr.add(g_first * 20 + 10);
                                    for kk in 0..10usize {
                                        _mm_prefetch::<_MM_HINT_T0>(sl_pf.add(kk * 21).cast::<i8>());
                                    }
                                    _mm_prefetch::<_MM_HINT_T0>(bal_c1_ptr.add(g_first).cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(bal_c1_ptr.add(g_first + 8).cast::<i8>());
                                } else {
                                    for id in g_first..=g_last {
                                        let sp = s_ls_ptr.add((id * 2) * ks);
                                        _mm_prefetch::<_MM_HINT_T0>(sp.cast::<i8>());
                                        _mm_prefetch::<_MM_HINT_T0>(sp.add(ks).cast::<i8>());
                                        if ks > 8 {
                                            _mm_prefetch::<_MM_HINT_T0>(sp.add(8).cast::<i8>());
                                            _mm_prefetch::<_MM_HINT_T0>(sp.add(ks + 8).cast::<i8>());
                                        }
                                    }
                                }
                            }
                        } else {
                            _mm_prefetch::<_MM_HINT_T0>(band_ptr.add(g_first * row_stride).cast::<i8>());
                            _mm_prefetch::<_MM_HINT_T0>(band_ptr.add(g_first * row_stride + 8).cast::<i8>());
                            if FUSE_SMALL {
                                let sp = s_ls_ptr.add((g_first * 2) * ks);
                                _mm_prefetch::<_MM_HINT_T0>(sp.cast::<i8>());
                                _mm_prefetch::<_MM_HINT_T0>(sp.add(ks).cast::<i8>());
                            }
                            if g_last != g_first {
                                _mm_prefetch::<_MM_HINT_T0>(band_ptr.add(g_last * row_stride).cast::<i8>());
                                if FUSE_SMALL {
                                    let sp = s_ls_ptr.add((g_last * 2) * ks);
                                    _mm_prefetch::<_MM_HINT_T0>(sp.cast::<i8>());
                                    _mm_prefetch::<_MM_HINT_T0>(sp.add(ks).cast::<i8>());
                                }
                            }
                        }
                    }
                }
            }
            if !FUSE_SMALL {
                // SAFETY: `r_start < r_end <= n_seg_rows`, `blk_s0 < st_k`.
                let first_rc = unsafe { (*sc_ptr.add(r_start * st_k + blk_s0) as usize - blk_off) >> 1 };
                let mut all_same = true;
                for i in (r_start + 1)..r_end {
                    // SAFETY: `i < n_seg_rows`, `blk_s0 < st_k`.
                    let g_i = unsafe { (*sc_ptr.add(i * st_k + blk_s0) as usize - blk_off) >> 1 };
                    if g_i != first_rc {
                        all_same = false;
                        break;
                    }
                }
                if all_same {
                    seg_work += 1;
                    continue;
                }
            }
            // SAFETY: `s < seg1 <= ws.minv.len()`.
            let mv0 = unsafe { *minv_ptr.add(s) };
            let mut small_mask = 0u32;
            macro_rules! accum_small_row {
                ($base:expr, $gl:expr, $wi:expr, $xi:expr) => {
                    if FUSE_SMALL {
                        let r0 = ($gl as usize * 2) * ks;
                        if can_bal_defer {
                            // SAFETY: `can_bal_defer` implies `UNIT`, `nss == 1`, and `blocks[0].icpt` (`sv == 1.0`).
                            unsafe {
                                let a = *small_id_ptr.add(*sc_ptr.add($base) as usize);
                                if a != u32::MAX {
                                    let au = a as usize;
                                    small_mask |= 1u32 << au;
                                    small_sum[au] += 1.0;
                                    *s_ss_ptr.add(au * ks + au) += 1.0;
                                    *s_ls_ptr.add(r0 + au) += 1.0;
                                    *s_ls_ptr.add(r0 + ks + au) += $xi;
                                }
                            }
                        } else if nss == 1 {
                            // SAFETY: `$base < n_seg_rows * st_k`, `sc < st.m_small`, `small_id` values `< ks` or `MAX`, `gl < blk_g`.
                            unsafe {
                                let a = *small_id_ptr.add(*sc_ptr.add($base) as usize);
                                if a != u32::MAX {
                                    let au = a as usize;
                                    let vs = *sv_ptr.add($base);
                                    let wv = $wi * vs;
                                    small_mask |= 1u32 << au;
                                    small_sum[au] += wv;
                                    *s_ss_ptr.add(au * ks + au) += wv * vs;
                                    *s_ls_ptr.add(r0 + au) += wv;
                                    *s_ls_ptr.add(r0 + ks + au) += wv * $xi;
                                }
                            }
                        } else {
                            for p in 0..nss {
                                // SAFETY: `p < nss <= blk_s0`, `sc < st.m_small`, `gl < blk_g`.
                                unsafe {
                                    let a = *small_id_ptr.add(*sc_ptr.add($base + p) as usize);
                                    if a != u32::MAX {
                                        let au = a as usize;
                                        let wv = $wi * *sv_ptr.add($base + p);
                                        small_mask |= 1u32 << au;
                                        small_sum[au] += wv;
                                        *s_ls_ptr.add(r0 + au) += wv;
                                        *s_ls_ptr.add(r0 + ks + au) += wv * $xi;
                                        for q2 in 0..nss {
                                            let a2 = *small_id_ptr.add(*sc_ptr.add($base + q2) as usize);
                                            if a2 != u32::MAX && a2 <= a {
                                                *s_ss_ptr.add(au * ks + a2 as usize) += wv * *sv_ptr.add($base + q2);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                };
            }

            if nc <= 32 {
                let mut tlen = 0usize;
                let mut prev_id = 0u32;
                let mut already_sorted = true;
                if can_id_small && nc == ks && mv0 == inv_ks && st_k == 3 && blk_s0 == 1 {
                    if can_contig10 {
                        // SAFETY: `r_start + 9 < r_end <= n_seg_rows`, `st_k == 3`.
                        let c1_0 = unsafe { *sc_ptr.add(r_start * 3 + 1) };
                        let mut ok10 = (c1_0 as usize) >= blk_off && (((c1_0 as usize) - blk_off) & 1) == 0;
                        if ok10 {
                            for kk in 0..10usize {
                                let b = (r_start + kk) * 3;
                                // SAFETY: `r_start + kk < r_end <= n_seg_rows`, `st_k == 3`.
                                if unsafe { *sc_ptr.add(b) != kk as u32 || *sc_ptr.add(b + 1) != c1_0 + (kk as u32) * 2 } {
                                    ok10 = false;
                                    break;
                                }
                            }
                        }
                        if ok10 {
                            let r0_id = (c1_0 as usize - blk_off) >> 1;
                            if r0_id + 9 < blk_g {
                                seg_work += 100;
                                bal_ss_diag_cnt += 1;
                                bal_ss_cnt += 1;
                                // SAFETY: `r_start + 9 < n_seg_rows`, `r0_id + 9 < blk_g`, `contig10_cnt`/`bal_c1`/`s_ls`/`band` bounds verified above.
                                unsafe {
                                    let x0 = *sv_ptr.add(r_start * 3 + 2);
                                    let x1 = *sv_ptr.add((r_start + 1) * 3 + 2);
                                    let x2 = *sv_ptr.add((r_start + 2) * 3 + 2);
                                    let x3 = *sv_ptr.add((r_start + 3) * 3 + 2);
                                    let x4 = *sv_ptr.add((r_start + 4) * 3 + 2);
                                    let x5 = *sv_ptr.add((r_start + 5) * 3 + 2);
                                    let x6 = *sv_ptr.add((r_start + 6) * 3 + 2);
                                    let x7 = *sv_ptr.add((r_start + 7) * 3 + 2);
                                    let x8 = *sv_ptr.add((r_start + 8) * 3 + 2);
                                    let x9 = *sv_ptr.add((r_start + 9) * 3 + 2);

                                    *contig10_ptr.add(r0_id) += 1;

                                    let sl = s_ls_ptr.add(r0_id * 20 + 10);
                                    *sl += x0;
                                    *sl.add(21) += x1;
                                    *sl.add(42) += x2;
                                    *sl.add(63) += x3;
                                    *sl.add(84) += x4;
                                    *sl.add(105) += x5;
                                    *sl.add(126) += x6;
                                    *sl.add(147) += x7;
                                    *sl.add(168) += x8;
                                    *sl.add(189) += x9;

                                    #[cfg(target_arch = "x86_64")]
                                    if AVX512 {
                                        Self::band_1x2_contig10_unit_avx512::<BW>(
                                            r0_id, mv0, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, bal_c1_ptr, band_ptr,
                                        );
                                    } else if AVX2 {
                                        Self::band_1x2_contig10_unit_avx2::<BW>(
                                            r0_id, mv0, x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, bal_c1_ptr, band_ptr,
                                        );
                                    } else {
                                        let xs = [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9];
                                        for kk in 0..10usize {
                                            *bal_c1_ptr.add(r0_id + kk) += xs[kk];
                                        }
                                        for i in 0..9usize {
                                            let m0 = mv0;
                                            let m1 = mv0 * xs[i];
                                            let row = band_ptr.add((r0_id + i) * row_stride);
                                            for j in (i + 1)..10usize {
                                                let dp = row.add((j - i - 1) * 4);
                                                let xj = xs[j];
                                                *dp -= m0;
                                                *dp.add(1) -= m0 * xj;
                                                *dp.add(2) -= m1;
                                                *dp.add(3) -= m1 * xj;
                                            }
                                        }
                                    }
                                    #[cfg(not(target_arch = "x86_64"))]
                                    {
                                        let xs = [x0, x1, x2, x3, x4, x5, x6, x7, x8, x9];
                                        for kk in 0..10usize {
                                            *bal_c1_ptr.add(r0_id + kk) += xs[kk];
                                        }
                                        for i in 0..9usize {
                                            let m0 = mv0;
                                            let m1 = mv0 * xs[i];
                                            let row = band_ptr.add((r0_id + i) * row_stride);
                                            for j in (i + 1)..10usize {
                                                let dp = row.add((j - i - 1) * 4);
                                                let xj = xs[j];
                                                *dp -= m0;
                                                *dp.add(1) -= m0 * xj;
                                                *dp.add(2) -= m1;
                                                *dp.add(3) -= m1 * xj;
                                            }
                                        }
                                    }
                                }
                                continue;
                            }
                        }
                    }
                    let mut id_match = true;
                    for kk in 0..ks {
                        // SAFETY: `r_start + kk < r_end <= n_seg_rows`, `st_k == 3`.
                        if unsafe { *sc_ptr.add((r_start + kk) * 3) as usize } != kk {
                            id_match = false;
                            break;
                        }
                    }
                    if id_match {
                        bal_ss_diag_cnt += 1;
                        small_mask = full_mask;
                        let mut strictly_inc = true;
                        for kk in 0..ks {
                            let base = (r_start + kk) * 3;
                            // SAFETY: `r_start + kk < n_seg_rows`, `gl < blk_g`, `kk < ks`.
                            let (gl, xi) = unsafe {
                                (
                                    ((*sc_ptr.add(base + 1) as usize - blk_off) >> 1) as u32,
                                    *sv_ptr.add(base + 2),
                                )
                            };
                            if kk > 0 && gl <= prev_id {
                                strictly_inc = false;
                                if gl < prev_id {
                                    already_sorted = false;
                                }
                            }
                            prev_id = gl;
                            hs_s[kk] = gl;
                            c0_s[kk] = 1.0;
                            c1_s[kk] = xi;
                            let r0 = (gl as usize * 2) * ks;
                            // SAFETY: `gl < blk_g`, `kk < ks`, `s_ls_full.len() >= blk_g * 2 * ks`.
                            unsafe {
                                *s_ls_ptr.add(r0 + kk) += 1.0;
                                *s_ls_ptr.add(r0 + ks + kk) += xi;
                            }
                        }
                        if strictly_inc {
                            process_1x2_hs!(&hs_s[..ks], &c0_s[..ks], &c1_s[..ks], mv0, full_mask, ks);
                            continue;
                        }
                        for kk in 0..ks {
                            tmp_s[kk] = (hs_s[kk], 1.0, c1_s[kk]);
                        }
                        tlen = ks;
                    } else {
                        if FUSE_SMALL {
                            small_sum[..ks].fill(0.0);
                        }
                        for i in r_start..r_end {
                            let base = i * st_k;
                            // SAFETY: `i < n_seg_rows`, `blk_s0 + 1 < st_k`.
                            let (gl, wi, xi) = unsafe {
                                (
                                    ((*sc_ptr.add(base + blk_s0) as usize - blk_off) >> 1) as u32,
                                    1.0f64,
                                    *sv_ptr.add(base + blk_s0 + 1),
                                )
                            };
                            if tlen > 0 && gl < prev_id {
                                already_sorted = false;
                            }
                            prev_id = gl;
                            tmp_s[tlen] = (gl, wi, xi);
                            tlen += 1;
                            accum_small_row!(base, gl, wi, xi);
                        }
                    }
                } else {
                    if FUSE_SMALL {
                        small_sum[..ks].fill(0.0);
                    }
                    for i in r_start..r_end {
                        let base = i * st_k;
                        // SAFETY: `i < n_seg_rows`, `blk_s0 + 1 < st_k`, and `w_rows.len() >= n_seg_rows` when `!UNIT`.
                        let (gl, wi, xi) = unsafe {
                            (
                                ((*sc_ptr.add(base + blk_s0) as usize - blk_off) >> 1) as u32,
                                if UNIT { 1.0 } else { *wr_ptr.add(i) },
                                *sv_ptr.add(base + blk_s0 + 1),
                            )
                        };
                        let wx = wi * xi;
                        if tlen > 0 && gl < prev_id {
                            already_sorted = false;
                        }
                        prev_id = gl;
                        tmp_s[tlen] = (gl, wi, wx);
                        tlen += 1;
                        accum_small_row!(base, gl, wi, xi);
                    }
                }
                if !already_sorted {
                    for i in 1..tlen {
                        let cur = tmp_s[i];
                        let mut j = i;
                        while j > 0 && tmp_s[j - 1].0 > cur.0 {
                            tmp_s[j] = tmp_s[j - 1];
                            j -= 1;
                        }
                        tmp_s[j] = cur;
                    }
                }
                let mut hlen = 0usize;
                for &(id, v0, v1) in &tmp_s[..tlen] {
                    if hlen > 0 && hs_s[hlen - 1] == id {
                        c0_s[hlen - 1] += v0;
                        c1_s[hlen - 1] += v1;
                    } else {
                        hs_s[hlen] = id;
                        c0_s[hlen] = v0;
                        c1_s[hlen] = v1;
                        hlen += 1;
                    }
                }
                process_1x2_hs!(&hs_s[..hlen], &c0_s[..hlen], &c1_s[..hlen], mv0, small_mask, nc);
            } else {
                if FUSE_SMALL {
                    small_sum[..ks].fill(0.0);
                }
                tmp.clear();
                let mut prev_id = 0u32;
                let mut already_sorted = true;
                for i in r_start..r_end {
                    let base = i * st_k;
                    // SAFETY: `i < n_seg_rows`, `blk_s0 + 1 < st_k`, and `w_rows.len() >= n_seg_rows` when `!UNIT`.
                    let (gl, wi, xi) = unsafe {
                        (
                            ((*sc_ptr.add(base + blk_s0) as usize - blk_off) >> 1) as u32,
                            if UNIT { 1.0 } else { *wr_ptr.add(i) },
                            *sv_ptr.add(base + blk_s0 + 1),
                        )
                    };
                    let wx = wi * xi;
                    if !tmp.is_empty() && gl < prev_id {
                        already_sorted = false;
                    }
                    prev_id = gl;
                    tmp.push((gl, wi, wx));
                    accum_small_row!(base, gl, wi, xi);
                }
                if !already_sorted {
                    tmp.sort_by_key(|e| e.0);
                }
                hs.clear();
                c0s.clear();
                c1s.clear();
                for &(id, v0, v1) in &tmp {
                    if let Some(&last) = hs.last() {
                        if last == id {
                            *c0s.last_mut().expect("nonempty") += v0;
                            *c1s.last_mut().expect("nonempty") += v1;
                            continue;
                        }
                    }
                    hs.push(id);
                    c0s.push(v0);
                    c1s.push(v1);
                }
                process_1x2_hs!(&hs, &c0s, &c1s, mv0, small_mask, nc);
            }
        }
        if can_bal_defer {
            if !contig10_cnt.is_empty() {
                for (r0_id, &cnt) in contig10_cnt.iter().enumerate() {
                    if cnt == 0 {
                        continue;
                    }
                    let fc = cnt as f64;
                    // SAFETY: `contig10_cnt[r0_id] > 0` only when `r0_id + 9 < blk_g` and `ks == 10`.
                    unsafe {
                        for kk in 0..10usize {
                            *bal_c0_ptr.add(r0_id + kk) += fc;
                            *s_ls_ptr.add((r0_id + kk) * 20 + kk) += fc;
                        }
                    }
                }
            }
            if bal_ss_diag_cnt > 0 {
                let add_diag = bal_ss_diag_cnt as f64;
                for a in 0..ks {
                    // SAFETY: `a < ks` and `s_ss_acc.len() >= ks * ks`.
                    unsafe { *s_ss_ptr.add(a * ks + a) += add_diag };
                }
            }
            if bal_ss_cnt > 0 {
                let delta_ss = (bal_ss_cnt as f64) * inv_ks;
                for a in 0..ks {
                    for a2 in 0..=a {
                        // SAFETY: `a2 <= a < ks` and `s_ss_acc.len() >= ks * ks`.
                        unsafe { *s_ss_ptr.add(a * ks + a2) -= delta_ss };
                    }
                }
            }
            for gl in 0..blk_g {
                let c0 = bal_c0[gl];
                let c1 = bal_c1[gl];
                let r0 = (gl * 2) * ks;
                if c0 != 0.0 {
                    // SAFETY: `gl < blk_g` and `s_ls_full.len() >= blk_g * 2 * ks`.
                    let row0 = unsafe { std::slice::from_raw_parts_mut(s_ls_ptr.add(r0), ks) };
                    crate::operator::Ops::add_const_slice_fast::<AVX2, AVX512>(row0, -(c0 * inv_ks));
                }
                if c1 != 0.0 {
                    // SAFETY: `gl < blk_g` and `s_ls_full.len() >= blk_g * 2 * ks`.
                    let row1 = unsafe { std::slice::from_raw_parts_mut(s_ls_ptr.add(r0 + ks), ks) };
                    crate::operator::Ops::add_const_slice_fast::<AVX2, AVX512>(row1, -(c1 * inv_ks));
                }
            }
        }
        (true, seg_work)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn assemble_block_band_1x2_raw(
        &self,
        q: usize,
        small_keep: &[u32],
        cfg: &SolverConfig,
        pool: &Pool,
    ) -> Result<Option<(BandBlockRaw, Vec<u32>, Option<(Vec<f64>, Vec<f64>)>)>, RfError> {
        let (st, ws) = (self.st, self.ws);
        let blk = &st.blocks[q];
        let g = blk.g;
        let np = st.parts.len().saturating_sub(1);
        if !(st.be == 1 && st.e_icpt && blk.icpt && blk.b == 2 && blk.ns == 1 && g > 0 && np > 0) {
            return Ok(None);
        }

        let mut probe_pairs = 0u64;
        let mut in10 = 0u64;
        let mut in16 = 0u64;
        let step_p = (st.ge / 256).max(1);
        let mut probe_ids = Vec::<u32>::with_capacity(16);
        for s in (0..st.ge).step_by(step_p) {
            let rows = st.rows(s);
            if rows.len() < 2 {
                continue;
            }
            let first_rc = st.code(rows.start, q);
            if (rows.start + 1..rows.end).all(|i| st.code(i, q) == first_rc) {
                continue;
            }
            probe_ids.clear();
            for i in rows {
                probe_ids.push(st.code(i, q) as u32);
            }
            probe_ids.sort_unstable();
            probe_ids.dedup();
            if probe_ids.len() >= 2 {
                for i in 0..probe_ids.len() - 1 {
                    let lo = probe_ids[i];
                    for &hi in &probe_ids[i + 1..] {
                        let diff = hi - lo;
                        probe_pairs += 1;
                        if diff <= 10 {
                            in10 += 1;
                        }
                        if diff <= 16 {
                            in16 += 1;
                        }
                    }
                }
            }
        }
        let bw = if g.saturating_mul(10 * 4 * 8) <= 32_000_000 && (probe_pairs == 0 || in10 * 100 >= probe_pairs * 95) {
            10usize
        } else if g.saturating_mul(16 * 4 * 8) <= 32_000_000 && (probe_pairs == 0 || in16 * 100 >= probe_pairs * 95) {
            16usize
        } else {
            return Ok(None);
        };
        let row_stride = bw * 4;
        let Some(band_len) = g.checked_mul(row_stride) else {
            return Ok(None);
        };
        if band_len.checked_mul(8).is_none_or(|b| b > 32_000_000) {
            return Ok(None);
        }

        let ks = small_keep.len();
        let fuse_small = ks > 0 && ks <= 32;
        let small_id = if fuse_small {
            let mut sid = vec![u32::MAX; st.m_small];
            for (a, &gk) in small_keep.iter().enumerate() {
                sid[gk as usize] = a as u32;
            }
            sid
        } else {
            Vec::new()
        };
        let ls_full_len = if fuse_small { g * 2 * ks } else { 0 };
        let ss_len = if fuse_small { ks * ks } else { 0 };
        let per_task_bytes = 8usize.saturating_mul(band_len + ls_full_len + ss_len).max(1);
        let nt = (160_000_000 / per_task_bytes).clamp(1, 16).min(np).min(st.ge.div_ceil(12_500)).max(1);
        let per = np.div_ceil(nt);
        let mut tb: Vec<usize> = (0..np).step_by(per).map(|p| st.parts[p] as usize).collect();
        tb.push(st.ge);
        let nt = tb.len() - 1;
        let max_total_outliers = (cfg.max_block_nnz / 8).min(1_000_000);
        let task_outlier_limit = max_total_outliers.min(500_000);
        let unit = ws.w_rows.is_none();

        let run_task = |seg0: usize,
                        seg1: usize,
                        band: &mut [f64],
                        s_ls_full: &mut [f64],
                        s_ss_acc: &mut [f64],
                        outliers: &mut Vec<(u64, [f64; 4])>|
         -> (bool, u64) {
            match (bw, fuse_small, unit) {
                (10, true, true) => Self::run_band_1x2_task::<10, true, true>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (10, true, false) => Self::run_band_1x2_task::<10, true, false>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (10, false, true) => Self::run_band_1x2_task::<10, false, true>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (10, false, false) => Self::run_band_1x2_task::<10, false, false>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (_, true, true) => Self::run_band_1x2_task::<16, true, true>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (_, true, false) => Self::run_band_1x2_task::<16, true, false>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (_, false, true) => Self::run_band_1x2_task::<16, false, true>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
                (_, false, false) => Self::run_band_1x2_task::<16, false, false>(
                    st, ws, q, &small_id, ks, seg0, seg1, task_outlier_limit, band, s_ls_full, s_ss_acc, outliers,
                ),
            }
        };

        let take_zero_buf = |len: usize| -> Result<Vec<f64>, RfError> {
            let mut u = crate::par::take_f64_uninit(len)?;
            u.fill(std::mem::MaybeUninit::new(0.0));
            // SAFETY: every slot `0..len` was written with `0.0`.
            Ok(unsafe { assume_init(u) })
        };
        let recycle_all = |vecs: Vec<Vec<f64>>| {
            for v in vecs {
                if !v.is_empty() {
                    crate::par::recycle_f64(v);
                }
            }
        };

        let (band, s_ls_full, mut s_ss, seg_work, task_outliers) = if nt == 1 {
            let mut b0 = take_zero_buf(band_len)?;
            let mut l0 = if fuse_small { take_zero_buf(ls_full_len)? } else { Vec::new() };
            let mut s0 = if fuse_small { vec![0.0; ss_len] } else { Vec::new() };
            let mut out0 = Vec::new();
            let (ok, sw) = run_task(tb[0], tb[1], &mut b0, &mut l0, &mut s0, &mut out0);
            if !ok || out0.len() as u64 > max_total_outliers || sw.saturating_mul(4) > cfg.max_assembly_work {
                crate::par::recycle_f64(b0);
                if fuse_small {
                    crate::par::recycle_f64(l0);
                }
                return Ok(None);
            }
            (b0, l0, s0, sw, vec![out0])
        } else if pool.threads() <= 1 {
            let mut b0 = take_zero_buf(band_len)?;
            let mut bt = take_zero_buf(band_len)?;
            let mut l0 = if fuse_small { take_zero_buf(ls_full_len)? } else { Vec::new() };
            let mut lt = if fuse_small { take_zero_buf(ls_full_len)? } else { Vec::new() };
            let mut s0 = if fuse_small { vec![0.0; ss_len] } else { Vec::new() };
            let mut st_tmp = if fuse_small { vec![0.0; ss_len] } else { Vec::new() };
            let mut outs = Vec::with_capacity(nt);
            let mut out0 = Vec::new();
            let (mut ok, mut sw_tot) = run_task(tb[0], tb[1], &mut b0, &mut l0, &mut s0, &mut out0);
            let mut n_out = out0.len() as u64;
            ok &= n_out <= max_total_outliers;
            outs.push(out0);
            let avx2 = has_avx2_fma();
            if ok {
                for t in 1..nt {
                    let mut out_t = Vec::new();
                    let (ok_t, sw_t) = run_task(tb[t], tb[t + 1], &mut bt, &mut lt, &mut st_tmp, &mut out_t);
                    sw_tot += sw_t;
                    n_out += out_t.len() as u64;
                    outs.push(out_t);
                    if !ok_t || n_out > max_total_outliers || sw_tot.saturating_mul(4) > cfg.max_assembly_work {
                        ok = false;
                        break;
                    }
                    combine_zero_f64(&mut b0, &mut bt, avx2);
                    if fuse_small {
                        combine_zero_f64(&mut l0, &mut lt, avx2);
                        combine_zero_f64(&mut s0, &mut st_tmp, avx2);
                    }
                }
            }
            crate::par::recycle_f64(bt);
            if fuse_small {
                crate::par::recycle_f64(lt);
            }
            if !ok || sw_tot.saturating_mul(4) > cfg.max_assembly_work {
                crate::par::recycle_f64(b0);
                if fuse_small {
                    crate::par::recycle_f64(l0);
                }
                return Ok(None);
            }
            (b0, l0, s0, sw_tot, outs)
        } else {
            let mut band_u = Vec::with_capacity(nt);
            let mut ls_u = Vec::with_capacity(nt);
            for _ in 0..nt {
                band_u.push(crate::par::take_f64_uninit(band_len)?);
                ls_u.push(if fuse_small { Some(crate::par::take_f64_uninit(ls_full_len)?) } else { None });
            }
            let results: Vec<(bool, u64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<(u64, [f64; 4])>)> = pool.install(|| {
                band_u
                    .into_par_iter()
                    .zip(ls_u)
                    .enumerate()
                    .map(|(t, (mut bu, lu_opt))| {
                        bu.fill(std::mem::MaybeUninit::new(0.0));
                        // SAFETY: every slot `0..band_len` was written with `0.0`.
                        let mut b_loc = unsafe { assume_init(bu) };
                        let mut l_loc = if let Some(mut lu) = lu_opt {
                            lu.fill(std::mem::MaybeUninit::new(0.0));
                            // SAFETY: every slot `0..ls_full_len` was written with `0.0`.
                            unsafe { assume_init(lu) }
                        } else {
                            Vec::new()
                        };
                        let mut s_loc = if fuse_small { vec![0.0; ss_len] } else { Vec::new() };
                        let mut out_loc = Vec::new();
                        let (ok, sw) = run_task(tb[t], tb[t + 1], &mut b_loc, &mut l_loc, &mut s_loc, &mut out_loc);
                        (ok, sw, b_loc, l_loc, s_loc, out_loc)
                    })
                    .collect()
            });
            let mut all_ok = true;
            let mut sw_tot = 0u64;
            let mut n_out = 0u64;
            let mut band_accs = Vec::with_capacity(nt);
            let mut ls_accs = Vec::with_capacity(if fuse_small { nt } else { 0 });
            let mut ss_accs = Vec::with_capacity(if fuse_small { nt } else { 0 });
            let mut outs = Vec::with_capacity(nt);
            for (ok, sw, b_loc, l_loc, s_loc, o_loc) in results {
                all_ok &= ok;
                sw_tot += sw;
                n_out += o_loc.len() as u64;
                band_accs.push(b_loc);
                if fuse_small {
                    ls_accs.push(l_loc);
                    ss_accs.push(s_loc);
                }
                outs.push(o_loc);
            }
            if !all_ok || n_out > max_total_outliers || sw_tot.saturating_mul(4) > cfg.max_assembly_work {
                recycle_all(band_accs);
                recycle_all(ls_accs);
                return Ok(None);
            }
            let band = reduce_task_accs(band_accs, pool);
            let s_ls_full = if fuse_small { reduce_task_accs(ls_accs, pool) } else { Vec::new() };
            let s_ss = if fuse_small { reduce_task_accs(ss_accs, pool) } else { Vec::new() };
            (band, s_ls_full, s_ss, sw_tot, outs)
        };
        let _ = seg_work;

        if fuse_small {
            for a in 0..ks {
                for a2 in 0..a {
                    s_ss[a2 * ks + a] = s_ss[a * ks + a2];
                }
            }
        }

        let total_raw_outliers: usize = task_outliers.iter().map(Vec::len).sum();
        let (out_off, out_lens, out_pairs) = if total_raw_outliers == 0 {
            drop(task_outliers);
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut off = alloc_vec(g + 1, 0u32)?;
            for lst in &task_outliers {
                for &(key, _) in lst {
                    off[(key >> 32) as usize + 1] += 1;
                }
            }
            for r in 0..g {
                off[r + 1] += off[r];
            }
            let mut cur_o = off[..g].to_vec();
            let mut pairs_u = alloc_uninit::<(u32, [f64; 4])>(total_raw_outliers)?;
            for lst in &task_outliers {
                for &(key, val) in lst {
                    let r = (key >> 32) as usize;
                    let p = cur_o[r] as usize;
                    cur_o[r] = (p + 1) as u32;
                    pairs_u[p].write((key as u32, val));
                }
            }
            drop(task_outliers);
            drop(cur_o);
            // SAFETY: every slot `0..total_raw_outliers` was written across the disjoint row offsets.
            let mut pairs = unsafe { assume_init(pairs_u) };
            let mut lens = alloc_vec(g, 0u32)?;
            let sort_dedup_range = |r0: usize, r1: usize, base: usize, slice_all: &mut [(u32, [f64; 4])], lens_sl: &mut [u32]| {
                for r in r0..r1 {
                    let s0 = off[r] as usize - base;
                    let s1 = off[r + 1] as usize - base;
                    let slen = s1 - s0;
                    if slen == 0 {
                        continue;
                    }
                    let sl = &mut slice_all[s0..s1];
                    if slen <= 32 {
                        for i in 1..slen {
                            let cur = sl[i];
                            let mut j = i;
                            while j > 0 && sl[j - 1].0 > cur.0 {
                                sl[j] = sl[j - 1];
                                j -= 1;
                            }
                            sl[j] = cur;
                        }
                    } else {
                        sl.sort_by_key(|&(hi, _)| hi);
                    }
                    let mut idx = 0usize;
                    let mut w_idx = 0usize;
                    while idx < slen {
                        let hi = sl[idx].0;
                        let mut sum = sl[idx].1;
                        idx += 1;
                        while idx < slen && sl[idx].0 == hi {
                            let v = sl[idx].1;
                            sum[0] += v[0];
                            sum[1] += v[1];
                            sum[2] += v[2];
                            sum[3] += v[3];
                            idx += 1;
                        }
                        if sum != [0.0; 4] {
                            sl[w_idx] = (hi, sum);
                            w_idx += 1;
                        }
                    }
                    lens_sl[r - r0] = w_idx as u32;
                }
            };
            if total_raw_outliers <= CHUNK || pool.threads() <= 1 || g < 512 {
                sort_dedup_range(0, g, 0, &mut pairs, &mut lens);
            } else {
                let nch = (pool.threads() * 2).clamp(2, 32).min(g);
                let step = g.div_ceil(nch);
                let rbounds: Vec<usize> = (0..nch).map(|c| c * step).chain(std::iter::once(g)).collect();
                let pbounds: Vec<usize> = rbounds.iter().map(|&r| off[r] as usize).collect();
                let pair_pieces = split_bounds(&mut pairs, &pbounds);
                let len_pieces = split_bounds(&mut lens, &rbounds);
                pool.install(|| {
                    pair_pieces
                        .into_par_iter()
                        .zip(len_pieces)
                        .enumerate()
                        .for_each(|(ci, (pp, lp))| sort_dedup_range(rbounds[ci], rbounds[ci + 1], pbounds[ci], pp, lp));
                });
            }
            (off, lens, pairs)
        };

        let red = &ws.redundant[blk.off..blk.off + g * 2];
        let mut newid = vec![u32::MAX; g * 2];
        let mut keep = Vec::with_capacity(g * 2);
        for (c, &rd) in red.iter().enumerate() {
            if !rd {
                newid[c] = keep.len() as u32;
                keep.push(c as u32);
            }
        }
        let nk = keep.len();
        let raw_bw = (bw * 2 + 1).min(nk.saturating_sub(1));
        let mut diag = alloc_vec(nk, 0.0)?;
        let mut raw_band = if nk * raw_bw > 0 { alloc_vec(nk * raw_bw, 0.0)? } else { Vec::new() };
        let mut out_lists: Vec<Vec<(u32, f64)>> = if total_raw_outliers > 0 { vec![Vec::new(); nk] } else { Vec::new() };

        let dq = &ws.dblk[q];
        let mut out_cnt = 0usize;
        for lo in 0..g {
            let lo0 = newid[lo * 2];
            let lo1 = newid[lo * 2 + 1];
            if lo0 == u32::MAX && lo1 == u32::MAX {
                continue;
            }
            let db = &dq[lo * 4..(lo + 1) * 4];
            if lo0 != u32::MAX {
                diag[lo0 as usize] = db[0];
            }
            if lo1 != u32::MAX {
                diag[lo1 as usize] = db[3];
            }
            if lo0 != u32::MAX && lo1 != u32::MAX && db[1] != 0.0 {
                // `lo1 == lo0 + 1` -> `diff == 1 <= raw_bw`.
                raw_band[lo0 as usize * raw_bw] += db[1];
            }

            let mut scatter_upper = |a_id: u32, b_id: u32, v: f64| {
                if v == 0.0 {
                    return;
                }
                let a = a_id as usize;
                let diff = b_id as usize - a;
                if diff <= raw_bw {
                    raw_band[a * raw_bw + diff - 1] += v;
                } else {
                    out_lists[a].push((b_id, v));
                    out_cnt += 1;
                }
            };

            let max_d = (g - 1 - lo).min(bw);
            let row_band = &band[lo * row_stride..lo * row_stride + max_d * 4];
            for (d, blk4) in row_band.chunks_exact(4).enumerate() {
                if blk4 == [0.0; 4] {
                    continue;
                }
                let hi = lo + 1 + d;
                let hi0 = newid[hi * 2];
                let hi1 = newid[hi * 2 + 1];
                if hi0 == u32::MAX && hi1 == u32::MAX {
                    continue;
                }
                if lo0 != u32::MAX {
                    if hi0 != u32::MAX {
                        scatter_upper(lo0, hi0, blk4[0]);
                    }
                    if hi1 != u32::MAX {
                        scatter_upper(lo0, hi1, blk4[1]);
                    }
                }
                if lo1 != u32::MAX {
                    if hi0 != u32::MAX {
                        scatter_upper(lo1, hi0, blk4[2]);
                    }
                    if hi1 != u32::MAX {
                        scatter_upper(lo1, hi1, blk4[3]);
                    }
                }
            }
            if total_raw_outliers > 0 {
                let o0 = out_off[lo] as usize;
                let ol = out_lens[lo] as usize;
                for &(hi_u32, v) in &out_pairs[o0..o0 + ol] {
                    let hi = hi_u32 as usize;
                    let hi0 = newid[hi * 2];
                    let hi1 = newid[hi * 2 + 1];
                    if hi0 == u32::MAX && hi1 == u32::MAX {
                        continue;
                    }
                    if lo0 != u32::MAX {
                        if hi0 != u32::MAX {
                            scatter_upper(lo0, hi0, v[0]);
                        }
                        if hi1 != u32::MAX {
                            scatter_upper(lo0, hi1, v[1]);
                        }
                    }
                    if lo1 != u32::MAX {
                        if hi0 != u32::MAX {
                            scatter_upper(lo1, hi0, v[2]);
                        }
                        if hi1 != u32::MAX {
                            scatter_upper(lo1, hi1, v[3]);
                        }
                    }
                }
            }
        }
        crate::par::recycle_f64(band);

        let (raw_out_off, raw_out_lens, raw_out_pairs) = if out_cnt > 0 {
            let mut roff = alloc_vec(nk, 0u32)?;
            let mut rlens = alloc_vec(nk, 0u32)?;
            let mut rpairs = Vec::with_capacity(out_cnt);
            for (r, mut lst) in out_lists.into_iter().enumerate() {
                roff[r] = rpairs.len() as u32;
                if lst.len() > 1 {
                    lst.sort_unstable_by_key(|&(c, _)| c);
                }
                rlens[r] = lst.len() as u32;
                rpairs.extend_from_slice(&lst);
            }
            (roff, rlens, rpairs)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        let mut upper_nnz = raw_out_pairs.len() as u64;
        for &v in &raw_band {
            if v != 0.0 {
                upper_nnz += 1;
            }
        }
        let tot_u64 = nk as u64 + 2 * upper_nnz;
        if tot_u64 > cfg.max_block_nnz || tot_u64 > u64::from(u32::MAX) {
            if fuse_small {
                crate::par::recycle_f64(s_ls_full);
            }
            return Ok(None);
        }

        let fused_small = if fuse_small {
            let s_ls = if nk == g * 2 {
                s_ls_full
            } else {
                let mut packed = alloc_vec(nk * ks, 0.0)?;
                for (i, &c) in keep.iter().enumerate() {
                    let src = c as usize * ks;
                    packed[i * ks..(i + 1) * ks].copy_from_slice(&s_ls_full[src..src + ks]);
                }
                crate::par::recycle_f64(s_ls_full);
                packed
            };
            Some((s_ss, s_ls))
        } else {
            None
        };

        Ok(Some((
            BandBlockRaw {
                n: nk,
                bw: raw_bw,
                diag,
                band: raw_band,
                out_off: raw_out_off,
                out_lens: raw_out_lens,
                out_pairs: raw_out_pairs,
                upper_nnz,
                s_ls: Vec::new(),
                seg_work: 0,
            },
            keep,
            fused_small,
        )))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn assemble_block_band_1x2(
        &self,
        q: usize,
        small_keep: &[u32],
        cfg: &SolverConfig,
        pool: &Pool,
    ) -> Result<Option<(Csr, Vec<u32>, Option<(Vec<f64>, Vec<f64>)>)>, RfError> {
        let Some((raw, keep, fused_small)) = self.assemble_block_band_1x2_raw(q, small_keep, cfg, pool)? else {
            return Ok(None);
        };
        let csr = band_raw_to_csr(&raw)?;
        Ok(Some((csr, keep, fused_small)))
    }
}

fn band_raw_to_csr(raw: &BandBlockRaw) -> Result<Csr, RfError> {
    let nk = raw.n;
    let bw = raw.bw;
    let has_out = !raw.out_off.is_empty();
    let mut deg = alloc_vec(nk, 1u32)?;
    for lo in 0..nk {
        let max_d = (nk - 1 - lo).min(bw);
        let row_band = &raw.band[lo * bw..lo * bw + max_d];
        for (d, &v) in row_band.iter().enumerate() {
            if v != 0.0 {
                deg[lo] += 1;
                deg[lo + 1 + d] += 1;
            }
        }
        if has_out {
            let o0 = raw.out_off[lo] as usize;
            let ol = raw.out_lens[lo] as usize;
            for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                if v != 0.0 {
                    deg[lo] += 1;
                    deg[hi as usize] += 1;
                }
            }
        }
    }
    let mut ptr = alloc_vec(nk + 1, 0u32)?;
    for i in 0..nk {
        ptr[i + 1] = ptr[i] + deg[i];
    }
    let total = ptr[nk] as usize;
    let mut col = alloc_uninit::<u32>(total)?;
    let mut val = alloc_uninit::<f64>(total)?;
    let mut cur = ptr[..nk].to_vec();

    // Pass 1: lower entries in ascending `lo` order -> strictly sorted lower columns per row.
    for lo in 0..nk {
        let max_d = (nk - 1 - lo).min(bw);
        let row_band = &raw.band[lo * bw..lo * bw + max_d];
        for (d, &v) in row_band.iter().enumerate() {
            if v != 0.0 {
                let h = lo + 1 + d;
                let p = cur[h] as usize;
                cur[h] = (p + 1) as u32;
                col[p].write(lo as u32);
                val[p].write(v);
            }
        }
        if has_out {
            let o0 = raw.out_off[lo] as usize;
            let ol = raw.out_lens[lo] as usize;
            for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                if v != 0.0 {
                    let h = hi as usize;
                    let p = cur[h] as usize;
                    cur[h] = (p + 1) as u32;
                    col[p].write(lo as u32);
                    val[p].write(v);
                }
            }
        }
    }

    // Pass 2: diagonal entry followed by sorted upper entries (`band` then `out_pairs`).
    for lo in 0..nk {
        let mut p = cur[lo] as usize;
        col[p].write(lo as u32);
        val[p].write(raw.diag[lo]);
        p += 1;
        let max_d = (nk - 1 - lo).min(bw);
        let row_band = &raw.band[lo * bw..lo * bw + max_d];
        for (d, &v) in row_band.iter().enumerate() {
            if v != 0.0 {
                col[p].write((lo + 1 + d) as u32);
                val[p].write(v);
                p += 1;
            }
        }
        if has_out {
            let o0 = raw.out_off[lo] as usize;
            let ol = raw.out_lens[lo] as usize;
            for &(hi, v) in &raw.out_pairs[o0..o0 + ol] {
                if v != 0.0 {
                    col[p].write(hi);
                    val[p].write(v);
                    p += 1;
                }
            }
        }
        cur[lo] = p as u32;
    }

    // SAFETY: `ptr` counts the exact entries written across both passes for every coordinate `0..nk`.
    Ok(Csr { n: nk, ptr, col: unsafe { assume_init(col) }, val: unsafe { assume_init(val) } })
}

fn reduce_task_accs(mut accs: Vec<Vec<f64>>, pool: &Pool) -> Vec<f64> {
    let n = accs.first().map_or(0, Vec::len);
    if accs.len() > 1 && n > 0 {
        let (head, tail) = accs.split_first_mut().expect("accs.len() > 1");
        if n >= 4096 && pool.threads() > 1 {
            let csz = n.div_ceil(pool.threads()).max(4096);
            pool.install(|| {
                head.par_chunks_mut(csz).enumerate().for_each(|(ci, dst)| {
                    let a0 = ci * csz;
                    let a1 = a0 + dst.len();
                    for src in tail.iter() {
                        for (d, &s) in dst.iter_mut().zip(&src[a0..a1]) {
                            *d += s;
                        }
                    }
                });
            });
        } else {
            for src in tail.iter() {
                for (d, &s) in head.iter_mut().zip(src.iter()) {
                    *d += s;
                }
            }
        }
    }
    let out = std::mem::take(&mut accs[0]);
    for src in accs.drain(1..) {
        crate::par::recycle_f64(src);
    }
    out
}

/// Preconditioner of one large block.
pub enum LargePre {
    /// Per-level b x b block Jacobi.
    Jacobi,
    /// Exact sparse Cholesky of the block over its kept coordinates.
    Chol { keep: Vec<u32>, f: Box<SparseChol> },
    /// Exact banded + border LDL^T Cholesky of the block over its kept coordinates.
    BandChol { keep: Vec<u32>, f: Box<BandBorderChol> },
}

enum AssembledBlock {
    Csr(Csr),
    Band(BandBlockRaw),
}

pub struct SPre {
    pub small: Option<Dense>,
    /// Diagonal of S over the small coordinates.
    small_diag: Vec<f64>,
    /// One entry per large block.
    pub large: Vec<LargePre>,
    pub coupled: Option<CoupledPrecond>,
    pub explicit_op: Option<ExplicitOp>,
}

impl SPre {
    fn apply(&self, ops: SOps, r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
        let st = ops.st;
        match (&self.coupled, self.large.first()) {
            (Some(cp), Some(LargePre::Chol { f, .. })) => {
                cp.apply_woodbury_direct(st.m, f, r, z, w, pool);
                return;
            }
            (Some(cp), Some(LargePre::BandChol { f, .. })) => {
                cp.apply_woodbury_direct_band(st.m, f, r, z, w, pool);
                return;
            }
            _ => {}
        }
        if let Some(d) = &self.small {
            d.apply(r, z, st.m_small, w, pool);
        }
        for (k, lp) in self.large.iter().enumerate() {
            let LargePre::Jacobi = lp else { continue };
            let q = st.nsmall + k;
            let blk = &st.blocks[q];
            let (off, b) = (blk.off, blk.b);
            let zs = &mut z[off * w..(off + blk.g * b) * w];
            let rs = &r[off * w..(off + blk.g * b) * w];
            let jv = &ops.ws.jinv[q];
            let apply_level = |g: usize, zo: &mut [f64], ri: &[f64]| {
                if b == 1 {
                    let j0 = jv[g];
                    for (o, &x) in zo.iter_mut().zip(ri) {
                        *o = j0 * x;
                    }
                } else if b == 2 {
                    let jl = &jv[g * 4..g * 4 + 4];
                    let (j00, j01, j10, j11) = (jl[0], jl[1], jl[2], jl[3]);
                    let (r0, r1) = ri.split_at(w);
                    let (z0, z1) = zo.split_at_mut(w);
                    for j in 0..w {
                        let (x0, x1) = (r0[j], r1[j]);
                        z0[j] = j00 * x0 + j01 * x1;
                        z1[j] = j10 * x0 + j11 * x1;
                    }
                } else {
                    let jl = &jv[g * b * b..(g + 1) * b * b];
                    for a in 0..b {
                        let out = &mut zo[a * w..(a + 1) * w];
                        out.fill(0.0);
                        for c in 0..b {
                            let f = jl[a * b + c];
                            if f != 0.0 {
                                for (o, x) in out.iter_mut().zip(&ri[c * w..(c + 1) * w]) {
                                    *o += f * x;
                                }
                            }
                        }
                    }
                }
            };
            if blk.g <= 256 || pool.threads() <= 1 {
                for (g, (zo, ri)) in zs.chunks_exact_mut(b * w).zip(rs.chunks_exact(b * w)).enumerate() {
                    apply_level(g, zo, ri);
                }
            } else {
                pool.install(|| {
                    zs.par_chunks_mut(b * w).zip(rs.par_chunks(b * w)).enumerate().with_min_len(256).for_each(|(g, (zo, ri))| {
                        apply_level(g, zo, ri);
                    })
                });
            }
        }
        for (k, lp) in self.large.iter().enumerate() {
            if let LargePre::BandChol { keep, f } = lp {
                let blk = &st.blocks[st.nsmall + k];
                if keep.len() < blk.g * blk.b {
                    z[blk.off * w..(blk.off + blk.g * blk.b) * w].fill(0.0);
                }
                f.solve_strided(keep, r, blk.off, w, z, blk.off, w, w, pool);
            }
        }
        // Factored sparse Cholesky blocks are independent: each (block, column group) is a sequential solve
        // task, and the tasks run concurrently.
        let tasks = solve_tasks(&self.large, w, |lp| matches!(lp, LargePre::Chol { .. }).then_some(SOLVE_COLS));
        if tasks.is_empty() {
            return;
        }
        let chol = |k: usize| match &self.large[k] {
            LargePre::Chol { keep, f } => (keep, f),
            LargePre::Jacobi | LargePre::BandChol { .. } => unreachable!("only SparseChol blocks have solve tasks"),
        };
        let solve_one = |(k, cols): &(usize, Range<usize>)| {
            let (keep, f) = chol(*k);
            let off = st.blocks[st.nsmall + k].off;
            let mut rhs = Mat::<f64>::from_fn(keep.len(), cols.len(), |i, j| r[(off + keep[i] as usize) * w + cols.start + j]);
            f.solve(&mut rhs);
            rhs
        };
        let sols: Vec<Mat<f64>> = if tasks.len() <= 1 || pool.threads() <= 1 {
            tasks.iter().map(solve_one).collect()
        } else {
            pool.install(|| tasks.par_iter().map(solve_one).collect())
        };
        for (k, lp) in self.large.iter().enumerate() {
            if let LargePre::Chol { keep, .. } = lp {
                let blk = &st.blocks[st.nsmall + k];
                if keep.len() < blk.g * blk.b {
                    z[blk.off * w..(blk.off + blk.g * blk.b) * w].fill(0.0);
                }
            }
        }
        for ((k, cols), rhs) in tasks.iter().zip(&sols) {
            let (keep, _) = chol(*k);
            let off = st.blocks[st.nsmall + k].off;
            for (j, c) in cols.clone().enumerate() {
                let col = rhs.col_as_slice(j);
                for (&kk, &v) in keep.iter().zip(col) {
                    z[(off + kk as usize) * w + c] = v;
                }
            }
        }
    }
}

/// The diagonal of an assembled block.
trait Diagonal {
    fn diagonal(&mut self, f: impl FnMut(&mut f64));
}

impl Diagonal for Csr {
    fn diagonal(&mut self, mut f: impl FnMut(&mut f64)) {
        for i in 0..self.n {
            let (a, b) = (self.ptr[i] as usize, self.ptr[i + 1] as usize);
            if let Ok(at) = self.col[a..b].binary_search(&(i as u32)) {
                f(&mut self.val[a + at]);
            }
        }
    }
}

impl Diagonal for BandBlockRaw {
    fn diagonal(&mut self, f: impl FnMut(&mut f64)) {
        self.diag.iter_mut().for_each(f);
    }
}

/// The matrix to factor in place of `a`: with a [`RIDGE`] or as it is.
fn with_ridge<A: Diagonal>(a: &mut A, ridge: bool) -> &A {
    if ridge {
        a.diagonal(|v| *v *= 1.0 + RIDGE);
    }
    a
}

/// Escalated preconditioner of large block `q`: exact banded+border or sparse Cholesky within the budgets,
/// also returning the assembled block (and optional fused small-coupling matrices) when factorization succeeds.
#[allow(clippy::type_complexity)]
fn escalate_block(
    ops: SOps,
    q: usize,
    small_keep: &[u32],
    ridge: bool,
    cfg: &SolverConfig,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(LargePre, Option<(AssembledBlock, Option<(Vec<f64>, Vec<f64>)>)>), RfError> {
    let t0 = Instant::now();
    let mut asm_s = 0.0;
    let mut chol_s = 0.0;
    let (out, blk_ret) = if cfg.sparse_chol {
        let band_raw = ops.assemble_block_band_1x2_raw(q, small_keep, cfg, pool)?;
        asm_s = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        let res = match band_raw {
            Some((mut raw, keep, fused)) => match BandBorderChol::try_from_band_raw(with_ridge(&mut raw, ridge))? {
                Some(f) => (LargePre::BandChol { keep, f: Box::new(f) }, Some((AssembledBlock::Band(raw), fused))),
                None => {
                    let csr = band_raw_to_csr(&raw)?;
                    match SparseChol::try_factor(&csr, pool)? {
                        Some(f) => (LargePre::Chol { keep, f: Box::new(f) }, Some((AssembledBlock::Csr(csr), fused))),
                        None => (LargePre::Jacobi, None),
                    }
                }
            },
            None => {
                let fallback = ops.assemble_block(q, cfg, pool)?;
                asm_s = t0.elapsed().as_secs_f64();
                let t2 = Instant::now();
                let fb_res = match fallback {
                    Some((mut csr, keep)) => match SparseChol::try_factor(with_ridge(&mut csr, ridge), pool)? {
                        Some(f) => (LargePre::Chol { keep, f: Box::new(f) }, Some((AssembledBlock::Csr(csr), None))),
                        None => (LargePre::Jacobi, None),
                    },
                    None => (LargePre::Jacobi, None),
                };
                let _ = t2;
                fb_res
            }
        };
        chol_s = t1.elapsed().as_secs_f64();
        res
    } else {
        (LargePre::Jacobi, None)
    };
    if ctx.verbose >= 2 {
        let blk = &ops.st.blocks[q];
        let kind = match &out {
            LargePre::BandChol { .. } => "band-chol",
            LargePre::Chol { .. } => "sparse-chol",
            LargePre::Jacobi => "block-jacobi",
        };
        ctx.log(&format!(
            "fixreg: escalate slope block {q} (G={} b={}) -> {kind} in {:.4}s (asm {asm_s:.4}s chol {chol_s:.4}s)",
            blk.g,
            blk.b,
            t0.elapsed().as_secs_f64()
        ));
    }
    Ok((out, blk_ret.filter(|_| !ridge)))
}

fn attach_slope_woodbury(
    ops: SOps,
    pre: &mut SPre,
    scratch: &mut PassScratch,
    assembled: AssembledBlock,
    fused_small: Option<(Vec<f64>, Vec<f64>)>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    let st = ops.st;
    if pre.large.len() != 1 || st.m_small > 32 {
        return Ok(());
    }
    if st.m_small > 0 && pre.small.is_none() {
        return Ok(());
    }
    let large_keep = match &pre.large[0] {
        LargePre::Chol { keep, .. } | LargePre::BandChol { keep, .. } => keep.clone(),
        LargePre::Jacobi => return Ok(()),
    };
    let blk = &st.blocks[st.nsmall];
    let g_l = blk.g * blk.b;
    let small_keep: Vec<u32> = pre.small.as_ref().map(|d| d.keep().to_vec()).unwrap_or_default();
    let ks = small_keep.len();
    if (st.n as u64).saturating_mul(ks as u64) > 200_000_000 {
        return Ok(());
    }
    let t = Instant::now();
    let (s_ss, s_ls) = if ks > 0 {
        if let Some((ss, sl)) = fused_small {
            debug_assert_eq!(ss.len(), ks * ks);
            debug_assert_eq!(sl.len(), large_keep.len() * ks);
            (ss, sl)
        } else {
            let mut e_s = vec![0.0; st.m * ks];
            for (a, &gk) in small_keep.iter().enumerate() {
                e_s[gk as usize * ks + a] = 1.0;
            }
            let mut out = vec![0.0; st.m * ks];
            ops.apply(&e_s, ks, &mut out, scratch, pool)?;
            let mut s_ss = vec![0.0; ks * ks];
            for (a, &gk) in small_keep.iter().enumerate() {
                s_ss[a * ks..(a + 1) * ks].copy_from_slice(&out[gk as usize * ks..(gk as usize + 1) * ks]);
            }
            let nl = large_keep.len();
            let mut s_ls = vec![0.0; nl * ks];
            for (i, &lk) in large_keep.iter().enumerate() {
                let src = (blk.off + lk as usize) * ks;
                s_ls[i * ks..(i + 1) * ks].copy_from_slice(&out[src..src + ks]);
            }
            (s_ss, s_ls)
        }
    } else {
        (Vec::new(), Vec::new())
    };
    if ks > 0 {
        let bf = match &pre.large[0] {
            LargePre::Chol { f, .. } => BlockFactor::Sparse(f),
            LargePre::BandChol { f, .. } => BlockFactor::Band(f),
            LargePre::Jacobi => unreachable!(),
        };
        let wb = coupled::build_woodbury_factor(small_keep.clone(), large_keep.clone(), g_l, blk.off, &s_ss, &s_ls, bf, pool)?;
        pre.coupled = Some(wb);
    }
    match assembled {
        AssembledBlock::Band(raw) => {
            let nnz_est = (raw.upper_nnz as usize).saturating_mul(2).saturating_add(raw.n);
            if nnz_est <= 2 * st.n {
                pre.explicit_op = Some(ExplicitOp::from_band_raw(small_keep, large_keep, g_l, blk.off, s_ss, s_ls, raw));
            }
        }
        AssembledBlock::Csr(csr) => {
            if csr.val.len() <= 2 * st.n {
                let large_is_id = large_keep.len() == g_l && large_keep.iter().enumerate().all(|(i, &k)| k as usize == i);
                pre.explicit_op = Some(ExplicitOp::Block1 {
                    small_keep,
                    large_keep,
                    large_is_id,
                    g_l,
                    off_l: blk.off,
                    s_ss,
                    s_ls,
                    s_ll: csr,
                });
            }
        }
    }
    if ctx.verbose >= 2 && (pre.coupled.is_some() || pre.explicit_op.is_some()) {
        ctx.log(&format!(
            "fixreg: slope block1 coupled -> woodbury (ks={ks}, explicit_op={}) in {:.4}s",
            pre.explicit_op.is_some(),
            t.elapsed().as_secs_f64()
        ));
    }
    Ok(())
}

struct SSys<'a> {
    ops: SOps<'a>,
    pre: &'a mut SPre,
    scratch: PassScratch,
    w: usize,
    can_escalate: bool,
    large_fresh: bool,
    cfg: &'a SolverConfig,
}

impl CgSystem for SSys<'_> {
    fn matvec(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<(), RfError> {
        if self.large_fresh && (self.ops.st.m_small == 0 || self.pre.small.is_some()) {
            if let Some(op) = &self.pre.explicit_op {
                op.apply(self.ops.st.m, p, q, self.w, pool);
                return Ok(());
            }
        }
        self.ops.apply(p, self.w, q, &mut self.scratch, pool)
    }

    fn precond(&mut self, r: &[f64], z: &mut [f64], pool: &Pool) {
        self.pre.apply(self.ops, r, z, self.w, pool);
    }

    fn exact(&self) -> bool {
        let st = self.ops.st;
        (st.m_small == st.m && self.pre.small.is_some())
            || (self.large_fresh
                && self.pre.large.len() == 1
                && matches!(self.pre.large.first(), Some(LargePre::Chol { .. } | LargePre::BandChol { .. }))
                && (st.nsmall == 0 || (self.pre.small.is_some() && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. })))))
    }

    fn can_escalate(&self) -> bool {
        self.can_escalate
    }

    fn wants_fast_early_probe(&self) -> bool {
        self.can_escalate && self.pre.large.len() == 1 && self.ops.st.m_small <= 32
    }

    fn escalate(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError> {
        self.can_escalate = false;
        let mut changed = false;
        let single_small: &[u32] = if self.pre.large.len() == 1 && self.ops.st.m_small <= 32 {
            self.pre.small.as_ref().map(|d| d.keep()).unwrap_or(&[])
        } else {
            &[]
        };
        let mut first_blk: Option<(AssembledBlock, Option<(Vec<f64>, Vec<f64>)>)> = None;
        for k in 0..self.pre.large.len() {
            if matches!(self.pre.large[k], LargePre::Jacobi) {
                let sk = if k == 0 { single_small } else { &[] };
                let (lp, blk_opt) = escalate_block(self.ops, self.ops.st.nsmall + k, sk, false, self.cfg, pool, ctx)?;
                changed |= !matches!(lp, LargePre::Jacobi);
                self.pre.large[k] = lp;
                if k == 0 && self.pre.large.len() == 1 {
                    first_blk = blk_opt;
                }
            }
        }
        if self.pre.large.len() == 1 {
            if let Some((assembled, fused_small)) = first_blk {
                attach_slope_woodbury(self.ops, self.pre, &mut self.scratch, assembled, fused_small, pool, ctx)?;
            }
        }
        if changed {
            self.large_fresh = true;
        }
        Ok(changed)
    }

    fn probe(&mut self, p: &cg::Probe, pool: &Pool, ctx: &Ctx) -> Result<Option<bool>, RfError> {
        if self.can_escalate {
            if p.k == cg::FAST_EARLY_PROBE_AT && p.rho_hat > 0.20 && p.remaining > 18.0 {
                return self.escalate(pool, ctx).map(Some);
            }
            if (p.k == cg::SLOPE_PROBE_AT || p.k == cg::EARLY_PROBE_AT) && p.rho_hat > 0.45 && p.remaining > 18.0 {
                return self.escalate(pool, ctx).map(Some);
            }
        }
        Ok(None)
    }
}

/// FE solver for designs with heterogeneous slopes (see the module docs).
pub struct SlopeSolver {
    st: SlopeStructure,
    ws: SlopeWeights,
    pre: SPre,
    /// Session terms: (intercept, slope count, levels) and FE1 for `term_values`.
    term_info: Vec<(bool, usize, usize)>,
    fe1: Option<usize>,
    /// The bases of the session's slopes the structure works with, per term.
    bases: Vec<Option<LevelBasis>>,
    /// [`SlopeSolver::with_little_information`] for the current weights, once needed.
    ridged: Option<(SPre, Vec<f64>)>,
    /// Cross products do not tell all directions of this model apart: solve on the rows.
    by_rows: bool,
    /// Vectors that may be lost ([`InBases::faint`]), in row order.
    faint: Vec<Vec<f64>>,
    /// Something that slopes tell got lost in the rounding of their values ([`InBases::lost`]).
    lost: bool,
    basic_fresh: bool,
    escalated: bool,
    large_fresh: bool,
    base_iters: Option<usize>,
    need_refactor: bool,
    cfg: SolverConfig,
}

/// Whether the sum of squares `left` of a column with sum of squares `whole` consists of rounding errors: the
/// fixed effects explain it. What is not a number stays so.
fn only_rounding(left: f64, whole: f64) -> bool {
    !whole.is_finite() || left <= LEFT_ROUNDING[0].powi(2) * whole
}

impl SlopeSolver {
    /// Builds the solver for session `terms` (kept order) and kept-order `weights`.
    pub fn new(terms: &[Term], weights: Option<&[f64]>, n: usize, cfg: SolverConfig, pool: &Pool, ctx: &Ctx) -> Result<SlopeSolver, RfError> {
        let mut t = Instant::now();
        if weights.is_some_and(|w| w.len() != n) {
            return Err(RfError::InvalidInput("weight length differs from the kept sample".into()));
        }
        let InBases { terms, bases, faint, lost } = in_level_bases(terms, n, pool)?;
        let terms = &terms[..];
        let mut st = build_structure(terms, n, cfg.small_limit, pool)?;
        st.acc_bytes_max = cfg.acc_bytes_max;
        log_phase(ctx, &mut t, "slope structure");
        ctx.check()?;
        let w_rows = match weights {
            Some(w) => {
                let mut v = alloc_uninit::<f64>(n)?;
                if n <= CHUNK || pool.threads() <= 1 {
                    for (o, &k) in v.iter_mut().zip(&st.pi) {
                        o.write(w[k as usize]);
                    }
                } else {
                    pool.install(|| {
                        v.par_chunks_mut(CHUNK).zip(st.pi.par_chunks(CHUNK)).for_each(|(oc, pc)| {
                            for (o, &k) in oc.iter_mut().zip(pc) {
                                o.write(w[k as usize]);
                            }
                        })
                    });
                }
                // SAFETY: `st.pi` has length `n`, so every element of `v` was written.
                Some(unsafe { assume_init(v) })
            }
            None => None,
        };
        let ws = slope_weights(&st, w_rows, pool)?;
        log_phase(ctx, &mut t, "slope weights/diag");
        if ctx.verbose >= 2 {
            let blocks: Vec<String> = st
                .blocks
                .iter()
                .map(|b| format!("{}:{}x{}{}", b.term, b.g, b.b, if b.small { "s" } else { "L" }))
                .collect();
            ctx.log(&format!(
                "fixreg: n={} E=term {} (G={} b={}) m={} (small {}) blocks [{}]",
                st.n,
                st.e,
                st.ge,
                st.be,
                st.m,
                st.m_small,
                blocks.join(" ")
            ));
        }
        let nl = st.nb - st.nsmall;
        let faint = faint.iter().map(|v| st.pi.iter().map(|&i| v[i as usize]).collect()).collect();
        let mut solver = SlopeSolver {
            pre: SPre { small: None, small_diag: Vec::new(), large: (0..nl).map(|_| LargePre::Jacobi).collect(), coupled: None, explicit_op: None },
            ridged: None,
            by_rows: false,
            term_info: terms.iter().map(|t| (t.intercept, t.slopes.len(), t.g)).collect(),
            fe1: fe1_index(terms),
            bases,
            faint,
            lost,
            st,
            ws,
            basic_fresh: false,
            escalated: false,
            large_fresh: true,
            base_iters: None,
            need_refactor: false,
            cfg,
        };
        if solver.st.m > 0 {
            solver.check_directions(terms, pool, ctx)?;
        }
        solver.check_faint(pool, ctx)?;
        Ok(solver)
    }

    /// Takes the fixed effects out of the rows `z` by the reduced equations, starting from the coefficients `x`.
    /// Returns the iterations, or None if that failed: `z` and the coefficients are then of no use.
    ///
    /// Cross products lose digits where slopes are nearly collinear with other effects, and PCG judges its error by
    /// the preconditioner, which does not show directions that this one lacks. So the residuals themselves are
    /// checked, and what the fixed effects still explain of them is solved for again, with the smaller
    /// rounding errors of the smaller numbers.
    #[allow(clippy::too_many_arguments)]
    fn solve_reduced(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        x: &mut Vec<f64>,
        mut alpha: Option<&mut [f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<usize>, RfError> {
        let m = self.st.m;
        let mut t = Instant::now();
        self.ensure_basic(pool)?;
        if self.need_refactor {
            self.refresh_large(pool, ctx)?;
            self.need_refactor = false;
        }
        log_phase(ctx, &mut t, "preconditioner");
        let mut scratch = PassScratch::default();
        let mut iterations = 0;
        // Sums of squares of the columns, of what the last round started from, and net of E; what was left before it.
        let (mut whole, mut size, mut before, mut last) = (Vec::new(), Vec::new(), Vec::new(), vec![f64::INFINITY; r]);
        for round in 0..=ROUNDS {
            let (mut rhs, ex) = SOps { st: &self.st, ws: &self.ws }.rhs(z, r, &mut scratch, pool)?;
            log_phase(ctx, &mut t, "rhs pass");
            ctx.check()?;
            let (wsq, wsum, ss1) = (&ex[..r], &ex[r..2 * r], &ex[2 * r..]);
            let sw = self.ws.sw;
            let mut ss0: Vec<f64> = (0..r)
                .map(|j| {
                    let s = wsq[j] - wsum[j] * wsum[j] / sw;
                    if s > 1e-15 * wsq[j] { s } else { 0.0 }
                })
                .collect();
            if round == 0 {
                whole = wsq.to_vec();
            } else {
                let mut left = self.left(&self.pre, &rhs, ss1, &size, o.tol, pool)?;
                for j in (0..r).filter(|&j| only_rounding(ss1[j], whole[j])) {
                    left[j][1] = 0.0;
                }
                let most = left.iter().map(|l| l[1]).fold(0.0, f64::max);
                if ctx.verbose >= 2 {
                    ctx.log(&format!("fixreg: the fixed effects still explain {most:.1e} of the residuals (1 = allowed)"));
                }
                if most <= 1.0 {
                    return Ok(Some(iterations));
                }
                if round == ROUNDS || (0..r).any(|j| left[j][1] > 1.0 && !(left[j][0] < 0.1 * last[j] && ss1[j] <= before[j])) {
                    // No tolerance is worth more than this.
                    let fine = |j: usize| left[j][1] <= 1.0 || left[j][0] <= LEFT_ENOUGH * ss1[j].sqrt();
                    return Ok((0..r).all(fine).then_some(iterations));
                }
                for j in 0..r {
                    last[j] = left[j][0];
                    if left[j][1] <= 1.0 {
                        ss0[j] = 0.0;
                    }
                }
            }
            let mut step = if round == 0 { std::mem::take(x) } else { alloc_vec(m * r, 0.0)? };
            for j in (0..r).filter(|&j| ss0[j] == 0.0) {
                (0..m).for_each(|i| (step[i * r + j], rhs[i * r + j]) = (0.0, 0.0));
            }
            let can_escalate = !self.escalated && self.st.has_large() && self.cfg.sparse_chol;
            let mut sys = SSys {
                ops: SOps { st: &self.st, ws: &self.ws },
                pre: &mut self.pre,
                scratch,
                w: r,
                can_escalate,
                large_fresh: self.large_fresh,
                cfg: &self.cfg,
            };
            let out = cg::pcg(&mut sys, &rhs, &mut step, r, ss1, &ss0, o.tol, o.maxiter, pool, ctx)?;
            let steps = out.iterations.max(1);
            iterations += steps;
            let changed = out.escalated || !sys.can_escalate && can_escalate;
            scratch = sys.scratch;
            if changed {
                self.escalated = true;
                self.large_fresh = true;
                self.base_iters = None;
            }
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: pcg {} iterations (escalated: {})", out.iterations, out.escalated));
            }
            if self.escalated && round == 0 {
                match self.base_iters {
                    None => self.base_iters = Some(steps),
                    Some(base) if !self.large_fresh && steps > 30.max(2 * base) => self.need_refactor = true,
                    Some(_) => {}
                }
            }
            log_phase(ctx, &mut t, "pcg");
            ctx.check()?;
            (size, before) = (wsq.to_vec(), ss1.to_vec());
            let mut more = if round > 0 && alpha.is_some() { Some(alloc_vec(self.st.ge * self.st.be * r, 0.0)?) } else { None };
            SOps { st: &self.st, ws: &self.ws }.residualize_rows(z, r, &step, if round == 0 { alpha.as_deref_mut() } else { more.as_deref_mut() }, pool);
            log_phase(ctx, &mut t, "residualize pass");
            if round == 0 {
                *x = step;
            } else {
                x.iter_mut().zip(&step).for_each(|(x, s)| *x += s);
                if let (Some(alpha), Some(more)) = (alpha.as_deref_mut(), &more) {
                    alpha.iter_mut().zip(more).for_each(|(a, m)| *a += m);
                }
            }
        }
        unreachable!("the last round returns")
    }

    /// Factors the large blocks for the current weights. False: they were already, or cannot be.
    fn factor_anew(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError> {
        self.ensure_basic(pool)?;
        if !self.st.has_large() || !self.cfg.sparse_chol || self.escalated && self.large_fresh {
            return Ok(false);
        }
        if !self.escalated {
            let ops = SOps { st: &self.st, ws: &self.ws };
            for (k, block) in self.pre.large.iter_mut().enumerate() {
                *block = escalate_block(ops, self.st.nsmall + k, &[], false, &self.cfg, pool, ctx)?.0;
            }
            self.escalated = true;
        }
        self.refresh_large(pool, ctx)?;
        self.need_refactor = false;
        Ok(true)
    }

    /// The factors of S + `RIDGE` diag(S). Rounding turns the pivot 0 of a direction without information into
    /// 1e-16 / v^2, where v is the share of the coordinate in that direction, and that can exceed the cutoff
    /// for pivots. The ridge makes it 1e-7 / v^2, which no rounding hides, so that no direction with little
    /// information is lost. Also the sums of squares of all columns.
    fn with_little_information(&self, pool: &Pool, ctx: &Ctx) -> Result<(SPre, Vec<f64>), RfError> {
        let ops = SOps { st: &self.st, ws: &self.ws };
        let ms = self.st.m_small;
        let mut sizes = alloc_vec(self.st.m, 0.0)?;
        for (q, blk) in self.st.blocks.iter().enumerate().filter(|(_, blk)| !blk.small) {
            let (st, w, minv, b) = (&self.st, &self.ws.w_rows, &self.ws.minv, blk.b);
            let gram = if st.diag_in_row_order(q) { diag_rows(st, w, minv, q, pool)? } else { diag_levels(st, w, minv, q, pool)? }.0;
            (0..blk.g * b).for_each(|i| sizes[blk.off + i] = gram[i / b * b * b + i % b * (b + 1)]);
        }
        let mut pre = SPre { small: None, small_diag: Vec::new(), large: self.pre.large.iter().map(|_| LargePre::Jacobi).collect(), coupled: None, explicit_op: None };
        if ms > 0 {
            let (mut a, gram) = ops.assemble_small(pool)?;
            sizes[..ms].copy_from_slice(&gram);
            (0..ms).for_each(|k| a[k * ms + k] *= 1.0 + RIDGE);
            pre.small = Some(Dense::factor(&a, ms, &self.ws.redundant[..ms], pool)?);
        }
        if self.cfg.sparse_chol {
            for (k, block) in pre.large.iter_mut().enumerate() {
                *block = escalate_block(ops, self.st.nsmall + k, &[], true, &self.cfg, pool, ctx)?.0;
            }
        }
        Ok((pre, sizes))
    }

    /// The same by conjugate gradients on the rows (CGLS), for models whose cross products do not tell directions
    /// with little information from those without. No digits are lost to cross products: every step takes from
    /// the residuals `z` as much as it can, judged by the residuals, so that they never grow. The
    /// preconditioner is the sum of that of `solve_reduced`, next to exact for all but the lost directions, and
    /// of [`SlopeSolver::with_little_information`], which has them all.
    ///
    /// Among them are redundant directions, whose rows are only the rounding errors of their columns. A step along
    /// one would take something from the residuals that the fixed effects do not explain, and leave them orthogonal
    /// to these, so that nothing showed. Hence the rounding errors of all steps are added up and kept small.
    ///
    /// `whole` holds the sums of squares of the columns before anything was taken from them. A column of which no
    /// more than `explained` is left (the root of the sum of squares) counts as explained, whatever it is.
    #[allow(clippy::too_many_arguments)]
    fn solve_rows(&mut self, z: &mut [f64], r: usize, o: &SolveOpts, whole: &[f64], explained: &[f64], x: &mut Vec<f64>, mut alpha: Option<&mut [f64]>, pool: &Pool, ctx: &Ctx) -> Result<usize, RfError> {
        let (n, m) = (self.st.n, self.st.m);
        self.factor_anew(pool, ctx)?;
        if self.ridged.is_none() {
            self.ridged = Some(self.with_little_information(pool, ctx)?);
        }
        let (ridged, sizes) = self.ridged.as_ref().expect("just made");
        *x = alloc_vec(m * r, 0.0)?;
        let mut scratch = PassScratch::default();
        let ops = SOps { st: &self.st, ws: &self.ws };
        let w = ops.ws.w_rows.as_deref();
        ops.residualize_rows(z, r, x, alpha.as_deref_mut(), pool);
        let (mut p, mut v) = (alloc_vec(m * r, 0.0)?, alloc_vec(n * r, 0.0)?);
        let mut alpha_p = if alpha.is_some() { Some(alloc_vec(ops.st.ge * ops.st.be * r, 0.0)?) } else { None };
        let mut old = vec![0.0; r];
        // Columns that are worked on, those whose last step was not taken, and those for which there is none.
        let (mut open, mut refused, mut broken) = (vec![true; r], vec![false; r], vec![false; r]);
        // Bounds on the rounding errors of the steps, and the size of the contributions to rows of coefficients.
        let mut lost = vec![0.0f64; r];
        let size = |x: &[f64]| {
            let ss = par::sum_chunks(pool, m, CHUNK, r, |range, acc| {
                for i in range {
                    acc.iter_mut().zip(&x[i * r..(i + 1) * r]).for_each(|(s, x)| *s += sizes[i] * x * x);
                }
            });
            ss.into_iter().map(f64::sqrt).collect::<Vec<f64>>()
        };
        // The most that may be left.
        let most = |j: usize, ss: &[f64]| (LEFT_MOST[0].max(10.0 * o.tol).powi(2) * ss[j] + LEFT_MOST[1].powi(2) * whole[j]).sqrt();
        // Rounding errors do not matter where the column is explained with them or without.
        let lost_share = |j: usize, lost: f64, ss: &[f64]| if ss[j].sqrt() + lost <= explained[j] { 0.0 } else { lost / (LOST_MOST * ss[j].sqrt()) };
        // What the last steps took from the sums of squares: a lower bound on what was left before them.
        let window = if o.tol >= 1e-5 { 3 } else { cg::WINDOW };
        let mut taken = vec![[f64::INFINITY; cg::WINDOW]; r];
        // The least of gamma, which measures what is left, and when; the first iteration of the next check.
        let mut best = vec![(f64::INFINITY, 0); r];
        let (mut stalled, mut patience) = (vec![false; r], vec![STALL.min(20 + 2 * m); r]);
        let mut next = 0;
        // Every column at about its best, to go back to from steps that only followed rounding errors.
        let (mut kept, mut kept_gamma, mut kept_lost) = ([z.to_vec(), x.clone(), alpha.as_deref().map_or(Vec::new(), <[f64]>::to_vec)], vec![f64::INFINITY; r], vec![0.0; r]);
        let copy = |to: &mut [f64], from: &[f64], j: usize| to.chunks_exact_mut(r).zip(from.chunks_exact(r)).for_each(|(to, from)| to[j] = from[j]);
        for k in 0..=o.maxiter {
            ctx.check()?;
            let (rhs, ex) = ops.rhs(z, r, &mut scratch, pool)?;
            let ss = &ex[2 * r..];
            let mut g = alloc_vec(m * r, 0.0)?;
            self.pre.apply(ops, &rhs, &mut g, r, pool);
            let mut more = alloc_vec(m * r, 0.0)?;
            ridged.apply(ops, &rhs, &mut more, r, pool);
            g.iter_mut().zip(&more).for_each(|(g, m)| *g += m);
            let gamma = cg::dots(&rhs, &g, r, pool);
            // Signs of the end, but what is left decides.
            let mut ended = vec![true; r];
            for j in (0..r).filter(|&j| open[j]) {
                let last: f64 = taken[j][..window].iter().sum();
                let small = last <= o.tol.max(1e-12).powi(2) * ss[j] + LEFT_ROUNDING[0].powi(2) * whole[j];
                // Rounding errors, of which the ridge makes up to 1 / RIDGE times as many.
                let noise = gamma[j] <= 1e-30 / RIDGE * ss[j] || only_rounding(ss[j], whole[j]);
                if gamma[j] < best[j].0 {
                    best[j] = (gamma[j], k);
                }
                if gamma[j] < 0.25 * kept_gamma[j] {
                    (kept_gamma[j], kept_lost[j]) = (gamma[j], lost[j]);
                    let now: [&[f64]; 3] = [&*z, &*x, alpha.as_deref().unwrap_or(&[])];
                    kept.iter_mut().zip(now).for_each(|(kept, now)| copy(kept, now, j));
                }
                broken[j] |= !gamma[j].is_finite();
                ended[j] = broken[j] || small || noise || stalled[j] || k == o.maxiter;
            }
            if k == o.maxiter || (0..r).any(|j| open[j] && ended[j] && (k >= next || stalled[j])) {
                let (sharp, all) = (self.left(&self.pre, &rhs, ss, whole, o.tol, pool)?, self.left(ridged, &rhs, ss, whole, o.tol, pool)?);
                // The rows of the coefficients have rounding errors as well.
                let fitted = if alpha.is_some() { size(x) } else { vec![0.0; r] };
                // Shares of the most allowed: of what is left, and of the rounding errors.
                let share: Vec<[f64; 2]> = (0..r)
                    .map(|j| match sharp[j][0].max(all[j][0]) {
                        _ if !whole[j].is_finite() => [0.0; 2],
                        left => [if left == 0.0 { 0.0 } else { left / most(j, ss) }, lost_share(j, lost[j].max(0.5 * f64::EPSILON * fitted[j]), ss)],
                    })
                    .collect();
                let within = |j: usize| share[j][0] <= if stalled[j] { STALLED } else { 1.0 } && share[j][1] <= 1.0;
                let enough = (0..r).all(within);
                let [top, top_lost] = [0, 1].map(|c| share.iter().fold(0.0, |a: f64, s| a.max(s[c])));
                if ctx.verbose >= 2 {
                    ctx.log(&format!("fixreg: {k} iterations on the rows, the fixed effects still explain {top:.1e} of the residuals, rounding {top_lost:.1e} (1 = most allowed)"));
                }
                (0..r).for_each(|j| open[j] &= !(broken[j] || ended[j] && within(j)));
                for j in 0..r {
                    if open[j] && stalled[j] {
                        (stalled[j], best[j]) = (false, (f64::INFINITY, k));
                        patience[j] *= 4;
                    }
                }
                if k == o.maxiter || !open.contains(&true) {
                    if !enough {
                        let error = crate::glm::irls::fmt_e((top * LEFT_MOST[0].max(10.0 * o.tol)).max(top_lost * LOST_MOST), 1);
                        return Err(RfError::Code(430, format!("the fixed effects could not be taken out with enough digits (error {error})")));
                    }
                    // The steps have left rounding errors that the first effect explains.
                    let none = alloc_vec(m * r, 0.0)?;
                    ops.residualize_rows(z, r, &none, alpha_p.as_deref_mut(), pool);
                    if let (Some(alpha), Some(more)) = (alpha.as_deref_mut(), &alpha_p) {
                        alpha.iter_mut().zip(more).for_each(|(a, m)| *a += m);
                    }
                    return Ok(k.max(1));
                }
                next = k + CHECK_EVERY;
            }
            // Where nothing has improved for long, back to the best, which the next iteration judges.
            for j in 0..r {
                if open[j] && k >= best[j].1 + patience[j] {
                    (stalled[j], lost[j]) = (true, kept_lost[j]);
                    copy(z, &kept[0], j);
                    copy(x, &kept[1], j);
                    if let Some(alpha) = alpha.as_deref_mut() {
                        copy(alpha, &kept[2], j);
                    }
                }
            }
            for (p, g) in p.chunks_exact_mut(r).zip(g.chunks_exact(r)) {
                for j in 0..r {
                    p[j] = if !open[j] || stalled[j] { 0.0 } else { g[j] + if k > 0 { gamma[j] / old[j] * p[j] } else { 0.0 } };
                }
            }
            old = gamma;
            let sized = size(&p);
            // The rows of the direction p, net of E and with the sign turned.
            pool.install(|| v.par_chunks_mut(CHUNK).for_each(|v| v.fill(0.0)));
            ops.residualize_rows(&mut v, r, &p, alpha_p.as_deref_mut(), pool);
            let sums = par::sum_chunks(pool, n, CHUNK, 2 * r, |range, acc| {
                let (zv, vv) = acc.split_at_mut(r);
                for i in range {
                    let w = w.map_or(1.0, |w| w[i]);
                    for j in 0..r {
                        let v = v[i * r + j];
                        zv[j] += w * z[i * r + j] * v;
                        vv[j] += w * v * v;
                    }
                }
            });
            let step: Vec<f64> = (0..r)
                .map(|j| {
                    let (zv, vv) = (sums[j], sums[r + j]);
                    let step = -zv / vv;
                    if !open[j] || stalled[j] {
                        return 0.0;
                    }
                    if !step.is_finite() {
                        broken[j] = true;
                        return 0.0;
                    }
                    let more = 0.5 * f64::EPSILON * step.abs() * sized[j];
                    let most = explained[j].max(LOST_MOST * ss[j].sqrt()).min(FEW_DIGITS * zv.abs() / vv.sqrt());
                    if !more.is_finite() || more > most {
                        // Once more from where it stands, without the earlier steps.
                        (0..m).for_each(|i| p[i * r + j] = 0.0);
                        broken[j] |= refused[j];
                        refused[j] = true;
                        return 0.0;
                    }
                    refused[j] = false;
                    lost[j] += more;
                    taken[j][k % window] = zv * zv / vv;
                    step
                })
                .collect();
            let add = |to: &mut [f64], by: &[f64]| {
                for (to, by) in to.chunks_exact_mut(r).zip(by.chunks_exact(r)) {
                    (0..r).for_each(|j| to[j] += step[j] * by[j]);
                }
            };
            pool.install(|| z.par_chunks_mut(CHUNK * r).zip(v.par_chunks(CHUNK * r)).for_each(|(z, v)| add(z, v)));
            add(x, &p);
            if let (Some(alpha), Some(alpha_p)) = (alpha.as_deref_mut(), &alpha_p) {
                add(alpha, alpha_p);
            }
        }
        unreachable!("the last iteration returns")
    }

    /// How much the fixed effects still explain of each column of residuals: the size of that part, and the
    /// same relative to what `tol` allows. `rhs` and `ss` are the reduced right-hand side and the sums of squares of
    /// the residuals, `size` the sums of squares of what they were computed from. Measured in the diagonal of S,
    /// which shows directions that the preconditioner `pre` has lost, and in `pre`, which gives those with little
    /// information their weight.
    fn left(&self, pre: &SPre, rhs: &[f64], ss: &[f64], size: &[f64], tol: f64, pool: &Pool) -> Result<Vec<[f64; 2]>, RfError> {
        let (st, w) = (&self.st, ss.len());
        let mut z = alloc_vec(rhs.len(), 0.0f64)?;
        pre.apply(SOps { st, ws: &self.ws }, rhs, &mut z, w, pool);
        let mut sums = vec![[0.0f64; 2]; w];
        for (blk, d) in st.blocks.iter().zip(&self.ws.dblk) {
            let b = blk.b;
            for i in (0..blk.g * b).filter(|i| !self.ws.redundant[blk.off + i]) {
                let (g, a, at) = (i / b, i % b, (blk.off + i) * w);
                let d = if blk.small { self.pre.small_diag[blk.off + i] } else { d[g * b * b + a * (b + 1)] };
                for (j, s) in sums.iter_mut().enumerate() {
                    let left = rhs[at + j];
                    s[0] += if d > 0.0 { left * left / d } else { 0.0 };
                    s[1] += left * z[at + j];
                }
            }
        }
        let part = |j: usize, c: usize| {
            let left = if sums[j][c].is_finite() { sums[j][c].max(0.0).sqrt() } else { f64::INFINITY };
            let allowed = ((LEFT_TOL * tol).powi(2) * ss[j] + LEFT_ROUNDING[c].powi(2) * size[j]).sqrt();
            let share = if left == 0.0 { 0.0 } else { left / allowed };
            [left, if share.is_nan() { f64::INFINITY } else { share }]
        };
        Ok((0..w).map(|j| [0, 1].map(|u| part(j, 0)[u].max(part(j, 1)[u]))).collect())
    }

    /// Errors if a vector that the fixed effects contain is not absorbed with the current weights.
    fn check_faint(&mut self, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        let faint = std::mem::take(&mut self.faint);
        for v in &faint {
            let left = self.left_of(v, LOST_MOST, pool, ctx)?;
            if left.is_nan() || left > 1e-12 {
                return Err(RfError::InvalidInput(
                    "a slope variable in absorb() varies too little next to its mean to tell its slopes from the other fixed effects; \
                     absorb the intercepts of that term too (## instead of #)"
                        .into(),
                ));
            }
        }
        self.faint = faint;
        Ok(())
    }

    /// Whether the solution by cross products loses a direction, tried on a random combination of the columns of
    /// all `terms`. If so, the model is solved on the rows from here on. The residuals do not tell: such a
    /// direction has next to no weight in the reduced equations.
    fn check_directions(&mut self, terms: &[Term], pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        let mut rng = SplitMix64::new(0x5eed);
        let mut v = alloc_vec(self.st.n, 0.0f64)?;
        for t in terms {
            for x in t.intercept.then_some(None).into_iter().chain(t.slopes.iter().map(Some)) {
                let x = |i: usize| x.map_or(1.0, |x| x[i]);
                let mut size = alloc_vec(t.g, 0.0f64)?;
                t.codes.iter().enumerate().for_each(|(i, &g)| size[g as usize] += x(i) * x(i));
                let by: Vec<f64> = size.iter().map(|&s| (rng.next_f64() - 0.5) / if s > 0.0 { s.sqrt() } else { 1.0 }).collect();
                self.st.pi.iter().zip(&mut v).for_each(|(&i, v)| *v += by[t.codes[i as usize] as usize] * x(i as usize));
            }
        }
        let left = self.left_of(&v, 5e-9, pool, ctx)?;
        if left.is_nan() || left > 1e-16 {
            let error = crate::glm::irls::fmt_e(left.sqrt(), 1);
            return Err(RfError::Code(430, format!("the slopes in absorb() are too close to other fixed effects for double precision (error {error})")));
        }
        Ok(())
    }

    /// Weighted sum of squares left of the vector `v`, which the fixed effects contain, taken out on the rows if
    /// the reduced equations lose a part of it: one that stays however often they are solved for what is left.
    /// Rounding errors up to `limit` do not matter.
    fn left_of(&mut self, v: &[f64], limit: f64, pool: &Pool, ctx: &Ctx) -> Result<f64, RfError> {
        let ss = |v: &[f64], ws: &SlopeWeights| v.iter().enumerate().map(|(i, v)| ws.w(i) * v * v).sum::<f64>();
        let whole = ss(v, &self.ws);
        let o = SolveOpts { tol: 1e-10, maxiter: 16_000, want_coefs: false };
        loop {
            let by_rows = self.by_rows;
            let mut rest = v.to_vec();
            let mut left = whole;
            for _ in 0..3 {
                let before = left;
                let solved = if self.by_rows {
                    self.solve_rows(&mut rest, 1, &o, &[whole], &[limit], &mut Vec::new(), None, pool, ctx).map(|_| ())
                } else {
                    self.residualize(&mut rest, 1, &o, None, pool, ctx).map(|_| ())
                };
                left = match solved {
                    Ok(()) => ss(&rest, &self.ws),
                    Err(RfError::Code(430, _)) => f64::INFINITY,
                    Err(e) => return Err(e),
                };
                if ctx.verbose >= 2 {
                    ctx.log(&format!("fixreg: {left:.1e} left of a combination of the fixed effects (sum of squares {whole:.1e})"));
                }
                if left <= 1e-20 + 1e-24 * whole || left.is_nan() || left > 1e-4 * before {
                    break;
                }
            }
            if by_rows || left <= 1e-20 + 1e-24 * whole {
                return Ok(left);
            }
            self.by_rows = true;
        }
    }

    /// Kernels bound to the current structure and weights.
    pub fn ops(&self) -> SOps<'_> {
        SOps { st: &self.st, ws: &self.ws }
    }

    pub fn structure(&self) -> &SlopeStructure {
        &self.st
    }

    /// Names of the current large-block preconditioners.
    pub fn precond_kinds(&self) -> Vec<&'static str> {
        self.pre
            .large
            .iter()
            .map(|p| match p {
                LargePre::BandChol { .. } => "band-chol",
                LargePre::Chol { .. } => "sparse-chol",
                LargePre::Jacobi => "block-jacobi",
            })
            .collect()
    }

    /// Rebuilds the escalated factors for the current weights at the next `residualize`.
    pub fn request_refactor(&mut self) {
        if self.escalated {
            self.need_refactor = true;
        }
    }

    fn ensure_basic(&mut self, pool: &Pool) -> Result<(), RfError> {
        if self.basic_fresh {
            return Ok(());
        }
        let ms = self.st.m_small;
        self.pre.small = if ms > 0 {
            let (a, gram) = SOps { st: &self.st, ws: &self.ws }.assemble_small(pool)?;
            for (k, red) in self.ws.redundant[..ms].iter_mut().enumerate() {
                *red = !(a[k * ms + k] > REDUNDANT * gram[k]);
            }
            self.pre.small_diag = (0..ms).map(|k| a[k * ms + k]).collect();
            Some(Dense::factor(&a, ms, &self.ws.redundant[..ms], pool)?)
        } else {
            None
        };
        self.basic_fresh = true;
        Ok(())
    }

    fn refresh_large(&mut self, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        self.pre.coupled = None;
        self.pre.explicit_op = None;
        let ops = SOps { st: &self.st, ws: &self.ws };
        let single_small: &[u32] = if self.pre.large.len() == 1 && self.st.m_small <= 32 {
            self.pre.small.as_ref().map(|d| d.keep()).unwrap_or(&[])
        } else {
            &[]
        };
        let mut first_blk: Option<(AssembledBlock, Option<(Vec<f64>, Vec<f64>)>)> = None;
        for k in 0..self.pre.large.len() {
            let q = self.st.nsmall + k;
            let sk = if k == 0 { single_small } else { &[] };
            let mut refactored_blk = None;
            let refreshed = match &mut self.pre.large[k] {
                LargePre::Jacobi => true,
                LargePre::BandChol { keep, f } => {
                    match ops.assemble_block_band_1x2_raw(q, sk, &self.cfg, pool)? {
                        Some((raw, k2, fused)) if k2 == *keep => {
                            let ok = f.refactor_from_band_raw(&raw)?;
                            if ok {
                                refactored_blk = Some((AssembledBlock::Band(raw), fused));
                            }
                            ok
                        }
                        _ => false,
                    }
                }
                LargePre::Chol { keep, f } => {
                    let assembled = match ops.assemble_block_band_1x2(q, sk, &self.cfg, pool)? {
                        Some((csr, k2, fused)) => Some((csr, k2, fused)),
                        None => ops.assemble_block(q, &self.cfg, pool)?.map(|(csr, k2)| (csr, k2, None)),
                    };
                    match assembled {
                        Some((csr, k2, fused)) if k2 == *keep => {
                            let ok = f.refactor(&csr, pool)?;
                            if ok {
                                refactored_blk = Some((AssembledBlock::Csr(csr), fused));
                            }
                            ok
                        }
                        _ => false,
                    }
                }
            };
            if refreshed {
                if k == 0 && self.pre.large.len() == 1 {
                    first_blk = refactored_blk;
                }
            } else {
                let (lp, blk_opt) = escalate_block(ops, q, sk, false, &self.cfg, pool, ctx)?;
                self.pre.large[k] = lp;
                if k == 0 && self.pre.large.len() == 1 {
                    first_blk = blk_opt;
                }
            }
            ctx.check()?;
        }
        if self.pre.large.len() == 1 {
            if let Some((assembled, fused_small)) = first_blk {
                let mut scratch = PassScratch::default();
                attach_slope_woodbury(ops, &mut self.pre, &mut scratch, assembled, fused_small, pool, ctx)?;
            }
        }
        self.large_fresh = true;
        self.base_iters = None;
        Ok(())
    }
}

impl Absorber for SlopeSolver {
    fn n(&self) -> usize {
        self.st.n
    }

    fn note(&self) -> Option<&'static str> {
        self.lost.then_some(
            "some slopes in absorb() differ from each other or from other fixed effects by no more than the rounding of their values, and are \
             treated as collinear; if they should not be, absorb the intercepts of that term too (## instead of #), and subtract a constant \
             from a variable with a large mean before taking its powers",
        )
    }

    fn slopes_stand_out(&self, sep: &[bool], times: f64) -> bool {
        let st = &self.st;
        let raise = |top: &mut [f64; 2], i: usize, x: f64| {
            let t = &mut top[usize::from(sep[i])];
            *t = t.max(x.abs());
        };
        // A value of 1e-15 of the largest is a 0 that was computed.
        let out = |&[rest, own]: &[f64; 2]| own > times * rest && rest > 1e-15 * own;
        // The slope variables themselves, from their values `z` in level `l` of term `q`.
        let raw = |q: usize, l: usize, z: &[f64], x: &mut Vec<f64>| {
            x.clear();
            x.extend_from_slice(z);
            if let Some(b) = &self.bases[q] {
                b.raw(l, z, x);
            }
        };
        let mut x = Vec::new();
        for s in 0..st.ge {
            let mut top = vec![[0.0f64; 2]; st.e_ns];
            for i in st.rows(s) {
                raw(st.e, s, st.he_raw(i), &mut x);
                for (t, &x) in top.iter_mut().zip(&x) {
                    raise(t, i, x);
                }
            }
            if top.iter().any(out) {
                return true;
            }
        }
        let mut top = vec![[0.0f64; 2]; st.m];
        for i in 0..st.n {
            for (q, blk) in st.blocks.iter().enumerate() {
                let c = st.coord(i, q) + usize::from(blk.icpt);
                raw(blk.term, st.code(i, q), st.hq_raw(i, blk), &mut x);
                for (j, &x) in x.iter().enumerate() {
                    raise(&mut top[c + j], i, x);
                }
            }
        }
        top.iter().any(out)
    }

    fn row_order(&self) -> &[u32] {
        &self.st.pi
    }

    fn weights(&self) -> Option<&[f64]> {
        self.ws.w_rows.as_deref()
    }

    fn set_weights(&mut self, w: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        if w.is_some_and(|v| v.len() != self.st.n || !par::all_positive(v, pool)) {
            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
        }
        ctx.check()?;
        let w_rows = w.map(|v| par::copy_into(self.ws.w_rows.take(), v, pool)).transpose()?;
        self.ws = slope_weights(&self.st, w_rows, pool)?;
        self.basic_fresh = false;
        self.pre.coupled = None;
        self.pre.explicit_op = None;
        self.ridged = None;
        if self.escalated {
            self.large_fresh = false;
        }
        self.check_faint(pool, ctx)
    }

    fn residualize(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<SolveInfo, RfError> {
        let (n, m) = (self.st.n, self.st.m);
        let pe = self.st.ge * self.st.be;
        if z.len() != n * r {
            return Err(RfError::InvalidInput("residualize: block size differs from n*R".into()));
        }
        if warm.is_some_and(|wc| wc.r != r || wc.p != m + pe) {
            return Err(RfError::InvalidInput("residualize: warm start has a different shape".into()));
        }
        if r == 0 {
            return Ok(SolveInfo { iterations: 1, escalated: false, coefs: o.want_coefs.then(|| FeCoefs { p: m + pe, r, data: Vec::new() }), exact: false });
        }
        ctx.check()?;
        let mut t = Instant::now();
        let mut x = match warm {
            Some(wc) => wc.data[..m * r].to_vec(),
            None => alloc_vec(m * r, 0.0)?,
        };
        let mut alpha = if o.want_coefs { Some(alloc_vec(pe * r, 0.0)?) } else { None };
        let mut iterations = 1;
        if m == 0 {
            SOps { st: &self.st, ws: &self.ws }.residualize_rows(z, r, &x, alpha.as_deref_mut(), pool);
        } else {
            let whole = par::copy_into(None, z, pool)?;
            let mut done = if self.by_rows { None } else { self.solve_reduced(z, r, o, &mut x, alpha.as_deref_mut(), pool, ctx)? };
            if !self.by_rows && done.is_none() && self.factor_anew(pool, ctx)? {
                z.copy_from_slice(&whole);
                x = alloc_vec(m * r, 0.0)?;
                done = self.solve_reduced(z, r, o, &mut x, alpha.as_deref_mut(), pool, ctx)?;
            }
            iterations = match done {
                Some(iterations) => iterations,
                None => {
                    self.by_rows = true;
                    z.copy_from_slice(&whole);
                    drop(whole);
                    let ws = &self.ws;
                    let whole = par::sum_chunks(pool, n, CHUNK, r, |range, acc| {
                        for i in range {
                            acc.iter_mut().zip(&z[i * r..(i + 1) * r]).for_each(|(s, v)| *s += ws.w(i) * v * v);
                        }
                    });
                    let explained: Vec<f64> = whole.iter().map(|s| LEFT_MOST[0] * s.sqrt()).collect();
                    self.solve_rows(z, r, o, &whole, &explained, &mut x, alpha.as_deref_mut(), pool, ctx)?
                }
            };
        }
        log_phase(ctx, &mut t, "slope effects");
        let coefs = alpha.map(|a| {
            let mut data = x;
            data.extend_from_slice(&a);
            FeCoefs { p: m + pe, r, data }
        });
        let escalated = self.pre.large.iter().any(|b| !matches!(b, LargePre::Jacobi));
        Ok(SolveInfo { iterations, escalated, coefs, exact: false })
    }

    fn fit_rows(&self, c: &FeCoefs, col: usize, pool: &Pool) -> Vec<f64> {
        let v = c.col(col);
        let m = self.st.m;
        SOps { st: &self.st, ws: &self.ws }.fit_rows(&v[..m], &v[m..], pool)
    }

    fn term_values(&self, c: &FeCoefs, col: usize) -> Vec<Vec<f64>> {
        let v = c.col(col);
        let st = &self.st;
        // Per term: slot vectors.
        let mut vals: Vec<Vec<Vec<f64>>> = vec![Vec::new(); self.term_info.len()];
        vals[st.e] = (0..st.be).map(|k| (0..st.ge).map(|g| v[st.m + g * st.be + k]).collect()).collect();
        let mut by_term = vec![usize::MAX; self.term_info.len()];
        for (q, blk) in st.blocks.iter().enumerate() {
            by_term[blk.term] = q;
            vals[blk.term] = (0..blk.b).map(|k| (0..blk.g).map(|g| v[blk.off + g * blk.b + k]).collect()).collect();
        }
        to_raw(&self.bases, |q| self.term_info[q].0, &mut vals);
        if let Some(f) = self.fe1 {
            for (tq, &(icpt, ns, g)) in self.term_info.iter().enumerate() {
                if tq == f || !icpt || ns > 0 {
                    continue;
                }
                let q = by_term[tq];
                let mut nr = vec![0.0; g];
                for i in 0..st.n {
                    nr[st.code(i, q)] += self.ws.w(i);
                }
                let mean: f64 = vals[tq][0].iter().zip(&nr).map(|(a, w)| a * w).sum::<f64>() / self.ws.sw;
                vals[tq][0].iter_mut().for_each(|a| *a -= mean);
                vals[f][0].iter_mut().for_each(|a| *a += mean);
            }
        }
        vals.into_iter().flatten().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    #[test]
    fn sweep_inverts_and_drops_dependent_pivots() {
        let mut rng = SplitMix64::new(3);
        let k = 4;
        let b: Vec<f64> = (0..k * k).map(|_| rng.next_f64() - 0.5).collect();
        let mut a = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                a[i * k + j] = (0..k).map(|l| b[i * k + l] * b[j * k + l]).sum::<f64>() + if i == j { 0.1 } else { 0.0 };
            }
        }
        let refd: Vec<f64> = (0..k).map(|i| a[i * k + i]).collect();
        let mut g = a.clone();
        sweep_ginv(&mut g, k, &refd, 1e-12);
        for i in 0..k {
            for j in 0..k {
                let v: f64 = (0..k).map(|l| a[i * k + l] * g[l * k + j]).sum();
                assert!((v - f64::from(u8::from(i == j))).abs() < 1e-10, "A*A^-1 ({i},{j}) = {v}");
            }
        }
        // Column 2 = column 0 + column 1: dropped, A G A = A.
        let x: Vec<[f64; 3]> = (0..6).map(|_| [rng.next_f64(), rng.next_f64(), 0.0]).map(|[p, q, _]| [p, q, p + q]).collect();
        let mut a3 = vec![0.0; 9];
        for r in &x {
            for i in 0..3 {
                for j in 0..3 {
                    a3[i * 3 + j] += r[i] * r[j];
                }
            }
        }
        let refd3: Vec<f64> = (0..3).map(|i| a3[i * 4]).collect();
        let mut g3 = a3.clone();
        sweep_ginv(&mut g3, 3, &refd3, 1e-12);
        assert!((0..3).all(|j| g3[2 * 3 + j] == 0.0 && g3[j * 3 + 2] == 0.0));
        for i in 0..3 {
            for j in 0..3 {
                let v: f64 = (0..3).flat_map(|l| (0..3).map(move |m| (l, m))).map(|(l, m)| a3[i * 3 + l] * g3[l * 3 + m] * a3[m * 3 + j]).sum();
                assert!((v - a3[i * 3 + j]).abs() < 1e-10 * a3[0].abs().max(1.0), "AGA ({i},{j})");
            }
        }
    }

    #[test]
    fn assemble_block_band_1x2_matches_general_and_woodbury_determinism() {
        use crate::par::with_pool;

        let make_terms = |banded: bool| -> (usize, Vec<Term>, Vec<f64>) {
            let mut rng = SplitMix64::new(if banded { 5150 } else { 5151 });
            let n_segs = 1_500usize;
            let mut e_codes = Vec::new();
            let mut s_codes = Vec::new();
            let mut l_codes = Vec::new();
            let mut x2_vals = Vec::new();
            let mut w_vals = Vec::new();
            let max_firm = if banded { (n_segs / 2 + 40) as u32 } else { 300u32 };
            for s in 0..n_segs {
                let base = (s / 2) as u32;
                let mode = s % 6;
                let len = match mode {
                    0 => 4, // purely all_same firm across years with varying x2 -> nonzero slope in S_LS
                    1 => 5, // consecutive sorted firms
                    2 => 5, // reverse-order firms
                    _ => 4, // consecutive + occasional outlier > 16
                };
                for j in 0..len {
                    e_codes.push(s as u32);
                    s_codes.push(((s + j) % 6) as u32);
                    let firm = if !banded {
                        (rng.next_u64() % u64::from(max_firm)) as u32
                    } else if s == 10 && j < 2 {
                        5 // firm 5 has constant 0.0 slope (kept intercept + redundant slope)
                    } else if s == 11 && j == 0 {
                        5
                    } else if mode == 0 {
                        base
                    } else if mode == 2 {
                        base + (len - 1 - j) as u32
                    } else if s % 43 == 0 && j == len - 1 {
                        base + 24 // > 16 outlier (< 5% of pairs)
                    } else {
                        base + j as u32
                    };
                    let firm = firm.min(max_firm - 1);
                    l_codes.push(firm);
                    let x2 = if banded && firm == 5 { 0.0 } else { 0.25 + 1.5 * rng.next_f64() - 0.5 * (j as f64) };
                    x2_vals.push(x2);
                    w_vals.push(0.4 + 1.3 * rng.next_f64());
                }
            }
            let n = e_codes.len();
            let terms = vec![
                Term {
                    factors: vec![0],
                    codes: e_codes.into(),
                    g: n_segs,
                    intercept: true,
                    slopes: Vec::new(),
                    slope_vars: Vec::new(),
                    save: false,
                },
                Term {
                    factors: vec![1],
                    codes: s_codes.into(),
                    g: 6,
                    intercept: true,
                    slopes: Vec::new(),
                    slope_vars: Vec::new(),
                    save: false,
                },
                Term {
                    factors: vec![2],
                    codes: l_codes.into(),
                    g: max_firm as usize,
                    intercept: true,
                    slopes: vec![x2_vals],
                    slope_vars: vec![0],
                    save: false,
                },
            ];
            (n, terms, w_vals)
        };

        let (n, terms, w_base) = make_terms(true);
        let cfg = SolverConfig::default();

        for weighted in [false, true] {
            let mut det = Vec::new();
            for threads in [1usize, 4] {
                with_pool(threads, |pool| {
                    let st = build_structure(&terms, n, 64, pool).unwrap();
                    assert_eq!(st.be, 1);
                    assert_eq!(st.nsmall, 1);
                    assert_eq!(st.blocks.len(), 2);
                    let q = 1usize;
                    let blk = &st.blocks[q];
                    assert_eq!((blk.b, blk.ns), (2, 1));
                    let wr = weighted.then(|| st.pi.iter().map(|&p| w_base[p as usize]).collect());
                    let mut ws = slope_weights(&st, wr, pool).unwrap();
                    let (a_sm, gram_sm) = SOps { st: &st, ws: &ws }.assemble_small(pool).unwrap();
                    let ms = st.m_small;
                    for (k, red) in ws.redundant[..ms].iter_mut().enumerate() {
                        *red = !(a_sm[k * ms + k] > REDUNDANT * gram_sm[k]);
                    }
                    let dense = Dense::factor(&a_sm, ms, &ws.redundant[..ms], pool).unwrap();
                    let small_keep = dense.keep();
                    let ks = small_keep.len();
                    assert!(ks > 0 && ks <= 32);

                    let ops = SOps { st: &st, ws: &ws };
                    let (csr_b, keep_b, fused_opt) = ops
                        .assemble_block_band_1x2(q, small_keep, &cfg, pool)
                        .unwrap()
                        .expect("banded 1x2 assembly should succeed");
                    let (ss_b, sl_b) = fused_opt.expect("fused small coupling expected");

                    // Also check `!FUSE_SMALL` path with empty `small_keep`.
                    let (csr_nf, keep_nf, fused_nf) = ops
                        .assemble_block_band_1x2(q, &[], &cfg, pool)
                        .unwrap()
                        .expect("non-fused 1x2 banded assembly should succeed");
                    assert!(fused_nf.is_none());
                    assert_eq!(keep_nf, keep_b);
                    assert_eq!(csr_nf.ptr, csr_b.ptr);
                    assert_eq!(csr_nf.col, csr_b.col);
                    assert!(csr_nf.val.iter().zip(&csr_b.val).all(|(x, y)| x.to_bits() == y.to_bits()));

                    // General reference assembly + `ops.apply` Woodbury cross-terms.
                    let (csr_ref, keep_ref) = ops.assemble_block(q, &cfg, pool).unwrap().unwrap();
                    assert_eq!(keep_b, keep_ref);
                    assert!(keep_b.contains(&(5 * 2)) && !keep_b.contains(&(5 * 2 + 1)), "expected kept icpt + redundant slope");
                    assert_eq!(csr_b.ptr, csr_ref.ptr);
                    assert_eq!(csr_b.col, csr_ref.col);
                    let val_err = csr_b.val.iter().zip(&csr_ref.val).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                    assert!(val_err <= 1e-11, "weighted={weighted} val_err={val_err}");

                    // Confirm >16 level outlier actually exists in CSR.
                    let mut new_to_lv = vec![0usize; keep_b.len()];
                    for (idx, &c) in keep_b.iter().enumerate() {
                        new_to_lv[idx] = c as usize / 2;
                    }
                    let has_outlier = (0..csr_b.n).any(|r| {
                        let lr = new_to_lv[r];
                        csr_b.col[csr_b.ptr[r] as usize..csr_b.ptr[r + 1] as usize]
                            .iter()
                            .any(|&c| new_to_lv[c as usize] > lr + 16)
                    });
                    assert!(has_outlier, "expected >16 level outlier edge");

                    let mut e_s = vec![0.0; st.m * ks];
                    for (a, &gk) in small_keep.iter().enumerate() {
                        e_s[gk as usize * ks + a] = 1.0;
                    }
                    let mut out = vec![0.0; st.m * ks];
                    let mut sc = PassScratch::default();
                    ops.apply(&e_s, ks, &mut out, &mut sc, pool).unwrap();
                    let mut ss_ref = vec![0.0; ks * ks];
                    for (a, &gk) in small_keep.iter().enumerate() {
                        ss_ref[a * ks..(a + 1) * ks].copy_from_slice(&out[gk as usize * ks..(gk as usize + 1) * ks]);
                    }
                    let mut sl_ref = vec![0.0; keep_b.len() * ks];
                    for (i, &lk) in keep_b.iter().enumerate() {
                        let src = (blk.off + lk as usize) * ks;
                        sl_ref[i * ks..(i + 1) * ks].copy_from_slice(&out[src..src + ks]);
                    }
                    let ss_err = ss_b.iter().zip(&ss_ref).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                    let sl_err = sl_b.iter().zip(&sl_ref).map(|(x, y)| (x - y).abs()).fold(0.0f64, f64::max);
                    assert!(ss_err <= 1e-11, "weighted={weighted} ss_err={ss_err}");
                    assert!(sl_err <= 1e-11, "weighted={weighted} sl_err={sl_err}");
                    assert!(ss_b.iter().map(|v| v.abs()).fold(0.0f64, f64::max) > 1e-3);
                    let slope_max = keep_b
                        .iter()
                        .enumerate()
                        .filter(|&(_, &lk)| lk % 2 == 1)
                        .flat_map(|(i, _)| sl_b[i * ks..(i + 1) * ks].iter().copied())
                        .map(f64::abs)
                        .fold(0.0f64, f64::max);
                    assert!(slope_max > 1e-3, "expected nontrivial slope rows in s_ls");

                    det.push((csr_b.ptr, csr_b.col, csr_b.val, keep_b, ss_b, sl_b));
                })
                .unwrap();
            }
            assert_eq!(det[0].0, det[1].0);
            assert_eq!(det[0].1, det[1].1);
            assert!(det[0].2.iter().zip(&det[1].2).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert_eq!(det[0].3, det[1].3);
            assert!(det[0].4.iter().zip(&det[1].4).all(|(a, b)| a.to_bits() == b.to_bits()));
            assert!(det[0].5.iter().zip(&det[1].5).all(|(a, b)| a.to_bits() == b.to_bits()));
        }

        // Non-banded graph must cleanly fall back (`Ok(None)`).
        let (n_nb, terms_nb, _) = make_terms(false);
        with_pool(1, |pool| {
            let st_nb = build_structure(&terms_nb, n_nb, 64, pool).unwrap();
            let ws_nb = slope_weights(&st_nb, None, pool).unwrap();
            let ops_nb = SOps { st: &st_nb, ws: &ws_nb };
            assert!(ops_nb.assemble_block_band_1x2(1, &[], &cfg, pool).unwrap().is_none());
        })
        .unwrap();
    }

    #[test]
    fn assemble_small_fast_path_matches_general_and_determinism() {
        use crate::par::with_pool;

        for (ms_test, unit_v_expect) in [(1usize, true), (12usize, true), (64usize, true), (8usize, false)] {
            let mut rng = SplitMix64::new(9001 + ms_test as u64 + u64::from(unit_v_expect));
            let n_segs = if ms_test == 64 { 18_000usize } else { 3_000usize };
            let mut e_codes = Vec::new();
            let mut s_codes = Vec::new();
            let mut l_codes = Vec::new();
            let mut x_small = Vec::new();
            let mut x_large = Vec::new();
            let mut w_vals = Vec::new();
            for s in 0..n_segs {
                let len = match s % 5 {
                    0 => 1, // singleton (still updates gd[c])
                    1 => 4, // repeated single level in segment
                    _ => 5, // mixed small levels
                };
                let fixed_c = (s % ms_test) as u32;
                for j in 0..len {
                    e_codes.push(s as u32);
                    let sc = if s % 5 == 1 {
                        fixed_c
                    } else {
                        ((s * 3 + j * 7) % ms_test) as u32
                    };
                    s_codes.push(sc);
                    l_codes.push(((s + j * 13) % 400) as u32);
                    x_small.push(0.4 + 1.1 * rng.next_f64());
                    x_large.push(0.2 + 0.9 * rng.next_f64());
                    w_vals.push(0.3 + 1.7 * rng.next_f64());
                }
            }
            let n = e_codes.len();
            let small_term = if unit_v_expect {
                Term {
                    factors: vec![1],
                    codes: s_codes.into(),
                    g: ms_test,
                    intercept: true,
                    slopes: Vec::new(),
                    slope_vars: Vec::new(),
                    save: false,
                }
            } else {
                Term {
                    factors: vec![1],
                    codes: s_codes.into(),
                    g: ms_test,
                    intercept: false,
                    slopes: vec![x_small],
                    slope_vars: vec![0],
                    save: false,
                }
            };
            let terms = vec![
                Term {
                    factors: vec![0],
                    codes: e_codes.into(),
                    g: n_segs,
                    intercept: true,
                    slopes: Vec::new(),
                    slope_vars: Vec::new(),
                    save: false,
                },
                small_term,
                Term {
                    factors: vec![2],
                    codes: l_codes.into(),
                    g: 400,
                    intercept: true,
                    slopes: vec![x_large],
                    slope_vars: vec![1],
                    save: false,
                },
            ];
            for weighted in [false, true] {
                let mut det = Vec::new();
                for nt in [1usize, 4usize] {
                    with_pool(nt, |pool| {
                        let st = build_structure(&terms, n, 64, pool).unwrap();
                        assert_eq!(st.m_small, ms_test);
                        assert!(st.parts.len() >= 2 || ms_test != 64);
                        let ws = slope_weights(&st, weighted.then(|| w_vals.clone()), pool).unwrap();
                        let ops = SOps { st: &st, ws: &ws };
                        let (full_f, gram_f) = ops.assemble_small(pool).unwrap();
                        let (full_g, gram_g) = ops.assemble_small_general(pool).unwrap();
                        let full_scale = full_g.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
                        let gram_scale = gram_g.iter().map(|v| v.abs()).fold(1.0f64, f64::max);
                        let err_f = full_f.iter().zip(&full_g).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        let err_g = gram_f.iter().zip(&gram_g).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
                        assert!(
                            err_f <= 1e-12 * full_scale,
                            "ms={ms_test} unit_v={unit_v_expect} weighted={weighted} err_f={err_f}"
                        );
                        assert!(
                            err_g <= 1e-12 * gram_scale,
                            "ms={ms_test} unit_v={unit_v_expect} weighted={weighted} err_g={err_g}"
                        );
                        det.push((full_f, gram_f));
                    })
                    .unwrap();
                }
                assert!(
                    det[0].0.iter().zip(&det[1].0).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "full determinism failed ms={ms_test} unit_v={unit_v_expect} weighted={weighted}"
                );
                assert!(
                    det[0].1.iter().zip(&det[1].1).all(|(a, b)| a.to_bits() == b.to_bits()),
                    "gram determinism failed ms={ms_test} unit_v={unit_v_expect} weighted={weighted}"
                );
            }
        }
    }
}

#[inline]
fn combine_zero_f64(dst: &mut [f64], src: &mut [f64], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: `avx2` was checked by `has_avx2_fma()`.
        unsafe { combine_zero_f64_avx2(dst, src) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
    for (d, s) in dst.iter_mut().zip(src.iter_mut()) {
        *d += *s;
        *s = 0.0;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn combine_zero_f64_avx2(dst: &mut [f64], src: &mut [f64]) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd};
    let len = dst.len().min(src.len());
    let zero = _mm256_setzero_pd();
    let dp = dst.as_mut_ptr();
    let sp = src.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= len {
        unsafe {
            let vd = _mm256_loadu_pd(dp.add(i));
            let vs = _mm256_loadu_pd(sp.add(i));
            _mm256_storeu_pd(dp.add(i), _mm256_add_pd(vd, vs));
            _mm256_storeu_pd(sp.add(i), zero);
        }
        i += 4;
    }
    while i < len {
        unsafe {
            *dp.add(i) += *sp.add(i);
            *sp.add(i) = 0.0;
        }
        i += 1;
    }
}
