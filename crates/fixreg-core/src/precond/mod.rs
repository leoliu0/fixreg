//! Block-Jacobi preconditioner over the reduced system S (plan D5): an exact dense factor of
//! the small super-block, and per large block either Jacobi or (after escalation) an exact
//! sparse Cholesky or an approximate Cholesky of the block Laplacian. Alternatively a single
//! exact sparse Cholesky of the joint S over all blocks (cross-block coupling included), which
//! replaces the block-Jacobi preconditioner entirely.

pub mod approx_chol;
pub mod band_chol;
pub mod coupled;
pub mod dense;
pub mod eisenstat;
pub mod jacobi;
pub mod sparse_chol;

use std::ops::Range;

use faer::Mat;
use rayon::prelude::*;

use crate::par::Pool;
use crate::structure::Structure;

/// Right-hand-side columns per sparse-Cholesky solve task. Fixed (not derived from the thread
/// count) so that every column is solved with the same grouping at any thread count (D3).
pub const SOLVE_COLS: usize = 4;

/// (block, column range) solve tasks for the factored blocks among `large`: sparse-Cholesky
/// blocks in groups of [`SOLVE_COLS`] columns, approximate-Cholesky blocks one column each.
pub fn solve_tasks<T>(large: &[T], w: usize, kind: impl Fn(&T) -> Option<usize>) -> Vec<(usize, Range<usize>)> {
    let mut tasks = Vec::new();
    for (b, bp) in large.iter().enumerate() {
        if let Some(cols) = kind(bp) {
            tasks.extend((0..w.div_ceil(cols)).map(|c| (b, c * cols..((c + 1) * cols).min(w))));
        }
    }
    tasks
}

/// Preconditioner of one large block.
pub enum BlockPrecond {
    Jacobi,
    /// `rebuild`: estimated cost of assembling and factoring the block again for new weights
    /// (single-thread seconds of the solver's deterministic cost model).
    SparseChol { keep: Vec<u32>, f: Box<sparse_chol::SparseChol>, rebuild: f64, row_nnz: Vec<u32> },
    /// Exact banded + border `L D L^T` factor of block 1 (`bw <= 32, border <= 32`).
    BandChol { keep: Vec<u32>, f: Box<band_chol::BandBorderChol>, rebuild: f64 },
    ApproxChol { keep: Vec<u32>, f: Box<approx_chol::ApproxChol>, rebuild: f64 },
}

impl BlockPrecond {
    pub fn name(&self) -> &'static str {
        match self {
            BlockPrecond::Jacobi => "jacobi",
            BlockPrecond::SparseChol { .. } => "sparse-chol",
            BlockPrecond::BandChol { .. } => "band-chol",
            BlockPrecond::ApproxChol { .. } => "approx-chol",
        }
    }
}

/// Exact sparse Cholesky of the joint S over the kept (non-redundant) coordinates of all blocks.
pub struct Joint {
    /// Kept global coordinates (ascending).
    pub keep: Vec<u32>,
    pub f: Box<sparse_chol::SparseChol>,
}

pub struct Precond {
    pub small: Option<dense::Dense>,
    /// 1/diag(S) (0 for redundant coordinates); used by Jacobi blocks.
    pub inv_diag: Vec<f64>,
    /// One entry per large block (blocks `ns..nb` of the structure).
    pub large: Vec<BlockPrecond>,
    /// When set, M = the joint factor (the block preconditioners are unused).
    pub joint: Option<Joint>,
    /// Coupled cross-block preconditioner (Woodbury or symmetric block Gauss-Seidel).
    pub coupled: Option<coupled::CoupledPrecond>,
    /// Explicit CSR / block representation of S when assembled fresh within budgets.
    pub explicit_op: Option<coupled::ExplicitOp>,
    /// Diagonally unit-scaled Eisenstat SSOR preconditioner / solver for expander graphs.
    pub eisenstat: Option<eisenstat::EisenstatSsor>,
}

impl Precond {
    /// z = M^-1 r for row-major m x w blocks.
    pub fn apply(&self, st: &Structure, r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
        if let Some(j) = &self.joint {
            apply_joint(j, r, z, w, pool);
            return;
        }
        if let Some(es) = &self.eisenstat {
            es.apply(st.m, r, z, w, pool);
            return;
        }
        if let Some(cp) = &self.coupled {
            cp.apply(st, self, r, z, w, pool);
            return;
        }
        let has_jacobi_large = self.large.iter().any(|bp| matches!(bp, BlockPrecond::Jacobi));
        if let Some(d) = &self.small {
            if has_jacobi_large {
                let ms = st.m_small;
                jacobi::apply(&self.inv_diag[ms..], &r[ms * w..], &mut z[ms * w..], w, pool);
            }
            d.apply(r, z, st.m_small, w, pool);
        } else if has_jacobi_large || st.m_small > 0 {
            jacobi::apply(&self.inv_diag, r, z, w, pool);
        }
        let ns = st.blocks.iter().filter(|b| b.small).count();
        if self.large.len() == 1 {
            if let BlockPrecond::BandChol { keep, f, .. } = &self.large[0] {
                let blk = &st.blocks[ns];
                if keep.len() < blk.g {
                    z[blk.off * w..(blk.off + blk.g) * w].fill(0.0);
                }
                f.solve_strided(keep, r, blk.off, w, z, blk.off, w, w, pool);
                return;
            }
        }
        // The factored blocks are independent: every (block, column group) is solved
        // sequentially in its own task, and the tasks run concurrently.
        let tasks = solve_tasks(&self.large, w, |bp| match bp {
            BlockPrecond::Jacobi => None,
            BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. } => Some(SOLVE_COLS),
            BlockPrecond::ApproxChol { .. } => Some(1),
        });
        if tasks.is_empty() {
            return;
        }
        for (b, bp) in self.large.iter().enumerate() {
            let (BlockPrecond::SparseChol { keep, .. }
            | BlockPrecond::BandChol { keep, .. }
            | BlockPrecond::ApproxChol { keep, .. }) = bp
            else {
                continue;
            };
            let blk = &st.blocks[ns + b];
            if keep.len() < blk.g {
                z[blk.off * w..(blk.off + blk.g) * w].fill(0.0);
            }
        }
        if tasks.len() <= 1 || pool.threads() <= 1 {
            let mut rhs_col = Vec::new();
            for (b, cols) in &tasks {
                let off = st.blocks[ns + *b].off;
                match &self.large[*b] {
                    BlockPrecond::SparseChol { keep, f, .. } => {
                        let mut rhs =
                            Mat::<f64>::from_fn(keep.len(), cols.len(), |i, j| r[(off + keep[i] as usize) * w + cols.start + j]);
                        f.solve(&mut rhs);
                        for (j, c) in cols.clone().enumerate() {
                            let col = rhs.col_as_slice(j);
                            for (&k, &v) in keep.iter().zip(col) {
                                z[(off + k as usize) * w + c] = v;
                            }
                        }
                    }
                    BlockPrecond::BandChol { keep, f, .. } => {
                        let mut rhs =
                            Mat::<f64>::from_fn(keep.len(), cols.len(), |i, j| r[(off + keep[i] as usize) * w + cols.start + j]);
                        f.solve_mat(&mut rhs, pool);
                        for (j, c) in cols.clone().enumerate() {
                            let col = rhs.col_as_slice(j);
                            for (&k, &v) in keep.iter().zip(col) {
                                z[(off + k as usize) * w + c] = v;
                            }
                        }
                    }
                    BlockPrecond::ApproxChol { keep, f, .. } => {
                        rhs_col.resize(keep.len(), 0.0);
                        let c = cols.start;
                        for (d, &k) in rhs_col.iter_mut().zip(keep.iter()) {
                            *d = r[(off + k as usize) * w + c];
                        }
                        let work = f.solve_into_pooled(&rhs_col[..keep.len()]);
                        for (&k, &v) in keep.iter().zip(&work[..keep.len()]) {
                            z[(off + k as usize) * w + c] = v;
                        }
                        f.push_buf(work);
                    }
                    BlockPrecond::Jacobi => unreachable!("Jacobi blocks have no solve task"),
                }
            }
            return;
        }
        enum TaskSol {
            Mat(Mat<f64>),
            Col(Vec<f64>),
        }
        let solve_one = |(b, cols): &(usize, Range<usize>)| {
            let off = st.blocks[ns + *b].off;
            match &self.large[*b] {
                BlockPrecond::SparseChol { keep, f, .. } => {
                    let mut rhs =
                        Mat::<f64>::from_fn(keep.len(), cols.len(), |i, j| r[(off + keep[i] as usize) * w + cols.start + j]);
                    f.solve(&mut rhs);
                    TaskSol::Mat(rhs)
                }
                BlockPrecond::BandChol { keep, f, .. } => {
                    let mut rhs =
                        Mat::<f64>::from_fn(keep.len(), cols.len(), |i, j| r[(off + keep[i] as usize) * w + cols.start + j]);
                    f.solve_mat(&mut rhs, pool);
                    TaskSol::Mat(rhs)
                }
                BlockPrecond::ApproxChol { keep, f, .. } => {
                    let mut col = f.pop_buf(keep.len());
                    let c = cols.start;
                    for (d, &k) in col.iter_mut().zip(keep.iter()) {
                        *d = r[(off + k as usize) * w + c];
                    }
                    let work = f.solve_into_pooled(&col);
                    f.push_buf(col);
                    TaskSol::Col(work)
                }
                BlockPrecond::Jacobi => unreachable!("Jacobi blocks have no solve task"),
            }
        };
        let sols: Vec<TaskSol> = pool.install(|| tasks.par_iter().map(solve_one).collect());
        for ((b, cols), sol) in tasks.into_iter().zip(sols) {
            let off = st.blocks[ns + b].off;
            match (&self.large[b], sol) {
                (BlockPrecond::SparseChol { keep, .. } | BlockPrecond::BandChol { keep, .. }, TaskSol::Mat(rhs)) => {
                    for (j, c) in cols.enumerate() {
                        let col = rhs.col_as_slice(j);
                        for (&k, &v) in keep.iter().zip(col) {
                            z[(off + k as usize) * w + c] = v;
                        }
                    }
                }
                (BlockPrecond::ApproxChol { keep, f, .. }, TaskSol::Col(work)) => {
                    let c = cols.start;
                    for (&k, &v) in keep.iter().zip(&work[..keep.len()]) {
                        z[(off + k as usize) * w + c] = v;
                    }
                    f.push_buf(work);
                }
                _ => unreachable!("mismatched task solution"),
            }
        }
    }
}

/// z = joint^-1 r on the kept coordinates (redundant ones get 0). Column groups of
/// [`SOLVE_COLS`] are solved sequentially in concurrent tasks (thread-count invariant).
fn apply_joint(j: &Joint, r: &[f64], z: &mut [f64], w: usize, pool: &Pool) {
    let keep = &j.keep;
    let groups: Vec<Range<usize>> = (0..w.div_ceil(SOLVE_COLS)).map(|c| c * SOLVE_COLS..((c + 1) * SOLVE_COLS).min(w)).collect();
    let solve_group = |cols: &Range<usize>| {
        let mut rhs = Mat::<f64>::from_fn(keep.len(), cols.len(), |i, jj| r[keep[i] as usize * w + cols.start + jj]);
        j.f.solve(&mut rhs);
        rhs
    };
    let sols: Vec<Mat<f64>> = if groups.len() <= 1 || pool.threads() <= 1 {
        groups.iter().map(solve_group).collect()
    } else {
        pool.install(|| groups.par_iter().map(solve_group).collect())
    };
    if keep.len() * w < z.len() {
        z.fill(0.0);
    }
    for (cols, sol) in groups.iter().zip(&sols) {
        for (jj, c) in cols.clone().enumerate() {
            let col = sol.col_as_slice(jj);
            for (&k, &v) in keep.iter().zip(col) {
                z[k as usize * w + c] = v;
            }
        }
    }
}
