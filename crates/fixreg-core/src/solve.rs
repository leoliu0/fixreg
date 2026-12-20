//! FE solver (plan D5, Phase 2): `FeSolver` implements [`crate::absorber::Absorber`].
//!
//! `residualize` runs (1) the fused rhs pass over the rows (cell sums, b1, sum wv^2, sum wv),
//! (2) lockstep PCG on the reduced system S x = rhs over the non-FE1 blocks, (3) the fused
//! back-substitution / in-place residualization pass (F is never materialized).
//!
//! FeCoefs layout: p = m + G1 rows, `[x (m x R); alpha1 (G1xR)]`, where x stacks the non-FE1 blocks
//! (small blocks first, then large ones, each in term order; see [`crate::structure`]).
//! Under `noabsorb` G1 = 1 and alpha1 is the weighted mean.

use std::time::Instant;

use rayon::prelude::*;

use crate::absorber::{Absorber, FeCoefs, OlsResidualize, SolveInfo, SolveOpts, fe1_index};
use crate::api::Ctx;
use crate::cg::{self, CgSystem};
use crate::error::RfError;
use crate::operator::{
    CoupledRhs, CoupledStepOut, Csr, JointCells, Ops, PreparedWeights, ReluInitOut, Rhs, Scratch, SegAgg, WeightState,
    refresh_weights, weight_state,
};
use crate::par::{self, CHUNK, Pool, sum_chunks};
use crate::precond::dense::{self, Dense, SmallWork};
use crate::precond::{
    BlockPrecond, Joint, Precond,
    approx_chol::ApproxChol,
    coupled::{self, CoupledPrecond, ExplicitOp},
    eisenstat::{self, EisenstatSsor},
    jacobi,
    sparse_chol::{AnalyzeResult, SparseChol},
};
use crate::session::Term;
use crate::slopes::SlopeSolver;
use crate::stats::{self, ColStats};
use crate::structure::{self, Structure};

/// Assembly-work limit E_b = sum_s d_s^2 for exact assembly of a large block.
pub const MAX_ASSEMBLY_WORK: u64 = 400_000_000;
/// Structural nonzeros limit of an exactly assembled block.
pub const MAX_BLOCK_NNZ: u64 = 30_000_000;
/// Factor entries limit of the joint factor (memory: 8 bytes each).
pub const MAX_JOINT_LEN: usize = 100_000_000;

/// When to factor the joint reduced matrix S over all blocks exactly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointPolicy {
    /// Never (block-Jacobi preconditioner with per-block escalation only).
    Off,
    /// At the PCG probes (iterations 6 and 12 after each start), when the cost model predicts a
    /// saving: the joint build cost plus two exact iterations vs the projected remaining ones.
    Auto,
    /// Before the first iteration whenever the hard budgets allow (tests).
    Always,
}

/// Solver policy knobs (defaults = plan D5).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolverConfig {
    /// Total levels of the blocks factored jointly and exactly (dense).
    pub small_limit: usize,
    /// Largest reduced vector (bytes, all R columns) scattered entirely through per-task
    /// accumulators; larger large blocks use the M x R scratch and level pulls.
    pub acc_bytes_max: usize,
    /// Assembly-work limit E_b for exact assembly of a large block.
    pub max_assembly_work: u64,
    /// Structural nonzeros limit of an exactly assembled block.
    pub max_block_nnz: u64,
    /// Try the exact sparse Cholesky of an assembled block (else approx-chol of it).
    pub sparse_chol: bool,
    /// Joint exact factor of S over all blocks (needs `sparse_chol`; same work/nnz budgets).
    pub joint: JointPolicy,
}

impl Default for SolverConfig {
    fn default() -> Self {
        SolverConfig {
            small_limit: structure::SMALL_LIMIT,
            acc_bytes_max: crate::operator::ACC_BYTES_MAX,
            max_assembly_work: MAX_ASSEMBLY_WORK,
            max_block_nnz: MAX_BLOCK_NNZ,
            sparse_chol: true,
            joint: JointPolicy::Auto,
        }
    }
}

// Deterministic cost model: single-thread seconds on the reference machine (Ryzen 9 9950X),
// fitted on the 1e6-observation AKM / fixest panels with `verbose(2)` phase timings. It never
// depends on the thread count, so the solver path and therefore the result bits are the same at
// any number of threads (plan D3). Single-thread costs are the relevant scale: the matvec and the
// assembly scale ~5x on 16 threads while AMD and small factorizations do not, so at 16 threads
// the joint factor is relatively dearer, but PCG times there are far below every competitor.
/// Fixed per-iteration PCG overhead (vector/sync dispatch + dot reductions).
const C_ITER: f64 = 1.0e-5;
/// Matvec cost per cell and per (block code + column).
const C_CELL: f64 = 5.5e-10;
/// Vector work per reduced coordinate and column (PCG updates, dots, Jacobi).
const C_COORD: f64 = 1.5e-9;
/// Sparse triangular solve cost per factor entry and column (forward + backward pass).
const C_SOLVE: f64 = 3e-10;
/// Joint assembly cost per unit of work (row walks + cells x blocks + dense small block) and
/// per structural nonzero (sorting and writing the rows).
const C_ASM: f64 = 5.0e-10;
const C_ASM_NNZ: f64 = 2.5e-8;
/// AMD cost per structural nonzero of the large-coordinate submatrix (the small coordinates are
/// ordered last without AMD), and symbolic analysis cost per structural nonzero.
const C_AMD: f64 = 1.4e-7;
const C_SYM: f64 = 1e-8;
/// Empirical ratio between actual remaining Jacobi PCG iterations and the short-window
/// extrapolation `p.remaining` at probes k = 6 and k = 12.
const REM_SCALE: f64 = 1.4;
/// Numeric factorization cost per multiply-add and per factor entry.
const C_FLOP: f64 = 1.8e-11;
const C_ENTRY: f64 = 3.0e-9;
/// Block-escalation calibration for single large blocks (single-thread seconds).
const C_FLOP_BLK: f64 = 3.5e-11;
const C_AMD_BLK: f64 = 4.0e-8;
/// Approximate Cholesky build cost per block-matrix nonzero and solve cost per nonzero and column.
const C_ACHOL_BUILD: f64 = 1.2e-7;
const C_ACHOL_SOLVE: f64 = 1.0e-9;
/// Eisenstat SSOR-CG solve cost per strictly-lower nonzero and column per iteration.
const C_EIS_ITER: f64 = 0.8e-9;
/// Small-block dimension above which direct CSR assembly (`assemble_small_sparse`) avoids dense
/// S_SS materialization; below this dense LDL^T is cheaper in L2/L3 cache.
const DIRECT_SPARSE_MIN_K: usize = 1024;
/// Accept the joint factor when its remaining cost is below this share of the projected PCG
/// cost (model uncertainty margin).
const JOINT_MARGIN: f64 = 0.8;
/// Deferred dense small block (every block small, R small): a PCG iteration on cell data that fit
/// in the cache costs C_CELL_CACHED per cell and (block code + column) instead of C_CELL, and
/// the dense assembly costs C_SMALL_ASM per unit of sum_s d_s^2 (fitted at 1e5 observations,
/// 3 FEs: 0.23 ms per Jacobi iteration at R = 2, 3.0 ms assembly). The factor is deferred when
/// it costs more than DEFER_ITERS such iterations.
const C_CELL_CACHED: f64 = 4.5e-10;
const CACHE_BYTES: usize = 32 << 20;
const C_SMALL_ASM: f64 = 8e-10;
const DEFER_ITERS: f64 = 8.0;
/// Sparse small-factor path: assembly of the dense S_SS, scan and CSR extraction, per entry
/// of S_SS (0.058 s at m_s = 4067).
const C_SCAN: f64 = 3.5e-9;

/// Structural statistics of the joint factor (weight independent), filled stage by stage.
#[derive(Clone, Copy, Debug, Default)]
struct JointStats {
    /// 2*sum_s d_s*l_s + cells x blocks + dense small-block work (l_s: large codes of segment s).
    work: Option<u64>,
    /// sum_s d_s^2 (the assembly-work budget measure).
    seg_work: Option<u64>,
    /// Structural nonzeros of the joint matrix and of its large-coordinate submatrix.
    nnz: Option<u64>,
    amd_nnz: Option<u64>,
    len_val: Option<usize>,
    flops: Option<f64>,
}

/// Build stages of the joint factor, in order; costs of finished stages are sunk.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Assemble,
    Analyze,
    Factor,
}

/// Cost of the joint build from `from` on, from the statistics known so far (unknown ones
/// count 0: a lower bound until they are measured).
fn joint_build_cost(st: &Structure, js: &JointStats, from: Stage) -> f64 {
    let graph_bytes = st.m * 64 + js.nnz.unwrap_or(st.m as u64) as usize * 16;
    let cache = if graph_bytes <= (1 << 20) { 0.3 } else { 1.0 };
    let ms2 = (st.m_small * st.m_small) as u64;
    let sparse_nnz = js.nnz.map(|n| n.saturating_sub(ms2));
    let m_large = st.m.saturating_sub(st.m_small).max(1) as f64;
    let deg = js.amd_nnz.map_or(1.0, |a| (a as f64 / m_large).max(1.0));
    let deg_scale = 1.0 + 0.05 * (deg - 8.0).max(0.0);
    let opt = |v: Option<u64>, c: f64| v.map_or(0.0, |v| c * v as f64);
    let assemble = opt(js.work, C_ASM) + opt(sparse_nnz, C_ASM_NNZ * cache);
    let analyze = opt(js.amd_nnz, C_AMD * cache * deg_scale) + opt(sparse_nnz, C_SYM);
    let factor = js.flops.map_or(0.0, |f| C_FLOP * f) + opt(js.len_val.map(|v| v as u64), C_ENTRY);
    let mut c = factor;
    if from <= Stage::Analyze {
        c += analyze;
    }
    if from <= Stage::Assemble {
        c += assemble;
    }
    c
}

/// Cost of a numeric refresh of the joint factor (same pattern: assembly + factorization).
fn joint_refresh_cost(st: &Structure, js: &JointStats) -> f64 {
    joint_build_cost(st, js, Stage::Assemble) - joint_build_cost(st, js, Stage::Analyze) + joint_build_cost(st, js, Stage::Factor)
}

/// Cost of one solve with the joint factor for `r` columns.
fn joint_solve_cost(js: &JointStats, r: usize) -> f64 {
    js.len_val.map_or(0.0, |l| C_SOLVE * (l * r) as f64)
}

/// Cost of one PCG iteration without the preconditioner solve.
fn matvec_cost(st: &Structure, r: usize) -> f64 {
    C_ITER + C_CELL * (st.ncells * (st.nb + r)) as f64 + C_COORD * (st.m * r) as f64
}

/// Cost of one block-Jacobi preconditioner application.
fn block_precond_cost(st: &Structure, pre: &Precond, r: usize) -> f64 {
    if let Some(es) = &pre.eisenstat {
        return C_EIS_ITER * (es.nnz_l() * r) as f64;
    }
    let small = pre.small.as_ref().map_or(0.0, |d| small_apply_cost(st, d.work(), r));
    let mut large_cost = 0.0;
    for bp in &pre.large {
        match bp {
            BlockPrecond::Jacobi => {}
            BlockPrecond::SparseChol { f, .. } => large_cost += C_SOLVE * (f.len_val() * r) as f64,
            BlockPrecond::BandChol { f, .. } => large_cost += C_SOLVE * (f.len_val() * r) as f64,
            BlockPrecond::ApproxChol { f, .. } => large_cost += C_ACHOL_SOLVE * (f.nnz() * r) as f64,
        }
    }
    if matches!(pre.coupled, Some(CoupledPrecond::SbgsMulti { .. })) {
        small + 1.5 * large_cost
    } else {
        small + large_cost
    }
}

/// Cost of one PCG iteration with the Jacobi preconditioner on every coordinate, for the
/// deferral decision of the dense small block.
fn jacobi_iter_cost(st: &Structure, r: usize) -> f64 {
    let c = if st.ncells * (st.nb * 4 + r * 16) <= CACHE_BYTES { C_CELL_CACHED } else { C_CELL };
    c * (st.ncells * (st.nb + r)) as f64 + C_COORD * (st.m * r) as f64
}

/// Cost of assembling (unless the weight pass already did) and factoring the small block.
/// `known`: the representation of an earlier factorization of this structure ([`Dense::work`];
/// it does not change with the weights). Without one, a sparse factor is expected when sum_s d_s^2
/// bounds the nonzeros of S_SS below [`dense::SPARSE_DENSITY`].
fn small_build_cost(st: &Structure, ws: &WeightState, known: Option<SmallWork>) -> f64 {
    let sparse_expected = (st.small_work as f64) <= dense::SPARSE_DENSITY * (st.m_small as f64).powi(2);
    let direct_sparse = ws.small_s.is_none() && st.m_small >= DIRECT_SPARSE_MIN_K && sparse_expected;
    let asm = if ws.small_s.is_some() || direct_sparse { 0.0 } else { C_SMALL_ASM * st.small_work as f64 };
    let ms = st.m_small as f64;
    let scan_or_sparse = if direct_sparse { C_ASM_NNZ * (st.small_work as f64).min(ms * ms) } else { C_SCAN * ms * ms };
    let factor = match known {
        Some(SmallWork::Sparse { flops, entries }) => scan_or_sparse + C_FLOP * flops + C_ENTRY * entries as f64,
        Some(SmallWork::Dense) => C_FLOP * ms.powi(3) / 3.0,
        None if sparse_expected => scan_or_sparse,
        None => C_FLOP * ms.powi(3) / 3.0,
    };
    asm + factor
}

/// One application of the small factor to `r` columns. Dense: two triangular solves, measured
/// at 1-16 threads (m_s 512-4096) as m_s^2*(1.5e-10 + 3.5e-11*r) (matrix traffic, then flops per
/// column); sparse: the factor entries are streamed twice per column.
fn small_apply_cost(st: &Structure, work: SmallWork, r: usize) -> f64 {
    match work {
        SmallWork::Dense => {
            let ms = st.m_small as f64;
            ms * ms * (1.5e-10 + 3.5e-11 * r as f64)
        }
        SmallWork::Sparse { entries, .. } => C_SOLVE * (entries * r) as f64,
    }
}

/// Share of a solve's PCG cost that a refresh of stale block factors is expected to save. On the
/// 6.7M-trip taxi Poisson model (two coupled large blocks with exact factors) refreshing them
/// before every IRLS solve cut the PCG iterations from 654 to 361.
const STALE_GAIN: f64 = 0.30;

/// A stale small factor is always refactored once the weights moved by more than this ratio
/// range since its factorization (e.g. the switch to and from the ReLU separation weights,
/// 1 vs ~7e7): PCG would need on the order of sqrt(ratio) iterations, more than any observed count
/// predicts. Gradual IRLS changes stay far below it between refactorizations.
const MAX_SMALL_DRIFT: f64 = 1e6;

/// Validates `v` is strictly positive and finite; when `want_ratio` or `want_l1`, also computes
/// `(ratio, l1)` vs `prev` (returning `1.0` / `0.0` for unrequested metrics).
fn validate_weights(v: &[f64], prev: Option<&[f64]>, want_ratio: bool, want_l1: bool, pool: &Pool) -> Result<Option<(f64, f64)>, RfError> {
    if v.is_empty() {
        return Ok((want_ratio || want_l1).then(|| (1.0, if want_l1 && prev.is_none() { f64::INFINITY } else { 0.0 })));
    }
    if !want_ratio && !want_l1 {
        let ok = par::map_chunks(pool, v.len(), CHUNK, |_, range| v[range].iter().all(|&nv| nv.is_finite() && nv > 0.0))
            .into_iter()
            .all(|ok| ok);
        if !ok {
            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
        }
        return Ok(None);
    }
    match prev {
        Some(p) => {
            let parts = par::map_chunks(pool, v.len(), CHUNK, |_, range| {
                let (mut ok, mut lo, mut hi, mut l1, mut ws) = (true, f64::INFINITY, 0.0f64, 0.0f64, 0.0f64);
                for (&nv, &ov) in v[range.clone()].iter().zip(&p[range]) {
                    ok &= nv.is_finite() && nv > 0.0;
                    if want_ratio {
                        let q = nv / ov;
                        lo = lo.min(q);
                        hi = hi.max(q);
                    }
                    if want_l1 {
                        l1 += (nv - ov).abs();
                        ws += ov;
                    }
                }
                (ok, lo, hi, l1, ws)
            });
            let (mut ok, mut lo, mut hi, mut l1, mut ws) = (true, f64::INFINITY, 0.0f64, 0.0f64, 0.0f64);
            for part in parts {
                ok &= part.0;
                lo = lo.min(part.1);
                hi = hi.max(part.2);
                l1 += part.3;
                ws += part.4;
            }
            if !ok {
                return Err(RfError::InvalidInput("weights must be positive and finite".into()));
            }
            Ok(Some((
                if want_ratio { hi / lo } else { 1.0 },
                if want_l1 { l1 / ws.max(1e-300) } else { 0.0 },
            )))
        }
        None => {
            let parts = par::map_chunks(pool, v.len(), CHUNK, |_, range| {
                let (mut ok, mut lo, mut hi) = (true, f64::INFINITY, 0.0f64);
                for &nv in &v[range] {
                    ok &= nv.is_finite() && nv > 0.0;
                    if want_ratio {
                        lo = lo.min(nv);
                        hi = hi.max(nv);
                    }
                }
                (ok, lo, hi)
            });
            let (mut ok, mut lo, mut hi) = (true, f64::INFINITY, 0.0f64);
            for part in parts {
                ok &= part.0;
                lo = lo.min(part.1);
                hi = hi.max(part.2);
            }
            if !ok {
                return Err(RfError::InvalidInput("weights must be positive and finite".into()));
            }
            Ok(Some((
                if want_ratio { hi / lo } else { 1.0 },
                if want_l1 { f64::INFINITY } else { 0.0 },
            )))
        }
    }
}

/// max_i(b_i / a_i) / min_i(b_i / a_i) over the rows (`None` = all ones), chunked.
fn ratio_range(a: Option<&[f64]>, b: Option<&[f64]>, pool: &Pool) -> f64 {
    let n = a.or(b).map_or(0, <[f64]>::len);
    if n == 0 {
        return 1.0;
    }
    let parts = par::map_chunks(pool, n, CHUNK, |_, range| {
        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
        match (a, b) {
            (Some(a), Some(b)) => {
                for (&av, &bv) in a[range.clone()].iter().zip(&b[range]) {
                    let q = bv / av;
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
            }
            (None, Some(b)) => {
                for &bv in &b[range] {
                    lo = lo.min(bv);
                    hi = hi.max(bv);
                }
            }
            (Some(a), None) => {
                for &av in &a[range] {
                    let q = 1.0 / av;
                    lo = lo.min(q);
                    hi = hi.max(q);
                }
            }
            (None, None) => return (1.0, 1.0),
        }
        (lo, hi)
    });
    let (lo, hi) = parts.into_iter().fold((f64::INFINITY, 0.0f64), |x, y| (x.0.min(y.0), x.1.max(y.1)));
    hi / lo
}

/// Small-block factor iteration counts, for the stale-factor decision after weight changes.
#[derive(Clone, Copy, Debug, Default)]
struct SmallIters {
    /// Iterations of the last solve that started with a factor for its own weights.
    fresh: Option<usize>,
    /// Iterations of the last two solves with a stale factor (weights changed since
    /// factorization), most recent first.
    stale: Option<usize>,
    stale_prev: Option<usize>,
}

impl SmallIters {
    /// Extra iterations the next solve with the stale factor is expected to cost: the last
    /// stale count, extrapolated linearly from the one before (the factor drifts further from
    /// the weights with every change), minus the fresh count; [`cg::WINDOW`] before any stale
    /// solve.
    fn stale_extra(&self) -> usize {
        let Some(s) = self.stale else { return cg::WINDOW };
        let next = match self.stale_prev {
            Some(p) => (2 * s).saturating_sub(p).max(s),
            None => s,
        };
        next.saturating_sub(self.fresh.unwrap_or(0))
    }

    fn record_stale(&mut self, iterations: usize) {
        self.stale_prev = self.stale;
        self.stale = Some(iterations);
    }

    /// A new factor: its staleness is learned again.
    fn reset_stale(&mut self) {
        self.stale = None;
        self.stale_prev = None;
    }
}

/// The dense factor of the small super-block for the current weights.
fn small_factor(ops: &Ops, pool: &Pool) -> Result<Dense, RfError> {
    let (st, ws) = (ops.st, ops.ws);
    if ws.small_s.is_none()
        && st.m_small >= DIRECT_SPARSE_MIN_K
        && (st.small_work as f64) <= dense::SPARSE_DENSITY * (st.m_small as f64).powi(2)
    {
        let keep: Vec<u32> = (0..st.m_small).filter(|&i| !ws.redundant[i] && ws.diag[i] > 0.0).map(|i| i as u32).collect();
        if keep.len() >= DIRECT_SPARSE_MIN_K {
            let csr = ops.assemble_small_sparse(&keep, pool)?;
            if let Some(d) = Dense::factor_sparse_csr(&csr, keep, pool)? {
                return Ok(d);
            }
        }
    }
    let built;
    let a = match ws.small_s.as_deref() {
        Some(a) => a,
        None => {
            built = ops.assemble_small(pool)?;
            &built
        }
    };
    Dense::factor(a, st.m_small, &ws.redundant[..st.m_small], pool)
}

/// Joint factor state of a solver.
struct JointUpperCache {
    small_keep: Vec<u32>,
    large_keep: Vec<u32>,
    u_ptr: Vec<u32>,
    u_col: Vec<u32>,
    u_val: Vec<f64>,
    diag_l: Vec<f64>,
    s_ls: Vec<f64>,
    s_ss: Vec<f64>,
}

#[derive(Default)]
struct JointState {
    stats: JointStats,
    /// Over a hard budget or failed numerically: never retried.
    failed: bool,
    /// Iterations of the last solve with a stale joint factor (weights changed since its
    /// factorization): the prediction for the next stale solve, kept across refreshes.
    stale_iters: Option<usize>,
    /// Structural lookups and row capacities of the joint matrix (weight independent; kept for
    /// later attempts and refreshes).
    pattern: Option<(JointCells, Vec<u32>)>,
    /// Per-segment aggregates for the current weights, kept between attempts of one solve.
    agg: Option<SegAgg>,
    /// Cached strictly-upper `S_LL` + `S_LS` + `S_SS` from `build_joint` for zero-cost Eisenstat/CSR handoff.
    upper_cache: Option<JointUpperCache>,
}

/// Builds the production absorber for the kept sample (`weights` in kept order): [`FeSolver`]
/// for intercept-only designs, [`SlopeSolver`] when some term has slopes or no intercept.
pub fn build(
    terms: &[Term],
    weights: Option<&[f64]>,
    n: usize,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Box<dyn Absorber>, RfError> {
    build_with_opts(terms, weights, n, false, pool, ctx)
}

pub(crate) fn build_with_opts(
    terms: &[Term],
    weights: Option<&[f64]>,
    n: usize,
    defer_weights: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Box<dyn Absorber>, RfError> {
    build_with_opts_sorted(terms, None, weights, n, defer_weights, pool, ctx)
}

pub(crate) fn build_with_opts_sorted(
    terms: &[Term],
    known_sorted: Option<&[bool]>,
    weights: Option<&[f64]>,
    n: usize,
    defer_weights: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Box<dyn Absorber>, RfError> {
    if terms.iter().any(|t| !t.slopes.is_empty() || !t.intercept) {
        return Ok(Box::new(SlopeSolver::new(terms, weights, n, SolverConfig::default(), pool, ctx)?));
    }
    Ok(Box::new(FeSolver::new_with_opts_sorted(
        terms,
        known_sorted,
        weights,
        n,
        SolverConfig::default(),
        defer_weights,
        pool,
        ctx,
    )?))
}

pub struct FeSolver {
    st: Structure,
    /// FE1 of the FE normalization ([`fe1_index`]); the solver may eliminate another term.
    norm_fe1: Option<usize>,
    ws: WeightState,
    /// Whether `ws` (`n1`, `inv_n1`, `nr`, `diag`, `small_s`) has been computed yet.
    ws_ready: bool,
    pre: Precond,
    /// `pre.inv_diag` matches the current weights.
    basic_fresh: bool,
    /// `pre.small` (when set) was factored for the current weights. After a weight change the
    /// old factor is kept as a preconditioner while that is cheaper than refactoring (see
    /// [`FeSolver::refresh_small`]).
    small_fresh: bool,
    small_iters: SmallIters,
    /// [`Dense::work`] of the last small factor built by this solver.
    small_work: Option<SmallWork>,
    /// Bound on max_i(w_i / w_i at factorization) / min_i(same) for the small factor: the
    /// product of the per-change ratio ranges since it was built.
    small_drift: f64,
    /// Bound on max_i(w_i / w_i at factorization) / min_i(same) for the joint factor.
    joint_drift: f64,
    /// Accumulated relative L1 weight change `sum |w_new - w_old| / sum w_old` since joint build/refresh.
    joint_l1_drift: f64,
    /// Accumulated relative L1 weight change since escalated block factors were built/refreshed.
    large_l1_drift: f64,
    /// The large blocks were escalated (once per solver).
    escalated: bool,
    /// Escalated (block or joint) factors match the current weights.
    large_fresh: bool,
    /// CG count of the first solve after the last (re)factorization.
    base_iters: Option<usize>,
    need_refactor: bool,
    /// PCG iterations of the last solve (the stale-factor refresh decision).
    last_iters: Option<usize>,
    /// PCG iterations observed on a stale escalated block solve, preserved across refreshes so
    /// coupled solves (`last_iters = 1`) do not cause alternating keep/refresh ping-ponging.
    large_stale_iters: Option<usize>,
    /// A deferred solve had to build the dense small factor at a probe (Jacobi converges too
    /// slowly on this graph): later solves, e.g. the next IRLS weights, build it up front.
    small_upfront: bool,
    joint: JointState,
    /// Number of weight updates performed on this solver (detects multi-solve sessions).
    n_weight_updates: usize,
    /// Explicit multi-solve hint set by outer iterative estimators (e.g. GLM) before first solve.
    multi_solve_hint: bool,
    /// True when the pending `CoupledRhs` omitted `wsq` because a fast exact banded factor is ready.
    wsq_omitted_for_exact: bool,
    cfg: SolverConfig,
    /// Kernel scratch reused across solves.
    scratch: Scratch,
}

pub(crate) fn log_phase(ctx: &Ctx, t: &mut Instant, what: &str) {
    if ctx.verbose >= 2 {
        ctx.log(&format!("fixreg: {what:<28} {:>9.4}s", t.elapsed().as_secs_f64()));
    }
    *t = Instant::now();
}

impl FeSolver {
    /// Builds the solver for session `terms` (kept order codes) and kept-order `weights`.
    pub fn new(terms: &[Term], weights: Option<&[f64]>, n: usize, cfg: SolverConfig, pool: &Pool, ctx: &Ctx) -> Result<FeSolver, RfError> {
        Self::new_with_opts(terms, weights, n, cfg, false, pool, ctx)
    }

    pub(crate) fn new_with_opts(
        terms: &[Term],
        weights: Option<&[f64]>,
        n: usize,
        cfg: SolverConfig,
        defer_weights: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<FeSolver, RfError> {
        Self::new_with_opts_sorted(terms, None, weights, n, cfg, defer_weights, pool, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_opts_sorted(
        terms: &[Term],
        known_sorted: Option<&[bool]>,
        weights: Option<&[f64]>,
        n: usize,
        cfg: SolverConfig,
        defer_weights: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<FeSolver, RfError> {
        let mut t = Instant::now();
        if weights.is_some_and(|w| w.len() != n) {
            return Err(RfError::InvalidInput("weight length differs from the kept sample".into()));
        }
        if terms.iter().any(|t| t.codes.len() != n) {
            return Err(RfError::InvalidInput("term codes length differs from the kept sample".into()));
        }
        let small_cap = if cfg.small_limit == structure::SMALL_LIMIT { 32 } else { cfg.small_limit };
        let (st, ws, ws_ready) = if !defer_weights && weights.is_none() {
            if let Some((st, ws)) = crate::operator::try_build_nb2_id10_unit_fused(
                terms,
                known_sorted,
                n,
                cfg.small_limit,
                small_cap,
                cfg.acc_bytes_max,
                pool,
            )? {
                log_phase(ctx, &mut t, "structure+weights/diag");
                ctx.check()?;
                (st, ws, true)
            } else {
                let mut st = structure::build_with_large_cap_sorted(terms, known_sorted, n, cfg.small_limit, small_cap, pool)?;
                st.acc_bytes_max = cfg.acc_bytes_max;
                log_phase(ctx, &mut t, "structure");
                ctx.check()?;
                let ws = crate::operator::unit_weight_state_and_pack(&st, pool)?;
                log_phase(ctx, &mut t, "weights/diag");
                (st, ws, true)
            }
        } else if defer_weights && weights.is_none() {
            let st = if let Some(st) = crate::operator::try_build_nb2_id10_struct_fused(
                terms,
                known_sorted,
                n,
                cfg.small_limit,
                small_cap,
                cfg.acc_bytes_max,
                pool,
            )? {
                st
            } else {
                let mut st = structure::build_with_large_cap_sorted(terms, known_sorted, n, cfg.small_limit, small_cap, pool)?;
                st.acc_bytes_max = cfg.acc_bytes_max;
                st
            };
            log_phase(ctx, &mut t, "structure");
            ctx.check()?;
            (st, WeightState::empty(), false)
        } else {
            let mut st = structure::build_with_large_cap_sorted(terms, known_sorted, n, cfg.small_limit, small_cap, pool)?;
            st.acc_bytes_max = cfg.acc_bytes_max;
            log_phase(ctx, &mut t, "structure");
            ctx.check()?;
            let (ws, ws_ready) = {
                let w_rows = match weights {
                    Some(w) => {
                        let mut v = par::alloc_uninit::<f64>(n)?;
                        if st.pi_is_identity {
                            if n <= CHUNK || pool.threads() <= 1 {
                                for (o, &x) in v.iter_mut().zip(w) {
                                    o.write(x);
                                }
                            } else {
                                pool.install(|| {
                                    v.par_chunks_mut(CHUNK).zip(w.par_chunks(CHUNK)).for_each(|(o, src)| {
                                        for (o, &x) in o.iter_mut().zip(src) {
                                            o.write(x);
                                        }
                                    })
                                });
                            }
                        } else {
                            let pi = st.pi();
                            if n <= CHUNK || pool.threads() <= 1 {
                                for (o, &k) in v.iter_mut().zip(pi) {
                                    o.write(w[k as usize]);
                                }
                            } else {
                                pool.install(|| {
                                    v.par_chunks_mut(CHUNK).zip(pi.par_chunks(CHUNK)).for_each(|(o, p)| {
                                        for (o, &k) in o.iter_mut().zip(p) {
                                            o.write(w[k as usize]);
                                        }
                                    })
                                });
                            }
                        }
                        // SAFETY: every slot of `0..n` was written above.
                        Some(unsafe { par::assume_init(v) })
                    }
                    None => None,
                };
                let ws = weight_state(&st, w_rows, pool)?;
                log_phase(ctx, &mut t, "weights/diag");
                (ws, true)
            };
            (st, ws, ws_ready)
        };
        let nl = st.blocks.iter().filter(|b| !b.small).count();
        if ctx.verbose >= 2 {
            let blocks: Vec<String> =
                st.blocks.iter().map(|b| format!("{}:{}{}", b.term, b.g, if b.small { "s" } else { "L" })).collect();
            ctx.log(&format!(
                "fixreg: n={} cells={} G1={} m={} (small {}) blocks [{}]",
                st.n,
                st.ncells,
                st.g1,
                st.m,
                st.m_small,
                blocks.join(" ")
            ));
        }
        Ok(FeSolver {
            norm_fe1: fe1_index(terms),
            pre: Precond {
                small: None,
                inv_diag: Vec::new(),
                large: (0..nl).map(|_| BlockPrecond::Jacobi).collect(),
                joint: None,
                coupled: None,
                explicit_op: None,
                eisenstat: None,
            },
            st,
            ws,
            ws_ready,
            basic_fresh: false,
            small_fresh: false,
            small_iters: SmallIters::default(),
            small_work: None,
            small_drift: 1.0,
            joint_drift: 1.0,
            joint_l1_drift: 0.0,
            large_l1_drift: 0.0,
            escalated: false,
            large_fresh: true,
            base_iters: None,
            need_refactor: false,
            last_iters: None,
            large_stale_iters: None,
            small_upfront: false,
            joint: JointState::default(),
            n_weight_updates: 0,
            multi_solve_hint: false,
            wsq_omitted_for_exact: false,
            cfg,
            scratch: Scratch::default(),
        })
    }

    #[inline]
    fn is_multi_solve(&self) -> bool {
        self.multi_solve_hint || self.n_weight_updates >= 1 || self.last_iters.is_some()
    }

    pub fn structure(&self) -> &Structure {
        &self.st
    }

    /// Names of the current large-block preconditioners (`["joint"]` with the joint factor).
    pub fn precond_kinds(&self) -> Vec<&'static str> {
        if self.pre.joint.is_some() {
            return vec!["joint"];
        }
        self.pre.large.iter().map(BlockPrecond::name).collect()
    }

    /// Rebuilds the escalated large-block (or joint) factors for the current weights at the next
    /// `residualize` (numeric refactorization; the automatic rules do this when a solve with a
    /// stale block factor needs more than max(30, 2 x the post-factorization count) iterations,
    /// or when the cost model prefers refreshing a stale joint factor to iterating with it).
    pub(crate) fn st_fe1(&self) -> Option<usize> {
        self.st.fe1
    }

    pub fn request_refactor(&mut self) {
        if self.escalated || self.pre.joint.is_some() {
            self.need_refactor = true;
        }
    }

    /// Whether the joint factor may still be tried.
    fn joint_allowed(&self) -> bool {
        joint_allowed(&self.cfg, &self.joint) && self.pre.joint.is_none() && self.st.has_large()
    }

    /// Current inverse diagonal, and the dense small factor unless `defer_small` (it is then
    /// built at a PCG probe if the iterations turn out dearer, see [`System::probe`]). A stale
    /// small factor kept by [`FeSolver::refresh_small`] is used as is.
    fn ensure_basic(&mut self, defer_small: bool, pool: &Pool) -> Result<(), RfError> {
        if !self.basic_fresh {
            self.pre.inv_diag = jacobi::inverse_diagonal(&self.ws.diag, &self.ws.redundant);
            self.basic_fresh = true;
        }
        if !defer_small && self.pre.small.is_none() && self.st.m_small > 0 {
            let d = small_factor(&Ops { st: &self.st, ws: &self.ws }, pool)?;
            self.small_work = Some(d.work());
            self.pre.small = Some(d);
            self.small_fresh = true;
            self.small_drift = 1.0;
        }
        Ok(())
    }

    /// After a weight change, keeps the dense small factor of earlier weights as the small-block
    /// preconditioner (PCG then needs a few more iterations instead of being exact) unless
    /// refactoring costs less than the extra iterations it is expected to save
    /// ([`SmallIters::stale_extra`]), or the factored coordinates changed. Dropping it makes
    /// [`FeSolver::ensure_basic`] (or the deferral) build a fresh one.
    fn refresh_small(&mut self, r: usize, ctx: &Ctx) {
        let Some(d) = &self.pre.small else { return };
        if self.small_fresh {
            return;
        }
        if self.st.m_small <= 64 {
            self.pre.small = None;
            self.small_iters.reset_stale();
            return;
        }
        let (st, ws) = (&self.st, &self.ws);
        let same_coords = d.keep().iter().copied().eq((0..st.m_small).filter(|&i| !ws.redundant[i] && ws.diag[i] > 0.0).map(|i| i as u32));
        let build = small_build_cost(st, ws, Some(d.work()));
        let stale = self.small_iters.stale_extra() as f64 * (jacobi_iter_cost(st, r) + small_apply_cost(st, d.work(), r));
        if ctx.verbose >= 2 {
            ctx.log(&format!("fixreg: stale small factor: refactor est {build:.4}s vs extra pcg est {stale:.4}s"));
        }
        if !same_coords || build <= stale || self.small_drift > MAX_SMALL_DRIFT {
            // The new factor starts a new cycle: its staleness is re-learned from the next
            // stale solve (weights drift less as IRLS converges).
            self.pre.small = None;
            self.small_iters.reset_stale();
        }
    }

    /// Whether this solve starts with Jacobi on the small block instead of its dense factor:
    /// every block is small (no large-block escalation or joint factor involved), no factor (not
    /// even a stale one) is available, no earlier deferral of this solver had to build it, and
    /// it costs more than [`DEFER_ITERS`] iterations.
    fn defer_small(&self, r: usize) -> bool {
        let st = &self.st;
        st.m_small > 0
            && !st.has_large()
            && !self.small_upfront
            && self.pre.small.is_none()
            && small_build_cost(st, &self.ws, self.small_work) > DEFER_ITERS * jacobi_iter_cost(st, r)
    }

    /// Escalated block factors that are stale (the weights changed since factorization, as
    /// between IRLS iterations) are refactored before a solve when that costs at most
    /// [`STALE_GAIN`] of the last solve's PCG cost, or when the L1 weight drift is large.
    fn stale_refresh_pays(&self, r: usize, tol: f64, ctx: &Ctx) -> bool {
        if !self.escalated || self.large_fresh || self.pre.joint.is_some() {
            return false;
        }
        let Some(last) = self.last_iters else { return false };
        let mut rebuild = 0.0;
        if let Some(es) = &self.pre.eisenstat {
            rebuild = 0.5 * C_ASM * (self.st.ncells * self.st.nb) as f64 + 0.5 * C_ASM_NNZ * es.nnz_l() as f64;
        } else {
            for bp in &self.pre.large {
                match bp {
                    BlockPrecond::Jacobi => {}
                    BlockPrecond::SparseChol { rebuild: c, .. }
                    | BlockPrecond::BandChol { rebuild: c, .. }
                    | BlockPrecond::ApproxChol { rebuild: c, .. } => rebuild += c,
                }
            }
            if matches!(self.pre.coupled, Some(CoupledPrecond::SbgsMulti { .. })) {
                rebuild += C_ASM * (self.st.ncells * self.st.nb) as f64 + C_ASM_NNZ * self.joint.stats.nnz.unwrap_or(0) as f64;
            }
        }
        if rebuild == 0.0 {
            return false;
        }
        let will_be_exact = self.pre.joint.is_some()
            || (self.st.nb == 1
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })))
            || ((self.st.m_small == 0 || self.small_fresh || self.st.m_small <= 64)
                && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. }))
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })));
        let fast_exact_band = will_be_exact
            && matches!(
                self.pre.large.first(),
                Some(BlockPrecond::BandChol { f, .. }) if f.raw_bw() <= 16 && 8 * f.len_val() <= 16_000_000
            );
        if fast_exact_band {
            if self.wsq_omitted_for_exact {
                return true;
            }
            if self.large_l1_drift <= 0.0 {
                return false;
            }
            if tol > 0.0 && self.large_l1_drift <= (10.0 * tol).min(1e-5) {
                return false;
            }
        } else {
            let force_exact_schur_check =
                r > 1 && will_be_exact && self.large_l1_drift > 0.0 && self.large_stale_iters.is_some_and(|it| it >= 3);
            if !force_exact_schur_check && self.large_l1_drift <= 0.005 {
                return false;
            }
            if !force_exact_schur_check
                && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. }))
                && self.large_l1_drift <= 0.15
                && last <= 4
                && self.large_stale_iters.map_or(true, |it| it <= 3)
            {
                return false;
            }
        }
        if self.large_l1_drift > 0.35 {
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: stale block factors: l1_drift={:.3} -> refresh", self.large_l1_drift));
            }
            return true;
        }
        let iters = match self.large_stale_iters {
            Some(it) => it,
            None if last <= 2 => ((self.large_l1_drift * 30.0).ceil() as usize).max(4),
            None => last,
        };
        let mv = if self.pre.eisenstat.is_some() { 0.0 } else { matvec_cost(&self.st, r) };
        let pcg = iters as f64 * (mv + block_precond_cost(&self.st, &self.pre, r));
        let gain = if will_be_exact && r > 1 && iters >= 2 {
            ((iters - 1) as f64 / (iters as f64)).min(0.85)
        } else if matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. })) {
            if self.pre.explicit_op.is_some() {
                if fast_exact_band {
                    0.45
                } else if will_be_exact && self.large_stale_iters.is_some_and(|it| it >= 4) {
                    0.55
                } else {
                    0.35
                }
            } else {
                0.65
            }
        } else {
            STALE_GAIN
        };
        let pays = rebuild <= gain * pcg;
        if ctx.verbose >= 2 {
            ctx.log(&format!(
                "fixreg: stale block factors: l1_drift={:.5} iters={iters} refresh est {rebuild:.4}s vs last pcg est {pcg:.4}s -> {}",
                self.large_l1_drift,
                if pays { "refresh" } else { "keep" }
            ));
        }
        pays
    }

    fn refresh_large(&mut self, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        if self.pre.joint.is_some() {
            self.refresh_joint(pool, ctx)?;
            if self.pre.joint.is_some() {
                return Ok(());
            }
        }
        let was_eisenstat = self.pre.eisenstat.is_some();
        let was_sbgs_multi = matches!(self.pre.coupled, Some(CoupledPrecond::SbgsMulti { .. }));
        self.pre.eisenstat = None;
        self.pre.coupled = None;
        self.pre.explicit_op = None;
        let ops = Ops { st: &self.st, ws: &self.ws };
        if was_eisenstat {
            let small_keep: Vec<u32> = (0..self.st.m_small).filter(|&i| !self.ws.redundant[i]).map(|i| i as u32).collect();
            if self.pre.large.len() == 1 {
                let b = self.st.blocks.len() - 1;
                let blk = &self.st.blocks[b];
                let large_keep_local = kept_levels(&ops, b);
                let large_keep: Vec<u32> = large_keep_local.iter().map(|&lk| blk.off as u32 + lk).collect();
                let agg = ops.seg_agg(b, pool)?;
                let cs = self.st.cell_segments_cached(pool)?;
                let row_nnz = ops.block_row_nnz(b, &agg, cs, pool)?;
                let s_ll = ops.assemble_block(b, &agg, cs, &row_nnz, &large_keep_local, pool)?;
                let (s_ss, s_ls) = if !small_keep.is_empty() {
                    coupled::compute_small_block_columns_direct(&ops, &small_keep, &large_keep, &mut self.scratch, pool)?
                } else {
                    (Vec::new(), Vec::new())
                };
                self.pre.eisenstat = Some(EisenstatSsor::from_block1(
                    self.st.m,
                    small_keep,
                    &large_keep_local,
                    blk.off,
                    &s_ss,
                    &s_ls,
                    &s_ll,
                    pool,
                ));
            } else {
                let keep = kept_coords(&ops);
                let sk = keep.partition_point(|&k| (k as usize) < self.st.m_small);
                let small_keep_j = keep[..sk].to_vec();
                let large_keep = keep[sk..].to_vec();
                let agg = ops.joint_seg_agg(pool)?;
                if self.joint.pattern.is_none() {
                    let jc = ops.joint_cells(pool)?;
                    self.joint.pattern = Some((jc, Vec::new()));
                }
                let (jc, _) = self.joint.pattern.as_ref().expect("set above");
                let (u_ptr, u_col, u_val, diag_l, s_ls) = ops
                    .assemble_joint_large_upper_with_small(&agg, jc, &small_keep_j, &large_keep, u64::MAX, pool)?
                    .expect("u64::MAX upper budget");
                let s_ss = ops.extract_small_s(&small_keep_j, pool)?;
                self.pre.eisenstat = Some(EisenstatSsor::from_joint_large_upper(
                    self.st.m,
                    small_keep_j,
                    large_keep,
                    &s_ss,
                    &s_ls,
                    u_ptr,
                    u_col,
                    u_val,
                    &diag_l,
                    pool,
                ));
            }
            self.large_fresh = true;
            self.large_l1_drift = 0.0;
            self.base_iters = None;
            self.large_stale_iters = None;
            return Ok(());
        }
        if was_sbgs_multi && self.pre.large.len() >= 2 {
            let keep = kept_coords(&ops);
            let agg = ops.joint_seg_agg(pool)?;
            if self.joint.pattern.is_none() || self.joint.pattern.as_ref().is_some_and(|p| p.1.is_empty()) {
                let jc = match self.joint.pattern.take() {
                    Some((jc, _)) => jc,
                    None => ops.joint_cells(pool)?,
                };
                let (row_nnz, _, _) = ops.joint_row_nnz(&agg, &jc, pool);
                self.joint.pattern = Some((jc, row_nnz));
            }
            let (jc, row_nnz) = self.joint.pattern.as_ref().expect("set above");
            let csr = ops.assemble_joint(&agg, jc, row_nnz, &keep, pool)?;
            let (large, cp, exp) = coupled::build_multi_sbgs(&self.st, csr, keep, &self.cfg, pool, ctx)?;
            self.pre.large = large;
            self.pre.coupled = Some(cp);
            self.pre.explicit_op = exp;
            self.large_fresh = true;
            self.large_l1_drift = 0.0;
            self.base_iters = None;
            self.large_stale_iters = None;
            return Ok(());
        }
        let ns = self.st.blocks.len() - self.pre.large.len();
        let small_keep_single: Vec<u32> = if self.pre.large.len() == 1 && self.st.m_small > 0 && self.st.m_small <= 64 {
            match &self.pre.small {
                Some(d) => d.keep().to_vec(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        };
        let mut first_csr: Option<Csr> = None;
        let mut first_s_ls: Option<Vec<f64>> = None;
        let mut first_band_raw: Option<crate::operator::BandBlockRaw> = None;
        for i in 0..self.pre.large.len() {
            let b = ns + i;
            let keep = kept_levels(&ops, b);
            let mut refactored_csr = None;
            let mut refactored_ls = None;
            let mut refactored_band = None;
            let refreshed = match &mut self.pre.large[i] {
                BlockPrecond::Jacobi => true,
                BlockPrecond::BandChol { keep: k0, f, rebuild } if *k0 == keep => {
                    if let Some(raw) =
                        ops.assemble_block1_band_raw(b, &keep, &small_keep_single, Some(f.raw_bw()), self.cfg.max_block_nnz, pool)?
                    {
                        let ok = f.refactor_from_band_raw(&raw)?;
                        if ok {
                            let nnz_total = 2 * raw.upper_nnz + raw.n as u64;
                            *rebuild = 0.25 * C_ASM * raw.seg_work as f64
                                + 0.5 * C_ASM_NNZ * nnz_total as f64
                                + C_FLOP_BLK * f.flops()
                                + C_ENTRY * f.len_val() as f64;
                            if i == 0 && self.pre.large.len() == 1 {
                                refactored_band = Some(raw);
                            } else {
                                crate::par::recycle_f64(raw.band);
                            }
                        } else {
                            crate::par::recycle_f64(raw.band);
                        }
                        ok
                    } else {
                        false
                    }
                }
                BlockPrecond::SparseChol { keep: k0, f, row_nnz, .. } if *k0 == keep => {
                    let direct = {
                        let (col_ptr, row_idx) = f.pattern();
                        ops.assemble_block_lower_pattern(b, &keep, &small_keep_single, col_ptr, row_idx, pool)?
                    };
                    if let Some((vals, scale, csr, s_ls)) = direct {
                        let ok = f.refactor_scaled(scale, &vals, pool)?;
                        if ok {
                            refactored_csr = Some(csr);
                            if !small_keep_single.is_empty() {
                                refactored_ls = Some(s_ls);
                            }
                        }
                        ok
                    } else {
                        let (agg, s_ls_opt) = if !small_keep_single.is_empty() && keep.len().saturating_mul(small_keep_single.len()) <= 1_000_000 {
                            let (a, s_ls) = ops.seg_agg_with_small(b, &keep, &small_keep_single, pool)?;
                            (a, Some(s_ls))
                        } else {
                            (ops.seg_agg(b, pool)?, None)
                        };
                        let cs = self.st.cell_segments_cached(pool)?;
                        let csr = ops.assemble_block(b, &agg, cs, row_nnz, &keep, pool)?;
                        let ok = f.refactor(&csr, pool)?;
                        if ok {
                            refactored_csr = Some(csr);
                            refactored_ls = s_ls_opt;
                        }
                        ok
                    }
                }
                _ => false,
            };
            if refreshed {
                if i == 0 && self.pre.large.len() == 1 {
                    first_csr = refactored_csr;
                    first_s_ls = refactored_ls;
                    first_band_raw = refactored_band;
                }
            } else {
                let empty_pre = Precond {
                    small: self.pre.small.take(),
                    inv_diag: Vec::new(),
                    large: Vec::new(),
                    joint: None,
                    coupled: None,
                    explicit_op: None,
                    eisenstat: None,
                };
                let rem = self.last_iters.unwrap_or(25) as f64;
                let (bp, csr_opt, _, ls_opt) = escalate_block(&ops, b, &self.cfg, &empty_pre, rem, 1, false, true, false, pool, ctx)?;
                self.pre.small = empty_pre.small;
                self.pre.large[i] = bp;
                if i == 0 && self.pre.large.len() == 1 {
                    first_csr = csr_opt;
                    first_s_ls = ls_opt;
                    first_band_raw = None;
                }
            }
            ctx.check()?;
        }
        if self.pre.large.len() == 1 {
            if let Some(mut raw) = first_band_raw {
                let s_ls_raw = std::mem::take(&mut raw.s_ls);
                let precomputed = if !small_keep_single.is_empty() && self.pre.small.is_some() {
                    Some((ops.extract_small_s(&small_keep_single, pool)?, s_ls_raw))
                } else {
                    None
                };
                attach_block1_coupled_band(
                    &ops,
                    &mut self.pre,
                    &mut self.scratch,
                    raw,
                    1,
                    self.last_iters.unwrap_or(25) as f64,
                    true,
                    !self.wsq_omitted_for_exact,
                    precomputed,
                    pool,
                    ctx,
                )?;
            } else if let Some(csr) = first_csr {
                let precomputed = match first_s_ls {
                    Some(s_ls) if !small_keep_single.is_empty() && self.pre.small.is_some() => {
                        Some((ops.extract_small_s(&small_keep_single, pool)?, s_ls))
                    }
                    _ => None,
                };
                attach_block1_coupled(&ops, &mut self.pre, &mut self.scratch, csr, 1, self.last_iters.unwrap_or(25) as f64, true, precomputed, pool, ctx)?;
            }
        }
        self.large_fresh = true;
        self.large_l1_drift = 0.0;
        self.base_iters = None;
        self.large_stale_iters = None;
        Ok(())
    }

    /// Numeric refresh of the joint factor for the current weights (same pattern), or a rebuild
    /// when the kept coordinates changed. On failure the joint factor is dropped for good and the
    /// block preconditioner (with its one-time escalation) takes over again.
    fn refresh_joint(&mut self, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        let ops = Ops { st: &self.st, ws: &self.ws };
        refresh_joint_with(&ops, &self.cfg, &mut self.joint, &mut self.pre, &mut self.escalated, pool, ctx)?;
        self.joint_drift = 1.0;
        self.joint_l1_drift = 0.0;
        self.large_fresh = true;
        Ok(())
    }

    fn wsum_b1sq(&self, b1: &[f64], r: usize, pool: &Pool) -> Vec<f64> {
        let n1 = &self.ws.n1;
        sum_chunks(pool, self.st.g1, CHUNK, r, |range, acc| {
            for s in range {
                for j in 0..r {
                    let v = b1[s * r + j];
                    acc[j] += v * v / n1[s];
                }
            }
        })
    }

    /// Computes both `b1sq[j] = sum_s b1[s,j]^2 / n1[s]` and shifted
    /// `b1_gram[a,b] = sum_s (b1[s,a] - n1[s]*c0[a]) * (b1[s,b] - n1[s]*c0[b]) / n1[s]`
    /// in a single fixed-chunk pass.
    fn wsum_b1sq_and_gram(&self, b1: &[f64], c0: &[f64], r: usize, pool: &Pool) -> (Vec<f64>, Vec<f64>) {
        let n1 = &self.ws.n1;
        let ut = r * (r + 1) / 2;
        let tot = sum_chunks(pool, self.st.g1, CHUNK, r + ut, |range, acc| {
            let (b1sq_acc, g_acc) = acc.split_at_mut(r);
            let mut d = [0.0f64; par::MAX_DISPATCH_WIDTH];
            for s in range {
                let n1s = n1[s];
                let inv = 1.0 / n1s;
                let row = &b1[s * r..(s + 1) * r];
                for j in 0..r {
                    let v = row[j];
                    b1sq_acc[j] += v * v / n1s;
                    d[j] = v - n1s * c0[j];
                }
                let mut p = 0usize;
                for a in 0..r {
                    let fa = d[a] * inv;
                    for b in a..r {
                        g_acc[p + (b - a)] += fa * d[b];
                    }
                    p += r - a;
                }
            }
        });
        let (b1sq, g_ut) = tot.split_at(r);
        let mut b1_gram = vec![0.0f64; r * r];
        let mut p = 0usize;
        for a in 0..r {
            for b in a..r {
                let v = g_ut[p + (b - a)];
                b1_gram[a * r + b] = v;
                b1_gram[b * r + a] = v;
            }
            p += r - a;
        }
        (b1sq.to_vec(), b1_gram)
    }

    fn record_drift(&mut self, ratio: f64, l1_drift: f64) {
        if self.pre.small.is_some() {
            self.small_drift *= ratio;
        }
        if self.pre.joint.is_some() {
            self.joint_drift *= ratio;
            if l1_drift.is_finite() {
                self.joint_l1_drift += l1_drift;
            } else {
                self.joint_l1_drift = f64::INFINITY;
            }
        }
        if self.escalated && self.pre.joint.is_none() {
            if l1_drift.is_finite() {
                self.large_l1_drift += l1_drift;
            } else {
                self.large_l1_drift = f64::INFINITY;
            }
        }
    }
}

/// Non-redundant levels of block `b`.
fn kept_levels(ops: &Ops, b: usize) -> Vec<u32> {
    let blk = &ops.st.blocks[b];
    (0..blk.g).filter(|&g| !ops.ws.redundant[blk.off + g]).map(|g| g as u32).collect()
}

/// Non-redundant reduced coordinates (global, ascending).
fn kept_coords(ops: &Ops) -> Vec<u32> {
    (0..ops.st.m).filter(|&k| !ops.ws.redundant[k]).map(|k| k as u32).collect()
}

/// Numerically refreshes `pre.joint` for `ops`'s current weights, rebuilding if `keep` changed and
/// clearing `pre.joint` (preparing `pre.inv_diag`) on failure. Returns `true` if `pre.joint` remains active.
fn refresh_joint_with(
    ops: &Ops,
    cfg: &SolverConfig,
    js: &mut JointState,
    pre: &mut Precond,
    escalated: &mut bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<bool, RfError> {
    let t = Instant::now();
    let keep = kept_coords(ops);
    let Some(j) = pre.joint.as_mut() else { return Ok(false) };
    let mut ok = false;
    if j.keep == keep {
        let agg = ops.joint_seg_agg(pool)?;
        if js.pattern.is_none() || js.pattern.as_ref().is_some_and(|p| p.1.is_empty()) {
            let jc = match js.pattern.take() {
                Some((jc, _)) => jc,
                None => ops.joint_cells(pool)?,
            };
            let (row_nnz, _, _) = ops.joint_row_nnz(&agg, &jc, pool);
            js.pattern = Some((jc, row_nnz));
        }
        let (jc, row_nnz) = js.pattern.as_ref().expect("set above");
        let csr = ops.assemble_joint(&agg, jc, row_nnz, &keep, pool)?;
        ok = j.f.refactor(&csr, pool)?;
    }
    if ctx.verbose >= 2 {
        ctx.log(&format!(
            "fixreg: joint factor refresh: {} in {:.4}s",
            if ok { "refactored" } else { "pattern changed or failed" },
            t.elapsed().as_secs_f64()
        ));
    }
    if !ok {
        pre.joint = None;
        pre.joint = build_joint(ops, cfg, js, f64::INFINITY, 1, "refresh", pool, ctx)?;
        if pre.joint.is_none() {
            js.failed = true;
            *escalated = false;
            if pre.inv_diag.is_empty() {
                pre.inv_diag = jacobi::inverse_diagonal(&ops.ws.diag, &ops.ws.redundant);
            }
            return Ok(false);
        }
    }
    Ok(true)
}

fn joint_allowed(cfg: &SolverConfig, js: &JointState) -> bool {
    cfg.joint != JointPolicy::Off && cfg.sparse_chol && !js.failed
}

/// Builds the exact joint factor of S when the cost model accepts it: the remaining build cost
/// plus the solves of the (at most two) remaining iterations, 2*(matvec + joint solve), must be
/// at most [`JOINT_MARGIN`] x `without` (the projected PCG cost with the current preconditioner;
/// `f64::INFINITY` = always within the hard budgets). The check runs before every stage with
/// the statistics known so far (assembly work -> nnz -> factor size and flops, cached in `js`)
/// and without the costs already sunk, so an unaffordable factor is rejected as early as
/// possible. Hard budget overruns (assembly work, nnz, factor entries) and numerical failure
/// mark the joint factor as failed for good.
#[allow(clippy::too_many_arguments)]
fn build_joint(ops: &Ops, cfg: &SolverConfig, js: &mut JointState, without: f64, r: usize, why: &str, pool: &Pool, ctx: &Ctx) -> Result<Option<Joint>, RfError> {
    let t = Instant::now();
    let mv = matvec_cost(ops.st, r);
    let force = cfg.joint == JointPolicy::Always;
    let cost = |s: &JointStats, from: Stage| joint_build_cost(ops.st, s, from) + 2.0 * (mv + joint_solve_cost(s, r));
    let nl = ops.st.blocks.iter().filter(|b| !b.small).count();
    let achol_cap = |s: &JointStats| -> f64 {
        if !force && nl == 1 && ops.st.m_small <= 64 {
            let nnz_opt = s.amd_nnz.or_else(|| {
                s.seg_work.map(|_| ((ops.st.m as u64).saturating_mul(20)).min(ops.st.ncells as u64))
            });
            if let Some(nnz_u) = nnz_opt {
                let nnz_u = nnz_u as f64;
                return C_ASM * ops.st.ncells as f64
                    + (C_ASM_NNZ + C_ACHOL_BUILD) * nnz_u
                    + 14.0 * (mv + C_ACHOL_SOLVE * nnz_u * r as f64);
            }
        }
        f64::INFINITY
    };
    let affordable = |s: &JointStats, from: Stage| {
        if force {
            return true;
        }
        let eff_without = without.min(achol_cap(s));
        cost(s, from) <= JOINT_MARGIN * eff_without
    };
    let mut times = [0.0f64; 6];
    let mut lap = Instant::now();
    let mut built = None;
    // Per-segment aggregates (current weights) and the structural pattern survive a rejection,
    // so a later probe in the same solve does not recompute them.
    let mut agg = js.agg.take();
    let mut pattern = js.pattern.take();
    let mut upper_cache = js.upper_cache.take();
    let what: &str = 'stages: {
        let st = ops.st;
        let use_upper_small = nl >= 2 && st.m_small <= 64;
        let lb_stats = JointStats {
            work: js.stats.work.or(Some((st.ncells * st.nb) as u64 + if st.m_small > 0 { st.small_work } else { 0 })),
            seg_work: js.stats.seg_work,
            nnz: js.stats.nnz.or(Some(st.m as u64)),
            amd_nnz: js.stats.amd_nnz.or(Some((st.m - st.m_small) as u64)),
            len_val: js.stats.len_val,
            flops: js.stats.flops,
        };
        if !affordable(&lb_stats, Stage::Assemble) {
            break 'stages "rejected (cost)";
        }
        // Fast one-pass segment-major upper+small path: avoids `joint_seg_agg` and `joint_cells`.
        if use_upper_small && st.ncells <= 2_000_000 && upper_cache.is_none() && js.stats.work.is_none() {
            let keep_all = kept_coords(ops);
            let sk = keep_all.partition_point(|&k| (k as usize) < st.m_small);
            let small_keep = keep_all[..sk].to_vec();
            let large_keep = keep_all[sk..].to_vec();
            if let Some((u_ptr, u_col, u_val, diag_l, s_ls, seg_work, dl)) =
                ops.assemble_large_upper_segment_major(&small_keep, &large_keep, 2_000_000, cfg.max_block_nnz / 2, pool)?
            {
                let small_work = if st.m_small > 0 { st.small_work } else { 0 };
                js.stats.seg_work = Some(seg_work);
                js.stats.work = Some(2 * dl + (st.ncells * st.nb) as u64 + small_work);
                let amd_nnz = 2 * u_col.len() as u64 + large_keep.len() as u64;
                let ls_nnz = s_ls.iter().filter(|&&v| v != 0.0).count() as u64;
                let nnz = amd_nnz + 2 * ls_nnz + (small_keep.len() * small_keep.len()) as u64;
                js.stats.nnz = Some(nnz);
                js.stats.amd_nnz = Some(amd_nnz);
                let s_ss = ops.extract_small_s(&small_keep, pool)?;
                upper_cache = Some(JointUpperCache { small_keep, large_keep, u_ptr, u_col, u_val, diag_l, s_ls, s_ss });
            }
        }
        let (csr, keep, small_kept) = if use_upper_small && upper_cache.is_some() {
            times[0] = split(&mut lap);
            ctx.check()?;
            if js.stats.seg_work.is_some_and(|w| w > cfg.max_assembly_work) {
                js.failed = true;
                break 'stages "over the assembly budget";
            }
            if js.stats.nnz.is_some_and(|n| n > cfg.max_block_nnz) {
                js.failed = true;
                break 'stages "over the nnz budget";
            }
            if !affordable(&js.stats, Stage::Assemble) {
                break 'stages "rejected (cost)";
            }
            let uc = upper_cache.as_ref().expect("checked");
            let sk = uc.small_keep.len();
            let mut keep = Vec::with_capacity(sk + uc.large_keep.len());
            keep.extend_from_slice(&uc.small_keep);
            keep.extend_from_slice(&uc.large_keep);
            let csr = Ops::mirror_joint_upper_to_csr(sk, &uc.s_ss, &uc.s_ls, &uc.u_ptr, &uc.u_col, &uc.u_val, &uc.diag_l)?;
            times[3] = split(&mut lap);
            (csr, keep, sk)
        } else {
            // Structural work first: when small multi-block and ncells <= 2M, build agg directly.
            if js.stats.work.is_none() {
                let (seg_work, dl) = if use_upper_small && st.ncells <= 2_000_000 {
                    if agg.is_none() {
                        agg = Some(ops.joint_seg_agg(pool)?);
                    }
                    let a = agg.as_ref().expect("set above");
                    (a.work, a.large_work(st.m_small))
                } else {
                    ops.joint_seg_counts(pool)
                };
                let small_work = if st.m_small > 0 { st.small_work } else { 0 };
                js.stats.seg_work = Some(seg_work);
                js.stats.work = Some(2 * dl + (st.ncells * st.nb) as u64 + small_work);
            }
            times[0] = split(&mut lap);
            ctx.check()?;
            if js.stats.seg_work.is_some_and(|w| w > cfg.max_assembly_work) {
                js.failed = true;
                break 'stages "over the assembly budget";
            }
            if !affordable(&js.stats, Stage::Assemble) {
                break 'stages "rejected (cost)";
            }
            if agg.is_none() {
                agg = Some(ops.joint_seg_agg(pool)?);
            }
            let a = agg.as_ref().expect("set above");
            times[0] += split(&mut lap);
            if use_upper_small {
                if pattern.is_none() {
                    let jc = ops.joint_cells(pool)?;
                    pattern = Some((jc, Vec::new()));
                }
                times[1] = split(&mut lap);
                if upper_cache.is_none() {
                    let keep_all = kept_coords(ops);
                    let sk = keep_all.partition_point(|&k| (k as usize) < st.m_small);
                    let small_keep = keep_all[..sk].to_vec();
                    let large_keep = keep_all[sk..].to_vec();
                    let (jc, _) = pattern.as_ref().expect("set above");
                    let Some((u_ptr, u_col, u_val, diag_l, s_ls)) =
                        ops.assemble_joint_large_upper_with_small(a, jc, &small_keep, &large_keep, cfg.max_block_nnz / 2, pool)?
                    else {
                        js.failed = true;
                        break 'stages "over the nnz budget";
                    };
                    let amd_nnz = 2 * u_col.len() as u64 + large_keep.len() as u64;
                    let ls_nnz = s_ls.iter().filter(|&&v| v != 0.0).count() as u64;
                    let nnz = amd_nnz + 2 * ls_nnz + (small_keep.len() * small_keep.len()) as u64;
                    js.stats.nnz = Some(nnz);
                    js.stats.amd_nnz = Some(amd_nnz);
                    let s_ss = ops.extract_small_s(&small_keep, pool)?;
                    upper_cache = Some(JointUpperCache { small_keep, large_keep, u_ptr, u_col, u_val, diag_l, s_ls, s_ss });
                }
                times[2] = split(&mut lap);
                if js.stats.nnz.is_some_and(|n| n > cfg.max_block_nnz) {
                    js.failed = true;
                    break 'stages "over the nnz budget";
                }
                if !affordable(&js.stats, Stage::Assemble) {
                    break 'stages "rejected (cost)";
                }
                let uc = upper_cache.as_ref().expect("set above");
                let sk = uc.small_keep.len();
                let mut keep = Vec::with_capacity(sk + uc.large_keep.len());
                keep.extend_from_slice(&uc.small_keep);
                keep.extend_from_slice(&uc.large_keep);
                let csr = Ops::mirror_joint_upper_to_csr(sk, &uc.s_ss, &uc.s_ls, &uc.u_ptr, &uc.u_col, &uc.u_val, &uc.diag_l)?;
                times[3] = split(&mut lap);
                (csr, keep, sk)
            } else {
                if pattern.is_none() || pattern.as_ref().is_some_and(|p| p.1.is_empty()) {
                    let jc = match pattern.take() {
                        Some((jc, _)) => jc,
                        None => ops.joint_cells(pool)?,
                    };
                    times[1] = split(&mut lap);
                    let (row_nnz, nnz, amd_nnz) = ops.joint_row_nnz(a, &jc, pool);
                    js.stats.nnz = Some(nnz);
                    js.stats.amd_nnz = Some(amd_nnz);
                    pattern = Some((jc, row_nnz));
                }
                times[2] = split(&mut lap);
                if js.stats.nnz.is_some_and(|n| n > cfg.max_block_nnz) {
                    js.failed = true;
                    break 'stages "over the nnz budget";
                }
                if !affordable(&js.stats, Stage::Assemble) {
                    break 'stages "rejected (cost)";
                }
                let keep = kept_coords(ops);
                let (jc, row_nnz) = pattern.as_ref().expect("set above");
                let csr = ops.assemble_joint(a, jc, row_nnz, &keep, pool)?;
                times[3] = split(&mut lap);
                let sk = keep.partition_point(|&k| (k as usize) < st.m_small);
                (csr, keep, sk)
            }
        };
        ctx.check()?;
        // Small coordinates (dense-ish rows, coupled to almost everything) are eliminated last.
        let stats0 = js.stats;
        let analyzed = SparseChol::analyze_last_budget(
            &csr,
            small_kept,
            MAX_JOINT_LEN,
            |len_lb, flops_lb| {
                let mut lb = stats0;
                lb.len_val = Some(len_lb);
                lb.flops = Some(flops_lb);
                affordable(&lb, Stage::Factor)
            },
            pool,
        );
        drop(csr);
        times[4] = split(&mut lap);
        let (mut f, vals) = match analyzed {
            AnalyzeResult::Ok(f, vals) => (f, vals),
            AnalyzeResult::OverBudget { len_lb, flops_lb } => {
                js.stats.len_val = Some(len_lb);
                js.stats.flops = Some(flops_lb);
                if len_lb > MAX_JOINT_LEN {
                    js.failed = true;
                    break 'stages "over the fill budget";
                }
                break 'stages "rejected (cost)";
            }
            AnalyzeResult::Failed => {
                js.failed = true;
                break 'stages "symbolic analysis failed";
            }
        };
        js.stats.len_val = Some(f.len_val());
        js.stats.flops = Some(f.flops());
        if f.len_val() > MAX_JOINT_LEN {
            js.failed = true;
            break 'stages "over the fill budget";
        }
        if !affordable(&js.stats, Stage::Factor) {
            break 'stages "rejected (cost)";
        }
        ctx.check()?;
        let ok = f.factor(&vals, pool)?;
        times[5] = split(&mut lap);
        if !ok {
            js.failed = true;
            break 'stages "numeric factorization failed";
        }
        built = Some(Joint { keep, f: Box::new(f) });
        "built"
    };
    if js.failed {
        (agg, pattern, upper_cache) = (None, None, None);
    } else if built.is_some() {
        agg = None;
        upper_cache = None;
    }
    (js.agg, js.pattern, js.upper_cache) = (agg, pattern, upper_cache);
    if ctx.verbose >= 2 {
        let s = &js.stats;
        let opt = |v: Option<u64>| v.map_or("?".to_string(), |v| v.to_string());
        ctx.log(&format!(
            "fixreg: joint factor ({why}): m={} work={} nnz={} (amd {}) L={} flops={} est {:.4}s vs pcg {:.4}s -> {what} in {:.4}s (agg {:.4} cells {:.4} nnz {:.4} asm {:.4} amd {:.4} num {:.4})",
            ops.st.m,
            opt(s.work),
            opt(s.nnz),
            opt(s.amd_nnz),
            opt(s.len_val.map(|v| v as u64)),
            s.flops.map_or("?".to_string(), |f| format!("{f:.3e}")),
            cost(s, Stage::Assemble),
            without,
            t.elapsed().as_secs_f64(),
            times[0],
            times[1],
            times[2],
            times[3],
            times[4],
            times[5]
        ));
    }
    Ok(built)
}

/// Seconds since `t`, restarting it.
fn split(t: &mut Instant) -> f64 {
    let e = t.elapsed().as_secs_f64();
    *t = Instant::now();
    e
}

/// Factors an already-assembled exact CSR of block `b` into [`BlockPrecond::SparseChol`] or
/// [`BlockPrecond::ApproxChol`] (shared between segment-major upper mirror and exact block paths).
#[allow(clippy::too_many_arguments)]
fn factor_exact_block_csr(
    ops: &Ops,
    b: usize,
    g: usize,
    asm_work: u64,
    csr: &Csr,
    keep: Vec<u32>,
    row_nnz_kept: Vec<u32>,
    cfg: &SolverConfig,
    pre: &Precond,
    remaining: f64,
    r: usize,
    skip_sparse: bool,
    multi_solve: bool,
    pool: &Pool,
    ctx: &Ctx,
    t: Instant,
) -> Result<BlockPrecond, RfError> {
    let nnz_total = csr.val.len() as u64;
    let nl = ops.st.blocks.iter().filter(|blk| !blk.small).count().max(1);
    let mut sparse_f = None;
    if cfg.sparse_chol && !skip_sparse {
        if !remaining.is_finite() {
            sparse_f = SparseChol::try_factor(csr, pool)?;
        } else {
            let mv = matvec_cost(ops.st, r);
            let small_apply = pre.small.as_ref().map_or(0.0, |d| small_apply_cost(ops.st, d.work(), r));
            let alt_base = if nl == 1 { remaining.min(25.0) } else { remaining.min(100.0) };
            let alt_iters = if multi_solve { (alt_base * 4.0).max(40.0) } else { alt_base };
            let achol_alt = if nl == 1 {
                C_ACHOL_BUILD * nnz_total as f64 + alt_iters * (mv + small_apply + C_ACHOL_SOLVE * (nnz_total * r as u64) as f64)
            } else {
                C_ACHOL_BUILD * nnz_total as f64 + alt_iters * (mv + C_ACHOL_SOLVE * (nnz_total * r as u64) as f64)
            };
            let sparse_base = if nl == 1 {
                if ops.st.m_small <= 32 { 3.0 } else if ops.st.m_small <= 64 { 10.0 } else { 0.5 * alt_base }
            } else {
                0.5 * alt_base
            };
            let sparse_iters = if multi_solve { 4.0 * sparse_base } else { sparse_base };
            let sparse_total = |len_lb: usize, flops_lb: f64| -> f64 {
                C_AMD_BLK * nnz_total as f64
                    + C_FLOP_BLK * flops_lb
                    + C_ENTRY * len_lb as f64
                    + sparse_iters * (mv + small_apply + C_SOLVE * (len_lb * r) as f64)
            };
            if C_AMD_BLK * nnz_total as f64 <= achol_alt {
                if let AnalyzeResult::Ok(mut f, vals) = SparseChol::analyze_last_budget(
                    csr,
                    0,
                    MAX_JOINT_LEN,
                    |len_lb, flops_lb| sparse_total(len_lb, flops_lb) <= achol_alt,
                    pool,
                ) {
                    if f.factor(&vals, pool)? {
                        sparse_f = Some(f);
                    }
                }
            }
        }
    }
    let out = match sparse_f {
        Some(f) => {
            let rebuild = if 8 * f.pattern().1.len() <= 16_000_000 {
                0.25 * C_ASM * asm_work as f64 + 0.5 * C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
            } else {
                C_ASM * asm_work as f64 + C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
            };
            BlockPrecond::SparseChol { keep, f: Box::new(f), rebuild, row_nnz: row_nnz_kept }
        }
        None => match ApproxChol::factor(csr) {
            Ok(f) => {
                let rebuild = C_ASM * asm_work as f64 + C_ASM_NNZ * nnz_total as f64 + C_ACHOL_BUILD * nnz_total as f64;
                BlockPrecond::ApproxChol { keep, f: Box::new(f), rebuild }
            }
            Err(_) => BlockPrecond::Jacobi,
        },
    };
    if ctx.verbose >= 2 {
        let fill = match &out {
            BlockPrecond::SparseChol { f, .. } => format!(" (L={} flops={:.3e})", f.len_val(), f.flops()),
            _ => String::new(),
        };
        ctx.log(&format!(
            "fixreg: escalate block {b} (G={g}): E={asm_work} nnz={nnz_total} -> {}{fill} in {:.4}s",
            out.name(),
            t.elapsed().as_secs_f64()
        ));
    }
    Ok(out)
}

/// Escalated preconditioner of large block `b` (plan D5 (b)), also returning the exact assembled
/// CSR of block `b` when assembled within budgets, plus `is_exp` when block `b` is an expander.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn escalate_block(
    ops: &Ops,
    b: usize,
    cfg: &SolverConfig,
    pre: &Precond,
    remaining: f64,
    r: usize,
    skip_sparse: bool,
    multi_solve: bool,
    allow_expander: bool,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(BlockPrecond, Option<Csr>, bool, Option<Vec<f64>>), RfError> {
    let t = Instant::now();
    let keep = kept_levels(ops, b);
    let g = ops.st.blocks[b].g;
    let nl = ops.st.blocks.iter().filter(|blk| !blk.small).count().max(1);
    let (agg, s_ls_opt) = if nl == 1 && ops.st.m_small > 0 && ops.st.m_small <= 64 {
        let small_keep: Vec<u32> = (0..ops.st.m_small).filter(|&k| !ops.ws.redundant[k]).map(|k| k as u32).collect();
        if !small_keep.is_empty() && keep.len().saturating_mul(small_keep.len()) <= 1_000_000 {
            let (a, s_ls) = ops.seg_agg_with_small(b, &keep, &small_keep, pool)?;
            (a, Some(s_ls))
        } else {
            (ops.seg_agg(b, pool)?, None)
        }
    } else {
        (ops.seg_agg(b, pool)?, None)
    };
    ctx.check()?;
    let mut exact_csr = None;
    let mut row_nnz_kept = Vec::new();
    let nnz_total = 0u64;
    if agg.work <= cfg.max_assembly_work {
        let cs = ops.st.cell_segments_cached(pool)?;
        if let Some((csr, row_nnz)) = ops.assemble_block_direct(b, &agg, cs, &keep, cfg.max_block_nnz, pool)? {
            exact_csr = Some(csr);
            row_nnz_kept = row_nnz;
        }
    }
    ctx.check()?;
    match exact_csr {
        Some(csr) => {
            if allow_expander && cfg.sparse_chol && nl == 1 && ops.st.m_small <= 64 && eisenstat::is_expander(&csr) {
                return Ok((BlockPrecond::Jacobi, Some(csr), true, s_ls_opt));
            }
            let bp = factor_exact_block_csr(ops, b, g, agg.work, &csr, keep, row_nnz_kept, cfg, pre, remaining, r, skip_sparse, multi_solve, pool, ctx, t)?;
            Ok((bp, Some(csr), false, s_ls_opt))
        }
        None => {
            let csr = ops.sample_block(&agg, g, &keep, pool)?;
            let bp = match ApproxChol::factor(&csr) {
                Ok(f) => {
                    let rebuild = C_ASM * agg.work as f64 + C_ACHOL_BUILD * csr.val.len() as f64;
                    BlockPrecond::ApproxChol { keep, f: Box::new(f), rebuild }
                }
                Err(_) => BlockPrecond::Jacobi,
            };
            if ctx.verbose >= 2 {
                ctx.log(&format!(
                    "fixreg: escalate block {b} (G={g}): E={} nnz={} -> {} in {:.4}s",
                    agg.work,
                    nnz_total,
                    bp.name(),
                    t.elapsed().as_secs_f64()
                ));
            }
            Ok((bp, None, false, None))
        }
    }
}

enum Block1ExplicitSource {
    Csr(Csr),
    Band(crate::operator::BandBlockRaw),
}

impl Block1ExplicitSource {
    fn nnz(&self) -> usize {
        match self {
            Block1ExplicitSource::Csr(c) => c.val.len(),
            Block1ExplicitSource::Band(r) => (2 * r.upper_nnz + r.n as u64) as usize,
        }
    }

    fn recycle(self) {
        if let Block1ExplicitSource::Band(raw) = self {
            crate::par::recycle_f64(raw.band);
        }
    }
}

/// Attaches [`CoupledPrecond::Woodbury`] or [`CoupledPrecond::Sbgs1`] and [`ExplicitOp::Block1`]
/// or [`ExplicitOp::Band1`] for single-large-block systems (`nl == 1 && m_small <= 64`) when amortized.
#[allow(clippy::too_many_arguments)]
fn attach_block1_coupled_src(
    ops: &Ops,
    pre: &mut Precond,
    scratch: &mut Scratch,
    src: Block1ExplicitSource,
    w: usize,
    remaining: f64,
    multi_solve: bool,
    want_explicit: bool,
    precomputed_small: Option<(Vec<f64>, Vec<f64>)>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    let st = ops.st;
    if pre.large.len() != 1 || st.m_small > 64 {
        src.recycle();
        return Ok(());
    }
    if st.m_small > 0 && pre.small.is_none() {
        src.recycle();
        return Ok(());
    }
    let ns = st.blocks.len() - 1;
    let blk = &st.blocks[ns];
    let small_keep: Vec<u32> = match &pre.small {
        Some(d) => d.keep().to_vec(),
        None => Vec::new(),
    };
    let ks = small_keep.len();
    if (st.ncells as u64).saturating_mul(ks as u64) > 200_000_000 {
        src.recycle();
        return Ok(());
    }
    let (large_keep, is_exact_chol) = match &pre.large[0] {
        BlockPrecond::SparseChol { keep, .. } | BlockPrecond::BandChol { keep, .. } => (keep.clone(), true),
        BlockPrecond::ApproxChol { keep, .. } => (keep.clone(), false),
        BlockPrecond::Jacobi => {
            src.recycle();
            return Ok(());
        }
    };
    if ks > 0 {
        let rem_finite = if remaining.is_finite() { remaining } else { 25.0 };
        let worth_coupled = if multi_solve {
            true
        } else if is_exact_chol {
            rem_finite.min(12.0) * (w as f64) > 1.5 * (ks as f64)
        } else {
            rem_finite.min(25.0) * (w as f64) > (ks as f64)
        };
        if !worth_coupled {
            src.recycle();
            return Ok(());
        }
    }
    let t = Instant::now();
    let (s_ss, s_ls) = if ks > 0 {
        match precomputed_small {
            Some((ss, ls)) => (ss, ls),
            None => coupled::compute_small_block_columns(ops, &small_keep, &large_keep, blk.off, scratch, pool)?,
        }
    } else {
        (Vec::new(), Vec::new())
    };
    let build_explicit = want_explicit && src.nnz() <= 2 * st.ncells;
    let mut kind_name = "none";
    if ks > 0 {
        if is_exact_chol && ks <= 32 {
            let bf = match &pre.large[0] {
                BlockPrecond::SparseChol { f, .. } => coupled::BlockFactor::Sparse(f),
                BlockPrecond::BandChol { f, .. } => coupled::BlockFactor::Band(f),
                _ => unreachable!(),
            };
            let wb = coupled::build_woodbury_factor(small_keep.clone(), large_keep.clone(), blk.g, blk.off, &s_ss, &s_ls, bf, pool)?;
            pre.coupled = Some(wb);
            kind_name = "woodbury";
        } else {
            let ls_copy = if build_explicit { s_ls.clone() } else { Vec::new() };
            pre.coupled = Some(CoupledPrecond::Sbgs1 {
                small_keep: small_keep.clone(),
                large_keep: large_keep.clone(),
                off_l: blk.off,
                s_ls: if build_explicit { ls_copy } else { s_ls.clone() },
            });
            kind_name = "sbgs1";
        }
    }
    if build_explicit {
        let large_is_id = large_keep.len() == blk.g && large_keep.iter().enumerate().all(|(i, &k)| k as usize == i);
        pre.explicit_op = Some(match src {
            Block1ExplicitSource::Csr(csr) => ExplicitOp::Block1 {
                small_keep,
                large_keep,
                large_is_id,
                g_l: blk.g,
                off_l: blk.off,
                s_ss,
                s_ls,
                s_ll: csr,
            },
            Block1ExplicitSource::Band(raw) => ExplicitOp::from_band_raw(small_keep, large_keep, blk.g, blk.off, s_ss, s_ls, raw),
        });
    } else {
        src.recycle();
    }
    if ctx.verbose >= 2 && (pre.coupled.is_some() || pre.explicit_op.is_some()) {
        ctx.log(&format!(
            "fixreg: block1 coupled -> {kind_name} (ks={ks}, explicit_op={}) in {:.4}s",
            pre.explicit_op.is_some(),
            t.elapsed().as_secs_f64()
        ));
    }
    Ok(())
}

/// Attaches [`CoupledPrecond::Woodbury`] or [`CoupledPrecond::Sbgs1`] and [`ExplicitOp::Block1`]
/// for single-large-block systems (`nl == 1 && m_small <= 64`) when amortized over expected iterations.
#[allow(clippy::too_many_arguments)]
fn attach_block1_coupled(
    ops: &Ops,
    pre: &mut Precond,
    scratch: &mut Scratch,
    csr: Csr,
    w: usize,
    remaining: f64,
    multi_solve: bool,
    precomputed_small: Option<(Vec<f64>, Vec<f64>)>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    attach_block1_coupled_src(
        ops,
        pre,
        scratch,
        Block1ExplicitSource::Csr(csr),
        w,
        remaining,
        multi_solve,
        true,
        precomputed_small,
        pool,
        ctx,
    )
}

/// Attaches [`CoupledPrecond`] and [`ExplicitOp::Band1`] directly from [`crate::operator::BandBlockRaw`].
#[allow(clippy::too_many_arguments)]
fn attach_block1_coupled_band(
    ops: &Ops,
    pre: &mut Precond,
    scratch: &mut Scratch,
    raw: crate::operator::BandBlockRaw,
    w: usize,
    remaining: f64,
    multi_solve: bool,
    want_explicit: bool,
    precomputed_small: Option<(Vec<f64>, Vec<f64>)>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    attach_block1_coupled_src(
        ops,
        pre,
        scratch,
        Block1ExplicitSource::Band(raw),
        w,
        remaining,
        multi_solve,
        want_explicit,
        precomputed_small,
        pool,
        ctx,
    )
}

pub(crate) fn worth_compacting_cols(w: usize, n_act: usize, nb2: bool) -> bool {
    let keep_padded_aligned = nb2 && matches!(w, 8 | 12);
    if keep_padded_aligned {
        matches!(n_act, 1 | 2 | 4) || n_act + 3 <= w
    } else {
        matches!(n_act, 1 | 2 | 4) || n_act + 2 <= w
    }
}

struct System<'a> {
    ops: Ops<'a>,
    pre: &'a mut Precond,
    scratch: &'a mut Scratch,
    w: usize,
    multi_solve: bool,
    can_escalate: bool,
    large_fresh: bool,
    cfg: &'a SolverConfig,
    joint: &'a mut JointState,
    /// The joint factor was built during this solve.
    joint_built: bool,
    /// Stale joint factor was refreshed (or dropped on failure) during a probe.
    joint_refreshed: bool,
    /// The dense small factor is deferred (every block small; see `FeSolver::defer_small`).
    small_deferred: bool,
    /// The deferred small factor was built during this solve (a restart, not an escalation).
    small_built: bool,
    /// `pre.small` matches the current weights (a stale factor is a preconditioner, not S^-1).
    small_fresh: bool,
    /// [`Dense::work`] of an earlier small factor of this solver, for the build-cost estimate.
    small_known: Option<SmallWork>,
}

impl CgSystem for System<'_> {
    fn matvec(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<(), RfError> {
        if self.large_fresh && (self.ops.st.m_small == 0 || self.small_fresh) {
            if let Some(op) = &self.pre.explicit_op {
                op.apply(self.ops.st.m, p, q, self.w, pool);
                return Ok(());
            }
        }
        self.ops.apply(p, self.w, q, self.scratch, pool)
    }

    fn matvec_active(&mut self, p: &[f64], q: &mut [f64], active: &[bool], pool: &Pool) -> Result<(), RfError> {
        let w = self.w;
        let m = self.ops.st.m;
        if (self.large_fresh && (self.ops.st.m_small == 0 || self.small_fresh) && self.pre.explicit_op.is_some())
            || self.pre.joint.is_some()
            || self.pre.eisenstat.is_some()
            || m == 0
            || active.len() != w
        {
            return self.matvec(p, q, pool);
        }
        let act_cols: Vec<usize> = (0..w).filter(|&j| active[j]).collect();
        let n_act = act_cols.len();
        if n_act == 0 {
            q.fill(0.0);
            return Ok(());
        }
        if n_act == w || self.ops.needs_zbuf(n_act) || !worth_compacting_cols(w, n_act, self.ops.st.nb == 2) {
            return self.matvec(p, q, pool);
        }
        let mut p_act = par::take_f64_uninit(m * n_act)?;
        let pack = |src: &[f64], dst: &mut [std::mem::MaybeUninit<f64>]| {
            for (sr, dr) in src.chunks_exact(w).zip(dst.chunks_exact_mut(n_act)) {
                for (k, &col) in act_cols.iter().enumerate() {
                    dr[k].write(sr[col]);
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            pack(p, &mut p_act);
        } else {
            pool.install(|| p.par_chunks(CHUNK * w).zip(p_act.par_chunks_mut(CHUNK * n_act)).for_each(|(sr, dr)| pack(sr, dr)));
        }
        // SAFETY: every slot of `0..m * n_act` was written above.
        let p_act = unsafe { par::assume_init(p_act) };
        let mut q_act = match par::take_f64_zeroed(m * n_act, pool) {
            Ok(v) => v,
            Err(e) => {
                par::recycle_f64(p_act);
                return Err(e);
            }
        };
        if let Err(e) = self.ops.apply(&p_act, n_act, &mut q_act, self.scratch, pool) {
            par::recycle_f64(p_act);
            par::recycle_f64(q_act);
            return Err(e);
        }
        let unpack = |src: &[f64], dst: &mut [f64]| {
            for (sr, dr) in src.chunks_exact(n_act).zip(dst.chunks_exact_mut(w)) {
                dr.fill(0.0);
                for (k, &col) in act_cols.iter().enumerate() {
                    dr[col] = sr[k];
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            unpack(&q_act, q);
        } else {
            pool.install(|| q_act.par_chunks(CHUNK * n_act).zip(q.par_chunks_mut(CHUNK * w)).for_each(|(sr, dr)| unpack(sr, dr)));
        }
        par::recycle_f64(p_act);
        par::recycle_f64(q_act);
        Ok(())
    }

    fn matvec_and_dot(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<Option<Vec<f64>>, RfError> {
        if self.large_fresh && (self.ops.st.m_small == 0 || self.small_fresh) && self.pre.explicit_op.is_some() {
            return Ok(None);
        }
        self.ops.apply_and_dot(p, self.w, q, self.scratch, pool)
    }

    fn matvec_and_dot_active(&mut self, p: &[f64], q: &mut [f64], active: &[bool], pool: &Pool) -> Result<Option<Vec<f64>>, RfError> {
        let w = self.w;
        let m = self.ops.st.m;
        if (self.large_fresh && (self.ops.st.m_small == 0 || self.small_fresh) && self.pre.explicit_op.is_some())
            || self.pre.joint.is_some()
            || self.pre.eisenstat.is_some()
            || m == 0
            || active.len() != w
        {
            return self.matvec_and_dot(p, q, pool);
        }
        let act_cols: Vec<usize> = (0..w).filter(|&j| active[j]).collect();
        let n_act = act_cols.len();
        let worth_compacting = worth_compacting_cols(w, n_act, self.ops.st.nb == 2);
        if n_act == 0
            || n_act == w
            || self.ops.needs_zbuf(n_act)
            || !worth_compacting
        {
            return self.matvec_and_dot(p, q, pool);
        }
        let mut p_act = par::take_f64_uninit(m * n_act)?;
        let pack = |src: &[f64], dst: &mut [std::mem::MaybeUninit<f64>]| {
            for (sr, dr) in src.chunks_exact(w).zip(dst.chunks_exact_mut(n_act)) {
                for (k, &col) in act_cols.iter().enumerate() {
                    dr[k].write(sr[col]);
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            pack(p, &mut p_act);
        } else {
            pool.install(|| p.par_chunks(CHUNK * w).zip(p_act.par_chunks_mut(CHUNK * n_act)).for_each(|(sr, dr)| pack(sr, dr)));
        }
        // SAFETY: every slot of `0..m * n_act` was written above.
        let p_act = unsafe { par::assume_init(p_act) };
        let mut q_act = match par::take_f64_zeroed(m * n_act, pool) {
            Ok(v) => v,
            Err(e) => {
                par::recycle_f64(p_act);
                return Err(e);
            }
        };
        let pq_act = match self.ops.apply_and_dot(&p_act, n_act, &mut q_act, self.scratch, pool) {
            Ok(Some(v)) => v,
            Ok(None) => {
                if let Err(e) = self.ops.apply(&p_act, n_act, &mut q_act, self.scratch, pool) {
                    par::recycle_f64(p_act);
                    par::recycle_f64(q_act);
                    return Err(e);
                }
                cg::dots(&p_act, &q_act, n_act, pool)
            }
            Err(e) => {
                par::recycle_f64(p_act);
                par::recycle_f64(q_act);
                return Err(e);
            }
        };
        let unpack = |src: &[f64], dst: &mut [f64]| {
            for (sr, dr) in src.chunks_exact(n_act).zip(dst.chunks_exact_mut(w)) {
                dr.fill(0.0);
                for (k, &col) in act_cols.iter().enumerate() {
                    dr[col] = sr[k];
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            unpack(&q_act, q);
        } else {
            pool.install(|| q_act.par_chunks(CHUNK * n_act).zip(q.par_chunks_mut(CHUNK * w)).for_each(|(sr, dr)| unpack(sr, dr)));
        }
        par::recycle_f64(p_act);
        par::recycle_f64(q_act);
        let mut pq_full = vec![0.0f64; w];
        for (k, &col) in act_cols.iter().enumerate() {
            pq_full[col] = pq_act[k];
        }
        Ok(Some(pq_full))
    }

    fn precond(&mut self, r: &[f64], z: &mut [f64], pool: &Pool) {
        self.pre.apply(self.ops.st, r, z, self.w, pool);
    }

    fn precond_and_dot(&mut self, r: &[f64], z: &mut [f64], pool: &Pool) -> Option<Vec<f64>> {
        if self.pre.joint.is_some()
            || self.pre.coupled.is_some()
            || self.pre.eisenstat.is_some()
            || self.pre.large.iter().any(|bp| !matches!(bp, BlockPrecond::Jacobi))
        {
            return None;
        }
        let st = self.ops.st;
        if let Some(d) = &self.pre.small {
            if st.m_small == st.m {
                return None;
            }
            d.apply(r, z, st.m_small, self.w, pool);
            Some(jacobi::apply_and_dot(&self.pre.inv_diag, r, z, st.m_small, self.w, pool))
        } else {
            Some(jacobi::apply_and_dot(&self.pre.inv_diag, r, z, 0, self.w, pool))
        }
    }

    fn update_xr_precond_dots(
        &mut self,
        x: &mut [f64],
        r: &mut [f64],
        z: &mut [f64],
        p: &[f64],
        q: &[f64],
        rhs: &[f64],
        gamma: &[f64],
        pool: &Pool,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if self.pre.joint.is_some()
            || self.pre.coupled.is_some()
            || self.pre.eisenstat.is_some()
            || self.pre.large.iter().any(|bp| !matches!(bp, BlockPrecond::Jacobi))
        {
            return None;
        }
        let st = self.ops.st;
        let w = self.w;
        if let Some(d) = &self.pre.small {
            if st.m_small == st.m {
                return None;
            }
            let skip = st.m_small;
            let (xb, xr, mut rz_large) =
                jacobi::update_xr_precond_dots(&self.pre.inv_diag, x, r, z, p, q, rhs, gamma, skip, w, pool);
            d.apply(r, z, skip, w, pool);
            let rz_small = cg::dots(&r[..skip * w], &z[..skip * w], w, pool);
            for j in 0..w {
                rz_large[j] = rz_small[j] + rz_large[j];
            }
            Some((xb, xr, rz_large))
        } else {
            Some(jacobi::update_xr_precond_dots(&self.pre.inv_diag, x, r, z, p, q, rhs, gamma, 0, w, pool))
        }
    }

    fn run_fast_wave(
        &mut self,
        ws: &mut cg::FastWaveState<'_>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<cg::FastWaveResult>, RfError> {
        let st = self.ops.st;
        if pool.threads() <= 1
            || st.nb != 2
            || self.w == 0
            || self.w > par::MAX_DISPATCH_WIDTH
            || (self.large_fresh && (st.m_small == 0 || self.small_fresh) && self.pre.explicit_op.is_some())
            || self.pre.joint.is_some()
            || self.pre.coupled.is_some()
            || self.pre.eisenstat.is_some()
            || self.pre.large.iter().any(|bp| !matches!(bp, BlockPrecond::Jacobi))
        {
            return Ok(None);
        }
        if let Some(d) = &self.pre.small {
            if st.m_small == 0 || st.m_small >= st.m || st.m_small > 256 || d.keep().len() >= 1024 {
                return Ok(None);
            }
        }
        let n_act = ws.active.iter().filter(|&&a| a).count();
        if n_act == 0 || (n_act < self.w && !self.ops.needs_zbuf(n_act) && worth_compacting_cols(self.w, n_act, true)) {
            return Ok(None);
        }
        let wants_fast = self.wants_fast_early_probe();
        let wants_multi = self.wants_multi_early_probe();
        let can_esc = self.can_escalate();
        self.ops.run_nb2_jacobi_wave(
            &self.pre.inv_diag,
            self.pre.small.as_ref(),
            None,
            self.w,
            self.scratch,
            ws,
            wants_fast,
            wants_multi,
            can_esc,
            true,
            pool,
            ctx,
        )
    }

    fn exact(&self) -> bool {
        let st = self.ops.st;
        // M = S on the whole reduced space: a current joint factor, every block in the dense
        // small super-block, the only block is large with a current exact sparse factor,
        // or the full Schur complement via exact Woodbury (small + single large exact factor).
        (self.large_fresh && self.pre.joint.is_some())
            || (self.pre.joint.is_none() && st.m_small == st.m && self.pre.small.is_some() && self.small_fresh)
            || (st.nb == 1
                && self.large_fresh
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })))
            || (self.large_fresh
                && (st.m_small == 0 || self.small_fresh)
                && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. })))
    }

    fn has_direct_finish(&self) -> bool {
        self.pre.eisenstat.is_some() && self.large_fresh && (self.ops.st.m_small == 0 || self.small_fresh)
    }

    fn direct_finish(
        &mut self,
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
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<usize>, RfError> {
        Ok(self
            .direct_finish_with_q(r, x, active, base_xbr, ss1, ss0, tol, maxiter_rem, total_so_far, total_maxiter, false, pool, ctx)?
            .map(|(it, _)| it))
    }

    fn direct_finish_with_q(
        &mut self,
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
        want_q_sym: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(usize, Option<Vec<f64>>)>, RfError> {
        let Some(es) = self.pre.eisenstat.as_ref() else {
            return Ok(None);
        };
        let allow_stall = self.pre.large.len() == 1;
        let mut q_buf = if want_q_sym { vec![0.0f64; active.len() * active.len()] } else { Vec::new() };
        let out = es.solve_columns_with_q(
            self.ops.st.m,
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
            allow_stall,
            want_q_sym.then_some(q_buf.as_mut_slice()),
            pool,
            ctx,
        )?;
        if out.stalled && allow_stall {
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: eisenstat-ssor stalled at iter {} -> approx-chol fallback", out.iters));
            }
            self.pre.eisenstat = None;
            self.escalate_with_budget_inner(f64::INFINITY, true, false, pool, ctx)?;
            return Ok(None);
        }
        Ok(Some((out.iters, out.q_computed.then_some(q_buf))))
    }

    fn probe(&mut self, p: &cg::Probe, pool: &Pool, ctx: &Ctx) -> Result<Option<bool>, RfError> {
        if p.k == cg::SLOPE_PROBE_AT {
            return Ok(None);
        }
        if self.small_deferred {
            // Build the dense small factor when the projected Jacobi iterations cost more; the
            // restart from the current iterate is then exact.
            let st = self.ops.st;
            let (iters, build) = (p.remaining * jacobi_iter_cost(st, self.w), small_build_cost(st, self.ops.ws, self.small_known));
            if ctx.verbose >= 2 {
                ctx.log(&format!(
                    "fixreg: deferred small block at k={} (rho={:.3}, remaining={:.0}): pcg est {iters:.4}s vs factor est {build:.4}s",
                    p.k, p.rho_hat, p.remaining
                ));
            }
            if iters > build {
                self.pre.small = Some(small_factor(&self.ops, pool)?);
                self.small_deferred = false;
                self.small_built = true;
                self.small_fresh = true;
                return Ok(Some(true));
            }
            return Ok(Some(false));
        }
        if self.pre.joint.is_some() {
            if !self.large_fresh && (p.k == cg::EARLY_PROBE_AT || p.k == cg::PROBE_AT) {
                let (mv, sol) = (matvec_cost(self.ops.st, self.w), joint_solve_cost(&self.joint.stats, self.w));
                let rem_cost = p.remaining * (mv + sol);
                let fresh = joint_refresh_cost(self.ops.st, &self.joint.stats) + 2.0 * (mv + sol);
                if rem_cost > fresh {
                    let mut esc_flag = true;
                    let active = refresh_joint_with(&self.ops, self.cfg, self.joint, self.pre, &mut esc_flag, pool, ctx)?;
                    self.large_fresh = active;
                    self.joint_refreshed = true;
                    if !active {
                        self.can_escalate = false;
                    }
                    return Ok(Some(true));
                }
            }
            return Ok(None);
        }
        // Every block small: the small factor already covers all of S (a stale one is still the
        // cheaper preconditioner), so there is no joint factor to build.
        if !self.ops.st.has_large() {
            return Ok(None);
        }
        let st = self.ops.st;
        let pcg_est = p.remaining * (matvec_cost(st, self.w) + block_precond_cost(st, self.pre, self.w));
        let without = REM_SCALE * pcg_est;
        let nl = self.pre.large.len();
        let skip_joint_after_esc = !self.can_escalate && self.joint.stats.nnz.is_some() && p.remaining < 300.0;
        let skip_joint_single_large = self.cfg.joint == JointPolicy::Auto && nl == 1 && st.m_small <= 64;
        if (p.k == cg::FAST_EARLY_PROBE_AT
            || p.k == cg::MULTI_EARLY_PROBE_AT
            || p.k == cg::EARLY_PROBE_AT
            || p.k == cg::PROBE_AT)
            && joint_allowed(self.cfg, self.joint)
            && !skip_joint_after_esc
            && !skip_joint_single_large
        {
            let skip_fast = self.cfg.joint == JointPolicy::Auto
                && ((p.k == cg::FAST_EARLY_PROBE_AT && (p.rho_hat < 0.19 || p.remaining < 17.0))
                    || (p.k == cg::MULTI_EARLY_PROBE_AT && (p.rho_hat < 0.30 || p.remaining < 22.0))
                    || (p.k == cg::EARLY_PROBE_AT && p.rho_hat < 0.34 && p.remaining < 24.0)
                    || (p.k >= cg::PROBE_AT && p.rho_hat < 0.5 && p.remaining < 20.0));
            if !skip_fast {
                let why = format!("k={} rho={:.3} remaining={:.0}", p.k, p.rho_hat, p.remaining);
                if let Some(j) = build_joint(&self.ops, self.cfg, self.joint, without, self.w, &why, pool, ctx)? {
                    self.pre.joint = Some(j);
                    self.pre.coupled = None;
                    self.pre.explicit_op = None;
                    self.pre.eisenstat = None;
                    self.large_fresh = true;
                    self.joint_built = true;
                    return Ok(Some(true));
                }
            }
        }
        if nl >= 2 && self.can_escalate && (self.joint.upper_cache.is_some() || (self.joint.agg.is_some() && self.joint.pattern.is_some())) {
            let amd_nnz = self.joint.stats.amd_nnz.unwrap_or(0);
            if st.m_small <= 64 && amd_nnz <= 4 * st.ncells as u64 {
                let trigger = (p.k == cg::FAST_EARLY_PROBE_AT && p.rho_hat > 0.19 && p.remaining > 17.0)
                    || (p.k == cg::MULTI_EARLY_PROBE_AT && p.rho_hat > 0.31 && p.remaining > 23.0)
                    || (p.k == cg::EARLY_PROBE_AT && ((p.rho_hat > 0.42 && p.remaining > 18.0) || (p.rho_hat > 0.35 && p.remaining > 24.0)))
                    || (p.k == cg::PROBE_AT && p.rho_hat > 0.50 && p.remaining > 15.0)
                    || (p.k == cg::LATE_PROBE_AT && p.remaining > 15.0);
                if trigger {
                    let nnz_l_est = (amd_nnz / 2).max(1);
                    let est_build = C_ASM_NNZ * amd_nnz as f64;
                    let est_solve = (0.5 * p.remaining) * C_EIS_ITER * nnz_l_est as f64 * (self.w as f64);
                    if est_build + est_solve < 0.85 * without {
                        let t_es = Instant::now();
                        let es = if let Some(uc) = self.joint.upper_cache.take() {
                            EisenstatSsor::from_joint_large_upper(
                                st.m,
                                uc.small_keep,
                                uc.large_keep,
                                &uc.s_ss,
                                &uc.s_ls,
                                uc.u_ptr,
                                uc.u_col,
                                uc.u_val,
                                &uc.diag_l,
                                pool,
                            )
                        } else {
                            let agg = self.joint.agg.take().expect("checked");
                            let (jc, _) = self.joint.pattern.as_ref().expect("checked");
                            let keep = kept_coords(&self.ops);
                            let sk = keep.partition_point(|&k| (k as usize) < st.m_small);
                            let small_keep = keep[..sk].to_vec();
                            let large_keep = keep[sk..].to_vec();
                            let (u_ptr, u_col, u_val, diag_l, s_ls) = self
                                .ops
                                .assemble_joint_large_upper_with_small(&agg, jc, &small_keep, &large_keep, u64::MAX, pool)?
                                .expect("u64::MAX upper budget");
                            let s_ss = self.ops.extract_small_s(&small_keep, pool)?;
                            EisenstatSsor::from_joint_large_upper(
                                st.m,
                                small_keep,
                                large_keep,
                                &s_ss,
                                &s_ls,
                                u_ptr,
                                u_col,
                                u_val,
                                &diag_l,
                                pool,
                            )
                        };
                        self.joint.agg = None;
                        let ks = es.small_len();
                        let nnz_l = es.nnz_l();
                        self.pre.eisenstat = Some(es);
                        self.pre.coupled = None;
                        self.pre.explicit_op = None;
                        self.can_escalate = false;
                        self.large_fresh = true;
                        if ctx.verbose >= 2 {
                            ctx.log(&format!(
                                "fixreg: multi-block -> eisenstat-ssor (nl={}, nnz_l={}, ks={}) in {:.4}s",
                                nl,
                                nnz_l,
                                ks,
                                t_es.elapsed().as_secs_f64()
                            ));
                        }
                        return Ok(Some(true));
                    }
                }
            }
            let trigger = (p.k == cg::EARLY_PROBE_AT && p.rho_hat > 0.55 && p.remaining > 35.0)
                || (p.k == cg::PROBE_AT && p.rho_hat > 0.55 && p.remaining > 20.0)
                || (p.k == cg::LATE_PROBE_AT && p.remaining > 20.0);
            if trigger {
                let nnz = self.joint.stats.nnz.unwrap_or(0);
                let est_build = C_ASM_NNZ * nnz as f64 + C_ACHOL_BUILD * amd_nnz as f64;
                if est_build < 0.75 * without {
                    let keep = kept_coords(&self.ops);
                    let csr = if let Some(uc) = self.joint.upper_cache.take() {
                        if uc.small_keep.len() + uc.large_keep.len() == keep.len() {
                            Ops::mirror_joint_upper_to_csr(
                                uc.small_keep.len(),
                                &uc.s_ss,
                                &uc.s_ls,
                                &uc.u_ptr,
                                &uc.u_col,
                                &uc.u_val,
                                &uc.diag_l,
                            )?
                        } else {
                            let agg = match self.joint.agg.take() {
                                Some(a) => a,
                                None => self.ops.joint_seg_agg(pool)?,
                            };
                            if self.joint.pattern.is_none() || self.joint.pattern.as_ref().is_some_and(|pat| pat.1.is_empty()) {
                                let jc = match self.joint.pattern.take() {
                                    Some((jc, _)) => jc,
                                    None => self.ops.joint_cells(pool)?,
                                };
                                let (rnnz, _, _) = self.ops.joint_row_nnz(&agg, &jc, pool);
                                self.joint.pattern = Some((jc, rnnz));
                            }
                            let (jc, row_nnz) = self.joint.pattern.as_ref().expect("checked");
                            self.ops.assemble_joint(&agg, jc, row_nnz, &keep, pool)?
                        }
                    } else {
                        let agg = match self.joint.agg.take() {
                            Some(a) => a,
                            None => self.ops.joint_seg_agg(pool)?,
                        };
                        if self.joint.pattern.is_none() || self.joint.pattern.as_ref().is_some_and(|pat| pat.1.is_empty()) {
                            let jc = match self.joint.pattern.take() {
                                Some((jc, _)) => jc,
                                None => self.ops.joint_cells(pool)?,
                            };
                            let (rnnz, _, _) = self.ops.joint_row_nnz(&agg, &jc, pool);
                            self.joint.pattern = Some((jc, rnnz));
                        }
                        let (jc, row_nnz) = self.joint.pattern.as_ref().expect("checked");
                        self.ops.assemble_joint(&agg, jc, row_nnz, &keep, pool)?
                    };
                    self.joint.agg = None;
                    let (large, cp, exp) = coupled::build_multi_sbgs(st, csr, keep, self.cfg, pool, ctx)?;
                    self.pre.large = large;
                    self.pre.coupled = Some(cp);
                    self.pre.explicit_op = exp;
                    self.pre.eisenstat = None;
                    self.can_escalate = false;
                    self.large_fresh = true;
                    return Ok(Some(true));
                }
            }
        }
        if self.can_escalate {
            if p.k == cg::FAST_EARLY_PROBE_AT && nl == 1 && st.m_small <= 64 {
                if st.same_c1_common && p.rho_hat > 0.20 && p.remaining > 18.0 {
                    let changed = self.escalate_with_budget_inner(p.remaining, false, true, pool, ctx)?;
                    return Ok(Some(changed));
                }
                if !st.same_c1_common {
                    let (fast_rho, fast_rem) = if st.ncells >= 2_000_000 { (0.32, 22.0) } else { (0.48, 35.0) };
                    if p.rho_hat > fast_rho && p.remaining > fast_rem {
                        let changed = self.escalate_with_budget_inner(p.remaining, false, true, pool, ctx)?;
                        return Ok(Some(changed));
                    }
                }
                return Ok(Some(false));
            }
            if p.k == cg::EARLY_PROBE_AT
                && nl == 1
                && st.m_small <= 64
                && ((p.rho_hat > 0.48 && p.remaining > 18.0) || (p.rho_hat > 0.33 && p.remaining > 24.0))
            {
                // Single-large-block graph rejected joint Cholesky: classify expander or build SparseChol/ApproxChol at k=6.
                let changed = self.escalate_with_budget_inner(p.remaining, false, true, pool, ctx)?;
                return Ok(Some(changed));
            }
            let big_large = st.blocks.iter().filter(|b| !b.small && b.g >= 500).count();
            if p.k == cg::PROBE_AT {
                let esc_ratio = if big_large >= 2 { 0.80 } else { cg::PROBE_RATIO };
                if p.rho_hat > esc_ratio || (nl == 1 && st.m_small <= 64 && p.rho_hat > 0.48 && p.remaining > 25.0) {
                    let skip_sparse = nl == 1 && st.m_small <= 64 && self.joint.stats.amd_nnz.is_some();
                    let changed = self.escalate_with_budget_inner(p.remaining, skip_sparse, !skip_sparse, pool, ctx)?;
                    return Ok(Some(changed));
                }
                return Ok(Some(false));
            }
            if p.k == cg::LATE_PROBE_AT {
                let do_late = big_large < 2 && p.remaining > 20.0;
                if do_late {
                    let skip_sparse = nl == 1 && st.m_small <= 64 && self.joint.stats.amd_nnz.is_some();
                    let changed = self.escalate_with_budget_inner(p.remaining, skip_sparse, !skip_sparse, pool, ctx)?;
                    return Ok(Some(changed));
                }
            }
        }
        Ok(None)
    }

    fn wants_multi_early_probe(&self) -> bool {
        !self.small_deferred
            && self.can_escalate
            && self.pre.large.len() >= 2
            && self.pre.joint.is_none()
            && self.pre.eisenstat.is_none()
            && self.ops.st.m_small <= 64
    }

    fn wants_fast_early_probe(&self) -> bool {
        !self.small_deferred
            && self.can_escalate
            && self.ops.st.has_large()
            && self.ops.st.m_small <= 64
            && self.pre.joint.is_none()
            && self.pre.eisenstat.is_none()
    }

    fn can_escalate(&self) -> bool {
        self.can_escalate
    }

    fn escalate(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError> {
        self.escalate_with_budget_inner(f64::INFINITY, false, true, pool, ctx)
    }
}

impl System<'_> {
    fn escalate_with_budget_inner(
        &mut self,
        remaining: f64,
        skip_sparse: bool,
        allow_expander: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<bool, RfError> {
        self.can_escalate = false;
        let st = self.ops.st;
        let ns = st.blocks.len() - self.pre.large.len();
        if self.pre.large.len() == 1 && st.m_small <= 64 && matches!(self.pre.large[0], BlockPrecond::Jacobi) {
            let blk = &st.blocks[ns];
            let small_keep: Vec<u32> = match &self.pre.small {
                Some(d) => d.keep().to_vec(),
                None => (0..st.m_small).filter(|&k| !self.ops.ws.redundant[k]).map(|k| k as u32).collect(),
            };
            let large_keep_local = kept_levels(&self.ops, ns);
            let large_keep_global: Vec<u32> = large_keep_local.iter().map(|&lk| blk.off as u32 + lk).collect();
            if let Some((u_ptr, u_col, u_val, diag_l, s_ls, seg_work, _dl)) =
                self.ops.assemble_large_upper_segment_major(&small_keep, &large_keep_global, 2_000_000, self.cfg.max_block_nnz / 2, pool)?
            {
                let (is_exp, adj_opt) = if allow_expander && self.cfg.sparse_chol {
                    eisenstat::is_expander_upper_with_adj(&u_ptr, &u_col)
                } else {
                    (false, None)
                };
                if is_exp {
                    let t_es = Instant::now();
                    let ks = small_keep.len();
                    let s_ss = if ks > 0 { self.ops.extract_small_s(&small_keep, pool)? } else { Vec::new() };
                    let es = EisenstatSsor::from_joint_large_upper_with_adj(
                        st.m,
                        small_keep,
                        large_keep_global,
                        &s_ss,
                        &s_ls,
                        u_ptr,
                        u_col,
                        u_val,
                        &diag_l,
                        adj_opt,
                        pool,
                    );
                    let nl_k = es.large_len();
                    let peeled_k = es.peeled_len();
                    let nnz_l = es.nnz_l();
                    self.pre.eisenstat = Some(es);
                    self.pre.coupled = None;
                    self.pre.explicit_op = None;
                    self.large_fresh = true;
                    if ctx.verbose >= 2 {
                        ctx.log(&format!(
                            "fixreg: block1 expander -> eisenstat-ssor (n={}, peeled={}, nnz_l={}, ks={}) in {:.4}s",
                            nl_k,
                            peeled_k,
                            nnz_l,
                            ks,
                            t_es.elapsed().as_secs_f64()
                        ));
                    }
                    return Ok(true);
                }
                let t_esc = Instant::now();
                let csr = Ops::mirror_joint_upper_to_csr(0, &[], &[], &u_ptr, &u_col, &u_val, &diag_l)?;
                let mut row_nnz_kept = vec![0u32; blk.g];
                for (ki, &l) in large_keep_local.iter().enumerate() {
                    row_nnz_kept[l as usize] = csr.ptr[ki + 1] - csr.ptr[ki];
                }
                let bp = factor_exact_block_csr(
                    &self.ops,
                    ns,
                    blk.g,
                    seg_work,
                    &csr,
                    large_keep_local,
                    row_nnz_kept,
                    self.cfg,
                    self.pre,
                    remaining,
                    self.w,
                    skip_sparse,
                    self.multi_solve,
                    pool,
                    ctx,
                    t_esc,
                )?;
                let changed = !matches!(bp, BlockPrecond::Jacobi);
                self.pre.large[0] = bp;
                let precomputed = if !small_keep.is_empty() && self.pre.small.is_some() {
                    Some((self.ops.extract_small_s(&small_keep, pool)?, s_ls))
                } else {
                    None
                };
                attach_block1_coupled(&self.ops, self.pre, self.scratch, csr, self.w, remaining, self.multi_solve, precomputed, pool, ctx)?;
                return Ok(changed);
            }
            let t_esc = Instant::now();
            if let Some(mut raw) =
                self.ops.assemble_block1_band_raw(ns, &large_keep_local, &small_keep, None, self.cfg.max_block_nnz, pool)?
            {
                ctx.check()?;
                let nnz_total = 2 * raw.upper_nnz + raw.n as u64;
                if !skip_sparse && self.cfg.sparse_chol {
                    if let Some(f) = crate::precond::band_chol::BandBorderChol::try_from_band_raw(&raw)? {
                        let rebuild = if 8 * f.len_val() <= 16_000_000 {
                            0.25 * C_ASM * raw.seg_work as f64 + 0.5 * C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                        } else {
                            C_ASM * raw.seg_work as f64 + C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                        };
                        if ctx.verbose >= 2 {
                            ctx.log(&format!(
                                "fixreg: escalate block {ns} (G={}): E={} nnz={nnz_total} -> band-chol (nb={}, border={}, bw={}, eff_bw={}, flops={:.3e}) in {:.4}s",
                                blk.g,
                                raw.seg_work,
                                f.nb(),
                                f.border(),
                                f.raw_bw(),
                                f.eff_bw(),
                                f.flops(),
                                t_esc.elapsed().as_secs_f64()
                            ));
                        }
                        self.pre.large[0] = BlockPrecond::BandChol { keep: large_keep_local, f: Box::new(f), rebuild };
                        let s_ls_raw = std::mem::take(&mut raw.s_ls);
                        let precomputed = if !small_keep.is_empty() && self.pre.small.is_some() {
                            Some((self.ops.extract_small_s(&small_keep, pool)?, s_ls_raw))
                        } else {
                            None
                        };
                        attach_block1_coupled_band(
                            &self.ops,
                            self.pre,
                            self.scratch,
                            raw,
                            self.w,
                            remaining,
                            self.multi_solve,
                            true,
                            precomputed,
                            pool,
                            ctx,
                        )?;
                        return Ok(true);
                    }
                }
                let (csr, row_nnz_kept, s_ls, seg_work) = Ops::band_raw_to_csr(raw, blk.g, &large_keep_local)?;
                if allow_expander && self.cfg.sparse_chol && eisenstat::is_expander(&csr) {
                    let ks = small_keep.len();
                    let s_ss = if ks > 0 { self.ops.extract_small_s(&small_keep, pool)? } else { Vec::new() };
                    let es = EisenstatSsor::from_block1(st.m, small_keep, &large_keep_local, blk.off, &s_ss, &s_ls, &csr, pool);
                    let nl_k = es.large_len();
                    let nnz_l = es.nnz_l();
                    self.pre.eisenstat = Some(es);
                    self.pre.coupled = None;
                    self.pre.explicit_op = None;
                    self.large_fresh = true;
                    if ctx.verbose >= 2 {
                        ctx.log(&format!(
                            "fixreg: block1 expander -> eisenstat-ssor (n={}, nnz_l={}, ks={}) in {:.4}s",
                            nl_k,
                            nnz_l,
                            ks,
                            t_esc.elapsed().as_secs_f64()
                        ));
                    }
                    return Ok(true);
                }
                let bp = factor_exact_block_csr(
                    &self.ops,
                    ns,
                    blk.g,
                    seg_work,
                    &csr,
                    large_keep_local,
                    row_nnz_kept,
                    self.cfg,
                    self.pre,
                    remaining,
                    self.w,
                    skip_sparse,
                    self.multi_solve,
                    pool,
                    ctx,
                    t_esc,
                )?;
                let changed = !matches!(bp, BlockPrecond::Jacobi);
                self.pre.large[0] = bp;
                let precomputed = if !small_keep.is_empty() && self.pre.small.is_some() {
                    Some((self.ops.extract_small_s(&small_keep, pool)?, s_ls))
                } else {
                    None
                };
                attach_block1_coupled(&self.ops, self.pre, self.scratch, csr, self.w, remaining, self.multi_solve, precomputed, pool, ctx)?;
                return Ok(changed);
            }
        }
        let mut changed = false;
        let mut first_csr: Option<Csr> = None;
        let mut first_s_ls: Option<Vec<f64>> = None;
        let mut is_exp = false;
        for i in 0..self.pre.large.len() {
            if matches!(self.pre.large[i], BlockPrecond::Jacobi) {
                let (bp, csr_opt, exp_i, ls_opt) = escalate_block(
                    &self.ops,
                    ns + i,
                    self.cfg,
                    self.pre,
                    remaining,
                    self.w,
                    skip_sparse,
                    self.multi_solve,
                    allow_expander,
                    pool,
                    ctx,
                )?;
                if i == 0 && self.pre.large.len() == 1 && exp_i {
                    is_exp = true;
                    first_csr = csr_opt;
                    first_s_ls = ls_opt;
                } else {
                    changed |= !matches!(bp, BlockPrecond::Jacobi);
                    self.pre.large[i] = bp;
                    if i == 0 && self.pre.large.len() == 1 {
                        first_csr = csr_opt;
                        first_s_ls = ls_opt;
                    }
                }
            }
        }
        if is_exp && self.pre.large.len() == 1 {
            if let Some(csr) = first_csr {
                let t_es = Instant::now();
                let blk = &st.blocks[ns];
                let small_keep: Vec<u32> = (0..st.m_small).filter(|&k| !self.ops.ws.redundant[k]).map(|k| k as u32).collect();
                let large_keep_local = kept_levels(&self.ops, ns);
                let (s_ss, s_ls) = if !small_keep.is_empty() {
                    let s_ss = self.ops.extract_small_s(&small_keep, pool)?;
                    let s_ls = match first_s_ls {
                        Some(ls) => ls,
                        None => {
                            let large_keep: Vec<u32> = large_keep_local.iter().map(|&lk| blk.off as u32 + lk).collect();
                            coupled::compute_small_block_columns_direct(&self.ops, &small_keep, &large_keep, self.scratch, pool)?.1
                        }
                    };
                    (s_ss, s_ls)
                } else {
                    (Vec::new(), Vec::new())
                };
                let ks = small_keep.len();
                let es = EisenstatSsor::from_block1(st.m, small_keep, &large_keep_local, blk.off, &s_ss, &s_ls, &csr, pool);
                let nl = es.large_len();
                let nnz_l = es.nnz_l();
                self.pre.eisenstat = Some(es);
                self.pre.coupled = None;
                self.pre.explicit_op = None;
                self.large_fresh = true;
                if ctx.verbose >= 2 {
                    ctx.log(&format!(
                        "fixreg: block1 expander -> eisenstat-ssor (n={}, nnz_l={}, ks={}) in {:.4}s",
                        nl,
                        nnz_l,
                        ks,
                        t_es.elapsed().as_secs_f64()
                    ));
                }
                return Ok(true);
            }
        }
        if self.pre.large.len() == 1 {
            if let Some(csr) = first_csr {
                let precomputed = if let Some(s_ls) = first_s_ls {
                    if let Some(d) = &self.pre.small {
                        Some((self.ops.extract_small_s(d.keep(), pool)?, s_ls))
                    } else {
                        None
                    }
                } else {
                    None
                };
                attach_block1_coupled(&self.ops, self.pre, self.scratch, csr, self.w, remaining, self.multi_solve, precomputed, pool, ctx)?;
            }
        }
        Ok(changed)
    }
}

pub(crate) fn dense_chol_factor(a: &[f64], k: usize, l: &mut [f64]) -> bool {
    if k == 0 {
        return true;
    }
    let max_diag = (0..k).map(|i| a[i * k + i]).fold(0.0f64, f64::max);
    if !max_diag.is_finite() || max_diag <= 0.0 {
        return false;
    }
    let tol_diag = 1e-12 * max_diag;
    for i in 0..k {
        for j in 0..i {
            let mut s = a[i * k + j];
            for p in 0..j {
                s -= l[i * k + p] * l[j * k + p];
            }
            l[i * k + j] = s / l[j * k + j];
        }
        let mut d = a[i * k + i];
        for p in 0..i {
            d -= l[i * k + p] * l[i * k + p];
        }
        if !d.is_finite() || d <= tol_diag {
            return false;
        }
        l[i * k + i] = d.sqrt();
    }
    true
}

pub(crate) fn dense_chol_solve(l: &[f64], k: usize, rhs: &[f64], out: &mut [f64]) {
    if k == 0 {
        return;
    }
    for i in 0..k {
        let mut s = rhs[i];
        for j in 0..i {
            s -= l[i * k + j] * out[j];
        }
        out[i] = s / l[i * k + i];
    }
    for i in (0..k).rev() {
        let mut s = out[i];
        for j in (i + 1)..k {
            s -= l[j * k + i] * out[j];
        }
        out[i] = s / l[i * k + i];
    }
}

/// Outcome of [`FeSolver::solve_coupled_step`].
pub(crate) struct CoupledStepSol {
    pub d_beta: Vec<f64>,
    pub d_gamma_r: Vec<f64>,
    pub iterations: usize,
    pub exact: bool,
    pub x_fe: Option<Vec<f64>>,
}

#[inline(always)]
fn coupled_sxr_chunk_inner(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize, acc: &mut [f64]) {
    if k == 1 {
        let px0 = px[0];
        let mut a0 = 0.0f64;
        for (q, (&pr_i, &s)) in qrc.iter_mut().zip(prc.iter().zip(sxrc)) {
            *q += s * px0;
            a0 += s * pr_i;
        }
        acc[0] = a0;
        return;
    }
    acc[..k].fill(0.0);
    for ((q, &pr_i), row) in qrc.iter_mut().zip(prc.iter()).zip(sxrc.chunks_exact(k)) {
        let mut dot = 0.0f64;
        for j in 0..k {
            let s = row[j];
            dot += s * px[j];
            acc[j] += s * pr_i;
        }
        *q += dot;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn coupled_sxr_chunk_avx2(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize, acc: &mut [f64]) {
    coupled_sxr_chunk_inner(qrc, prc, sxrc, px, k, acc);
}

fn coupled_sxr_chunk(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize) -> Vec<f64> {
    let mut acc = vec![0.0f64; k];
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
        unsafe { coupled_sxr_chunk_avx2(qrc, prc, sxrc, px, k, &mut acc) };
        return acc;
    }
    coupled_sxr_chunk_inner(qrc, prc, sxrc, px, k, &mut acc);
    acc
}

fn coupled_sxr_matvec(qr: &mut [f64], pr: &[f64], sxr: &[f64], px: &[f64], k: usize, pool: &Pool) -> Vec<f64> {
    let mut tx = vec![0.0f64; k];
    if k == 0 || qr.is_empty() {
        return tx;
    }
    if qr.len() <= CHUNK || pool.threads() <= 1 {
        let mut acc = vec![0.0f64; k];
        for ((qrc, prc), sxrc) in qr.chunks_mut(CHUNK).zip(pr.chunks(CHUNK)).zip(sxr.chunks(CHUNK * k)) {
            #[cfg(target_arch = "x86_64")]
            if par::has_avx2_fma() {
                // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
                unsafe { coupled_sxr_chunk_avx2(qrc, prc, sxrc, px, k, &mut acc) };
            } else {
                coupled_sxr_chunk_inner(qrc, prc, sxrc, px, k, &mut acc);
            }
            #[cfg(not(target_arch = "x86_64"))]
            coupled_sxr_chunk_inner(qrc, prc, sxrc, px, k, &mut acc);
            for j in 0..k {
                tx[j] += acc[j];
            }
        }
        return tx;
    }
    let parts: Vec<Vec<f64>> = pool.install(|| {
        qr.par_chunks_mut(CHUNK)
            .zip(pr.par_chunks(CHUNK))
            .zip(sxr.par_chunks(CHUNK * k))
            .map(|((qrc, prc), sxrc)| coupled_sxr_chunk(qrc, prc, sxrc, px, k))
            .collect()
    });
    for part in parts {
        for j in 0..k {
            tx[j] += part[j];
        }
    }
    tx
}

#[inline(always)]
fn coupled_sxr_chunk_dot_inner(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize, acc: &mut [f64]) -> f64 {
    if k == 1 {
        let px0 = px[0];
        let mut a0 = 0.0f64;
        let mut pq = 0.0f64;
        for (q, (&pr_i, &s)) in qrc.iter_mut().zip(prc.iter().zip(sxrc)) {
            let qv = *q + s * px0;
            *q = qv;
            a0 += s * pr_i;
            pq += qv * pr_i;
        }
        acc[0] = a0;
        return pq;
    }
    acc[..k].fill(0.0);
    let mut pq = 0.0f64;
    for ((q, &pr_i), row) in qrc.iter_mut().zip(prc.iter()).zip(sxrc.chunks_exact(k)) {
        let mut dot = 0.0f64;
        for j in 0..k {
            let s = row[j];
            dot += s * px[j];
            acc[j] += s * pr_i;
        }
        let qv = *q + dot;
        *q = qv;
        pq += qv * pr_i;
    }
    pq
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn coupled_sxr_chunk_dot_avx2(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize, acc: &mut [f64]) -> f64 {
    coupled_sxr_chunk_dot_inner(qrc, prc, sxrc, px, k, acc)
}

pub(crate) fn coupled_sxr_chunk_dot_into(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize, acc: &mut [f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() {
        // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
        return unsafe { coupled_sxr_chunk_dot_avx2(qrc, prc, sxrc, px, k, acc) };
    }
    coupled_sxr_chunk_dot_inner(qrc, prc, sxrc, px, k, acc)
}

fn coupled_sxr_chunk_dot(qrc: &mut [f64], prc: &[f64], sxrc: &[f64], px: &[f64], k: usize) -> (Vec<f64>, f64) {
    let mut acc = vec![0.0f64; k];
    let pq = coupled_sxr_chunk_dot_into(qrc, prc, sxrc, px, k, &mut acc);
    (acc, pq)
}

fn coupled_sxr_matvec_and_dot(qr: &mut [f64], pr: &[f64], sxr: &[f64], px: &[f64], k: usize, pool: &Pool) -> (Vec<f64>, f64) {
    let mut tx = vec![0.0f64; k];
    if k == 0 || qr.is_empty() {
        return (tx, cg::dots(pr, qr, 1, pool)[0]);
    }
    let mut pq_r = 0.0f64;
    if qr.len() <= CHUNK || pool.threads() <= 1 {
        let mut acc = vec![0.0f64; k];
        for ((qrc, prc), sxrc) in qr.chunks_mut(CHUNK).zip(pr.chunks(CHUNK)).zip(sxr.chunks(CHUNK * k)) {
            #[cfg(target_arch = "x86_64")]
            let pq_c = if par::has_avx2_fma() {
                // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
                unsafe { coupled_sxr_chunk_dot_avx2(qrc, prc, sxrc, px, k, &mut acc) }
            } else {
                coupled_sxr_chunk_dot_inner(qrc, prc, sxrc, px, k, &mut acc)
            };
            #[cfg(not(target_arch = "x86_64"))]
            let pq_c = coupled_sxr_chunk_dot_inner(qrc, prc, sxrc, px, k, &mut acc);
            for j in 0..k {
                tx[j] += acc[j];
            }
            pq_r += pq_c;
        }
        return (tx, pq_r);
    }
    let parts: Vec<(Vec<f64>, f64)> = pool.install(|| {
        qr.par_chunks_mut(CHUNK)
            .zip(pr.par_chunks(CHUNK))
            .zip(sxr.par_chunks(CHUNK * k))
            .map(|((qrc, prc), sxrc)| coupled_sxr_chunk_dot(qrc, prc, sxrc, px, k))
            .collect()
    });
    for (part, pq_c) in parts {
        for j in 0..k {
            tx[j] += part[j];
        }
        pq_r += pq_c;
    }
    (tx, pq_r)
}

const COUPLED_SCHUR_MAX_K: usize = 12;

/// Symmetric positive-definite Block-LDU Schur preconditioner for [`CoupledSystem`]:
/// `P^{-1} = [[I, 0], [-Z, I]] * blkdiag(C^{-1}, M_rr) * [[I, -Z'], [0, I]]`,
/// where `Z = M_rr S_xr` (`m x k`) and `C = S_xx - S_xr' Z` (`k x k`).
struct CoupledSchurPre {
    z_xr: Vec<f64>,
    chol_schur: Vec<f64>,
}

impl Drop for CoupledSchurPre {
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.z_xr);
        if !buf.is_empty() {
            par::recycle_f64(buf);
        }
    }
}

#[inline]
fn wants_coupled_schur_pre(st: &Structure, pre: &Precond, k: usize) -> bool {
    k > 0
        && k <= COUPLED_SCHUR_MAX_K
        && st.m > 0
        && (pre.joint.is_some()
            || pre.coupled.is_some()
            || pre.eisenstat.is_some()
            || pre.large.iter().any(|bp| !matches!(bp, BlockPrecond::Jacobi))
            || (st.m_small == st.m && pre.small.is_some()))
}

#[inline(always)]
fn coupled_schur_gram_chunk_inner(s_xr: &[f64], z_xr: &[f64], k: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    if k == 1 {
        let mut s = 0.0f64;
        for (&sx, &zx) in s_xr[range.clone()].iter().zip(&z_xr[range]) {
            s += sx * zx;
        }
        acc[0] += s;
        return;
    }
    for (sx_row, zx_row) in s_xr[range.start * k..range.end * k]
        .chunks_exact(k)
        .zip(z_xr[range.start * k..range.end * k].chunks_exact(k))
    {
        for a in 0..k {
            let sxa = sx_row[a];
            for b in 0..k {
                acc[a * k + b] += sxa * zx_row[b];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn coupled_schur_gram_chunk_avx2(s_xr: &[f64], z_xr: &[f64], k: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    coupled_schur_gram_chunk_inner(s_xr, z_xr, k, range, acc);
}

#[inline(always)]
fn coupled_schur_dot_chunk_inner(z_xr: &[f64], rr: &[f64], k: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    if k == 1 {
        let mut s = 0.0f64;
        for (&z, &r) in z_xr[range.clone()].iter().zip(&rr[range]) {
            s += z * r;
        }
        acc[0] += s;
        return;
    }
    let mut loc = [0.0f64; COUPLED_SCHUR_MAX_K];
    for (z_row, &rv) in z_xr[range.start * k..range.end * k].chunks_exact(k).zip(&rr[range]) {
        for j in 0..k {
            loc[j] += z_row[j] * rv;
        }
    }
    for j in 0..k {
        acc[j] += loc[j];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn coupled_schur_dot_chunk_avx2(z_xr: &[f64], rr: &[f64], k: usize, range: std::ops::Range<usize>, acc: &mut [f64]) {
    coupled_schur_dot_chunk_inner(z_xr, rr, k, range, acc);
}

#[inline(always)]
fn coupled_schur_sub_chunk_inner(zr: &mut [f64], z_xr: &[f64], zx: &[f64], k: usize) {
    if k == 1 {
        let zx0 = zx[0];
        for (dst, &z) in zr.iter_mut().zip(z_xr) {
            *dst -= z * zx0;
        }
        return;
    }
    for (dst, z_row) in zr.iter_mut().zip(z_xr.chunks_exact(k)) {
        let mut dot = 0.0f64;
        for j in 0..k {
            dot += z_row[j] * zx[j];
        }
        *dst -= dot;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn coupled_schur_sub_chunk_avx2(zr: &mut [f64], z_xr: &[f64], zx: &[f64], k: usize) {
    coupled_schur_sub_chunk_inner(zr, z_xr, zx, k);
}

#[allow(clippy::too_many_arguments)]
fn build_coupled_schur_pre(
    st: &Structure,
    pre: &Precond,
    s_xr: &[f64],
    s_xx: &[f64],
    chol_xx: &[f64],
    k: usize,
    exact_m_rr: bool,
    pool: &Pool,
) -> Result<Option<CoupledSchurPre>, RfError> {
    if !wants_coupled_schur_pre(st, pre, k) {
        return Ok(None);
    }
    let m = st.m;
    let mut z_xr = par::alloc_par(m * k, 0.0, pool)?;
    pre.apply(st, s_xr, &mut z_xr, k, pool);
    let b_xx = sum_chunks(pool, m, CHUNK, k * k, |range, acc| {
        #[cfg(target_arch = "x86_64")]
        if par::has_avx2_fma() {
            // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
            unsafe { coupled_schur_gram_chunk_avx2(s_xr, &z_xr, k, range, acc) };
            return;
        }
        coupled_schur_gram_chunk_inner(s_xr, &z_xr, k, range, acc);
    });
    let mut c_xx = vec![0.0f64; k * k];
    for a in 0..k {
        for b in a..k {
            let sym_b = 0.5 * (b_xx[a * k + b] + b_xx[b * k + a]);
            let v = s_xx[a * k + b] - sym_b;
            c_xx[a * k + b] = v;
            c_xx[b * k + a] = v;
        }
    }
    let mut chol_schur = vec![0.0f64; k * k];
    if !dense_chol_factor(&c_xx, k, &mut chol_schur) {
        par::recycle_f64(z_xr);
        return Ok(None);
    }
    if !exact_m_rr {
        let ok = (0..k).all(|j| {
            let cs = chol_schur[j * k + j];
            let cx = chol_xx[j * k + j];
            cs.is_finite() && cs * cs >= 1e-4 * cx * cx
        });
        if !ok {
            par::recycle_f64(z_xr);
            return Ok(None);
        }
    }
    Ok(Some(CoupledSchurPre { z_xr, chol_schur }))
}

/// Completes the Block-LDU Schur preconditioner application assuming `zr` already holds `M_rr * rr`.
fn coupled_schur_apply(sp: &CoupledSchurPre, k: usize, rx: &[f64], rr: &[f64], zx: &mut [f64], zr: &mut [f64], pool: &Pool) {
    debug_assert!(k > 0 && k <= COUPLED_SCHUR_MAX_K);
    let m = rr.len();
    let vx = sum_chunks(pool, m, CHUNK, k, |range, acc| {
        #[cfg(target_arch = "x86_64")]
        if par::has_avx2_fma() {
            // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
            unsafe { coupled_schur_dot_chunk_avx2(&sp.z_xr, rr, k, range, acc) };
            return;
        }
        coupled_schur_dot_chunk_inner(&sp.z_xr, rr, k, range, acc);
    });
    let mut ux = [0.0f64; COUPLED_SCHUR_MAX_K];
    for j in 0..k {
        ux[j] = rx[j] - vx[j];
    }
    dense_chol_solve(&sp.chol_schur, k, &ux[..k], zx);
    let sub = |(zrc, zxc): (&mut [f64], &[f64])| {
        #[cfg(target_arch = "x86_64")]
        if par::has_avx2_fma() {
            // SAFETY: `par::has_avx2_fma()` verified AVX2 and FMA support.
            unsafe { coupled_schur_sub_chunk_avx2(zrc, zxc, zx, k) };
            return;
        }
        coupled_schur_sub_chunk_inner(zrc, zxc, zx, k);
    };
    if m <= CHUNK || pool.threads() <= 1 {
        sub((zr, &sp.z_xr));
    } else {
        pool.install(|| zr.par_chunks_mut(CHUNK).zip(sp.z_xr.par_chunks(CHUNK * k)).for_each(sub));
    }
}

struct CoupledSystem<'a> {
    inner: System<'a>,
    k: usize,
    s_xr: &'a [f64],
    s_xx: &'a [f64],
    chol_xx: &'a [f64],
    schur_pre: Option<CoupledSchurPre>,
}

impl CoupledSystem<'_> {
    fn refresh_schur_pre(&mut self, pool: &Pool) -> Result<(), RfError> {
        self.schur_pre = None;
        let exact_m_rr = self.inner.exact();
        self.schur_pre = build_coupled_schur_pre(
            self.inner.ops.st,
            self.inner.pre,
            self.s_xr,
            self.s_xx,
            self.chol_xx,
            self.k,
            exact_m_rr,
            pool,
        )?;
        Ok(())
    }
}

impl CgSystem for CoupledSystem<'_> {
    fn matvec(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<(), RfError> {
        let k = self.k;
        let (px, pr) = p.split_at(k);
        let (qx, qr) = q.split_at_mut(k);
        self.inner.matvec(pr, qr, pool)?;
        if k > 0 {
            let tx = coupled_sxr_matvec(qr, pr, self.s_xr, px, k, pool);
            for a in 0..k {
                let mut s = tx[a];
                for b in 0..k {
                    s += self.s_xx[a * k + b] * px[b];
                }
                qx[a] = s;
            }
        }
        Ok(())
    }

    fn matvec_and_dot(&mut self, p: &[f64], q: &mut [f64], pool: &Pool) -> Result<Option<Vec<f64>>, RfError> {
        let k = self.k;
        if k == 0 {
            return self.inner.matvec_and_dot(p, q, pool);
        }
        let (px, pr) = p.split_at(k);
        let (qx, qr) = q.split_at_mut(k);
        self.inner.matvec(pr, qr, pool)?;
        let (tx, pq_r) = coupled_sxr_matvec_and_dot(qr, pr, self.s_xr, px, k, pool);
        let mut pq_x = 0.0f64;
        for a in 0..k {
            let mut s = tx[a];
            for b in 0..k {
                s += self.s_xx[a * k + b] * px[b];
            }
            qx[a] = s;
            pq_x += px[a] * s;
        }
        Ok(Some(vec![pq_x + pq_r]))
    }

    fn precond(&mut self, r: &[f64], z: &mut [f64], pool: &Pool) {
        let k = self.k;
        let (rx, rr) = r.split_at(k);
        let (zx, zr) = z.split_at_mut(k);
        self.inner.precond(rr, zr, pool);
        if let Some(sp) = &self.schur_pre {
            coupled_schur_apply(sp, k, rx, rr, zx, zr, pool);
        } else {
            dense_chol_solve(self.chol_xx, k, rx, zx);
        }
    }

    fn precond_and_dot(&mut self, r: &[f64], z: &mut [f64], pool: &Pool) -> Option<Vec<f64>> {
        if self.schur_pre.is_some() {
            return None;
        }
        let k = self.k;
        let (rx, rr) = r.split_at(k);
        let (zx, zr) = z.split_at_mut(k);
        let mut d = self.inner.precond_and_dot(rr, zr, pool)?;
        dense_chol_solve(self.chol_xx, k, rx, zx);
        let mut dx = 0.0;
        for j in 0..k {
            dx += rx[j] * zx[j];
        }
        d[0] += dx;
        Some(d)
    }

    fn update_xr_precond_dots(
        &mut self,
        x: &mut [f64],
        r: &mut [f64],
        z: &mut [f64],
        p: &[f64],
        q: &[f64],
        rhs: &[f64],
        gamma: &[f64],
        pool: &Pool,
    ) -> Option<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        if self.schur_pre.is_some() {
            return None;
        }
        let k = self.k;
        let (xx, xr_v) = x.split_at_mut(k);
        let (rx, rr) = r.split_at_mut(k);
        let (zx, zr) = z.split_at_mut(k);
        let (px, pr) = p.split_at(k);
        let (qx, qr) = q.split_at(k);
        let (bx, br) = rhs.split_at(k);
        let (mut xb, mut xr, mut rho_new) = self.inner.update_xr_precond_dots(xr_v, rr, zr, pr, qr, br, gamma, pool)?;
        if k > 0 {
            let g0 = gamma[0];
            let (mut xb_x, mut xr_x) = (0.0f64, 0.0f64);
            for j in 0..k {
                let xv = xx[j] + g0 * px[j];
                let rv = rx[j] - g0 * qx[j];
                xx[j] = xv;
                rx[j] = rv;
                xb_x += xv * bx[j];
                xr_x += xv * rv;
            }
            xb[0] += xb_x;
            xr[0] += xr_x;
            dense_chol_solve(self.chol_xx, k, rx, zx);
            let mut dx = 0.0f64;
            for j in 0..k {
                dx += rx[j] * zx[j];
            }
            rho_new[0] += dx;
        }
        Some((xb, xr, rho_new))
    }

    fn exact(&self) -> bool {
        // Exact when M_rr = S_rr^+ and either k == 0 or the Block-LDU Schur preconditioner
        // matches the off-diagonal S_xr coupling exactly.
        self.inner.exact() && (self.k == 0 || self.schur_pre.is_some())
    }

    fn can_escalate(&self) -> bool {
        self.inner.can_escalate()
    }

    fn escalate(&mut self, pool: &Pool, ctx: &Ctx) -> Result<bool, RfError> {
        let changed = self.inner.escalate(pool, ctx)?;
        if changed {
            self.refresh_schur_pre(pool)?;
        }
        Ok(changed)
    }

    fn probe(&mut self, p: &cg::Probe, pool: &Pool, ctx: &Ctx) -> Result<Option<bool>, RfError> {
        let res = self.inner.probe(p, pool, ctx)?;
        if res == Some(true) {
            self.refresh_schur_pre(pool)?;
        }
        Ok(res)
    }

    fn run_fast_wave(
        &mut self,
        ws: &mut cg::FastWaveState<'_>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<cg::FastWaveResult>, RfError> {
        if self.k == 0 {
            return self.inner.run_fast_wave(ws, pool, ctx);
        }
        let st = self.inner.ops.st;
        if self.schur_pre.is_some()
            || self.inner.w != 1
            || pool.threads() <= 1
            || st.nb != 2
            || (self.inner.large_fresh && (st.m_small == 0 || self.inner.small_fresh) && self.inner.pre.explicit_op.is_some())
            || self.inner.pre.joint.is_some()
            || self.inner.pre.coupled.is_some()
            || self.inner.pre.eisenstat.is_some()
            || self.inner.pre.large.iter().any(|bp| !matches!(bp, BlockPrecond::Jacobi))
        {
            return Ok(None);
        }
        if let Some(d) = &self.inner.pre.small {
            if st.m_small == 0 || st.m_small >= st.m || st.m_small > 256 || d.keep().len() >= 1024 {
                return Ok(None);
            }
        }
        let wants_fast = self.wants_fast_early_probe();
        let wants_multi = self.wants_multi_early_probe();
        let can_esc = self.can_escalate();
        let params = crate::operator::CoupledWaveParams {
            k: self.k,
            s_xr: self.s_xr,
            s_xx: self.s_xx,
            chol_xx: self.chol_xx,
        };
        self.inner.ops.run_nb2_jacobi_wave(
            &self.inner.pre.inv_diag,
            self.inner.pre.small.as_ref(),
            Some(&params),
            1,
            self.inner.scratch,
            ws,
            wants_fast,
            wants_multi,
            can_esc,
            false,
            pool,
            ctx,
        )
    }
}

impl FeSolver {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn coupled_step_update(
        &self,
        b1: &[f64],
        d_beta: &[f64],
        d_gamma_r: &[f64],
        d_gamma_1: &mut [f64],
        fit_valid: bool,
        step: f64,
        compute_dg1: bool,
        x_rows: &[f64],
        k: usize,
        y: &[f64],
        tw: Option<&[f64]>,
        off: Option<&[f64]>,
        lny: &[f64],
        sep: Option<&[bool]>,
        eta_prev: &[f64],
        eta_out: &mut [f64],
        mu_out: &mut [f64],
        w_out: Option<&mut [f64]>,
        pool: &Pool,
    ) -> CoupledStepOut {
        Ops { st: &self.st, ws: &self.ws }.coupled_step_update(
            b1,
            d_beta,
            d_gamma_r,
            d_gamma_1,
            fit_valid,
            step,
            compute_dg1,
            x_rows,
            k,
            y,
            tw,
            off,
            lny,
            sep,
            eta_prev,
            eta_out,
            mu_out,
            w_out,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(crate) fn coupled_step_and_next_rhs(
        &mut self,
        b1: &[f64],
        d_beta: &[f64],
        d_gamma_r: &[f64],
        d_gamma_1: &mut [f64],
        fit_valid: bool,
        x_rows: &[f64],
        k: usize,
        y: &[f64],
        off: Option<&[f64]>,
        lny: &[f64],
        sep: Option<&[bool]>,
        eta_prev: &[f64],
        eta_out: &mut [f64],
        mu_out: &mut [f64],
        pool: &Pool,
    ) -> Result<(CoupledStepOut, Option<(PreparedWeights, CoupledRhs)>), RfError> {
        let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
        let fast_exact_band = self.has_fast_exact_band_ready();
        let want_l1 = (self.escalated && !fast_exact_band) || self.pre.joint.is_some();
        let want_wsq = !fast_exact_band;
        let mut out = Ops { st: &self.st, ws: &self.ws }.coupled_step_and_next_rhs(
            &mut self.scratch,
            b1,
            d_beta,
            d_gamma_r,
            d_gamma_1,
            fit_valid,
            x_rows,
            k,
            y,
            off,
            lny,
            sep,
            eta_prev,
            eta_out,
            mu_out,
            want_ratio,
            want_l1,
            want_wsq,
            pool,
        )?;
        if let Some((ref mut pw, _)) = out.1 {
            pw.wsq_omitted = !want_wsq;
        }
        Ok(out)
    }

    /// Commits [`PreparedWeights`] built on the previous unit Newton step and returns the
    /// displaced row-weight buffer so the caller can recycle it.
    pub(crate) fn commit_prepared_weights(&mut self, mut pw: PreparedWeights, ctx: &Ctx) -> Option<Vec<f64>> {
        let mut t = Instant::now();
        if let Some((ratio, l1)) = pw.drift {
            self.record_drift(ratio, l1);
        }
        self.wsq_omitted_for_exact = pw.wsq_omitted;
        let prev = self.ws.set_w_rows(std::mem::take(&mut pw.w_rows));
        let old_n1 = std::mem::replace(&mut self.ws.n1, pw.n1);
        let old_inv_n1 = std::mem::replace(&mut self.ws.inv_n1, pw.inv_n1);
        let old_nr = std::mem::replace(&mut self.ws.nr, pw.nr);
        let old_diag = std::mem::replace(&mut self.ws.diag, pw.diag);
        crate::par::recycle_f64(old_n1);
        crate::par::recycle_f64(old_inv_n1);
        crate::par::recycle_f64(old_nr);
        crate::par::recycle_f64(old_diag);
        self.ws.redundant = pw.redundant;
        self.ws.sw = pw.sw;
        self.ws.small_s = pw.small_s;
        self.ws_ready = true;
        log_phase(ctx, &mut t, "set_weights");
        self.mark_weights_changed();
        prev
    }

    /// Fused weight validation, `WeightState` refresh, and [`FeSolver::coupled_rhs`] when cells
    /// are 1-to-1 with rows and accumulators fit in cache; else falls back to two-pass helpers.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_weights_and_coupled_rhs(
        &mut self,
        w: Vec<f64>,
        y: &[f64],
        mu: Option<&[f64]>,
        tw: Option<&[f64]>,
        eta: &[f64],
        off: Option<&[f64]>,
        fit_valid: bool,
        x_rows: &[f64],
        k: usize,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(Option<Vec<f64>>, CoupledRhs), RfError> {
        if w.len() != self.st.n {
            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
        }
        ctx.check()?;
        let mut t = Instant::now();
        if self.st.cell_obs_off.is_none()
            && self.st.nb > 0
            && 2 * self.st.m * 8 <= self.st.acc_bytes_max
            && (1 + k) * self.st.m * 8 <= self.st.acc_bytes_max
        {
            let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
            let want_l1 = self.escalated || self.pre.joint.is_some();
            let prev = self.ws.w_rows.take();
            match crate::operator::refresh_weights_and_coupled_rhs(
                &self.st,
                &mut self.ws,
                &mut self.scratch,
                w,
                prev.as_deref(),
                want_ratio,
                want_l1,
                y,
                mu,
                tw,
                eta,
                off,
                fit_valid,
                x_rows,
                k,
                pool,
            ) {
                Ok((drift, crhs)) => {
                    if let Some((ratio, l1)) = drift {
                        self.record_drift(ratio, l1);
                    }
                    self.wsq_omitted_for_exact = false;
                    self.ws_ready = true;
                    log_phase(ctx, &mut t, "set_weights");
                    self.mark_weights_changed();
                    return Ok((prev, crhs));
                }
                Err(e) => {
                    self.ws.w_rows = prev;
                    return Err(e);
                }
            }
        }
        let prev = self.set_weights_owned(w, pool, ctx)?;
        let ops = Ops { st: &self.st, ws: &self.ws };
        let mu_ref = mu.unwrap_or_else(|| ops.ws.w_rows.as_deref().expect("weights set"));
        let crhs = ops.coupled_rhs(y, mu_ref, tw, eta, off, fit_valid, x_rows, k, &mut self.scratch, pool)?;
        Ok((prev, crhs))
    }

    /// Zero-copy weight replacement transferring ownership of `w` into `FeSolver` and returning
    /// the previous weight buffer so callers (such as [`crate::glm::newton`]) can recycle it.
    pub(crate) fn set_weights_owned(&mut self, w: Vec<f64>, pool: &Pool, ctx: &Ctx) -> Result<Option<Vec<f64>>, RfError> {
        if w.len() != self.st.n {
            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
        }
        ctx.check()?;
        let mut t = Instant::now();
        let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
        let want_l1 = self.escalated || self.pre.joint.is_some();
        if let Some((ratio, l1)) = validate_weights(&w, self.ws.w_rows.as_deref(), want_ratio, want_l1, pool)? {
            self.record_drift(ratio, l1);
        }
        let prev = self.ws.w_rows.take();
        refresh_weights(&self.st, &mut self.ws, Some(w), pool)?;
        self.wsq_omitted_for_exact = false;
        self.ws_ready = true;
        log_phase(ctx, &mut t, "set_weights");
        self.mark_weights_changed();
        Ok(prev)
    }

    fn mark_weights_changed(&mut self) {
        self.n_weight_updates += 1;
        self.joint.agg = None;
        self.joint.upper_cache = None;
        self.basic_fresh = false;
        self.small_fresh = false;
        if self.escalated || self.pre.joint.is_some() {
            self.large_fresh = false;
        }
    }

    fn ensure_ws_ready(&mut self, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        if !self.ws_ready {
            let mut t = Instant::now();
            refresh_weights(&self.st, &mut self.ws, None, pool)?;
            log_phase(ctx, &mut t, "weights/diag");
            self.ws_ready = true;
        }
        Ok(())
    }

    fn prepare_precond(&mut self, r_cost: usize, tol: f64, pool: &Pool, ctx: &Ctx) -> Result<(bool, bool), RfError> {
        self.ensure_ws_ready(pool, ctx)?;
        let mut joint_now = false;
        if self.need_refactor || self.stale_refresh_pays(r_cost, tol, ctx) {
            if self.pre.joint.is_none() {
                self.refresh_small(r_cost, ctx);
                if self.pre.small.is_none() && self.st.m_small > 0 {
                    self.ensure_basic(false, pool)?;
                }
            }
            self.refresh_large(pool, ctx)?;
            self.need_refactor = false;
        } else if self.pre.joint.is_some() && !self.large_fresh {
            let (mv, sol) = (matvec_cost(&self.st, r_cost), joint_solve_cost(&self.joint.stats, r_cost));
            let fresh = joint_refresh_cost(&self.st, &self.joint.stats) + 2.0 * (mv + sol);
            let stale_loss = self.joint.stale_iters.is_some_and(|prev| (prev as f64) * (mv + sol) >= fresh);
            if self.joint_l1_drift > 0.5 || stale_loss {
                if ctx.verbose >= 2 {
                    ctx.log(&format!(
                        "fixreg: stale joint factor upfront refresh (l1_drift={:.3}, stale_iters={:?})",
                        self.joint_l1_drift, self.joint.stale_iters
                    ));
                }
                self.refresh_joint(pool, ctx)?;
            }
        }
        // `Always`: build before the first iteration. `Auto` decides at the PCG probes, where the
        // observed contraction projects the remaining iterations (an up-front attempt would pay
        // the aggregation pass even on designs that converge in a few iterations).
        if self.st.m > 0 && self.cfg.joint == JointPolicy::Always && self.joint_allowed() {
            let ops = Ops { st: &self.st, ws: &self.ws };
            if let Some(j) = build_joint(&ops, &self.cfg, &mut self.joint, f64::INFINITY, r_cost, "k=0", pool, ctx)? {
                self.pre.joint = Some(j);
                self.large_fresh = true;
                self.joint_drift = 1.0;
                self.joint_l1_drift = 0.0;
                joint_now = true;
            }
        }
        if self.pre.joint.is_none() {
            self.refresh_small(r_cost, ctx);
        }
        let defer = self.pre.joint.is_none() && self.defer_small(r_cost);
        if self.pre.joint.is_none() {
            self.ensure_basic(defer, pool)?;
        }
        if defer && ctx.verbose >= 2 {
            ctx.log(&format!(
                "fixreg: small block deferred: factor est {:.4}s vs pcg iteration est {:.5}s",
                small_build_cost(&self.st, &self.ws, self.small_work),
                jacobi_iter_cost(&self.st, r_cost)
            ));
        }
        if joint_now {
            self.pre.large.iter_mut().for_each(|bp| *bp = BlockPrecond::Jacobi);
            self.pre.coupled = None;
            self.pre.explicit_op = None;
            self.pre.eisenstat = None;
            self.joint.stale_iters = None;
            self.large_stale_iters = None;
        }
        Ok((joint_now, defer))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_pcg_state(
        &mut self,
        iterations: usize,
        joint_built: bool,
        joint_refreshed: bool,
        escalated_large: bool,
        small_built: bool,
        sys_can_escalate: bool,
        can_escalate: bool,
        sys_large_fresh: bool,
        small_fresh: bool,
        joint_now: &mut bool,
    ) -> bool {
        self.last_iters = Some(iterations);
        self.small_upfront |= small_built;
        if small_built {
            self.small_fresh = true;
            self.small_drift = 1.0;
            self.small_work = self.pre.small.as_ref().map(Dense::work);
        } else if self.pre.joint.is_none() && self.pre.small.is_some() {
            // Iteration counts with the small factor, for the stale-factor decision (solves
            // that built it at a probe also ran Jacobi iterations and are not recorded).
            if small_fresh {
                self.small_iters.fresh = Some(iterations);
            } else {
                self.small_iters.record_stale(iterations);
            }
        }
        if joint_built {
            *joint_now = true;
            self.large_fresh = true;
            self.joint_drift = 1.0;
            self.joint_l1_drift = 0.0;
        } else if joint_refreshed {
            self.large_fresh = sys_large_fresh;
            self.joint_drift = 1.0;
            self.joint_l1_drift = 0.0;
            if self.pre.joint.is_none() {
                self.escalated = false;
            }
            self.joint.stale_iters = None;
        } else if escalated_large || (!sys_can_escalate && can_escalate) {
            self.escalated = true;
            self.large_fresh = true;
            self.large_l1_drift = 0.0;
            self.base_iters = None;
            self.large_stale_iters = None;
        }
        let escalated_now = escalated_large || *joint_now;
        if *joint_now {
            // The joint factor replaces the block preconditioners: free their factors.
            self.pre.large.iter_mut().for_each(|bp| *bp = BlockPrecond::Jacobi);
            self.pre.coupled = None;
            self.pre.explicit_op = None;
            self.pre.eisenstat = None;
            self.joint.stale_iters = None;
            self.large_stale_iters = None;
        } else if self.pre.joint.is_some() {
            if !self.large_fresh {
                self.joint.stale_iters = Some(iterations);
            }
        } else if self.escalated {
            if !self.large_fresh {
                self.large_stale_iters = Some(iterations);
            }
            match self.base_iters {
                None => self.base_iters = Some(iterations),
                Some(base) if !self.large_fresh && iterations > 30.max(2 * base) => self.need_refactor = true,
                Some(_) => {}
            }
        }
        escalated_now
    }

    fn finish_schur_from_ym(
        m: usize,
        k: usize,
        crhs: &CoupledRhs,
        y_m: &[f64],
        want_x_fe: bool,
        pool: &Pool,
    ) -> Result<Option<(Vec<f64>, Vec<f64>, Option<Vec<f64>>)>, RfError> {
        let r = 1 + k;
        let acc_len = k + k * k;
        let red_chunk = |(sxc, ymc): (&[f64], &[f64])| -> Vec<f64> {
            let mut acc = vec![0.0f64; acc_len];
            let (tx0, txy) = acc.split_at_mut(k);
            for (sx_row, ym_row) in sxc.chunks_exact(k).zip(ymc.chunks_exact(r)) {
                let y0 = ym_row[0];
                let ycols = &ym_row[1..];
                for a in 0..k {
                    let sxa = sx_row[a];
                    tx0[a] += sxa * y0;
                    for b in a..k {
                        txy[a * k + b] += sxa * ycols[b];
                    }
                }
            }
            acc
        };
        let mut tot = vec![0.0f64; acc_len];
        if m <= CHUNK || pool.threads() <= 1 {
            for (sxc, ymc) in crhs.s_xr.chunks(CHUNK * k).zip(y_m.chunks(CHUNK * r)) {
                let p = red_chunk((sxc, ymc));
                for (d, &s) in tot.iter_mut().zip(&p) {
                    *d += s;
                }
            }
        } else {
            let parts: Vec<Vec<f64>> = pool.install(|| crhs.s_xr.par_chunks(CHUNK * k).zip(y_m.par_chunks(CHUNK * r)).map(red_chunk).collect());
            for p in parts {
                for (d, &s) in tot.iter_mut().zip(&p) {
                    *d += s;
                }
            }
        }
        let (tx0, txy) = tot.split_at(k);
        let mut rhs_beta = vec![0.0; k];
        let mut schur = vec![0.0; k * k];
        for a in 0..k {
            rhs_beta[a] = crhs.g_x[a] - tx0[a];
            for b in a..k {
                let v = crhs.s_xx[a * k + b] - txy[a * k + b];
                schur[a * k + b] = v;
                schur[b * k + a] = v;
            }
        }
        let mut l = vec![0.0; k * k];
        if !dense_chol_factor(&schur, k, &mut l) {
            return Ok(None);
        }
        let mut d_beta = vec![0.0; k];
        dense_chol_solve(&l, k, &rhs_beta, &mut d_beta);

        let mut dgr_u = par::take_f64_uninit(m)?;
        let fill_dgr = |(dst, ymc): (&mut [std::mem::MaybeUninit<f64>], &[f64])| {
            if k == 1 {
                let b0 = d_beta[0];
                for (d, ym_row) in dst.iter_mut().zip(ymc.chunks_exact(2)) {
                    d.write(ym_row[0] - ym_row[1] * b0);
                }
            } else {
                for (d, ym_row) in dst.iter_mut().zip(ymc.chunks_exact(r)) {
                    let mut v = ym_row[0];
                    for j in 0..k {
                        v -= ym_row[1 + j] * d_beta[j];
                    }
                    d.write(v);
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            fill_dgr((&mut dgr_u, y_m));
        } else {
            pool.install(|| dgr_u.par_chunks_mut(CHUNK).zip(y_m.par_chunks(CHUNK * r)).for_each(fill_dgr));
        }
        // SAFETY: every element of `0..m` was written above.
        let d_gamma_r = unsafe { par::assume_init(dgr_u) };

        let x_fe = if want_x_fe && k > 0 {
            let mut x_u = par::take_f64_uninit(m * k)?;
            let fill_x = |(dst, ymc): (&mut [std::mem::MaybeUninit<f64>], &[f64])| {
                if k == 1 {
                    for (d, ym_row) in dst.iter_mut().zip(ymc.chunks_exact(2)) {
                        d.write(ym_row[1]);
                    }
                } else {
                    for (d_row, ym_row) in dst.chunks_exact_mut(k).zip(ymc.chunks_exact(r)) {
                        for (d, &s) in d_row.iter_mut().zip(&ym_row[1..]) {
                            d.write(s);
                        }
                    }
                }
            };
            if m <= CHUNK || pool.threads() <= 1 {
                fill_x((&mut x_u, y_m));
            } else {
                pool.install(|| x_u.par_chunks_mut(CHUNK * k).zip(y_m.par_chunks(CHUNK * r)).for_each(fill_x));
            }
            // SAFETY: every element of `0..m*k` was written above.
            Some(unsafe { par::assume_init(x_u) })
        } else {
            None
        };
        Ok(Some((d_beta, d_gamma_r, x_fe)))
    }

    fn pack_schur_rhs(m: usize, k: usize, crhs: &CoupledRhs, pool: &Pool) -> Result<Vec<f64>, RfError> {
        let r = 1 + k;
        let mut rhs_m_u = par::take_f64_uninit(m * r)?;
        let pack = |(rm, (gr, sxr)): (&mut [std::mem::MaybeUninit<f64>], (&[f64], &[f64]))| {
            for (dst, (&g, sx)) in rm.chunks_exact_mut(r).zip(gr.iter().zip(sxr.chunks_exact(k))) {
                dst[0].write(g);
                for (d, &s) in dst[1..].iter_mut().zip(sx) {
                    d.write(s);
                }
            }
        };
        if m <= CHUNK || pool.threads() <= 1 {
            pack((&mut rhs_m_u, (&crhs.g_r, &crhs.s_xr)));
        } else {
            pool.install(|| {
                rhs_m_u
                    .par_chunks_mut(CHUNK * r)
                    .zip(crhs.g_r.par_chunks(CHUNK).zip(crhs.s_xr.par_chunks(CHUNK * k)))
                    .for_each(pack);
            });
        }
        // SAFETY: every element of `0..m*r` was written above.
        Ok(unsafe { par::assume_init(rhs_m_u) })
    }

    /// Whether a narrow-bandwidth exact `BandChol` (+ Woodbury) factor is ready so Newton coupled
    /// steps refresh directly into exact Schur without running PCG (thus `wsq` is unneeded).
    pub(crate) fn has_fast_exact_band_ready(&self) -> bool {
        self.escalated
            && self.pre.joint.is_none()
            && (self.st.nb == 1
                || ((self.st.m_small == 0 || self.small_fresh || self.st.m_small <= 64)
                    && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. }))))
            && matches!(
                self.pre.large.first(),
                Some(BlockPrecond::BandChol { f, .. }) if f.raw_bw() <= 16 && 8 * f.len_val() <= 16_000_000
            )
    }

    /// Whether an exact factor (joint, dense small, or BandChol/SparseChol + Woodbury) is already built
    /// so `solve_coupled_step` will take the 1-shot exact Schur path and does not benefit from warm-starting `x_fe`.
    pub(crate) fn has_exact_coupled_ready(&self) -> bool {
        self.pre.joint.is_some()
            || (self.st.m > 0 && self.st.m_small == self.st.m && self.pre.small.is_some())
            || (self.st.nb == 1
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })))
            || (matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. }))
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })))
    }

    /// Solves the coupled Poisson Newton system `[S_xx, S_xr'; S_xr, S_rr] [d_beta; d_gamma_r] = [g_x; g_r]`.
    /// When `want_x_fe` is true and `k in 1..=12`, solves `[g_r, S_xr]` jointly by Schur complement
    /// and returns `x_fe = S_rr^+ S_xr` (`m x k`) so post-Newton finalization needs zero PCG iterations.
    /// `col0_tol_mult >= 1.0` relaxes only the score column (`g_r`) relative to `schur_tol` while keeping
    /// `S_xr` at `schur_tol`.
    /// Returns `Ok(None)` when collinearity (`dense_chol_factor` failure) or CG non-convergence
    /// requires falling back to IRLS.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_coupled_step(
        &mut self,
        crhs: &CoupledRhs,
        k: usize,
        tol: f64,
        maxiter: usize,
        want_x_fe: bool,
        col0_tol_mult: f64,
        x_fe_warm: Option<&[f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<CoupledStepSol>, RfError> {
        ctx.check()?;
        let m = self.st.m;
        if m == 0 {
            if k == 0 {
                return Ok(Some(CoupledStepSol { d_beta: Vec::new(), d_gamma_r: Vec::new(), iterations: 1, exact: true, x_fe: None }));
            }
            let mut l = vec![0.0; k * k];
            if !dense_chol_factor(&crhs.s_xx, k, &mut l) {
                return Ok(None);
            }
            let mut d_beta = vec![0.0; k];
            dense_chol_solve(&l, k, &crhs.g_x, &mut d_beta);
            return Ok(Some(CoupledStepSol { d_beta, d_gamma_r: Vec::new(), iterations: 1, exact: true, x_fe: None }));
        }

        let r_est = if want_x_fe { 1 + k } else { 1 };
        let (mut joint_now, defer) = self.prepare_precond(r_est, tol, pool, ctx)?;
        // When a combinatorial separation certificate bypassed ReLU on a banded `contig10` graph
        // (e.g. `fx_difficult`), Newton Iter 1 would otherwise run un-escalated PCG before escalating
        // to `band-chol`. Eagerly build `BandBorderChol + Woodbury` once up front so Iter 1 enters
        // the 1-shot exact Schur path directly.
        if !self.escalated
            && self.pre.joint.is_none()
            && self.cfg.sparse_chol
            && self.pre.large.len() == 1
            && self.st.m_small <= 64
            && matches!(self.pre.large[0], BlockPrecond::Jacobi)
            && self.st.seg_contig10_bits(pool).is_some()
        {
            let ops = Ops { st: &self.st, ws: &self.ws };
            if self.pre.small.is_none() && self.st.m_small > 0 {
                self.pre.small = Some(small_factor(&ops, pool)?);
                self.small_fresh = true;
            }
            let ns = self.st.blocks.len() - self.pre.large.len();
            let blk = &self.st.blocks[ns];
            let small_keep: Vec<u32> = match &self.pre.small {
                Some(d) => d.keep().to_vec(),
                None => (0..self.st.m_small).filter(|&j| !self.ws.redundant[j]).map(|j| j as u32).collect(),
            };
            let large_keep_local = kept_levels(&ops, ns);
            let t_esc = Instant::now();
            if let Some(mut raw) =
                ops.assemble_block1_band_raw(ns, &large_keep_local, &small_keep, None, self.cfg.max_block_nnz, pool)?
            {
                ctx.check()?;
                let nnz_total = 2 * raw.upper_nnz + raw.n as u64;
                if let Some(f) = crate::precond::band_chol::BandBorderChol::try_from_band_raw(&raw)? {
                    let rebuild = if 8 * f.len_val() <= 16_000_000 {
                        0.25 * C_ASM * raw.seg_work as f64 + 0.5 * C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                    } else {
                        C_ASM * raw.seg_work as f64 + C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                    };
                    if ctx.verbose >= 2 {
                        ctx.log(&format!(
                            "fixreg: eager escalate block {ns} (G={}): E={} nnz={nnz_total} -> band-chol (nb={}, border={}, bw={}, eff_bw={}, flops={:.3e}) in {:.4}s",
                            blk.g,
                            raw.seg_work,
                            f.nb(),
                            f.border(),
                            f.raw_bw(),
                            f.eff_bw(),
                            f.flops(),
                            t_esc.elapsed().as_secs_f64()
                        ));
                    }
                    self.pre.large[0] = BlockPrecond::BandChol { keep: large_keep_local, f: Box::new(f), rebuild };
                    let s_ls_raw = std::mem::take(&mut raw.s_ls);
                    let precomputed = if !small_keep.is_empty() && self.pre.small.is_some() {
                        Some((ops.extract_small_s(&small_keep, pool)?, s_ls_raw))
                    } else {
                        None
                    };
                    attach_block1_coupled_band(
                        &ops,
                        &mut self.pre,
                        &mut self.scratch,
                        raw,
                        r_est,
                        f64::INFINITY,
                        true,
                        false,
                        precomputed,
                        pool,
                        ctx,
                    )?;
                    self.escalated = true;
                    self.large_fresh = true;
                }
            }
        }
        let wsq_omitted = std::mem::replace(&mut self.wsq_omitted_for_exact, false);
        let m_rr_exact = (self.large_fresh && self.pre.joint.is_some())
            || (self.pre.joint.is_none() && self.st.m_small == m && self.pre.small.is_some() && self.small_fresh)
            || (self.st.nb == 1
                && self.large_fresh
                && matches!(self.pre.large.first(), Some(BlockPrecond::SparseChol { .. } | BlockPrecond::BandChol { .. })))
            || (self.large_fresh
                && (self.st.m_small == 0 || self.small_fresh)
                && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. })));

        if m_rr_exact {
            let r = 1 + k;
            let mut y_m = par::alloc_par(m * r, 0.0, pool)?;
            if k == 0 {
                self.pre.apply(&self.st, &crhs.g_r, &mut y_m, 1, pool);
                self.last_iters = Some(1);
                if self.pre.joint.is_none() && self.pre.small.is_some() && self.small_fresh {
                    self.small_iters.fresh = Some(1);
                }
                if ctx.verbose >= 2 {
                    ctx.log("fixreg: coupled exact Schur (k=0)");
                }
                return Ok(Some(CoupledStepSol { d_beta: Vec::new(), d_gamma_r: y_m, iterations: 1, exact: true, x_fe: None }));
            }

            let rhs_m = Self::pack_schur_rhs(m, k, crhs, pool)?;
            self.pre.apply(&self.st, &rhs_m, &mut y_m, r, pool);
            par::recycle_f64(rhs_m);

            let schur_out = Self::finish_schur_from_ym(m, k, crhs, &y_m, want_x_fe, pool)?;
            par::recycle_f64(y_m);
            let Some((d_beta, d_gamma_r, x_fe)) = schur_out else {
                return Ok(None);
            };
            self.last_iters = Some(1);
            if self.pre.joint.is_none() && self.pre.small.is_some() && self.small_fresh {
                self.small_iters.fresh = Some(1);
            }
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: coupled exact Schur (k={k})"));
            }
            return Ok(Some(CoupledStepSol { d_beta, d_gamma_r, iterations: 1, exact: true, x_fe }));
        }
        if wsq_omitted && crhs.ss0_score == 0.0 {
            return Ok(None);
        }

        if want_x_fe && k > 0 && k <= 12 {
            let r = 1 + k;
            let rhs_m = Self::pack_schur_rhs(m, k, crhs, pool)?;
            let mut y_m = par::alloc_par(m * r, 0.0, pool)?;
            if let Some(xw) = x_fe_warm {
                if xw.len() == m * k {
                    let copy_w = |(ymc, xwc): (&mut [f64], &[f64])| {
                        for (ym_row, x_row) in ymc.chunks_exact_mut(r).zip(xwc.chunks_exact(k)) {
                            ym_row[1..].copy_from_slice(x_row);
                        }
                    };
                    if m <= CHUNK || pool.threads() <= 1 {
                        copy_w((&mut y_m, xw));
                    } else {
                        pool.install(|| y_m.par_chunks_mut(CHUNK * r).zip(xw.par_chunks(CHUNK * k)).for_each(copy_w));
                    }
                }
            }
            let sw = self.ws.sw;
            let inv_n1 = &self.ws.inv_n1;
            let b1_ref = &crhs.b1;
            let stats = sum_chunks(pool, self.st.g1, CHUNK, 2 * k, |range, acc| {
                let (sum_w, sum_b1sq) = acc.split_at_mut(k);
                for s in range {
                    let inv = inv_n1[s];
                    let row = &b1_ref[s * r + 1..(s + 1) * r];
                    for j in 0..k {
                        let v = row[j];
                        sum_w[j] += v;
                        sum_b1sq[j] += v * v * inv;
                    }
                }
            });
            let (wsum, b1sq) = stats.split_at(k);
            let base_schur_tol = (1000.0 * tol).min(1e-6).max(tol);
            let schur_tol = if col0_tol_mult >= 500.0 && x_fe_warm.is_some() {
                (10_000.0 * tol).min(1e-5).max(base_schur_tol)
            } else if col0_tol_mult >= 500.0 {
                (4000.0 * tol).min(4e-6).max(base_schur_tol)
            } else {
                base_schur_tol
            };
            let eff_col0_mult = (col0_tol_mult * base_schur_tol / schur_tol).max(1.0);
            let mut ss1 = vec![0.0f64; r];
            let mut ss0 = vec![0.0f64; r];
            ss1[0] = -eff_col0_mult;
            ss0[0] = crhs.ss0_score;
            for j in 0..k {
                let s1 = crhs.s_xx[j * k + j].max(0.0);
                let wsq = s1 + b1sq[j];
                let s0 = wsq - wsum[j] * wsum[j] / sw;
                ss1[1 + j] = s1;
                ss0[1 + j] = if s0 > 1e-15 * wsq { s0 } else { 0.0 };
                if ss0[1 + j] == 0.0 {
                    for i in 0..m {
                        y_m[i * r + 1 + j] = 0.0;
                    }
                }
            }
            let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
            let small_fresh = self.small_fresh;
            let out_res = self.run_cg_pcg(&rhs_m, &mut y_m, r, &ss1, &ss0, schur_tol, maxiter, true, can_escalate, defer, false, pool, ctx);
            par::recycle_f64(rhs_m);
            let (out, joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh, _) = match out_res {
                Ok(v) => v,
                Err(RfError::Convergence(_)) => {
                    par::recycle_f64(y_m);
                    return Ok(None);
                }
                Err(e) => {
                    par::recycle_f64(y_m);
                    return Err(e);
                }
            };
            let iterations = out.iterations.max(1);
            let escalated_large = out.escalated && !small_built;
            let escalated_now = self.finish_pcg_state(
                iterations,
                joint_built,
                joint_refreshed,
                escalated_large,
                small_built,
                sys_can_escalate,
                can_escalate,
                sys_large_fresh,
                small_fresh,
                &mut joint_now,
            );
            if ctx.verbose >= 2 {
                ctx.log(&format!(
                    "fixreg: coupled schur pcg {} iterations (escalated: {}, joint: {})",
                    out.iterations,
                    escalated_now,
                    self.pre.joint.is_some()
                ));
            }
            let schur_out = Self::finish_schur_from_ym(m, k, crhs, &y_m, true, pool)?;
            par::recycle_f64(y_m);
            let Some((d_beta, d_gamma_r, x_fe)) = schur_out else {
                return Ok(None);
            };
            return Ok(Some(CoupledStepSol { d_beta, d_gamma_r, iterations, exact: out.exact, x_fe }));
        }

        let mut chol_xx = vec![0.0; k * k];
        if k > 0 && !dense_chol_factor(&crhs.s_xx, k, &mut chol_xx) {
            return Ok(None);
        }
        let mut rhs = par::alloc_par(k + m, 0.0, pool)?;
        if k > 0 {
            rhs[..k].copy_from_slice(&crhs.g_x);
        }
        if m <= CHUNK || pool.threads() <= 1 {
            rhs[k..].copy_from_slice(&crhs.g_r);
        } else {
            pool.install(|| rhs[k..].par_chunks_mut(CHUNK).zip(crhs.g_r.par_chunks(CHUNK)).for_each(|(d, s)| d.copy_from_slice(s)));
        }
        let mut sol = par::alloc_par(k + m, 0.0, pool)?;
        let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
        let small_fresh = self.small_fresh;
        let schur_pre = build_coupled_schur_pre(&self.st, &self.pre, &crhs.s_xr, &crhs.s_xx, &chol_xx, k, false, pool)?;
        let out_res = {
            let mut sys = CoupledSystem {
                inner: System {
                    ops: Ops { st: &self.st, ws: &self.ws },
                    pre: &mut self.pre,
                    scratch: &mut self.scratch,
                    w: 1,
                    multi_solve: true,
                    can_escalate,
                    large_fresh: self.large_fresh,
                    cfg: &self.cfg,
                    joint: &mut self.joint,
                    joint_built: false,
                    joint_refreshed: false,
                    small_deferred: defer,
                    small_built: false,
                    small_fresh,
                    small_known: self.small_work,
                },
                k,
                s_xr: &crhs.s_xr,
                s_xx: &crhs.s_xx,
                chol_xx: &chol_xx,
                schur_pre,
            };
            let res = cg::pcg(&mut sys, &rhs, &mut sol, 1, &[-1.0], &[crhs.ss0_score], tol, maxiter, pool, ctx);
            let meta = (sys.inner.joint_built, sys.inner.joint_refreshed, sys.inner.small_built, sys.inner.can_escalate, sys.inner.large_fresh);
            (res, meta)
        };
        par::recycle_f64(rhs);
        let (out_res, (joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh)) = out_res;
        let out = match out_res {
            Ok(o) => o,
            Err(RfError::Convergence(_)) => {
                par::recycle_f64(sol);
                return Ok(None);
            }
            Err(e) => {
                par::recycle_f64(sol);
                return Err(e);
            }
        };
        let iterations = out.iterations.max(1);
        let escalated_large = out.escalated && !small_built;
        let escalated_now = self.finish_pcg_state(
            iterations,
            joint_built,
            joint_refreshed,
            escalated_large,
            small_built,
            sys_can_escalate,
            can_escalate,
            sys_large_fresh,
            small_fresh,
            &mut joint_now,
        );
        if ctx.verbose >= 2 {
            ctx.log(&format!("fixreg: coupled pcg {} iterations (escalated: {}, joint: {})", out.iterations, escalated_now, self.pre.joint.is_some()));
        }
        let d_beta = sol[..k].to_vec();
        let d_gamma_r = if k == 0 {
            sol
        } else {
            let mut dgr_u = par::take_f64_uninit(m)?;
            let src = &sol[k..];
            if m <= CHUNK || pool.threads() <= 1 {
                for (d, &s) in dgr_u.iter_mut().zip(src) {
                    d.write(s);
                }
            } else {
                pool.install(|| dgr_u.par_chunks_mut(CHUNK).zip(src.par_chunks(CHUNK)).for_each(|(d, s)| d.iter_mut().zip(s).for_each(|(a, &b)| { a.write(b); })));
            }
            par::recycle_f64(sol);
            // SAFETY: every element of `0..m` was written above.
            unsafe { par::assume_init(dgr_u) }
        };
        Ok(Some(CoupledStepSol { d_beta, d_gamma_r, iterations, exact: out.exact, x_fe: None }))
    }

    /// Residualizes `z` (`n x k`) reusing the `X` RHS components already computed in `crhs`
    /// under the current weights, skipping the `rhs pass` over rows.
    fn solve_x_with_coupled_rhs(
        &mut self,
        k: usize,
        crhs: &CoupledRhs,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(usize, bool, bool, Vec<f64>), RfError> {
        let (m, g1) = (self.st.m, self.st.g1);
        ctx.check()?;
        let mut t = Instant::now();
        let (mut joint_now, defer) = self.prepare_precond(k, o.tol, pool, ctx)?;
        log_phase(ctx, &mut t, "preconditioner");
        let r_all = 1 + k;
        let mut coefs_buf = par::alloc_par(if o.want_coefs { (m + g1) * k } else { m * k }, 0.0, pool)?;
        let mut iterations = 1;
        let mut escalated_now = false;
        let mut exact = true;
        if m > 0 {
            let sw = self.ws.sw;
            let n1 = &self.ws.n1;
            let b1_ref = &crhs.b1;
            let stats = sum_chunks(pool, g1, CHUNK, 2 * k, |range, acc| {
                let (sum_w, sum_b1sq) = acc.split_at_mut(k);
                for s in range {
                    let n1s = n1[s];
                    let row = &b1_ref[s * r_all + 1..(s + 1) * r_all];
                    for j in 0..k {
                        let v = row[j];
                        sum_w[j] += v;
                        sum_b1sq[j] += v * v / n1s;
                    }
                }
            });
            let (wsum, b1sq) = stats.split_at(k);
            let ss1: Vec<f64> = (0..k).map(|j| crhs.s_xx[j * k + j].max(0.0)).collect();
            let ss0: Vec<f64> = (0..k)
                .map(|j| {
                    let wsq = ss1[j] + b1sq[j];
                    let s = wsq - wsum[j] * wsum[j] / sw;
                    if s > 1e-15 * wsq { s } else { 0.0 }
                })
                .collect();
            let x = &mut coefs_buf[..m * k];
            let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
            let small_fresh = self.small_fresh;
            let multi_solve = self.is_multi_solve();
            let (out, joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh, _) =
                self.run_cg_pcg(&crhs.s_xr, x, k, &ss1, &ss0, o.tol, o.maxiter, multi_solve, can_escalate, defer, false, pool, ctx)?;
            iterations = out.iterations.max(1);
            exact = out.exact || ss0.iter().all(|&s| s == 0.0);
            let escalated_large = out.escalated && !small_built;
            escalated_now = self.finish_pcg_state(
                iterations,
                joint_built,
                joint_refreshed,
                escalated_large,
                small_built,
                sys_can_escalate,
                can_escalate,
                sys_large_fresh,
                small_fresh,
                &mut joint_now,
            );
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: pcg {} iterations (escalated: {}, joint: {})", out.iterations, escalated_now, self.pre.joint.is_some()));
            }
        }
        log_phase(ctx, &mut t, "pcg");
        ctx.check()?;
        Ok((iterations, escalated_now, exact, coefs_buf))
    }

    pub(crate) fn materialize_x_res_from_coupled(
        &self,
        z: &mut [f64],
        k: usize,
        crhs: &CoupledRhs,
        x_fe: &[f64],
        want_coefs: bool,
        pool: &Pool,
    ) -> Result<Option<FeCoefs>, RfError> {
        let (m, g1) = (self.st.m, self.st.g1);
        let r_all = 1 + k;
        let mut b1_x_u = par::take_f64_uninit(g1 * k)?;
        let fill_b1 = |(dst, src): (&mut [std::mem::MaybeUninit<f64>], &[f64])| {
            for (d_row, s_row) in dst.chunks_exact_mut(k).zip(src.chunks_exact(r_all)) {
                for (d, &s) in d_row.iter_mut().zip(&s_row[1..]) {
                    d.write(s);
                }
            }
        };
        if g1 <= CHUNK || pool.threads() <= 1 {
            fill_b1((&mut b1_x_u, &crhs.b1));
        } else {
            pool.install(|| b1_x_u.par_chunks_mut(CHUNK * k).zip(crhs.b1.par_chunks(CHUNK * r_all)).for_each(fill_b1));
        }
        // SAFETY: every slot of `0..g1 * k` was written above.
        let b1_x = unsafe { par::assume_init(b1_x_u) };
        let x_coefs = if want_coefs {
            let mut coefs_buf = par::alloc_par((m + g1) * k, 0.0, pool)?;
            let len = m * k;
            if len > 0 {
                if len <= CHUNK || pool.threads() <= 1 {
                    coefs_buf[..len].copy_from_slice(&x_fe[..len]);
                } else {
                    pool.install(|| {
                        coefs_buf[..len]
                            .par_chunks_mut(CHUNK)
                            .zip(x_fe[..len].par_chunks(CHUNK))
                            .for_each(|(d, s)| d.copy_from_slice(s));
                    });
                }
            }
            let (x_slice, alpha_slice) = coefs_buf.split_at_mut(len);
            Ops { st: &self.st, ws: &self.ws }.residualize_rows(z, k, x_slice, &b1_x, Some(alpha_slice), pool);
            Some(FeCoefs { p: m + g1, r: k, data: coefs_buf })
        } else {
            Ops { st: &self.st, ws: &self.ws }.residualize_rows(z, k, &x_fe[..m * k], &b1_x, None, pool);
            None
        };
        par::recycle_f64(b1_x);
        Ok(x_coefs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn poisson_robust_from_cached_x_fe(
        &self,
        x_rows: &[f64],
        k: usize,
        crhs: &CoupledRhs,
        x_fe: &[f64],
        y: &[f64],
        off: Option<&[f64]>,
        eta_old: &[f64],
        eta_cand: &[f64],
        mu_cand: &[f64],
        has_const: bool,
        sd_y: f64,
        mu_min: f64,
        pool: &Pool,
        ctx: &Ctx,
    ) -> crate::operator::PoissonRobustRaw {
        let mut t = Instant::now();
        let m = self.st.m;
        let mu_old = self.ws.w_rows.as_deref().expect("fe owns mu_old");
        let raw = Ops { st: &self.st, ws: &self.ws }.poisson_robust_from_x_coefs(
            x_rows,
            k,
            &x_fe[..m * k],
            &crhs.b1,
            y,
            off,
            eta_old,
            eta_cand,
            mu_cand,
            mu_old,
            has_const,
            sd_y,
            mu_min,
            pool,
        );
        log_phase(ctx, &mut t, "residualize+robust");
        raw
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn coupled_step_and_poisson_robust(
        &self,
        b1: &[f64],
        d_beta: &[f64],
        d_gamma_r: &[f64],
        d_gamma_1: &mut [f64],
        x_rows: &[f64],
        k: usize,
        x_fe: &[f64],
        y: &[f64],
        lny: &[f64],
        eta_old: &[f64],
        has_const: bool,
        sd_y: f64,
        mu_min: f64,
        pre_sum_lg: Option<f64>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> (crate::operator::CoupledStepOut, crate::operator::PoissonRobustRaw) {
        let mut t = Instant::now();
        let m = self.st.m;
        let mu_old = self.ws.w_rows.as_deref().unwrap_or(&[]);
        let out = Ops { st: &self.st, ws: &self.ws }.coupled_step_and_poisson_robust(
            b1,
            d_beta,
            d_gamma_r,
            d_gamma_1,
            x_rows,
            k,
            &x_fe[..m * k],
            y,
            lny,
            eta_old,
            mu_old,
            has_const,
            sd_y,
            mu_min,
            pre_sum_lg,
            pool,
        );
        log_phase(ctx, &mut t, "step_update+robust");
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn residualize_x_poisson_robust(
        &mut self,
        x_rows: &[f64],
        k: usize,
        crhs: &CoupledRhs,
        y: &[f64],
        off: Option<&[f64]>,
        eta_old: &[f64],
        eta_cand: &[f64],
        mu_cand: &[f64],
        has_const: bool,
        sd_y: f64,
        mu_min: f64,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(SolveInfo, crate::operator::PoissonRobustRaw, Vec<f64>), RfError> {
        let m = self.st.m;
        let no_coefs_opts = SolveOpts { tol: o.tol, maxiter: o.maxiter, want_coefs: false };
        let (iterations, escalated_now, exact, coefs_buf) = self.solve_x_with_coupled_rhs(k, crhs, &no_coefs_opts, pool, ctx)?;
        let mut t = Instant::now();
        let mu_old = self.ws.w_rows.as_deref().expect("fe owns mu_old");
        let raw = Ops { st: &self.st, ws: &self.ws }.poisson_robust_from_x_coefs(
            x_rows,
            k,
            &coefs_buf[..m * k],
            &crhs.b1,
            y,
            off,
            eta_old,
            eta_cand,
            mu_cand,
            mu_old,
            has_const,
            sd_y,
            mu_min,
            pool,
        );
        log_phase(ctx, &mut t, "residualize+robust");
        Ok((SolveInfo { iterations, escalated: escalated_now, coefs: None, exact }, raw, coefs_buf))
    }

    pub(crate) fn residualize_with_coupled_rhs(
        &mut self,
        z: &mut [f64],
        k: usize,
        crhs: &CoupledRhs,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<SolveInfo, RfError> {
        let (n, m, g1) = (self.st.n, self.st.m, self.st.g1);
        if z.len() != n * k {
            return Err(RfError::InvalidInput("residualize: block size differs from n*R".into()));
        }
        if k == 0 {
            return Ok(SolveInfo {
                iterations: 1,
                escalated: false,
                coefs: o.want_coefs.then(|| FeCoefs { p: m + g1, r: k, data: Vec::new() }),
                exact: true,
            });
        }
        let (iterations, escalated_now, exact, mut coefs_buf) = self.solve_x_with_coupled_rhs(k, crhs, o, pool, ctx)?;
        let mut t = Instant::now();
        let r_all = 1 + k;
        let mut b1_x_u = par::take_f64_uninit(g1 * k)?;
        let fill_b1 = |(dst, src): (&mut [std::mem::MaybeUninit<f64>], &[f64])| {
            for (d_row, s_row) in dst.chunks_exact_mut(k).zip(src.chunks_exact(r_all)) {
                for (d, &s) in d_row.iter_mut().zip(&s_row[1..]) {
                    d.write(s);
                }
            }
        };
        if g1 <= CHUNK || pool.threads() <= 1 {
            fill_b1((&mut b1_x_u, &crhs.b1));
        } else {
            pool.install(|| b1_x_u.par_chunks_mut(CHUNK * k).zip(crhs.b1.par_chunks(CHUNK * r_all)).for_each(fill_b1));
        }
        // SAFETY: every slot of `0..g1 * k` was written above.
        let b1_x = unsafe { par::assume_init(b1_x_u) };
        let (x_slice, alpha_slice) = coefs_buf.split_at_mut(m * k);
        let alpha_opt = if o.want_coefs { Some(alpha_slice) } else { None };
        Ops { st: &self.st, ws: &self.ws }.residualize_rows(z, k, x_slice, &b1_x, alpha_opt, pool);
        par::recycle_f64(b1_x);
        log_phase(ctx, &mut t, "residualize pass");
        let coefs = o.want_coefs.then_some(FeCoefs { p: m + g1, r: k, data: coefs_buf });
        Ok(SolveInfo { iterations, escalated: escalated_now, coefs, exact })
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn residualize_core(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        want_col_stats: bool,
        w_raw: Option<&[f64]>,
        fused_gram: Option<(GramWeight<'_>, bool, bool)>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(SolveInfo, Option<ColStats>, Vec<f64>, Vec<f64>, Option<Vec<f64>>), RfError> {
        self.residualize_core_inner(RowsBuf::Mut(z), r, o, warm, want_col_stats, w_raw, fused_gram, pool, ctx)
    }

    #[allow(clippy::too_many_arguments)]
    fn residualize_core_inner(
        &mut self,
        buf: RowsBuf<'_>,
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        want_col_stats: bool,
        w_raw: Option<&[f64]>,
        fused_gram: Option<(GramWeight<'_>, bool, bool)>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(SolveInfo, Option<ColStats>, Vec<f64>, Vec<f64>, Option<Vec<f64>>), RfError> {
        let (n, m, g1) = (self.st.n, self.st.m, self.st.g1);
        match &buf {
            RowsBuf::Mut(z) => {
                if z.len() != n * r {
                    return Err(RfError::InvalidInput("residualize: block size differs from n*R".into()));
                }
            }
            RowsBuf::Mapped { rows, map } => {
                if map.len() != n || map.last().is_some_and(|&last| (last as usize + 1) * r > rows.len()) {
                    return Err(RfError::InvalidInput("residualize_mapped: row_map out of range".into()));
                }
            }
        }
        if warm.is_some_and(|wc| wc.r != r || wc.p != m + g1) {
            return Err(RfError::InvalidInput("residualize: warm start has a different shape".into()));
        }
        if r == 0 {
            let cs = want_col_stats.then(|| stats::col_stats(buf.as_slice(), r, w_raw, pool));
            let info = SolveInfo { iterations: 1, escalated: false, coefs: o.want_coefs.then(|| FeCoefs { p: m + g1, r, data: Vec::new() }), exact: true };
            return Ok((info, cs, Vec::new(), Vec::new(), None));
        }
        ctx.check()?;
        let mut t = Instant::now();
        let (mut joint_now, defer) = self.prepare_precond(r, o.tol, pool, ctx)?;
        log_phase(ctx, &mut t, "preconditioner");
        let ops = Ops { st: &self.st, ws: &self.ws };
        let try_schur_gram = want_col_stats
            && w_raw.is_none()
            && self.ws.w_rows.is_none()
            && !o.want_coefs
            && self.st.fe1.is_some()
            && matches!(fused_gram, Some((GramWeight::Unweighted, false, false)))
            && (1..=par::MAX_DISPATCH_WIDTH).contains(&r)
            && n > 0;
        let (Rhs { rhs, b1, wsq, wsum }, col_stats, schur_raw_shift) = if want_col_stats && (try_schur_gram || buf.row_map().is_some()) {
            let (out, cs, gram_raw_s, c0_shift) = ops.rhs_with_col_stats_and_gram_mapped(buf.as_slice(), buf.row_map(), r, w_raw, &mut self.scratch, pool)?;
            log_phase(ctx, &mut t, "rhs+passA");
            (out, Some(cs), Some((gram_raw_s, c0_shift)))
        } else if want_col_stats {
            let (out, cs) = ops.rhs_with_col_stats(buf.as_slice(), r, w_raw, &mut self.scratch, pool)?;
            log_phase(ctx, &mut t, "rhs+passA");
            (out, Some(cs), None)
        } else {
            let out = ops.rhs(buf.as_slice(), r, &mut self.scratch, pool)?;
            log_phase(ctx, &mut t, "rhs pass");
            (out, None, None)
        };
        ctx.check()?;
        let sw = self.ws.sw;
        let ss0: Vec<f64> = (0..r)
            .map(|j| {
                let s = wsq[j] - wsum[j] * wsum[j] / sw;
                if s > 1e-15 * wsq[j] { s } else { 0.0 }
            })
            .collect();
        let (b1sq, b1_gram_opt) = if let Some((_, ref c0_shift)) = schur_raw_shift {
            let (bsq, bg) = self.wsum_b1sq_and_gram(&b1, c0_shift, r, pool);
            (bsq, Some(bg))
        } else {
            (self.wsum_b1sq(&b1, r, pool), None)
        };
        let ss1: Vec<f64> = (0..r).map(|j| wsq[j] - b1sq[j]).collect();
        let coefs_len = if o.want_coefs { (m + g1) * r } else { m * r };
        let mut coefs_buf = par::alloc_par(coefs_len, 0.0, pool)?;
        if let Some(wc) = warm {
            coefs_buf[..m * r].copy_from_slice(&wc.data[..m * r]);
        }
        let x = &mut coefs_buf[..m * r];
        for j in 0..r {
            if ss0[j] == 0.0 {
                for i in 0..m {
                    x[i * r + j] = 0.0;
                }
            }
        }
        let mut iterations = 1;
        let mut escalated_now = false;
        // Closed form without reduced blocks; else set from the PCG outcome.
        let mut exact = true;
        let q_sym_opt = if m > 0 {
            let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
            let small_fresh = self.small_fresh;
            let multi_solve = self.is_multi_solve();
            let (out, joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh, q_opt) =
                self.run_cg_pcg(&rhs, x, r, &ss1, &ss0, o.tol, o.maxiter, multi_solve, can_escalate, defer, try_schur_gram, pool, ctx)?;
            iterations = out.iterations.max(1);
            exact = out.exact || ss0.iter().all(|&s| s == 0.0);
            let escalated_large = out.escalated && !small_built;
            escalated_now = self.finish_pcg_state(
                iterations,
                joint_built,
                joint_refreshed,
                escalated_large,
                small_built,
                sys_can_escalate,
                can_escalate,
                sys_large_fresh,
                small_fresh,
                &mut joint_now,
            );
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: pcg {} iterations (escalated: {}, joint: {})", out.iterations, escalated_now, self.pre.joint.is_some()));
            }
            q_opt
        } else {
            try_schur_gram.then(|| vec![0.0; r * r])
        };
        log_phase(ctx, &mut t, "pcg");
        ctx.check()?;
        let (x_slice, alpha_slice) = coefs_buf.split_at_mut(m * r);
        let alpha_opt = if o.want_coefs { Some(alpha_slice) } else { None };
        let schur_res = match (&schur_raw_shift, &b1_gram_opt, &q_sym_opt) {
            (Some((gram_raw_s, _)), Some(b1_gram), Some(q_sym)) => compute_schur_gram(gram_raw_s, b1_gram, q_sym, Some(&ss0), r),
            _ => None,
        };
        let mut alg_res = None;
        if schur_res.is_none()
            && o.tol >= 1e-3
            && r == 1
            && !o.want_coefs
            && matches!(fused_gram, Some((GramWeight::Unweighted, false, false)))
            && self.ws.w_rows.is_none()
        {
            let xb = if m > 0 { cg::dots(x_slice, &rhs, 1, pool)[0] } else { 0.0 };
            let ss_alg = ss1[0] - xb;
            if ss_alg.is_finite() && col_stats.as_ref().is_some_and(|cs| ss_alg > 0.06 * cs.sumsq[0]) {
                alg_res = Some((vec![ss_alg], vec![ss_alg]));
            }
        }
        let (gram, ss_res, fe1_t) = if let Some((g_s, s_s)) = schur_res {
            log_phase(ctx, &mut t, "residualize+passB (schur)");
            (g_s, s_s, None)
        } else if let Some((g_a, s_a)) = alg_res {
            log_phase(ctx, &mut t, "residualize+passB");
            (g_a, s_a, None)
        } else {
            let ops = Ops { st: &self.st, ws: &self.ws };
            match buf {
                RowsBuf::Mut(z) => {
                    if let Some((w_gram_kind, write_back, want_fe1_t)) = fused_gram {
                        let w_gram = match w_gram_kind {
                            GramWeight::Unweighted => None,
                            GramWeight::Slice(w) => Some(w),
                            GramWeight::SelfWeights => self.ws.w_rows.as_deref(),
                        };
                        let out = if want_fe1_t {
                            let (g, s, tm) = ops.residualize_rows_and_gram_fe1_t(z, r, x_slice, &b1, alpha_opt, w_gram, pool);
                            (g, s, Some(tm))
                        } else {
                            let (g, s) = ops.residualize_rows_and_gram(z, r, x_slice, &b1, alpha_opt, w_gram, write_back, pool);
                            (g, s, None)
                        };
                        log_phase(ctx, &mut t, "residualize+passB");
                        out
                    } else {
                        ops.residualize_rows(z, r, x_slice, &b1, alpha_opt, pool);
                        log_phase(ctx, &mut t, "residualize pass");
                        (Vec::new(), Vec::new(), None)
                    }
                }
                RowsBuf::Mapped { rows, map } => {
                    let mut tmp = compact_mapped_rows(rows, map, r)?;
                    let (g, s) = ops.residualize_rows_and_gram(&mut tmp, r, x_slice, &b1, alpha_opt, None, false, pool);
                    par::recycle_f64(tmp);
                    log_phase(ctx, &mut t, "residualize+passB");
                    (g, s, None)
                }
            }
        };
        let coefs = o.want_coefs.then_some(FeCoefs { p: m + g1, r, data: coefs_buf });
        par::recycle_f64(b1);
        Ok((SolveInfo { iterations, escalated: escalated_now, coefs, exact }, col_stats, gram, ss_res, fe1_t))
    }

    pub(crate) fn can_schur_gram(&self, r: usize) -> bool {
        self.ws.w_rows.is_none() && self.st.fe1.is_some() && (1..=par::MAX_DISPATCH_WIDTH).contains(&r) && self.st.n > 0
    }

    pub(crate) fn can_schur_gram_uncompacted(&self, r: usize) -> bool {
        self.st.cell_obs_off.is_none() && self.st.pi_is_identity && self.can_schur_gram(r)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn residualize_ols_mapped(
        &mut self,
        rows: &[f64],
        row_map: &[u32],
        r: usize,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<OlsResidualize, RfError> {
        let (info, col_stats, gram, ss_res, _) = self.residualize_core_inner(
            RowsBuf::Mapped { rows, map: row_map },
            r,
            o,
            None,
            true,
            None,
            Some((GramWeight::Unweighted, false, false)),
            pool,
            ctx,
        )?;
        Ok(OlsResidualize { info, col_stats, gram, ss_res })
    }

    /// Checks whether the assembled [`Structure`] matches an unweighted 3-FE no-slope layout
    /// with term `fe0_term` eliminated and `(small_term, large_term)` ordered as blocks 0 and 1.
    pub fn matches_3fe_layout(&self, fe0_term: usize, small_term: usize, large_term: usize, g_s: usize, g_l: usize) -> bool {
        let st = &self.st;
        st.fe1 == Some(fe0_term)
            && st.nb == 2
            && st.cell_obs_off.is_none()
            && st.n == st.ncells
            && st.blocks.len() == 2
            && st.blocks[0].term == small_term
            && st.blocks[0].off == 0
            && st.blocks[0].g == g_s
            && st.blocks[1].term == large_term
            && st.blocks[1].off == g_s
            && st.blocks[1].g == g_l
            && st.m == g_s + g_l
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_x_from_precomputed_pass_a(
        &mut self,
        rhs: &[f64],
        wsq: &[f64],
        wsum: &[f64],
        b1sq: &[f64],
        r: usize,
        o: &SolveOpts,
        want_q: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(SolveInfo, Vec<f64>, Option<Vec<f64>>, Vec<f64>)>, RfError> {
        let (m, g1) = (self.st.m, self.st.g1);
        if rhs.len() != m * r || wsq.len() != r || wsum.len() != r || b1sq.len() != r || !self.can_schur_gram(r) {
            return Ok(None);
        }
        ctx.check()?;
        let mut t = Instant::now();
        let (mut joint_now, defer) = self.prepare_precond(r, o.tol, pool, ctx)?;
        log_phase(ctx, &mut t, "preconditioner");

        let sw = self.ws.sw;
        let ss0: Vec<f64> = (0..r)
            .map(|j| {
                let s = wsq[j] - wsum[j] * wsum[j] / sw;
                if s > 1e-15 * wsq[j] { s } else { 0.0 }
            })
            .collect();
        let ss1: Vec<f64> = (0..r).map(|j| wsq[j] - b1sq[j]).collect();
        let mut x = par::alloc_par(m * r, 0.0, pool)?;
        let mut iterations = 1usize;
        let mut escalated_now = false;
        let mut exact = true;
        let q_sym_opt = if m > 0 {
            let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
            let small_fresh = self.small_fresh;
            let multi_solve = self.is_multi_solve();
            let (out, joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh, q_opt) =
                self.run_cg_pcg(rhs, &mut x, r, &ss1, &ss0, o.tol, o.maxiter, multi_solve, can_escalate, defer, want_q, pool, ctx)?;
            iterations = out.iterations.max(1);
            exact = out.exact || ss0.iter().all(|&s| s == 0.0);
            let escalated_large = out.escalated && !small_built;
            escalated_now = self.finish_pcg_state(
                iterations,
                joint_built,
                joint_refreshed,
                escalated_large,
                small_built,
                sys_can_escalate,
                can_escalate,
                sys_large_fresh,
                small_fresh,
                &mut joint_now,
            );
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: pcg {} iterations (escalated: {}, joint: {})", out.iterations, escalated_now, self.pre.joint.is_some()));
            }
            q_opt
        } else {
            let _ = g1;
            want_q.then(|| vec![0.0; r * r])
        };
        log_phase(ctx, &mut t, "pcg");
        ctx.check()?;
        Ok(Some((SolveInfo { iterations, escalated: escalated_now, coefs: None, exact }, x, q_sym_opt, ss0)))
    }

    /// Solves the Schur-Gram normal equations directly from precomputed streaming Pass-A
    /// aggregates (`rhs`, `wsq`, `wsum`, `b1sq`, `gram_raw_s`, `b1_gram`), returning `Ok(None)`
    /// when the Schur positivity / Cauchy-Schwarz guard triggers a standard fallback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_from_precomputed_pass_a(
        &mut self,
        rhs: &[f64],
        wsq: &[f64],
        wsum: &[f64],
        b1sq: &[f64],
        gram_raw_s: &[f64],
        b1_gram: &[f64],
        r: usize,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(SolveInfo, Vec<f64>, Vec<f64>)>, RfError> {
        if gram_raw_s.len() != r * r || b1_gram.len() != r * r {
            return Ok(None);
        }
        let Some((info, x, q_sym_opt, ss0)) = self.solve_x_from_precomputed_pass_a(rhs, wsq, wsum, b1sq, r, o, true, pool, ctx)? else {
            return Ok(None);
        };
        par::recycle_f64(x);
        let mut t = Instant::now();
        let Some(q_sym) = q_sym_opt else {
            return Ok(None);
        };
        let Some((gram_s, ss_s)) = compute_schur_gram(gram_raw_s, b1_gram, &q_sym, Some(&ss0), r) else {
            return Ok(None);
        };
        log_phase(ctx, &mut t, "residualize+passB (schur)");
        Ok(Some((info, gram_s, ss_s)))
    }

    /// Solves `S x = rhs` from precomputed Pass-A aggregates (`rhs`, `wsq`, `wsum`, `b1sq`) and
    /// fuses Pass-B Gram + FE1-cluster outer-product `T` without allocating or keeping Pass-A `b1`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn solve_and_fe1_t_from_precomputed_pass_a(
        &mut self,
        rhs: &[f64],
        wsq: &[f64],
        wsum: &[f64],
        b1sq: &[f64],
        rows: &mut [f64],
        r: usize,
        o: &SolveOpts,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(SolveInfo, Vec<f64>, Vec<f64>, Vec<f64>)>, RfError> {
        if !(2..=9).contains(&r) || self.st.cell_obs_off.is_some() || rows.len() < self.st.n * r {
            return Ok(None);
        }
        let Some((info, x, _, _)) = self.solve_x_from_precomputed_pass_a(rhs, wsq, wsum, b1sq, r, o, false, pool, ctx)? else {
            return Ok(None);
        };
        let mut t = Instant::now();
        let (gram, ss_res, tm) = Ops { st: &self.st, ws: &self.ws }.residualize_rows_and_gram_fe1_t_no_b1(rows, r, &x, pool);
        par::recycle_f64(x);
        log_phase(ctx, &mut t, "residualize+passB");
        ctx.check()?;
        Ok(Some((info, gram, ss_res, tm)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn residualize_with_own_weights_gram(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        warm: Option<&FeCoefs>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(SolveInfo, Vec<f64>), RfError> {
        let (info, _, gram, _, _) =
            self.residualize_core(z, r, o, warm, false, None, Some((GramWeight::SelfWeights, true, false)), pool, ctx)?;
        Ok((info, gram))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn residualize_ols_fe1_t(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        want_col_stats: bool,
        w_raw: Option<&[f64]>,
        w_gram: Option<&[f64]>,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(OlsResidualize, Vec<f64>), RfError> {
        let (info, col_stats, gram, ss_res, fe1_t) = self.residualize_core(
            z,
            r,
            o,
            None,
            want_col_stats,
            w_raw,
            Some((w_gram.map_or(GramWeight::Unweighted, GramWeight::Slice), false, true)),
            pool,
            ctx,
        )?;
        Ok((OlsResidualize { info, col_stats, gram, ss_res }, fe1_t.expect("fe1_t computed")))
    }

    pub(crate) fn can_fuse_relu_iter1(&self, k: usize) -> bool {
        k <= 32
            && self.st.cell_obs_off.is_none()
            && self.st.nb > 0
            && 2 * self.st.m * 8 <= self.st.acc_bytes_max
            && (1 + k) * self.st.m * 8 <= self.st.acc_bytes_max
    }

    pub(crate) fn can_sinkhorn_init(&self) -> bool {
        self.st.cell_obs_off.is_none() && self.st.nb > 0 && self.st.m > 0 && self.st.g1 > 0 && self.st.n == self.st.ncells && 2 * self.st.m * 8 <= self.st.acc_bytes_max
    }

    pub(crate) fn can_sinkhorn_init_with_rhs(&self, k: usize) -> bool {
        self.can_sinkhorn_init() && (1 + k) * self.st.m * 8 <= self.st.acc_bytes_max
    }

    pub(crate) fn poisson_sinkhorn_init(
        &mut self,
        y: &[f64],
        x_rows: &[f64],
        k: usize,
        allow_pure: bool,
        pre_const_lny: Option<f64>,
        mu_out: &mut [f64],
        eta_out: &mut [f64],
        pool: &Pool,
    ) -> Result<crate::operator::SinkhornInitInfo, RfError> {
        Ops { st: &self.st, ws: &self.ws }.poisson_sinkhorn_init(y, x_rows, k, allow_pure, pre_const_lny, mu_out, eta_out, pool)
    }

    pub(crate) fn poisson_sinkhorn_init_with_rhs(
        &mut self,
        y: &[f64],
        x_rows: &[f64],
        k: usize,
        allow_pure: bool,
        pre_const_lny: Option<f64>,
        mu_out: &mut [f64],
        eta_out: &mut [f64],
        pool: &Pool,
    ) -> Result<(crate::operator::SinkhornInitInfo, crate::operator::PreparedWeights, CoupledRhs), RfError> {
        let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
        let want_l1 = self.escalated || self.pre.joint.is_some();
        crate::operator::poisson_sinkhorn_init_with_rhs(
            &self.st,
            &mut self.scratch,
            y,
            x_rows,
            k,
            allow_pure,
            pre_const_lny,
            mu_out,
            eta_out,
            self.ws.w_rows.as_deref(),
            want_ratio,
            want_l1,
            pool,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_relu_weights_and_rhs(
        &mut self,
        y: &[f64],
        x_rows: &[f64],
        k: usize,
        big_m: f64,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<Option<(Option<Vec<f64>>, ReluInitOut)>, RfError> {
        ctx.check()?;
        let mut t = Instant::now();
        let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
        let want_l1 = self.escalated || self.pre.joint.is_some();
        let prev = self.ws.w_rows.take();
        match crate::operator::refresh_relu_weights_and_rhs(
            &self.st,
            &mut self.ws,
            &mut self.scratch,
            y,
            x_rows,
            k,
            big_m,
            prev.as_deref(),
            want_ratio,
            want_l1,
            pool,
        ) {
            Ok(Some((w_new, out))) => {
                self.ws.w_rows = Some(w_new);
                self.ws_ready = true;
                if let Some((ratio, l1)) = out.drift {
                    self.record_drift(ratio, l1);
                }
                log_phase(ctx, &mut t, "set_weights+relu_rhs");
                self.mark_weights_changed();
                Ok(Some((prev, out)))
            }
            Ok(None) => {
                self.ws.w_rows = prev;
                Ok(None)
            }
            Err(e) => {
                self.ws.w_rows = prev;
                Err(e)
            }
        }
    }

    pub(crate) fn solve_rhs_only(&mut self, rhs: &Rhs, r: usize, o: &SolveOpts, pool: &Pool, ctx: &Ctx) -> Result<(SolveInfo, Vec<f64>), RfError> {
        let (m, g1) = (self.st.m, self.st.g1);
        ctx.check()?;
        let mut t = Instant::now();
        let (mut joint_now, defer) = self.prepare_precond(r, o.tol, pool, ctx)?;
        log_phase(ctx, &mut t, "preconditioner");
        let sw = self.ws.sw;
        let ss0: Vec<f64> = (0..r)
            .map(|j| {
                let s = rhs.wsq[j] - rhs.wsum[j] * rhs.wsum[j] / sw;
                if s > 1e-15 * rhs.wsq[j] { s } else { 0.0 }
            })
            .collect();
        let b1sq = self.wsum_b1sq(&rhs.b1, r, pool);
        let ss1: Vec<f64> = (0..r).map(|j| rhs.wsq[j] - b1sq[j]).collect();
        let mut x_fe = par::alloc_par(m * r, 0.0, pool)?;
        let mut iterations = 1;
        let mut escalated_now = false;
        let mut exact = true;
        if m > 0 {
            let can_escalate = !self.escalated && self.st.has_large() && self.pre.joint.is_none();
            let small_fresh = self.small_fresh;
            let multi_solve = self.is_multi_solve();
            let (out, joint_built, joint_refreshed, small_built, sys_can_escalate, sys_large_fresh, _) =
                self.run_cg_pcg(&rhs.rhs, &mut x_fe, r, &ss1, &ss0, o.tol, o.maxiter, multi_solve, can_escalate, defer, false, pool, ctx)?;
            iterations = out.iterations.max(1);
            exact = out.exact || ss0.iter().all(|&s| s == 0.0);
            let escalated_large = out.escalated && !small_built;
            escalated_now = self.finish_pcg_state(
                iterations,
                joint_built,
                joint_refreshed,
                escalated_large,
                small_built,
                sys_can_escalate,
                can_escalate,
                sys_large_fresh,
                small_fresh,
                &mut joint_now,
            );
            if ctx.verbose >= 2 {
                ctx.log(&format!("fixreg: pcg {} iterations (escalated: {}, joint: {})", out.iterations, escalated_now, self.pre.joint.is_some()));
            }
        }
        log_phase(ctx, &mut t, "pcg");
        let coefs = o.want_coefs.then(|| FeCoefs { p: m + g1, r, data: Vec::new() });
        Ok((SolveInfo { iterations, escalated: escalated_now, coefs, exact }, x_fe))
    }

    pub(crate) fn schur_gram_from_rhs(&self, gram_raw: &[f64], rhs: &Rhs, x_fe: &[f64], r: usize, pool: &Pool) -> Vec<f64> {
        let (m, g1) = (self.st.m, self.st.g1);
        let n1 = &self.ws.n1;
        let b1 = &rhs.b1;
        let b1_gram = sum_chunks(pool, g1, CHUNK, r * r, |range, acc| {
            for s in range {
                let inv = 1.0 / n1[s];
                let row = &b1[s * r..(s + 1) * r];
                for a in 0..r {
                    let f = row[a] * inv;
                    for b in a..r {
                        acc[a * r + b] += f * row[b];
                    }
                }
            }
        });
        let rhs_x = if m > 0 {
            let rv = &rhs.rhs;
            sum_chunks(pool, m, CHUNK, r * r, |range, acc| {
                for l in range {
                    let rr = &rv[l * r..(l + 1) * r];
                    let xr = &x_fe[l * r..(l + 1) * r];
                    for a in 0..r {
                        let rra = rr[a];
                        for b in 0..r {
                            acc[a * r + b] += rra * xr[b];
                        }
                    }
                }
            })
        } else {
            vec![0.0; r * r]
        };
        let mut gram = vec![0.0f64; r * r];
        for a in 0..r {
            for b in a..r {
                let rx_sym = 0.5 * (rhs_x[a * r + b] + rhs_x[b * r + a]);
                let v = gram_raw[a * r + b] - b1_gram[a * r + b] - rx_sym;
                gram[a * r + b] = v;
                gram[b * r + a] = v;
            }
        }
        gram
    }

    pub(crate) fn residualize_rows_from_x_fe(&self, z: &mut [f64], r: usize, x_fe: &[f64], b1: &[f64], pool: &Pool) {
        Ops { st: &self.st, ws: &self.ws }.residualize_rows(z, r, &x_fe[..self.st.m * r], b1, None, pool);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn eval_relu_iter1_readonly(
        &self,
        y: &[f64],
        x_rows: &[f64],
        k: usize,
        b: &[f64],
        x_fe: &[f64],
        b1: &[f64],
        delta: f64,
        zero_tol: f64,
        pool: &Pool,
    ) -> (bool, usize, f64, f64, bool) {
        debug_assert!(self.ws_ready);
        Ops { st: &self.st, ws: &self.ws }.eval_relu_iter1_readonly(y, x_rows, k, b, x_fe, b1, delta, zero_tol, pool)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_cg_pcg(
        &mut self,
        rhs: &[f64],
        x: &mut [f64],
        w: usize,
        ss1: &[f64],
        ss0: &[f64],
        tol: f64,
        maxiter: usize,
        multi_solve: bool,
        can_escalate: bool,
        defer: bool,
        want_q_sym: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<(cg::CgOutcome, bool, bool, bool, bool, bool, Option<Vec<f64>>), RfError> {
        let q_from_fres = |fres: cg::FinalResidual, x_sl: &[f64], rhs_sl: &[f64], stride: usize| -> Option<Vec<f64>> {
            match fres {
                cg::FinalResidual::Zero => Some(cg::sym_quad_cols(x_sl, rhs_sl, None, stride, w, self.st.m, pool)),
                cg::FinalResidual::Aligned(r_buf) => Some(cg::sym_quad_cols(x_sl, rhs_sl, Some(r_buf.as_slice()), stride, w, self.st.m, pool)),
                cg::FinalResidual::QSym(q_full) => {
                    if stride == w {
                        Some(q_full)
                    } else {
                        let mut q = vec![0.0; w * w];
                        for a in 0..w {
                            q[a * w..(a + 1) * w].copy_from_slice(&q_full[a * stride..a * stride + w]);
                        }
                        Some(q)
                    }
                }
                cg::FinalResidual::Unavailable => None,
            }
        };
        let m = self.st.m;
        let mut small_fresh = self.small_fresh;
        let mut defer = defer;
        let mut can_escalate = can_escalate;
        let mut eager_escalated = false;
        let nl_pre = self.pre.large.len();
        if !defer
            && !multi_solve
            && can_escalate
            && self.cfg.sparse_chol
            && self.cfg.joint == JointPolicy::Auto
            && self.pre.joint.is_none()
            && self.pre.eisenstat.is_none()
            && self.st.akm_panel_like
            && self.st.m_small > 0
            && self.st.m_small <= 64
            && (nl_pre == 1 || nl_pre == 2)
            && m.saturating_sub(self.st.m_small) >= 5_000
            && w > 0
            && ss0.iter().any(|&s| s > 0.0)
        {
            let ops = Ops { st: &self.st, ws: &self.ws };
            if nl_pre == 2 {
                let keep = kept_coords(&ops);
                let sk = keep.partition_point(|&k| (k as usize) < self.st.m_small);
                let small_keep = keep[..sk].to_vec();
                let large_keep = keep[sk..].to_vec();
                if let Some((u_ptr, u_col, u_val, diag_l, s_ls, _sw, _dl)) =
                    ops.assemble_large_upper_segment_major(&small_keep, &large_keep, 2_000_000, self.cfg.max_block_nnz / 2, pool)?
                {
                    let amd_nnz = 2 * u_col.len() as u64 + large_keep.len() as u64;
                    if amd_nnz <= 4 * self.st.ncells as u64 {
                        let t_es = Instant::now();
                        let s_ss = ops.extract_small_s(&small_keep, pool)?;
                        let adj = crate::precond::eisenstat::build_upper_adj(&u_ptr, &u_col);
                        let es = EisenstatSsor::from_joint_large_upper_no_peel_with_adj(
                            m,
                            small_keep,
                            large_keep,
                            &s_ss,
                            &s_ls,
                            u_ptr,
                            u_col,
                            u_val,
                            &diag_l,
                            Some(adj),
                            pool,
                        );
                        let ks_es = es.small_len();
                        let nnz_l = es.nnz_l();
                        self.pre.eisenstat = Some(es);
                        self.pre.coupled = None;
                        self.pre.explicit_op = None;
                        self.large_fresh = true;
                        can_escalate = false;
                        eager_escalated = true;
                        if ctx.verbose >= 2 {
                            ctx.log(&format!(
                                "fixreg: eager multi-block -> eisenstat-ssor (nl=2, nnz_l={nnz_l}, ks={ks_es}) in {:.4}s",
                                t_es.elapsed().as_secs_f64()
                            ));
                        }
                    }
                }
            } else if matches!(self.pre.large[0], BlockPrecond::Jacobi) {
                let ns = self.st.blocks.len() - nl_pre;
                let blk = &self.st.blocks[ns];
                let small_keep: Vec<u32> = match &self.pre.small {
                    Some(d) => d.keep().to_vec(),
                    None => (0..self.st.m_small).filter(|&k| !self.ws.redundant[k]).map(|k| k as u32).collect(),
                };
                let large_keep_local = kept_levels(&ops, ns);
                let large_keep_global: Vec<u32> = large_keep_local.iter().map(|&lk| blk.off as u32 + lk).collect();
                if let Some((u_ptr, u_col, u_val, diag_l, s_ls, _sw, _dl)) =
                    ops.assemble_large_upper_segment_major(&small_keep, &large_keep_global, 2_000_000, self.cfg.max_block_nnz / 2, pool)?
                {
                    let (is_exp, adj_opt) = eisenstat::is_expander_upper_with_adj(&u_ptr, &u_col);
                    if is_exp {
                        let t_es = Instant::now();
                        let s_ss = if !small_keep.is_empty() { ops.extract_small_s(&small_keep, pool)? } else { Vec::new() };
                        let es = EisenstatSsor::from_joint_large_upper_with_adj(
                            m,
                            small_keep,
                            large_keep_global,
                            &s_ss,
                            &s_ls,
                            u_ptr,
                            u_col,
                            u_val,
                            &diag_l,
                            adj_opt,
                            pool,
                        );
                        let nl_k = es.large_len();
                        let peeled_k = es.peeled_len();
                        let nnz_l = es.nnz_l();
                        let ks_es = es.small_len();
                        self.pre.eisenstat = Some(es);
                        self.pre.coupled = None;
                        self.pre.explicit_op = None;
                        self.large_fresh = true;
                        can_escalate = false;
                        eager_escalated = true;
                        if ctx.verbose >= 2 {
                            ctx.log(&format!(
                                "fixreg: eager block1 expander -> eisenstat-ssor (n={nl_k}, peeled={peeled_k}, nnz_l={nnz_l}, ks={ks_es}) in {:.4}s",
                                t_es.elapsed().as_secs_f64()
                            ));
                        }
                    }
                }
            }
        }
        // On banded `contig10` graphs (e.g. `fx_difficult`), eagerly build `BandBorderChol + Woodbury`
        // so single-shot exact solve avoids wasted un-escalated PCG matvecs before escalating.
        if can_escalate
            && self.cfg.sparse_chol
            && self.pre.joint.is_none()
            && self.pre.eisenstat.is_none()
            && nl_pre == 1
            && self.st.m_small <= 64
            && matches!(self.pre.large[0], BlockPrecond::Jacobi)
            && w > 0
            && ss0.iter().any(|&s| s > 0.0)
            && self.st.seg_contig10_bits(pool).is_some()
        {
            let ops = Ops { st: &self.st, ws: &self.ws };
            if self.pre.small.is_none() && self.st.m_small > 0 {
                self.pre.small = Some(small_factor(&ops, pool)?);
                self.small_fresh = true;
                small_fresh = true;
                defer = false;
            }
            let ns = self.st.blocks.len() - nl_pre;
            let blk = &self.st.blocks[ns];
            let small_keep: Vec<u32> = match &self.pre.small {
                Some(d) => d.keep().to_vec(),
                None => (0..self.st.m_small).filter(|&k| !self.ws.redundant[k]).map(|k| k as u32).collect(),
            };
            let large_keep_local = kept_levels(&ops, ns);
            let t_esc = Instant::now();
            if let Some(mut raw) =
                ops.assemble_block1_band_raw(ns, &large_keep_local, &small_keep, None, self.cfg.max_block_nnz, pool)?
            {
                ctx.check()?;
                let nnz_total = 2 * raw.upper_nnz + raw.n as u64;
                if let Some(f) = crate::precond::band_chol::BandBorderChol::try_from_band_raw(&raw)? {
                    let rebuild = if 8 * f.len_val() <= 16_000_000 {
                        0.25 * C_ASM * raw.seg_work as f64 + 0.5 * C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                    } else {
                        C_ASM * raw.seg_work as f64 + C_ASM_NNZ * nnz_total as f64 + C_FLOP_BLK * f.flops() + C_ENTRY * f.len_val() as f64
                    };
                    if ctx.verbose >= 2 {
                        ctx.log(&format!(
                            "fixreg: eager escalate block {ns} (G={}): E={} nnz={nnz_total} -> band-chol (nb={}, border={}, bw={}, eff_bw={}, flops={:.3e}) in {:.4}s",
                            blk.g,
                            raw.seg_work,
                            f.nb(),
                            f.border(),
                            f.raw_bw(),
                            f.eff_bw(),
                            f.flops(),
                            t_esc.elapsed().as_secs_f64()
                        ));
                    }
                    self.pre.large[0] = BlockPrecond::BandChol { keep: large_keep_local, f: Box::new(f), rebuild };
                    let s_ls_raw = std::mem::take(&mut raw.s_ls);
                    let precomputed = if !small_keep.is_empty() && self.pre.small.is_some() {
                        Some((ops.extract_small_s(&small_keep, pool)?, s_ls_raw))
                    } else {
                        None
                    };
                    attach_block1_coupled_band(
                        &ops,
                        &mut self.pre,
                        &mut self.scratch,
                        raw,
                        w,
                        f64::INFINITY,
                        multi_solve,
                        true,
                        precomputed,
                        pool,
                        ctx,
                    )?;
                    self.large_fresh = true;
                    can_escalate = false;
                    eager_escalated = true;
                }
            }
        }
        let eager_exact_woodbury =
            self.large_fresh && (self.st.m_small == 0 || small_fresh) && matches!(self.pre.coupled, Some(CoupledPrecond::Woodbury { .. }));
        if self.st.nb == 2
            && (w == 3 || (6..=12).contains(&w))
            && (w & 3) != 0
            && self.pre.joint.is_none()
            && self.pre.eisenstat.is_none()
            && !eager_exact_woodbury
            && m > 0
            && self.st.packed_nb2(pool).is_some()
        {
            let w_pad = (w + 3) & !3;
            let mut rhs_pad = par::AlignedF64::zeroed(m * w_pad, pool)?;
            let mut x_pad = par::AlignedF64::zeroed(m * w_pad, pool)?;
            let pack = |src_r: &[f64], src_x: &[f64], dst_r: &mut [f64], dst_x: &mut [f64]| {
                for (((sr, sx), dr), dx) in src_r
                    .chunks_exact(w)
                    .zip(src_x.chunks_exact(w))
                    .zip(dst_r.chunks_exact_mut(w_pad))
                    .zip(dst_x.chunks_exact_mut(w_pad))
                {
                    dr[..w].copy_from_slice(sr);
                    dx[..w].copy_from_slice(sx);
                }
            };
            if m <= CHUNK || pool.threads() <= 1 {
                pack(rhs, x, rhs_pad.as_mut_slice(), x_pad.as_mut_slice());
            } else {
                pool.install(|| {
                    rhs.par_chunks(CHUNK * w)
                        .zip(x.par_chunks(CHUNK * w))
                        .zip(rhs_pad.as_mut_slice().par_chunks_mut(CHUNK * w_pad))
                        .zip(x_pad.as_mut_slice().par_chunks_mut(CHUNK * w_pad))
                        .for_each(|(((sr, sx), dr), dx)| pack(sr, sx, dr, dx));
                });
            }
            let mut ss1_pad = vec![0.0f64; w_pad];
            let mut ss0_pad = vec![0.0f64; w_pad];
            ss1_pad[..w].copy_from_slice(ss1);
            ss0_pad[..w].copy_from_slice(ss0);
            let out_meta = {
                let mut sys = System {
                    ops: Ops { st: &self.st, ws: &self.ws },
                    pre: &mut self.pre,
                    scratch: &mut self.scratch,
                    w: w_pad,
                    multi_solve,
                    can_escalate,
                    large_fresh: self.large_fresh,
                    cfg: &self.cfg,
                    joint: &mut self.joint,
                    joint_built: false,
                    joint_refreshed: false,
                    small_deferred: defer,
                    small_built: false,
                    small_fresh,
                    small_known: self.small_work,
                };
                let (mut out, fres) = cg::pcg_with_residual(&mut sys, rhs_pad.as_slice(), x_pad.as_mut_slice(), w_pad, &ss1_pad, &ss0_pad, tol, maxiter, want_q_sym, pool, ctx)?;
                if eager_escalated {
                    out.escalated = true;
                }
                let q_opt = if want_q_sym {
                    q_from_fres(fres, x_pad.as_slice(), rhs_pad.as_slice(), w_pad)
                } else {
                    None
                };
                (out, sys.joint_built, sys.joint_refreshed, sys.small_built, sys.can_escalate, sys.large_fresh, q_opt)
            };
            let unpack = |src: &[f64], dst: &mut [f64]| {
                for (sx, dx) in src.chunks_exact(w_pad).zip(dst.chunks_exact_mut(w)) {
                    dx.copy_from_slice(&sx[..w]);
                }
            };
            if m <= CHUNK || pool.threads() <= 1 {
                unpack(x_pad.as_slice(), x);
            } else {
                pool.install(|| {
                    x_pad
                        .as_slice()
                        .par_chunks(CHUNK * w_pad)
                        .zip(x.par_chunks_mut(CHUNK * w))
                        .for_each(|(sx, dx)| unpack(sx, dx));
                });
            }
            return Ok(out_meta);
        }
        let mut sys = System {
            ops: Ops { st: &self.st, ws: &self.ws },
            pre: &mut self.pre,
            scratch: &mut self.scratch,
            w,
            multi_solve,
            can_escalate,
            large_fresh: self.large_fresh,
            cfg: &self.cfg,
            joint: &mut self.joint,
            joint_built: false,
            joint_refreshed: false,
            small_deferred: defer,
            small_built: false,
            small_fresh,
            small_known: self.small_work,
        };
        let (mut out, fres) = cg::pcg_with_residual(&mut sys, rhs, x, w, ss1, ss0, tol, maxiter, want_q_sym, pool, ctx)?;
        if eager_escalated {
            out.escalated = true;
        }
        let q_opt = if want_q_sym { q_from_fres(fres, x, rhs, w) } else { None };
        Ok((out, sys.joint_built, sys.joint_refreshed, sys.small_built, sys.can_escalate, sys.large_fresh, q_opt))
    }
}

enum RowsBuf<'a> {
    Mut(&'a mut [f64]),
    Mapped { rows: &'a [f64], map: &'a [u32] },
}

impl<'a> RowsBuf<'a> {
    fn as_slice(&self) -> &[f64] {
        match self {
            RowsBuf::Mut(z) => z,
            RowsBuf::Mapped { rows, .. } => rows,
        }
    }

    fn row_map(&self) -> Option<&[u32]> {
        match self {
            RowsBuf::Mut(_) => None,
            RowsBuf::Mapped { map, .. } => Some(map),
        }
    }
}

pub(crate) fn compute_schur_gram_impl(
    gram_raw_s: &[f64],
    b1_gram: &[f64],
    q_sym: &[f64],
    ss0: Option<&[f64]>,
    r: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    let mut gram_s = vec![0.0f64; r * r];
    for a in 0..r {
        let zero_a = ss0.is_some_and(|v| v[a] == 0.0);
        for b in a..r {
            let zero_b = ss0.is_some_and(|v| v[b] == 0.0);
            let v = if zero_a || zero_b {
                0.0
            } else {
                gram_raw_s[a * r + b] - b1_gram[a * r + b] - q_sym[a * r + b]
            };
            gram_s[a * r + b] = v;
            gram_s[b * r + a] = v;
        }
    }
    let safe_diag = (0..r).all(|j| {
        if ss0.is_some_and(|v| v[j] == 0.0) {
            return true;
        }
        let ss1_s = gram_raw_s[j * r + j] - b1_gram[j * r + j];
        ss1_s.is_finite()
            && ss1_s > 0.0
            && q_sym[j * r + j].is_finite()
            && q_sym[j * r + j] >= -1e-10 * ss1_s
            && gram_s[j * r + j].is_finite()
            && gram_s[j * r + j] > 0.0
            && gram_s[j * r + j] >= 1e-4 * gram_raw_s[j * r + j]
            && gram_s[j * r + j] >= 1e-4 * ss1_s
    });
    let safe_cs = safe_diag
        && (0..r).all(|a| {
            (a..r).all(|b| {
                let gab = gram_s[a * r + b];
                gab.is_finite() && gab * gab <= (1.0 + 1e-12) * gram_s[a * r + a] * gram_s[b * r + b]
            })
        });
    if safe_cs {
        let ss_s: Vec<f64> = (0..r).map(|j| gram_s[j * r + j]).collect();
        Some((gram_s, ss_s))
    } else {
        None
    }
}

/// Computes and validates the Schur-complemented within Gram matrix
/// `G_within = G_raw_s - B1_gram - Q_sym` under the positivity and Cauchy-Schwarz guards.
pub fn compute_schur_gram(
    gram_raw_s: &[f64],
    b1_gram: &[f64],
    q_sym: &[f64],
    ss0: Option<&[f64]>,
    r: usize,
) -> Option<(Vec<f64>, Vec<f64>)> {
    compute_schur_gram_impl(gram_raw_s, b1_gram, q_sym, ss0, r)
}

pub(crate) fn compact_rows_in_place(rows: &mut Vec<f64>, kept: &[u32], r: usize) {
    let n = kept.len();
    if r == 0 || n == 0 {
        rows.truncate(n * r);
        return;
    }
    let mut j0 = 0usize;
    while j0 < n {
        let k0 = kept[j0] as usize;
        let mut j1 = j0 + 1;
        while j1 < n && kept[j1] as usize == k0 + (j1 - j0) {
            j1 += 1;
        }
        if k0 != j0 {
            let run = j1 - j0;
            rows.copy_within(k0 * r..(k0 + run) * r, j0 * r);
        }
        j0 = j1;
    }
    rows.truncate(n * r);
}

fn compact_mapped_rows(src: &[f64], kept: &[u32], r: usize) -> Result<Vec<f64>, RfError> {
    let n = kept.len();
    if n == 0 || r == 0 {
        return Ok(Vec::new());
    }
    let mut out = par::take_f64_uninit(n * r)?;
    let out_ptr = out.as_mut_ptr().cast::<f64>();
    let mut j0 = 0usize;
    while j0 < n {
        let k0 = kept[j0] as usize;
        let mut j1 = j0 + 1;
        while j1 < n && kept[j1] as usize == k0 + (j1 - j0) {
            j1 += 1;
        }
        let run = j1 - j0;
        // SAFETY: `kept[j1 - 1] < src.len() / r` and `[j0 * r..(j0 + run) * r]` fits in `0..n * r`.
        unsafe {
            std::ptr::copy_nonoverlapping(src.as_ptr().add(k0 * r), out_ptr.add(j0 * r), run * r);
        }
        j0 = j1;
    }
    // SAFETY: every slot of `0..n * r` was written above.
    Ok(unsafe { par::assume_init(out) })
}

enum GramWeight<'a> {
    Unweighted,
    Slice(&'a [f64]),
    SelfWeights,
}

impl Absorber for FeSolver {
    fn n(&self) -> usize {
        self.st.n
    }

    fn row_order(&self) -> &[u32] {
        self.st.pi()
    }

    fn row_order_is_identity(&self) -> bool {
        self.st.pi_is_identity
    }

    fn weights(&self) -> Option<&[f64]> {
        self.ws.w_rows.as_deref()
    }

    fn set_weights(&mut self, w: Option<&[f64]>, pool: &Pool, ctx: &Ctx) -> Result<(), RfError> {
        if let Some(v) = w {
            if v.len() != self.st.n {
                return Err(RfError::InvalidInput("weights must be positive and finite".into()));
            }
            ctx.check()?;
            let mut t = Instant::now();
            let want_ratio = (self.pre.small.is_some() && self.st.m_small > 64) || self.pre.joint.is_some();
            let want_l1 = self.escalated || self.pre.joint.is_some();
            let want_drift = want_ratio || want_l1;
            // Fuse validation (`all_positive`), small-factor drift (`ratio_range`), and copying `v`
            // into `w_rows` into a single chunked pass over the rows, then reuse `self.ws` buffers.
            let prev = self.ws.w_rows.take();
            let dst = match prev {
                Some(mut b) if b.len() == v.len() => {
                    let check_chunk = |(oc, vc): (&mut [f64], &[f64])| -> (bool, f64, f64, f64, f64) {
                        let mut ok = true;
                        let (mut lo, mut hi, mut l1, mut ws) = (f64::INFINITY, 0.0f64, 0.0f64, 0.0f64);
                        for (o, &nv) in oc.iter_mut().zip(vc) {
                            ok &= nv.is_finite() && nv > 0.0;
                            if want_ratio {
                                let q = nv / *o;
                                lo = lo.min(q);
                                hi = hi.max(q);
                            }
                            if want_l1 {
                                l1 += (nv - *o).abs();
                                ws += *o;
                            }
                            *o = nv;
                        }
                        (ok, lo, hi, l1, ws)
                    };
                    let res: Vec<(bool, f64, f64, f64, f64)> = if v.len() <= CHUNK || pool.threads() <= 1 {
                        b.chunks_mut(CHUNK).zip(v.chunks(CHUNK)).map(check_chunk).collect()
                    } else {
                        pool.install(|| b.par_chunks_mut(CHUNK).zip(v.par_chunks(CHUNK)).map(check_chunk).collect())
                    };
                    if res.iter().any(|r| !r.0) {
                        return Err(RfError::InvalidInput("weights must be positive and finite".into()));
                    }
                    if want_drift && !v.is_empty() {
                        let (lo, hi, l1, ws) = res.iter().fold((f64::INFINITY, 0.0f64, 0.0f64, 0.0f64), |a, x| {
                            (a.0.min(x.1), a.1.max(x.2), a.2 + x.3, a.3 + x.4)
                        });
                        self.record_drift(
                            if want_ratio { hi / lo } else { 1.0 },
                            if want_l1 { l1 / ws.max(1e-300) } else { 0.0 },
                        );
                    }
                    b
                }
                _ => {
                    let mut u = par::alloc_uninit::<f64>(v.len())?;
                    if v.len() <= CHUNK || pool.threads() <= 1 {
                        let mut ok = true;
                        let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
                        for (o, &nv) in u.iter_mut().zip(v) {
                            ok &= nv.is_finite() && nv > 0.0;
                            if want_ratio {
                                lo = lo.min(nv);
                                hi = hi.max(nv);
                            }
                            o.write(nv);
                        }
                        if !ok {
                            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
                        }
                        if want_drift && !v.is_empty() {
                            self.record_drift(if want_ratio { hi / lo } else { 1.0 }, if want_l1 { f64::INFINITY } else { 0.0 });
                        }
                    } else {
                        let res: Vec<(bool, f64, f64)> = pool.install(|| {
                            u.par_chunks_mut(CHUNK)
                                .zip(v.par_chunks(CHUNK))
                                .map(|(oc, vc)| {
                                    let mut ok = true;
                                    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
                                    for (o, &nv) in oc.iter_mut().zip(vc) {
                                        ok &= nv.is_finite() && nv > 0.0;
                                        if want_ratio {
                                            lo = lo.min(nv);
                                            hi = hi.max(nv);
                                        }
                                        o.write(nv);
                                    }
                                    (ok, lo, hi)
                                })
                                .collect()
                        });
                        if res.iter().any(|r| !r.0) {
                            return Err(RfError::InvalidInput("weights must be positive and finite".into()));
                        }
                        if want_drift && !v.is_empty() {
                            let (lo, hi) = res.iter().fold((f64::INFINITY, 0.0f64), |a, x| (a.0.min(x.1), a.1.max(x.2)));
                            self.record_drift(if want_ratio { hi / lo } else { 1.0 }, if want_l1 { f64::INFINITY } else { 0.0 });
                        }
                    }
                    // SAFETY: every slot of `0..v.len()` was written above.
                    unsafe { par::assume_init(u) }
                }
            };
            refresh_weights(&self.st, &mut self.ws, Some(dst), pool)?;
            self.ws_ready = true;
            log_phase(ctx, &mut t, "set_weights");
        } else {
            self.ensure_ws_ready(pool, ctx)?;
            if self.ws.w_rows.is_none() {
                return Ok(());
            }
            ctx.check()?;
            let mut t = Instant::now();
            if self.pre.small.is_some() || self.pre.joint.is_some() || self.escalated {
                let ratio = ratio_range(self.ws.w_rows.as_deref(), None, pool);
                let l1 = if self.ws.w_rows.is_some() { f64::INFINITY } else { 0.0 };
                self.record_drift(ratio, l1);
            }
            refresh_weights(&self.st, &mut self.ws, None, pool)?;
            log_phase(ctx, &mut t, "set_weights");
        }
        self.mark_weights_changed();
        Ok(())
    }

    fn as_fe_solver(&self) -> Option<&FeSolver> {
        Some(self)
    }

    fn as_fe_solver_mut(&mut self) -> Option<&mut FeSolver> {
        Some(self)
    }

    fn set_multi_solve(&mut self, v: bool) {
        self.multi_solve_hint = v;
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
        let (info, _, _, _, _) = self.residualize_core(z, r, o, warm, false, None, None, pool, ctx)?;
        Ok(info)
    }

    fn residualize_ols(
        &mut self,
        z: &mut [f64],
        r: usize,
        o: &SolveOpts,
        want_col_stats: bool,
        w_raw: Option<&[f64]>,
        w_gram: Option<&[f64]>,
        write_back: bool,
        pool: &Pool,
        ctx: &Ctx,
    ) -> Result<OlsResidualize, RfError> {
        let (info, col_stats, gram, ss_res, _) = self.residualize_core(
            z,
            r,
            o,
            None,
            want_col_stats,
            w_raw,
            Some((w_gram.map_or(GramWeight::Unweighted, GramWeight::Slice), write_back, false)),
            pool,
            ctx,
        )?;
        Ok(OlsResidualize { info, col_stats, gram, ss_res })
    }

    fn fit_rows(&self, c: &FeCoefs, col: usize, pool: &Pool) -> Vec<f64> {
        debug_assert!(self.ws_ready);
        let v = c.col(col);
        let m = self.st.m;
        Ops { st: &self.st, ws: &self.ws }.fit_rows(&v[..m], &v[m..], pool)
    }

    fn term_values(&self, c: &FeCoefs, col: usize) -> Vec<Vec<f64>> {
        debug_assert!(self.ws_ready);
        let v = c.col(col);
        let st = &self.st;
        let (Some(elim), Some(norm)) = (st.fe1, self.norm_fe1) else { return Vec::new() };
        let nterms = st.blocks.len() + 1;
        let mut out: Vec<Vec<f64>> = vec![Vec::new(); nterms];
        // Level weights of every term: n1 for the eliminated one, n_r for the blocks.
        let mut lw: Vec<&[f64]> = vec![&[]; nterms];
        out[elim] = v[st.m..].to_vec();
        lw[elim] = &self.ws.n1;
        for blk in &st.blocks {
            out[blk.term] = v[blk.off..blk.off + blk.g].to_vec();
            lw[blk.term] = &self.ws.nr[blk.off..blk.off + blk.g];
        }
        // Normalization: every term but FE1 (`fe1_index`, not necessarily the eliminated term)
        // has weighted mean 0; FE1 absorbs the shifts.
        let mut shift = 0.0;
        for t in (0..nterms).filter(|&t| t != norm) {
            let mean: f64 = out[t].iter().zip(lw[t]).map(|(a, w)| a * w).sum::<f64>() / self.ws.sw;
            out[t].iter_mut().for_each(|a| *a -= mean);
            shift += mean;
        }
        out[norm].iter_mut().for_each(|a| *a += shift);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Session;
    use crate::api::{AbsorbTerm, FactorValues, Family, Prep, Vce, WeightKind};
    use crate::gather::gather_rows;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    fn normal(rng: &mut SplitMix64) -> f64 {
        let u1 = rng.next_f64().max(1e-300);
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * rng.next_f64()).cos()
    }

    fn make_3fe_session(n: usize, gs: [usize; 3], seed: u64, weighted: bool) -> (Session, Option<Vec<f64>>, Vec<f64>) {
        let mut rng = SplitMix64::new(seed);
        let factors: Vec<Vec<f64>> = gs.iter().map(|&g| (0..n).map(|_| (rng.next_u64() % g as u64) as f64).collect()).collect();
        let w = weighted.then(|| (0..n).map(|_| 0.5 + rng.next_f64()).collect::<Vec<f64>>());
        let prep = Prep {
            n,
            factors: factors.iter().map(|f| FactorValues::Num(f)).collect(),
            absorb: (0..3).map(|q| AbsorbTerm { factors: vec![q], intercept: true, slopes: vec![], save: false }).collect(),
            slope_vars: vec![],
            weights: w.as_deref(),
            weight_kind: if w.is_some() { WeightKind::Aweight } else { WeightKind::None },
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family: Family::Gaussian,
            y_for_sep: None,
            sep_fe: false,
        };
        let ctx = Ctx::quiet(4);
        let sess = Session::prepare(prep, &ctx).unwrap();
        let mut x_raw = Vec::with_capacity(n);
        for _ in 0..n {
            x_raw.push(normal(&mut rng));
        }
        (sess, w, x_raw)
    }

    #[test]
    fn nb2_jacobi_wave_system_bitwise_across_threads() {
        let n = 150_000;
        let (sess, _w, _) = make_3fe_session(n, [20_000, 10, 2_000], 2026, false);
        let n_kept = sess.n();
        let terms = sess.terms().to_vec();
        let weights = sess.weights();
        let mut rng = SplitMix64::new(2027);
        let cols: Vec<Vec<f64>> = (0..12)
            .map(|c| {
                let mut v: Vec<f64> = (0..n_kept).map(|_| normal(&mut rng) + (c as f64) * 0.1).collect();
                for t in &terms {
                    let eff: Vec<f64> = (0..t.g).map(|_| 0.5 * normal(&mut rng)).collect();
                    for i in 0..n_kept {
                        v[i] += eff[t.codes[i] as usize];
                    }
                }
                v
            })
            .collect();

        for small_limit in [0usize, 64usize] {
            let cfg = SolverConfig { small_limit, ..SolverConfig::default() };
            for &w in &[2usize, 6, 8, 12] {
                let refs: Vec<&[f64]> = cols[..w].iter().map(Vec::as_slice).collect();
                let run = |threads: usize| -> (Vec<u64>, Vec<u64>, usize) {
                    let ctx = Ctx::quiet(threads);
                    with_pool(threads, |pool| {
                        let mut fs = FeSolver::new(&terms, weights, n_kept, cfg.clone(), pool, &ctx).unwrap();
                        assert_eq!(fs.st.nb, 2);
                        assert!(fs.st.m > 1024);
                        if small_limit == 0 {
                            assert_eq!(fs.st.m_small, 0);
                        } else {
                            assert!(fs.st.m_small > 0 && fs.st.m_small <= 64);
                        }
                        let mut rows = gather_rows(fs.row_order(), &refs, pool).unwrap();
                        let opts = SolveOpts { tol: 1e-10, maxiter: 1000, want_coefs: true };
                        let info = fs.residualize(&mut rows, w, &opts, None, pool, &ctx).unwrap();
                        let coefs = info.coefs.unwrap();
                        assert!(info.iterations >= 2, "expected multi-iteration wave (w={w}, iters={})", info.iterations);
                        (
                            rows.iter().map(|v| v.to_bits()).collect(),
                            coefs.data.iter().map(|v| v.to_bits()).collect(),
                            info.iterations,
                        )
                    })
                    .unwrap()
                };
                let base = run(1);
                for &t in &[4usize, 8, 16] {
                    let other = run(t);
                    assert_eq!(base.2, other.2, "iters mismatch w={w} small_limit={small_limit} t={t}");
                    assert_eq!(base.0, other.0, "rows bits mismatch w={w} small_limit={small_limit} t={t}");
                    assert_eq!(base.1, other.1, "coefs bits mismatch w={w} small_limit={small_limit} t={t}");
                }
            }
        }
    }

    #[test]
    fn nb2_jacobi_wave_coupled_bitwise_across_threads() {
        let n = 150_000;
        let (sess, _w, _) = make_3fe_session(n, [20_000, 10, 2_000], 3030, false);
        let n_kept = sess.n();
        let terms = sess.terms().to_vec();
        let weights = sess.weights();
        let mut rng = SplitMix64::new(3031);
        let y_raw: Vec<f64> = (0..n_kept).map(|_| (rng.next_u64() % 5) as f64).collect();
        let eta_raw: Vec<f64> = (0..n_kept).map(|_| 0.2 * normal(&mut rng)).collect();
        let mu_raw: Vec<f64> = eta_raw.iter().map(|&e| e.exp()).collect();
        let x_cols: Vec<Vec<f64>> = (0..5).map(|_| (0..n_kept).map(|_| 0.5 * normal(&mut rng)).collect()).collect();

        for small_limit in [0usize, 64usize] {
            let cfg = SolverConfig { small_limit, ..SolverConfig::default() };
            for &k in &[1usize, 5usize] {
                let x_refs: Vec<&[f64]> = x_cols[..k].iter().map(Vec::as_slice).collect();
                let run = |threads: usize| -> (Vec<u64>, Vec<u64>, usize) {
                    let ctx = Ctx::quiet(threads);
                    with_pool(threads, |pool| {
                        let mut fs = FeSolver::new(&terms, weights, n_kept, cfg.clone(), pool, &ctx).unwrap();
                        assert_eq!(fs.st.nb, 2);
                        assert!(fs.st.m > 1024);
                        let ro = fs.row_order().to_vec();
                        let y = gather_rows(&ro, &[&y_raw], pool).unwrap();
                        let eta = gather_rows(&ro, &[&eta_raw], pool).unwrap();
                        let mu = gather_rows(&ro, &[&mu_raw], pool).unwrap();
                        let x_rows = gather_rows(&ro, &x_refs, pool).unwrap();
                        fs.set_weights(Some(&mu), pool, &ctx).unwrap();
                        let mut sc = Scratch::default();
                        let crhs = Ops { st: &fs.st, ws: &fs.ws }
                            .coupled_rhs(&y, &mu, None, &eta, None, false, &x_rows, k, &mut sc, pool)
                            .unwrap();
                        let sol = fs.solve_coupled_step(&crhs, k, 1e-8, 1000, false, 1.0, None, pool, &ctx).unwrap().unwrap();
                        assert!(!sol.exact && sol.iterations >= 2, "expected coupled wave PCG (k={k}, iters={})", sol.iterations);
                        (
                            sol.d_beta.iter().map(|v| v.to_bits()).collect(),
                            sol.d_gamma_r.iter().map(|v| v.to_bits()).collect(),
                            sol.iterations,
                        )
                    })
                    .unwrap()
                };
                let base = run(1);
                for &t in &[4usize, 8, 16] {
                    let other = run(t);
                    assert_eq!(base.2, other.2, "coupled iters mismatch k={k} small_limit={small_limit} t={t}");
                    assert_eq!(base.0, other.0, "d_beta bits mismatch k={k} small_limit={small_limit} t={t}");
                    assert_eq!(base.1, other.1, "d_gamma_r bits mismatch k={k} small_limit={small_limit} t={t}");
                }
            }
        }
    }

    #[test]
    fn coupled_schur_precond_stale_escalated_accuracy_and_bitwise() {
        // 3-FE panel where FE3 has band-like coupling (forcing joint/escalated factor) and X is
        // strongly correlated with FE2/FE3 so Block-LDU Schur preconditioning dominates blkdiag.
        let n = 40_000;
        let (sess, _w, _) = make_3fe_session(n, [4_000, 10, 400], 4040, false);
        let n_kept = sess.n();
        let terms = sess.terms().to_vec();
        let weights = sess.weights();
        let mut rng = SplitMix64::new(4041);
        let y_raw: Vec<f64> = (0..n_kept).map(|_| (rng.next_u64() % 6) as f64).collect();
        let eta1_raw: Vec<f64> = (0..n_kept).map(|_| 0.25 * normal(&mut rng)).collect();
        let mu1_raw: Vec<f64> = eta1_raw.iter().map(|&e| e.exp()).collect();
        // Slightly perturbed weights for the stale preconditioner solve (l1_drift ~ 0.02).
        let mu2_raw: Vec<f64> = mu1_raw.iter().map(|&m| m * (1.0 + 0.02 * normal(&mut rng)).max(0.5)).collect();
        // Construct X strongly correlated with FE3 (term 2) and FE2 (term 1).
        let fe1_codes = terms[1].codes.as_slice();
        let fe2_codes = terms[2].codes.as_slice();
        let x_cols: Vec<Vec<f64>> = (0..3)
            .map(|j| {
                (0..n_kept)
                    .map(|i| {
                        let f2 = ((fe2_codes[i] as usize + j * 13) % 17) as f64 / 17.0;
                        let f1 = ((fe1_codes[i] as usize + j * 3) % 10) as f64 / 10.0;
                        0.8 * f2 + 0.5 * f1 + 0.25 * normal(&mut rng)
                    })
                    .collect()
            })
            .collect();

        for &small_limit in &[64usize, 512usize] {
            let cfg = SolverConfig { small_limit, joint: JointPolicy::Always, ..SolverConfig::default() };
            for &k in &[1usize, 3usize] {
                let x_refs: Vec<&[f64]> = x_cols[..k].iter().map(Vec::as_slice).collect();
                let run = |threads: usize| -> (Vec<u64>, Vec<u64>, Vec<f64>, usize) {
                    let ctx = Ctx::quiet(threads);
                    with_pool(threads, |pool| {
                        let mut fs = FeSolver::new(&terms, weights, n_kept, cfg.clone(), pool, &ctx).unwrap();
                        if small_limit == 512 {
                            fs.small_upfront = true;
                        }
                        let ro = fs.row_order().to_vec();
                        let y = gather_rows(&ro, &[&y_raw], pool).unwrap();
                        let eta = gather_rows(&ro, &[&eta1_raw], pool).unwrap();
                        let mu1 = gather_rows(&ro, &[&mu1_raw], pool).unwrap();
                        let mu2 = gather_rows(&ro, &[&mu2_raw], pool).unwrap();
                        let x_rows = gather_rows(&ro, &x_refs, pool).unwrap();
                        // Build fresh exact factor (joint when small_limit=64, dense small when 512) at mu1.
                        fs.set_weights(Some(&mu1), pool, &ctx).unwrap();
                        let mut sc = Scratch::default();
                        let crhs1 = Ops { st: &fs.st, ws: &fs.ws }
                            .coupled_rhs(&y, &mu1, None, &eta, None, false, &x_rows, k, &mut sc, pool)
                            .unwrap();
                        let sol1 = fs.solve_coupled_step(&crhs1, k, 1e-10, 500, false, 1.0, None, pool, &ctx).unwrap().unwrap();
                        assert!(sol1.exact, "expected exact first solve (small_limit={small_limit})");
                        if small_limit == 64 {
                            assert!(fs.pre.joint.is_some(), "expected joint factor when small_limit=64");
                        } else {
                            assert!(fs.st.m_small == fs.st.m && fs.pre.small.is_some());
                        }
                        // Perturb weights to mu2 so factor is stale (triggers CoupledSystem + CoupledSchurPre).
                        fs.set_weights(Some(&mu2), pool, &ctx).unwrap();
                        assert!(wants_coupled_schur_pre(&fs.st, &fs.pre, k));
                        let crhs2 = Ops { st: &fs.st, ws: &fs.ws }
                            .coupled_rhs(&y, &mu2, None, &eta, None, false, &x_rows, k, &mut sc, pool)
                            .unwrap();
                        let sol2 = fs.solve_coupled_step(&crhs2, k, 1e-10, 500, false, 1.0, None, pool, &ctx).unwrap().unwrap();
                        assert!(!sol2.exact, "expected stale CoupledSystem PCG (small_limit={small_limit})");
                        // Also solve exact reference at mu2 with a fresh solver.
                        let mut fs_ref = FeSolver::new(&terms, weights, n_kept, cfg.clone(), pool, &ctx).unwrap();
                        if small_limit == 512 {
                            fs_ref.small_upfront = true;
                        }
                        fs_ref.set_weights(Some(&mu2), pool, &ctx).unwrap();
                        let sol_ref = fs_ref.solve_coupled_step(&crhs2, k, 1e-10, 500, false, 1.0, None, pool, &ctx).unwrap().unwrap();
                        assert!(sol_ref.exact);
                        let max_db = sol2
                            .d_beta
                            .iter()
                            .zip(&sol_ref.d_beta)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0.0f64, f64::max);
                        assert!(
                            max_db < 1e-8,
                            "small_limit={small_limit} k={k} stale CoupledSchurPre d_beta error {max_db:e} (iters={})",
                            sol2.iterations
                        );
                        assert!(
                            sol2.iterations <= 5,
                            "expected fast Block-LDU convergence on 2% drift (small_limit={small_limit} k={k}, iters={})",
                            sol2.iterations
                        );
                        (
                            sol2.d_beta.iter().map(|v| v.to_bits()).collect(),
                            sol2.d_gamma_r.iter().map(|v| v.to_bits()).collect(),
                            sol2.d_beta,
                            sol2.iterations,
                        )
                    })
                    .unwrap()
                };
                let base = run(1);
                for &t in &[4usize, 8, 16] {
                    let other = run(t);
                    assert_eq!(base.3, other.3, "schur coupled iters mismatch small_limit={small_limit} k={k} t={t}");
                    assert_eq!(base.0, other.0, "schur coupled d_beta bits mismatch small_limit={small_limit} k={k} t={t}");
                    assert_eq!(base.1, other.1, "schur coupled d_gamma_r bits mismatch small_limit={small_limit} k={k} t={t}");
                }
            }
        }
    }
}
