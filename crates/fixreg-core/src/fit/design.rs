//! Regressions on one residualized row block. Every regressor, target and residual of a linear
//! model (OLS, both IV stages, the auxiliary F, Wu-Hausman and Sargan regressions) is a linear
//! combination ("combo", one coefficient per block column) of the R columns of the block, so all
//! of them come from the block's weighted Gram matrix G = sum w*r r' and one further pass over the
//! rows evaluates every residual sum of squares at once.

use rayon::prelude::*;

use crate::error::RfError;
use crate::par::{self, CHUNK, Pool};
use crate::vcov::{self, chol_collin};

/// Column `c` of an R-column block as a combo.
pub(crate) fn unit(r: usize, c: usize) -> Vec<f64> {
    let mut v = vec![0.0; r];
    v[c] = 1.0;
    v
}

/// a'*G*b for combos a, b over the R x R Gram G.
pub(crate) fn cross(g: &[f64], r: usize, a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (i, &ai) in a.iter().enumerate().filter(|(_, v)| **v != 0.0) {
        let row = &g[i * r..(i + 1) * r];
        s += ai * b.iter().zip(row).filter(|(bj, _)| **bj != 0.0).map(|(bj, gij)| bj * gij).sum::<f64>();
    }
    s
}

/// Inverse of a symmetric k x k matrix, for unit diagonals so that it does not depend on the units of the
/// variables; if there is none, the Moore-Penrose inverse as numpy's `pinv` has it. Eigenvalues up to 1e-15 x
/// the largest magnitude count as zero.
pub(crate) fn pinv_sym(a: &[f64], k: usize) -> Vec<f64> {
    let units: Vec<f64> = (0..k).map(|i| if a[i * k + i] > 0.0 { a[i * k + i].sqrt() } else { 1.0 }).collect();
    let within = |units: &[f64]| {
        let scaled: Vec<f64> = (0..k * k).map(|p| a[p] / (units[p / k] * units[p % k])).collect();
        let (lambda, u) = crate::vcov::sym_eigen(&scaled, k);
        let cut = 1e-15 * lambda.iter().fold(0.0f64, |m, l| m.max(l.abs()));
        let mut inv = vec![0.0; k * k];
        for (e, &l) in lambda.iter().enumerate().filter(|(_, l)| l.abs() > cut) {
            for i in 0..k {
                let ui = u[i * k + e] / (l * units[i]);
                for j in 0..k {
                    inv[i * k + j] += ui * u[j * k + e] / units[j];
                }
            }
        }
        (lambda.iter().all(|l| l.abs() > cut), inv)
    };
    let (regular, inv) = within(&units);
    if regular { inv } else { within(&vec![1.0; k]).1 }
}

/// A least-squares fit of a target combo on design combos.
pub(crate) struct Reg {
    /// Per design column: removed for collinearity.
    pub excluded: Vec<bool>,
    /// Indices of the kept design columns.
    pub kept: Vec<usize>,
    /// (D'WD)^-1 over the kept columns (kept order, row-major).
    pub inv: Vec<f64>,
    /// Coefficients of the kept columns.
    pub coef: Vec<f64>,
    /// Residual combo: target - sum coef*design.
    pub resid: Vec<f64>,
}

/// A row block (`r` columns, weights `w`) and its weighted Gram matrix `g`.
pub(crate) struct Block<'a> {
    pub rows: &'a [f64],
    pub r: usize,
    pub w: Option<&'a [f64]>,
    pub g: &'a [f64],
    /// Decides the exclusions instead of `g` (pyfixest with weights: the unweighted Gram).
    pub g_collin: Option<&'a [f64]>,
    pub pool: &'a Pool<'a>,
}

impl<'a> Block<'a> {
    /// Whether the cross products of the columns behind `reg` lose too many digits.
    pub(crate) fn inflated(&self, design: &[Vec<f64>], reg: &Reg) -> bool {
        let m = reg.kept.len();
        reg.kept.iter().enumerate().any(|(a, &j)| cross(self.g, self.r, &design[j], &design[j]) * reg.inv[a * m + a] > vcov::INFLATED)
    }

    /// Inverse and coefficients of `target` on `design` from an orthonormal basis of its rows: the Gram
    /// matrix of nearly collinear columns has lost digits that the rows have.
    fn from_rows(&self, target: &[f64], design: &[&Vec<f64>]) -> Option<(Vec<f64>, Vec<f64>)> {
        let (r, m, n) = (self.r, design.len(), self.rows.len() / self.r);
        let combos: Vec<_> = design.iter().map(|d| sparse(d)).collect();
        let fill = |i: usize, a: &mut [f64]| {
            let row = &self.rows[i * r..(i + 1) * r];
            a.iter_mut().zip(&combos).for_each(|(a, d)| *a = eval(row, d));
            self.w.map_or(1.0, |w| w[i])
        };
        let g: Vec<f64> = design.iter().flat_map(|a| design.iter().map(|b| cross(self.g, r, a, b))).collect();
        let basis = vcov::Basis::new(&g, m, &vec![false; m], n, fill, self.pool)?;
        let target = sparse(target);
        let xy = par::sum_chunks(self.pool, n, CHUNK, m, |range, acc| {
            let mut a = vec![0.0; m];
            for i in range {
                let wy = fill(i, &mut a) * eval(&self.rows[i * r..(i + 1) * r], &target);
                basis.turn(&mut a);
                acc.iter_mut().zip(&a).for_each(|(s, a)| *s += wy * a);
            }
        });
        let product = |a: &[f64], x: &[f64]| -> Vec<f64> { a.chunks_exact(m).map(|row| row.iter().zip(x).map(|(a, x)| a * x).sum()).collect() };
        let coef = product(basis.matrices().0, &product(&basis.inner, &xy));
        Some((basis.back(&basis.inner, m, &[]).0, coef))
    }
}

/// Regresses `target` on `design` with fixest's collinearity rule; on the rows of the block if `careful` or
/// where the Gram matrix is not enough.
pub(crate) fn regress(block: &Block, target: &[f64], design: &[Vec<f64>], tol: f64, careful: bool) -> Result<Reg, RfError> {
    let (g, r) = (block.g, block.r);
    let k = design.len();
    let gram = |g: &[f64], cols: &[usize]| -> Vec<f64> { cols.iter().flat_map(|&a| cols.iter().map(move |&b| cross(g, r, &design[a], &design[b]))).collect() };
    let all: Vec<usize> = (0..k).collect();
    let (excluded, inv) = match block.g_collin {
        Some(gc) => {
            let (excluded, _) = chol_collin(&gram(gc, &all), k, tol);
            let kept: Vec<usize> = all.iter().copied().filter(|&j| !excluded[j]).collect();
            let (singular, inv) = chol_collin(&gram(g, &kept), kept.len(), f64::MIN_POSITIVE);
            if singular.contains(&true) {
                return Err(RfError::InvalidInput("the weighted cross-product of the regressors is singular".into()));
            }
            (excluded, inv)
        }
        None => chol_collin(&gram(g, &all), k, tol),
    };
    let kept: Vec<usize> = all.into_iter().filter(|&j| !excluded[j]).collect();
    let m = kept.len();
    let xty: Vec<f64> = kept.iter().map(|&a| cross(g, r, &design[a], target)).collect();
    let coef: Vec<f64> = (0..m).map(|a| (0..m).map(|b| inv[a * m + b] * xty[b]).sum()).collect();
    let mut reg = Reg { excluded, kept, inv, coef, resid: target.to_vec() };
    if m > 0 && (careful || block.inflated(design, &reg)) {
        let kept: Vec<&Vec<f64>> = reg.kept.iter().map(|&j| &design[j]).collect();
        if let Some((inv, coef)) = block.from_rows(target, &kept) {
            (reg.inv, reg.coef) = (inv, coef);
        }
    }
    for (&j, &c) in reg.kept.iter().zip(&reg.coef) {
        reg.resid.iter_mut().zip(&design[j]).for_each(|(v, d)| *v -= c * d);
    }
    Ok(reg)
}

/// Nonzero entries of a combo (the per-row evaluation skips the zeros).
pub(crate) fn sparse(a: &[f64]) -> Vec<(usize, f64)> {
    a.iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(j, &v)| (j, v)).collect()
}

/// row*a for a sparse combo.
#[inline]
pub(crate) fn eval(row: &[f64], a: &[(usize, f64)]) -> f64 {
    a.iter().map(|&(j, v)| v * row[j]).sum()
}

/// Sums of one residual pass.
pub(crate) struct PassSums {
    /// sum w*v^2 per combo.
    pub wss: Vec<f64>,
    /// sum v^2 per combo (unweighted).
    pub uss: Vec<f64>,
    /// sum (v - vbar)^2 (unweighted) of the `centered` combo.
    pub centered: f64,
}

/// Chunk partials: weighted and unweighted sums of squares per combo, plus count, mean and M2 of
/// the centered combo (merged with Chan's formula in chunk order).
struct Part {
    wss: Vec<f64>,
    uss: Vec<f64>,
    count: f64,
    mean: f64,
    m2: f64,
}

/// Output buffer written at scattered indices from parallel chunks.
#[derive(Clone, Copy)]
struct Scatter(*mut f64);
// SAFETY: every index is written by exactly one chunk (see `residual_pass`).
unsafe impl Send for Scatter {}
unsafe impl Sync for Scatter {}

/// Chunk partials of rows `row0..` (`rows` holds just the chunk); the values of each stored
/// combo `(c, buf)` go to `buf[order[row]]`.
#[allow(clippy::too_many_arguments)]
fn chunk_part(rows: &[f64], r: usize, row0: usize, w: Option<&[f64]>, combos: &[Vec<(usize, f64)>], centered: Option<usize>, out: &[(usize, Scatter)], order: &[u32]) -> Part {
    let nr = rows.len() / r;
    let mut p = Part { wss: vec![0.0; combos.len()], uss: vec![0.0; combos.len()], count: nr as f64, mean: 0.0, m2: 0.0 };
    let mut sum_c = 0.0;
    for (o, row) in rows.chunks_exact(r).enumerate() {
        let wi = w.map_or(1.0, |w| w[row0 + o]);
        for (c, a) in combos.iter().enumerate() {
            let v = eval(row, a);
            p.wss[c] += wi * v * v;
            p.uss[c] += v * v;
            if centered == Some(c) {
                sum_c += v;
            }
            for (_, buf) in out.iter().filter(|(s, _)| *s == c) {
                // SAFETY: `order` is a permutation of the rows and the buffers have n entries,
                // so this chunk is the only writer of this index.
                unsafe { *buf.0.add(order[row0 + o] as usize) = v };
            }
        }
    }
    if let Some(c) = centered {
        p.mean = sum_c / p.count;
        p.m2 = rows.chunks_exact(r).map(|row| (eval(row, &combos[c]) - p.mean).powi(2)).sum();
    }
    p
}

/// One pass over the row block (row order): sum w*v^2 and sum v^2 for every combo v, the centered
/// unweighted sum of squares of combo `centered`, and the values of the `store` combos (combo
/// index, output buffer of n entries) written in kept order (row k goes to `row_order[k]`).
/// Fixed chunks, combined in chunk order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn residual_pass(
    rows: &[f64],
    r: usize,
    w: Option<&[f64]>,
    combos: &[Vec<f64>],
    centered: Option<usize>,
    store: Vec<(usize, &mut [f64])>,
    row_order: &[u32],
    pool: &Pool,
) -> PassSums {
    let sp: Vec<Vec<(usize, f64)>> = combos.iter().map(|c| sparse(c)).collect();
    let n = rows.len() / r;
    assert!(row_order.len() == n && store.iter().all(|(_, b)| b.len() == n), "residual_pass: output sizes");
    let out: Vec<(usize, Scatter)> = store.into_iter().map(|(c, b)| (c, Scatter(b.as_mut_ptr()))).collect();
    let parts: Vec<Part> = pool.install(|| {
        (0..par::n_chunks(n, CHUNK))
            .into_par_iter()
            .map(|c| {
                let range = par::chunk_range(c, n, CHUNK);
                chunk_part(&rows[range.start * r..range.end * r], r, range.start, w, &sp, centered, &out, row_order)
            })
            .collect()
    });
    let mut wss = vec![0.0; combos.len()];
    let mut uss = vec![0.0; combos.len()];
    let (mut count, mut mean, mut m2) = (0.0, 0.0, 0.0);
    for p in parts {
        wss.iter_mut().zip(&p.wss).for_each(|(a, b)| *a += b);
        uss.iter_mut().zip(&p.uss).for_each(|(a, b)| *a += b);
        let tot = count + p.count;
        let d = p.mean - mean;
        m2 += p.m2 + d * d * count * p.count / tot;
        mean += d * p.count / tot;
        count = tot;
    }
    PassSums { wss, uss, centered: m2 }
}
