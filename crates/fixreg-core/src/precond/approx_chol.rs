//! Approximate Cholesky of a block Laplacian (plan D5 (b) 2) via `approx-chol` 0.6.0
//! (`Config::default()`, seed 0). Solves return the zero-mean solution per connected block.

use std::sync::Mutex;

use crate::error::RfError;
use crate::operator::Csr;

pub struct ApproxChol {
    factor: approx_chol::Factor<f64>,
    n: usize,
    nnz: usize,
    pool: Mutex<Vec<Vec<f64>>>,
}

impl ApproxChol {
    pub fn factor(a: &Csr) -> Result<ApproxChol, RfError> {
        let csr = approx_chol::CsrRef::new(&a.ptr, &a.col, &a.val, a.n as u32)
            .map_err(|e| RfError::Internal(format!("approx-chol input: {e}")))?;
        let factor = approx_chol::factorize(csr).map_err(|e| RfError::Internal(format!("approx-chol: {e}")))?;
        Ok(ApproxChol { factor, n: a.n, nnz: a.val.len(), pool: Mutex::new(Vec::new()) })
    }

    pub fn nnz(&self) -> usize {
        self.nnz
    }

    pub(crate) fn pop_buf(&self, len: usize) -> Vec<f64> {
        let mut p = self.pool.lock().expect("approx-chol pool mutex");
        if let Some(pos) = p.iter().position(|v| v.len() >= len) {
            let mut v = p.swap_remove(pos);
            v.resize(len, 0.0);
            return v;
        }
        match p.pop() {
            Some(mut v) => {
                v.resize(len, 0.0);
                v
            }
            None => vec![0.0; len],
        }
    }

    pub(crate) fn push_buf(&self, v: Vec<f64>) {
        self.pool.lock().expect("approx-chol pool mutex").push(v);
    }

    /// Solves one column (`rhs` holds the `n` kept coordinates) and returns a pooled work buffer
    /// whose first `n` elements hold the solution; caller should return it via `push_buf`.
    pub(crate) fn solve_into_pooled(&self, rhs: &[f64]) -> Vec<f64> {
        let mut work = self.pop_buf(self.factor.n());
        self.factor.solve_into(&rhs[..self.n], &mut work).expect("factor dimension");
        work
    }

    /// Solves one column in place (`col` holds the kept coordinates of the block).
    pub fn solve_col(&self, col: &mut [f64]) {
        let work = self.solve_into_pooled(col);
        col[..self.n].copy_from_slice(&work[..self.n]);
        self.push_buf(work);
    }
}
