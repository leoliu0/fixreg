//! 2SLS in terms of an orthonormal basis. The formulas in `iv.rs` invert the cross products of the
//! instruments and with these those of the fitted regressors, and lose digits twice where regressors or
//! instruments are nearly collinear. Then the rows are replaced: by Z' = Z Tz for the instruments and exogenous
//! regressors Z = [inst, exog], where Tz makes them orthonormal and mixes exogenous regressors with one
//! another only; and by D' = D - E' C for the endogenous regressors D, net of the exogenous ones E'. Fit
//! and tests are the same; [`Turn`] leads back from the estimates.

use rayon::prelude::*;

use super::dense::M;
use crate::par::{self, CHUNK, Pool};
use crate::vcov::{self, Basis};

pub(crate) struct Turn {
    /// b = Jx b' for the coefficients of X = [endog, exog].
    jx: M,
    /// Coefficients on Z: Tz times those on Z'; and Tz^-1.
    tz: M,
    tz_inv: M,
    /// First stages: D on Z' has the coefficients of D' and C on E'. C over Z' (0 for the instruments) x endog.
    c: M,
}

/// A V A'.
fn around(a: &M, v: &M) -> M {
    let mut out = a.mul(v).mul(&a.t());
    out.symmetrize();
    out
}

impl Turn {
    /// Whether the cross products `g` of the columns `cols` lose too many digits.
    pub(crate) fn needed(g: &M, cols: &[usize]) -> bool {
        let g = g.pick(cols, cols);
        !cols.is_empty() && vcov::inflation(&g.d, &super::dense::spd_inv(&g).d, cols.len(), &[], 0.0) > vcov::INFLATED
    }

    /// Replaces the columns of `rows` (N x r) with the cross products `g`: `en` endogenous, `ex` exogenous
    /// (`cons`: the constant, if it is among them), `iz` instruments. None, and no change, if the
    /// instruments are not linearly independent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(rows: &mut [f64], g: &M, en: &[usize], ex: &[usize], iz: &[usize], cons: Option<usize>, w: impl Fn(usize) -> f64 + Sync, pool: &Pool) -> Option<Turn> {
        let r = g.r;
        let (k1, k2, l) = (en.len(), ex.len(), iz.len() + ex.len());
        // The constant comes first: it takes the means out of the others.
        let order: Vec<usize> = ex.iter().filter(|c| Some(**c) == cons).chain(ex.iter().filter(|c| Some(**c) != cons)).chain(iz).copied().collect();
        let place = |c: usize| order.iter().position(|&o| o == c).expect("a column of Z");
        let n = rows.len() / r;
        let basis = Basis::new(
            &g.pick(&order, &order).d,
            l,
            &vec![false; l],
            n,
            |i, a| {
                a.iter_mut().zip(&order).for_each(|(a, &c)| *a = rows[i * r + c]);
                w(i)
            },
            pool,
        )?;
        let turned = |row: &[f64], z: &mut [f64]| {
            z.iter_mut().zip(&order).for_each(|(z, &c)| *z = row[c]);
            basis.turn(z);
        };
        // E'WD, by place of the exogenous regressor (they come first).
        let shares = par::sum_chunks(pool, n, CHUNK, k2 * k1, |range, acc| {
            let mut z = vec![0.0; l];
            for i in range {
                let row = &rows[i * r..(i + 1) * r];
                turned(row, &mut z);
                for (a, z) in z[..k2].iter().enumerate() {
                    let wz = w(i) * z;
                    acc[a * k1..(a + 1) * k1].iter_mut().zip(en).for_each(|(s, &c)| *s += wz * row[c]);
                }
            }
        });
        pool.install(|| {
            rows.par_chunks_mut(CHUNK * r).for_each(|rows| {
                let mut z = vec![0.0; l];
                for row in rows.chunks_exact_mut(r) {
                    turned(row, &mut z);
                    order.iter().zip(&z).for_each(|(&c, z)| row[c] = *z);
                    for (j, &c) in en.iter().enumerate() {
                        row[c] -= z[..k2].iter().enumerate().map(|(a, z)| z * shares[a * k1 + j]).sum::<f64>();
                    }
                }
            })
        });
        let zcols: Vec<usize> = iz.iter().chain(ex).copied().collect();
        let (t, u) = basis.matrices();
        let of = |m: &[f64]| M::from_fn(l, l, |a, b| m[place(zcols[a]) * l + place(zcols[b])]);
        let (tz, tz_inv) = (of(t), of(u));
        let l1 = iz.len();
        let c = M::from_fn(l, k1, |a, j| if a < l1 { 0.0 } else { shares[place(zcols[a]) * k1 + j] });
        let back = tz.mul(&c);
        let jx = M::from_fn(k1 + k2, k1 + k2, |a, b| match (a < k1, b < k1) {
            (true, _) => f64::from(u8::from(a == b)),
            (false, true) => -back.at(l1 + a - k1, b),
            (false, false) => tz.at(l1 + a - k1, l1 + b - k1),
        });
        Some(Turn { jx, tz, tz_inv, c })
    }

    /// Coefficients of X = [endog, exog] and their variance.
    pub(crate) fn coefs(&self, b: &[f64]) -> Vec<f64> {
        self.jx.mul(&M::col(b)).d
    }
    pub(crate) fn variance(&self, v: &M) -> M {
        around(&self.jx, v)
    }

    /// b = Jx b', row by row, for a hypothesis about b.
    pub(crate) fn jx(&self) -> &[f64] {
        &self.jx.d
    }

    /// Coefficients of the first stage of endogenous regressor `j` over Z, and their variance; the latter is
    /// also that of a weighting matrix, an inverse of moments of Z.
    pub(crate) fn first(&self, j: usize, b: &[f64]) -> Vec<f64> {
        let b: Vec<f64> = b.iter().enumerate().map(|(a, b)| b + self.c.at(a, j)).collect();
        self.tz.mul(&M::col(&b)).d
    }
    pub(crate) fn weighting(&self, v: &M) -> M {
        around(&self.tz, v)
    }

    /// Second moments of Z from those of Z'.
    pub(crate) fn moments(&self, s: &M) -> M {
        around(&self.tz_inv.t(), s)
    }

    /// What the columns of Z' count in the row sums of Z.
    pub(crate) fn row_sums(&self) -> Vec<f64> {
        (0..self.tz_inv.r).map(|a| (0..self.tz_inv.c).map(|b| self.tz_inv.at(a, b)).sum()).collect()
    }
}
