//! Which columns the fixed effects explain. All that is left of such a column net of them is rounding. In any
//! other what is left is what the model is about, however little it is next to the column's mean.

use crate::absorber::{Absorber, FeCoefs, SolveOpts};
use crate::api::Ctx;
use crate::error::RfError;
use crate::par::{self, CHUNK, Pool};
use crate::stats::ColStats;

/// Share of a column's sum of squares that rounding can leave. Numbers once held in single precision, as Stata
/// and many files do, leave up to 6e-16, and the solver 1e-16. As these grow with the column's mean, a rule about
/// the variation around the mean alone would take them for variation.
const ROUNDING_LEFT: f64 = 4e-14;

/// Sums of squares of columns before the fixed effects are taken out.
pub(crate) struct Sizes {
    /// As they are.
    pub(crate) raw: Vec<f64>,
    /// Net of their means, or as they are if the fixed effects do not include a constant.
    pub(crate) net: Vec<f64>,
}

impl Sizes {
    pub(crate) fn of(cs: &ColStats, intercept: bool) -> Sizes {
        let share = |(net, raw): (&f64, &f64)| if intercept { net / raw } else { 1.0 };
        Sizes { raw: cs.sumsq.clone(), net: cs.sumsq.iter().zip(cs.wss.iter().zip(&cs.wss_unc).map(share)).map(|(s, share)| s * share).collect() }
    }

    /// reghdfe's rule (`check_collinear_with_fe`): next to nothing is left of the sum of squares, `tol`. A
    /// missing ratio is no yes: the sweep then drops the column.
    fn little(&self, left: &[f64], j: usize, tol: f64) -> bool {
        left[j] / self.raw[j] <= tol
    }

    /// Whether that is due to the mean only.
    fn hidden_by_mean(&self, left: &[f64], j: usize, tol: f64) -> bool {
        self.little(left, j, tol) && left[j] > tol * self.net[j] && left[j] > ROUNDING_LEFT * self.raw[j]
    }

    /// Per column with the sum of squares `left` net of the fixed effects, whether they explain it.
    pub(crate) fn explained(&self, left: &[f64], tol: f64) -> Vec<bool> {
        (0..left.len()).map(|j| self.little(left, j, tol) && !self.hidden_by_mean(left, j, tol)).collect()
    }

    /// The columns that are not explained but have a mean so large that they were solved with too few digits:
    /// for [`solve_again`].
    pub(crate) fn hidden(&self, left: &[f64], tol: f64) -> Vec<usize> {
        (0..left.len()).filter(|&j| self.hidden_by_mean(left, j, tol)).collect()
    }
}

/// Solves the columns `cols` of the residualized `rows` (n x r) again, now that their means are gone, and adds
/// to the `coefs` of the fixed effects.
#[allow(clippy::too_many_arguments)]
pub(crate) fn solve_again(
    absorber: &mut dyn Absorber,
    rows: &mut [f64],
    r: usize,
    cols: &[usize],
    opts: &SolveOpts,
    coefs: Option<&mut FeCoefs>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    let q = cols.len();
    let mut some: Vec<f64> = rows.chunks_exact(r).flat_map(|row| cols.iter().map(|&j| row[j])).collect();
    let info = absorber.residualize(&mut some, q, opts, None, pool, ctx)?;
    for (row, new) in rows.chunks_exact_mut(r).zip(some.chunks_exact(q)) {
        cols.iter().zip(new).for_each(|(&j, v)| row[j] = *v);
    }
    if let (Some(all), Some(more)) = (coefs, info.coefs) {
        for (row, more) in all.data.chunks_exact_mut(r).zip(more.data.chunks_exact(q)) {
            cols.iter().zip(more).for_each(|(&j, v)| row[j] += *v);
        }
    }
    Ok(())
}

/// Sums of squares of the columns of `rows` (n x r).
pub(crate) fn squares(rows: &[f64], r: usize, pool: &Pool) -> Vec<f64> {
    par::sum_chunks(pool, rows.len() / r, CHUNK, r, |range, acc| {
        for row in rows[range.start * r..range.end * r].chunks_exact(r) {
            acc.iter_mut().zip(row).for_each(|(s, v)| *s += v * v);
        }
    })
}

/// For the rules of fixest and pyfixest, which look at what is `left` of a column (sum of squares) and not at
/// the column (`raw`): 0 for the residualized columns that the fixed effects explain, so that no rounding is
/// taken for a regressor, and digits for those with a large mean. Returns the explained columns, or None if
/// nothing was amiss. Column 0, the outcome, stays as it is: its rounding makes coefficients of that size.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle(
    absorber: &mut dyn Absorber,
    rows: &mut [f64],
    r: usize,
    raw: &[f64],
    left: &[f64],
    opts: &SolveOpts,
    coefs: Option<&mut FeCoefs>,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Option<Vec<usize>>, RfError> {
    const FEW_DIGITS: f64 = 1e-9;
    let few: Vec<usize> = (0..r).filter(|&j| left[j] > 0.0 && left[j] <= FEW_DIGITS * raw[j]).collect();
    if few.is_empty() {
        return Ok(None);
    }
    solve_again(absorber, rows, r, &few, opts, coefs, pool, ctx)?;
    let left = squares(rows, r, pool);
    let explained: Vec<usize> = few.into_iter().filter(|&j| only_rounding(left[j], raw[j])).collect();
    for row in rows.chunks_exact_mut(r) {
        explained.iter().filter(|&&j| j > 0).for_each(|&j| row[j] = 0.0);
    }
    Ok(Some(explained))
}

/// Whether rounding is all that is `left` of the sum of squares `raw`.
pub(crate) fn only_rounding(left: f64, raw: f64) -> bool {
    left <= ROUNDING_LEFT * raw
}
