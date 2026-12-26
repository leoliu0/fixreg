//! Slope variables in a basis of each level that rounding does not spoil.
//!
//! The values of a slope variable can be large next to their variation within a level (a calendar
//! year, a price index), and those of several slopes nearly proportional (a year and its square).
//! Their columns are then close to multiples of the level's intercept or of each other, and what
//! tells them apart is lost in cross products, where it enters squared: the slope would silently
//! drop out of the model. Everything that forms such cross products therefore works with
//!
//! `z_j = x_j - origin_j - sum_{i < j} on_ji z_i`
//!
//! in each level where this is needed, which spans the same columns. The constant may be taken out
//! of a term with an intercept, and of the levels of a slope-only term that are unions of levels of
//! an intercept term. Coefficients are converted back with [`to_raw`].
//!
//! Elsewhere the slopes of a variable that hardly varies next to its mean nearly contain a constant.
//! If other fixed effects contain it, together they contain the difference too, which may be lost:
//! [`InBases::faint`] holds such vectors, and the solver refuses a model if it does not absorb them.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::error::RfError;
use crate::leverage::FeCols;
use crate::par::{CHUNK, Pool, alloc_vec};
use crate::session::Term;
use crate::slopes::sorted_offsets;
use crate::structure::scatter_by_code;

/// A slope of which no more than this share of its size (root mean square) is left net of the
/// intercept and the slopes before it consists of the rounding errors of its values.
const NOISE: f64 = 1e-13;
/// Several slopes are left as they are in levels where each keeps this share of its sum of squares
/// net of the intercept and the slopes before it.
const APART: f64 = 0.01;
/// Mean square of what is left of a constant net of the slopes below which it may be lost: a mean of
/// 10,000 times the variation.
const FAINT: f64 = 1e-8;

/// The basis of the slopes of one term.
pub(crate) struct LevelBasis {
    ns: usize,
    /// `[level * ns + j]`
    origin: Vec<f64>,
    /// `[(level * ns + j) * ns + i]`, i < j
    on: Vec<f64>,
    /// Nothing but rounding errors is left of the slope: `z_j` is 0. `[level * ns + j]`
    flat: Vec<bool>,
    /// For a slope-only term, the intercept term that contains the constants of its levels, and its
    /// level for each of theirs (`u32::MAX`: several).
    host: Option<(usize, Vec<u32>)>,
}

/// One level: its values, slope by slope.
#[derive(Default)]
struct Level {
    z: Vec<Vec<f64>>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

impl Level {
    fn fill(&mut self, slopes: &[&[f64]], rows: &[u32]) {
        self.z.resize(slopes.len(), Vec::new());
        for (z, x) in self.z.iter_mut().zip(slopes) {
            z.clear();
            z.extend(rows.iter().map(|&i| x[i as usize]));
        }
    }

    /// Finds the basis (`origin`, `on` and `flat` start out as 0) and leaves the values in it. With
    /// `constant` it may use the level's intercept. False: the slopes are fine as they are.
    fn orthogonalize(&mut self, constant: bool, origin: &mut [f64], on: &mut [f64], flat: &mut [bool]) -> bool {
        let ns = self.z.len();
        let len = self.z[0].len() as f64;
        if ns == 1 {
            // Values of one sign, the largest at most twice the smallest: differences from their
            // mean have no rounding error.
            let [lo, hi] = self.z[0].iter().fold([f64::INFINITY, f64::NEG_INFINITY], |[lo, hi], &v| [lo.min(v), hi.max(v)]);
            let near = if lo > 0.0 { hi <= 2.0 * lo } else { hi < 0.0 && lo >= 2.0 * hi };
            if !constant || !near {
                return false;
            }
            origin[0] = (self.z[0].iter().map(|v| v / len).sum::<f64>()).clamp(lo, hi);
            flat[0] = hi - lo <= NOISE * hi.abs().max(lo.abs());
            self.z[0].iter_mut().for_each(|v| *v -= origin[0]);
            return true;
        }
        let mut needed = false;
        for j in 0..ns {
            let (before, rest) = self.z.split_at_mut(j);
            let z = &mut rest[0];
            let all = dot(z, z);
            if all == 0.0 {
                continue;
            }
            for _ in 0..2 {
                if constant {
                    let mean = z.iter().sum::<f64>() / len;
                    z.iter_mut().for_each(|v| *v -= mean);
                    origin[j] += mean;
                }
                for (i, b) in before.iter().enumerate().filter(|&(i, _)| !flat[i]) {
                    let ss = dot(b, b);
                    if ss > 0.0 {
                        let r = dot(b, z) / ss;
                        z.iter_mut().zip(b).for_each(|(v, b)| *v -= r * b);
                        on[j * ns + i] += r;
                    }
                }
            }
            let left = dot(z, z);
            flat[j] = left <= NOISE * NOISE * all;
            needed |= left < APART * all;
        }
        needed
    }

    /// What is left of a constant net of the slopes, which are orthogonal.
    fn constant_left(&self, flat: &[bool]) -> Vec<f64> {
        let mut r = vec![1.0; self.z[0].len()];
        for _ in 0..2 {
            for (z, _) in self.z.iter().zip(flat).filter(|&(_, flat)| !flat) {
                let ss = dot(z, z);
                if ss > 0.0 {
                    let c = dot(z, &r) / ss;
                    r.iter_mut().zip(z).for_each(|(r, z)| *r -= c * z);
                }
            }
        }
        r
    }
}

/// A number as the sum of two, with 32 digits.
#[derive(Clone, Copy)]
struct Twofold(f64, f64);

impl Twofold {
    fn sum(a: f64, b: f64) -> Twofold {
        let s = a + b;
        let t = s - a;
        Twofold(s, (a - (s - t)) + (b - t))
    }

    fn plus(self, o: Twofold) -> Twofold {
        let (s, t) = (Twofold::sum(self.0, o.0), Twofold::sum(self.1, o.1));
        let u = Twofold::sum(s.0, s.1 + t.0);
        Twofold::sum(u.0, u.1 + t.1)
    }

    fn times(self, o: Twofold) -> Twofold {
        let p = self.0 * o.0;
        Twofold::sum(p, self.0.mul_add(o.0, -p) + (self.0 * o.1 + self.1 * o.0))
    }

    fn over(self, o: Twofold) -> Twofold {
        let q = self.0 / o.0;
        let rest = self.plus(o.times(Twofold(-q, 0.0)));
        Twofold::sum(q, rest.0 / o.0)
    }

    fn dot(a: &[Twofold], b: &[Twofold]) -> Twofold {
        a.iter().zip(b).fold(Twofold(0.0, 0.0), |s, (&a, &b)| s.plus(a.times(b)))
    }
}

/// Whether one of the `columns` (values of the rows of a level) differs from a combination of those before it, but by
/// so little that this counts as rounding errors ([`NOISE`]).
fn lost_in_rounding(columns: &[Vec<f64>]) -> bool {
    let mut distinct: Vec<Vec<f64>> = Vec::new();
    for i in 0..columns[0].len() {
        if distinct.len() > columns.len() {
            break;
        }
        let row: Vec<f64> = columns.iter().map(|c| c[i]).collect();
        if !distinct.contains(&row) {
            distinct.push(row);
        }
    }
    let mut basis: Vec<Vec<Twofold>> = Vec::new();
    let (mut lost, mut least) = (false, 1.0f64);
    for column in columns {
        let mut z: Vec<Twofold> = column.iter().map(|&v| Twofold(v, 0.0)).collect();
        let all = Twofold::dot(&z, &z).0;
        if all == 0.0 {
            continue;
        }
        for _ in 0..2 {
            for b in &basis {
                let r = Twofold::dot(b, &z).over(Twofold::dot(b, b));
                let r = Twofold(-r.0, -r.1);
                z.iter_mut().zip(b).for_each(|(z, &b)| *z = z.plus(r.times(b)));
            }
        }
        let share = (Twofold::dot(&z, &z).0 / all).sqrt();
        if share > NOISE {
            least = least.min(share);
            basis.push(z);
        } else {
            // The basis itself has rounding errors of 1e-32 of the columns that it was formed from.
            lost |= distinct.len() > basis.len() && share > 1e-29 / least;
        }
    }
    lost
}

/// The rows of every level: offsets and row numbers.
fn rows_by_level(codes: &[u32], g: usize, pool: &Pool) -> Result<(Vec<u32>, Vec<u32>), RfError> {
    match sorted_offsets(codes, g, pool)? {
        Some(off) => Ok((off, (0..codes.len() as u32).collect())),
        None => scatter_by_code(codes, g, pool),
    }
}

/// The intercept term that contains the constants of most levels of `terms[q]`, with the level of
/// `terms[q]` for each of its own.
fn host_of(terms: &[FeCols], q: usize) -> Option<(usize, Vec<u32>)> {
    let t = &terms[q];
    let mut best: Option<(usize, usize, Vec<u32>)> = None;
    for (p, h) in terms.iter().enumerate().filter(|(_, h)| h.intercept) {
        let mut of = vec![u32::MAX; h.g];
        let mut several = vec![false; h.g];
        for (&a, &b) in h.codes.iter().zip(t.codes) {
            let of = &mut of[a as usize];
            if *of == u32::MAX {
                *of = b;
            } else if *of != b {
                several[a as usize] = true;
            }
        }
        of.iter_mut().zip(&several).filter(|(_, s)| **s).for_each(|(of, _)| *of = u32::MAX);
        let count = own_levels(h.codes, &of, t.codes, t.g).iter().filter(|&&o| o).count();
        if count > 0 && best.as_ref().is_none_or(|b| count > b.0) {
            best = Some((count, p, of));
        }
    }
    best.map(|(_, p, of)| (p, of))
}

/// The levels all of whose rows are in levels of the host that lie within one level.
fn own_levels(host: &[u32], of: &[u32], codes: &[u32], g: usize) -> Vec<bool> {
    let mut own = vec![true; g];
    host.iter().zip(codes).filter(|(h, _)| of[**h as usize] == u32::MAX).for_each(|(_, &c)| own[c as usize] = false);
    own
}

/// The basis of the slopes of every term (None: they can stay as they are) and, for slope-only terms,
/// what each level leaves of a constant (mean square; 0 where a host contains it). Last, whether something that
/// slopes tell got lost in the rounding of their values.
fn level_bases(terms: &[FeCols], pool: &Pool) -> Result<Vec<(Option<LevelBasis>, Vec<f64>, bool)>, RfError> {
    let mut out = Vec::with_capacity(terms.len());
    for (q, t) in terms.iter().enumerate() {
        let (ns, g) = (t.slopes.len(), t.g);
        if ns == 0 || g == 0 {
            out.push((None, Vec::new(), false));
            continue;
        }
        let host = if t.intercept { None } else { host_of(terms, q) };
        let own = match &host {
            Some((p, of)) => own_levels(terms[*p].codes, of, t.codes, g),
            None => vec![t.intercept; g],
        };
        let shared = !t.intercept && terms.iter().any(|t| t.intercept);
        let (off, rows) = rows_by_level(t.codes, g, pool)?;
        let (mut origin, mut on) = (alloc_vec(g * ns, 0.0f64)?, alloc_vec(g * ns * ns, 0.0f64)?);
        let (mut flat, mut left) = (alloc_vec(g * ns, false)?, alloc_vec(if t.intercept { 0 } else { g }, 0.0f64)?);
        left.resize(g, 0.0);
        let (needed, lost) = pool.install(|| {
            (origin.par_chunks_mut(ns), on.par_chunks_mut(ns * ns), flat.par_chunks_mut(ns), left.par_iter_mut())
                .into_par_iter()
                .enumerate()
                .with_min_len(64)
                .map_init(Level::default, |level, (l, (origin, on, flat, left))| {
                    let rows = &rows[off[l] as usize..off[l + 1] as usize];
                    if rows.is_empty() {
                        return (false, false);
                    }
                    level.fill(&t.slopes, rows);
                    let needed = level.orthogonalize(own[l], origin, on, flat);
                    if shared && !own[l] {
                        let r = level.constant_left(flat);
                        *left = dot(&r, &r) / r.len() as f64;
                    }
                    let whole = shared && !own[l] && *left <= NOISE * NOISE;
                    let lost = rows.len() > 1 && (whole || flat.contains(&true)) && {
                        let one = || std::iter::once(vec![1.0; rows.len()]);
                        level.fill(&t.slopes, rows);
                        let slopes = level.z.iter().cloned();
                        lost_in_rounding(&one().filter(|_| own[l]).chain(slopes).chain(one().filter(|_| whole)).collect::<Vec<_>>())
                    };
                    if !needed {
                        origin.fill(0.0);
                        on.fill(0.0);
                        flat.fill(false);
                    }
                    (needed, lost)
                })
                .reduce(|| (false, false), |a, b| (a.0 | b.0, a.1 | b.1))
        });
        out.push((needed.then_some(LevelBasis { ns, origin, on, flat, host }), left, lost));
    }
    Ok(out)
}

impl LevelBasis {
    /// The slope variables `x` in this basis.
    fn values(&self, codes: &[u32], x: &[&[f64]], pool: &Pool) -> Result<Vec<Vec<f64>>, RfError> {
        let ns = self.ns;
        let mut z: Vec<Vec<f64>> = Vec::with_capacity(ns);
        for (j, x) in x.iter().enumerate() {
            let mut out = alloc_vec(x.len(), 0.0)?;
            pool.install(|| {
                out.par_chunks_mut(CHUNK).enumerate().for_each(|(c, out)| {
                    for (k, out) in out.iter_mut().enumerate() {
                        let i = c * CHUNK + k;
                        let at = codes[i] as usize * ns + j;
                        if !self.flat[at] {
                            *out = x[i] - self.origin[at];
                            for (on, z) in self.on[at * ns..].iter().zip(&z) {
                                *out -= on * z[i];
                            }
                        }
                    }
                })
            });
            z.push(out);
        }
        Ok(z)
    }

    /// The variables themselves from the values `z` of a row in level `l`.
    pub(crate) fn raw(&self, l: usize, z: &[f64], x: &mut [f64]) {
        for (j, x) in x.iter_mut().enumerate() {
            let at = l * self.ns + j;
            *x = z[j] + self.origin[at] + dot(&self.on[at * self.ns..at * self.ns + j], &z[..j]);
        }
    }
}

/// The slopes of every term in bases that span the same columns; `None` where all can stay.
pub(crate) fn columns(terms: &[FeCols], pool: &Pool) -> Result<Vec<Option<Vec<Vec<f64>>>>, RfError> {
    let bases = level_bases(terms, pool)?;
    terms.iter().zip(&bases).map(|(t, (b, ..))| b.as_ref().map(|b| b.values(t.codes, &t.slopes, pool)).transpose()).collect()
}

/// Terms in bases that span the same columns.
pub(crate) struct InBases<'a> {
    pub(crate) terms: Cow<'a, [Term]>,
    pub(crate) bases: Vec<Option<LevelBasis>>,
    /// Vectors of length 1 (kept order) that the fixed effects contain, but may only do so by the
    /// last digits of a slope variable.
    pub(crate) faint: Vec<Vec<f64>>,
    /// Something that slopes tell got lost in the rounding of their values.
    pub(crate) lost: bool,
}

pub(crate) fn in_level_bases<'a>(terms: &'a [Term], n: usize, pool: &Pool) -> Result<InBases<'a>, RfError> {
    let mut out = InBases { terms: Cow::Borrowed(terms), bases: terms.iter().map(|_| None).collect(), faint: Vec::new(), lost: false };
    if terms.iter().all(|t| t.slopes.is_empty()) || terms.iter().any(|t| t.codes.len() != n || t.slopes.iter().any(|x| x.len() != n)) {
        return Ok(out);
    }
    let cols: Vec<FeCols> = terms
        .iter()
        .map(|t| FeCols { codes: &t.codes, g: t.g, intercept: t.intercept, slopes: t.slopes.iter().map(Vec::as_slice).collect() })
        .collect();
    let bases = level_bases(&cols, pool)?;
    for (q, (_, left, lost)) in bases.iter().enumerate() {
        out.lost |= lost;
        if left.iter().any(|&r| r > NOISE * NOISE && r < FAINT) {
            faint(&cols, q, left, pool, &mut out.faint)?;
        }
    }
    out.bases = bases.into_iter().map(|b| b.0).collect();
    for (q, b) in out.bases.iter().enumerate() {
        if let Some(b) = b {
            out.terms.to_mut()[q].slopes = b.values(cols[q].codes, &cols[q].slopes, pool)?;
        }
    }
    Ok(out)
}

/// The slopes of term `q` leave next to nothing (`left` per level) of a constant. Pushes that remainder
/// where another term contains a constant over connected levels.
fn faint(cols: &[FeCols], q: usize, left: &[f64], pool: &Pool, out: &mut Vec<Vec<f64>>) -> Result<(), RfError> {
    let (t, ns) = (&cols[q], cols[q].slopes.len());
    let (off, rows) = rows_by_level(t.codes, t.g, pool)?;
    for h in cols.iter().filter(|h| h.intercept) {
        // Components of the graph of the levels of both terms.
        let mut parent: Vec<u32> = (0..(t.g + h.g) as u32).collect();
        let root = |parent: &mut [u32], mut a: u32| {
            while parent[a as usize] != a {
                parent[a as usize] = parent[parent[a as usize] as usize];
                a = parent[a as usize];
            }
            a
        };
        for (&a, &b) in t.codes.iter().zip(h.codes) {
            let (a, b) = (root(&mut parent, a), root(&mut parent, t.g as u32 + b));
            parent[a.max(b) as usize] = a.min(b);
        }
        // Rows and what is left of the constant, per component.
        let mut sums = vec![[0.0f64; 2]; t.g + h.g];
        for l in 0..t.g {
            let rows = f64::from(off[l + 1] - off[l]);
            let s = &mut sums[root(&mut parent, l as u32) as usize];
            *s = [s[0] + rows, s[1] + rows * left[l]];
        }
        let faint = |s: &[f64; 2]| s[1] > NOISE * NOISE * s[0] && s[1] < FAINT * s[0];
        let count = sums.iter().filter(|s| faint(s)).count();
        if count == 0 {
            continue;
        }
        let mut v = alloc_vec(t.codes.len(), 0.0f64)?;
        let mut level = Level::default();
        for l in 0..t.g {
            let s = sums[root(&mut parent, l as u32) as usize];
            if faint(&s) {
                let rows = &rows[off[l] as usize..off[l + 1] as usize];
                let mut flat = vec![false; ns];
                level.fill(&t.slopes, rows);
                level.orthogonalize(false, &mut vec![0.0; ns], &mut vec![0.0; ns * ns], &mut flat);
                let scale = (s[1] * count as f64).sqrt().recip();
                rows.iter().zip(level.constant_left(&flat)).for_each(|(&i, r)| v[i as usize] = r * scale);
            }
        }
        out.push(v);
    }
    Ok(())
}

/// Coefficients (per term, slot and level: the intercept if any, then the slopes) of the slope
/// variables themselves from those of the `bases`.
pub(crate) fn to_raw(bases: &[Option<LevelBasis>], intercept: impl Fn(usize) -> bool, vals: &mut [Vec<Vec<f64>>]) {
    for (q, b) in bases.iter().enumerate() {
        let Some(b) = b else { continue };
        let first = usize::from(intercept(q));
        let levels = b.origin.len() / b.ns;
        let mut shift = vec![0.0; levels];
        for (l, shift) in shift.iter_mut().enumerate() {
            for j in (0..b.ns).rev() {
                let at = l * b.ns + j;
                if b.flat[at] {
                    vals[q][first + j][l] = 0.0;
                }
                let c = vals[q][first + j][l];
                for i in 0..j {
                    vals[q][first + i][l] -= b.on[at * b.ns + i] * c;
                }
                *shift -= c * b.origin[at];
            }
        }
        match &b.host {
            Some((p, of)) => {
                for (v, &l) in vals[*p][0].iter_mut().zip(of).filter(|(_, l)| **l != u32::MAX) {
                    *v += shift[l as usize];
                }
            }
            None if first == 1 => vals[q][0].iter_mut().zip(&shift).for_each(|(v, s)| *v += s),
            None => {}
        }
    }
}
