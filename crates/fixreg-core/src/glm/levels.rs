//! Exact certificates of separation by the fixed effects alone.
//!
//! The steps of a Poisson fit with separated observations tend to a direction that lowers those
//! and leaves every other row in place ([`super::separation::StepScan`]). Usually only a few
//! levels of the fixed effects move in it. Holding all others at 0 leaves a small linear problem:
//! find values of the moving levels that sum to 0 on every row to be kept and to a positive
//! number on the candidates. It splits into the connected components of the moving levels and is
//! solved by elimination there. Rows without a moving level are 0 by construction, and the rows
//! with one are checked, so the choice of the moving levels cannot produce a wrong certificate:
//! at worst none is found.

use rayon::prelude::*;

use super::separation::CERT_NEGATIVE;
use crate::par::Pool;
use crate::structure::Structure;

/// Most moving levels worth the attempt, and the most work (flops) in their elimination.
const MAX_MOVING: usize = 20_000;
const MAX_WORK: f64 = 1e8;
/// Iterations of the search for a direction that is non-negative on every candidate.
const MAX_SEARCH: usize = 2000;

const NONE: u32 = u32::MAX;

/// The last Newton step in terms of its parts.
pub(crate) struct LastStep<'a> {
    pub eta_old: &'a [f64],
    pub eta_new: &'a [f64],
    pub x: &'a [f64],
    pub d_beta: &'a [f64],
    /// Step of the block levels (reduced coordinates).
    pub d_gamma: &'a [f64],
}

/// Result of [`certify_by_levels`].
pub(crate) struct LevelCert {
    /// Rows with a certificate of separation, and the certificate (0 elsewhere).
    pub separated: Vec<bool>,
    pub z: Vec<f64>,
    /// Number of candidate rows with one, and without.
    pub found: usize,
    pub left: usize,
}

/// Certificate that the candidate rows (`cand`, `ncand` of them) are separated, supported on the
/// levels that moved by more than `level` in the last step. `None`: not found this way for any.
pub(crate) fn certify_by_levels(
    st: &Structure,
    cand: impl Fn(usize) -> bool + Sync,
    ncand: usize,
    last: &LastStep,
    level: f64,
    pool: &Pool,
) -> Option<LevelCert> {
    let (nb, m, k) = (st.nb, st.m, last.d_beta.len());
    // A single fixed effect separates whole levels only, which are dropped before the fit.
    if nb == 0 || st.ncells == 0 || last.d_gamma.len() < m || last.eta_old.len() != st.n || last.eta_new.len() != st.n {
        return None;
    }
    let codes = st.cell_codes();
    // Step of every level; the first row of a segment gives the segment's.
    let seg_step = |s: usize| -> f64 {
        let c = st.seg_off[s] as usize;
        let i = st.cell_row(c);
        let fe: f64 = (0..nb).map(|b| last.d_gamma[st.blocks[b].off + codes[c * nb + b] as usize]).sum();
        let xb: f64 = (0..k).map(|j| last.x[i * k + j] * last.d_beta[j]).sum();
        last.eta_new[i] - last.eta_old[i] - xb - fe
    };
    // The levels of a term are defined up to a shift: the step of the typical row is no movement.
    let median = |mut v: Vec<f64>| {
        let mid = v.len() / 2;
        *v.select_nth_unstable_by(mid, f64::total_cmp).1
    };
    let some: Vec<usize> = (0..st.ncells).step_by((st.ncells / 1024).max(1)).collect();
    let rest: Vec<f64> = (0..nb).map(|b| median(some.iter().map(|&c| last.d_gamma[st.blocks[b].off + codes[c * nb + b] as usize]).collect())).collect();
    let seg_of = |c: usize| st.seg_off.partition_point(|&o| o as usize <= c) - 1;
    let seg_rest = median(some.iter().map(|&c| seg_step(seg_of(c))).collect());

    let mut local = vec![NONE; m + st.g1];
    let mut moving = 0usize;
    for (b, blk) in st.blocks.iter().enumerate() {
        for l in blk.off..blk.off + blk.g {
            if (last.d_gamma[l] - rest[b]).abs() > level {
                local[l] = moving as u32;
                moving += 1;
            }
        }
    }
    for s in 0..st.g1 {
        if !st.cells_of(s).is_empty() && (seg_step(s) - seg_rest).abs() > level {
            local[m + s] = moving as u32;
            moving += 1;
        }
    }
    if moving == 0 || moving > MAX_MOVING {
        return None;
    }

    // Cells with a moving level: whether all their rows are candidates, and their moving levels.
    // Any other cell is 0.
    struct Cell {
        cell: u32,
        free: bool,
        levels: Vec<u32>,
    }
    let nparts = st.parts.len().saturating_sub(1);
    let found: Vec<Vec<Cell>> = pool.install(|| {
        (0..nparts)
            .into_par_iter()
            .map(|p| {
                let mut out = Vec::new();
                for s in st.parts[p] as usize..st.parts[p + 1] as usize {
                    let ls = local[m + s];
                    for c in st.cells_of(s) {
                        let mut levels = Vec::new();
                        if ls != NONE {
                            levels.push(ls);
                        }
                        for (b, blk) in st.blocks.iter().enumerate() {
                            let l = local[blk.off + codes[c * nb + b] as usize];
                            if l != NONE {
                                levels.push(l);
                            }
                        }
                        if !levels.is_empty() {
                            let free = st.rows_of_cell(c).all(&cand);
                            out.push(Cell { cell: c as u32, free, levels });
                        }
                    }
                }
                out
            })
            .collect()
    });
    let cells: Vec<Cell> = found.into_iter().flatten().collect();

    // Connected components of the moving levels.
    let mut parent: Vec<u32> = (0..moving as u32).collect();
    fn root(parent: &mut [u32], mut a: u32) -> u32 {
        while parent[a as usize] != a {
            parent[a as usize] = parent[parent[a as usize] as usize];
            a = parent[a as usize];
        }
        a
    }
    for c in &cells {
        let a = root(&mut parent, c.levels[0]);
        for &l in &c.levels[1..] {
            let b = root(&mut parent, l);
            parent[b as usize] = a;
        }
    }
    let (mut comp, mut pos) = (vec![NONE; moving], vec![0u32; moving]);
    let mut size: Vec<usize> = Vec::new();
    for l in 0..moving as u32 {
        let r = root(&mut parent, l) as usize;
        if comp[r] == NONE {
            comp[r] = size.len() as u32;
            size.push(0);
        }
        let q = comp[r] as usize;
        comp[l as usize] = q as u32;
        pos[l as usize] = size[q] as u32;
        size[q] += 1;
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); size.len()];
    let mut wanted = vec![false; size.len()];
    for (i, c) in cells.iter().enumerate() {
        let q = comp[c.levels[0] as usize] as usize;
        members[q].push(i);
        wanted[q] |= c.free;
    }

    let mut z = Vec::new();
    let mut work = 0.0;
    for q in (0..size.len()).filter(|&q| wanted[q]) {
        let w = (size[q] as f64).powi(3);
        if work + w > MAX_WORK {
            continue;
        }
        work += w;
        let rows = |free: bool| -> Vec<Vec<usize>> {
            members[q].iter().filter(|&&i| cells[i].free == free).map(|&i| cells[i].levels.iter().map(|&l| pos[l as usize] as usize).collect()).collect()
        };
        let (kept, free) = (rows(false), rows(true));
        let Some(d) = direction(size[q], &kept, &free) else { continue };
        let at = |row: &[usize]| row.iter().map(|&l| d[l]).sum::<f64>();
        let val: Vec<f64> = free.iter().map(|r| at(r)).collect();
        let top = val.iter().copied().fold(0.0, f64::max);
        // Every candidate must be on the positive side, and every kept row at 0.
        if !(top > 0.0 && val.iter().all(|&v| v > 10.0 * CERT_NEGATIVE * top) && kept.iter().all(|r| at(r).abs() <= 1e-3 * CERT_NEGATIVE * top)) {
            continue;
        }
        z.resize(st.n, 0.0);
        for (&i, v) in members[q].iter().filter(|&&i| cells[i].free).zip(&val) {
            z[st.rows_of_cell(cells[i].cell as usize)].fill(v / top);
        }
    }
    let separated: Vec<bool> = z.iter().map(|&v| v > 0.0).collect();
    let found = separated.iter().filter(|s| **s).count();
    let left = ncand.saturating_sub(found);
    (found > 0).then_some(LevelCert { separated, z, found, left })
}

/// Values of `a` levels that sum to 0 (up to rounding) over the levels of each row of `kept`, and
/// that come close to 1 on the rows of `free`, being non-negative there.
fn direction(a: usize, kept: &[Vec<usize>], free: &[Vec<usize>]) -> Option<Vec<f64>> {
    // Null space of the kept rows: Gauss-Jordan elimination of their Gram matrix, largest
    // remaining diagonal first.
    let mut g = vec![0.0f64; a * a];
    for r in kept {
        for &i in r {
            for &j in r {
                g[i * a + j] += 1.0;
            }
        }
    }
    let diag: Vec<f64> = (0..a).map(|i| g[i * a + i]).collect();
    let mut pivot = vec![false; a];
    let mut prow = vec![0.0; a];
    loop {
        let next = (0..a).filter(|&i| !pivot[i] && g[i * a + i] > 1e-9 * diag[i]).max_by(|&i, &j| g[i * a + i].total_cmp(&g[j * a + j]));
        let Some(p) = next else { break };
        pivot[p] = true;
        let inv = 1.0 / g[p * a + p];
        prow.copy_from_slice(&g[p * a..(p + 1) * a]);
        prow.iter_mut().for_each(|v| *v *= inv);
        for i in (0..a).filter(|&i| i != p) {
            let f = g[i * a + p];
            if f != 0.0 {
                g[i * a..(i + 1) * a].iter_mut().zip(&prow).for_each(|(v, r)| *v -= f * r);
            }
        }
        g[p * a..(p + 1) * a].copy_from_slice(&prow);
    }
    // One basis vector per remaining level: its values at the levels, then on the free rows,
    // orthonormalized over the latter.
    let nf = free.len();
    let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for f in (0..a).filter(|&f| !pivot[f]) {
        let mut v: Vec<f64> = (0..a).map(|i| if i == f { 1.0 } else if pivot[i] { -g[i * a + f] } else { 0.0 }).collect();
        let mut r: Vec<f64> = free.iter().map(|row| row.iter().map(|&l| v[l]).sum()).collect();
        let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
        let before = dot(&r, &r);
        for _ in 0..2 {
            for (bv, br) in &basis {
                let c = dot(&r, br);
                r.iter_mut().zip(br).for_each(|(x, y)| *x -= c * y);
                v.iter_mut().zip(bv).for_each(|(x, y)| *x -= c * y);
            }
        }
        let after = dot(&r, &r);
        if after > 1e-18 * before && after > 1e-18 {
            let s = 1.0 / after.sqrt();
            r.iter_mut().chain(v.iter_mut()).for_each(|x| *x *= s);
            basis.push((v, r));
        }
    }
    if basis.is_empty() {
        return None;
    }
    // Alternate between the directions and the non-negative values, from the indicator on (which
    // usually is a direction).
    let steps = MAX_SEARCH.min((MAX_WORK / (nf * basis.len()) as f64) as usize).max(1);
    let mut u = vec![1.0; nf];
    let mut coef = vec![0.0; basis.len()];
    for _ in 0..steps {
        let mut z = vec![0.0; nf];
        for ((_, r), c) in basis.iter().zip(&mut coef) {
            *c = r.iter().zip(&u).map(|(a, b)| a * b).sum();
            z.iter_mut().zip(r).for_each(|(z, r)| *z += *c * r);
        }
        let (top, low) = z.iter().fold((0.0f64, f64::INFINITY), |(t, l), &v| (t.max(v), l.min(v)));
        if top <= CERT_NEGATIVE {
            return None;
        }
        if low > 10.0 * CERT_NEGATIVE * top {
            let mut d = vec![0.0; a];
            for ((v, _), c) in basis.iter().zip(&coef) {
                d.iter_mut().zip(v).for_each(|(d, v)| *d += c * v);
            }
            return Some(d);
        }
        u.iter_mut().zip(&z).for_each(|(u, &z)| *u = z.max(0.0));
    }
    None
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;
    use crate::session::Term;

    fn term(codes: &[u32]) -> Term {
        // Dense codes, as a session makes them.
        let mut lv = codes.to_vec();
        lv.sort_unstable();
        lv.dedup();
        let codes: Vec<u32> = codes.iter().map(|c| lv.binary_search(c).unwrap() as u32).collect();
        Term { factors: vec![0], g: lv.len(), codes: Arc::new(codes), intercept: true, slopes: vec![], slope_vars: vec![], save: false }
    }

    /// Runs the search on `rows` (levels of each term) with the step `step(row)` of eta, made of
    /// `level(term, code)`; the candidates are the rows of `cand`. Returns the certificate by
    /// position in `rows`, and the number of candidates without one.
    fn run(rows: &[Vec<u32>], level: &dyn Fn(usize, u32) -> f64, cand: &dyn Fn(usize) -> bool) -> Option<(Vec<f64>, usize)> {
        let q = rows[0].len();
        let n = rows.len();
        let terms: Vec<Term> = (0..q).map(|t| term(&rows.iter().map(|r| r[t]).collect::<Vec<_>>())).collect();
        with_pool(2, |pool| {
            let st = crate::structure::build(&terms, n, 12, pool).unwrap();
            let order: Vec<usize> = st.pi().iter().map(|&i| i as usize).collect();
            let mut d_gamma = vec![0.0; st.m];
            for (i, r) in rows.iter().enumerate() {
                for blk in &st.blocks {
                    d_gamma[blk.off + terms[blk.term].codes[i] as usize] = level(blk.term, r[blk.term]);
                }
            }
            let eta_old = vec![0.0; n];
            let eta_new: Vec<f64> = order.iter().map(|&i| (0..q).map(|t| level(t, rows[i][t])).sum()).collect();
            let c: Vec<f64> = order.iter().map(|&i| f64::from(u8::from(cand(i)))).collect();
            let last = LastStep { eta_old: &eta_old, eta_new: &eta_new, x: &[], d_beta: &[], d_gamma: &d_gamma };
            certify_by_levels(&st, |i| c[i] > 0.0, c.iter().filter(|c| **c > 0.0).count(), &last, 0.05, pool).map(|v| {
                let mut out = vec![0.0; n];
                for (p, &i) in order.iter().enumerate() {
                    assert_eq!(v.separated[p], v.z[p] > 0.0);
                    assert!(c[p] > 0.0 || v.z[p] == 0.0);
                    out[i] = v.z[p];
                }
                assert_eq!(v.left, c.iter().zip(&v.z).filter(|(c, z)| **c > 0.0 && **z == 0.0).count());
                (out, v.left)
            })
        })
        .unwrap()
    }

    /// Panels in which chosen levels of the terms fall, so that rows with a falling level fall as
    /// well, except for those where a rising level makes up for it.
    #[test]
    fn finds_the_planted_directions() {
        for seed in 0..40u64 {
            let mut rng = SplitMix64::new(seed);
            let mut pick = |g: u64| (rng.next_u64() % g) as u32;
            let q = 2 + (seed % 3) as usize;
            // Levels 0.. are at rest; 1000.. move: +1 in the first term, -1 in the second.
            let mut rows: Vec<Vec<u32>> = (0..3000).map(|_| (0..q).map(|t| pick([300, 40, 12, 7][t])).collect()).collect();
            let mut kept = rows.len();
            for j in 0..12u32 {
                // Rows kept: the movements cancel.
                for _ in 0..1 + pick(4) {
                    let mut r: Vec<u32> = (0..q).map(|t| pick([300, 40, 12, 7][t])).collect();
                    r[0] = 1000 + j;
                    r[1] = 1000 + j / 3;
                    rows.push(r);
                    kept += 1;
                }
            }
            for j in 0..12u32 {
                // Rows that fall: only the level of the second term moves.
                let mut r: Vec<u32> = (0..q).map(|t| pick([300, 40, 12, 7][t])).collect();
                r[1] = 1000 + j / 3;
                rows.push(r);
            }
            // The levels of a term are known up to a shift.
            let level = |t: usize, c: u32| match (t, c >= 1000) {
                (0, true) => 1.7,
                (0, false) => 0.7,
                (1, true) => -1.9,
                (1, false) => -0.9,
                _ => 0.1,
            };
            let (z, left) = run(&rows, &level, &|i| i >= kept).expect("the planted direction");
            assert!(left == 0 && z[..kept].iter().all(|&v| v == 0.0) && z[kept..].iter().all(|&v| v > 1e-5));
            // A kept row that would have to fall too, whatever the step says: its component has
            // no certificate any more (rows 0..3 of the falling ones), the three others keep theirs.
            let mut more = rows.clone();
            more.push(rows[kept].clone());
            let last = more.len() - 1;
            let (z, left) = run(&more, &level, &|i| i >= kept && i < last).expect("the other components");
            assert!(left == 3 && z[kept..kept + 3].iter().all(|&v| v == 0.0) && z[kept + 3..last].iter().all(|&v| v > 1e-5), "seed {seed}");
            assert!(z[..kept].iter().all(|&v| v == 0.0) && z[last] == 0.0);
            // A candidate without a moving level.
            let (z, left) = run(&rows, &level, &|i| i >= kept || i == 0).expect("the others");
            assert!(left == 1 && z[0] == 0.0 && z[kept..].iter().all(|&v| v > 1e-5), "seed {seed}");
        }
    }

    /// Directions found by elimination: 0 on the kept rows, positive on the others.
    #[test]
    fn direction_solves_small_systems() {
        // Two free rows that share a level, a kept row linking two others.
        let d = direction(4, &[vec![0, 1]], &[vec![0, 2], vec![1, 2], vec![3]]).unwrap();
        assert!((d[0] + d[1]).abs() < 1e-12 && d[0] + d[2] > 0.1 && d[1] + d[2] > 0.1 && d[3] > 0.1);
        // The rows a + c and b + c cannot both rise when a + b = 0 and c = 0.
        assert!(direction(3, &[vec![0, 1], vec![2]], &[vec![0, 2], vec![1, 2]]).is_none());
        // Every level is tied down.
        assert!(direction(2, &[vec![0], vec![0, 1]], &[vec![1]]).is_none());
        // The indicator of the free rows is no direction, but one exists: a + b = 0, c + b = 0
        // give (1, 1, 2)-like values.
        let d = direction(3, &[vec![0, 1], vec![1, 2]], &[vec![0], vec![2], vec![0, 2]]).unwrap();
        assert!((d[0] + d[1]).abs() < 1e-12 && (d[1] + d[2]).abs() < 1e-12 && d[0] > 0.0 && d[2] > 0.0);
    }
}
