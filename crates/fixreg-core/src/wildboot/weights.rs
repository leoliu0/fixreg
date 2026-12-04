//! Deterministic wild bootstrap weight generation (Rademacher, Webb 6-point, Mammen, Normal).
//!
//! Every draw `b` uses `SplitMix64::stream(seed, b)` (or per `(b, chunk)` for unclustered row
//! streams) so outputs are bit-identical regardless of thread count.

use rayon::prelude::*;

use crate::error::RfError;
use crate::par::{self, Pool};
use crate::rng::SplitMix64;

/// Wild bootstrap auxiliary weight distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BootWeights {
    #[default]
    Rademacher,
    Webb,
    Mammen,
    Normal,
}

impl BootWeights {
    pub fn name(self) -> &'static str {
        match self {
            BootWeights::Rademacher => "rademacher",
            BootWeights::Webb => "webb",
            BootWeights::Mammen => "mammen",
            BootWeights::Normal => "normal",
        }
    }
}

/// 6-point Webb (2023) distribution values with equal probabilities `1/6`.
const WEBB_VALS: [f64; 6] = [-1.224_744_871_391_589, -1.0, -0.707_106_781_186_547_6, 0.707_106_781_186_547_6, 1.0, 1.224_744_871_391_589];

/// Bits of `1.0`.
pub(crate) const ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

/// Resolves effective `(reps, full_enumeration)` for the requested `weights`, `reps`, and cluster count.
/// For clustered Rademacher (`G <= 20` and `2^G <= reps`) or Webb (`G <= 8` and `6^G <= reps`),
/// switches to exact full enumeration.
pub(crate) fn resolve_reps(weights: BootWeights, reps: usize, g: Option<usize>) -> (usize, bool) {
    let Some(g) = g else {
        return (reps, false);
    };
    if g == 0 {
        return (reps, false);
    }
    match weights {
        BootWeights::Rademacher if g <= 20 => {
            let total = 1usize << g;
            if total <= reps { (total, true) } else { (reps, false) }
        }
        BootWeights::Webb if g <= 8 => {
            if let Some(total) = 6usize.checked_pow(g as u32)
                && total <= reps
            {
                return (total, true);
            }
            (reps, false)
        }
        _ => (reps, false),
    }
}

/// One weight from `rng`: the value [`fill_from_rng`] gives for a slice of length 1 (a
/// Rademacher or Webb weight from one word, a Mammen weight from one uniform, a normal one from
/// the cosine of one Box-Muller pair).
#[inline(always)]
pub(crate) fn draw_one(weights: BootWeights, rng: &mut SplitMix64) -> f64 {
    match weights {
        BootWeights::Rademacher => f64::from_bits(ONE_BITS | (rng.next_u64() & 1) << 63),
        BootWeights::Webb => webb(rng),
        BootWeights::Mammen => mammen(rng),
        BootWeights::Normal => {
            let u1 = (1.0 - rng.next_f64()).max(f64::MIN_POSITIVE);
            let u2 = rng.next_f64();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
    }
}

#[inline(always)]
fn webb(rng: &mut SplitMix64) -> f64 {
    // Mul-shift trick in [0, 6) from high 32 bits avoids bias.
    let idx = (((rng.next_u64() >> 32) * 6) >> 32) as usize;
    WEBB_VALS[idx]
}

#[inline(always)]
fn mammen(rng: &mut SplitMix64) -> f64 {
    let sqrt5 = 5.0_f64.sqrt();
    let v1 = -(sqrt5 - 1.0) / 2.0;
    let v2 = (sqrt5 + 1.0) / 2.0;
    let p1 = (sqrt5 + 1.0) / (2.0 * sqrt5);
    if rng.next_f64() < p1 { v1 } else { v2 }
}

/// Fills `out[0..len]` from `rng` using `weights`.
#[inline]
pub(crate) fn fill_from_rng(weights: BootWeights, rng: &mut SplitMix64, out: &mut [f64]) {
    match weights {
        BootWeights::Rademacher => {
            // One u64 gives 64 signs (bit j of word w is weight 64 w + j): +1 for 0, -1 for 1,
            // as 1.0 with bit j in the sign bit.
            for chunk in out.chunks_mut(64) {
                let bits = rng.next_u64();
                for (j, v) in chunk.iter_mut().enumerate() {
                    *v = f64::from_bits(ONE_BITS | ((bits >> j) & 1) << 63);
                }
            }
        }
        BootWeights::Webb => {
            for v in out.iter_mut() {
                *v = webb(rng);
            }
        }
        BootWeights::Mammen => {
            for v in out.iter_mut() {
                *v = mammen(rng);
            }
        }
        BootWeights::Normal => {
            let mut i = 0;
            while i + 1 < out.len() {
                let u1 = (1.0 - rng.next_f64()).max(f64::MIN_POSITIVE);
                let u2 = rng.next_f64();
                let r = (-2.0 * u1.ln()).sqrt();
                let theta = std::f64::consts::TAU * u2;
                out[i] = r * theta.cos();
                out[i + 1] = r * theta.sin();
                i += 2;
            }
            if i < out.len() {
                let u1 = (1.0 - rng.next_f64()).max(f64::MIN_POSITIVE);
                let u2 = rng.next_f64();
                out[i] = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
            }
        }
    }
}

/// Fills `out[0..g]` for clustered draw `b` (supports full enumeration when `full_enum == true`).
pub(crate) fn fill_cluster_draw(weights: BootWeights, full_enum: bool, seed: u64, b: usize, out: &mut [f64]) {
    let g = out.len();
    if full_enum {
        match weights {
            BootWeights::Rademacher => {
                for (c, v) in out.iter_mut().enumerate() {
                    *v = if (b >> c) & 1 == 0 { 1.0 } else { -1.0 };
                }
                return;
            }
            BootWeights::Webb => {
                let mut x = b;
                for v in out.iter_mut() {
                    *v = WEBB_VALS[x % 6];
                    x /= 6;
                }
                return;
            }
            _ => {}
        }
    }
    let _ = g;
    let mut rng = SplitMix64::stream(seed, b as u64);
    fill_from_rng(weights, &mut rng, out);
}

/// Largest `reps x g` weight matrix (bytes) that [`ClusterDraws`] stores; beyond it each draw's
/// row is generated where it is used.
const MATRIX_BYTES_MAX: usize = 64 << 20;

/// Clustered bootstrap weights `v[b][c]` (draw `b`, cluster `c`): the `reps x g` matrix when it
/// is small (it is read again by every confidence-interval evaluation), otherwise each row is
/// generated on demand from its own stream. The values are the same either way.
pub(crate) struct ClusterDraws {
    weights: BootWeights,
    full_enum: bool,
    seed: u64,
    g: usize,
    matrix: Option<Vec<f64>>,
}

impl ClusterDraws {
    pub(crate) fn new(weights: BootWeights, g: usize, reps: usize, full_enum: bool, seed: u64, pool: &Pool) -> Result<Self, RfError> {
        let small = reps.checked_mul(g).and_then(|v| v.checked_mul(std::mem::size_of::<f64>())).is_some_and(|b| b <= MATRIX_BYTES_MAX);
        let matrix = if small { Some(cluster_matrix(weights, g, reps, full_enum, seed, pool)?) } else { None };
        Ok(ClusterDraws { weights, full_enum, seed, g, matrix })
    }

    /// Scratch row for [`Self::row`] (empty when the matrix is stored).
    pub(crate) fn scratch(&self) -> Vec<f64> {
        if self.matrix.is_some() { Vec::new() } else { vec![0.0; self.g] }
    }

    /// The `g` weights of draw `b` (`scratch` from [`Self::scratch`]).
    #[inline]
    pub(crate) fn row<'a>(&'a self, b: usize, scratch: &'a mut [f64]) -> &'a [f64] {
        match &self.matrix {
            Some(v) => &v[b * self.g..(b + 1) * self.g],
            None => {
                fill_cluster_draw(self.weights, self.full_enum, self.seed, b, scratch);
                scratch
            }
        }
    }
}

/// Reading position in the weights of one draw (see [`ClusterDraws::fill_tile`]).
pub(crate) struct DrawCursor {
    b: usize,
    rng: SplitMix64,
}

impl DrawCursor {
    /// The next word of the draw's stream: the signs of its next 64 clusters, when
    /// [`ClusterDraws::rademacher_words`] (bit `j` set = weight `-1`).
    #[inline]
    pub(crate) fn next_word(&mut self) -> u64 {
        self.rng.next_u64()
    }
}

impl ClusterDraws {
    /// Whether the weights are Rademacher signs read from the streams 64 clusters per word (not
    /// stored, not enumerated), so that [`DrawCursor::next_word`] may replace
    /// [`Self::fill_tile`].
    pub(crate) fn rademacher_words(&self) -> bool {
        self.weights == BootWeights::Rademacher && self.matrix.is_none() && !self.full_enum
    }

    /// Cursor at cluster 0 of draw `b`.
    pub(crate) fn cursor(&self, b: usize) -> DrawCursor {
        DrawCursor { b, rng: SplitMix64::stream(self.seed, b as u64) }
    }

    /// Weights `g0..g0 + out.len()` of the cursor's draw: the same values as [`Self::row`] when
    /// called for consecutive tiles from cluster 0 whose lengths, except the last, are multiples
    /// of 64 (tiles then start on the word boundaries of the Rademacher streams and the pair
    /// boundaries of the normal ones).
    #[inline]
    pub(crate) fn fill_tile(&self, cur: &mut DrawCursor, g0: usize, out: &mut [f64]) {
        if let Some(v) = &self.matrix {
            out.copy_from_slice(&v[cur.b * self.g + g0..][..out.len()]);
            return;
        }
        if self.full_enum {
            match self.weights {
                BootWeights::Rademacher => {
                    for (c, v) in (g0..).zip(out.iter_mut()) {
                        *v = if (cur.b >> c) & 1 == 0 { 1.0 } else { -1.0 };
                    }
                    return;
                }
                BootWeights::Webb => {
                    let mut x = cur.b;
                    for _ in 0..g0 {
                        x /= 6;
                    }
                    for v in out.iter_mut() {
                        *v = WEBB_VALS[x % 6];
                        x /= 6;
                    }
                    return;
                }
                _ => {}
            }
        }
        fill_from_rng(self.weights, &mut cur.rng, out);
    }
}

/// Draws per parallel task of a loop over `reps` independent draws: about four tasks per worker.
/// Each draw is computed on its own, so the results do not depend on the split.
pub(crate) fn draw_chunk(reps: usize, pool: &Pool) -> usize {
    reps.div_ceil(4 * pool.threads().max(1)).max(1)
}

/// Generates `reps x g` row-major weight matrix `V` (`v[b * g + c]` = draw `b`, cluster `c`).
fn cluster_matrix(weights: BootWeights, g: usize, reps: usize, full_enum: bool, seed: u64, pool: &Pool) -> Result<Vec<f64>, RfError> {
    let mut v = par::alloc_vec(reps * g, 0.0)?;
    if reps * g <= par::CHUNK || pool.threads() <= 1 {
        for (b, row) in v.chunks_exact_mut(g).enumerate() {
            fill_cluster_draw(weights, full_enum, seed, b, row);
        }
    } else {
        pool.install(|| {
            v.par_chunks_mut(g).enumerate().for_each(|(b, row)| {
                fill_cluster_draw(weights, full_enum, seed, b, row);
            });
        });
    }
    Ok(v)
}

/// Deterministic RNG for unclustered draw `b`, fixed row chunk `chunk_idx`.
#[inline]
pub(crate) fn hetero_chunk_rng(seed: u64, draw: usize, chunk_idx: usize) -> SplitMix64 {
    let mixed = seed ^ (draw as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
    SplitMix64::stream(mixed, chunk_idx as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_enumeration_triggers_and_covers_space() {
        assert_eq!(resolve_reps(BootWeights::Rademacher, 999, Some(4)), (16, true));
        assert_eq!(resolve_reps(BootWeights::Rademacher, 999, Some(10)), (999, false));
        assert_eq!(resolve_reps(BootWeights::Webb, 999, Some(3)), (216, true));
        assert_eq!(resolve_reps(BootWeights::Webb, 999, Some(4)), (999, false));
        assert_eq!(resolve_reps(BootWeights::Mammen, 999, Some(3)), (999, false));
        assert_eq!(resolve_reps(BootWeights::Rademacher, 999, None), (999, false));
    }

    #[test]
    fn tiles_equal_rows() {
        par::with_pool(2, tiles_equal_rows_in).unwrap();
    }

    fn tiles_equal_rows_in(pool: &Pool) {
        let all = [BootWeights::Rademacher, BootWeights::Webb, BootWeights::Mammen, BootWeights::Normal];
        // (g, reps, full_enum): odd tails, stored matrix and generated rows, enumeration.
        for (g, reps, full_enum) in [(1, 3, false), (63, 5, false), (64, 4, false), (301, 7, false), (5, 32, true), (3, 216, true)] {
            for w in all {
                if full_enum && !matches!(w, BootWeights::Rademacher | BootWeights::Webb) {
                    continue;
                }
                for matrix in [false, true] {
                    let mut draws = ClusterDraws::new(w, g, reps, full_enum, 0x5EED, pool).unwrap();
                    if !matrix {
                        draws.matrix = None;
                    }
                    for b in 0..reps {
                        let mut row = vec![0.0; g];
                        let want = draws.row(b, &mut row).to_vec();
                        let mut cur = draws.cursor(b);
                        let mut got = vec![0.0; g];
                        for g0 in (0..g).step_by(128) {
                            let end = (g0 + 128).min(g);
                            draws.fill_tile(&mut cur, g0, &mut got[g0..end]);
                        }
                        assert_eq!(want.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{w:?} g={g} b={b}");
                    }
                }
            }
        }
    }

    #[test]
    fn draw_one_equals_fill_of_one() {
        for w in [BootWeights::Rademacher, BootWeights::Webb, BootWeights::Mammen, BootWeights::Normal] {
            let (mut a, mut b) = (SplitMix64::stream(3, 9), SplitMix64::stream(3, 9));
            for _ in 0..1000 {
                let mut one = [0.0];
                fill_from_rng(w, &mut a, &mut one);
                assert_eq!(one[0].to_bits(), draw_one(w, &mut b).to_bits(), "{w:?}");
            }
        }
    }

    #[test]
    fn webb_constants_have_unit_variance_and_zero_mean() {
        let mean: f64 = WEBB_VALS.iter().sum::<f64>() / 6.0;
        let var: f64 = WEBB_VALS.iter().map(|x| x * x).sum::<f64>() / 6.0;
        assert!(mean.abs() < 1e-15);
        assert!((var - 1.0).abs() < 1e-15);
    }
}
