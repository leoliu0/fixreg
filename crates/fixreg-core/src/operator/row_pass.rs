//! Poisson Newton step and next normal equations in one pass over the rows, for any number of
//! blocks and up to [`MAX_K`] regressors (AVX2).
//!
//! The specialized kernels of the parent module cover one block layout and one number of
//! regressors each; everything else used to take the scalar path. Here a row is one short vector
//!
//! ```text
//!     [ w, q, y - w, w x_1 | w x_2, .., w x_5 | .. ]        (V vectors of 4 doubles)
//! ```
//!
//! so the sums per segment, the cross products and the sums per level are vector additions, and
//! an accumulator entry of a level is the same vector. `q` is the level's share of
//! `sum_s c_sl^2 / n_s` (`c_sl` = weight of level `l` in segment `s`), the diagonal of the
//! eliminated part: summing `w_i c_sl / n_s` over the rows of the level in the segment gives it
//! without collecting the distinct levels first.

use std::arch::x86_64::*;

use super::{FusedTaskBuf, FusedTaskStats, Ops, sub_gram_lower};

/// Doubles per vector.
const L: usize = 4;
/// Slots of the row vector before the first regressor: w, q, y - w.
const HEAD: usize = 3;
/// Most regressors of the pass (four vectors per row).
pub(super) const MAX_K: usize = 4 * L - HEAD;
/// Number of regressors known at run time only.
const ANY: usize = usize::MAX;
/// Rows per tile: `eta` and `mu` of a tile stay in the L1 cache between the steps of the pass.
const TILE: usize = 320;
/// Accumulators above this size are prefetched ahead of the rows.
const PREFETCH_BYTES: usize = 1 << 18;
const PREFETCH_ROWS: usize = 12;

/// The inputs shared by all tasks of the pass.
pub(super) struct StepPass<'a> {
    pub b1: &'a [f64],
    pub d_beta: &'a [f64],
    pub d_gamma_r: &'a [f64],
    pub fit_valid: bool,
    pub prev_w: Option<&'a [f64]>,
    pub want_ratio: bool,
    pub want_l1: bool,
    pub want_wsq: bool,
    pub x_rows: &'a [f64],
    pub k: usize,
    pub offs1: &'a [usize],
    /// Assemble the small block of S as well, `batch` segments at a time.
    pub fuse: bool,
    /// Number of small blocks (they come first).
    pub ns: usize,
    pub batch: usize,
    pub y: &'a [f64],
    pub lny: &'a [f64],
    pub eta_prev: &'a [f64],
}

/// What one task writes: `eta`, `mu` of its rows and the sums of its segments.
pub(super) struct StepOut<'a> {
    pub d_gamma_1: &'a mut [f64],
    pub eta: &'a mut [f64],
    pub mu: &'a mut [f64],
    pub b1_next: &'a mut [f64],
    pub n1_next: &'a mut [f64],
    pub inv_n1_next: &'a mut [f64],
}

/// Runs the pass over the segments `segs`, whose first row is `row0`. The sums per level are
/// left in `buf.acc` as `coupled_step_and_next_task` leaves them.
///
/// # Safety
/// AVX2 and FMA must be available, there must be blocks, cells must be rows, and the codes of every block within
/// `d_gamma_r` and `0..m` (those of the first `ns` blocks within `0..m_small`).
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn step_and_next(
    ops: &Ops,
    p: &StepPass<'_>,
    segs: std::ops::Range<usize>,
    row0: usize,
    out: StepOut<'_>,
    buf: &mut FusedTaskBuf,
) -> ((f64, f64, f64, f64, bool), FusedTaskStats) {
    // SAFETY: the caller's contract.
    unsafe {
        match (p.k, (p.k + HEAD).div_ceil(L)) {
            (1, _) => run::<1, 1>(ops, p, segs, row0, out, buf),
            (2, _) => run::<2, 2>(ops, p, segs, row0, out, buf),
            (3, _) => run::<2, 3>(ops, p, segs, row0, out, buf),
            (4, _) => run::<2, 4>(ops, p, segs, row0, out, buf),
            (5, _) => run::<2, 5>(ops, p, segs, row0, out, buf),
            (_, 1) => run::<1, ANY>(ops, p, segs, row0, out, buf),
            (_, 2) => run::<2, ANY>(ops, p, segs, row0, out, buf),
            (_, 3) => run::<3, ANY>(ops, p, segs, row0, out, buf),
            _ => run::<4, ANY>(ops, p, segs, row0, out, buf),
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run<const V: usize, const K: usize>(
    ops: &Ops,
    p: &StepPass<'_>,
    segs: std::ops::Range<usize>,
    row0: usize,
    out: StepOut<'_>,
    buf: &mut FusedTaskBuf,
) -> ((f64, f64, f64, f64, bool), FusedTaskStats) {
    let st = ops.st;
    let k = if K == ANY { p.k } else { K };
    let r = 1 + k;
    let (m, nb, ms) = (st.m, st.nb, st.m_small);
    let stride = V * L;
    let (s0, s1) = (segs.start, segs.end);
    let first = |s: usize| st.seg_off[s] as usize;
    let rows = first(s0)..first(s1);
    let codes = st.cell_codes();
    let w_old = ops.ws.cell_w().expect("weights set");
    let StepOut { d_gamma_1, eta, mu, b1_next, n1_next, inv_n1_next } = out;
    assert!(k <= MAX_K && k + HEAD <= stride && p.ns <= nb && p.offs1.len() >= nb && nb > 0 && st.cell_obs_off.is_none() && k == p.k);
    assert!(rows.start == row0 && rows.end <= w_old.len() && rows.end <= p.y.len() && rows.end * nb <= codes.len());
    assert!(rows.end * k <= p.x_rows.len() && p.d_beta.len() >= k && s1 * r <= p.b1.len());
    assert!(!p.fit_valid || rows.end <= p.eta_prev.len());
    assert!(eta.len() == rows.len() && mu.len() == rows.len());
    assert!(b1_next.len() == (s1 - s0) * r && n1_next.len() == s1 - s0 && inv_n1_next.len() == s1 - s0);

    let ld = if p.fuse { p.batch.min((s1 - s0).max(1)) } else { 0 };
    super::ensure_zeroed_pooled(&mut buf.acc, m * (2 + r), m * (2 + r));
    super::ensure_zeroed_pooled(&mut buf.cs, m, m);
    let acc = super::aligned_subslice_mut(&mut buf.wide, m * stride, m * stride + 8);
    if p.fuse {
        if buf.acc_s.len() < ms * ms {
            buf.acc_s.resize(ms * ms, 0.0);
        } else {
            buf.acc_s[..ms * ms].fill(0.0);
        }
        if buf.cbuf.len() < ms * ld {
            buf.cbuf.resize(ms * ld, 0.0);
        }
    }
    let longest = (s0..s1).map(|s| first(s + 1) - first(s)).max().unwrap_or(0);
    let rowv = super::aligned_subslice_mut(&mut buf.u, longest * stride, longest * stride + 8);
    let cs = &mut buf.cs[..m];

    let mut stats = FusedTaskStats {
        ok: true,
        lo: f64::INFINITY,
        hi: 0.0,
        l1: 0.0,
        ws_prev: 0.0,
        wsq: 0.0,
        wsum: 0.0,
        sw: 0.0,
        b1sq: 0.0,
        gx_sxx: Vec::new(),
    };
    let (mut dev, mut min_pos, mut min_zero, mut min_all, mut finite) = (0.0f64, f64::INFINITY, f64::INFINITY, f64::INFINITY, true);
    let mut sums_ok = true;
    let mut ncol = 0usize;
    let prefetch = m * stride * 8 > PREFETCH_BYTES;

    // SAFETY: rows, codes and segments stay within the lengths asserted above; levels are below
    // `m` (codes_within, checked by the caller), and `acc` holds `m * stride` doubles, `rowv` the
    // longest segment, both 64-byte aligned.
    unsafe {
        let zero = _mm256_setzero_pd();
        // x_{j} sits in slot HEAD + j - 1: the first regressor closes the first vector.
        let masks: [__m256i; V] = std::array::from_fn(|v| {
            let have = (k + HEAD).saturating_sub(v * L).min(L);
            _mm256_setr_epi64x(-i64::from(have > 0), -i64::from(have > 1), -i64::from(have > 2), -i64::from(have > 3))
        });
        let one = _mm256_setr_pd(1.0, 0.0, 0.0, 0.0);
        // Cross products: gram[j] = sum of x_j times the row vector, less the segment means.
        let mut gram = [[zero; V]; MAX_K];
        let x = p.x_rows.as_ptr();
        let y = p.y.as_ptr();
        let cp = codes.as_ptr();
        let gam = p.d_gamma_r.as_ptr();
        let accp = acc.as_mut_ptr();
        let csp = cs.as_mut_ptr();
        let rv = rowv.as_mut_ptr();

        let mut t0 = s0;
        while t0 < s1 {
            // Segments of the tile.
            let i0 = first(t0);
            let mut t1 = t0 + 1;
            while t1 < s1 && first(t1) - i0 < TILE {
                t1 += 1;
            }
            let i1 = first(t1);
            let (lo, hi) = (i0 - row0, i1 - row0);

            // 1. Change of the linear predictor without the segment's own effect.
            let u = &mut eta[lo..hi];
            block_effects(cp.add(i0 * nb), nb, p.offs1, gam, u);
            // 2. The segment's effect, and with it the new linear predictor.
            for s in t0..t1 {
                let (a, b) = (first(s), first(s + 1));
                let b1s = &p.b1[s * r..(s + 1) * r];
                let mut num = b1s[0];
                for j in 0..k {
                    num -= b1s[1 + j] * p.d_beta[j];
                }
                for i in a..b {
                    num -= *w_old.get_unchecked(i) * *u.get_unchecked(i - i0);
                }
                let dg = num * ops.ws.inv_n1[s];
                if !d_gamma_1.is_empty() {
                    d_gamma_1[s - s0] = dg;
                }
                for v in &mut u[a - i0..b - i0] {
                    *v += dg;
                }
            }
            add_xb(x.add(i0 * k), &p.d_beta[..k], u);
            if p.fit_valid {
                for (e, &old) in u.iter_mut().zip(&p.eta_prev[i0..i1]) {
                    *e += old;
                }
            }
            let eta_t = &*u;

            // 3. Means, deviance and the change of the weights.
            let lny = if p.lny.is_empty() { &[][..] } else { &p.lny[i0..i1] };
            let ds = crate::glm::irls::mu_dev_poisson_unweighted_stats_drift(
                eta_t,
                &p.y[i0..i1],
                lny,
                p.prev_w.map(|w| &w[i0..i1]),
                p.want_ratio,
                p.want_l1,
                p.want_wsq,
                &mut mu[lo..hi],
            );
            min_pos = min_pos.min(ds.min_pos);
            min_zero = min_zero.min(ds.min_zero);
            min_all = min_all.min(ds.min_all);
            dev += ds.dev;
            finite &= ds.all_finite && ds.dev.is_finite();
            stats.lo = stats.lo.min(ds.lo);
            stats.hi = stats.hi.max(ds.hi);
            stats.l1 += ds.l1;
            stats.ws_prev += ds.ws_prev;
            stats.wsq += ds.wsq;
            sums_ok &= finite && ds.w_ok;
            if !sums_ok {
                t0 = t1;
                continue;
            }

            // 4. Next normal equations.
            let w = mu.as_ptr().sub(row0);
            for s in t0..t1 {
                let (a, b) = (first(s), first(s + 1));
                let mut sum = [zero; V];
                for i in a..b {
                    let wi = _mm256_broadcast_sd(&*w.add(i));
                    let xi = x.add(i * k);
                    let mut v = [zero; V];
                    let head = if k > 0 { _mm256_blend_pd::<0b1000>(one, _mm256_broadcast_sd(&*xi)) } else { one };
                    let yw = _mm256_sub_pd(_mm256_broadcast_sd(&*y.add(i)), wi);
                    v[0] = _mm256_blend_pd::<0b0100>(_mm256_mul_pd(wi, head), yw);
                    for q in 1..V {
                        v[q] = _mm256_mul_pd(wi, _mm256_maskload_pd(xi.wrapping_add(q * L - HEAD), masks[q]));
                    }
                    let dst = rv.add((i - a) * stride);
                    for q in 0..V {
                        _mm256_store_pd(dst.add(q * L), v[q]);
                        sum[q] = _mm256_add_pd(sum[q], v[q]);
                    }
                    for (j, g) in gram[..k].iter_mut().enumerate() {
                        let xj = _mm256_broadcast_sd(&*xi.add(j));
                        for q in 0..V {
                            g[q] = _mm256_fmadd_pd(xj, v[q], g[q]);
                        }
                    }
                    let wv = *w.add(i);
                    let c = cp.add(i * nb);
                    for bk in 0..nb {
                        *csp.add(*p.offs1.get_unchecked(bk) + *c.add(bk) as usize) += wv;
                    }
                }
                let mut tot = [0.0f64; 4 * L];
                for q in 0..V {
                    _mm256_storeu_pd(tot.as_mut_ptr().add(q * L), sum[q]);
                }
                let n1 = tot[0];
                let inv = if n1 > 0.0 { 1.0 / n1 } else { 0.0 };
                n1_next[s - s0] = n1;
                inv_n1_next[s - s0] = inv;
                for (d, &v) in b1_next[(s - s0) * r..(s - s0 + 1) * r].iter_mut().zip(&tot[2..]) {
                    *d = v;
                }
                stats.sw += n1;
                stats.wsum += tot[2];
                stats.b1sq += tot[2] * tot[2] * inv;
                for (j, g) in gram[..k].iter_mut().enumerate() {
                    let f = _mm256_set1_pd(tot[HEAD + j] * inv);
                    for q in 0..V {
                        g[q] = _mm256_fnmadd_pd(f, sum[q], g[q]);
                    }
                }
                // Segment means, without the slots of w and q.
                let vinv = _mm256_set1_pd(inv);
                let mut mean = [zero; V];
                for q in 0..V {
                    mean[q] = _mm256_mul_pd(sum[q], vinv);
                }
                mean[0] = _mm256_blend_pd::<0b0011>(mean[0], zero);
                for i in a..b {
                    let wi = _mm256_broadcast_sd(&*w.add(i));
                    let src = rv.add((i - a) * stride);
                    let mut v = [zero; V];
                    for q in 0..V {
                        v[q] = _mm256_fnmadd_pd(wi, mean[q], _mm256_load_pd(src.add(q * L)));
                    }
                    // w / n1 in the slot of q.
                    let share = _mm256_blend_pd::<0b0010>(zero, _mm256_mul_pd(wi, vinv));
                    let c = cp.add(i * nb);
                    if prefetch {
                        let ahead = (i + PREFETCH_ROWS).min(rows.end - 1);
                        for bk in 0..nb {
                            let lv = *p.offs1.get_unchecked(bk) + *cp.add(ahead * nb + bk) as usize;
                            _mm_prefetch::<_MM_HINT_T0>(accp.add(lv * stride).cast::<i8>());
                        }
                    }
                    for bk in 0..nb {
                        let lv = *p.offs1.get_unchecked(bk) + *c.add(bk) as usize;
                        let e = accp.add(lv * stride);
                        let first = _mm256_fmadd_pd(share, _mm256_broadcast_sd(&*csp.add(lv)), v[0]);
                        _mm256_store_pd(e, _mm256_add_pd(_mm256_load_pd(e), first));
                        for q in 1..V {
                            let eq = e.add(q * L);
                            _mm256_store_pd(eq, _mm256_add_pd(_mm256_load_pd(eq), v[q]));
                        }
                    }
                }
                if p.fuse {
                    let f = inv.sqrt();
                    for l in 0..ms {
                        *buf.cbuf.get_unchecked_mut(l * ld + ncol) = *csp.add(l) * f;
                    }
                    if p.ns > 1 {
                        // Rows with a level in two small blocks: the lower triangle of Z'MZ.
                        let ap = buf.acc_s.as_mut_ptr();
                        for i in a..b {
                            let c = cp.add(i * nb);
                            for bk in 1..p.ns {
                                let row = ap.add((*p.offs1.get_unchecked(bk) + *c.add(bk) as usize) * ms);
                                for bj in 0..bk {
                                    *row.add(*p.offs1.get_unchecked(bj) + *c.add(bj) as usize) += *w.add(i);
                                }
                            }
                        }
                    }
                    ncol += 1;
                    if ncol == ld {
                        sub_gram_lower(&mut buf.acc_s, ms, &buf.cbuf, ld, ncol);
                        ncol = 0;
                    }
                }
                for i in a..b {
                    let c = cp.add(i * nb);
                    for bk in 0..nb {
                        *csp.add(*p.offs1.get_unchecked(bk) + *c.add(bk) as usize) = 0.0;
                    }
                }
            }
            t0 = t1;
        }

        if sums_ok {
            // Hand the level sums over in the parent's layout, [n, q, (y - w), w x_1, ..].
            for (dst, src) in buf.acc[..m * (2 + r)].chunks_exact_mut(2 + r).zip(acc.chunks_exact(stride)) {
                dst.copy_from_slice(&src[..2 + r]);
            }
        }
        acc.fill(0.0);
        let mut gx_sxx = vec![0.0f64; k + k * k];
        for (j, g) in gram[..k].iter().enumerate() {
            let mut row = [0.0f64; 4 * L];
            for q in 0..V {
                _mm256_storeu_pd(row.as_mut_ptr().add(q * L), g[q]);
            }
            gx_sxx[j] = row[2];
            gx_sxx[k + j * k + j..k + (j + 1) * k].copy_from_slice(&row[HEAD + j..HEAD + k]);
        }
        if k > 0 {
            stats.gx_sxx = gx_sxx;
        }
    }
    if p.fuse && ncol > 0 && sums_ok {
        sub_gram_lower(&mut buf.acc_s, ms, &buf.cbuf, ld, ncol);
    }
    stats.ok = sums_ok && finite;
    ((dev, min_pos, min_zero, min_all, finite), stats)
}

/// The inputs of [`flat_chunk`]: the pass with a single fixed effect (or the constant only).
pub(super) struct FlatPass<'a> {
    pub st: &'a crate::structure::Structure,
    pub d_beta: &'a [f64],
    /// Change of the effect of each level.
    pub d_gamma_1: &'a [f64],
    pub prev_w: Option<&'a [f64]>,
    pub want_ratio: bool,
    pub want_l1: bool,
    pub want_wsq: bool,
    pub x_rows: &'a [f64],
    pub k: usize,
    pub y: &'a [f64],
    pub lny: &'a [f64],
    /// `None` on the first step.
    pub eta_prev: Option<&'a [f64]>,
}

/// Sums of a level over some of its rows: w, 0, y - w, w x_1, ...
pub(super) type LevelSum = [f64; 4 * L];

impl FlatPass<'_> {
    /// First row of level `s` (one cell of many rows).
    pub(super) fn first(&self, s: usize) -> usize {
        self.st.cell_row(self.st.seg_off[s] as usize)
    }

    /// The first level that starts at row `i` or later.
    pub(super) fn level_from(&self, i: usize) -> usize {
        let (mut lo, mut hi) = (0, self.st.g1);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if self.first(mid) < i {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Writes the entries of a finished level in the next normal equations, and its share of `stats`.
pub(super) fn close_level(tot: &LevelSum, b1: &mut [f64], n1: &mut f64, inv_n1: &mut f64, stats: &mut FusedTaskStats) {
    let inv = if tot[0] > 0.0 { 1.0 / tot[0] } else { 0.0 };
    (*n1, *inv_n1) = (tot[0], inv);
    b1.copy_from_slice(&tot[2..2 + b1.len()]);
    stats.sw += tot[0];
    stats.wsum += tot[2];
    stats.b1sq += tot[2] * tot[2] * inv;
}

/// Adds the part `b` of a level to `a`. The cross products `gx_sxx` (k + k x k, upper triangle) of
/// both are net of their own means; what the difference of the means contributes is added here.
pub(super) fn join_level(a: &mut LevelSum, b: &LevelSum, k: usize, gx_sxx: &mut [f64]) {
    if a[0] > 0.0 && b[0] > 0.0 {
        let share = a[0] / (a[0] + b[0]) * b[0];
        let gap = |q: usize| a[q] / a[0] - b[q] / b[0];
        for j in 0..k {
            let f = share * gap(HEAD + j);
            gx_sxx[j] += f * gap(2);
            for l in j..k {
                gx_sxx[k + j * k + l] += f * gap(HEAD + l);
            }
        }
    }
    a.iter_mut().zip(b).for_each(|(a, v)| *a += v);
}

/// What [`flat_chunk`] returns: the update, the sums, and those of the levels it shares with other
/// chunks (level, sums).
pub(super) type FlatPart = ((f64, f64, f64, f64, bool), FusedTaskStats, Vec<(usize, LevelSum)>);

/// The pass over the chunk of rows `rows`. `levels` are those that start in it; the sums of the
/// ones that end in it, too, go to `b1`, `n1` and `inv_n1`.
///
/// # Safety
/// AVX2 and FMA must be available.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn flat_chunk(
    p: &FlatPass<'_>,
    rows: std::ops::Range<usize>,
    levels: std::ops::Range<usize>,
    eta: &mut [f64],
    mu: &mut [f64],
    b1: &mut [f64],
    n1: &mut [f64],
    inv_n1: &mut [f64],
) -> FlatPart {
    // SAFETY: the caller's contract.
    unsafe {
        match (p.k, (p.k + HEAD).div_ceil(L)) {
            (1, _) => flat::<1, 1>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (2, _) => flat::<2, 2>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (3, _) => flat::<2, 3>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (4, _) => flat::<2, 4>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (5, _) => flat::<2, 5>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (_, 1) => flat::<1, ANY>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (_, 2) => flat::<2, ANY>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            (_, 3) => flat::<3, ANY>(p, rows, levels, eta, mu, b1, n1, inv_n1),
            _ => flat::<4, ANY>(p, rows, levels, eta, mu, b1, n1, inv_n1),
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn flat<const V: usize, const K: usize>(
    p: &FlatPass<'_>,
    rows: std::ops::Range<usize>,
    levels: std::ops::Range<usize>,
    eta: &mut [f64],
    mu: &mut [f64],
    b1: &mut [f64],
    n1: &mut [f64],
    inv_n1: &mut [f64],
) -> FlatPart {
    let k = if K == ANY { p.k } else { K };
    let r = 1 + k;
    assert!(k == p.k && k + HEAD <= V * L && rows.start < rows.end && rows.end <= p.y.len() && rows.end * k <= p.x_rows.len() && p.d_beta.len() >= k);
    assert!(eta.len() == rows.len() && mu.len() == rows.len() && b1.len() == levels.len() * r);
    let mut stats = FusedTaskStats {
        ok: true, lo: f64::INFINITY, hi: 0.0, l1: 0.0, ws_prev: 0.0, wsq: 0.0, wsum: 0.0, sw: 0.0, b1sq: 0.0, gx_sxx: vec![0.0; k + k * k],
    };
    let mut upd = (0.0f64, f64::INFINITY, f64::INFINITY, f64::INFINITY, true);
    let mut shared = Vec::new();
    let mut sums_ok = true;
    // The level of the first row, which may have started before.
    let mut s = if levels.start < p.st.g1 && p.first(levels.start) == rows.start { levels.start } else { levels.start - 1 };
    let mut end = p.first(s + 1);
    // SAFETY: rows stay within the lengths asserted above; AVX2 and FMA by the caller's contract.
    unsafe {
        let zero = _mm256_setzero_pd();
        let masks: [__m256i; V] = std::array::from_fn(|v| {
            let have = (k + HEAD).saturating_sub(v * L).min(L);
            _mm256_setr_epi64x(-i64::from(have > 0), -i64::from(have > 1), -i64::from(have > 2), -i64::from(have > 3))
        });
        let one = _mm256_setr_pd(1.0, 0.0, 0.0, 0.0);
        let mut gram = [[zero; V]; MAX_K];
        let mut sum = [zero; V];
        let total = |sum: &[__m256d; V]| {
            let mut tot = [0.0f64; 4 * L];
            for q in 0..V {
                _mm256_storeu_pd(tot.as_mut_ptr().add(q * L), sum[q]);
            }
            tot
        };
        let mut i0 = rows.start;
        while i0 < rows.end {
            let i1 = (i0 + TILE).min(rows.end);
            let (lo, hi) = (i0 - rows.start, i1 - rows.start);
            // 1. The new linear predictor.
            let e = &mut eta[lo..hi];
            let (mut l, mut a, mut b) = (s, i0, end);
            loop {
                e[a - i0..b.min(i1) - i0].fill(*p.d_gamma_1.get_unchecked(l));
                if b >= i1 {
                    break;
                }
                l += 1;
                (a, b) = (b, p.first(l + 1));
            }
            add_xb(p.x_rows.as_ptr().add(i0 * k), &p.d_beta[..k], e);
            if let Some(old) = p.eta_prev {
                for (e, &old) in e.iter_mut().zip(&old[i0..i1]) {
                    *e += old;
                }
            }
            // 2. Means, deviance and the change of the weights.
            let ds = crate::glm::irls::mu_dev_poisson_unweighted_stats_drift(
                e,
                &p.y[i0..i1],
                if p.lny.is_empty() { &[][..] } else { &p.lny[i0..i1] },
                p.prev_w.map(|w| &w[i0..i1]),
                p.want_ratio,
                p.want_l1,
                p.want_wsq,
                &mut mu[lo..hi],
            );
            upd = (upd.0 + ds.dev, upd.1.min(ds.min_pos), upd.2.min(ds.min_zero), upd.3.min(ds.min_all), upd.4 && ds.all_finite && ds.dev.is_finite());
            stats.lo = stats.lo.min(ds.lo);
            stats.hi = stats.hi.max(ds.hi);
            stats.l1 += ds.l1;
            stats.ws_prev += ds.ws_prev;
            stats.wsq += ds.wsq;
            sums_ok &= upd.4 && ds.w_ok;
            // 3. Next normal equations.
            let mut i = i0;
            while i < i1 {
                let stop = end.min(i1);
                if sums_ok {
                    for i in i..stop {
                        let wi = _mm256_broadcast_sd(&*mu.as_ptr().add(i - rows.start));
                        let xi = p.x_rows.as_ptr().add(i * k);
                        let head = if k > 0 { _mm256_blend_pd::<0b1000>(one, _mm256_broadcast_sd(&*xi)) } else { one };
                        let yw = _mm256_sub_pd(_mm256_broadcast_sd(&*p.y.as_ptr().add(i)), wi);
                        let mut v = [zero; V];
                        v[0] = _mm256_blend_pd::<0b0100>(_mm256_mul_pd(wi, head), yw);
                        for q in 1..V {
                            v[q] = _mm256_mul_pd(wi, _mm256_maskload_pd(xi.wrapping_add(q * L - HEAD), masks[q]));
                        }
                        for q in 0..V {
                            sum[q] = _mm256_add_pd(sum[q], v[q]);
                        }
                        for (j, g) in gram[..k].iter_mut().enumerate() {
                            let xj = _mm256_broadcast_sd(&*xi.add(j));
                            for q in 0..V {
                                g[q] = _mm256_fmadd_pd(xj, v[q], g[q]);
                            }
                        }
                    }
                }
                i = stop;
                if stop == end || stop == rows.end {
                    // Net of the means at once: the sums over all levels would cancel.
                    let tot = total(&sum);
                    let inv = if tot[0] > 0.0 { 1.0 / tot[0] } else { 0.0 };
                    for (j, g) in gram[..k].iter_mut().enumerate() {
                        let f = _mm256_set1_pd(tot[HEAD + j] * inv);
                        for q in 0..V {
                            g[q] = _mm256_fnmadd_pd(f, sum[q], g[q]);
                        }
                    }
                    if s >= levels.start && stop == end {
                        let at = s - levels.start;
                        close_level(&tot, &mut b1[at * r..(at + 1) * r], &mut n1[at], &mut inv_n1[at], &mut stats);
                    } else {
                        shared.push((s, tot));
                    }
                    sum = [zero; V];
                }
                if stop == end {
                    s += 1;
                    if s < p.st.g1 {
                        end = p.first(s + 1);
                    }
                }
            }
            i0 = i1;
        }
        for (j, g) in gram[..k].iter().enumerate() {
            let row = total(g);
            stats.gx_sxx[j] += row[2];
            for l in j..k {
                stats.gx_sxx[k + j * k + l] += row[HEAD + l];
            }
        }
    }
    stats.ok = sums_ok;
    (upd, stats, shared)
}

/// `u[i]` = sum over the blocks of the level's coefficient change.
///
/// # Safety
/// `codes` must hold `nb` codes for each element of `u`, all within `gam` after the offsets.
#[inline(always)]
unsafe fn block_effects(codes: *const u32, nb: usize, offs: &[usize], gam: *const f64, u: &mut [f64]) {
    // SAFETY: the caller's contract.
    unsafe {
        let g0 = gam.add(offs[0]);
        match nb {
            1 => {
                for (i, v) in u.iter_mut().enumerate() {
                    *v = *g0.add(*codes.add(i) as usize);
                }
            }
            2 => {
                let g1 = gam.add(offs[1]);
                for (i, v) in u.iter_mut().enumerate() {
                    let c = codes.add(2 * i);
                    *v = *g0.add(*c as usize) + *g1.add(*c.add(1) as usize);
                }
            }
            _ => {
                for (i, v) in u.iter_mut().enumerate() {
                    let c = codes.add(nb * i);
                    let mut t = *g0.add(*c as usize);
                    for (b, &off) in offs[..nb].iter().enumerate().skip(1) {
                        t += *gam.add(off + *c.add(b) as usize);
                    }
                    *v = t;
                }
            }
        }
    }
}

/// `u[i] += x_i' beta`, in the order of `coupled_step_update`: both give the same bits.
///
/// # Safety
/// `x` must hold `beta.len()` values for each element of `u`; AVX2 and FMA must be available.
#[target_feature(enable = "avx2,fma")]
unsafe fn add_xb(x: *const f64, beta: &[f64], u: &mut [f64]) {
    let k = beta.len();
    // SAFETY: the caller's contract.
    unsafe {
        match *beta {
            [] => {}
            [b] => {
                for (i, v) in u.iter_mut().enumerate() {
                    *v += *x.add(i) * b;
                }
            }
            [b, c] => {
                let bc = _mm256_setr_pd(b, c, b, c);
                let mut pairs = u.chunks_exact_mut(4);
                let mut at = x;
                for q in pairs.by_ref() {
                    let lo = _mm256_mul_pd(_mm256_loadu_pd(at), bc);
                    let hi = _mm256_mul_pd(_mm256_loadu_pd(at.add(4)), bc);
                    // [l0 + l1, h0 + h1, l2 + l3, h2 + h3] into row order.
                    let s = _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_hadd_pd(lo, hi));
                    _mm256_storeu_pd(q.as_mut_ptr(), _mm256_add_pd(_mm256_loadu_pd(q.as_ptr()), s));
                    at = at.add(8);
                }
                for (i, v) in pairs.into_remainder().iter_mut().enumerate() {
                    *v += *at.add(2 * i) * b + *at.add(2 * i + 1) * c;
                }
            }
            _ => {
                for (i, v) in u.iter_mut().enumerate() {
                    let xi = x.add(i * k);
                    let mut t = *xi * beta[0];
                    for (j, &b) in beta.iter().enumerate().skip(1) {
                        t += *xi.add(j) * b;
                    }
                    *v += t;
                }
            }
        }
    }
}
