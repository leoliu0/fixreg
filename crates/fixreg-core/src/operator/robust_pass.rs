//! Final pass of a robust Poisson fit over the rows, for any number of blocks and up to
//! [`MAX_K`] regressors (AVX2): residualized regressors, their weighted cross products, the
//! "meat" of the sandwich and the likelihood. As in [`super::row_pass`], a row is a short vector,
//! here `[1, x~_1, .., x~_k]`, whose cross product with itself holds all the sums over `x~`.

use std::arch::x86_64::*;

use super::Ops;

const L: usize = 4;
/// Most vectors per row, and the regressors they hold next to the 1.
const MAX_V: usize = 4;
pub(super) const MAX_K: usize = MAX_V * L - 1;
/// Rows whose scalar terms are computed together.
const TILE: usize = 256;

pub(super) struct RobustPass<'a> {
    pub x_rows: &'a [f64],
    pub k: usize,
    pub beta: &'a [f64],
    /// Coefficients of the levels in the regressions of the regressors, `k` per level.
    pub x_fe: &'a [f64],
    pub offs: &'a [usize],
    pub b1: &'a [f64],
    pub y: &'a [f64],
    pub eta_old: &'a [f64],
    pub eta: &'a [f64],
    pub mu: &'a [f64],
    /// Weights of the last step.
    pub w: &'a [f64],
    pub has_const: bool,
    pub sd_y: f64,
    pub mu_min: f64,
}

/// Adds the sums of the segments `segs` to `acc`, laid out as `poisson_robust_task` does.
///
/// # Safety
/// AVX2 and FMA must be available, cells must be rows (or absent: no blocks), and the codes of
/// every block must address `offs[b] + code*k .. + k` within `x_fe`.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn robust(ops: &Ops, p: &RobustPass<'_>, segs: std::ops::Range<usize>, acc: &mut [f64]) {
    // SAFETY: the caller's contract.
    unsafe {
        match (p.k + 1).div_ceil(L) {
            1 => run::<1>(ops, p, segs, acc),
            2 => run::<2>(ops, p, segs, acc),
            3 => run::<3>(ops, p, segs, acc),
            _ => run::<4>(ops, p, segs, acc),
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn run<const V: usize>(ops: &Ops, p: &RobustPass<'_>, segs: std::ops::Range<usize>, acc: &mut [f64]) {
    let (st, k, r, nb) = (ops.st, p.k, 1 + p.k, ops.st.nb);
    let first = |s: usize| st.cell_row(st.seg_off[s] as usize);
    let rows = first(segs.start)..first(segs.end);
    let codes = if nb > 0 { st.cell_codes() } else { &[] };
    let end = rows.end;
    assert!(k <= MAX_K && r <= V * L && p.offs.len() >= nb && (nb == 0 || st.cell_obs_off.is_none()));
    assert!(end * nb <= codes.len() && end * k <= p.x_rows.len() && segs.end * r <= p.b1.len());
    assert!(end <= p.y.len() && end <= p.eta_old.len() && end <= p.eta.len() && end <= p.mu.len() && end <= p.w.len());
    assert!(acc.len() >= super::robust_len(k) && p.beta.len() == k);

    let longest = segs.clone().map(|s| first(s + 1) - first(s)).max().unwrap_or(0);
    let mut fit = if nb > 0 { vec![0.0f64; longest * V * L] } else { Vec::new() };
    let mut head = [0.0f64; 8];
    let mut scores = [0.0f64; TILE];
    let mut have = rows.start..rows.start;

    // SAFETY: rows, codes and segments stay within the lengths asserted above, and the levels'
    // coefficients within `x_fe` by the caller's contract; masked loads touch only the `k`
    // values that start one slot after their address.
    unsafe {
        let zero = _mm256_setzero_pd();
        let masks: [__m256i; V] = std::array::from_fn(|v| {
            let on = |l: usize| -i64::from((1..=k).contains(&(v * L + l)));
            _mm256_setr_epi64x(on(0), on(1), on(2), on(3))
        });
        // The k values from `at` on, in the slots 1..=k.
        let load = |at: *const f64, v: usize| _mm256_maskload_pd(at.wrapping_add(v * L).wrapping_sub(1), masks[v]);
        let one = _mm256_setr_pd(1.0, 0.0, 0.0, 0.0);
        let mut gram = [[zero; V]; MAX_V * L];
        let mut meat = [[zero; V]; MAX_V * L];
        let mut raw = [zero; V];
        let (mut score, mut drift) = ([zero; V], [zero; V]);
        let beta: [__m256d; V] = std::array::from_fn(|v| load(p.beta.as_ptr(), v));
        let (x, w, cp, xf) = (p.x_rows.as_ptr(), p.w.as_ptr(), codes.as_ptr(), p.x_fe.as_ptr());
        for s in segs {
            let (a, b) = (first(s), first(s + 1));
            if a == b {
                continue;
            }
            // Fitted values from the blocks, and the segment's own coefficient.
            let b1s = p.b1.as_ptr().add(s * r + 1);
            let mut own: [__m256d; V] = std::array::from_fn(|v| load(b1s, v));
            if nb > 0 {
                for i in a..b {
                    let wi = _mm256_broadcast_sd(&*w.add(i));
                    let c = cp.add(i * nb);
                    let dst = fit.as_mut_ptr().add((i - a) * V * L);
                    for v in 0..V {
                        let mut f = load(xf.add(*p.offs.get_unchecked(0) + *c as usize * k), v);
                        for bk in 1..nb {
                            f = _mm256_add_pd(f, load(xf.add(*p.offs.get_unchecked(bk) + *c.add(bk) as usize * k), v));
                        }
                        _mm256_storeu_pd(dst.add(v * L), f);
                        own[v] = _mm256_fnmadd_pd(wi, f, own[v]);
                    }
                }
            }
            let inv = _mm256_set1_pd(1.0 / ops.ws.n1[s]);
            for o in &mut own {
                *o = _mm256_mul_pd(*o, inv);
            }
            for i in a..b {
                if i >= have.end {
                    have = i..(i + TILE).min(end);
                    scalars(p, have.clone(), &mut head, &mut scores);
                }
                let wi = _mm256_broadcast_sd(&*w.add(i));
                let ui = _mm256_broadcast_sd(scores.get_unchecked(i - have.start));
                let mut z = [zero; V];
                let mut xb = zero;
                for v in 0..V {
                    let xv = load(x.add(i * k), v);
                    xb = _mm256_fmadd_pd(xv, beta[v], xb);
                    raw[v] = _mm256_fmadd_pd(wi, xv, raw[v]);
                    let f = if nb > 0 { _mm256_add_pd(own[v], _mm256_loadu_pd(fit.as_ptr().add((i - a) * V * L + v * L))) } else { own[v] };
                    z[v] = _mm256_sub_pd(xv, f);
                }
                let half = _mm_add_pd(_mm256_castpd256_pd128(xb), _mm256_extractf128_pd::<1>(xb));
                let xb = _mm_cvtsd_f64(_mm_add_sd(half, _mm_unpackhi_pd(half, half)));
                let gap = _mm256_set1_pd(p.y.get_unchecked(i) - p.mu.get_unchecked(i));
                let rest = _mm256_set1_pd(p.w.get_unchecked(i) * (p.eta.get_unchecked(i) - xb));
                for v in 0..V {
                    score[v] = _mm256_fmadd_pd(gap, z[v], score[v]);
                    drift[v] = _mm256_fmadd_pd(rest, z[v], drift[v]);
                }
                z[0] = _mm256_blend_pd::<0b0001>(z[0], one);
                let mut vals = [0.0f64; MAX_V * L];
                for v in 0..V {
                    _mm256_storeu_pd(vals.as_mut_ptr().add(v * L), z[v]);
                }
                for j in 0..r {
                    let zj = _mm256_broadcast_sd(&vals[j]);
                    let (wz, uz) = (_mm256_mul_pd(zj, wi), _mm256_mul_pd(zj, ui));
                    for v in j / L..V {
                        gram[j][v] = _mm256_fmadd_pd(wz, z[v], gram[j][v]);
                        meat[j][v] = _mm256_fmadd_pd(uz, z[v], meat[j][v]);
                    }
                }
            }
        }
        let flat = |g: &[__m256d; V]| {
            let mut out = [0.0f64; MAX_V * L];
            for v in 0..V {
                _mm256_storeu_pd(out.as_mut_ptr().add(v * L), g[v]);
            }
            out
        };
        head[0] = flat(&gram[0])[0];
        head[4] = flat(&meat[0])[0];
        for (d, s) in acc[..8].iter_mut().zip(&head) {
            *d += s;
        }
        let (mx, rest) = acc[8..].split_at_mut(k);
        let (mz, rest) = rest.split_at_mut(k);
        let (gxx, rest) = rest.split_at_mut(k * k);
        let (mzz, rest) = rest.split_at_mut(k * k);
        for (d, s) in rest.iter_mut().zip(flat(&score)[1..=k].iter().chain(&flat(&drift)[1..=k])) {
            *d += s;
        }
        if p.has_const {
            for (d, s) in mx.iter_mut().zip(&flat(&raw)[1..]) {
                *d += s;
            }
        }
        for (d, s) in mz.iter_mut().zip(&flat(&meat[0])[1..]) {
            *d += s;
        }
        for i in 0..k {
            let (g, m) = (flat(&gram[1 + i]), flat(&meat[1 + i]));
            for j in i..k {
                gxx[i * k + j] += g[1 + j];
                mzz[i * k + j] += m[1 + j];
            }
        }
    }
}

/// The terms of `rows` that involve no regressor: adds their sums to `head` (the slots of
/// `poisson_robust_task`; the sum of the weights and of the squared scores follow from the cross
/// products) and stores the squared scores.
///
/// # Safety
/// AVX2 and FMA must be available and `rows` within every slice of `p`, at most [`TILE`] long.
#[target_feature(enable = "avx2,fma")]
unsafe fn scalars(p: &RobustPass<'_>, rows: std::ops::Range<usize>, head: &mut [f64; 8], scores: &mut [f64; TILE]) {
    let n = rows.len();
    let (y, w, mu) = (&p.y[rows.clone()], &p.w[rows.clone()], &p.mu[rows.clone()]);
    let (eta, old) = (&p.eta[rows.clone()], &p.eta_old[rows]);
    let table = crate::glm::family::ln_gamma_plus1_table();
    let (ln_min, ln_sd) = (p.mu_min.ln(), p.sd_y.ln());
    let whole = n / L * L;
    // SAFETY: loads and stores of 4 values at i < whole <= n <= TILE; gathers at 0..=4095 of the
    // table with 4096 entries.
    unsafe {
        let set = |v: f64| _mm256_set1_pd(v);
        let (mut lin, mut ys, mut rss, mut ll, mut lgs) = (set(0.0), set(0.0), set(0.0), set(0.0), set(0.0));
        let (sd, one, top) = (set(p.sd_y), set(1.0), set(4095.0));
        let abs = _mm256_castsi256_pd(_mm256_set1_epi64x(i64::MAX));
        let mut i = 0;
        while i < whole {
            let at = |v: &[f64]| _mm256_loadu_pd(v.as_ptr().add(i));
            let (yv, wv, mv, ev) = (at(y), at(w), at(mu), at(eta));
            ys = _mm256_add_pd(ys, yv);
            let lm = _mm256_blendv_pd(set(ln_min), ev, _mm256_cmp_pd::<_CMP_GT_OQ>(mv, set(p.mu_min)));
            lin = _mm256_fmadd_pd(wv, lm, lin);
            let res = _mm256_sub_pd(_mm256_div_pd(_mm256_sub_pd(yv, wv), wv), _mm256_sub_pd(ev, at(old)));
            let sc = _mm256_mul_pd(res, wv);
            rss = _mm256_fmadd_pd(sc, res, rss);
            _mm256_storeu_pd(scores.as_mut_ptr().add(i), _mm256_mul_pd(sc, sc));
            // ln(y!) from the table where y is a whole number, up to the rounding of its scale.
            let yo = _mm256_mul_pd(yv, sd);
            let kf = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(yo);
            let off = _mm256_and_pd(_mm256_sub_pd(yo, kf), abs);
            let near = _mm256_cmp_pd::<_CMP_LE_OQ>(off, _mm256_mul_pd(set(1e-14), _mm256_max_pd(yo, one)));
            let small = _mm256_and_pd(_mm256_cmp_pd::<_CMP_LE_OQ>(kf, top), _mm256_cmp_pd::<_CMP_GE_OQ>(kf, set(0.0)));
            let lg = if _mm256_movemask_pd(_mm256_and_pd(near, small)) == 0b1111 {
                _mm256_i32gather_pd::<8>(table.as_ptr(), _mm256_cvtpd_epi32(kf))
            } else {
                let mut v = [0.0f64; L];
                _mm256_storeu_pd(v.as_mut_ptr(), yo);
                let v = v.map(|yo| if yo == 0.0 { 0.0 } else { crate::glm::family::ln_gamma_plus1_with_table(yo, table) });
                _mm256_loadu_pd(v.as_ptr())
            };
            lgs = _mm256_add_pd(lgs, lg);
            let fit = _mm256_fmsub_pd(yo, _mm256_add_pd(ev, set(ln_sd)), _mm256_mul_pd(mv, sd));
            // Without a zero times an infinite eta.
            let fit = _mm256_blendv_pd(fit, _mm256_sub_pd(set(0.0), _mm256_mul_pd(mv, sd)), _mm256_cmp_pd::<_CMP_EQ_OQ>(yv, set(0.0)));
            ll = _mm256_add_pd(ll, _mm256_sub_pd(fit, lg));
            i += L;
        }
        let sum = |v: __m256d| {
            let mut a = [0.0f64; L];
            _mm256_storeu_pd(a.as_mut_ptr(), v);
            (a[0] + a[1]) + (a[2] + a[3])
        };
        if p.has_const {
            head[1] += sum(lin);
        }
        head[3] += sum(ys);
        head[5] += sum(rss);
        head[6] += sum(ll);
        head[7] += sum(lgs);
    }
    for i in whole..n {
        head[3] += y[i];
        if p.has_const {
            head[1] += w[i] * if mu[i] > p.mu_min { eta[i] } else { ln_min };
        }
        let res = (y[i] - w[i]) / w[i] - (eta[i] - old[i]);
        let sc = res * w[i];
        head[5] += sc * res;
        scores[i] = sc * sc;
        head[6] -= mu[i] * p.sd_y;
        if y[i] != 0.0 {
            let yo = y[i] * p.sd_y;
            let lg = crate::glm::family::ln_gamma_plus1_with_table(yo, table);
            head[6] += yo * (eta[i] + ln_sd) - lg;
            head[7] += lg;
        }
    }
}
