//! The first two passes of the Poisson starting values ([`super::poisson_sinkhorn_passes_1_2`])
//! for any number of blocks and regressors. The 10-by-many panel shapes have kernels of their own
//! next to it; here the same scalar arithmetic is compiled once per number of regressors, for AVX2 where
//! the CPU has it. The results do not depend on which copy runs.

use std::ops::Range;

use super::Structure;
#[cfg(target_arch = "x86_64")]
use super::exp_slice_avx2;
use crate::par::width;

/// The sample.
pub(super) struct Rows<'a> {
    pub st: &'a Structure,
    pub y: &'a [f64],
    pub x_rows: &'a [f64],
    pub k: usize,
    pub offs: &'a [usize],
    pub packed_nb2: Option<(&'a [u32], u8)>,
    pub seg_c1_kind: Option<&'a [u8]>,
    /// `st.cell_codes()`, empty where `packed_nb2` has them.
    pub cc: &'a [u32],
}

/// What pass 2 takes from pass 1 and from its own last round.
pub(super) struct Pass2<'a> {
    pub sy1: &'a [f64],
    pub a_r: &'a [f64],
    pub beta0: &'a [f64],
    pub use_beta0: bool,
    pub lin_lim: f64,
    /// Also accumulate the sums for a Newton step in `beta0`.
    pub want_beta: bool,
}

/// Largest `|x|` per regressor (up to 16), whether every segment has a finite positive sum of y,
/// and whether some x is not finite.
pub(super) type Pass1Flags = ([f64; 16], bool, bool);

macro_rules! by_width {
    ($k:expr, $f:ident($($arg:expr),*)) => {
        match $k {
            1 => $f::<1, true>($($arg),*),
            2 => $f::<2, true>($($arg),*),
            3 => $f::<3, true>($($arg),*),
            4 => $f::<4, true>($($arg),*),
            5 => $f::<5, true>($($arg),*),
            6 => $f::<6, true>($($arg),*),
            _ => $f::<0, true>($($arg),*),
        }
    };
}
pub(super) use by_width;

/// Pass 1 over the segments `segs`: their sums of y go to `sy1_t`; `acc` gets the actual and the
/// uniform marginals of the blocks and, for up to 16 regressors, the sums for `beta0`.
/// `avx2`: the CPU has AVX2 and FMA.
pub(super) fn pass1(r: &Rows, segs: Range<usize>, sy1_t: &mut [f64], acc: &mut [f64], avx2: bool) -> Pass1Flags {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        #[target_feature(enable = "avx2,fma")]
        fn run(r: &Rows, segs: Range<usize>, sy1_t: &mut [f64], acc: &mut [f64]) -> Pass1Flags {
            by_width!(r.k, pass1_inner(r, segs, sy1_t, acc))
        }
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { run(r, segs, sy1_t, acc) };
    }
    let _ = avx2;
    pass1_inner::<0, false>(r, segs, sy1_t, acc)
}

#[inline(always)]
fn pass1_inner<const K: usize, const AVX2: bool>(r: &Rows, segs: Range<usize>, sy1_t: &mut [f64], acc: &mut [f64]) -> Pass1Flags {
    let Rows { st, y, x_rows, offs, packed_nb2, seg_c1_kind, cc, .. } = *r;
    let (k, nb, m) = (width::<K>(r.k), st.nb, st.m);
    let use_score = k > 0 && k <= 16;
    let (acc_sy, acc_rest) = acc.split_at_mut(m);
    let (acc_sm, acc_score) = acc_rest.split_at_mut(m);
    let (acc_gx, acc_score1) = acc_score.split_at_mut(if use_score { k } else { 0 });
    let (acc_sxx, acc_syx) = acc_score1.split_at_mut(if use_score { k * k } else { 0 });
    let mut sx = [0.0f64; 16];
    let mut syx = [0.0f64; 16];
    let mut sxx_s = [0.0f64; 256];
    let mut mx_loc = [0.0f64; 16];
    let mut pos_ok = true;
    let mut x_nf = false;
    for (idx, s) in segs.enumerate() {
        let cells = st.cells_of(s);
        let nc = cells.len();
        let mut sy = 0.0f64;
        for &yi in &y[cells.start..cells.end] {
            sy += yi;
        }
        sy1_t[idx] = sy;
        if nc == 0 {
            continue;
        }
        if !(sy > 0.0 && sy.is_finite()) {
            pos_ok = false;
        }
        let a1 = sy / (nc as f64);
        if nb == 1 {
            let o0 = offs[0];
            for c in cells.clone() {
                let c0 = cc[c] as usize;
                acc_sy[o0 + c0] += y[c];
                acc_sm[o0 + c0] += a1;
            }
        } else if let Some((pk, shift)) = packed_nb2 {
            let mask = (1usize << shift) - 1;
            let o0 = offs[0];
            let o1 = offs[1];
            if seg_c1_kind.is_some_and(|sk| sk[s] == crate::structure::SEG_C1_SAME) {
                let c1 = (pk[cells.start] as usize) >> shift;
                for c in cells.clone() {
                    let c0 = (pk[c] as usize) & mask;
                    acc_sy[o0 + c0] += y[c];
                    acc_sm[o0 + c0] += a1;
                }
                acc_sy[o1 + c1] += sy;
                acc_sm[o1 + c1] += (nc as f64) * a1;
            } else {
                for c in cells.clone() {
                    let p = pk[c] as usize;
                    let c0 = p & mask;
                    let c1 = p >> shift;
                    let yi = y[c];
                    acc_sy[o0 + c0] += yi;
                    acc_sm[o0 + c0] += a1;
                    acc_sy[o1 + c1] += yi;
                    acc_sm[o1 + c1] += a1;
                }
            }
        } else {
            for c in cells.clone() {
                let row = &cc[c * nb..(c + 1) * nb];
                let yi = y[c];
                for b in 0..nb {
                    let idx_r = offs[b] + row[b] as usize;
                    acc_sy[idx_r] += yi;
                    acc_sm[idx_r] += a1;
                }
            }
        }
        if use_score {
            let w = a1.max(1e-3);
            let inv_nc = 1.0 / (nc as f64);
            let n0 = (nc as f64) * w;
            let r_mean = (sy - n0) / n0;
            if k == 1 {
                let mut sx0 = 0.0f64;
                let mut syx0 = 0.0f64;
                let mut sxx0 = 0.0f64;
                for c in cells {
                    let yi = y[c];
                    let xv = x_rows[c];
                    if xv.is_finite() {
                        mx_loc[0] = mx_loc[0].max(xv.abs());
                    } else {
                        x_nf = true;
                    }
                    sx0 += xv;
                    syx0 += yi * xv;
                    sxx0 += xv * xv;
                }
                let wsx0 = w * sx0;
                acc_gx[0] += (syx0 - wsx0) - wsx0 * r_mean;
                acc_sxx[0] += w * (sxx0 - sx0 * sx0 * inv_nc);
                acc_syx[0] += syx0;
            } else {
                sx[..k].fill(0.0);
                syx[..k].fill(0.0);
                sxx_s[..k * k].fill(0.0);
                for c in cells {
                    let yi = y[c];
                    let xr = &x_rows[c * k..(c + 1) * k];
                    for j in 0..k {
                        let xv = xr[j];
                        if xv.is_finite() {
                            mx_loc[j] = mx_loc[j].max(xv.abs());
                        } else {
                            x_nf = true;
                        }
                        sx[j] += xv;
                        syx[j] += yi * xv;
                        for b in j..k {
                            sxx_s[j * k + b] += xv * xr[b];
                        }
                    }
                }
                for j in 0..k {
                    let sxj = sx[j];
                    let wsxj = w * sxj;
                    acc_gx[j] += (syx[j] - wsxj) - wsxj * r_mean;
                    acc_syx[j] += syx[j];
                    let sxj_inv = sxj * inv_nc;
                    for b in j..k {
                        acc_sxx[j * k + b] += w * (sxx_s[j * k + b] - sxj_inv * sx[b]);
                    }
                }
            }
        }
    }
    (mx_loc, pos_ok, x_nf)
}

/// Pass 2 over the segments `segs`: `acc` gets the fitted marginals of the blocks, each divided
/// by its `q.a_r`, and with `q.want_beta` the sums for a Newton step in `beta0`.
/// `avx2`: the CPU has AVX2 and FMA.
pub(super) fn pass2(r: &Rows, q: &Pass2, segs: Range<usize>, acc: &mut [f64], avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        #[target_feature(enable = "avx2,fma")]
        fn run(r: &Rows, q: &Pass2, segs: Range<usize>, acc: &mut [f64]) {
            by_width!(r.k, pass2_inner(r, q, segs, acc))
        }
        // SAFETY: the CPU has AVX2 and FMA.
        return unsafe { run(r, q, segs, acc) };
    }
    let _ = avx2;
    pass2_inner::<0, false>(r, q, segs, acc)
}

#[inline(always)]
fn pass2_inner<const K: usize, const AVX2: bool>(r: &Rows, q: &Pass2, segs: Range<usize>, acc: &mut [f64]) {
    let Rows { st, x_rows, offs, packed_nb2, seg_c1_kind, cc, .. } = *r;
    let Pass2 { sy1, a_r, beta0, use_beta0, lin_lim, want_beta } = *q;
    let (k, nb, m) = (width::<K>(r.k), st.nb, st.m);
    let (acc_sm, acc_beta) = acc.split_at_mut(m);
    let (acc_smx, acc_smxx) = acc_beta.split_at_mut(if want_beta { k } else { 0 });
    let mut exb = Vec::<f64>::new();
    let mut u_buf = Vec::<f64>::new();
    let mut smx_s = [0.0f64; 16];
    let mut smxx_s = [0.0f64; 256];
    const P2_TILE_CELLS: usize = 1024;
    let mut s_blk = segs.start;
    let s_end_all = segs.end;
    while s_blk < s_end_all {
        let c_blk0 = st.seg_off[s_blk] as usize;
        let mut s_blk_end = s_blk + 1;
        while s_blk_end < s_end_all && (st.seg_off[s_blk_end + 1] as usize) - c_blk0 <= P2_TILE_CELLS {
            s_blk_end += 1;
        }
        let c_blk1 = st.seg_off[s_blk_end] as usize;
        let blk_cells = c_blk1 - c_blk0;
        if use_beta0 && blk_cells > 0 {
            if exb.len() < blk_cells {
                exb.resize(blk_cells, 0.0);
            }
            let eb = &mut exb[..blk_cells];
            for (p, c) in (c_blk0..c_blk1).enumerate() {
                let xr = &x_rows[c * k..(c + 1) * k];
                let mut lin = 0.0f64;
                for j in 0..k {
                    lin += xr[j] * beta0[j];
                }
                eb[p] = lin.clamp(-lin_lim, lin_lim);
            }
            #[cfg(target_arch = "x86_64")]
            if AVX2 {
                // SAFETY: `AVX2` says that the CPU has AVX2 and FMA.
                unsafe { exp_slice_avx2(eb) };
            } else {
                for v in eb.iter_mut() {
                    *v = crate::glm::family::exp(*v);
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for v in eb.iter_mut() {
                *v = crate::glm::family::exp(*v);
            }
        }
        for s in s_blk..s_blk_end {
            let cells = st.cells_of(s);
            let nc = cells.len();
            if nc == 0 {
                continue;
            }
            let eb_off = cells.start - c_blk0;
            if nb == 1 {
                let o0 = offs[0];
                let mut sm1 = 0.0f64;
                for (p, c) in cells.clone().enumerate() {
                    let eb_p = if use_beta0 { exb[eb_off + p] } else { 1.0 };
                    sm1 += (a_r[o0 + cc[c] as usize] * eb_p).min(1e100);
                }
                let a1 = if sm1 > 0.0 { (sy1[s] / sm1).min(1e30) } else { 0.0 };
                for (p, c) in cells.enumerate() {
                    let eb_p = if use_beta0 { exb[eb_off + p] } else { 1.0 };
                    acc_sm[o0 + cc[c] as usize] += a1 * eb_p;
                }
            } else if let Some((pk, shift)) = packed_nb2 {
                let mask = (1usize << shift) - 1;
                let o0 = offs[0];
                let o1 = offs[1];
                let a0_s = &a_r[o0..];
                let a1_s = &a_r[o1..];
                if !use_beta0 && seg_c1_kind.is_some_and(|sk| sk[s] == crate::structure::SEG_C1_SAME) {
                    let c1 = (pk[cells.start] as usize) >> shift;
                    let al = a1_s[c1];
                    let mut sm1 = 0.0f64;
                    for &pkv in &pk[cells.clone()] {
                        sm1 += (a0_s[(pkv as usize) & mask] * al).min(1e100);
                    }
                    let a1 = if sm1 > 0.0 { (sy1[s] / sm1).min(1e30) } else { 0.0 };
                    let mut sum_a0 = 0.0f64;
                    for &pkv in &pk[cells] {
                        let c0 = (pkv as usize) & mask;
                        acc_sm[o0 + c0] += a1 * al;
                        sum_a0 += a0_s[c0];
                    }
                    acc_sm[o1 + c1] += a1 * sum_a0;
                } else {
                    if u_buf.len() < nc {
                        u_buf.resize(nc, 0.0);
                    }
                    let al_buf = &mut u_buf[..nc];
                    let mut sm1 = 0.0f64;
                    for (p, &pkv) in pk[cells.clone()].iter().enumerate() {
                        let pv = pkv as usize;
                        let al = a1_s[pv >> shift];
                        al_buf[p] = al;
                        let eb_p = if use_beta0 { exb[eb_off + p] } else { 1.0 };
                        sm1 += (a0_s[pv & mask] * al * eb_p).min(1e100);
                    }
                    let a1 = if sm1 > 0.0 { (sy1[s] / sm1).min(1e30) } else { 0.0 };
                    if want_beta {
                        let mut m1_loc = 0.0f64;
                        smx_s[..k].fill(0.0);
                        smxx_s[..k * k].fill(0.0);
                        for (p, &pkv) in pk[cells.clone()].iter().enumerate() {
                            let pv = pkv as usize;
                            let c0 = pv & mask;
                            let c1 = pv >> shift;
                            let eb_p = exb[eb_off + p];
                            let a1e = a1 * eb_p;
                            let a0v = a0_s[c0];
                            let alv = al_buf[p];
                            acc_sm[o0 + c0] += a1e * alv;
                            let cl = a1e * a0v;
                            acc_sm[o1 + c1] += cl;
                            let mu = cl * alv;
                            m1_loc += mu;
                            let c_idx = cells.start + p;
                            let xr = &x_rows[c_idx * k..(c_idx + 1) * k];
                            for j in 0..k {
                                let mj = mu * xr[j];
                                smx_s[j] += mj;
                                for b in j..k {
                                    smxx_s[j * k + b] += mj * xr[b];
                                }
                            }
                        }
                        if m1_loc > 0.0 {
                            let inv_m1 = 1.0 / m1_loc;
                            let scale = sy1[s] * inv_m1;
                            for j in 0..k {
                                let mj = smx_s[j];
                                acc_smx[j] += mj * scale;
                                let mj_inv = mj * inv_m1;
                                for b in j..k {
                                    acc_smxx[j * k + b] += smxx_s[j * k + b] - mj_inv * smx_s[b];
                                }
                            }
                        }
                    } else {
                        for (p, &pkv) in pk[cells].iter().enumerate() {
                            let pv = pkv as usize;
                            let c0 = pv & mask;
                            let c1 = pv >> shift;
                            let eb_p = if use_beta0 { exb[eb_off + p] } else { 1.0 };
                            acc_sm[o0 + c0] += a1 * al_buf[p] * eb_p;
                            acc_sm[o1 + c1] += a1 * a0_s[c0] * eb_p;
                        }
                    }
                }
            } else {
                if u_buf.len() < nc {
                    u_buf.resize(nc, 0.0);
                }
                let uk = &mut u_buf[..nc];
                let mut sm1 = 0.0f64;
                for (p, c) in cells.clone().enumerate() {
                    let row = &cc[c * nb..(c + 1) * nb];
                    let mut pr = a_r[offs[0] + row[0] as usize];
                    for b in 1..nb {
                        pr *= a_r[offs[b] + row[b] as usize];
                    }
                    if use_beta0 {
                        pr *= exb[eb_off + p];
                    }
                    pr = pr.min(1e100);
                    uk[p] = pr;
                    sm1 += pr;
                }
                let a1 = if sm1 > 0.0 { (sy1[s] / sm1).min(1e30) } else { 0.0 };
                if want_beta {
                    let mut m1_loc = 0.0f64;
                    smx_s[..k].fill(0.0);
                    smxx_s[..k * k].fill(0.0);
                    for (p, c) in cells.enumerate() {
                        let row = &cc[c * nb..(c + 1) * nb];
                        let contrib = a1 * uk[p];
                        for b in 0..nb {
                            let idx_r = offs[b] + row[b] as usize;
                            let av = a_r[idx_r];
                            if av > 0.0 {
                                acc_sm[idx_r] += contrib / av;
                            }
                        }
                        m1_loc += contrib;
                        let xr = &x_rows[c * k..(c + 1) * k];
                        for j in 0..k {
                            let mj = contrib * xr[j];
                            smx_s[j] += mj;
                            for b in j..k {
                                smxx_s[j * k + b] += mj * xr[b];
                            }
                        }
                    }
                    if m1_loc > 0.0 {
                        let inv_m1 = 1.0 / m1_loc;
                        let scale = sy1[s] * inv_m1;
                        for j in 0..k {
                            let mj = smx_s[j];
                            acc_smx[j] += mj * scale;
                            let mj_inv = mj * inv_m1;
                            for b in j..k {
                                acc_smxx[j * k + b] += smxx_s[j * k + b] - mj_inv * smx_s[b];
                            }
                        }
                    }
                } else {
                    for (p, c) in cells.enumerate() {
                        let row = &cc[c * nb..(c + 1) * nb];
                        let contrib = a1 * uk[p];
                        for b in 0..nb {
                            let idx_r = offs[b] + row[b] as usize;
                            let av = a_r[idx_r];
                            if av > 0.0 {
                                acc_sm[idx_r] += contrib / av;
                            }
                        }
                    }
                }
            }
        }
        s_blk = s_blk_end;
    }
}

#[cfg(test)]
#[cfg(target_arch = "x86_64")]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;
    use crate::session::Term;

    /// Every compiled copy gives the bits of the plain one.
    #[test]
    fn widths_and_avx2_do_not_change_a_bit() {
        if !super::super::has_avx2_fma() {
            return;
        }
        let mut rng = SplitMix64::new(20261223);
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let n = 6000usize;
        for nb in 1..=3usize {
            let g = [700u32, 50, 90, 7];
            let terms: Vec<Term> = (0..=nb)
                .map(|t| {
                    let mut codes: Vec<u32> = (0..n).map(|i| if i < g[t] as usize { i as u32 } else { (rng.next_u64() % u64::from(g[t])) as u32 }).collect();
                    if t == 0 {
                        codes.sort_unstable();
                    }
                    Term { factors: vec![t], codes: codes.into(), g: g[t] as usize, intercept: true, slopes: vec![], slope_vars: vec![], save: false }
                })
                .collect();
            crate::par::with_pool(1, |pool| {
                let st = crate::structure::build(&terms, n, 16, pool).unwrap();
                if st.cell_obs_off.is_some() {
                    return;
                }
                let (m, g1) = (st.m, st.g1);
                let offs = super::super::block_offsets(&st, 1);
                let y: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 9) as f64 * 0.7).collect();
                for k in [0usize, 1, 2, 3, 4, 5, 6, 7, 9, 16, 17] {
                    let x: Vec<f64> = (0..n * k).map(|_| (rng.next_u64() % 2001) as f64 * 1e-3 - 1.0).collect();
                    for packed in [false, true] {
                        let packed_nb2 = if packed { st.packed_nb2(pool) } else { None };
                        let r = Rows { st: &st, y: &y, x_rows: &x, k, offs: &offs, packed_nb2, seg_c1_kind: None, cc: st.cell_codes() };
                        let score = if (1..=16).contains(&k) { 2 * k + k * k } else { 0 };
                        let run1 = |avx2: bool| {
                            let (mut sy1, mut acc) = (vec![0.0; g1], vec![0.0; 2 * m + score]);
                            let f = if avx2 { pass1(&r, 0..g1, &mut sy1, &mut acc, true) } else { pass1_inner::<0, true>(&r, 0..g1, &mut sy1, &mut acc) };
                            (bits(&sy1), bits(&acc), bits(&f.0), f.1, f.2, sy1)
                        };
                        let (a, b) = (run1(false), run1(true));
                        assert!(a == b, "pass 1: {nb} blocks, k = {k}, packed {packed}");
                        let a_r: Vec<f64> = (0..m).map(|j| 0.5 + (j % 13) as f64 * 0.2).collect();
                        let beta0: Vec<f64> = (0..k).map(|j| 0.3 - 0.1 * j as f64).collect();
                        for (use_beta0, want_beta) in [(false, false), (k > 0, false), (k > 0, (2..=16).contains(&k) && nb >= 2)] {
                            let q = Pass2 { sy1: &a.5, a_r: &a_r, beta0: &beta0, use_beta0, lin_lim: 5.0, want_beta };
                            let run2 = |avx2: bool| {
                                let mut acc = vec![0.0; m + if want_beta { k + k * k } else { 0 }];
                                if avx2 { pass2(&r, &q, 0..g1, &mut acc, true) } else { pass2_inner::<0, true>(&r, &q, 0..g1, &mut acc) }
                                bits(&acc)
                            };
                            assert!(run2(false) == run2(true), "pass 2: {nb} blocks, k = {k}, packed {packed}, beta0 {use_beta0} {want_beta}");
                        }
                    }
                }
            })
            .unwrap();
        }
    }
}
