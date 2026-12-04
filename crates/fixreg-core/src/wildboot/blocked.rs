//! Wild bootstrap draws evaluated [`LANES`] at a time: the clustered `11` statistics of the OLS
//! and score bootstraps ([`Draws11`]) and of the WRE bootstrap ([`WreBlock`]) when the error
//! clusters are the bootstrap clusters, and the rows of the heteroskedastic bootstrap
//! ([`HeteroLanes`]).
//!
//! A clustered draw `b` with cluster weights `v` sums, over the clusters `g` in order, `v_g` times
//! the cluster's numerator, coefficient-shift and FE-shift rows (pass 1), then builds each
//! cluster's score from those sums and adds its outer product to the variance (pass 2). The
//! draw-at-a-time loops read every cluster's rows once per draw; here the rows are read once per
//! block of draws and the arithmetic runs across the draws of the block (the innermost index).
//! Each draw still adds its own terms in cluster (or row) order with the same expressions, so the
//! results are those of the draw-at-a-time loops bit for bit.

use std::ops::Range;

use super::BootWeights;
use super::weights::{ClusterDraws, DrawCursor, ONE_BITS, draw_one, hetero_chunk_rng};
use crate::par::{self, CHUNK};
use crate::rng::SplitMix64;

/// Draws per block.
pub(crate) const LANES: usize = 8;

/// Clusters per weight tile (a multiple of 64, as [`ClusterDraws::fill_tile`] requires).
const TILE: usize = 256;

/// One value per draw of a block. Aligned so that whole-vector loads and stores stay single
/// instructions (the `x86-64-v2` tuning splits unaligned 32-byte accesses in two).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Lanes([f64; LANES]);

const ZERO: Lanes = Lanes([0.0; LANES]);

/// Per-cluster data of the `11` draws (cluster = cell, one variance subset).
pub(crate) struct Draws11<'a> {
    g: usize,
    n_tgt: usize,
    q: usize,
    k: usize,
    m_nn: usize,
    /// Per cluster `[R Phi (n_tgt q) | Phi (n_tgt k) | Psi (n_tgt m_nn)]`, each target-major.
    row1: Vec<f64>,
    /// `g * n_tgt * q`.
    a_cell: &'a [f64],
    /// `g * q * k`.
    b_cell: &'a [f64],
    /// `g * q * m_nn`.
    f_cell_z: &'a [f64],
    /// Variance multiplier ([`super::Cells::single_mult`]).
    mult: f64,
}

/// Weights of a block of draws, a tile of clusters at a time.
pub(crate) struct Tiles {
    vt: Vec<Lanes>,
    tmp: Vec<f64>,
    cursors: Vec<DrawCursor>,
}

impl Tiles {
    pub(crate) fn new() -> Self {
        Tiles { vt: vec![ZERO; TILE], tmp: vec![0.0; TILE], cursors: Vec::with_capacity(LANES) }
    }

    /// Back to cluster 0, for draws `b0..b0 + nb` (lanes `nb..` zero).
    #[inline(always)]
    fn start(&mut self, draws: &ClusterDraws, b0: usize, nb: usize) {
        self.cursors.clear();
        self.cursors.extend((b0..b0 + nb).map(|b| draws.cursor(b)));
        self.vt.fill(ZERO);
    }

    /// Weights of clusters `g0..g0 + tl` (the next tile), cluster-major.
    #[inline(always)]
    fn load(&mut self, draws: &ClusterDraws, g0: usize, tl: usize) -> &[Lanes] {
        let Tiles { vt, tmp, cursors } = self;
        if draws.rademacher_words() {
            // Signs straight from one word per draw and 64 clusters: weight j of lane d is 1.0
            // with bit j of word d as its sign bit (the values of `fill_from_rng`).
            let mut keep = [0u64; LANES];
            keep[..cursors.len()].fill(u64::MAX);
            for vt64 in vt[..tl].chunks_mut(64) {
                let mut words = [0u64; LANES];
                for (w, cur) in words.iter_mut().zip(cursors.iter_mut()) {
                    *w = cur.next_word();
                }
                for (j, l) in vt64.iter_mut().enumerate() {
                    let mut x = ZERO;
                    for d in 0..LANES {
                        x.0[d] = f64::from_bits((ONE_BITS | ((words[d] >> j) & 1) << 63) & keep[d]);
                    }
                    *l = x;
                }
            }
        } else {
            for (d, cur) in cursors.iter_mut().enumerate() {
                draws.fill_tile(cur, g0, &mut tmp[..tl]);
                for (vt, &w) in vt[..tl].iter_mut().zip(&tmp[..tl]) {
                    vt.0[d] = w;
                }
            }
        }
        &vt[..tl]
    }
}

/// `acc[j] = sum_g v_g * rows[g * w1 + j]` over the clusters `g` in order, for draws
/// `b0..b0 + nb` (pass 1 of the blocked loops).
#[inline(always)]
fn cluster_sums(draws: &ClusterDraws, tiles: &mut Tiles, b0: usize, nb: usize, rows: &[f64], w1: usize, acc: &mut [Lanes]) {
    let g = rows.len() / w1.max(1);
    acc.fill(ZERO);
    tiles.start(draws, b0, nb);
    for g0 in (0..g).step_by(TILE) {
        let tl = TILE.min(g - g0);
        let vts = tiles.load(draws, g0, tl);
        let rows = &rows[g0 * w1..(g0 + tl) * w1];
        let mut j = 0;
        while j < w1 {
            let u = (w1 - j).min(4);
            let acc = &mut acc[j..j + u];
            match u {
                4 => pass1_group::<4>(acc, vts, rows, w1, j),
                3 => pass1_group::<3>(acc, vts, rows, w1, j),
                2 => pass1_group::<2>(acc, vts, rows, w1, j),
                _ => pass1_group::<1>(acc, vts, rows, w1, j),
            }
            j += u;
        }
    }
}

/// Work buffers of one task.
pub(crate) struct Scratch {
    acc1: Vec<Lanes>,
    tiles: Tiles,
    r: Vec<Lanes>,
    var: Vec<Lanes>,
    num: Vec<f64>,
    v: Vec<f64>,
}

impl Scratch {
    /// Numerator (`n_tgt * q`) of lane `d` of the last block.
    pub(crate) fn num(&self, d: usize) -> &[f64] {
        let m = self.r.len();
        &self.num[d * m..(d + 1) * m]
    }

    /// Variance (`m * m`, `m = n_tgt * q`) of lane `d` of the last block.
    pub(crate) fn var(&self, d: usize) -> &[f64] {
        let m = self.r.len();
        &self.v[d * m * m..(d + 1) * m * m]
    }
}

/// `acc[u] += v_g * rows[g][j + u]` over the clusters `g` of a tile, in order, for `u < U`: the
/// accumulators stay in registers across the tile.
#[inline(always)]
fn pass1_group<const U: usize>(acc: &mut [Lanes], vts: &[Lanes], rows: &[f64], w1: usize, j: usize) {
    let mut a: [Lanes; U] = std::array::from_fn(|u| acc[u]);
    for (&v, row) in vts.iter().zip(rows.chunks_exact(w1)) {
        let x: [f64; U] = row[j..j + U].try_into().expect("U columns");
        for u in 0..U {
            for d in 0..LANES {
                a[u].0[d] += v.0[d] * x[u];
            }
        }
    }
    acc[..U].copy_from_slice(&a);
}

impl<'a> Draws11<'a> {
    /// `r_phi` (`g * n_tgt * q`), `phi` (`g * n_tgt * k`) and `psi` (`g * n_tgt * m_nn`) are the
    /// pass-1 rows, cluster-major then target-major.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        g: usize,
        (n_tgt, q, k, m_nn): (usize, usize, usize, usize),
        r_phi: &[f64],
        phi: &[f64],
        psi: &[f64],
        a_cell: &'a [f64],
        b_cell: &'a [f64],
        f_cell_z: &'a [f64],
        mult: f64,
    ) -> Self {
        let (wq, wk, wn) = (n_tgt * q, n_tgt * k, n_tgt * m_nn);
        let mut row1 = Vec::with_capacity(g * (wq + wk + wn));
        for c in 0..g {
            row1.extend_from_slice(&r_phi[c * wq..(c + 1) * wq]);
            row1.extend_from_slice(&phi[c * wk..(c + 1) * wk]);
            row1.extend_from_slice(&psi[c * wn..(c + 1) * wn]);
        }
        Draws11 { g, n_tgt, q, k, m_nn, row1, a_cell, b_cell, f_cell_z, mult }
    }

    fn w1(&self) -> usize {
        self.n_tgt * (self.q + self.k + self.m_nn)
    }

    pub(crate) fn scratch(&self) -> Scratch {
        let m = self.n_tgt * self.q;
        Scratch {
            acc1: vec![ZERO; self.w1()],
            tiles: Tiles::new(),
            r: vec![ZERO; m],
            var: vec![ZERO; m * m],
            num: vec![0.0; LANES * m],
            v: vec![0.0; LANES * m * m],
        }
    }

    /// Evaluates draws `b0..b0 + nb` (`nb <= LANES`); read the results with [`Scratch::num`] and
    /// [`Scratch::var`].
    pub(crate) fn eval(&self, draws: &ClusterDraws, b0: usize, nb: usize, s: &mut Scratch) {
        debug_assert!((1..=LANES).contains(&nb));
        #[cfg(target_arch = "x86_64")]
        {
            if par::has_avx2_fma() {
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { self.eval_avx2(draws, b0, nb, s) };
            }
        }
        self.eval_impl(draws, b0, nb, s);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn eval_avx2(&self, draws: &ClusterDraws, b0: usize, nb: usize, s: &mut Scratch) {
        self.eval_impl(draws, b0, nb, s);
    }

    #[inline(always)]
    fn eval_impl(&self, draws: &ClusterDraws, b0: usize, nb: usize, s: &mut Scratch) {
        let (g, n_tgt, q, k) = (self.g, self.n_tgt, self.q, self.k);
        let w1 = self.w1();
        let m = n_tgt * q;
        let Scratch { acc1, tiles, r, var, num, v: v_out } = s;

        // Pass 1: num / db / gamma = sum_g v_g * row1_g.
        cluster_sums(draws, tiles, b0, nb, &self.row1, w1, acc1);

        // Pass 2: cluster scores and their outer products.
        let (db, gam) = acc1[m..].split_at(n_tgt * k);
        var.fill(ZERO);
        tiles.start(draws, b0, nb);
        for g0 in (0..g).step_by(TILE) {
            let tl = TILE.min(g - g0);
            let vts = tiles.load(draws, g0, tl);
            match m {
                1 => self.pass2_tile::<1, 4>(g0, vts, db, gam, var),
                2 => self.pass2_tile::<2, 2>(g0, vts, db, gam, var),
                3 => self.pass2_tile::<3, 1>(g0, vts, db, gam, var),
                4 => self.pass2_tile::<4, 1>(g0, vts, db, gam, var),
                _ => self.pass2_tile_any(g0, vts, db, gam, r, var),
            }
        }

        for d in 0..nb {
            for (j, x) in num[d * m..(d + 1) * m].iter_mut().enumerate() {
                *x = acc1[j].0[d];
            }
            let v = &mut v_out[d * m * m..(d + 1) * m * m];
            for ii in 0..m {
                for jj in 0..m {
                    v[ii * m + jj] = var[ii.min(jj) * m + ii.max(jj)].0[d];
                }
            }
        }
    }

    /// Pass 2 over the clusters `g0..g0 + vts.len()` for `m = M` scores per cluster, `C` clusters
    /// at a time: their dot products are independent, so they run interleaved, and the outer
    /// products are then added cluster by cluster.
    #[inline(always)]
    fn pass2_tile<const M: usize, const C: usize>(&self, g0: usize, vts: &[Lanes], db: &[Lanes], gam: &[Lanes], var: &mut [Lanes]) {
        let mut i = 0;
        while i + C <= vts.len() {
            self.pass2_cells::<M, C>(g0 + i, &vts[i..i + C], db, gam, var);
            i += C;
        }
        while i < vts.len() {
            self.pass2_cells::<M, 1>(g0 + i, &vts[i..i + 1], db, gam, var);
            i += 1;
        }
    }

    #[inline(always)]
    fn pass2_cells<const M: usize, const C: usize>(&self, c0: usize, vts: &[Lanes], db: &[Lanes], gam: &[Lanes], var: &mut [Lanes]) {
        let (n_tgt, q, k, m_nn) = (self.n_tgt, self.q, self.k, self.m_nn);
        // Score `ta = t * q + a`: target `t`, hypothesis row `a`.
        let ts: [usize; M] = std::array::from_fn(|ta| ta / q);
        let az: [usize; M] = std::array::from_fn(|ta| ta % q);
        let mut fit = [[ZERO; M]; C];
        for l in 0..k {
            for cc in 0..C {
                let b_c = &self.b_cell[(c0 + cc) * q * k..(c0 + cc + 1) * q * k];
                for ta in 0..M {
                    let (x, dbl) = (b_c[az[ta] * k + l], db[ts[ta] * k + l]);
                    for d in 0..LANES {
                        fit[cc][ta].0[d] += x * dbl.0[d];
                    }
                }
            }
        }
        let mut val = [[ZERO; M]; C];
        for cc in 0..C {
            let a_c = &self.a_cell[(c0 + cc) * n_tgt * q..(c0 + cc + 1) * n_tgt * q];
            let v = vts[cc];
            for ta in 0..M {
                let ac = a_c[ta];
                for d in 0..LANES {
                    val[cc][ta].0[d] = v.0[d] * ac - fit[cc][ta].0[d];
                }
            }
        }
        if m_nn > 0 {
            let mut p = [[ZERO; M]; C];
            for pi in 0..m_nn {
                for cc in 0..C {
                    for ta in 0..M {
                        let (x, gp) = (self.f_cell_z[((c0 + cc) * q + az[ta]) * m_nn + pi], gam[ts[ta] * m_nn + pi]);
                        for d in 0..LANES {
                            p[cc][ta].0[d] += x * gp.0[d];
                        }
                    }
                }
            }
            for cc in 0..C {
                for ta in 0..M {
                    for d in 0..LANES {
                        val[cc][ta].0[d] -= p[cc][ta].0[d];
                    }
                }
            }
        }
        for r in &val {
            for ii in 0..M {
                let mut ri = r[ii];
                for x in &mut ri.0 {
                    *x *= self.mult;
                }
                for jj in ii..M {
                    let (mut o, rj) = (var[ii * M + jj], r[jj]);
                    for d in 0..LANES {
                        o.0[d] += ri.0[d] * rj.0[d];
                    }
                    var[ii * M + jj] = o;
                }
            }
        }
    }

    /// [`Self::pass2_tile`] for any number of scores per cluster, one cluster at a time.
    #[inline(always)]
    fn pass2_tile_any(&self, g0: usize, vts: &[Lanes], db: &[Lanes], gam: &[Lanes], r: &mut [Lanes], var: &mut [Lanes]) {
        let (n_tgt, q, k, m_nn) = (self.n_tgt, self.q, self.k, self.m_nn);
        let m = n_tgt * q;
        for (i, v) in vts.iter().enumerate() {
            let c = g0 + i;
            let b_c = &self.b_cell[c * q * k..(c + 1) * q * k];
            for t in 0..n_tgt {
                let a_c = &self.a_cell[(c * n_tgt + t) * q..(c * n_tgt + t + 1) * q];
                let db_t = &db[t * k..(t + 1) * k];
                for a in 0..q {
                    let mut fit = ZERO;
                    for (&x, dbl) in b_c[a * k..(a + 1) * k].iter().zip(db_t) {
                        for d in 0..LANES {
                            fit.0[d] += x * dbl.0[d];
                        }
                    }
                    let mut val = ZERO;
                    for d in 0..LANES {
                        val.0[d] = v.0[d] * a_c[a] - fit.0[d];
                    }
                    if m_nn > 0 {
                        let gam_t = &gam[t * m_nn..(t + 1) * m_nn];
                        let mut p = ZERO;
                        for (&x, gp) in self.f_cell_z[(c * q + a) * m_nn..(c * q + a + 1) * m_nn].iter().zip(gam_t) {
                            for d in 0..LANES {
                                p.0[d] += x * gp.0[d];
                            }
                        }
                        for d in 0..LANES {
                            val.0[d] -= p.0[d];
                        }
                    }
                    r[t * q + a] = val;
                }
            }
            for ii in 0..m {
                let mut ri = r[ii];
                for x in &mut ri.0 {
                    *x *= self.mult;
                }
                for jj in ii..m {
                    let o = &mut var[ii * m + jj];
                    for d in 0..LANES {
                        o.0[d] += ri.0[d] * r[jj].0[d];
                    }
                }
            }
        }
    }
}

/// Per-cell data of the clustered WRE draws (cluster = cell, one variance subset): `l`
/// instruments, `m` endogenous regressors, `q` restrictions, `m_nn` non-nested FE columns.
pub(crate) struct WreCells<'a> {
    pub l: usize,
    pub m: usize,
    pub q: usize,
    pub m_nn: usize,
    /// `g * l`.
    pub cell_u1: &'a [f64],
    /// `g * l * m`.
    pub cell_u2: &'a [f64],
    /// `g * l * l`.
    pub a_zz_cell: &'a [f64],
    /// `g * l * m_nn`.
    pub f_cell_z: &'a [f64],
    pub mult: f64,
}

/// Work buffers of the blocked WRE draws: pass 1 ([`Self::sums`]), the scalar solve of each
/// draw (by the caller, [`Self::sum`] / [`Self::set_lane`]), pass 2 ([`Self::cells`]).
pub(crate) struct WreBlock {
    acc1: Vec<Lanes>,
    tiles: Tiles,
    eta: Vec<Lanes>,
    delta: Vec<Lanes>,
    cb: Vec<Lanes>,
    sz: Vec<Lanes>,
    qc: Vec<Lanes>,
    pu2: Vec<Lanes>,
    var: Vec<Lanes>,
    v: Vec<f64>,
}

impl WreBlock {
    pub(crate) fn new(w1: usize, l: usize, m: usize, q: usize) -> Self {
        WreBlock {
            acc1: vec![ZERO; w1],
            tiles: Tiles::new(),
            eta: vec![ZERO; l],
            delta: vec![ZERO; m],
            cb: vec![ZERO; q * l],
            sz: vec![ZERO; l],
            qc: vec![ZERO; q],
            pu2: vec![ZERO; m],
            var: vec![ZERO; q * q],
            v: vec![0.0; LANES * q * q],
        }
    }

    /// Pass 1 for draws `b0..b0 + nb`: `sum(j, d) = sum_g v_g * rows[g * w1 + j]` for lane `d`.
    pub(crate) fn sums(&mut self, draws: &ClusterDraws, b0: usize, nb: usize, rows: &[f64], w1: usize) {
        for x in [&mut self.eta, &mut self.delta, &mut self.cb] {
            x.fill(ZERO);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if par::has_avx2_fma() {
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { Self::sums_avx2(draws, &mut self.tiles, b0, nb, rows, w1, &mut self.acc1) };
            }
        }
        cluster_sums(draws, &mut self.tiles, b0, nb, rows, w1, &mut self.acc1);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn sums_avx2(draws: &ClusterDraws, tiles: &mut Tiles, b0: usize, nb: usize, rows: &[f64], w1: usize, acc: &mut [Lanes]) {
        cluster_sums(draws, tiles, b0, nb, rows, w1, acc);
    }

    pub(crate) fn sum(&self, j: usize, d: usize) -> f64 {
        self.acc1[j].0[d]
    }

    /// Lane `d`'s solve: `eta` (`l`), the endogenous coefficient shifts `delta` (`m`) and `cb`
    /// (`q * l`).
    pub(crate) fn set_lane(&mut self, d: usize, eta: &[f64], delta: &[f64], cb: &[f64]) {
        for (dst, src) in [(&mut self.eta, eta), (&mut self.delta, delta), (&mut self.cb, cb)] {
            for (l, &x) in dst.iter_mut().zip(src) {
                l.0[d] = x;
            }
        }
    }

    /// Variance (`q * q`) of lane `d` after [`Self::cells`].
    pub(crate) fn var(&self, d: usize) -> &[f64] {
        let qq = self.var.len();
        &self.v[d * qq..(d + 1) * qq]
    }

    /// Pass 2 for the draws of the last [`Self::sums`]: the cells' scores
    /// `cb * (v_c u1_c - P u1_c - A_zz,c eta - (v_c U2_c - P U2_c) delta)` and their variance.
    pub(crate) fn cells(&mut self, wc: &WreCells, draws: &ClusterDraws, b0: usize, nb: usize) {
        #[cfg(target_arch = "x86_64")]
        {
            if par::has_avx2_fma() {
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { self.cells_avx2(wc, draws, b0, nb) };
            }
        }
        self.cells_impl(wc, draws, b0, nb);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn cells_avx2(&mut self, wc: &WreCells, draws: &ClusterDraws, b0: usize, nb: usize) {
        self.cells_impl(wc, draws, b0, nb);
    }

    #[inline(always)]
    fn cells_impl(&mut self, wc: &WreCells, draws: &ClusterDraws, b0: usize, nb: usize) {
        let (l, m, q, m_nn) = (wc.l, wc.m, wc.q, wc.m_nn);
        let g = wc.cell_u1.len() / l;
        let WreBlock { acc1, tiles, eta, delta, cb, sz, qc, pu2, var, v: v_out } = self;
        let gam = &acc1[l + l * m..];
        var.fill(ZERO);
        tiles.start(draws, b0, nb);
        for g0 in (0..g).step_by(TILE) {
            let tl = TILE.min(g - g0);
            let vts = tiles.load(draws, g0, tl);
            for (i, &vg) in vts.iter().enumerate() {
                let c = g0 + i;
                let cu1 = &wc.cell_u1[c * l..(c + 1) * l];
                let cu2 = &wc.cell_u2[c * l * m..(c + 1) * l * m];
                let azzc = &wc.a_zz_cell[c * l * l..(c + 1) * l * l];
                for d in 0..l {
                    let mut val = ZERO;
                    for x in 0..LANES {
                        val.0[x] = vg.0[x] * cu1[d];
                    }
                    if m_nn > 0 {
                        let frow = &wc.f_cell_z[(c * l + d) * m_nn..(c * l + d + 1) * m_nn];
                        let mut pu1 = ZERO;
                        for (&f, g1) in frow.iter().zip(&gam[..m_nn]) {
                            let g1 = *g1;
                            for x in 0..LANES {
                                pu1.0[x] += f * g1.0[x];
                            }
                        }
                        for (r, pr) in pu2.iter_mut().enumerate() {
                            let mut s = ZERO;
                            for (&f, gr) in frow.iter().zip(&gam[(1 + r) * m_nn..(2 + r) * m_nn]) {
                                let gr = *gr;
                                for x in 0..LANES {
                                    s.0[x] += f * gr.0[x];
                                }
                            }
                            *pr = s;
                        }
                        for x in 0..LANES {
                            val.0[x] -= pu1.0[x];
                        }
                    }
                    let mut az = ZERO;
                    for (&a, e) in azzc[d * l..(d + 1) * l].iter().zip(eta.iter()) {
                        let e = *e;
                        for x in 0..LANES {
                            az.0[x] += a * e.0[x];
                        }
                    }
                    let mut u2 = ZERO;
                    for r in 0..m {
                        let (c2, dr) = (cu2[d * m + r], delta[r]);
                        let mut t = ZERO;
                        for x in 0..LANES {
                            t.0[x] = vg.0[x] * c2;
                        }
                        if m_nn > 0 {
                            let p = pu2[r];
                            for x in 0..LANES {
                                t.0[x] -= p.0[x];
                            }
                        }
                        for x in 0..LANES {
                            u2.0[x] += t.0[x] * dr.0[x];
                        }
                    }
                    let mut out = ZERO;
                    for x in 0..LANES {
                        out.0[x] = val.0[x] - az.0[x] - u2.0[x];
                    }
                    sz[d] = out;
                }
                for (a, qa) in qc.iter_mut().enumerate() {
                    let mut s = ZERO;
                    for (cbl, szl) in cb[a * l..(a + 1) * l].iter().zip(sz.iter()) {
                        let (cbl, szl) = (*cbl, *szl);
                        for x in 0..LANES {
                            s.0[x] += cbl.0[x] * szl.0[x];
                        }
                    }
                    *qa = s;
                }
                for ii in 0..q {
                    let mut ri = qc[ii];
                    for x in &mut ri.0 {
                        *x *= wc.mult;
                    }
                    for jj in ii..q {
                        let (mut o, rj) = (var[ii * q + jj], qc[jj]);
                        for x in 0..LANES {
                            o.0[x] += ri.0[x] * rj.0[x];
                        }
                        var[ii * q + jj] = o;
                    }
                }
            }
        }
        for d in 0..nb {
            let v = &mut v_out[d * q * q..(d + 1) * q * q];
            for ii in 0..q {
                for jj in 0..q {
                    v[ii * q + jj] = var[ii.min(jj) * q + ii.max(jj)].0[d];
                }
            }
        }
    }
}

/// Rows of the heteroskedastic wild bootstrap (one weight per row and draw, no frequency
/// weights, no FE or one plain FE term) evaluated for [`LANES`] draws at a time: each draw keeps
/// its own stream per row chunk and adds its row terms in row order with the expressions of the
/// draw-at-a-time loop, so the sums are bit for bit those of that loop.
pub(crate) struct HeteroLanes<'a> {
    pub k: usize,
    pub n_tgt: usize,
    pub q: usize,
    /// `n_tgt == 2`, `q == 1`: the 3 affine moments instead of the `q(q+1)/2` meat.
    pub affine: bool,
    /// `n * k`, row-major.
    pub x: &'a [f64],
    pub w: Option<&'a [f64]>,
    pub targets: &'a [Vec<f64>],
    /// One-way FE: level of each row and the number of levels.
    pub fe: Option<(&'a [u32], usize)>,
    /// `n * q`.
    pub z: &'a [f64],
    pub denom_sq_mult: &'a [f64],
    pub eff_ssc: f64,
    pub weights: BootWeights,
    pub seed: u64,
}

impl HeteroLanes<'_> {
    fn fe_dim(&self) -> usize {
        self.fe.map_or(0, |(_, g)| g)
    }

    /// Weights of the block's lanes for the next row (lanes `nb..` zero).
    #[inline(always)]
    fn draw(&self, rngs: &mut [SplitMix64]) -> Lanes {
        let mut v = ZERO;
        for (x, rng) in v.0.iter_mut().zip(rngs.iter_mut()) {
            *x = draw_one(self.weights, rng);
        }
        v
    }

    /// Pass 1 over the rows `range` (chunk `range.start / CHUNK`) for draws `b0..b0 + b_cnt`:
    /// `acc` as in the draw-at-a-time loop (`X' W u*` then `D' W u*`, draw-major).
    pub(crate) fn pass1(&self, range: Range<usize>, b0: usize, b_cnt: usize, acc: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            if par::has_avx2_fma() {
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { self.pass1_avx2(range, b0, b_cnt, acc) };
            }
        }
        self.pass1_impl(range, b0, b_cnt, acc);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pass1_avx2(&self, range: Range<usize>, b0: usize, b_cnt: usize, acc: &mut [f64]) {
        self.pass1_impl(range, b0, b_cnt, acc);
    }

    #[inline(always)]
    fn pass1_impl(&self, range: Range<usize>, b0: usize, b_cnt: usize, acc: &mut [f64]) {
        let (k, n_tgt, fe_dim) = (self.k, self.n_tgt, self.fe_dim());
        let ci = range.start / CHUNK;
        let sx_len = b_cnt * n_tgt * k;
        let mut ax = vec![ZERO; n_tgt * k];
        let mut afe = vec![ZERO; n_tgt * fe_dim];
        let mut rngs = Vec::with_capacity(LANES);
        for j0 in (0..b_cnt).step_by(LANES) {
            let nb = LANES.min(b_cnt - j0);
            rngs.clear();
            rngs.extend((0..nb).map(|d| hetero_chunk_rng(self.seed, b0 + j0 + d, ci)));
            ax.fill(ZERO);
            afe.fill(ZERO);
            for i in range.clone() {
                let wi = self.w.map_or(1.0, |w| w[i]);
                let s1 = self.draw(&mut rngs);
                let xr = &self.x[i * k..(i + 1) * k];
                let mut w_s1 = ZERO;
                for d in 0..LANES {
                    w_s1.0[d] = wi * s1.0[d];
                }
                for t in 0..n_tgt {
                    let u = self.targets[t][i];
                    let mut val = ZERO;
                    for d in 0..LANES {
                        val.0[d] = w_s1.0[d] * u;
                    }
                    for (a, &x) in ax[t * k..(t + 1) * k].iter_mut().zip(xr) {
                        let mut o = *a;
                        for d in 0..LANES {
                            o.0[d] += val.0[d] * x;
                        }
                        *a = o;
                    }
                    if let Some((codes, _)) = self.fe {
                        let a = &mut afe[t * fe_dim + codes[i] as usize];
                        let mut o = *a;
                        for d in 0..LANES {
                            o.0[d] += val.0[d];
                        }
                        *a = o;
                    }
                }
            }
            for d in 0..nb {
                let bi = j0 + d;
                for (j, a) in ax.iter().enumerate() {
                    acc[bi * n_tgt * k + j] = a.0[d];
                }
                for (j, a) in afe.iter().enumerate() {
                    acc[sx_len + bi * n_tgt * fe_dim + j] = a.0[d];
                }
            }
        }
    }

    /// Pass 2 over the rows `range` for draws `b0..b0 + b_cnt` given each draw's coefficient
    /// shifts `delta_beta` (`b_cnt * n_tgt * k`) and FE shifts `gamma_fe`
    /// (`b_cnt * n_tgt * fe_dim`): `acc` as in the draw-at-a-time loop (3 affine moments or the
    /// packed upper meat per draw).
    pub(crate) fn pass2(&self, range: Range<usize>, b0: usize, b_cnt: usize, delta_beta: &[f64], gamma_fe: &[f64], acc: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            if par::has_avx2_fma() {
                // SAFETY: the CPU has AVX2 and FMA.
                return unsafe { self.pass2_avx2(range, b0, b_cnt, delta_beta, gamma_fe, acc) };
            }
        }
        self.pass2_impl(range, b0, b_cnt, delta_beta, gamma_fe, acc);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn pass2_avx2(&self, range: Range<usize>, b0: usize, b_cnt: usize, delta_beta: &[f64], gamma_fe: &[f64], acc: &mut [f64]) {
        self.pass2_impl(range, b0, b_cnt, delta_beta, gamma_fe, acc);
    }

    #[inline(always)]
    fn pass2_impl(&self, range: Range<usize>, b0: usize, b_cnt: usize, delta_beta: &[f64], gamma_fe: &[f64], acc: &mut [f64]) {
        let (k, n_tgt, q, fe_dim) = (self.k, self.n_tgt, self.q, self.fe_dim());
        let ci = range.start / CHUNK;
        let m_len = if self.affine { 3 } else { q * (q + 1) / 2 };
        let mut dl = vec![ZERO; n_tgt * k];
        let mut gl = vec![ZERO; n_tgt * fe_dim];
        let mut am = vec![ZERO; m_len];
        let mut rngs = Vec::with_capacity(LANES);
        for j0 in (0..b_cnt).step_by(LANES) {
            let nb = LANES.min(b_cnt - j0);
            rngs.clear();
            rngs.extend((0..nb).map(|d| hetero_chunk_rng(self.seed, b0 + j0 + d, ci)));
            dl.fill(ZERO);
            gl.fill(ZERO);
            for d in 0..nb {
                let bi = j0 + d;
                for (j, l) in dl.iter_mut().enumerate() {
                    l.0[d] = delta_beta[bi * n_tgt * k + j];
                }
                for (j, l) in gl.iter_mut().enumerate() {
                    l.0[d] = gamma_fe[bi * n_tgt * fe_dim + j];
                }
            }
            am.fill(ZERO);
            for i in range.clone() {
                let wi = self.w.map_or(1.0, |w| w[i]);
                let s1 = self.draw(&mut rngs);
                let xr = &self.x[i * k..(i + 1) * k];
                let zr = &self.z[i * q..(i + 1) * q];
                let base_mult = self.eff_ssc * self.denom_sq_mult[i];
                let mut proj = [ZERO; 2];
                for (t, pt) in proj.iter_mut().enumerate().take(n_tgt) {
                    let mut p = ZERO;
                    for (&x, dv) in xr.iter().zip(&dl[t * k..(t + 1) * k]) {
                        let dv = *dv;
                        for d in 0..LANES {
                            p.0[d] += x * dv.0[d];
                        }
                    }
                    if let Some((codes, _)) = self.fe {
                        let g = gl[t * fe_dim + codes[i] as usize];
                        for d in 0..LANES {
                            p.0[d] += g.0[d];
                        }
                    }
                    *pt = p;
                }
                if self.affine {
                    let (u0, u1) = (self.targets[0][i], self.targets[1][i]);
                    let fac = base_mult * zr[0] * zr[0];
                    let (mut m0, mut m1, mut m2) = (am[0], am[1], am[2]);
                    for d in 0..LANES {
                        let s0 = wi * (u0 * s1.0[d] - proj[0].0[d]);
                        let s1v = wi * (u1 * s1.0[d] - proj[1].0[d]);
                        m0.0[d] += fac * (s0 * s0);
                        m1.0[d] += fac * (s0 * s1v);
                        m2.0[d] += fac * (s1v * s1v);
                    }
                    (am[0], am[1], am[2]) = (m0, m1, m2);
                } else {
                    let u0 = self.targets[0][i];
                    let mut scalar = ZERO;
                    for d in 0..LANES {
                        let st = wi * (u0 * s1.0[d] - proj[0].0[d]);
                        scalar.0[d] = base_mult * st * st;
                    }
                    let mut pos = 0usize;
                    for a in 0..q {
                        let mut sza = ZERO;
                        for d in 0..LANES {
                            sza.0[d] = scalar.0[d] * zr[a];
                        }
                        for &zb in &zr[a..] {
                            let mut o = am[pos];
                            for d in 0..LANES {
                                o.0[d] += sza.0[d] * zb;
                            }
                            am[pos] = o;
                            pos += 1;
                        }
                    }
                }
            }
            for d in 0..nb {
                for (j, a) in am.iter().enumerate() {
                    acc[(j0 + d) * m_len + j] = a.0[d];
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: evaluate every draw on its own (the reference for the blocked loop).
    pub(crate) static PER_DRAW: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the blocked loop may be used (always outside tests).
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    {
        if PER_DRAW.with(std::cell::Cell::get) {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::PER_DRAW;
    use crate::api::Ctx;
    use crate::fit::{self, FactorCol, FeTerm, FitInput, FitSpec, Model, VcovKind};
    use crate::rng::SplitMix64;
    use crate::wildboot::{BootType, BootWeights, Hypothesis, WildBootSpec};

    struct Data {
        y: Vec<f64>,
        y_iv: Vec<f64>,
        e1: Vec<f64>,
        z1: Vec<f64>,
        z2: Vec<f64>,
        y_pois: Vec<f64>,
        x1: Vec<f64>,
        x2: Vec<f64>,
        w: Vec<f64>,
        cl: Vec<f64>,
        cl_small: Vec<f64>,
        nested: Vec<f64>,
        cross: Vec<f64>,
    }

    /// `n` rows, `g` clusters (several weight tiles), a FE nested in the clusters and a crossed one.
    fn data(n: usize, g: usize) -> Data {
        let mut rng = SplitMix64::new(91);
        let mut d = Data { y: vec![], y_iv: vec![], e1: vec![], z1: vec![], z2: vec![], y_pois: vec![], x1: vec![], x2: vec![], w: vec![], cl: vec![], cl_small: vec![], nested: vec![], cross: vec![] };
        let ce: Vec<f64> = (0..g).map(|_| rng.next_f64() - 0.5).collect();
        for _ in 0..n {
            let c = (rng.next_u64() % g as u64) as usize;
            let (x1, x2) = (rng.next_f64() - 0.5, rng.next_f64());
            let cross = (rng.next_u64() % 7) as f64;
            let e = rng.next_f64() - 0.5 + ce[c];
            d.y.push(0.3 * x1 - 0.2 * x2 + 0.1 * cross + e);
            let (z1, z2, v) = (rng.next_f64() - 0.5, rng.next_f64() - 0.5, rng.next_f64() - 0.5);
            let e1 = 0.8 * z1 - 0.5 * z2 + 0.3 * x1 + v;
            d.y_iv.push(0.4 * e1 + 0.3 * x1 - 0.2 * x2 + e + 0.5 * v);
            d.e1.push(e1);
            d.z1.push(z1);
            d.z2.push(z2);
            d.y_pois.push(((0.4 * x1 + 0.2 * x2 + e).exp() * 2.0).floor());
            d.x1.push(x1);
            d.x2.push(x2);
            d.w.push(0.5 + rng.next_f64());
            d.cl.push(c as f64);
            d.cl_small.push((c % 6) as f64);
            d.nested.push((c / 3) as f64);
            d.cross.push(cross);
        }
        d
    }

    /// Statistic, p-value, interval and draws (bits) with the blocked loop on and off.
    fn same_bits(input: &FitInput, spec: &FitSpec, wb: &fit::WildBootOptions, label: &str) {
        let run = |per_draw: bool| {
            PER_DRAW.with(|c| c.set(per_draw));
            let out = fit::wildboot(input, spec, wb, &Ctx::quiet(3)).unwrap().result;
            PER_DRAW.with(|c| c.set(false));
            let mut bits: Vec<u64> = vec![out.stat.to_bits(), out.p_val.to_bits()];
            if let Some((lo, hi)) = out.conf_int {
                bits.extend([lo.to_bits(), hi.to_bits()]);
            }
            bits.extend(out.t_boot.iter().map(|x| x.to_bits()));
            bits
        };
        let (a, b) = (run(true), run(false));
        assert!(a.len() > 4, "{label}: no draws");
        assert_eq!(a, b, "{label}");
    }

    #[test]
    fn blocked_draws_equal_per_draw() {
        let d = data(2400, 300);
        let base = FitInput {
            n: d.y.len(),
            y: &d.y,
            x: vec![&d.x1, &d.x2],
            factors: vec![FactorCol::F64(&d.cl), FactorCol::F64(&d.nested), FactorCol::F64(&d.cross), FactorCol::F64(&d.cl_small)],
            factor_names: vec!["cl".into(), "nested".into(), "cross".into(), "cl_small".into()],
            cluster: vec![vec![0]],
            ..Default::default()
        };
        let spec = FitSpec { model: Model::Ols, vcov: VcovKind::Cluster, ..Default::default() };
        let fe = |f: &[usize]| f.iter().map(|&i| FeTerm { factors: vec![i], intercept: true, slopes: vec![] }).collect::<Vec<_>>();
        // H0: b_x1 = 0.1, and (q = 2) b_x1 = b_x2 = 0, over k coefficients.
        let hyp1 = |k: usize| Hypothesis::new((0..k).map(|j| f64::from(u8::from(j == 0))).collect(), vec![0.1], 1, k).unwrap();
        let hyp2 = |k: usize| Hypothesis::new((0..2 * k).map(|j| f64::from(u8::from(j == 0 || j == k + 1))).collect(), vec![0.0, 0.0], 2, k).unwrap();
        let wspec = |weights, reps, impose_null, conf_int| WildBootSpec { reps, weights, impose_null, conf_int, seed: 7, ..WildBootSpec::default() };
        let all = [BootWeights::Rademacher, BootWeights::Webb, BootWeights::Mammen, BootWeights::Normal];
        for (fes, weighted) in [(vec![], false), (vec![1], true), (vec![2], false), (vec![1, 2], true)] {
            let input = FitInput { fe: fe(&fes), weights: weighted.then_some(&d.w[..]), ..base.clone() };
            let k = 2 + usize::from(fes.is_empty());
            for w in all {
                for (hyp, impose_null, conf_int) in [(hyp1(k), true, true), (hyp1(k), false, true), (hyp1(k), true, false), (hyp2(k), true, false)] {
                    let wb = fit::WildBootOptions { hyp: hyp.clone(), spec: wspec(w, 37, impose_null, conf_int), bootcluster: None };
                    same_bits(&input, &spec, &wb, &format!("ols fe={fes:?} w={weighted} {w:?} q={} null={impose_null} ci={conf_int}", hyp.q));
                }
            }
        }
        // Six clusters: Rademacher draws enumerate all 64 sign vectors.
        let input = FitInput { cluster: vec![vec![3]], ..base.clone() };
        let wb = fit::WildBootOptions { hyp: hyp1(3), spec: wspec(BootWeights::Rademacher, 99, true, true), bootcluster: None };
        same_bits(&input, &spec, &wb, "enumeration");
        // WRE (IV): one endogenous regressor, two instruments.
        let ivb = FitInput { y: &d.y_iv, endog: vec![&d.e1], inst: vec![&d.z1, &d.z2], ..base.clone() };
        for (fes, weighted) in [(vec![], false), (vec![1], true), (vec![2], false), (vec![1, 2], true)] {
            let input = FitInput { fe: fe(&fes), weights: weighted.then_some(&d.w[..]), ..ivb.clone() };
            let k = 3 + usize::from(fes.is_empty());
            for w in [BootWeights::Rademacher, BootWeights::Webb, BootWeights::Normal] {
                for (hyp, impose_null, conf_int) in [(hyp1(k), true, true), (hyp1(k), false, true), (hyp2(k), true, false)] {
                    let wb = fit::WildBootOptions { hyp: hyp.clone(), spec: wspec(w, 37, impose_null, conf_int), bootcluster: None };
                    same_bits(&input, &spec, &wb, &format!("wre fe={fes:?} w={weighted} {w:?} q={} null={impose_null} ci={conf_int}", hyp.q));
                }
            }
        }
        // Heteroskedastic: no FE, one plain FE (one-way projection), two FEs (dense projection,
        // then too many levels for it), HC2/HC3 variants, weights.
        let small = |v: &[f64]| v.iter().map(|x| (x % 5.0).floor()).collect::<Vec<_>>();
        let (cross5, nested5) = (small(&d.cross), small(&d.nested));
        let het = FitInput {
            cluster: vec![],
            factors: vec![FactorCol::F64(&d.cl), FactorCol::F64(&d.nested), FactorCol::F64(&cross5), FactorCol::F64(&nested5)],
            ..base.clone()
        };
        let hspec = FitSpec { vcov: VcovKind::Hetero, ..spec.clone() };
        for (fes, weighted) in [(vec![], false), (vec![1], true), (vec![2, 3], false), (vec![0, 2], true)] {
            let input = FitInput { fe: fe(&fes), weights: weighted.then_some(&d.w[..]), ..het.clone() };
            let k = 2 + usize::from(fes.is_empty());
            for (bt, w) in [(BootType::T11, BootWeights::Rademacher), (BootType::T21, BootWeights::Webb), (BootType::T31, BootWeights::Mammen), (BootType::T33, BootWeights::Normal)] {
                for (hyp, impose_null, conf_int) in [(hyp1(k), true, true), (hyp1(k), false, true), (hyp2(k), true, false)] {
                    let spec = WildBootSpec { boot_type: bt, ..wspec(w, 37, impose_null, conf_int) };
                    let wb = fit::WildBootOptions { hyp: hyp.clone(), spec, bootcluster: None };
                    same_bits(&input, &hspec, &wb, &format!("hetero fe={fes:?} w={weighted} {bt:?} {w:?} q={} null={impose_null} ci={conf_int}", hyp.q));
                }
            }
        }
        // Poisson score bootstrap.
        let pois = FitInput { y: &d.y_pois, fe: fe(&[2]), ..base.clone() };
        let pspec = FitSpec { model: Model::Poisson, ..spec.clone() };
        for (hyp, conf_int) in [(hyp1(2), true), (hyp2(2), false)] {
            let wb = fit::WildBootOptions { hyp: hyp.clone(), spec: wspec(BootWeights::Webb, 21, true, conf_int), bootcluster: None };
            same_bits(&pois, &pspec, &wb, &format!("poisson q={}", hyp.q));
        }
    }
}
