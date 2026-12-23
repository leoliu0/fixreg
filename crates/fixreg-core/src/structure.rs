//! Cell structure of the intercept-only FE design (plan D5).
//!
//! Rows (observations) are ordered by pi: sorted by (g1, g2, ..., gQ, obs). A *cell* is a run of
//! rows with the same code tuple; a *segment* is the run of cells of one FE1 level. Blocks are
//! the non-FE1 terms; the reduced unknown x stacks their levels: small blocks first (jointly at
//! most [`SMALL_LIMIT`] levels, factored densely), then large blocks, each in term order.
//!
//! Everything here is structural (weight independent) and built once per sample.

use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::absorber::fe1_index;
use crate::error::RfError;
use crate::par::{
    CHUNK, Pool, alloc_uninit, alloc_vec, assume_init, chunk_range, par_for_strided, par_map_strided_with, recycle_u16, recycle_u32,
    recycle_u8, take_u16_uninit, take_u32_uninit, take_u32_zeroed,
};
use crate::session::Term;

/// Default total levels of the blocks factored jointly and exactly (dense).
pub const SMALL_LIMIT: usize = 4096;

/// Every cell in the segment has a distinct FE2 (`c1`) code (empty and single-cell segments included).
pub const SEG_C1_DISTINCT: u8 = 0;
/// Every cell in the multi-cell segment shares a single FE2 (`c1`) code.
pub const SEG_C1_SAME: u8 = 1;
/// Segment contains repeated FE2 (`c1`) codes without all sharing a single code.
pub const SEG_C1_MIXED: u8 = 2;

/// One non-FE1 term.
#[derive(Clone, Debug)]
pub struct Block {
    /// Session term index.
    pub term: usize,
    /// Levels.
    pub g: usize,
    /// Offset of level 0 in the reduced coordinate vector.
    pub off: usize,
    pub small: bool,
    /// Large blocks: the level-sorted cell lists, built at first use ([`Structure::level_cells`]).
    cells: OnceLock<LevelCells>,
}

/// Weight-independent grouping of `contig10` segments (`nb == 2, ks == 10, shift == 8`,
/// `c0 == 0..9` and `c1 == r0..r0+9`) by starting firm `r0` for L2-tiled, register-resident
/// weighted band + `S_ls` normal-equation assembly.
#[derive(Clone, Debug)]
pub(crate) struct BandContigPlan {
    pub nl: usize,
    pub tile_size: usize,
    pub all_cstart_mul10: bool,
    /// CSR offsets into `contig_segs` for each `r0 in 0..nl` (length `nl + 1`).
    pub r0_off: Vec<u32>,
    /// `contig10` segment indices grouped by `r0`, ascending within each `r0`.
    pub contig_segs: Vec<u32>,
    /// Non-`contig10` segment indices, ascending.
    pub rem_segs: Vec<u32>,
}

/// The cells of a large block sorted by (level, cell).
#[derive(Clone, Debug)]
pub struct LevelCells {
    perm: Vec<u32>,
    /// Offsets of the levels in `perm` (g + 1 entries).
    off: Vec<u32>,
}

impl LevelCells {
    /// Cells of level `g`, ascending.
    #[inline]
    pub fn of(&self, g: usize) -> &[u32] {
        &self.perm[self.off[g] as usize..self.off[g + 1] as usize]
    }
}

pub struct Structure {
    /// Rows (kept observations).
    pub n: usize,
    /// Session index of the eliminated term, "FE1" of the solver ([`elimination_index`]; `None`
    /// under `noabsorb`: one synthetic level). It need not be [`fe1_index`], the term that
    /// absorbs the shifts of the FE normalization.
    pub fe1: Option<usize>,
    /// FE1 levels (segments).
    pub g1: usize,
    /// Explicit kept-observation index of each row when `!pi_is_identity`.
    pi_explicit: Vec<u32>,
    /// Lazily materialized `0..n` slice returned by [`Structure::pi`] when `pi_is_identity`.
    pi_id_cache: OnceLock<Vec<u32>>,
    /// Cell offsets per segment (g1 + 1 entries).
    pub seg_off: Vec<u32>,
    /// Row offsets per cell (M + 1 entries); `None` when every cell holds exactly one row.
    pub cell_obs_off: Option<Vec<u32>>,
    /// Number of cells M.
    pub ncells: usize,
    /// Number of blocks (Q - 1).
    pub nb: usize,
    /// Explicit row-major `M x nb` block codes when not synthesized on demand from `packed_nb2`.
    cell_codes_explicit: Vec<u32>,
    /// Lazily expanded row-major `M x nb` block codes when built via [`Structure::from_fused_nb2_id10`].
    cell_codes_lazy: OnceLock<Vec<u32>>,
    /// Level count of each block at the build (the exclusive bound of its codes).
    code_bound: Vec<usize>,
    pub blocks: Vec<Block>,
    /// Reduced dimension sum_b g_b.
    pub m: usize,
    /// Small coordinates occupy `0..m_small`.
    pub m_small: usize,
    /// Fixed partition of the segments into parts of >~ [`CHUNK`] cells (boundaries, len = parts + 1).
    pub parts: Vec<u32>,
    /// Largest reduced vector (bytes) scattered entirely through accumulators
    /// (see `operator::Ops::accumulates_all`).
    pub acc_bytes_max: usize,
    /// sum_seg s^2, s = distinct small coordinates per segment (dense assembly work).
    pub small_work: u64,
    /// Cached segment of every cell, built on first call to [`Structure::cell_segments_cached`].
    cell_seg: OnceLock<Vec<u32>>,
    /// Lazily packed `(c1 << shift) | c0` cell codes when `nb == 2` and bounds fit in `u32`.
    packed_nb2: OnceLock<Option<(Vec<u32>, u8)>>,
    /// Lazily extracted 16-bit FE2 (`c1`) codes when `nb == 2`, `all_id10_nb2()`, and
    /// `blocks[1].g <= 65_536`, halving code bandwidth (`40 MB -> 20 MB` on 10M rows) and
    /// eliminating `pk >> 8` shifts.
    c1_id10_u16: OnceLock<Option<Vec<u16>>>,
    /// Lazily computed segment FE2 (`c1`) homogeneity / distinctness kind (`SEG_C1_*`) for `nb == 2`.
    seg_c1_kind: OnceLock<Option<Vec<u8>>>,
    /// True when `nb == 2`, `packed_nb2` has `shift == 8`, and every segment `s in 0..g1` has
    /// `seg_off[s] == s * 10`, `len == 10`, and `c0 == 0..9` (verified once at pack/build time).
    all_id10_nb2: OnceLock<bool>,
    /// True when `nb == 2` and every segment `s in 0..g1` has `seg_c1_kind[s] == SEG_C1_DISTINCT`.
    all_c1_distinct: OnceLock<bool>,
    /// Cached `r0`-grouped `contig10` segment plan for weighted banded normal-equation assembly.
    band_contig_plan: OnceLock<Option<BandContigPlan>>,
    /// Lazy per-segment 1-bit `contig10` mask (`nb == 2`, `all_id10`, `shift == 8`, `>= 50%` segments have `c1[k] == r0 + k`).
    seg_contig10_bits: OnceLock<Option<Vec<u64>>>,
    /// Deterministic 256-segment probe: `true` when `nb == 2` and `>= 5%` of multi-cell segments share one `c1`.
    pub same_c1_common: bool,
    /// Deterministic structural signature of AKM/AKM+occ mover-stayer panel graphs eligible for eager `k = 0` Eisenstat.
    pub akm_panel_like: bool,
    /// True when `pi` equals `0..n` in order (O(1) zero-copy check).
    pub pi_is_identity: bool,
}

impl Structure {
    /// Kept-observation index of each row (`0..n` materialized lazily when identity).
    #[inline]
    pub fn pi(&self) -> &[u32] {
        if !self.pi_is_identity {
            &self.pi_explicit
        } else {
            self.pi_id_cache.get_or_init(|| (0..self.n as u32).collect())
        }
    }

    pub(crate) fn set_packed_nb2(&self, pk: Vec<u32>, shift: u8) {
        let _ = self.packed_nb2.set(Some((pk, shift)));
    }

    #[cfg(test)]
    pub(crate) fn pi_cache_initialized(&self) -> bool {
        self.pi_id_cache.get().is_some()
    }

    #[cfg(test)]
    pub(crate) fn cell_codes_cache_initialized(&self) -> bool {
        self.cell_codes_lazy.get().is_some()
    }

    /// Undoes the merging of equal rows into cells: one cell per row, equal rows next to each
    /// other. Sums over cells are the same either way, and the passes that fuse the work per row
    /// with the work per cell need this form.
    pub(crate) fn split_cells(&mut self, pool: &Pool) -> Result<(), RfError> {
        let nb = self.nb;
        if nb == 0 || self.cell_codes_explicit.len() != self.ncells * nb {
            return Ok(());
        }
        let Some(first) = self.cell_obs_off.take() else { return Ok(()) };
        let mut codes = take_u32_uninit(self.n * nb)?;
        let old = &self.cell_codes_explicit;
        let cp = SyncPtr(codes.as_mut_ptr());
        par_for_strided(pool, self.ncells.div_ceil(CHUNK), |ci| {
            let (c0, c1) = (ci * CHUNK, ((ci + 1) * CHUNK).min(self.ncells));
            let (r0, r1) = (first[c0] as usize, first[c1] as usize);
            // SAFETY: the rows of a chunk of cells are disjoint from those of the others and within `0..n`.
            let dst = unsafe { std::slice::from_raw_parts_mut(cp.get().add(r0 * nb), (r1 - r0) * nb) };
            let mut rows = dst.chunks_exact_mut(nb);
            for (c, src) in (c0..c1).zip(old[c0 * nb..c1 * nb].chunks_exact(nb)) {
                for row in rows.by_ref().take((first[c + 1] - first[c]) as usize) {
                    for (d, &v) in row.iter_mut().zip(src) {
                        d.write(v);
                    }
                }
            }
        });
        // SAFETY: the cells cover the rows `0..n`, all written above.
        let codes = unsafe { assume_init(codes) };
        recycle_u32(std::mem::replace(&mut self.cell_codes_explicit, codes));
        for o in &mut self.seg_off {
            *o = first[*o as usize];
        }
        recycle_u32(first);
        self.ncells = self.n;
        self.parts = compute_parts(&self.seg_off, self.g1);
        Ok(())
    }

    #[inline]
    pub fn cells_of(&self, s: usize) -> Range<usize> {
        self.seg_off[s] as usize..self.seg_off[s + 1] as usize
    }

    #[inline]
    pub fn rows_of_cell(&self, c: usize) -> Range<usize> {
        match &self.cell_obs_off {
            Some(o) => o[c] as usize..o[c + 1] as usize,
            None => c..c + 1,
        }
    }

    /// First row of cell `c` (`c` may equal M).
    #[inline]
    pub fn cell_row(&self, c: usize) -> usize {
        match &self.cell_obs_off {
            Some(o) => o[c] as usize,
            None => c,
        }
    }

    #[inline]
    pub fn codes(&self, c: usize) -> &[u32] {
        let cc = self.cell_codes();
        &cc[c * self.nb..(c + 1) * self.nb]
    }

    fn materialize_cell_codes(&self) -> Vec<u32> {
        let (pk, shift) = self
            .packed_nb2
            .get()
            .and_then(|o| o.as_ref())
            .expect("lazy cell_codes requires pre-populated packed_nb2");
        let n = self.ncells;
        debug_assert_eq!(self.nb, 2);
        debug_assert_eq!(pk.len(), n);
        let mask = (1u32 << *shift) - 1;
        let mut cc = take_u32_uninit(n * 2)
            .unwrap_or_else(|_| vec![MaybeUninit::new(0u32); n * 2]);
        for (dst, &p) in cc.chunks_exact_mut(2).zip(pk) {
            dst[0].write(p & mask);
            dst[1].write(p >> *shift);
        }
        // SAFETY: every slot of `0..n*2` was written above.
        unsafe { assume_init(cc) }
    }

    /// Codes of blocks 0..nb per cell, row-major M x nb.
    #[inline]
    pub fn cell_codes(&self) -> &[u32] {
        if !self.cell_codes_explicit.is_empty() || self.ncells * self.nb == 0 {
            return &self.cell_codes_explicit;
        }
        self.cell_codes_lazy.get_or_init(|| self.materialize_cell_codes())
    }

    /// Whether reading the rows of [`Structure::cell_codes`] with width `nb` gives every cell's
    /// codes, and every code of the first `nblocks` blocks addresses `offs[b] + code*w .. + w`
    /// within `len` values: the precondition of the unchecked gathers and scatters of the
    /// operator kernels. It uses only private data (the codes and their bounds, checked in
    /// [`build`]), so no change of the public fields can invalidate it.
    pub fn codes_within(&self, nb: usize, offs: &[usize], w: usize, nblocks: usize, len: usize) -> bool {
        nb == self.code_bound.len()
            && nblocks <= nb
            && offs.len() >= nblocks
            && (0..nblocks).all(|b| self.code_bound[b].checked_mul(w).and_then(|e| e.checked_add(offs[b])).is_some_and(|e| e <= len))
    }

    /// The level-sorted cell lists of block `b`, built at the first call. Only the level pulls
    /// of reduced spaces beyond the accumulator budget and the block and joint assemblies read
    /// them: on the 10^7-row benchmark panel (43,478 firms; no kernel needs them) building them
    /// with the structure took 0.011 s of its 0.020 s.
    pub fn level_cells(&self, b: usize, pool: &Pool) -> Result<&LevelCells, RfError> {
        let cells = &self.blocks[b].cells;
        if cells.get().is_none() {
            let (nb, cc) = (self.nb, self.cell_codes());
            let (off, perm) = counting_sort(self.ncells, self.blocks[b].g, |c| cc[c * nb + b], pool)?;
            // A concurrent caller may have set the same lists first.
            let _ = cells.set(LevelCells { perm, off });
        }
        Ok(cells.get().expect("set above"))
    }

    /// [`Structure::level_cells`] of a block whose lists were built before.
    pub fn built_level_cells(&self, b: usize) -> &LevelCells {
        self.blocks[b].cells.get().expect("level cells are built before the kernels that read them")
    }

    pub fn has_large(&self) -> bool {
        self.blocks.iter().any(|b| !b.small)
    }

    pub fn nparts(&self) -> usize {
        self.parts.len() - 1
    }

    /// Groups the fixed parts so that `ntasks x acc_len <= 2^22` (the per-task accumulators stay
    /// bounded). Returns segment boundaries of the tasks. Depends only on the data and `acc_len`.
    pub fn tasks(&self, acc_len: usize) -> Vec<u32> {
        let np = self.nparts();
        let per = if acc_len == 0 { 1 } else { (np * acc_len).div_ceil(1 << 22).max(1) };
        let mut t: Vec<u32> = (0..np).step_by(per).map(|k| self.parts[k]).collect();
        t.push(self.parts[np]);
        t
    }

    /// `k` tasks of nearly equal cell counts (segment boundaries); depends only on the data and `k`.
    pub fn even_tasks(&self, k: usize) -> Vec<u32> {
        let k = k.clamp(1, self.g1.max(1));
        let mut t = vec![0u32];
        for j in 1..k {
            let target = (self.ncells * j / k) as u32;
            let s = self.seg_off[..self.g1].partition_point(|&c| c < target) as u32;
            if s > *t.last().expect("nonempty") {
                t.push(s);
            }
        }
        t.push(self.g1 as u32);
        t
    }

    /// Cell for each segment boundary in `bounds`.
    pub fn cell_bounds(&self, bounds: &[u32]) -> Vec<usize> {
        bounds.iter().map(|&s| self.seg_off[s as usize] as usize).collect()
    }

    /// Segment of every cell.
    pub fn cell_segments(&self, pool: &Pool) -> Result<Vec<u32>, RfError> {
        let mut out = take_u32_uninit(self.ncells)?;
        let tb = self.parts.clone();
        let cb = self.cell_bounds(&tb);
        let nparts = tb.len().saturating_sub(1);
        let out_p = SyncPtr(out.as_mut_ptr());
        par_for_strided(pool, nparts, |t| {
            let base = cb[t];
            let end = cb[t + 1];
            // SAFETY: `[base..end)` is disjoint across `t in 0..nparts` and within `0..self.ncells`.
            let piece = unsafe { std::slice::from_raw_parts_mut(out_p.get().add(base), end - base) };
            for s in tb[t] as usize..tb[t + 1] as usize {
                for c in self.cells_of(s) {
                    piece[c - base].write(s as u32);
                }
            }
        });
        // SAFETY: `cb` partitioned `0..self.ncells` and wrote every slot above.
        Ok(unsafe { assume_init(out) })
    }

    /// Cached segment of every cell, built once on first call.
    pub fn cell_segments_cached(&self, pool: &Pool) -> Result<&[u32], RfError> {
        if let Some(cs) = self.cell_seg.get() {
            return Ok(cs.as_slice());
        }
        let cs = self.cell_segments(pool)?;
        Ok(self.cell_seg.get_or_init(|| cs).as_slice())
    }

    pub(crate) fn packed_nb2_shift(&self) -> Option<u8> {
        if self.nb != 2 || self.ncells < 500_000 {
            return None;
        }
        if self.code_bound[0] <= 256 && self.code_bound[1] <= (1 << 24) {
            Some(8)
        } else if self.code_bound[0] <= 65_536 && self.code_bound[1] <= 65_536 {
            Some(16)
        } else {
            None
        }
    }

    fn build_packed_nb2(&self, pool: &Pool) -> Option<(Vec<u32>, u8)> {
        if self.nb != 2 {
            return None;
        }
        let shift: u8 = if self.code_bound[0] <= 256 && self.code_bound[1] <= (1 << 24) {
            8
        } else if self.code_bound[0] <= 65_536 && self.code_bound[1] <= 65_536 {
            16
        } else {
            return None;
        };
        let n = self.ncells;
        let mut pk = take_u32_uninit(n).ok()?;
        let src = self.cell_codes();
        let can_id10 = shift == 8 && self.g1 > 0 && n == self.g1 * 10 && self.seg_off.len() > self.g1 && self.seg_off[0] == 0;
        let pack_chunk = |dst: &mut [MaybeUninit<u32>], cc: &[u32]| {
            for (d, pair) in dst.iter_mut().zip(cc.chunks_exact(2)) {
                d.write((pair[1] << shift) | pair[0]);
            }
        };
        let all_id10 = if can_id10 {
            let seg_off = &self.seg_off;
            let pack_and_check = |s0: usize, s1: usize, dst: &mut [MaybeUninit<u32>], cc: &[u32]| -> bool {
                let mut ok = true;
                for (si, (d10, c10)) in dst.chunks_exact_mut(10).zip(cc.chunks_exact(20)).enumerate() {
                    let s = s0 + si;
                    if seg_off[s + 1] as usize != (s + 1) * 10 {
                        ok = false;
                    }
                    for j in 0..10usize {
                        let c0 = c10[j * 2];
                        let c1 = c10[j * 2 + 1];
                        if c0 != j as u32 {
                            ok = false;
                        }
                        d10[j].write((c1 << 8) | c0);
                    }
                }
                debug_assert_eq!(s1 - s0, dst.len() / 10);
                ok
            };
            if n <= CHUNK || pool.threads() <= 1 {
                pack_and_check(0, self.g1, &mut pk[..n], &src[..n * 2])
            } else {
                let seg_ch = crate::par::chunk_for(self.g1, pool.threads(), (CHUNK / 10).max(1));
                let nc = self.g1.div_ceil(seg_ch);
                let pk_p = SyncPtr(pk.as_mut_ptr());
                let res: Vec<bool> = crate::par::par_map_strided(pool, nc, |ci| {
                    let sr = chunk_range(ci, self.g1, seg_ch);
                    let r_start = sr.start * 10;
                    let r_end = sr.end * 10;
                    // SAFETY: `r_start..r_end` is disjoint across `ci in 0..nc` and within `0..n`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(pk_p.get().add(r_start), r_end - r_start) };
                    pack_and_check(sr.start, sr.end, dst, &src[r_start * 2..r_end * 2])
                });
                res.into_iter().all(|v| v)
            }
        } else {
            if n <= CHUNK || pool.threads() <= 1 {
                pack_chunk(&mut pk[..n], &src[..n * 2]);
            } else {
                let ch = crate::par::chunk_for(n, pool.threads(), CHUNK);
                let nc = n.div_ceil(ch);
                let pk_p = SyncPtr(pk.as_mut_ptr());
                par_for_strided(pool, nc, |ci| {
                    let r = chunk_range(ci, n, ch);
                    // SAFETY: `r = [r.start..r.end)` is disjoint across `ci in 0..nc` and within `0..n`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(pk_p.get().add(r.start), r.len()) };
                    pack_chunk(dst, &src[r.start * 2..r.end * 2]);
                });
            }
            false
        };
        let _ = self.all_id10_nb2.set(all_id10);
        // SAFETY: every element of `0..n` was written above.
        Some((unsafe { assume_init(pk) }, shift))
    }

    /// True when `nb == 2`, `packed_nb2` has `shift == 8`, and every segment `s in 0..g1` has
    /// `seg_off[s] == s * 10`, `len == 10`, and `c0 == 0..9`.
    #[inline]
    pub fn all_id10_nb2(&self) -> bool {
        self.all_id10_nb2.get().copied().unwrap_or(false)
    }

    /// True when `nb == 2` and every segment `s in 0..g1` has `seg_c1_kind[s] == SEG_C1_DISTINCT`.
    #[inline]
    pub fn all_c1_distinct(&self) -> bool {
        self.all_c1_distinct.get().copied().unwrap_or(false)
    }

    /// Packed `(c1 << shift) | c0` codes for large `nb == 2` structures when both bounds fit in
    /// one `u32`, halving cell-code memory bandwidth in `Ops::apply`.
    pub fn packed_nb2(&self, pool: &Pool) -> Option<(&[u32], u8)> {
        if let Some(cached) = self.packed_nb2.get() {
            return cached.as_ref().map(|(v, sh)| (v.as_slice(), *sh));
        }
        if self.nb != 2 || self.ncells < 500_000 {
            return None;
        }
        self.packed_nb2.get_or_init(|| self.build_packed_nb2(pool)).as_ref().map(|(v, sh)| (v.as_slice(), *sh))
    }

    #[cfg(test)]
    pub(crate) fn force_packed_nb2(&self, pool: &Pool) -> Option<(&[u32], u8)> {
        self.packed_nb2.get_or_init(|| self.build_packed_nb2(pool)).as_ref().map(|(v, sh)| (v.as_slice(), *sh))
    }

    fn build_c1_id10_u16(&self, pool: &Pool) -> Option<Vec<u16>> {
        if self.nb != 2 || self.blocks.len() < 2 || self.code_bound.len() < 2 {
            return None;
        }
        if self.blocks[1].g > 65_536 || self.code_bound[1] > 65_536 {
            return None;
        }
        let (pk, shift) = self.packed_nb2(pool)?;
        if shift != 8 || !self.all_id10_nb2() {
            return None;
        }
        let n = self.ncells;
        let mut out = take_u16_uninit(n).ok()?;
        let fill_chunk = |src: &[u32], dst: &mut [MaybeUninit<u16>]| {
            #[cfg(target_arch = "x86_64")]
            if crate::par::has_avx2_fma() && src.len() >= 32 {
                // SAFETY: runtime AVX2 check passed and `src.len() == dst.len()`.
                unsafe { extract_c1_u16_from_pk_avx2(src, dst) };
                return;
            }
            for (d, &p) in dst.iter_mut().zip(src.iter()) {
                d.write((p >> 8) as u16);
            }
        };
        if n <= CHUNK || pool.threads() <= 1 {
            fill_chunk(&pk[..n], &mut out[..n]);
        } else {
            let ch = crate::par::chunk_for(n, pool.threads(), CHUNK);
            let nc = n.div_ceil(ch);
            let out_p = SyncPtr(out.as_mut_ptr());
            par_for_strided(pool, nc, |ci| {
                let r = chunk_range(ci, n, ch);
                // SAFETY: `r = [r.start..r.end)` is disjoint across `ci in 0..nc` and within `0..n`.
                let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get().add(r.start), r.len()) };
                fill_chunk(&pk[r.start..r.end], dst);
            });
        }
        // SAFETY: every element of `0..n` was written above.
        Some(unsafe { assume_init(out) })
    }

    /// Returns cached 16-bit FE2 (`c1`) codes if already initialized (O(1), safe inside worker threads).
    #[inline]
    pub fn c1_id10_u16_cached(&self) -> Option<&[u16]> {
        self.c1_id10_u16.get().and_then(|o| o.as_deref())
    }

    /// Lazily extracts 16-bit FE2 (`c1`) codes for large `all_id10_nb2` structures with `g2 <= 65_536`.
    pub fn c1_id10_u16(&self, pool: &Pool) -> Option<&[u16]> {
        if let Some(cached) = self.c1_id10_u16.get() {
            return cached.as_deref();
        }
        if self.nb != 2 || self.ncells < 500_000 || !self.all_id10_nb2() || self.blocks.len() < 2 || self.blocks[1].g > 65_536 {
            return None;
        }
        self.c1_id10_u16.get_or_init(|| self.build_c1_id10_u16(pool)).as_deref()
    }

    #[cfg(test)]
    pub(crate) fn force_c1_id10_u16(&self, pool: &Pool) -> Option<&[u16]> {
        self.c1_id10_u16.get_or_init(|| self.build_c1_id10_u16(pool)).as_deref()
    }

    fn build_seg_c1_kind(&self, pool: &Pool) -> Option<Vec<u8>> {
        if self.nb != 2 {
            return None;
        }
        let g1 = self.g1;
        let g2 = self.blocks[1].g;
        let mut out = alloc_uninit::<u8>(g1).ok()?;
        let nparts = self.nparts();
        let parts = &self.parts;
        let seg_off = &self.seg_off;
        #[derive(Clone, Copy)]
        enum C1Src<'a> {
            Explicit(&'a [u32]),
            Packed { pk: &'a [u32], shift: u8 },
        }
        impl C1Src<'_> {
            #[inline(always)]
            fn get(self, idx: usize) -> u32 {
                match self {
                    C1Src::Explicit(codes) => codes[idx * 2 + 1],
                    C1Src::Packed { pk, shift } => pk[idx] >> shift,
                }
            }
        }
        let c1_src = if self.cell_codes_explicit.is_empty() {
            if let Some(Some((pk, shift))) = self.packed_nb2.get() {
                C1Src::Packed { pk: pk.as_slice(), shift: *shift }
            } else {
                C1Src::Explicit(self.cell_codes())
            }
        } else {
            C1Src::Explicit(&self.cell_codes_explicit)
        };
        const SEEN_LIMIT: usize = 1_048_576;
        let classify_slice = |s0: usize, dst: &mut [MaybeUninit<u8>]| {
            let mut stack_keys = [0u32; 64];
            let mut stack_stamp = [0u32; 64];
            let mut stack_epoch = 0u32;
            let mut seen: Vec<u32> = Vec::new();
            let mut epoch = 0u32;
            let mut ht_keys: Vec<u32> = Vec::new();
            let mut ht_stamp: Vec<u32> = Vec::new();
            let mut ht_epoch = 0u32;
            for (off, dst_byte) in dst.iter_mut().enumerate() {
                let s = s0 + off;
                let c0 = seg_off[s] as usize;
                let c1 = seg_off[s + 1] as usize;
                let nc = c1 - c0;
                let kind = if nc <= 1 {
                    SEG_C1_DISTINCT
                } else if nc == 2 {
                    let a = c1_src.get(c0);
                    let b = c1_src.get(c0 + 1);
                    if a == b { SEG_C1_SAME } else { SEG_C1_DISTINCT }
                } else if nc == 3 {
                    let a = c1_src.get(c0);
                    let b = c1_src.get(c0 + 1);
                    let c = c1_src.get(c0 + 2);
                    if a == b && b == c {
                        SEG_C1_SAME
                    } else if a == b || b == c || a == c {
                        SEG_C1_MIXED
                    } else {
                        SEG_C1_DISTINCT
                    }
                } else {
                    let first = c1_src.get(c0);
                    let mut same = true;
                    for idx in c0 + 1..c1 {
                        if c1_src.get(idx) != first {
                            same = false;
                            break;
                        }
                    }
                    if same {
                        SEG_C1_SAME
                    } else {
                        let mut distinct_fast = false;
                        if nc <= 12 {
                            let mut bloom = 0u128;
                            let mut coll = false;
                            for idx in c0..c1 {
                                let bit = 1u128 << (c1_src.get(idx).wrapping_mul(0x9E37_79B1) >> 25);
                                if (bloom & bit) != 0 {
                                    coll = true;
                                    break;
                                }
                                bloom |= bit;
                            }
                            distinct_fast = !coll;
                        }
                        if distinct_fast {
                            SEG_C1_DISTINCT
                        } else if nc <= 32 {
                            stack_epoch = stack_epoch.wrapping_add(1);
                            if stack_epoch == 0 {
                                stack_stamp.fill(0);
                                stack_epoch = 1;
                            }
                            let mut distinct = true;
                            for idx in c0..c1 {
                                let key = c1_src.get(idx);
                                let mut pos = (key.wrapping_mul(0x9E37_79B1) as usize) & 63;
                                loop {
                                    let st_v = stack_stamp[pos];
                                    if st_v != stack_epoch {
                                        stack_stamp[pos] = stack_epoch;
                                        stack_keys[pos] = key;
                                        break;
                                    }
                                    if stack_keys[pos] == key {
                                        distinct = false;
                                        break;
                                    }
                                    pos = (pos + 1) & 63;
                                }
                                if !distinct {
                                    break;
                                }
                            }
                            if distinct { SEG_C1_DISTINCT } else { SEG_C1_MIXED }
                        } else if g2 <= SEEN_LIMIT {
                            if seen.is_empty() {
                                seen.resize(g2, 0);
                            }
                            epoch = epoch.wrapping_add(1);
                            if epoch == 0 {
                                seen.fill(0);
                                epoch = 1;
                            }
                            let mut distinct = true;
                            for idx in c0..c1 {
                                let k = c1_src.get(idx) as usize;
                                // SAFETY: `build` verified every block-1 cell code `< self.blocks[1].g == seen.len()`.
                                let slot = unsafe { seen.get_unchecked_mut(k) };
                                if *slot == epoch {
                                    distinct = false;
                                    break;
                                }
                                *slot = epoch;
                            }
                            if distinct { SEG_C1_DISTINCT } else { SEG_C1_MIXED }
                        } else {
                            let cap = (nc * 2).next_power_of_two().max(8);
                            if ht_keys.len() < cap {
                                ht_keys.resize(cap, 0);
                                ht_stamp.resize(cap, 0);
                            }
                            ht_epoch = ht_epoch.wrapping_add(1);
                            if ht_epoch == 0 {
                                ht_stamp.fill(0);
                                ht_epoch = 1;
                            }
                            let mask = cap - 1;
                            let mut distinct = true;
                            for idx in c0..c1 {
                                let key = c1_src.get(idx);
                                let mut pos = (key.wrapping_mul(0x9E37_79B1) as usize) & mask;
                                loop {
                                    let st_v = ht_stamp[pos];
                                    if st_v != ht_epoch {
                                        ht_stamp[pos] = ht_epoch;
                                        ht_keys[pos] = key;
                                        break;
                                    }
                                    if ht_keys[pos] == key {
                                        distinct = false;
                                        break;
                                    }
                                    pos = (pos + 1) & mask;
                                }
                                if !distinct {
                                    break;
                                }
                            }
                            if distinct { SEG_C1_DISTINCT } else { SEG_C1_MIXED }
                        }
                    }
                };
                dst_byte.write(kind);
            }
        };
        let out_p = SyncPtr(out.as_mut_ptr());
        par_for_strided(pool, nparts, |p| {
            let s0 = parts[p] as usize;
            let s1 = parts[p + 1] as usize;
            // SAFETY: parts `[s0..s1)` partition `0..g1` disjointly across `p in 0..nparts`.
            let dst = unsafe { std::slice::from_raw_parts_mut(out_p.get().add(s0), s1 - s0) };
            classify_slice(s0, dst);
        });
        // SAFETY: `parts` partitioned all `0..g1` entries of `out` and wrote every element.
        // SAFETY: every slot of `out` in `0..g1` was written above.
        let out = unsafe { assume_init(out) };
        let all_dist = out.iter().all(|&k| k == SEG_C1_DISTINCT);
        let _ = self.all_c1_distinct.set(all_dist);
        Some(out)
    }

    /// Lazily classifies every segment's FE2 (`c1`) pattern (`SEG_C1_DISTINCT`, `SEG_C1_SAME`,
    /// `SEG_C1_MIXED`) when `nb == 2` and `ncells >= 65_536`.
    pub fn seg_c1_kind(&self, pool: &Pool) -> Option<&[u8]> {
        if self.nb != 2 || self.ncells < 65_536 {
            return None;
        }
        self.seg_c1_kind.get_or_init(|| self.build_seg_c1_kind(pool)).as_deref()
    }

    #[cfg(test)]
    pub(crate) fn force_seg_c1_kind(&self, pool: &Pool) -> Option<&[u8]> {
        self.seg_c1_kind.get_or_init(|| self.build_seg_c1_kind(pool)).as_deref()
    }

    fn build_band_contig_plan(&self, pool: &Pool) -> Option<BandContigPlan> {
        if self.nb != 2 || self.blocks.len() != 2 || !self.blocks[0].small || self.blocks[0].g != 10 || self.blocks[1].small {
            return None;
        }
        let nl = self.blocks[1].g;
        let g1 = self.g1;
        if nl < 10 || g1 < 1024 {
            return None;
        }
        let (pk, shift) = self.packed_nb2(pool)?;
        if shift != 8 {
            return None;
        }
        let all_mul10 = self.all_id10_nb2();
        let seg_off = &self.seg_off;
        let max_r0 = (nl - 10) as u32;
        let mut seg_r0 = vec![u32::MAX; g1];
        let classify_range = |s0: usize, dst: &mut [u32]| -> (usize, usize) {
            let mut n_contig = 0usize;
            let mut n_rem = 0usize;
            for (off_s, slot) in dst.iter_mut().enumerate() {
                let s = s0 + off_s;
                let (c0, nc) = if all_mul10 {
                    (s * 10, 10usize)
                } else {
                    let cs = seg_off[s] as usize;
                    (cs, seg_off[s + 1] as usize - cs)
                };
                if nc == 10 {
                    let p0 = pk[c0];
                    if (p0 & 0xff) == 0 && p0 <= u32::MAX - 0x909 {
                        let r0 = p0 >> 8;
                        if r0 <= max_r0
                            && pk[c0 + 9] == p0 + 0x909
                            && pk[c0 + 1] == p0 + 0x101
                            && pk[c0 + 2] == p0 + 0x202
                            && pk[c0 + 3] == p0 + 0x303
                            && pk[c0 + 4] == p0 + 0x404
                            && pk[c0 + 5] == p0 + 0x505
                            && pk[c0 + 6] == p0 + 0x606
                            && pk[c0 + 7] == p0 + 0x707
                            && pk[c0 + 8] == p0 + 0x808
                        {
                            *slot = r0;
                            n_contig += 1;
                            continue;
                        }
                    }
                }
                *slot = u32::MAX;
                n_rem += 1;
            }
            (n_contig, n_rem)
        };
        let (n_contig, n_rem) = if pool.threads() <= 1 || self.nparts() <= 1 {
            classify_range(0, &mut seg_r0)
        } else {
            #[derive(Copy, Clone)]
            struct SyncMutU32(*mut u32);
            // SAFETY: each partition writes to its disjoint `[s0..s1)` range of `seg_r0`.
            unsafe impl Send for SyncMutU32 {}
            unsafe impl Sync for SyncMutU32 {}
            impl SyncMutU32 {
                #[inline]
                fn ptr(self) -> *mut u32 {
                    self.0
                }
            }
            let np = self.nparts();
            let parts = &self.parts;
            let base = SyncMutU32(seg_r0.as_mut_ptr());
            let counts = crate::par::par_map_strided(pool, np, |p| {
                let s0 = parts[p] as usize;
                let s1 = parts[p + 1] as usize;
                // SAFETY: `parts` partitions `0..g1` into disjoint ranges.
                let dst = unsafe { std::slice::from_raw_parts_mut(base.ptr().add(s0), s1 - s0) };
                classify_range(s0, dst)
            });
            counts.into_iter().fold((0usize, 0usize), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        if n_contig < g1 / 2 {
            return None;
        }
        let mut r0_off = vec![0u32; nl + 1];
        for &r0 in &seg_r0 {
            if r0 != u32::MAX {
                r0_off[r0 as usize + 1] += 1;
            }
        }
        let mut n_nonempty = 0usize;
        let mut acc = 0u32;
        for r0 in 0..nl {
            let c = r0_off[r0 + 1];
            if c > 0 {
                n_nonempty += 1;
            }
            acc += c;
            r0_off[r0 + 1] = acc;
        }
        if n_nonempty == 0 || n_contig < 4 * n_nonempty {
            return None;
        }
        let mut cursor = r0_off[..nl].to_vec();
        let mut contig_segs = vec![0u32; n_contig];
        let mut rem_segs = Vec::with_capacity(n_rem);
        for (s, &r0) in seg_r0.iter().enumerate() {
            if r0 != u32::MAX {
                let pos = cursor[r0 as usize] as usize;
                cursor[r0 as usize] = (pos + 1) as u32;
                contig_segs[pos] = s as u32;
            } else {
                rem_segs.push(s as u32);
            }
        }
        Some(BandContigPlan { nl, tile_size: 1024, all_cstart_mul10: all_mul10, r0_off, contig_segs, rem_segs })
    }

    /// Lazily builds an `r0`-grouped `contig10` segment plan for weighted banded normal-equation assembly.
    pub(crate) fn band_contig_plan(&self, pool: &Pool) -> Option<&BandContigPlan> {
        self.band_contig_plan.get_or_init(|| self.build_band_contig_plan(pool)).as_ref()
    }

    fn build_seg_contig10_bits(&self, pool: &Pool) -> Option<Vec<u64>> {
        if self.nb != 2 || self.g1 < 256 {
            return None;
        }
        let g1 = self.g1;
        let build_mask = |is_c10: &(dyn Fn(usize) -> bool + Sync)| -> Option<Vec<u64>> {
            // Fast 256-segment probe rejects non-banded graphs (e.g. random firms) in <1 us with zero allocation.
            let mut probe_hit = 0usize;
            for s in 0..256 {
                if is_c10(s) {
                    probe_hit += 1;
                }
            }
            if probe_hit < 128 {
                return None;
            }
            let n_words = g1.div_ceil(64);
            let mut bits = vec![0u64; n_words];
            let fill_word = |wi: usize| -> (u64, usize) {
                let s0 = wi * 64;
                let s1 = (s0 + 64).min(g1);
                let mut w = 0u64;
                let mut cnt = 0usize;
                for s in s0..s1 {
                    if is_c10(s) {
                        w |= 1u64 << (s - s0);
                        cnt += 1;
                    }
                }
                (w, cnt)
            };
            let total = if pool.threads() <= 1 || n_words < 256 {
                let mut tot = 0usize;
                for (wi, slot) in bits.iter_mut().enumerate() {
                    let (w, c) = fill_word(wi);
                    *slot = w;
                    tot += c;
                }
                tot
            } else {
                let counts: Vec<usize> = pool.install(|| {
                    bits.par_iter_mut()
                        .enumerate()
                        .map(|(wi, slot)| {
                            let (w, c) = fill_word(wi);
                            *slot = w;
                            c
                        })
                        .collect()
                });
                counts.into_iter().sum()
            };
            if total >= g1 / 2 { Some(bits) } else { None }
        };
        if let Some(c1) = self.c1_id10_u16_cached() {
            let is_c10 = |s: usize| -> bool {
                let c0 = s * 10;
                let r0 = c1[c0];
                r0 <= u16::MAX - 9
                    && c1[c0 + 9] == r0 + 9
                    && c1[c0 + 1] == r0 + 1
                    && c1[c0 + 2] == r0 + 2
                    && c1[c0 + 3] == r0 + 3
                    && c1[c0 + 4] == r0 + 4
                    && c1[c0 + 5] == r0 + 5
                    && c1[c0 + 6] == r0 + 6
                    && c1[c0 + 7] == r0 + 7
                    && c1[c0 + 8] == r0 + 8
            };
            return build_mask(&is_c10);
        }
        let (pk, shift) = self.packed_nb2(pool)?;
        if shift != 8 || !self.all_id10_nb2() {
            return None;
        }
        let is_c10 = |s: usize| -> bool {
            let c0 = s * 10;
            let p0 = pk[c0];
            (p0 & 0xff) == 0
                && p0 <= u32::MAX - 0x909
                && pk[c0 + 9] == p0 + 0x909
                && pk[c0 + 1] == p0 + 0x101
                && pk[c0 + 2] == p0 + 0x202
                && pk[c0 + 3] == p0 + 0x303
                && pk[c0 + 4] == p0 + 0x404
                && pk[c0 + 5] == p0 + 0x505
                && pk[c0 + 6] == p0 + 0x606
                && pk[c0 + 7] == p0 + 0x707
                && pk[c0 + 8] == p0 + 0x808
        };
        build_mask(&is_c10)
    }

    /// Lazily returns a 1-bit-per-segment mask of `contig10` segments (`nb == 2`, `all_id10`, `shift == 8`,
    /// `pk[s*10 + k] == pk[s*10] + k * 0x101`) when at least half of segments match.
    pub(crate) fn seg_contig10_bits(&self, pool: &Pool) -> Option<&[u64]> {
        self.seg_contig10_bits.get_or_init(|| self.build_seg_contig10_bits(pool)).as_deref()
    }
}

impl Drop for Structure {
    fn drop(&mut self) {
        let pi = std::mem::take(&mut self.pi_explicit);
        if !pi.is_empty() {
            recycle_u32(pi);
        }
        if let Some(pi) = self.pi_id_cache.take() {
            if !pi.is_empty() {
                recycle_u32(pi);
            }
        }
        let cc = std::mem::take(&mut self.cell_codes_explicit);
        if !cc.is_empty() {
            recycle_u32(cc);
        }
        if let Some(cc) = self.cell_codes_lazy.take() {
            if !cc.is_empty() {
                recycle_u32(cc);
            }
        }
        let so = std::mem::take(&mut self.seg_off);
        if !so.is_empty() {
            recycle_u32(so);
        }
        if let Some(co) = self.cell_obs_off.take() {
            if !co.is_empty() {
                recycle_u32(co);
            }
        }
        if let Some(cs) = self.cell_seg.take() {
            if !cs.is_empty() {
                recycle_u32(cs);
            }
        }
        if let Some(Some((pk, _))) = self.packed_nb2.take() {
            if !pk.is_empty() {
                recycle_u32(pk);
            }
        }
        if let Some(Some(c1)) = self.c1_id10_u16.take() {
            if !c1.is_empty() {
                recycle_u16(c1);
            }
        }
        if let Some(Some(sk)) = self.seg_c1_kind.take() {
            if !sk.is_empty() {
                recycle_u8(sk);
            }
        }
        for blk in &mut self.blocks {
            if let Some(lc) = blk.cells.take() {
                if !lc.perm.is_empty() {
                    recycle_u32(lc.perm);
                }
                if !lc.off.is_empty() {
                    recycle_u32(lc.off);
                }
            }
        }
    }
}

/// Extracts `(pk[i] >> 8) as u16` for `pk[i] >> 8 <= 65_535` using AVX2 shift + `packus` + `permq`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn extract_c1_u16_from_pk_avx2(src: &[u32], dst: &mut [MaybeUninit<u16>]) {
    use std::arch::x86_64::*;

    let n = src.len();
    debug_assert_eq!(n, dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr().cast::<u16>();
    let mut i = 0usize;
    // SAFETY: `i + 32 <= n` and `i + 16 <= n` stay strictly within `src` and `dst`;
    // every `(pk >> 8)` is in `0..=65_535` (non-negative `i32`), so `_mm256_packus_epi32` is exact.
    unsafe {
        while i + 32 <= n {
            let a0 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i).cast::<__m256i>()));
            let b0 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i + 8).cast::<__m256i>()));
            let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a0, b0));
            _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), p0);
            let a1 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i + 16).cast::<__m256i>()));
            let b1 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i + 24).cast::<__m256i>()));
            let p1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a1, b1));
            _mm256_storeu_si256(dp.add(i + 16).cast::<__m256i>(), p1);
            i += 32;
        }
        while i + 16 <= n {
            let a0 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i).cast::<__m256i>()));
            let b0 = _mm256_srli_epi32::<8>(_mm256_loadu_si256(sp.add(i + 8).cast::<__m256i>()));
            let p0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a0, b0));
            _mm256_storeu_si256(dp.add(i).cast::<__m256i>(), p0);
            i += 16;
        }
        while i < n {
            *dp.add(i) = (*sp.add(i) >> 8) as u16;
            i += 1;
        }
    }
}

/// Splits `v` into consecutive pieces at the ascending absolute `bounds` (first = 0 offset of `v`).
pub fn split_bounds<'a, T>(mut v: &'a mut [T], bounds: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(bounds.len().saturating_sub(1));
    for w in bounds.windows(2) {
        let (a, b) = v.split_at_mut(w[1] - w[0]);
        out.push(a);
        v = b;
    }
    out
}

fn bits_for(g: usize) -> u32 {
    if g <= 1 { 0 } else { usize::BITS - (g - 1).leading_zeros() }
}

/// Candidates for elimination have at least this share of the largest term's levels.
const ELIM_CANDIDATE_SHARE: usize = 4;
/// Assembly work per observation below which the default elimination is kept unexamined.
const ELIM_CHEAP_PER_OBS: u64 = 64;

/// The term eliminated exactly (the solver's FE1). With two or fewer terms, or one candidate,
/// it is [`fe1_index`] (the most levels). With three or more terms, among the terms with at
/// least 1/[`ELIM_CANDIDATE_SHARE`] of the largest G it is the one minimizing
/// E = sum_{other terms o} sum_{levels s} d_{s,o}^2, d_{s,o} = distinct levels of o within level s:
/// the assembly work of the reduced system, which also measures how densely its blocks are
/// coupled. Measured on a 7.3M-row citation panel (stkcd#year 41k, lpid#year 121k,
/// stkcd#lsid 151k levels): eliminating the largest term (E = 1.7e10) took 1665 PCG iterations
/// (36 s), lpid#year (E = 1.7e9) 208 (3.5 s). On the usual panels (individual, firm, year) the
/// largest term is the only candidate or its levels are small, so only a histogram is computed.
pub fn elimination_index(terms: &[Term], pool: &Pool) -> Result<Option<usize>, RfError> {
    Ok(choose_elimination(terms, pool)?.0)
}

/// Observation ids sorted by a term: its g + 1 level offsets and the ids ([`scatter_by_code`]).
type SortedObs = (Vec<u32>, Vec<u32>);

/// [`elimination_index`], with the observations sorted by the chosen term and whether that
/// sort produced the identity permutation.
fn choose_elimination(terms: &[Term], pool: &Pool) -> Result<(Option<usize>, Option<(Vec<u32>, Vec<u32>, bool)>), RfError> {
    choose_elimination_sorted(terms, None, pool)
}

fn choose_elimination_sorted(
    terms: &[Term],
    known_sorted: Option<&[bool]>,
    pool: &Pool,
) -> Result<(Option<usize>, Option<(Vec<u32>, Vec<u32>, bool)>), RfError> {
    let default = fe1_index(terms);
    let Some(f0) = default else { return Ok((None, None)) };
    if terms.len() < 3 {
        return Ok((default, None));
    }
    let cands: Vec<usize> = (0..terms.len()).filter(|&q| terms[q].g * ELIM_CANDIDATE_SHARE >= terms[f0].g).collect();
    if cands.len() < 2 {
        return Ok((default, None));
    }
    // E of the default is at most (Q - 1)*sum_s n_s^2 (n_s: observations of level s): when that
    // is already small the reduced system is cheap whatever the choice (individual-level
    // panels), so the pair counts are skipped.
    let codes0 = &terms[f0].codes;
    let g0 = terms[f0].g;
    let f0_sorted = known_sorted.and_then(|v| v.get(f0).copied()).unwrap_or(false);
    let mut cached_f0: Option<(Vec<u32>, Vec<u32>, bool)> = None;
    let bound = if f0_sorted {
        let sorted0 = counting_sort_slice_with_id(codes0, g0, true, pool)?;
        let sum_sq: u64 = sorted0
            .0
            .windows(2)
            .map(|w| {
                let d = (w[1] - w[0]) as u64;
                d * d
            })
            .sum();
        cached_f0 = Some(sorted0);
        (terms.len() as u64 - 1) * sum_sq
    } else {
        let size: Vec<u64> = if codes0.len() <= CHUNK || pool.threads() <= 1 || g0 * codes0.len().div_ceil(CHUNK) > 4 * codes0.len() {
            let mut s = vec![0u64; g0];
            for &c in codes0.iter() {
                s[c as usize] += 1;
            }
            s
        } else {
            let parts: Vec<Vec<u32>> = pool.install(|| {
                codes0
                    .par_chunks(CHUNK)
                    .map(|ch| {
                        let mut h = vec![0u32; g0];
                        for &c in ch {
                            h[c as usize] += 1;
                        }
                        h
                    })
                    .collect()
            });
            let mut s = vec![0u64; g0];
            for h in &parts {
                for (o, &v) in s.iter_mut().zip(h) {
                    *o += u64::from(v);
                }
            }
            s
        };
        (terms.len() as u64 - 1) * size.iter().map(|n| n * n).sum::<u64>()
    };
    if bound <= ELIM_CHEAP_PER_OBS * terms[f0].codes.len() as u64 {
        return Ok((default, cached_f0));
    }
    // E of every candidate from the observations sorted by it; the sort of the best one so far
    // is kept for the structure.
    let mut best: Option<((u64, std::cmp::Reverse<usize>, usize), (Vec<u32>, Vec<u32>, bool))> = None;
    for &f in &cands {
        let sorted = if f == f0 {
            if let Some(s0) = cached_f0.take() {
                s0
            } else {
                counting_sort_slice_with_id(&terms[f].codes, terms[f].g, f0_sorted, pool)?
            }
        } else {
            let ks = known_sorted.and_then(|v| v.get(f).copied()).unwrap_or(false);
            counting_sort_slice_with_id(&terms[f].codes, terms[f].g, ks, pool)?
        };
        let s_ref = (sorted.0, sorted.1);
        let dw = distinct_work(terms, f, &s_ref, pool);
        let key = (dw, std::cmp::Reverse(terms[f].g), f);
        let sorted_full = (s_ref.0, s_ref.1, sorted.2);
        if best.as_ref().is_none_or(|(k, _)| key < *k) {
            best = Some((key, sorted_full));
        }
    }
    Ok(best.map_or((default, None), |((_, _, f), sorted)| (Some(f), Some(sorted))))
}

/// E of eliminating term `f` (see [`elimination_index`]): sum over the other terms o and the
/// levels s of f of d_{s,o}^2, d_{s,o} the distinct levels of o among the observations of s.
/// `sorted`: the observations sorted by f. One pass over the levels of f in parallel groups, each
/// marking the levels of o it meets with the level s (stamp arrays); the integer sums do not
/// depend on the grouping.
fn distinct_work(terms: &[Term], f: usize, sorted: &SortedObs, pool: &Pool) -> u64 {
    let (off, ids) = (&sorted.0, &sorted.1);
    let others: Vec<&Term> = terms.iter().enumerate().filter(|&(q, _)| q != f).map(|(_, t)| t).collect();
    let groups = obs_groups(off);
    let run_group_work = |stamps: &mut Vec<Vec<u32>>, w: &[u32]| -> u64 {
        let mut e = 0u64;
        let mut d = vec![0u64; others.len()];
        for s in w[0] as usize..w[1] as usize {
            // Level s marks the levels of o it holds with s + 1 (0 = unmarked).
            let tag = s as u32 + 1;
            d.fill(0);
            let (r0, r1) = (off[s] as usize, off[s + 1] as usize);
            if ids.is_empty() {
                for i in r0..r1 {
                    for ((t, st), dk) in others.iter().zip(stamps.iter_mut()).zip(d.iter_mut()) {
                        let c = t.codes[i] as usize;
                        if st[c] != tag {
                            st[c] = tag;
                            *dk += 1;
                        }
                    }
                }
            } else {
                for &i in &ids[r0..r1] {
                    for ((t, st), dk) in others.iter().zip(stamps.iter_mut()).zip(d.iter_mut()) {
                        let c = t.codes[i as usize] as usize;
                        if st[c] != tag {
                            st[c] = tag;
                            *dk += 1;
                        }
                    }
                }
            }
            e += d.iter().map(|x| x * x).sum::<u64>();
        }
        e
    };
    if pool.threads() <= 1 || groups.len() <= 2 {
        let mut stamps: Vec<Vec<u32>> = others.iter().map(|t| vec![0u32; t.g]).collect();
        groups.windows(2).map(|w| run_group_work(&mut stamps, w)).sum()
    } else {
        pool.install(|| {
            groups
                .par_windows(2)
                .map_init(|| others.iter().map(|t| vec![0u32; t.g]).collect::<Vec<_>>(), run_group_work)
                .sum()
        })
    }
}

/// Builds the structure for intercept-only `terms` over `n` kept observations; small blocks
/// jointly hold at most `small_limit` levels. Designs with slopes use [`crate::slopes`].
pub fn build(terms: &[Term], n: usize, small_limit: usize, pool: &Pool) -> Result<Structure, RfError> {
    build_with_large_cap(terms, n, small_limit, small_limit, pool)
}

/// Like [`build`], except when at least one block must remain large (`sum_other > small_limit`),
/// small blocks jointly hold at most `small_limit.min(small_limit_with_large)` levels so
/// medium-cardinality blocks (`G > 32`) are treated as large rather than inflating `m_small`.
pub fn build_with_large_cap(
    terms: &[Term],
    n: usize,
    small_limit: usize,
    small_limit_with_large: usize,
    pool: &Pool,
) -> Result<Structure, RfError> {
    build_with_large_cap_sorted(terms, None, n, small_limit, small_limit_with_large, pool)
}

/// Like [`build_with_large_cap`], using precomputed `known_sorted[q]` flags for single-factor
/// terms so already-ascending inputs avoid the unsorted check and fallback branch.
pub fn build_with_large_cap_sorted(
    terms: &[Term],
    known_sorted: Option<&[bool]>,
    n: usize,
    small_limit: usize,
    small_limit_with_large: usize,
    pool: &Pool,
) -> Result<Structure, RfError> {
    if terms.iter().any(|t| !t.slopes.is_empty() || !t.intercept) {
        return Err(RfError::Internal("structure::build: slope terms belong to slopes::SlopeSolver".into()));
    }
    let (fe1, sorted1) = choose_elimination_sorted(terms, known_sorted, pool)?;
    let (g1, code1): (usize, Option<&[u32]>) = match fe1 {
        Some(f) => (terms[f].g, Some(&terms[f].codes)),
        None => (1, None),
    };

    // Small/large classification: ascending G while the running total stays <= eff_limit.
    let others: Vec<usize> = (0..terms.len()).filter(|&q| Some(q) != fe1).collect();
    let total_other: usize = others.iter().map(|&q| terms[q].g).sum();
    let eff_limit = if total_other <= small_limit { small_limit } else { small_limit.min(small_limit_with_large) };
    let mut by_g = others.clone();
    by_g.sort_by_key(|&q| (terms[q].g, q));
    let mut small_set = vec![false; terms.len()];
    let mut total = 0usize;
    for &q in &by_g {
        if total + terms[q].g > eff_limit {
            break;
        }
        total += terms[q].g;
        small_set[q] = true;
    }
    let mut order: Vec<usize> = others.iter().copied().filter(|&q| small_set[q]).collect();
    order.extend(others.iter().copied().filter(|&q| !small_set[q]));
    let mut blocks = Vec::with_capacity(order.len());
    let mut off = 0usize;
    for &q in &order {
        blocks.push(Block { term: q, g: terms[q].g, off, small: small_set[q], cells: OnceLock::new() });
        off += terms[q].g;
    }
    let m = off;
    let m_small: usize = blocks.iter().filter(|b| b.small).map(|b| b.g).sum();
    let nb = blocks.len();
    let bcodes: Vec<&[u32]> = blocks.iter().map(|b| terms[b.term].codes.as_slice()).collect();

    // 1. Observation ids by segment (ascending within each segment; omitted when identity).
    let (seg_obs_off, mut pi, pi_was_id) = match (code1, sorted1) {
        (None, _) => (vec![0u32, n as u32], Vec::new(), true),
        (Some(_), Some((off, ids, is_id))) => (off, ids, is_id),
        (Some(c1), None) => {
            let fe1_sorted = fe1.and_then(|f| known_sorted.and_then(|ks| ks.get(f).copied())).unwrap_or(false);
            counting_sort_slice_with_id(c1, g1, fe1_sorted, pool)?
        }
    };

    // 2. Per segment: sort the rows by (codes, obs), find the cells, record their codes, first
    // rows and distinct small coordinates. A group never has more cells than rows, so it writes
    // its cells from its first row on; they are moved into place once the counts are known.
    let groups = obs_groups(&seg_obs_off);
    let row_bounds: Vec<usize> = groups.iter().map(|&s| seg_obs_off[s as usize] as usize).collect();
    let mut seg_off = take_u32_zeroed(g1 + 1, pool)?;
    let mut cell_codes = take_u32_uninit(n * nb)?;
    let code_bound_u32: Vec<u32> = blocks.iter().map(|b| b.g as u32).collect();
    let pass = SegPass {
        seg_obs_off: &seg_obs_off,
        bcodes: &bcodes,
        code_bound: &code_bound_u32,
        layout: key_layout(&blocks),
        small_off: blocks.iter().filter(|b| b.small).map(|b| b.off as u32).collect(),
        m_small,
        nb,
    };
    let mut outs: Vec<GroupCells> = {
        let ng = groups.len().saturating_sub(1);
        let seg_p = SyncPtr(seg_off[1..].as_mut_ptr());
        let cc_p = SyncPtr(cell_codes.as_mut_ptr());
        if pi_was_id {
            let run_group = |bufs: &mut KeyBufs, gi: usize, (cnt, cc): (&mut [u32], &mut [MaybeUninit<u32>])| {
                let (segs, base) = (groups[gi] as usize..groups[gi + 1] as usize, row_bounds[gi]);
                let group_len = row_bounds[gi + 1] - base;
                let (k64, k128) = (&mut bufs.k64, &mut bufs.k128);
                match (&pass.layout, nb) {
                    (Some(kl), 1) if kl.width <= 32 => pass.group_c::<u64, 1, true>(segs, base, group_len, &mut [], cnt, cc, k64),
                    (Some(kl), 2) if kl.width <= 32 => pass.group_c::<u64, 2, true>(segs, base, group_len, &mut [], cnt, cc, k64),
                    (Some(kl), 3) if kl.width <= 32 => pass.group_c::<u64, 3, true>(segs, base, group_len, &mut [], cnt, cc, k64),
                    (Some(kl), _) if kl.width <= 32 => pass.group(segs, base, group_len, true, &mut [], cnt, cc, k64),
                    (Some(_), 2) => pass.group_c::<u128, 2, true>(segs, base, group_len, &mut [], cnt, cc, k128),
                    (Some(_), 3) => pass.group_c::<u128, 3, true>(segs, base, group_len, &mut [], cnt, cc, k128),
                    (Some(_), _) => pass.group(segs, base, group_len, true, &mut [], cnt, cc, k128),
                    (None, _) => pass.group_cmp(segs, base, group_len, true, &mut [], cnt, cc),
                }
            };
            par_map_strided_with::<KeyBufs, _, _>(pool, ng, |bufs, gi| {
                let s0 = groups[gi] as usize;
                let s1 = groups[gi + 1] as usize;
                let r0 = row_bounds[gi];
                let r1 = row_bounds[gi + 1];
                // SAFETY: `[s0..s1)` and `[r0 * nb..r1 * nb)` are disjoint across `gi in 0..ng`.
                let (cnt, cc) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(seg_p.get().add(s0), s1 - s0),
                        std::slice::from_raw_parts_mut(cc_p.get().add(r0 * nb), (r1 - r0) * nb),
                    )
                };
                run_group(bufs, gi, (cnt, cc))
            })
        } else {
            let pi_p = SyncPtr(pi.as_mut_ptr());
            let run_group = |bufs: &mut KeyBufs, gi: usize, ((pis, cnt), cc): ((&mut [u32], &mut [u32]), &mut [MaybeUninit<u32>])| {
                let (segs, base) = (groups[gi] as usize..groups[gi + 1] as usize, row_bounds[gi]);
                let group_len = pis.len();
                let (k64, k128) = (&mut bufs.k64, &mut bufs.k128);
                match (&pass.layout, nb) {
                    (Some(kl), 1) if kl.width <= 32 => pass.group_c::<u64, 1, false>(segs, base, group_len, pis, cnt, cc, k64),
                    (Some(kl), 2) if kl.width <= 32 => pass.group_c::<u64, 2, false>(segs, base, group_len, pis, cnt, cc, k64),
                    (Some(kl), 3) if kl.width <= 32 => pass.group_c::<u64, 3, false>(segs, base, group_len, pis, cnt, cc, k64),
                    (Some(kl), _) if kl.width <= 32 => pass.group(segs, base, group_len, false, pis, cnt, cc, k64),
                    (Some(_), 2) => pass.group_c::<u128, 2, false>(segs, base, group_len, pis, cnt, cc, k128),
                    (Some(_), 3) => pass.group_c::<u128, 3, false>(segs, base, group_len, pis, cnt, cc, k128),
                    (Some(_), _) => pass.group(segs, base, group_len, false, pis, cnt, cc, k128),
                    (None, _) => pass.group_cmp(segs, base, group_len, false, pis, cnt, cc),
                }
            };
            par_map_strided_with::<KeyBufs, _, _>(pool, ng, |bufs, gi| {
                let s0 = groups[gi] as usize;
                let s1 = groups[gi + 1] as usize;
                let r0 = row_bounds[gi];
                let r1 = row_bounds[gi + 1];
                // SAFETY: `[r0..r1)`, `[s0..s1)`, and `[r0 * nb..r1 * nb)` are disjoint across `gi in 0..ng`.
                let (pis, cnt, cc) = unsafe {
                    (
                        std::slice::from_raw_parts_mut(pi_p.get().add(r0), r1 - r0),
                        std::slice::from_raw_parts_mut(seg_p.get().add(s0), s1 - s0),
                        std::slice::from_raw_parts_mut(cc_p.get().add(r0 * nb), (r1 - r0) * nb),
                    )
                };
                run_group(bufs, gi, ((pis, cnt), cc))
            })
        }
    };
    for s in 0..g1 {
        seg_off[s + 1] += seg_off[s];
    }
    let ncells = seg_off[g1] as usize;
    let trivial = ncells == n;
    let small_work: u64 = outs.iter().map(|o| o.small_work).sum();

    // 3. Cells into place (only when some cell holds several rows).
    let mut cell_obs = Vec::new();
    if !trivial {
        for (gi, o) in outs.iter().enumerate() {
            let (src, dst) = (row_bounds[gi], seg_off[groups[gi] as usize] as usize);
            if src != dst {
                cell_codes.copy_within(src * nb..(src + o.cells) * nb, dst * nb);
            }
        }
        cell_codes.truncate(ncells * nb);
        if ncells * 2 < n {
            cell_codes.shrink_to_fit();
        }
        let mut co = take_u32_uninit(ncells + 1)?;
        let cb: Vec<usize> = groups.iter().map(|&s| seg_off[s as usize] as usize).collect();
        let ng = cb.len().saturating_sub(1);
        let co_p = SyncPtr(co.as_mut_ptr());
        par_for_strided(pool, ng, |gi| {
            let c0 = cb[gi];
            let c1 = cb[gi + 1];
            // SAFETY: `[c0..c1)` is disjoint across `gi in 0..ng` and strictly before index `ncells`.
            let dst = unsafe { std::slice::from_raw_parts_mut(co_p.get().add(c0), c1 - c0) };
            match outs[gi].starts.as_deref() {
                Some(st) => dst.iter_mut().zip(st).for_each(|(d, &s)| {
                    d.write(s);
                }),
                None => dst.iter_mut().enumerate().for_each(|(k, d)| {
                    d.write((row_bounds[gi] + k) as u32);
                }),
            }
        });
        co[ncells].write(n as u32);
        // SAFETY: each group's piece holds its cells, all written above, and the last entry.
        cell_obs = unsafe { assume_init(co) };
    }
    let in_range = outs.iter().all(|o| o.in_range);
    let pi_is_identity = pi_was_id && outs.iter().all(|o| !o.pi_mutated);
    let pi_explicit = if !pi_was_id {
        pi
    } else if pi_is_identity {
        Vec::new()
    } else {
        let mut full = take_u32_uninit(n)?;
        let ng = row_bounds.len().saturating_sub(1);
        let group_pis: Vec<Option<Vec<u32>>> = outs.iter_mut().map(|o| o.pi_group.take()).collect();
        let full_p = SyncPtr(full.as_mut_ptr());
        par_for_strided(pool, ng, |gi| {
            let r0 = row_bounds[gi];
            let r1 = row_bounds[gi + 1];
            // SAFETY: `[r0..r1)` is disjoint across `gi in 0..ng` and within `0..n`.
            let dst = unsafe { std::slice::from_raw_parts_mut(full_p.get().add(r0), r1 - r0) };
            match group_pis[gi].as_deref() {
                Some(v) => {
                    for (d, &s) in dst.iter_mut().zip(v) {
                        d.write(s);
                    }
                }
                None => {
                    let base = r0 as u32;
                    for (k, d) in dst.iter_mut().enumerate() {
                        d.write(base + k as u32);
                    }
                }
            }
        });
        drop(group_pis);
        // SAFETY: every group piece wrote all of `0..n` above.
        unsafe { assume_init(full) }
    };
    // SAFETY: the groups wrote the codes of all ncells cells, now at 0..ncells*nb.
    let cell_codes = unsafe { assume_init(cell_codes) };
    drop(outs);
    // Every cell code below its block's level count: verified inline while emitting cells.
    let code_bound: Vec<usize> = blocks.iter().map(|b| b.g).collect();
    if !in_range {
        return Err(RfError::Internal("cell code out of range of its level count".into()));
    }

    // Fixed partition of the segments.
    let parts = compute_parts(&seg_off, g1);

    let (same_c1_common, probe_akm) = if (nb == 2 || nb == 3) && g1 > 0 {
        let step_p = (g1 / 256).max(1) | 1;
        let mut probed = 0usize;
        let mut same_cnt = 0usize;
        for s in (0..g1).step_by(step_p) {
            let c0 = seg_off[s] as usize;
            let c1 = seg_off[s + 1] as usize;
            if c1 - c0 >= 2 {
                probed += 1;
                if nb == 2 {
                    let first_c1 = cell_codes[c0 * 2 + 1];
                    if (c0 + 1..c1).all(|c| cell_codes[c * 2 + 1] == first_c1) {
                        same_cnt += 1;
                    }
                } else {
                    let f1 = cell_codes[c0 * 3 + 1];
                    let f2 = cell_codes[c0 * 3 + 2];
                    if (c0 + 1..c1).all(|c| cell_codes[c * 3 + 1] == f1 && cell_codes[c * 3 + 2] == f2) {
                        same_cnt += 1;
                    }
                }
            }
        }
        let same_common = nb == 2 && probed > 0 && same_cnt * 100 >= probed * 5;
        let mover_cnt = probed - same_cnt;
        let akm_like = g1 >= 256
            && m_small > 0
            && m_small <= 64
            && m - m_small >= 2_000
            && ncells <= 2_000_000
            && probed >= 32
            && same_cnt * 100 >= probed * 10
            && mover_cnt * 100 >= probed * 10;
        (same_common, akm_like)
    } else {
        (false, false)
    };

    let mut st = Structure {
        n,
        fe1,
        g1,
        pi_explicit,
        pi_id_cache: OnceLock::new(),
        seg_off,
        cell_obs_off: (!trivial).then_some(cell_obs),
        ncells,
        nb,
        cell_codes_explicit: cell_codes,
        cell_codes_lazy: OnceLock::new(),
        code_bound,
        blocks,
        m,
        m_small,
        parts,
        acc_bytes_max: crate::operator::ACC_BYTES_MAX,
        small_work,
        cell_seg: OnceLock::new(),
        packed_nb2: OnceLock::new(),
        c1_id10_u16: OnceLock::new(),
        seg_c1_kind: OnceLock::new(),
        all_id10_nb2: OnceLock::new(),
        all_c1_distinct: OnceLock::new(),
        band_contig_plan: OnceLock::new(),
        seg_contig10_bits: OnceLock::new(),
        same_c1_common,
        akm_panel_like: probe_akm,
        pi_is_identity,
    };
    // Dense small-block work sum_seg s^2 too large: every block is treated as large.
    if st.m_small > 0 && small_work > 64 * st.ncells as u64 {
        st.blocks.iter_mut().for_each(|b| b.small = false);
        st.m_small = 0;
        st.akm_panel_like = false;
    }
    Ok(st)
}

pub(crate) fn compute_parts(seg_off: &[u32], g1: usize) -> Vec<u32> {
    let mut parts = vec![0u32];
    let mut next = CHUNK;
    for s in 1..g1 {
        if seg_off[s] as usize >= next {
            parts.push(s as u32);
            next = seg_off[s] as usize + CHUNK;
        }
    }
    parts.push(g1 as u32);
    parts
}

pub(crate) fn probe_nb2_flags(seg_off: &[u32], g1: usize, ncells: usize, m_small: usize, m: usize, pk: &[u32], pk_shift: u8) -> (bool, bool) {
    if g1 == 0 {
        return (false, false);
    }
    let step_p = (g1 / 256).max(1) | 1;
    let mut probed = 0usize;
    let mut same_cnt = 0usize;
    for s in (0..g1).step_by(step_p) {
        let c0 = seg_off[s] as usize;
        let c1 = seg_off[s + 1] as usize;
        if c1 - c0 >= 2 {
            probed += 1;
            let first_c1 = pk[c0] >> pk_shift;
            if (c0 + 1..c1).all(|c| (pk[c] >> pk_shift) == first_c1) {
                same_cnt += 1;
            }
        }
    }
    let same_common = probed > 0 && same_cnt * 100 >= probed * 5;
    let mover_cnt = probed - same_cnt;
    let akm_like = g1 >= 256
        && m_small > 0
        && m_small <= 64
        && m - m_small >= 2_000
        && ncells <= 2_000_000
        && probed >= 32
        && same_cnt * 100 >= probed * 10
        && mover_cnt * 100 >= probed * 10;
    (same_common, akm_like)
}

pub(crate) fn sorted_fe1_offsets_if_default(terms: &[Term], fe1: usize, pool: &Pool) -> Result<Option<(Vec<u32>, u64)>, RfError> {
    let g1 = terms[fe1].g;
    let (off, pi, is_id) = counting_sort_slice_with_id(&terms[fe1].codes, g1, true, pool)?;
    if !is_id || !pi.is_empty() {
        if !pi.is_empty() {
            recycle_u32(pi);
        }
        recycle_u32(off);
        return Ok(None);
    }
    let sum_sq: u64 = off
        .windows(2)
        .map(|w| {
            let d = (w[1] - w[0]) as u64;
            d * d
        })
        .sum();
    let cands = terms.iter().filter(|t| t.g * ELIM_CANDIDATE_SHARE >= g1).count();
    let bound = (terms.len() as u64 - 1) * sum_sq;
    if cands >= 2 && bound > ELIM_CHEAP_PER_OBS * terms[fe1].codes.len() as u64 {
        recycle_u32(off);
        return Ok(None);
    }
    Ok(Some((off, sum_sq)))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn from_fused_nb2_id10(
    n: usize,
    fe1: usize,
    g1: usize,
    seg_off: Vec<u32>,
    b0_term: usize,
    g0: usize,
    b0_small: bool,
    b1_term: usize,
    g2: usize,
    parts: Vec<u32>,
    acc_bytes_max: usize,
    small_work: u64,
    pk: Vec<u32>,
    pk_shift: u8,
    seg_c1_kind_opt: Option<Vec<u8>>,
    all_id10: bool,
) -> Structure {
    let m = g0 + g2;
    let m_small = if b0_small { g0 } else { 0 };
    let (same_c1_common, akm_panel_like) = probe_nb2_flags(&seg_off, g1, n, m_small, m, &pk, pk_shift);
    let blocks = vec![
        Block { term: b0_term, g: g0, off: 0, small: b0_small, cells: OnceLock::new() },
        Block { term: b1_term, g: g2, off: g0, small: false, cells: OnceLock::new() },
    ];
    let verified_id10 = all_id10 && pk_shift == 8 && g0 == 10 && g1 > 0 && n == g1 * 10 && seg_off.len() > g1 && seg_off[0] == 0;
    let all_id10_lock = OnceLock::new();
    let _ = all_id10_lock.set(verified_id10);
    let all_c1_distinct_lock = OnceLock::new();
    let packed_nb2 = OnceLock::new();
    let _ = packed_nb2.set(Some((pk, pk_shift)));
    let seg_c1_kind = OnceLock::new();
    if let Some(sk) = seg_c1_kind_opt {
        let all_dist = sk.len() == g1 && sk.iter().all(|&k| k == SEG_C1_DISTINCT);
        let _ = all_c1_distinct_lock.set(all_dist);
        let _ = seg_c1_kind.set(Some(sk));
    }
    Structure {
        n,
        fe1: Some(fe1),
        g1,
        pi_explicit: Vec::new(),
        pi_id_cache: OnceLock::new(),
        seg_off,
        cell_obs_off: None,
        ncells: n,
        nb: 2,
        cell_codes_explicit: Vec::new(),
        cell_codes_lazy: OnceLock::new(),
        code_bound: vec![g0, g2],
        blocks,
        m,
        m_small,
        parts,
        acc_bytes_max,
        small_work,
        cell_seg: OnceLock::new(),
        packed_nb2,
        c1_id10_u16: OnceLock::new(),
        seg_c1_kind,
        all_id10_nb2: all_id10_lock,
        all_c1_distinct: all_c1_distinct_lock,
        band_contig_plan: OnceLock::new(),
        seg_contig10_bits: OnceLock::new(),
        same_c1_common,
        akm_panel_like,
        pi_is_identity: true,
    }
}

/// Segment boundaries grouping consecutive segments into >~ CHUNK rows (for parallel passes).
pub(crate) fn obs_groups(seg_obs_off: &[u32]) -> Vec<u32> {
    let g = seg_obs_off.len() - 1;
    let mut out = vec![0u32];
    let mut next = CHUNK;
    for s in 1..g {
        if seg_obs_off[s] as usize >= next {
            out.push(s as u32);
            next = seg_obs_off[s] as usize + CHUNK;
        }
    }
    out.push(g as u32);
    out
}

/// Raw pointer shared by tasks that write disjoint positions.
#[derive(Clone, Copy)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline]
    fn get(self) -> *mut T {
        self.0
    }
}

/// `0, 1, ..., n - 1`.
fn identity(n: usize, pool: &Pool) -> Result<Vec<u32>, RfError> {
    let mut v = take_u32_uninit(n)?;
    if pool.threads() <= 1 || n <= CHUNK {
        for (i, x) in v.iter_mut().enumerate() {
            x.write(i as u32);
        }
    } else {
        let chunk = crate::par::chunk_for(n, pool.threads(), CHUNK);
        pool.install(|| {
            v.par_chunks_mut(chunk).enumerate().for_each(|(c, ch)| {
                ch.iter_mut().zip((c * chunk) as u32..).for_each(|(x, i)| {
                    x.write(i);
                });
            })
        });
    }
    // SAFETY: every chunk wrote each of its elements.
    Ok(unsafe { assume_init(v) })
}

/// Stable counting sort of observation ids by `codes` (`g` levels): the g + 1 level offsets and
/// the ids, ascending within each level.
pub(crate) fn scatter_by_code(codes: &[u32], g: usize, pool: &Pool) -> Result<(Vec<u32>, Vec<u32>), RfError> {
    let (off, ids, _) = counting_sort_with_id(codes.len(), g, |i| codes[i], pool)?;
    Ok((off, ids))
}

fn counting_sort(n: usize, g: usize, code: impl Fn(usize) -> u32 + Sync, pool: &Pool) -> Result<(Vec<u32>, Vec<u32>), RfError> {
    let (off, ids, _) = counting_sort_with_id(n, g, code, pool)?;
    Ok((off, ids))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scan_sorted_u32_avx2(
    codes: &[u32],
    g: usize,
    r0: usize,
    r1: usize,
    op: *mut u32,
    known_sorted: bool,
    use_atomic: bool,
) -> bool {
    use std::arch::x86_64::*;
    let mut i = r0;
    let ptr = codes.as_ptr();
    // SAFETY: caller ensures `1 <= r0`, `r1 <= codes.len()`, `op` points to `g + 1` elements,
    // and concurrent workers only store to disjoint level transitions when sorted.
    unsafe {
        while i + 8 <= r1 {
            let cur = _mm256_loadu_si256(ptr.add(i).cast());
            let prev = _mm256_loadu_si256(ptr.add(i - 1).cast());
            if _mm256_movemask_epi8(_mm256_cmpeq_epi32(cur, prev)) == -1 {
                i += 8;
                continue;
            }
            for t in i..i + 8 {
                let (a, b) = (codes[t - 1] as usize, codes[t] as usize);
                if !known_sorted && (b < a || b >= g) {
                    return false;
                }
                for k in a + 1..=b {
                    if use_atomic {
                        AtomicU32::from_ptr(op.add(k)).store(t as u32, Ordering::Relaxed);
                    } else {
                        *op.add(k) = t as u32;
                    }
                }
            }
            i += 8;
        }
        while i < r1 {
            let (a, b) = (codes[i - 1] as usize, codes[i] as usize);
            if !known_sorted && (b < a || b >= g) {
                return false;
            }
            for k in a + 1..=b {
                if use_atomic {
                    AtomicU32::from_ptr(op.add(k)).store(i as u32, Ordering::Relaxed);
                } else {
                    *op.add(k) = i as u32;
                }
            }
            i += 1;
        }
    }
    true
}

/// Slice-specialized [`counting_sort_with_id`] with AVX2 equal-run skipping and optional `known_sorted` hint.
fn counting_sort_slice_with_id(codes: &[u32], g: usize, known_sorted: bool, pool: &Pool) -> Result<(Vec<u32>, Vec<u32>, bool), RfError> {
    let n = codes.len();
    let ch = crate::par::chunk_for(n, pool.threads(), CHUNK);
    let nc = n.div_ceil(ch);
    let mut off = take_u32_zeroed(g + 1, pool)?;
    if n == 0 {
        return Ok((off, Vec::new(), true));
    }
    if known_sorted {
        debug_assert!(codes.windows(2).all(|w| w[0] <= w[1]) && (codes[n - 1] as usize) < g);
    }
    let op = SyncPtr(off.as_mut_ptr());
    let avx2 = crate::par::has_avx2_fma();
    let scan_range = |r0: usize, r1: usize, use_atomic: bool| -> bool {
        #[cfg(target_arch = "x86_64")]
        if avx2 && r1 - r0 >= 16 {
            // SAFETY: AVX2 verified; `1 <= r0`, `r1 <= codes.len()`, `op` valid for `0..=g`.
            return unsafe { scan_sorted_u32_avx2(codes, g, r0, r1, op.get(), known_sorted, use_atomic) };
        }
        for i in r0..r1 {
            let (a, b) = (codes[i - 1] as usize, codes[i] as usize);
            if !known_sorted && (b < a || b >= g) {
                return false;
            }
            for k in a + 1..=b {
                if use_atomic {
                    // SAFETY: k < g. Disjoint when sorted, atomic during unsorted speculatives.
                    unsafe { AtomicU32::from_ptr(op.get().add(k)).store(i as u32, Ordering::Relaxed) };
                } else {
                    // SAFETY: serial path owns `off` exclusively and `k < g`.
                    unsafe { *op.get().add(k) = i as u32 };
                }
            }
        }
        true
    };
    let sorted = if known_sorted {
        if nc <= 1 || pool.threads() <= 1 {
            scan_range(1, n, false);
        } else {
            pool.install(|| {
                (0..nc).into_par_iter().for_each(|c| {
                    let r = chunk_range(c, n, ch);
                    let _ = scan_range(r.start.max(1), r.end, true);
                });
            });
        }
        true
    } else if nc <= 1 || pool.threads() <= 1 {
        scan_range(1, n, false) && (codes[n - 1] as usize) < g
    } else {
        pool.install(|| {
            (0..nc).into_par_iter().all(|c| {
                let r = chunk_range(c, n, ch);
                scan_range(r.start.max(1), r.end, true)
            })
        }) && (codes[n - 1] as usize) < g
    };
    if sorted {
        let last = codes[n - 1] as usize;
        off[last + 1..].fill(n as u32);
        return Ok((off, Vec::new(), true));
    }
    off.fill(0);
    counting_sort_unsorted(n, g, |i| codes[i], off, pool)
}

/// Stable counting sort of `0..n` by `code(i) < g`: `(off, ids, is_identity)`.
fn counting_sort_with_id(n: usize, g: usize, code: impl Fn(usize) -> u32 + Sync, pool: &Pool) -> Result<(Vec<u32>, Vec<u32>, bool), RfError> {
    let nc = n.div_ceil(CHUNK);
    let mut off = take_u32_zeroed(g + 1, pool)?;
    // Codes already ascending (data sorted by this factor): the ids are the identity and the
    // offsets are the run starts, recorded while the order is checked. A descent stops the check
    // and resets the partial offsets.
    let op = SyncPtr(off.as_mut_ptr());
    let check_chunk = |c: usize| {
        let r = chunk_range(c, n, CHUNK);
        for i in r.start.max(1)..r.end {
            let (a, b) = (code(i - 1) as usize, code(i) as usize);
            if b < a || b >= g {
                return false;
            }
            for k in a + 1..=b {
                // SAFETY: k < g. The stores are atomic because the chunks of unsorted
                // codes may write the same level concurrently.
                unsafe { AtomicU32::from_ptr(op.get().add(k)).store(i as u32, Ordering::Relaxed) };
            }
        }
        true
    };
    let sorted = n > 0
        && if pool.threads() <= 1 || nc <= 1 {
            (0..nc).all(check_chunk)
        } else {
            pool.install(|| (0..nc).into_par_iter().all(check_chunk))
        };
    if sorted && (code(n - 1) as usize) < g {
        let last = code(n - 1) as usize;
        off[last + 1..].fill(n as u32);
        return Ok((off, identity(n, pool)?, true));
    }
    off.fill(0);
    counting_sort_unsorted(n, g, code, off, pool)
}

fn counting_sort_unsorted(
    n: usize,
    g: usize,
    code: impl Fn(usize) -> u32 + Sync,
    mut off: Vec<u32>,
    pool: &Pool,
) -> Result<(Vec<u32>, Vec<u32>, bool), RfError> {
    let nc = n.div_ceil(CHUNK);
    let mut ids = take_u32_uninit(n)?;
    let nt = pool.threads().min(nc).max(1);
    // Parts: one per thread while their histograms (parts x g counters) stay within 2n.
    let parts = nt.min(2 * n / g.max(1)).max(1);
    if nt == 1 {
        for i in 0..n {
            off[code(i) as usize + 1] += 1;
        }
        for k in 0..g {
            off[k + 1] += off[k];
        }
        // off[k] is the cursor of level k; afterwards it holds the end of k (= start of k + 1).
        for i in 0..n {
            let c = &mut off[code(i) as usize];
            ids[*c as usize].write(i as u32);
            *c += 1;
        }
        off.copy_within(0..g, 1);
        off[0] = 0;
        // SAFETY: the level cursors cover 0..n, each position once.
        return Ok((off, unsafe { assume_init(ids) }, n == 0));
    }
    if parts < nt || n < 64 * g * parts {
        // Many levels: the parts would share the cache lines of every level.
        let (off, ids) = bucket_sort(n, g, &code, off, ids, nt, pool)?;
        return Ok((off, ids, n == 0));
    }
    let bnd: Vec<usize> = (0..=parts).map(|j| j * n / parts).collect();
    let mut hist = take_u32_zeroed(parts * g, pool)?;
    pool.install(|| {
        hist.par_chunks_mut(g).enumerate().for_each(|(j, h)| {
            for i in bnd[j]..bnd[j + 1] {
                h[code(i) as usize] += 1;
            }
        })
    });
    // Per level: exclusive prefix over the parts (in place) and the level total (into off).
    const KC: usize = 4096;
    let hp = SyncPtr(hist.as_mut_ptr());
    let row = |j: usize, k0: usize, len: usize| {
        // SAFETY: concurrent tasks touch disjoint level ranges k0..k0 + len of every part row.
        unsafe { std::slice::from_raw_parts_mut(hp.get().add(j * g + k0), len) }
    };
    let sums: Vec<u32> = pool.install(|| {
        off[..g]
            .par_chunks_mut(KC)
            .enumerate()
            .map(|(r, o)| {
                for j in 0..parts {
                    for (x, t) in row(j, r * KC, o.len()).iter_mut().zip(o.iter_mut()) {
                        let c = *x;
                        *x = *t;
                        *t += c;
                    }
                }
                o.iter().sum::<u32>()
            })
            .collect()
    });
    let mut base = Vec::with_capacity(sums.len());
    let mut acc = 0u32;
    for s in sums {
        base.push(acc);
        acc += s;
    }
    // Level offsets, then the part cursors.
    pool.install(|| {
        off[..g].par_chunks_mut(KC).enumerate().for_each(|(r, o)| {
            let mut run = base[r];
            for t in o.iter_mut() {
                let c = *t;
                *t = run;
                run += c;
            }
            for j in 0..parts {
                row(j, r * KC, o.len()).iter_mut().zip(o.iter()).for_each(|(x, s)| *x += s);
            }
        })
    });
    off[g] = n as u32;
    let ip = SyncPtr(ids.as_mut_ptr().cast::<u32>());
    pool.install(|| {
        hist.par_chunks_mut(g).enumerate().for_each(|(j, cur)| {
            for i in bnd[j]..bnd[j + 1] {
                let c = &mut cur[code(i) as usize];
                // SAFETY: the cursors of all (level, part) pairs cover 0..n disjointly.
                unsafe { *ip.get().add(*c as usize) = i as u32 };
                *c += 1;
            }
        })
    });
    recycle_u32(hist);
    // SAFETY: as above, every position was written once.
    Ok((off, unsafe { assume_init(ids) }, n == 0))
}

/// [`counting_sort`] for many levels (parallel): the (code, id) pairs are first scattered stably
/// into buckets of 2^shift consecutive levels -- large regions per (bucket, part) -- and every
/// bucket is then counting-sorted on its own. `off` is zeroed (g + 1), `ids` has n slots.
fn bucket_sort(
    n: usize,
    g: usize,
    code: &(impl Fn(usize) -> u32 + Sync),
    mut off: Vec<u32>,
    mut ids: Vec<MaybeUninit<u32>>,
    parts: usize,
    pool: &Pool,
) -> Result<(Vec<u32>, Vec<u32>), RfError> {
    // About 16 buckets per thread.
    let shift = bits_for(g.div_ceil(16 * pool.threads()));
    let q = g.div_ceil(1 << shift);
    let bnd: Vec<usize> = (0..=parts).map(|j| j * n / parts).collect();
    let mut hist = alloc_vec(parts * q, 0u32)?;
    pool.install(|| {
        hist.par_chunks_mut(q).enumerate().for_each(|(j, h)| {
            for i in bnd[j]..bnd[j + 1] {
                let c = code(i);
                assert!((c as usize) < g, "code out of range");
                h[(c >> shift) as usize] += 1;
            }
        })
    });
    // Cursors in (bucket, part) order, and the bucket starts.
    let mut bstart = Vec::with_capacity(q + 1);
    let mut acc = 0u32;
    for b in 0..q {
        bstart.push(acc as usize);
        for j in 0..parts {
            let c = hist[j * q + b];
            hist[j * q + b] = acc;
            acc += c;
        }
    }
    bstart.push(n);
    let mut tmp = alloc_uninit::<u64>(n)?;
    let tp = SyncPtr(tmp.as_mut_ptr().cast::<u64>());
    pool.install(|| {
        hist.par_chunks_mut(q).enumerate().for_each(|(j, cur)| {
            for i in bnd[j]..bnd[j + 1] {
                let c = code(i);
                let p = &mut cur[(c >> shift) as usize];
                // SAFETY: the (bucket, part) cursors cover 0..n disjointly.
                unsafe { *tp.get().add(*p as usize) = (u64::from(c) << 32) | i as u64 };
                *p += 1;
            }
        })
    });
    // SAFETY: as above, every position was written once.
    let tmp = unsafe { assume_init(tmp) };
    let level_bounds: Vec<usize> = (0..=q).map(|b| (b << shift).min(g)).collect();
    let off_pieces = split_bounds(&mut off[..g], &level_bounds);
    let id_pieces = split_bounds(&mut ids, &bstart);
    pool.install(|| {
        off_pieces.into_par_iter().zip(id_pieces).enumerate().for_each_init(Vec::new, |cnt, (b, (o, d))| {
            let (lo, base) = (level_bounds[b], bstart[b]);
            cnt.clear();
            cnt.resize(o.len(), 0u32);
            let pairs = &tmp[base..bstart[b + 1]];
            for &p in pairs {
                cnt[(p >> 32) as usize - lo] += 1;
            }
            let mut run = 0u32;
            for (c, s) in cnt.iter_mut().zip(o.iter_mut()) {
                *s = (base as u32) + run;
                let k = *c;
                *c = run;
                run += k;
            }
            for &p in pairs {
                let c = &mut cnt[(p >> 32) as usize - lo];
                d[*c as usize].write(p as u32);
                *c += 1;
            }
        })
    });
    off[g] = n as u32;
    // SAFETY: every bucket wrote each slot of its id range.
    Ok((off, unsafe { assume_init(ids) }))
}

/// Packed sort key layout: bit shift and width of each block's code (block 0 most significant)
/// and the total code width; `None` when the codes do not fit 96 bits (comparator sort).
struct KeyLayout {
    shifts: Vec<u32>,
    bits: Vec<u32>,
    width: u32,
}

fn key_layout(blocks: &[Block]) -> Option<KeyLayout> {
    let bits: Vec<u32> = blocks.iter().map(|b| bits_for(b.g)).collect();
    let width: u32 = bits.iter().sum();
    if width > 96 {
        return None;
    }
    let mut shifts = vec![0u32; blocks.len()];
    let mut acc = 0u32;
    for b in (0..blocks.len()).rev() {
        shifts[b] = acc;
        acc += bits[b];
    }
    Some(KeyLayout { shifts, bits, width })
}

/// Row sort key: the packed block codes above the 32-bit observation id.
trait Packed: Copy + Ord {
    fn pack(o: u32, bcodes: &[&[u32]], shifts: &[u32]) -> Self;
    fn pack_codes(o: u32, codes: &[u32], shifts: &[u32]) -> Self;
    fn obs(self) -> u32;
    /// The code part (shared by the rows of a cell).
    fn cell(self) -> Self;
    fn code(self, shift: u32, bits: u32) -> u32;
}

macro_rules! packed {
    ($t:ty) => {
        impl Packed for $t {
            #[inline]
            fn pack(o: u32, bcodes: &[&[u32]], shifts: &[u32]) -> Self {
                let mut k: $t = 0;
                for (c, &s) in bcodes.iter().zip(shifts) {
                    k |= <$t>::from(c[o as usize]) << s;
                }
                (k << 32) | <$t>::from(o)
            }
            #[inline(always)]
            fn pack_codes(o: u32, codes: &[u32], shifts: &[u32]) -> Self {
                let mut k: $t = 0;
                for (&c, &s) in codes.iter().zip(shifts) {
                    k |= <$t>::from(c) << s;
                }
                (k << 32) | <$t>::from(o)
            }
            #[inline]
            fn obs(self) -> u32 {
                self as u32
            }
            #[inline]
            fn cell(self) -> Self {
                self >> 32
            }
            #[inline]
            fn code(self, shift: u32, bits: u32) -> u32 {
                ((self >> (32 + shift)) as u32) & ((1u64 << bits) - 1) as u32
            }
        }
    };
}
packed!(u64);
packed!(u128);

/// Inputs of the per-segment pass of [`build`].
struct SegPass<'a> {
    seg_obs_off: &'a [u32],
    bcodes: &'a [&'a [u32]],
    code_bound: &'a [u32],
    layout: Option<KeyLayout>,
    /// Coordinate offsets of the small blocks (blocks `0..small_off.len()`).
    small_off: Vec<u32>,
    m_small: usize,
    nb: usize,
}

/// Cells of one group of segments.
struct GroupCells {
    cells: usize,
    /// First row of each cell; `None` while every cell holds one row (cell k starts at row k).
    starts: Option<Vec<u32>>,
    /// sum_seg s^2 over the group's segments.
    small_work: u64,
    /// True when every emitted cell code stayed below `code_bound`.
    in_range: bool,
    /// True when any segment in this group had to reorder `pis`.
    pi_mutated: bool,
    /// Group-local permutation when `pi` started implicit (`PI_IS_ID`) and a segment was unsorted.
    pi_group: Option<Vec<u32>>,
}

/// Cell writer of one group: codes into `cc` (local cell index), first rows, small coordinates.
struct CellOut<'p> {
    p: &'p SegPass<'p>,
    base: usize,
    out: GroupCells,
    mark: Vec<u32>,
    stamp: u32,
    distinct: u64,
}

impl<'p> CellOut<'p> {
    fn new(p: &'p SegPass<'p>, base: usize) -> Self {
        CellOut {
            p,
            base,
            out: GroupCells { cells: 0, starts: None, small_work: 0, in_range: true, pi_mutated: false, pi_group: None },
            mark: vec![0; p.m_small],
            stamp: 1,
            distinct: 0,
        }
    }

    /// A cell starts at local row `row`; `code(b)` is its code of block b.
    #[inline]
    fn open(&mut self, row: usize, cc: &mut [MaybeUninit<u32>], code: impl Fn(usize) -> u32) {
        let nb = self.p.nb;
        let c = self.out.cells;
        for (b, d) in cc[c * nb..(c + 1) * nb].iter_mut().enumerate() {
            let x = code(b);
            d.write(x);
            if x >= self.p.code_bound[b] {
                self.out.in_range = false;
                continue;
            }
            // Small blocks come first.
            if let Some(&o) = self.p.small_off.get(b) {
                let m = &mut self.mark[(o + x) as usize];
                if *m != self.stamp {
                    *m = self.stamp;
                    self.distinct += 1;
                }
            }
        }
        if let Some(st) = &mut self.out.starts {
            st.push((self.base + row) as u32);
        }
        self.out.cells += 1;
    }

    /// A row joins the current cell.
    #[inline]
    fn join(&mut self) {
        if self.out.starts.is_none() {
            self.out.starts = Some((0..self.out.cells).map(|k| (self.base + k) as u32).collect());
        }
    }

    fn end_segment(&mut self) {
        self.out.small_work += self.distinct * self.distinct;
        self.distinct = 0;
        self.stamp += 1;
    }
}

/// Key buffers reused by one worker across groups.
#[derive(Default)]
struct KeyBufs {
    k64: Vec<u64>,
    k128: Vec<u128>,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn emit_group_cell<const NB: usize>(
    codes: &[u32; NB],
    code_bound: &[u32],
    first_in_seg: bool,
    prev_c0: u32,
    small_off: &[u32],
    mark: &mut [u32],
    stamp: u32,
    cc: &mut [MaybeUninit<u32>],
    starts: &mut Option<Vec<u32>>,
    cells: &mut usize,
    distinct: &mut u64,
    in_range: &mut bool,
    row_abs: u32,
) {
    let c = *cells;
    let dst: &mut [MaybeUninit<u32>; NB] = (&mut cc[c * NB..(c + 1) * NB]).try_into().expect("NB codes");
    for (b, (d, &x)) in dst.iter_mut().zip(codes).enumerate() {
        d.write(x);
        if x >= code_bound[b] {
            *in_range = false;
        }
    }
    let nsmall = small_off.len();
    if nsmall > 0 && (first_in_seg || codes[0] != prev_c0) {
        *distinct += 1;
    }
    if *in_range {
        for b in 1..nsmall.min(NB) {
            let m = &mut mark[(small_off[b] + codes[b]) as usize];
            if first_in_seg || *m != stamp {
                *m = stamp;
                *distinct += 1;
            }
        }
    }
    if let Some(st) = starts {
        st.push(row_abs);
    }
    *cells = c + 1;
}

impl SegPass<'_> {
    /// Local row range of segment `s` in a group starting at row `base`.
    fn rows(&self, s: usize, base: usize) -> Range<usize> {
        self.seg_obs_off[s] as usize - base..self.seg_obs_off[s + 1] as usize - base
    }

    /// Packed-key pass over the segments `segs` (rows from `base`); `cnt[s]` gets the cells of s.
    #[allow(clippy::too_many_arguments)]
    fn group<K: Packed>(
        &self,
        segs: Range<usize>,
        base: usize,
        group_len: usize,
        pi_is_id: bool,
        pis: &mut [u32],
        cnt: &mut [u32],
        cc: &mut [MaybeUninit<u32>],
        keys: &mut Vec<K>,
    ) -> GroupCells {
        let kl = self.layout.as_ref().expect("packed layout");
        keys.clear();
        if pi_is_id {
            keys.extend((base as u32..(base + group_len) as u32).map(|o| K::pack(o, self.bcodes, &kl.shifts)));
        } else {
            keys.extend(pis.iter().map(|&o| K::pack(o, self.bcodes, &kl.shifts)));
        }
        let mut pi_group: Option<Vec<u32>> = None;
        let mut w = CellOut::new(self, base);
        for s in segs.clone() {
            let r = self.rows(s, base);
            let ks = &mut keys[r.clone()];
            if !ks.is_sorted() {
                ks.sort_unstable();
                let dst = if pi_is_id {
                    let gp = pi_group.get_or_insert_with(|| (base as u32..(base + group_len) as u32).collect());
                    &mut gp[r.clone()]
                } else {
                    &mut pis[r.clone()]
                };
                dst.iter_mut().zip(ks.iter()).for_each(|(d, k)| *d = k.obs());
                w.out.pi_mutated = true;
            }
            let c0 = w.out.cells;
            for (i, &k) in ks.iter().enumerate() {
                if i == 0 || k.cell() != ks[i - 1].cell() {
                    w.open(r.start + i, cc, |b| k.code(kl.shifts[b], kl.bits[b]));
                } else {
                    w.join();
                }
            }
            cnt[s - segs.start] = (w.out.cells - c0) as u32;
            w.end_segment();
        }
        w.out.pi_group = pi_group;
        w.out
    }

    /// [`Self::group`] specialized to `NB` blocks (the common small counts): one loop over the
    /// rows that checks the order as it goes (a segment found out of order is rolled back, sorted
    /// and redone), and counts the distinct codes of block 0 -- the most significant key part,
    /// so ascending within a segment -- by their changes rather than through marks.
    #[allow(clippy::too_many_arguments)]
    fn group_c<K: Packed, const NB: usize, const PI_IS_ID: bool>(
        &self,
        segs: Range<usize>,
        base: usize,
        group_len: usize,
        pis: &mut [u32],
        cnt: &mut [u32],
        cc: &mut [MaybeUninit<u32>],
        keys: &mut Vec<K>,
    ) -> GroupCells {
        let kl = self.layout.as_ref().expect("packed layout");
        let bc: [&[u32]; NB] = std::array::from_fn(|b| self.bcodes[b]);
        let shifts: [u32; NB] = std::array::from_fn(|b| kl.shifts[b]);
        let bits: [u32; NB] = std::array::from_fn(|b| kl.bits[b]);
        let nsmall = self.small_off.len();
        let mut mark = vec![0u32; if nsmall > 1 { self.m_small } else { 0 }];
        let mut stamp = 0u32;
        let (mut cells, mut starts, mut work, mut in_range, mut pi_mutated) = (0usize, None::<Vec<u32>>, 0u64, true, false);
        let mut pi_group: Option<Vec<u32>> = None;
        for s in segs.clone() {
            let r = self.rows(s, base);
            if r.start == r.end {
                cnt[s - segs.start] = 0;
                continue;
            }
            if PI_IS_ID && nsmall <= 1 && (NB == 2 || NB == 3) && starts.is_none() {
                let r0 = base + r.start;
                let r1 = base + r.end;
                let len = r1 - r0;
                let c0_start = cells;
                let bc0 = bc[0];
                let bc1 = bc[1];
                let b0 = self.code_bound[0];
                let b1 = self.code_bound[1];
                let mut prev_c0 = bc0[r0];
                let c1_0 = bc1[r0];
                let mut ok = (prev_c0 < b0) & (c1_0 < b1);
                cc[c0_start * NB].write(prev_c0);
                cc[c0_start * NB + 1].write(c1_0);
                if NB == 3 {
                    let c2_0 = bc[2][r0];
                    ok &= c2_0 < self.code_bound[2];
                    cc[c0_start * NB + 2].write(c2_0);
                }
                let mut dst_c = c0_start + 1;
                let mut fast_ok = true;
                if NB == 2 {
                    for o in (r0 + 1)..r1 {
                        let c0 = bc0[o];
                        if c0 <= prev_c0 {
                            fast_ok = false;
                            break;
                        }
                        let c1 = bc1[o];
                        ok &= (c0 < b0) & (c1 < b1);
                        let at = dst_c * 2;
                        cc[at].write(c0);
                        cc[at + 1].write(c1);
                        dst_c += 1;
                        prev_c0 = c0;
                    }
                } else {
                    let bc2 = bc[2];
                    let b2 = self.code_bound[2];
                    for o in (r0 + 1)..r1 {
                        let c0 = bc0[o];
                        if c0 <= prev_c0 {
                            fast_ok = false;
                            break;
                        }
                        let c1 = bc1[o];
                        let c2 = bc2[o];
                        ok &= (c0 < b0) & (c1 < b1) & (c2 < b2);
                        let at = dst_c * 3;
                        cc[at].write(c0);
                        cc[at + 1].write(c1);
                        cc[at + 2].write(c2);
                        dst_c += 1;
                        prev_c0 = c0;
                    }
                }
                if fast_ok {
                    cells = dst_c;
                    in_range &= ok;
                    if nsmall == 1 {
                        let d = len as u64;
                        work += d * d;
                    }
                    cnt[s - segs.start] = len as u32;
                    continue;
                }
            }
            let (c0, had_starts) = (cells, starts.is_some());
            if stamp == u32::MAX {
                mark.fill(0);
                stamp = 1;
            } else {
                stamp += 1;
            }
            let mut distinct = 0u64;
            let mut unsorted = false;
            {
                let o0 = if PI_IS_ID { (base + r.start) as u32 } else { pis[r.start] };
                let codes0: [u32; NB] = std::array::from_fn(|b| bc[b][o0 as usize]);
                let mut prev_k = K::pack_codes(o0, &codes0, &shifts);
                let mut prev_c0 = codes0[0];
                emit_group_cell(
                    &codes0,
                    self.code_bound,
                    true,
                    0,
                    &self.small_off,
                    &mut mark,
                    stamp,
                    cc,
                    &mut starts,
                    &mut cells,
                    &mut distinct,
                    &mut in_range,
                    (base + r.start) as u32,
                );

                let len_m1 = (r.end - r.start) - 1;
                for i in 0..len_m1 {
                    let o = if PI_IS_ID { (base + r.start + 1 + i) as u32 } else { pis[r.start + 1 + i] };
                    let codes: [u32; NB] = std::array::from_fn(|b| bc[b][o as usize]);
                    let k = K::pack_codes(o, &codes, &shifts);
                    if k <= prev_k {
                        unsorted = true;
                        break;
                    }
                    if k.cell() == prev_k.cell() {
                        if starts.is_none() {
                            starts = Some((0..cells).map(|c| (base + c) as u32).collect());
                        }
                        prev_k = k;
                        continue;
                    }
                    emit_group_cell(
                        &codes,
                        self.code_bound,
                        false,
                        prev_c0,
                        &self.small_off,
                        &mut mark,
                        stamp,
                        cc,
                        &mut starts,
                        &mut cells,
                        &mut distinct,
                        &mut in_range,
                        (base + r.start + 1 + i) as u32,
                    );
                    prev_k = k;
                    prev_c0 = codes[0];
                }
            }
            if unsorted {
                // Out of order: undo the segment's cells, pack & sort just this segment, and emit once.
                pi_mutated = true;
                cells = c0;
                match &mut starts {
                    Some(st) if had_starts => st.truncate(c0),
                    _ => starts = None,
                }
                let seg_pi = if PI_IS_ID {
                    let gp = pi_group.get_or_insert_with(|| (base as u32..(base + group_len) as u32).collect());
                    &mut gp[r.clone()]
                } else {
                    &mut pis[r.clone()]
                };
                keys.clear();
                keys.extend(seg_pi.iter().map(|&o| K::pack(o, &bc, &shifts)));
                keys.sort_unstable();
                seg_pi.iter_mut().zip(keys.iter()).for_each(|(d, k)| *d = k.obs());
                if stamp == u32::MAX {
                    mark.fill(0);
                    stamp = 1;
                } else {
                    stamp += 1;
                }
                let k0 = keys[0];
                let mut prev_cell = k0.cell();
                let codes0: [u32; NB] = std::array::from_fn(|b| k0.code(shifts[b], bits[b]));
                let mut prev_c0 = codes0[0];
                distinct = 0;
                emit_group_cell(
                    &codes0,
                    self.code_bound,
                    true,
                    0,
                    &self.small_off,
                    &mut mark,
                    stamp,
                    cc,
                    &mut starts,
                    &mut cells,
                    &mut distinct,
                    &mut in_range,
                    (base + r.start) as u32,
                );

                for (i, &k) in keys[1..].iter().enumerate() {
                    let kc = k.cell();
                    if kc == prev_cell {
                        if starts.is_none() {
                            starts = Some((0..cells).map(|c| (base + c) as u32).collect());
                        }
                        continue;
                    }
                    let codes: [u32; NB] = std::array::from_fn(|b| k.code(shifts[b], bits[b]));
                    emit_group_cell(
                        &codes,
                        self.code_bound,
                        false,
                        prev_c0,
                        &self.small_off,
                        &mut mark,
                        stamp,
                        cc,
                        &mut starts,
                        &mut cells,
                        &mut distinct,
                        &mut in_range,
                        (base + r.start + 1 + i) as u32,
                    );
                    prev_cell = kc;
                    prev_c0 = codes[0];
                }
            }
            cnt[s - segs.start] = (cells - c0) as u32;
            work += distinct * distinct;
        }
        GroupCells { cells, starts, small_work: work, in_range, pi_mutated, pi_group }
    }

    /// Comparator pass (codes wider than 96 bits).
    #[allow(clippy::too_many_arguments)]
    fn group_cmp(&self, segs: Range<usize>, base: usize, group_len: usize, pi_is_id: bool, pis: &mut [u32], cnt: &mut [u32], cc: &mut [MaybeUninit<u32>]) -> GroupCells {
        let bc = self.bcodes;
        let cmp = |a: &u32, b: &u32| {
            for c in bc {
                match c[*a as usize].cmp(&c[*b as usize]) {
                    std::cmp::Ordering::Equal => {}
                    o => return o,
                }
            }
            a.cmp(b)
        };
        let mut pi_group: Option<Vec<u32>> = None;
        let mut w = CellOut::new(self, base);
        for s in segs.clone() {
            let r = self.rows(s, base);
            let c0 = w.out.cells;
            if pi_is_id {
                let is_sorted = r.len() <= 1
                    || (r.start + 1..r.end).all(|idx| cmp(&((base + idx - 1) as u32), &((base + idx) as u32)).is_le());
                if is_sorted {
                    for (i, idx) in r.clone().enumerate() {
                        let o = base + idx;
                        if i == 0 || bc.iter().any(|c| c[o - 1] != c[o]) {
                            w.open(r.start + i, cc, |b| bc[b][o]);
                        } else {
                            w.join();
                        }
                    }
                } else {
                    let gp = pi_group.get_or_insert_with(|| (base as u32..(base + group_len) as u32).collect());
                    let seg = &mut gp[r.clone()];
                    seg.sort_unstable_by(cmp);
                    w.out.pi_mutated = true;
                    for i in 0..seg.len() {
                        let o = seg[i] as usize;
                        if i == 0 || bc.iter().any(|c| c[seg[i - 1] as usize] != c[o]) {
                            w.open(r.start + i, cc, |b| bc[b][o]);
                        } else {
                            w.join();
                        }
                    }
                }
            } else {
                let seg = &mut pis[r.clone()];
                if !seg.is_sorted_by(|a, b| cmp(a, b).is_le()) {
                    seg.sort_unstable_by(cmp);
                    w.out.pi_mutated = true;
                }
                for i in 0..seg.len() {
                    let o = seg[i] as usize;
                    if i == 0 || bc.iter().any(|c| c[seg[i - 1] as usize] != c[o]) {
                        w.open(r.start + i, cc, |b| bc[b][o]);
                    } else {
                        w.join();
                    }
                }
            }
            cnt[s - segs.start] = (w.out.cells - c0) as u32;
            w.end_segment();
        }
        w.out.pi_group = pi_group;
        w.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::par::with_pool;
    use crate::rng::SplitMix64;

    fn term(codes: Vec<u32>, g: usize) -> Term {
        Term { factors: vec![0], codes: codes.into(), g, intercept: true, slopes: vec![], slope_vars: vec![], save: false }
    }

    /// Checks `st` against the definitions with plain sorts.
    fn check(terms: &[Term], n: usize, small_limit: usize, st: &Structure) {
        let fe1 = with_pool(1, |pool| elimination_index(terms, pool)).unwrap().unwrap();
        assert_eq!(st.fe1, fe1);
        let c1 = |o: usize| fe1.map_or(0, |f| terms[f].codes[o]);
        let bt: Vec<usize> = st.blocks.iter().map(|b| b.term).collect();
        let tuple = |o: usize| -> Vec<u32> { std::iter::once(c1(o)).chain(bt.iter().map(|&q| terms[q].codes[o])).collect() };
        let mut pi: Vec<u32> = (0..n as u32).collect();
        pi.sort_by_key(|&o| (tuple(o as usize), o));
        assert_eq!(st.pi(), pi);
        let (mut seg_off, mut starts, mut cc) = (vec![0u32], Vec::new(), Vec::new());
        for row in 0..n {
            let o = pi[row] as usize;
            if row == 0 || tuple(pi[row - 1] as usize) != tuple(o) {
                while seg_off.len() <= c1(o) as usize {
                    seg_off.push(starts.len() as u32);
                }
                starts.push(row as u32);
                cc.extend_from_slice(&tuple(o)[1..]);
            }
        }
        let ncells = starts.len();
        while seg_off.len() <= st.g1 {
            seg_off.push(ncells as u32);
        }
        assert_eq!(st.seg_off, seg_off);
        assert_eq!(st.ncells, ncells);
        assert_eq!(st.cell_codes(), cc.as_slice());
        starts.push(n as u32);
        assert_eq!(st.cell_obs_off, (ncells != n).then_some(starts));
        // Small classification as documented, then sum_seg s^2.
        let mut by_g: Vec<usize> = bt.clone();
        by_g.sort_by_key(|&q| (terms[q].g, q));
        let mut small = vec![false; terms.len()];
        let mut total = 0;
        for &q in &by_g {
            if total + terms[q].g > small_limit {
                break;
            }
            total += terms[q].g;
            small[q] = true;
        }
        let mut work = 0u64;
        if total > 0 {
            for s in 0..st.g1 {
                let mut d: Vec<usize> = Vec::new();
                for c in seg_off[s] as usize..seg_off[s + 1] as usize {
                    for (b, blk) in st.blocks.iter().enumerate() {
                        if small[blk.term] {
                            d.push(blk.off + cc[c * bt.len() + b] as usize);
                        }
                    }
                }
                d.sort_unstable();
                d.dedup();
                work += (d.len() as u64).pow(2);
            }
        }
        assert_eq!(st.small_work, work);
        let demote = total > 0 && work > 64 * ncells as u64;
        for (b, blk) in st.blocks.iter().enumerate() {
            assert_eq!(blk.small, small[blk.term] && !demote);
            // Nothing is built with the structure; the lists are those of a plain sort.
            assert!(blk.cells.get().is_none());
            if blk.small {
                continue;
            }
            let mut perm: Vec<u32> = (0..ncells as u32).collect();
            perm.sort_by_key(|&c| (cc[c as usize * bt.len() + b], c));
            let mut off = vec![0u32; blk.g + 1];
            for c in 0..ncells {
                off[cc[c * bt.len() + b] as usize + 1] += 1;
            }
            for k in 0..blk.g {
                off[k + 1] += off[k];
            }
            let lc = with_pool(2, |pool| st.level_cells(b, pool).unwrap().clone()).unwrap();
            assert_eq!(lc.perm, perm);
            assert_eq!(lc.off, off);
        }
    }

    fn codes(n: usize, g: usize, rng: &mut SplitMix64) -> Vec<u32> {
        (0..n).map(|_| (rng.next_u64() % g as u64) as u32).collect()
    }

    /// Rows reordered by their code tuples (data sorted by FE1, then the other terms).
    fn sorted(terms: &[Term]) -> Vec<Term> {
        let n = terms[0].codes.len();
        let mut idx: Vec<usize> = (0..n).collect();
        idx.sort_by_key(|&o| terms.iter().map(|t| t.codes[o]).collect::<Vec<_>>());
        terms.iter().map(|t| term(idx.iter().map(|&o| t.codes[o]).collect(), t.g)).collect()
    }

    /// Splitting gives every row a cell with the codes of the cell it came from.
    #[test]
    fn split_cells_expands_every_cell() {
        let n = 40_000usize;
        let mut rng = SplitMix64::new(5);
        for levels in [&[30usize][..], &[6, 50], &[40, 90], &[3, 20, 40]] {
            let mut terms = vec![term((0..n).map(|i| (i / 9) as u32).collect(), n.div_ceil(9))];
            for &g in levels {
                terms.push(term((0..n).map(|i| if i < g { i as u32 } else { (rng.next_u64() % g as u64) as u32 }).collect(), g));
            }
            for threads in [1usize, 4] {
                with_pool(threads, |pool| {
                    let whole = build(&terms, n, 12, pool).unwrap();
                    let mut st = build(&terms, n, 12, pool).unwrap();
                    let first = whole.cell_obs_off.clone().expect("rows share cells");
                    st.split_cells(pool).unwrap();
                    let nb = whole.nb;
                    assert!(st.cell_obs_off.is_none() && st.ncells == n && whole.ncells < n);
                    assert_eq!(st.pi(), whole.pi());
                    for c in 0..whole.ncells {
                        for row in first[c] as usize..first[c + 1] as usize {
                            assert_eq!(st.cell_codes()[row * nb..(row + 1) * nb], whole.cell_codes()[c * nb..(c + 1) * nb]);
                        }
                    }
                    for s in 0..st.g1 {
                        let cells = whole.cells_of(s);
                        assert_eq!(st.cells_of(s), first[cells.start] as usize..first[cells.end] as usize);
                    }
                    assert_eq!((st.parts[0], *st.parts.last().unwrap() as usize), (0, st.g1));
                    // A second call has nothing left to split.
                    let codes = st.cell_codes().to_vec();
                    st.split_cells(pool).unwrap();
                    assert_eq!(st.cell_codes(), codes);
                })
                .unwrap();
            }
        }
    }

    #[test]
    fn build_matches_reference() {
        let mut rng = SplitMix64::new(7);
        let mut cases: Vec<(Vec<Term>, Vec<usize>)> = Vec::new();
        // Unsorted with distinct cells, and with repeated cells.
        let n = 6000;
        let a = vec![term(codes(n, 600, &mut rng), 600), term(codes(n, 20, &mut rng), 20), term(codes(n, 150, &mut rng), 150)];
        let b = vec![term(codes(n, 9, &mut rng), 9), term(codes(n, 40, &mut rng), 40), term(codes(n, 3, &mut rng), 3), term(codes(n, 2, &mut rng), 2)];
        cases.push((sorted(&a), vec![4096, 50, 0]));
        cases.push((a, vec![4096, 50, 0]));
        cases.push((sorted(&b), vec![4096, 3, 0]));
        cases.push((b, vec![4096, 3, 0]));
        // Dense small work above the limit (blocks demoted), a single term, no term.
        cases.push((vec![term(codes(n, 2, &mut rng), 2), term(codes(n, 1500, &mut rng), 1500)], vec![4096]));
        cases.push((vec![term(codes(n, 700, &mut rng), 700)], vec![4096]));
        cases.push((Vec::new(), vec![4096]));
        // 33-96 bit keys with two and three blocks, and five blocks (generic pass).
        let n = 6000;
        let wide_g = |rng: &mut SplitMix64, k: u32| term(codes(n, 6, rng).iter().map(|&c| c << 14).collect(), 1 << k);
        let k2 = vec![term(codes(n, 900, &mut rng), 1 << 20), wide_g(&mut rng, 17), wide_g(&mut rng, 17)];
        let k3 = vec![term(codes(n, 900, &mut rng), 1 << 20), term(codes(n, 3, &mut rng), 3), wide_g(&mut rng, 17), wide_g(&mut rng, 18)];
        cases.push((sorted(&k2), vec![0]));
        cases.push((k2, vec![0]));
        cases.push((k3, vec![4096, 3, 0]));
        let five: Vec<Term> = [400, 3, 4, 5, 6, 2].iter().map(|&g| term(codes(n, g, &mut rng), g)).collect();
        cases.push((sorted(&five), vec![4096, 7, 0]));
        cases.push((five, vec![4096, 7, 0]));
        // Codes wider than 96 bits (comparator path; FE1 is the first wide term).
        let mut wide = vec![term(codes(3000, 3000, &mut rng), 3000)];
        for _ in 0..6 {
            wide.push(term(codes(3000, 4, &mut rng).iter().map(|&c| c << 18).collect(), 1 << 20));
        }
        cases.push((wide, vec![0]));
        // Several parallel groups and counting-sort parts.
        let n = 200_000;
        let big = vec![term(codes(n, 20_000, &mut rng), 20_000), term(codes(n, 10, &mut rng), 10), term(codes(n, 5000, &mut rng), 5000)];
        cases.push((sorted(&big), vec![4096]));
        cases.push((big, vec![4096]));
        for (terms, limits) in &cases {
            let n = terms.first().map_or(500, |t| t.codes.len());
            for &limit in limits {
                for threads in [1, 3, 8] {
                    let st = with_pool(threads, |pool| build(terms, n, limit, pool).unwrap()).unwrap();
                    check(terms, n, limit, &st);
                }
            }
        }
    }

    #[test]
    fn scatter_is_a_stable_counting_sort() {
        let mut rng = SplitMix64::new(11);
        let n = 300_000;
        // Few levels (per-part histograms), and many levels (buckets) at various thread counts.
        let mut inputs = vec![(codes(n, 7, &mut rng), 7), (codes(n, 500, &mut rng), 500), (codes(n, 50_000, &mut rng), 50_000)];
        inputs.push((codes(n, 290_000, &mut rng), 300_000));
        let mut s = codes(n, 1000, &mut rng);
        s.sort_unstable();
        inputs.push((s, 1200));
        inputs.push((Vec::new(), 4));
        for (c, g) in &inputs {
            let mut ids: Vec<u32> = (0..c.len() as u32).collect();
            ids.sort_by_key(|&i| c[i as usize]);
            let mut off = vec![0u32; g + 1];
            for &k in c {
                off[k as usize + 1] += 1;
            }
            for k in 0..*g {
                off[k + 1] += off[k];
            }
            for threads in [1, 4, 16] {
                let got = with_pool(threads, |pool| scatter_by_code(c, *g, pool).unwrap()).unwrap();
                assert_eq!(got, (off.clone(), ids.clone()));
            }
        }
    }

    /// Three comparable terms with dense coupling: the eliminated term minimizes
    /// E = sum_o sum_s d_{s,o}^2 (brute force), here not the default (first of the largest).
    #[test]
    fn elimination_minimizes_assembly_work() {
        let n = 4000usize;
        let x: Vec<u32> = (0..n).map(|i| (i / 40) as u32).collect();
        let y: Vec<u32> = (0..n).map(|i| (i % 100) as u32).collect();
        let z: Vec<u32> = (0..n).map(|i| ((i * 7) % 80) as u32).collect();
        let terms = vec![term(x, 100), term(y, 100), term(z, 80)];
        let e = |f: usize| -> u64 {
            (0..3)
                .filter(|&o| o != f)
                .map(|o| {
                    let mut sets = vec![std::collections::BTreeSet::new(); terms[f].g];
                    for i in 0..n {
                        sets[terms[f].codes[i] as usize].insert(terms[o].codes[i]);
                    }
                    sets.iter().map(|s| (s.len() * s.len()) as u64).sum::<u64>()
                })
                .sum()
        };
        let best = (0..3).min_by_key(|&f| e(f)).unwrap();
        assert_ne!(Some(best), fe1_index(&terms));
        for threads in [1, 4] {
            let got = with_pool(threads, |pool| elimination_index(&terms, pool)).unwrap().unwrap();
            assert_eq!(got, Some(best));
            let st = with_pool(threads, |pool| build(&terms, n, 0, pool)).unwrap().unwrap();
            check(&terms, n, 0, &st);
        }
    }

    #[test]
    fn seg_c1_kind_exact_and_deterministic() {
        let mut fe1 = Vec::new();
        let mut b0 = Vec::new();
        let mut b1 = Vec::new();
        // Segment 0: single cell -> SAME
        fe1.push(0);
        b0.push(0);
        b1.push(5);
        // Segment 1: two cells sharing c1 -> SAME
        for i in 0..2u32 {
            fe1.push(1);
            b0.push(i);
            b1.push(7);
        }
        // Segment 2: 20 distinct cells including c1=0 and c1=64 (verifying zero mod-64 alias) -> DISTINCT
        for i in 0..20u32 {
            fe1.push(2);
            b0.push(i);
            b1.push(if i == 19 { 64 } else { i });
        }
        // Segment 3: 3 cells with duplicate -> MIXED
        for (i, c1) in [1u32, 2, 1].into_iter().enumerate() {
            fe1.push(3);
            b0.push(i as u32);
            b1.push(c1);
        }
        // Segment 4: 40 cells (> 32 threshold) with distinct vs duplicate -> DISTINCT / MIXED
        for i in 0..40u32 {
            fe1.push(4);
            b0.push(i);
            b1.push(i * 3);
        }
        for i in 0..40u32 {
            fe1.push(5);
            b0.push(i);
            b1.push(if i == 39 { 0 } else { i });
        }
        // Segment 6: 40 cells with c1 in {0, 64} + unique others -> DISTINCT
        for i in 0..40u32 {
            fe1.push(6);
            b0.push(i);
            b1.push(if i == 0 { 0 } else if i == 1 { 64 } else { i + 100 });
        }
        // Segment 7: all 40 share one c1 -> SAME
        for i in 0..40u32 {
            fe1.push(7);
            b0.push(i);
            b1.push(12);
        }
        // Add singleton segments 8..3008 sharing b1=0 so E(fe1) << E(b0) < E(b1) and fe1 stays index 0.
        for s in 8..3008u32 {
            fe1.push(s);
            b0.push(s % 40);
            b1.push(0);
        }
        let n = fe1.len();
        let terms = vec![term(fe1, 3008), term(b0, 40), term(b1, 200)];
        let expected_head = [
            SEG_C1_DISTINCT,
            SEG_C1_SAME,
            SEG_C1_DISTINCT,
            SEG_C1_MIXED,
            SEG_C1_DISTINCT,
            SEG_C1_MIXED,
            SEG_C1_DISTINCT,
            SEG_C1_SAME,
        ];
        let mut prev: Option<Vec<u8>> = None;
        for threads in [1, 4] {
            let (fe1_idx, b1_g, got) = with_pool(threads, |pool| {
                let st = build(&terms, n, 0, pool).unwrap();
                let kind = st.force_seg_c1_kind(pool).unwrap().to_vec();
                // Independent brute-force check on every segment of `st`.
                for s in 0..st.g1 {
                    let cells = st.cells_of(s);
                    let nc = cells.len();
                    let want = if nc <= 1 {
                        SEG_C1_DISTINCT
                    } else {
                        let first = st.codes(cells.start)[1];
                        if (cells.start + 1..cells.end).all(|c| st.codes(c)[1] == first) {
                            SEG_C1_SAME
                        } else {
                            let mut set = std::collections::HashSet::with_capacity(nc);
                            if (cells.start..cells.end).all(|c| set.insert(st.codes(c)[1])) {
                                SEG_C1_DISTINCT
                            } else {
                                SEG_C1_MIXED
                            }
                        }
                    };
                    assert_eq!(kind[s], want, "segment {s}");
                }
                (st.fe1, st.blocks[1].g, kind)
            })
            .unwrap();
            assert_eq!(fe1_idx, Some(0));
            assert_eq!(b1_g, 200);
            assert_eq!(&got[..8], &expected_head, "threads={threads}");
            assert!(got[8..].iter().all(|&k| k == SEG_C1_DISTINCT));
            if let Some(p) = &prev {
                assert_eq!(p, &got);
            }
            prev = Some(got);
        }

        // Large g2 (> SEEN_LIMIT) fallback path (>32 cells per segment).
        // Add 4000 singleton fe1 levels on b1=1_200_000 so E(fe1) << E(b0) < E(b1) and st.blocks[1].g > SEEN_LIMIT.
        let mut big_fe1: Vec<u32> = (0..80).map(|i| (i / 40) as u32).collect();
        let mut big_b0: Vec<u32> = (0..80).map(|i| (i % 40) as u32).collect();
        let mut big_b1: Vec<u32> = (0..80)
            .map(|i| {
                if i < 40 {
                    (i as u32) * 30_000
                } else if i == 79 {
                    0
                } else {
                    ((i - 40) as u32) * 30_000
                }
            })
            .collect();
        for s in 2..4002u32 {
            big_fe1.push(s);
            big_b0.push(s % 40);
            big_b1.push(1_200_000);
        }
        let n_big = big_fe1.len();
        let big_terms = vec![term(big_fe1, 1_200_010), term(big_b0, 40), term(big_b1, 1_200_005)];
        let (big_fe1_idx, big_b1_g, big_got) = with_pool(2, |pool| {
            let st = build(&big_terms, n_big, 0, pool).unwrap();
            (st.fe1, st.blocks[1].g, st.force_seg_c1_kind(pool).unwrap().to_vec())
        })
        .unwrap();
        assert_eq!(big_fe1_idx, Some(0));
        assert_eq!(big_b1_g, 1_200_005);
        assert_eq!(&big_got[..2], &[SEG_C1_DISTINCT, SEG_C1_MIXED]);
    }

    #[test]
    fn lazy_pi_avoids_alloc_until_called_and_falls_back_on_unsorted_seg() {
        let mut fe1 = Vec::new();
        let mut fe2 = Vec::new();
        for s in 0..200u32 {
            for b in 0..4u32 {
                fe1.push(s);
                fe2.push(b);
            }
        }
        let n = fe1.len();
        let sorted_terms = vec![term(fe1.clone(), 200), term(fe2.clone(), 10)];
        with_pool(4, |pool| {
            let st = build_with_large_cap_sorted(&sorted_terms, Some(&[true, false]), n, 0, 0, pool).unwrap();
            assert!(st.pi_is_identity);
            assert!(!st.pi_cache_initialized(), "pi cache must remain uninitialized after build");
            let want: Vec<u32> = (0..n as u32).collect();
            assert_eq!(st.pi(), want.as_slice());
            assert!(st.pi_cache_initialized(), "pi cache initializes on first pi() read");

            // Break order inside a segment so `SegPass` falls back to explicit per-group permutation.
            let mut fe2_unsorted = fe2.clone();
            fe2_unsorted.swap(1, 3);
            let unsorted_terms = vec![term(fe1.clone(), 200), term(fe2_unsorted, 10)];
            let st_u = build_with_large_cap_sorted(&unsorted_terms, Some(&[true, false]), n, 0, 0, pool).unwrap();
            assert!(!st_u.pi_is_identity);
            assert!(!st_u.pi_cache_initialized());
            check(&unsorted_terms, n, 0, &st_u);
        })
        .unwrap();
    }

    #[test]
    fn all_id10_and_distinct_flags_track_exact_panel_invariants() {
        let g1 = 400usize;
        let g0 = 10usize;
        let g2 = 80usize;
        let mut fe1 = Vec::with_capacity(g1 * 10);
        let mut b0 = Vec::with_capacity(g1 * 10);
        let mut b1 = Vec::with_capacity(g1 * 10);
        for s in 0..g1 as u32 {
            for j in 0..10u32 {
                fe1.push(s);
                b0.push(j);
                b1.push((s * 7 + j * 13) % g2 as u32);
            }
        }
        let n = fe1.len();
        with_pool(4, |pool| {
            // Exact id10 + all-distinct c1 panel (`g1 >> g2` ensures `fe1 = 0` is eliminated).
            let terms = vec![term(fe1.clone(), g1), term(b0.clone(), g0), term(b1.clone(), g2)];
            let st = build_with_large_cap_sorted(&terms, Some(&[true, false, false]), n, 64, 0, pool).unwrap();
            assert_eq!(st.fe1, Some(0));
            assert!(st.force_packed_nb2(pool).is_some());
            assert!(st.force_seg_c1_kind(pool).is_some());
            assert!(st.all_id10_nb2());
            assert!(st.all_c1_distinct());

            // Duplicate c1 in one segment flips all_c1_distinct to false while keeping all_id10_nb2 true.
            let mut b1_dup = b1.clone();
            b1_dup[15] = b1_dup[14];
            let terms_dup = vec![term(fe1.clone(), g1), term(b0.clone(), g0), term(b1_dup, g2)];
            let st_dup = build_with_large_cap_sorted(&terms_dup, Some(&[true, false, false]), n, 64, 0, pool).unwrap();
            assert!(st_dup.force_packed_nb2(pool).is_some());
            assert!(st_dup.force_seg_c1_kind(pool).is_some());
            assert!(st_dup.all_id10_nb2());
            assert!(!st_dup.all_c1_distinct());

            // Drop one row so one segment has len == 9 -> all_id10_nb2 must be false.
            let terms_short = vec![
                term(fe1[..n - 1].to_vec(), g1),
                term(b0[..n - 1].to_vec(), g0),
                term(b1[..n - 1].to_vec(), g2),
            ];
            let st_short = build_with_large_cap_sorted(&terms_short, Some(&[true, false, false]), n - 1, 64, 0, pool).unwrap();
            assert!(st_short.force_packed_nb2(pool).is_some());
            assert!(!st_short.all_id10_nb2());

            // Permute c0 in one segment (skip 0, duplicate nothing by using g0 = 11 with c0 = 1..=10) -> all_id10_nb2 must be false.
            let mut b0_shift = b0.clone();
            for j in 0..10 {
                b0_shift[j] = (j + 1) as u32;
            }
            let terms_shift = vec![term(fe1.clone(), g1), term(b0_shift, g0 + 1), term(b1.clone(), g2)];
            let st_shift = build_with_large_cap_sorted(&terms_shift, Some(&[true, false, false]), n, 64, 0, pool).unwrap();
            assert!(st_shift.force_packed_nb2(pool).is_some());
            assert!(!st_shift.all_id10_nb2());
            assert!(st_shift.force_c1_id10_u16(pool).is_none());

            // Verify `force_c1_id10_u16` matches `(pk >> 8) as u16` exactly on `all_id10_nb2` panel.
            let (pk_ref, sh_ref) = st.force_packed_nb2(pool).unwrap();
            assert_eq!(sh_ref, 8);
            let c1_u16 = st.force_c1_id10_u16(pool).expect("id10 panel with g2<=65536 must build c1_u16");
            assert_eq!(c1_u16.len(), pk_ref.len());
            for (i, (&got, &p)) in c1_u16.iter().zip(pk_ref.iter()).enumerate() {
                assert_eq!(got as u32, p >> 8, "c1_u16 mismatch at {i}");
            }
        })
        .unwrap();
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn p146_extract_c1_u16_avx2_edge_values() {
        if !crate::par::has_avx2_fma() {
            return;
        }
        let edge_c1 = [0u32, 1, 255, 256, 32_767, 32_768, 43_477, 65_534, 65_535];
        for &len in &[0usize, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 131] {
            let src: Vec<u32> = (0..len)
                .map(|i| (edge_c1[i % edge_c1.len()] << 8) | ((i % 10) as u32))
                .collect();
            let mut dst = vec![MaybeUninit::<u16>::uninit(); len];
            // SAFETY: AVX2 checked above and `src.len() == dst.len()`.
            unsafe { extract_c1_u16_from_pk_avx2(&src, &mut dst) };
            // SAFETY: all `len` slots written.
            let got = unsafe { assume_init(dst) };
            for i in 0..len {
                assert_eq!(got[i] as u32, src[i] >> 8, "len={len} idx={i}");
            }
        }
    }
}
