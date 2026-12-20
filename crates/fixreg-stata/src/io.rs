//! Stata data transfer: observation lists, numeric and string reads, result stores (plan sec. 4.3).
//!
//! Numeric reads are split into contiguous row ranges read concurrently (gated by
//! `tests/stata/stress_io.do`; results are identical to a serial read). Output buffers are
//! allocated uninitialized and first touched by the reader threads, so page faults and writes
//! are parallel too.

use std::mem::MaybeUninit;
use std::ops::Range;

use fixreg_core::{Ctx, EstResult, Family, RfError, Session, Vce, par};
use rayon::prelude::*;

use crate::args::RowRead;
use crate::spi;
use crate::store::Stored;

/// Stata 1-based observation indices of a sample: either a contiguous range (avoiding an explicit
/// `i32` array on full-sample runs) or an explicit vector.
pub enum ObsList {
    Range { start: i32, len: usize },
    Vec(Vec<i32>),
}

impl ObsList {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            ObsList::Range { len, .. } => *len,
            ObsList::Vec(v) => v.len(),
        }
    }

    #[inline]
    pub fn get(&self, i: usize) -> i32 {
        match self {
            ObsList::Range { start, .. } => *start + i as i32,
            ObsList::Vec(v) => v[i],
        }
    }

    pub fn to_vec(&self) -> Vec<i32> {
        match self {
            ObsList::Range { start, len } => (0..*len).map(|i| *start + i as i32).collect(),
            ObsList::Vec(v) => v.clone(),
        }
    }
}

/// Rows per C read call inside a reader thread (keeps the observation buffer in cache).
const READ_BLOCK: usize = 16_384;

/// Minimum rows per reader thread: below this, spawning costs more than it saves.
const ROWS_PER_THREAD: usize = 65_536;

/// Observations in the `in` range that satisfy the call's `if` (ascending, 1-based).
pub fn sample_obs() -> Vec<i32> {
    let (in1, in2) = spi::in_range();
    (in1.max(1)..=in2).filter(|&o| spi::ifobs(o)).collect()
}

fn reader_threads(rows: usize, threads: usize, parallel: bool) -> usize {
    if !parallel {
        return 1;
    }
    fixreg_core::par::resolve_threads(threads).min(rows.div_ceil(ROWS_PER_THREAD)).max(1)
}

/// Reads `vars` for `n` rows into a row-major block (`n x vars.len()`, NaN for missing) and
/// counts the missing values. `obs_of(a..b, buf)` appends the Stata observations of rows a..b.
fn read_rows_by_impl<F>(
    vars: &[i32],
    n: usize,
    threads: usize,
    parallel: bool,
    pool_opt: Option<&par::Pool>,
    obs_of: F,
) -> Result<(Vec<f64>, u64), RfError>
where
    F: Fn(Range<usize>, &mut Vec<i32>) + Sync,
{
    let r = vars.len();
    let len = n.checked_mul(r).ok_or(RfError::OutOfMemory)?;
    if len == 0 {
        return Ok((Vec::new(), 0));
    }
    let mut out = par::take_f64_uninit(len)?;
    let read_range = |start: usize, block: &mut [MaybeUninit<f64>]| -> Result<u64, RfError> {
        let mut buf = Vec::with_capacity(READ_BLOCK.min(block.len() / r));
        let mut miss = 0;
        let mut a = start;
        for chunk in block.chunks_mut(READ_BLOCK * r) {
            let b = a + chunk.len() / r;
            buf.clear();
            obs_of(a..b, &mut buf);
            miss += spi::read_rows(vars, &buf, chunk)?;
            a = b;
        }
        Ok(miss)
    };
    let t = reader_threads(n, threads, parallel);
    let spare = &mut out[..len];
    let run_par = |pool: &par::Pool, dst: &mut [MaybeUninit<f64>]| -> Result<u64, RfError> {
        let t_eff = t.min(pool.threads().max(1));
        if t_eff == 1 {
            read_range(0, dst)
        } else {
            let per = n.div_ceil(t_eff);
            pool.install(|| {
                dst.par_chunks_mut(per * r)
                    .enumerate()
                    .map(|(i, block)| read_range(i * per, block))
                    .try_reduce(|| 0u64, |a, b| Ok(a + b))
            })
        }
    };
    let miss = if t == 1 {
        read_range(0, spare)?
    } else if let Some(pool) = pool_opt {
        run_par(pool, spare)?
    } else {
        par::with_pool(t, |pool| run_par(pool, spare))??
    };
    // SAFETY: every read call wrote its whole chunk, and the chunks cover all `len` elements.
    Ok((unsafe { par::assume_init(out) }, miss))
}

fn read_rows_by<F>(vars: &[i32], n: usize, threads: usize, parallel: bool, obs_of: F) -> Result<(Vec<f64>, u64), RfError>
where
    F: Fn(Range<usize>, &mut Vec<i32>) + Sync,
{
    read_rows_by_impl(vars, n, threads, parallel, None, obs_of)
}

/// Reads `vars` at `obs` into a row-major block (`obs.len() x vars.len()`, NaN for missing).
pub fn read_rows(vars: &[i32], obs: &[i32], threads: usize, parallel: bool) -> Result<Vec<f64>, RfError> {
    Ok(read_rows_by(vars, obs.len(), threads, parallel, |rows, buf| buf.extend_from_slice(&obs[rows]))?.0)
}

/// One numeric column at `obs`.
pub fn read_col(var: i32, obs: &[i32], threads: usize, parallel: bool) -> Result<Vec<f64>, RfError> {
    read_rows(&[var], obs, threads, parallel)
}

/// Largest `in` range read in a single pass by one thread: the outputs are sized for the whole
/// range (only the pages actually written are touched), which skips the count pass.
const SINGLE_PASS_MAX: usize = 1 << 24;

/// Sample of a `prepare` call (see [`read_sample`]).
pub struct Sample {
    /// Stata observation of each row (ascending).
    pub obs: ObsList,
    /// One column per column variable.
    pub cols: Vec<Vec<f64>>,
    /// The block variables, row-major: row k holds their `width` values at `obs[k]`.
    pub block: Vec<f64>,
    pub width: usize,
}

/// Sample of a `prepare` call: the observations of the `in` range whose `touse` is not 0
/// (ascending; `touse` 0: every observation, without reading touse) with the numeric
/// `col_vars` at those observations as columns and the numeric `block_vars` as a row-major
/// block (NaN for missing), and the number of missing values read. `if` is not evaluated:
/// callers fold it into touse (protocol).
///
/// One reader thread scans the range once into outputs sized for the whole range. Several
/// make two parallel passes over contiguous observation ranges inside `pool`: the first counts
/// each range's sample, the second writes every range straight into its slice of the outputs.
pub fn read_sample_in_pool(
    touse: i32,
    col_vars: &[i32],
    block_vars: &[i32],
    threads: usize,
    parallel: bool,
    pool: &par::Pool,
) -> Result<(Sample, u64), RfError> {
    let w = block_vars.len();
    let (in1, in2) = spi::in_range();
    let o1 = in1.max(1);
    let total = usize::try_from(i64::from(in2) - i64::from(o1) + 1).unwrap_or(0);
    let t = reader_threads(total, threads, parallel).min(pool.threads().max(1));
    if t == 1 && total <= SINGLE_PASS_MAX {
        let mut cols: Vec<Vec<MaybeUninit<f64>>> = col_vars.iter().map(|_| par::take_f64_uninit(total)).collect::<Result<_, _>>()?;
        let mut block = par::take_f64_uninit(total.checked_mul(w).ok_or(RfError::OutOfMemory)?)?;
        let mut obs_buf = if touse == 0 { None } else { Some(par::take_i32_uninit(total)?) };
        let (n, miss) = {
            let mut dst: Vec<_> = cols.iter_mut().map(|c| &mut c[..total]).collect();
            spi::read_sample(touse, col_vars, block_vars, o1, in2, obs_buf.as_deref_mut(), &mut dst, &mut block[..total * w])?
        };
        // SAFETY: the scan wrote the first `n` positions of every column and `n` block rows.
        let mut cols: Vec<Vec<f64>> = cols
            .into_iter()
            .map(|c| unsafe {
                let mut v = par::assume_init(c);
                v.truncate(n);
                v
            })
            .collect();
        let mut block = unsafe {
            let mut v = par::assume_init(block);
            v.truncate(n * w);
            v
        };
        let obs = match obs_buf {
            None => ObsList::Range { start: o1, len: n },
            Some(ob) => {
                let mut v = unsafe { par::assume_init(ob) };
                v.truncate(n);
                if n < total / 2 {
                    v.shrink_to_fit();
                }
                ObsList::Vec(v)
            }
        };
        if n < total / 2 {
            cols.iter_mut().for_each(Vec::shrink_to_fit);
            block.shrink_to_fit();
        }
        return Ok((Sample { obs, cols, block, width: w }, miss));
    }

    let per = total.div_ceil(t);
    // Inclusive observation range of part i (empty when first > last).
    let range = |i: usize| (o1 + (i * per).min(total) as i32, o1 + (((i + 1) * per).min(total)) as i32 - 1);

    let counts: Vec<usize> = if touse == 0 {
        (0..t)
            .map(|i| {
                let (a, b) = range(i);
                (b - a + 1).max(0) as usize
            })
            .collect()
    } else if t == 1 {
        vec![spi::count_sample(touse, range(0).0, range(0).1)?]
    } else {
        pool.install(|| {
            (0..t)
                .into_par_iter()
                .map(|i| {
                    let (a, b) = range(i);
                    spi::count_sample(touse, a, b)
                })
                .collect::<Result<Vec<_>, RfError>>()
        })?
    };

    let n: usize = counts.iter().sum();
    let mut obs_buf = if touse == 0 { None } else { Some(par::take_i32_uninit(n)?) };
    let mut cols: Vec<Vec<MaybeUninit<f64>>> = col_vars.iter().map(|_| par::take_f64_uninit(n)).collect::<Result<_, _>>()?;
    let mut block = par::take_f64_uninit(n.checked_mul(w).ok_or(RfError::OutOfMemory)?)?;
    let miss;
    {
        let mut obs_dst = obs_buf
            .as_deref_mut()
            .map(|ob| split_sizes(&mut ob[..n], &counts).into_iter());
        let mut col_dst: Vec<_> =
            cols.iter_mut().map(|c| split_sizes(&mut c[..n], &counts).into_iter()).collect();
        let block_sizes: Vec<usize> = counts.iter().map(|&c| c * w).collect();
        let mut block_dst = split_sizes(&mut block[..n * w], &block_sizes).into_iter();
        let mut parts: Vec<_> = (0..t)
            .map(|i| {
                let dst_obs = obs_dst.as_mut().map(|it| it.next().expect("one slice per part"));
                let dst_cols: Vec<_> = col_dst.iter_mut().map(|c| c.next().expect("one slice per part")).collect();
                let dst_block = block_dst.next().expect("one slice per part");
                (range(i), counts[i], dst_obs, dst_cols, dst_block)
            })
            .collect();
        // Every part must find exactly the sample it counted.
        let read_part = |(a, b): (i32, i32),
                         want: usize,
                         dst_obs: Option<&mut [MaybeUninit<i32>]>,
                         mut dst_cols: Vec<&mut [MaybeUninit<f64>]>,
                         dst_block: &mut [MaybeUninit<f64>]| {
            match spi::read_sample(touse, col_vars, block_vars, a, b, dst_obs, &mut dst_cols, dst_block)? {
                (c, miss) if c == want => Ok(miss),
                _ => Err(RfError::Internal("the estimation sample changed while it was read".into())),
            }
        };
        miss = if t == 1 {
            let (r, want, dst_obs, dst_cols, dst_block) = parts.pop().expect("t == 1 has one part");
            read_part(r, want, dst_obs, dst_cols, dst_block)?
        } else {
            pool.install(|| {
                parts
                    .into_par_iter()
                    .map(|(r, want, dst_obs, dst_cols, dst_block)| read_part(r, want, dst_obs, dst_cols, dst_block))
                    .try_reduce(|| 0u64, |a, b| Ok(a + b))
            })?
        };
    }
    // SAFETY: every part filled its whole slices, and the slices cover all `n` positions.
    let cols = cols.into_iter().map(|c| unsafe { par::assume_init(c) }).collect();
    let block = unsafe { par::assume_init(block) };
    let obs = match obs_buf {
        None => ObsList::Range { start: o1, len: n },
        Some(ob) => ObsList::Vec(unsafe { par::assume_init(ob) }),
    };
    Ok((Sample { obs, cols, block, width: w }, miss))
}

/// Fused numeric prepare scan result (`factors` already pre-encoded when fast paths matched).
pub struct FusedSample {
    pub obs: ObsList,
    pub factors: Vec<fixreg_core::PreencodedFactor>,
    pub extra_cols: Vec<Vec<f64>>,
    pub block: Vec<f64>,
    pub width: usize,
    pub y_flags: Option<Vec<u8>>,
    pub any_neg_y: bool,
    pub all_sums4: Option<[f64; 4]>,
}

#[allow(clippy::too_many_arguments)]
pub fn read_sample_fused_in_pool(
    touse: i32,
    fac_vars: &[i32],
    extra_vars: &[i32],
    block_vars: &[i32],
    family: fixreg_core::Family,
    sep_fe: bool,
    weight_kind: fixreg_core::WeightKind,
    drop_singletons: bool,
    threads: usize,
    parallel: bool,
    io_pool: &par::Pool,
    pool: &par::Pool,
) -> Result<Option<FusedSample>, RfError> {
    let nfac = fac_vars.len();
    let nextra = extra_vars.len();
    let w = block_vars.len();
    let (in1, in2) = spi::in_range();
    let o1 = in1.max(1);
    let total = usize::try_from(i64::from(in2) - i64::from(o1) + 1).unwrap_or(0);
    if nfac == 0 || nfac > 16 || nextra > 16 || w > 32 || total < 1024 {
        return Ok(None);
    }
    let mut fac_modes = vec![0i32; nfac];
    let mut fac_bases = vec![0.0f64; nfac];
    let mut fac_caps = vec![0u32; nfac];
    if !spi::probe_sample_factors(touse, fac_vars, o1, in2, &mut fac_modes, &mut fac_bases, &mut fac_caps)? {
        return Ok(None);
    }

    let sep_mode: i32 = if !sep_fe || weight_kind == fixreg_core::WeightKind::Fweight || family == fixreg_core::Family::Gaussian {
        0
    } else if family == fixreg_core::Family::Poisson {
        1
    } else {
        2
    };
    let write_y_flags = family != fixreg_core::Family::Gaussian && weight_kind != fixreg_core::WeightKind::Fweight && w > 0;
    let t_raw = reader_threads(total, threads, parallel).min(io_pool.threads().max(1));
    let align_sums4 = touse == 0 && sep_mode == 1 && w == 2;
    let per = if align_sums4 {
        total.div_ceil(t_raw).div_ceil(spi::FUSED_SUMS4_BLK) * spi::FUSED_SUMS4_BLK
    } else {
        total.div_ceil(t_raw)
    };
    let t = if align_sums4 { total.div_ceil(per).max(1) } else { t_raw };
    let range = |i: usize| (o1 + (i * per).min(total) as i32, o1 + (((i + 1) * per).min(total)) as i32 - 1);

    let counts: Vec<usize> = if touse == 0 {
        (0..t)
            .map(|i| {
                let (a, b) = range(i);
                (b - a + 1).max(0) as usize
            })
            .collect()
    } else if t == 1 {
        vec![spi::count_sample(touse, o1, in2)?]
    } else {
        io_pool.install(|| {
            (0..t)
                .into_par_iter()
                .map(|i| {
                    let (a, b) = range(i);
                    spi::count_sample(touse, a, b)
                })
                .collect::<Result<Vec<_>, RfError>>()
        })?
    };

    let n: usize = counts.iter().sum();
    if n < 2 {
        return Ok(None);
    }

    let mut obs_buf = if touse == 0 { None } else { Some(par::take_i32_uninit(n)?) };
    let mut fac_u32_bufs: Vec<Option<Vec<MaybeUninit<u32>>>> = fac_modes
        .iter()
        .map(|&m| if m != 0 { Some(par::take_u32_uninit(n)).transpose() } else { Ok(None) })
        .collect::<Result<_, RfError>>()?;
    let mut fac_f64_bufs: Vec<Option<Vec<MaybeUninit<f64>>>> = fac_modes
        .iter()
        .map(|&m| if m == 0 { Some(par::take_f64_uninit(n)).transpose() } else { Ok(None) })
        .collect::<Result<_, RfError>>()?;
    let mut extra_bufs: Vec<Vec<MaybeUninit<f64>>> = extra_vars.iter().map(|_| par::take_f64_uninit(n)).collect::<Result<_, _>>()?;
    let mut block_buf = par::take_f64_uninit(n.checked_mul(w).ok_or(RfError::OutOfMemory)?)?;
    let mut y_flags_buf = if write_y_flags { Some(par::alloc_uninit::<u8>(n)?) } else { None };

    struct ChunkStats {
        n: usize,
        dt_cnt: Vec<Option<Vec<u32>>>,
        dt_pos: Vec<Option<Vec<u32>>>,
        dt_minmax: Vec<u32>,
        sorted_stats: Vec<u64>,
    }

    let mut chunk_stats: Vec<ChunkStats> = Vec::with_capacity(t);
    let (nmiss_tot, fault_mask_tot, any_neg_y_tot, all_sums4) = {
        let mut obs_dst = obs_buf.as_deref_mut().map(|ob| split_sizes(&mut ob[..n], &counts).into_iter());
        let mut fac_u32_dst: Vec<Option<_>> = fac_u32_bufs
            .iter_mut()
            .map(|o| o.as_deref_mut().map(|v| split_sizes(&mut v[..n], &counts).into_iter()))
            .collect();
        let mut fac_f64_dst: Vec<Option<_>> = fac_f64_bufs
            .iter_mut()
            .map(|o| o.as_deref_mut().map(|v| split_sizes(&mut v[..n], &counts).into_iter()))
            .collect();
        let mut extra_dst: Vec<_> = extra_bufs.iter_mut().map(|c| split_sizes(&mut c[..n], &counts).into_iter()).collect();
        let block_sizes: Vec<usize> = counts.iter().map(|&c| c * w).collect();
        let mut block_dst = split_sizes(&mut block_buf[..n * w], &block_sizes).into_iter();
        let mut y_flags_dst = y_flags_buf.as_deref_mut().map(|yf| split_sizes(&mut yf[..n], &counts).into_iter());

        struct FusedPart<'a> {
            range: (i32, i32),
            want: usize,
            dst_obs: Option<&'a mut [MaybeUninit<i32>]>,
            dst_u32: Vec<Option<&'a mut [MaybeUninit<u32>]>>,
            dst_f64: Vec<Option<&'a mut [MaybeUninit<f64>]>>,
            dst_extra: Vec<&'a mut [MaybeUninit<f64>]>,
            dst_block: &'a mut [MaybeUninit<f64>],
            dst_yf: Option<&'a mut [MaybeUninit<u8>]>,
            dt_minmax: Vec<u32>,
            sorted_stats: Vec<u64>,
        }

        let mut parts: Vec<FusedPart<'_>> = (0..t)
            .map(|i| {
                let dst_obs = obs_dst.as_mut().map(|it| it.next().expect("one obs slice"));
                let dst_u32: Vec<Option<&mut [MaybeUninit<u32>]>> = fac_u32_dst
                    .iter_mut()
                    .map(|it| it.as_mut().map(|iter| iter.next().expect("one u32 slice")))
                    .collect();
                let dst_f64: Vec<Option<&mut [MaybeUninit<f64>]>> = fac_f64_dst
                    .iter_mut()
                    .map(|it| it.as_mut().map(|iter| iter.next().expect("one f64 slice")))
                    .collect();
                let dst_extra: Vec<&mut [MaybeUninit<f64>]> = extra_dst.iter_mut().map(|it| it.next().expect("one extra slice")).collect();
                let dst_block = block_dst.next().expect("one block slice");
                let dst_yf = y_flags_dst.as_mut().map(|it| it.next().expect("one yf slice"));
                FusedPart {
                    range: range(i),
                    want: counts[i],
                    dst_obs,
                    dst_u32,
                    dst_f64,
                    dst_extra,
                    dst_block,
                    dst_yf,
                    dt_minmax: vec![0u32; 2 * nfac],
                    sorted_stats: vec![0u64; 8 * nfac],
                }
            })
            .collect();

        let alloc_zero_u32 = |cap: usize| -> Result<Vec<u32>, RfError> {
            let mut raw = par::take_u32_uninit(cap)?;
            raw.fill(MaybeUninit::new(0));
            // SAFETY: every element in `0..cap` was initialized to `0`.
            Ok(unsafe { par::assume_init(raw) })
        };

        let scan_part = |mut p: FusedPart<'_>| -> Result<((u64, u64, bool, Option<Vec<f64>>), ChunkStats), RfError> {
            let mut dt_cnt: Vec<Option<Vec<u32>>> = Vec::with_capacity(nfac);
            let mut dt_pos: Vec<Option<Vec<u32>>> = Vec::with_capacity(nfac);
            for j in 0..nfac {
                if fac_modes[j] == 2 {
                    let cap = fac_caps[j] as usize;
                    dt_cnt.push(Some(alloc_zero_u32(cap)?));
                    dt_pos.push(if sep_mode > 0 { Some(alloc_zero_u32(cap)?) } else { None });
                } else {
                    dt_cnt.push(None);
                    dt_pos.push(None);
                }
            }
            let mut cnt_slices: Vec<Option<&mut [u32]>> = dt_cnt.iter_mut().map(|o| o.as_deref_mut()).collect();
            let mut pos_slices: Vec<Option<&mut [u32]>> = dt_pos.iter_mut().map(|o| o.as_deref_mut()).collect();
            let out = spi::read_sample_fused(
                touse,
                fac_vars,
                &fac_modes,
                &fac_bases,
                &fac_caps,
                &mut p.dst_u32,
                &mut p.dst_f64,
                extra_vars,
                &mut p.dst_extra,
                block_vars,
                p.dst_block,
                p.range.0,
                p.range.1,
                p.dst_obs,
                write_y_flags,
                sep_mode,
                drop_singletons,
                p.dst_yf,
                &mut cnt_slices,
                &mut pos_slices,
                &mut p.dt_minmax,
                &mut p.sorted_stats,
            )?;
            if out.count != p.want {
                return Err(RfError::Internal("the estimation sample changed while it was read".into()));
            }
            Ok((
                (out.nmiss, out.fault_mask, out.any_neg_y, out.sums4_blocks),
                ChunkStats {
                    n: p.want,
                    dt_cnt,
                    dt_pos,
                    dt_minmax: p.dt_minmax,
                    sorted_stats: p.sorted_stats,
                },
            ))
        };

        let results: Vec<((u64, u64, bool, Option<Vec<f64>>), ChunkStats)> = if t == 1 {
            vec![scan_part(parts.pop().expect("t == 1 has one part"))?]
        } else {
            io_pool.install(|| parts.into_par_iter().map(scan_part).collect::<Result<Vec<_>, RfError>>())?
        };
        let mut nm = 0u64;
        let mut fm = 0u64;
        let mut neg = false;
        let mut sums_ok = align_sums4;
        let mut s4 = [0.0f64; 4];
        for ((m, f, ng, cs4), st) in results {
            nm += m;
            fm |= f;
            neg |= ng;
            if sums_ok {
                if let Some(blks) = cs4 {
                    for blk in blks.chunks_exact(4) {
                        s4[0] += blk[0];
                        s4[1] += blk[1];
                        s4[2] += blk[2];
                        s4[3] += blk[3];
                    }
                } else {
                    sums_ok = false;
                }
            }
            chunk_stats.push(st);
        }
        let all_s4 = if sums_ok && s4.iter().all(|v| v.is_finite()) { Some(s4) } else { None };
        (nm, fm, neg, all_s4)
    };

    let recycle_all = |obs_b: Option<Vec<MaybeUninit<i32>>>,
                       u32_bs: Vec<Option<Vec<MaybeUninit<u32>>>>,
                       f64_bs: Vec<Option<Vec<MaybeUninit<f64>>>>,
                       ex_bs: Vec<Vec<MaybeUninit<f64>>>,
                       blk_b: Vec<MaybeUninit<f64>>,
                       ch_stats: Vec<ChunkStats>| {
        if let Some(v) = obs_b {
            drop(v);
        }
        for u in u32_bs.into_iter().flatten() {
            drop(u);
        }
        for f in f64_bs.into_iter().flatten() {
            drop(f);
        }
        for ch in ch_stats {
            for v in ch.dt_cnt.into_iter().flatten() {
                par::recycle_u32(v);
            }
            for v in ch.dt_pos.into_iter().flatten() {
                par::recycle_u32(v);
            }
        }
        drop(ex_bs);
        drop(blk_b);
    };

    if nmiss_tot > 0 || fault_mask_tot != 0 || (family == fixreg_core::Family::Poisson && any_neg_y_tot) {
        recycle_all(obs_buf, fac_u32_bufs, fac_f64_bufs, extra_bufs, block_buf, chunk_stats);
        return Ok(None);
    }

    // Verify sorted chunks stayed globally non-decreasing across chunk boundaries before consuming buffers.
    for j in 0..nfac {
        if fac_modes[j] == 1 {
            let mut prev_last: Option<u64> = None;
            for ch in &chunk_stats {
                if ch.n == 0 {
                    continue;
                }
                let fcode = ch.sorted_stats[j * 8 + 0];
                let lcode = ch.sorted_stats[j * 8 + 3];
                if let Some(p) = prev_last {
                    if fcode < p {
                        recycle_all(obs_buf, fac_u32_bufs, fac_f64_bufs, extra_bufs, block_buf, chunk_stats);
                        return Ok(None);
                    }
                }
                prev_last = Some(lcode);
            }
        }
    }

    let is_drop = |cnt: u64, pos: u64| -> bool {
        (drop_singletons && cnt == 1) || (sep_mode == 1 && pos == 0) || (sep_mode == 2 && (pos == 0 || pos == cnt))
    };

    let mut factors = Vec::with_capacity(nfac);
    for j in 0..nfac {
        match fac_modes[j] {
            0 => {
                // SAFETY: every chunk wrote all `n` values when `nmiss == 0`.
                let vals = unsafe { par::assume_init(fac_f64_bufs[j].take().expect("mode 0 buffer")) };
                let (codes, is_sorted) = fixreg_core::factor::factorize_with_sorted(&fixreg_core::FactorValues::Num(&vals), pool)?;
                par::recycle_f64(vals);
                factors.push(fixreg_core::PreencodedFactor { codes, is_sorted, pass1: None });
            }
            1 => {
                // SAFETY: every chunk wrote all `n` `u32` codes without faults.
                let mut codes = unsafe { par::assume_init(fac_u32_bufs[j].take().expect("mode 1 buffer")) };
                let mut any_drop = false;
                let mut all_dense = true;
                let mut cur: Option<(u64, u64, u64)> = None;
                for ch in &chunk_stats {
                    if ch.n == 0 {
                        continue;
                    }
                    let base = j * 8;
                    let (fcode, fcnt, fpos, lcode, lcnt, lpos, idrop, ndense) = (
                        ch.sorted_stats[base + 0],
                        ch.sorted_stats[base + 1],
                        ch.sorted_stats[base + 2],
                        ch.sorted_stats[base + 3],
                        ch.sorted_stats[base + 4],
                        ch.sorted_stats[base + 5],
                        ch.sorted_stats[base + 6] != 0,
                        ch.sorted_stats[base + 7] != 0,
                    );
                    any_drop |= idrop;
                    if ndense {
                        all_dense = false;
                    }
                    match cur {
                        None => {
                            if fcode != 0 {
                                all_dense = false;
                            }
                            if fcode < lcode {
                                any_drop |= is_drop(fcnt, fpos);
                                cur = Some((lcode, lcnt, lpos));
                            } else {
                                cur = Some((fcode, fcnt, fpos));
                            }
                        }
                        Some((cc, cn, cp)) => {
                            if fcode > cc + 1 {
                                all_dense = false;
                            }
                            if fcode == cc {
                                let merged_n = cn + fcnt;
                                let merged_p = cp + fpos;
                                if fcode < lcode {
                                    any_drop |= is_drop(merged_n, merged_p);
                                    cur = Some((lcode, lcnt, lpos));
                                } else {
                                    cur = Some((cc, merged_n, merged_p));
                                }
                            } else {
                                any_drop |= is_drop(cn, cp);
                                if fcode < lcode {
                                    any_drop |= is_drop(fcnt, fpos);
                                    cur = Some((lcode, lcnt, lpos));
                                } else {
                                    cur = Some((fcode, fcnt, fpos));
                                }
                            }
                        }
                    }
                }
                let mut last_code = 0u64;
                if let Some((lc, cn, cp)) = cur {
                    any_drop |= is_drop(cn, cp);
                    last_code = lc;
                }
                let g = if all_dense {
                    (last_code as u32) + 1
                } else {
                    fixreg_core::factor::renumber_sorted_u32_in_place(&mut codes, pool)
                };
                let pass1 = if weight_kind == fixreg_core::WeightKind::Fweight || (!drop_singletons && sep_mode == 0) {
                    None
                } else if any_drop {
                    Some(fixreg_core::Pass1State::HasDrop)
                } else {
                    Some(fixreg_core::Pass1State::Clean)
                };
                factors.push(fixreg_core::PreencodedFactor {
                    codes: fixreg_core::factor::Codes { codes, n: g },
                    is_sorted: true,
                    pass1,
                });
            }
            _ => {
                // SAFETY: every chunk wrote all `n` raw indices in `0..fac_caps[j]`.
                let mut codes = unsafe { par::assume_init(fac_u32_bufs[j].take().expect("mode 2 buffer")) };
                let (mut tot_min, mut tot_max) = (fac_caps[j] as usize, 0usize);
                for ch in &chunk_stats {
                    if ch.n == 0 {
                        continue;
                    }
                    tot_min = tot_min.min(ch.dt_minmax[2 * j] as usize);
                    tot_max = tot_max.max(ch.dt_minmax[2 * j + 1] as usize);
                }
                let span = tot_max - tot_min + 1;
                let mut tot_cnt = vec![0u32; span];
                let mut tot_pos = if sep_mode > 0 { vec![0u32; span] } else { Vec::new() };
                if span >= 8192 && pool.threads() > 1 && chunk_stats.len() >= 4 {
                    const MERGE_CHUNK: usize = 4096;
                    let chunks: Vec<&ChunkStats> = chunk_stats.iter().filter(|ch| ch.n > 0).collect();
                    pool.install(|| {
                        tot_cnt.par_chunks_mut(MERGE_CHUNK).enumerate().for_each(|(ci, dst)| {
                            let g0 = tot_min + ci * MERGE_CHUNK;
                            let g1 = g0 + dst.len();
                            for ch in &chunks {
                                let lo = (ch.dt_minmax[2 * j] as usize).max(g0);
                                let hi = (ch.dt_minmax[2 * j + 1] as usize + 1).min(g1);
                                if lo < hi {
                                    let cc = ch.dt_cnt[j].as_deref().expect("mode 2 dt_cnt");
                                    for (d, &s) in dst[lo - g0..hi - g0].iter_mut().zip(&cc[lo..hi]) {
                                        *d += s;
                                    }
                                }
                            }
                        });
                        if sep_mode > 0 {
                            tot_pos.par_chunks_mut(MERGE_CHUNK).enumerate().for_each(|(ci, dst)| {
                                let g0 = tot_min + ci * MERGE_CHUNK;
                                let g1 = g0 + dst.len();
                                for ch in &chunks {
                                    let lo = (ch.dt_minmax[2 * j] as usize).max(g0);
                                    let hi = (ch.dt_minmax[2 * j + 1] as usize + 1).min(g1);
                                    if lo < hi {
                                        let cp = ch.dt_pos[j].as_deref().expect("mode 2 dt_pos");
                                        for (d, &s) in dst[lo - g0..hi - g0].iter_mut().zip(&cp[lo..hi]) {
                                            *d += s;
                                        }
                                    }
                                }
                            });
                        }
                    });
                } else {
                    for ch in &chunk_stats {
                        if ch.n == 0 {
                            continue;
                        }
                        let lo = ch.dt_minmax[2 * j] as usize;
                        let hi = ch.dt_minmax[2 * j + 1] as usize;
                        let cc = ch.dt_cnt[j].as_deref().expect("mode 2 dt_cnt");
                        for idx in lo..=hi {
                            tot_cnt[idx - tot_min] += cc[idx];
                        }
                        if sep_mode > 0 {
                            let cp = ch.dt_pos[j].as_deref().expect("mode 2 dt_pos");
                            for idx in lo..=hi {
                                tot_pos[idx - tot_min] += cp[idx];
                            }
                        }
                    }
                }
                for ch in &mut chunk_stats {
                    if let Some(v) = ch.dt_cnt[j].take() {
                        par::recycle_u32(v);
                    }
                    if let Some(v) = ch.dt_pos[j].take() {
                        par::recycle_u32(v);
                    }
                }
                let first_nz = tot_cnt.iter().position(|&c| c > 0).expect("nonempty mode 2");
                let last_nz = tot_cnt.iter().rposition(|&c| c > 0).expect("nonempty mode 2");
                let mut present = 0u32;
                let mut map = vec![0u32; span];
                for (i, &c) in tot_cnt.iter().enumerate() {
                    if c > 0 {
                        map[i] = present;
                        present += 1;
                    }
                }
                let g = present;
                let contiguous = present as usize == last_nz - first_nz + 1;
                if contiguous {
                    let shift = (tot_min + first_nz) as u32;
                    if shift > 0 {
                        if n <= par::CHUNK || pool.threads() <= 1 {
                            for c in &mut codes {
                                *c -= shift;
                            }
                        } else {
                            pool.install(|| {
                                codes.par_chunks_mut(par::CHUNK).for_each(|cs| {
                                    for c in cs {
                                        *c -= shift;
                                    }
                                })
                            });
                        }
                    }
                } else {
                    let base = tot_min as u32;
                    if n <= par::CHUNK || pool.threads() <= 1 {
                        for c in &mut codes {
                            *c = map[(*c - base) as usize];
                        }
                    } else {
                        pool.install(|| {
                            codes.par_chunks_mut(par::CHUNK).for_each(|cs| {
                                for c in cs {
                                    *c = map[(*c - base) as usize];
                                }
                            })
                        });
                    }
                }
                let pass1 = if weight_kind == fixreg_core::WeightKind::Fweight || (!drop_singletons && sep_mode == 0) {
                    None
                } else if contiguous && first_nz == 0 && last_nz + 1 == span {
                    Some(fixreg_core::Pass1State::Counts { count: tot_cnt, pos: tot_pos })
                } else if contiguous {
                    let count = tot_cnt[first_nz..=last_nz].to_vec();
                    let pos = if sep_mode > 0 { tot_pos[first_nz..=last_nz].to_vec() } else { Vec::new() };
                    Some(fixreg_core::Pass1State::Counts { count, pos })
                } else {
                    let mut count = Vec::with_capacity(g as usize);
                    let mut pos = if sep_mode > 0 { Vec::with_capacity(g as usize) } else { Vec::new() };
                    for (i, &cnt) in tot_cnt.iter().enumerate() {
                        if cnt == 0 {
                            continue;
                        }
                        count.push(cnt);
                        if sep_mode > 0 {
                            pos.push(tot_pos[i]);
                        }
                    }
                    Some(fixreg_core::Pass1State::Counts { count, pos })
                };
                factors.push(fixreg_core::PreencodedFactor {
                    codes: fixreg_core::factor::Codes { codes, n: g },
                    is_sorted: false,
                    pass1,
                });
            }
        }
    }

    // SAFETY: every chunk wrote all `extra_cols`, `block`, `y_flags`, and `obs` positions.
    let extra_cols: Vec<Vec<f64>> = extra_bufs.into_iter().map(|c| unsafe { par::assume_init(c) }).collect();
    let block = unsafe { par::assume_init(block_buf) };
    let y_flags = y_flags_buf.map(|yf| unsafe { par::assume_init(yf) });
    let obs = match obs_buf {
        None => ObsList::Range { start: o1, len: n },
        Some(ob) => ObsList::Vec(unsafe { par::assume_init(ob) }),
    };
    Ok(Some(FusedSample {
        obs,
        factors,
        extra_cols,
        block,
        width: w,
        y_flags,
        any_neg_y: any_neg_y_tot,
        all_sums4,
    }))
}

impl Sample {
    /// Rows without a missing value (NaN) in any column or block variable.
    pub fn complete_rows(&self) -> Vec<bool> {
        let mut keep = vec![true; self.obs.len()];
        for c in &self.cols {
            for (k, v) in keep.iter_mut().zip(c) {
                *k &= !v.is_nan();
            }
        }
        if self.width > 0 {
            for (k, row) in keep.iter_mut().zip(self.block.chunks_exact(self.width)) {
                *k &= !row.iter().any(|v| v.is_nan());
            }
        }
        keep
    }

    /// Keeps the rows where `keep` is true (order preserved) and returns the observations of
    /// the other rows.
    pub fn drop_rows(&mut self, keep: &[bool]) -> Vec<i32> {
        let dropped: Vec<i32> = (0..self.obs.len()).filter(|&i| !keep[i]).map(|i| self.obs.get(i)).collect();
        if dropped.is_empty() {
            return dropped;
        }
        let obs_vec = match std::mem::replace(&mut self.obs, ObsList::Vec(Vec::new())) {
            ObsList::Range { start, len } => (0..len).filter(|&i| keep[i]).map(|i| start + i as i32).collect(),
            ObsList::Vec(mut v) => {
                retain_by(&mut v, keep);
                v
            }
        };
        self.obs = ObsList::Vec(obs_vec);
        for c in &mut self.cols {
            retain_by(c, keep);
        }
        let w = self.width;
        let mut rows = 0;
        for (i, _) in keep.iter().enumerate().filter(|(_, k)| **k) {
            self.block.copy_within(i * w..(i + 1) * w, rows * w);
            rows += 1;
        }
        self.block.truncate(rows * w);
        dropped
    }
}

/// Splits `s` into consecutive slices of the given sizes (which must sum to `s.len()`).
fn split_sizes<'a, T>(mut s: &'a mut [T], sizes: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(sizes.len());
    for &k in sizes {
        let (a, b) = std::mem::take(&mut s).split_at_mut(k);
        out.push(a);
        s = b;
    }
    out
}

/// String values of `var` at `obs` as `(bytes, offsets)` with `offsets.len() == obs.len() + 1`.
pub fn read_strings(var: i32, obs: &ObsList) -> Result<(Vec<u8>, Vec<u32>), RfError> {
    let strl = spi::is_strl(var);
    let mut bytes = Vec::new();
    let mut offsets = Vec::new();
    offsets.try_reserve_exact(obs.len() + 1).map_err(|_| RfError::OutOfMemory)?;
    offsets.push(0u32);
    let mut buf = Vec::new();
    for i in 0..obs.len() {
        spi::read_str_into(var, obs.get(i), strl, &mut bytes, &mut buf)?;
        let end = u32::try_from(bytes.len())
            .map_err(|_| RfError::InvalidInput("fixreg: string factor exceeds 4 GB in total".into()))?;
        offsets.push(end);
    }
    Ok((bytes, offsets))
}

/// Rows where every string factor is non-empty (Stata's string missing), or `None` when that
/// is every row.
pub fn nonempty_rows(strs: &[(Vec<u8>, Vec<u32>)]) -> Option<Vec<bool>> {
    let empty = |o: &[u32]| o.windows(2).any(|w| w[0] == w[1]);
    if !strs.iter().any(|(_, o)| empty(o)) {
        return None;
    }
    let n = strs[0].1.len() - 1;
    let mut keep = vec![true; n];
    for (_, o) in strs {
        for (k, w) in keep.iter_mut().zip(o.windows(2)) {
            *k &= w[0] != w[1];
        }
    }
    Some(keep)
}

fn retain_by<T: Copy>(v: &mut Vec<T>, keep: &[bool]) {
    let mut w = 0;
    for i in 0..v.len() {
        if keep[i] {
            v[w] = v[i];
            w += 1;
        }
    }
    v.truncate(w);
}

/// Keeps the values of a `(bytes, offsets)` string column at the rows where `keep` is true.
pub fn drop_strings(bytes: &mut Vec<u8>, offsets: &mut Vec<u32>, keep: &[bool]) {
    let mut b = Vec::with_capacity(bytes.len());
    let mut o = Vec::with_capacity(offsets.len());
    o.push(0u32);
    for (i, &k) in keep.iter().enumerate() {
        if k {
            b.extend_from_slice(&bytes[offsets[i] as usize..offsets[i + 1] as usize]);
            o.push(b.len() as u32);
        }
    }
    *bytes = b;
    *offsets = o;
}

/// Stata observation of every kept observation (kept order).
pub fn kept_obs(session: &Session, obs: &ObsList) -> Vec<i32> {
    if session.all_kept() {
        (0..session.n()).map(|i| obs.get(i)).collect()
    } else {
        session.kept_index().iter().map(|&i| obs.get(i as usize)).collect()
    }
}

/// Reads `vars` for the kept sample into an N x R block in [`Session::row_order`].
///
/// `obs` is the prepare-time observation list (input index -> Stata observation).
pub fn read_session_rows(
    session: &Session,
    obs: &ObsList,
    vars: &[i32],
    mode: RowRead,
    parallel: bool,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    read_session_rows_impl(session, obs, vars, mode, parallel, None, ctx)
}

/// Like [`read_session_rows`], executing parallel reads and permutations inside `pool`.
pub fn read_session_rows_in_pool(
    session: &Session,
    obs: &ObsList,
    vars: &[i32],
    mode: RowRead,
    parallel: bool,
    pool: &par::Pool,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    read_session_rows_impl(session, obs, vars, mode, parallel, Some(pool), ctx)
}

fn read_session_rows_impl(
    session: &Session,
    obs: &ObsList,
    vars: &[i32],
    mode: RowRead,
    parallel: bool,
    pool_opt: Option<&par::Pool>,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    let direct = match mode {
        RowRead::Auto => session.row_order_is_local(),
        RowRead::Direct => true,
        RowRead::Kept => false,
    };
    let n = session.n();
    let identity_kept = session.all_kept();
    let (rows, miss) = if direct {
        if session.row_order_is_identity() {
            match (obs, identity_kept) {
                (ObsList::Range { start, .. }, true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend(rows.map(|k| *start + k as i32));
                })?,
                (ObsList::Range { start, .. }, false) => {
                    let kept = session.kept_index();
                    read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                        buf.extend(rows.map(|k| *start + kept[k] as i32));
                    })?
                }
                (ObsList::Vec(v), true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend_from_slice(&v[rows]);
                })?,
                (ObsList::Vec(v), false) => {
                    let kept = session.kept_index();
                    read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                        buf.extend(rows.map(|k| v[kept[k] as usize]));
                    })?
                }
            }
        } else {
            let order = session.row_order();
            match (obs, identity_kept) {
                (ObsList::Range { start, .. }, true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend(order[rows].iter().map(|&k| *start + k as i32));
                })?,
                (ObsList::Range { start, .. }, false) => {
                    let kept = session.kept_index();
                    read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                        buf.extend(order[rows].iter().map(|&k| *start + kept[k as usize] as i32));
                    })?
                }
                (ObsList::Vec(v), true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend(order[rows].iter().map(|&k| v[k as usize]));
                })?,
                (ObsList::Vec(v), false) => {
                    let kept = session.kept_index();
                    read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                        buf.extend(order[rows].iter().map(|&k| v[kept[k as usize] as usize]));
                    })?
                }
            }
        }
    } else {
        let (kept_rows, miss) = match (obs, identity_kept) {
            (ObsList::Range { start, .. }, true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                buf.extend(rows.map(|i| *start + i as i32));
            })?,
            (ObsList::Range { start, .. }, false) => {
                let kept = session.kept_index();
                read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend(kept[rows].iter().map(|&i| *start + i as i32));
                })?
            }
            (ObsList::Vec(v), true) => read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                buf.extend_from_slice(&v[rows]);
            })?,
            (ObsList::Vec(v), false) => {
                let kept = session.kept_index();
                read_rows_by_impl(vars, n, ctx.threads, parallel, pool_opt, |rows, buf| {
                    buf.extend(kept[rows].iter().map(|&i| v[i as usize]));
                })?
            }
        };
        let permuted = match pool_opt {
            Some(pool) => session.permute_rows_in_pool(kept_rows, vars.len(), pool)?,
            None => session.permute_rows(kept_rows, vars.len(), ctx)?,
        };
        (permuted, miss)
    };
    if miss > 0 {
        return Err(RfError::Code(416, "fixreg: missing values in estimation variables of the sample".into()));
    }
    Ok(rows)
}

/// The N x R block of an estimation command in [`Session::row_order`]: variable `vars[c]` is
/// gathered from `prepare`'s model variable `cached[c]` (1-based; protocol `cached`) or, where
/// that is 0, read from Stata. An empty `cached` reads every variable. The model block is
/// consumed (one estimation command per prepare); each solver row reads one contiguous row.
pub fn read_block(
    stored: &mut Stored,
    vars: &[i32],
    cached: &[usize],
    mode: RowRead,
    parallel: bool,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    read_block_impl(stored, vars, cached, mode, parallel, None, ctx)
}

/// Like [`read_block`], executing any fallback reads, permutations, and block scatters inside `pool`.
pub fn read_block_in_pool(
    stored: &mut Stored,
    vars: &[i32],
    cached: &[usize],
    mode: RowRead,
    parallel: bool,
    pool: &par::Pool,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    read_block_impl(stored, vars, cached, mode, parallel, Some(pool), ctx)
}

/// Compacts or gathers an all-cached estimation block (`cached` in `1..=nm`) in [`Session::row_order`] inside `pool`.
pub fn compact_cached_block_in_pool(
    session: &Session,
    model: Vec<f64>,
    nm: usize,
    cached: &[usize],
    threads: usize,
    parallel: bool,
    pool: &par::Pool,
) -> Result<Vec<f64>, RfError> {
    if cached.iter().any(|&k| k == 0 || k > nm) {
        par::recycle_f64(model);
        return Err(RfError::InvalidInput("fixreg plugin: cached must map every variable to 1..=nmodel".into()));
    }
    assemble_cached_block_impl(session, model, nm, cached, Vec::new(), 0, threads, parallel, Some(pool))
}

/// Directly compacts, reorders, splits `[y, x...]`, validates domain, and accumulates fixed-chunk
/// standardization sums in [`Session::row_order`] inside `pool`, recycling `model`.
#[allow(clippy::too_many_arguments)]
pub fn compact_split_glm_in_pool(
    session: &Session,
    model: Vec<f64>,
    nm: usize,
    cached: &[usize],
    family: Family,
    all_sums4: Option<[f64; 4]>,
    scale_y: bool,
    threads: usize,
    parallel: bool,
    pool: &par::Pool,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, bool, bool, Option<(f64, Vec<f64>, f64)>, Option<(f64, f64)>), RfError> {
    if cached.is_empty() || cached.iter().any(|&k| k == 0 || k > nm) {
        par::recycle_f64(model);
        return Err(RfError::InvalidInput("fixreg plugin: cached must map every variable to 1..=nmodel".into()));
    }
    let n = session.n();
    let r = cached.len();
    let nx = r - 1;
    let n_sums = 2 * r;
    if n == 0 {
        par::recycle_f64(model);
        return Ok((Vec::new(), Vec::new(), vec![0.0; n_sums], false, false, None, None));
    }
    let mut y_uninit = par::take_f64_uninit(n)?;
    let mut x_uninit = par::take_f64_uninit(n * nx)?;

    let id_order = session.row_order_is_identity();
    let kept_opt = (!session.all_kept()).then(|| session.kept_index());
    let order = if id_order { &[] } else { session.row_order() };
    let whole = r == nm && cached.iter().enumerate().all(|(c, &k)| k == c + 1);
    let y_col = cached[0] - 1;
    let x_cols: Vec<usize> = cached[1..].iter().map(|&c| c - 1).collect();
    let is_poisson = family == Family::Poisson;
    const CHUNK: usize = par::CHUNK;

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline(never)]
    unsafe fn compact_split_glm_yx_avx512<const DO_SCALE: bool>(
        model: &[f64],
        kept: Option<&[u32]>,
        row0: usize,
        use_nt: bool,
        inv_sy: f64,
        inv_sx: f64,
        yc: &mut [MaybeUninit<f64>],
        xc: &mut [MaybeUninit<f64>],
    ) -> (bool, bool, [f64; 4], f64) {
        use std::arch::x86_64::*;

        let len = yc.len();
        assert!(xc.len() == len);
        let n_model = model.len() / 2;
        if let Some(k) = kept {
            assert!(row0 + len <= k.len() && (len == 0 || (k[row0 + len - 1] as usize) < n_model));
        } else {
            assert!(row0 + len <= n_model);
        }
        // SAFETY: slice bounds verified above; `[y, x]` pairs stored contiguously at `i * 2`.
        unsafe {
            let model_p = model.as_ptr();
            let yc_p = yc.as_mut_ptr().cast::<f64>();
            let xc_p = xc.as_mut_ptr().cast::<f64>();
            let use_nt_aligned = use_nt && len >= 16384 && (((yc_p as usize) & 63) == ((xc_p as usize) & 63));
            let v_inv_sy = _mm512_set1_pd(inv_sy);
            let v_inv_sx = _mm512_set1_pd(inv_sx);
            let mut v_mp = _mm512_set1_pd(f64::INFINITY);
            let mut s_mp = f64::INFINITY;
            let mut bad_finite = false;
            let mut neg_y = false;
            let mut nonfin_mask: __mmask8 = 0;
            let mut neg_mask: __mmask8 = 0;
            let zero = _mm512_setzero_pd();
            let idx_y = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
            let idx_x = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
            let mut v_sy = zero;
            let mut v_sy2 = zero;
            let mut v_sx = zero;
            let mut v_sx2 = zero;
            let mut s_sy = 0.0f64;
            let mut s_sy2 = 0.0f64;
            let mut s_sx = 0.0f64;
            let mut s_sx2 = 0.0f64;
            let mut j = 0usize;
            macro_rules! scalar_pair {
                ($mp:expr, $jj:expr) => {{
                    let yi = *$mp;
                    let xi = *($mp).add(1);
                    if !yi.is_finite() || !xi.is_finite() {
                        bad_finite = true;
                    }
                    if yi < 0.0 {
                        neg_y = true;
                    }
                    if DO_SCALE {
                        let ys = yi * inv_sy;
                        *yc_p.add($jj) = ys;
                        *xc_p.add($jj) = xi * inv_sx;
                        if ys > 0.0 {
                            s_mp = s_mp.min(ys);
                        }
                    } else {
                        *yc_p.add($jj) = yi;
                        *xc_p.add($jj) = xi;
                        s_sy += yi;
                        s_sy2 += yi * yi;
                        s_sx += xi;
                        s_sx2 += xi * xi;
                    }
                }};
            }
            macro_rules! vec8_body {
                ($mp:expr, $nt:expr) => {{
                    let mp = $mp;
                    let v0 = _mm512_loadu_pd(mp);
                    let v1 = _mm512_loadu_pd(mp.add(8));
                    let vy = _mm512_permutex2var_pd(v0, idx_y, v1);
                    let vx = _mm512_permutex2var_pd(v0, idx_x, v1);
                    nonfin_mask |= _mm512_fpclass_pd_mask::<0x99>(vy) | _mm512_fpclass_pd_mask::<0x99>(vx);
                    neg_mask |= _mm512_cmp_pd_mask::<_CMP_LT_OQ>(vy, zero);
                    if DO_SCALE {
                        let vys = _mm512_mul_pd(vy, v_inv_sy);
                        let vxs = _mm512_mul_pd(vx, v_inv_sx);
                        if $nt {
                            _mm512_stream_pd(yc_p.add(j), vys);
                            _mm512_stream_pd(xc_p.add(j), vxs);
                        } else {
                            _mm512_storeu_pd(yc_p.add(j), vys);
                            _mm512_storeu_pd(xc_p.add(j), vxs);
                        }
                        let pos = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(vys, zero);
                        v_mp = _mm512_mask_min_pd(v_mp, pos, vys, v_mp);
                    } else {
                        if $nt {
                            _mm512_stream_pd(yc_p.add(j), vy);
                            _mm512_stream_pd(xc_p.add(j), vx);
                        } else {
                            _mm512_storeu_pd(yc_p.add(j), vy);
                            _mm512_storeu_pd(xc_p.add(j), vx);
                        }
                        v_sy = _mm512_add_pd(v_sy, vy);
                        v_sy2 = _mm512_fmadd_pd(vy, vy, v_sy2);
                        v_sx = _mm512_add_pd(v_sx, vx);
                        v_sx2 = _mm512_fmadd_pd(vx, vx, v_sx2);
                    }
                }};
            }
            if let Some(k_sl) = kept {
                let kp = k_sl.as_ptr().add(row0);
                if use_nt_aligned {
                    while j < len && ((yc_p.add(j) as usize) & 63) != 0 {
                        let i0 = *kp.add(j) as usize;
                        scalar_pair!(model_p.add(i0 * 2), j);
                        j += 1;
                    }
                    while j + 8 <= len {
                        let i0 = *kp.add(j) as usize;
                        let i7 = *kp.add(j + 7) as usize;
                        if i7 == i0 + 7 {
                            vec8_body!(model_p.add(i0 * 2), true);
                            j += 8;
                        } else {
                            let mut rem = 8usize;
                            while rem > 0 {
                                let ii = *kp.add(j) as usize;
                                let pair = _mm_loadu_pd(model_p.add(ii * 2));
                                let yi = _mm_cvtsd_f64(pair);
                                let xi = _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair));
                                if !yi.is_finite() || !xi.is_finite() {
                                    bad_finite = true;
                                }
                                if yi < 0.0 {
                                    neg_y = true;
                                }
                                if DO_SCALE {
                                    let ys = yi * inv_sy;
                                    *yc_p.add(j) = ys;
                                    *xc_p.add(j) = xi * inv_sx;
                                    if ys > 0.0 {
                                        s_mp = s_mp.min(ys);
                                    }
                                } else {
                                    *yc_p.add(j) = yi;
                                    *xc_p.add(j) = xi;
                                    s_sy += yi;
                                    s_sy2 += yi * yi;
                                    s_sx += xi;
                                    s_sx2 += xi * xi;
                                }
                                j += 1;
                                rem -= 1;
                            }
                        }
                    }
                } else {
                    while j + 8 <= len {
                        let i0 = *kp.add(j) as usize;
                        let i7 = *kp.add(j + 7) as usize;
                        if i7 == i0 + 7 {
                            vec8_body!(model_p.add(i0 * 2), false);
                            j += 8;
                        } else {
                            scalar_pair!(model_p.add(i0 * 2), j);
                            j += 1;
                        }
                    }
                }
                while j < len {
                    let i0 = *kp.add(j) as usize;
                    scalar_pair!(model_p.add(i0 * 2), j);
                    j += 1;
                }
            } else {
                let base = model_p.add(row0 * 2);
                if use_nt_aligned {
                    while j < len && ((yc_p.add(j) as usize) & 63) != 0 {
                        scalar_pair!(base.add(j * 2), j);
                        j += 1;
                    }
                    while j + 8 <= len {
                        vec8_body!(base.add(j * 2), true);
                        j += 8;
                    }
                } else {
                    while j + 8 <= len {
                        vec8_body!(base.add(j * 2), false);
                        j += 8;
                    }
                }
                while j < len {
                    scalar_pair!(base.add(j * 2), j);
                    j += 1;
                }
            }
            if use_nt_aligned {
                _mm_sfence();
            }
            bad_finite |= nonfin_mask != 0;
            neg_y |= neg_mask != 0;
            let min_pos = if DO_SCALE {
                let v4 = _mm256_min_pd(_mm512_castpd512_pd256(v_mp), _mm512_extractf64x4_pd::<1>(v_mp));
                let v2 = _mm_min_pd(_mm256_castpd256_pd128(v4), _mm256_extractf128_pd::<1>(v4));
                s_mp.min(_mm_cvtsd_f64(_mm_min_sd(v2, _mm_unpackhi_pd(v2, v2))))
            } else {
                f64::INFINITY
            };
            let fold8 = |v: __m512d| -> f64 {
                let v4 = _mm256_add_pd(_mm512_castpd512_pd256(v), _mm512_extractf64x4_pd::<1>(v));
                let v2 = _mm_add_pd(_mm256_castpd256_pd128(v4), _mm256_extractf128_pd::<1>(v4));
                _mm_cvtsd_f64(_mm_add_sd(v2, _mm_unpackhi_pd(v2, v2)))
            };
            (
                bad_finite,
                neg_y,
                if DO_SCALE {
                    [0.0; 4]
                } else {
                    [s_sy + fold8(v_sy), s_sy2 + fold8(v_sy2), s_sx + fold8(v_sx), s_sx2 + fold8(v_sx2)]
                },
                min_pos,
            )
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512dq,avx512vl,avx2,fma")]
    #[inline(never)]
    unsafe fn compact_split_glm_r6_avx512(
        model: &[f64],
        kept: Option<&[u32]>,
        row0: usize,
        yc: &mut [MaybeUninit<f64>],
        xc: &mut [MaybeUninit<f64>],
        sums_out: &mut [f64; 12],
    ) -> (bool, bool) {
        use std::arch::x86_64::*;

        let len = yc.len();
        assert!(xc.len() == len * 5);
        let n_model = model.len() / 6;
        if let Some(k) = kept {
            assert!(row0 + len <= k.len() && (len == 0 || (k[row0 + len - 1] as usize) < n_model));
        } else {
            assert!(row0 + len <= n_model);
        }
        // SAFETY: slice bounds verified above; 6-column `[y, x0..x4]` tuples stored contiguously at `i * 6`.
        unsafe {
            let model_p = model.as_ptr();
            let yc_p = yc.as_mut_ptr().cast::<f64>();
            let xc_p = xc.as_mut_ptr().cast::<f64>();
            let mut nonfin_mask: __mmask8 = 0;
            let mut neg_mask: __mmask8 = 0;
            let zero = _mm512_setzero_pd();
            let perm_x = _mm512_setr_epi64(1, 2, 3, 4, 5, 0, 0, 0);
            let mut v_sum = zero;
            let mut v_sum2 = zero;
            if let Some(k_sl) = kept {
                let kp = k_sl.as_ptr().add(row0);
                for j in 0..len {
                    let mp = model_p.add((*kp.add(j) as usize) * 6);
                    let v = _mm512_maskz_loadu_pd(0x3F, mp);
                    let yi = _mm_cvtsd_f64(_mm512_castpd512_pd128(v));
                    *yc_p.add(j) = yi;
                    let v_x = _mm512_permutexvar_pd(perm_x, v);
                    _mm512_mask_storeu_pd(xc_p.add(j * 5), 0x1F, v_x);
                    nonfin_mask |= _mm512_mask_fpclass_pd_mask::<0x99>(0x3F, v);
                    neg_mask |= _mm512_mask_cmp_pd_mask::<_CMP_LT_OQ>(0x01, v, zero);
                    v_sum = _mm512_add_pd(v_sum, v);
                    v_sum2 = _mm512_fmadd_pd(v, v, v_sum2);
                }
            } else {
                let base = model_p.add(row0 * 6);
                for j in 0..len {
                    let mp = base.add(j * 6);
                    let v = _mm512_maskz_loadu_pd(0x3F, mp);
                    let yi = _mm_cvtsd_f64(_mm512_castpd512_pd128(v));
                    *yc_p.add(j) = yi;
                    let v_x = _mm512_permutexvar_pd(perm_x, v);
                    _mm512_mask_storeu_pd(xc_p.add(j * 5), 0x1F, v_x);
                    nonfin_mask |= _mm512_mask_fpclass_pd_mask::<0x99>(0x3F, v);
                    neg_mask |= _mm512_mask_cmp_pd_mask::<_CMP_LT_OQ>(0x01, v, zero);
                    v_sum = _mm512_add_pd(v_sum, v);
                    v_sum2 = _mm512_fmadd_pd(v, v, v_sum2);
                }
            }
            let idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
            let idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 0, 0, 0, 0);
            let v_lo = _mm512_permutex2var_pd(v_sum, idx_lo, v_sum2);
            let v_hi = _mm512_permutex2var_pd(v_sum, idx_hi, v_sum2);
            _mm512_storeu_pd(sums_out.as_mut_ptr(), v_lo);
            _mm512_mask_storeu_pd(sums_out.as_mut_ptr().add(8), 0x0F, v_hi);
            (nonfin_mask != 0, neg_mask != 0)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[cold]
    #[inline(never)]
    fn ylny_lg_slow_scalar(v: f64) -> (f64, f64) {
        if v > 0.0 && v.is_finite() {
            (v * v.ln(), fixreg_core::glm::family::ln_gamma_plus1(v))
        } else {
            (0.0, 0.0)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[cold]
    #[inline(never)]
    unsafe fn ylny_lg_bad4_avx2(
        vy: std::arch::x86_64::__m256d,
        bad: u32,
        tbl_p: *const f64,
        v_yl01: &mut std::arch::x86_64::__m256d,
        v_yl23: &mut std::arch::x86_64::__m256d,
    ) {
        use std::arch::x86_64::*;
        let mut ytmp = [0.0f64; 4];
        // SAFETY: `ytmp` is 4 f64s and `tbl_p` covers 4096 pairs; `bad` marks lanes outside `0..=4095` integer range.
        unsafe {
            _mm256_storeu_pd(ytmp.as_mut_ptr(), vy);
            let mut p = [_mm_setzero_pd(); 4];
            for l in 0..4usize {
                let yi = ytmp[l];
                p[l] = if (bad & (1u32 << l)) == 0 {
                    _mm_loadu_pd(tbl_p.add((yi as usize) * 2))
                } else {
                    let (yl, lg) = ylny_lg_slow_scalar(yi);
                    _mm_set_pd(lg, yl)
                };
            }
            *v_yl01 = _mm256_add_pd(*v_yl01, _mm256_set_m128d(p[1], p[0]));
            *v_yl23 = _mm256_add_pd(*v_yl23, _mm256_set_m128d(p[3], p[2]));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn compact_glm_yx_gap4_avx2<const DO_SCALE: bool>(
        model_p: *const f64,
        kp: *const u32,
        j: usize,
        inv_sy: f64,
        inv_sx: f64,
        tbl_p: *const f64,
        yc_p: *mut f64,
        xc_p: *mut f64,
        bad_finite: &mut bool,
        neg_y: &mut bool,
        s_mp: &mut f64,
        v_sy: &mut std::arch::x86_64::__m256d,
        v_sy2: &mut std::arch::x86_64::__m256d,
        v_sx: &mut std::arch::x86_64::__m256d,
        v_sx2: &mut std::arch::x86_64::__m256d,
        v_yl01: &mut std::arch::x86_64::__m256d,
        v_yl23: &mut std::arch::x86_64::__m256d,
    ) {
        use std::arch::x86_64::*;
        // SAFETY: caller guarantees `kp[j..j+4]` are valid model row indices and `yc_p`/`xc_p` cover `j..j+4`.
        unsafe {
            let mut p = [_mm_setzero_pd(); 4];
            for l in 0..4usize {
                let ii = *kp.add(j + l) as usize;
                let mp = model_p.add(ii * 2);
                let yi = *mp;
                let xi = *mp.add(1);
                if !yi.is_finite() || !xi.is_finite() {
                    *bad_finite = true;
                }
                if yi < 0.0 {
                    *neg_y = true;
                }
                let kf = yi.round();
                p[l] = if yi >= 0.0 && yi <= 4095.0 && yi == kf {
                    _mm_loadu_pd(tbl_p.add((kf as usize) * 2))
                } else {
                    let (yl, lg) = ylny_lg_slow_scalar(yi);
                    _mm_set_pd(lg, yl)
                };
                if DO_SCALE {
                    let ys = yi * inv_sy;
                    *yc_p.add(j + l) = ys;
                    *xc_p.add(j + l) = xi * inv_sx;
                    if ys > 0.0 {
                        *s_mp = (*s_mp).min(ys);
                    }
                } else {
                    *yc_p.add(j + l) = yi;
                    *xc_p.add(j + l) = xi;
                    let y_s = _mm256_set_pd(0.0, 0.0, 0.0, yi);
                    let x_s = _mm256_set_pd(0.0, 0.0, 0.0, xi);
                    *v_sy = _mm256_add_pd(*v_sy, y_s);
                    *v_sy2 = _mm256_fmadd_pd(y_s, y_s, *v_sy2);
                    *v_sx = _mm256_add_pd(*v_sx, x_s);
                    *v_sx2 = _mm256_fmadd_pd(x_s, x_s, *v_sx2);
                }
            }
            *v_yl01 = _mm256_add_pd(*v_yl01, _mm256_set_m128d(p[1], p[0]));
            *v_yl23 = _mm256_add_pd(*v_yl23, _mm256_set_m128d(p[3], p[2]));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    #[inline(never)]
    unsafe fn compact_split_glm_r6_avx2(
        model: &[f64],
        kept: Option<&[u32]>,
        row0: usize,
        yc: &mut [MaybeUninit<f64>],
        xc: &mut [MaybeUninit<f64>],
        sums_out: &mut [f64; 12],
    ) -> (bool, bool, f64, f64) {
        use std::arch::x86_64::*;

        let len = yc.len();
        assert!(xc.len() == len * 5);
        let n_model = model.len() / 6;
        if let Some(k) = kept {
            assert!(row0 + len <= k.len() && (len == 0 || (k[row0 + len - 1] as usize) < n_model));
        } else {
            assert!(row0 + len <= n_model);
        }
        let tbl_p = fixreg_core::glm::family::poisson_ylny_lg_pair_table().as_ptr().cast::<f64>();
        // SAFETY: slice bounds verified above; 6-column `[y, x0..x4]` tuples stored contiguously at `i * 6`.
        unsafe {
            let model_p = model.as_ptr();
            let yc_p = yc.as_mut_ptr().cast::<f64>();
            let xc_p = xc.as_mut_ptr().cast::<f64>();
            let zero4 = _mm256_setzero_pd();
            let zero2 = _mm_setzero_pd();
            let vinf4 = _mm256_set1_pd(f64::INFINITY);
            let vinf2 = _mm_set1_pd(f64::INFINITY);
            let sign4 = _mm256_set1_pd(-0.0);
            let sign2 = _mm_set1_pd(-0.0);
            let mut fin4 = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
            let mut fin2 = _mm_castsi128_pd(_mm_set1_epi64x(-1));
            let mut neg_y = false;
            let mut sum03 = zero4;
            let mut sum2_03 = zero4;
            let mut sum45 = zero2;
            let mut sum2_45 = zero2;
            let mut acc_yl = zero2;
            macro_rules! proc_row_r6 {
                ($mp:expr, $j:expr) => {{
                    let mp = $mp;
                    let v03 = _mm256_loadu_pd(mp);
                    let v45 = _mm_loadu_pd(mp.add(4));
                    let yi = _mm_cvtsd_f64(_mm256_castpd256_pd128(v03));
                    *yc_p.add($j) = yi;
                    if yi < 0.0 {
                        neg_y = true;
                    }
                    let kf = yi.round();
                    let p_yl = if yi >= 0.0 && yi <= 4095.0 && yi == kf {
                        _mm_loadu_pd(tbl_p.add((kf as usize) * 2))
                    } else {
                        let (yl, lg) = ylny_lg_slow_scalar(yi);
                        _mm_set_pd(lg, yl)
                    };
                    acc_yl = _mm_add_pd(acc_yl, p_yl);
                    let vx03 = _mm256_loadu_pd(mp.add(1));
                    let xp = xc_p.add($j * 5);
                    _mm256_storeu_pd(xp, vx03);
                    *xp.add(4) = *mp.add(5);
                    fin4 = _mm256_and_pd(fin4, _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign4, v03), vinf4));
                    fin2 = _mm_and_pd(fin2, _mm_cmp_pd::<_CMP_LT_OQ>(_mm_andnot_pd(sign2, v45), vinf2));
                    sum03 = _mm256_add_pd(sum03, v03);
                    sum2_03 = _mm256_fmadd_pd(v03, v03, sum2_03);
                    sum45 = _mm_add_pd(sum45, v45);
                    sum2_45 = _mm_fmadd_pd(v45, v45, sum2_45);
                }};
            }
            if let Some(k_sl) = kept {
                let kp = k_sl.as_ptr().add(row0);
                for j in 0..len {
                    proc_row_r6!(model_p.add((*kp.add(j) as usize) * 6), j);
                }
            } else {
                let base = model_p.add(row0 * 6);
                for j in 0..len {
                    proc_row_r6!(base.add(j * 6), j);
                }
            }
            let mut s03 = [0.0f64; 4];
            let mut s2_03 = [0.0f64; 4];
            let mut s45 = [0.0f64; 2];
            let mut s2_45 = [0.0f64; 2];
            _mm256_storeu_pd(s03.as_mut_ptr(), sum03);
            _mm256_storeu_pd(s2_03.as_mut_ptr(), sum2_03);
            _mm_storeu_pd(s45.as_mut_ptr(), sum45);
            _mm_storeu_pd(s2_45.as_mut_ptr(), sum2_45);
            for c in 0..4 {
                sums_out[2 * c] = s03[c];
                sums_out[2 * c + 1] = s2_03[c];
            }
            sums_out[8] = s45[0];
            sums_out[9] = s2_45[0];
            sums_out[10] = s45[1];
            sums_out[11] = s2_45[1];
            let bad_finite = _mm256_movemask_pd(fin4) != 0xF || _mm_movemask_pd(fin2) != 0x3;
            let ylny_orig = _mm_cvtsd_f64(acc_yl);
            let sum_lg = _mm_cvtsd_f64(_mm_unpackhi_pd(acc_yl, acc_yl));
            (bad_finite, neg_y, ylny_orig, sum_lg)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn compact_split_glm_yx_avx2<const DO_SCALE: bool>(
        model: &[f64],
        kept: Option<&[u32]>,
        row0: usize,
        use_nt: bool,
        inv_sy: f64,
        inv_sx: f64,
        yc: &mut [MaybeUninit<f64>],
        xc: &mut [MaybeUninit<f64>],
    ) -> (bool, bool, [f64; 4], f64, f64, f64) {
        use std::arch::x86_64::*;

        let len = yc.len();
        assert!(xc.len() == len);
        let n_model = model.len() / 2;
        if let Some(k) = kept {
            assert!(row0 + len <= k.len() && (len == 0 || (k[row0 + len - 1] as usize) < n_model));
        } else {
            assert!(row0 + len <= n_model);
        }
        let tbl_p = fixreg_core::glm::family::poisson_ylny_lg_pair_table().as_ptr().cast::<f64>();
        let model_p = model.as_ptr();
        let yc_p = yc.as_mut_ptr().cast::<f64>();
        let xc_p = xc.as_mut_ptr().cast::<f64>();
        let use_nt_aligned = use_nt && len >= 16384 && (((yc_p as usize) & 63) == ((xc_p as usize) & 63));
        let v_inv_sy = _mm256_set1_pd(inv_sy);
        let v_inv_sx = _mm256_set1_pd(inv_sx);
        let mut bad_finite = false;
        let mut neg_y = false;
        let zero = _mm256_setzero_pd();
        let vinf = _mm256_set1_pd(f64::INFINITY);
        let v_4095 = _mm256_set1_pd(4095.0);
        let mut v_mp = vinf;
        let mut s_mp = f64::INFINITY;
        let sign_bit = _mm256_set1_pd(-0.0);
        let mut fin_acc = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
        let mut neg_acc = zero;
        let mut v_sy = zero;
        let mut v_sy2 = zero;
        let mut v_sx = zero;
        let mut v_sx2 = zero;
        // 4 position-indexed `(y*ln(y), ln_gamma(y+1))` lanes (`lane = j & 3`) packed into 2 YMMs
        // (`v_yl01`, `v_yl23`) with a single pre/post rotation by `r0 = j & 3` after alignment peel:
        // zero register spills and bitwise identical between `use_nt = false` (T=1) and `use_nt = true` (T>1).
        let mut acc_yl = [_mm_setzero_pd(); 4];

        // SAFETY: slice bounds verified above; `[y, x]` pairs stored contiguously at `i * 2`.
        unsafe {
            let mut j = 0usize;
            macro_rules! scalar_pair2 {
                ($mp:expr, $jj:expr) => {{
                    let yi = *$mp;
                    let xi = *($mp).add(1);
                    if !yi.is_finite() || !xi.is_finite() {
                        bad_finite = true;
                    }
                    if yi < 0.0 {
                        neg_y = true;
                    }
                    let kf = yi.round();
                    let p_yl = if yi >= 0.0 && yi <= 4095.0 && yi == kf {
                        _mm_loadu_pd(tbl_p.add((kf as usize) * 2))
                    } else {
                        let (yl, lg) = ylny_lg_slow_scalar(yi);
                        _mm_set_pd(lg, yl)
                    };
                    let slot = &mut acc_yl[$jj & 3];
                    *slot = _mm_add_pd(*slot, p_yl);
                    if DO_SCALE {
                        let ys = yi * inv_sy;
                        *yc_p.add($jj) = ys;
                        *xc_p.add($jj) = xi * inv_sx;
                        if ys > 0.0 {
                            s_mp = s_mp.min(ys);
                        }
                    } else {
                        *yc_p.add($jj) = yi;
                        *xc_p.add($jj) = xi;
                        let y_s = _mm256_set_pd(0.0, 0.0, 0.0, yi);
                        let x_s = _mm256_set_pd(0.0, 0.0, 0.0, xi);
                        v_sy = _mm256_add_pd(v_sy, y_s);
                        v_sy2 = _mm256_fmadd_pd(y_s, y_s, v_sy2);
                        v_sx = _mm256_add_pd(v_sx, x_s);
                        v_sx2 = _mm256_fmadd_pd(x_s, x_s, v_sx2);
                    }
                }};
            }
            macro_rules! vec4_body {
                ($mp:expr, $nt:expr, $yl01:ident, $yl23:ident) => {{
                    let mp = $mp;
                    let v01 = _mm256_loadu_pd(mp);
                    let v23 = _mm256_loadu_pd(mp.add(4));
                    let vy = _mm256_permute4x64_pd::<0xD8>(_mm256_unpacklo_pd(v01, v23));
                    let vx = _mm256_permute4x64_pd::<0xD8>(_mm256_unpackhi_pd(v01, v23));
                    let fy = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, vy), vinf);
                    let fx = _mm256_cmp_pd::<_CMP_LT_OQ>(_mm256_andnot_pd(sign_bit, vx), vinf);
                    fin_acc = _mm256_and_pd(fin_acc, _mm256_and_pd(fy, fx));
                    neg_acc = _mm256_or_pd(neg_acc, _mm256_cmp_pd::<_CMP_LT_OQ>(vy, zero));

                    if DO_SCALE {
                        let vys = _mm256_mul_pd(vy, v_inv_sy);
                        let vxs = _mm256_mul_pd(vx, v_inv_sx);
                        if $nt {
                            _mm256_stream_pd(yc_p.add(j), vys);
                            _mm256_stream_pd(xc_p.add(j), vxs);
                        } else {
                            _mm256_storeu_pd(yc_p.add(j), vys);
                            _mm256_storeu_pd(xc_p.add(j), vxs);
                        }
                        let pos = _mm256_cmp_pd::<_CMP_GT_OQ>(vys, zero);
                        v_mp = _mm256_min_pd(v_mp, _mm256_blendv_pd(vinf, vys, pos));
                    } else {
                        if $nt {
                            _mm256_stream_pd(yc_p.add(j), vy);
                            _mm256_stream_pd(xc_p.add(j), vx);
                        } else {
                            _mm256_storeu_pd(yc_p.add(j), vy);
                            _mm256_storeu_pd(xc_p.add(j), vx);
                        }
                        v_sy = _mm256_add_pd(v_sy, vy);
                        v_sy2 = _mm256_fmadd_pd(vy, vy, v_sy2);
                        v_sx = _mm256_add_pd(v_sx, vx);
                        v_sx2 = _mm256_fmadd_pd(vx, vx, v_sx2);
                    }

                    let vk = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(vy);
                    let ok = _mm256_and_pd(
                        _mm256_cmp_pd::<_CMP_EQ_OQ>(vy, vk),
                        _mm256_and_pd(_mm256_cmp_pd::<_CMP_GE_OQ>(vy, zero), _mm256_cmp_pd::<_CMP_LE_OQ>(vy, v_4095)),
                    );
                    let bad = (_mm256_movemask_pd(ok) as u32) ^ 0xF;
                    if bad == 0 {
                        let ki = _mm256_cvttpd_epi32(vk);
                        let a0 = _mm_cvtsi128_si64(ki) as u64;
                        let a1 = _mm_extract_epi64::<1>(ki) as u64;
                        let p0 = _mm_loadu_pd(tbl_p.add(((a0 as u32) as usize) * 2));
                        let p1 = _mm_loadu_pd(tbl_p.add(((a0 >> 32) as usize) * 2));
                        let p2 = _mm_loadu_pd(tbl_p.add(((a1 as u32) as usize) * 2));
                        let p3 = _mm_loadu_pd(tbl_p.add(((a1 >> 32) as usize) * 2));
                        $yl01 = _mm256_add_pd($yl01, _mm256_set_m128d(p1, p0));
                        $yl23 = _mm256_add_pd($yl23, _mm256_set_m128d(p3, p2));
                    } else {
                        ylny_lg_bad4_avx2(vy, bad, tbl_p, &mut $yl01, &mut $yl23);
                    }
                }};
            }
            if let Some(k_sl) = kept {
                let kp = k_sl.as_ptr().add(row0);
                if use_nt_aligned {
                    while j < len && ((yc_p.add(j) as usize) & 63) != 0 {
                        let i0 = *kp.add(j) as usize;
                        scalar_pair2!(model_p.add(i0 * 2), j);
                        j += 1;
                    }
                    let r0 = j & 3;
                    let mut v_yl01 = _mm256_set_m128d(acc_yl[(r0 + 1) & 3], acc_yl[r0]);
                    let mut v_yl23 = _mm256_set_m128d(acc_yl[(r0 + 3) & 3], acc_yl[(r0 + 2) & 3]);
                    while j + 8 <= len {
                        let i0 = *kp.add(j) as usize;
                        let i7 = *kp.add(j + 7) as usize;
                        if i7 == i0 + 7 {
                            vec4_body!(model_p.add(i0 * 2), true, v_yl01, v_yl23);
                            j += 4;
                            vec4_body!(model_p.add((i0 + 4) * 2), true, v_yl01, v_yl23);
                            j += 4;
                        } else {
                            compact_glm_yx_gap4_avx2::<DO_SCALE>(
                                model_p, kp, j, inv_sy, inv_sx, tbl_p, yc_p, xc_p,
                                &mut bad_finite, &mut neg_y, &mut s_mp, &mut v_sy, &mut v_sy2, &mut v_sx, &mut v_sx2, &mut v_yl01, &mut v_yl23,
                            );
                            j += 4;
                            compact_glm_yx_gap4_avx2::<DO_SCALE>(
                                model_p, kp, j, inv_sy, inv_sx, tbl_p, yc_p, xc_p,
                                &mut bad_finite, &mut neg_y, &mut s_mp, &mut v_sy, &mut v_sy2, &mut v_sx, &mut v_sx2, &mut v_yl01, &mut v_yl23,
                            );
                            j += 4;
                        }
                    }
                    acc_yl[r0] = _mm256_castpd256_pd128(v_yl01);
                    acc_yl[(r0 + 1) & 3] = _mm256_extractf128_pd::<1>(v_yl01);
                    acc_yl[(r0 + 2) & 3] = _mm256_castpd256_pd128(v_yl23);
                    acc_yl[(r0 + 3) & 3] = _mm256_extractf128_pd::<1>(v_yl23);
                } else {
                    let mut v_yl01 = zero;
                    let mut v_yl23 = zero;
                    while j + 4 <= len {
                        let i0 = *kp.add(j) as usize;
                        let i3 = *kp.add(j + 3) as usize;
                        if i3 == i0 + 3 {
                            vec4_body!(model_p.add(i0 * 2), false, v_yl01, v_yl23);
                        } else {
                            compact_glm_yx_gap4_avx2::<DO_SCALE>(
                                model_p, kp, j, inv_sy, inv_sx, tbl_p, yc_p, xc_p,
                                &mut bad_finite, &mut neg_y, &mut s_mp, &mut v_sy, &mut v_sy2, &mut v_sx, &mut v_sx2, &mut v_yl01, &mut v_yl23,
                            );
                        }
                        j += 4;
                    }
                    acc_yl[0] = _mm256_castpd256_pd128(v_yl01);
                    acc_yl[1] = _mm256_extractf128_pd::<1>(v_yl01);
                    acc_yl[2] = _mm256_castpd256_pd128(v_yl23);
                    acc_yl[3] = _mm256_extractf128_pd::<1>(v_yl23);
                }
                while j < len {
                    let i0 = *kp.add(j) as usize;
                    scalar_pair2!(model_p.add(i0 * 2), j);
                    j += 1;
                }
            } else {
                let base = model_p.add(row0 * 2);
                if use_nt_aligned {
                    while j < len && ((yc_p.add(j) as usize) & 63) != 0 {
                        scalar_pair2!(base.add(j * 2), j);
                        j += 1;
                    }
                    let r0 = j & 3;
                    let mut v_yl01 = _mm256_set_m128d(acc_yl[(r0 + 1) & 3], acc_yl[r0]);
                    let mut v_yl23 = _mm256_set_m128d(acc_yl[(r0 + 3) & 3], acc_yl[(r0 + 2) & 3]);
                    while j + 8 <= len {
                        vec4_body!(base.add(j * 2), true, v_yl01, v_yl23);
                        j += 4;
                        vec4_body!(base.add(j * 2), true, v_yl01, v_yl23);
                        j += 4;
                    }
                    acc_yl[r0] = _mm256_castpd256_pd128(v_yl01);
                    acc_yl[(r0 + 1) & 3] = _mm256_extractf128_pd::<1>(v_yl01);
                    acc_yl[(r0 + 2) & 3] = _mm256_castpd256_pd128(v_yl23);
                    acc_yl[(r0 + 3) & 3] = _mm256_extractf128_pd::<1>(v_yl23);
                } else {
                    let mut v_yl01 = zero;
                    let mut v_yl23 = zero;
                    while j + 4 <= len {
                        vec4_body!(base.add(j * 2), false, v_yl01, v_yl23);
                        j += 4;
                    }
                    acc_yl[0] = _mm256_castpd256_pd128(v_yl01);
                    acc_yl[1] = _mm256_extractf128_pd::<1>(v_yl01);
                    acc_yl[2] = _mm256_castpd256_pd128(v_yl23);
                    acc_yl[3] = _mm256_extractf128_pd::<1>(v_yl23);
                }
                while j < len {
                    scalar_pair2!(base.add(j * 2), j);
                    j += 1;
                }
            }
            if use_nt_aligned {
                _mm_sfence();
            }
            bad_finite |= _mm256_movemask_pd(fin_acc) != 0xF;
            neg_y |= _mm256_movemask_pd(neg_acc) != 0;
            let min_pos = if DO_SCALE {
                let v2 = _mm_min_pd(_mm256_castpd256_pd128(v_mp), _mm256_extractf128_pd::<1>(v_mp));
                s_mp.min(_mm_cvtsd_f64(_mm_min_sd(v2, _mm_unpackhi_pd(v2, v2))))
            } else {
                f64::INFINITY
            };
            let fold4 = |v: __m256d| -> f64 {
                let mut a = [0.0f64; 4];
                _mm256_storeu_pd(a.as_mut_ptr(), v);
                ((a[0] + a[1]) + a[2]) + a[3]
            };
            let acc_sum = _mm_add_pd(_mm_add_pd(acc_yl[0], acc_yl[1]), _mm_add_pd(acc_yl[2], acc_yl[3]));
            let ylny_orig = _mm_cvtsd_f64(acc_sum);
            let sum_lg = _mm_cvtsd_f64(_mm_unpackhi_pd(acc_sum, acc_sum));
            (
                bad_finite,
                neg_y,
                if DO_SCALE { [0.0; 4] } else { [fold4(v_sy), fold4(v_sy2), fold4(v_sx), fold4(v_sx2)] },
                min_pos,
                ylny_orig,
                sum_lg,
            )
        }
    }

    struct SplitPart {
        bad_finite: bool,
        neg_y: bool,
        sums: Vec<f64>,
        min_pos: f64,
        ylny_lg: Option<(f64, f64)>,
    }

    let has_avx512 = {
        #[cfg(target_arch = "x86_64")]
        {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512dq")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let fast_ok = id_order && whole && is_poisson;
    let avx512_fast_yx = has_avx512 && fast_ok && nx == 1;
    let avx512_fast_r6 = has_avx512 && fast_ok && nx == 5;
    let avx2_fast_yx = {
        #[cfg(target_arch = "x86_64")]
        {
            !avx512_fast_yx && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && fast_ok && nx == 1
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };
    let avx2_fast_r6 = {
        #[cfg(target_arch = "x86_64")]
        {
            !avx512_fast_r6 && std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") && fast_ok && nx == 5
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    };

    // On single-thread Zen 3, dual interleaved NT streams + scalar gap writes stall WC fill buffers;
    // normal WB stores are ~1.6x faster at T=1 and keep `yc` warm in L3 for separation checking.
    let use_nt = n >= 2_000_000 && pool.threads() > 1;
    // When full-sample `[sy, sy2, sx, sx2]` were accumulated during the fused I/O read, subtract
    // only the small set of dropped rows to obtain `sd_y` and `sd_x0` upfront, letting the
    // compact+split pass write pre-scaled `(y, x)` and eliminate the separate `scale_yx_minpos` pass.
    let prescale_info: Option<(f64, f64, [f64; 4])> = if (avx512_fast_yx || avx2_fast_yx) && n > 1 {
        all_sums4.and_then(|all4| {
            if !all4.iter().all(|v| v.is_finite()) {
                return None;
            }
            let n_model = model.len() / 2;
            if n_model < n || n_model - n > n_model / 4 {
                return None;
            }
            let mut d = [0.0f64; 4];
            if let Some(kept) = kept_opt {
                let klen = kept.len();
                let scan_range = |ki0: usize, ki1: usize, mut prev: usize, end_idx: usize| -> [f64; 4] {
                    let mut loc = [0.0f64; 4];
                    let mut ki = ki0;
                    while ki < ki1 {
                        let k0 = kept[ki] as usize;
                        if k0 > prev {
                            for idx in prev..k0 {
                                let yv = model[idx * 2];
                                let xv = model[idx * 2 + 1];
                                loc[0] += yv;
                                loc[1] += yv * yv;
                                loc[2] += xv;
                                loc[3] += xv * xv;
                            }
                        }
                        if ki + 1023 < ki1 && kept[ki + 1023] as usize == k0 + 1023 {
                            prev = k0 + 1024;
                            ki += 1024;
                        } else if ki + 63 < ki1 && kept[ki + 63] as usize == k0 + 63 {
                            prev = k0 + 64;
                            ki += 64;
                        } else {
                            prev = k0 + 1;
                            ki += 1;
                        }
                    }
                    for idx in prev..end_idx {
                        let yv = model[idx * 2];
                        let xv = model[idx * 2 + 1];
                        loc[0] += yv;
                        loc[1] += yv * yv;
                        loc[2] += xv;
                        loc[3] += xv * xv;
                    }
                    loc
                };
                const DROP_CHUNK: usize = 262_144;
                if klen <= DROP_CHUNK || pool.threads() <= 1 {
                    let n_blk = klen.div_ceil(DROP_CHUNK).max(1);
                    for bi in 0..n_blk {
                        let ki0 = bi * DROP_CHUNK;
                        let ki1 = (ki0 + DROP_CHUNK).min(klen);
                        let prev = if ki0 == 0 { 0 } else { kept[ki0 - 1] as usize + 1 };
                        let end_idx = if ki1 == klen { n_model } else { kept[ki1 - 1] as usize + 1 };
                        let loc = scan_range(ki0, ki1, prev, end_idx);
                        for m in 0..4 {
                            d[m] += loc[m];
                        }
                    }
                } else {
                    let n_blk = klen.div_ceil(DROP_CHUNK);
                    let parts: Vec<[f64; 4]> = pool.install(|| {
                        (0..n_blk)
                            .into_par_iter()
                            .map(|bi| {
                                let ki0 = bi * DROP_CHUNK;
                                let ki1 = (ki0 + DROP_CHUNK).min(klen);
                                let prev = if ki0 == 0 { 0 } else { kept[ki0 - 1] as usize + 1 };
                                let end_idx = if ki1 == klen { n_model } else { kept[ki1 - 1] as usize + 1 };
                                scan_range(ki0, ki1, prev, end_idx)
                            })
                            .collect()
                    });
                    for loc in parts {
                        for m in 0..4 {
                            d[m] += loc[m];
                        }
                    }
                }
            }
            if !d.iter().all(|v| v.is_finite()) {
                return None;
            }
            let kept4 = [all4[0] - d[0], all4[1] - d[1], all4[2] - d[2], all4[3] - d[3]];
            if !kept4.iter().all(|v| v.is_finite()) {
                return None;
            }
            let y_safe = (d[0] == 0.0 && d[1] == 0.0) || d[1] <= 0.25 * all4[1];
            let x_safe = d[3] <= 0.25 * all4[3];
            if !y_safe || !x_safe {
                return None;
            }
            let nf = n as f64;
            let sd_y = if scale_y { ((kept4[1] - kept4[0] * kept4[0] / nf) / (nf - 1.0)).sqrt().max(1e-3) } else { 1.0 };
            let sd_x0 = ((kept4[3] - kept4[2] * kept4[2] / nf) / (nf - 1.0)).sqrt().max(1e-3);
            if sd_y.is_finite() && sd_y > 0.0 && sd_x0.is_finite() && sd_x0 > 0.0 {
                Some((sd_y, sd_x0, kept4))
            } else {
                None
            }
        })
    } else {
        None
    };
    let scale_opt = prescale_info.map(|(sy, sx, _)| (1.0 / sy, 1.0 / sx));
    let process_chunk = |c_idx: usize, yc: &mut [MaybeUninit<f64>], xc: &mut [MaybeUninit<f64>]| -> SplitPart {
        let row0 = c_idx * CHUNK;
        #[cfg(target_arch = "x86_64")]
        {
            if avx512_fast_yx {
                // SAFETY: `avx512_fast_yx` verified AVX-512F+DQ+VL+AVX2+FMA and `id_order && whole && is_poisson && nx == 1`.
                let (bad_finite, neg_y, sums4, min_pos) = match scale_opt {
                    Some((inv_sy, inv_sx)) => unsafe {
                        compact_split_glm_yx_avx512::<true>(&model, kept_opt, row0, use_nt, inv_sy, inv_sx, yc, xc)
                    },
                    None => unsafe {
                        compact_split_glm_yx_avx512::<false>(&model, kept_opt, row0, use_nt, 1.0, 1.0, yc, xc)
                    },
                };
                return SplitPart { bad_finite, neg_y, sums: sums4.to_vec(), min_pos, ylny_lg: None };
            }
            if avx512_fast_r6 {
                // SAFETY: `avx512_fast_r6` verified AVX-512F+DQ+VL+AVX2+FMA and `id_order && whole && is_poisson && nx == 5`.
                let mut sums12 = [0.0f64; 12];
                let (bad_finite, neg_y) = unsafe { compact_split_glm_r6_avx512(&model, kept_opt, row0, yc, xc, &mut sums12) };
                return SplitPart { bad_finite, neg_y, sums: sums12.to_vec(), min_pos: f64::INFINITY, ylny_lg: None };
            }
            if avx2_fast_yx {
                // SAFETY: `avx2_fast_yx` verified AVX2+FMA, `id_order && whole && is_poisson && nx == 1`.
                let (bad_finite, neg_y, sums4, min_pos, ylny_orig, sum_lg) = match scale_opt {
                    Some((inv_sy, inv_sx)) => unsafe {
                        compact_split_glm_yx_avx2::<true>(&model, kept_opt, row0, use_nt, inv_sy, inv_sx, yc, xc)
                    },
                    None => unsafe {
                        compact_split_glm_yx_avx2::<false>(&model, kept_opt, row0, use_nt, 1.0, 1.0, yc, xc)
                    },
                };
                return SplitPart { bad_finite, neg_y, sums: sums4.to_vec(), min_pos, ylny_lg: Some((ylny_orig, sum_lg)) };
            }
            if avx2_fast_r6 {
                // SAFETY: `avx2_fast_r6` verified AVX2+FMA, `id_order && whole && is_poisson && nx == 5`.
                let mut sums12 = [0.0f64; 12];
                let (bad_finite, neg_y, ylny_orig, sum_lg) = unsafe { compact_split_glm_r6_avx2(&model, kept_opt, row0, yc, xc, &mut sums12) };
                return SplitPart { bad_finite, neg_y, sums: sums12.to_vec(), min_pos: f64::INFINITY, ylny_lg: Some((ylny_orig, sum_lg)) };
            }
        }
        let _ = (avx512_fast_yx, avx512_fast_r6, avx2_fast_yx, avx2_fast_r6, use_nt, scale_opt);
        let mut bad_finite = false;
        let mut neg_y = false;
        let mut sums = vec![0.0f64; n_sums];
        for (j, yslot) in yc.iter_mut().enumerate() {
            let rr = row0 + j;
            let k = if id_order { rr } else { order[rr] as usize };
            let i = kept_opt.map_or(k, |kept| kept[k] as usize);
            let src = &model[i * nm..(i + 1) * nm];
            let raw_y = if whole { src[0] } else { src[y_col] };
            if !raw_y.is_finite() {
                bad_finite = true;
            }
            let yi = if is_poisson {
                if raw_y < 0.0 {
                    neg_y = true;
                }
                raw_y
            } else {
                f64::from(u8::from(raw_y != 0.0))
            };
            yslot.write(yi);
            sums[0] += yi;
            sums[1] += yi * yi;
            if nx > 0 {
                let xdst = &mut xc[j * nx..(j + 1) * nx];
                if whole {
                    for (col, &xv) in src[1..r].iter().enumerate() {
                        if !xv.is_finite() {
                            bad_finite = true;
                        }
                        xdst[col].write(xv);
                        sums[2 + 2 * col] += xv;
                        sums[2 + 2 * col + 1] += xv * xv;
                    }
                } else {
                    for (col, &xk) in x_cols.iter().enumerate() {
                        let xv = src[xk];
                        if !xv.is_finite() {
                            bad_finite = true;
                        }
                        xdst[col].write(xv);
                        sums[2 + 2 * col] += xv;
                        sums[2 + 2 * col + 1] += xv * xv;
                    }
                }
            }
        }
        SplitPart { bad_finite, neg_y, sums, min_pos: f64::INFINITY, ylny_lg: None }
    };

    let t = reader_threads(n, threads, parallel).min(pool.threads().max(1));
    let parts: Vec<SplitPart> = if n <= CHUNK {
        vec![process_chunk(0, &mut y_uninit, &mut x_uninit)]
    } else if t <= 1 {
        if nx == 0 {
            y_uninit.chunks_mut(CHUNK).enumerate().map(|(ci, yc)| process_chunk(ci, yc, &mut [])).collect()
        } else {
            y_uninit
                .chunks_mut(CHUNK)
                .zip(x_uninit.chunks_mut(CHUNK * nx))
                .enumerate()
                .map(|(ci, (yc, xc))| process_chunk(ci, yc, xc))
                .collect()
        }
    } else if nx == 0 {
        pool.install(|| y_uninit.par_chunks_mut(CHUNK).enumerate().map(|(ci, yc)| process_chunk(ci, yc, &mut [])).collect())
    } else {
        pool.install(|| {
            y_uninit
                .par_chunks_mut(CHUNK)
                .zip(x_uninit.par_chunks_mut(CHUNK * nx))
                .enumerate()
                .map(|(ci, (yc, xc))| process_chunk(ci, yc, xc))
                .collect()
        })
    };

    par::recycle_f64(model);
    // SAFETY: every slot of `y_uninit` (`0..n`) and `x_uninit` (`0..n*nx`) was written above.
    let y = unsafe { par::assume_init(y_uninit) };
    let x = unsafe { par::assume_init(x_uninit) };
    let bad_finite = parts.iter().any(|p| p.bad_finite);
    let neg_y = parts.iter().any(|p| p.neg_y);
    let pre_ylny_lg = if is_poisson && !bad_finite && !neg_y && !parts.is_empty() && parts.iter().all(|p| p.ylny_lg.is_some()) {
        let mut tot_yl = 0.0f64;
        let mut tot_lg = 0.0f64;
        for p in &parts {
            let (yl, lg) = p.ylny_lg.expect("checked");
            tot_yl += yl;
            tot_lg += lg;
        }
        Some((tot_yl, tot_lg))
    } else {
        None
    };
    if let Some((sd_y, sd_x0, kept4)) = prescale_info {
        let min_pos = parts.iter().fold(f64::INFINITY, |a, p| a.min(p.min_pos));
        return Ok((y, x, kept4.to_vec(), bad_finite, neg_y, Some((sd_y, vec![sd_x0], min_pos)), pre_ylny_lg));
    }
    let mut sums = vec![0.0f64; n_sums];
    for p in &parts {
        for (a, &b) in sums.iter_mut().zip(&p.sums) {
            *a += b;
        }
    }
    Ok((y, x, sums, bad_finite, neg_y, None, pre_ylny_lg))
}

fn read_block_impl(
    stored: &mut Stored,
    vars: &[i32],
    cached: &[usize],
    mode: RowRead,
    parallel: bool,
    pool_opt: Option<&par::Pool>,
    ctx: &Ctx,
) -> Result<Vec<f64>, RfError> {
    let model = std::mem::take(&mut stored.model);
    let nm = std::mem::take(&mut stored.nmodel);
    if cached.iter().all(|&k| k == 0) {
        par::recycle_f64(model);
        return read_session_rows_impl(&stored.session, &stored.obs, vars, mode, parallel, pool_opt, ctx);
    }
    if cached.len() != vars.len() || cached.iter().any(|&k| k > nm) {
        par::recycle_f64(model);
        return Err(RfError::InvalidInput("fixreg plugin: cached must map every variable to 0 or a model variable".into()));
    }
    let read: Vec<i32> = vars.iter().zip(cached).filter(|&(_, &k)| k == 0).map(|(&v, _)| v).collect();
    let ru = read.len();
    let part = if read.is_empty() {
        Vec::new()
    } else {
        read_session_rows_impl(&stored.session, &stored.obs, &read, mode, parallel, pool_opt, ctx)?
    };
    assemble_cached_block_impl(&stored.session, model, nm, cached, part, ru, ctx.threads, parallel, pool_opt)
}

#[allow(clippy::too_many_arguments)]
fn assemble_cached_block_impl(
    session: &Session,
    mut model: Vec<f64>,
    nm: usize,
    cached: &[usize],
    part: Vec<f64>,
    ru: usize,
    threads: usize,
    parallel: bool,
    pool_opt: Option<&par::Pool>,
) -> Result<Vec<f64>, RfError> {
    let (n, r) = (session.n(), cached.len());
    let len = n.checked_mul(r).ok_or(RfError::OutOfMemory)?;
    // Every variable cached in prepare's order, no observation dropped since and the solver
    // rows unpermuted: prepare's block already is the result.
    let whole = ru == 0 && r == nm && cached.iter().enumerate().all(|(c, &k)| k == c + 1);
    let id_order = session.row_order_is_identity();
    if whole && model.len() == len && id_order {
        par::recycle_f64(part);
        return Ok(model);
    }
    if len == 0 {
        par::recycle_f64(model);
        par::recycle_f64(part);
        return Ok(Vec::new());
    }
    let kept_opt = (!session.all_kept()).then(|| session.kept_index());
    let order = if id_order { &[] } else { session.row_order() };
    let t = reader_threads(n, threads, parallel);
    if whole && r > 0 && kept_opt.map_or_else(|| n * r <= model.len(), |kept| kept.len() == n && kept.last().is_none_or(|&k| (k as usize + 1) * r <= model.len())) {
        if t == 1 && id_order {
            if let Some(kept) = kept_opt {
                debug_assert!(kept.windows(2).all(|w| w[0] < w[1]));
                let mut j0 = 0usize;
                while j0 < n {
                    let k0 = kept[j0] as usize;
                    let mut j1 = j0 + 1;
                    while j1 < n && kept[j1] as usize == k0 + (j1 - j0) {
                        j1 += 1;
                    }
                    if k0 != j0 {
                        let run = j1 - j0;
                        model.copy_within(k0 * r..(k0 + run) * r, j0 * r);
                    }
                    j0 = j1;
                }
            }
            model.truncate(len);
            par::recycle_f64(part);
            return Ok(model);
        }
        let mut block = par::take_f64_uninit(len)?;
        let fill_whole = |row0: usize, out: &mut [MaybeUninit<f64>]| {
            let out_ptr = out.as_mut_ptr().cast::<f64>();
            let nr = out.len() / r;
            if id_order {
                if let Some(kept) = kept_opt {
                    let mut jj0 = 0usize;
                    while jj0 < nr {
                        let k0 = kept[row0 + jj0] as usize;
                        let mut jj1 = jj0 + 1;
                        while jj1 < nr && kept[row0 + jj1] as usize == k0 + (jj1 - jj0) {
                            jj1 += 1;
                        }
                        let run = jj1 - jj0;
                        // SAFETY: `out_ptr` covers `nr * r` disjoint slots and `(k0 + run) * r <= model.len()`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(model.as_ptr().add(k0 * r), out_ptr.add(jj0 * r), run * r);
                        }
                        jj0 = jj1;
                    }
                } else {
                    // SAFETY: `out_ptr` covers `nr * r` slots and `(row0 + nr) * r <= model.len()`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(model.as_ptr().add(row0 * r), out_ptr, nr * r);
                    }
                }
            } else {
                match kept_opt {
                    Some(kept) => {
                        for jj in 0..nr {
                            let i = kept[order[row0 + jj] as usize] as usize;
                            // SAFETY: `i * r + r <= model.len()` and `jj * r + r <= out.len()`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(model.as_ptr().add(i * r), out_ptr.add(jj * r), r);
                            }
                        }
                    }
                    None => {
                        for jj in 0..nr {
                            let i = order[row0 + jj] as usize;
                            // SAFETY: `i * r + r <= model.len()` and `jj * r + r <= out.len()`.
                            unsafe {
                                std::ptr::copy_nonoverlapping(model.as_ptr().add(i * r), out_ptr.add(jj * r), r);
                            }
                        }
                    }
                }
            }
        };
        let dst = &mut block[..len];
        let run_fill_whole = |pool: &par::Pool, slice: &mut [MaybeUninit<f64>]| {
            let t_eff = t.min(pool.threads().max(1));
            if t_eff == 1 {
                fill_whole(0, slice);
            } else {
                let per = n.div_ceil(t_eff);
                pool.install(|| {
                    slice.par_chunks_mut(per * r).enumerate().for_each(|(p, out)| fill_whole(p * per, out));
                });
            }
        };
        if t == 1 {
            fill_whole(0, dst);
        } else if let Some(pool) = pool_opt {
            run_fill_whole(pool, dst);
        } else {
            par::with_pool(t, |pool| run_fill_whole(pool, dst))?;
        }
        par::recycle_f64(model);
        par::recycle_f64(part);
        // SAFETY: every row of the block was written.
        return Ok(unsafe { par::assume_init(block) });
    }
    let mut block = par::take_f64_uninit(len)?;
    let fill = |row0: usize, out: &mut [MaybeUninit<f64>]| {
        for (j, row) in out.chunks_exact_mut(r).enumerate() {
            let rr = row0 + j;
            let k = if id_order { rr } else { order[rr] as usize };
            let i = kept_opt.map_or(k, |kept| kept[k] as usize);
            let src = &model[i * nm..(i + 1) * nm];
            let mut u = rr * ru;
            for (slot, &k) in row.iter_mut().zip(cached) {
                if k > 0 {
                    slot.write(src[k - 1]);
                } else {
                    slot.write(part[u]);
                    u += 1;
                }
            }
        }
    };
    let dst = &mut block[..len];
    let run_fill = |pool: &par::Pool, slice: &mut [MaybeUninit<f64>]| {
        let t_eff = t.min(pool.threads().max(1));
        if t_eff == 1 {
            fill(0, slice);
        } else {
            let per = n.div_ceil(t_eff);
            pool.install(|| {
                slice.par_chunks_mut(per * r).enumerate().for_each(|(p, out)| fill(p * per, out));
            });
        }
    };
    if t == 1 {
        fill(0, dst);
    } else if let Some(pool) = pool_opt {
        run_fill(pool, dst);
    } else {
        par::with_pool(t, |pool| run_fill(pool, dst))?;
    }
    par::recycle_f64(model);
    par::recycle_f64(part);
    // SAFETY: every row of the block was written.
    Ok(unsafe { par::assume_init(block) })
}

/// Writes a kept-order vector into variable `var` at the kept observations.
pub fn store_kept(var: i32, kept_obs: &[i32], v: &[f64]) -> Result<(), RfError> {
    if v.len() != kept_obs.len() {
        return Err(RfError::Internal(format!("output vector has {} values for {} observations", v.len(), kept_obs.len())));
    }
    spi::store_num(var, kept_obs, v, 1)
}

/// Fills a pre-created Stata matrix, checking its dimensions (rc 503 on mismatch).
pub fn store_matrix(stata_name: &str, rows: usize, cols: usize, data: &[f64]) -> Result<(), RfError> {
    let (r, c) = spi::mat_dims(stata_name);
    if r != rows as i32 || c != cols as i32 {
        return Err(RfError::Code(503, format!("fixreg: matrix {stata_name} has wrong dimensions")));
    }
    spi::mat_store(stata_name, rows, cols, data)
}

/// Prints each note followed by a newline.
pub fn print_notes(notes: &[String]) {
    for n in notes {
        spi::display(&format!("{n}\n"));
    }
}

/// Stores `__rf_<name>` scalars, `_rf_<name>` locals and the `_rf_status` local of a result.
pub fn store_scalars_macros(res: &EstResult) -> Result<(), RfError> {
    for (k, v) in &res.scalars {
        spi::scal_save(&format!("__rf_{k}"), *v)?;
    }
    for (k, v) in &res.macros {
        spi::local_save(&format!("_rf_{k}"), v)?;
    }
    let status: Vec<String> = res.status.iter().map(u8::to_string).collect();
    spi::local_save("_rf_status", &status.join(" "))
}

fn build_col_stats_from_shifted(
    n: usize,
    r: usize,
    c0: &[f64],
    sum_d: &[f64],
    sum_d2: &[f64],
    sum_raw2: &[f64],
) -> Option<fixreg_core::stats::ColStats> {
    if n < 2 {
        return None;
    }
    let nf = n as f64;
    let mut wmean = Vec::with_capacity(r);
    let mut wss = Vec::with_capacity(r);
    let mut sd = Vec::with_capacity(r);
    for j in 0..r {
        if !sum_raw2[j].is_finite() || !sum_d[j].is_finite() || !sum_d2[j].is_finite() {
            return None;
        }
        let delta = sum_d[j] / nf;
        let mean = c0[j] + delta;
        let m2 = sum_d2[j] - nf * delta * delta;
        if !m2.is_finite() || m2 < 0.0 || (sum_d2[j] > 0.0 && m2 < 0.05 * sum_d2[j]) {
            return None;
        }
        wmean.push(mean);
        wss.push(m2);
        sd.push((m2 / (nf - 1.0)).sqrt().max(1e-3));
    }
    Some(fixreg_core::stats::ColStats {
        sumsq: sum_raw2.to_vec(),
        sd,
        wmean,
        wss,
        wss_unc: sum_raw2.to_vec(),
    })
}

#[inline]
fn symmetrize_upper_in_place(m: &mut [f64], r: usize) {
    for a in 0..r {
        for b in a + 1..r {
            let v = m[a * r + b];
            m[b * r + a] = v;
        }
    }
}

/// Zero-copy streaming OLS for unweighted i.i.d. 2-FE panels with sorted `fe0` and direct-table
/// `fe1` (`span1 <= 64`) when `total >= 200_000`. Returns `Ok(None)` on any fallback condition.
#[allow(clippy::too_many_arguments)]
pub fn try_stream_ols_2fe_small(
    fac_vars: &[i32],
    block_vars: &[i32],
    nx: usize,
    drop_singletons: bool,
    spec: &fixreg_core::Spec,
    parallel: bool,
    io_pool: &par::Pool,
    ctx: &Ctx,
    ph: &mut crate::Phases,
) -> Result<Option<(usize, EstResult)>, RfError> {
    let r = block_vars.len();
    let (in1, in2) = spi::in_range();
    let o1 = in1.max(1);
    let total = usize::try_from(i64::from(in2) - i64::from(o1) + 1).unwrap_or(0);
    if fac_vars.len() != 2 || r == 0 || r != 1 + nx || r > 12 || total < 200_000 {
        return Ok(None);
    }
    let mut fac_modes = [0i32; 2];
    let mut fac_bases = [0.0f64; 2];
    let mut fac_caps = [0u32; 2];
    if !spi::probe_sample_factors(0, fac_vars, o1, in2, &mut fac_modes, &mut fac_bases, &mut fac_caps)? {
        return Ok(None);
    }
    if fac_modes != [1, 2] || fac_caps[1] == 0 || fac_caps[1] > 64 {
        return Ok(None);
    }
    const NC: usize = 16;
    let Some(bounds) = spi::align_fe0_chunks(fac_vars[0], o1, in2, NC, 4096)? else {
        return Ok(None);
    };
    let Some(c0) = spi::read_row_at(block_vars, o1)? else {
        return Ok(None);
    };
    let span1 = fac_caps[1] as usize;

    struct Part2Fe {
        meta: spi::Stream2FeChunkOut,
        fe1_cnt: Vec<u32>,
        uf: [u8; 64],
        sum_d: Vec<f64>,
        sum_d2: Vec<f64>,
        sum_raw2: Vec<f64>,
        g_xx: Vec<f64>,
        b1_gram: Vec<f64>,
        s_11: Vec<f64>,
        rhs1: Vec<f64>,
    }

    let run_chunk = |ci: usize| -> Result<Part2Fe, RfError> {
        let a = bounds[ci];
        let b = bounds[ci + 1] - 1;
        let mut fe1_cnt = vec![0u32; span1];
        let mut uf = [0u8; 64];
        let mut sum_d = vec![0.0f64; r];
        let mut sum_d2 = vec![0.0f64; r];
        let mut sum_raw2 = vec![0.0f64; r];
        let mut g_xx = vec![0.0f64; r * r];
        let mut b1_gram = vec![0.0f64; r * r];
        let mut s_11 = vec![0.0f64; span1 * span1];
        let mut rhs1 = vec![0.0f64; span1 * r];
        let meta = spi::stream_ols_2fe_small(
            a,
            b,
            fac_vars[0],
            fac_bases[0],
            fac_vars[1],
            fac_bases[1],
            fac_caps[1],
            block_vars,
            &c0,
            drop_singletons,
            &mut fe1_cnt,
            &mut uf,
            &mut sum_d,
            &mut sum_d2,
            &mut sum_raw2,
            &mut g_xx,
            &mut b1_gram,
            &mut s_11,
            &mut rhs1,
        )?;
        Ok(Part2Fe { meta, fe1_cnt, uf, sum_d, sum_d2, sum_raw2, g_xx, b1_gram, s_11, rhs1 })
    };

    let parts: Vec<Part2Fe> = if !parallel || io_pool.threads() <= 1 {
        (0..NC).map(run_chunk).collect::<Result<Vec<_>, RfError>>()?
    } else {
        io_pool.install(|| (0..NC).into_par_iter().map(run_chunk).collect::<Result<Vec<_>, RfError>>())?
    };

    let mut n_obs_tot = 0usize;
    let mut g0_tot = 0u64;
    let mut prev_last: Option<u64> = None;
    let mut fe1_cnt = vec![0u32; span1];
    let mut uf_glob: [u8; 64] = std::array::from_fn(|i| i as u8);
    let mut sum_d = vec![0.0f64; r];
    let mut sum_d2 = vec![0.0f64; r];
    let mut sum_raw2 = vec![0.0f64; r];
    let mut g_xx = vec![0.0f64; r * r];
    let mut b1_gram = vec![0.0f64; r * r];
    let mut s_11 = vec![0.0f64; span1 * span1];
    let mut rhs1 = vec![0.0f64; span1 * r];

    let uf_find = |uf: &mut [u8; 64], mut x: u8| -> u8 {
        while uf[x as usize] != x {
            let gp = uf[uf[x as usize] as usize];
            uf[x as usize] = gp;
            x = gp;
        }
        x
    };
    let uf_union = |uf: &mut [u8; 64], a: u8, b: u8| {
        let ra = uf_find(uf, a);
        let rb = uf_find(uf, b);
        if ra != rb {
            if ra < rb { uf[rb as usize] = ra; } else { uf[ra as usize] = rb; }
        }
    };

    for p in &parts {
        if p.meta.fault {
            return Ok(None);
        }
        if p.meta.n_obs == 0 {
            continue;
        }
        if let Some(prev) = prev_last {
            if prev >= p.meta.first_fe0 {
                return Ok(None);
            }
        }
        prev_last = Some(p.meta.last_fe0);
        n_obs_tot += p.meta.n_obs;
        g0_tot += p.meta.g0;
        for (d, &v) in fe1_cnt.iter_mut().zip(&p.fe1_cnt) { *d += v; }
        for (d, &v) in sum_d.iter_mut().zip(&p.sum_d) { *d += v; }
        for (d, &v) in sum_d2.iter_mut().zip(&p.sum_d2) { *d += v; }
        for (d, &v) in sum_raw2.iter_mut().zip(&p.sum_raw2) { *d += v; }
        for (d, &v) in g_xx.iter_mut().zip(&p.g_xx) { *d += v; }
        for (d, &v) in b1_gram.iter_mut().zip(&p.b1_gram) { *d += v; }
        for (d, &v) in s_11.iter_mut().zip(&p.s_11) { *d += v; }
        for (d, &v) in rhs1.iter_mut().zip(&p.rhs1) { *d += v; }
        for c in 0..span1 {
            if p.uf[c] != c as u8 {
                uf_union(&mut uf_glob, c as u8, p.uf[c]);
            }
        }
    }
    if n_obs_tot != total || g0_tot == 0 {
        return Ok(None);
    }
    if drop_singletons && fe1_cnt.iter().any(|&c| c == 1) {
        return Ok(None);
    }
    let act: Vec<usize> = (0..span1).filter(|&c| fe1_cnt[c] > 0).collect();
    if act.is_empty() || (g0_tot as usize) < act.len() {
        return Ok(None);
    }
    let Some(cs) = build_col_stats_from_shifted(total, r, &c0, &sum_d, &sum_d2, &sum_raw2) else {
        return Ok(None);
    };

    let mut n_comp = 0u64;
    for &c in &act {
        if uf_find(&mut uf_glob, c as u8) == c as u8 {
            n_comp += 1;
        }
    }
    let g1 = act.len();
    let pair = spec.dof.pairwise || spec.dof.firstpair;
    let slot0 = fixreg_core::dof::DofSlot { k: g0_tot, m: 0, exact: true, nested: false };
    let slot1 = fixreg_core::dof::DofSlot { k: g1 as u64, m: if pair { n_comp.max(1) } else { 1 }, exact: pair, nested: false };
    let df_a_initial = slot0.k + slot1.k;
    let df_a_redundant = slot1.m;
    let dof = fixreg_core::dof::Dof {
        slots: vec![slot0, slot1],
        df_a: df_a_initial - df_a_redundant,
        df_a_initial,
        df_a_redundant,
        df_a_nested: 0,
        groupvar: None,
    };

    let mut s_11_act = Vec::with_capacity(g1 * g1);
    let mut rhs1_act = Vec::with_capacity(g1 * r);
    for &ca in &act {
        for &cb in &act {
            s_11_act.push(s_11[ca * span1 + cb]);
        }
        rhs1_act.extend_from_slice(&rhs1[ca * r..(ca + 1) * r]);
    }
    let redundant = vec![false; g1];
    let dense = fixreg_core::precond::dense::Dense::factor(&s_11_act, g1, &redundant, &par::Pool::serial())?;
    let mut x_act = vec![0.0f64; g1 * r];
    dense.apply(&rhs1_act, &mut x_act, g1, r, &par::Pool::serial());

    let mut q_sym = vec![0.0f64; r * r];
    for a in 0..r {
        for b in a..r {
            let mut s_ab = 0.0f64;
            let mut s_ba = 0.0f64;
            for c in 0..g1 {
                s_ab += x_act[c * r + a] * rhs1_act[c * r + b];
                s_ba += x_act[c * r + b] * rhs1_act[c * r + a];
            }
            let v = 0.5 * (s_ab + s_ba);
            q_sym[a * r + b] = v;
            q_sym[b * r + a] = v;
        }
    }
    symmetrize_upper_in_place(&mut g_xx, r);
    symmetrize_upper_in_place(&mut b1_gram, r);
    let nf = total as f64;
    let ss0: Vec<f64> = (0..r)
        .map(|j| {
            let wsum_j = sum_d[j] + nf * c0[j];
            let s = sum_raw2[j] - wsum_j * wsum_j / nf;
            if s > 1e-15 * sum_raw2[j] { s } else { 0.0 }
        })
        .collect();
    let Some((gram_s, ss_s)) = fixreg_core::solve::compute_schur_gram(&g_xx, &b1_gram, &q_sym, Some(&ss0), r) else {
        return Ok(None);
    };
    let Some(res) = fixreg_core::ols::finish_unadjusted_from_gram(total, nx, 0, true, spec, &dof, &cs, gram_s, &ss_s, 1)? else {
        return Ok(None);
    };
    if ctx.verbose >= 2 {
        ctx.log(&format!("fixreg: stream 2fe small (n={total}, g0={g0_tot}, g1={g1})"));
    }
    ph.mark(&format!("ols_direct: stream 2fe {total} obs"));
    Ok(Some((total, res)))
}

/// Zero-copy streaming OLS for unweighted i.i.d. 3-FE no-block panels with sorted `fe0` and
/// direct-table `fe1`/`fe2` (`span_s <= 64`, `span_l <= 131_072`, `total * r >= 15_000_000`).
#[allow(clippy::too_many_arguments)]
pub fn try_stream_ols_3fe_noblock(
    fac_vars: &[i32],
    block_vars: &[i32],
    absorb: &[fixreg_core::AbsorbTerm],
    vce: &Vce,
    lay: &fixreg_core::Layout,
    drop_singletons: bool,
    spec: &fixreg_core::Spec,
    parallel: bool,
    io_pool: &par::Pool,
    pool: &par::Pool,
    ctx: &Ctx,
    ph: &mut crate::Phases,
) -> Result<Option<(ObsList, usize, EstResult, Session)>, RfError> {
    let r = block_vars.len();
    let keep_model = matches!(vce, Vce::Cluster(_));
    let (in1, in2) = spi::in_range();
    let o1 = in1.max(1);
    let total = usize::try_from(i64::from(in2) - i64::from(o1) + 1).unwrap_or(0);
    if fac_vars.len() != 3
        || r == 0
        || r != lay.ncols()
        || r > 12
        || (keep_model && !(2..=9).contains(&r))
        || total < 200_000
        || total.saturating_mul(r) < 15_000_000
    {
        return Ok(None);
    }
    let r_pad = if r < 4 { r } else if r <= 4 { 4 } else if r <= 8 { 8 } else { 12 };
    let mut fac_modes = [0i32; 3];
    let mut fac_bases = [0.0f64; 3];
    let mut fac_caps = [0u32; 3];
    if !spi::probe_sample_factors(0, fac_vars, o1, in2, &mut fac_modes, &mut fac_bases, &mut fac_caps)? {
        return Ok(None);
    }
    if fac_modes != [1, 2, 2] {
        return Ok(None);
    }
    let (small_f, large_f) = if fac_caps[1] <= fac_caps[2] { (1usize, 2usize) } else { (2usize, 1usize) };
    let span_s = fac_caps[small_f] as usize;
    let span_l = fac_caps[large_f] as usize;
    if span_s == 0 || span_s > 64 || span_l == 0 || span_l > 131_072 {
        return Ok(None);
    }
    const NC: usize = 16;
    let Some(bounds) = spi::align_fe0_chunks(fac_vars[0], o1, in2, NC, 4096)? else {
        return Ok(None);
    };
    let Some(c0) = spi::read_row_at(block_vars, o1)? else {
        return Ok(None);
    };

    struct RecycleF64(Vec<f64>);
    impl Drop for RecycleF64 {
        fn drop(&mut self) {
            let v = std::mem::take(&mut self.0);
            if !v.is_empty() {
                par::recycle_f64(v);
            }
        }
    }

    let mut fu0_buf = par::take_u32_uninit(total)?;
    let mut fu_s_buf = par::take_u32_uninit(total)?;
    let mut fu_l_buf = par::take_u32_uninit(total)?;
    let mut model_buf = if keep_model { Some(par::take_f64_uninit(total * r)?) } else { None };
    let counts: Vec<usize> = (0..NC).map(|i| (bounds[i + 1] - bounds[i]) as usize).collect();
    let m_counts: Vec<usize> = counts.iter().map(|&c| c * r).collect();

    struct Part3FeMeta {
        meta: spi::Stream3FeChunkOut,
        cnt_s: Vec<u32>,
        cnt_l: Vec<u32>,
        minmax_s: [u32; 2],
        minmax_l: [u32; 2],
        sum_d: Vec<f64>,
        sum_d2: Vec<f64>,
        sum_raw2: Vec<f64>,
        wsum: Vec<f64>,
        g_xx: Vec<f64>,
        b1_gram: Vec<f64>,
        b1sq: Vec<f64>,
        rhs_s: Vec<f64>,
    }

    let mut rhs_l_tot = RecycleF64(par::take_f64_zeroed(span_l * r_pad, &par::Pool::serial())?);
    let mut parts_meta: Vec<Part3FeMeta> = Vec::with_capacity(NC);
    let mut rhs_l_chunks: Vec<RecycleF64> = Vec::new();
    let multi_io = parallel && io_pool.threads() > 1;
    {
        let mut fu0_dst = split_sizes(&mut fu0_buf[..total], &counts).into_iter();
        let mut fus_dst = split_sizes(&mut fu_s_buf[..total], &counts).into_iter();
        let mut ful_dst = split_sizes(&mut fu_l_buf[..total], &counts).into_iter();
        let mut mod_dst: Vec<Option<&mut [MaybeUninit<f64>]>> = match model_buf.as_mut() {
            Some(mb) => split_sizes(&mut mb[..total * r], &m_counts).into_iter().map(Some).collect(),
            None => (0..NC).map(|_| None).collect(),
        };
        let mut mod_it = mod_dst.iter_mut();
        let slices: Vec<(
            (i32, i32),
            &mut [MaybeUninit<u32>],
            &mut [MaybeUninit<u32>],
            &mut [MaybeUninit<u32>],
            Option<&mut [MaybeUninit<f64>]>,
        )> = (0..NC)
            .map(|i| {
                (
                    (bounds[i], bounds[i + 1] - 1),
                    fu0_dst.next().expect("fu0 slice"),
                    fus_dst.next().expect("fus slice"),
                    ful_dst.next().expect("ful slice"),
                    mod_it.next().expect("mod slice").take(),
                )
            })
            .collect();

        if !multi_io {
            let mut rhs_l_tmp = if NC > 1 {
                RecycleF64(par::take_f64_zeroed(span_l * r_pad, &par::Pool::serial())?)
            } else {
                RecycleF64(Vec::new())
            };
            for (ci, ((a, b), d0, ds, dl, dm)) in slices.into_iter().enumerate() {
                let mut cnt_s = vec![0u32; span_s];
                let mut cnt_l = vec![0u32; span_l];
                let mut minmax_s = [fac_caps[small_f], 0];
                let mut minmax_l = [fac_caps[large_f], 0];
                let mut sum_d = vec![0.0f64; r];
                let mut sum_d2 = vec![0.0f64; r];
                let mut sum_raw2 = vec![0.0f64; r];
                let mut wsum = vec![0.0f64; r];
                let mut g_xx = vec![0.0f64; r * r];
                let mut b1_gram = vec![0.0f64; r * r];
                let mut b1sq = vec![0.0f64; r];
                let mut rhs_s = vec![0.0f64; span_s * r_pad];
                let rhs_l_target = if ci == 0 { &mut rhs_l_tot.0 } else { &mut rhs_l_tmp.0 };
                let meta = spi::stream_ols_3fe_noblock(
                    a,
                    b,
                    fac_vars[0],
                    fac_bases[0],
                    d0,
                    fac_vars[small_f],
                    fac_bases[small_f],
                    fac_caps[small_f],
                    ds,
                    fac_vars[large_f],
                    fac_bases[large_f],
                    fac_caps[large_f],
                    dl,
                    block_vars,
                    &c0,
                    drop_singletons,
                    &mut cnt_s,
                    &mut cnt_l,
                    &mut minmax_s,
                    &mut minmax_l,
                    &mut sum_d,
                    &mut sum_d2,
                    &mut sum_raw2,
                    &mut wsum,
                    &mut g_xx,
                    &mut b1_gram,
                    &mut b1sq,
                    &mut rhs_s,
                    rhs_l_target,
                    dm,
                )?;
                if meta.fault {
                    return Ok(None);
                }
                if ci > 0 && meta.n_obs > 0 {
                    let lo_l = minmax_l[0] as usize;
                    let hi_l = minmax_l[1] as usize;
                    if lo_l <= hi_l {
                        let e0 = lo_l * r_pad;
                        let e1 = (hi_l + 1) * r_pad;
                        for (dst, src) in rhs_l_tot.0[e0..e1].iter_mut().zip(rhs_l_tmp.0[e0..e1].iter_mut()) {
                            *dst += *src;
                            *src = 0.0;
                        }
                    }
                }
                parts_meta.push(Part3FeMeta {
                    meta,
                    cnt_s,
                    cnt_l,
                    minmax_s,
                    minmax_l,
                    sum_d,
                    sum_d2,
                    sum_raw2,
                    wsum,
                    g_xx,
                    b1_gram,
                    b1sq,
                    rhs_s,
                });
            }
        } else {
            let par_res: Vec<(Part3FeMeta, RecycleF64)> = io_pool.install(|| {
                slices
                    .into_par_iter()
                    .map(|((a, b), d0, ds, dl, dm)| -> Result<(Part3FeMeta, RecycleF64), RfError> {
                        let mut cnt_s = vec![0u32; span_s];
                        let mut cnt_l = vec![0u32; span_l];
                        let mut minmax_s = [fac_caps[small_f], 0];
                        let mut minmax_l = [fac_caps[large_f], 0];
                        let mut sum_d = vec![0.0f64; r];
                        let mut sum_d2 = vec![0.0f64; r];
                        let mut sum_raw2 = vec![0.0f64; r];
                        let mut wsum = vec![0.0f64; r];
                        let mut g_xx = vec![0.0f64; r * r];
                        let mut b1_gram = vec![0.0f64; r * r];
                        let mut b1sq = vec![0.0f64; r];
                        let mut rhs_s = vec![0.0f64; span_s * r_pad];
                        let mut rhs_l = RecycleF64(par::take_f64_zeroed(span_l * r_pad, &par::Pool::serial())?);
                        let meta = spi::stream_ols_3fe_noblock(
                            a,
                            b,
                            fac_vars[0],
                            fac_bases[0],
                            d0,
                            fac_vars[small_f],
                            fac_bases[small_f],
                            fac_caps[small_f],
                            ds,
                            fac_vars[large_f],
                            fac_bases[large_f],
                            fac_caps[large_f],
                            dl,
                            block_vars,
                            &c0,
                            drop_singletons,
                            &mut cnt_s,
                            &mut cnt_l,
                            &mut minmax_s,
                            &mut minmax_l,
                            &mut sum_d,
                            &mut sum_d2,
                            &mut sum_raw2,
                            &mut wsum,
                            &mut g_xx,
                            &mut b1_gram,
                            &mut b1sq,
                            &mut rhs_s,
                            &mut rhs_l.0,
                            dm,
                        )?;
                        Ok((
                            Part3FeMeta {
                                meta,
                                cnt_s,
                                cnt_l,
                                minmax_s,
                                minmax_l,
                                sum_d,
                                sum_d2,
                                sum_raw2,
                                wsum,
                                g_xx,
                                b1_gram,
                                b1sq,
                                rhs_s,
                            },
                            rhs_l,
                        ))
                    })
                    .collect::<Result<Vec<_>, RfError>>()
            })?;
            for (pm, rl) in par_res {
                parts_meta.push(pm);
                rhs_l_chunks.push(rl);
            }
        }
    }

    let mut n_obs_tot = 0usize;
    let mut g0_tot = 0u64;
    let mut prev_last: Option<u64> = None;
    let mut all_dense0 = true;
    let mut min_s = span_s;
    let mut max_s = 0usize;
    let mut min_l = span_l;
    let mut max_l = 0usize;
    let mut sum_d = vec![0.0f64; r];
    let mut sum_d2 = vec![0.0f64; r];
    let mut sum_raw2 = vec![0.0f64; r];
    let mut wsum = vec![0.0f64; r];
    let mut g_xx = vec![0.0f64; r * r];
    let mut b1_gram = vec![0.0f64; r * r];
    let mut b1sq = vec![0.0f64; r];
    let mut rhs_s_tot = vec![0.0f64; span_s * r_pad];
    let mut cnt_s_tot = vec![0u32; span_s];
    let mut cnt_l_tot = vec![0u32; span_l];

    for p in &parts_meta {
        if p.meta.fault {
            return Ok(None);
        }
        if p.meta.n_obs == 0 {
            continue;
        }
        if p.meta.non_dense0 {
            all_dense0 = false;
        }
        if let Some(prev) = prev_last {
            if prev >= p.meta.first_fe0 {
                return Ok(None);
            }
            if p.meta.first_fe0 > prev + 1 {
                all_dense0 = false;
            }
        } else if p.meta.first_fe0 != 0 {
            all_dense0 = false;
        }
        prev_last = Some(p.meta.last_fe0);
        n_obs_tot += p.meta.n_obs;
        g0_tot += p.meta.g0;
        min_s = min_s.min(p.minmax_s[0] as usize);
        max_s = max_s.max(p.minmax_s[1] as usize);
        min_l = min_l.min(p.minmax_l[0] as usize);
        max_l = max_l.max(p.minmax_l[1] as usize);
        for (d, &v) in cnt_s_tot.iter_mut().zip(&p.cnt_s) { *d += v; }
        let lo_l = p.minmax_l[0] as usize;
        let hi_l = p.minmax_l[1] as usize;
        if lo_l <= hi_l {
            for (d, &v) in cnt_l_tot[lo_l..=hi_l].iter_mut().zip(&p.cnt_l[lo_l..=hi_l]) { *d += v; }
        }
        for (d, &v) in sum_d.iter_mut().zip(&p.sum_d) { *d += v; }
        for (d, &v) in sum_d2.iter_mut().zip(&p.sum_d2) { *d += v; }
        for (d, &v) in sum_raw2.iter_mut().zip(&p.sum_raw2) { *d += v; }
        for (d, &v) in wsum.iter_mut().zip(&p.wsum) { *d += v; }
        for (d, &v) in g_xx.iter_mut().zip(&p.g_xx) { *d += v; }
        for (d, &v) in b1_gram.iter_mut().zip(&p.b1_gram) { *d += v; }
        for (d, &v) in b1sq.iter_mut().zip(&p.b1sq) { *d += v; }
        for (d, &v) in rhs_s_tot.iter_mut().zip(&p.rhs_s) { *d += v; }
    }
    if n_obs_tot != total || g0_tot == 0 || min_s > max_s || min_l > max_l {
        return Ok(None);
    }
    if multi_io {
        // Exact ascending chunk order merge over disjoint elements for T=1..16 bitwise identity.
        const MERGE_STRIP: usize = 4096;
        let src_refs: Vec<&[f64]> = rhs_l_chunks.iter().map(|v| v.0.as_slice()).collect();
        let lo_e = min_l * r_pad;
        let hi_e = (max_l + 1) * r_pad;
        pool.install(|| {
            rhs_l_tot.0[lo_e..hi_e].par_chunks_mut(MERGE_STRIP).enumerate().for_each(|(si, dst)| {
                let off = lo_e + si * MERGE_STRIP;
                let end = off + dst.len();
                let s0 = &src_refs[0][off..end];
                dst.copy_from_slice(s0);
                for &src in &src_refs[1..] {
                    for (d, &v) in dst.iter_mut().zip(&src[off..end]) {
                        *d += v;
                    }
                }
            });
        });
    }
    if drop_singletons
        && (cnt_s_tot[min_s..=max_s].contains(&1) || cnt_l_tot[min_l..=max_l].contains(&1))
    {
        return Ok(None);
    }
    let Some(cs) = build_col_stats_from_shifted(total, r, &c0, &sum_d, &sum_d2, &sum_raw2) else {
        return Ok(None);
    };

    // SAFETY: all `total` entries of `fu0_buf`, `fu_s_buf`, `fu_l_buf`, and (when enabled) `model_buf` were written above.
    let mut fu0 = unsafe { par::assume_init(fu0_buf) };
    let mut fu_s = unsafe { par::assume_init(fu_s_buf) };
    let mut fu_l = unsafe { par::assume_init(fu_l_buf) };
    let model_vec = model_buf.map(|b| unsafe { par::assume_init(b) });

    let g0 = if all_dense0 {
        (prev_last.expect("nonempty") as u32) + 1
    } else {
        fixreg_core::factor::renumber_sorted_u32_in_place(&mut fu0, pool)
    };

    let densify_dt = |codes: &mut [u32], cnt: &[u32], min_c: usize, max_c: usize, rhs_src: &[f64], out: &mut Vec<f64>| -> u32 {
        let sp = max_c - min_c + 1;
        let first_nz = cnt[min_c..=max_c].iter().position(|&c| c > 0).expect("nonempty");
        let last_nz = cnt[min_c..=max_c].iter().rposition(|&c| c > 0).expect("nonempty");
        let mut present = 0u32;
        let mut map = vec![0u32; sp];
        for i in 0..sp {
            if cnt[min_c + i] > 0 {
                map[i] = present;
                present += 1;
                let row = min_c + i;
                out.extend_from_slice(&rhs_src[row * r_pad..row * r_pad + r]);
            }
        }
        let contiguous = present as usize == last_nz - first_nz + 1;
        if contiguous {
            let shift = (min_c + first_nz) as u32;
            if shift > 0 {
                if codes.len() <= par::CHUNK || pool.threads() <= 1 {
                    for c in codes.iter_mut() { *c -= shift; }
                } else {
                    pool.install(|| codes.par_chunks_mut(par::CHUNK).for_each(|cs| {
                        for c in cs { *c -= shift; }
                    }));
                }
            }
        } else {
            let base = min_c as u32;
            if codes.len() <= par::CHUNK || pool.threads() <= 1 {
                for c in codes.iter_mut() { *c = map[(*c - base) as usize]; }
            } else {
                pool.install(|| codes.par_chunks_mut(par::CHUNK).for_each(|cs| {
                    for c in cs { *c = map[(*c - base) as usize]; }
                }));
            }
        }
        present
    };

    let mut rhs = Vec::with_capacity((span_s + (max_l - min_l + 1)) * r);
    let g_s = densify_dt(&mut fu_s, &cnt_s_tot, min_s, max_s, &rhs_s_tot, &mut rhs);
    let g_l = densify_dt(&mut fu_l, &cnt_l_tot, min_l, max_l, &rhs_l_tot.0, &mut rhs);
    drop(rhs_l_chunks);
    drop(rhs_l_tot);

    let f_s = fixreg_core::PreencodedFactor {
        codes: fixreg_core::factor::Codes { codes: fu_s, n: g_s },
        is_sorted: false,
        pass1: Some(fixreg_core::Pass1State::Clean),
    };
    let f_l = fixreg_core::PreencodedFactor {
        codes: fixreg_core::factor::Codes { codes: fu_l, n: g_l },
        is_sorted: false,
        pass1: Some(fixreg_core::Pass1State::Clean),
    };
    let f_0 = fixreg_core::PreencodedFactor {
        codes: fixreg_core::factor::Codes { codes: fu0, n: g0 },
        is_sorted: true,
        pass1: Some(fixreg_core::Pass1State::Clean),
    };
    let mut factors = Vec::with_capacity(3);
    if small_f == 1 {
        factors.push(f_0);
        factors.push(f_s);
        factors.push(f_l);
    } else {
        factors.push(f_0);
        factors.push(f_l);
        factors.push(f_s);
    }
    ph.mark(&format!("prepare: read {total} obs (stream 3fe)"));
    let mut session = Session::prepare_preencoded_in_pool(
        total,
        factors,
        absorb,
        &[],
        None,
        fixreg_core::WeightKind::None,
        vce.clone(),
        drop_singletons,
        fixreg_core::Family::Gaussian,
        None,
        false,
        ctx,
        fixreg_core::AbsorberKind::Fast,
        pool,
    )?;
    ph.mark("prepare: session");
    if !session.all_kept() || !session.matches_3fe_layout(0, small_f, large_f, g_s as usize, g_l as usize) {
        if let Some(mb) = model_vec {
            par::recycle_f64(mb);
        }
        return Ok(None);
    }
    if let Some(model_raw) = model_vec {
        let rows = if session.row_order_is_identity() {
            model_raw
        } else {
            let cached: Vec<usize> = (1..=r).collect();
            compact_cached_block_in_pool(&session, model_raw, r, &cached, ctx.threads, parallel, pool)?
        };
        let Some(res) = session.ols_in_pool_from_pass_a_fe1_cluster(rhs, sum_raw2, wsum, b1sq, rows, cs, lay, spec, ctx, pool)? else {
            return Ok(None);
        };
        if ctx.verbose >= 2 {
            ctx.log(&format!("fixreg: stream 3fe fe1_cluster (n={total}, g0={g0}, gs={g_s}, gl={g_l})"));
        }
        ph.mark("ols: estimate");
        return Ok(Some((ObsList::Range { start: o1, len: total }, total, res, session)));
    }
    symmetrize_upper_in_place(&mut g_xx, r);
    symmetrize_upper_in_place(&mut b1_gram, r);
    let Some(res) = session.ols_in_pool_from_pass_a(rhs, sum_raw2, wsum, b1sq, g_xx, b1_gram, cs, lay, spec, ctx, pool)? else {
        return Ok(None);
    };
    if ctx.verbose >= 2 {
        ctx.log(&format!("fixreg: stream 3fe noblock (n={total}, g0={g0}, gs={g_s}, gl={g_l})"));
    }
    ph.mark("ols: estimate");
    Ok(Some((ObsList::Range { start: o1, len: total }, total, res, session)))
}

/// Fused streaming panel OLS fast path (`G2` 3-FE / `G3` 4-FE sorted-`fe0` AKM panels) directly
/// from raw Stata variables into `EisenstatSsor` without `compact`, `Structure`, or `weights`.
#[allow(clippy::too_many_arguments)]
pub fn try_stream_ols_panel_eisenstat(
    fac_vars: &[i32],
    block_vars: &[i32],
    drop_singletons: bool,
    spec: &fixreg_core::Spec,
    parallel: bool,
    io_pool: &par::Pool,
    pool: &par::Pool,
    ctx: &Ctx,
    ph: &mut crate::Phases,
) -> Result<Option<(usize, i32, fixreg_core::ols_panel::PanelOlsOut)>, RfError> {
    use fixreg_core::ols_panel::{
        PanelRole, solve_panel_eisenstat_with_xor, solve_panel_factorized_b_with_xor,
    };

    let nfac = fac_vars.len();
    let r = block_vars.len();
    let (in1, in2) = spi::in_range();
    let o1 = in1.max(1);
    let total = usize::try_from(i64::from(in2) - i64::from(o1) + 1).unwrap_or(0);
    if (nfac != 3 && nfac != 4)
        || !matches!(r, 1 | 2 | 4)
        || !(200_000..=2_500_000).contains(&total)
        || spec.want_resid
        || spec.want_d
        || spec.want_fe
        || spec.want_groupvar
    {
        return Ok(None);
    }

    let mut fac_modes = [0i32; 4];
    let mut fac_bases = [0.0f64; 4];
    let mut fac_caps = [0u32; 4];
    if !spi::probe_sample_factors(0, fac_vars, o1, in2, &mut fac_modes[..nfac], &mut fac_bases[..nfac], &mut fac_caps[..nfac])? {
        return Ok(None);
    }
    if fac_modes[0] != 1 || fac_modes[1..nfac].iter().any(|&m| m != 2) {
        return Ok(None);
    }
    let small_f = (1..nfac).min_by_key(|&f| fac_caps[f]).expect("nfac >= 3");
    let span_s = fac_caps[small_f] as usize;
    if span_s == 0 || span_s > 64 {
        return Ok(None);
    }
    let large_f: Vec<usize> = (1..nfac).filter(|&f| f != small_f).collect();
    let sum_caps: usize = large_f.iter().map(|&f| fac_caps[f] as usize).sum();
    if large_f.iter().any(|&f| fac_caps[f] == 0 || fac_caps[f] > 131_072) || sum_caps < 2_000 {
        return Ok(None);
    }
    let l1_f = large_f[0];
    let l2_f = large_f.get(1).copied();
    let span_l1 = fac_caps[l1_f] as usize;
    let span_l2 = l2_f.map(|f| fac_caps[f] as usize);

    let Some(akm) = spi::probe_akm_panel(
        o1,
        in2,
        fac_vars[0],
        fac_vars[small_f],
        fac_bases[small_f],
        fac_vars[l1_f],
        fac_bases[l1_f],
        l2_f.map(|f| (fac_vars[f], fac_bases[f])),
    )?
    else {
        return Ok(None);
    };
    let is_high_mob = l2_f.is_none()
        && span_s <= 64
        && span_l1 <= 131_072
        && akm.same * 100 < akm.probed * 10;
    let mover_cnt = akm.probed.saturating_sub(akm.same);
    if akm.probed < 32 || mover_cnt * 100 < akm.probed * 10 || (!is_high_mob && akm.same * 100 < akm.probed * 10) {
        return Ok(None);
    }

    const NC: usize = 16;
    let Some(bounds) = spi::align_fe0_chunks(fac_vars[0], o1, in2, NC, 4096)? else {
        return Ok(None);
    };
    let mut term_roles = vec![PanelRole::Large2; nfac];
    term_roles[0] = PanelRole::Fe0;
    term_roles[small_f] = PanelRole::Small;
    term_roles[l1_f] = PanelRole::Large1;
    let multi_io = parallel && io_pool.threads() > 1;
    let counts: Vec<usize> = (0..NC).map(|i| (bounds[i + 1] - bounds[i]) as usize).collect();
    let m_counts: Vec<usize> = counts.iter().map(|&c| c * r).collect();
    let mut row_bases = Vec::with_capacity(NC);
    let mut rb_acc = 0u32;
    for &c in &counts {
        row_bases.push(rb_acc);
        rb_acc += c as u32;
    }

    let tight_cap = |max_code: u32, span: usize| -> usize {
        let base = max_code as usize + 1;
        (base + (base / 8).max(64)).min(span)
    };
    let tight_s = if akm.caps_ok {
        (akm.max_s as usize + 1 + 4).min(span_s)
    } else {
        span_s
    };
    let tight_l1 = if akm.caps_ok {
        tight_cap(akm.max_l1, span_l1)
    } else {
        span_l1
    };
    let tight_l2 = span_l2.map(|sp| if akm.caps_ok { tight_cap(akm.max_l2, sp) } else { sp });
    let mut cap_s = tight_s;
    let mut cap_l1 = tight_l1;
    let mut cap_l2 = tight_l2;

    let mut seg_off_chunks_buf = par::take_u32_uninit(total)?;
    let mut fu_s_buf = par::take_u8_uninit(total)?;
    let mut fu_l1_buf = par::take_u32_uninit(total)?;
    let mut fu_l2_buf = if l2_f.is_some() { Some(par::take_u32_uninit(total)?) } else { None };
    let mut model_buf = par::take_f64_uninit(total * r)?;

    let mut metas: Vec<spi::PanelChunkOut> = Vec::with_capacity(NC);
    let (cnt_s_tot, xor_s_tot, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u, read_err, read_fault) = loop {
        let mut cnt_s_tot = vec![0u32; cap_s];
        let mut cnt_l1_u = par::take_u32_uninit(cap_l1)?;
        let mut cnt_l2_u = cap_l2.map(par::take_u32_uninit).transpose()?;
        let mut xor_s_tot = [0u32; 64];
        let mut xor_l1_u = par::take_u32_uninit(cap_l1)?;
        let mut xor_l2_u = cap_l2.map(par::take_u32_uninit).transpose()?;
        let fv_l2_arg = l2_f.zip(cap_l2).map(|(f, c)| (fac_vars[f], fac_bases[f], c as u32));
        metas.clear();

        let mut read_err: Option<RfError> = None;
        let mut read_fault = false;
        {
            let mut seg_off_it = split_sizes(&mut seg_off_chunks_buf[..total], &counts).into_iter();
            let mut fus_it = split_sizes(&mut fu_s_buf[..total], &counts).into_iter();
            let mut ful1_it = split_sizes(&mut fu_l1_buf[..total], &counts).into_iter();
            let mut ful2_vec: Vec<Option<&mut [MaybeUninit<u32>]>> = match fu_l2_buf.as_mut() {
                Some(b) => split_sizes(&mut b[..total], &counts).into_iter().map(Some).collect(),
                None => (0..NC).map(|_| None).collect(),
            };
            let mut ful2_it = ful2_vec.iter_mut();
            let mut mod_it = split_sizes(&mut model_buf[..total * r], &m_counts).into_iter();
            let slices: Vec<(
                (i32, i32),
                u32,
                &mut [MaybeUninit<u32>],
                &mut [MaybeUninit<u8>],
                &mut [MaybeUninit<u32>],
                Option<&mut [MaybeUninit<u32>]>,
                &mut [MaybeUninit<f64>],
            )> = (0..NC)
                .map(|i| {
                    (
                        (bounds[i], bounds[i + 1] - 1),
                        row_bases[i],
                        seg_off_it.next().expect("seg_off slice"),
                        fus_it.next().expect("fus slice"),
                        ful1_it.next().expect("ful1 slice"),
                        ful2_it.next().expect("ful2 slice").take(),
                        mod_it.next().expect("mod slice"),
                    )
                })
                .collect();

            if !multi_io {
                let mut cx_s_tot = [0u64; 64];
                let mut cx_l1_tot = par::take_u64_zeroed(cap_l1, io_pool)?;
                let mut cx_l2_tot = cap_l2.map(|s| par::take_u64_zeroed(s, io_pool)).transpose()?;
                for ((a, b), rbase, d0, ds, dl1, dl2, dm) in slices {
                    match spi::read_panel_raw(
                        a,
                        b,
                        fac_vars[0],
                        fac_bases[0],
                        d0,
                        fac_vars[small_f],
                        fac_bases[small_f],
                        cap_s as u32,
                        ds,
                        fac_vars[l1_f],
                        fac_bases[l1_f],
                        cap_l1 as u32,
                        dl1,
                        fv_l2_arg,
                        dl2,
                        block_vars,
                        dm,
                        rbase,
                        &mut cx_s_tot[..cap_s],
                        &mut cx_l1_tot,
                        cx_l2_tot.as_deref_mut(),
                    ) {
                        Ok(meta) => {
                            if meta.fault {
                                read_fault = true;
                                break;
                            }
                            metas.push(meta);
                        }
                        Err(e) => {
                            read_err = Some(e);
                            break;
                        }
                    }
                }
                if read_err.is_none() && !read_fault {
                    for u in 0..cap_s {
                        let v = cx_s_tot[u];
                        cnt_s_tot[u] = v as u32;
                        xor_s_tot[u] = (v >> 32) as u32;
                    }
                    for ((&v, dc), dx) in cx_l1_tot.iter().zip(&mut cnt_l1_u).zip(&mut xor_l1_u) {
                        dc.write(v as u32);
                        dx.write((v >> 32) as u32);
                    }
                    if let (Some(cx2), Some(c2_u), Some(x2_u)) = (&cx_l2_tot, cnt_l2_u.as_deref_mut(), xor_l2_u.as_deref_mut()) {
                        for ((&v, dc), dx) in cx2.iter().zip(c2_u).zip(x2_u) {
                            dc.write(v as u32);
                            dx.write((v >> 32) as u32);
                        }
                    }
                }
                par::recycle_u64(cx_l1_tot);
                if let Some(cx2) = cx_l2_tot {
                    par::recycle_u64(cx2);
                }
            } else {
                let cx1_pool = par::take_u64_uninit_batch(NC, cap_l1)?;
                let mut cx2_pool: Vec<Option<Vec<MaybeUninit<u64>>>> = match cap_l2 {
                    Some(s2) => par::take_u64_uninit_batch(NC, s2)?.into_iter().map(Some).collect(),
                    None => (0..NC).map(|_| None).collect(),
                };
                #[derive(Clone, Copy)]
                struct SyncMutPtr<T>(*mut T);
                // SAFETY: workers access strictly disjoint elements by unique index `0..len`.
                unsafe impl<T> Send for SyncMutPtr<T> {}
                // SAFETY: workers access strictly disjoint elements by unique index `0..len`.
                unsafe impl<T> Sync for SyncMutPtr<T> {}

                let mut work: Vec<_> = slices.into_iter().zip(cx1_pool).zip(cx2_pool.drain(..)).map(Some).collect();
                let n_work = work.len();
                let work_p = SyncMutPtr(work.as_mut_ptr());
                let res_chunks: Vec<(
                    Result<spi::PanelChunkOut, RfError>,
                    [u64; 64],
                    Vec<u64>,
                    Option<Vec<u64>>,
                )> = par::par_map_strided(&io_pool, n_work, |wi| {
                    let _ = &work_p;
                    // SAFETY: `wi` is uniquely owned by this worker within `0..n_work`.
                    let ((((a, b), rbase, d0, ds, dl1, dl2, dm), mut cx1_u), cx2_u) = unsafe {
                        (*work_p.0.add(wi)).take().expect("panel chunk work slot")
                    };
                    let mut cxs = [0u64; 64];
                    // SAFETY: `cx1_u` owns `cap_l1` contiguous `MaybeUninit<u64>` slots.
                    unsafe { std::ptr::write_bytes(cx1_u.as_mut_ptr(), 0, cx1_u.len()) };
                    // SAFETY: every slot of `cx1_u` was written above.
                    let mut cx1 = unsafe { par::assume_init(cx1_u) };
                    let mut cx2 = cx2_u.map(|mut c2| {
                        // SAFETY: `c2` owns `cap_l2` contiguous `MaybeUninit<u64>` slots.
                        unsafe { std::ptr::write_bytes(c2.as_mut_ptr(), 0, c2.len()) };
                        // SAFETY: every slot of `c2` was written above.
                        unsafe { par::assume_init(c2) }
                    });
                    let meta_res = spi::read_panel_raw(
                        a,
                        b,
                        fac_vars[0],
                        fac_bases[0],
                        d0,
                        fac_vars[small_f],
                        fac_bases[small_f],
                        cap_s as u32,
                        ds,
                        fac_vars[l1_f],
                        fac_bases[l1_f],
                        cap_l1 as u32,
                        dl1,
                        fv_l2_arg,
                        dl2,
                        block_vars,
                        dm,
                        rbase,
                        &mut cxs[..cap_s],
                        &mut cx1,
                        cx2.as_deref_mut(),
                    );
                    (meta_res, cxs, cx1, cx2)
                });
                let mut cxs_chunks = Vec::with_capacity(res_chunks.len());
                let mut cx1_chunks = Vec::with_capacity(res_chunks.len());
                let mut cx2_chunks = Vec::with_capacity(res_chunks.len());
                for (meta_res, cxs, cx1, cx2) in res_chunks {
                    cxs_chunks.push(cxs);
                    cx1_chunks.push(cx1);
                    if let Some(c2) = cx2 {
                        cx2_chunks.push(c2);
                    }
                    match meta_res {
                        Ok(meta) => {
                            if meta.fault {
                                read_fault = true;
                            } else if read_err.is_none() && !read_fault {
                                metas.push(meta);
                            }
                        }
                        Err(e) => {
                            if read_err.is_none() {
                                read_err = Some(e);
                            }
                        }
                    }
                }
                if read_err.is_none() && !read_fault {
                    for cxs in &cxs_chunks {
                        for u in 0..cap_s {
                            let v = cxs[u];
                            cnt_s_tot[u] += v as u32;
                            xor_s_tot[u] ^= (v >> 32) as u32;
                        }
                    }
                    let reduce_cx = |first: &[u64], rest: &[Vec<u64>], dst_c: &mut [MaybeUninit<u32>], dst_x: &mut [MaybeUninit<u32>]| {
                        for (i, ((dc, dx), &v0)) in dst_c.iter_mut().zip(dst_x.iter_mut()).zip(first).enumerate() {
                            let mut c = v0 as u32;
                            let mut x = (v0 >> 32) as u32;
                            for ch in rest {
                                let v = ch[i];
                                c += v as u32;
                                x ^= (v >> 32) as u32;
                            }
                            dc.write(c);
                            dx.write(x);
                        }
                    };
                    let first1 = &cx1_chunks[0];
                    let rest1 = &cx1_chunks[1..];
                    if let (Some(dst_c2), Some(dst_x2)) = (cnt_l2_u.as_deref_mut(), xor_l2_u.as_deref_mut()) {
                        let first2 = &cx2_chunks[0];
                        let rest2 = &cx2_chunks[1..];
                        let span2 = dst_c2.len();
                        let par1 = cap_l1 >= 16_384;
                        let par2 = span2 >= 16_384;
                        if io_pool.threads() > 1 && (par1 || par2) {
                            let n1 = if par1 { io_pool.threads().min(8).min(cap_l1.div_ceil(2048)).max(1) } else { 1 };
                            let n2 = if par2 { io_pool.threads().min(8).min(span2.div_ceil(2048)).max(1) } else { 1 };
                            let csz1 = cap_l1.div_ceil(n1);
                            let csz2 = span2.div_ceil(n2);
                            let c1_p = SyncMutPtr(cnt_l1_u.as_mut_ptr());
                            let x1_p = SyncMutPtr(xor_l1_u.as_mut_ptr());
                            let c2_p = SyncMutPtr(dst_c2.as_mut_ptr());
                            let x2_p = SyncMutPtr(dst_x2.as_mut_ptr());
                            par::par_for_strided(&io_pool, n1 + n2, |ci| {
                                let _ = (&c1_p, &x1_p, &c2_p, &x2_p);
                                let (base, end, first, rest, cp, xp) = if ci < n1 {
                                    let base = ci * csz1;
                                    (base, (base + csz1).min(cap_l1), first1, rest1, c1_p, x1_p)
                                } else {
                                    let k = ci - n1;
                                    let base = k * csz2;
                                    (base, (base + csz2).min(span2), first2, rest2, c2_p, x2_p)
                                };
                                if base >= end {
                                    return;
                                }
                                // SAFETY: `[base..end]` is disjoint across `0..n1` for `l1` and across `n1..n1 + n2` for `l2`.
                                unsafe {
                                    let dst_c = std::slice::from_raw_parts_mut(cp.0.add(base), end - base);
                                    let dst_x = std::slice::from_raw_parts_mut(xp.0.add(base), end - base);
                                    for (i, ((dc, dx), &v0)) in dst_c.iter_mut().zip(dst_x.iter_mut()).zip(&first[base..end]).enumerate() {
                                        let idx = base + i;
                                        let mut c = v0 as u32;
                                        let mut x = (v0 >> 32) as u32;
                                        for ch in rest {
                                            let v = ch[idx];
                                            c += v as u32;
                                            x ^= (v >> 32) as u32;
                                        }
                                        dc.write(c);
                                        dx.write(x);
                                    }
                                }
                            });
                        } else {
                            reduce_cx(first1, rest1, &mut cnt_l1_u, &mut xor_l1_u);
                            reduce_cx(first2, rest2, dst_c2, dst_x2);
                        }
                    } else if cap_l1 >= 16_384 && io_pool.threads() > 1 {
                        let n_parts = io_pool.threads().min(8).min(cap_l1.div_ceil(2048)).max(1);
                        let csz = cap_l1.div_ceil(n_parts);
                        let c1_p = SyncMutPtr(cnt_l1_u.as_mut_ptr());
                        let x1_p = SyncMutPtr(xor_l1_u.as_mut_ptr());
                        par::par_for_strided(&io_pool, n_parts, |ci| {
                            let _ = (&c1_p, &x1_p);
                            let base = ci * csz;
                            let end = (base + csz).min(cap_l1);
                            if base >= end {
                                return;
                            }
                            // SAFETY: `[base..end]` is disjoint across `0..n_parts` and within `0..cap_l1`.
                            unsafe {
                                let dst_c = std::slice::from_raw_parts_mut(c1_p.0.add(base), end - base);
                                let dst_x = std::slice::from_raw_parts_mut(x1_p.0.add(base), end - base);
                                for (i, ((dc, dx), &v0)) in dst_c.iter_mut().zip(dst_x.iter_mut()).zip(&first1[base..end]).enumerate() {
                                    let idx = base + i;
                                    let mut c = v0 as u32;
                                    let mut x = (v0 >> 32) as u32;
                                    for ch in rest1 {
                                        let v = ch[idx];
                                        c += v as u32;
                                        x ^= (v >> 32) as u32;
                                    }
                                    dc.write(c);
                                    dx.write(x);
                                }
                            }
                        });
                    } else {
                        reduce_cx(first1, rest1, &mut cnt_l1_u, &mut xor_l1_u);
                    }
                }
                par::recycle_u64_batch(cx1_chunks);
                if !cx2_chunks.is_empty() {
                    par::recycle_u64_batch(cx2_chunks);
                }
            }
        }
        let can_retry_full = cap_s < span_s || cap_l1 < span_l1 || cap_l2 != span_l2;
        if read_err.is_none() && read_fault && can_retry_full {
            if ctx.verbose >= 2 {
                ctx.log(&format!(
                    "fixreg: panel tight cap retry (s={cap_s}->{span_s}, l1={cap_l1}->{span_l1}, l2={cap_l2:?}->{span_l2:?})"
                ));
            }
            par::recycle_u32_uninit(cnt_l1_u);
            if let Some(c2) = cnt_l2_u {
                par::recycle_u32_uninit(c2);
            }
            par::recycle_u32_uninit(xor_l1_u);
            if let Some(x2) = xor_l2_u {
                par::recycle_u32_uninit(x2);
            }
            cap_s = span_s;
            cap_l1 = span_l1;
            cap_l2 = span_l2;
            continue;
        }
        break (cnt_s_tot, xor_s_tot, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u, read_err, read_fault);
    };

    let recycle_raw_inputs = |seg_off_chunks_buf: Vec<MaybeUninit<u32>>,
                              fu_s_buf: Vec<MaybeUninit<u8>>,
                              fu_l1_buf: Vec<MaybeUninit<u32>>,
                              fu_l2_buf: Option<Vec<MaybeUninit<u32>>>,
                              model_buf: Vec<MaybeUninit<f64>>,
                              cnt_l1_u: Vec<MaybeUninit<u32>>,
                              cnt_l2_u: Option<Vec<MaybeUninit<u32>>>,
                              xor_l1_u: Vec<MaybeUninit<u32>>,
                              xor_l2_u: Option<Vec<MaybeUninit<u32>>>| {
        par::recycle_u32_uninit(seg_off_chunks_buf);
        par::recycle_u8_uninit(fu_s_buf);
        par::recycle_u32_uninit(fu_l1_buf);
        if let Some(b) = fu_l2_buf {
            par::recycle_u32_uninit(b);
        }
        par::recycle_f64_uninit(model_buf);
        par::recycle_u32_uninit(cnt_l1_u);
        if let Some(c2) = cnt_l2_u {
            par::recycle_u32_uninit(c2);
        }
        par::recycle_u32_uninit(xor_l1_u);
        if let Some(x2) = xor_l2_u {
            par::recycle_u32_uninit(x2);
        }
    };

    if let Some(e) = read_err {
        recycle_raw_inputs(seg_off_chunks_buf, fu_s_buf, fu_l1_buf, fu_l2_buf, model_buf, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u);
        return Err(e);
    }
    if read_fault {
        recycle_raw_inputs(seg_off_chunks_buf, fu_s_buf, fu_l1_buf, fu_l2_buf, model_buf, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u);
        return Ok(None);
    }

    let mut chunk_info: Vec<(usize, usize)> = Vec::with_capacity(NC);
    let mut row_cur = 0usize;
    let mut tot_seg0 = 0usize;
    let mut prev_last: Option<u64> = None;
    let mut has_seg0_sing = false;
    for (ci, meta) in metas.iter().enumerate() {
        let len = counts[ci];
        if len > 0 {
            if let Some(prev) = prev_last {
                if prev >= meta.first_fe0 {
                    recycle_raw_inputs(seg_off_chunks_buf, fu_s_buf, fu_l1_buf, fu_l2_buf, model_buf, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u);
                    return Ok(None);
                }
            }
            prev_last = Some(meta.last_fe0);
            has_seg0_sing |= meta.has_sing0;
        }
        let n_seg = meta.n_seg0 as usize;
        chunk_info.push((row_cur, n_seg));
        tot_seg0 += n_seg;
        row_cur += len;
    }
    if row_cur != total || prev_last.is_none() || tot_seg0 == 0 {
        recycle_raw_inputs(seg_off_chunks_buf, fu_s_buf, fu_l1_buf, fu_l2_buf, model_buf, cnt_l1_u, cnt_l2_u, xor_l1_u, xor_l2_u);
        return Ok(None);
    }

    // SAFETY: `read_err.is_none() && !read_fault`, so all elements of `cnt_l*`/`xor_l*` were written during reduction.
    let cnt_l1_tot = unsafe { par::assume_init(cnt_l1_u) };
    let cnt_l2_tot = cnt_l2_u.map(|b| unsafe { par::assume_init(b) });
    let xor_l1_tot = unsafe { par::assume_init(xor_l1_u) };
    let xor_l2_tot = xor_l2_u.map(|b| unsafe { par::assume_init(b) });

    let mut seg_off_u = par::take_u32_uninit(tot_seg0 + 1)?;
    if tot_seg0 >= 65_536 && io_pool.threads() > 1 && chunk_info.len() > 1 {
        let mut dst_offs = Vec::with_capacity(chunk_info.len());
        let mut cur = 0usize;
        for &(_, n_seg) in &chunk_info {
            dst_offs.push(cur);
            cur += n_seg;
        }
        #[derive(Clone, Copy)]
        struct SyncSegPtr(*mut u32);
        // SAFETY: workers write strictly disjoint `[dst_offs[ci]..dst_offs[ci] + n_seg]` ranges.
        unsafe impl Send for SyncSegPtr {}
        // SAFETY: workers write strictly disjoint `[dst_offs[ci]..dst_offs[ci] + n_seg]` ranges.
        unsafe impl Sync for SyncSegPtr {}
        let seg_off_p = SyncSegPtr(seg_off_u.as_mut_ptr().cast::<u32>());
        let src_ref = &seg_off_chunks_buf;
        par::par_for_strided(&io_pool, chunk_info.len(), |ci| {
            let _ = &seg_off_p;
            let (row_start, n_seg) = chunk_info[ci];
            if n_seg == 0 {
                return;
            }
            let base = row_start as u32;
            let dst_off = dst_offs[ci];
            // SAFETY: `[dst_off..dst_off + n_seg]` is disjoint across `ci`, and `src_ref[row_start..row_start + n_seg]` is initialized.
            unsafe {
                let dst = seg_off_p.0.add(dst_off);
                let src = src_ref.as_ptr().add(row_start);
                for k in 0..n_seg {
                    *dst.add(k) = base + (*src.add(k)).assume_init();
                }
            }
        });
    } else {
        let mut dst_pos = 0usize;
        for &(row_start, n_seg) in &chunk_info {
            if n_seg == 0 {
                continue;
            }
            let base = row_start as u32;
            for x in &seg_off_chunks_buf[row_start..row_start + n_seg] {
                // SAFETY: C read initialized the first `n_seg` chunk-relative segment offsets.
                seg_off_u[dst_pos].write(base + unsafe { x.assume_init() });
                dst_pos += 1;
            }
        }
    }
    seg_off_u[tot_seg0].write(total as u32);
    // SAFETY: all `0..=tot_seg0` elements were written above.
    let seg_off = unsafe { par::assume_init(seg_off_u) };
    par::recycle_u32_uninit(seg_off_chunks_buf);

    // SAFETY: all `0..total` elements across every buffer were written above with no faults.
    let fu_s = unsafe { par::assume_init(fu_s_buf) };
    let fu_l1 = unsafe { par::assume_init(fu_l1_buf) };
    let fu_l2 = fu_l2_buf.map(|b| unsafe { par::assume_init(b) });
    let model = unsafe { par::assume_init(model_buf) };

    ph.mark(&format!("prepare: read {total} obs (panel)"));

    let out = if is_high_mob {
        if let Some(x2) = xor_l2_tot {
            par::recycle_u32(x2);
        }
        let out = solve_panel_factorized_b_with_xor(
            total,
            seg_off,
            fu_s,
            fu_l1,
            cnt_s_tot,
            cnt_l1_tot,
            Some(xor_s_tot),
            Some(xor_l1_tot),
            has_seg0_sing,
            model,
            r,
            &term_roles,
            drop_singletons,
            spec,
            pool,
            ctx,
        )?;
        if out.is_some() {
            ph.mark("ols: panel-factb");
        }
        out
    } else {
        let out = solve_panel_eisenstat_with_xor(
            total,
            seg_off,
            fu_s,
            fu_l1,
            fu_l2,
            cnt_s_tot,
            cnt_l1_tot,
            cnt_l2_tot,
            Some(xor_s_tot),
            Some(xor_l1_tot),
            xor_l2_tot,
            has_seg0_sing,
            model,
            r,
            &term_roles,
            drop_singletons,
            spec,
            5_000,
            pool,
            ctx,
        )?;
        if out.is_some() {
            ph.mark("ols: panel-eisenstat");
        }
        out
    };
    Ok(out.map(|o| (total, o1, o)))
}
