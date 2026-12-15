//! Safe wrappers over `c/glue.c`, the only code that calls the Stata plugin interface.
//!
//! Every function here must be called on Stata's thread, except [`read_rows`],
//! [`count_sample`] and [`read_sample`], which the parallel-read path (plan sec. 4.3) calls
//! concurrently on disjoint observation ranges.
//! Indices are 1-based (Stata convention).

use std::ffi::{CString, c_char, c_int, c_void};
use std::mem::MaybeUninit;
use std::time::{Duration, Instant};
use std::sync::Mutex;

use fixreg_core::RfError;

unsafe extern "C" {
    fn rf_set_plugin(p: *mut c_void);
    fn rf_nobs() -> c_int;
    fn rf_nvars() -> c_int;
    fn rf_in1() -> c_int;
    fn rf_in2() -> c_int;
    fn rf_ifobs(obs: c_int) -> c_int;
    fn rf_read_rows(vars: *const c_int, nv: c_int, obs: *const c_int, n: c_int, out: *mut f64, nmiss: *mut i64) -> c_int;
    fn rf_count_sample(tv: c_int, o1: c_int, o2: c_int) -> c_int;
    fn rf_read_sample(
        tv: c_int,
        col_vars: *const c_int,
        ncols: c_int,
        cols: *const *mut f64,
        block_vars: *const c_int,
        nblock: c_int,
        block: *mut f64,
        o1: c_int,
        o2: c_int,
        cap: c_int,
        obs_out: *mut c_int,
        nmiss: *mut i64,
    ) -> c_int;
    fn rf_probe_sample_factors(
        tv: c_int,
        fac_vars: *const c_int,
        nfac: c_int,
        o1: c_int,
        o2: c_int,
        modes_out: *mut c_int,
        bases_out: *mut f64,
        caps_out: *mut u32,
    ) -> c_int;
    fn rf_read_sample_fused(
        tv: c_int,
        fac_vars: *const c_int,
        nfac: c_int,
        fac_modes: *const c_int,
        fac_bases: *const f64,
        fac_caps: *const u32,
        fac_u32_out: *const *mut u32,
        fac_f64_out: *const *mut f64,
        extra_vars: *const c_int,
        nextra: c_int,
        extra_cols: *const *mut f64,
        block_vars: *const c_int,
        nblock: c_int,
        block: *mut f64,
        o1: c_int,
        o2: c_int,
        cap: c_int,
        obs_out: *mut c_int,
        write_y_flags: c_int,
        sep_mode: c_int,
        drop_singletons: c_int,
        y_flags_out: *mut u8,
        dt_cnt: *const *mut u32,
        dt_pos: *const *mut u32,
        dt_minmax: *mut u32,
        sorted_stats: *mut u64,
        nmiss_out: *mut i64,
        fault_mask_out: *mut u64,
        any_neg_y_out: *mut c_int,
        sums4_out: *mut f64,
    ) -> c_int;
    fn rf_store_num(var: c_int, obs: *const c_int, n: c_int, v: *const f64, stride: c_int) -> c_int;
    fn rf_is_str(var: c_int) -> c_int;
    fn rf_is_strl(var: c_int) -> c_int;
    fn rf_read_str(var: c_int, obs: c_int, buf: *mut c_char) -> c_int;
    fn rf_strl_len(var: c_int, obs: c_int) -> c_int;
    fn rf_read_strl(var: c_int, obs: c_int, buf: *mut c_char, cap: c_int) -> c_int;
    fn rf_scal_save(name: *const c_char, v: f64) -> c_int;
    fn rf_mat_rows(name: *const c_char) -> c_int;
    fn rf_mat_cols(name: *const c_char) -> c_int;
    fn rf_mat_store_all(name: *const c_char, rows: c_int, cols: c_int, v: *const f64) -> c_int;
    fn rf_macro_save(name: *const c_char, value: *const c_char) -> c_int;
    fn rf_display(s: *const c_char);
    fn rf_error(s: *const c_char);
    fn rf_poll_break() -> c_int;
    fn rf_align_fe0_chunks(fv0: c_int, o1: c_int, o2: c_int, nc: c_int, max_advance: c_int, bounds_out: *mut c_int) -> c_int;
    fn rf_read_row_at(vars: *const c_int, nv: c_int, obs: c_int, out: *mut f64) -> c_int;
    fn rf_stream_ols_2fe_small(
        o1: c_int,
        o2: c_int,
        fv0: c_int,
        fb0: f64,
        fv1: c_int,
        fb1: f64,
        span1: u32,
        bv: *const c_int,
        r: c_int,
        c0: *const f64,
        drop_singletons: c_int,
        n_obs_out: *mut u64,
        g0_out: *mut u64,
        first_fe0_out: *mut u64,
        last_fe0_out: *mut u64,
        fe1_cnt: *mut u32,
        uf: *mut u8,
        sum_d: *mut f64,
        sum_d2: *mut f64,
        sum_raw2: *mut f64,
        g_xx: *mut f64,
        b1_gram: *mut f64,
        s_11: *mut f64,
        rhs1: *mut f64,
        fault_out: *mut u64,
    ) -> c_int;
    fn rf_stream_ols_3fe_noblock(
        o1: c_int,
        o2: c_int,
        fv0: c_int,
        fb0: f64,
        fu0: *mut u32,
        fv_s: c_int,
        fb_s: f64,
        span_s: u32,
        fu_s: *mut u32,
        fv_l: c_int,
        fb_l: f64,
        span_l: u32,
        fu_l: *mut u32,
        bv: *const c_int,
        r: c_int,
        c0: *const f64,
        drop_singletons: c_int,
        n_obs_out: *mut u64,
        g0_out: *mut u64,
        first_fe0_out: *mut u64,
        last_fe0_out: *mut u64,
        non_dense0_out: *mut c_int,
        cnt_s: *mut u32,
        cnt_l: *mut u32,
        minmax_s: *mut u32,
        minmax_l: *mut u32,
        sum_d: *mut f64,
        sum_d2: *mut f64,
        sum_raw2: *mut f64,
        wsum: *mut f64,
        g_xx: *mut f64,
        b1_gram: *mut f64,
        b1sq: *mut f64,
        rhs_s: *mut f64,
        rhs_l: *mut f64,
        model_out: *mut f64,
        fault_out: *mut u64,
    ) -> c_int;
    fn rf_probe_akm_panel(
        o1: c_int,
        o2: c_int,
        fv0: c_int,
        fv_s: c_int,
        fv_l1: c_int,
        fv_l2: c_int,
        fb_s: f64,
        fb_l1: f64,
        fb_l2: f64,
        probed_out: *mut c_int,
        same_out: *mut c_int,
        tot_rows_out: *mut c_int,
        tot_runs_out: *mut c_int,
        max_s_out: *mut u32,
        max_l1_out: *mut u32,
        max_l2_out: *mut u32,
        caps_ok_out: *mut c_int,
        fault_out: *mut c_int,
    ) -> c_int;
    fn rf_read_panel_raw(
        o1: c_int,
        o2: c_int,
        fv0: c_int,
        fb0: f64,
        seg_off_out: *mut u32,
        fv_s: c_int,
        fb_s: f64,
        span_s: u32,
        fu_s: *mut u8,
        fv_l1: c_int,
        fb_l1: f64,
        span_l1: u32,
        fu_l1: *mut u32,
        fv_l2: c_int,
        fb_l2: f64,
        span_l2: u32,
        fu_l2: *mut u32,
        bv_in: *const c_int,
        r: c_int,
        model_out: *mut f64,
        row_base: u32,
        cx_s: *mut u64,
        cx_l1: *mut u64,
        cx_l2: *mut u64,
        n_seg0_out: *mut u64,
        first_fe0_out: *mut u64,
        last_fe0_out: *mut u64,
        has_sing0_out: *mut c_int,
        fault_out: *mut u64,
    ) -> c_int;
}

/// Buffer size for `str#` values (str2045 + terminator).
const STR_BUF: usize = 2046;

/// Largest count passed to one C call (the SPI uses `int`).
const MAX_CALL: usize = c_int::MAX as usize;

fn cstr(s: &str) -> CString {
    // Interior NULs cannot occur in names we build; replace them defensively in messages.
    CString::new(s.replace('\0', " ")).expect("no interior NUL")
}

fn rc_err(rc: c_int, what: &str) -> RfError {
    RfError::Code(rc, format!("fixreg: Stata returned r({rc}) while {what}"))
}

/// Stores the plugin table handed to `pginit`.
///
/// # Safety
/// `p` must be the `ST_plugin*` Stata passes to `pginit`.
pub unsafe fn set_plugin(p: *mut c_void) {
    unsafe { rf_set_plugin(p) }
}

pub fn nobs() -> usize {
    unsafe { rf_nobs() }.max(0) as usize
}

/// Number of variables in the `plugin call` varlist.
pub fn nvars() -> usize {
    unsafe { rf_nvars() }.max(0) as usize
}

/// `in` range (1-based, inclusive).
pub fn in_range() -> (i32, i32) {
    unsafe { (rf_in1(), rf_in2()) }
}

/// Whether observation `obs` satisfies the `if`/`in` of the call.
pub fn ifobs(obs: i32) -> bool {
    unsafe { rf_ifobs(obs) != 0 }
}

/// Row-major read `out[k * vars.len() + j] = vars[j][obs[k]]` (NaN for missing) into memory
/// that may be uninitialized; every element is written on success. Returns the number of
/// missing values read.
pub fn read_rows(vars: &[i32], obs: &[i32], out: &mut [MaybeUninit<f64>]) -> Result<u64, RfError> {
    assert!(obs.len() <= MAX_CALL);
    assert_eq!(out.len(), obs.len() * vars.len());
    if out.is_empty() {
        return Ok(0);
    }
    let mut nmiss = 0i64;
    let rc = unsafe {
        rf_read_rows(vars.as_ptr(), vars.len() as c_int, obs.as_ptr(), obs.len() as c_int, out.as_mut_ptr().cast(), &mut nmiss)
    };
    if rc != 0 { Err(rc_err(rc, "reading variables")) } else { Ok(nmiss as u64) }
}

/// Number of observations in `o1..=o2` whose `touse` value is not 0 (`touse` 0: all of them).
pub fn count_sample(touse: i32, o1: i32, o2: i32) -> Result<usize, RfError> {
    let c = unsafe { rf_count_sample(touse, o1, o2) };
    if c < 0 { Err(rc_err(-c, "reading the estimation sample")) } else { Ok(c as usize) }
}

/// Sample scan of observations `o1..=o2`: the c-th observation whose `touse` value is not 0
/// (`touse` 0: every observation; touse is not read)
/// goes to `obs_out[c]` (when `obs_out` is `Some`), the `col_vars` values to `cols[j][c]`, and
/// the `block_vars` values to row `c` of the row-major `block` (`block[c*w + j]`); NaN for missing.
/// Returns the number of observations written and missing values read.
#[allow(clippy::too_many_arguments)]
pub fn read_sample(
    touse: i32,
    col_vars: &[i32],
    block_vars: &[i32],
    o1: i32,
    o2: i32,
    obs_out: Option<&mut [MaybeUninit<i32>]>,
    cols: &mut [&mut [MaybeUninit<f64>]],
    block: &mut [MaybeUninit<f64>],
) -> Result<(usize, u64), RfError> {
    let cap = match obs_out.as_ref() {
        Some(o) => o.len(),
        None => usize::try_from(i64::from(o2) - i64::from(o1) + 1).unwrap_or(0),
    };
    let w = block_vars.len();
    assert!(
        cap <= MAX_CALL
            && cols.len() == col_vars.len()
            && cols.iter().all(|c| c.len() == cap)
            && block.len() == cap * w
    );
    let col_ptrs: Vec<*mut f64> = cols.iter_mut().map(|c| c.as_mut_ptr().cast()).collect();
    let obs_ptr = match obs_out {
        Some(o) => o.as_mut_ptr().cast(),
        None => std::ptr::null_mut(),
    };
    let mut miss: i64 = 0;
    let c = unsafe {
        rf_read_sample(
            touse,
            col_vars.as_ptr(),
            col_vars.len() as c_int,
            col_ptrs.as_ptr(),
            block_vars.as_ptr(),
            w as c_int,
            if w > 0 { block.as_mut_ptr().cast() } else { std::ptr::null_mut() },
            o1,
            o2,
            cap as c_int,
            obs_ptr,
            &mut miss,
        )
    };
    match c {
        c if c >= 0 => Ok((c as usize, miss as u64)),
        -9999 => Err(RfError::Internal("the estimation sample changed while it was read".into())),
        c => Err(rc_err(-c, "reading the estimation sample")),
    }
}

/// Probes sample factor variables over `o1..=o2`, returning `true` when at least one factor fits
/// a fast pre-encoding mode (`1` sorted `u32` or `2` direct-table `[0..caps_out[f])`).
pub fn probe_sample_factors(
    touse: i32,
    fac_vars: &[i32],
    o1: i32,
    o2: i32,
    modes_out: &mut [i32],
    bases_out: &mut [f64],
    caps_out: &mut [u32],
) -> Result<bool, RfError> {
    assert_eq!(modes_out.len(), fac_vars.len());
    assert_eq!(bases_out.len(), fac_vars.len());
    assert_eq!(caps_out.len(), fac_vars.len());
    let rc = unsafe {
        rf_probe_sample_factors(
            touse,
            fac_vars.as_ptr(),
            fac_vars.len() as c_int,
            o1,
            o2,
            modes_out.as_mut_ptr(),
            bases_out.as_mut_ptr(),
            caps_out.as_mut_ptr(),
        )
    };
    if rc < 0 { Err(rc_err(-rc, "probing sample factors")) } else { Ok(rc != 0) }
}

/// Fixed row-block size for thread-count-invariant `sums4` accumulation in [`read_sample_fused`].
pub const FUSED_SUMS4_BLK: usize = 65_536;

/// Fused sample scan output over a single observation chunk.
pub struct FusedScanOut {
    pub count: usize,
    pub nmiss: u64,
    pub fault_mask: u64,
    pub any_neg_y: bool,
    /// Per-[`FUSED_SUMS4_BLK`]-row `[sy, sy2, sx, sx2]` block sums (`4 * ceil(count / 65536)` entries).
    pub sums4_blocks: Option<Vec<f64>>,
}

#[allow(clippy::too_many_arguments)]
pub fn read_sample_fused(
    touse: i32,
    fac_vars: &[i32],
    fac_modes: &[i32],
    fac_bases: &[f64],
    fac_caps: &[u32],
    fac_u32: &mut [Option<&mut [MaybeUninit<u32>]>],
    fac_f64: &mut [Option<&mut [MaybeUninit<f64>]>],
    extra_vars: &[i32],
    extra_cols: &mut [&mut [MaybeUninit<f64>]],
    block_vars: &[i32],
    block: &mut [MaybeUninit<f64>],
    o1: i32,
    o2: i32,
    obs_out: Option<&mut [MaybeUninit<i32>]>,
    write_y_flags: bool,
    sep_mode: i32,
    drop_singletons: bool,
    mut y_flags_out: Option<&mut [MaybeUninit<u8>]>,
    dt_cnt: &mut [Option<&mut [u32]>],
    dt_pos: &mut [Option<&mut [u32]>],
    dt_minmax: &mut [u32],
    sorted_stats: &mut [u64],
) -> Result<FusedScanOut, RfError> {
    let nfac = fac_vars.len();
    let cap = match obs_out.as_ref() {
        Some(o) => o.len(),
        None => usize::try_from(i64::from(o2) - i64::from(o1) + 1).unwrap_or(0),
    };
    let w = block_vars.len();
    assert!(
        nfac <= 16
            && extra_vars.len() <= 16
            && w <= 32
            && cap <= MAX_CALL
            && fac_modes.len() == nfac
            && fac_bases.len() == nfac
            && fac_caps.len() == nfac
            && fac_u32.len() == nfac
            && fac_f64.len() == nfac
            && extra_cols.len() == extra_vars.len()
            && extra_cols.iter().all(|c| c.len() == cap)
            && block.len() == cap * w
            && dt_cnt.len() == nfac
            && dt_pos.len() == nfac
            && dt_minmax.len() == 2 * nfac
            && sorted_stats.len() == 8 * nfac
    );
    let fac_u32_ptrs: Vec<*mut u32> = fac_u32
        .iter_mut()
        .map(|o| o.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr().cast()))
        .collect();
    let fac_f64_ptrs: Vec<*mut f64> = fac_f64
        .iter_mut()
        .map(|o| o.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr().cast()))
        .collect();
    let extra_ptrs: Vec<*mut f64> = extra_cols.iter_mut().map(|c| c.as_mut_ptr().cast()).collect();
    let dt_cnt_ptrs: Vec<*mut u32> = dt_cnt
        .iter_mut()
        .map(|o| o.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()))
        .collect();
    let dt_pos_ptrs: Vec<*mut u32> = dt_pos
        .iter_mut()
        .map(|o| o.as_mut().map_or(std::ptr::null_mut(), |s| s.as_mut_ptr()))
        .collect();
    let obs_ptr = obs_out.map_or(std::ptr::null_mut(), |o| o.as_mut_ptr().cast());
    let y_flags_ptr = y_flags_out.as_mut().map_or(std::ptr::null_mut(), |y| y.as_mut_ptr().cast());
    let mut miss: i64 = 0;
    let mut fault: u64 = 0;
    let mut any_neg: c_int = 0;
    let want_sums4 = touse == 0 && sep_mode == 1 && w == 2 && cap > 0;
    let n_sum_blks = if want_sums4 { cap.div_ceil(FUSED_SUMS4_BLK) } else { 0 };
    let mut sums4_blks = if want_sums4 { vec![f64::NAN; n_sum_blks * 4] } else { Vec::new() };
    let c = unsafe {
        rf_read_sample_fused(
            touse,
            fac_vars.as_ptr(),
            nfac as c_int,
            fac_modes.as_ptr(),
            fac_bases.as_ptr(),
            fac_caps.as_ptr(),
            fac_u32_ptrs.as_ptr(),
            fac_f64_ptrs.as_ptr(),
            extra_vars.as_ptr(),
            extra_vars.len() as c_int,
            extra_ptrs.as_ptr(),
            block_vars.as_ptr(),
            w as c_int,
            if w > 0 { block.as_mut_ptr().cast() } else { std::ptr::null_mut() },
            o1,
            o2,
            cap as c_int,
            obs_ptr,
            c_int::from(write_y_flags),
            sep_mode as c_int,
            c_int::from(drop_singletons),
            y_flags_ptr,
            dt_cnt_ptrs.as_ptr(),
            dt_pos_ptrs.as_ptr(),
            dt_minmax.as_mut_ptr(),
            sorted_stats.as_mut_ptr(),
            &mut miss,
            &mut fault,
            &mut any_neg,
            if want_sums4 { sums4_blks.as_mut_ptr() } else { std::ptr::null_mut() },
        )
    };
    let sums4_opt = if want_sums4 && sums4_blks.iter().all(|v| v.is_finite()) { Some(sums4_blks) } else { None };
    match c {
        c if c >= 0 => Ok(FusedScanOut {
            count: c as usize,
            nmiss: miss as u64,
            fault_mask: fault,
            any_neg_y: any_neg != 0,
            sums4_blocks: sums4_opt,
        }),
        -9999 => Err(RfError::Internal("the estimation sample changed while it was read".into())),
        c => Err(rc_err(-c, "reading the estimation sample")),
    }
}

/// `var[obs[k]] = v[k * stride]` (NaN stored as missing).
pub fn store_num(var: i32, obs: &[i32], v: &[f64], stride: usize) -> Result<(), RfError> {
    assert!(stride >= 1 && obs.len() <= MAX_CALL);
    if obs.is_empty() {
        return Ok(());
    }
    assert!(v.len() > (obs.len() - 1) * stride);
    let rc = unsafe { rf_store_num(var, obs.as_ptr(), obs.len() as c_int, v.as_ptr(), stride as c_int) };
    if rc != 0 { Err(rc_err(rc, "storing a variable")) } else { Ok(()) }
}

pub fn is_str(var: i32) -> bool {
    unsafe { rf_is_str(var) != 0 }
}

pub fn is_strl(var: i32) -> bool {
    unsafe { rf_is_strl(var) != 0 }
}

/// Appends the string value of `var[obs]` (str# or strL) to `out`.
pub fn read_str_into(var: i32, obs: i32, strl: bool, out: &mut Vec<u8>, buf: &mut Vec<u8>) -> Result<(), RfError> {
    if strl {
        let len = unsafe { rf_strl_len(var, obs) };
        if len < 0 {
            return Err(RfError::InvalidInput("fixreg: binary strL values cannot be used as factors".into()));
        }
        let len = len as usize;
        buf.clear();
        buf.resize(len + 1, 0);
        let rc = unsafe { rf_read_strl(var, obs, buf.as_mut_ptr().cast(), (len + 1) as c_int) };
        if rc < 0 {
            return Err(rc_err(-rc, "reading a strL variable"));
        }
        let end = buf[..len].iter().position(|&b| b == 0).unwrap_or(len);
        out.extend_from_slice(&buf[..end]);
    } else {
        buf.clear();
        buf.resize(STR_BUF, 0);
        let len = unsafe { rf_read_str(var, obs, buf.as_mut_ptr().cast()) };
        if len < 0 {
            return Err(rc_err(-len, "reading a string variable"));
        }
        out.extend_from_slice(&buf[..len as usize]);
    }
    Ok(())
}

/// Saves Stata scalar `name` (NaN -> missing).
pub fn scal_save(name: &str, v: f64) -> Result<(), RfError> {
    let c = cstr(name);
    let rc = unsafe { rf_scal_save(c.as_ptr(), v) };
    if rc != 0 { Err(rc_err(rc, &format!("saving scalar {name}"))) } else { Ok(()) }
}

/// Dimensions of an existing Stata matrix (non-positive when it does not exist).
pub fn mat_dims(name: &str) -> (i32, i32) {
    let c = cstr(name);
    unsafe { (rf_mat_rows(c.as_ptr()), rf_mat_cols(c.as_ptr())) }
}

/// Fills an existing `rows x cols` Stata matrix from a row-major block (NaN -> missing).
pub fn mat_store(name: &str, rows: usize, cols: usize, data: &[f64]) -> Result<(), RfError> {
    assert_eq!(data.len(), rows * cols);
    let c = cstr(name);
    let rc = unsafe { rf_mat_store_all(c.as_ptr(), rows as c_int, cols as c_int, data.as_ptr()) };
    if rc != 0 { Err(rc_err(rc, &format!("storing matrix {name}"))) } else { Ok(()) }
}

/// Sets local macro `name` in the program that ran `plugin call`.
pub fn local_save(name: &str, value: &str) -> Result<(), RfError> {
    let n = cstr(&format!("_{name}"));
    let v = cstr(value);
    let rc = unsafe { rf_macro_save(n.as_ptr(), v.as_ptr()) };
    if rc != 0 { Err(rc_err(rc, &format!("saving local {name}"))) } else { Ok(()) }
}

/// Prints SMCL text in the Results window (no newline added) and flushes.
pub fn display(s: &str) {
    // The SPI's output buffer is finite; print long text in pieces cut at char boundaries.
    const PIECE: usize = 2000;
    let mut rest = s;
    while !rest.is_empty() {
        let mut cut = rest.len().min(PIECE);
        while !rest.is_char_boundary(cut) {
            cut -= 1;
        }
        let c = cstr(&rest[..cut]);
        unsafe { rf_display(c.as_ptr()) };
        rest = &rest[cut..];
    }
}

/// Prints an error message (red) in the Results window.
pub fn error(s: &str) {
    let c = cstr(s);
    unsafe { rf_error(c.as_ptr()) };
}

static LAST_POLL: Mutex<Option<Instant>> = Mutex::new(None);

/// Polls Stata for Break at most every 50 ms (the poll lets Stata process GUI events).
pub fn break_pressed() -> bool {
    let now = Instant::now();
    {
        let mut last = LAST_POLL.lock().unwrap_or_else(|e| e.into_inner());
        if last.is_some_and(|t| now.duration_since(t) < Duration::from_millis(50)) {
            return false;
        }
        *last = Some(now);
    }
    unsafe { rf_poll_break() != 0 }
}

/// Aligns `nc + 1` observation boundaries across `[o1, o2]` to segment boundaries of sorted
/// variable `fv0`, returning `Some(bounds)` or `None` when missing/unsorted/advance-cap occurs.
pub fn align_fe0_chunks(fv0: i32, o1: i32, o2: i32, nc: usize, max_advance: usize) -> Result<Option<Vec<i32>>, RfError> {
    if nc == 0 || o2 < o1 {
        return Ok(None);
    }
    let mut bounds = vec![0i32; nc + 1];
    let rc = unsafe { rf_align_fe0_chunks(fv0, o1, o2, nc as c_int, max_advance as c_int, bounds.as_mut_ptr()) };
    if rc < 0 {
        Err(rc_err(-rc, "aligning chunk boundaries"))
    } else if rc == 0 {
        Ok(None)
    } else {
        Ok(Some(bounds))
    }
}

/// Reads `vars` at a single observation `obs`; returns `Ok(None)` if any value is missing.
pub fn read_row_at(vars: &[i32], obs: i32) -> Result<Option<Vec<f64>>, RfError> {
    let mut out = vec![0.0f64; vars.len()];
    let rc = unsafe { rf_read_row_at(vars.as_ptr(), vars.len() as c_int, obs, out.as_mut_ptr()) };
    if rc < 0 {
        Err(rc_err(-rc, "reading reference observation"))
    } else if rc == 0 {
        Ok(None)
    } else {
        Ok(Some(out))
    }
}

/// Output metadata of a single chunk from [`stream_ols_2fe_small`].
pub struct Stream2FeChunkOut {
    pub n_obs: usize,
    pub g0: u64,
    pub first_fe0: u64,
    pub last_fe0: u64,
    pub fault: bool,
}

/// Streams chunk `o1..=o2` directly into unweighted 2-FE small-block Schur-Gram accumulators.
#[allow(clippy::too_many_arguments)]
pub fn stream_ols_2fe_small(
    o1: i32,
    o2: i32,
    fv0: i32,
    fb0: f64,
    fv1: i32,
    fb1: f64,
    span1: u32,
    bv: &[i32],
    c0: &[f64],
    drop_singletons: bool,
    fe1_cnt: &mut [u32],
    uf: &mut [u8],
    sum_d: &mut [f64],
    sum_d2: &mut [f64],
    sum_raw2: &mut [f64],
    g_xx: &mut [f64],
    b1_gram: &mut [f64],
    s_11: &mut [f64],
    rhs1: &mut [f64],
) -> Result<Stream2FeChunkOut, RfError> {
    let r = bv.len();
    let sp = span1 as usize;
    assert!(
        r >= 1
            && r <= 12
            && sp >= 1
            && sp <= 64
            && c0.len() == r
            && fe1_cnt.len() == sp
            && uf.len() == 64
            && sum_d.len() == r
            && sum_d2.len() == r
            && sum_raw2.len() == r
            && g_xx.len() == r * r
            && b1_gram.len() == r * r
            && s_11.len() == sp * sp
            && rhs1.len() == sp * r
    );
    let (mut n_obs, mut g0, mut first_fe0, mut last_fe0, mut fault) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let rc = unsafe {
        rf_stream_ols_2fe_small(
            o1,
            o2,
            fv0,
            fb0,
            fv1,
            fb1,
            span1,
            bv.as_ptr(),
            r as c_int,
            c0.as_ptr(),
            c_int::from(drop_singletons),
            &mut n_obs,
            &mut g0,
            &mut first_fe0,
            &mut last_fe0,
            fe1_cnt.as_mut_ptr(),
            uf.as_mut_ptr(),
            sum_d.as_mut_ptr(),
            sum_d2.as_mut_ptr(),
            sum_raw2.as_mut_ptr(),
            g_xx.as_mut_ptr(),
            b1_gram.as_mut_ptr(),
            s_11.as_mut_ptr(),
            rhs1.as_mut_ptr(),
            &mut fault,
        )
    };
    if rc < 0 {
        Err(rc_err(-rc, "streaming 2FE OLS chunk"))
    } else {
        Ok(Stream2FeChunkOut { n_obs: n_obs as usize, g0, first_fe0, last_fe0, fault: fault != 0 })
    }
}

/// Output metadata of a single chunk from [`stream_ols_3fe_noblock`].
pub struct Stream3FeChunkOut {
    pub n_obs: usize,
    pub g0: u64,
    pub first_fe0: u64,
    pub last_fe0: u64,
    pub non_dense0: bool,
    pub fault: bool,
}

/// Streams chunk `o1..=o2` writing ONLY `fu0, fu_s, fu_l` plus Pass-A / RHS / Gram aggregates.
#[allow(clippy::too_many_arguments)]
pub fn stream_ols_3fe_noblock(
    o1: i32,
    o2: i32,
    fv0: i32,
    fb0: f64,
    fu0: &mut [MaybeUninit<u32>],
    fv_s: i32,
    fb_s: f64,
    span_s: u32,
    fu_s: &mut [MaybeUninit<u32>],
    fv_l: i32,
    fb_l: f64,
    span_l: u32,
    fu_l: &mut [MaybeUninit<u32>],
    bv: &[i32],
    c0: &[f64],
    drop_singletons: bool,
    cnt_s: &mut [u32],
    cnt_l: &mut [u32],
    minmax_s: &mut [u32; 2],
    minmax_l: &mut [u32; 2],
    sum_d: &mut [f64],
    sum_d2: &mut [f64],
    sum_raw2: &mut [f64],
    wsum: &mut [f64],
    g_xx: &mut [f64],
    b1_gram: &mut [f64],
    b1sq: &mut [f64],
    rhs_s: &mut [f64],
    rhs_l: &mut [f64],
    model_out: Option<&mut [MaybeUninit<f64>]>,
) -> Result<Stream3FeChunkOut, RfError> {
    let want = usize::try_from(i64::from(o2) - i64::from(o1) + 1).unwrap_or(0);
    let r = bv.len();
    let r_pad = if r < 4 { r } else if r <= 4 { 4 } else if r <= 8 { 8 } else { 12 };
    let ss = span_s as usize;
    let sl = span_l as usize;
    assert!(
        r >= 1
            && r <= 12
            && ss >= 1
            && ss <= 64
            && sl >= 1
            && sl <= 131_072
            && fu0.len() == want
            && fu_s.len() == want
            && fu_l.len() == want
            && c0.len() == r
            && cnt_s.len() == ss
            && cnt_l.len() == sl
            && sum_d.len() == r
            && sum_d2.len() == r
            && sum_raw2.len() == r
            && wsum.len() == r
            && g_xx.len() == r * r
            && b1_gram.len() == r * r
            && b1sq.len() == r
            && rhs_s.len() == ss * r_pad
            && rhs_l.len() == sl * r_pad
            && model_out.as_ref().is_none_or(|m| m.len() == want * r)
    );
    let model_ptr: *mut f64 = match model_out {
        Some(m) => m.as_mut_ptr().cast(),
        None => std::ptr::null_mut(),
    };
    let (mut n_obs, mut g0, mut first_fe0, mut last_fe0, mut non_dense0, mut fault) = (0u64, 0u64, 0u64, 0u64, 0 as c_int, 0u64);
    let rc = unsafe {
        rf_stream_ols_3fe_noblock(
            o1,
            o2,
            fv0,
            fb0,
            fu0.as_mut_ptr().cast(),
            fv_s,
            fb_s,
            span_s,
            fu_s.as_mut_ptr().cast(),
            fv_l,
            fb_l,
            span_l,
            fu_l.as_mut_ptr().cast(),
            bv.as_ptr(),
            r as c_int,
            c0.as_ptr(),
            c_int::from(drop_singletons),
            &mut n_obs,
            &mut g0,
            &mut first_fe0,
            &mut last_fe0,
            &mut non_dense0,
            cnt_s.as_mut_ptr(),
            cnt_l.as_mut_ptr(),
            minmax_s.as_mut_ptr(),
            minmax_l.as_mut_ptr(),
            sum_d.as_mut_ptr(),
            sum_d2.as_mut_ptr(),
            sum_raw2.as_mut_ptr(),
            wsum.as_mut_ptr(),
            g_xx.as_mut_ptr(),
            b1_gram.as_mut_ptr(),
            b1sq.as_mut_ptr(),
            rhs_s.as_mut_ptr(),
            rhs_l.as_mut_ptr(),
            model_ptr,
            &mut fault,
        )
    };
    if rc < 0 {
        Err(rc_err(-rc, "streaming 3FE OLS chunk"))
    } else {
        Ok(Stream3FeChunkOut {
            n_obs: n_obs as usize,
            g0,
            first_fe0,
            last_fe0,
            non_dense0: non_dense0 != 0,
            fault: fault != 0,
        })
    }
}

/// Result of [`probe_akm_panel`].
#[derive(Clone, Copy, Debug)]
pub struct AkmProbeOut {
    pub probed: usize,
    pub same: usize,
    pub max_s: u32,
    pub max_l1: u32,
    pub max_l2: u32,
    pub caps_ok: bool,
}

/// Fast 256-segment AKM mover-stayer, run, and tight-capacity probe on sorted `fv0`.
#[allow(clippy::too_many_arguments)]
pub fn probe_akm_panel(
    o1: i32,
    o2: i32,
    fv0: i32,
    fv_s: i32,
    fb_s: f64,
    fv_l1: i32,
    fb_l1: f64,
    fv_l2: Option<(i32, f64)>,
) -> Result<Option<AkmProbeOut>, RfError> {
    let (v_l2, b_l2) = fv_l2.unwrap_or((0, 0.0));
    let (mut probed, mut same, mut tot_rows, mut tot_runs) = (0 as c_int, 0 as c_int, 0 as c_int, 0 as c_int);
    let (mut max_s, mut max_l1, mut max_l2, mut caps_ok, mut fault) = (0u32, 0u32, 0u32, 0 as c_int, 0 as c_int);
    let rc = unsafe {
        rf_probe_akm_panel(
            o1,
            o2,
            fv0,
            fv_s,
            fv_l1,
            v_l2,
            fb_s,
            fb_l1,
            b_l2,
            &mut probed,
            &mut same,
            &mut tot_rows,
            &mut tot_runs,
            &mut max_s,
            &mut max_l1,
            &mut max_l2,
            &mut caps_ok,
            &mut fault,
        )
    };
    if rc < 0 {
        Err(rc_err(-rc, "probing AKM panel structure"))
    } else if fault != 0 {
        Ok(None)
    } else {
        Ok(Some(AkmProbeOut {
            probed: probed as usize,
            same: same as usize,
            max_s,
            max_l1,
            max_l2,
            caps_ok: caps_ok != 0,
        }))
    }
}

/// Output metadata of a single chunk from [`read_panel_raw`].
pub struct PanelChunkOut {
    pub n_seg0: u64,
    pub first_fe0: u64,
    pub last_fe0: u64,
    pub has_sing0: bool,
    pub fault: bool,
}

/// Reads raw factor codes (`fu_s: u8`, `fu_l1`, optional `fu_l2`), chunk-relative `seg_off_chunk`,
/// and model columns for `o1..=o2`.
#[allow(clippy::too_many_arguments)]
pub fn read_panel_raw(
    o1: i32,
    o2: i32,
    fv0: i32,
    fb0: f64,
    seg_off_chunk: &mut [MaybeUninit<u32>],
    fv_s: i32,
    fb_s: f64,
    span_s: u32,
    fu_s: &mut [MaybeUninit<u8>],
    fv_l1: i32,
    fb_l1: f64,
    span_l1: u32,
    fu_l1: &mut [MaybeUninit<u32>],
    fv_l2: Option<(i32, f64, u32)>,
    fu_l2: Option<&mut [MaybeUninit<u32>]>,
    bv: &[i32],
    model_out: &mut [MaybeUninit<f64>],
    row_base: u32,
    cx_s: &mut [u64],
    cx_l1: &mut [u64],
    mut cx_l2: Option<&mut [u64]>,
) -> Result<PanelChunkOut, RfError> {
    let want = usize::try_from(i64::from(o2) - i64::from(o1) + 1).unwrap_or(0);
    let r = bv.len();
    assert!(
        (1..=4).contains(&r)
            && (1..=64).contains(&span_s)
            && (1..=131_072).contains(&span_l1)
            && seg_off_chunk.len() == want
            && fu_s.len() == want
            && fu_l1.len() == want
            && model_out.len() == want * r
            && cx_s.len() == span_s as usize
            && cx_l1.len() == span_l1 as usize
    );
    let (v_l2, b_l2, s_l2, l2_ptr, cx2_ptr) = match (fv_l2, fu_l2, cx_l2.as_mut()) {
        (Some((v, b, s)), Some(buf), Some(cx2)) => {
            assert!((1..=131_072).contains(&s) && buf.len() == want && cx2.len() == s as usize);
            (v, b, s, buf.as_mut_ptr().cast::<u32>(), cx2.as_mut_ptr())
        }
        (None, None, None) => (0, 0.0, 0, std::ptr::null_mut(), std::ptr::null_mut()),
        _ => panic!("inconsistent l2 arguments to read_panel_raw"),
    };
    let (mut n_seg0, mut first_fe0, mut last_fe0, mut has_sing0, mut fault) = (0u64, 0u64, 0u64, 0 as c_int, 0u64);
    let rc = unsafe {
        rf_read_panel_raw(
            o1,
            o2,
            fv0,
            fb0,
            seg_off_chunk.as_mut_ptr().cast(),
            fv_s,
            fb_s,
            span_s,
            fu_s.as_mut_ptr().cast(),
            fv_l1,
            fb_l1,
            span_l1,
            fu_l1.as_mut_ptr().cast(),
            v_l2,
            b_l2,
            s_l2,
            l2_ptr,
            bv.as_ptr(),
            r as c_int,
            model_out.as_mut_ptr().cast(),
            row_base,
            cx_s.as_mut_ptr(),
            cx_l1.as_mut_ptr(),
            cx2_ptr,
            &mut n_seg0,
            &mut first_fe0,
            &mut last_fe0,
            &mut has_sing0,
            &mut fault,
        )
    };
    if rc < 0 {
        Err(rc_err(-rc, "reading raw panel chunk"))
    } else {
        Ok(PanelChunkOut {
            n_seg0,
            first_fe0,
            last_fe0,
            has_sing0: has_sing0 != 0,
            fault: fault != 0,
        })
    }
}
