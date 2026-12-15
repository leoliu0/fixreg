//! `cmd=prepare`: fix the sample, build the session, zero touse for dropped observations.

use fixreg_core::{AbsorbTerm, AbsorberKind, Ctx, Family, FactorValues, Prep, RfError, Session, Vce, WeightKind};

use crate::args::{self, Args};
use crate::store::{self, Stored};
use crate::{Phases, SERIALIO_DEFAULT, check_nvars, io, spi, with_ctx};

pub(crate) enum RawFactor {
    Num(Vec<f64>),
    Str(Vec<u8>, Vec<u32>),
}

/// Validated Stata variable positions and types for building a [`Session`].
pub(crate) struct PrepVars {
    pub factype: String,
    pub nslope: usize,
    pub has_w: bool,
    pub col_vars: Vec<i32>,
    pub block_vars: Vec<i32>,
    pub touse_var: i32,
}

/// Validates factor/slope/weight/model variable types in Stata and builds read lists.
pub(crate) fn collect_prep_vars(factype: &str, nfac: usize, nslope: usize, has_w: bool, nmodel: usize) -> Result<PrepVars, RfError> {
    if factype.len() != nfac || factype.bytes().any(|c| c != b'n' && c != b's') {
        return Err(RfError::InvalidInput("fixreg plugin: factype must have one n|s per factor".into()));
    }
    let nvars = nfac + nslope + usize::from(has_w) + nmodel + 1;
    check_nvars(nvars)?;
    let touse_var = nvars as i32;
    if spi::is_str(touse_var) {
        return Err(RfError::InvalidInput("fixreg plugin: touse must be numeric".into()));
    }
    let mut col_vars = Vec::with_capacity(nvars);
    for (f, t) in factype.bytes().enumerate() {
        let var = f as i32 + 1;
        let is_str = spi::is_str(var);
        if is_str != (t == b's') {
            return Err(RfError::InvalidInput(format!(
                "fixreg plugin: factor {} is {} but factype says {}",
                f + 1,
                if is_str { "string" } else { "numeric" },
                t as char
            )));
        }
        if !is_str {
            col_vars.push(var);
        }
    }
    let nlead = nslope + usize::from(has_w);
    let extras = (0..nslope).map(|_| "slope").chain(has_w.then_some("weight")).chain((0..nmodel).map(|_| "model"));
    let mut block_vars = Vec::with_capacity(nmodel);
    for (i, what) in extras.enumerate() {
        let var = (nfac + i + 1) as i32;
        if spi::is_str(var) {
            return Err(RfError::InvalidInput(format!("fixreg plugin: {what} variable must be numeric")));
        }
        if i < nlead { col_vars.push(var) } else { block_vars.push(var) }
    }
    Ok(PrepVars {
        factype: factype.to_string(),
        nslope,
        has_w,
        col_vars,
        block_vars,
        touse_var,
    })
}

pub(crate) fn total_in_range() -> usize {
    let (in1, in2) = spi::in_range();
    usize::try_from(i64::from(in2) - i64::from(in1.max(1)) + 1).unwrap_or(0)
}

/// Reads numeric and string inputs, drops missing/empty rows, and prepares a [`Session`] inside `pool`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_and_prepare_in_pool(
    vars: &PrepVars,
    absorb: Vec<AbsorbTerm>,
    wtype: WeightKind,
    vce: Vce,
    drop_singletons: bool,
    family: Family,
    sep_fe: bool,
    read_touse: bool,
    kind: AbsorberKind,
    wb_cluster: Option<&[usize]>,
    ctx: &Ctx,
    parallel: bool,
    pool: &fixreg_core::par::Pool,
    ph: &mut Phases,
) -> Result<(io::ObsList, usize, Vec<f64>, Vec<i32>, Session, bool, Option<[f64; 4]>), RfError> {
    let scan_touse = if read_touse { vars.touse_var } else { 0 };
    let io_pool = if parallel { pool } else { &fixreg_core::par::Pool::serial() };
    let nfac = vars.factype.len();
    let use_fused = !vars.factype.contains('s')
        && nfac > 0
        && nfac <= 16
        && vce.time_vars().is_none()
        && wb_cluster.is_none()
        && !(wtype == WeightKind::Fweight && sep_fe);
    if use_fused {
        let (fac_vars, extra_vars) = vars.col_vars.split_at(nfac);
        if let Some(fused) = io::read_sample_fused_in_pool(
            scan_touse,
            fac_vars,
            extra_vars,
            &vars.block_vars,
            family,
            sep_fe,
            wtype,
            drop_singletons,
            ctx.threads,
            parallel,
            io_pool,
            pool,
        )? {
            let io::FusedSample { obs, factors, mut extra_cols, block: model, width, y_flags, any_neg_y, all_sums4 } = fused;
            let n = obs.len();
            let slopes: Vec<Vec<f64>> = extra_cols.drain(..vars.nslope).collect();
            let weights = if vars.has_w { extra_cols.pop() } else { None };
            ph.mark(&format!("prepare: read {n} obs"));
            let slope_slices: Vec<&[f64]> = slopes.iter().map(Vec::as_slice).collect();
            let session = Session::prepare_preencoded_in_pool(
                n,
                factors,
                &absorb,
                &slope_slices,
                weights.as_deref(),
                wtype,
                vce,
                drop_singletons,
                family,
                y_flags,
                sep_fe,
                ctx,
                kind,
                pool,
            )?;
            for s in slopes {
                fixreg_core::par::recycle_f64(s);
            }
            if let Some(w) = weights {
                fixreg_core::par::recycle_f64(w);
            }
            let neg_y_kept = if any_neg_y {
                if session.all_kept() {
                    model.chunks_exact(width).any(|row| row[0] < 0.0)
                } else {
                    session.keep().iter().enumerate().any(|(i, &k)| k && model[i * width] < 0.0)
                }
            } else {
                false
            };
            return Ok((obs, n, model, Vec::new(), session, neg_y_kept, all_sums4));
        }
    }
    let (mut sample, nmiss) = io::read_sample_in_pool(scan_touse, &vars.col_vars, &vars.block_vars, ctx.threads, parallel, io_pool)?;
    ctx.check()?;
    // A missing value of any factor, slope, weight or model variable excludes the
    // observation (the ado leaves these to the plugin: protocol); touse is zeroed below.
    let mut dropped = if nmiss > 0 {
        let keep = sample.complete_rows();
        sample.drop_rows(&keep)
    } else {
        Vec::new()
    };
    let mut strs = Vec::new();
    for (f, t) in vars.factype.bytes().enumerate() {
        if t == b's' {
            strs.push(io::read_strings(f as i32 + 1, &sample.obs)?);
            ctx.check()?;
        }
    }
    if let Some(keep) = io::nonempty_rows(&strs) {
        for (b, o) in &mut strs {
            io::drop_strings(b, o, &keep);
        }
        dropped.extend(sample.drop_rows(&keep));
    }
    let io::Sample { obs, cols, block: model, width } = sample;
    let n = obs.len();
    let mut cols = cols.into_iter();
    let mut strs = strs.into_iter();
    let raw: Vec<RawFactor> = vars
        .factype
        .bytes()
        .map(|t| {
            if t == b's' {
                let (b, o) = strs.next().expect("one value list per string factor");
                RawFactor::Str(b, o)
            } else {
                RawFactor::Num(cols.next().expect("one column per numeric factor"))
            }
        })
        .collect();
    let slopes: Vec<Vec<f64>> = cols.by_ref().take(vars.nslope).collect();
    let weights = if vars.has_w { cols.next() } else { None };
    // GLM: the depvar (model variable 1, column 0 of `model`) is extracted in memory for the separation rule.
    let (y_sep, y_flags, any_neg_y): (Option<Vec<f64>>, Option<Vec<u8>>, bool) = if family != Family::Gaussian {
        if wtype != WeightKind::Fweight {
            let (flags, any_neg) =
                extract_y_col_in_pool(&model, n, width, pool, fixreg_core::par::alloc_uninit::<u8>(n)?, fixreg_core::encode_y_sep_flag);
            if family == Family::Poisson && any_neg {
                // Negative Poisson y needs the serial f64 path for exact group sums; drop 1B flags and read y.
                drop(flags);
                let (ys, _) = extract_y_col_in_pool(&model, n, width, pool, fixreg_core::par::take_f64_uninit(n)?, |v| v);
                (Some(ys), None, true)
            } else {
                (None, Some(flags), any_neg)
            }
        } else {
            let (ys, any_neg) = extract_y_col_in_pool(&model, n, width, pool, fixreg_core::par::take_f64_uninit(n)?, |v| v);
            (Some(ys), None, any_neg)
        }
    } else {
        (None, None, false)
    };
    ph.mark(&format!("prepare: read {n} obs"));

    let prep = Prep {
        n,
        factors: raw
            .iter()
            .map(|r| match r {
                RawFactor::Num(v) => FactorValues::Num(v),
                RawFactor::Str(b, o) => FactorValues::Str { bytes: b, offsets: o },
            })
            .collect(),
        absorb,
        slope_vars: slopes.iter().map(Vec::as_slice).collect(),
        weights: weights.as_deref(),
        weight_kind: wtype,
        vce,
        drop_singletons,
        family,
        y_for_sep: y_sep.as_deref(),
        sep_fe,
    };
    let mut session = match y_flags {
        Some(flags) => Session::prepare_with_y_flags_in_pool(prep, flags, ctx, kind, pool)?,
        None => Session::prepare_with_in_pool(prep, ctx, kind, pool)?,
    };
    if let Some(bc_idx) = wb_cluster {
        let bc_vals: Vec<FactorValues> = bc_idx
            .iter()
            .map(|&f| match &raw[f] {
                RawFactor::Num(v) => FactorValues::Num(v),
                RawFactor::Str(b, o) => FactorValues::Str { bytes: b, offsets: o },
            })
            .collect();
        session.set_wb_cluster_in_pool(&bc_vals, pool)?;
    }
    for r in raw {
        if let RawFactor::Num(v) = r {
            fixreg_core::par::recycle_f64(v);
        }
    }
    for s in slopes {
        fixreg_core::par::recycle_f64(s);
    }
    if let Some(w) = weights {
        fixreg_core::par::recycle_f64(w);
    }
    let neg_y_kept = if any_neg_y {
        if session.all_kept() {
            match y_sep.as_deref() {
                Some(ys) => ys.iter().any(|&v| v < 0.0),
                None => model.chunks_exact(width).any(|row| row[0] < 0.0),
            }
        } else {
            let keep = session.keep();
            match y_sep.as_deref() {
                Some(ys) => ys.iter().zip(keep).any(|(&v, &k)| k && v < 0.0),
                None => keep.iter().enumerate().any(|(i, &k)| k && model[i * width] < 0.0),
            }
        }
    } else {
        false
    };
    if let Some(ys) = y_sep {
        fixreg_core::par::recycle_f64(ys);
    }
    Ok((obs, n, model, dropped, session, neg_y_kept, None))
}

/// Zeroes `touse` for dropped observations and writes `__rf_*` prepare scalars/logs to Stata.
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_prepare_stata_state(
    obs: &io::ObsList,
    n: usize,
    session: &Session,
    touse_var: i32,
    mut dropped: Vec<i32>,
    neg_y_kept: bool,
    ctx: &Ctx,
) -> Result<(), RfError> {
    if !session.all_kept() && session.n() < n {
        dropped.extend(session.keep().iter().enumerate().filter(|(_, k)| !**k).map(|(i, _)| obs.get(i)));
    }
    if !dropped.is_empty() {
        spi::store_num(touse_var, &dropped, &vec![0.0; dropped.len()], 1)?;
    }
    spi::scal_save("__rf_N_full", n as f64)?;
    spi::scal_save("__rf_N", session.n() as f64)?;
    spi::scal_save("__rf_num_singletons", session.num_singletons() as f64)?;
    spi::scal_save("__rf_num_fe_separated", session.num_fe_separated() as f64)?;
    spi::scal_save("__rf_neg_y", if neg_y_kept { 1.0 } else { 0.0 })?;
    if ctx.verbose >= 1 {
        ctx.log(&format!(
            "{{txt}}fixreg: {} of {n} observations kept ({} singletons, {} fe-separated); row order {}",
            session.n(),
            session.num_singletons(),
            session.num_fe_separated(),
            if session.row_order_is_local() { "local" } else { "scattered" }
        ));
    }
    Ok(())
}

/// Writes `__rf_*` prepare scalars and verbose summary for all-kept streaming `ols_direct`.
pub(crate) fn write_prepare_all_kept_scalars(n: usize, ctx: &Ctx) -> Result<(), RfError> {
    spi::scal_save("__rf_N_full", n as f64)?;
    spi::scal_save("__rf_N", n as f64)?;
    spi::scal_save("__rf_num_singletons", 0.0)?;
    spi::scal_save("__rf_num_fe_separated", 0.0)?;
    spi::scal_save("__rf_neg_y", 0.0)?;
    if ctx.verbose >= 1 {
        ctx.log(&format!("{{txt}}fixreg: {n} of {n} observations kept (0 singletons, 0 fe-separated); row order local"));
    }
    Ok(())
}

/// Zeroes `touse` for singleton observations and writes `__rf_*` prepare scalars for `panel-eisenstat`.
pub(crate) fn write_prepare_panel_stata_state(
    n_full: usize,
    o1: i32,
    n_kept: usize,
    num_singletons: u64,
    dropped_0based: &[u32],
    touse_var: i32,
    ctx: &Ctx,
) -> Result<(), RfError> {
    if !dropped_0based.is_empty() {
        let dropped_1based: Vec<i32> = dropped_0based.iter().map(|&i| o1 + i as i32).collect();
        spi::store_num(touse_var, &dropped_1based, &vec![0.0; dropped_1based.len()], 1)?;
    }
    spi::scal_save("__rf_N_full", n_full as f64)?;
    spi::scal_save("__rf_N", n_kept as f64)?;
    spi::scal_save("__rf_num_singletons", num_singletons as f64)?;
    spi::scal_save("__rf_num_fe_separated", 0.0)?;
    spi::scal_save("__rf_neg_y", 0.0)?;
    if ctx.verbose >= 1 {
        ctx.log(&format!(
            "{{txt}}fixreg: {n_kept} of {n_full} observations kept ({num_singletons} singletons, 0 fe-separated); row order local"
        ));
    }
    Ok(())
}

pub fn prepare(a: &Args) -> Result<(), RfError> {
    // A new prepare discards any previous session before allocating a new one.
    store::clear();
    let common = a.common(SERIALIO_DEFAULT)?;
    let nfac: usize = a.num_req("nfac")?;
    let nslope: usize = a.num_or("nslope", 0)?;
    let ncoord: usize = a.num_or("ncoord", 0)?;
    let nmodel: usize = a.num_or("nmodel", 0)?;
    let factype = a.str_or("factype", "");
    let absorb = args::parse_absorb(a.str_req("absorb")?, nfac, nslope)?;
    let vce = args::parse_vce(a, nfac, nslope, ncoord)?;
    let wb_cluster = args::parse_wb_cluster(a, nfac)?;
    // Conley coordinates follow the slope variables and are read as such.
    let nslope = nslope + ncoord;
    let wtype = args::parse_wtype(a.str_or("wtype", "none"))?;
    let drop_singletons = a.flag("singletons", true)?;
    let family = args::parse_family(a.str_or("family", "gaussian"))?;
    let sep_fe = match a.str_or("sep", "none") {
        "fe" => true,
        "none" => false,
        v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid sep `{v}` (fe|none)"))),
    };
    // `sample=all`: touse is 1 at every observation, so the scan does not read it.
    let read_touse = match a.str_or("sample", "touse") {
        "touse" => true,
        "all" => false,
        v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid sample `{v}` (touse|all)"))),
    };
    let kind = a.absorber()?;
    a.finish()?;

    if sep_fe && family == Family::Gaussian {
        return Err(RfError::InvalidInput("fixreg plugin: sep=fe requires a GLM family".into()));
    }
    // GLM: model variable 1 is the dependent variable (separation needs it).
    if family != Family::Gaussian && nmodel == 0 {
        return Err(RfError::InvalidInput("fixreg plugin: a GLM family needs the dependent variable as model variable 1".into()));
    }
    let vars = collect_prep_vars(factype, nfac, nslope, wtype != WeightKind::None, nmodel)?;

    with_ctx(&common, |ctx| {
        let mut ph = Phases::new(ctx.verbose);
        let parallel = !common.serialio;
        let total = total_in_range();
        let (obs, n, model, dropped, session, neg_y_kept, _all_sums4) =
            fixreg_core::par::with_pool(fixreg_core::par::threads_for(ctx.threads, total), |pool| {
                read_and_prepare_in_pool(
                    &vars,
                    absorb,
                    wtype,
                    vce,
                    drop_singletons,
                    family,
                    sep_fe,
                    read_touse,
                    kind,
                    wb_cluster.as_deref(),
                    ctx,
                    parallel,
                    pool,
                    &mut ph,
                )
            })??;
        ph.mark("prepare: session");
        write_prepare_stata_state(&obs, n, &session, vars.touse_var, dropped, neg_y_kept, ctx)?;
        let token = store::new_token();
        spi::local_save("_rf_token", &token.to_string())?;
        let n_kept = session.n();
        store::put(Stored { token, obs, nobs: spi::nobs(), n_kept, session, model, nmodel, drop_singletons, sep_fe });
        ph.mark("prepare: store");
        Ok(())
    })
}

/// Extracts column 0 (`depvar`) from row-major `model` into `buf` via `map`, reporting whether
/// any row had `y < 0.0`.
fn extract_y_col_in_pool<T: Send, F: Fn(f64) -> T + Sync>(
    model: &[f64],
    n: usize,
    width: usize,
    pool: &fixreg_core::par::Pool,
    mut buf: Vec<std::mem::MaybeUninit<T>>,
    map: F,
) -> (Vec<T>, bool) {
    use fixreg_core::par::{self, CHUNK};
    use rayon::prelude::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    let any_neg = AtomicBool::new(false);
    if n <= CHUNK || pool.threads() <= 1 {
        let mut neg = false;
        for (i, dst) in buf.iter_mut().enumerate() {
            let yv = model[i * width];
            neg |= yv < 0.0;
            dst.write(map(yv));
        }
        any_neg.store(neg, Ordering::Relaxed);
    } else {
        pool.install(|| {
            buf.par_chunks_mut(CHUNK).enumerate().for_each(|(ci, yc)| {
                let base = ci * CHUNK;
                let mut neg = false;
                for (j, dst) in yc.iter_mut().enumerate() {
                    let yv = model[(base + j) * width];
                    neg |= yv < 0.0;
                    dst.write(map(yv));
                }
                if neg {
                    any_neg.store(true, Ordering::Relaxed);
                }
            })
        });
    }
    // SAFETY: every slot of `0..n` was written above.
    (unsafe { par::assume_init(buf) }, any_neg.into_inner())
}
