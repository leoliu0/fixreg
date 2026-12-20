//! `cmd=glm` (fixppml / fixlogit). Varlist: depvar, regressors (`nx`), offset (iff
//! `offset=1`), bias-correction variables (`nbc`, with `bc=`), touse, output variables (`nout`).
//!
//! Keys beyond the shared estimation keys (`token nout d fe groupvar b V doft threads verbose
//! serialio rowread`): `family=poisson|logit` (required), `nx`, `tol` (IRLS deviance tolerance,
//! default 1e-8), `maxiter` (IRLS iterations, default 10000), `itol` (target inner tolerance,
//! ppmlhdfe `itolerance()`, default 1e-9), `separation=<comma list of relu,simplex,mu>|none`
//! (default `relu` for Poisson, `none` for logit; `fe` is a prepare key), `guess=simple|ols`,
//! `log=0|1`, `offset=0|1`, `dof`. There is no residual output (`resid=` is rejected).
//! `sepcheck=1` (Poisson; fixppml `tagsep()`/`zvarname()`): the ReLU separation check only, no
//! estimation; outputs `sep=<pos>` (1 separated, 0 not) and `zsep=<pos>` (certificate).
//! `bc=ape|analytical|jackknife` (fixlogit): bias correction and APEs, see `bc.rs`.
//! See `PROTOCOL.md`.

use fixreg_core::{EstResult, Family, GlmCollinear, GlmConvention, GlmOptions, Guess, Layout, RfError, Separation, Spec, Vce, WeightKind};

use crate::args::{self, Args};
use crate::{Phases, SERIALIO_DEFAULT, bc, check_nvars, cmd_prepare, est, io, spi, store, wb, with_ctx};

fn parse_separation(s: &str) -> Result<Separation, RfError> {
    let mut sep = Separation::default();
    if s == "none" {
        return Ok(sep);
    }
    for t in s.split(',') {
        match t {
            // ppmlhdfe's simplex method is implemented as an alias of relu.
            "relu" | "simplex" => sep.relu = true,
            "mu" => sep.mu = true,
            _ => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid separation item `{t}`"))),
        }
    }
    Ok(sep)
}

pub fn glm(a: &Args) -> Result<(), RfError> {
    let k = est::keys(a, &[("b", "b"), ("V", "V"), ("doft", "dof_table")])?;
    if k.outputs.resid.is_some() {
        return Err(RfError::InvalidInput("fixreg plugin: cmd=glm has no residual output (use d and predict)".into()));
    }
    let nx: usize = a.num_req("nx")?;
    let family = args::parse_family(a.str_req("family")?)?;
    if family == Family::Gaussian {
        return Err(RfError::InvalidInput("fixreg plugin: cmd=glm needs family=poisson|logit".into()));
    }
    let default_sep = if family == Family::Poisson { "relu" } else { "none" };
    let g = GlmOptions {
        family,
        tol: a.num_or("tol", 1e-8)?,
        maxiter: a.num_or("maxiter", 10_000)?,
        itol: a.num_or("itol", 1e-9)?,
        separation: parse_separation(a.str_or("separation", default_sep))?,
        guess: match a.str_or("guess", "simple") {
            "simple" => Guess::Simple,
            "ols" => Guess::Ols,
            v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid guess `{v}`"))),
        },
        log: a.flag("log", true)?,
        collinear: GlmCollinear::Ppmlhdfe,
    };
    let has_offset = a.flag("offset", false)?;
    let sepcheck = a.flag("sepcheck", false)?;
    let sep_out = args::parse_position(a.str_or("sep", "0"), k.nout, "sep")?;
    let z_out = args::parse_position(a.str_or("zsep", "0"), k.nout, "zsep")?;
    if sepcheck {
        let o = &k.outputs;
        if family != Family::Poisson || o.d.is_some() || o.groupvar.is_some() || !o.fe.is_empty() || !k.matrices.is_empty() {
            return Err(RfError::InvalidInput("fixreg plugin: sepcheck=1 needs family=poisson and allows only sep= and zsep= outputs".into()));
        }
    } else if sep_out.is_some() || z_out.is_some() {
        return Err(RfError::InvalidInput("fixreg plugin: sep= and zsep= need sepcheck=1".into()));
    }
    let spec = Spec {
        dof: args::parse_dof(a.str_or("dof", "pairwise,clusters,continuous"))?,
        want_d: k.outputs.d.is_some(),
        want_fe: !k.outputs.fe.is_empty(),
        want_groupvar: k.outputs.groupvar.is_some(),
        ..Spec::default()
    };
    let bc = bc::keys(a, family)?;
    let wb_req = wb::parse(a)?;
    if bc.is_some() && sepcheck {
        return Err(RfError::InvalidInput("fixreg plugin: bc= and sepcheck=1 exclude each other".into()));
    }
    if wb_req.is_some() && sepcheck {
        return Err(RfError::InvalidInput("fixreg plugin: wb_q= and sepcheck=1 exclude each other".into()));
    }
    if wb_req.is_some() && bc.is_some() {
        return Err(RfError::InvalidInput("fixreg plugin: wb_q= and bc= exclude each other".into()));
    }
    a.finish()?;
    let lay = Layout::ols(nx);
    let r = lay.ncols();
    let nbc = bc.as_ref().map_or(0, |b| b.nbc);
    let before_out = r + usize::from(has_offset) + nbc + 1;
    check_nvars(before_out + k.nout)?;
    let mut stored = est::take_session(&k)?;
    if matches!(stored.session.vce(), Vce::Bootstrap(_)) {
        if wb_req.is_some() {
            return Err(RfError::Code(198, "wildboot() cannot be combined with vce(bootstrap)".into()));
        }
        if bc.is_some() {
            return Err(RfError::Code(198, "vce(bootstrap) cannot be combined with bias correction or ape".into()));
        }
        if sepcheck {
            return Err(RfError::Code(198, "vce(bootstrap) cannot be combined with tagsep()".into()));
        }
    }
    let vars: Vec<i32> = (1..=r as i32).collect();

    with_ctx(&k.common, |ctx| {
        let mut ph = Phases::new(ctx.verbose);
        let parallel = !k.common.serialio;
        if !sepcheck && bc.is_none() && wb_req.is_none() {
            let res = fixreg_core::par::with_pool(
                fixreg_core::par::threads_for_reps(ctx.threads, stored.session.n(), stored.session.vce().replications()),
                |pool| -> Result<_, RfError> {
                    let rows = io::read_block_in_pool(&mut stored, &vars, &k.cached, k.mode, parallel, pool, ctx)?;
                    let offset = if has_offset {
                        Some(io::read_session_rows_in_pool(&stored.session, &stored.obs, &[r as i32 + 1], k.mode, parallel, pool, ctx)?)
                    } else {
                        None
                    };
                    ph.mark(&format!("glm: read {} x {r}", stored.session.n()));
                    stored.session.glm_in_pool(rows, &lay, offset, &spec, &g, ctx, pool)
                },
            )??;
            ph.mark("glm: estimate");
            est::finish(&res, &k, &stored, before_out)?;
            ph.mark("glm: store");
            return Ok(());
        }
        let rows = io::read_block(&mut stored, &vars, &k.cached, k.mode, parallel, ctx)?;
        let offset = if has_offset {
            Some(io::read_session_rows(&stored.session, &stored.obs, &[r as i32 + 1], k.mode, parallel, ctx)?)
        } else {
            None
        };
        ph.mark(&format!("glm: read {} x {r}", stored.session.n()));
        if sepcheck {
            // The check drops the separated observations from the session: map its results
            // through the sample at the call.
            let kept = io::kept_obs(&stored.session, &stored.obs);
            let chk = stored.session.glm_separation(rows, &lay, offset, &spec, &g, ctx)?;
            ph.mark("glm: separation check");
            let mut res = EstResult::default();
            res.set_scalar("N", kept.len() as f64);
            res.set_scalar("num_separated", chk.num_separated as f64);
            res.set_scalar("separation_complete", f64::from(u8::from(chk.complete)));
            res.set_scalar("relu_iterations", chk.iterations as f64);
            io::store_scalars_macros(&res)?;
            if let Some(p) = sep_out {
                let v: Vec<f64> = chk.separated.iter().map(|&b| f64::from(u8::from(b))).collect();
                io::store_kept((before_out + p) as i32, &kept, &v)?;
            }
            if let Some(p) = z_out {
                io::store_kept((before_out + p) as i32, &kept, &chk.certificate)?;
            }
            return Ok(());
        }
        let Some(bk) = &bc else {
            let (res, wb_out) = match &wb_req {
                Some(req) => {
                    let (r, w) = stored.session.glm_with_wildboot(rows, &lay, offset, &spec, &g, &req.hyp, &req.spec, ctx)?;
                    (r, Some(w))
                }
                None => (stored.session.glm(rows, &lay, offset, &spec, &g, ctx)?, None),
            };
            ph.mark("glm: estimate");
            est::finish(&res, &k, &stored, before_out)?;
            if let (Some(req), Some(w)) = (&wb_req, &wb_out) {
                wb::store_extra(w, req)?;
            }
            ph.mark("glm: store");
            return Ok(());
        };
        let (mut res, parts) = stored.session.glm_parts(rows, &lay, offset, &spec, &g, GlmConvention::Ppmlhdfe, ctx)?;
        ph.mark("glm: estimate");
        let call = bc::GlmCall { nx, has_offset, spec: &spec, glm: &g, parallel };
        bc::run(bk, &mut stored, &mut res, &parts, &call, ctx)?;
        ph.mark("glm: bias correction");
        est::finish(&res, &k, &stored, before_out)?;
        ph.mark("glm: store");
        Ok(())
    })
}

/// Fused single-call prepare + GLM (no `store` round-trip, single thread pool).
pub fn glm_direct(a: &Args) -> Result<(), RfError> {
    store::clear();
    let common = a.common(SERIALIO_DEFAULT)?;
    let nfac: usize = a.num_req("nfac")?;
    let nslope: usize = a.num_or("nslope", 0)?;
    let ncoord: usize = a.num_or("ncoord", 0)?;
    let nmodel: usize = a.num_req("nmodel")?;
    let factype = a.str_or("factype", "");
    let absorb = args::parse_absorb(a.str_req("absorb")?, nfac, nslope)?;
    let vce = args::parse_vce(a, nfac, nslope, ncoord)?;
    let nslope = nslope + ncoord;
    let wtype = args::parse_wtype(a.str_or("wtype", "none"))?;
    let drop_singletons = a.flag("singletons", true)?;
    let family = args::parse_family(a.str_req("family")?)?;
    if family == Family::Gaussian {
        return Err(RfError::InvalidInput("fixreg plugin: cmd=glm_direct needs family=poisson|logit".into()));
    }
    let sep_fe = match a.str_or("sep", "none") {
        "fe" => true,
        "none" => false,
        v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid sep `{v}` (fe|none)"))),
    };
    let read_touse = match a.str_or("sample", "touse") {
        "touse" => true,
        "all" => false,
        v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid sample `{v}` (touse|all)"))),
    };
    let kind = a.absorber()?;

    let nx: usize = a.num_req("nx")?;
    let default_sep = if family == Family::Poisson { "relu" } else { "none" };
    let g = GlmOptions {
        family,
        tol: a.num_or("tol", 1e-8)?,
        maxiter: a.num_or("maxiter", 10_000)?,
        itol: a.num_or("itol", 1e-9)?,
        separation: parse_separation(a.str_or("separation", default_sep))?,
        guess: match a.str_or("guess", "simple") {
            "simple" => Guess::Simple,
            "ols" => Guess::Ols,
            v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid guess `{v}`"))),
        },
        log: a.flag("log", true)?,
        collinear: GlmCollinear::Ppmlhdfe,
    };
    let spec = Spec {
        dof: args::parse_dof(a.str_or("dof", "pairwise,clusters,continuous"))?,
        ..Spec::default()
    };
    let matrices = est::parse_matrices(a, &[("b", "b"), ("V", "V"), ("doft", "dof_table")], false);
    let cached = est::parse_cached(a)?;
    a.finish()?;

    let lay = Layout::ols(nx);
    if nmodel == 0 || cached.len() != lay.ncols() || cached.iter().any(|&k| k == 0 || k > nmodel) {
        return Err(RfError::InvalidInput("fixreg plugin: glm_direct requires all model variables to be cached".into()));
    }
    let vars = cmd_prepare::collect_prep_vars(factype, nfac, nslope, wtype != WeightKind::None, nmodel)?;

    with_ctx(&common, |ctx| {
        let mut ph = Phases::new(ctx.verbose);
        let parallel = !common.serialio;
        let total = cmd_prepare::total_in_range();
        let (obs, n, dropped, res_opt, session, neg_y_kept, prep_singletons, prep_fe_sep) =
            fixreg_core::par::with_pool(fixreg_core::par::threads_for(ctx.threads, total), |pool| -> Result<_, RfError> {
                let absorb_empty = absorb.is_empty();
                let (obs, n, model, dropped, mut session, neg_y_kept, all_sums4) = cmd_prepare::read_and_prepare_in_pool(
                    &vars,
                    absorb,
                    wtype,
                    vce,
                    drop_singletons,
                    family,
                    sep_fe,
                    read_touse,
                    kind,
                    None,
                    ctx,
                    parallel,
                    pool,
                    &mut ph,
                )?;
                ph.mark("prepare: session");
                let prep_s = session.num_singletons();
                let prep_f = session.num_fe_separated();
                if family == Family::Poisson && neg_y_kept {
                    return Ok((obs, n, dropped, None, session, true, prep_s, prep_f));
                }
                let has_const = !(spec.noconstant && absorb_empty);
                let scale_y = family == Family::Poisson && session.has_intercept() && has_const;
                let (y, x, sums, bad_finite, neg_y, prescaled, pre_ylny_lg) = io::compact_split_glm_in_pool(
                    &session,
                    model,
                    nmodel,
                    &cached,
                    family,
                    all_sums4,
                    scale_y,
                    ctx.threads,
                    parallel,
                    pool,
                )?;
                ph.mark(&format!("glm: read {} x {}", session.n(), lay.ncols()));
                let res = session.glm_in_pool_presplit(y, x, sums, bad_finite, neg_y, prescaled, pre_ylny_lg, &lay, None, &spec, &g, ctx, pool)?;
                ph.mark("glm: estimate");
                Ok((obs, n, dropped, Some(res), session, neg_y_kept, prep_s, prep_f))
            })??;
        cmd_prepare::write_prepare_stata_state(&obs, n, &session, vars.touse_var, dropped, neg_y_kept, ctx)?;
        spi::scal_save("__rf_prep_singletons", prep_singletons as f64)?;
        spi::scal_save("__rf_prep_fe_separated", prep_fe_sep as f64)?;
        if let Some(res) = res_opt {
            est::store_mats_and_scalars(&res, &matrices)?;
        }
        ph.mark("glm: store");
        Ok(())
    })
}
