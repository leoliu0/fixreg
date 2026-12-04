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

use fixreg_core::{EstResult, Family, GlmCollinear, GlmConvention, GlmOptions, Guess, Layout, RfError, Separation, Spec, Vce};

use crate::args::{self, Args};
use crate::{Phases, bc, check_nvars, est, io, wb, with_ctx};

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
