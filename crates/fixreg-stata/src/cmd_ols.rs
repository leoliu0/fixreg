//! `cmd=ols` and fused `cmd=ols_direct`.

use fixreg_core::{Family, Layout, RfError, Vce, WeightKind};

use crate::args::{self, Args};
use crate::{Phases, SERIALIO_DEFAULT, check_nvars, cmd_prepare, est, io, store, wb, with_ctx};

pub fn ols(a: &Args) -> Result<(), RfError> {
    let k = est::keys(a, &[("b", "b"), ("V", "V"), ("doft", "dof_table")])?;
    let nx: usize = a.num_req("nx")?;
    let spec = est::spec(a, &k.outputs)?;
    let wb_req = wb::parse(a)?;
    a.finish()?;
    check_nvars(nx + 2 + k.nout)?;
    let mut stored = est::take_session(&k)?;
    if wb_req.is_some() && matches!(stored.session.vce(), Vce::Bootstrap(_)) {
        return Err(RfError::Code(198, "wildboot() cannot be combined with vce(bootstrap)".into()));
    }
    let lay = Layout::ols(nx);
    let vars: Vec<i32> = (1..=lay.ncols() as i32).collect();

    with_ctx(&k.common, |ctx| {
        let mut ph = Phases::new(ctx.verbose);
        let parallel = !k.common.serialio;
        let (res, wb_out) = match &wb_req {
            Some(req) => {
                let rows = io::read_block(&mut stored, &vars, &k.cached, k.mode, parallel, ctx)?;
                ph.mark(&format!("ols: read {} x {}", stored.session.n(), vars.len()));
                let (r, w) = stored.session.ols_with_wildboot(rows, &lay, &spec, &req.hyp, &req.spec, ctx)?;
                (r, Some(w))
            }
            None => {
                let r = fixreg_core::par::with_pool(
                    fixreg_core::par::threads_for_reps(ctx.threads, stored.session.n(), stored.session.vce().replications()),
                    |pool| -> Result<_, RfError> {
                        let rows = io::read_block_in_pool(&mut stored, &vars, &k.cached, k.mode, parallel, pool, ctx)?;
                        ph.mark(&format!("ols: read {} x {}", stored.session.n(), vars.len()));
                        stored.session.ols_in_pool(rows, &lay, &spec, ctx, pool)
                    },
                )??;
                (r, None)
            }
        };
        ph.mark("ols: estimate");
        est::finish(&res, &k, &stored, nx + 2)?;
        if let (Some(req), Some(w)) = (&wb_req, &wb_out) {
            wb::store_extra(w, req)?;
        }
        ph.mark("ols: store");
        Ok(())
    })
}

/// Fused single-call prepare + plain OLS (no `store` round-trip, single thread pool).
pub fn ols_direct(a: &Args) -> Result<(), RfError> {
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
    let read_touse = match a.str_or("sample", "touse") {
        "touse" => true,
        "all" => false,
        v => return Err(RfError::InvalidInput(format!("fixreg plugin: invalid sample `{v}` (touse|all)"))),
    };
    let kind = a.absorber()?;

    let nx: usize = a.num_req("nx")?;
    let lay = Layout::ols(nx);
    let matrices = est::parse_matrices(a, &[("b", "b"), ("V", "V"), ("doft", "dof_table")], false);
    let cached = est::parse_cached(a)?;
    let spec = est::spec(a, &est::Outputs::default())?;
    a.finish()?;

    if nmodel == 0 || cached.len() != lay.ncols() || cached.iter().any(|&k| k == 0 || k > nmodel) {
        return Err(RfError::InvalidInput("fixreg plugin: ols_direct requires all model variables to be cached".into()));
    }
    let vars = cmd_prepare::collect_prep_vars(factype, nfac, nslope, wtype != WeightKind::None, nmodel)?;

    with_ctx(&common, |ctx| {
        let mut ph = Phases::new(ctx.verbose);
        let parallel = !common.serialio;
        let total = cmd_prepare::total_in_range();
        let whole = lay.ncols() == nmodel && cached.iter().enumerate().all(|(c, &k)| k == c + 1);
        let stream_common = wtype == WeightKind::None
            && nslope == 0
            && !read_touse
            && !vars.factype.contains('s')
            && whole
            && kind == fixreg_core::AbsorberKind::Fast
            && absorb.len() == nfac
            && absorb.iter().enumerate().all(|(i, t)| t.factors == [i] && t.intercept && t.slopes.is_empty() && !t.save)
            && !spec.want_resid
            && !spec.want_d
            && !spec.want_fe
            && !spec.want_groupvar
            && total >= 200_000;
        let stream_eligible = stream_common && matches!(vce, Vce::Unadjusted) && (1..=12).contains(&lay.ncols());
        let stream_3fe_fe1_cl = stream_common
            && nfac == 3
            && matches!(&vce, Vce::Cluster(cl) if cl.len() == 1 && cl[0].as_slice() == [0])
            && (2..=9).contains(&lay.ncols())
            && total.saturating_mul(lay.ncols()) >= 15_000_000;
        let streamed_2fe = if stream_eligible && nfac == 2 {
            let fac_vars = &vars.col_vars[..2];
            let block_vars = &vars.block_vars;
            fixreg_core::par::with_pool(fixreg_core::par::threads_for(ctx.threads, total), |pool| -> Result<_, RfError> {
                let io_pool = if parallel { pool } else { &fixreg_core::par::Pool::serial() };
                io::try_stream_ols_2fe_small(fac_vars, block_vars, nx, drop_singletons, &spec, parallel, io_pool, ctx, &mut ph)
            })??
        } else {
            None
        };
        if let Some((n, res)) = streamed_2fe {
            cmd_prepare::write_prepare_all_kept_scalars(n, ctx)?;
            est::store_mats_and_scalars(&res, &matrices)?;
            ph.mark("ols: store");
            return Ok(());
        }
        enum DirectOut {
            Standard {
                obs: io::ObsList,
                n: usize,
                dropped: Vec<i32>,
                res: fixreg_core::EstResult,
                session: fixreg_core::Session,
            },
            Panel {
                n_full: usize,
                o1: i32,
                out: fixreg_core::ols_panel::PanelOlsOut,
            },
        }

        let direct_out = fixreg_core::par::with_pool(fixreg_core::par::threads_for(ctx.threads, total), |pool| -> Result<DirectOut, RfError> {
            let io_pool = if parallel { pool } else { &fixreg_core::par::Pool::serial() };
            if stream_eligible && (nfac == 3 || nfac == 4) && matches!(lay.ncols(), 1 | 2 | 4) && total <= 2_500_000 {
                let fac_vars = &vars.col_vars[..nfac];
                let block_vars = &vars.block_vars;
                if let Some((n_full, o1, panel_out)) =
                    io::try_stream_ols_panel_eisenstat(fac_vars, block_vars, drop_singletons, &spec, parallel, io_pool, pool, ctx, &mut ph)?
                {
                    return Ok(DirectOut::Panel { n_full, o1, out: panel_out });
                }
            }
            if ((stream_eligible && nfac == 3) || stream_3fe_fe1_cl) && total.saturating_mul(lay.ncols()) >= 15_000_000 {
                let fac_vars = &vars.col_vars[..3];
                let block_vars = &vars.block_vars;
                if let Some((obs, n, res, session)) = io::try_stream_ols_3fe_noblock(
                    fac_vars,
                    block_vars,
                    &absorb,
                    &vce,
                    &lay,
                    drop_singletons,
                    &spec,
                    parallel,
                    io_pool,
                    pool,
                    ctx,
                    &mut ph,
                )? {
                    return Ok(DirectOut::Standard { obs, n, dropped: Vec::new(), res, session });
                }
            }
            let (obs, n, model, dropped, mut session, _neg_y_kept, _all_sums4) = cmd_prepare::read_and_prepare_in_pool(
                &vars,
                absorb,
                wtype,
                vce,
                drop_singletons,
                Family::Gaussian,
                false,
                read_touse,
                kind,
                None,
                ctx,
                parallel,
                pool,
                &mut ph,
            )?;
            ph.mark("prepare: session");
            let res = if whole && session.can_ols_uncompacted(nx, &spec) {
                ph.mark(&format!("ols: read {} x {}", session.n(), lay.ncols()));
                session.ols_in_pool_uncompacted(model, &lay, &spec, ctx, pool)?
            } else {
                let rows = io::compact_cached_block_in_pool(&session, model, nmodel, &cached, ctx.threads, parallel, pool)?;
                ph.mark(&format!("ols: read {} x {}", session.n(), lay.ncols()));
                session.ols_in_pool(rows, &lay, &spec, ctx, pool)?
            };
            ph.mark("ols: estimate");
            Ok(DirectOut::Standard { obs, n, dropped, res, session })
        })??;
        match direct_out {
            DirectOut::Panel { n_full, o1, out } => {
                cmd_prepare::write_prepare_panel_stata_state(
                    n_full,
                    o1,
                    out.n_kept,
                    out.num_singletons,
                    &out.dropped_0based,
                    vars.touse_var,
                    ctx,
                )?;
                est::store_mats_and_scalars(&out.res, &matrices)?;
                ph.mark("ols: store");
            }
            DirectOut::Standard { obs, n, dropped, res, session } => {
                cmd_prepare::write_prepare_stata_state(&obs, n, &session, vars.touse_var, dropped, false, ctx)?;
                est::store_mats_and_scalars(&res, &matrices)?;
                ph.mark("ols: store");
            }
        }
        Ok(())
    })
}
