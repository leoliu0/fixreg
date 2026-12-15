//! Key handling and result storage shared by `ols`, `iv` and `glm`.

use fixreg_core::{EstResult, RfError, Spec};

use crate::args::{self, Args, Common, RowRead};
use crate::store::{self, Stored};
use crate::{SERIALIO_DEFAULT, io};

/// Output-variable positions (1-based among the `nout` output variables).
#[derive(Debug, Default)]
pub struct Outputs {
    pub resid: Option<usize>,
    pub d: Option<usize>,
    pub groupvar: Option<usize>,
    /// One position per saved FE slot.
    pub fe: Vec<usize>,
}

/// Parsed keys common to every estimation command.
pub struct EstKeys {
    pub token: String,
    pub common: Common,
    pub mode: RowRead,
    pub nout: usize,
    pub outputs: Outputs,
    /// `(Stata matrix name, EstResult matrix name)` to fill.
    pub matrices: Vec<(String, &'static str)>,
    /// Per data variable of the call: the `prepare` model column it is gathered from (1-based),
    /// 0 = read from Stata; empty = read every variable (protocol `cached`).
    pub cached: Vec<usize>,
}

const BOOTSTRAP_MATS: [(&str, &str); 8] = [
    ("b_bs", "b_bs"),
    ("bs_bias", "bias"),
    ("bs_se", "bs_se"),
    ("bs_z0", "z0"),
    ("bs_reps_mat", "bs_reps"),
    ("ci_normal", "ci_normal"),
    ("ci_percentile", "ci_percentile"),
    ("ci_bc", "ci_bc"),
];

/// Parses `(Stata matrix name, EstResult matrix name)` arguments from `a`.
pub fn parse_matrices(a: &Args, mat_keys: &[(&str, &'static str)], include_bootstrap: bool) -> Vec<(String, &'static str)> {
    mat_keys
        .iter()
        .chain(if include_bootstrap { BOOTSTRAP_MATS.iter() } else { [].iter() })
        .filter_map(|(key, res)| a.str_opt(key).map(|name| (name.to_string(), *res)))
        .collect()
}

/// Parses comma-separated `cached=` mapping (`0` = read from Stata, `1..=nm` = gather from prepare).
pub fn parse_cached(a: &Args) -> Result<Vec<usize>, RfError> {
    match a.str_opt("cached") {
        None => Ok(Vec::new()),
        Some(s) => s
            .split(',')
            .map(|t| t.parse::<usize>().map_err(|_| RfError::InvalidInput(format!("fixreg plugin: invalid cached `{s}`"))))
            .collect(),
    }
}

/// Parses token, threads/verbose/serialio, rowread, nout, the output positions and `cached`,
/// plus the matrix-name keys in `mat_keys` (`(key, EstResult matrix name)`) and optional
/// bootstrap result matrices.
pub fn keys(a: &Args, mat_keys: &[(&str, &'static str)]) -> Result<EstKeys, RfError> {
    let token = a.str_req("token")?.to_string();
    let common = a.common(SERIALIO_DEFAULT)?;
    let mode = a.row_read()?;
    let nout: usize = a.num_or("nout", 0)?;
    let outputs = Outputs {
        resid: args::parse_position(a.str_or("resid", "0"), nout, "resid")?,
        d: args::parse_position(a.str_or("d", "0"), nout, "d")?,
        groupvar: args::parse_position(a.str_or("groupvar", "0"), nout, "groupvar")?,
        fe: args::parse_positions(a.str_or("fe", "0"), nout, "fe")?,
    };
    let matrices = parse_matrices(a, mat_keys, true);
    let cached = parse_cached(a)?;
    Ok(EstKeys { token, common, mode, nout, outputs, matrices, cached })
}

/// Prints notes and stores matrices, scalars, and locals/status for `res`.
pub fn store_mats_and_scalars(res: &EstResult, matrices: &[(String, &'static str)]) -> Result<(), RfError> {
    io::print_notes(&res.notes);
    for (stata, name) in matrices {
        let m = res
            .matrix(name)
            .ok_or_else(|| RfError::Internal(format!("estimator returned no matrix `{name}`")))?;
        io::store_matrix(stata, m.rows, m.cols, &m.data)?;
    }
    io::store_scalars_macros(res)
}

/// Solver/dof keys shared by OLS and IV: `tol maxiter dof noconstant`; the `want_*` flags
/// follow the requested outputs.
pub fn spec(a: &Args, out: &Outputs) -> Result<Spec, RfError> {
    let d = Spec::default();
    Ok(Spec {
        tol: a.num_or("tol", d.tol)?,
        maxiter: a.num_or("maxiter", d.maxiter)?,
        dof: args::parse_dof(a.str_or("dof", "pairwise,clusters,continuous"))?,
        noconstant: a.flag("noconstant", false)?,
        want_resid: out.resid.is_some(),
        want_d: out.d.is_some(),
        want_fe: !out.fe.is_empty(),
        want_groupvar: out.groupvar.is_some(),
        iv: Default::default(),
    })
}

/// Consumes the stored session (token must match) and checks `fe=` against the saved slots.
pub fn take_session(k: &EstKeys) -> Result<Stored, RfError> {
    let stored = store::take(&k.token)?;
    let slots: usize = stored
        .session
        .terms()
        .iter()
        .filter(|t| t.save)
        .map(|t| usize::from(t.intercept) + t.slopes.len())
        .sum();
    if !k.outputs.fe.is_empty() && k.outputs.fe.len() != slots {
        return Err(RfError::InvalidInput(format!(
            "fixreg plugin: fe= lists {} slots but the model saves {slots}",
            k.outputs.fe.len()
        )));
    }
    Ok(stored)
}

/// Prints notes, then stores matrices, scalars, locals and output variables, and zeroes touse
/// (varlist position `out_base`) for observations the estimator dropped after prepare.
/// `out_base` = number of varlist variables before the first output variable (touse is last).
pub fn finish(res: &EstResult, k: &EstKeys, stored: &Stored, out_base: usize) -> Result<(), RfError> {
    if stored.session.n() != stored.n_kept {
        let dropped: Vec<i32> = stored
            .session
            .keep()
            .iter()
            .enumerate()
            .filter(|(_, k)| !**k)
            .map(|(i, _)| stored.obs.get(i))
            .collect();
        crate::spi::store_num(out_base as i32, &dropped, &vec![0.0; dropped.len()], 1)?;
    }
    store_mats_and_scalars(res, &k.matrices)?;

    let o = &k.outputs;
    if o.resid.is_none() && o.d.is_none() && o.groupvar.is_none() && o.fe.is_empty() {
        return Ok(());
    }
    let kept = io::kept_obs(&stored.session, &stored.obs);
    let var = |pos: usize| (out_base + pos) as i32;
    let missing = |what: &str| RfError::Internal(format!("estimator returned no {what}"));
    if let Some(p) = o.resid {
        io::store_kept(var(p), &kept, res.resid.as_deref().ok_or_else(|| missing("residuals"))?)?;
    }
    if let Some(p) = o.d {
        io::store_kept(var(p), &kept, res.d.as_deref().ok_or_else(|| missing("d"))?)?;
    }
    if let Some(p) = o.groupvar {
        io::store_kept(var(p), &kept, res.groupvar.as_deref().ok_or_else(|| missing("groupvar"))?)?;
    }
    if !o.fe.is_empty() {
        if o.fe.len() != res.fe.len() {
            return Err(RfError::InvalidInput(format!(
                "fixreg plugin: fe= lists {} slots but the model saves {}",
                o.fe.len(),
                res.fe.len()
            )));
        }
        for (p, v) in o.fe.iter().zip(&res.fe) {
            io::store_kept(var(*p), &kept, v)?;
        }
    }
    Ok(())
}
