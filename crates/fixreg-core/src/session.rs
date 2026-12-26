//! Estimation session: sample fixing, compaction and the absorber (plan sec. 1.1).
//!
//! `Session::prepare` encodes factors, removes singletons (and GLM `fe`-separated groups),
//! compacts every per-observation array to the kept sample, and builds the [`Absorber`].
//! Estimators (`ols`, `iv`, `glm`) are implemented in their own modules as `impl Session`.

use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use crate::absorber::Absorber;
use crate::api::{AbsorbTerm, Ctx, Family, FactorValues, Prep, Vce, WeightKind};
use crate::error::RfError;
use crate::factor::{self, Codes};
use crate::gather;
use crate::par::{self, Pool};
use crate::reference::DenseAbsorber;
use crate::sample::{self, DropCounts, SepRule, TermCodes};
use crate::solve::Purpose;

/// One factor already encoded as 0-based codes with optional monotonicity and pass-1 state.
#[derive(Clone, Debug)]
pub struct PreencodedFactor {
    pub codes: Codes,
    pub is_sorted: bool,
    pub pass1: Option<sample::Pass1State>,
}

/// One absorbed term restricted to the kept sample.
#[derive(Clone, Debug, PartialEq)]
pub struct Term {
    /// Sorted, deduplicated factor indices (into `Prep::factors`).
    pub factors: Vec<usize>,
    /// Dense codes per kept observation (kept order). Shared zero-copy with matching cluster dims.
    pub codes: Arc<Vec<u32>>,
    /// Number of levels present in the kept sample.
    pub g: usize,
    pub intercept: bool,
    /// Slope values per kept observation (kept order), one vector per slope.
    pub slopes: Vec<Vec<f64>>,
    /// Indices of the slopes into `Prep::slope_vars`.
    pub slope_vars: Vec<usize>,
    pub save: bool,
}

/// One cluster dimension restricted to the kept sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterDim {
    /// Sorted, deduplicated factor indices (into `Prep::factors`).
    pub factors: Vec<usize>,
    pub codes: Arc<Vec<u32>>,
    pub g: usize,
}

/// Source of a cluster dimension's codes before compaction/restriction: either its own `Codes`
/// buffer or a zero-copy alias to absorbed term `q` with identical factor set.
pub(crate) enum ClusterSource {
    Owned(Codes),
    AliasTerm(usize),
}

/// Which absorber implementation backs the session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AbsorberKind {
    /// The production solver (plan D5).
    Fast,
    /// Explicit dummies; small problems only (tests, debugging).
    Dense,
}

/// What [`Session::drop_obs`] removed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DropReport {
    pub requested: u64,
    pub singletons: u64,
    pub fe_separated: u64,
}

/// Per-observation inputs of the time-series and spatial variance estimators (kept order).
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct VceData {
    /// Values of the tsset time variable.
    pub time: Option<Vec<f64>>,
    /// Codes of the xtset panel variable and their count.
    pub panel: Option<(Vec<u32>, usize)>,
    /// Conley latitude and longitude (degrees).
    pub coords: Option<(Vec<f64>, Vec<f64>)>,
}

impl VceData {
    fn filter(&mut self, alive: &[bool]) {
        if let Some(t) = &mut self.time {
            *t = filter(t, alive);
        }
        if let Some((codes, g)) = &mut self.panel {
            let c = factor::compact(&Codes { codes: std::mem::take(codes), n: *g as u32 }, alive);
            *codes = c.codes;
            *g = c.n as usize;
        }
        if let Some((lat, lon)) = &mut self.coords {
            *lat = filter(lat, alive);
            *lon = filter(lon, alive);
        }
    }
}

pub struct Session {
    pub(crate) n_input: usize,
    pub(crate) n_kept: usize,
    pub(crate) all_kept: bool,
    keep_explicit: Vec<bool>,
    keep_id_cache: OnceLock<Vec<bool>>,
    pub(crate) kept_index_explicit: Vec<u32>,
    kept_index_id_cache: OnceLock<Vec<u32>>,
    pub(crate) terms: Vec<Term>,
    pub(crate) term_sorted: Vec<bool>,
    pub(crate) clusters: Vec<ClusterDim>,
    pub(crate) wb_cluster: Option<ClusterDim>,
    pub(crate) boot_strata: Option<ClusterDim>,
    pub(crate) vce: Vce,
    pub(crate) weight_kind: WeightKind,
    /// Raw weights per kept observation (kept order).
    pub(crate) weights: Option<Vec<f64>>,
    /// GLM depvar sign class per kept observation (kept order: 0 = zero, 1 = positive, 2 = negative),
    /// for re-running the `fe` rule at 1 byte/obs instead of 8 bytes/obs.
    pub(crate) y_sep: Option<Vec<u8>>,
    pub(crate) family: Family,
    pub(crate) drop_singletons: bool,
    pub(crate) sep_fe: bool,
    pub(crate) num_singletons: u64,
    pub(crate) num_fe_separated: u64,
    pub(crate) kind: AbsorberKind,
    /// What the absorber is built for.
    pub(crate) purpose: Purpose,
    pub(crate) absorber: Box<dyn Absorber>,
    pub(crate) vdata: VceData,
}

impl Drop for Session {
    fn drop(&mut self) {
        let ki = std::mem::take(&mut self.kept_index_explicit);
        if !ki.is_empty() {
            par::recycle_u32(ki);
        }
        if let Some(ki) = self.kept_index_id_cache.take() {
            if !ki.is_empty() {
                par::recycle_u32(ki);
            }
        }
        for t in self.terms.drain(..) {
            if let Ok(c) = Arc::try_unwrap(t.codes) {
                if !c.is_empty() {
                    par::recycle_u32(c);
                }
            }
            for v in t.slopes {
                if !v.is_empty() {
                    par::recycle_f64(v);
                }
            }
        }
        for cd in self.clusters.drain(..) {
            if let Ok(c) = Arc::try_unwrap(cd.codes) {
                if !c.is_empty() {
                    par::recycle_u32(c);
                }
            }
        }
        if let Some(cd) = self.wb_cluster.take() {
            if let Ok(c) = Arc::try_unwrap(cd.codes) {
                if !c.is_empty() {
                    par::recycle_u32(c);
                }
            }
        }
        if let Some(cd) = self.boot_strata.take() {
            if let Ok(c) = Arc::try_unwrap(cd.codes) {
                if !c.is_empty() {
                    par::recycle_u32(c);
                }
            }
        }
        if let Some(w) = self.weights.take() {
            if !w.is_empty() {
                par::recycle_f64(w);
            }
        }
    }
}

impl Session {
    /// Builds a session with the production absorber.
    pub fn prepare(p: Prep, ctx: &Ctx) -> Result<Session, RfError> {
        Self::prepare_with(p, ctx, AbsorberKind::Fast)
    }

    pub fn prepare_with(p: Prep, ctx: &Ctx, kind: AbsorberKind) -> Result<Session, RfError> {
        validate_inner(&p, None)?;
        par::with_pool(par::threads_for(ctx.threads, p.n), |pool| prepare_in_pool(&p, None, ctx, kind, pool))?
    }

    /// Runs [`Self::prepare_with`] inside an existing worker pool (no nested pool creation).
    pub fn prepare_with_in_pool(p: Prep, ctx: &Ctx, kind: AbsorberKind, pool: &Pool) -> Result<Session, RfError> {
        validate_inner(&p, None)?;
        prepare_in_pool(&p, None, ctx, kind, pool)
    }

    /// Variant of [`Self::prepare_with`] taking pre-encoded 1-byte `y_sep` sign flags (`0` zero,
    /// `1` positive, `2` negative) instead of `&[f64]` `y_for_sep`, moving the flag buffer without
    /// copying when no observations are dropped.
    pub fn prepare_with_y_flags(p: Prep, y_flags: Vec<u8>, ctx: &Ctx, kind: AbsorberKind) -> Result<Session, RfError> {
        validate_inner(&p, Some(&y_flags))?;
        par::with_pool(par::threads_for(ctx.threads, p.n), |pool| prepare_in_pool(&p, Some(y_flags), ctx, kind, pool))?
    }

    /// Runs [`Self::prepare_with_y_flags`] inside an existing worker pool (no nested pool creation).
    pub fn prepare_with_y_flags_in_pool(p: Prep, y_flags: Vec<u8>, ctx: &Ctx, kind: AbsorberKind, pool: &Pool) -> Result<Session, RfError> {
        validate_inner(&p, Some(&y_flags))?;
        prepare_in_pool(&p, Some(y_flags), ctx, kind, pool)
    }

    /// Prepares a session from already-encoded factors (inside an existing worker pool), bypassing
    /// value factorization, full `alive` vector allocation, and redundant pass-1 singleton scans
    /// when single-factor pass-1 state was already collected during I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_preencoded_in_pool(
        n: usize,
        mut factors: Vec<PreencodedFactor>,
        absorb: &[AbsorbTerm],
        slope_vars: &[&[f64]],
        weights: Option<&[f64]>,
        weight_kind: WeightKind,
        vce: Vce,
        drop_singletons: bool,
        family: Family,
        y_flags: Option<Vec<u8>>,
        sep_fe: bool,
        ctx: &Ctx,
        kind: AbsorberKind,
        pool: &Pool,
    ) -> Result<Session, RfError> {
        let bad = |m: &str| Err(RfError::InvalidInput(m.to_string()));
        if n >= u32::MAX as usize {
            return bad("too many observations (limit 4294967294)");
        }
        if factors.iter().any(|f| f.codes.codes.len() != n) || slope_vars.iter().any(|s| s.len() != n) {
            return bad("factor or slope variable length differs from n");
        }
        for t in absorb {
            if t.factors.is_empty() || t.factors.iter().any(|&f| f >= factors.len()) {
                return bad("absorb term references an invalid factor");
            }
            if t.slopes.iter().any(|&s| s >= slope_vars.len()) {
                return bad("absorb term references an invalid slope variable");
            }
            if !t.intercept && t.slopes.is_empty() {
                return bad("absorb term has neither intercept nor slopes");
            }
        }
        for d in vce.cluster_dims() {
            if d.is_empty() || d.iter().any(|&f| f >= factors.len()) {
                return bad("cluster dimension references an invalid factor");
            }
        }
        if matches!(&vce, Vce::Cluster(d) | Vce::Crv3(d) if d.is_empty()) {
            return bad("cluster dimension references an invalid factor");
        }
        if let Vce::Bootstrap(b) = &vce {
            if b.strata.iter().any(|&f| f >= factors.len()) {
                return bad("bootstrap strata references an invalid factor");
            }
            if b.reps < 2 {
                return bad("bootstrap replications must be at least 2");
            }
            if !b.level.is_finite() || b.level <= 0.0 || b.level >= 1.0 {
                return bad("bootstrap confidence level must be strictly between 0 and 1");
            }
        }
        if vce.time_vars().is_some() {
            return bad("prepare_preencoded_in_pool does not support HAC/DKraay time variables");
        }
        if matches!(&vce, Vce::Conley(c) if c.lat >= slope_vars.len() || c.lon >= slope_vars.len()) {
            return bad("Conley coordinates reference an invalid variable");
        }
        match (weight_kind, weights) {
            (WeightKind::None, None) => {}
            (WeightKind::None, Some(_)) | (_, None) => return bad("weights and weight kind disagree"),
            (_, Some(w)) => {
                if w.len() != n {
                    return bad("weight length differs from n");
                }
                if w.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                    return bad("weights must be positive and finite");
                }
            }
        }
        if slope_vars.iter().any(|s| s.iter().any(|v| !v.is_finite())) {
            return bad("missing values in slope variable");
        }
        if let Some(flags) = y_flags.as_deref() {
            if flags.len() != n {
                return bad("fe separation flags length differs from n");
            }
            if weight_kind == WeightKind::Fweight {
                return bad("fweights require depvar values for fe separation");
            }
            if sep_fe && family == Family::Poisson && flags.contains(&2) {
                return bad("Poisson y_flags cannot contain negative flag (2)");
            }
        } else if sep_fe {
            return bad("fe separation needs y_flags");
        }

        let mut t = std::time::Instant::now();
        let mut factor_pass1: Vec<Option<sample::Pass1State>> = factors.iter_mut().map(|f| f.pass1.take()).collect();
        let factor_sorted: Vec<bool> = factors.iter().map(|f| f.is_sorted).collect();
        let codes: Vec<Codes> = factors.into_iter().map(|f| f.codes).collect();
        crate::solve::log_phase(ctx, &mut t, "factorize");
        ctx.check()?;

        let cluster_dims = vce.cluster_dims();
        let cluster_dims = cluster_dims.as_slice();
        let term_factors: Vec<&[usize]> = absorb.iter().map(|t| t.factors.as_slice()).collect();
        let term_sorted: Vec<bool> = absorb.iter().map(|t| t.factors.len() == 1 && factor_sorted[t.factors[0]]).collect();
        let mut term_pass1: Vec<Option<sample::Pass1State>> = absorb
            .iter()
            .map(|t| if t.factors.len() == 1 { factor_pass1[t.factors[0]].take() } else { None })
            .collect();
        let cluster_sorted: Vec<bool> = cluster_dims.iter().map(|d| d.len() == 1 && factor_sorted[d[0]]).collect();
        let strata_spec: Option<Vec<usize>> = match &vce {
            Vce::Bootstrap(b) if !b.strata.is_empty() => Some(b.strata.clone()),
            _ => None,
        };
        let (term_codes, mut cluster_codes) = if let Some(st) = &strata_spec {
            let mut all_dims = cluster_dims.to_vec();
            all_dims.push(st.clone());
            term_and_cluster_codes(codes, &term_factors, &all_dims, pool)?
        } else {
            term_and_cluster_codes(codes, &term_factors, cluster_dims, pool)?
        };
        let boot_strata_raw = strata_spec.and_then(|_| cluster_codes.pop());
        ctx.check()?;

        let tc: Vec<TermCodes> = term_codes.iter().map(|c| TermCodes { codes: &c.codes, g: c.n as usize }).collect();
        let fw = (weight_kind == WeightKind::Fweight).then_some(weights).flatten();
        let sep = if sep_fe {
            y_flags.as_deref().map(|flags| sample::SepInput::Flags { flags, family })
        } else {
            None
        };
        let intercept: Vec<bool> = absorb.iter().map(|t| t.intercept).collect();
        let (counts, alive_opt, term_levels_intact) = if sep.is_some() && intercept.contains(&false) {
            // The states of the first pass apply the `fe` rule to every term.
            let mut alive = par::alloc_par(n, true, pool)?;
            let (counts, intact) = sample::drop_by_terms(&tc, &intercept, &term_sorted, &mut alive, fw, sep, drop_singletons, pool);
            (counts, (counts.singletons + counts.fe_separated > 0).then_some(alive), intact)
        } else {
            sample::drop_singletons_preencoded(&tc, &term_sorted, &mut term_pass1, n, fw, sep, drop_singletons, pool)
        };
        crate::solve::log_phase(ctx, &mut t, "singletons");
        let (dropped, alive) = match alive_opt {
            Some(a) => (true, a),
            None => (false, Vec::new()),
        };
        let parts = Parts {
            n_input: n,
            alive,
            dropped,
            absorb,
            term_codes,
            term_sorted: Some(term_sorted),
            term_levels_intact: Some(term_levels_intact),
            cluster_codes,
            cluster_sorted: Some(cluster_sorted),
            slope_vars,
            weights,
            weight_kind,
            vce: vce.clone(),
            y_sep: None,
            family,
            drop_singletons,
            sep_fe,
            counts,
            purpose: Purpose::Newton,
        };
        let mut session = Session::from_parts_with_y_flags(parts, y_flags, kind, pool, ctx)?;
        if let Some((factors, src)) = boot_strata_raw {
            session.boot_strata = Some(match src {
                ClusterSource::AliasTerm(q) => ClusterDim { factors, codes: Arc::clone(&session.terms[q].codes), g: session.terms[q].g },
                ClusterSource::Owned(c) => {
                    let restricted = if session.n() < n {
                        factor::restrict(&c, session.kept_index(), pool)?
                    } else {
                        c
                    };
                    ClusterDim { factors, codes: Arc::new(restricted.codes), g: restricted.n as usize }
                }
            });
        }
        if let Vce::Conley(c) = &vce {
            let kept_vce = (!session.all_kept).then(|| session.kept_index());
            let take_num = |v: &[f64]| match kept_vce {
                Some(k) => gather_kept(v, k, pool),
                None => copy_f64_pooled(v, pool),
            };
            session.vdata.coords = Some((take_num(slope_vars[c.lat])?, take_num(slope_vars[c.lon])?));
        }
        Ok(session)
    }

    /// Kept observations.
    pub fn n(&self) -> usize {
        self.n_kept
    }

    /// Input observations given to `prepare`.
    pub fn n_input(&self) -> usize {
        self.n_input
    }

    /// True when no input observation was dropped (`keep` equals all `true`, `kept_index` equals `0..n`).
    pub fn all_kept(&self) -> bool {
        self.all_kept
    }

    /// Keep mask over the input observations.
    pub fn keep(&self) -> &[bool] {
        if !self.all_kept {
            &self.keep_explicit
        } else {
            self.keep_id_cache.get_or_init(|| vec![true; self.n_input])
        }
    }

    /// Input index of each kept observation (ascending).
    pub fn kept_index(&self) -> &[u32] {
        if !self.all_kept {
            &self.kept_index_explicit
        } else {
            self.kept_index_id_cache.get_or_init(|| (0..self.n_input as u32).collect())
        }
    }

    pub(crate) fn take_kept_index(&mut self) -> Vec<u32> {
        if !self.all_kept {
            std::mem::take(&mut self.kept_index_explicit)
        } else if let Some(v) = self.kept_index_id_cache.take() {
            v
        } else {
            (0..self.n_kept as u32).collect()
        }
    }

    /// Kept-observation index of each solver row; estimator data blocks use this order.
    pub fn row_order(&self) -> &[u32] {
        self.absorber.row_order()
    }

    /// True when [`Session::row_order`] equals `0..n`.
    pub fn row_order_is_identity(&self) -> bool {
        self.absorber.row_order_is_identity()
    }

    /// True when at least half of consecutive rows map to kept observations at most 8 apart,
    /// i.e. reading the source data in row order is close to sequential.
    pub fn row_order_is_local(&self) -> bool {
        self.row_order_is_identity() || gather::is_local(self.row_order())
    }

    /// Kept-order columns -> row-major block in [`Session::row_order`].
    pub fn gather(&self, cols: &[&[f64]], ctx: &Ctx) -> Result<Vec<f64>, RfError> {
        for c in cols {
            if c.len() != self.n() {
                return Err(RfError::InvalidInput("gather: column length differs from the kept sample".into()));
            }
        }
        par::with_pool(par::threads_for(ctx.threads, self.n()), |pool| gather::gather_rows(self.row_order(), cols, pool))?
    }

    /// Input-order columns (length [`Session::n_input`]) -> row-major block in
    /// [`Session::row_order`], in one pass through the composed index maps (inside `pool`).
    pub(crate) fn gather_input(&self, cols: &[gather::Col], pool: &Pool) -> Result<Vec<f64>, RfError> {
        debug_assert!(cols.iter().all(|c| !matches!(c, gather::Col::Values(v) if v.len() != self.n_input)));
        let kept = (!self.all_kept).then(|| self.kept_index());
        gather::gather_input(self.row_order(), kept, cols, pool)
    }

    /// Kept-order row-major block (R columns) -> row-major block in [`Session::row_order`].
    pub fn permute_rows(&self, kept_rows: Vec<f64>, r: usize, ctx: &Ctx) -> Result<Vec<f64>, RfError> {
        if kept_rows.len() != self.n() * r {
            return Err(RfError::InvalidInput("permute_rows: block size differs from the kept sample".into()));
        }
        par::with_pool(par::threads_for(ctx.threads, self.n()), |pool| gather::permute_rows(self.row_order(), &kept_rows, r, pool))?
    }

    /// Runs [`Self::permute_rows`] inside an existing worker pool (no nested pool creation).
    pub fn permute_rows_in_pool(&self, kept_rows: Vec<f64>, r: usize, pool: &Pool) -> Result<Vec<f64>, RfError> {
        if kept_rows.len() != self.n() * r {
            return Err(RfError::InvalidInput("permute_rows: block size differs from the kept sample".into()));
        }
        gather::permute_rows(self.row_order(), &kept_rows, r, pool)
    }

    pub fn num_singletons(&self) -> u64 {
        self.num_singletons
    }

    /// Observations removed by the GLM `fe` separation rule.
    pub fn num_fe_separated(&self) -> u64 {
        self.num_fe_separated
    }

    pub fn terms(&self) -> &[Term] {
        &self.terms
    }

    pub fn clusters(&self) -> &[ClusterDim] {
        &self.clusters
    }

    pub fn boot_strata(&self) -> Option<&ClusterDim> {
        self.boot_strata.as_ref()
    }

    pub fn vce(&self) -> &Vce {
        &self.vce
    }

    pub fn weight_kind(&self) -> WeightKind {
        self.weight_kind
    }

    /// Raw weights per kept observation (kept order).
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    pub fn family(&self) -> Family {
        self.family
    }

    pub fn absorber_kind(&self) -> AbsorberKind {
        self.kind
    }

    /// The absorbed space contains the constant (`noabsorb`, or some term has an intercept).
    pub fn has_intercept(&self) -> bool {
        self.terms.is_empty() || self.terms.iter().any(|t| t.intercept)
    }

    /// A note for a linear model with weights so uneven that the smallest ones are lost in the rounding of the
    /// totals of a group. What only such observations tell then goes missing, whatever the tolerance: the coefficient
    /// of a regressor that varies in them alone was off by 1% of its standard error.
    fn uneven_weights(&self) -> Option<String> {
        // Largest ratio without errors that matter: 4e9 (from 4e10 on, there are some for a regressor with a mean of
        // hundreds of times its variation, and from 1e12 on for all).
        const UNEVEN: f64 = 1e10;
        let w = self.weights.as_deref()?;
        let (least, sum) = w.iter().fold((f64::INFINITY, 0.0), |(l, s), &w| (w.min(l), s + w));
        let lost = |total: f64| total > UNEVEN * least;
        let in_term = |t: &Term| {
            let mut totals = vec![0.0; t.g];
            t.codes.iter().zip(w).for_each(|(&c, w)| totals[c as usize] += w);
            totals.into_iter().any(lost)
        };
        (lost(sum) && self.terms.iter().any(in_term)).then(|| {
            format!("some weights are more than {UNEVEN:.0e} times smaller than the total weight of a group and get lost in rounding: estimates that rest on those observations alone may be wrong")
        })
    }

    /// Notes of a linear model on what double precision loses.
    pub(crate) fn precision_notes(&self) -> impl Iterator<Item = String> {
        self.uneven_weights().into_iter().chain(self.absorber.note().map(str::to_string))
    }

    /// Low-level access: residualize arbitrary row-order blocks against the absorbed FEs.
    pub fn absorber(&self) -> &dyn Absorber {
        self.absorber.as_ref()
    }

    pub fn absorber_mut(&mut self) -> &mut dyn Absorber {
        self.absorber.as_mut()
    }

    /// Sets or clears the override bootstrap cluster variable(s) (raw input-length slices).
    /// Passing an empty slice clears any override.
    pub fn set_wb_cluster(&mut self, factors: &[FactorValues], ctx: &Ctx) -> Result<(), RfError> {
        if factors.is_empty() {
            self.wb_cluster = None;
            return Ok(());
        }
        if factors.iter().any(|f| f.len() != self.n_input) {
            return Err(RfError::InvalidInput("wb_cluster length differs from n_input".into()));
        }
        par::with_pool(par::threads_for(ctx.threads, self.n_input), |pool| self.set_wb_cluster_in_pool(factors, pool))?
    }

    /// Runs [`Self::set_wb_cluster`] inside an existing worker pool (no nested pool creation).
    pub fn set_wb_cluster_in_pool(&mut self, factors: &[FactorValues], pool: &Pool) -> Result<(), RfError> {
        if factors.is_empty() {
            self.wb_cluster = None;
            return Ok(());
        }
        if factors.iter().any(|f| f.len() != self.n_input) {
            return Err(RfError::InvalidInput("wb_cluster length differs from n_input".into()));
        }
        let codes: Vec<Codes> = factors.iter().map(|f| factor::factorize(f, pool)).collect::<Result<_, _>>()?;
        let combined = if codes.len() == 1 {
            codes.into_iter().next().expect("non-empty")
        } else {
            let refs: Vec<&Codes> = codes.iter().collect();
            factor::combine(&refs, pool)?
        };
        let restricted = if self.all_kept {
            combined
        } else {
            factor::restrict(&combined, self.kept_index(), pool)?
        };
        self.wb_cluster = Some(ClusterDim { factors: Vec::new(), codes: Arc::new(restricted.codes), g: restricted.n as usize });
        Ok(())
    }

    /// Drops the kept observations flagged in `drop` (kept order), then re-runs singleton removal
    /// and the `fe` rule, compacts, and rebuilds the absorber. Row order may change.
    pub fn drop_obs(&mut self, drop: &[bool], ctx: &Ctx) -> Result<DropReport, RfError> {
        if drop.len() != self.n() {
            return Err(RfError::InvalidInput("drop_obs: mask length differs from the kept sample".into()));
        }
        par::with_pool(par::threads_for(ctx.threads, self.n()), |pool| self.drop_obs_in_pool(drop, ctx, pool))?
    }

    fn drop_obs_in_pool(&mut self, drop: &[bool], ctx: &Ctx, pool: &Pool) -> Result<DropReport, RfError> {
        let mut alive: Vec<bool> = drop.iter().map(|d| !d).collect();
        let requested = drop.iter().filter(|d| **d).count() as u64;
        let term_codes: Vec<TermCodes> = self.terms.iter().map(|t| TermCodes { codes: &t.codes, g: t.g }).collect();
        let fw = (self.weight_kind == WeightKind::Fweight).then(|| self.weights.as_deref()).flatten();
        let y_sep_tmp: Option<Vec<f64>> = self.sep_fe.then(|| {
            self.y_sep.as_deref().map(|flags| {
                flags
                    .iter()
                    .map(|&b| match b {
                        0 => 0.0,
                        1 => 1.0,
                        _ => -1.0,
                    })
                    .collect()
            })
        }).flatten();
        let sep = y_sep_tmp.as_deref().map(|y| sample::SepInput::Values(SepRule { y, family: self.family }));
        let intercept: Vec<bool> = self.terms.iter().map(|t| t.intercept).collect();
        let sorted: Vec<bool> = term_codes.iter().map(|t| sample::is_non_decreasing(t.codes, pool)).collect();
        let (counts, _) = sample::drop_by_terms(&term_codes, &intercept, &sorted, &mut alive, fw, sep, self.drop_singletons, pool);
        std::mem::drop(y_sep_tmp);
        let kept = alive.iter().filter(|a| **a).count();
        if kept < 2 {
            return Err(RfError::TooFewObs);
        }
        let any_dropped = kept < self.n_kept;
        if any_dropped {
            if self.all_kept {
                self.all_kept = false;
                self.keep_id_cache = OnceLock::new();
                self.kept_index_id_cache = OnceLock::new();
                self.keep_explicit = alive.clone();
                self.kept_index_explicit = kept_indices(&self.keep_explicit, true, pool)?;
            } else {
                let mut new_index = Vec::with_capacity(kept);
                for (k, &a) in alive.iter().enumerate() {
                    if a {
                        new_index.push(self.kept_index_explicit[k]);
                    } else {
                        self.keep_explicit[self.kept_index_explicit[k] as usize] = false;
                    }
                }
                self.kept_index_explicit = new_index;
            }
            self.n_kept = kept;
        }
        let cluster_aliases: Vec<Option<usize>> = self
            .clusters
            .iter()
            .map(|cd| self.terms.iter().position(|t| t.factors == cd.factors))
            .collect();
        let old_clusters = std::mem::take(&mut self.clusters);
        // Drop aliased cluster Arc references first so `Arc::try_unwrap` succeeds on `self.terms`.
        let mut owned_clusters: Vec<(Vec<usize>, Option<(Arc<Vec<u32>>, usize)>, Option<usize>)> = old_clusters
            .into_iter()
            .zip(cluster_aliases)
            .map(|(cd, alias)| {
                if alias.is_some() {
                    std::mem::drop(cd.codes);
                    (cd.factors, None, alias)
                } else {
                    (cd.factors, Some((cd.codes, cd.g)), None)
                }
            })
            .collect();
        for t in &mut self.terms {
            let old = std::mem::replace(&mut t.codes, Arc::new(Vec::new()));
            let vec = Arc::unwrap_or_clone(old);
            let c = factor::compact(&Codes { codes: vec, n: t.g as u32 }, &alive);
            t.codes = Arc::new(c.codes);
            t.g = c.n as usize;
            for s in &mut t.slopes {
                *s = filter(s, &alive);
            }
        }
        self.clusters = owned_clusters
            .drain(..)
            .map(|(factors, owned, alias)| {
                if let Some(q) = alias {
                    ClusterDim { factors, codes: Arc::clone(&self.terms[q].codes), g: self.terms[q].g }
                } else {
                    let (codes, g) = owned.expect("non-aliased cluster codes");
                    let c = factor::compact(&Codes { codes: Arc::unwrap_or_clone(codes), n: g as u32 }, &alive);
                    ClusterDim { factors, codes: Arc::new(c.codes), g: c.n as usize }
                }
            })
            .collect();
        if let Some(cd) = &mut self.wb_cluster {
            let old = std::mem::replace(&mut cd.codes, Arc::new(Vec::new()));
            let c = factor::compact(&Codes { codes: Arc::unwrap_or_clone(old), n: cd.g as u32 }, &alive);
            cd.codes = Arc::new(c.codes);
            cd.g = c.n as usize;
        }
        if let Some(cd) = &mut self.boot_strata {
            let old = std::mem::replace(&mut cd.codes, Arc::new(Vec::new()));
            let c = factor::compact(&Codes { codes: Arc::unwrap_or_clone(old), n: cd.g as u32 }, &alive);
            cd.codes = Arc::new(c.codes);
            cd.g = c.n as usize;
        }
        self.vdata.filter(&alive);
        self.weights = self.weights.as_ref().map(|w| filter(w, &alive));
        self.y_sep = self.y_sep.as_ref().map(|y| filter_u8(y, &alive));
        self.num_singletons += counts.singletons;
        self.num_fe_separated += counts.fe_separated;
        ctx.check()?;
        self.absorber = build_absorber(self.kind, &self.terms, Some(&self.term_sorted), self.weights.as_deref(), self.n(), self.purpose, pool, ctx)?;
        Ok(DropReport { requested, singletons: counts.singletons, fe_separated: counts.fe_separated })
    }
}

fn filter(v: &[f64], alive: &[bool]) -> Vec<f64> {
    v.iter().zip(alive).filter(|(_, a)| **a).map(|(x, _)| *x).collect()
}

fn filter_u8(v: &[u8], alive: &[bool]) -> Vec<u8> {
    v.iter().zip(alive).filter(|(_, a)| **a).map(|(&x, _)| x).collect()
}

/// Encodes a depvar value into a 1-byte `fe`-separation sign flag (`0` zero, `1` positive,
/// `2` negative/other).
#[inline(always)]
pub fn encode_y_sep_flag(v: f64) -> u8 {
    if v == 0.0 {
        0
    } else if v > 0.0 {
        1
    } else {
        2
    }
}

/// Encodes `y_sep` as 1-byte sign flags (`0` zero, `1` positive, `2` negative/other) over `kept`.
fn gather_y_sep_flags(v: &[f64], kept: &[u32], dropped: bool, pool: &Pool) -> Result<Vec<u8>, RfError> {
    let n = if dropped { kept.len() } else { v.len() };
    let mut out = par::alloc_uninit::<u8>(n)?;
    if dropped {
        if n <= par::CHUNK || pool.threads() <= 1 {
            for (dst, &i) in out.iter_mut().zip(kept) {
                dst.write(encode_y_sep_flag(v[i as usize]));
            }
        } else {
            pool.install(|| {
                out.par_chunks_mut(par::CHUNK).zip(kept.par_chunks(par::CHUNK)).for_each(|(dc, kc)| {
                    for (dst, &i) in dc.iter_mut().zip(kc) {
                        dst.write(encode_y_sep_flag(v[i as usize]));
                    }
                });
            });
        }
    } else if n <= par::CHUNK || pool.threads() <= 1 {
        for (dst, &val) in out.iter_mut().zip(v) {
            dst.write(encode_y_sep_flag(val));
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(par::CHUNK).zip(v.par_chunks(par::CHUNK)).for_each(|(dc, vc)| {
                for (dst, &val) in dc.iter_mut().zip(vc) {
                    dst.write(encode_y_sep_flag(val));
                }
            });
        });
    }
    // SAFETY: every slot of `0..n` was written above.
    Ok(unsafe { par::assume_init(out) })
}

fn gather_kept_u8(v: &[u8], kept: &[u32], pool: &Pool) -> Result<Vec<u8>, RfError> {
    let mut out = par::alloc_uninit::<u8>(kept.len())?;
    if kept.len() <= par::CHUNK || pool.threads() <= 1 {
        for (x, &i) in out.iter_mut().zip(kept) {
            x.write(v[i as usize]);
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(par::CHUNK).zip(kept.par_chunks(par::CHUNK)).for_each(|(o, k)| {
                o.iter_mut().zip(k).for_each(|(x, &i)| {
                    x.write(v[i as usize]);
                });
            })
        });
    }
    // SAFETY: every slot of `0..kept.len()` was written above.
    Ok(unsafe { par::assume_init(out) })
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn count_alive_avx2(alive: &[bool]) -> usize {
    use std::arch::x86_64::*;

    let len = alive.len();
    let ptr = alive.as_ptr().cast::<u8>();
    let zero = _mm256_setzero_si256();
    let mut acc64 = zero;
    let mut i = 0usize;
    // SAFETY: `bool` bytes are `0` or `1`; up to 60 * 4 = 240 <= 255 fits in unsigned `u8` without overflow.
    unsafe {
        while i + 128 <= len {
            let mut acc8 = zero;
            let mut inner = 0usize;
            while inner < 60 && i + 128 <= len {
                let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
                let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
                let v2 = _mm256_loadu_si256(ptr.add(i + 64).cast::<__m256i>());
                let v3 = _mm256_loadu_si256(ptr.add(i + 96).cast::<__m256i>());
                let s01 = _mm256_add_epi8(v0, v1);
                let s23 = _mm256_add_epi8(v2, v3);
                acc8 = _mm256_add_epi8(acc8, _mm256_add_epi8(s01, s23));
                i += 128;
                inner += 1;
            }
            acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(acc8, zero));
        }
        while i + 32 <= len {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(v, zero));
            i += 32;
        }
        let mut lanes = [0u64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc64);
        let mut total = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as usize;
        while i < len {
            total += *ptr.add(i) as usize;
            i += 1;
        }
        total
    }
}

#[inline]
fn count_alive_slice(alive: &[bool]) -> usize {
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() && alive.len() >= 64 {
        // SAFETY: runtime AVX2 check passed.
        return unsafe { count_alive_avx2(alive) };
    }
    alive.iter().filter(|x| **x).count()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn write_iota_avx2(base: u32, out: &mut [std::mem::MaybeUninit<u32>]) {
    use std::arch::x86_64::*;

    let len = out.len();
    let dst = out.as_mut_ptr().cast::<u32>();
    let iota0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let iota1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let iota2 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let iota3 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    let mut k = 0usize;
    // SAFETY: `dst` is writable for `len` `u32` elements.
    unsafe {
        while k + 32 <= len {
            let vb = _mm256_set1_epi32(base.wrapping_add(k as u32) as i32);
            _mm256_storeu_si256(dst.add(k).cast::<__m256i>(), _mm256_add_epi32(vb, iota0));
            _mm256_storeu_si256(dst.add(k + 8).cast::<__m256i>(), _mm256_add_epi32(vb, iota1));
            _mm256_storeu_si256(dst.add(k + 16).cast::<__m256i>(), _mm256_add_epi32(vb, iota2));
            _mm256_storeu_si256(dst.add(k + 24).cast::<__m256i>(), _mm256_add_epi32(vb, iota3));
            k += 32;
        }
        while k < len {
            *dst.add(k) = base.wrapping_add(k as u32);
            k += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline(never)]
unsafe fn write_kept_avx2(alive: &[bool], base: u32, out: &mut [std::mem::MaybeUninit<u32>]) -> usize {
    use std::arch::x86_64::*;

    let len = alive.len();
    let ptr = alive.as_ptr().cast::<u8>();
    let dst = out.as_mut_ptr().cast::<u32>();
    let v_one = _mm256_set1_epi8(1);
    let iota0 = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let iota1 = _mm256_setr_epi32(8, 9, 10, 11, 12, 13, 14, 15);
    let iota2 = _mm256_setr_epi32(16, 17, 18, 19, 20, 21, 22, 23);
    let iota3 = _mm256_setr_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    let mut k = 0usize;
    let mut w = 0usize;
    // SAFETY: caller guarantees `out.len() >= count_alive_slice(alive)`.
    unsafe {
        while k + 32 <= len {
            let v = _mm256_loadu_si256(ptr.add(k).cast::<__m256i>());
            let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_one)) as u32;
            if m == 0xFFFF_FFFF {
                let vb = _mm256_set1_epi32(base.wrapping_add(k as u32) as i32);
                _mm256_storeu_si256(dst.add(w).cast::<__m256i>(), _mm256_add_epi32(vb, iota0));
                _mm256_storeu_si256(dst.add(w + 8).cast::<__m256i>(), _mm256_add_epi32(vb, iota1));
                _mm256_storeu_si256(dst.add(w + 16).cast::<__m256i>(), _mm256_add_epi32(vb, iota2));
                _mm256_storeu_si256(dst.add(w + 24).cast::<__m256i>(), _mm256_add_epi32(vb, iota3));
                w += 32;
            } else if m != 0 {
                let bk = base.wrapping_add(k as u32);
                let mut bits = m;
                while bits != 0 {
                    *dst.add(w) = bk.wrapping_add(bits.trailing_zeros());
                    w += 1;
                    bits &= bits - 1;
                }
            }
            k += 32;
        }
        while k < len {
            if *ptr.add(k) != 0 {
                *dst.add(w) = base.wrapping_add(k as u32);
                w += 1;
            }
            k += 1;
        }
    }
    w
}

#[inline]
fn write_kept_slice(alive: &[bool], dropped: bool, base: u32, out: &mut [std::mem::MaybeUninit<u32>]) {
    if !dropped {
        #[cfg(target_arch = "x86_64")]
        if par::has_avx2_fma() && out.len() >= 64 {
            // SAFETY: runtime AVX2 check passed.
            unsafe { write_iota_avx2(base, out) };
            return;
        }
        for (k, slot) in out.iter_mut().enumerate() {
            slot.write(base.wrapping_add(k as u32));
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if par::has_avx2_fma() && alive.len() >= 64 {
        // SAFETY: runtime AVX2 check passed and caller sized `out` to `count_alive_slice(alive)`.
        let written = unsafe { write_kept_avx2(alive, base, out) };
        debug_assert_eq!(written, out.len());
        return;
    }
    let mut w = 0usize;
    for (k, &x) in alive.iter().enumerate() {
        if x {
            out[w].write(base.wrapping_add(k as u32));
            w += 1;
        }
    }
    debug_assert_eq!(w, out.len());
}

/// Ascending indices of the `alive` observations.
fn kept_indices(alive: &[bool], dropped: bool, pool: &Pool) -> Result<Vec<u32>, RfError> {
    let ch = par::chunk_for(alive.len(), pool.threads(), par::CHUNK);
    if pool.threads() <= 1 || alive.len() <= ch {
        let total = if dropped { count_alive_slice(alive) } else { alive.len() };
        let mut out = par::take_u32_uninit(total)?;
        write_kept_slice(alive, dropped, 0, &mut out);
        // SAFETY: all `total` alive indices were written above.
        return Ok(unsafe { par::assume_init(out) });
    }
    let counts: Vec<usize> = if dropped {
        pool.install(|| alive.par_chunks(ch).map(count_alive_slice).collect())
    } else {
        alive.chunks(ch).map(<[bool]>::len).collect()
    };
    let mut bounds = vec![0usize];
    bounds.extend(counts.iter().scan(0usize, |s, &c| {
        *s += c;
        Some(*s)
    }));
    let mut out = par::take_u32_uninit(bounds[counts.len()])?;
    let pieces = crate::structure::split_bounds(&mut out, &bounds);
    pool.install(|| {
        pieces.into_par_iter().zip(alive.par_chunks(ch)).enumerate().for_each(|(c, (o, a))| {
            write_kept_slice(a, dropped, (c * ch) as u32, o);
        })
    });
    // SAFETY: each chunk's piece holds exactly its alive count, and all of them were written.
    Ok(unsafe { par::assume_init(out) })
}

/// `v` at the `kept` observations.
fn gather_kept(v: &[f64], kept: &[u32], pool: &Pool) -> Result<Vec<f64>, RfError> {
    let mut out = par::take_f64_uninit(kept.len())?;
    if kept.len() <= par::CHUNK || pool.threads() <= 1 {
        for (x, &i) in out.iter_mut().zip(kept) {
            x.write(v[i as usize]);
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(par::CHUNK).zip(kept.par_chunks(par::CHUNK)).for_each(|(o, k)| {
                o.iter_mut().zip(k).for_each(|(x, &i)| {
                    x.write(v[i as usize]);
                });
            })
        });
    }
    // SAFETY: every chunk wrote each of its elements.
    Ok(unsafe { par::assume_init(out) })
}

fn copy_f64_pooled(v: &[f64], pool: &Pool) -> Result<Vec<f64>, RfError> {
    let mut out = par::take_f64_uninit(v.len())?;
    if v.len() <= par::CHUNK || pool.threads() <= 1 {
        for (dst, &src) in out.iter_mut().zip(v) {
            dst.write(src);
        }
    } else {
        pool.install(|| {
            out.par_chunks_mut(par::CHUNK).zip(v.par_chunks(par::CHUNK)).for_each(|(dc, sc)| {
                for (dst, &src) in dc.iter_mut().zip(sc) {
                    dst.write(src);
                }
            })
        });
    }
    // SAFETY: every slot of `0..v.len()` was written above.
    Ok(unsafe { par::assume_init(out) })
}

fn validate_inner(p: &Prep, y_flags: Option<&[u8]>) -> Result<(), RfError> {
    let bad = |m: &str| Err(RfError::InvalidInput(m.to_string()));
    if p.n >= u32::MAX as usize {
        return bad("too many observations (limit 4294967294)");
    }
    if p.factors.iter().any(|f| f.len() != p.n) || p.slope_vars.iter().any(|s| s.len() != p.n) {
        return bad("factor or slope variable length differs from n");
    }
    for t in &p.absorb {
        if t.factors.is_empty() || t.factors.iter().any(|&f| f >= p.factors.len()) {
            return bad("absorb term references an invalid factor");
        }
        if t.slopes.iter().any(|&s| s >= p.slope_vars.len()) {
            return bad("absorb term references an invalid slope variable");
        }
        if !t.intercept && t.slopes.is_empty() {
            return bad("absorb term has neither intercept nor slopes");
        }
    }
    for d in p.vce.cluster_dims() {
        if d.is_empty() || d.iter().any(|&f| f >= p.factors.len()) {
            return bad("cluster dimension references an invalid factor");
        }
    }
    if matches!(&p.vce, Vce::Cluster(d) | Vce::Crv3(d) if d.is_empty()) {
        return bad("cluster dimension references an invalid factor");
    }
    if let Vce::Bootstrap(b) = &p.vce {
        if b.strata.iter().any(|&f| f >= p.factors.len()) {
            return bad("bootstrap strata references an invalid factor");
        }
        if b.reps < 2 {
            return bad("bootstrap replications must be at least 2");
        }
        if !b.level.is_finite() || b.level <= 0.0 || b.level >= 1.0 {
            return bad("bootstrap confidence level must be strictly between 0 and 1");
        }
    }
    if let Some(tv) = p.vce.time_vars() {
        for f in std::iter::once(tv.time).chain(tv.panel) {
            if !matches!(p.factors.get(f), Some(FactorValues::Num(_))) {
                return bad("the time and panel variables must be numeric factors");
            }
        }
        if !(tv.delta.is_finite() && tv.delta > 0.0) {
            return bad("the time delta must be positive");
        }
    }
    if matches!(&p.vce, Vce::Conley(c) if c.lat >= p.slope_vars.len() || c.lon >= p.slope_vars.len()) {
        return bad("Conley coordinates reference an invalid variable");
    }
    match (p.weight_kind, p.weights) {
        (WeightKind::None, None) => {}
        (WeightKind::None, Some(_)) | (_, None) => return bad("weights and weight kind disagree"),
        (_, Some(w)) => {
            if w.len() != p.n {
                return bad("weight length differs from n");
            }
            if w.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
                return bad("weights must be positive and finite");
            }
        }
    }
    if p.slope_vars.iter().any(|s| s.iter().any(|v| !v.is_finite())) {
        return bad("missing values in slope variable");
    }
    if let Some(flags) = y_flags {
        if flags.len() != p.n {
            return bad("fe separation flags length differs from n");
        }
        if p.weight_kind == WeightKind::Fweight {
            return bad("fweights require depvar values for fe separation");
        }
        if p.y_for_sep.is_some() {
            return bad("cannot provide both y_for_sep and y_flags");
        }
        if p.sep_fe && p.family == Family::Poisson && flags.contains(&2) {
            return bad("Poisson y_flags cannot contain negative flag (2)");
        }
    } else if p.sep_fe && p.y_for_sep.is_none_or(|y| y.len() != p.n) {
        return bad("fe separation needs the depvar");
    }
    Ok(())
}

fn sorted_set(v: &[usize]) -> Vec<usize> {
    let mut s = v.to_vec();
    s.sort_unstable();
    s.dedup();
    s
}

/// Codes of every absorb term and cluster dimension from the per-factor codes (interactions are
/// combined; a single-factor term takes the factor's codes on their last use). Returns the term
/// codes and, per cluster dimension, its sorted factor set with its codes.
#[allow(clippy::type_complexity)]
pub(crate) fn term_and_cluster_codes(
    mut codes: Vec<Codes>,
    terms: &[&[usize]],
    cluster_dims: &[Vec<usize>],
    pool: &Pool,
) -> Result<(Vec<Codes>, Vec<(Vec<usize>, ClusterSource)>), RfError> {
    let term_keys: Vec<Vec<usize>> = terms.iter().map(|t| sorted_set(t)).collect();
    let cluster_plan: Vec<(Vec<usize>, Option<usize>)> = cluster_dims
        .iter()
        .map(|d| {
            let key = sorted_set(d);
            let alias = term_keys.iter().position(|tk| tk == &key);
            (key, alias)
        })
        .collect();
    let mut uses = vec![0usize; codes.len()];
    for &fs in terms {
        fs.iter().for_each(|&f| uses[f] += 1);
    }
    for (d, (_, alias)) in cluster_dims.iter().zip(&cluster_plan) {
        if alias.is_none() {
            d.iter().for_each(|&f| uses[f] += 1);
        }
    }
    let mut interact = |fs: &[usize]| -> Result<Codes, RfError> {
        let c = match fs {
            [f] if uses[*f] == 1 => std::mem::replace(&mut codes[*f], Codes { codes: Vec::new(), n: 0 }),
            _ => factor::combine(&fs.iter().map(|&f| &codes[f]).collect::<Vec<_>>(), pool)?,
        };
        fs.iter().for_each(|&f| uses[f] -= 1);
        Ok(c)
    };
    let term_codes: Vec<Codes> = terms.iter().map(|t| interact(t)).collect::<Result<_, _>>()?;
    let cluster_codes = cluster_dims
        .iter()
        .zip(cluster_plan)
        .map(|(d, (key, alias))| {
            let src = match alias {
                Some(q) => ClusterSource::AliasTerm(q),
                None => ClusterSource::Owned(interact(d)?),
            };
            Ok((key, src))
        })
        .collect::<Result<_, RfError>>()?;
    Ok((term_codes, cluster_codes))
}

fn prepare_in_pool(p: &Prep, y_flags: Option<Vec<u8>>, ctx: &Ctx, kind: AbsorberKind, pool: &Pool) -> Result<Session, RfError> {
    let mut t = std::time::Instant::now();
    let (codes, factor_sorted): (Vec<Codes>, Vec<bool>) = p
        .factors
        .iter()
        .map(|f: &FactorValues| factor::factorize_with_sorted(f, pool))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .unzip();
    crate::solve::log_phase(ctx, &mut t, "factorize");
    ctx.check()?;
    let cluster_dims = p.vce.cluster_dims();
    let cluster_dims = cluster_dims.as_slice();
    let term_factors: Vec<&[usize]> = p.absorb.iter().map(|t| t.factors.as_slice()).collect();
    let term_sorted: Vec<bool> = p.absorb.iter().map(|t| t.factors.len() == 1 && factor_sorted[t.factors[0]]).collect();
    let cluster_sorted: Vec<bool> = cluster_dims.iter().map(|d| d.len() == 1 && factor_sorted[d[0]]).collect();
    let strata_spec: Option<Vec<usize>> = match &p.vce {
        Vce::Bootstrap(b) if !b.strata.is_empty() => Some(b.strata.clone()),
        _ => None,
    };
    let (term_codes, mut cluster_codes) = if let Some(st) = &strata_spec {
        let mut all_dims = cluster_dims.to_vec();
        all_dims.push(st.clone());
        term_and_cluster_codes(codes, &term_factors, &all_dims, pool)?
    } else {
        term_and_cluster_codes(codes, &term_factors, cluster_dims, pool)?
    };
    let boot_strata_raw = strata_spec.and_then(|_| cluster_codes.pop());
    ctx.check()?;

    let mut alive = par::alloc_par(p.n, true, pool)?;
    let tc: Vec<TermCodes> = term_codes.iter().map(|c| TermCodes { codes: &c.codes, g: c.n as usize }).collect();
    let fw = (p.weight_kind == WeightKind::Fweight).then_some(p.weights).flatten();
    let sep = if p.sep_fe {
        match y_flags.as_deref() {
            Some(flags) => Some(sample::SepInput::Flags { flags, family: p.family }),
            None => Some(sample::SepInput::Values(SepRule { y: p.y_for_sep.expect("validated"), family: p.family })),
        }
    } else {
        None
    };
    let intercept: Vec<bool> = p.absorb.iter().map(|t| t.intercept).collect();
    let (counts, term_levels_intact) = sample::drop_by_terms(&tc, &intercept, &term_sorted, &mut alive, fw, sep, p.drop_singletons, pool);
    crate::solve::log_phase(ctx, &mut t, "singletons");
    let parts = Parts {
        n_input: p.n,
        alive,
        // Every drop is counted, so nothing was dropped when both counts are zero.
        dropped: counts.singletons + counts.fe_separated > 0,
        absorb: &p.absorb,
        term_codes,
        term_sorted: Some(term_sorted),
        term_levels_intact: Some(term_levels_intact),
        cluster_codes,
        cluster_sorted: Some(cluster_sorted),
        slope_vars: &p.slope_vars,
        weights: p.weights,
        weight_kind: p.weight_kind,
        vce: p.vce.clone(),
        y_sep: p.y_for_sep,
        family: p.family,
        drop_singletons: p.drop_singletons,
        sep_fe: p.sep_fe,
        counts,
        purpose: Purpose::Newton,
    };
    let mut session = Session::from_parts_with_y_flags(parts, y_flags, kind, pool, ctx)?;
    if let Some((factors, src)) = boot_strata_raw {
        session.boot_strata = Some(match src {
            ClusterSource::AliasTerm(q) => ClusterDim { factors, codes: Arc::clone(&session.terms[q].codes), g: session.terms[q].g },
            ClusterSource::Owned(c) => {
                let restricted = if session.n() < p.n {
                    factor::restrict(&c, session.kept_index(), pool)?
                } else {
                    c
                };
                ClusterDim { factors, codes: Arc::new(restricted.codes), g: restricted.n as usize }
            }
        });
    }
    let kept_vce = (!session.all_kept).then(|| session.kept_index());
    session.vdata = vce_data(p, kept_vce, pool)?;
    Ok(session)
}

/// Kept-order inputs of the time-series and Conley estimators.
fn vce_data(p: &Prep, kept: Option<&[u32]>, pool: &Pool) -> Result<VceData, RfError> {
    let num = |f: usize| match p.factors[f] {
        FactorValues::Num(v) => Ok(v),
        FactorValues::Str { .. } => Err(RfError::InvalidInput("the time and panel variables must be numeric factors".into())),
    };
    let take_num = |v: &[f64]| match kept {
        Some(k) => gather_kept(v, k, pool),
        None => copy_f64_pooled(v, pool),
    };
    let mut out = VceData::default();
    if let Some(tv) = p.vce.time_vars() {
        out.time = Some(take_num(num(tv.time)?)?);
        if let Some(pf) = tv.panel {
            let f = factor::factorize(&p.factors[pf], pool)?;
            let c = match kept {
                Some(k) => factor::restrict(&f, k, pool)?,
                None => f,
            };
            out.panel = Some((c.codes, c.n as usize));
        }
    }
    if let Vce::Conley(c) = &p.vce {
        out.coords = Some((take_num(p.slope_vars[c.lat])?, take_num(p.slope_vars[c.lon])?));
    }
    Ok(out)
}

/// A session's inputs once its sample is fixed: term and cluster codes over the input
/// observations, the keep mask, and the per-observation inputs (input order).
pub(crate) struct Parts<'a> {
    pub n_input: usize,
    pub alive: Vec<bool>,
    /// Some input observation is not alive.
    pub dropped: bool,
    pub absorb: &'a [AbsorbTerm],
    pub term_codes: Vec<Codes>,
    pub term_sorted: Option<Vec<bool>>,
    pub term_levels_intact: Option<Vec<bool>>,
    pub cluster_codes: Vec<(Vec<usize>, ClusterSource)>,
    pub cluster_sorted: Option<Vec<bool>>,
    pub slope_vars: &'a [&'a [f64]],
    pub weights: Option<&'a [f64]>,
    pub weight_kind: WeightKind,
    pub vce: Vce,
    pub y_sep: Option<&'a [f64]>,
    pub family: Family,
    pub drop_singletons: bool,
    pub sep_fe: bool,
    pub counts: DropCounts,
    /// What a Poisson fit without weights needs the absorber for (ignored otherwise).
    pub purpose: Purpose,
}

impl Session {
    /// Compacts `parts` to the alive observations and builds the absorber (inside `pool`).
    /// Codes must be dense when nothing was dropped.
    pub(crate) fn from_parts(parts: Parts, kind: AbsorberKind, pool: &Pool, ctx: &Ctx) -> Result<Session, RfError> {
        Self::from_parts_with_y_flags(parts, None, kind, pool, ctx)
    }

    pub(crate) fn from_parts_with_y_flags(parts: Parts, y_flags: Option<Vec<u8>>, kind: AbsorberKind, pool: &Pool, ctx: &Ctx) -> Result<Session, RfError> {
        let mut t = std::time::Instant::now();
        let Parts {
            n_input,
            alive,
            dropped,
            absorb,
            term_codes,
            term_sorted,
            term_levels_intact,
            cluster_codes,
            cluster_sorted,
            slope_vars,
            weights,
            weight_kind,
            vce,
            y_sep,
            family,
            drop_singletons,
            sep_fe,
            counts,
            purpose,
        } = parts;
        let (all_kept, keep_explicit, kept_index_explicit, n) = if dropped {
            let ki = kept_indices(&alive, true, pool)?;
            if ki.len() < 2 {
                return Err(RfError::TooFewObs);
            }
            let len = ki.len();
            (false, alive, ki, len)
        } else {
            if n_input < 2 {
                return Err(RfError::TooFewObs);
            }
            (true, Vec::new(), Vec::new(), n_input)
        };
        ctx.check()?;

        // Nothing dropped: the codes are moved as they are (dense codes stay dense).
        let restrict = |c: Codes, is_sorted: bool, is_intact: bool| {
            if dropped {
                let res = if is_sorted {
                    factor::restrict_sorted(&c, &kept_index_explicit, pool)?
                } else if is_intact {
                    factor::restrict_known_dense(&c, &kept_index_explicit, pool)?
                } else {
                    factor::restrict(&c, &kept_index_explicit, pool)?
                };
                par::recycle_u32(c.codes);
                Ok(res)
            } else {
                Ok(c)
            }
        };
        let take = |v: &[f64]| if dropped { gather_kept(v, &kept_index_explicit, pool) } else { copy_f64_pooled(v, pool) };
        let terms: Vec<Term> = absorb
            .iter()
            .zip(term_codes)
            .enumerate()
            .map(|(q, (t, c))| {
                let is_sorted = term_sorted.as_deref().and_then(|v| v.get(q).copied()).unwrap_or(false);
                let is_intact = term_levels_intact.as_deref().and_then(|v| v.get(q).copied()).unwrap_or(false);
                let c = restrict(c, is_sorted, is_intact)?;
                Ok(Term {
                    factors: sorted_set(&t.factors),
                    codes: Arc::new(c.codes),
                    g: c.n as usize,
                    intercept: t.intercept,
                    slopes: t.slopes.iter().map(|&s| take(slope_vars[s])).collect::<Result<_, _>>()?,
                    slope_vars: t.slopes.clone(),
                    save: t.save,
                })
            })
            .collect::<Result<_, RfError>>()?;
        let clusters: Vec<ClusterDim> = cluster_codes
            .into_iter()
            .enumerate()
            .map(|(q, (factors, src))| match src {
                ClusterSource::AliasTerm(t_idx) => {
                    Ok(ClusterDim { factors, codes: Arc::clone(&terms[t_idx].codes), g: terms[t_idx].g })
                }
                ClusterSource::Owned(c) => {
                    let is_sorted = cluster_sorted.as_deref().and_then(|v| v.get(q).copied()).unwrap_or(false);
                    let c = restrict(c, is_sorted, false)?;
                    Ok(ClusterDim { factors, codes: Arc::new(c.codes), g: c.n as usize })
                }
            })
            .collect::<Result<_, RfError>>()?;
        let weights = weights.map(take).transpose()?;
        let y_sep = match y_flags {
            Some(flags) => Some(if dropped { gather_kept_u8(&flags, &kept_index_explicit, pool)? } else { flags }),
            None => y_sep.map(|y| gather_y_sep_flags(y, &kept_index_explicit, dropped, pool)).transpose()?,
        };
        crate::solve::log_phase(ctx, &mut t, "compact");
        let purpose = match family {
            _ if weights.is_some() => Purpose::Linear,
            Family::Gaussian => Purpose::Linear,
            Family::Logit => Purpose::Glm,
            Family::Poisson => purpose,
        };
        let terms_sorted: Vec<bool> = (0..terms.len())
            .map(|q| term_sorted.as_deref().and_then(|v| v.get(q).copied()).unwrap_or(false))
            .collect();
        let absorber = build_absorber(kind, &terms, Some(&terms_sorted), weights.as_deref(), n, purpose, pool, ctx)?;
        Ok(Session {
            n_input,
            n_kept: n,
            all_kept,
            keep_explicit,
            keep_id_cache: OnceLock::new(),
            kept_index_explicit,
            kept_index_id_cache: OnceLock::new(),
            terms,
            term_sorted: terms_sorted,
            clusters,
            wb_cluster: None,
            boot_strata: None,
            vce,
            weight_kind,
            weights,
            y_sep,
            family,
            drop_singletons,
            sep_fe,
            num_singletons: counts.singletons,
            num_fe_separated: counts.fe_separated,
            kind,
            purpose,
            absorber,
            vdata: VceData::default(),
        })
    }
}

fn build_absorber(
    kind: AbsorberKind,
    terms: &[Term],
    known_sorted: Option<&[bool]>,
    weights: Option<&[f64]>,
    n: usize,
    purpose: Purpose,
    pool: &Pool,
    ctx: &Ctx,
) -> Result<Box<dyn Absorber>, RfError> {
    match kind {
        AbsorberKind::Dense => Ok(Box::new(DenseAbsorber::new(terms, weights, n)?)),
        AbsorberKind::Fast => crate::solve::build_with_opts_sorted(terms, known_sorted, weights, n, purpose, pool, ctx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{AbsorbTerm, FactorValues, Vce};

    fn make_session_case(drop_obs: bool, family: Family, threads: usize) -> (Session, Session) {
        let n = 40usize;
        let f1: Vec<f64> = (0..n)
            .map(|i| {
                if drop_obs && i == n - 1 {
                    99.0
                } else {
                    (i / 4) as f64
                }
            })
            .collect();
        let f2: Vec<f64> = (0..n)
            .map(|i| {
                if drop_obs && i == n - 1 {
                    99.0
                } else {
                    (i % 5) as f64
                }
            })
            .collect();
        let y: Vec<f64> = (0..n)
            .map(|i| match family {
                Family::Poisson => {
                    if drop_obs && i < 4 {
                        0.0
                    } else if i % 3 == 0 {
                        0.0
                    } else {
                        ((i % 4) + 1) as f64
                    }
                }
                Family::Logit => {
                    if drop_obs && i < 4 {
                        0.0
                    } else {
                        f64::from((i % 2 == 0) as u8)
                    }
                }
                Family::Gaussian => i as f64,
            })
            .collect();
        let absorb = vec![
            AbsorbTerm { factors: vec![0], intercept: true, slopes: vec![], save: false },
            AbsorbTerm { factors: vec![1], intercept: true, slopes: vec![], save: false },
        ];
        let ctx = Ctx::quiet(threads);
        let p_val = Prep {
            n,
            factors: vec![FactorValues::Num(&f1), FactorValues::Num(&f2)],
            absorb: absorb.clone(),
            slope_vars: vec![],
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family,
            y_for_sep: Some(&y),
            sep_fe: true,
        };
        let s_val = Session::prepare_with(p_val, &ctx, AbsorberKind::Fast).unwrap();

        let flags: Vec<u8> = y.iter().map(|&v| encode_y_sep_flag(v)).collect();
        let p_flg = Prep {
            n,
            factors: vec![FactorValues::Num(&f1), FactorValues::Num(&f2)],
            absorb,
            slope_vars: vec![],
            weights: None,
            weight_kind: WeightKind::None,
            vce: Vce::Unadjusted,
            drop_singletons: true,
            family,
            y_for_sep: None,
            sep_fe: true,
        };
        let s_flg = Session::prepare_with_y_flags(p_flg, flags, &ctx, AbsorberKind::Fast).unwrap();
        (s_val, s_flg)
    }

    #[test]
    fn prepare_with_y_flags_matches_prepare_with() {
        for family in [Family::Poisson, Family::Logit] {
            for drop_obs in [false, true] {
                for threads in [1, 4] {
                    let (a, b) = make_session_case(drop_obs, family, threads);
                    assert_eq!(a.n(), b.n());
                    assert_eq!(a.keep(), b.keep());
                    assert_eq!(a.kept_index(), b.kept_index());
                    assert_eq!(a.num_singletons(), b.num_singletons());
                    assert_eq!(a.num_fe_separated(), b.num_fe_separated());
                    assert_eq!(a.y_sep, b.y_sep);
                    assert_eq!(a.absorber.row_order(), b.absorber.row_order());
                }
            }
        }
    }

    #[test]
    fn prepare_preencoded_in_pool_matches_standard_and_lazy_keep() {
        use crate::rng::SplitMix64;
        let mut rng = SplitMix64::new(35);
        let n = 8_000usize;
        // Sorted factor (mostly >= 2 obs per level, with occasional singleton / sep run when drop_case = true)
        for drop_case in [false, true] {
            let mut f0_vals = Vec::with_capacity(n);
            let mut cur = 1u32;
            while f0_vals.len() < n {
                let run = if drop_case && (cur % 97 == 0) { 1 } else { 4 };
                for _ in 0..run.min(n - f0_vals.len()) {
                    f0_vals.push(cur);
                }
                cur += 1;
            }
            let f1_vals: Vec<u32> = (0..n).map(|i| if drop_case && i == 17 { 999 } else { (rng.next_u64() % 40) as u32 }).collect();
            let f0_raw: Vec<f64> = f0_vals.iter().map(|&v| f64::from(v)).collect();
            let f1_raw: Vec<f64> = f1_vals.iter().map(|&v| f64::from(v)).collect();
            let absorb = vec![
                AbsorbTerm { factors: vec![0], intercept: true, slopes: vec![], save: false },
                AbsorbTerm { factors: vec![1], intercept: true, slopes: vec![], save: false },
            ];
            for family in [Family::Gaussian, Family::Poisson, Family::Logit] {
                let sep_fe = family != Family::Gaussian;
                let y: Vec<f64> = (0..n)
                    .map(|i| {
                        if family == Family::Gaussian {
                            rng.next_f64()
                        } else if drop_case && (f0_vals[i] % 113 == 0 || f1_vals[i] == 13) {
                            0.0
                        } else if family == Family::Logit && drop_case && f1_vals[i] == 14 {
                            1.0
                        } else if (i + f0_vals[i] as usize) % 2 == 0 {
                            1.0
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let flags: Vec<u8> = y.iter().map(|&v| encode_y_sep_flag(v)).collect();
                for threads in [1, 4] {
                    let ctx = Ctx::quiet(threads);
                    let prep = Prep {
                        n,
                        factors: vec![FactorValues::Num(&f0_raw), FactorValues::Num(&f1_raw)],
                        absorb: absorb.clone(),
                        slope_vars: vec![],
                        weights: None,
                        weight_kind: WeightKind::None,
                        vce: Vce::Unadjusted,
                        drop_singletons: true,
                        family,
                        y_for_sep: None,
                        sep_fe,
                    };
                    let mut ref_s = par::with_pool(threads, |pool| {
                        let y_ref = (family != Family::Gaussian).then(|| flags.clone());
                        if let Some(yf) = y_ref {
                            Session::prepare_with_y_flags_in_pool(prep.clone(), yf, &ctx, AbsorberKind::Fast, pool)
                        } else {
                            Session::prepare_with_in_pool(prep.clone(), &ctx, AbsorberKind::Fast, pool)
                        }
                    })
                    .unwrap()
                    .unwrap();

                    let pre_s = par::with_pool(threads, |pool| {
                        let c0 = factor::factorize(&FactorValues::Num(&f0_raw), pool).unwrap();
                        let c1 = factor::factorize(&FactorValues::Num(&f1_raw), pool).unwrap();
                        let p1_0 = if drop_case { sample::Pass1State::HasDrop } else { sample::Pass1State::Clean };
                        let p1_1 = if drop_case {
                            let mut cnt = vec![0u32; c1.n as usize];
                            let mut pos = vec![0u32; c1.n as usize];
                            for (i, &c) in c1.codes.iter().enumerate() {
                                cnt[c as usize] += 1;
                                if flags[i] != 0 {
                                    pos[c as usize] += 1;
                                }
                            }
                            let verdict: Vec<u8> = (0..c1.n as usize)
                                .map(|g| {
                                    if cnt[g] == 1 {
                                        1
                                    } else if sep_fe && (pos[g] == 0 || (family == Family::Logit && pos[g] == cnt[g])) {
                                        2
                                    } else {
                                        0
                                    }
                                })
                                .collect();
                            if verdict.iter().all(|&v| v == 0) {
                                sample::Pass1State::Clean
                            } else {
                                sample::Pass1State::Verdict(verdict)
                            }
                        } else {
                            sample::Pass1State::Clean
                        };
                        let pre_facs = vec![
                            PreencodedFactor { codes: c0, is_sorted: true, pass1: Some(p1_0) },
                            PreencodedFactor { codes: c1, is_sorted: false, pass1: Some(p1_1) },
                        ];
                        let yf_opt = (family != Family::Gaussian).then(|| flags.clone());
                        Session::prepare_preencoded_in_pool(
                            n,
                            pre_facs,
                            &absorb,
                            &[],
                            None,
                            WeightKind::None,
                            Vce::Unadjusted,
                            true,
                            family,
                            yf_opt,
                            sep_fe,
                            &ctx,
                            AbsorberKind::Fast,
                            pool,
                        )
                    })
                    .unwrap()
                    .unwrap();

                    assert_eq!(pre_s.all_kept(), !drop_case);
                    assert_eq!(pre_s.n(), ref_s.n());
                    assert_eq!(pre_s.num_singletons(), ref_s.num_singletons(), "drop={drop_case} {family:?} T={threads}");
                    assert_eq!(pre_s.num_fe_separated(), ref_s.num_fe_separated(), "drop={drop_case} {family:?} T={threads}");
                    assert_eq!(pre_s.keep(), ref_s.keep());
                    assert_eq!(pre_s.kept_index(), ref_s.kept_index());
                    assert_eq!(pre_s.row_order(), ref_s.row_order());

                    if !drop_case && family == Family::Poisson {
                        // Dropping an observation after all_kept = true transitions cleanly to all_kept = false.
                        let mut mask = vec![false; pre_s.n()];
                        mask[0] = true;
                        let mut p2 = pre_s;
                        let r1 = p2.drop_obs(&mask, &ctx).unwrap();
                        let r2 = ref_s.drop_obs(&mask, &ctx).unwrap();
                        assert_eq!(r1, r2);
                        assert!(!p2.all_kept());
                        assert_eq!(p2.keep(), ref_s.keep());
                        assert_eq!(p2.kept_index(), ref_s.kept_index());
                    }
                }
            }
        }
    }

    #[test]
    fn p145_kept_indices_avx2_matches_scalar_all_patterns() {
        let lens = [0usize, 1, 7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 1025, 20_000];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for &threads in &[1usize, 4usize] {
            par::with_pool(threads, |pool| {
                for &n in &lens {
                    let patterns: Vec<(bool, Vec<bool>)> = vec![
                        (false, vec![true; n]),
                        (true, vec![true; n]),
                        (true, vec![false; n]),
                        (true, (0..n).map(|i| (i & 1) == 0).collect()),
                        (true, (0..n).map(|i| i % 17 == 3).collect()),
                        (true, (0..n).map(|i| i % 97 != 11).collect()),
                        (true, (0..n).map(|_| (next_u64() & 0xff) >= 5).collect()),
                    ];
                    for (dropped, alive) in patterns {
                        let expected: Vec<u32> = alive
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &x)| (!dropped || x).then_some(i as u32))
                            .collect();
                        let got = kept_indices(&alive, dropped, pool).unwrap();
                        assert_eq!(got, expected, "mismatch len={n} dropped={dropped} T={threads}");
                    }
                }
            })
            .unwrap();
        }
    }

    #[test]
    fn p148_cluster_aliases_absorbed_term_zero_copy() {
        let ctx = Ctx::quiet(1);
        for drop_case in [false, true] {
            let mut f0 = Vec::new();
            let mut f1 = Vec::new();
            for g in 0..40usize {
                let reps = if drop_case && g == 0 { 1 } else { 4 };
                for j in 0..reps {
                    f0.push(g as f64);
                    f1.push(((g + j) % 8) as f64);
                }
            }
            let n = f0.len();
            let factors = vec![FactorValues::Num(&f0), FactorValues::Num(&f1)];
            let absorb = vec![
                AbsorbTerm { factors: vec![0], intercept: true, slopes: vec![], save: false },
                AbsorbTerm { factors: vec![1], intercept: true, slopes: vec![], save: false },
            ];
            let prep = Prep {
                n,
                factors,
                absorb,
                slope_vars: vec![],
                weights: None,
                weight_kind: WeightKind::None,
                vce: Vce::Cluster(vec![vec![0]]),
                y_for_sep: None,
                family: Family::Gaussian,
                drop_singletons: true,
                sep_fe: false,
            };
            let mut s = Session::prepare_with(prep, &ctx, AbsorberKind::Fast).unwrap();
            assert_eq!(s.all_kept(), !drop_case);
            assert_eq!(s.clusters().len(), 1);
            assert!(Arc::ptr_eq(&s.terms()[0].codes, &s.clusters()[0].codes), "cluster must share Arc with matching term (drop={drop_case})");
            assert_eq!(s.terms()[0].g, s.clusters()[0].g);

            // Also verify `drop_obs` preserves sharing and exact codes.
            let mut mask = vec![false; s.n()];
            mask[0] = true;
            s.drop_obs(&mask, &ctx).unwrap();
            assert!(Arc::ptr_eq(&s.terms()[0].codes, &s.clusters()[0].codes), "drop_obs must preserve zero-copy cluster alias");
            assert_eq!(s.terms()[0].g, s.clusters()[0].g);
        }
    }
}
